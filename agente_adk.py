"""Agente ibrido Google ADK + Motore Logico per CER Arena (Team KASA) - v2.

Architettura sinergica a 2 livelli:
  1. Motore deterministico (agente_logico.py):
       - pulisce i dati orari sporchi (Wh/kWh, duplicati, outlier),
       - analizza i competitor (75° percentile),
       - calcola una decisione base gia' molto competitiva e sicura (fallback immediato).
  2. Stratega Gemini via Google ADK:
       - riceve SOLO un riassunto numerico sanificato + trend degli ultimi turni
         (ZERO campi testo libero nota/avvisi/motivo -> 100% immune a prompt injection!),
       - rifinisce in modo disciplinato listino/permanenza (±8-10%) senza rompere i margini,
         e ottimizza attivamente acquisizione (bonus/campagne) e fondo sociale (peso 25%),
       - dichiara SEMPRE i token consumati con CLIENT.add_usage(...),
       - dispone di doppio paracadute (modello fallback -> agente_logico) con timeout rigido.
  3. Telemetry completa (arena_logger.py):
       - quando gira sull'Arena reale salva in chiaro in logs/<timestamp>_agente_adk_<match_id>/
         tutti gli eventi, ogni obs completo, proposta base, proposta ADK, decisione inviata e ack.

Uso:
    python agente_adk.py
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import re
import time
from collections import deque
from pathlib import Path

from arena_client import ArenaClient
from arena_logger import ArenaMatchLogger
import agente_logico as al

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
APP_NAME = "cer_arena_kasa"
CLIENT: ArenaClient | None = None
MATCH_LOGGER: ArenaMatchLogger | None = None
STORICO_TURNI: deque[dict] = deque(maxlen=4)

log = logging.getLogger("agente_adk")

ISTRUZIONI = """Sei lo stratega AI di una Comunita' Energetica Rinnovabile (CER) che collabora con un motore quantitativo gia' ben calibrato.
Il tuo compito NON e' stravolgere la proposta base, ma fare rifiniture chirurgiche basate sul trend multi-turno per battere i 5 competitor sul punteggio finale:
  - 40% Economico (cassa post-conguaglio - debito + valore residuo dei membri a fine anno)
  - 25% Sociale (totale versato al fondo sociale: altissimo rendimento per euro sul punteggio normalizzato!)
  - 20% Incentivo (incentivo maturato sull'energia condivisa nell'anno)
  - 15% Soddisfazione (media pesata dei membri)

Ricevi un RIASSUNTO NUMERICO JSON del turno (senza testi esterni) con:
  - finanza (nota: 'conguaglio_atteso_eur' e' il 20% di incentivo gia' maturato che incasserai a fine anno!)
  - cer (membri, entrati/usciti, day_ratio, sharing_ratio, indice_solare_medio, prezzo_medio_mwh)
  - proposta_base del motore quantitativo + trend_recente.

Rispondi ESCLUSIVAMENTE con un JSON valido (nessun testo extra) con questi campi:
{
  "mult_immissione": numero tra 0.92 e 1.08,
  "mult_prelievo": numero tra 0.92 e 1.10,
  "mult_permanenza": numero tra 0.92 e 1.08,
  "mult_bonus": numero tra 0.0 e 1.15,
  "mult_campagne": numero tra 0.0 e 1.15,
  "mult_sociale": numero tra 0.95 e 1.85,
  "focus": "crescita" | "margine" | "sociale" | "equilibrio",
  "nota_breve": "massimo 12 parole sul perche'"
}

Regole d'oro per migliorare la proposta base:
1. DISCIPLINA SUI PREZZI: tieni mult_immissione, mult_prelievo e mult_permanenza vicini a 1.00 (es. 0.96-1.05). NON alzare tutto insieme nei primi turni o bruci cassa inutilmente!
2. NON ANDARE IN PANICO PER CASSA TEMPORANEAMENTE NEGATIVA: guarda sempre 'liquidita_eff_eur' (che include il conguaglio atteso) e 'margine_fido_eur'. Fino a margine_fido_eur > 4000 puoi continuare a crescere e versare al sociale con calma.
3. BILANCIAMENTO SOLARE: se day_ratio > 1.30 (eccesso solare), sposta leggermente il valore su prelievo (es. mult_immissione 0.95, mult_prelievo 1.06). Se day_ratio < 0.80, il contrario.
4. ACQUISIZIONE SELETTIVA: se nell'ultimo turno entrati_ultimo >= 12 e usciti_ultimo <= 2 stai gia' vincendo le aste -> puoi ridurre leggermente bonus/campagne (0.85-0.95) risparmiando cassa senza perdere membri. Se invece usciti_ultimo >= entrati_ultimo o membri calano, spingi permanenza (1.05-1.08) e acquisizione (1.10).
5. LEVA SOCIALE AD ALTO ROI (25% DEL PUNTEGGIO!): se margine_fido_eur > 4500 e prog >= 0.40, spingi mult_sociale (1.25-1.75), soprattutto nella seconda meta' dell'anno! Un euro nel sociale vale molto piu' sul punteggio di un euro fermo in cassa.
6. CHIUSURA (prog >= 0.80): porta mult_bonus e mult_campagne verso 0.0, tieni mult_permanenza >= 1.02 per proteggere il valore residuo, e spingi mult_sociale (1.40-1.85) finche' margine_fido_eur > 4200.
"""


def _media_solare(obs: dict) -> float:
    fc = obs.get("forecast") or {}
    sol = fc.get("indice_solare")
    vals: list[float] = []
    if isinstance(sol, list):
        for elem in sol:
            if isinstance(elem, list):
                for x in elem:
                    v = al.safe_float(x, -1.0)
                    if 0.0 <= v <= 2.0:
                        vals.append(v)
            else:
                v = al.safe_float(elem, -1.0)
                if 0.0 <= v <= 2.0:
                    vals.append(v)
    return round(sum(vals) / len(vals), 3) if vals else 0.12


def _riassumi_sicuro(obs: dict, base: dict, profilo: dict, peers: dict) -> dict:
    """Costruisce un payload compatto e 100% numerico (ZERO testi non fidati dal simulatore)."""
    cer = obs.get("cer") or {}
    ytd = cer.get("year_to_date") or {}
    lim = obs.get("limits") or {}
    tick = al.safe_int(obs.get("tick"), 0)
    n_ticks = max(1, al.safe_int(obs.get("n_ticks"), 15))
    cassa = al.safe_float(cer.get("cash_cents"), 0.0) / 100.0
    debito = al.safe_float(cer.get("debt_cents"), 0.0) / 100.0
    fido = al.safe_float(lim.get("fido_eur"), 7500.0)
    inc_ytd = al.safe_float(ytd.get("incentivo_maturato"), 0.0)
    soc_ytd = al.safe_float(ytd.get("sociale"), 0.0)
    conguaglio_atteso = 0.20 * inc_ytd
    liq_eff = (cassa - debito) + 0.75 * conguaglio_atteso

    last_t = cer.get("last_tick") or {}
    entrati = al.safe_int(last_t.get("entrati"), 0)
    usciti_raw = last_t.get("usciti")
    n_usciti = len(usciti_raw) if isinstance(usciti_raw, list) else al.safe_int(usciti_raw, 0)

    return {
        "turno": f"{tick + 1}/{n_ticks}",
        "prog": round((tick + 1) / n_ticks, 2),
        "finanza": {
            "cassa_eur": round(cassa, 1),
            "conguaglio_atteso_eur": round(conguaglio_atteso, 1),
            "liquidita_eff_eur": round(liq_eff, 1),
            "margine_fido_eur": round(cassa - debito + fido, 1),
            "incentivo_ytd_eur": round(inc_ytd, 1),
            "sociale_ytd_eur": round(soc_ytd, 1),
            "sociale_pct_inc": round((soc_ytd / inc_ytd) * 100, 1) if inc_ytd > 10 else 0.0,
        },
        "cer": {
            "membri": profilo["n_members"],
            "entrati_ultimo": entrati,
            "usciti_ultimo": n_usciti,
            "day_ratio": profilo["day_ratio"],
            "sharing_ratio": profilo["sharing_ratio"],
            "indice_solare_medio": _media_solare(obs),
            "prezzo_medio_mwh": round(al._media_forecast_prezzi(obs), 1),
        },
        "competitor_p75": {
            "imm_8_20": [round(x, 4) if x is not None else None for x in peers["imm_p75"]["non_impresa"][2:5]],
            "pre_8_20": [round(x, 4) if x is not None else None for x in peers["pre_p75"]["non_impresa"][2:5]],
            "perm_ni": round(peers["perm_p75"]["non_impresa"], 2) if peers["perm_p75"]["non_impresa"] is not None else None,
        },
        "proposta_base": {
            "imm_ni_8_20": base["listino"]["non_impresa"]["immissione"][2:5],
            "pre_ni_8_20": base["listino"]["non_impresa"]["prelievo"][2:5],
            "perm_ni": base["permanenza"]["non_impresa_eur_mese"],
            "n_offerte": len(base["offerte"]),
            "spesa_bonus_max": round(sum(o["bonus_eur"] for o in base["offerte"]), 1),
            "spesa_campagne": round(sum(c["contatti"] * c["puntata_eur"] for c in base["campagne"]), 1),
            "sociale_eur": base["sociale_eur"],
        },
        "trend_recente": list(STORICO_TURNI),
    }


def _applica_strategia(proposta: dict, base: dict, obs: dict) -> dict:
    """Applica i moltiplicatori LLM in modo disciplinato, preservando margini, fido e vincoli."""
    if not isinstance(proposta, dict):
        return base

    d = copy.deepcopy(base)
    m_imm = al.clamp(al.safe_float(proposta.get("mult_immissione"), 1.0), 0.92, 1.08)
    m_pre = al.clamp(al.safe_float(proposta.get("mult_prelievo"), 1.0), 0.92, 1.10)
    m_perm = al.clamp(al.safe_float(proposta.get("mult_permanenza"), 1.0), 0.92, 1.08)
    m_bonus = al.clamp(al.safe_float(proposta.get("mult_bonus"), 1.0), 0.0, 1.15)
    m_camp = al.clamp(al.safe_float(proposta.get("mult_campagne"), 1.0), 0.0, 1.15)
    m_soc = al.clamp(al.safe_float(proposta.get("mult_sociale"), 1.0), 0.95, 1.85)

    # 1. Rifinitura listino non_impresa (impresa resta protetta dal motore logico per la soglia 55%)
    ni = d["listino"]["non_impresa"]
    ni["immissione"] = [al.r4(v * m_imm) for v in ni["immissione"]]
    ni["prelievo"] = [al.r4(v * m_pre) for v in ni["prelievo"]]

    prezzo_mwh = al._media_forecast_prezzi(obs)
    tariffa = min(0.125, (80.0 + min(40.0, max(0.0, 180.0 - prezzo_mwh))) / 1000.0)
    cap_somma = tariffa * 0.66
    for i in (2, 3, 4):
        s = ni["immissione"][i] + ni["prelievo"][i]
        if s > cap_somma and s > 0:
            f = cap_somma / s
            ni["immissione"][i] = al.r4(ni["immissione"][i] * f)
            ni["prelievo"][i] = al.r4(ni["prelievo"][i] * f)

    # 2. Rifinitura permanenza non_impresa
    d["permanenza"]["non_impresa_eur_mese"] = al.r2(d["permanenza"]["non_impresa_eur_mese"] * m_perm)

    # 3. Offerte
    if m_bonus < 0.25:
        d["offerte"] = []
    else:
        for o in d["offerte"]:
            o["bonus_eur"] = al.r2(o["bonus_eur"] * m_bonus)

    # 4. Campagne
    if m_camp < 0.25:
        d["campagne"] = []
    else:
        for c in d["campagne"]:
            c["contatti"] = max(1, int(round(c["contatti"] * m_camp)))

    # 5. Sociale con doppia guardia: >= minimo legale proiettato E sempre lontano dal fido
    cer = obs.get("cer") or {}
    ytd = cer.get("year_to_date") or {}
    lim = obs.get("limits") or {}
    tick = al.safe_int(obs.get("tick"), 0)
    n_ticks = max(1, al.safe_int(obs.get("n_ticks"), 15))
    cassa = al.safe_float(cer.get("cash_cents"), 0.0) / 100.0
    debito = al.safe_float(cer.get("debt_cents"), 0.0) / 100.0
    fido = max(0.0, al.safe_float(lim.get("fido_eur"), 7500.0))
    inc_ytd = max(0.0, al.safe_float(ytd.get("incentivo_maturato"), 0.0))
    soc_ytd = max(0.0, al.safe_float(ytd.get("sociale"), 0.0))

    inc_proj = inc_ytd + (inc_ytd / tick) * (1.15 * (n_ticks - tick) if tick >= n_ticks - 2 else 0.5) if tick > 0 else inc_ytd
    minimo_legale = max(0.0, 0.055 * inc_proj - soc_ytd)

    spesa_camp = sum(c["contatti"] * c["puntata_eur"] for c in d["campagne"])
    margine_fido = (cassa - debito) + fido - spesa_camp
    riserva_fido = max(1800.0, fido * 0.40)
    tetto_fido = max(minimo_legale, max(0.0, margine_fido - riserva_fido) * 0.35)

    # Se la proposta base era bassa ma Gemini vuole spingere sul sociale a cassa sana, consenti un floor sensato
    base_soc = d["sociale_eur"]
    if m_soc > 1.20 and base_soc < 120.0 and margine_fido > riserva_fido + 1500.0 and inc_ytd > 800.0:
        base_soc = max(base_soc, min(220.0, inc_ytd * 0.03))

    d["sociale_eur"] = al.r2(max(minimo_legale, min(base_soc * m_soc, tetto_fido)))

    return al.valida_decisione(d, obs)


async def _chiedi_a_gemini(payload: dict, model_override: str | None = None) -> tuple[dict, dict, str]:
    """Chiama Gemini tramite Google ADK e registra automaticamente i token in CLIENT.
    Ritorna (parsed_json, usage_dict, risposta_raw_text)."""
    from google.adk.agents import Agent
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    t_llm0 = time.perf_counter()
    model_name = model_override or os.environ.get("ARENA_MODEL", "gemini-3.1-flash-lite")
    agent = Agent(name="stratega_cer_kasa", model=model_name, instruction=ISTRUZIONI)
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    sess = await runner.session_service.create_session(app_name=APP_NAME, user_id="team_kasa")
    msg = types.Content(role="user", parts=[types.Part(text=json.dumps(payload, ensure_ascii=False))])

    testo_parti: list[str] = []
    testo_finale = ""
    in_tok = 0
    out_tok = 0
    tot_tok = 0
    async for ev in runner.run_async(user_id="team_kasa", session_id=sess.id, new_message=msg):
        um = getattr(ev, "usage_metadata", None)
        if um:
            pt = getattr(um, "prompt_token_count", 0) or 0
            ct = getattr(um, "candidates_token_count", 0) or 0
            tt = getattr(um, "total_token_count", 0) or (pt + ct)
            in_tok += pt
            out_tok += ct
            tot_tok += tt
            if CLIENT is not None:
                CLIENT.add_usage(pt, ct, 1, model_name)
        if ev.content and ev.content.parts:
            chunk = "".join((getattr(p, "text", None) or "") for p in ev.content.parts)
            if chunk:
                testo_parti.append(chunk)
            if ev.is_final_response():
                testo_finale = chunk

    risposta_raw = testo_finale or "\n".join(testo_parti)
    llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 1)

    m = re.search(r"\{.*\}", risposta_raw, re.S)
    parsed = {}
    if m:
        try:
            parsed = json.loads(m.group(0))
        except json.JSONDecodeError:
            parsed = {}

    usage = {
        "in_tokens": in_tok,
        "out_tokens": out_tok,
        "total_tokens": tot_tok or (in_tok + out_tok),
        "model": model_name,
        "tempo_modello_ms": llm_ms,
    }
    return parsed, usage, risposta_raw


async def decide(obs: dict) -> dict:
    """Decisione ibrida async: motore logico base + rifinitura strategica Gemini ADK con timeout."""
    t0 = time.perf_counter()
    if al.safe_int(obs.get("tick"), 0) == 0:
        STORICO_TURNI.clear()

    # 1. Calcola decisione base forte (senza doppio salvataggio su disco)
    t_base0 = time.perf_counter()
    orig_logger = al.MATCH_LOGGER
    al.MATCH_LOGGER = None
    try:
        base = al.decide(obs)
    finally:
        al.MATCH_LOGGER = orig_logger
    base_ms = round((time.perf_counter() - t_base0) * 1000.0, 1)

    lim = obs.get("limits") or {}
    profilo = al.analizza_profilo_cer(obs)
    peers = al.analizza_competitor(obs, lim)
    payload = _riassumi_sicuro(obs, base, profilo, peers)

    timeout_s = al.safe_float(os.environ.get("ARENA_LLM_TIMEOUT_S"), 6.5)
    primary_model = os.environ.get("ARENA_MODEL", "gemini-3.1-flash-lite")
    fallback_model = os.environ.get("ARENA_FALLBACK_MODEL", "gemini-3.5-flash-lite")

    proposta: dict = {}
    risposta_raw = ""
    tentativi: list[dict] = []
    usage_info = {
        "in_tokens": 0,
        "out_tokens": 0,
        "total_tokens": 0,
        "model": primary_model,
        "tempo_modello_ms": 0.0,
        "fallback": False,
    }

    t_llm_tot0 = time.perf_counter()
    try:
        proposta, u1, risposta_raw = await asyncio.wait_for(_chiedi_a_gemini(payload, primary_model), timeout=timeout_s)
        usage_info.update(u1)
        usage_info["fallback"] = not bool(proposta)
        tentativi.append({"model": primary_model, "ok": bool(proposta), "tempo_ms": u1["tempo_modello_ms"], "in_tokens": u1["in_tokens"], "out_tokens": u1["out_tokens"], "error": None})
    except Exception as e1:  # noqa: BLE001
        err1_ms = round((time.perf_counter() - t_llm_tot0) * 1000.0, 1)
        tentativi.append({"model": primary_model, "ok": False, "tempo_ms": err1_ms, "in_tokens": 0, "out_tokens": 0, "error": repr(e1)})
        log.warning("Modello primario %s fallito (%r), provo fallback %s", primary_model, e1, fallback_model)
        if fallback_model and fallback_model != primary_model:
            t_fb0 = time.perf_counter()
            try:
                proposta, u2, risposta_raw = await asyncio.wait_for(_chiedi_a_gemini(payload, fallback_model), timeout=timeout_s)
                usage_info.update(u2)
                usage_info["fallback"] = not bool(proposta)
                tentativi.append({"model": fallback_model, "ok": bool(proposta), "tempo_ms": u2["tempo_modello_ms"], "in_tokens": u2["in_tokens"], "out_tokens": u2["out_tokens"], "error": None})
            except Exception as e2:  # noqa: BLE001
                err2_ms = round((time.perf_counter() - t_fb0) * 1000.0, 1)
                tentativi.append({"model": fallback_model, "ok": False, "tempo_ms": err2_ms, "in_tokens": 0, "out_tokens": 0, "error": repr(e2)})
                log.warning("Anche fallback %s fallito (%r): uso decisione agente_logico", fallback_model, e2)
                usage_info["fallback"] = True
        else:
            usage_info["fallback"] = True

    llm_tot_ms = round((time.perf_counter() - t_llm_tot0) * 1000.0, 1)
    usage_info["tempo_modello_ms"] = llm_tot_ms

    decisione = _applica_strategia(proposta, base, obs) if proposta else base
    tot_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    tempi_ms = {
        "motore_logico_ms": base_ms,
        "modello_gemini_ms": llm_tot_ms,
        "totale_turno_ms": tot_ms,
    }

    STORICO_TURNI.append({
        "t": al.safe_int(obs.get("tick"), 0),
        "membri": profilo["n_members"],
        "cassa": payload["finanza"]["cassa_eur"],
        "liq_eff": payload["finanza"]["liquidita_eff_eur"],
        "share": profilo["sharing_ratio"],
        "focus": str(proposta.get("focus", "base"))[:16],
    })

    log.info(
        "ADK Turno %s | focus=%-10s | mod=%.0fms tot=%.0fms | tok in=%d out=%d tot=%d | perm=%.2f€ off=%d camp=%d soc=%.1f€ | %s",
        payload["turno"],
        proposta.get("focus", "FALLBACK"),
        llm_tot_ms,
        tot_ms,
        usage_info["in_tokens"],
        usage_info["out_tokens"],
        usage_info["total_tokens"],
        decisione["permanenza"]["non_impresa_eur_mese"],
        len(decisione["offerte"]),
        len(decisione["campagne"]),
        decisione["sociale_eur"],
        str(proposta.get("nota_breve", ""))[:55],
    )

    if MATCH_LOGGER is not None:
        MATCH_LOGGER.log_turn(
            obs=obs,
            decision=decisione,
            diag={"profilo": {k: v for k, v in profilo.items() if k != "righe_valide"}},
            base_decision=base,
            adk_info={
                "modello_usato": usage_info["model"],
                "fallback": usage_info["fallback"],
                "usage": usage_info,
                "tentativi": tentativi,
                "risposta_raw_gemini": risposta_raw,
                "proposta": proposta,
                "payload_inviato": payload,
            },
            tempi_ms=tempi_ms,
        )
    return decisione


if __name__ == "__main__":
    al.carica_dotenv(BASE_DIR / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    arena_url = os.environ.get("ARENA_URL", "http://127.0.0.1:8000")
    arena_token = os.environ["ARENA_TOKEN"]
    MATCH_LOGGER = ArenaMatchLogger(LOGS_DIR, "agente_adk")
    log.info("Avvio agente_adk v2 su %s (modello=%s)", arena_url, os.environ.get("ARENA_MODEL", "gemini-3.1-flash-lite"))

    def _on_event(m: dict) -> None:
        logging.info("evento: %s", m.get("type"))
        if MATCH_LOGGER is not None:
            MATCH_LOGGER.on_event(m)

    CLIENT = ArenaClient(
        arena_url,
        arena_token,
        transport=os.environ.get("ARENA_TRANSPORT", "ws"),
        verify_tls=os.environ.get("ARENA_VERIFY_TLS", "1") != "0",
        on_event=_on_event,
    )
    CLIENT.run(decide)
    print("statistiche:", CLIENT.stats)
    if MATCH_LOGGER.match_dir:
        print("log manche salvati in:", MATCH_LOGGER.match_dir)
