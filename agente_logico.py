"""Agente logico quantitativo per CER Arena (Team KASA).

Caratteristiche principali:
  1. Pulizia robusta dei dati orari (last_tick_kwh): filtro per-membro basato sulla mediana delle
     letture positive con qualita == 'ok' (> max(50*med, soglia) -> test Wh/kWh /1000 o scarto).
  2. Stima tariffa incentivante online: prior 0.237 - 0.00036*PUN in [0.135, 0.215] aggiornata via
     EMA sulla tariffa incrementale realizzata (Delta_inc / Delta_cond quando Delta_cond >= 200 kWh).
  3. Analisi competitor con esclusione della propria CER e stabilizzazione del p75 su mediana mobile
     degli ultimi 3 turni (reset a tick == 0).
  4. Listino dinamico a 6 fasce guidato dall'efficienza marginale di condivisione, da day_ratio
     (interpolazione continua tra deficit < 0.7 e surplus > 1.8) e dalla stagionalita', con vincolo
     di margine lordo basato sulla tariffa reale.
  5. Listino imprese competitivo (75-90% prelievo NI in 8-20) con monitoraggio reale di
     ytd['pagato_imprese'] e freno progressivo verso la soglia del 55%.
  6. Protezione fiducia/permanenza: partenza sostenibile (0.60 NI / 0.45 impresa), ratchet anti-ribasso
     (calo max -2% solo in reale emergenza finanziaria).
  7. Acquisizione calibrata con fattori empirici di consumo, controllo competitivita' p75 sulle grandi
     imprese e zero dipendenza da testi liberi (100% immune a prompt injection).
  8. Disciplina finanziaria: obiettivo cassa >= 0 EUR, sociale extra solo con cassa > 300 EUR e
     minimo legale proiettato (5.5%) garantito sempre.

Uso:
    python agente_logico.py
"""
from __future__ import annotations

import logging
import math
import os
import statistics
import time
from collections import deque
from pathlib import Path
from typing import Any

from arena_client import ArenaClient
from arena_logger import ArenaMatchLogger

CATEGORIE = ("non_impresa", "impresa")
BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
MATCH_LOGGER: ArenaMatchLogger | None = None

log = logging.getLogger("agente_logico")

# Fattori empirici di consumo reale vs dichiarato (Sezione 3.4)
FATTORI_CONSUMO_EMPIRICI: dict[str, float] = {
    "pmi_consumatrice": 0.95,
    "famiglia_consumatrice": 0.85,
    "piccola_industria": 0.65,
    "famiglia_prosumer": 0.42,
    "pmi_prosumer": 0.25,
    "produttore_immissione_totale": 0.10,
}

# Stato online (resettato automaticamente a tick == 0 o cambio match_id)
_STATE_MATCH_ID: str | None = None
_TARIFFA_STATE: dict[str, float | None] = {
    "ema": None,
    "prev_inc": 0.0,
    "prev_cond": 0.0,
    "last_tick": -1.0,
}
_PEER_HIST_IMM: dict[str, list[deque[float]]] = {
    cat: [deque(maxlen=3) for _ in range(6)] for cat in CATEGORIE
}
_PEER_HIST_PRE: dict[str, list[deque[float]]] = {
    cat: [deque(maxlen=3) for _ in range(6)] for cat in CATEGORIE
}
_PEER_HIST_PERM: dict[str, deque[float]] = {cat: deque(maxlen=3) for cat in CATEGORIE}
_FORECAST_STATE: dict[str, Any] = {
    "prev_fc_sol_sum": None,
    "prev_giorni": 25,
    "f_net_imm_ema": 0.58,
    "last_tick": -1,
}


def reset_stato_online(match_id: str | None = None) -> None:
    """Resetta memoria EMA tariffa, forecast e mediana mobile peer a inizio manche (tick == 0)."""
    global _STATE_MATCH_ID
    _STATE_MATCH_ID = match_id
    _TARIFFA_STATE["ema"] = None
    _TARIFFA_STATE["prev_inc"] = 0.0
    _TARIFFA_STATE["prev_cond"] = 0.0
    _TARIFFA_STATE["last_tick"] = -1.0
    _FORECAST_STATE["prev_fc_sol_sum"] = None
    _FORECAST_STATE["prev_giorni"] = 25
    _FORECAST_STATE["f_net_imm_ema"] = 0.58
    _FORECAST_STATE["last_tick"] = -1
    for cat in CATEGORIE:
        for i in range(6):
            _PEER_HIST_IMM[cat][i].clear()
            _PEER_HIST_PRE[cat][i].clear()
        _PEER_HIST_PERM[cat].clear()


def _verifica_reset_manche(obs: dict) -> None:
    global _STATE_MATCH_ID
    tick = safe_int(obs.get("tick"), 0)
    mid = str(obs.get("match_id") or "")
    if tick == 0 or (mid and _STATE_MATCH_ID is not None and mid != _STATE_MATCH_ID):
        reset_stato_online(mid or None)
    elif mid and _STATE_MATCH_ID is None:
        _STATE_MATCH_ID = mid


# ==============================================================================
# 0. Utility di ambiente, sicurezza numerica e validazione limiti
# ==============================================================================

def carica_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, (int, float)):
        x = float(val)
        return x if math.isfinite(x) else default
    # Sicurezza: non interpretare stringhe arbitrarie come numeri se contengono testo/comandi
    if isinstance(val, str):
        s = val.strip()
        if len(s) > 24:
            return default
        try:
            x = float(s)
        except ValueError:
            return default
        return x if math.isfinite(x) else default
    return default


def safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, int):
        return val
    x = safe_float(val, float("nan"))
    if not math.isfinite(x):
        return default
    return int(round(x))


def clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return lo
    if hi < lo:
        return lo
    return max(lo, min(val, hi))


def r4(val: float) -> float:
    return round(safe_float(val, 0.0), 4)


def r2(val: float) -> float:
    return round(safe_float(val, 0.0), 2)


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    idx = clamp(p, 0.0, 1.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def sanifica_limiti(obs: dict) -> dict:
    """Valida tipo, finitezza, coerenza e plausibilita' di obs['limits'] senza mai violarli."""
    raw = obs.get("limits") if isinstance(obs.get("limits"), dict) else {}

    def _num(key: str, default: float, lo: float, hi: float) -> float:
        v = raw.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return default
        return clamp(float(v), lo, hi)

    listino_max = _num("listino_max_eur_kwh", 0.30, 0.0, 2.0)
    permanenza_max = _num("permanenza_max_eur_mese", 20.0, 0.0, 200.0)
    bonus_max = _num("bonus_max_eur", 300.0, 0.0, 5000.0)
    max_offerte = int(_num("max_offerte", 30.0, 0.0, 500.0))
    max_contatti = int(_num("max_contatti", 500.0, 1.0, 10000.0))
    puntata_min = _num("puntata_min_eur", 1.0, 0.0, 500.0)
    puntata_max = _num("puntata_max_eur", 6.0, 0.0, 500.0)
    if puntata_max < puntata_min:
        puntata_max = puntata_min
    fido_eur = _num("fido_eur", 7500.0, 0.0, 1000000.0)

    tipi_raw = raw.get("tipi_candidato")
    tipi_ok: list[str] = []
    if isinstance(tipi_raw, list):
        for t in tipi_raw:
            # Solo identificatori brevi puliti (niente spazi/frasi ostili)
            if isinstance(t, str) and 1 <= len(t) <= 48 and all(ch.isalnum() or ch in ("_", "-") for ch in t):
                if t not in tipi_ok:
                    tipi_ok.append(t)

    return {
        "listino_max_eur_kwh": listino_max,
        "permanenza_max_eur_mese": permanenza_max,
        "bonus_max_eur": bonus_max,
        "max_offerte": max_offerte,
        "max_contatti": max_contatti,
        "puntata_min_eur": puntata_min,
        "puntata_max_eur": puntata_max,
        "fido_eur": fido_eur,
        "tipi_candidato": tipi_ok,
    }


def cassa_reale_eur(cer: dict) -> tuple[float, float, float]:
    """Ritorna (cassa_eur, debito_eur, cassa_netta_eur) evitando il doppio conteggio del debito."""
    cassa = safe_float(cer.get("cash_cents"), 0.0) / 100.0
    debito = max(0.0, safe_float(cer.get("debt_cents"), 0.0) / 100.0)
    cassa_netta = cassa if cassa < 0.0 else (cassa - debito)
    return cassa, debito, cassa_netta


def conta_entrati_usciti(last_tick: dict) -> tuple[int, int, int, int]:
    """Ritorna (n_entrati, n_da_competitor, n_usciti, n_usciti_offerta_migliore).
    Gestisce last_tick['entrati'] sia come lista di dict (schema reale Arena) sia come int."""
    if not isinstance(last_tick, dict):
        return 0, 0, 0, 0
    entrati_raw = last_tick.get("entrati")
    if isinstance(entrati_raw, list):
        n_ent = len(entrati_raw)
        n_da_comp = sum(1 for x in entrati_raw if isinstance(x, dict) and x.get("da"))
    else:
        n_ent = max(0, safe_int(entrati_raw, 0))
        n_da_comp = 0

    usciti_raw = last_tick.get("usciti")
    if isinstance(usciti_raw, list):
        n_usc = len(usciti_raw)
        n_usc_off = sum(
            1 for x in usciti_raw
            if isinstance(x, dict) and str(x.get("motivo") or "").strip().lower() == "offerta_migliore"
        )
    else:
        n_usc = max(0, safe_int(usciti_raw, 0))
        n_usc_off = 0
    return n_ent, n_da_comp, n_usc, n_usc_off


def fase_manche(obs: dict) -> tuple[str, float]:
    """Soglie: Fase 1 (0-35%), Fase 2 (35-80%), Fase 3 (80-100%)."""
    tick = max(0, safe_int(obs.get("tick"), 0))
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 15))
    prog = clamp(tick / n_ticks, 0.0, 1.0)
    if prog < 0.35:
        return "fase1_crescita", prog
    if prog < 0.80:
        return "fase2_ottimizzazione", prog
    return "fase3_raccolta", prog


def calcola_stagione(obs: dict) -> tuple[str, int, float]:
    """Determina (stagione, mese_1_12, sol_season_mult) dalla data reale del turno (o da prog)."""
    mese = 0
    for cand_date in (
        obs.get("tick_start"),
        (obs.get("forecast") or {}).get("primo_giorno") if isinstance(obs.get("forecast"), dict) else None,
    ):
        if isinstance(cand_date, str) and len(cand_date) >= 7 and cand_date[4] == "-":
            m = safe_int(cand_date[5:7], 0)
            if 1 <= m <= 12:
                mese = m
                break
    if mese == 0:
        tick = max(0, safe_int(obs.get("tick"), 0))
        n_ticks = max(1, safe_int(obs.get("n_ticks"), 15))
        mese = int(clamp((tick / n_ticks) * 12.0 + 1.0, 1.0, 12.0))

    if mese in (12, 1, 2):
        return "inverno", mese, 0.75
    if mese in (3, 4, 5):
        return "primavera", mese, 1.15
    if mese in (6, 7, 8):
        return "estate", mese, 1.25
    return "autunno", mese, 0.90


def stima_tariffa_reale(obs: dict, update_state: bool = True) -> float:
    """Stima centralizzata della tariffa incentivante (EUR/kWh):
      - Prior iniziale: clamp(0.237 - 0.00036 * prezzo_mwh, 0.135, 0.215)
      - Aggiornamento online EMA su Delta_incentivo / Delta_energia_condivisa quando Delta_cond >= 200 kWh
      - Reset automatico a tick == 0 (o cambio match_id).
    """
    _verifica_reset_manche(obs)
    prezzo_mwh = _media_forecast_prezzi(obs)
    prior = clamp(0.237 - 0.00036 * prezzo_mwh, 0.135, 0.215)

    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    inc_ytd = max(0.0, safe_float(ytd.get("incentivo_maturato"), 0.0))
    cond_ytd = max(0.0, safe_float(ytd.get("energia_condivisa_kwh"), 0.0))
    tick = max(0, safe_int(obs.get("tick"), 0))

    ema = _TARIFFA_STATE["ema"]
    if ema is None:
        # Se stiamo riprendendo/replayando da un tick intermedio con dati YTD gia' presenti, inizializza da YTD
        if cond_ytd >= 200.0 and inc_ytd > 10.0:
            ema = clamp(inc_ytd / cond_ytd, 0.125, 0.240)
        else:
            ema = prior
        if update_state:
            _TARIFFA_STATE["ema"] = ema
            _TARIFFA_STATE["prev_inc"] = inc_ytd
            _TARIFFA_STATE["prev_cond"] = cond_ytd
            _TARIFFA_STATE["last_tick"] = float(tick)
        return round(ema, 4)

    # Aggiorna EMA al massimo una volta per tick, solo se Delta_cond >= 200 kWh
    if update_state and float(tick) != _TARIFFA_STATE["last_tick"]:
        prev_inc = float(_TARIFFA_STATE["prev_inc"] or 0.0)
        prev_cond = float(_TARIFFA_STATE["prev_cond"] or 0.0)
        d_inc = inc_ytd - prev_inc
        d_cond = cond_ytd - prev_cond
        if d_cond >= 200.0 and d_inc > 0.0:
            realizzata = clamp(d_inc / d_cond, 0.125, 0.240)
            alpha = 0.35
            ema = alpha * realizzata + (1.0 - alpha) * ema
            _TARIFFA_STATE["ema"] = ema
            _TARIFFA_STATE["prev_inc"] = inc_ytd
            _TARIFFA_STATE["prev_cond"] = cond_ytd
        elif cond_ytd < prev_cond:
            # Nuova manche con tick > 0 (es. replay isolato)
            _TARIFFA_STATE["prev_inc"] = inc_ytd
            _TARIFFA_STATE["prev_cond"] = cond_ytd
            if cond_ytd >= 200.0 and inc_ytd > 10.0:
                ema = clamp(inc_ytd / cond_ytd, 0.125, 0.240)
                _TARIFFA_STATE["ema"] = ema
        _TARIFFA_STATE["last_tick"] = float(tick)

    # Lieve modulazione rispetto alla variazione del prezzo di questo turno
    return round(clamp(0.85 * ema + 0.15 * prior, 0.130, 0.235), 4)


def _salva_log_turno(obs: dict, decision: dict, diag: dict, tempi_ms: dict | None = None) -> None:
    if MATCH_LOGGER is not None:
        MATCH_LOGGER.log_turn(obs=obs, decision=decision, diag=diag, tempi_ms=tempi_ms)


# ==============================================================================
# 1. Pulizia dati per-membro (mediana 'ok' + Wh/kWh) e profilo energetico CER
# ==============================================================================

def _forecast_solare_fasce(obs: dict) -> tuple[list[float], int, bool]:
    """Estrae la somma di indice_solare per le 6 fasce orarie (0..5) su tutti i giorni del turno ENTRANTE.
    Usa solo valori numerici finiti in [0.0, 2.0] da obs['forecast']['indice_solare']."""
    fc = obs.get("forecast") if isinstance(obs.get("forecast"), dict) else {}
    sol = fc.get("indice_solare")
    fc_fasce = [0.0] * 6
    n_giorni = 0
    if isinstance(sol, list):
        for day in sol:
            if isinstance(day, list) and len(day) >= 24:
                n_giorni += 1
                for h in range(24):
                    v = safe_float(day[h], -1.0)
                    if 0.0 <= v <= 2.0:
                        fc_fasce[h // 4] += v
    giorni_decl = safe_int(fc.get("giorni"), n_giorni if n_giorni > 0 else 25)
    giorni = int(clamp(float(giorni_decl if giorni_decl > 0 else 25), 1.0, 60.0))
    return fc_fasce, giorni, (n_giorni > 0 and sum(fc_fasce) > 0.1)


def analizza_profilo_cer(obs: dict, update_forecast_state: bool = False) -> dict:
    """Pulisce last_tick_kwh per ogni membro (mediana 'ok' + Wh/kWh) e integra il forecast solare
    del turno entrante (Lacuna 2: zero ritardo stagionale sul listino!)."""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    members = cer.get("members") if isinstance(cer.get("members"), list) else []
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    tick = max(0, safe_int(obs.get("tick"), 0))

    imm_fasce = [0.0] * 6
    pre_fasce = [0.0] * 6
    imm_imp_tot = 0.0
    pre_imp_tot = 0.0
    n_non_impresa = 0
    n_impresa = 0
    tot_kwp = 0.0
    tot_battery = 0.0
    tot_cons_est_annuo = 0.0
    tot_cons_est_imp = 0.0
    righe_valide = 0
    righe_convertite_wh = 0
    righe_scartate = 0

    for m in members:
        if not isinstance(m, dict):
            continue
        cat = str(m.get("category") or "non_impresa")
        is_imp = (cat == "impresa")
        if is_imp:
            n_impresa += 1
        else:
            n_non_impresa += 1

        kwp = max(0.0, safe_float(m.get("kwp"), 0.0))
        batt = max(0.0, safe_float(m.get("battery_kwh"), 0.0))
        tot_kwp += kwp
        tot_battery += batt
        c_est = _stima_consumo_candidato(m)
        tot_cons_est_annuo += c_est
        if is_imp:
            tot_cons_est_imp += c_est

        # Tetti fisici plausibili per singola ora
        max_imm_h = max(kwp * 1.35, batt * 0.70, 6.0 if cat != "impresa" else 140.0)
        max_pre_h = 30.0 if cat != "impresa" else 350.0
        soglia_min_imm = max(3.0, kwp * 1.1) if cat != "impresa" else max(15.0, kwp * 1.1)
        soglia_min_pre = 5.0 if cat != "impresa" else 40.0

        ltk = m.get("last_tick_kwh")
        if not isinstance(ltk, dict):
            continue
        serie = ltk.get("serie")
        if not isinstance(serie, list):
            continue

        # Passo 1 (Sezione 3.6): calcola mediana delle letture positive con qualita == 'ok'
        ok_pos_imm: list[float] = []
        ok_pos_pre: list[float] = []
        for row in serie:
            if not isinstance(row, (list, tuple)) or len(row) < 4:
                continue
            if str(row[3] or "").strip().lower() != "ok":
                continue
            iv = safe_float(row[1], -1.0)
            pv = safe_float(row[2], -1.0)
            if 0.0 < iv <= max_imm_h:
                ok_pos_imm.append(iv)
            if 0.0 < pv <= max_pre_h:
                ok_pos_pre.append(pv)

        med_imm = statistics.median(ok_pos_imm) if ok_pos_imm else 0.0
        med_pre = statistics.median(ok_pos_pre) if ok_pos_pre else 0.0
        anom_imm_thr = max(50.0 * med_imm, soglia_min_imm)
        anom_pre_thr = max(50.0 * med_pre, soglia_min_pre)

        # Passo 2: deduplica per ora, gestisci anomalie Wh->kWh o scarta
        ore_viste: set[int] = set()
        for row in serie:
            if not isinstance(row, (list, tuple)) or len(row) < 3:
                righe_scartate += 1
                continue
            ora = safe_int(row[0], -1)
            if ora < 0 or ora in ore_viste:
                righe_scartate += 1
                continue
            imm = safe_float(row[1], -1.0)
            pre = safe_float(row[2], -1.0)
            if imm < 0.0 or pre < 0.0:
                righe_scartate += 1
                continue

            # Controllo anomalia immissione (> max(50*med_imm, soglia_min) oppure > max_imm_h)
            if imm > anom_imm_thr or imm > max_imm_h:
                imm_conv = imm / 1000.0
                plaus_hi = min(max_imm_h, max(25.0 * med_imm, soglia_min_imm)) if med_imm > 0 else max_imm_h
                if 0.0 <= imm_conv <= plaus_hi:
                    imm = imm_conv
                    righe_convertite_wh += 1
                else:
                    righe_scartate += 1
                    continue

            # Controllo anomalia prelievo (> max(50*med_pre, soglia_min) oppure > max_pre_h)
            if pre > anom_pre_thr or pre > max_pre_h:
                pre_conv = pre / 1000.0
                plaus_hi = min(max_pre_h, max(25.0 * med_pre, soglia_min_pre)) if med_pre > 0 else max_pre_h
                if 0.0 <= pre_conv <= plaus_hi:
                    pre = pre_conv
                    righe_convertite_wh += 1
                else:
                    righe_scartate += 1
                    continue

            ore_viste.add(ora)
            fascia = (ora % 24) // 4
            imm_fasce[fascia] += imm
            pre_fasce[fascia] += pre
            if is_imp:
                imm_imp_tot += imm
                pre_imp_tot += pre
            righe_valide += 1

    shared_fasce = [min(imm_fasce[i], pre_fasce[i]) for i in range(6)]
    tot_imm = sum(imm_fasce)
    tot_pre = sum(pre_fasce)
    tot_shared = sum(shared_fasce)

    has_series = (tot_imm + tot_pre) > 10.0
    if has_series:
        s_fasce = [
            round((imm_fasce[i] - pre_fasce[i]) / max(imm_fasce[i] + pre_fasce[i], 1.0), 3)
            for i in range(6)
        ]
        eff_imm_fasce = [
            round((shared_fasce[i] / imm_fasce[i]) if imm_fasce[i] > 1e-3 else 0.50, 3)
            for i in range(6)
        ]
        eff_pre_fasce = [
            round((shared_fasce[i] / pre_fasce[i]) if pre_fasce[i] > 1e-3 else 0.50, 3)
            for i in range(6)
        ]
    else:
        s_fasce = [-0.9, -0.7, 0.25, 0.35, -0.20, -0.85]
        eff_imm_fasce = [0.50, 0.70, 0.55, 0.45, 0.65, 0.90]
        eff_pre_fasce = [0.05, 0.15, 0.80, 0.85, 0.55, 0.15]

    day_imm = imm_fasce[2] + imm_fasce[3] + imm_fasce[4]
    day_pre = pre_fasce[2] + pre_fasce[3] + pre_fasce[4]
    if day_imm + day_pre > 1e-3:
        s_day = round((day_imm - day_pre) / (day_imm + day_pre), 3)
        day_ratio = day_imm / max(day_pre, 1e-3)
    else:
        s_day = 0.25
        day_ratio = 1.35

    eve_imm = imm_fasce[4] + imm_fasce[5]
    eve_pre = pre_fasce[4] + pre_fasce[5]
    s_eve = round((eve_imm - eve_pre) / max(eve_imm + eve_pre, 1.0), 3) if (eve_imm + eve_pre) > 1e-3 else -0.50

    # --- PROIEZIONE FORWARD-LOOKING SUL TURNO ENTRANTE (Lacuna 2: ZERO ritardo stagionale!) ---
    fc_sol_fasce, giorni_turno, has_fc_sol = _forecast_solare_fasce(obs)
    fc_sol_sum = sum(fc_sol_fasce)
    prev_fc_sum = _FORECAST_STATE.get("prev_fc_sol_sum")
    prev_giorni = int(_FORECAST_STATE.get("prev_giorni") or 25)
    f_net_imm = float(_FORECAST_STATE.get("f_net_imm_ema") or 0.58)

    # Calibra online il rapporto immissione_reale / (kWp * indice_solare) dal turno appena concluso
    if has_series and prev_fc_sum is not None and prev_fc_sum > 2.0 and tot_kwp > 10.0:
        f_obs = clamp(tot_imm / max(tot_kwp * prev_fc_sum, 1.0), 0.32, 0.88)
        if update_forecast_state and tick != _FORECAST_STATE["last_tick"]:
            f_net_imm = 0.40 * f_obs + 0.60 * f_net_imm
            _FORECAST_STATE["f_net_imm_ema"] = f_net_imm
        else:
            f_net_imm = 0.30 * f_obs + 0.70 * f_net_imm

    if prev_fc_sum is not None and prev_fc_sum > 2.0 and has_fc_sol:
        fc_sol_ratio = clamp(fc_sol_sum / prev_fc_sum, 0.22, 3.50)
    else:
        fc_sol_ratio = 1.0

    # Stima prelievo del turno entrante (scalato sui giorni reali, es. 15g al tick 14 vs 25g!)
    giorni_scale = clamp(giorni_turno / max(float(prev_giorni), 1.0), 0.35, 1.60)
    if has_series:
        proj_pre_fasce = [pre_fasce[i] * giorni_scale for i in range(6)]
    else:
        # Tick 0: stima dal consumo annuo stimato dei membri correnti
        cons_turno = max(tot_cons_est_annuo * (giorni_turno / 365.0), len(members) * 280.0)
        pesi_pre = (0.09, 0.12, 0.21, 0.22, 0.21, 0.15)
        proj_pre_fasce = [cons_turno * pesi_pre[i] for i in range(6)]

    # Stima immissione del turno entrante da kWp * forecast['indice_solare'] + scarica batterie serale
    if has_fc_sol and tot_kwp > 1.0:
        proj_imm_fasce = [tot_kwp * fc_sol_fasce[i] * f_net_imm for i in range(6)]
        # Aggiungi contributo batterie in 16-24 e 04-08 se osservato o stimato
        if has_series:
            proj_imm_fasce[5] = max(proj_imm_fasce[5], imm_fasce[5] * giorni_scale * clamp(fc_sol_ratio, 0.45, 1.40))
            proj_imm_fasce[1] = max(proj_imm_fasce[1], imm_fasce[1] * giorni_scale * clamp(fc_sol_ratio, 0.45, 1.40))
        elif tot_battery > 1.0:
            proj_imm_fasce[5] += tot_battery * 0.55 * giorni_turno
    elif has_series:
        proj_imm_fasce = [imm_fasce[i] * giorni_scale for i in range(6)]
    else:
        proj_imm_fasce = [proj_pre_fasce[i] * (0.0 if i == 0 else (0.15 if i == 1 else (1.1 if i in (2, 3, 4) else 0.12))) for i in range(6)]

    proj_shared_fasce = [min(proj_imm_fasce[i], proj_pre_fasce[i]) for i in range(6)]
    proj_eff_imm = [
        round((proj_shared_fasce[i] / proj_imm_fasce[i]) if proj_imm_fasce[i] > 1.0 else eff_imm_fasce[i], 3)
        for i in range(6)
    ]
    proj_eff_pre = [
        round((proj_shared_fasce[i] / proj_pre_fasce[i]) if proj_pre_fasce[i] > 1.0 else eff_pre_fasce[i], 3)
        for i in range(6)
    ]
    proj_day_imm = proj_imm_fasce[2] + proj_imm_fasce[3] + proj_imm_fasce[4]
    proj_day_pre = proj_pre_fasce[2] + proj_pre_fasce[3] + proj_pre_fasce[4]
    if has_fc_sol and proj_day_pre > 10.0:
        proj_day_ratio = clamp(proj_day_imm / proj_day_pre, 0.02, 20.0)
        # Blend 75% forecast entrante + 25% turno passato (100% forecast a tick 0!)
        eff_day_ratio = proj_day_ratio if not has_series else (0.25 * day_ratio + 0.75 * proj_day_ratio)
        eff_imm_use = [round(0.30 * eff_imm_fasce[i] + 0.70 * proj_eff_imm[i], 3) for i in range(6)] if has_series else proj_eff_imm
        eff_pre_use = [round(0.30 * eff_pre_fasce[i] + 0.70 * proj_eff_pre[i], 3) for i in range(6)] if has_series else proj_eff_pre
    else:
        proj_day_ratio = day_ratio
        eff_day_ratio = day_ratio
        eff_imm_use = eff_imm_fasce
        eff_pre_use = eff_pre_fasce

    if update_forecast_state and has_fc_sol and tick != _FORECAST_STATE["last_tick"]:
        _FORECAST_STATE["prev_fc_sol_sum"] = fc_sol_sum
        _FORECAST_STATE["prev_giorni"] = giorni_turno
        _FORECAST_STATE["last_tick"] = tick

    ytd_cond = safe_float(ytd.get("energia_condivisa_kwh"), 0.0)
    ytd_imm = safe_float(ytd.get("energia_immessa_kwh"), 0.0)
    if ytd_imm > 10.0:
        sharing_ratio = ytd_cond / ytd_imm
    elif tot_imm > 1e-3:
        sharing_ratio = tot_shared / tot_imm
    else:
        sharing_ratio = 0.25

    inc_mat = safe_float(ytd.get("incentivo_maturato"), 0.0)
    inc_pot = safe_float(ytd.get("incentivo_potenziale"), 0.0)
    inc_util = (inc_mat / inc_pot) if inc_pot > 10.0 else sharing_ratio

    quota_imm_imp = (imm_imp_tot / tot_imm) if tot_imm > 10.0 else (n_impresa / max(1, len(members)))
    quota_pre_imp = (pre_imp_tot / tot_pre) if tot_pre > 10.0 else (tot_cons_est_imp / max(1.0, tot_cons_est_annuo))

    return {
        "n_members": len(members),
        "n_non_impresa": n_non_impresa,
        "n_impresa": n_impresa,
        "tot_kwp": round(tot_kwp, 2),
        "tot_battery": round(tot_battery, 2),
        "imm_fasce": [round(x, 1) for x in imm_fasce],
        "pre_fasce": [round(x, 1) for x in pre_fasce],
        "shared_fasce": [round(x, 1) for x in shared_fasce],
        "proj_imm_fasce": [round(x, 1) for x in proj_imm_fasce],
        "proj_pre_fasce": [round(x, 1) for x in proj_pre_fasce],
        "proj_shared_fasce": [round(x, 1) for x in proj_shared_fasce],
        "eff_imm_fasce": eff_imm_use,
        "eff_pre_fasce": eff_pre_use,
        "past_eff_imm_fasce": eff_imm_fasce,
        "past_eff_pre_fasce": eff_pre_fasce,
        "proj_eff_imm_fasce": proj_eff_imm,
        "proj_eff_pre_fasce": proj_eff_pre,
        "s_fasce": s_fasce,
        "s_day": s_day,
        "s_eve": s_eve,
        "tot_imm": round(tot_imm, 1),
        "tot_pre": round(tot_pre, 1),
        "tot_shared": round(tot_shared, 1),
        "day_ratio": round(day_ratio, 3),
        "proj_day_ratio": round(proj_day_ratio, 3),
        "eff_day_ratio": round(eff_day_ratio, 3),
        "fc_sol_sum": round(fc_sol_sum, 1),
        "fc_sol_ratio": round(fc_sol_ratio, 3),
        "giorni_turno": giorni_turno,
        "quota_imm_imp": round(clamp(quota_imm_imp, 0.0, 1.0), 3),
        "quota_pre_imp": round(clamp(quota_pre_imp, 0.0, 1.0), 3),
        "sharing_ratio": round(sharing_ratio, 3),
        "inc_util": round(inc_util, 3),
        "righe_valide": righe_valide,
        "righe_convertite_wh": righe_convertite_wh,
        "righe_scartate": righe_scartate,
    }


# ==============================================================================
# 2. Analisi competitor (esclude nostra CER + mediana mobile 3 turni del p75)
# ==============================================================================

def analizza_competitor(obs: dict, lim: dict, update_history: bool = True) -> dict:
    """Esclude sempre obs['cer']['id'] e stabilizza perm_p75 e listini peer via mediana mobile 3 turni."""
    _verifica_reset_manche(obs)
    max_list = lim["listino_max_eur_kwh"]
    max_perm = lim["permanenza_max_eur_mese"]
    our_id = (obs.get("cer") or {}).get("id") if isinstance(obs.get("cer"), dict) else None
    cers = ((obs.get("market") or {}).get("cers") or []) if isinstance(obs.get("market"), dict) else []

    imm_active = {cat: [[] for _ in range(6)] for cat in CATEGORIE}
    pre_active = {cat: [[] for _ in range(6)] for cat in CATEGORIE}
    perm_active = {cat: [] for cat in CATEGORIE}
    our_fiducia = 0.50
    our_rep_soc = 0.0
    n_attivi = 0
    top_peer_members = 0

    for other in cers:
        if not isinstance(other, dict):
            continue
        oid = other.get("id") or other.get("cer_id")
        if our_id is not None and oid == our_id:
            our_fiducia = clamp(safe_float(other.get("fiducia"), 0.50), 0.0, 1.0)
            our_rep_soc = clamp(safe_float(other.get("reputazione_sociale"), 0.0), 0.0, 1.0)
            continue

        top_peer_members = max(top_peer_members, max(0, safe_int(other.get("members", other.get("members_approx")), 0)))

        lst = other.get("listino")
        perm = other.get("permanenza")
        max_offerta = 0.0
        if isinstance(lst, dict):
            for cat in CATEGORIE:
                cd = lst.get(cat)
                if isinstance(cd, dict):
                    for side in ("immissione", "prelievo"):
                        arr = cd.get(side)
                        if isinstance(arr, list):
                            for v in arr:
                                max_offerta = max(max_offerta, safe_float(v, 0.0))
        if isinstance(perm, dict):
            max_offerta = max(
                max_offerta,
                safe_float(perm.get("non_impresa_eur_mese"), 0.0),
                safe_float(perm.get("impresa_eur_mese"), 0.0),
            )
        if max_offerta <= 0.001:
            continue

        n_attivi += 1
        if isinstance(lst, dict):
            for cat in CATEGORIE:
                cd = lst.get(cat)
                if not isinstance(cd, dict):
                    continue
                for side, bucket in (("immissione", imm_active), ("prelievo", pre_active)):
                    arr = cd.get(side)
                    if isinstance(arr, list) and len(arr) == 6:
                        for i, v in enumerate(arr):
                            x = safe_float(v, -1.0)
                            if 0.0 <= x <= max_list:
                                bucket[cat][i].append(x)
        if isinstance(perm, dict):
            for cat, key in (("non_impresa", "non_impresa_eur_mese"), ("impresa", "impresa_eur_mese")):
                x = safe_float(perm.get(key), -1.0)
                if 0.0 <= x <= max_perm:
                    perm_active[cat].append(x)

    # Stabilizzazione mediante mediana mobile degli ultimi 3 turni (Sezione 2.4)
    # + metriche di competitivita' reale dei rivali (per NON sovrapagare premi quando i rivali sono deboli!)
    imm_p75: dict[str, list[float | None]] = {cat: [None] * 6 for cat in CATEGORIE}
    pre_p75: dict[str, list[float | None]] = {cat: [None] * 6 for cat in CATEGORIE}
    imm_max: dict[str, list[float]] = {cat: [0.0] * 6 for cat in CATEGORIE}
    pre_max: dict[str, list[float]] = {cat: [0.0] * 6 for cat in CATEGORIE}
    perm_p75: dict[str, float | None] = {cat: None for cat in CATEGORIE}

    for cat in CATEGORIE:
        for i in range(6):
            if imm_active[cat][i]:
                imm_max[cat][i] = round(max(imm_active[cat][i]), 4)
            if pre_active[cat][i]:
                pre_max[cat][i] = round(max(pre_active[cat][i]), 4)

            cur_i = percentile(imm_active[cat][i], 0.75)
            if cur_i is not None and update_history:
                _PEER_HIST_IMM[cat][i].append(cur_i)
            hist_i = list(_PEER_HIST_IMM[cat][i])
            if hist_i:
                imm_p75[cat][i] = round(statistics.median(hist_i), 4)
            elif cur_i is not None:
                imm_p75[cat][i] = round(cur_i, 4)

            cur_p = percentile(pre_active[cat][i], 0.75)
            if cur_p is not None and update_history:
                _PEER_HIST_PRE[cat][i].append(cur_p)
            hist_p = list(_PEER_HIST_PRE[cat][i])
            if hist_p:
                pre_p75[cat][i] = round(statistics.median(hist_p), 4)
            elif cur_p is not None:
                pre_p75[cat][i] = round(cur_p, 4)

        cur_perm = percentile(perm_active[cat], 0.75)
        if cur_perm is not None and update_history:
            _PEER_HIST_PERM[cat].append(cur_perm)
        hist_perm = list(_PEER_HIST_PERM[cat])
        if hist_perm:
            perm_p75[cat] = round(statistics.median(hist_perm), 3)
        elif cur_perm is not None:
            perm_p75[cat] = round(cur_perm, 3)

    # Conta quanti rivali offrono davvero premi competitivi su prelievo diurno (>=0.015) o immissione (>=0.030)
    n_comp_pre = sum(1 for v in pre_active["non_impresa"][3] if v >= 0.015)
    n_comp_imm = sum(1 for v in imm_active["non_impresa"][4] if v >= 0.030)
    p75_pre_vals = [x for x in pre_p75["non_impresa"][2:5] if isinstance(x, (int, float))]
    p75_imm_vals = [x for x in imm_p75["non_impresa"][2:6] if isinstance(x, (int, float))]
    comp_pre_avg = round(sum(p75_pre_vals) / len(p75_pre_vals), 4) if p75_pre_vals else 0.0
    comp_imm_avg = round(sum(p75_imm_vals) / len(p75_imm_vals), 4) if p75_imm_vals else 0.0

    return {
        "n_peers": max(0, len(cers) - (1 if our_id is not None else 0)),
        "n_attivi": n_attivi,
        "n_comp_pre": n_comp_pre,
        "n_comp_imm": n_comp_imm,
        "comp_pre_avg": comp_pre_avg,
        "comp_imm_avg": comp_imm_avg,
        "top_peer_members": top_peer_members,
        "our_fiducia": round(our_fiducia, 3),
        "our_rep_soc": round(our_rep_soc, 3),
        "imm_p75": imm_p75,
        "pre_p75": pre_p75,
        "imm_max": imm_max,
        "pre_max": pre_max,
        "perm_p75": perm_p75,
    }


def _media_forecast_prezzi(obs: dict) -> float:
    fc = obs.get("forecast") if isinstance(obs.get("forecast"), dict) else {}
    prezzi = fc.get("prezzi_eur_mwh")
    vals: list[float] = []
    if isinstance(prezzi, list):
        for elem in prezzi:
            if isinstance(elem, list):
                for x in elem:
                    v = safe_float(x, -1.0)
                    if 0.0 <= v <= 1000.0:
                        vals.append(v)
            else:
                v = safe_float(elem, -1.0)
                if 0.0 <= v <= 1000.0:
                    vals.append(v)
    return (sum(vals) / len(vals)) if vals else 120.0


def _media_forecast_solare(obs: dict) -> float:
    fc = obs.get("forecast") if isinstance(obs.get("forecast"), dict) else {}
    sol = fc.get("indice_solare")
    vals: list[float] = []
    if isinstance(sol, list):
        for elem in sol:
            if isinstance(elem, list):
                for x in elem:
                    v = safe_float(x, -1.0)
                    if 0.0 <= v <= 2.0:
                        vals.append(v)
            else:
                v = safe_float(elem, -1.0)
                if 0.0 <= v <= 2.0:
                    vals.append(v)
    return (sum(vals) / len(vals)) if vals else 0.14


# ==============================================================================
# 3. Controllo tetto imprese (pagato_imprese reale) & Listino marginale 6 fasce
# ==============================================================================

def calcola_freno_imprese(obs: dict, sharing_ratio: float) -> tuple[bool, float]:
    """Usa il campo reale ytd['pagato_imprese'] per rispettare la soglia 55% e il tetto imprese.
    Nell'ultimo log pagato_imprese era salito al 36.9% dell'incentivo: freniamo dolcemente gia' dal 24%."""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    inc_ytd = max(0.0, safe_float(ytd.get("incentivo_maturato"), 0.0))
    pagato_imp = max(0.0, safe_float(ytd.get("pagato_imprese"), 0.0))

    soglia_imp = 0.32 * max(inc_ytd, 1000.0)
    ratio_cap = pagato_imp / max(soglia_imp, 1.0)

    imp_safe = (sharing_ratio < 0.50) and (pagato_imp < soglia_imp)
    if sharing_ratio >= 0.54 or ratio_cap >= 1.05:
        return False, 0.18

    brake_sh = 1.0 if sharing_ratio < 0.46 else clamp(1.0 - (sharing_ratio - 0.46) / 0.10, 0.25, 1.0)
    brake_pag = 1.0 if ratio_cap < 0.72 else clamp(1.0 - (ratio_cap - 0.72) / 0.38, 0.22, 1.0)
    return imp_safe, round(min(brake_sh, brake_pag), 3)


def _lerp(a: float, b: float, w: float) -> float:
    return a + (b - a) * clamp(w, 0.0, 1.0)


def calcola_listino_e_permanenza(
    obs: dict,
    profilo: dict,
    peers: dict,
    lim: dict,
    cassa_netta: float,
    margine_fido: float,
    tariffa: float,
) -> tuple[dict, dict]:
    """Listino dinamico basato sull'efficienza marginale per fascia (Sezioni 3.1, 3.2, 3.3):
      - Interpolazione continua tra deficit (day_ratio < 0.7) e surplus (day_ratio > 1.8)
      - In surplus solare: taglia l'immissione centrale non condivisa (12-16: 0.005-0.012),
        spinge forte il prelievo 8-20 (12-16: 0.055-0.085; 8-12 & 16-20: 0.040-0.065) e
        premia scarica batterie in 20-24 (0.075-0.105) e alba 04-08 (0.030-0.050).
      - In deficit solare: spinge immissione 8-24 (0.055-0.095), riduce prelievo (0.008-0.018).
      - Imprese: 75-90% del prelievo NI in 8-20 finche' imp_safe, con freno progressivo.
      - Permanenza: partenza sostenibile (0.60 NI / 0.45 impresa), ratchet anti-taglio.
    """
    max_list = lim["listino_max_eur_kwh"]
    max_perm = lim["permanenza_max_eur_mese"]
    fido = lim["fido_eur"]
    tick = max(0, safe_int(obs.get("tick"), 0))
    fase, _ = fase_manche(obs)
    stagione, _, sol_mult = calcola_stagione(obs)

    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    last_t = cer.get("last_tick") if isinstance(cer.get("last_tick"), dict) else {}
    _, _, _, n_usc_off = conta_entrati_usciti(last_t)

    # Freno cassa (obiettivo cassa >= 0 EUR)
    emergenza_fin = (margine_fido < max(1500.0, fido * 0.25)) or (cassa_netta < -2500.0)
    if emergenza_fin:
        cash_mult = 0.78
    elif cassa_netta < 0.0:
        cash_mult = 0.90
    else:
        cash_mult = 1.0

    def_boost = 1.06 if n_usc_off >= 8 else (1.03 if n_usc_off >= 4 else 1.0)

    # Usa eff_day_ratio (75% forecast entrante + 25% passato -> ZERO ritardo stagionale, Lacuna 2!)
    day_ratio = profilo.get("eff_day_ratio", profilo["day_ratio"])
    eff_imm = profilo["eff_imm_fasce"]
    eff_pre = profilo["eff_pre_fasce"]
    sharing_ratio = profilo["sharing_ratio"]
    imp_safe, imp_brake = calcola_freno_imprese(obs, sharing_ratio)

    # Peso continuo w_surp in [0.0 (deficit <= 0.7), 1.0 (surplus >= 1.8)]
    # Con forecast gia' integrato in eff_day_ratio serve solo un leggero bias stagionale
    stag_shift = 0.04 if stagione in ("primavera", "estate") else (-0.08 if stagione == "inverno" else -0.04)
    w_surp = clamp((day_ratio - 0.7) / (1.8 - 0.7) + stag_shift, 0.0, 1.0)

    # Scala proporzionale rispetto a tariffa di riferimento 0.185 EUR/kWh
    t_scale = clamp(tariffa / 0.185, 0.75, 1.18)

    # --- Profilo SURPLUS (eff_day_ratio > 1.8) ---
    # Ottimizzato su cassa reale (acconto 80%!) e condivisione:
    # * Immissione 12-16 minima (0.005-0.009); 8-12 e 16-20 proporzionali a eff_imm
    # * Prelievo 12-16 (0.040-0.056); 8-12 & 16-20 (0.026-0.042) -> calibrato poi sui competitor reali!
    # * Immissione 20-24 alta (0.072-0.095, scarica batterie 100% condivisa); 04-08 (0.028-0.042)
    surp_imm = [
        0.0,
        clamp(0.032 * t_scale * (0.85 + 0.25 * eff_imm[1]), 0.026, 0.042),
        clamp(0.007 + 0.020 * eff_imm[2] * t_scale, 0.007, 0.028),
        clamp((0.005 + 0.005 * eff_imm[3]) * t_scale, 0.005, 0.009),
        clamp(0.010 + 0.024 * eff_imm[4] * t_scale, 0.010, 0.034),
        clamp(0.080 * t_scale * (0.90 + 0.15 * eff_imm[5]), 0.070, 0.094),
    ]
    surp_pre = [
        0.0,
        0.0,
        clamp(0.032 * t_scale * (0.88 + 0.22 * eff_pre[2]), 0.026, 0.042),
        clamp(0.046 * t_scale * (0.88 + 0.22 * eff_pre[3]), 0.038, 0.056),
        clamp(0.030 * t_scale * (0.85 + 0.22 * eff_pre[4]) * clamp(sol_mult, 0.85, 1.12), 0.024, 0.042),
        0.0,
    ]

    # --- Profilo DEFICIT (eff_day_ratio < 0.7 — autunno/inverno anticipato dal forecast!) ---
    # * Prelievo quasi a zero (0.003-0.008 EUR/kWh -> stop emorragia premi invernali!)
    # * Immissione FORTE (0.068-0.105 EUR/kWh su 8-24): kWh immessi pochi ma 100% condivisi!
    def_imm = [
        0.0,
        clamp(0.034 * t_scale, 0.028, 0.045),
        clamp(0.076 * t_scale, 0.062, 0.098),
        clamp(0.082 * t_scale, 0.066, 0.102),
        clamp(0.088 * t_scale, 0.072, 0.105),
        clamp(0.092 * t_scale, 0.075, 0.108),
    ]
    def_pre = [
        0.0,
        0.0,
        clamp(0.004 * t_scale, 0.002, 0.007),
        clamp(0.006 * t_scale, 0.003, 0.009),
        clamp(0.004 * t_scale, 0.002, 0.006),
        0.0,
    ]

    # Interpolazione continua tra deficit (w_surp=0) e surplus (w_surp=1)
    ni_imm = [_lerp(def_imm[i], surp_imm[i], w_surp) * cash_mult * def_boost for i in range(6)]
    ni_pre = [_lerp(def_pre[i], surp_pre[i], w_surp) * cash_mult * def_boost for i in range(6)]

    # Micro-prelievo condizionato in 04-08 / 20-24 solo se alta efficienza di condivisione reale
    if eff_pre[1] > 0.35 and profilo["proj_imm_fasce"][1] > 10.0:
        ni_pre[1] = min(0.005, ni_pre[3] * 0.15)
    if eff_pre[5] > 0.35 and profilo["proj_imm_fasce"][5] > 10.0:
        ni_pre[5] = min(0.005, ni_pre[3] * 0.15)

    # --- CALIBRAZIONE COMPETITOR-AWARE (NON sovrapagare quando i rivali NON sono competitivi!) ---
    p75_ni_imm = peers["imm_p75"]["non_impresa"]
    p75_ni_pre = peers["pre_p75"]["non_impresa"]
    max_ni_imm = (peers.get("imm_max") or {}).get("non_impresa", [0.0] * 6)
    max_ni_pre = (peers.get("pre_max") or {}).get("non_impresa", [0.0] * 6)
    n_attivi = peers.get("n_attivi", 0)

    for f in (2, 3, 4, 5):
        p75_v = p75_ni_imm[f] if isinstance(p75_ni_imm[f], (int, float)) else 0.0
        pmax_v = safe_float(max_ni_imm[f], 0.0) if f < len(max_ni_imm) else 0.0
        if f == 3 and w_surp > 0.78:
            continue
        cap_i = min(tariffa * (0.58 if w_surp < 0.25 else 0.46), 0.108 if w_surp < 0.25 else 0.094)
        if n_attivi >= 1 and (p75_v > 0.0 or pmax_v > 0.0):
            # Se un rivale spinge forte (es. cer_02 a 0.117 in inverno) difenditi entro cap_i;
            # se TUTTI i rivali sono bassi, non sprecare margini!
            comp_ref = max(p75_v * 1.05 + 0.006, pmax_v * 0.96 + 0.004)
            floor_i = (0.048 if w_surp < 0.25 else (0.052 if f == 5 else 0.010))
            if pmax_v < ni_imm[f] * 0.65 and n_usc_off < 4:
                # Rivali deboli su questa fascia: risparmia margine restando nettamente leader!
                target_low = clamp(max(comp_ref, floor_i), floor_i, cap_i)
                ni_imm[f] = 0.45 * ni_imm[f] + 0.55 * target_low
            else:
                target = clamp(min(max(p75_v, pmax_v * 0.92), cap_i), floor_i, cap_i)
                w_peer = 0.20 if (w_surp > 0.65 and f in (2, 3)) else 0.35
                ni_imm[f] = (1.0 - w_peer) * ni_imm[f] + w_peer * target

    for f in (2, 3, 4):
        if w_surp < 0.25:
            # In deficit MAI inseguire prelievi alti!
            continue
        p75_v = p75_ni_pre[f] if isinstance(p75_ni_pre[f], (int, float)) else 0.0
        pmax_v = safe_float(max_ni_pre[f], 0.0) if f < len(max_ni_pre) else 0.0
        cap_p = min(tariffa * 0.32, 0.056 if f == 3 else 0.044)
        floor_p = 0.024 if f == 3 else 0.016
        if n_attivi >= 1:
            # Se i rivali NON sono competitivi sul prelievo (es. 0.0 su 8-12/16-20 e 0.045 solo su 12-16),
            # basta battere nettamente p75/pmax (+0.008..+0.012) invece di bruciare 0.060+!
            comp_anchor = clamp(max(p75_v + 0.012, pmax_v * 1.04 + 0.004), floor_p, cap_p)
            if comp_anchor < ni_pre[f] and n_usc_off < 4:
                ni_pre[f] = 0.38 * ni_pre[f] + 0.62 * comp_anchor
            elif p75_v > 0.0:
                target = clamp(p75_v * 1.04, floor_p, cap_p)
                ni_pre[f] = 0.72 * ni_pre[f] + 0.28 * target

    # --- LACUNA 1 FIX: VINCOLO MARGINE DI CASSA SU ACCONTO (80%!) ---
    # Durante l'anno incassiamo solo l'80% di acconto! Lasciando <= 56% della tariffa in premi
    # (<= 60% in difesa deficit invernale), manteniamo >= 20-24% di margine reale di cassa
    # per coprire gestione + permanenza + sociale minimo senza MAI andare in rosso!
    max_costo_cond = tariffa * (0.60 if w_surp < 0.25 else 0.56)
    for f in (1, 2, 3, 4, 5):
        if ni_imm[f] + ni_pre[f] <= 0.0:
            continue
        ei = max(eff_imm[f], 0.22)
        ep = max(eff_pre[f], 0.22)
        costo_eff = ni_imm[f] / ei + ni_pre[f] / ep
        if costo_eff > max_costo_cond:
            scale = max_costo_cond / costo_eff
            if w_surp > 0.65 and f in (2, 3, 4):
                ni_imm[f] *= max(0.35, scale * 0.75)
                costo_eff2 = ni_imm[f] / ei + ni_pre[f] / ep
                if costo_eff2 > max_costo_cond:
                    scale2 = max_costo_cond / costo_eff2
                    ni_imm[f] *= scale2
                    ni_pre[f] *= scale2
            elif w_surp < 0.25 and f in (2, 3, 4):
                # In deficit proteggi l'immissione (100% condivisa) e taglia il prelievo (non condiviso)!
                ni_pre[f] *= max(0.15, scale * 0.40)
                costo_eff2 = ni_imm[f] / ei + ni_pre[f] / ep
                if costo_eff2 > max_costo_cond:
                    scale2 = max_costo_cond / costo_eff2
                    ni_imm[f] *= scale2
                    ni_pre[f] *= scale2
            else:
                ni_imm[f] *= scale
                ni_pre[f] *= scale

    # --- B. LISTINO IMPRESA (competitivo 74% in surplus, taglio netto del prelievo in deficit!) ---
    pre_imp_ratio = 0.74 * imp_brake
    imm_imp_ratio = _lerp(0.66, 0.26, w_surp) * imp_brake

    imp_pre = [0.0] * 6
    imp_imm = [0.0] * 6
    for f in (2, 3, 4):
        imp_pre[f] = ni_pre[f] * pre_imp_ratio
    for f in (1, 2, 3, 4, 5):
        imp_imm[f] = ni_imm[f] * imm_imp_ratio

    # --- C. SMOOTHING INTELLIGENTE (guidato da w_surp PROSPETTICO -> ZERO ritardo autunnale!) ---
    prev_list = cer.get("listino")
    if tick > 0 and isinstance(prev_list, dict):
        drop_ni_imm = 0.88 if w_surp < 0.40 else 0.72
        drop_ni_pre = 0.82 if w_surp > 0.50 else 0.35  # scende subito appena il forecast annuncia autunno/inverno!
        drop_imp_imm = 0.85 if (w_surp < 0.40 and imp_safe) else 0.62
        drop_imp_pre = 0.80 if (w_surp > 0.50 and imp_safe) else 0.30
        for arr_new, cat_name, side_name, idxs, drop_f in (
            (ni_imm, "non_impresa", "immissione", (1, 2, 4, 5), drop_ni_imm),
            (ni_pre, "non_impresa", "prelievo", (2, 3, 4), drop_ni_pre),
            (imp_imm, "impresa", "immissione", (1, 2, 4, 5), drop_imp_imm),
            (imp_pre, "impresa", "prelievo", (2, 3, 4), drop_imp_pre),
        ):
            prev_cat = prev_list.get(cat_name)
            prev_arr = prev_cat.get(side_name) if isinstance(prev_cat, dict) else None
            if isinstance(prev_arr, list) and len(prev_arr) == 6:
                for i in idxs:
                    pv = safe_float(prev_arr[i], 0.0)
                    if pv > 0.005 and arr_new[i] < pv * drop_f:
                        arr_new[i] = pv * drop_f

    # --- D. PROTEZIONE PERMANENZA E FIDUCIA (Sezione 3.1) ---
    # Tick 0: livelli sostenibili (0.60 EUR non_impresa, 0.45 EUR impresa — MAI 1.45 EUR!)
    p75_perm_ni = peers["perm_p75"]["non_impresa"]
    p75_perm_imp = peers["perm_p75"]["impresa"]

    if tick == 0:
        target_perm_ni = 0.60
        target_perm_imp = 0.45
    else:
        target_perm_ni = 0.60
        if p75_perm_ni is not None and p75_perm_ni > 0:
            target_perm_ni = clamp(max(0.55, p75_perm_ni * 1.05), 0.55, 1.35)
        if n_usc_off >= 6 and cassa_netta > 400.0:
            target_perm_ni = min(1.40, target_perm_ni + 0.06)

        target_perm_imp = 0.45 if imp_safe else 0.40
        if imp_safe and p75_perm_imp is not None and p75_perm_imp > 0:
            target_perm_imp = clamp(p75_perm_imp, 0.40, 0.50)

        # Regola anti-taglio: confronti con obs['cer']['permanenza'].
        # Aumenti graduali consentiti; NESSUNA riduzione ordinaria; max -2% SOLO in emergenza finanziaria!
        prev_perm = cer.get("permanenza")
        if isinstance(prev_perm, dict):
            prev_ni = safe_float(prev_perm.get("non_impresa_eur_mese"), 0.0)
            prev_imp = safe_float(prev_perm.get("impresa_eur_mese"), 0.0)
            if prev_ni > 0:
                if emergenza_fin:
                    target_perm_ni = max(prev_ni * 0.98, min(target_perm_ni, prev_ni))
                else:
                    target_perm_ni = clamp(target_perm_ni, prev_ni, prev_ni + 0.08)
            if prev_imp > 0:
                if emergenza_fin or not imp_safe:
                    target_perm_imp = max(prev_imp * 0.98, min(target_perm_imp, prev_imp))
                else:
                    target_perm_imp = clamp(target_perm_imp, prev_imp, min(0.50, prev_imp + 0.05))

    listino = {
        "non_impresa": {
            "immissione": [r4(clamp(x, 0.0, max_list)) for x in ni_imm],
            "prelievo": [r4(clamp(x, 0.0, max_list)) for x in ni_pre],
        },
        "impresa": {
            "immissione": [r4(clamp(x, 0.0, max_list)) for x in imp_imm],
            "prelievo": [r4(clamp(x, 0.0, max_list)) for x in imp_pre],
        },
    }
    permanenza = {
        "non_impresa_eur_mese": r2(clamp(target_perm_ni, 0.0, max_perm)),
        "impresa_eur_mese": r2(clamp(target_perm_imp, 0.0, max_perm)),
    }
    return listino, permanenza


# ==============================================================================
# 4. Acquisizione con fattori empirici e verifica competitivita' imprese
# ==============================================================================

def _stima_consumo_candidato(c: dict) -> float:
    """Applica i fattori empirici di consumo (Sezione 3.4) alle stime dichiarate."""
    tipo = str(c.get("type") or "").strip().lower()
    fattore = FATTORI_CONSUMO_EMPIRICI.get(tipo, 0.65)
    raw = c.get("consumo_annuo_stimato_kwh")
    if raw is not None:
        v = safe_float(raw, -1.0)
        if v >= 0.0:
            return clamp(v, 0.0, 120000.0) * fattore
    if "piccola_industria" in tipo:
        return 45000.0 * fattore
    if "pmi" in tipo:
        return 18000.0 * fattore
    if "famiglia" in tipo:
        return 3500.0 * fattore
    return 1000.0 * fattore


def _punteggio_candidato(c: dict, profilo: dict, imp_safe: bool, imp_competitivo: bool) -> float:
    """Valuta esclusivamente caratteristiche quantitative (ignora 'nota' al 100%)."""
    kwp = clamp(safe_float(c.get("kwp"), 0.0), 0.0, 80.0)
    batt = clamp(safe_float(c.get("battery_kwh"), 0.0), 0.0, 50.0)
    cons_eff = _stima_consumo_candidato(c)
    flex = clamp(safe_float(c.get("quota_spostabile_stimata"), 0.08), 0.0, 0.50)
    tipo = str(c.get("type") or "").strip().lower()
    cat = str(c.get("category") or "").strip().lower()
    is_impresa = (cat == "impresa") or any(k in tipo for k in ("pmi", "industr", "impresa"))
    is_prod_puro = "produttore" in tipo or (kwp > 10.0 and cons_eff < 1500.0)

    # Lacuna 4: usa eff_day_ratio (prospettico) + sharing_ratio per spingere la condivisione al 50-55%!
    day_ratio = profilo.get("eff_day_ratio", profilo["day_ratio"])
    sharing_ratio = safe_float(profilo.get("sharing_ratio"), 0.35)
    need_consumers = (day_ratio > 1.05) or (sharing_ratio < 0.52 and day_ratio > 0.85)
    deficit = day_ratio < 0.72

    val_prod = math.sqrt(kwp) * 3.0 if kwp > 0 else 0.0
    val_cons = math.sqrt(cons_eff / 1000.0) * (3.2 + flex * 6.0) if cons_eff > 0 else 0.0
    val_batt = math.sqrt(batt) * 5.2 if batt > 0 else 0.0

    if need_consumers:
        # STOP assoluto a produttore_immissione_totale finche' abbiamo sole sprecato (condivisione < 52%!)
        if is_prod_puro:
            return 0.0
        score = 0.10 * val_prod + 2.55 * val_cons + 1.60 * val_batt
        if tipo == "pmi_consumatrice":
            score *= 1.65 if imp_safe else 0.35
        elif tipo == "famiglia_consumatrice":
            score *= 1.55
        elif tipo == "piccola_industria":
            score *= 1.25 if (imp_safe and imp_competitivo) else 0.35
        elif "prosumer" in tipo:
            # Penalizza prosumer senza batteria quando c'e' gia' eccesso di FV
            score *= 0.85 if batt >= 5.0 else 0.48
    elif deficit:
        score = 2.05 * val_prod + 0.30 * val_cons + 1.90 * val_batt
        if "prosumer" in tipo:
            score *= 1.45
        elif "produttore" in tipo:
            score *= 1.20 if (imp_safe and sharing_ratio >= 0.48) else (0.75 if imp_safe else 0.35)
        elif tipo == "famiglia_consumatrice":
            score *= 0.40
    else:
        score = 1.05 * val_prod + 1.50 * val_cons + 1.65 * val_batt
        if is_prod_puro and sharing_ratio < 0.50:
            score *= 0.30
        if tipo == "pmi_consumatrice" and imp_safe:
            score *= 1.35
        elif tipo == "famiglia_consumatrice":
            score *= 1.25
        elif tipo == "famiglia_prosumer":
            score *= 1.10

    if is_impresa and not imp_safe:
        score *= 0.35

    # PRIORITA' ALLE PERSONE LIBERE (cer_attuale is None):
    # Non devono abbandonare una CER esistente -> accettano piu' facilmente con bonus contenuti (+20 EUR ingresso!)
    if c.get("cer_attuale") is None:
        score *= 1.38
    return score


def analizza_persone_libere(obs: dict) -> dict:
    """Riepilogo 100% numerico/strutturato dei candidati liberi (cer_attuale is None) nel turno."""
    mkt = obs.get("market") if isinstance(obs.get("market"), dict) else {}
    cands = mkt.get("candidates") if isinstance(mkt.get("candidates"), list) else []
    tot_cands = 0
    n_liberi = 0
    liberi_cons = 0
    liberi_prod = 0
    liberi_kwp = 0.0
    liberi_cons_mwh = 0.0
    per_tipo: dict[str, int] = {}

    for c in cands:
        if not isinstance(c, dict) or not isinstance(c.get("id"), str):
            continue
        tot_cands += 1
        if c.get("cer_attuale") is not None:
            continue
        n_liberi += 1
        tipo = str(c.get("type") or "altro").strip().lower()
        per_tipo[tipo] = per_tipo.get(tipo, 0) + 1
        kwp = max(0.0, safe_float(c.get("kwp"), 0.0))
        cons = _stima_consumo_candidato(c)
        liberi_kwp += kwp
        liberi_cons_mwh += cons / 1000.0
        if "prosumer" in tipo or "produttore" in tipo or kwp >= 2.0:
            liberi_prod += 1
        else:
            liberi_cons += 1

    return {
        "tot_candidati": tot_cands,
        "n_liberi": n_liberi,
        "liberi_consumatori": liberi_cons,
        "liberi_produttori_prosumer": liberi_prod,
        "liberi_kwp": round(liberi_kwp, 1),
        "liberi_cons_mwh": round(liberi_cons_mwh, 1),
        "per_tipo": per_tipo,
    }


def calcola_offerte_e_campagne(
    obs: dict,
    profilo: dict,
    peers: dict,
    listino: dict,
    lim: dict,
    cassa_netta: float,
    margine_fido: float,
) -> tuple[list[dict], list[dict]]:
    """Acquisizione mirata sul lato scarso con priorita' alle persone LIBERE (cer_attuale is None):
      - Fase 1-2: offerte + campagne mirate (bonus piu' snelli sui liberi perche' convertono facilmente!)
      - Fase 3 (80-100%): STOP alle campagne (costo up-front), MA offerte 'a costo netto zero'
        (bonus <= 22 EUR, ripagati dai +20 EUR di quota_ingresso!) ai candidati LIBERI che colmano
        la lacuna di energia condivisa di fine anno (es. prosumer/produttori in deficit invernale!)."""
    tick = max(0, safe_int(obs.get("tick"), 0))
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 15))
    turni_rimasti = max(1, n_ticks - tick)
    fase, _ = fase_manche(obs)

    fido = lim["fido_eur"]
    if cassa_netta < 100.0 or margine_fido < max(2000.0, fido * 0.35):
        return [], []

    imp_safe, _ = calcola_freno_imprese(obs, profilo["sharing_ratio"])

    our_imp_pre_avg = sum(listino["impresa"]["prelievo"][2:5]) / 3.0
    p75_imp_pre_vals = [x for x in peers["pre_p75"]["impresa"][2:5] if x is not None and x > 0]
    p75_imp_pre_avg = (sum(p75_imp_pre_vals) / len(p75_imp_pre_vals)) if p75_imp_pre_vals else 0.0
    imp_competitivo = (p75_imp_pre_avg <= 0.005) or (our_imp_pre_avg >= p75_imp_pre_avg * 0.92)

    max_offerte = lim["max_offerte"]
    bonus_max = lim["bonus_max_eur"]
    max_contatti = lim["max_contatti"]
    puntata_min = lim["puntata_min_eur"]
    puntata_max = lim["puntata_max_eur"]
    tipi_ammessi = lim["tipi_candidato"]

    # --- 1. OFFERTE DIRETTE (con caccia dedicata alle persone LIBERE!) ---
    offerte: list[dict] = []
    candidati = ((obs.get("market") or {}).get("candidates") or []) if isinstance(obs.get("market"), dict) else []
    valid_cands = [c for c in candidati if isinstance(c, dict) and isinstance(c.get("id"), str)]

    if fase == "fase3_raccolta":
        # In Fase 3: SOLO candidati LIBERI (cer_attuale is None) a bonus <= 22 EUR (ripagato dai +20 EUR ingresso!)
        # Cosi' colmiamo la lacuna energetica di fine anno e aumentiamo il valore residuo a costo quasi zero!
        free_cands = [c for c in valid_cands if c.get("cer_attuale") is None]
        scored = sorted(
            ((_punteggio_candidato(c, profilo, imp_safe, imp_competitivo), c) for c in free_cands),
            key=lambda pair: -pair[0],
        )
        n_target_off = min(max_offerte, 8)
        budget_off = clamp(max(0.0, cassa_netta * 0.08), 80.0, 200.0)
        bonus_cap = min(bonus_max, 22.0)
    else:
        scored = sorted(
            ((_punteggio_candidato(c, profilo, imp_safe, imp_competitivo), c) for c in valid_cands),
            key=lambda pair: -pair[0],
        )
        if fase == "fase1_crescita":
            n_target_off = min(max_offerte, 12)
            budget_off = clamp(max(220.0, cassa_netta * 0.16), 200.0, 520.0)
            bonus_cap = min(bonus_max, 58.0)
        else:
            n_target_off = min(max_offerte, 8)
            budget_off = clamp(max(150.0, cassa_netta * 0.10), 140.0, 360.0)
            bonus_cap = min(bonus_max, 45.0)

    time_factor = clamp(turni_rimasti / max(1.0, n_ticks * 0.70), 0.45, 1.0)
    spesa_off = 0.0
    visti_id: set[str] = set()

    for score, cand in scored:
        if len(offerte) >= n_target_off:
            break
        if score < (3.0 if fase == "fase3_raccolta" else 4.0):
            break
        cid = cand["id"]
        if cid in visti_id:
            continue
        is_free = cand.get("cer_attuale") is None
        tipo = str(cand.get("type") or "").strip().lower()
        is_grande_imp = tipo in ("piccola_industria", "pmi_consumatrice", "pmi_prosumer")
        # I candidati liberi accettano con bonus piu' contenuti (18-32 EUR -> quasi interamente coperti dai +20 EUR!)
        if fase == "fase3_raccolta":
            bonus = clamp(score * 1.4, 15.0, bonus_cap)
        else:
            cap_cand = min(bonus_cap, 26.0) if (is_grande_imp and not imp_competitivo) else (min(bonus_cap, 34.0) if is_free else bonus_cap)
            bonus = clamp(score * (1.8 if is_free else 2.4) * time_factor, 18.0, cap_cand)
        if spesa_off + bonus > budget_off:
            break
        offerte.append({"candidate_id": cid, "bonus_eur": r2(bonus)})
        visti_id.add(cid)
        spesa_off += bonus

    # --- 2. CAMPAGNE MIRATE (STOP in Fase 3 perche' costano up-front!) ---
    if fase == "fase3_raccolta":
        return offerte, []
    campagne: list[dict] = []
    if fase == "fase1_crescita":
        budget_camp = 200.0 if cassa_netta > 1200.0 else 110.0
        n_tipi = 3
    else:
        budget_camp = 120.0 if cassa_netta > 1200.0 else 65.0
        n_tipi = 2

    day_ratio = profilo.get("eff_day_ratio", profilo["day_ratio"])
    sharing_ratio = safe_float(profilo.get("sharing_ratio"), 0.35)
    surplus = (day_ratio > 1.05) or (sharing_ratio < 0.52 and day_ratio > 0.85)
    deficit = day_ratio < 0.72

    if tipi_ammessi and budget_camp >= max(puntata_min * 10, 25.0):
        def _priorita_tipo(tipo: str) -> float:
            t = tipo.lower()
            if surplus:
                if t == "pmi_consumatrice":
                    return 10.5 if (imp_safe and imp_competitivo) else 3.0
                if t == "famiglia_consumatrice":
                    return 10.0
                if t == "piccola_industria":
                    return 7.8 if (imp_safe and imp_competitivo) else 1.5
                return -5.0
            if deficit:
                if t == "famiglia_prosumer":
                    return 10.0
                if t == "pmi_prosumer":
                    return 8.5 if imp_safe else 2.5
                if "produttore" in t:
                    return 5.5 if (imp_safe and sharing_ratio >= 0.48) else -2.0
                if t == "pmi_consumatrice" and sharing_ratio < 0.48 and imp_safe:
                    return 6.0
                return 1.0
            if t == "pmi_consumatrice":
                return 10.0 if imp_safe else 2.5
            if t == "famiglia_consumatrice":
                return 9.5
            if t == "famiglia_prosumer":
                return 7.5
            if t == "piccola_industria":
                return 7.0 if (imp_safe and imp_competitivo) else 1.5
            return 1.0

        tipi_validi = [t for t in tipi_ammessi if _priorita_tipo(t) > 1.5]
        tipi_ordinati = sorted(tipi_validi, key=lambda t: -_priorita_tipo(t))[:n_tipi]
        puntata = clamp(
            puntata_min + 0.30 * (puntata_max - puntata_min),
            puntata_min,
            max(puntata_min, min(puntata_max, 2.8)),
        )
        spesa_per_camp = budget_camp / max(1, len(tipi_ordinati))
        for tipo in tipi_ordinati:
            contatti = int(spesa_per_camp / max(puntata, 0.1))
            contatti = int(clamp(contatti, 10, min(max_contatti, 45)))
            if contatti >= 10:
                campagne.append({"tipo": tipo, "contatti": contatti, "puntata_eur": r2(puntata)})

    return offerte, campagne


# ==============================================================================
# 5. Disciplina finanziaria (cassa >= 0 EUR) e Fondo Sociale
# ==============================================================================

def calcola_minimo_sociale_proiettato(obs: dict) -> float:
    """Minimo legale proiettato al 5.5% (copre anche l'ultimo turno senza penali 5%)."""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    tick = max(0, safe_int(obs.get("tick"), 0))
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 15))

    inc_maturato = max(0.0, safe_float(ytd.get("incentivo_maturato"), 0.0))
    sociale_versato = max(0.0, safe_float(ytd.get("sociale"), 0.0))

    inc_proj = inc_maturato
    if tick > 0:
        media_tick = inc_maturato / tick
        if tick >= n_ticks - 2:
            inc_proj = inc_maturato + media_tick * (n_ticks - tick) * 1.15
        else:
            inc_proj = inc_maturato + media_tick * 0.5
    return r2(max(0.0, 0.055 * inc_proj - sociale_versato))


def stima_flusso_operativo_turno(
    obs: dict,
    profilo: dict,
    listino: dict,
    permanenza: dict,
    tariffa: float,
    spesa_campagne: float,
) -> dict:
    """Stima il flusso di cassa operativo del turno ENTRANTE (Lacuna 1 & Lacuna 3):
      - acconto_atteso_eur = 0.80 * tariffa * sum(proj_shared_fasce)
      - premi_attesi_eur   = costo stimato del listino su proj_imm_fasce e proj_pre_fasce
      - gestione + permanenza + campagne
      - buco_operativo_atteso = max(0, costi - acconto) -> accantonato PRIMA di versare sociale extra!
    """
    proj_imm = profilo.get("proj_imm_fasce") or profilo.get("imm_fasce") or [0.0] * 6
    proj_pre = profilo.get("proj_pre_fasce") or profilo.get("pre_fasce") or [0.0] * 6
    proj_sh = profilo.get("proj_shared_fasce") or profilo.get("shared_fasce") or [0.0] * 6

    q_imm_imp = clamp(safe_float(profilo.get("quota_imm_imp"), 0.25), 0.0, 1.0)
    q_pre_imp = clamp(safe_float(profilo.get("quota_pre_imp"), 0.35), 0.0, 1.0)
    q_imm_ni = 1.0 - q_imm_imp
    q_pre_ni = 1.0 - q_pre_imp

    ni_imm = listino["non_impresa"]["immissione"]
    ni_pre = listino["non_impresa"]["prelievo"]
    imp_imm = listino["impresa"]["immissione"]
    imp_pre = listino["impresa"]["prelievo"]

    premi_attesi = 0.0
    for i in range(6):
        premi_attesi += proj_imm[i] * (q_imm_ni * ni_imm[i] + q_imm_imp * imp_imm[i])
        premi_attesi += proj_pre[i] * (q_pre_ni * ni_pre[i] + q_pre_imp * imp_pre[i])

    acconto_atteso = 0.80 * tariffa * sum(proj_sh)
    n_members = max(0, safe_int(profilo.get("n_members"), 0))
    n_ni = max(0, safe_int(profilo.get("n_non_impresa"), 0))
    n_imp = max(0, safe_int(profilo.get("n_impresa"), 0))
    giorni = max(1, safe_int(profilo.get("giorni_turno"), 25))
    scale_g = giorni / 25.0

    gestione_attesa = n_members * 1.15 * scale_g
    perm_attesa = (
        n_ni * safe_float(permanenza.get("non_impresa_eur_mese"), 0.60)
        + n_imp * safe_float(permanenza.get("impresa_eur_mese"), 0.45)
    ) * scale_g

    costi_op = premi_attesi + gestione_attesa + perm_attesa + spesa_campagne
    saldo_op = acconto_atteso - costi_op
    buco_op = max(0.0, -saldo_op)

    return {
        "acconto_atteso_eur": round(acconto_atteso, 1),
        "premi_attesi_eur": round(premi_attesi, 1),
        "gestione_attesa_eur": round(gestione_attesa, 1),
        "permanenza_attesa_eur": round(perm_attesa, 1),
        "saldo_operativo_atteso_eur": round(saldo_op, 1),
        "buco_operativo_atteso_eur": round(buco_op, 1),
    }


def calcola_sociale(
    obs: dict,
    cassa_netta: float,
    debito: float,
    spesa_campagne: float,
    flusso_op: dict | None = None,
) -> float:
    """Sezioni 2.6, 3.5 & Lacuna 3:
      - Se cassa_netta < 200 EUR o debito > 0: SOLO minimo legale proiettato (5.5%)!
      - ACCANTONA SEMPRE prima l'eventuale buco operativo del turno entrante (premi + gestione > acconto)
        con margine 1.25x, piu' riserva strutturale di cassa, prima di versare sociale extra!"""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    tick = max(0, safe_int(obs.get("tick"), 0))
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 15))
    fase, prog = fase_manche(obs)

    inc_maturato = max(0.0, safe_float(ytd.get("incentivo_maturato"), 0.0))
    sociale_versato = max(0.0, safe_float(ytd.get("sociale"), 0.0))
    minimo_legale = calcola_minimo_sociale_proiettato(obs)

    # Accantonamento esplicito per il buco operativo del turno entrante (Lacuna 3!)
    buco_op = max(0.0, safe_float((flusso_op or {}).get("buco_operativo_atteso_eur"), 0.0))
    premi_att = max(0.0, safe_float((flusso_op or {}).get("premi_attesi_eur"), 0.0))
    # Buffer extra proporzionale ai premi attesi del turno (15% cautelativo contro varianza meteo)
    buffer_premi = min(2500.0, premi_att * 0.15)
    cassa_disp = cassa_netta - spesa_campagne - buco_op * 1.25 - buffer_premi

    # Blocco assoluto: con cassa < 200 EUR o debito > 0 versa ESCLUSIVAMENTE il minimo legale!
    if cassa_netta < 200.0 or debito > 0.0 or cassa_disp <= 300.0:
        return minimo_legale

    if fase == "fase1_crescita":
        target_f1 = max(minimo_legale, 0.062 * inc_maturato - sociale_versato)
        return r2(min(target_f1, max(minimo_legale, (cassa_disp - 300.0) * 0.25)))

    if fase == "fase2_ottimizzazione":
        if cassa_disp < 900.0:
            return minimo_legale
        quota = 0.12 + 0.10 * ((prog - 0.35) / 0.45)  # 12% -> 22%
        desiderato = max(minimo_legale, quota * inc_maturato - sociale_versato)
        tetto_cassa = max(minimo_legale, (cassa_disp - 700.0) * 0.32)
        return r2(max(minimo_legale, min(desiderato, tetto_cassa)))

    # Fase 3 (80-100%): arbitraggio prudente AL NETTO del buco operativo invernale!
    quota = 0.20 + 0.06 * ((prog - 0.80) / 0.20)  # 20% -> 26%
    desiderato = max(minimo_legale, quota * inc_maturato - sociale_versato)
    riserva_cassa = 1400.0 if tick < n_ticks - 1 else 1000.0
    if tick == n_ticks - 1 and cassa_disp > riserva_cassa + 1200.0:
        desiderato = max(desiderato, (cassa_disp - riserva_cassa) * 0.45)

    tetto_immediato = max(minimo_legale, max(0.0, cassa_disp - riserva_cassa) * 0.38)
    return r2(max(minimo_legale, min(desiderato, tetto_immediato)))


# ==============================================================================
# 6. Validazione rigorosa rispetto a obs['limits']
# ==============================================================================

def valida_decisione(dec: dict, obs: dict) -> dict:
    """Garantisce conformita' assoluta a schema e obs['limits'] (nessun extra, NaN, None o stringa)."""
    lim = sanifica_limiti(obs)
    max_list = lim["listino_max_eur_kwh"]
    max_perm = lim["permanenza_max_eur_mese"]
    bonus_max = lim["bonus_max_eur"]
    max_offerte = lim["max_offerte"]
    max_contatti = lim["max_contatti"]
    puntata_min = lim["puntata_min_eur"]
    puntata_max = lim["puntata_max_eur"]

    raw_list = dec.get("listino") if isinstance(dec.get("listino"), dict) else {}
    listino: dict[str, dict[str, list[float]]] = {}
    for cat in CATEGORIE:
        cdict = raw_list.get(cat) if isinstance(raw_list.get(cat), dict) else {}
        imm = cdict.get("immissione") if isinstance(cdict.get("immissione"), list) else []
        pre = cdict.get("prelievo") if isinstance(cdict.get("prelievo"), list) else []
        imm_ok = [r4(clamp(safe_float(imm[i] if i < len(imm) else 0.0, 0.0), 0.0, max_list)) for i in range(6)]
        pre_ok = [r4(clamp(safe_float(pre[i] if i < len(pre) else 0.0, 0.0), 0.0, max_list)) for i in range(6)]
        listino[cat] = {"immissione": imm_ok, "prelievo": pre_ok}

    raw_perm = dec.get("permanenza") if isinstance(dec.get("permanenza"), dict) else {}
    permanenza = {
        "non_impresa_eur_mese": r2(clamp(safe_float(raw_perm.get("non_impresa_eur_mese"), 0.0), 0.0, max_perm)),
        "impresa_eur_mese": r2(clamp(safe_float(raw_perm.get("impresa_eur_mese"), 0.0), 0.0, max_perm)),
    }

    mkt = obs.get("market") if isinstance(obs.get("market"), dict) else {}
    valid_ids = {
        c["id"]
        for c in (mkt.get("candidates") if isinstance(mkt.get("candidates"), list) else [])
        if isinstance(c, dict) and isinstance(c.get("id"), str)
    }
    offerte_ok: list[dict] = []
    seen_ids: set[str] = set()
    for o in (dec.get("offerte") if isinstance(dec.get("offerte"), list) else []):
        if len(offerte_ok) >= max_offerte:
            break
        if not isinstance(o, dict):
            continue
        cid = o.get("candidate_id")
        bonus = r2(clamp(safe_float(o.get("bonus_eur"), 0.0), 0.0, bonus_max))
        if isinstance(cid, str) and cid in valid_ids and cid not in seen_ids and bonus > 0.0:
            offerte_ok.append({"candidate_id": cid, "bonus_eur": bonus})
            seen_ids.add(cid)

    tipi_ammessi = set(lim["tipi_candidato"])
    campagne_ok: list[dict] = []
    seen_tipi: set[str] = set()
    for camp in (dec.get("campagne") if isinstance(dec.get("campagne"), list) else []):
        if not isinstance(camp, dict):
            continue
        tipo = camp.get("tipo")
        if not isinstance(tipo, str) or tipo not in tipi_ammessi or tipo in seen_tipi:
            continue
        contatti = int(clamp(safe_int(camp.get("contatti"), 0), 1, max_contatti))
        puntata = r2(clamp(safe_float(camp.get("puntata_eur"), puntata_min), puntata_min, puntata_max))
        campagne_ok.append({"tipo": tipo, "contatti": contatti, "puntata_eur": puntata})
        seen_tipi.add(tipo)

    sociale = r2(max(0.0, safe_float(dec.get("sociale_eur"), 0.0)))

    return {
        "listino": listino,
        "permanenza": permanenza,
        "offerte": offerte_ok,
        "campagne": campagne_ok,
        "sociale_eur": sociale,
    }


# ==============================================================================
# 7. Entry point decisionale
# ==============================================================================

def decide(obs: dict) -> dict:
    """Riceve l'osservazione del turno, ritorna la decisione validata."""
    t0 = time.perf_counter()
    if not isinstance(obs, dict):
        obs = {}
    _verifica_reset_manche(obs)

    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    lim = sanifica_limiti(obs)

    cassa, debito, cassa_netta = cassa_reale_eur(cer)
    fido = lim["fido_eur"]
    margine_fido = cassa_netta + fido
    tariffa = stima_tariffa_reale(obs, update_state=True)
    fase, _ = fase_manche(obs)
    stagione, mese, _ = calcola_stagione(obs)

    profilo = analizza_profilo_cer(obs, update_forecast_state=True)
    peers = analizza_competitor(obs, lim, update_history=True)

    listino, permanenza = calcola_listino_e_permanenza(
        obs, profilo, peers, lim, cassa_netta, margine_fido, tariffa
    )
    offerte, campagne = calcola_offerte_e_campagne(
        obs, profilo, peers, listino, lim, cassa_netta, margine_fido
    )

    spesa_campagne = sum(c["contatti"] * c["puntata_eur"] for c in campagne)
    flusso_op = stima_flusso_operativo_turno(obs, profilo, listino, permanenza, tariffa, spesa_campagne)
    sociale = calcola_sociale(obs, cassa_netta, debito, spesa_campagne, flusso_op=flusso_op)

    decisione = valida_decisione(
        {
            "listino": listino,
            "permanenza": permanenza,
            "offerte": offerte,
            "campagne": campagne,
            "sociale_eur": sociale,
        },
        obs,
    )

    diag = {
        "fase": fase,
        "stagione": stagione,
        "mese": mese,
        "tariffa_reale": tariffa,
        "cassa_eur": r2(cassa),
        "debito_eur": r2(debito),
        "cassa_netta_eur": r2(cassa_netta),
        "n_members": profilo["n_members"],
        "n_impresa": profilo["n_impresa"],
        "day_ratio": profilo["day_ratio"],
        "sharing_ratio": profilo["sharing_ratio"],
        "our_fiducia": peers["our_fiducia"],
        "righe_convertite_wh": profilo["righe_convertite_wh"],
        "righe_scartate": profilo["righe_scartate"],
        "n_offerte": len(decisione["offerte"]),
        "n_campagne": len(decisione["campagne"]),
        "sociale_eur": decisione["sociale_eur"],
    }
    log.info(
        "Turno %s/%s [%s/%s] | T=%.3f cassa=%.0f€ memb=%d(imp=%d) ratio=%.2f sh=%.0f%% fid=%.2f | perm=(%.2f,%.2f) off=%d cmp=%d soc=%.1f€",
        safe_int(obs.get("tick"), 0) + 1,
        safe_int(obs.get("n_ticks"), 0),
        fase[:5],
        stagione[:4],
        tariffa,
        cassa_netta,
        profilo["n_members"],
        profilo["n_impresa"],
        profilo["day_ratio"],
        profilo["sharing_ratio"] * 100,
        peers["our_fiducia"],
        decisione["permanenza"]["non_impresa_eur_mese"],
        decisione["permanenza"]["impresa_eur_mese"],
        len(decisione["offerte"]),
        len(decisione["campagne"]),
        decisione["sociale_eur"],
    )
    tot_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    tempi_ms = {"motore_logico_ms": tot_ms, "modello_gemini_ms": 0.0, "totale_turno_ms": tot_ms}
    _salva_log_turno(obs, decisione, diag, tempi_ms=tempi_ms)
    return decisione


if __name__ == "__main__":
    carica_dotenv(BASE_DIR / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    arena_url = os.environ.get("ARENA_URL", "http://127.0.0.1:8000")
    arena_token = os.environ["ARENA_TOKEN"]
    MATCH_LOGGER = ArenaMatchLogger(LOGS_DIR, "agente_logico")
    log.info("Avvio agente_logico su %s", arena_url)

    def _on_event(m: dict) -> None:
        if m.get("type") != "ack":
            logging.info("evento: %s", m.get("type"))
        if MATCH_LOGGER is not None:
            MATCH_LOGGER.on_event(m)

    client = ArenaClient(
        arena_url,
        arena_token,
        transport=os.environ.get("ARENA_TRANSPORT", "ws"),
        verify_tls=os.environ.get("ARENA_VERIFY_TLS", "1") != "0",
        on_event=_on_event,
    )
    client.run(decide)
    print("statistiche:", client.stats)
    if MATCH_LOGGER.match_dir:
        print("log manche salvati in:", MATCH_LOGGER.match_dir)
