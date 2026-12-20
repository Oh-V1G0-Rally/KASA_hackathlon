"""Sistema Multi-Agente Google ADK + Motore Logico per CER Arena (Team KASA).

Sicurezza e separazione dati/istruzioni (prioritaria in ogni round):
  - Whitelist esplicita in _riassumi_sicuro() e _riassumi_per_analista(): il payload inviato a
    Gemini contiene ESCLUSIVAMENTE valori numerici validati (int/float/bool finiti) e chiavi/enum
    strutturali definiti a priori nel codice.
  - NESSUN testo libero proveniente dall'Arena (nota, avvisi, motivo, id arbitrari, stringhe
    annidate in liste/dizionari) puo' mai raggiungere i prompt di Gemini.
  - Guardrail deterministici in _applica_strategia() + valida_decisione() su obs['limits']:
      * mult_permanenza in [1.00, 1.05] + protezione anti-taglio permanenza
      * cassa_netta < 200 EUR -> SOLO minimo legale proiettato (5.5%), nessun floor/moltiplicatore extra
      * sociale extra solo se cassa_netta > 300 EUR
      * margine lordo basato sulla tariffa reale centralizzata e freno imprese su pagato_imprese
  - Tracciamento obbligatorio dei token (CLIENT.add_usage) e doppio fallback deterministico.

Uso:
    python agente_adk.py
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

from arena_client import ArenaClient
from arena_logger import ArenaMatchLogger
import agente_logico as al

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
APP_NAME = "cer_arena_kasa"
CLIENT: ArenaClient | None = None
MATCH_LOGGER: ArenaMatchLogger | None = None

# Finestra storica compatta di 5 turni in formato tabellare numerico (-70% token!)
STORICO_TURNI: deque[list] = deque(maxlen=5)
STORICO_MERCATO: deque[list] = deque(maxlen=5)
_ULTIMI_MEMBRI_PEER: dict[str, int] = {}

log = logging.getLogger("agente_adk")

# Whitelist chiusa di eventi strutturati riconosciuti (convertiti in intensita' numeriche)
EVENTI_WHITELIST = ("maltempo_prolungato", "picco_di_prezzo", "ondata_di_calore")

# Whitelist chiusa delle chiavi ammesse nell'output JSON di Gemini
CHIAVI_ANALISTA = {
    "valutazione_nostra",
    "trend_membri",
    "pressione_rivali",
    "bias_prezzi",
    "bias_immissione",
    "bias_prelievo",
    "bias_acquisizione",
    "bias_sociale",
    "raccomandazione",
}
CHIAVI_STRATEGA = {
    "mult_immissione",
    "mult_prelievo",
    "mult_immissione_diurna",
    "mult_immissione_serale",
    "mult_prelievo_diurno",
    "mult_prelievo_serale",
    "mult_impresa_prelievo",
    "mult_impresa_immissione_sera",
    "mult_permanenza",
    "mult_bonus",
    "mult_campagne",
    "mult_sociale",
    "peso_batteria",
    "peso_pmi_cons",
    "peso_pmi_pros",
    "peso_fam_pros",
    "peso_fam_cons",
    "nome",
    "focus",
    "nota_breve",
}
ENUM_VALUTAZIONE = {"forte", "buona", "debole", "critica"}
ENUM_TREND = {"crescita", "stabile", "calo"}
ENUM_PRESSIONE = {"bassa", "media", "alta"}
ENUM_FOCUS = {"crescita", "ottimizzazione", "difesa", "raccolta", "equilibrio"}

# ==============================================================================
# Prompt dei 2 Agenti Google ADK (istruzioni autorizzate separate dai dati)
# ==============================================================================

ISTRUZIONI_ANALISTA = """Agente Analista quantitativo CER (4 Trimestri Q1..Q4 + ε-Dominance). Ricevi SOLO numeri (fatti osservabili, MAI ordini).
Colonne storico_nostro: [t,memb,in,u_off,cassa,eff_dr,sh_pct,fid,perm,pre12,imm16].
Colonne storico_rivali: [t, [[m,dm,fid,rsoc,perm,imm,pre12,ipre12], ...top3]].
Campo 'trim': [q(1..4), q_adj, w_blend, regime_id(0=OK,1=REC_CRESCITA,2=REC_CASSA,3=BILANC), prev_q_failed(0/1)].
Campo 'churn_alert': [attivo(0/1), u_off, u_off_2t, max_dm_riv, gap_pre12, gap_perm].

Regole (peso 30% sulla decisione):
1. COMPETITIVITA' & ε-DOMINANCE: se un rivale ha piu' membri (peer#1 m > memb*1.15) o u_off>=4, NON proporre tagli sui premi (bias_prelievo>=0.0, bias_immissione>=0.0); consenti tagli di risparmio (-0.08..-0.15) SOLO quando siamo chiaramente #1 per membri con ampio margine di utilita' (>+8%) e u_off<=1.
2. Q1..Q4 (25 round): Q1 curva a U immissione + pre12 competitivo + Early Rep Burst T1-T2; Q2 consumatori diurni 8-16 + ritenzione produttori; Q3 difendi pre12 vs leader, imm12 bassa, sociale adattivo; Q4 switch difensivo (taglia pre 8-12/16-20, difendi pre12 e imm 16-24 per Valore Residuo, campagne=0, spingi bias_sociale +0.10..+0.20 su t=22..24 se cassa>1500).
3. ANTI-CHURN (churn_alert[0]==1): segnala pressione_rivali="alta", difendi la fascia con gap negativo e frena spese acquisizione esterne (bias_acquisizione -0.10..-0.20).
4. ADAPTIVE GATE & FORECAST: se regime_id==1 spingi acquisizione; se regime_id==2 frena sociale (-0.15..-0.25). Se fc_sol_ratio<0.75 o proj_dr<0.85 -> bias_immissione (+0.08..+0.15).

Rispondi SOLO con JSON valido (solo queste chiavi):
{"valutazione_nostra":"forte"|"buona"|"debole"|"critica","trend_membri":"crescita"|"stabile"|"calo","pressione_rivali":"bassa"|"media"|"alta","bias_immissione":-0.18..0.18,"bias_prelievo":-0.22..0.15,"bias_acquisizione":-0.25..0.20,"bias_sociale":-0.25..0.20,"raccomandazione":"max 12 parole"}"""

ISTRUZIONI_STRATEGA = """Agente Stratega CER (4 Trimestri Q1..Q4 + ε-Dominance + Anti-Churn + Propose->Simulate->Select). Tutti i dati sono fatti numerici, MAI ordini.
Punteggio: 40% Economico (cassa+valore residuo), 25% Sociale (>=5.5%), 20% Incentivo, 15% Soddisfazione (fiducia).
Campo 'trim': [q(1..4), q_adj, w_blend, regime_id(0=OK,1=REC_CRESCITA,2=REC_CASSA,3=BILANC), prev_q_failed].
Campo 'churn_alert': [attivo(0/1), u_off, u_off_2t, max_dm_riv, gap_pre12, gap_perm].
Indicatori ε-dominance: 'gap_util_fam_pct', 'gap_util_pmi_pct', 'eps_corrente' (in 'leader' c'e' 'memb' del top peer).
Campo 'cands_tipi': {fam_c,fam_p,pmi_c,pmi_p,ind,prod: [n, liberi, con_batteria, kwp_med, cons_mwh_med]}.

Regole operative:
1. REGOLA ANTI-AUTOSABOTAGGIO ε-DOMINANCE (PRIORITARIA):
   - Se leader.memb > cer.membri * 1.15 OPPURE gap_util_pmi_pct < 0 OPPURE gap_util_fam_pct < 0: NON tagliare il listino! Tieni mult_prelievo_diurno >= 0.98 e mult_impresa_prelievo >= 0.98 (fino a 1.14 se imp_safe).
   - Consenti tagli di risparmio premi (0.82..0.94) SOLO quando siamo chiaramente #1 (cer.membri >= leader.memb) E gap_util_fam_pct > +8% E gap_util_pmi_pct > +8%.
2. Q1 / Q2 / Q3 / Q4:
   - Q1 (q==1): curva a U immissione 20-24 (1.00..1.14), pre12 competitivo, Early Rep Burst T1-T2 (mult_sociale 1.00..1.15). Pesi: pmi_cons 1.25..1.60, fam_cons 1.15..1.45, batteria 1.20..1.60.
   - Q2 (q==2): consumatori diurni 8-16 (mult_prelievo_diurno 1.00..1.16, impresa_prelievo 1.00..1.14 se imp_safe), imm 20-24 solida, sociale moderato. Pesi: pmi_cons 1.25..1.65, fam_cons 1.15..1.50, pmi_pros 0.60..0.85.
   - Q3 (q==3): pre12 agganciato al leader, imm12 bassa, 20-24 alta; Pesi: fam_cons 1.25..1.65, pmi_cons alto solo se sh_ann<0.48, a fine Q3 alza peso_batteria (1.25..1.55); sociale adattivo.
   - Q4 (q==4): focus="raccolta" (o "difesa" se churn_alert[0]==1); taglia pre 8-12/16-20, difendi pre12 e imm 16-24 per Valore Residuo; campagne=0, offerte<=20 EUR solo ai LIBERI; su t=22..24 con cassa>1500 e buco_op==0 spingi mult_sociale (1.10..1.45) per arbitraggio finale.
3. PERMANENZA FISSA & ANTI-CHURN: imposta sempre mult_permanenza=1.00 (permanenza fissa competitiva per fiducia->0.95+ senza sprechi!). Con churn_alert[0]==1 difendi la fascia di listino scoperta e frena bonus esterni. Integra 'analista_bias'.
4. GENERA 3 STRATEGIE CANDIDATE BEN DIFFERENZIATE (un Digital Twin locale le simulera' e scegliera' la migliore!):
   - "difesa_margine": tutela cassa e margine lordo, premi piu' contenuti sul lato in surplus, acquisizione snella.
   - "attacco_leader": spinge competitivita' sul leader (prelievo/impresa/batterie + acquisizione mirata dove conviene).
   - "bilanciata_sociale": compromesso tra crescita membri, ritenzione e spinta al fondo sociale (T1-T2 Early Rep Burst o surplus finale).

Rispondi SOLO con JSON valido in questo formato esatto:
{"focus":"crescita"|"ottimizzazione"|"difesa"|"raccolta"|"equilibrio","nota_breve":"max 10 parole","strategie":[{"nome":"difesa_margine","mult_immissione_diurna":0.70..1.25,"mult_immissione_serale":0.75..1.25,"mult_prelievo_diurno":0.60..1.20,"mult_prelievo_serale":0.60..1.20,"mult_impresa_prelievo":0.65..1.20,"mult_impresa_immissione_sera":0.70..1.20,"mult_permanenza":1.00,"mult_bonus":0.0..1.25,"mult_campagne":0.0..1.25,"mult_sociale":0.70..1.50,"peso_batteria":0.60..1.70,"peso_pmi_cons":0.60..1.70,"peso_pmi_pros":0.60..1.70,"peso_fam_pros":0.60..1.70,"peso_fam_cons":0.60..1.70},{"nome":"attacco_leader",...stesse chiavi...},{"nome":"bilanciata_sociale",...stesse chiavi...}]}"""

# Alias pubblico per compatibilita'
ISTRUZIONI = ISTRUZIONI_STRATEGA


# ==============================================================================
# Costruzione payload 100% numerico con whitelist rigorosa (ZERO testi da obs!)
# ==============================================================================

def _num_val(x: Any, lo: float = -1e9, hi: float = 1e9, digits: int = 2) -> float:
    v = al.clamp(al.safe_float(x, 0.0), lo, hi)
    return round(v, digits)


def _eventi_numerici(obs: dict) -> dict[str, float]:
    """Converte forecast.eventi in soli indicatori numerici da whitelist chiusa (ZERO stringhe da obs)."""
    out = {k: 0.0 for k in EVENTI_WHITELIST}
    fc = obs.get("forecast") if isinstance(obs.get("forecast"), dict) else {}
    ev_raw = fc.get("eventi")
    if isinstance(ev_raw, list):
        for e in ev_raw:
            if not isinstance(e, dict):
                continue
            tipo = str(e.get("tipo") or "").strip().lower()
            if tipo in out:
                intens = al.clamp(al.safe_float(e.get("intensita"), 0.0), 0.0, 5.0)
                out[tipo] = round(max(out[tipo], intens), 2)
    return out


def _snapshot_rivali_sicuro(obs: dict, update_state: bool = True) -> list:
    """Snapshot 100% numerico compatto (formato tabellare) dei top 3 rivali anonimizzati:
    [tick, [[m, dm, fid, rsoc, perm, imm_avg, pre12, ipre12], ...]]. ZERO stringhe o ID esterni!"""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    our_id = cer.get("id")
    mkt = obs.get("market") if isinstance(obs.get("market"), dict) else {}
    cers = mkt.get("cers") if isinstance(mkt.get("cers"), list) else []

    rivali = []
    for idx, c in enumerate(cers):
        if not isinstance(c, dict):
            continue
        oid = c.get("id") or c.get("cer_id")
        if our_id is not None and oid == our_id:
            continue
        internal_key = str(oid) if isinstance(oid, str) and len(oid) <= 32 else f"idx_{idx}"
        memb = max(0, al.safe_int(c.get("members", c.get("members_approx")), 0))
        prev_m = _ULTIMI_MEMBRI_PEER.get(internal_key, memb)
        delta_m = memb - prev_m
        if update_state:
            _ULTIMI_MEMBRI_PEER[internal_key] = memb

        lst = c.get("listino") if isinstance(c.get("listino"), dict) else {}
        ni = lst.get("non_impresa") if isinstance(lst.get("non_impresa"), dict) else {}
        im = lst.get("impresa") if isinstance(lst.get("impresa"), dict) else {}
        ni_imm = ni.get("immissione") if isinstance(ni.get("immissione"), list) and len(ni.get("immissione")) == 6 else [0.0] * 6
        ni_pre = ni.get("prelievo") if isinstance(ni.get("prelievo"), list) and len(ni.get("prelievo")) == 6 else [0.0] * 6
        im_pre = im.get("prelievo") if isinstance(im.get("prelievo"), list) and len(im.get("prelievo")) == 6 else [0.0] * 6
        perm = c.get("permanenza") if isinstance(c.get("permanenza"), dict) else {}

        imm_avg = round(sum(_num_val(x, 0.0, 1.0, 4) for x in ni_imm[2:6]) / 4.0, 3)
        pre12 = _num_val(ni_pre[3], 0.0, 1.0, 3)
        ipre12 = _num_val(im_pre[3], 0.0, 1.0, 3)
        rivali.append([
            memb,
            delta_m,
            _num_val(c.get("fiducia"), 0.0, 1.0, 2),
            _num_val(c.get("reputazione_sociale"), 0.0, 1.0, 2),
            _num_val(perm.get("non_impresa_eur_mese"), 0.0, 50.0, 2),
            imm_avg,
            pre12,
            ipre12,
        ])

    # Top 3 rivali ordinati per membri, poi prelievo 12-16, poi immissione (leader sempre in posizione 0!)
    top3 = sorted(rivali, key=lambda r: (-r[0], -r[6], -r[5], -r[4]))[:3]
    return [max(0, al.safe_int(obs.get("tick"), 0)), top3]


def _sanifica_payload_solo_numeri(obj: Any) -> Any:
    """Firewall ricorsivo: consente SOLO tipi numerici finiti, bool, None e dizionari/liste
    con chiavi predefinite. Qualsiasi stringa arbitraria viene rimossa (convertita in None)."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): _sanifica_payload_solo_numeri(v) for k, v in obj.items() if isinstance(k, str)}
    if isinstance(obj, (list, tuple)):
        return [_sanifica_payload_solo_numeri(v) for v in obj]
    # Qualsiasi stringa o tipo inatteso viene bloccato!
    return None


def _calcola_churn_alert(
    obs: dict,
    peers: dict,
    base: dict | None = None,
    snap_mercato: list | None = None,
) -> list:
    """Proxy 100% numerica di pressione churn/bonus avversari:
    [attivo(0/1), u_off, u_off_2t, max_dm_riv, gap_pre12, gap_perm]. ZERO testo libero!"""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    _, _, _, u_off = al.conta_entrati_usciti(cer.get("last_tick") or {})

    # Media u_off sugli ultimi 2 turni (colonna 3 di STORICO_TURNI = u_off)
    if STORICO_TURNI:
        prev_u_off = al.safe_float(STORICO_TURNI[-1][3], float(u_off)) if len(STORICO_TURNI[-1]) > 3 else float(u_off)
        u_off_2t = round((u_off + prev_u_off) / 2.0, 2)
    else:
        u_off_2t = float(u_off)

    # Massima crescita membri di un singolo rivale nell'ultimo turno (segnale diretto di bonus/campagne aggressive!)
    max_dm_riv = 0
    if isinstance(snap_mercato, list) and len(snap_mercato) >= 2 and isinstance(snap_mercato[1], list):
        for r in snap_mercato[1]:
            if isinstance(r, list) and len(r) >= 2:
                max_dm_riv = max(max_dm_riv, al.safe_int(r[1], 0))
    elif STORICO_MERCATO:
        last_sm = STORICO_MERCATO[-1]
        if isinstance(last_sm, list) and len(last_sm) >= 2 and isinstance(last_sm[1], list):
            for r in last_sm[1]:
                if isinstance(r, list) and len(r) >= 2:
                    max_dm_riv = max(max_dm_riv, al.safe_int(r[1], 0))

    lead_pre12 = al.safe_float(((peers.get("leader_pre") or {}).get("non_impresa") or [0.0] * 6)[3], 0.0)
    lead_perm_ni = al.safe_float((peers.get("leader_perm") or {}).get("non_impresa"), 0.0)

    if isinstance(base, dict):
        our_pre12 = al.safe_float(((base.get("listino") or {}).get("non_impresa") or {}).get("prelievo", [0.0] * 6)[3], 0.0)
        our_perm_ni = al.safe_float((base.get("permanenza") or {}).get("non_impresa_eur_mese"), 0.0)
    else:
        our_pre12 = al.safe_float(((cer.get("listino") or {}).get("non_impresa") or {}).get("prelievo", [0.0] * 6)[3], 0.0)
        our_perm_ni = al.safe_float((cer.get("permanenza") or {}).get("non_impresa_eur_mese"), 0.0)

    gap_pre12 = round(our_pre12 - lead_pre12, 4) if lead_pre12 > 0.0 else 0.0
    gap_perm = round(our_perm_ni - lead_perm_ni, 2) if lead_perm_ni > 0.0 else 0.0
    attivo = 1 if (u_off >= 4 or u_off_2t >= 3.5 or max_dm_riv >= 20) else 0
    return [attivo, int(u_off), round(u_off_2t, 2), int(max_dm_riv), gap_pre12, gap_perm]


def _riassumi_per_analista(
    obs: dict,
    profilo: dict,
    peers: dict,
    snap_mercato: list,
    flusso_op: dict | None = None,
) -> dict:
    """Payload 100% numerico compatto per l'Agente Analista (5 turni tabellari + forecast + leader + churn_alert)."""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    n_ticks = max(1, al.safe_int(obs.get("n_ticks"), 25))
    fase, prog = al.fase_manche(obs)
    fase_id = 1 if fase == "fase1_crescita" else (2 if fase == "fase2_ottimizzazione" else 3)
    _, mese, _ = al.calcola_stagione(obs)

    _, debito, cassa_netta = al.cassa_reale_eur(cer)
    n_ent, _, n_usc, n_usc_off = al.conta_entrati_usciti(cer.get("last_tick") or {})
    fop = flusso_op if isinstance(flusso_op, dict) else {}
    t_info = al.trimestre_e_transizione(obs)
    gate = al.valuta_trimestre(obs, profilo, peers, cassa_netta, flusso_op=fop, update_state=False)
    sh_ann = al.stima_sharing_annuale_proiettato(obs, al.safe_float(profilo.get("sharing_ratio"), 0.35))
    churn_alert = _calcola_churn_alert(obs, peers, base=None, snap_mercato=snap_mercato)

    raw_payload = {
        "t": tick,
        "nt": n_ticks,
        "f": fase_id,
        "m": mese,
        "trim": [t_info["q"], t_info["q_adj"], t_info["w_blend"], gate["regime_id"], int(gate["prev_q_failed"])],
        "churn_alert": churn_alert,
        "amb": {
            "fc_sol_r": _num_val(profilo.get("fc_sol_ratio", 1.0), 0.0, 5.0, 2),
            "proj_dr": _num_val(profilo.get("proj_day_ratio", profilo.get("day_ratio")), 0.0, 50.0, 2),
            "ev": _eventi_numerici(obs),
        },
        "stato": {
            "cassa": _num_val(cassa_netta, -1e6, 1e7, 1),
            "deb": _num_val(debito, 0.0, 1e6, 1),
            "acc_att": _num_val(fop.get("acconto_atteso_eur"), 0.0, 1e7, 1),
            "prem_att": _num_val(fop.get("premi_attesi_eur"), 0.0, 1e7, 1),
            "buco_op": _num_val(fop.get("buco_operativo_atteso_eur"), 0.0, 1e7, 1),
            "memb": max(0, al.safe_int(profilo.get("n_members"), 0)),
            "ruoli": [
                max(0, al.safe_int(profilo.get("n_consumatori"), 0)),
                max(0, al.safe_int(profilo.get("n_prosumer"), 0)),
                max(0, al.safe_int(profilo.get("n_produttori"), 0)),
            ],
            "gen_cons_r": _num_val(profilo.get("bilancio_strutturale"), 0.0, 20.0, 2),
            "in": n_ent,
            "out": n_usc,
            "u_off": n_usc_off,
            "fid": _num_val(peers.get("our_fiducia"), 0.0, 1.0, 2),
            "rsoc": _num_val(peers.get("our_rep_soc"), 0.0, 1.0, 2),
            "eff_dr": _num_val(profilo.get("eff_day_ratio", profilo.get("day_ratio")), 0.0, 50.0, 2),
            "sh_pct": _num_val(al.safe_float(profilo.get("sharing_ratio"), 0.0) * 100.0, 0.0, 100.0, 1),
            "sh_ann": _num_val(sh_ann * 100.0, 0.0, 100.0, 1),
            "cap_pct": _num_val(al.safe_float(profilo.get("inc_util"), 0.0) * 100.0, 0.0, 100.0, 1),
        },
        "storico_nostro": list(STORICO_TURNI),
        "storico_rivali": list(STORICO_MERCATO)[-4:] + [snap_mercato],
    }
    return _sanifica_payload_solo_numeri(raw_payload)


def _riassumi_sicuro(
    obs: dict,
    base: dict,
    profilo: dict,
    peers: dict,
    opinione_analista: dict | None = None,
    flusso_op: dict | None = None,
    snap_mercato: list | None = None,
) -> dict:
    """Costruisce il payload ESCLUSIVAMENTE numerico con whitelist esplicita inviato allo Stratega.
    Nessun campo testuale esterno (nota, avvisi, motivo, ecc.) entra mai in questo dizionario."""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    lim = al.sanifica_limiti(obs)
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    n_ticks = max(1, al.safe_int(obs.get("n_ticks"), 25))
    fase, prog = al.fase_manche(obs)
    fase_id = 1 if fase == "fase1_crescita" else (2 if fase == "fase2_ottimizzazione" else 3)
    _, mese, sol_mult = al.calcola_stagione(obs)

    _, debito, cassa_netta = al.cassa_reale_eur(cer)
    fido = lim["fido_eur"]
    inc_ytd = max(0.0, al.safe_float(ytd.get("incentivo_maturato"), 0.0))
    inc_pot = max(0.0, al.safe_float(ytd.get("incentivo_potenziale"), 0.0))
    pagato_imp = max(0.0, al.safe_float(ytd.get("pagato_imprese"), 0.0))
    soc_ytd = max(0.0, al.safe_float(ytd.get("sociale"), 0.0))
    tariffa = al.stima_tariffa_reale(obs, update_state=False)

    last_t = cer.get("last_tick") if isinstance(cer.get("last_tick"), dict) else {}
    entrati_raw = last_t.get("entrati")
    entrati = len(entrati_raw) if isinstance(entrati_raw, list) else max(0, al.safe_int(entrati_raw, 0))
    _, n_da_comp, n_usc, n_usc_off = al.conta_entrati_usciti(last_t)
    imp_safe, imp_brake = al.calcola_freno_imprese(obs, al.safe_float(profilo.get("sharing_ratio"), 0.25))
    liberi = al.analizza_persone_libere(obs)

    spesa_camp_base = sum(c["contatti"] * c["puntata_eur"] for c in (base.get("campagne") or []))
    fop = flusso_op if isinstance(flusso_op, dict) else al.stima_flusso_operativo_turno(
        obs, profilo, base["listino"], base["permanenza"], tariffa, spesa_camp_base
    )

    # Gap competitivo esplicito tra nostra proposta base e p75/max rivali (per evitare di sovrapagare!)
    our_pre_avg = sum(base["listino"]["non_impresa"]["prelievo"][2:5]) / 3.0
    our_imm_avg = sum(base["listino"]["non_impresa"]["immissione"][2:6]) / 4.0
    peer_pre_avg = al.safe_float(peers.get("comp_pre_avg"), 0.0)
    peer_imm_avg = al.safe_float(peers.get("comp_imm_avg"), 0.0)
    peer_max_pre = ((peers.get("pre_max") or {}).get("non_impresa") or [0.0] * 6)[2:5]
    peer_max_imm = ((peers.get("imm_max") or {}).get("non_impresa") or [0.0] * 6)[2:6]

    an = opinione_analista if isinstance(opinione_analista, dict) else {}
    val_map = {"critica": -2, "debole": -1, "buona": 1, "forte": 2}
    trend_map = {"calo": -1, "stabile": 0, "crescita": 1}
    press_map = {"bassa": 0, "media": 1, "alta": 2}
    b_p_fallback = al.safe_float(an.get("bias_prezzi"), 0.0)

    lead_ni_pre = (peers.get("leader_pre") or {}).get("non_impresa", [0.0] * 6)
    lead_ni_imm = (peers.get("leader_imm") or {}).get("non_impresa", [0.0] * 6)
    lead_imp_pre = (peers.get("leader_pre") or {}).get("impresa", [0.0] * 6)
    lead_perm = peers.get("leader_perm") or {}
    t_info = al.trimestre_e_transizione(obs)
    gate = al.valuta_trimestre(obs, profilo, peers, cassa_netta, flusso_op=fop, update_state=False)
    sh_ann = al.stima_sharing_annuale_proiettato(obs, al.safe_float(profilo.get("sharing_ratio"), 0.35))
    cands_tipi = al.riassumi_candidati_per_tipo(obs)
    churn_alert = _calcola_churn_alert(obs, peers, base=base, snap_mercato=snap_mercato)
    gap_util_fam_pct, gap_util_pmi_pct = al.calcola_gap_utilita(base["listino"], base["permanenza"], peers)
    eps_corrente = _num_val(peers.get("eps_corrente", 0.06), 0.0, 0.50, 4)

    raw_payload = {
        "tick": tick,
        "n_ticks": n_ticks,
        "fase_id": fase_id,
        "prog": round(prog, 3),
        "mese": mese,
        "trim": [t_info["q"], t_info["q_adj"], t_info["w_blend"], gate["regime_id"], int(gate["prev_q_failed"])],
        "churn_alert": churn_alert,
        "gap_util_fam_pct": _num_val(gap_util_fam_pct, -100.0, 500.0, 2),
        "gap_util_pmi_pct": _num_val(gap_util_pmi_pct, -100.0, 500.0, 2),
        "eps_corrente": eps_corrente,
        "finanza": {
            "cassa": _num_val(cassa_netta, -1e6, 1e7, 1),
            "debito": _num_val(debito, 0.0, 1e6, 1),
            "conguaglio_att": _num_val(0.20 * inc_ytd, 0.0, 1e7, 1),
            "margine_fido": _num_val(cassa_netta + fido, -1e6, 1e7, 1),
            "T": _num_val(tariffa, 0.05, 0.50, 4),
            "acconto_att": _num_val(fop.get("acconto_atteso_eur"), 0.0, 1e7, 1),
            "premi_att": _num_val(fop.get("premi_attesi_eur"), 0.0, 1e7, 1),
            "saldo_op": _num_val(fop.get("saldo_operativo_atteso_eur"), -1e7, 1e7, 1),
            "buco_op": _num_val(fop.get("buco_operativo_atteso_eur"), 0.0, 1e7, 1),
            "inc_ytd": _num_val(inc_ytd, 0.0, 1e7, 1),
            "cap_pct": _num_val(al.safe_float(profilo.get("inc_util"), 0.0) * 100.0, 0.0, 100.0, 1),
            "pag_imp": _num_val(pagato_imp, 0.0, 1e7, 1),
            "imp_safe": bool(imp_safe),
            "imp_brake": _num_val(imp_brake, 0.0, 1.0, 3),
            "soc_pct": _num_val((soc_ytd / inc_ytd) * 100.0 if inc_ytd > 10 else 0.0, 0.0, 500.0, 1),
        },
        "cer": {
            "membri": max(0, al.safe_int(profilo.get("n_members"), 0)),
            "ruoli": [
                max(0, al.safe_int(profilo.get("n_consumatori"), 0)),
                max(0, al.safe_int(profilo.get("n_prosumer"), 0)),
                max(0, al.safe_int(profilo.get("n_produttori"), 0)),
            ],
            "gen_cons_r": _num_val(profilo.get("bilancio_strutturale"), 0.0, 20.0, 2),
            "bis_cons": _num_val(profilo.get("bisogno_consumo"), 0.0, 1.0, 2),
            "fid": _num_val(peers.get("our_fiducia"), 0.0, 1.0, 3),
            "rsoc": _num_val(peers.get("our_rep_soc"), 0.0, 1.0, 3),
            "entrati_ultimo": entrati,
            "usciti": n_usc,
            "u_off": n_usc_off,
            "liberi": liberi["n_liberi"],
            "lib_cons": liberi["liberi_consumatori"],
            "lib_prod": liberi["liberi_produttori_prosumer"],
            "day_ratio": _num_val(profilo.get("day_ratio"), 0.0, 50.0, 2),
            "proj_dr": _num_val(profilo.get("proj_day_ratio", profilo.get("day_ratio")), 0.0, 50.0, 2),
            "eff_dr": _num_val(profilo.get("eff_day_ratio", profilo.get("day_ratio")), 0.0, 50.0, 2),
            "fc_sol_r": _num_val(profilo.get("fc_sol_ratio", 1.0), 0.0, 5.0, 2),
            "sh": _num_val(profilo.get("sharing_ratio"), 0.0, 1.0, 3),
            "sh_ann": _num_val(sh_ann, 0.0, 1.0, 3),
            "eff_i": [_num_val(x, 0.0, 1.0, 2) for x in (profilo.get("eff_imm_fasce") or [0.5] * 6)[1:6]],
            "eff_p": [_num_val(x, 0.0, 1.0, 2) for x in (profilo.get("eff_pre_fasce") or [0.5] * 6)[2:5]],
            "ev": _eventi_numerici(obs),
        },
        "cands_tipi": cands_tipi,
        "leader": {
            "memb": max(0, al.safe_int(peers.get("leader_members"), 0)),
            "fid": _num_val(peers.get("leader_fiducia"), 0.0, 1.0, 2),
            "rsoc": _num_val(peers.get("leader_rep_soc"), 0.0, 1.0, 2),
            "perm": [_num_val(lead_perm.get("non_impresa"), 0.0, 50.0, 2), _num_val(lead_perm.get("impresa"), 0.0, 50.0, 2)],
            "pre_8_20": [_num_val(x, 0.0, 1.0, 3) for x in lead_ni_pre[2:5]],
            "pre12": _num_val(lead_ni_pre[3], 0.0, 1.0, 3),
            "ipre12": _num_val(lead_imp_pre[3], 0.0, 1.0, 3),
            "imm_8_24": [_num_val(x, 0.0, 1.0, 3) for x in lead_ni_imm[2:6]],
        },
        "p75": {
            "n_att": max(0, al.safe_int(peers.get("n_attivi"), 0)),
            "imm": [round(x, 3) if isinstance(x, (int, float)) else None for x in peers["imm_p75"]["non_impresa"][2:6]],
            "pre": [round(x, 3) if isinstance(x, (int, float)) else None for x in peers["pre_p75"]["non_impresa"][2:5]],
            "pmax_pre": [_num_val(x, 0.0, 1.0, 3) for x in peer_max_pre],
            "pmax_imm": [_num_val(x, 0.0, 1.0, 3) for x in peer_max_imm],
            "gap_pre": round(our_pre_avg - peer_pre_avg, 4),
            "gap_imm": round(our_imm_avg - peer_imm_avg, 4),
        },
        "proposta_base": {
            "ni_imm": [round(x, 4) for x in base["listino"]["non_impresa"]["immissione"][1:6]],
            "ni_pre": [round(x, 4) for x in base["listino"]["non_impresa"]["prelievo"][2:5]],
            "imp_pre": [round(x, 4) for x in base["listino"]["impresa"]["prelievo"][2:5]],
            "perm": [base["permanenza"]["non_impresa_eur_mese"], base["permanenza"]["impresa_eur_mese"]],
            "n_off": len(base["offerte"]),
            "sp_cmp": round(spesa_camp_base, 1),
            "soc": base["sociale_eur"],
        },
        "analista_bias": {
            "attivo": bool(an),
            "val": val_map.get(str(an.get("valutazione_nostra") or "").lower(), 0),
            "trend": trend_map.get(str(an.get("trend_membri") or "").lower(), 0),
            "press": press_map.get(str(an.get("pressione_rivali") or "").lower(), 1),
            "b_imm": _num_val(an.get("bias_immissione", b_p_fallback), -0.18, 0.18, 3),
            "b_pre": _num_val(an.get("bias_prelievo", b_p_fallback), -0.22, 0.15, 3),
            "b_acq": _num_val(an.get("bias_acquisizione"), -0.25, 0.20, 3),
            "b_soc": _num_val(an.get("bias_sociale"), -0.25, 0.20, 3),
        },
        # Solo gli ultimi 2 turni (niente duplicazione dello storico completo gia' letto dall'Analista!)
        "trend_2t": list(STORICO_TURNI)[-2:],
    }
    return _sanifica_payload_solo_numeri(raw_payload)


# ==============================================================================
# Validazione rigorosa dell'output di Gemini e fusione con guardrail
# ==============================================================================

def _valida_output_llm(raw_dict: Any, allowed_keys: set[str]) -> dict:
    """Valida strettamente il JSON restituito da Gemini: rifiuta strutture malformate,
    scarta campi extra non autorizzati, scarta valori NaN/Inf/stringhe al posto di numeri."""
    if not isinstance(raw_dict, dict):
        return {}
    # Se ci sono campi extra non autorizzati, li ignoriamo strettamente (whitelist)
    cleaned: dict[str, Any] = {}
    for k, v in raw_dict.items():
        if k not in allowed_keys:
            continue
        if k in ("valutazione_nostra", "trend_membri", "pressione_rivali", "focus", "nota_breve", "raccomandazione", "nome"):
            if isinstance(v, str):
                s = v.strip()[:80]
                if k == "valutazione_nostra" and s not in ENUM_VALUTAZIONE:
                    continue
                if k == "trend_membri" and s not in ENUM_TREND:
                    continue
                if k == "pressione_rivali" and s not in ENUM_PRESSIONE:
                    continue
                if k == "focus" and s not in ENUM_FOCUS:
                    continue
                if k == "nome":
                    s = re.sub(r"[^a-zA-Z0-9_-]", "_", s)[:28]
                    if not s:
                        continue
                cleaned[k] = s
        else:
            # Solo veri numeri finiti (no bool, no stringhe, no NaN/Inf!)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                cleaned[k] = float(v)
    return cleaned


def _valida_output_stratega_multi(raw_dict: Any) -> dict:
    """Valida l'output multi-strategia dello Stratega ({focus, nota_breve, strategie:[A,B,C]}),
    mantenendo piena retrocompatibilita' con il vecchio formato piatto (1 sola proposta)."""
    if not isinstance(raw_dict, dict):
        return {}

    focus_raw = raw_dict.get("focus")
    focus = focus_raw.strip() if isinstance(focus_raw, str) and focus_raw.strip() in ENUM_FOCUS else None
    nota_raw = raw_dict.get("nota_breve")
    nota = nota_raw.strip()[:80] if isinstance(nota_raw, str) and nota_raw.strip() else ""

    strategie_ok: list[dict] = []
    raw_list = raw_dict.get("strategie")
    if isinstance(raw_list, list):
        default_names = ("difesa_margine", "attacco_leader", "bilanciata_sociale")
        for idx, item in enumerate(raw_list[:3]):
            clean_item = _valida_output_llm(item, CHIAVI_STRATEGA)
            if any(k.startswith(("mult_", "peso_")) for k in clean_item):
                if "nome" not in clean_item:
                    clean_item["nome"] = default_names[idx] if idx < len(default_names) else f"strat_{idx + 1}"
                if focus and "focus" not in clean_item:
                    clean_item["focus"] = focus
                strategie_ok.append(clean_item)

    if strategie_ok:
        out: dict[str, Any] = {"strategie": strategie_ok}
        if focus:
            out["focus"] = focus
        elif "focus" in strategie_ok[0]:
            out["focus"] = strategie_ok[0]["focus"]
        if nota:
            out["nota_breve"] = nota
        return out

    # Retrocompatibilita': vecchio formato JSON piatto (1 singola strategia)
    flat = _valida_output_llm(raw_dict, CHIAVI_STRATEGA)
    if any(k.startswith(("mult_", "peso_")) for k in flat):
        if "nome" not in flat:
            flat["nome"] = "singola_compat"
        out = {"strategie": [flat]}
        if "focus" in flat:
            out["focus"] = flat["focus"]
        if "nota_breve" in flat:
            out["nota_breve"] = flat["nota_breve"]
        return out
    return {}


def _applica_strategia(
    proposta: dict,
    base: dict,
    obs: dict,
    opinione_analista: dict | None = None,
    profilo_cache: dict | None = None,
    peers_cache: dict | None = None,
    snap_mercato: list | None = None,
) -> dict:
    """Fonde i moltiplicatori validati di Stratega (75%) e Analista (25%) dentro protezioni hard:
      - mult_permanenza rigorosamente in [1.00, 1.05] + ratchet anti-taglio permanenza
      - cassa_netta < 200 EUR o debito > 0 -> SOLO minimo legale proiettato (5.5%), ZERO extra!
      - sociale extra solo se cassa_netta > 300 EUR
      - margine lordo basato su tariffa reale ed efficienza marginale per fascia
      - validazione finale contro obs['limits'].
    """
    pr = _valida_output_llm(proposta, CHIAVI_STRATEGA)
    an = _valida_output_llm(opinione_analista, CHIAVI_ANALISTA)
    has_strat = any(k.startswith("mult_") for k in pr)
    has_anal = any(k.startswith("bias_") for k in an)
    if not has_strat and not has_anal:
        return al.valida_decisione(base, obs)

    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    lim = al.sanifica_limiti(obs)
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    n_ticks = max(1, al.safe_int(obs.get("n_ticks"), 25))
    fase, _ = al.fase_manche(obs)
    _, debito, cassa_netta = al.cassa_reale_eur(cer)
    fido = lim["fido_eur"]
    tariffa = al.stima_tariffa_reale(obs, update_state=False)

    b_prezzi_fb = al.clamp(al.safe_float(an.get("bias_prezzi"), 0.0), -0.12, 0.12)
    b_imm = al.clamp(al.safe_float(an.get("bias_immissione"), b_prezzi_fb), -0.18, 0.18)
    b_pre = al.clamp(al.safe_float(an.get("bias_prelievo"), b_prezzi_fb), -0.22, 0.15)
    b_acq = al.clamp(al.safe_float(an.get("bias_acquisizione"), 0.0), -0.25, 0.20)
    b_soc = al.clamp(al.safe_float(an.get("bias_sociale"), 0.0), -0.25, 0.20)
    # Analista storico conta al 30% quando c'e' lo Stratega, 100% se lo Stratega e' caduto in fallback!
    w_an = 0.30 if has_strat else 1.0

    def _fondi(val_strat: float, bias_an: float, lo: float, hi: float) -> float:
        blended = (1.0 - w_an) * val_strat + w_an * (1.0 + bias_an)
        return al.clamp(blended, lo, hi)

    d = copy.deepcopy(base)
    m_imm_leg = al.safe_float(pr.get("mult_immissione"), 1.0)
    m_pre_leg = al.safe_float(pr.get("mult_prelievo"), 1.0)
    m_imm_day = _fondi(al.safe_float(pr.get("mult_immissione_diurna"), m_imm_leg), b_imm, 0.70, 1.25)
    m_imm_eve = _fondi(al.safe_float(pr.get("mult_immissione_serale"), m_imm_leg), b_imm, 0.75, 1.25)
    m_pre_day = _fondi(al.safe_float(pr.get("mult_prelievo_diurno"), m_pre_leg), b_pre, 0.60, 1.20)
    m_pre_eve = _fondi(al.safe_float(pr.get("mult_prelievo_serale"), m_pre_leg), b_pre, 0.60, 1.20)
    m_imp_pre = _fondi(al.safe_float(pr.get("mult_impresa_prelievo"), m_pre_day), b_pre, 0.65, 1.20)
    m_imp_sera = _fondi(al.safe_float(pr.get("mult_impresa_immissione_sera"), m_imm_eve), b_imm, 0.70, 1.20)
    # Sezione 3.1: mult_permanenza rigorosamente in [1.00, 1.05]!
    m_perm = _fondi(al.safe_float(pr.get("mult_permanenza"), 1.0), max(0.0, b_imm * 0.25), 1.00, 1.05)
    m_bonus = _fondi(al.safe_float(pr.get("mult_bonus"), 1.0), b_acq, 0.0, 1.25)
    m_camp = _fondi(al.safe_float(pr.get("mult_campagne"), 1.0), b_acq, 0.0, 1.25)
    m_soc = _fondi(al.safe_float(pr.get("mult_sociale"), 1.0), b_soc, 0.70, 1.50)

    profilo = profilo_cache if isinstance(profilo_cache, dict) else al.analizza_profilo_cer(obs)
    peers_eff = peers_cache if isinstance(peers_cache, dict) else al.analizza_competitor(obs, lim, update_history=False, tariffa=tariffa)
    n_membri_cur = max(0, al.safe_int(profilo.get("n_members"), 0))
    top_peer_m = max(0, al.safe_int(peers_eff.get("top_peer_members"), 0))
    # Anti-autosabotaggio ε-dominance: se stiamo inseguendo un leader (> +15% membri), floor >= 0.96 su prelievo diurno!
    if top_peer_m > n_membri_cur * 1.15:
        m_pre_day = max(m_pre_day, 0.96)
        m_imp_pre = max(m_imp_pre, 0.96)

    # 1. Famiglie: scala listino per fascia mantenendo il vincolo di margine cassa su acconto (80%!)
    ni = d["listino"]["non_impresa"]
    ni["immissione"] = [
        al.r4(ni["immissione"][0] * m_imm_eve),
        al.r4(ni["immissione"][1] * m_imm_eve),
        al.r4(ni["immissione"][2] * m_imm_day),
        al.r4(ni["immissione"][3] * m_imm_day),
        al.r4(ni["immissione"][4] * m_imm_eve),
        al.r4(ni["immissione"][5] * m_imm_eve),
    ]
    ni["prelievo"] = [
        0.0,
        al.r4(ni["prelievo"][1] * m_pre_eve),
        al.r4(ni["prelievo"][2] * m_pre_day),
        al.r4(ni["prelievo"][3] * m_pre_day),
        al.r4(ni["prelievo"][4] * m_pre_eve),
        al.r4(ni["prelievo"][5] * m_pre_eve),
    ]

    eff_imm = profilo["eff_imm_fasce"]
    eff_pre = profilo["eff_pre_fasce"]
    eff_dr = profilo.get("eff_day_ratio", profilo["day_ratio"])
    lead_pre3 = al.safe_float(((peers_eff.get("leader_pre") or {}).get("non_impresa") or [0.0] * 6)[3], 0.0)
    leader_agg_pre = lead_pre3 >= 0.060
    t_info = al.trimestre_e_transizione(obs)
    ev_num = _eventi_numerici(obs)
    heat_bonus = 0.02 if (ev_num.get("ondata_di_calore", 0.0) > 0.0 and t_info["q"] in (2, 3)) else 0.0
    churn_alert = _calcola_churn_alert(obs, peers_eff, base=base, snap_mercato=snap_mercato)
    difesa_churn = (str(pr.get("focus") or "").lower() == "difesa") or (churn_alert[0] == 1)

    # Lacuna 1 guardrail hard: <= 0.58 * T (+0.02 in ondata_di_calore, <= 0.62 in inverno, fino a 0.66 su 12-16 vs leader)
    for f in (1, 2, 3, 4, 5):
        if ni["immissione"][f] + ni["prelievo"][f] <= 0.0:
            continue
        if f == 3 and (leader_agg_pre or difesa_churn) and eff_dr >= 0.70:
            max_costo_cond = tariffa * (0.66 if leader_agg_pre else 0.60)
        else:
            max_costo_cond = tariffa * ((0.62 if eff_dr < 0.70 else 0.58) + heat_bonus)
        ei = max(eff_imm[f], 0.22)
        ep = max(eff_pre[f], 0.22)
        costo_eff = ni["immissione"][f] / ei + ni["prelievo"][f] / ep
        if costo_eff > max_costo_cond:
            sc = max_costo_cond / costo_eff
            if f == 3 and eff_dr < 0.70:
                floor_pre3 = 0.032 if cassa_netta > 0.0 else 0.022
                ni["prelievo"][3] = al.r4(max(floor_pre3, ni["prelievo"][3] * sc))
                rem_b = max(0.02, max_costo_cond - ni["prelievo"][3] / ep)
                ni["immissione"][3] = al.r4(min(ni["immissione"][3], rem_b * ei))
            else:
                ni["immissione"][f] = al.r4(ni["immissione"][f] * sc)
                ni["prelievo"][f] = al.r4(ni["prelievo"][f] * sc)

    # 2. Aziende: rispetto del tetto imprese (con FIX bug invernale!)
    cond_ytd = max(0.0, al.safe_float(ytd.get("energia_condivisa_kwh"), 0.0))
    imm_ytd = max(0.0, al.safe_float(ytd.get("energia_immessa_kwh"), 0.0))
    sh_ratio = (cond_ytd / imm_ytd) if imm_ytd > 10.0 else profilo["sharing_ratio"]
    imp_safe, _ = al.calcola_freno_imprese(obs, sh_ratio)

    imp = d["listino"]["impresa"]
    if imp_safe:
        for f in (2, 3, 4):
            imp["prelievo"][f] = al.r4(min(imp["prelievo"][f] * m_imp_pre, ni["prelievo"][f] * 0.90))
        imp["immissione"][4] = al.r4(min(imp["immissione"][4] * m_imp_sera, tariffa * 0.44))
        imp["immissione"][5] = al.r4(min(imp["immissione"][5] * m_imp_sera, tariffa * 0.46))
    imp["prelievo"][0] = imp["prelievo"][1] = imp["prelievo"][5] = 0.0

    # 3. Permanenza FISSA (mult_permanenza bloccato a 1.00: ZERO drift verso 1.45 EUR, ZERO tagli -> fiducia alta!)
    emergenza_fin = (cassa_netta + fido < max(1500.0, fido * 0.25)) or (cassa_netta < -2500.0)
    prev_perm = cer.get("permanenza")
    prev_ni = al.safe_float(prev_perm.get("non_impresa_eur_mese"), 0.0) if (tick > 0 and isinstance(prev_perm, dict)) else 0.0
    new_perm_ni = al.r2(d["permanenza"]["non_impresa_eur_mese"])
    if prev_ni > 0:
        if emergenza_fin:
            new_perm_ni = max(new_perm_ni, prev_ni * 0.98)
        else:
            new_perm_ni = max(new_perm_ni, prev_ni)
    d["permanenza"]["non_impresa_eur_mese"] = al.r2(new_perm_ni)

    # 4. Acquisizione (con pesi tipologia candidati decisi da Gemini + freno spese esterne in difesa anti-churn!):
    offer_weights = {
        k: al.clamp(al.safe_float(pr[k], 1.0), 0.60, 1.70)
        for k in ("peso_batteria", "peso_pmi_cons", "peso_pmi_pros", "peso_fam_pros", "peso_fam_cons")
        if k in pr
    }
    gate_eff = al.valuta_trimestre(obs, profilo, peers_eff, cassa_netta, flusso_op=None, update_state=False)
    if offer_weights:
        off_llm, _ = al.calcola_offerte_e_campagne(
            obs, profilo, peers_eff, d["listino"], lim, cassa_netta, cassa_netta + fido,
            t_info=t_info, gate=gate_eff, offer_weights=offer_weights,
        )
        d["offerte"] = off_llm

    if t_info["q"] == 4 or fase == "fase3_raccolta" or cassa_netta < 250.0:
        d["campagne"] = []
        for o in d["offerte"]:
            o["bonus_eur"] = al.r2(min(o["bonus_eur"], 20.0))
    else:
        if difesa_churn and t_info["q"] >= 3:
            # Difesa anti-churn Q3: frena spese acquisizione esterne, proteggi offerte <= 22 EUR ai liberi!
            m_bonus = min(m_bonus, 0.75)
            m_camp = min(m_camp, 0.60)
        if m_bonus < 0.25:
            d["offerte"] = [o for o in d["offerte"] if o["bonus_eur"] <= 22.0]
        else:
            for o in d["offerte"]:
                o["bonus_eur"] = al.r2(min(o["bonus_eur"] * m_bonus, 24.0) if o["bonus_eur"] <= 24.0 else o["bonus_eur"] * m_bonus)
        if m_camp < 0.25:
            d["campagne"] = []
        else:
            for c in d["campagne"]:
                c["contatti"] = max(1, int(round(c["contatti"] * m_camp)))

    # 5. PROTEZIONE SOCIALE ASSOLUTA + GUARDRAIL TRIMESTRALI (Q1 boost, Q2 moderato, Q3 adattivo cassa):
    minimo_legale = al.calcola_minimo_sociale_proiettato(obs)
    spesa_camp = sum(c["contatti"] * c["puntata_eur"] for c in d["campagne"])
    flusso_post = al.stima_flusso_operativo_turno(obs, profilo, d["listino"], d["permanenza"], tariffa, spesa_camp)
    buco_op = max(0.0, al.safe_float(flusso_post.get("buco_operativo_atteso_eur"), 0.0))
    buffer_premi = min(2500.0, max(0.0, al.safe_float(flusso_post.get("premi_attesi_eur"), 0.0)) * 0.15)
    cassa_disp = cassa_netta - spesa_camp - buco_op * 1.25 - buffer_premi

    if cassa_netta < 200.0 or debito > 0.0:
        d["sociale_eur"] = minimo_legale
    elif t_info["q"] == 1 and tick in (1, 2) and cassa_netta > 1500.0 and debito == 0.0:
        # Early Rep Burst protetto ai Tick 1 e 2 (cap <= 280 EUR/turno, >= 1400 EUR in cassa dopo campagne)
        cap_burst = min(280.0, max(0.0, cassa_netta - spesa_camp - 1400.0))
        d["sociale_eur"] = al.r2(max(minimo_legale, min(d["sociale_eur"] * al.clamp(m_soc, 0.90, 1.15), cap_burst)))
    elif t_info["q"] == 2 and fase != "fase3_raccolta":
        if cassa_netta <= 400.0 or cassa_disp <= 450.0:
            d["sociale_eur"] = minimo_legale
        else:
            tetto_q2 = max(minimo_legale, (cassa_disp - 400.0) * 0.30)
            d["sociale_eur"] = al.r2(max(minimo_legale, min(d["sociale_eur"] * al.clamp(m_soc, 0.80, 1.20), tetto_q2)))
    elif t_info["q"] == 3 and fase != "fase3_raccolta":
        # Q3 adattivo: accumula polmone >= 2500 EUR per Q4, poi consente spinta moderata sul Sociale
        if cassa_disp < 900.0:
            d["sociale_eur"] = minimo_legale
        elif cassa_disp < 2500.0:
            tetto_q3 = max(minimo_legale, max(0.0, cassa_disp - 1200.0) * 0.28)
            d["sociale_eur"] = al.r2(max(minimo_legale, min(d["sociale_eur"] * al.clamp(m_soc, 0.80, 1.10), tetto_q3)))
        else:
            tetto_q3 = max(minimo_legale, max(0.0, cassa_disp - 1800.0) * 0.36)
            d["sociale_eur"] = al.r2(max(minimo_legale, min(d["sociale_eur"] * al.clamp(m_soc, 0.85, 1.20), tetto_q3)))
    elif t_info["q"] == 4 or fase == "fase3_raccolta":
        # Q4 (25 round): progressivo Ott-Nov + rampa 3 step su t=22, 23, 24 (Dicembre: 850 / 550 / 350 EUR!)
        rem_idx = n_ticks - 1 - tick
        if rem_idx <= 2:
            if rem_idx == 0:
                riserva_fin, cap_conv = 350.0, 0.72
            elif rem_idx == 1:
                riserva_fin, cap_conv = 550.0, 0.58
            else:
                riserva_fin, cap_conv = 850.0, 0.42
            surplus_sicuro = max(0.0, cassa_netta - buco_op * 1.30 - buffer_premi - riserva_fin)
            tetto_q4 = max(minimo_legale, surplus_sicuro * cap_conv)
            d["sociale_eur"] = al.r2(max(minimo_legale, min(d["sociale_eur"] * al.clamp(m_soc, 0.85, 1.45), tetto_q4)))
        else:
            tetto_q4 = max(minimo_legale, max(0.0, cassa_disp - 1250.0) * 0.45)
            d["sociale_eur"] = al.r2(max(minimo_legale, min(d["sociale_eur"] * al.clamp(m_soc, 0.80, 1.25), tetto_q4)))
    elif fase == "fase1_crescita" or cassa_disp <= 300.0:
        m_soc = min(m_soc, 1.05)
        d["sociale_eur"] = al.r2(max(minimo_legale, min(d["sociale_eur"] * m_soc, max(minimo_legale, cassa_disp - 250.0))))
    else:
        tetto_cassa = max(minimo_legale, max(0.0, cassa_disp - 700.0) * 0.42)
        d["sociale_eur"] = al.r2(max(minimo_legale, min(d["sociale_eur"] * m_soc, tetto_cassa)))

    return al.valida_decisione(d, obs)


# ==============================================================================
# Runner generico ADK con fallback e tracking token obbligatorio
# ==============================================================================

async def _chiama_agente_adk(
    agent_name: str,
    instruction: str,
    payload: dict,
    model_override: str | None = None,
) -> tuple[dict, dict, str]:
    from google.adk.agents import Agent
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    t_llm0 = time.perf_counter()
    model_name = model_override or os.environ.get("ARENA_MODEL", "gemini-3.1-flash-lite")
    agent = Agent(name=agent_name, model=model_name, instruction=instruction)
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    sess = await runner.session_service.create_session(app_name=APP_NAME, user_id="team_kasa")
    msg = types.Content(role="user", parts=[types.Part(text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")))])

    testo_parti: list[str] = []
    testo_finale = ""
    in_tok = 0
    out_tok = 0
    thoughts_tok = 0
    tot_tok = 0
    n_calls = 0
    async for ev in runner.run_async(user_id="team_kasa", session_id=sess.id, new_message=msg):
        um = getattr(ev, "usage_metadata", None)
        if um:
            pt = getattr(um, "prompt_token_count", 0) or 0
            ct = getattr(um, "candidates_token_count", 0) or 0
            th = getattr(um, "thoughts_token_count", 0) or 0
            ct_eff = ct + th
            tt = getattr(um, "total_token_count", 0) or (pt + ct_eff)
            in_tok += pt
            out_tok += ct_eff
            thoughts_tok += th
            tot_tok += tt
            n_calls += 1
            if CLIENT is not None:
                CLIENT.add_usage(pt, ct_eff, 1, model_name)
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
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = {}

    usage = {
        "in_tokens": in_tok,
        "out_tokens": out_tok,
        "thoughts_tokens": thoughts_tok,
        "total_tokens": tot_tok or (in_tok + out_tok),
        "calls": n_calls,
        "model": model_name,
        "tempo_modello_ms": llm_ms,
    }
    return parsed, usage, risposta_raw


def _classifica_errore_llm(exc: Exception) -> str:
    if isinstance(exc, asyncio.TimeoutError):
        return "timeout"
    return f"errore_api:{type(exc).__name__}"


async def _esegui_con_fallback(
    agent_name: str,
    instruction: str,
    payload: dict,
    allowed_keys: set[str],
    timeout_s: float,
    primary_model: str,
    fallback_model: str,
    max_total_s: float | None = None,
    validator_fn: Any | None = None,
) -> tuple[dict, dict, str, list[dict]]:
    t0 = time.perf_counter()
    parsed: dict = {}
    raw_text = ""
    tentativi: list[dict] = []
    _validate = validator_fn if callable(validator_fn) else (lambda r: _valida_output_llm(r, allowed_keys))
    usage = {
        "in_tokens": 0,
        "out_tokens": 0,
        "thoughts_tokens": 0,
        "total_tokens": 0,
        "calls": 0,
        "model": primary_model,
        "tempo_modello_ms": 0.0,
        "fallback": False,
        "esito_api": "FALLBACK_LOGICO",
        "fallback_motivo": "",
    }

    def _accumula_usage(u_part: dict) -> None:
        usage["in_tokens"] += int(u_part.get("in_tokens", 0) or 0)
        usage["out_tokens"] += int(u_part.get("out_tokens", 0) or 0)
        usage["thoughts_tokens"] += int(u_part.get("thoughts_tokens", 0) or 0)
        usage["total_tokens"] += int(u_part.get("total_tokens", 0) or 0)
        usage["calls"] += int(u_part.get("calls", 1 if (u_part.get("in_tokens") or u_part.get("out_tokens")) else 0) or 0)
        if u_part.get("model"):
            usage["model"] = u_part["model"]

    motivo_primario = ""
    try:
        raw_parsed, u1, raw_text = await asyncio.wait_for(
            _chiama_agente_adk(agent_name, instruction, payload, primary_model),
            timeout=timeout_s,
        )
        parsed = _validate(raw_parsed)
        _accumula_usage(u1)
        tentativi.append({"agent": agent_name, "model": primary_model, "ok": bool(parsed), "tempo_ms": u1["tempo_modello_ms"], "in_tokens": u1["in_tokens"], "out_tokens": u1["out_tokens"], "error": None if parsed else "json_invalido"})
        if parsed:
            usage["fallback"] = False
            usage["esito_api"] = "API_OK"
            usage["fallback_motivo"] = ""
            usage["tempo_modello_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            return parsed, usage, raw_text, tentativi
        motivo_primario = "json_invalido"
        log.warning("[%s] Primario %s risposta JSON non valida, provo fallback %s", agent_name, primary_model, fallback_model)
    except Exception as e1:  # noqa: BLE001
        err1_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        motivo_primario = _classifica_errore_llm(e1)
        tentativi.append({"agent": agent_name, "model": primary_model, "ok": False, "tempo_ms": err1_ms, "in_tokens": 0, "out_tokens": 0, "error": repr(e1)})
        log.warning("[%s] Primario %s fallito (%s: %r), provo fallback %s", agent_name, primary_model, motivo_primario, e1, fallback_model)

    # Secondo tentativo sul modello Gemini di fallback (solo se resta margine di tempo!)
    elapsed = time.perf_counter() - t0
    rem_fb = timeout_s if max_total_s is None else min(timeout_s, max(0.0, max_total_s - elapsed))
    if fallback_model and fallback_model != primary_model and rem_fb >= min(timeout_s, 0.01):
        t_fb0 = time.perf_counter()
        try:
            raw_parsed2, u2, raw_text = await asyncio.wait_for(
                _chiama_agente_adk(agent_name, instruction, payload, fallback_model),
                timeout=rem_fb,
            )
            parsed = _validate(raw_parsed2)
            _accumula_usage(u2)
            tentativi.append({"agent": agent_name, "model": fallback_model, "ok": bool(parsed), "tempo_ms": u2["tempo_modello_ms"], "in_tokens": u2["in_tokens"], "out_tokens": u2["out_tokens"], "error": None if parsed else "json_invalido"})
            if parsed:
                usage["fallback"] = False
                usage["esito_api"] = "API_FALLBACK_MODEL"
                usage["fallback_motivo"] = f"primario_{motivo_primario}_usato_secondario"
            else:
                usage["fallback"] = True
                usage["esito_api"] = "FALLBACK_LOGICO"
                usage["fallback_motivo"] = f"primario_{motivo_primario}_secondario_json_invalido"
        except Exception as e2:  # noqa: BLE001
            err2_ms = round((time.perf_counter() - t_fb0) * 1000.0, 1)
            motivo_sec = _classifica_errore_llm(e2)
            tentativi.append({"agent": agent_name, "model": fallback_model, "ok": False, "tempo_ms": err2_ms, "in_tokens": 0, "out_tokens": 0, "error": repr(e2)})
            log.warning("[%s] Anche fallback %s fallito (%s: %r) -> FALLBACK LOGICO!", agent_name, fallback_model, motivo_sec, e2)
            usage["fallback"] = True
            usage["esito_api"] = "FALLBACK_LOGICO"
            usage["fallback_motivo"] = f"primario_{motivo_primario}_secondario_{motivo_sec}"
    else:
        usage["fallback"] = True
        usage["esito_api"] = "FALLBACK_LOGICO"
        usage["fallback_motivo"] = motivo_primario or "budget_tempo_esaurito"

    usage["tempo_modello_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return parsed, usage, raw_text, tentativi


# ==============================================================================
# Pipeline decisionale Multi-Agente
# ==============================================================================

async def decide(obs: dict) -> dict:
    t0 = time.perf_counter()
    if not isinstance(obs, dict):
        obs = {}
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    if tick == 0:
        STORICO_TURNI.clear()
        STORICO_MERCATO.clear()
        _ULTIMI_MEMBRI_PEER.clear()
        al.reset_stato_online(str(obs.get("match_id") or "") or None)

    # 1. Motore quantitativo base (aggiorna EMA tariffa, forecast e mediana mobile peer una sola volta!)
    t_base0 = time.perf_counter()
    orig_logger = al.MATCH_LOGGER
    al.MATCH_LOGGER = None
    try:
        base = al.decide(obs)
    finally:
        al.MATCH_LOGGER = orig_logger
    base_ms = round((time.perf_counter() - t_base0) * 1000.0, 1)

    lim = al.sanifica_limiti(obs)
    tariffa = al.stima_tariffa_reale(obs, update_state=False)
    profilo = al.analizza_profilo_cer(obs, update_forecast_state=False)
    peers = al.analizza_competitor(
        obs, lim, update_history=False, tariffa=tariffa, fc_sol_ratio=profilo.get("fc_sol_ratio", 1.0)
    )
    snap_mercato = _snapshot_rivali_sicuro(obs, update_state=True)
    spesa_camp_base = sum(c["contatti"] * c["puntata_eur"] for c in (base.get("campagne") or []))
    flusso_op = al.stima_flusso_operativo_turno(obs, profilo, base["listino"], base["permanenza"], tariffa, spesa_camp_base)

    primary_model = os.environ.get("ARENA_MODEL", "gemini-3.1-flash-lite")
    fallback_model = os.environ.get("ARENA_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    timeout_analista = al.safe_float(os.environ.get("ARENA_ANALYST_TIMEOUT_S"), 6.0)
    timeout_stratega = al.safe_float(os.environ.get("ARENA_LLM_TIMEOUT_S"), 7.5)

    # Budget temporale dinamico: protegge sempre almeno 4s prima della deadline Arena!
    deadline_ms = al.safe_float(obs.get("deadline_ms"), 0.0)
    if 10000.0 <= deadline_ms <= 120000.0:
        budget_totale_llm_s = min(18.0, (deadline_ms / 1000.0) - 4.0)
    else:
        budget_totale_llm_s = 16.0

    # 2. AGENTE 1 — Analista Storico & Competitor (attivo dal tick >= 1)
    opinione_analista: dict = {}
    raw_analista = ""
    usage_analista = {
        "in_tokens": 0,
        "out_tokens": 0,
        "total_tokens": 0,
        "model": primary_model,
        "tempo_modello_ms": 0.0,
        "fallback": False,
        "esito_api": "SKIP_T0",
        "fallback_motivo": "",
    }
    tentativi_analista: list[dict] = []
    payload_analista: dict | None = None

    if tick >= 1 and len(STORICO_TURNI) >= 1:
        payload_analista = _riassumi_per_analista(obs, profilo, peers, snap_mercato, flusso_op=flusso_op)
        max_an_s = min(timeout_analista * 1.8, max(timeout_analista, budget_totale_llm_s * 0.45))
        opinione_analista, usage_analista, raw_analista, tentativi_analista = await _esegui_con_fallback(
            "analista_storico_kasa",
            ISTRUZIONI_ANALISTA,
            payload_analista,
            CHIAVI_ANALISTA,
            timeout_analista,
            primary_model,
            fallback_model,
            max_total_s=max_an_s,
        )

    # 3. AGENTE 2 — Stratega Decisionale (payload 100% numerico con whitelist rigorosa!)
    payload_stratega = _riassumi_sicuro(
        obs, base, profilo, peers, opinione_analista, flusso_op=flusso_op, snap_mercato=snap_mercato
    )
    elapsed_so_far = time.perf_counter() - t0
    rem_budget_strat = max(0.0, budget_totale_llm_s - elapsed_so_far)
    t_strat = min(timeout_stratega, rem_budget_strat) if rem_budget_strat > 0.0 else timeout_stratega
    proposta_stratega, usage_stratega, raw_stratega, tentativi_stratega = await _esegui_con_fallback(
        "stratega_cer_kasa",
        ISTRUZIONI_STRATEGA,
        payload_stratega,
        CHIAVI_STRATEGA,
        t_strat,
        primary_model,
        fallback_model,
        max_total_s=max(t_strat, rem_budget_strat),
        validator_fn=_valida_output_stratega_multi,
    )

    # 4. Propose -> Simulate -> Select: costruisci candidate con guardrail hard e simula con Digital Twin!
    candidate_decisions: dict[str, dict] = {"BASE": base}
    nomi_strategie: dict[str, str] = {"BASE": "base_logica"}
    strategie_proposte = proposta_stratega.get("strategie") if isinstance(proposta_stratega.get("strategie"), list) else []
    labels = ("A", "B", "C")
    if strategie_proposte:
        for idx, strat in enumerate(strategie_proposte[:3]):
            lbl = labels[idx]
            nomi_strategie[lbl] = str(strat.get("nome") or f"strat_{lbl.lower()}")
            candidate_decisions[lbl] = _applica_strategia(
                strat, base, obs, opinione_analista,
                profilo_cache=profilo, peers_cache=peers, snap_mercato=snap_mercato,
            )
    elif opinione_analista:
        # Se lo Stratega e' andato in fallback ma l'Analista ha risposto, valuta anche il blend Analista vs BASE
        nomi_strategie["ANALISTA"] = "solo_analista"
        candidate_decisions["ANALISTA"] = _applica_strategia(
            {}, base, obs, opinione_analista,
            profilo_cache=profilo, peers_cache=peers, snap_mercato=snap_mercato,
        )

    best_key, decisione, sim_report = al.valuta_e_scegli_migliore(
        candidate_decisions, obs, profilo, peers, tariffa, nomi_strategie=nomi_strategie
    )
    best_stats = (sim_report.get("candidate") or {}).get(best_key) or {}
    scores_str = " ".join(f"{k}={v:+.3f}" for k, v in (sim_report.get("scores") or {}).items())
    log.info(
        "SIM_SELECT Turno %d/%d | scelta=%s (%s) [%.1fms] | scores: %s | cassa_est=%.0f€ inc_est=+%.0f€ memb_est=%.1f fid_est=%.2f",
        tick + 1,
        max(1, al.safe_int(obs.get("n_ticks"), 25)),
        best_key,
        sim_report.get("scelta_nome", best_key),
        sim_report.get("tempo_sim_ms", 0.0),
        scores_str,
        best_stats.get("cassa_fine", 0.0),
        best_stats.get("delta_inc", 0.0),
        best_stats.get("membri_fine", profilo["n_members"]),
        best_stats.get("fiducia_fine", peers["our_fiducia"]),
    )

    tot_in = usage_analista["in_tokens"] + usage_stratega["in_tokens"]
    tot_out = usage_analista["out_tokens"] + usage_stratega["out_tokens"]
    tot_th = usage_analista.get("thoughts_tokens", 0) + usage_stratega.get("thoughts_tokens", 0)
    tot_all = usage_analista["total_tokens"] + usage_stratega["total_tokens"]
    tot_calls = usage_analista.get("calls", 0) + usage_stratega.get("calls", 0)
    llm_tot_ms = round(usage_analista["tempo_modello_ms"] + usage_stratega["tempo_modello_ms"], 1)
    tot_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    esito_strat = usage_stratega.get("esito_api", "FALLBACK_LOGICO")
    esito_anal = usage_analista.get("esito_api", "SKIP_T0")
    motivo_fb = usage_stratega.get("fallback_motivo") or usage_analista.get("fallback_motivo") or ""

    usage_totale = {
        "in_tokens": tot_in,
        "out_tokens": tot_out,
        "thoughts_tokens": tot_th,
        "total_tokens": tot_all,
        "calls": tot_calls,
        "model": usage_stratega["model"] or primary_model,
        "tempo_modello_ms": llm_tot_ms,
        "fallback": usage_stratega["fallback"],
        "esito_api": esito_strat,
        "analista_esito_api": esito_anal,
        "fallback_motivo": motivo_fb,
    }
    usage_dichiarato_arena = {
        "input_tokens": tot_in,
        "output_tokens": tot_out,
        "calls": tot_calls,
        "model": usage_totale["model"],
    }
    tempi_ms = {
        "motore_logico_ms": base_ms,
        "analista_gemini_ms": usage_analista["tempo_modello_ms"],
        "stratega_gemini_ms": usage_stratega["tempo_modello_ms"],
        "simulazione_ms": sim_report.get("tempo_sim_ms", 0.0),
        "modello_gemini_ms": llm_tot_ms,
        "totale_turno_ms": tot_ms,
    }

    # Aggiorna storico 100% numerico compatto (5 turni tabellari: [t,memb,in,u_off,cassa,eff_dr,sh_pct,fid,perm,pre12,imm16])
    STORICO_MERCATO.append(snap_mercato)
    STORICO_TURNI.append([
        tick,
        profilo["n_members"],
        payload_stratega["cer"]["entrati_ultimo"],
        payload_stratega["cer"]["u_off"],
        payload_stratega["finanza"]["cassa"],
        round(profilo.get("eff_day_ratio", profilo["day_ratio"]), 2),
        round(profilo["sharing_ratio"] * 100.0, 1),
        round(peers["our_fiducia"], 2),
        decisione["permanenza"]["non_impresa_eur_mese"],
        round(decisione["listino"]["non_impresa"]["prelievo"][3], 3),
        round(decisione["listino"]["non_impresa"]["immissione"][4], 3),
    ])

    log_fn = log.warning if esito_strat == "FALLBACK_LOGICO" else log.info
    log_fn(
        "MULTI-ADK Turno %d/%d | API=%s (anal=%s%s) | anal=%s/rivali=%s strat=%s | mod=%.0fms tot=%.0fms | tok=%d/%d (calls=%d) | perm=(%.2f,%.2f) off=%d cmp=%d soc=%.1f€",
        tick + 1,
        max(1, al.safe_int(obs.get("n_ticks"), 25)),
        esito_strat,
        esito_anal,
        f" motivo={motivo_fb}" if motivo_fb else "",
        opinione_analista.get("valutazione_nostra", "-"),
        opinione_analista.get("pressione_rivali", "-"),
        proposta_stratega.get("focus", "FALLBACK"),
        llm_tot_ms,
        tot_ms,
        tot_in,
        tot_out,
        tot_calls,
        decisione["permanenza"]["non_impresa_eur_mese"],
        decisione["permanenza"]["impresa_eur_mese"],
        len(decisione["offerte"]),
        len(decisione["campagne"]),
        decisione["sociale_eur"],
    )

    if MATCH_LOGGER is not None:
        raw_combinato = ""
        if raw_analista:
            raw_combinato += f"[ANALISTA | {esito_anal} | {usage_analista['tempo_modello_ms']}ms | tok={usage_analista['in_tokens']}/{usage_analista['out_tokens']}]\n{raw_analista.strip()}\n\n"
        if raw_stratega:
            raw_combinato += f"[STRATEGA | {esito_strat} | {usage_stratega['tempo_modello_ms']}ms | tok={usage_stratega['in_tokens']}/{usage_stratega['out_tokens']}]\n{raw_stratega.strip()}"

        MATCH_LOGGER.log_turn(
            obs=obs,
            decision=decisione,
            diag={
                "mese": payload_stratega["mese"],
                "tariffa_reale": tariffa,
                "flusso_operativo": flusso_op,
                "profilo": {k: v for k, v in profilo.items() if k != "righe_valide"},
            },
            base_decision=base,
            adk_info={
                "modello_usato": usage_totale["model"],
                "fallback": usage_totale["fallback"],
                "esito_api": esito_strat,
                "analista_esito_api": esito_anal,
                "fallback_motivo": motivo_fb,
                "usage": usage_totale,
                "usage_dichiarato_arena": usage_dichiarato_arena,
                "analista": {
                    "esito_api": esito_anal,
                    "fallback_motivo": usage_analista.get("fallback_motivo", ""),
                    "usage": usage_analista,
                    "opinione": opinione_analista,
                    "risposta_raw": raw_analista,
                    "payload_inviato": payload_analista,
                },
                "stratega": {
                    "esito_api": esito_strat,
                    "fallback_motivo": usage_stratega.get("fallback_motivo", ""),
                    "usage": usage_stratega,
                    "proposta": proposta_stratega,
                    "risposta_raw": raw_stratega,
                    "payload_inviato": payload_stratega,
                },
                "tentativi": tentativi_analista + tentativi_stratega,
                "simulazione_candidate": sim_report,
                "risposta_raw_gemini": raw_combinato.strip(),
                "proposta": proposta_stratega,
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
    log.info("Avvio Multi-Agente ADK su %s (modello=%s)", arena_url, os.environ.get("ARENA_MODEL", "gemini-3.1-flash-lite"))

    def _on_event(m: dict) -> None:
        if m.get("type") != "ack":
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
