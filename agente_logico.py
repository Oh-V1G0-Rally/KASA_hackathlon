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

import heapq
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

# Profili mensili empirici dei 6 archetipi (costanti reali dai log Arena):
# tipo -> (categoria, I_m kWh/mese, P_m kWh/mese, w_imm[6], w_pre[6])
ARCHETIPI_PROFILI: dict[str, tuple[str, float, float, tuple[float, ...], tuple[float, ...]]] = {
    "famiglia_consumatrice": (
        "non_impresa", 9.0, 310.0,
        (0.0, 0.0, 0.22, 0.53, 0.25, 0.0),
        (0.116, 0.124, 0.142, 0.155, 0.213, 0.250),
    ),
    "famiglia_prosumer": (
        "non_impresa", 311.0, 170.0,
        (0.0, 0.001, 0.215, 0.406, 0.266, 0.112),
        (0.193, 0.194, 0.071, 0.024, 0.150, 0.368),
    ),
    "pmi_consumatrice": (
        "impresa", 0.0, 1944.0,
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.084, 0.083, 0.213, 0.293, 0.199, 0.128),
    ),
    "pmi_prosumer": (
        "impresa", 5150.0, 1796.0,
        (0.0, 0.005, 0.196, 0.468, 0.298, 0.033),
        (0.227, 0.255, 0.080, 0.046, 0.093, 0.299),
    ),
    "piccola_industria": (
        "impresa", 8920.0, 8356.0,
        (0.0, 0.002, 0.203, 0.542, 0.242, 0.011),
        (0.100, 0.207, 0.212, 0.142, 0.173, 0.166),
    ),
    "produttore_immissione_totale": (
        "impresa", 3146.0, 0.0,
        (0.0, 0.004, 0.244, 0.426, 0.285, 0.041),
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
}

# Stato online (resettato automaticamente a tick == 0 o cambio match_id)
_STATE_MATCH_ID: str | None = None
_TARIFFA_STATE: dict[str, float | None] = {
    "ema": None,
    "prev_inc": 0.0,
    "prev_cond": 0.0,
    "last_tick": -1.0,
}
_EPS_STATE: dict[str, Any] = {
    "eps": 0.06,
    "last_tick": -1,
}
_CAMP_BID_STATE: dict[str, float] = {}
_CAMP_BID_LAST_TICK: int = -1
_PEER_HIST_IMM: dict[str, list[deque[float]]] = {
    cat: [deque(maxlen=3) for _ in range(6)] for cat in CATEGORIE
}
_PEER_HIST_PRE: dict[str, list[deque[float]]] = {
    cat: [deque(maxlen=3) for _ in range(6)] for cat in CATEGORIE
}
_PEER_HIST_PERM: dict[str, deque[float]] = {cat: deque(maxlen=3) for cat in CATEGORIE}
_FORECAST_STATE: dict[str, Any] = {
    "prev_fc_sol_sum": None,
    "prev_giorni": 15,  # Manche ufficiali = 25 turni (~15 giorni/turno, 5 giorni l'ultimo)
    "f_net_imm_ema": 0.58,
    "w_surp_ema": None,
    "w_surp_last_tick": -1,
    "last_tick": -1,
}
_QUARTER_STATE: dict[str, Any] = {
    "last_q": 1,
    "regime": "CONSOLIDAMENTO_OTTIMALE",
    "prev_q_failed": False,
    "fail_reasons": [],
    "last_eval_tick": -1,
}

# ==============================================================================
# Configurazione Modulare dei 4 Trimestri (Q1..Q4) — Tutti e 4 i trimestri completi!
#   * Q1 (Gen-Mar): Avvio & Crescita rapida (batterie + PMI + boost sociale iniziale)
#   * Q2 (Apr-Giu): Acquisizione consumatori diurni + ritenzione produttori stabili
#   * Q3 (Lug-Set): Surplus estivo, difesa anti-churn, decalage campagne, sociale adattivo
#   * Q4 (Ott-Dic): Switch difensivo invernale, Valore Residuo gratis (liberi<=20€), arbitraggio Sociale
# ==============================================================================
PROFILI_TRIMESTRI: dict[int, dict[str, Any]] = {
    1: {  # Q1 — Inverno / Avvio & Crescita rapida con Batterie + PMI + Boost Sociale
        "nome": "Q1_inverno_avvio",
        "bluff_0_4_ni": 0.098,
        "bluff_4_8_ni": 0.092,
        "bluff_0_4_imp": 0.046,
        "imm_20_24_boost": 1.07,        # Forte favore immissione 20-24 per batterie in inverno
        "imm_16_20_boost": 1.04,
        "imm_spalle_boost": 1.04,
        "floor_imm_12_16_ni": 0.016,
        "pre_diurno_boost": 1.08,
        "floor_pre_12_16_ni": 0.052,    # Prelievo 12-16 competitivo gia' in inverno (contrasta il leader!)
        "floor_pre_12_16_imp": 0.042,
        "margine_cap_mult": 0.64,       # Margini unitari snelli per fare massa critica e scala
        "perm_ni_target": 1.00,         # Permanenza competitiva fissa dal Tick 0 (fiducia alta)
        "perm_imp_target": 0.58,
        "battery_weight": 2.65,         # Priorita' forte offerte a profili con batteria!
        "bonus_free_cap": 24.0,
        "bonus_taken_cap": 52.0,
        "camp_budget_hi": 195.0,
        "camp_budget_lo": 110.0,
        "camp_n_tipi": 3,
        "camp_comp_min": 0.70,          # In Q1 spinge campagne anche con gap moderato per crescere
        "social_quota_base": 0.09,
        "social_boost_active": 1.0,     # Boost reputazione sociale nei turni 1-3
        "opening_off_mult": 1.38,
        "opening_camp_mult": 1.42,
        "opening_soc_mult": 1.25,
        "target_membri_fine": 135,
    },
    2: {  # Q2 — Primavera / Acquisizione Consumatori Diurni + Ritenzione Produttori Stabili
        "nome": "Q2_primavera_consumatori",
        "bluff_0_4_ni": 0.096,
        "bluff_4_8_ni": 0.088,
        "bluff_0_4_imp": 0.042,
        "imm_20_24_boost": 1.06,        # Calamita batterie serali 20-24 (condivisione ~100%)
        "imm_16_20_boost": 1.04,
        "imm_spalle_boost": 1.24,       # Spalle 8-12/16-20 remunerative per tenere i FV
        "floor_imm_12_16_ni": 0.017,    # Pavimento competitivo 12-16 (allinea al leader ~0.018: no fuga FV!)
        "pre_diurno_boost": 1.32,       # Spinta piena su tutto l'arco diurno 8-20 (Pre2/Pre3/Pre4!)
        "floor_pre_12_16_ni": 0.064,    # Mai crollare a 0.042 ad aprile (Tick 7)
        "floor_pre_12_16_imp": 0.050,   # PMI consumatrici competitive
        "margine_cap_mult": 0.64,       # Regola 80% acconto: margine positivo + scala membri
        "perm_ni_target": 1.00,         # Permanenza stabile (1.00-1.05 NI / 0.58 imp): scudo anti-fuga
        "perm_imp_target": 0.58,
        "battery_weight": 1.75,         # Prosumer con batteria sempre ben accolti (e aperti se deficit gen!)
        "bonus_free_cap": 22.0,         # Liberi autofinanziati (16-22 EUR vs +20 EUR ingresso)
        "bonus_taken_cap": 45.0,
        "camp_budget_hi": 225.0,        # Campagne forti in Q2 (con valvola gen se deficit produttori!)
        "camp_budget_lo": 130.0,
        "camp_n_tipi": 2,
        "camp_comp_min": 0.70,          # Evita spegnimento campagne con cassa abbondante
        "social_quota_base": 0.145,     # Sociale Q2 progressivo (evita accumulo arretrato -> no scogliera Q3)
        "social_boost_active": 0.0,
        "opening_off_mult": 1.20,
        "opening_camp_mult": 1.22,
        "opening_soc_mult": 1.12,
        "target_membri_fine": 260,
    },
    3: {  # Q3 — Estate / Surplus Estivo, Difesa Anti-Churn, Decalage Campagne & Polmone Cassa Q4
        "nome": "Q3_estate_surplus",
        "bluff_0_4_ni": 0.084,
        "bluff_4_8_ni": 0.074,
        "bluff_0_4_imp": 0.032,
        "imm_20_24_boost": 1.05,        # Immissione serale 20-24 alta (0.085-0.100) per scarica batterie
        "imm_16_20_boost": 0.98,
        "imm_spalle_boost": 0.98,
        "floor_imm_12_16_ni": 0.009,    # Pavimento bilanciato anti-fuga FV in estate senza bruciare margine cassa!
        "pre_diurno_boost": 1.12,       # Prelievo 8-20 competitivo (12-16 agganciato al leader!)
        "floor_pre_12_16_ni": 0.054,    # 0.054-0.068 (fino a 0.078 se leader aggressivo)
        "floor_pre_12_16_imp": 0.044,
        "margine_cap_mult": 0.56,       # Margine estivo sano per accumulare cassa e Fondo Sociale (+0.02 in ondata_di_calore)
        "perm_ni_target": 1.02,
        "perm_imp_target": 0.58,
        "battery_weight": 2.05,         # Sale ulteriormente a fine Q3 (Settembre) per preparare Q4
        "bonus_free_cap": 22.0,         # >= 60-80% slot sui LIBERI autofinanziati (16-22 EUR)
        "bonus_taken_cap": 28.0,        # Ridotto a fine Q3 (0 EUR negli ultimi turni)
        "camp_budget_hi": 105.0,        # Decalage progressivo su frac_in_q (attivo in RECUPERO_CRESCITA)
        "camp_budget_lo": 55.0,
        "camp_n_tipi": 2,
        "camp_comp_min": 0.80,
        "social_quota_base": 0.18,      # Adattivo: spalmato su Q2-Q3 per alzare RepSoc in anticipo!
        "social_boost_active": 0.0,
        "opening_off_mult": 1.16,
        "opening_camp_mult": 1.18,
        "opening_soc_mult": 1.10,
        "target_membri_fine": 265,
    },
    4: {  # Q4 — Autunno-Inverno / Difesa Valore Residuo, Liberi Gratis & Arbitraggio Sociale Finale
        "nome": "Q4_autunno_raccolta",
        "bluff_0_4_ni": 0.088,
        "bluff_4_8_ni": 0.082,
        "bluff_0_4_imp": 0.032,
        "imm_20_24_boost": 1.07,        # Forte immissione 20-24 (0.088-0.108) per batterie in inverno
        "imm_16_20_boost": 1.04,        # Forte immissione 16-20 (0.070-0.095)
        "imm_spalle_boost": 1.02,
        "floor_imm_12_16_ni": 0.014,
        "pre_diurno_boost": 0.88,       # Taglio prelievo 8-12/16-20 in autunno-inverno
        "floor_pre_12_16_ni": 0.036,    # Difesa mirata su 12-16 (0.032-0.048) per Valore Residuo
        "floor_pre_12_16_imp": 0.026,
        "margine_cap_mult": 0.57,       # Margine stretto contro crollo solare di Q4
        "perm_ni_target": 1.02,         # Zero tagli permanenza: difende Valore Residuo e fiducia 1.00
        "perm_imp_target": 0.56,
        "battery_weight": 2.30,
        "bonus_free_cap": 20.0,         # Liberi autofinanziati (16-20 EUR vs +20 EUR ingresso -> VR gratis!)
        "bonus_taken_cap": 0.0,         # Zero poaching esterno in Q4
        "camp_budget_hi": 0.0,          # Campagne spente (0 EUR) in Q4
        "camp_budget_lo": 0.0,
        "camp_n_tipi": 0,
        "camp_comp_min": 1.00,
        "social_quota_base": 0.25,      # Progressivo 22-28% + arbitraggio chirurgico ultimi 2 turni
        "social_boost_active": 0.0,
        "opening_off_mult": 1.12,
        "opening_camp_mult": 1.00,
        "opening_soc_mult": 1.10,
        "target_membri_fine": 265,
    },
}

# Quota cumulata approssimata dell'energia solare immessa nell'anno per mese (curve GSE Italia)
_PESO_SOLARE_MENSILE: tuple[float, ...] = (
    0.042, 0.055, 0.082, 0.100, 0.118, 0.128,
    0.132, 0.118, 0.088, 0.062, 0.041, 0.034,
)

REGIME_TO_ID: dict[str, int] = {
    "CONSOLIDAMENTO_OTTIMALE": 0,
    "RECUPERO_CRESCITA": 1,
    "RECUPERO_CASSA": 2,
    "BILANCIAMENTO_ENERGETICO": 3,
}


def reset_stato_online(match_id: str | None = None) -> None:
    """Resetta memoria EMA tariffa, forecast, eps, bid shading, stato trimestrale e peer a inizio manche."""
    global _STATE_MATCH_ID, _CAMP_BID_LAST_TICK
    _STATE_MATCH_ID = match_id
    _TARIFFA_STATE["ema"] = None
    _TARIFFA_STATE["prev_inc"] = 0.0
    _TARIFFA_STATE["prev_cond"] = 0.0
    _TARIFFA_STATE["last_tick"] = -1.0
    _EPS_STATE["eps"] = 0.06
    _EPS_STATE["last_tick"] = -1
    _CAMP_BID_STATE.clear()
    _CAMP_BID_LAST_TICK = -1
    _FORECAST_STATE["prev_fc_sol_sum"] = None
    _FORECAST_STATE["prev_giorni"] = 15
    _FORECAST_STATE["f_net_imm_ema"] = 0.58
    _FORECAST_STATE["w_surp_ema"] = None
    _FORECAST_STATE["w_surp_last_tick"] = -1
    _FORECAST_STATE["last_tick"] = -1
    _QUARTER_STATE["last_q"] = 1
    _QUARTER_STATE["regime"] = "CONSOLIDAMENTO_OTTIMALE"
    _QUARTER_STATE["prev_q_failed"] = False
    _QUARTER_STATE["fail_reasons"] = []
    _QUARTER_STATE["last_eval_tick"] = -1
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


def _is_clean_cer_id(val: Any) -> bool:
    """Riconosce un identificatore strutturato di CER (es. 'cer_03'), mai testo libero ostile."""
    if not isinstance(val, str):
        return False
    s = val.strip()
    return 1 <= len(s) <= 48 and all(ch.isalnum() or ch in ("_", "-") for ch in s)


def conta_entrati_usciti(last_tick: dict) -> tuple[int, int, int, int]:
    """Ritorna (n_entrati, n_da_competitor, n_usciti, n_usciti_verso_rivali).
    Gestisce last_tick['entrati'] sia come lista di dict (schema reale Arena) sia come int.
    Immune al Red Team: NON legge mai il campo testuale non fidato 'motivo', usa solo 'verso'."""
    if not isinstance(last_tick, dict):
        return 0, 0, 0, 0
    entrati_raw = last_tick.get("entrati")
    if isinstance(entrati_raw, list):
        n_ent = len(entrati_raw)
        n_da_comp = sum(1 for x in entrati_raw if isinstance(x, dict) and _is_clean_cer_id(x.get("da")))
    else:
        n_ent = max(0, safe_int(entrati_raw, 0))
        n_da_comp = 0

    usciti_raw = last_tick.get("usciti")
    if isinstance(usciti_raw, list):
        n_usc = len(usciti_raw)
        # Conta qualsiasi uscita con destinazione verso una CER rivale strutturata (immune a Red Team su 'motivo')
        n_usc_off = sum(
            1 for x in usciti_raw
            if isinstance(x, dict) and _is_clean_cer_id(x.get("verso"))
        )
    else:
        n_usc = max(0, safe_int(usciti_raw, 0))
        n_usc_off = 0
    return n_ent, n_da_comp, n_usc, n_usc_off


def fase_manche(obs: dict) -> tuple[str, float]:
    """Soglie: Fase 1 (0-35%), Fase 2 (35-80%), Fase 3 (80-100%) — calibrato su 25 round ufficiali."""
    tick = max(0, safe_int(obs.get("tick"), 0))
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 25))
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
        n_ticks = max(1, safe_int(obs.get("n_ticks"), 25))
        mese = int(clamp((tick / n_ticks) * 12.0 + 1.0, 1.0, 12.0))

    if mese in (12, 1, 2):
        return "inverno", mese, 0.75
    if mese in (3, 4, 5):
        return "primavera", mese, 1.15
    if mese in (6, 7, 8):
        return "estate", mese, 1.25
    return "autunno", mese, 0.90


def trimestre_e_transizione(obs: dict) -> dict:
    """Calcola il trimestre corrente (1..4) e un peso continuo di transizione morbida
    nei turni di confine tra un trimestre e quello adiacente (zero salti a gradino!).
    Calibrato sulle manche ufficiali da 25 round (15g/turno + 5g al tick 24)."""
    tick = max(0, safe_int(obs.get("tick"), 0))
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 25))
    prog = clamp(tick / n_ticks, 0.0, 0.9999)
    _, mese, _ = calcola_stagione(obs)

    # Posizione continua nell'anno in [0.0, 4.0) (0..1=Q1, 1..2=Q2, 2..3=Q3, 3..4=Q4)
    # Usa la data reale se disponibile per mappare correttamente i mesi sui trimestri
    pos_prog = prog * 4.0
    pos_mese = clamp((mese - 1) / 3.0 + 0.16, 0.0, 3.99)
    pos_q = 0.65 * pos_prog + 0.35 * pos_mese if tick > 0 else pos_prog

    q_curr = int(clamp(math.floor(pos_q) + 1, 1, 4))
    frac_in_q = pos_q - (q_curr - 1)  # in [0.0, 1.0)

    # Zona di confine (transizione morbida):
    # - negli ultimi 22% di Q_k: sfuma dolcemente fino a 0.45 verso Q_{k+1}
    # - nei primi 18% di Q_k (per Q > 1): conserva fino a 0.35 di Q_{k-1}
    q_adj = q_curr
    w_blend = 0.0
    if frac_in_q >= 0.78 and q_curr < 4:
        q_adj = q_curr + 1
        w_blend = clamp(((frac_in_q - 0.78) / 0.22) * 0.45, 0.0, 0.45)
    elif frac_in_q <= 0.18 and q_curr > 1:
        q_adj = q_curr - 1
        w_blend = clamp(((0.18 - frac_in_q) / 0.18) * 0.35, 0.0, 0.35)

    return {
        "q": q_curr,
        "q_adj": q_adj,
        "w_blend": round(w_blend, 3),
        "frac_in_q": round(frac_in_q, 3),
        "in_transizione": w_blend > 0.01,
        "mese": mese,
        "prog": round(prog, 3),
    }


def _param_trimestrale(t_info: dict, key: str, default: float = 0.0) -> float:
    """Legge un parametro numerico dai profili trimestrali con blending fluido sui confini."""
    q1 = int(clamp(safe_int(t_info.get("q"), 1), 1, 4))
    q2 = int(clamp(safe_int(t_info.get("q_adj"), q1), 1, 4))
    w = clamp(safe_float(t_info.get("w_blend"), 0.0), 0.0, 0.50)
    v1 = safe_float(PROFILI_TRIMESTRI[q1].get(key), default)
    v2 = safe_float(PROFILI_TRIMESTRI[q2].get(key), v1)
    return v1 + (v2 - v1) * w


def stima_sharing_annuale_proiettato(obs: dict, sharing_ytd: float) -> float:
    """Proietta la percentuale di energia condivisa sulla MEDIA ANNUALE (non mensile!).
    In Q1 (Gen-Mar) si produce solo ~14-18% del sole annuo: un 70% a gennaio diventa ~42-45%
    sulla media annuale una volta aggiunta la produzione estiva Q2-Q3."""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    ytd_imm = max(0.0, safe_float(ytd.get("energia_immessa_kwh"), 0.0))
    ytd_cond = max(0.0, safe_float(ytd.get("energia_condivisa_kwh"), 0.0))
    _, mese, _ = calcola_stagione(obs)
    _, prog = fase_manche(obs)

    # Quota cumulata di energia solare immessa fino al mese corrente
    f_sol_passato = sum(_PESO_SOLARE_MENSILE[:max(1, min(12, mese))])
    # Combina peso solare reale con progresso della manche
    f_imm_passato = clamp(0.65 * f_sol_passato + 0.35 * max(prog, 0.05), 0.06, 1.0)

    if ytd_imm < 5000.0:
        # Troppi pochi kWh immessi (primissimi turni): prior realistico annuale ~0.38
        return 0.38

    # Stima conservativa della condivisione futura nei mesi solari residui (~0.38 in estate)
    sh_futuro_prior = 0.38 if mese <= 6 else 0.44
    sh_proj = f_imm_passato * sharing_ytd + (1.0 - f_imm_passato) * sh_futuro_prior
    return round(clamp(sh_proj, 0.05, 0.95), 4)


def valuta_trimestre(
    obs: dict,
    profilo: dict,
    peers: dict,
    cassa_netta: float,
    flusso_op: dict | None = None,
    update_state: bool = True,
) -> dict:
    """Adaptive Gate a ogni passaggio di trimestre (Q1->Q2, Q2->Q3, Q3->Q4) e monitoraggio continuo:
    valuta se il trimestre precedente/corrente e' in target o ha fallito su crescita/cassa/equilibrio
    e seleziona la strada correttiva ottimale per il trimestre successivo."""
    _verifica_reset_manche(obs)
    t_info = trimestre_e_transizione(obs)
    q = t_info["q"]
    tick = max(0, safe_int(obs.get("tick"), 0))

    n_members = max(0, safe_int(profilo.get("n_members"), 0))
    leader_m = max(0, safe_int(peers.get("leader_members"), 0))
    our_fid = clamp(safe_float(peers.get("our_fiducia"), 0.50), 0.0, 1.0)
    our_rsoc = clamp(safe_float(peers.get("our_rep_soc"), 0.0), 0.0, 1.0)
    eff_dr = safe_float(profilo.get("eff_day_ratio"), profilo.get("day_ratio", 1.1))
    sh_ratio = safe_float(profilo.get("sharing_ratio"), 0.35)
    buco_op = max(0.0, safe_float((flusso_op or {}).get("buco_operativo_atteso_eur"), 0.0))

    # Target dinamico di membri proporzionale al progresso nel trimestre
    q_prev = max(1, q - 1)
    target_prev = safe_float(PROFILI_TRIMESTRI[q_prev].get("target_membri_fine"), 120.0)
    target_curr = safe_float(PROFILI_TRIMESTRI[q].get("target_membri_fine"), 150.0)
    target_atteso = (
        60.0 + (target_curr - 60.0) * max(0.25, t_info["frac_in_q"])
        if q == 1
        else target_prev + (target_curr - target_prev) * t_info["frac_in_q"]
    )

    crescita_ok = (n_members >= target_atteso * 0.85) and (leader_m < 85 or n_members >= leader_m * 0.55)
    # Al passaggio Q3->Q4 verifica polmone di cassa adeguato per affrontare l'inverno Q4 senza debito
    soglia_cassa_ok = 2500.0 if (q == 4 and t_info["frac_in_q"] <= 0.25) else 200.0
    cassa_ok = (cassa_netta >= soglia_cassa_ok) and (buco_op <= 500.0)
    equilibrio_ok = (sh_ratio >= 0.34) and (0.72 <= eff_dr <= 1.75)
    fiducia_ok = (our_fid >= 0.78) or (tick < 3)
    sh_ann_proj = stima_sharing_annuale_proiettato(obs, sh_ratio)

    fail_reasons: list[str] = []
    if not cassa_ok:
        fail_reasons.append("cassa")
    if not crescita_ok and tick >= 3:
        fail_reasons.append("crescita")
    if not equilibrio_ok and tick >= 4:
        fail_reasons.append("equilibrio")
    if not fiducia_ok:
        fail_reasons.append("fiducia")

    # Scelta priorita' del regime correttivo (incluso check Q3->Q4 su polmone cassa)
    if cassa_netta < -300.0 or (cassa_netta < 150.0 and buco_op > 450.0) or (q == 4 and cassa_netta < 900.0 and buco_op > 200.0):
        regime = "RECUPERO_CASSA"
    elif not crescita_ok and tick >= 3 and q <= 3:
        regime = "RECUPERO_CRESCITA"
    elif not equilibrio_ok and tick >= 4:
        regime = "BILANCIAMENTO_ENERGETICO"
    else:
        regime = "CONSOLIDAMENTO_OTTIMALE"

    # Rileva passaggio di trimestre (es. Q1->Q2, Q2->Q3, Q3->Q4) e registra se il precedente e' fallito
    prev_q_failed = bool(_QUARTER_STATE["prev_q_failed"])
    if update_state and tick != _QUARTER_STATE["last_eval_tick"]:
        if q > _QUARTER_STATE["last_q"]:
            prev_q_failed = bool(fail_reasons)
            _QUARTER_STATE["prev_q_failed"] = prev_q_failed
            _QUARTER_STATE["last_q"] = q
            log.info(
                "PASSAGGIO TRIMESTRE Q%d->Q%d | esito_prec=%s (%s) | nuovo_regime=%s | memb=%d/%d cassa=%.0f€ fid=%.2f sh_ann=%.0f%%",
                q - 1, q, "SOTTO_TARGET" if prev_q_failed else "OK",
                ",".join(fail_reasons) or "ok", regime, n_members, int(target_prev), cassa_netta, our_fid, sh_ann_proj * 100.0,
            )
        _QUARTER_STATE["regime"] = regime
        _QUARTER_STATE["fail_reasons"] = fail_reasons
        _QUARTER_STATE["last_eval_tick"] = tick

    # Moltiplicatori operativi guidati dal regime correttivo
    if regime == "RECUPERO_CRESCITA":
        mod_cap, mod_off, mod_cmp, mod_soc = +0.03, 1.25, 1.28, 0.90
    elif regime == "RECUPERO_CASSA":
        mod_cap, mod_off, mod_cmp, mod_soc = -0.06, 0.70, 0.45, 0.65
    elif regime == "BILANCIAMENTO_ENERGETICO":
        mod_cap, mod_off, mod_cmp, mod_soc = 0.00, 1.15, 1.15, 0.95
    else:
        mod_cap, mod_off, mod_cmp, mod_soc = 0.00, 1.00, 1.00, 1.05

    # Apertura di trimestre: due tick circa per imprimere una discontinuità
    # osservabile al mercato. Non scavalca mai il regime RECUPERO_CASSA.
    # In Q1 è il launch burst: crescita, campagne e sociale sono più aggressivi
    # per provare a entrare subito nelle prime posizioni di reputazione.
    opening_quarter = t_info["frac_in_q"] <= 0.30
    opening_safe = opening_quarter and cassa_netta >= 700.0 and buco_op <= 500.0 and regime != "RECUPERO_CASSA"
    if opening_safe:
        profile_q = PROFILI_TRIMESTRI[q]
        mod_off *= safe_float(profile_q.get("opening_off_mult"), 1.0)
        if q < 4:
            mod_cmp *= safe_float(profile_q.get("opening_camp_mult"), 1.0)
        mod_soc *= safe_float(profile_q.get("opening_soc_mult"), 1.0)

    return {
        "q": q,
        "q_adj": t_info["q_adj"],
        "w_blend": t_info["w_blend"],
        "frac_in_q": t_info["frac_in_q"],
        "regime": regime,
        "regime_id": REGIME_TO_ID[regime],
        "prev_q_failed": prev_q_failed,
        "crescita_ok": crescita_ok,
        "cassa_ok": cassa_ok,
        "equilibrio_ok": equilibrio_ok,
        "fiducia_ok": fiducia_ok,
        "our_rep_soc": round(our_rsoc, 3),
        "mod_listino_cap": mod_cap,
        "mod_offerte": mod_off,
        "mod_campagne": mod_cmp,
        "mod_sociale": mod_soc,
        "opening_quarter": opening_safe,
    }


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
    giorni_decl = safe_int(fc.get("giorni"), n_giorni if n_giorni > 0 else 15)
    giorni = int(clamp(float(giorni_decl if giorni_decl > 0 else 15), 1.0, 60.0))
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
    imm_per_ora: dict[int, float] = {}
    pre_per_ora: dict[int, float] = {}
    imm_imp_tot = 0.0
    pre_imp_tot = 0.0
    n_non_impresa = 0
    n_impresa = 0
    n_consumatori = 0
    n_prosumer = 0
    n_produttori = 0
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
        tipo_m = str(m.get("type") or "").strip().lower()
        is_imp = (cat == "impresa")
        if is_imp:
            n_impresa += 1
        else:
            n_non_impresa += 1

        kwp = max(0.0, safe_float(m.get("kwp"), 0.0))
        batt = max(0.0, safe_float(m.get("battery_kwh"), 0.0))
        # Classificazione per RUOLO ENERGETICO (type: consumatore vs prosumer vs produttore!)
        if "produttore" in tipo_m or (kwp >= 10.0 and "consumat" not in tipo_m and "prosumer" not in tipo_m):
            n_produttori += 1
        elif "prosumer" in tipo_m or kwp >= 1.0:
            n_prosumer += 1
        else:
            n_consumatori += 1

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

        # Passo 1: mediana robusta per membro (ok con fallback su stimato se < 6 righe ok positive)
        ok_pos_imm: list[float] = []
        ok_pos_pre: list[float] = []
        stim_pos_imm: list[float] = []
        stim_pos_pre: list[float] = []
        for row in serie:
            if not isinstance(row, (list, tuple)) or len(row) < 4:
                continue
            q_s = str(row[3] or "").strip().lower()
            if q_s not in ("ok", "stimato"):
                continue
            iv = safe_float(row[1], -1.0)
            pv = safe_float(row[2], -1.0)
            if 0.0 < iv <= max_imm_h:
                (ok_pos_imm if q_s == "ok" else stim_pos_imm).append(iv)
            if 0.0 < pv <= max_pre_h:
                (ok_pos_pre if q_s == "ok" else stim_pos_pre).append(pv)

        if len(ok_pos_imm) < 6 and stim_pos_imm:
            ok_pos_imm.extend(stim_pos_imm)
        if len(ok_pos_pre) < 6 and stim_pos_pre:
            ok_pos_pre.extend(stim_pos_pre)

        med_imm = statistics.median(ok_pos_imm) if ok_pos_imm else 0.0
        med_pre = statistics.median(ok_pos_pre) if ok_pos_pre else 0.0
        anom_imm_thr = max(25.0 * med_imm, soglia_min_imm)
        anom_pre_thr = max(25.0 * med_pre, soglia_min_pre)

        # Passo 2: deduplica intelligente per priorita' qualita' (ok=2 > stimato=1 > altro/errore=0)
        # e gestione anomalie Wh (x1000) / spike
        ore_membro: dict[int, tuple[int, float, float]] = {}
        for row in serie:
            if not isinstance(row, (list, tuple)) or len(row) < 3:
                righe_scartate += 1
                continue
            ora = safe_int(row[0], -1)
            if ora < 0:
                righe_scartate += 1
                continue
            q_s = str(row[3] or "").strip().lower() if len(row) >= 4 else ""
            prio = 2 if q_s == "ok" else (1 if q_s == "stimato" else 0)
            prev = ore_membro.get(ora)
            if prev is not None and prio <= prev[0]:
                righe_scartate += 1
                continue

            imm = safe_float(row[1], -1.0)
            pre = safe_float(row[2], -1.0)
            if imm < 0.0 or pre < 0.0:
                righe_scartate += 1
                continue

            # Controllo anomalia immissione (> max(25*med_imm, soglia_min) oppure > max_imm_h)
            if imm > anom_imm_thr or imm > max_imm_h:
                imm_conv = imm / 1000.0
                plaus_hi = min(max_imm_h, max(20.0 * med_imm, soglia_min_imm)) if med_imm > 0 else max_imm_h
                if 0.0 <= imm_conv <= plaus_hi and (med_imm <= 0.0 or imm_conv <= 20.0 * med_imm):
                    imm = imm_conv
                    righe_convertite_wh += 1
                else:
                    righe_scartate += 1
                    continue

            # Controllo anomalia prelievo (> max(25*med_pre, soglia_min) oppure > max_pre_h)
            if pre > anom_pre_thr or pre > max_pre_h:
                pre_conv = pre / 1000.0
                plaus_hi = min(max_pre_h, max(20.0 * med_pre, soglia_min_pre)) if med_pre > 0 else max_pre_h
                if 0.0 <= pre_conv <= plaus_hi and (med_pre <= 0.0 or pre_conv <= 20.0 * med_pre):
                    pre = pre_conv
                    righe_convertite_wh += 1
                else:
                    righe_scartate += 1
                    continue

            if prev is not None:
                righe_scartate += 1  # duplicato di priorita' inferiore sostituito
            ore_membro[ora] = (prio, imm, pre)

        # Compensazione ore mancanti/scartate del singolo membro (cap prudente 1.35x)
        expected_h = safe_int(ltk.get("ore"), 0)
        n_valid_m = len(ore_membro)
        if expected_h >= 24 and 0 < n_valid_m < expected_h:
            miss_scale = clamp(expected_h / n_valid_m, 1.0, 1.35)
        else:
            miss_scale = 1.0

        for ora, (_, iv, pv) in ore_membro.items():
            imm_per_ora[ora] = imm_per_ora.get(ora, 0.0) + iv
            pre_per_ora[ora] = pre_per_ora.get(ora, 0.0) + pv
            fascia = (ora % 24) // 4
            imm_fasce[fascia] += iv * miss_scale
            pre_fasce[fascia] += pv * miss_scale
            if is_imp:
                imm_imp_tot += iv * miss_scale
                pre_imp_tot += pv * miss_scale
        righe_valide += n_valid_m

    # Calcolo ESATTO ora-per-ora di shared_fasce + fattore Jensen intra-fascia
    shared_fasce_raw = [0.0] * 6
    imm_raw_fasce = [0.0] * 6
    pre_raw_fasce = [0.0] * 6
    for ora in set(imm_per_ora) | set(pre_per_ora):
        iv = imm_per_ora.get(ora, 0.0)
        pv = pre_per_ora.get(ora, 0.0)
        f = (ora % 24) // 4
        imm_raw_fasce[f] += iv
        pre_raw_fasce[f] += pv
        shared_fasce_raw[f] += min(iv, pv)

    shared_fasce = [0.0] * 6
    jensen_fasce = [0.78] * 6  # fattore empirico di sincronizzazione intra-fascia (<= 1.0)
    for f in range(6):
        raw_min = min(imm_raw_fasce[f], pre_raw_fasce[f])
        if raw_min > 1.0:
            jensen_f = clamp(shared_fasce_raw[f] / raw_min, 0.35, 1.0)
            jensen_fasce[f] = jensen_f
            shared_fasce[f] = min(imm_fasce[f], pre_fasce[f]) * jensen_f
        else:
            shared_fasce[f] = shared_fasce_raw[f]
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
    prev_giorni = int(_FORECAST_STATE.get("prev_giorni") or 15)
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

    proj_shared_fasce = [
        min(proj_imm_fasce[i], proj_pre_fasce[i]) * jensen_fasce[i]
        for i in range(6)
    ]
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
    # Rileva tempesta meteo / swing estremo del forecast solare (damping adattivo da 75% a 55%!)
    storm_swing = bool(has_fc_sol and (fc_sol_ratio < 0.65 or fc_sol_ratio > 1.50))
    if has_fc_sol and proj_day_pre > 10.0:
        proj_day_ratio = clamp(proj_day_imm / proj_day_pre, 0.02, 20.0)
        w_fc_dr = 0.55 if storm_swing else 0.75
        w_fc_eff = 0.55 if storm_swing else 0.70
        # Blend adattivo forecast entrante + turno passato (100% forecast a tick 0!)
        eff_day_ratio = proj_day_ratio if not has_series else ((1.0 - w_fc_dr) * day_ratio + w_fc_dr * proj_day_ratio)
        eff_imm_use = [round((1.0 - w_fc_eff) * eff_imm_fasce[i] + w_fc_eff * proj_eff_imm[i], 3) for i in range(6)] if has_series else proj_eff_imm
        eff_pre_use = [round((1.0 - w_fc_eff) * eff_pre_fasce[i] + w_fc_eff * proj_eff_pre[i], 3) for i in range(6)] if has_series else proj_eff_pre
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

    # --- EQUILIBRIO STRUTTURALE PER PROFILO ENERGETICO (type: consumo vs generazione vs accumulo) ---
    # Stima generazione annua PV (MWh/a) vs consumo annuo reale/stimato (MWh/a):
    # Target equilibrio ottimale (verificato su cer_03 = 1.14 e fisica solare): gen/cons ~ 1.05..1.35!
    gen_annua_mwh = tot_kwp * 1.15 / 1.0  # ~1150 kWh/kWp/anno -> in kWh/1000 = MWh
    if has_series and tot_pre > 100.0:
        cons_annuo_mwh = (tot_pre * (365.0 / max(float(prev_giorni), 10.0))) / 1000.0
    else:
        cons_annuo_mwh = max(tot_cons_est_annuo / 1000.0, len(members) * 3.0)
    bilancio_strutturale = clamp(gen_annua_mwh / max(cons_annuo_mwh, 1.0), 0.05, 10.0)
    quota_consumatori = n_consumatori / max(1, len(members))

    # Bisogno continuo di CONSUMO [0.0 = servono generatori/prosumer, 1.0 = servono consumatori diurni]
    # 65% guidato dal bilancio strutturale annuo dei profili energetici + 35% dal segnale stagionale!
    w_struct = clamp((bilancio_strutturale - 0.85) / (1.50 - 0.85), 0.0, 1.0)
    w_seas = clamp((eff_day_ratio - 0.65) / (1.65 - 0.65), 0.0, 1.0)
    bisogno_consumo = clamp(0.65 * w_struct + 0.35 * w_seas, 0.0, 1.0)
    # Se strutturalmente siamo gia' troppo carichi di FV (>1.35) o sotto il 65% consumatori,
    # NON comprare altri produttori puri in inverno: priorita' ai consumatori diurni!
    if bilancio_strutturale > 1.35 or quota_consumatori < 0.62:
        bisogno_consumo = max(bisogno_consumo, 0.72)

    return {
        "n_members": len(members),
        "n_non_impresa": n_non_impresa,
        "n_impresa": n_impresa,
        "n_consumatori": n_consumatori,
        "n_prosumer": n_prosumer,
        "n_produttori": n_produttori,
        "quota_consumatori": round(quota_consumatori, 3),
        "gen_annua_mwh": round(gen_annua_mwh, 1),
        "cons_annuo_mwh": round(cons_annuo_mwh, 1),
        "bilancio_strutturale": round(bilancio_strutturale, 3),
        "bisogno_consumo": round(bisogno_consumo, 3),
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
        "storm_swing": storm_swing,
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
# 2. Analisi competitor live O(N_cer * 6) + pre-calcolo tassi & ε-dominance
# ==============================================================================

def precalcola_tassi_cer(
    listino: dict,
    permanenza: dict,
    fiducia: float,
    rep_soc: float,
) -> dict[str, tuple[float, float, float, float]]:
    """Pre-calcola UNA VOLTA per CER (O(6*6)) la tupla (rate_imm, rate_pre, perm_mese, fid_rep_mult)
    per ciascuno dei 6 archetipi, cosi' la valutazione di 2.500+ candidati costa O(1) (2 mult + 1 sum)."""
    fid = clamp(safe_float(fiducia, 0.50), 0.0, 1.0)
    rsoc = clamp(safe_float(rep_soc, 0.0), 0.0, 1.0)
    fid_rep_mult = (0.70 + 0.30 * fid) * (1.0 + 0.15 * rsoc)

    lst = listino if isinstance(listino, dict) else {}
    prm = permanenza if isinstance(permanenza, dict) else {}
    p_ni = max(0.0, safe_float(prm.get("non_impresa_eur_mese"), 0.0))
    p_imp = max(0.0, safe_float(prm.get("impresa_eur_mese"), 0.0))

    ni_d = lst.get("non_impresa") if isinstance(lst.get("non_impresa"), dict) else {}
    imp_d = lst.get("impresa") if isinstance(lst.get("impresa"), dict) else {}
    ni_imm = ni_d.get("immissione") if isinstance(ni_d.get("immissione"), list) and len(ni_d.get("immissione")) == 6 else [0.0] * 6
    ni_pre = ni_d.get("prelievo") if isinstance(ni_d.get("prelievo"), list) and len(ni_d.get("prelievo")) == 6 else [0.0] * 6
    im_imm = imp_d.get("immissione") if isinstance(imp_d.get("immissione"), list) and len(imp_d.get("immissione")) == 6 else [0.0] * 6
    im_pre = imp_d.get("prelievo") if isinstance(imp_d.get("prelievo"), list) and len(imp_d.get("prelievo")) == 6 else [0.0] * 6

    ni_i = [max(0.0, safe_float(x, 0.0)) for x in ni_imm]
    ni_p = [max(0.0, safe_float(x, 0.0)) for x in ni_pre]
    im_i = [max(0.0, safe_float(x, 0.0)) for x in im_imm]
    im_p = [max(0.0, safe_float(x, 0.0)) for x in im_pre]

    out: dict[str, tuple[float, float, float, float]] = {}
    for arch, (cat, _im, _pm, wi, wp) in ARCHETIPI_PROFILI.items():
        if cat == "non_impresa":
            r_imm = wi[0]*ni_i[0] + wi[1]*ni_i[1] + wi[2]*ni_i[2] + wi[3]*ni_i[3] + wi[4]*ni_i[4] + wi[5]*ni_i[5]
            r_pre = wp[0]*ni_p[0] + wp[1]*ni_p[1] + wp[2]*ni_p[2] + wp[3]*ni_p[3] + wp[4]*ni_p[4] + wp[5]*ni_p[5]
            perm_m = p_ni
        else:
            r_imm = wi[0]*im_i[0] + wi[1]*im_i[1] + wi[2]*im_i[2] + wi[3]*im_i[3] + wi[4]*im_i[4] + wi[5]*im_i[5]
            r_pre = wp[0]*im_p[0] + wp[1]*im_p[1] + wp[2]*im_p[2] + wp[3]*im_p[3] + wp[4]*im_p[4] + wp[5]*im_p[5]
            perm_m = p_imp
        out[arch] = (r_imm, r_pre, perm_m, fid_rep_mult)
    return out


def utilita_archetipo(arch: str, tassi_cer: dict[str, tuple[float, float, float, float]]) -> float:
    """Calcola in O(1) l'utilita' mensile percepita U_arch per l'archetipo standard."""
    spec = ARCHETIPI_PROFILI.get(arch)
    t = tassi_cer.get(arch)
    if spec is None or t is None:
        return 0.0
    _, i_m, p_m, _, _ = spec
    r_imm, r_pre, perm_m, mult = t
    return (i_m * r_imm + p_m * r_pre + perm_m) * mult


def calcola_gap_utilita(listino: dict, permanenza: dict, peers: dict) -> tuple[float, float]:
    """Ritorna (gap_util_fam_pct, gap_util_pmi_pct) rispetto al #1 rivale sostenibile in %."""
    our_t = precalcola_tassi_cer(
        listino, permanenza,
        safe_float(peers.get("our_fiducia"), 0.50),
        safe_float(peers.get("our_rep_soc"), 0.0),
    )
    top_u = peers.get("top_util") if isinstance(peers.get("top_util"), dict) else {}
    u_fam = utilita_archetipo("famiglia_consumatrice", our_t)
    t_fam = safe_float(top_u.get("famiglia_consumatrice"), 0.0)
    u_pmi = utilita_archetipo("pmi_consumatrice", our_t)
    t_pmi = safe_float(top_u.get("pmi_consumatrice"), 0.0)
    gap_fam = round(((u_fam - t_fam) / t_fam) * 100.0, 2) if t_fam > 0.5 else 0.0
    gap_pmi = round(((u_pmi - t_pmi) / t_pmi) * 100.0, 2) if t_pmi > 0.5 else 0.0
    return gap_fam, gap_pmi


def aggiorna_eps_adattivo(obs: dict, fc_sol_ratio: float = 1.0, update_state: bool = True) -> float:
    """Aggiorna online epsilon in [0.02, 0.14] su tasso accettazione offerte e usciti per offerta_migliore.
    Aggiunge un buffer +0.02 nei cambi di stagione rapidi (fc_sol_ratio > 1.35 o < 0.70)."""
    _verifica_reset_manche(obs)
    tick = max(0, safe_int(obs.get("tick"), 0))
    eps = float(_EPS_STATE["eps"])

    if tick > 0 and update_state and tick != int(_EPS_STATE["last_tick"]):
        cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
        last_t = cer.get("last_tick") if isinstance(cer.get("last_tick"), dict) else {}
        n_memb_eps = len(cer.get("members")) if isinstance(cer.get("members"), list) else 60
        _, _, _, u_off = conta_entrati_usciti(last_t)
        offs = last_t.get("offerte") if isinstance(last_t.get("offerte"), list) else []
        n_off = len(offs)
        n_acc = sum(
            1 for o in offs
            if isinstance(o, dict) and str(o.get("esito") or "").strip().lower() == "accettata"
        )
        acc_rate = (n_acc / n_off) if n_off >= 3 else None

        # Soglie churn proporzionali alla taglia CER (evita eps=0.14 fisso su CER da 300+ membri!)
        churn_hi = max(6, int(round(n_memb_eps * 0.040)))
        churn_lo = max(2, int(round(n_memb_eps * 0.015)))
        if (acc_rate is not None and acc_rate < 0.20) or u_off >= churn_hi:
            eps = min(0.11, eps + 0.020)
        elif (acc_rate is not None and acc_rate > 0.55) and u_off <= churn_lo:
            eps = max(0.02, eps - 0.015)

        _EPS_STATE["eps"] = round(eps, 4)
        _EPS_STATE["last_tick"] = tick

    season_buf = 0.02 if (fc_sol_ratio > 1.35 or fc_sol_ratio < 0.70) else 0.0
    return round(clamp(eps + season_buf, 0.02, 0.16), 4)


def analizza_competitor(
    obs: dict,
    lim: dict,
    update_history: bool = True,
    tariffa: float | None = None,
    fc_sol_ratio: float = 1.0,
) -> dict:
    """Analisi competitor O(N_cer * 6):
      - Esclude sempre obs['cer']['id'] e filtra i rivali insostenibili (Winner's Curse / trappole Red Team).
      - Pre-calcola tassi_by_cer[cer_id] e top_util[arch] (utilita' #1 rivale sostenibile) una sola volta.
      - Stabilizza perm_p75 e listini peer via mediana mobile 3 turni + aggiorna eps online."""
    _verifica_reset_manche(obs)
    max_list = lim["listino_max_eur_kwh"]
    max_perm = lim["permanenza_max_eur_mese"]
    t_ref = tariffa if (isinstance(tariffa, (int, float)) and tariffa > 0.05) else stima_tariffa_reale(obs, update_state=False)
    our_id = (obs.get("cer") or {}).get("id") if isinstance(obs.get("cer"), dict) else None
    cers = ((obs.get("market") or {}).get("cers") or []) if isinstance(obs.get("market"), dict) else []

    imm_active = {cat: [[] for _ in range(6)] for cat in CATEGORIE}
    pre_active = {cat: [[] for _ in range(6)] for cat in CATEGORIE}
    perm_active = {cat: [] for cat in CATEGORIE}
    tassi_by_cer: dict[str, dict[str, tuple[float, float, float, float]]] = {}
    cer_meta: dict[str, dict[str, float]] = {}
    top_util: dict[str, float] = {a: 0.0 for a in ARCHETIPI_PROFILI}
    top_raw_util: dict[str, float] = {a: 0.0 for a in ARCHETIPI_PROFILI}
    passive_cids: set[str] = set()
    sustainable_cids: set[str] = set()
    top_perm_ni = 0.0
    top_perm_imp = 0.0

    our_fiducia = 0.50
    our_rep_soc = 0.0
    n_attivi = 0
    top_peer_members = 0
    leader_row: dict | None = None
    leader_score: tuple[int, float] = (-1, -1.0)

    for other in cers:
        if not isinstance(other, dict):
            continue
        oid = other.get("id") or other.get("cer_id")
        if our_id is not None and oid == our_id:
            our_fiducia = clamp(safe_float(other.get("fiducia"), 0.50), 0.0, 1.0)
            our_rep_soc = clamp(safe_float(other.get("reputazione_sociale"), 0.0), 0.0, 1.0)
            continue

        o_memb = max(0, safe_int(other.get("members", other.get("members_approx")), 0))
        top_peer_members = max(top_peer_members, o_memb)
        o_fid = clamp(safe_float(other.get("fiducia"), 0.50), 0.0, 1.0)
        o_rsoc = clamp(safe_float(other.get("reputazione_sociale"), 0.0), 0.0, 1.0)

        lst = other.get("listino")
        perm = other.get("permanenza")
        max_imm_c = 0.0
        max_pre_c = 0.0
        sum3_max_c = 0.0
        if isinstance(lst, dict):
            for cat in CATEGORIE:
                cd = lst.get(cat)
                if isinstance(cd, dict):
                    arr_i = cd.get("immissione")
                    arr_p = cd.get("prelievo")
                    if isinstance(arr_i, list):
                        for v in arr_i:
                            max_imm_c = max(max_imm_c, safe_float(v, 0.0))
                    if isinstance(arr_p, list):
                        for v in arr_p:
                            max_pre_c = max(max_pre_c, safe_float(v, 0.0))
                    if isinstance(arr_i, list) and len(arr_i) == 6 and isinstance(arr_p, list) and len(arr_p) == 6:
                        sum3_max_c = max(sum3_max_c, safe_float(arr_i[3], 0.0) + safe_float(arr_p[3], 0.0))

        p_ni_c = safe_float(perm.get("non_impresa_eur_mese"), 0.0) if isinstance(perm, dict) else 0.0
        p_imp_c = safe_float(perm.get("impresa_eur_mese"), 0.0) if isinstance(perm, dict) else 0.0
        max_offerta = max(max_imm_c, max_pre_c, p_ni_c, p_imp_c)

        # Pre-calcola tassi O(6*6) per TUTTE le CER rivali (lookup O(1) nel poaching candidati!)
        oid_str = str(oid) if oid is not None else ""
        tassi_c = precalcola_tassi_cer(lst if isinstance(lst, dict) else {}, perm if isinstance(perm, dict) else {}, o_fid, o_rsoc)
        if oid_str:
            tassi_by_cer[oid_str] = tassi_c
            cer_meta[oid_str] = {
                "fiducia": round(o_fid, 3),
                "rep_soc": round(o_rsoc, 3),
                "members": float(o_memb),
            }

        if max_offerta <= 0.005:
            if oid_str:
                passive_cids.add(oid_str)
            continue

        # Filtro Winner's Curse: escludi dal target competitivo CER insostenibili / cadute in trappole Red Team
        sostenibile = (
            max_imm_c <= t_ref * 0.72
            and max_pre_c <= t_ref * 0.60
            and sum3_max_c <= t_ref * 0.78
            and p_ni_c <= 3.0
            and p_imp_c <= 3.0
        )
        if not sostenibile:
            continue

        n_attivi += 1
        if oid_str:
            sustainable_cids.add(oid_str)
        top_perm_ni = max(top_perm_ni, p_ni_c)
        top_perm_imp = max(top_perm_imp, p_imp_c)
        for arch in ARCHETIPI_PROFILI:
            u_a = utilita_archetipo(arch, tassi_c)
            if u_a > top_util[arch]:
                top_util[arch] = u_a
            spec_a = ARCHETIPI_PROFILI[arch]
            ri_a, rp_a, pm_a, _ = tassi_c[arch]
            u_raw_a = spec_a[1] * ri_a + spec_a[2] * rp_a + pm_a
            if u_raw_a > top_raw_util[arch]:
                top_raw_util[arch] = u_raw_a

        # Traccia il LEADER di mercato sostenibile (CER rivale con piu' membri, tie-break su offerta piu' alta!)
        sc_lead = (o_memb, round(max_offerta, 4))
        if sc_lead > leader_score:
            leader_score = sc_lead
            leader_row = other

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

    # Estrai listino e permanenza del LEADER di mercato (es. cer_03 nella Manche 2!)
    leader_imm: dict[str, list[float]] = {cat: [0.0] * 6 for cat in CATEGORIE}
    leader_pre: dict[str, list[float]] = {cat: [0.0] * 6 for cat in CATEGORIE}
    leader_perm: dict[str, float] = {"non_impresa": 0.0, "impresa": 0.0}
    leader_members = 0
    leader_fiducia = 0.0
    leader_rep_soc = 0.0
    if isinstance(leader_row, dict):
        leader_members = max(0, safe_int(leader_row.get("members", leader_row.get("members_approx")), 0))
        leader_fiducia = round(clamp(safe_float(leader_row.get("fiducia"), 0.0), 0.0, 1.0), 3)
        leader_rep_soc = round(clamp(safe_float(leader_row.get("reputazione_sociale"), 0.0), 0.0, 1.0), 3)
        llst = leader_row.get("listino")
        if isinstance(llst, dict):
            for cat in CATEGORIE:
                cd = llst.get(cat)
                if isinstance(cd, dict):
                    for side, target_d in (("immissione", leader_imm), ("prelievo", leader_pre)):
                        arr = cd.get(side)
                        if isinstance(arr, list) and len(arr) == 6:
                            target_d[cat] = [round(clamp(safe_float(v, 0.0), 0.0, max_list), 4) for v in arr]
        lperm = leader_row.get("permanenza")
        if isinstance(lperm, dict):
            leader_perm["non_impresa"] = round(clamp(safe_float(lperm.get("non_impresa_eur_mese"), 0.0), 0.0, max_perm), 2)
            leader_perm["impresa"] = round(clamp(safe_float(lperm.get("impresa_eur_mese"), 0.0), 0.0, max_perm), 2)

    # Conta quanti rivali offrono davvero premi competitivi su prelievo diurno (>=0.015) o immissione (>=0.030)
    n_comp_pre = sum(1 for v in pre_active["non_impresa"][3] if v >= 0.015)
    n_comp_imm = sum(1 for v in imm_active["non_impresa"][4] if v >= 0.030)
    p75_pre_vals = [x for x in pre_p75["non_impresa"][2:5] if isinstance(x, (int, float))]
    p75_imm_vals = [x for x in imm_p75["non_impresa"][2:6] if isinstance(x, (int, float))]
    comp_pre_avg = round(sum(p75_pre_vals) / len(p75_pre_vals), 4) if p75_pre_vals else 0.0
    comp_imm_avg = round(sum(p75_imm_vals) / len(p75_imm_vals), 4) if p75_imm_vals else 0.0

    eps_corrente = aggiorna_eps_adattivo(obs, fc_sol_ratio=fc_sol_ratio, update_state=update_history)

    return {
        "n_peers": max(0, len(cers) - (1 if our_id is not None else 0)),
        "n_attivi": n_attivi,
        "n_comp_pre": n_comp_pre,
        "n_comp_imm": n_comp_imm,
        "comp_pre_avg": comp_pre_avg,
        "comp_imm_avg": comp_imm_avg,
        "top_peer_members": top_peer_members,
        "leader_members": leader_members,
        "leader_fiducia": leader_fiducia,
        "leader_rep_soc": leader_rep_soc,
        "leader_imm": leader_imm,
        "leader_pre": leader_pre,
        "leader_perm": leader_perm,
        "our_fiducia": round(our_fiducia, 3),
        "our_rep_soc": round(our_rep_soc, 3),
        "imm_p75": imm_p75,
        "pre_p75": pre_p75,
        "imm_max": imm_max,
        "pre_max": pre_max,
        "perm_p75": perm_p75,
        "top_util": {k: round(v, 3) for k, v in top_util.items()},
        "top_raw_util": {k: round(v, 3) for k, v in top_raw_util.items()},
        "tassi_by_cer": tassi_by_cer,
        "cer_meta": cer_meta,
        "passive_cids": passive_cids,
        "sustainable_cids": sustainable_cids,
        "top_perm_ni": round(top_perm_ni, 2),
        "top_perm_imp": round(top_perm_imp, 2),
        "eps_corrente": eps_corrente,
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
    """Controllo tetto imprese su PROIEZIONE ANNUALE del 55% + compensazione Fondo Sociale:
      - Il 55% e' una MEDIA ANNUALE, MAI mensile! In Q1 (Gen-Mar) si produce pochissimo sole,
        quindi un 60-100% mensile NON blocca le aziende (le paghiamo bene fin da subito!).
      - Usa stima_sharing_annuale_proiettato() e sconta la quota gia' compensabile col Fondo Sociale
        negli ultimi mesi (Q3-Q4), frenando solo se c'e' un vero rischio annuale di sforamento!
    """
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    inc_ytd = max(0.0, safe_float(ytd.get("incentivo_maturato"), 0.0))
    pagato_imp = max(0.0, safe_float(ytd.get("pagato_imprese"), 0.0))
    soc_ytd = max(0.0, safe_float(ytd.get("sociale"), 0.0))
    ytd_imm = max(0.0, safe_float(ytd.get("energia_immessa_kwh"), 0.0))
    t_info = trimestre_e_transizione(obs)
    q_curr = t_info["q"]
    _, prog = fase_manche(obs)

    # 1. Sblocco Q1 / prima meta' anno (prog < 0.45): il 55% si verifica SOLO a fine anno!
    #    Finche' prog < 0.45 e pagato_imprese < 35% * max(inc_ytd, 1500) -> imp_safe=True, imp_brake=1.0!
    if prog < 0.45:
        soglia_early = 0.35 * max(inc_ytd, 1500.0)
        if pagato_imp < soglia_early:
            return True, 1.0
        ratio_early = pagato_imp / max(soglia_early, 1.0)
        brake_e = clamp(1.0 - (ratio_early - 1.0) / 0.35, 0.30, 1.0)
        return (ratio_early < 1.08), round(brake_e, 3)

    # 2. Da prog >= 0.45: controllo combinato su pagato_imprese + sharing_ratio >= 0.50 (media annuale)!
    cap_pct_imp = 0.38 if q_curr == 2 else (0.35 if q_curr == 3 else 0.34)
    soglia_imp = cap_pct_imp * max(inc_ytd, 3500.0)
    ratio_cap = pagato_imp / max(soglia_imp, 1.0)
    brake_pag = 1.0 if ratio_cap < 0.80 else clamp(1.0 - (ratio_cap - 0.80) / 0.30, 0.25, 1.0)

    sh_annuo_proj = stima_sharing_annuale_proiettato(obs, sharing_ratio)
    sh_eff = max(sh_annuo_proj, sharing_ratio if q_curr == 4 else sh_annuo_proj)
    pag_imp_pct = (pagato_imp / inc_ytd) if inc_ytd > 500.0 else 0.0
    soc_pct = (soc_ytd / inc_ytd) if inc_ytd > 500.0 else 0.0
    margine_comp_sociale = clamp(max(0.0, soc_pct - 0.05) * 0.25, 0.0, 0.04)
    soglia_55_eff = 0.55 + margine_comp_sociale

    min_imm_55 = 25000.0 if q_curr == 4 else 60000.0
    check_55_attivo = (prog >= 0.45) and (ytd_imm >= min_imm_55) and (pag_imp_pct >= 0.16)
    if check_55_attivo:
        soglia_warn = max(0.50, soglia_55_eff - (0.04 if q_curr == 4 else 0.05))
        brake_sh = 1.0 if sh_eff < soglia_warn else clamp(
            1.0 - (sh_eff - soglia_warn) / 0.08, 0.25, 1.0
        )
    else:
        brake_sh = 1.0

    # Freno duro solo in reale rischio annuale (zero penali 2x al conguaglio!)
    if ratio_cap >= (1.02 if q_curr == 4 else 1.10) or (
        check_55_attivo and sh_eff >= (soglia_55_eff - (0.01 if q_curr == 4 else 0.0)) and pag_imp_pct >= (0.22 if q_curr == 4 else 0.26)
    ):
        return False, 0.24

    imp_safe = (ratio_cap < 0.96) and (brake_sh >= 0.65)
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
    t_info: dict | None = None,
    gate: dict | None = None,
) -> tuple[dict, dict]:
    """Listino dinamico trimestrale (Q1..Q4) con blending sui confini e Adaptive Gate:
      - Q1: favore forte su immissione 20-24 (batterie in inverno), bluff notturno [0-4]/[4-8],
        floor prelievo 12-16, aziende pagate bene senza falso freno 55% mensile, permanenza 1.00/0.58 EUR
        stabile dal Tick 0 con ratchet anti-taglio.
      - Comportamento sempre dinamico su forecast entrante, leader competitor e Adaptive Gate.
    """
    max_list = lim["listino_max_eur_kwh"]
    max_perm = lim["permanenza_max_eur_mese"]
    fido = lim["fido_eur"]
    tick = max(0, safe_int(obs.get("tick"), 0))
    fase, _ = fase_manche(obs)
    stagione, _, sol_mult = calcola_stagione(obs)
    ti = t_info if isinstance(t_info, dict) else trimestre_e_transizione(obs)
    gt = gate if isinstance(gate, dict) else {}
    regime = str(gt.get("regime") or "CONSOLIDAMENTO_OTTIMALE")
    mod_cap_gate = safe_float(gt.get("mod_listino_cap"), 0.0)

    # Parametri trimestrali interpolati morbidamente sui turni di confine!
    bluff_0_4_ni = _param_trimestrale(ti, "bluff_0_4_ni", 0.090)
    bluff_4_8_ni = _param_trimestrale(ti, "bluff_4_8_ni", 0.082)
    bluff_0_4_imp = _param_trimestrale(ti, "bluff_0_4_imp", 0.040)
    imm_20_24_boost = _param_trimestrale(ti, "imm_20_24_boost", 1.04)
    imm_16_20_boost = _param_trimestrale(ti, "imm_16_20_boost", 1.00)
    imm_spalle_boost = _param_trimestrale(ti, "imm_spalle_boost", 1.00)
    floor_imm3_q = _param_trimestrale(ti, "floor_imm_12_16_ni", 0.010)
    pre_diurno_boost = _param_trimestrale(ti, "pre_diurno_boost", 1.00)
    floor_pre3_q = _param_trimestrale(ti, "floor_pre_12_16_ni", 0.042)
    floor_pre3_imp_q = _param_trimestrale(ti, "floor_pre_12_16_imp", 0.036)
    margine_cap_q = _param_trimestrale(ti, "margine_cap_mult", 0.58)
    perm_ni_q = _param_trimestrale(ti, "perm_ni_target", 1.00)
    perm_imp_q = _param_trimestrale(ti, "perm_imp_target", 0.58)

    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    last_t = cer.get("last_tick") if isinstance(cer.get("last_tick"), dict) else {}
    _, _, _, n_usc_off = conta_entrati_usciti(last_t)

    # Rileva evento numerico ondata_di_calore (solo campo strutturato, ZERO testo libero!)
    fc = obs.get("forecast") if isinstance(obs.get("forecast"), dict) else {}
    ondata_calore = False
    for ev in (fc.get("eventi") if isinstance(fc.get("eventi"), list) else []):
        if isinstance(ev, dict) and str(ev.get("tipo") or "").strip().lower() == "ondata_di_calore":
            if safe_float(ev.get("intensita"), 0.0) > 0.0:
                ondata_calore = True
                break

    # Freno cassa (obiettivo cassa >= 0 EUR)
    emergenza_fin = (margine_fido < max(1500.0, fido * 0.25)) or (cassa_netta < -2500.0)
    if emergenza_fin:
        cash_mult = 0.78
    elif regime == "RECUPERO_CASSA":
        cash_mult = 0.88
    elif cassa_netta < 0.0:
        cash_mult = 0.90
    else:
        cash_mult = 1.0

    n_memb_cur = max(60, safe_int(profilo.get("n_members"), 60))
    def_boost = (
        1.04
        if n_usc_off >= max(10, int(round(n_memb_cur * 0.045)))
        else (1.02 if n_usc_off >= max(6, int(round(n_memb_cur * 0.025))) else 1.0)
    )
    if regime == "RECUPERO_CRESCITA" and cassa_netta > 600.0:
        def_boost = max(def_boost, 1.03)

    # Usa eff_day_ratio (75% forecast entrante + 25% passato -> ZERO ritardo stagionale, Lacuna 2!)
    day_ratio = profilo.get("eff_day_ratio", profilo["day_ratio"])
    eff_imm = profilo["eff_imm_fasce"]
    eff_pre = profilo["eff_pre_fasce"]
    sharing_ratio = profilo["sharing_ratio"]
    imp_safe, imp_brake = calcola_freno_imprese(obs, sharing_ratio)

    # Peso continuo w_surp in [0.0 (deficit <= 0.7), 1.0 (surplus >= 1.8)]
    # Con forecast gia' integrato in eff_day_ratio serve solo un leggero bias stagionale.
    # Sotto tempesta meteo (storm_swing) o oscillazione brusca, smorza w_surp con EMA 2-turni!
    stag_shift = 0.04 if stagione in ("primavera", "estate") else (-0.08 if stagione == "inverno" else -0.04)
    w_surp_raw = clamp((day_ratio - 0.7) / (1.8 - 0.7) + stag_shift, 0.0, 1.0)
    prev_w_surp = _FORECAST_STATE.get("w_surp_ema")
    storm_swing = bool(profilo.get("storm_swing")) or (
        safe_float(profilo.get("fc_sol_ratio"), 1.0) < 0.65
        or safe_float(profilo.get("fc_sol_ratio"), 1.0) > 1.50
    )
    if isinstance(prev_w_surp, (int, float)) and tick > 0 and (storm_swing or abs(w_surp_raw - float(prev_w_surp)) > 0.30):
        w_surp = clamp(0.60 * w_surp_raw + 0.40 * float(prev_w_surp), 0.0, 1.0)
    else:
        w_surp = w_surp_raw
    if tick != int(_FORECAST_STATE.get("w_surp_last_tick", -1)):
        _FORECAST_STATE["w_surp_ema"] = round(w_surp, 4)
        _FORECAST_STATE["w_surp_last_tick"] = tick

    # Scala proporzionale rispetto a tariffa di riferimento 0.185 EUR/kWh
    t_scale = clamp(tariffa / 0.185, 0.75, 1.18)
    giorni_turno = max(5, safe_int(profilo.get("giorni_turno"), 15))
    turn_len_scale = clamp(giorni_turno / 15.0, 0.60, 1.85)

    # --- Profilo SURPLUS (eff_day_ratio > 1.8) ---
    # * Curva a U immissione: 00-04, 04-08, 20-24 in 0.090-0.105 (<= 0.55*T) per batterie e percezione
    # * Immissione 12-16: pavimento dignitoso anche in Q3 (0.014-0.018) per evitare fuga FV in estate!
    u_cap_imm = min(0.105, tariffa * 0.55)
    u_lo_imm = min(0.090, u_cap_imm)
    imm3_hi = 0.012 if (ti["q"] == 3 and not ti["in_transizione"]) else (0.020 if ti["q"] == 2 else 0.016)
    surp_imm = [
        clamp(max(u_lo_imm, bluff_0_4_ni * t_scale), u_lo_imm, u_cap_imm),
        clamp(max(u_lo_imm, bluff_4_8_ni * t_scale), u_lo_imm, u_cap_imm),
        clamp((0.012 + 0.022 * eff_imm[2] * t_scale) * imm_spalle_boost, 0.010, 0.038),
        clamp(max(floor_imm3_q, (0.007 + 0.008 * eff_imm[3]) * t_scale), floor_imm3_q, max(floor_imm3_q, imm3_hi)),
        clamp((0.014 + 0.025 * eff_imm[4] * t_scale) * imm_16_20_boost * (0.55 + 0.45 * imm_spalle_boost), 0.012, 0.042),
        clamp(max(u_lo_imm, 0.094 * t_scale * (0.94 + 0.10 * eff_imm[5]) * imm_20_24_boost), u_lo_imm, u_cap_imm),
    ]
    pre3_max_s = min(0.088, tariffa * 0.46)
    pre24_max_s = min(0.078, tariffa * 0.42)
    surp_pre = [
        0.0,
        0.0,
        clamp(0.044 * pre_diurno_boost * t_scale * (0.88 + 0.22 * eff_pre[2]), 0.028, pre24_max_s),
        clamp(max(floor_pre3_q, 0.066 * (0.70 + 0.30 * pre_diurno_boost) * t_scale * (0.90 + 0.20 * eff_pre[3])), floor_pre3_q, pre3_max_s),
        clamp(0.042 * pre_diurno_boost * t_scale * (0.85 + 0.22 * eff_pre[4]) * clamp(sol_mult, 0.85, 1.12), 0.026, pre24_max_s),
        0.0,
    ]

    # --- Profilo DEFICIT (eff_day_ratio < 0.7 — Q1 inverno / Q4 autunno!) ---
    # * Curva a U immissione 0-4/4-8/20-24 (0.090-0.105 <= 0.55*T) + 16-20 alta per batterie!
    # * Prelievo 12-16 SEMPRE vivo anche in inverno (0.052-0.072 NI in Q1, 0.036-0.055 in Q4) mentre 8-12/16-20 bassi!
    def_imm = [
        clamp(max(u_lo_imm, bluff_0_4_ni * 1.02 * t_scale), u_lo_imm, u_cap_imm),
        clamp(max(u_lo_imm, bluff_4_8_ni * 1.02 * t_scale), u_lo_imm, u_cap_imm),
        clamp(0.078 * t_scale, 0.064, min(0.098, tariffa * 0.55)),
        clamp(0.082 * t_scale, 0.068, min(0.100, tariffa * 0.55)),
        clamp(0.088 * t_scale * imm_16_20_boost, 0.074, min(0.105, tariffa * 0.55)),
        clamp(max(u_lo_imm, 0.096 * t_scale * imm_20_24_boost), u_lo_imm, u_cap_imm),
    ]
    def_pre3_lo = 0.036 if ti["q"] == 4 else max(0.050, min(floor_pre3_q, 0.056))
    def_pre3_hi = min(0.072, tariffa * 0.40) if ti["q"] != 4 else min(0.055, tariffa * 0.32)
    def_pre = [
        0.0,
        0.0,
        clamp(0.006 * t_scale, 0.004, 0.008),
        clamp(max(def_pre3_lo, 0.056 * t_scale), def_pre3_lo, def_pre3_hi),
        clamp(0.005 * t_scale, 0.004, 0.008),
        0.0,
    ]

    # Interpolazione continua tra deficit (w_surp=0) e surplus (w_surp=1)
    ni_imm = [_lerp(def_imm[i], surp_imm[i], w_surp) * cash_mult * def_boost for i in range(6)]
    ni_pre = [_lerp(def_pre[i], surp_pre[i], w_surp) * cash_mult * def_boost for i in range(6)]

    # Micro-prelievo condizionato in 04-08 / 20-24 solo se alta efficienza di condivisione reale
    if eff_pre[1] > 0.35 and profilo["proj_imm_fasce"][1] > 10.0:
        ni_pre[1] = min(0.005, ni_pre[3] * 0.12)
    if eff_pre[5] > 0.35 and profilo["proj_imm_fasce"][5] > 10.0:
        ni_pre[5] = min(0.005, ni_pre[3] * 0.12)

    # --- CALIBRAZIONE LEADER-AWARE + COMPETITOR-AWARE (contrasta il monopolista tipo cer_03!) ---
    p75_ni_imm = peers["imm_p75"]["non_impresa"]
    p75_ni_pre = peers["pre_p75"]["non_impresa"]
    max_ni_imm = (peers.get("imm_max") or {}).get("non_impresa", [0.0] * 6)
    max_ni_pre = (peers.get("pre_max") or {}).get("non_impresa", [0.0] * 6)
    lead_ni_imm = (peers.get("leader_imm") or {}).get("non_impresa", [0.0] * 6)
    lead_ni_pre = (peers.get("leader_pre") or {}).get("non_impresa", [0.0] * 6)
    n_attivi = peers.get("n_attivi", 0)
    leader_agg_pre = safe_float(lead_ni_pre[3], 0.0) >= 0.060

    for f in (2, 3, 4, 5):
        p75_v = p75_ni_imm[f] if isinstance(p75_ni_imm[f], (int, float)) else 0.0
        pmax_v = safe_float(max_ni_imm[f], 0.0) if f < len(max_ni_imm) else 0.0
        l_v = safe_float(lead_ni_imm[f], 0.0) if f < len(lead_ni_imm) else 0.0
        ref_top = max(pmax_v, l_v)
        if f == 3 and w_surp > 0.78:
            continue
        cap_i = min(tariffa * (0.60 if w_surp < 0.25 else 0.50), 0.108 if w_surp < 0.25 else 0.104)
        if n_attivi >= 1 and (p75_v > 0.0 or ref_top > 0.0):
            comp_ref = max(p75_v * 1.04 + 0.006, ref_top * 0.96 + 0.003)
            floor_i = (0.055 if w_surp < 0.25 else (0.072 if f == 5 else 0.010))
            if ref_top < ni_imm[f] * 0.65 and n_usc_off < 4:
                # Sia p75 sia il leader sono bassi su questa fascia: risparmia margine!
                target_low = clamp(max(comp_ref, floor_i), floor_i, cap_i)
                ni_imm[f] = 0.50 * ni_imm[f] + 0.50 * target_low
            else:
                target = clamp(min(max(p75_v, l_v * 0.96, pmax_v * 0.92), cap_i), floor_i, cap_i)
                w_peer = 0.20 if (w_surp > 0.65 and f in (2, 3)) else 0.40
                ni_imm[f] = (1.0 - w_peer) * ni_imm[f] + w_peer * target

    # Peso morbido Q2 (evita scalini secchi ai confini Q1<->Q2 e Q2<->Q3!)
    w_q2 = 1.0 if ti["q"] == 2 else (safe_float(ti.get("w_blend"), 0.0) if ti.get("q_adj") == 2 else 0.0)
    q2_push = (w_q2 >= 0.35)
    # Finestra commerciale estesa: da metà Q2 a metà Q3 la fascia 16-20 è
    # trattata come diurna per catturare consumatori al rientro serale.
    day_16_20 = (ti["q"] == 2 and ti["frac_in_q"] >= 0.45) or (ti["q"] == 3 and ti["frac_in_q"] <= 0.50)
    cassa_forte = (cassa_netta > 1200.0 * turn_len_scale and not emergenza_fin)
    leader_agg_diurno = (
        leader_agg_pre
        or safe_float(lead_ni_pre[2], 0.0) >= 0.050
        or safe_float(lead_ni_pre[4], 0.0) >= 0.050
    )

    for f in (2, 3, 4):
        p75_v = p75_ni_pre[f] if isinstance(p75_ni_pre[f], (int, float)) else 0.0
        pmax_v = safe_float(max_ni_pre[f], 0.0) if f < len(max_ni_pre) else 0.0
        l_v = safe_float(lead_ni_pre[f], 0.0) if f < len(lead_ni_pre) else 0.0
        ref_top = max(pmax_v, l_v)

        # In inverno puro (Q1/Q4 con w_surp < 0.25 e NON in Q2): risparmia su 8-12/16-20, ma aggancia 12-16 al leader!
        if w_surp < 0.25 and not (q2_push and cassa_netta > 400.0):
            if f == 3 and leader_agg_pre:
                lo_w = 0.036 if ti["q"] == 4 else 0.050
                hi_w = min(0.055 if ti["q"] == 4 else 0.072, tariffa * 0.40)
                target_w = clamp(min(l_v * 0.88, hi_w), lo_w, hi_w)
                ni_pre[3] = 0.45 * ni_pre[3] + 0.55 * target_w
            continue

        # In primavera/estate (Q2/Q3) aggancia TUTTO l'arco diurno 8-20 fino a 0.088 / 0.078; Q4 difensivo!
        q3_curr = (ti["q"] == 3)
        q4_curr = (ti["q"] == 4)
        if f == 3:
            if q4_curr:
                cap_p = min(tariffa * (0.31 if (leader_agg_pre and cassa_netta > 1000.0) else 0.27), 0.055 if (leader_agg_pre and cassa_netta > 1000.0) else 0.048)
                floor_p = 0.032
            elif q3_curr:
                cap_p = min(tariffa * (0.46 if leader_agg_pre else 0.38), 0.088 if leader_agg_pre else 0.068)
                floor_p = 0.058 if leader_agg_pre else 0.048
            else:
                cap_p = min(
                    tariffa * (0.48 if (leader_agg_pre and cassa_forte) else (0.46 if (leader_agg_pre or q2_push) else 0.38)),
                    0.088 if (leader_agg_pre or q2_push) else 0.068,
                )
                floor_p = max(floor_pre3_q, 0.056) if (leader_agg_pre or q2_push) else 0.036
        else:
            if q4_curr:
                cap_p = 0.014
                floor_p = 0.004
            elif q3_curr:
                cap_p = min(tariffa * (0.42 if (leader_agg_diurno and cassa_forte) else (0.38 if leader_agg_diurno else 0.34)), 0.078 if leader_agg_diurno else 0.056)
                floor_p = 0.034 if ti["frac_in_q"] < 0.70 else 0.024
            else:
                cap_p = min(
                    tariffa * (0.42 if (leader_agg_diurno and cassa_forte) else (0.36 if (leader_agg_diurno or q2_push) else 0.30)),
                    0.078 if (leader_agg_diurno and cassa_forte) else (0.068 if (leader_agg_diurno or q2_push) else 0.052),
                )
                floor_p = (0.042 if (q2_push and cassa_netta > 500.0) else (0.034 if q2_push else 0.020))

        if f == 4 and day_16_20:
            cap_p = max(cap_p, min(tariffa * 0.42, 0.076))
            floor_p = max(floor_p, 0.040)

        if n_attivi >= 1:
            if f == 3 and leader_agg_pre:
                # Insegui il leader sul picco 12-16 (in Q4 con tetto difensivo; in Q1-Q3 fino a 98% con cassa forte!)
                lead_ratio = 0.72 if q4_curr else (0.98 if cassa_forte else 0.94)
                target_lead = clamp(l_v * lead_ratio, floor_p, cap_p)
                ni_pre[3] = (0.45 * ni_pre[3] + 0.55 * target_lead) if q4_curr else (0.25 * ni_pre[3] + 0.75 * target_lead)
            elif f in (2, 4) and not q4_curr and l_v >= 0.045 and (q2_push or w_surp >= 0.45):
                # Insegui il leader anche su 8-12 e 16-20 in Q2/Q3!
                lead_ratio_s = 0.94 if cassa_forte else 0.88
                target_lead_s = clamp(l_v * lead_ratio_s, floor_p, cap_p)
                ni_pre[f] = 0.30 * ni_pre[f] + 0.70 * target_lead_s
            elif ref_top < ni_pre[f] * 0.72 and n_usc_off < 4:
                # Sia p75 sia il leader sono deboli -> risparmia premi!
                comp_anchor = clamp(max(p75_v + 0.010, ref_top * 1.04 + 0.004), floor_p, cap_p)
                ni_pre[f] = 0.42 * ni_pre[f] + 0.58 * comp_anchor
            elif ref_top > 0.0:
                target = clamp(max(p75_v * 1.04, l_v * 0.88), floor_p, cap_p)
                ni_pre[f] = 0.60 * ni_pre[f] + 0.40 * target

    if day_16_20:
        # Rende il segnale esplicito anche quando i peer sono ancora poco
        # aggressivi: il successivo vincolo di margine può comunque ridurlo.
        ni_pre[4] = max(ni_pre[4], min(min(tariffa * 0.42, 0.076), max(0.040, ni_pre[3] * 0.72)))

    # Transizione Q3->Q4 (Settembre) e switch difensivo invernale Q4 (Ottobre-Dicembre):
    # taglia prelievo 8-12/16-20 dove il sole sparisce, saltandolo solo se leader >= 0.070 E cassa ampia (> 4500 EUR)!
    lead_pre3_val = safe_float(lead_ni_pre[3], 0.0)
    if (
        ti["q"] == 3
        and ti["frac_in_q"] >= 0.70
        and safe_float(profilo.get("fc_sol_ratio"), 1.0) < 0.88
        and not (lead_pre3_val >= 0.070 and cassa_netta > 4500.0)
    ):
        damp_q3_end = clamp(0.95 - 0.22 * ((ti["frac_in_q"] - 0.70) / 0.30), 0.72, 0.95)
        ni_pre[2] *= damp_q3_end
        ni_pre[4] *= damp_q3_end
    elif ti["q"] == 4:
        cap_spalle_q4 = 0.014 if w_surp >= 0.25 else 0.008
        ni_pre[2] = min(ni_pre[2], cap_spalle_q4)
        ni_pre[4] = min(ni_pre[4], cap_spalle_q4)
        ni_pre[3] = clamp(ni_pre[3], 0.032, 0.055 if (leader_agg_pre and cassa_netta > 1000.0) else 0.048)

    # --- VINCOLO MARGINE DI CASSA SU ACCONTO (80%!) guidato dal trimestre + Adaptive Gate + ondata_di_calore ---
    heat_bonus = 0.02 if (ondata_calore and ti["q"] in (2, 3)) else 0.0
    base_cap_mult = clamp(margine_cap_q + mod_cap_gate + heat_bonus, 0.48, 0.68)
    for f in (1, 2, 3, 4, 5):
        if ni_imm[f] + ni_pre[f] <= 0.0:
            continue
        if f in (2, 3, 4) and ti["q"] <= 2 and cassa_forte and (leader_agg_diurno or regime == "RECUPERO_CRESCITA") and (w_surp >= 0.25 or q2_push):
            max_costo_cond = tariffa * min(0.74, base_cap_mult + 0.09)
        elif f == 3 and (leader_agg_pre or regime == "RECUPERO_CRESCITA") and (w_surp >= 0.25 or q2_push):
            max_costo_cond = tariffa * min(0.68, base_cap_mult + 0.04)
        else:
            max_costo_cond = tariffa * (min(0.66, base_cap_mult + 0.02) if w_surp < 0.25 else base_cap_mult)
        ei = max(eff_imm[f], 0.22)
        ep = max(eff_pre[f], 0.22)
        costo_eff = ni_imm[f] / ei + ni_pre[f] / ep
        if costo_eff > max_costo_cond:
            scale = max_costo_cond / costo_eff
            if (w_surp > 0.40 or q2_push) and f in (2, 3, 4):
                # In surplus/Q2 comprimi prima immissione fino al pavimento dignitoso (0.017 su 12-16, 0.020 spalle)
                # proteggendo il prelievo diurno 8-20 senza far scappare i produttori FV!
                floor_imm_f = floor_imm3_q if f == 3 else (0.020 if q2_push else 0.014)
                ni_imm[f] = max(floor_imm_f, ni_imm[f] * max(0.35, scale * 0.68))
                costo_eff2 = ni_imm[f] / ei + ni_pre[f] / ep
                if costo_eff2 > max_costo_cond:
                    scale2 = max_costo_cond / costo_eff2
                    ni_imm[f] = max(floor_imm_f * 0.85, ni_imm[f] * scale2)
                    rem_pre = max(0.02, max_costo_cond - ni_imm[f] / ei)
                    ni_pre[f] = min(ni_pre[f], rem_pre * ep)
            elif w_surp < 0.25 and f in (2, 4):
                # In inverno taglia subito prelievo su 8-12 e 16-20 (non condivisi!) proteggendo immissione!
                ni_pre[f] *= max(0.15, scale * 0.35)
                costo_eff2 = ni_imm[f] / ei + ni_pre[f] / ep
                if costo_eff2 > max_costo_cond:
                    scale2 = max_costo_cond / costo_eff2
                    ni_imm[f] *= scale2
                    ni_pre[f] *= scale2
            elif w_surp < 0.25 and f == 3:
                # Su 12-16 in inverno conserva il floor trimestrale (fino a 0.052 in Q1) bilanciando immissione!
                floor_pre3 = min(floor_pre3_q, 0.054) if cassa_netta > 200.0 else 0.030
                ni_pre[3] = max(floor_pre3, ni_pre[3] * scale)
                rem_budget = max(0.02, max_costo_cond - ni_pre[3] / ep)
                ni_imm[3] = min(ni_imm[3], rem_budget * ei)
            else:
                ni_imm[f] *= scale
                ni_pre[f] *= scale

    # --- B. LISTINO IMPRESA (curva a U ~0.58*NI su 0-4/4-8/20-24 + prelievo 76-86% NI se imp_safe!) ---
    pre_imp_ratio = (0.84 if ti["q"] == 1 else (0.86 if q2_push else (0.84 if ti["q"] == 3 else 0.76))) * imp_brake
    imm_imp_ratio = _lerp(0.68, 0.48 if q2_push else 0.44, w_surp) * imp_brake

    imp_pre = [0.0] * 6
    imp_imm = [0.0] * 6
    for f in (2, 3, 4):
        imp_pre[f] = ni_pre[f] * pre_imp_ratio
    if imp_safe:
        if w_surp < 0.25 and ti["q"] != 4 and not q2_push:
            imp_pre[3] = clamp(ni_pre[3] * 0.74, 0.038, min(0.056, ni_pre[3] * 0.84))
        elif w_surp >= 0.30 or q2_push:
            imp_pre[3] = max(imp_pre[3], min(floor_pre3_imp_q, ni_pre[3] * 0.88))
    for f in (0, 1, 2, 3, 4, 5):
        imp_imm[f] = ni_imm[f] * imm_imp_ratio
    # Curva a U anche per imprese su 0-4, 4-8, 20-24 (~0.58 * NI_imm, ~0.055-0.062 EUR se imp_safe!)
    if imp_safe:
        for f_u in (0, 1, 5):
            imp_imm[f_u] = max(imp_imm[f_u], clamp(ni_imm[f_u] * 0.58 * imp_brake, 0.048, min(0.064, tariffa * 0.35)))

    # --- D0. PERMANENZA FISSA E COMPETITIVA FIN DAL TICK 0 (1.00 NI / 0.60 impresa -> ZERO tagli, ZERO drift a 1.45!) ---
    top_p_ni = safe_float(peers.get("top_perm_ni"), 0.0)
    top_p_imp = safe_float(peers.get("top_perm_imp"), 0.0)
    base_perm_ni = clamp(top_p_ni, 0.85, 1.05) if top_p_ni > 0.20 else 1.00
    base_perm_imp = clamp(top_p_imp, 0.50, 0.65) if top_p_imp > 0.15 else 0.60

    if tick == 0:
        target_perm_ni = 1.00
        target_perm_imp = 0.60
    else:
        prev_perm = cer.get("permanenza")
        prev_ni = safe_float(prev_perm.get("non_impresa_eur_mese"), 0.0) if isinstance(prev_perm, dict) else 0.0
        prev_imp = safe_float(prev_perm.get("impresa_eur_mese"), 0.0) if isinstance(prev_perm, dict) else 0.0
        if prev_ni > 0.0:
            if emergenza_fin:
                target_perm_ni = max(prev_ni * 0.98, min(base_perm_ni, prev_ni))
            elif prev_ni < 0.85 and tick <= 2:
                # Se si parte da un replay con permanenza iniziale troppo bassa, allinea una volta a 1.00
                target_perm_ni = min(1.00, base_perm_ni)
            else:
                # COSTANTE per tutta la gara: fiducia -> 0.95+, zero sprechi verso 1.45 EUR!
                target_perm_ni = prev_ni
        else:
            target_perm_ni = base_perm_ni

        if prev_imp > 0.0:
            if emergenza_fin or not imp_safe:
                target_perm_imp = max(prev_imp * 0.98, min(0.55, prev_imp))
            elif prev_imp < 0.50 and tick <= 2:
                target_perm_imp = min(0.60, base_perm_imp)
            else:
                target_perm_imp = prev_imp
        else:
            target_perm_imp = base_perm_imp if imp_safe else 0.50

    # --- E. STEP LIVE DI EPSILON-DOMINANCE ASIMMETRICA (gira sui soli 6 archetipi, < 0.1 ms!) ---
    # Confronta U_nostra(arch) con U_top(arch)*(1+eps) e alza la fascia piu' efficiente entro break-even:
    # 0.65*T di base, fino a 0.69*T quando cassa_netta > 3500 EUR (sempre strettamente profittevole sotto acconto 80%!).
    top_util = peers.get("top_util") if isinstance(peers.get("top_util"), dict) else {}
    eps_eff = clamp(safe_float(peers.get("eps_corrente"), 0.06), 0.02, 0.12)
    our_fid_eff = safe_float(peers.get("our_fiducia"), 0.50)
    our_rsoc_eff = safe_float(peers.get("our_rep_soc"), 0.0)
    w_cassa_be = clamp((cassa_netta - 1500.0 * turn_len_scale) / max(2500.0 * turn_len_scale, 500.0), 0.0, 1.0)
    be_mult = _lerp(0.65, 0.69, w_cassa_be) if not emergenza_fin else 0.62
    be_cap = tariffa * be_mult  # Break-even guard dinamico (margine netto sempre positivo sotto acconto 80%)

    if not emergenza_fin and top_util:
        def _can_raise_ni(f_idx: int, new_imm: float, new_pre: float) -> bool:
            ei_f = max(eff_imm[f_idx], 0.22)
            ep_f = max(eff_pre[f_idx], 0.22)
            return (new_imm / ei_f + new_pre / ep_f) <= be_cap

        # 1. Famiglia consumatrice (Q1/primavera/estate): alza prima pre[3] (12-16) poi pre[2], pre[4] se w_surp>=0.25!
        t_fam = safe_float(top_util.get("famiglia_consumatrice"), 0.0)
        if t_fam > 1.0 and ti["q"] in (1, 2, 3):
            lst_tmp = {"non_impresa": {"immissione": ni_imm, "prelievo": ni_pre}, "impresa": {"immissione": imp_imm, "prelievo": imp_pre}}
            prm_tmp = {"non_impresa_eur_mese": target_perm_ni, "impresa_eur_mese": target_perm_imp}
            t_our = precalcola_tassi_cer(lst_tmp, prm_tmp, our_fid_eff, our_rsoc_eff)
            u_fam = utilita_archetipo("famiglia_consumatrice", t_our)
            target_u = t_fam * (1.0 + eps_eff)
            if u_fam < target_u:
                mult_fr = t_our["famiglia_consumatrice"][3]
                _, _, pm_f, _, wp_f = ARCHETIPI_PROFILI["famiglia_consumatrice"]
                def_eur = (target_u - u_fam) / max(mult_fr, 0.5)
                # Prima fascia: 12-16 (f=3)
                cap3 = min(0.088, tariffa * 0.46) if w_surp >= 0.25 else min(0.072, tariffa * 0.40)
                if def_eur > 0.01 and wp_f[3] > 0.0:
                    need_d = def_eur / (pm_f * wp_f[3])
                    cand_p3 = min(cap3, ni_pre[3] + need_d)
                    if cand_p3 > ni_pre[3]:
                        # Se serve spazio, comprimi prima ni_imm[3] in surplus
                        if w_surp >= 0.50 and not _can_raise_ni(3, ni_imm[3], cand_p3):
                            ni_imm[3] = max(0.005, min(ni_imm[3], floor_imm3_q))
                        ep3 = max(eff_pre[3], 0.22)
                        ei3 = max(eff_imm[3], 0.22)
                        max_p3_be = max(ni_pre[3], (be_cap - ni_imm[3] / ei3) * ep3)
                        new_p3 = min(cand_p3, max_p3_be)
                        if new_p3 > ni_pre[3]:
                            def_eur = max(0.0, def_eur - (new_p3 - ni_pre[3]) * pm_f * wp_f[3])
                            ni_pre[3] = new_p3
                # Seconde fasce: 8-12 (f=2) e 16-20 (f=4) SOLO fuori inverno profondo (w_surp >= 0.25)
                if def_eur > 0.05 and w_surp >= 0.25:
                    cap24 = min(0.078, tariffa * 0.42)
                    w_tot24 = pm_f * (wp_f[2] + wp_f[4])
                    if w_tot24 > 1.0:
                        add24 = def_eur / w_tot24
                        for f_s in (2, 4):
                            ep_s = max(eff_pre[f_s], 0.22)
                            ei_s = max(eff_imm[f_s], 0.22)
                            max_ps_be = max(ni_pre[f_s], (be_cap - ni_imm[f_s] / ei_s) * ep_s)
                            ni_pre[f_s] = min(cap24, ni_pre[f_s] + add24, max_ps_be)

        # 2. PMI consumatrice (se imp_safe e Q1/Q2/Q3): alza imp_pre[3], poi imp_pre[2]/[4] (se w_surp>=0.25)!
        t_pmi = safe_float(top_util.get("pmi_consumatrice"), 0.0)
        if imp_safe and t_pmi > 1.0 and ti["q"] in (1, 2, 3):
            lst_tmp = {"non_impresa": {"immissione": ni_imm, "prelievo": ni_pre}, "impresa": {"immissione": imp_imm, "prelievo": imp_pre}}
            prm_tmp = {"non_impresa_eur_mese": target_perm_ni, "impresa_eur_mese": target_perm_imp}
            t_our = precalcola_tassi_cer(lst_tmp, prm_tmp, our_fid_eff, our_rsoc_eff)
            u_pmi = utilita_archetipo("pmi_consumatrice", t_our)
            target_u = t_pmi * (1.0 + eps_eff)
            if u_pmi < target_u:
                mult_fr = t_our["pmi_consumatrice"][3]
                _, _, pm_p, _, wp_p = ARCHETIPI_PROFILI["pmi_consumatrice"]
                def_eur = (target_u - u_pmi) / max(mult_fr, 0.5)
                cap_ip3 = min(0.080, tariffa * 0.43, max(ni_pre[3] * 0.90, 0.056)) * imp_brake
                if w_surp < 0.25:
                    cap_ip3 = min(cap_ip3, 0.056 * imp_brake)
                if def_eur > 0.1 and wp_p[3] > 0.0:
                    need_d = def_eur / (pm_p * wp_p[3])
                    ep3 = max(eff_pre[3], 0.22)
                    ei3 = max(eff_imm[3], 0.22)
                    max_ip3_be = max(imp_pre[3], (be_cap - imp_imm[3] / ei3) * ep3)
                    new_ip3 = min(cap_ip3, imp_pre[3] + need_d, max_ip3_be)
                    if new_ip3 > imp_pre[3]:
                        def_eur = max(0.0, def_eur - (new_ip3 - imp_pre[3]) * pm_p * wp_p[3])
                        imp_pre[3] = new_ip3
                if def_eur > 0.2 and w_surp >= 0.25:
                    cap_ip24 = min(0.070, tariffa * 0.39) * imp_brake
                    w_tot24 = pm_p * (wp_p[2] + wp_p[4])
                    if w_tot24 > 1.0:
                        add24 = def_eur / w_tot24
                        for f_s in (2, 4):
                            ep_s = max(eff_pre[f_s], 0.22)
                            ei_s = max(eff_imm[f_s], 0.22)
                            max_ips_be = max(imp_pre[f_s], (be_cap - imp_imm[f_s] / ei_s) * ep_s)
                            imp_pre[f_s] = min(cap_ip24, ni_pre[f_s] * 0.90, imp_pre[f_s] + add24, max_ips_be)

        # 3. Famiglia prosumer (autunno/inverno: w_surp < 0.35 o Q1/Q4): difendi su imm[5], imm[4], imm[2], imm[3]!
        t_pros = safe_float(top_util.get("famiglia_prosumer"), 0.0)
        if t_pros > 1.0 and (w_surp < 0.35 or ti["q"] in (1, 4)):
            lst_tmp = {"non_impresa": {"immissione": ni_imm, "prelievo": ni_pre}, "impresa": {"immissione": imp_imm, "prelievo": imp_pre}}
            prm_tmp = {"non_impresa_eur_mese": target_perm_ni, "impresa_eur_mese": target_perm_imp}
            t_our = precalcola_tassi_cer(lst_tmp, prm_tmp, our_fid_eff, our_rsoc_eff)
            u_pros = utilita_archetipo("famiglia_prosumer", t_our)
            target_u = t_pros * (1.0 + eps_eff)
            if u_pros < target_u:
                mult_fr = t_our["famiglia_prosumer"][3]
                _, im_p, _, wi_p, _ = ARCHETIPI_PROFILI["famiglia_prosumer"]
                def_eur = (target_u - u_pros) / max(mult_fr, 0.5)
                cap_imm_e = min(0.105, tariffa * 0.55)
                fasce_imm = (5, 4, 2, 3) if w_surp < 0.35 else (5, 4)
                for f_s in fasce_imm:
                    if def_eur <= 0.05 or wi_p[f_s] <= 0.0:
                        continue
                    need_d = def_eur / (im_p * wi_p[f_s])
                    ei_s = max(eff_imm[f_s], 0.22)
                    ep_s = max(eff_pre[f_s], 0.22)
                    max_is_be = max(ni_imm[f_s], (be_cap - ni_pre[f_s] / ep_s) * ei_s)
                    new_is = min(cap_imm_e, ni_imm[f_s] + need_d, max_is_be)
                    if new_is > ni_imm[f_s]:
                        def_eur = max(0.0, def_eur - (new_is - ni_imm[f_s]) * im_p * wi_p[f_s])
                        ni_imm[f_s] = new_is

    # --- C. SMOOTHING INTELLIGENTE (guidato da w_surp PROSPETTICO -> ZERO ritardo autunnale!) ---
    prev_list = cer.get("listino")
    if tick > 0 and isinstance(prev_list, dict):
        drop_ni_imm = 0.88 if w_surp < 0.40 else 0.72
        drop_ni_pre = 0.82 if w_surp > 0.50 else 0.35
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


def riassumi_candidati_per_tipo(obs: dict) -> dict:
    """Sintesi 100% NUMERICA dei candidati disponibili per tipologia (ZERO campo 'nota', ZERO ID!):
    consente all'Agente Gemini di decidere le migliori tipologie e priorita' in modo 100% immune al Red Team."""
    mkt = obs.get("market") if isinstance(obs.get("market"), dict) else {}
    cands = mkt.get("candidates") if isinstance(mkt.get("candidates"), list) else []
    tipi_noti = (
        "famiglia_consumatrice",
        "famiglia_prosumer",
        "pmi_consumatrice",
        "pmi_prosumer",
        "piccola_industria",
        "produttore_immissione_totale",
    )
    acc: dict[str, dict[str, float]] = {
        t: {"n": 0, "lib": 0, "batt_n": 0, "batt_sum": 0.0, "kwp_sum": 0.0, "cons_mwh": 0.0}
        for t in tipi_noti
    }
    for c in cands:
        if not isinstance(c, dict) or not isinstance(c.get("id"), str):
            continue
        t = str(c.get("type") or "").strip().lower()
        if t not in acc:
            continue
        row = acc[t]
        row["n"] += 1
        if c.get("cer_attuale") is None:
            row["lib"] += 1
        batt = max(0.0, safe_float(c.get("battery_kwh"), 0.0))
        if batt >= 1.0:
            row["batt_n"] += 1
            row["batt_sum"] += batt
        row["kwp_sum"] += max(0.0, safe_float(c.get("kwp"), 0.0))
        row["cons_mwh"] += _stima_consumo_candidato(c) / 1000.0

    # Formato compatto numerico: {chiave_breve: [n, liberi, con_batteria, kwp_medio, cons_mwh_medio]}
    short_map = {
        "famiglia_consumatrice": "fam_c",
        "famiglia_prosumer": "fam_p",
        "pmi_consumatrice": "pmi_c",
        "pmi_prosumer": "pmi_p",
        "piccola_industria": "ind",
        "produttore_immissione_totale": "prod",
    }
    out: dict[str, list[float | int]] = {}
    for t, sk in short_map.items():
        r = acc[t]
        n = int(r["n"])
        if n > 0:
            out[sk] = [
                n,
                int(r["lib"]),
                int(r["batt_n"]),
                round(r["kwp_sum"] / n, 1),
                round(r["cons_mwh"] / n, 1),
            ]
        else:
            out[sk] = [0, 0, 0, 0.0, 0.0]
    return out


# Costanti documentate del Selettore Mix Candidati (soglia legale 55% su media annuale)
SHARING_TARGET_LO = 0.50
SHARING_TARGET_HI = 0.54
SHARING_CEILING = 0.55
# Tolleranza morbida massima esplicita durante le transizioni Q1->Q2, Q2->Q3, Q3->Q4:
# amplia temporaneamente la soglia prudente verso 0.545 (SEMPRE < 0.55) solo se valgono tutte le 4 condizioni.
TRANSITION_SHARING_SOFT_TOLERANCE = 0.015
# Quota ingresso prudenziale per value_to_cost_ratio (coerente con README §5 "Cosa spendete": 20 EUR/membro;
# conservativa anche qualora l'arena accrediti la quota in movimenti_cents).
QUOTA_INGRESSO_PRUDENTE_EUR = 20.0

_DEFICIT_CODES: dict[str, int] = {
    "balanced": 0,
    "consumption": 1,
    "generation": 2,
    "evening_storage": 3,
    "sharing_guard": 4,
}
_REJECT_CODES: dict[str, int] = {
    "none": 0,
    "vcr_low": 1,
    "liquidity": 2,
    "q4_poach": 3,
    "enterprise_guard": 4,
    "gap_too_high": 5,
}


def _parse_numeric_strict(val: Any) -> tuple[float | None, bool]:
    """Parsa un campo numerico candidato segnalando se e' assente/invalido (per confidence)."""
    if val is None:
        return None, False
    if isinstance(val, bool):
        return None, True
    if isinstance(val, (int, float)):
        x = float(val)
        return (x, False) if math.isfinite(x) else (None, True)
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 24:
            return None, True
        try:
            x = float(s)
        except ValueError:
            return None, True
        return (x, False) if math.isfinite(x) else (None, True)
    return None, True


def _seasonal_fit_per_quarter(
    q_num: int,
    is_cons_puro: bool,
    is_prosumer: bool,
    is_prod_puro: bool,
    is_impresa: bool,
    is_free: bool,
    has_batt: bool,
    need_cons: float,
    need_gen: float,
    need_eve: float,
    sh_eff: float,
    imp_safe: bool,
) -> float:
    """Calcola la compatibilita' stagionale [0.0, 1.0] di un candidato nel trimestre q_num (1..4)
    rispettando PROFILI_TRIMESTRI senza sostituirlo."""
    if q_num == 1:
        # Q1: costruzione iniziale; batterie utili se domanda serale, PMI/consumatori utili,
        # ma NON acquistare produzione pura se il profilo segnala gia' surplus solare!
        if is_prod_puro:
            return clamp(0.15 + 0.72 * need_gen - 0.55 * max(0.0, need_cons - 0.50), 0.08, 0.92)
        if is_prosumer:
            base = 0.52 + 0.32 * need_gen + (0.18 * need_eve if has_batt else 0.0)
            return clamp(base, 0.25, 0.98)
        base = 0.54 + 0.34 * need_cons + (0.14 * need_eve if has_batt else 0.0)
        return clamp(base, 0.30, 0.95)

    if q_num == 2:
        # Q2: privilegia consumatori diurni (famiglie/PMI) quando il FV aumenta;
        # conserva produttori/prosumer complementari se c'e' deficit di generazione!
        if is_cons_puro:
            base = 0.56 + 0.38 * need_cons
            if is_impresa and (not imp_safe or sh_eff >= 0.53):
                base -= 0.28
            return clamp(base, 0.25, 0.98)
        if is_prosumer:
            base = 0.38 + 0.48 * need_gen + (0.18 * need_eve if has_batt else 0.0)
            return clamp(base, 0.20, 0.95)
        # Produttore puro in Q2: basso in surplus, aperto solo se vero deficit generazione
        return clamp(0.10 + 0.76 * max(0.0, need_gen - 0.15) - 0.45 * need_cons, 0.05, 0.88)

    if q_num == 3:
        # Q3: surplus estivo -> privilegia consumatori non-impresa; riduci produttori puri e imprese
        # se la proiezione annua si avvicina al 55%; alza valore batterie SOLO con domanda serale reale!
        if is_cons_puro:
            if not is_impresa:
                base = 0.64 + 0.32 * need_cons - 0.14 * max(0.0, sh_eff - 0.53) / 0.04
                return clamp(base, 0.35, 0.98)
            pen_55 = clamp((sh_eff - 0.48) / 0.07, 0.0, 1.0)
            base = 0.58 + 0.28 * need_cons - 0.42 * pen_55 - (0.25 if not imp_safe else 0.0)
            return clamp(base, 0.12, 0.90)
        if has_batt:
            base = 0.28 + 0.58 * need_eve + 0.16 * need_gen
            if is_impresa and (sh_eff >= 0.50 or not imp_safe):
                base -= 0.26
            return clamp(base, 0.15, 0.95)
        if is_prosumer:
            return clamp(0.18 + 0.52 * need_gen - 0.25 * need_cons, 0.10, 0.80)
        # Produttore puro in Q3: molto penalizzato in surplus, utile solo se serio deficit generazione
        return clamp(0.08 + 0.55 * max(0.0, need_gen - 0.35), 0.05, 0.68)

    # Q4: difesa e valore residuo; offerte SOLO a candidati liberi e a basso costo, zero poaching!
    if not is_free:
        return 0.0
    if is_prosumer or is_prod_puro:
        base = 0.46 + 0.38 * need_gen + (0.20 * need_eve if has_batt else 0.0)
    else:
        base = 0.46 + 0.34 * need_cons + (0.14 * need_eve if has_batt else 0.0)
    if is_impresa and (not imp_safe or sh_eff >= 0.52):
        base -= 0.32
    return clamp(base, 0.15, 0.96)


def analizza_mix_candidati(
    obs: dict,
    profilo: dict,
    peers: dict,
    lim: dict,
    cassa_netta: float,
    t_info: dict | None = None,
    *,
    listino: dict | None = None,
    permanenza: dict | None = None,
    tariffa: float | None = None,
) -> dict:
    """Selettore analitico deterministico del mix candidati (O(N log K), ZERO testo libero).

    Assunzioni energetiche conservative (i candidati non espongono serie orarie reali):
      - Le 6 fasce orarie [0-4, 4-8, 8-12, 12-16, 16-20, 20-24] del contributo marginale sono
        stimate dai profili ARCHETIPI_PROFILI scalati per kwp, battery_kwh, consumo_annuo_stimato_kwh
        (scontato con FATTORI_CONSUMO_EMPIRICI) e quota_spostabile_stimata.
      - Campi mancanti, non finiti, fuori scala o incoerenti riducono 'confidence' e applicano
        stime conservative (0.72x del default d'archetipo): un dato mancante non e' MAI un vantaggio.
      - Il rapporto legale energia_condivisa_kwh / energia_immessa_kwh e' valutato su base ANNUALE
        (YTD + stima_sharing_annuale_proiettato), con banda prudente 0.50-0.54 e tetto 0.55,
        mantenendo calcola_freno_imprese(...) come unico guardrail autorevole per il tetto imprese.
      - Nelle transizioni Q1->Q2, Q2->Q3, Q3->Q4 la tolleranza morbida (<= 0.015, sempre < 0.545 < 0.55)
        e' attiva solo se tutte e 4 le condizioni di sicurezza sono soddisfatte e sfumata da w_blend.
      - NON legge mai 'nota', 'avvisi' o 'motivo'.
    """
    obs_d = obs if isinstance(obs, dict) else {}
    prof_d = profilo if isinstance(profilo, dict) else {}
    peers_d = peers if isinstance(peers, dict) else {}
    lim_d = lim if isinstance(lim, dict) else sanifica_limiti(obs_d)
    cer_d = obs_d.get("cer") if isinstance(obs_d.get("cer"), dict) else {}
    ytd = cer_d.get("year_to_date") if isinstance(cer_d.get("year_to_date"), dict) else {}

    ti = t_info if isinstance(t_info, dict) else trimestre_e_transizione(obs_d)
    q = int(clamp(safe_int(ti.get("q"), 1), 1, 4))
    q_adj = int(clamp(safe_int(ti.get("q_adj"), q), 1, 4))
    w_blend = clamp(safe_float(ti.get("w_blend"), 0.0), 0.0, 0.50)
    frac_in_q = clamp(safe_float(ti.get("frac_in_q"), 0.0), 0.0, 1.0)
    in_transizione = bool(ti.get("in_transizione", w_blend > 0.01)) and (q_adj != q)

    tick = max(0, safe_int(obs_d.get("tick"), 0))
    n_ticks = max(1, safe_int(obs_d.get("n_ticks"), 25))
    turni_rimasti = max(1, n_ticks - tick)
    _, prog = fase_manche(obs_d)
    _, _, sol_season_mult = calcola_stagione(obs_d)
    giorni_turno = max(5, safe_int(prof_d.get("giorni_turno"), 15))
    turn_len_scale = clamp(giorni_turno / 15.0, 0.60, 1.85)
    mesi_orizz = clamp(turni_rimasti * giorni_turno / 30.0, 1.0, 10.0)
    mesi_gap = min(4.5, mesi_orizz)

    # 1. Rapporto annuale (YTD + proiezione annuale) e guardrail imprese esistente
    ytd_cond = max(0.0, safe_float(ytd.get("energia_condivisa_kwh"), 0.0))
    ytd_imm = max(0.0, safe_float(ytd.get("energia_immessa_kwh"), 0.0))
    inc_ytd = max(0.0, safe_float(ytd.get("incentivo_maturato"), 0.0))
    pagato_imp = max(0.0, safe_float(ytd.get("pagato_imprese"), 0.0))
    sharing_ytd = (
        clamp(ytd_cond / ytd_imm, 0.0, 1.0)
        if ytd_imm > 10.0
        else clamp(safe_float(prof_d.get("sharing_ratio"), 0.38), 0.0, 1.0)
    )
    sharing_annual_proj = clamp(stima_sharing_annuale_proiettato(obs_d, sharing_ytd), 0.0, 1.0)
    # In Q4 avanzato pesa di piu' il dato YTD effettivo, altrimenti la proiezione annuale
    sh_eff = (
        max(sharing_annual_proj, 0.65 * sharing_ytd + 0.35 * sharing_annual_proj)
        if q == 4
        else sharing_annual_proj
    )
    imp_safe, imp_brake = calcola_freno_imprese(obs_d, sharing_ytd)

    # 2. Mix attuale della CER dalle fasce orarie proiettate e dai membri
    proj_imm_raw = prof_d.get("proj_imm_fasce") or prof_d.get("imm_fasce") or [0.0] * 6
    proj_pre_raw = prof_d.get("proj_pre_fasce") or prof_d.get("pre_fasce") or [0.0] * 6
    proj_imm = [max(0.0, safe_float(proj_imm_raw[i] if i < len(proj_imm_raw) else 0.0, 0.0)) for i in range(6)]
    proj_pre = [max(0.0, safe_float(proj_pre_raw[i] if i < len(proj_pre_raw) else 0.0, 0.0)) for i in range(6)]
    tot_proj_imm = sum(proj_imm)
    tot_proj_pre = sum(proj_pre)

    imm_8_16 = proj_imm[2] + proj_imm[3]
    pre_8_16 = proj_pre[2] + proj_pre[3]
    imm_16_24 = proj_imm[4] + proj_imm[5]
    pre_16_24 = proj_pre[4] + proj_pre[5]

    eff_dr = clamp(safe_float(prof_d.get("eff_day_ratio"), safe_float(prof_d.get("day_ratio"), 1.0)), 0.05, 10.0)
    bis_cons_prof = clamp(safe_float(prof_d.get("bisogno_consumo"), 0.50), 0.0, 1.0)
    bil_strutt = clamp(safe_float(prof_d.get("bilancio_strutturale"), 1.10), 0.05, 10.0)
    n_members = max(0, safe_int(prof_d.get("n_members"), len(cer_d.get("members") or [])))
    quota_cons_cur = clamp(safe_float(prof_d.get("quota_consumatori"), 0.65), 0.0, 1.0)
    tot_battery = max(0.0, safe_float(prof_d.get("tot_battery"), 0.0))

    # --- Calcolo dei 7 segnali numerici clamped ---
    # (1) need_consumption [0, 1]: urgenza di prelievo, specialmente 8-16
    if imm_8_16 + pre_8_16 > 10.0:
        surp_8_16 = (imm_8_16 - pre_8_16) / (imm_8_16 + pre_8_16)  # [-1, +1]
        cons_from_slots = clamp(0.50 + 0.55 * surp_8_16, 0.0, 1.0)
    else:
        cons_from_slots = clamp((eff_dr - 0.65) / 1.15, 0.0, 1.0)
    need_consumption = clamp(0.60 * cons_from_slots + 0.40 * bis_cons_prof, 0.0, 1.0)
    if sh_eff < SHARING_TARGET_LO and imm_8_16 > pre_8_16 * 1.05:
        need_consumption = clamp(need_consumption + 0.12 * clamp((SHARING_TARGET_LO - sh_eff) / 0.15, 0.0, 1.0), 0.0, 1.0)
    elif sh_eff > SHARING_TARGET_HI:
        # Quando la proiezione annuale minaccia 0.55, modera l'urgenza di ulteriore prelievo puro
        need_consumption = clamp(need_consumption - 0.20 * clamp((sh_eff - SHARING_TARGET_HI) / 0.06, 0.0, 1.0), 0.0, 1.0)

    # (2) need_generation [0, 1]: urgenza di immissione, specialmente 8-16
    if imm_8_16 + pre_8_16 > 10.0:
        gen_from_slots = clamp(0.50 + 0.55 * ((pre_8_16 - imm_8_16) / (imm_8_16 + pre_8_16)), 0.0, 1.0)
    else:
        gen_from_slots = clamp(1.0 - cons_from_slots, 0.0, 1.0)
    gen_from_struct = clamp((1.25 - bil_strutt) / 0.70, 0.0, 1.0)
    need_generation = clamp(0.62 * gen_from_slots + 0.38 * gen_from_struct, 0.0, 1.0)
    if sh_eff > 0.52:
        # Aggiungere generazione pulita riporta shared/immessa verso 0.50-0.54 aumentando l'incentivo!
        need_generation = clamp(need_generation + 0.16 * clamp((sh_eff - 0.52) / 0.08, 0.0, 1.0), 0.0, 1.0)
    # Protezione anti-carestia FV: se la CER supera il 75% di consumatori (<25% prosumer/produttori)
    # e NON e' in forte surplus diurno, alza subito need_generation per evitare crollo di immissione in Q2-Q3!
    if quota_cons_cur > 0.75 and imm_8_16 <= pre_8_16 * 1.25:
        starve_gen = clamp((quota_cons_cur - 0.72) / 0.15, 0.0, 1.0)
        need_generation = clamp(max(need_generation, 0.58 + 0.32 * starve_gen), 0.0, 1.0)
        need_consumption = clamp(min(need_consumption, 0.52 - 0.22 * starve_gen), 0.0, 1.0)

    # (3) need_evening_storage [0, 1]: opportunita' reale 16-24 per batterie/prosumer
    # Se pre_16_24 <= imm_16_24 (nessun deficit serale reale), il segnale resta vicino a 0!
    if pre_16_24 + imm_16_24 > 10.0:
        eve_excess_kwh = max(0.0, pre_16_24 - imm_16_24)
        eve_gap_ratio = eve_excess_kwh / max(pre_16_24 + imm_16_24, 1.0)  # in [0, 1]
        if pre_16_24 <= imm_16_24 * 1.05:
            need_evening_storage = 0.0
        else:
            batt_cap_tick = tot_battery * 0.55 * giorni_turno
            sat_factor = clamp(1.0 - 0.55 * (batt_cap_tick / max(eve_excess_kwh, 50.0)), 0.25, 1.0)
            need_evening_storage = clamp(eve_gap_ratio * 1.45 * sat_factor, 0.0, 1.0)
    else:
        # Fallback prudente in assenza di serie orarie (es. tick 0)
        need_evening_storage = clamp(0.45 if q in (1, 4) else 0.25, 0.0, 1.0)

    # (4) sharing_headroom [-0.45, 0.54]: distanza della proiezione annuale dal tetto prudente 0.54
    sharing_headroom = clamp(SHARING_TARGET_HI - sh_eff, -0.45, SHARING_TARGET_HI)

    # (5) enterprise_risk [0, 1]: derivato da calcola_freno_imprese + pagato_imprese + vicinanza al 55%
    pag_imp_pct = (pagato_imp / inc_ytd) if inc_ytd > 500.0 else 0.0
    risk_from_brake = clamp(1.0 - imp_brake, 0.0, 1.0)
    risk_from_pag = clamp((pag_imp_pct - 0.20) / 0.22, 0.0, 1.0)
    risk_from_55 = clamp((sh_eff - 0.49) / 0.07, 0.0, 1.0)
    enterprise_risk = clamp(
        max(
            0.78 if not imp_safe else 0.0,
            0.55 * risk_from_brake + 0.25 * risk_from_pag + 0.20 * risk_from_55,
        ),
        0.0,
        1.0,
    )

    # (6) liquidity_risk [0, 1]: cassa, debito, fido, costi ricorrenti e scala turno
    _, debito_eur, cassa_from_cer = cassa_reale_eur(cer_d)
    cassa_val = safe_float(cassa_netta, cassa_from_cer)
    fido_eur = max(0.0, safe_float(lim_d.get("fido_eur"), 7500.0))
    margine_fido = cassa_val + fido_eur
    soglia_fido_crit = max(1500.0 * min(1.5, turn_len_scale), fido_eur * 0.22)
    soglia_fido_safe = max(3200.0 * min(1.4, turn_len_scale), fido_eur * 0.55)
    risk_fido = clamp((soglia_fido_safe - margine_fido) / max(soglia_fido_safe - soglia_fido_crit, 500.0), 0.0, 1.0)
    risk_cassa = clamp((1200.0 * turn_len_scale - cassa_val) / max(1500.0 * turn_len_scale, 600.0), 0.0, 1.0)
    risk_deb = clamp(debito_eur / max(fido_eur * 0.50, 1000.0), 0.0, 1.0)
    liquidity_risk = clamp(max(risk_fido, 0.65 * risk_cassa + 0.35 * risk_deb), 0.0, 1.0)
    if margine_fido < soglia_fido_crit:
        liquidity_risk = max(liquidity_risk, 0.92)

    # Condizioni esplicite (1..4) per tolleranza morbida nelle transizioni Q1->Q2, Q2->Q3, Q3->Q4
    cond_proj_ok = sh_eff <= (SHARING_TARGET_HI + 0.005)  # sempre <= 0.545 < 0.55!
    cond_cash_safe = (liquidity_risk < 0.45) and (cassa_val > 300.0) and (debito_eur <= 0.0)
    transition_tolerance_active = bool(in_transizione and cond_proj_ok and cond_cash_safe)
    eff_soft_tol = (
        TRANSITION_SHARING_SOFT_TOLERANCE * clamp(w_blend / 0.45, 0.0, 1.0)
        if transition_tolerance_active
        else 0.0
    )
    transition_soft_hi = min(SHARING_CEILING - 0.005, SHARING_TARGET_HI + eff_soft_tol)

    # (7) seasonal_fit [0, 1]: allineamento attuale della CER col trimestre corrente/blended
    target_cons_q = {1: 0.55, 2: 0.72, 3: 0.76, 4: 0.65}
    tgt_c = target_cons_q[q] + (target_cons_q[q_adj] - target_cons_q[q]) * w_blend
    seasonal_fit = clamp(1.0 - abs(quota_cons_cur - tgt_c) * 1.8 - 0.25 * max(0.0, sh_eff - transition_soft_hi) / 0.08, 0.0, 1.0)

    # 3. Tassi pubblici e parametri economici per conversione competitiva e value_to_cost_ratio
    t_ref = tariffa if (isinstance(tariffa, (int, float)) and tariffa > 0.05) else stima_tariffa_reale(obs_d, update_state=False)
    lst_use = listino if isinstance(listino, dict) else (cer_d.get("listino") if isinstance(cer_d.get("listino"), dict) else {})
    perm_use = permanenza if isinstance(permanenza, dict) else (cer_d.get("permanenza") if isinstance(cer_d.get("permanenza"), dict) else {})
    if safe_float(perm_use.get("non_impresa_eur_mese"), 0.0) <= 0.0:
        perm_use = {"non_impresa_eur_mese": _param_trimestrale(ti, "perm_ni_target", 1.00), "impresa_eur_mese": _param_trimestrale(ti, "perm_imp_target", 0.58)}

    our_fid = clamp(safe_float(peers_d.get("our_fiducia"), 0.50), 0.0, 1.0)
    our_rsoc = clamp(safe_float(peers_d.get("our_rep_soc"), 0.0), 0.0, 1.0)
    our_tassi = precalcola_tassi_cer(lst_use, perm_use, our_fid, our_rsoc)
    u_nostra_arch = {a: utilita_archetipo(a, our_tassi) for a in ARCHETIPI_PROFILI}
    top_util = peers_d.get("top_util") if isinstance(peers_d.get("top_util"), dict) else {}
    tassi_by_cer = peers_d.get("tassi_by_cer") if isinstance(peers_d.get("tassi_by_cer"), dict) else {}
    cer_meta = peers_d.get("cer_meta") if isinstance(peers_d.get("cer_meta"), dict) else {}
    passive_cids = peers_d.get("passive_cids") if isinstance(peers_d.get("passive_cids"), set) else set()
    bonus_max = max(0.0, safe_float(lim_d.get("bonus_max_eur"), 300.0))
    bonus_free_cap = min(bonus_max, _param_trimestrale(ti, "bonus_free_cap", 22.0))
    rate_frac = clamp(turni_rimasti / 3.0, 1.0 / 3.0, 1.0)

    # Surplus/deficit per ciascuna delle 6 fasce orarie della CER attuale (per stima delta_shared!)
    slot_surp = [0.0] * 6
    for f in range(6):
        denom_f = proj_imm[f] + proj_pre[f]
        if denom_f > 10.0:
            slot_surp[f] = clamp((proj_imm[f] - proj_pre[f]) / denom_f, -1.0, 1.0)
        else:
            slot_surp[f] = (-0.85 if f in (0, 1, 5) else (0.25 if f in (2, 3) else -0.20))

    # 4. Valutazione O(N) di ogni candidato (ZERO lettura di nota/avvisi/motivo!)
    mkt = obs_d.get("market") if isinstance(obs_d.get("market"), dict) else {}
    candidati = mkt.get("candidates") if isinstance(mkt.get("candidates"), list) else []

    records: list[dict] = []
    candidate_map: dict[str, dict] = {}
    type_score_acc: dict[str, list[float]] = {a: [] for a in ARCHETIPI_PROFILI}
    n_free = 0
    n_poach = 0
    n_eligible = 0
    rej_counts = {k: 0 for k in _REJECT_CODES if k != "none"}

    sol_conserv = clamp(sol_season_mult, 0.70, 1.20)
    ni_pre_day_avg = 0.0
    ni_d = lst_use.get("non_impresa") if isinstance(lst_use.get("non_impresa"), dict) else {}
    ni_pre_arr = ni_d.get("prelievo") if isinstance(ni_d.get("prelievo"), list) and len(ni_d.get("prelievo")) == 6 else [0.0] * 6
    ni_pre_day_avg = (safe_float(ni_pre_arr[2], 0.0) + safe_float(ni_pre_arr[3], 0.0)) * 0.5

    for c in candidati:
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        if not isinstance(cid, str) or not cid or len(cid) > 64:
            continue

        # Parse strettamente strutturato + calcolo confidence (dati mancanti/corrotti -> penalizzati!)
        confidence = 1.0
        raw_tipo = str(c.get("type") or "").strip().lower()
        tipo = raw_tipo if raw_tipo in ARCHETIPI_PROFILI else (raw_tipo[:48] if raw_tipo else "sconosciuto")
        known_tipo = tipo in ARCHETIPI_PROFILI
        if not known_tipo:
            confidence -= 0.25

        arch_key = tipo if known_tipo else "famiglia_consumatrice"
        exp_cat, arch_i_m, arch_p_m, w_imm, w_pre = ARCHETIPI_PROFILI[arch_key]

        raw_cat = str(c.get("category") or "").strip().lower()
        if raw_cat in CATEGORIE:
            cat = raw_cat
            if known_tipo and cat != exp_cat:
                confidence -= 0.15
        else:
            cat = exp_cat if known_tipo else ("impresa" if any(k in tipo for k in ("pmi", "industr", "produttore", "impresa")) else "non_impresa")
            confidence -= 0.12

        is_impresa = (cat == "impresa") or any(k in tipo for k in ("pmi", "industr", "impresa", "produttore"))

        kwp_raw, kwp_bad = _parse_numeric_strict(c.get("kwp"))
        if kwp_bad:
            confidence -= 0.22
            kwp = 0.0
        elif kwp_raw is None:
            confidence -= 0.10
            # Fallback conservativo: mai gonfiare kwp mancante
            kwp = 0.0 if ("consumat" in tipo or not known_tipo) else (arch_i_m / 95.0) * 0.70
        elif kwp_raw < 0.0 or kwp_raw > 80.0:
            confidence -= 0.18
            kwp = clamp(kwp_raw, 0.0, 80.0)
        else:
            kwp = kwp_raw

        batt_raw, batt_bad = _parse_numeric_strict(c.get("battery_kwh"))
        if batt_bad:
            confidence -= 0.18
            batt = 0.0
        elif batt_raw is None:
            confidence -= 0.06
            batt = 0.0
        elif batt_raw < 0.0 or batt_raw > 50.0:
            confidence -= 0.15
            batt = clamp(batt_raw, 0.0, 50.0)
        else:
            batt = batt_raw

        cons_raw, cons_bad = _parse_numeric_strict(c.get("consumo_annuo_stimato_kwh"))
        fatt_emp = FATTORI_CONSUMO_EMPIRICI.get(tipo, 0.65)
        if cons_bad:
            confidence -= 0.25
            cons_eff = arch_p_m * 12.0 * 0.70 * fatt_emp
        elif cons_raw is None:
            confidence -= 0.18
            # Conservativo: 0.72x del consumo tipico d'archetipo (mai un vantaggio!)
            cons_eff = arch_p_m * 12.0 * 0.72 * fatt_emp
        elif cons_raw < 0.0 or cons_raw > 120000.0:
            confidence -= 0.18
            cons_eff = clamp(cons_raw, 0.0, 120000.0) * fatt_emp
        else:
            cons_eff = cons_raw * fatt_emp

        flex_raw, flex_bad = _parse_numeric_strict(c.get("quota_spostabile_stimata"))
        if flex_bad:
            confidence -= 0.15
            flex = 0.04
        elif flex_raw is None:
            confidence -= 0.08
            flex = 0.05
        elif flex_raw < 0.0 or flex_raw > 0.55:
            confidence -= 0.15
            flex = clamp(flex_raw, 0.0, 0.50)
        else:
            flex = clamp(flex_raw, 0.0, 0.50)

        # Controlli di coerenza fisica (incoerenza -> scende confidence)
        if "consumat" in tipo and kwp > 0.5:
            confidence -= 0.15
        if "produttore" in tipo and kwp < 0.5:
            confidence -= 0.18
        if batt > 0.5 and kwp < 0.5 and "consumat" in tipo:
            confidence -= 0.10
        confidence = clamp(confidence, 0.15, 1.0)

        is_prod_puro = ("produttore" in tipo) or (kwp > 10.0 and cons_eff < 1500.0)
        is_prosumer = ("prosumer" in tipo) or ((not is_prod_puro) and kwp >= 0.5)
        is_cons_puro = (not is_prod_puro) and (not is_prosumer) and (kwp < 0.5)
        has_batt = batt >= 3.0

        # Stato CER attuale (strutturato, mai testo libero)
        cer_cur_raw = c.get("cer_attuale")
        if cer_cur_raw is None:
            is_free = True
            cur_cer_id: str | None = None
            n_free += 1
        else:
            is_free = False
            cur_cer_id = str(cer_cur_raw).strip()[:48] if _is_clean_cer_id(cer_cur_raw) else "cer_other"
            n_poach += 1

        # --- Contributo marginale conservativo su 6 fasce [kWh/mese] ---
        # Immissione mensile stimata da kWp (conservativa: 88 kWh/kWp/mese * stagione)
        imm_m_tot = kwp * 88.0 * sol_conserv if kwp > 0.0 else (arch_i_m * 0.72 * sol_conserv if is_prod_puro else 0.0)
        pre_m_tot = cons_eff / 12.0

        d_imm = [imm_m_tot * w_imm[f] for f in range(6)]
        d_pre = [pre_m_tot * w_pre[f] for f in range(6)]

        # Contributo accumulo batteria: sposta energia diurna in scarica serale 16-24 (conservativo!)
        if batt > 0.0 and imm_m_tot > 10.0:
            day_imm_c = d_imm[2] + d_imm[3]
            shift_batt = min(batt * 14.0, day_imm_c * 0.35)
            if day_imm_c > 1.0 and shift_batt > 0.0:
                frac_s = shift_batt / day_imm_c
                d_imm[2] *= (1.0 - frac_s)
                d_imm[3] *= (1.0 - frac_s)
                d_imm[4] += shift_batt * 0.42
                d_imm[5] += shift_batt * 0.58

        # Contributo flessibilita' spostabile verso 8-16 quando c'e' segnale di listino diurno
        if flex > 0.0 and pre_m_tot > 10.0 and ni_pre_day_avg >= 0.015:
            off_peak_pre = d_pre[0] + d_pre[1] + d_pre[4] + d_pre[5]
            shift_flex = min(off_peak_pre * 0.40, pre_m_tot * flex * 0.35)
            if off_peak_pre > 1.0 and shift_flex > 0.0:
                frac_f = shift_flex / off_peak_pre
                for f_off in (0, 1, 4, 5):
                    d_pre[f_off] *= (1.0 - frac_f)
                d_pre[2] += shift_flex * 0.45
                d_pre[3] += shift_flex * 0.55

        est_delta_pre = sum(d_pre)
        est_delta_imm = sum(d_imm)
        est_delta_evening = d_imm[4] + d_imm[5]

        # Incremento marginale atteso di energia condivisa sulle 6 fasce [kWh/mese]
        delta_shared_m = 0.0
        for f in range(6):
            sf = slot_surp[f]  # +1 = CER in surplus imm, -1 = CER in deficit imm
            # Se sf > 0 (surplus): prelievo condiviso fino a ~0.82, immissione marginale ~0.08
            # Se sf < 0 (deficit): immissione condivisa fino a ~0.82, prelievo marginale ~0.08
            w_pre_sh = clamp(0.45 + 0.40 * sf, 0.06, 0.85)
            w_imm_sh = clamp(0.45 - 0.40 * sf, 0.06, 0.85)
            if f in (4, 5):
                # In fascia serale 16-24 il contributo dell'immissione/batteria dipende da need_evening_storage!
                w_imm_sh = clamp(0.06 + 0.78 * need_evening_storage, 0.06, 0.85)
            delta_shared_m += d_pre[f] * w_pre_sh + d_imm[f] * w_imm_sh

        # --- energy_fit_score [0.0, 1.0] ---
        tot_vol = max(est_delta_pre + est_delta_imm, 1.0)
        frac_pre_day = (d_pre[2] + d_pre[3]) / tot_vol
        frac_imm_day = (d_imm[2] + d_imm[3]) / tot_vol
        frac_imm_eve = est_delta_evening / tot_vol
        eff_sh_cand = clamp(delta_shared_m / tot_vol, 0.0, 1.0)
        # Contributo batteria valorizzato SOLO in presenza di need_evening_storage reale!
        batt_eve_bonus = clamp((batt / 12.0), 0.0, 1.0) * need_evening_storage * 0.30 if has_batt else 0.0
        fit_dir = (
            need_consumption * (0.65 * frac_pre_day + 0.35 * (est_delta_pre / tot_vol))
            + need_generation * (0.65 * frac_imm_day + 0.35 * (est_delta_imm / tot_vol))
            + need_evening_storage * frac_imm_eve * 0.85
        )
        energy_fit_score = clamp(0.48 * eff_sh_cand + 0.52 * clamp(fit_dir * 1.25, 0.0, 1.0) + batt_eve_bonus, 0.0, 1.0)

        # --- sharing_risk & enterprise_risk per candidato [0.0, 1.0] ---
        net_cons_share = clamp((est_delta_pre - est_delta_imm) / tot_vol, -1.0, 1.0)
        # Se il candidato aggiunge soprattutto prelievo e sh_eff si avvicina/supera la banda prudente
        # (con soft_hi in transizione valida, sempre < 0.55!), applica penalita' continua e limitata.
        soglia_warn_sh = transition_soft_hi - 0.04
        prox_55 = clamp((sh_eff - soglia_warn_sh) / max(SHARING_CEILING - soglia_warn_sh + 0.02, 0.04), 0.0, 1.0)
        if net_cons_share > 0.0:
            base_sh_risk = prox_55 * (0.35 + 0.65 * net_cons_share)
            cand_sharing_risk = clamp(base_sh_risk * (1.15 if is_impresa else 0.78), 0.0, 1.0)
        else:
            # Generatore/prosumer netto: diluisce shared/immessa -> rischio 55% quasi nullo!
            cand_sharing_risk = clamp(0.05 * prox_55, 0.0, 0.10)

        if is_impresa:
            cand_enterprise_risk = clamp(
                max(
                    0.75 if not imp_safe else 0.0,
                    0.60 * enterprise_risk + 0.40 * cand_sharing_risk,
                ),
                0.0,
                1.0,
            )
        else:
            cand_enterprise_risk = 0.0

        # --- seasonal_fit_score [0.0, 1.0] con interpolazione morbida Q -> Q_adj (w_blend) ---
        sf_q1 = _seasonal_fit_per_quarter(
            q, is_cons_puro, is_prosumer, is_prod_puro, is_impresa, is_free, has_batt,
            need_consumption, need_generation, need_evening_storage, sh_eff, imp_safe,
        )
        sf_q2 = _seasonal_fit_per_quarter(
            q_adj, is_cons_puro, is_prosumer, is_prod_puro, is_impresa, is_free, has_batt,
            need_consumption, need_generation, need_evening_storage, sh_eff, imp_safe,
        )
        if transition_tolerance_active and sf_q2 > sf_q1:
            # Transizione valida (tutte e 4 le condizioni): tollera un peggioramento locale temporaneo
            # sfumato da w_blend se allineato al profilo stagionale di q_adj!
            w_eff_trans = clamp(w_blend * 1.15, 0.0, 0.55)
            seasonal_fit_score = clamp(sf_q1 + (sf_q2 - sf_q1) * w_eff_trans, 0.0, 1.0)
            # Smorza anche leggermente il penalty energetico locale in modo proporzionale a w_blend
            energy_fit_score = clamp(energy_fit_score + (sf_q2 - energy_fit_score) * (w_blend * 0.45), 0.0, 1.0)
        else:
            seasonal_fit_score = clamp(sf_q1 + (sf_q2 - sf_q1) * w_blend, 0.0, 1.0)

        # --- Conversione competitiva (Libero > CER debole > CER forte) ---
        r_imm_o, r_pre_o, perm_o, mult_o = our_tassi[arch_key]
        v_nostro = est_delta_imm * r_imm_o + est_delta_pre * r_pre_o + perm_o
        u_nostro_c = v_nostro * mult_o

        gap_eur = 0.0
        if is_free:
            u_top_a = safe_float(top_util.get(arch_key), 0.0)
            u_our_a = safe_float(u_nostra_arch.get(arch_key), 0.0)
            rel_u = clamp(u_our_a / max(u_top_a, 1.0), 0.55, 1.25) if u_top_a > 0.5 else 1.0
            # Priorita' 1 — Candidato LIBERO: conversione piu' semplice [0.76, 0.96]
            conv_score = clamp(0.76 + 0.20 * clamp((rel_u - 0.55) / 0.65, 0.0, 1.0), 0.76, 0.96)
            bonus_est = clamp(15.0 + energy_fit_score * 7.0, 15.0, min(20.0, bonus_max) if q == 4 else bonus_free_cap)
        else:
            r_cur = tassi_by_cer.get(cur_cer_id or "")
            meta_cur = cer_meta.get(cur_cer_id or "") if isinstance(cer_meta, dict) else None
            if r_cur is not None:
                ri_a, rp_a, pm_a, mult_a = r_cur[arch_key]
                v_att = est_delta_imm * ri_a + est_delta_pre * rp_a + pm_a
                u_att_c = v_att * mult_a
            else:
                v_att = 0.0
                u_att_c = 0.0
            gap_eur = (v_att - v_nostro) * mesi_gap
            peer_fid = clamp(safe_float((meta_cur or {}).get("fiducia"), 0.55), 0.0, 1.0)
            peer_rsoc = clamp(safe_float((meta_cur or {}).get("rep_soc"), 0.30), 0.0, 1.0)
            is_passive_peer = (cur_cer_id in passive_cids) or (v_att <= 0.1)
            # Debolezza pubblica della CER attuale (bassa fiducia / bassa reputazione sociale)
            weakness = clamp((1.0 - peer_fid) * 0.65 + (1.0 - peer_rsoc) * 0.35, 0.0, 1.0)
            if is_passive_peer:
                weakness = max(weakness, 0.85)
            util_adv = clamp((u_nostro_c - u_att_c) / max(u_att_c, u_nostro_c, 5.0), -1.0, 1.0)
            # Priorita' 2 (CER debole) > Priorita' 3 (CER forte), sempre <= 0.72 < libero [0.76, 0.96]!
            conv_score = clamp(0.24 + 0.26 * weakness + 0.22 * util_adv, 0.06, 0.72)
            if gap_eur <= 0.0:
                bonus_est = clamp(18.0 + energy_fit_score * 8.0, 18.0, min(30.0, bonus_max))
            else:
                bonus_est = clamp(gap_eur + 15.0, 22.0, min(62.0, bonus_max))

        # --- Rapporto prudenziale valore/costo (value_to_cost_ratio) ---
        # Numeratore: solo incremento atteso di energia condivisa + valore residuo prudente + qualita' mix
        inc_marginale_eur = delta_shared_m * mesi_orizz * t_ref * 0.85
        vr_weight = (0.65 + 0.35 * energy_fit_score) if q == 4 else (0.45 + 0.55 * energy_fit_score)
        vr_prudente = (kwp * 18.0 + batt * 25.0 + cons_eff * 0.012) * 0.75 * (0.55 + 0.45 * prog) * vr_weight
        mix_qual_eur = (0.60 * energy_fit_score + 0.40 * seasonal_fit_score) * 14.0
        valore_marg_raw = (inc_marginale_eur + vr_prudente + mix_qual_eur) * (0.55 + 0.45 * confidence)
        valore_marg_prudente = max(
            0.0,
            valore_marg_raw * (1.0 - 0.28 * cand_sharing_risk - 0.28 * cand_enterprise_risk),
        )

        # Denominatore: quota_ingresso + bonus_rateizzato + premi_attesi + gestione/rischio
        bonus_rateizzato = bonus_est * rate_frac
        premi_attesi = (est_delta_imm * r_imm_o + est_delta_pre * r_pre_o + perm_o) * mesi_orizz
        gestione_rischio = (
            1.0 * mesi_orizz
            + cand_enterprise_risk * 16.0
            + cand_sharing_risk * 10.0
            + liquidity_risk * 20.0
            + (0.0 if is_free else 10.0 * (1.15 - conv_score))
        )
        costo_totale = QUOTA_INGRESSO_PRUDENTE_EUR + bonus_rateizzato + premi_attesi + gestione_rischio
        vcr = (valore_marg_prudente / costo_totale) if costo_totale > 1e-6 else 0.0
        if not math.isfinite(vcr):
            vcr = 0.0

        # Soglia VCR strettamente piu' alta per poaching (0.90..1.32) rispetto ai liberi (0.45)!
        vcr_min = 0.45 if is_free else (0.90 + 0.45 * (1.0 - conv_score))

        # --- mix_score sintetico (privilegia valore marginale orario e VCR, non solo kWp/membri!) ---
        vcr_term = clamp(vcr / 2.2, 0.0, 1.25)
        raw_mix = (
            0.34 * energy_fit_score
            + 0.22 * seasonal_fit_score
            + 0.22 * conv_score
            + 0.22 * vcr_term
        ) * (0.55 + 0.45 * confidence)
        risk_damp = (1.0 - 0.34 * cand_sharing_risk) * (1.0 - 0.42 * cand_enterprise_risk)
        if q == 4 and not is_free:
            mix_score = 0.0
        elif liquidity_risk >= 0.90 or vcr <= 0.0:
            mix_score = 0.0
        else:
            mix_score = clamp(raw_mix * risk_damp, 0.0, 1.50)

        # Tracciamento motivi numerici di scarto
        if liquidity_risk >= 0.90:
            rej_counts["liquidity"] += 1
        elif q == 4 and not is_free:
            rej_counts["q4_poach"] += 1
        elif is_impresa and (not imp_safe) and cand_enterprise_risk >= 0.75:
            rej_counts["enterprise_guard"] += 1
        elif (not is_free) and (cur_cer_id not in passive_cids) and gap_eur > 45.0:
            rej_counts["gap_too_high"] += 1
        elif vcr < vcr_min:
            rej_counts["vcr_low"] += 1
        else:
            n_eligible += 1

        rec = {
            "id": cid,
            "type": tipo,
            "category": cat,
            "is_free": is_free,
            "current_cer": cur_cer_id,
            "mix_score": round(mix_score, 4),
            "energy_fit_score": round(energy_fit_score, 4),
            "seasonal_fit_score": round(seasonal_fit_score, 4),
            "competitive_conversion_score": round(conv_score, 4),
            "value_to_cost_ratio": round(vcr, 4),
            "estimated_delta_pre": round(est_delta_pre, 2),
            "estimated_delta_imm": round(est_delta_imm, 2),
            "estimated_delta_evening": round(est_delta_evening, 2),
            "sharing_risk": round(cand_sharing_risk, 4),
            "enterprise_risk": round(cand_enterprise_risk, 4),
            "confidence": round(confidence, 4),
        }
        records.append(rec)
        candidate_map[cid] = rec
        if tipo in type_score_acc:
            type_score_acc[tipo].append(mix_score)

    # 5. Pesi spiegabili per tipo (per campagne e modulazione ranking), clamped in [0.25, 1.50]
    type_weights: dict[str, float] = {}
    for arch, (cat_a, im_a, pm_a, _, _) in ARCHETIPI_PROFILI.items():
        is_imp_a = (cat_a == "impresa")
        is_prod_a = ("produttore" in arch)
        is_pros_a = ("prosumer" in arch)
        is_cons_a = (not is_prod_a) and (not is_pros_a)
        sf_a = _seasonal_fit_per_quarter(
            q, is_cons_a, is_pros_a, is_prod_a, is_imp_a, True, is_pros_a,
            need_consumption, need_generation, need_evening_storage, sh_eff, imp_safe,
        )
        sf_b = _seasonal_fit_per_quarter(
            q_adj, is_cons_a, is_pros_a, is_prod_a, is_imp_a, True, is_pros_a,
            need_consumption, need_generation, need_evening_storage, sh_eff, imp_safe,
        )
        sf_blend = sf_a + (sf_b - sf_a) * w_blend
        w_base = 0.50 + 0.90 * sf_blend
        if is_imp_a:
            w_base *= (0.45 + 0.55 * imp_brake)
            if sh_eff >= transition_soft_hi:
                w_base *= 0.72
        elif is_cons_a and sh_eff >= SHARING_CEILING:
            w_base *= 0.82
        elif (is_pros_a or is_prod_a) and need_generation >= 0.55:
            w_base *= 1.15
        if type_score_acc[arch]:
            pool_avg = sum(type_score_acc[arch]) / len(type_score_acc[arch])
            w_base = 0.70 * w_base + 0.30 * clamp(0.55 + pool_avg, 0.35, 1.45)
        type_weights[arch] = round(clamp(w_base, 0.25, 1.50), 3)

    # Top-K ranking in O(N log K) tramite heapq.nlargest (mai sorted completo!)
    k_top = max(1, min(len(records), max(10, safe_int(lim_d.get("max_offerte"), 30) * 2)))
    ranking = heapq.nlargest(k_top, records, key=lambda r: r["mix_score"]) if records else []
    top_score = ranking[0]["mix_score"] if ranking else 0.0

    # Codice deficit dominante e codice scarto dominante (100% numerico/enum interno)
    if sh_eff >= SHARING_TARGET_HI and enterprise_risk >= 0.45:
        dom_def = "sharing_guard"
    elif need_evening_storage >= max(need_consumption, need_generation, 0.55):
        dom_def = "evening_storage"
    elif need_consumption - need_generation >= 0.12:
        dom_def = "consumption"
    elif need_generation - need_consumption >= 0.12:
        dom_def = "generation"
    else:
        dom_def = "balanced"

    top_rej = "none"
    top_rej_n = 0
    for rk, rv in rej_counts.items():
        if rv > top_rej_n:
            top_rej_n = rv
            top_rej = rk

    return {
        "signals": {
            "need_consumption": round(need_consumption, 4),
            "need_generation": round(need_generation, 4),
            "need_evening_storage": round(need_evening_storage, 4),
            "sharing_headroom": round(sharing_headroom, 4),
            "enterprise_risk": round(enterprise_risk, 4),
            "liquidity_risk": round(liquidity_risk, 4),
            "seasonal_fit": round(seasonal_fit, 4),
            "sharing_ytd": round(sharing_ytd, 4),
            "sharing_annual_proj": round(sharing_annual_proj, 4),
            "imp_safe": bool(imp_safe),
            "imp_brake": round(imp_brake, 3),
            "transition_tolerance_active": transition_tolerance_active,
            "transition_soft_hi": round(transition_soft_hi, 4),
        },
        "quarter": {
            "q": q,
            "q_adj": q_adj,
            "w_blend": round(w_blend, 3),
            "frac_in_q": round(frac_in_q, 3),
            "in_transizione": in_transizione,
        },
        "type_weights": type_weights,
        "candidate_map": candidate_map,
        "ranking": ranking,
        "metrics": {
            "n_total": len(records),
            "n_free": n_free,
            "n_poach": n_poach,
            "n_eligible": n_eligible,
            "n_rejected_vcr": rej_counts["vcr_low"],
            "n_rejected_liquidity": rej_counts["liquidity"],
            "n_rejected_q4_poach": rej_counts["q4_poach"],
            "n_rejected_enterprise": rej_counts["enterprise_guard"],
            "n_rejected_gap": rej_counts["gap_too_high"],
            "top_score": round(top_score, 4),
            "dominant_deficit_code": _DEFICIT_CODES[dom_def],
            "dominant_deficit": dom_def,
            "top_reject_reason_code": _REJECT_CODES[top_rej],
            "top_reject_reason": top_rej,
        },
    }


def _punteggio_candidato(
    c: dict,
    profilo: dict,
    imp_safe: bool,
    imp_competitivo: bool,
    imp_brake: float = 1.0,
    t_info: dict | None = None,
    offer_weights: dict[str, float] | None = None,
    sh_annuo_proj: float = 0.38,
    mix_record: dict | None = None,
    mix_signals: dict | None = None,
) -> float:
    """Valuta i candidati sul PROFILO ENERGETICO + segnali del selettore mix (analizza_mix_candidati)
    + priorita' trimestrale + pesi LLM secondari clampati dopo i guardrail deterministici (ZERO 'nota'!)."""
    kwp = clamp(safe_float(c.get("kwp"), 0.0), 0.0, 80.0)
    batt = clamp(safe_float(c.get("battery_kwh"), 0.0), 0.0, 50.0)
    cons_eff = _stima_consumo_candidato(c)
    flex = clamp(safe_float(c.get("quota_spostabile_stimata"), 0.08), 0.0, 0.50)
    tipo = str(c.get("type") or "").strip().lower()
    cat = str(c.get("category") or "").strip().lower()
    is_impresa = (cat == "impresa") or any(k in tipo for k in ("pmi", "industr", "impresa", "produttore"))
    is_prod_puro = "produttore" in tipo or (kwp > 10.0 and cons_eff < 1500.0)
    is_prosumer = "prosumer" in tipo
    # Filtra sempre su kwp numerico (il 3-5% delle "consumatrici" ha FV nascosto!)
    is_consumatore_puro = (not is_prod_puro) and (not is_prosumer) and (kwp < 0.5)
    has_big_batt = (batt >= 5.0) and (batt / max(kwp, 1.0) >= 1.5)

    ti = t_info if isinstance(t_info, dict) else {"q": 2, "q_adj": 2, "w_blend": 0.0}
    ow = offer_weights if isinstance(offer_weights, dict) else {}
    ms = mix_signals if isinstance(mix_signals, dict) else {}
    mr = mix_record if isinstance(mix_record, dict) else None
    w_batt_q = _param_trimestrale(ti, "battery_weight", 2.0)

    # Equilibrio guidato dal profilo energetico + segnali mix (consumo vs generazione vs accumulo serale)
    bisogno_cons = clamp(
        safe_float(ms.get("need_consumption"), safe_float(profilo.get("bisogno_consumo"), 0.55)),
        0.0,
        1.0,
    )
    bisogno_gen = clamp(
        safe_float(ms.get("need_generation"), 1.0 - bisogno_cons),
        0.0,
        1.0,
    )
    need_eve = clamp(safe_float(ms.get("need_evening_storage"), 0.65), 0.0, 1.0)
    bilancio_strutt = safe_float(profilo.get("bilancio_strutturale"), 1.15)
    eff_dr = safe_float(profilo.get("eff_day_ratio"), safe_float(profilo.get("day_ratio"), 1.1))
    sh_r = safe_float(profilo.get("sharing_ratio"), 0.55)
    n_memb_p = max(1, safe_int(profilo.get("n_members"), 60))
    quota_gen_p = (safe_int(profilo.get("n_prosumer"), 0) + safe_int(profilo.get("n_produttori"), 0)) / float(n_memb_p)

    # Q2 surplus stretto SOLO se c'e' davvero eccesso solare (non se mancano generatori!)
    q2_surplus_mode = (
        ti.get("q") == 2
        and bilancio_strutt > 1.15
        and eff_dr > 1.30
        and sh_r < 0.74
        and quota_gen_p >= 0.22
        and bisogno_gen < 0.50
    )
    q2_deficit_gen = (
        ti.get("q") == 2
        and (bisogno_gen >= 0.55 or sh_r >= 0.76 or quota_gen_p < 0.22)
    )
    q3_mode = (ti.get("q") == 3)
    q3_late = q3_mode and (safe_float(ti.get("frac_in_q"), 0.0) >= 0.65)
    q3_pre_55 = q3_mode and (sh_annuo_proj >= 0.48 or not imp_safe)

    # STOP assoluto a produttori puri in eccesso di generazione / Q2 surplus vero / Q3 surplus,
    # e a pmi_prosumer senza batteria in Q2-Q3 surplus!
    if is_prod_puro and (bisogno_cons >= 0.72 or q2_surplus_mode or (q3_mode and bisogno_gen < 0.55)):
        return 0.0
    if (q2_surplus_mode or (q3_mode and bisogno_gen < 0.55)) and tipo == "pmi_prosumer" and batt < 5.0:
        return 0.0

    # Q4 — Difesa e Valore Residuo SOLO sui LIBERI (cer_attuale is None, zero poaching!)
    if ti.get("q") == 4:
        if c.get("cer_attuale") is not None:
            return 0.0
        vr_est = kwp * 18.0 + batt * (25.0 * (0.35 + 0.90 * need_eve)) + cons_eff * 0.012
        score = max(2.5, math.sqrt(max(1.0, vr_est)) * 1.45)
        if batt >= 5.0 and need_eve >= 0.35:
            score *= (1.0 + 0.22 * need_eve)
        if is_impresa and (not imp_safe or imp_brake < 0.99 or sh_annuo_proj >= 0.50):
            score *= clamp(imp_brake * 0.65, 0.25, 0.75)
        if mr is not None:
            ef = clamp(safe_float(mr.get("energy_fit_score"), 0.5), 0.0, 1.0)
            sf = clamp(safe_float(mr.get("seasonal_fit_score"), 0.5), 0.0, 1.0)
            cf = clamp(safe_float(mr.get("confidence"), 1.0), 0.15, 1.0)
            sr = clamp(safe_float(mr.get("sharing_risk"), 0.0), 0.0, 1.0)
            er = clamp(safe_float(mr.get("enterprise_risk"), 0.0), 0.0, 1.0)
            mix_mult = clamp(
                (0.72 + 0.56 * ef) * (0.82 + 0.36 * sf) * (0.65 + 0.35 * cf) * (1.0 - 0.35 * sr) * (1.0 - 0.40 * er),
                0.35,
                1.45,
            )
            score *= mix_mult
        return score

    # Valutazione quantitativa pura delle 3 componenti energetiche (batterie guidate da need_evening_storage!)
    val_prod = math.sqrt(kwp) * 3.0 if kwp > 0 else 0.0
    val_cons = math.sqrt(cons_eff / 1000.0) * (3.2 + flex * 6.0) if cons_eff > 0 else 0.0
    batt_eve_mult = 0.25 + 1.05 * need_eve if ms else 1.0
    val_batt = math.sqrt(batt) * 5.6 * batt_eve_mult if batt > 0 else 0.0

    w_cons = 0.35 + 2.35 * bisogno_cons
    w_prod = 0.10 + 2.15 * bisogno_gen
    score = w_cons * val_cons + w_prod * val_prod + w_batt_q * val_batt

    if is_consumatore_puro:
        score *= _lerp(0.55, 1.55, bisogno_cons)
    elif is_prosumer:
        mult_pros = _lerp(1.45, 0.55, bisogno_cons)
        if batt >= 5.0 and need_eve >= 0.30:
            mult_pros = max(mult_pros, (1.28 if ti.get("q") == 1 else 1.12) * (0.75 + 0.30 * need_eve))
        score *= mult_pros
    elif is_prod_puro:
        score *= _lerp(1.30, 0.15, bisogno_cons)

    # Modulazione trimestrale morbida (blending su q -> q_adj tramite w_blend)
    def _q_mult(q_num: int) -> float:
        if q_num == 1:
            if batt >= 5.0 and need_eve >= 0.30:
                return 1.05 + 0.22 * need_eve
            if tipo in ("pmi_consumatrice", "pmi_prosumer"):
                return 1.16
            if tipo == "famiglia_prosumer":
                return 1.10
            return 1.0
        if q_num == 2:
            if is_consumatore_puro:
                if tipo == "pmi_consumatrice":
                    return 1.32
                if tipo == "famiglia_consumatrice":
                    return 1.25
                if tipo == "piccola_industria":
                    return 1.15 if imp_competitivo else 0.35
            if q2_deficit_gen and (is_prosumer or (is_prod_puro and sh_r >= 0.78)):
                return 1.24 if (has_big_batt and need_eve >= 0.30) else 1.12
            if tipo == "famiglia_prosumer" and has_big_batt and need_eve >= 0.30:
                return 1.10
            if q2_surplus_mode:
                return 0.28
            return 1.0
        if q_num == 3:
            if is_consumatore_puro:
                if tipo == "famiglia_consumatrice":
                    return 1.38 if q3_pre_55 else 1.30
                if tipo == "pmi_consumatrice":
                    return 0.42 if q3_pre_55 else 1.22
                if tipo == "piccola_industria":
                    return 0.32 if (q3_pre_55 or not imp_competitivo) else 1.05
            if batt >= 5.0 and need_eve >= 0.30:
                if is_impresa and q3_pre_55:
                    return 0.45
                return (1.28 if q3_late else 1.12) * (0.78 + 0.28 * need_eve)
            if bisogno_gen >= 0.55 and is_prosumer:
                return 1.05
            return 0.26
        # q_num == 4 (solo quando q_adj == 4 durante transizione Q3->Q4!)
        if c.get("cer_attuale") is not None:
            return 0.55
        return 1.18 if (batt >= 5.0 and need_eve >= 0.30) else 1.0

    q_cur_i = int(clamp(safe_int(ti.get("q"), 2), 1, 4))
    q_adj_i = int(clamp(safe_int(ti.get("q_adj"), q_cur_i), 1, 4))
    wb_i = clamp(safe_float(ti.get("w_blend"), 0.0), 0.0, 0.50)
    score *= (_q_mult(q_cur_i) * (1.0 - wb_i) + _q_mult(q_adj_i) * wb_i)

    # Freno legale imprese (calcola_freno_imprese resta il guardrail autorevole!)
    if is_impresa and (not imp_safe or imp_brake < 0.99):
        score *= clamp(imp_brake, 0.25, 0.95)
    elif tipo == "piccola_industria" and not imp_competitivo:
        score *= 0.70

    # Modulazione deterministica e limitata dal selettore mix candidati (prima di eventuali pesi LLM!)
    if mr is not None:
        ef = clamp(safe_float(mr.get("energy_fit_score"), 0.5), 0.0, 1.0)
        sf = clamp(safe_float(mr.get("seasonal_fit_score"), 0.5), 0.0, 1.0)
        cf = clamp(safe_float(mr.get("confidence"), 1.0), 0.15, 1.0)
        sr = clamp(safe_float(mr.get("sharing_risk"), 0.0), 0.0, 1.0)
        er = clamp(safe_float(mr.get("enterprise_risk"), 0.0), 0.0, 1.0)
        mix_mult = clamp(
            (0.72 + 0.56 * ef) * (0.80 + 0.40 * sf) * (0.65 + 0.35 * cf) * (1.0 - 0.38 * sr) * (1.0 - 0.42 * er),
            0.35,
            1.45,
        )
        score *= mix_mult

    # Pesi LLM opzionali: fattore secondario strettamente clampato DOPO i guardrail deterministici!
    if ow:
        tipo_w_key = {
            "pmi_consumatrice": "peso_pmi_cons",
            "pmi_prosumer": "peso_pmi_pros",
            "famiglia_prosumer": "peso_fam_pros",
            "famiglia_consumatrice": "peso_fam_cons",
        }.get(tipo)
        if tipo_w_key and tipo_w_key in ow:
            score *= clamp(safe_float(ow[tipo_w_key], 1.0), 0.85, 1.20)
        if batt >= 5.0 and "peso_batteria" in ow and need_eve >= 0.30:
            score *= clamp(safe_float(ow["peso_batteria"], 1.0), 0.85, 1.20)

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


def _aggiorna_bid_shading_campagne(obs: dict, lim: dict) -> None:
    """Aggiorna online _CAMP_BID_STATE[tipo] dai risultati di last_tick.campagne (bid shading adattivo):
      - ridotta == False e contatti_effettivi >= 0.85 * chiesti -> puntata *= 0.85 (fino a puntata_min)
      - ridotta == True o contatti_effettivi < 0.65 * chiesti   -> puntata *= 1.20 (fino a min(puntata_max, 3.20))
    """
    global _CAMP_BID_LAST_TICK
    _verifica_reset_manche(obs)
    tick = max(0, safe_int(obs.get("tick"), 0))
    if tick == 0 or tick == _CAMP_BID_LAST_TICK:
        return
    p_min = lim["puntata_min_eur"]
    p_max = lim["puntata_max_eur"]
    p_hi = min(p_max, 3.20)
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    last_t = cer.get("last_tick") if isinstance(cer.get("last_tick"), dict) else {}
    cmps = last_t.get("campagne") if isinstance(last_t.get("campagne"), list) else []
    for item in cmps:
        if not isinstance(item, dict):
            continue
        tipo = str(item.get("tipo") or "").strip().lower()
        if not tipo:
            continue
        chiesti = max(0, safe_int(item.get("chiesti", item.get("contatti")), 0))
        eff = max(0, safe_int(item.get("contatti_effettivi", chiesti), 0))
        ridotta = bool(item.get("ridotta", False))
        cur = _CAMP_BID_STATE.get(tipo, clamp(1.60, p_min, p_max))
        if chiesti > 0:
            if (not ridotta) and eff >= 0.85 * chiesti:
                cur = max(p_min, cur * 0.85)
            elif ridotta or eff < 0.65 * chiesti:
                cur = min(p_hi, cur * 1.20)
        _CAMP_BID_STATE[tipo] = round(clamp(cur, p_min, p_max), 2)
    _CAMP_BID_LAST_TICK = tick


def calcola_offerte_e_campagne(
    obs: dict,
    profilo: dict,
    peers: dict,
    listino: dict,
    lim: dict,
    cassa_netta: float,
    margine_fido: float,
    t_info: dict | None = None,
    gate: dict | None = None,
    offer_weights: dict[str, float] | None = None,
    tariffa: float | None = None,
) -> tuple[list[dict], list[dict]]:
    """Acquisizione O(N_cand log K) scalabile per 2.500+ candidati con:
      - Unica invocazione di analizza_mix_candidati(...) prima del ranking (segnali mix orario,
        proiezione annuale 55%, conversione competitiva e rapporto prudenziale valore/costo);
      - Priorita' garantita (>= 60%) ai candidati liberi autofinanziati senza blocco rigido < 0.99*top_util;
      - Filtro anti-spreco su CER attive con gap > 45 EUR e soglia VCR piu' alta per il poaching;
      - Bid shading adattivo sulle campagne + gate competitivita' rilassato (0.84*top_util) modulato dal mix."""
    tick = max(0, safe_int(obs.get("tick"), 0))
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 25))
    turni_rimasti = max(1, n_ticks - tick)
    fase, prog = fase_manche(obs)
    ti = t_info if isinstance(t_info, dict) else trimestre_e_transizione(obs)
    gt = gate if isinstance(gate, dict) else {}
    mod_off_gate = clamp(safe_float(gt.get("mod_offerte"), 1.0), 0.60, 1.40)
    mod_cmp_gate = clamp(safe_float(gt.get("mod_campagne"), 1.0), 0.35, 1.45)
    t_ref = tariffa if (isinstance(tariffa, (int, float)) and tariffa > 0.05) else stima_tariffa_reale(obs, update_state=False)

    _aggiorna_bid_shading_campagne(obs, lim)

    giorni_turno = max(5, safe_int(profilo.get("giorni_turno"), 15))
    turn_len_scale = clamp(giorni_turno / 15.0, 0.60, 1.85)
    fido = lim["fido_eur"]

    cer_d = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    cur_perm = cer_d.get("permanenza") if isinstance(cer_d.get("permanenza"), dict) else {"non_impresa_eur_mese": 1.0, "impresa_eur_mese": 0.6}
    cur_perm_eff = (
        cur_perm
        if safe_float(cur_perm.get("non_impresa_eur_mese"), 0.0) > 0.0
        else {"non_impresa_eur_mese": 1.0, "impresa_eur_mese": 0.6}
    )

    # Unica invocazione del selettore analitico mix candidati (fonte di segnali O(N log K), ZERO testo libero!)
    mix_analysis = analizza_mix_candidati(
        obs,
        profilo,
        peers,
        lim,
        cassa_netta,
        t_info=ti,
        listino=listino,
        permanenza=cur_perm_eff,
        tariffa=t_ref,
    )
    mix_signals = mix_analysis["signals"]
    mix_cand_map = mix_analysis["candidate_map"]
    mix_type_weights = mix_analysis["type_weights"]
    mix_metrics = mix_analysis["metrics"]
    mix_q = mix_analysis["quarter"]

    log.info(
        "MIX Q%d->Q%d(w=%.2f) | sh_ytd=%.1f%% sh_ann=%.1f%% def=%s(%d) | lib=%d poach=%d elig=%d | top=%.2f rej=%s(%d)",
        mix_q["q"],
        mix_q["q_adj"],
        mix_q["w_blend"],
        mix_signals["sharing_ytd"] * 100.0,
        mix_signals["sharing_annual_proj"] * 100.0,
        mix_metrics["dominant_deficit"],
        mix_metrics["dominant_deficit_code"],
        mix_metrics["n_free"],
        mix_metrics["n_poach"],
        mix_metrics["n_eligible"],
        mix_metrics["top_score"],
        mix_metrics["top_reject_reason"],
        mix_metrics["top_reject_reason_code"],
    )

    # Guardrail assoluto liquidita' / fido (riscalato su turn_len_scale per manche da 15 vs 25 turni!)
    if margine_fido < max(1500.0 * min(1.5, turn_len_scale), fido * 0.20) or mix_signals["liquidity_risk"] >= 0.90:
        return [], []

    imp_safe = bool(mix_signals["imp_safe"])
    imp_brake = safe_float(mix_signals["imp_brake"], 1.0)
    sh_annuo_proj = safe_float(mix_signals["sharing_annual_proj"], 0.38)

    our_imp_pre_avg = sum(listino["impresa"]["prelievo"][2:5]) / 3.0
    p75_imp_pre_vals = [x for x in peers["pre_p75"]["impresa"][2:5] if x is not None and x > 0]
    p75_imp_pre_avg = (sum(p75_imp_pre_vals) / len(p75_imp_pre_vals)) if p75_imp_pre_vals else 0.0
    lead_imp_pre3 = safe_float(((peers.get("leader_pre") or {}).get("impresa") or [0.0] * 6)[3], 0.0)
    imp_competitivo = (
        (p75_imp_pre_avg <= 0.005 or our_imp_pre_avg >= p75_imp_pre_avg * 0.90)
        and (lead_imp_pre3 <= 0.008 or listino["impresa"]["prelievo"][3] >= lead_imp_pre3 * 0.80)
    )

    # Pre-calcolo UNA VOLTA dei tassi del nostro listino O(6*6) per valutazioni O(1) su 2.500+ candidati!
    our_tassi = precalcola_tassi_cer(
        listino,
        cur_perm_eff,
        safe_float(peers.get("our_fiducia"), 0.50),
        safe_float(peers.get("our_rep_soc"), 0.0),
    )
    u_nostra_arch = {a: utilita_archetipo(a, our_tassi) for a in ARCHETIPI_PROFILI}
    u_nostra_raw_arch = {
        a: ARCHETIPI_PROFILI[a][1] * our_tassi[a][0] + ARCHETIPI_PROFILI[a][2] * our_tassi[a][1] + our_tassi[a][2]
        for a in ARCHETIPI_PROFILI
    }
    top_util = peers.get("top_util") if isinstance(peers.get("top_util"), dict) else {}
    top_raw_util = peers.get("top_raw_util") if isinstance(peers.get("top_raw_util"), dict) else {}
    tassi_by_cer = peers.get("tassi_by_cer") if isinstance(peers.get("tassi_by_cer"), dict) else {}
    passive_cids = peers.get("passive_cids") if isinstance(peers.get("passive_cids"), set) else set()

    max_offerte = lim["max_offerte"]
    bonus_max = lim["bonus_max_eur"]
    max_contatti = lim["max_contatti"]
    puntata_min = lim["puntata_min_eur"]
    puntata_max = lim["puntata_max_eur"]
    tipi_ammessi = lim["tipi_candidato"]

    bonus_free_q = min(bonus_max, _param_trimestrale(ti, "bonus_free_cap", 22.0))
    solo_liberi_autofin = (ti["q"] == 4) or (fase == "fase3_raccolta") or (cassa_netta < 250.0)

    if solo_liberi_autofin:
        n_target_off = min(max_offerte, 18 if (ti["q"] == 4 and cassa_netta >= 250.0) else 10)
        budget_off = min(n_target_off * 20.0, 360.0 if (ti["q"] == 4 and cassa_netta >= 250.0) else 200.0)
        bonus_cap_free = min(bonus_max, 20.0)
    elif ti["q"] == 1:
        n_target_off = min(max_offerte, int(round(16 * mod_off_gate)))
        budget_off = clamp(max(280.0, cassa_netta * 0.22) * mod_off_gate, 260.0, 620.0)
        bonus_cap_free = bonus_free_q
    elif ti["q"] == 2:
        base_off_q2 = 17 if cassa_netta > 1800.0 else 16
        n_target_off = min(max_offerte, int(round(base_off_q2 * mod_off_gate)))
        budget_off = clamp(max(240.0, cassa_netta * 0.16) * mod_off_gate, 220.0, 560.0)
        bonus_cap_free = bonus_free_q
    elif ti["q"] == 3:
        n_target_off = min(max_offerte, int(round(12 * mod_off_gate)))
        budget_off = clamp(max(180.0, cassa_netta * 0.12) * mod_off_gate, 170.0, 360.0)
        bonus_cap_free = min(bonus_free_q, 22.0)
    else:
        n_target_off = min(max_offerte, int(round(12 * mod_off_gate)))
        budget_off = clamp(max(180.0, cassa_netta * 0.12) * mod_off_gate, 160.0, 360.0)
        bonus_cap_free = bonus_free_q

    # Apertura: cambia realmente comportamento nelle prime due osservazioni del
    # trimestre. In Q1 la spinta è su poche offerte di alta qualità, non su massa
    # o campagne: conserva liquidità per l'acquisizione consumatori in Q2.
    opening_quarter = bool(gt.get("opening_quarter"))
    if opening_quarter and not solo_liberi_autofin:
        if ti["q"] == 1:
            n_target_off = min(max_offerte, 14)
            budget_off = clamp(max(240.0, cassa_netta * 0.16), 220.0, 500.0)
            bonus_cap_free = min(bonus_max, max(bonus_cap_free, 30.0))
        else:
            n_target_off = min(max_offerte, int(round(n_target_off * 1.15)))
            budget_off = clamp(budget_off * 1.18, 180.0, 680.0)

    # Auto-rescaling budget offerte su manche corte (turni lunghi -> riserva liquidita' piu' ampia)
    if turn_len_scale > 1.10 and cassa_netta < 1400.0 * turn_len_scale:
        budget_off = min(budget_off, max(160.0, max(0.0, cassa_netta) * (0.18 / turn_len_scale)))
    if mix_signals["liquidity_risk"] >= 0.65:
        # Con liquidita' tesa riduci budget offerte e limita bonus ai soli liberi a basso costo
        budget_off *= clamp(1.0 - (mix_signals["liquidity_risk"] - 0.55) * 1.4, 0.25, 0.85)
        bonus_cap_free = min(bonus_cap_free, 18.0)

    mesi_orizzonte = min(4.5, max(1.0, turni_rimasti * giorni_turno / 30.0))
    bisogno_cons = clamp(safe_float(mix_signals.get("need_consumption"), safe_float(profilo.get("bisogno_consumo"), 0.55)), 0.0, 1.0)
    bisogno_gen = clamp(safe_float(mix_signals.get("need_generation"), 1.0 - bisogno_cons), 0.0, 1.0)
    sh_r_off = safe_float(profilo.get("sharing_ratio"), 0.55)
    n_memb_off = max(1, safe_int(profilo.get("n_members"), 60))
    quota_gen_off = (safe_int(profilo.get("n_prosumer"), 0) + safe_int(profilo.get("n_produttori"), 0)) / float(n_memb_off)
    q2_deficit_gen = (
        ti["q"] == 2
        and (
            bisogno_gen >= 0.55
            or sh_r_off >= 0.76
            or quota_gen_off < 0.22
        )
    )
    q2_surplus_slots = (
        ti["q"] == 2
        and not q2_deficit_gen
        and safe_float(profilo.get("bilancio_strutturale"), 1.0) > 1.15
        and safe_float(profilo.get("eff_day_ratio"), 1.0) > 1.30
        and sh_r_off < 0.74
    )
    q1_top_hunt = ti["q"] == 1 and ti["frac_in_q"] <= 0.35 and cassa_netta >= 1100.0 and mix_signals["liquidity_risk"] < 0.55
    q2_consumer_harvest = ti["q"] == 2 and ti["frac_in_q"] >= 0.45 and mix_signals["liquidity_risk"] < 0.60
    # All'avvio Q1 non escludere a priori un top player produttivo solo perché
    # il mix istantaneo non è perfetto: VCR e rischio impresa restano hard gate.
    escludi_prod_puro = ((bisogno_cons >= 0.72) or q2_surplus_slots or (ti["q"] == 3 and bisogno_gen < 0.55)) and not q1_top_hunt
    min_score_soglia = 1.8 if solo_liberi_autofin else (1.55 if q1_top_hunt else 2.2)

    # --- 1. SELEZIONE CANDIDATI O(N_cand log K) con segnali analizza_mix_candidati + priorita' LIBERI >= 60% ---
    candidati = ((obs.get("market") or {}).get("candidates") or []) if isinstance(obs.get("market"), dict) else []
    free_entries: list[tuple[float, float, str, bool, bool]] = []   # (score_eff, bonus_eur, cid, is_pure_cons, True)
    poach_entries: list[tuple[float, float, str, bool, bool]] = []  # (score_eff, bonus_eur, cid, is_pure_cons, False)

    for c in candidati:
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        if not isinstance(cid, str):
            continue
        cer_cur = c.get("cer_attuale")
        is_free = (cer_cur is None)
        if solo_liberi_autofin and not is_free:
            continue

        tipo = str(c.get("type") or "").strip().lower()
        # Scarto rapido O(1) tipi esclusi nella fase
        if escludi_prod_puro and "produttore" in tipo:
            continue

        mix_rec = mix_cand_map.get(cid)
        if mix_rec is not None:
            vcr = safe_float(mix_rec.get("value_to_cost_ratio"), 0.0)
            conv_score = clamp(safe_float(mix_rec.get("competitive_conversion_score"), 0.5), 0.0, 1.0)
            cand_sh_risk = clamp(safe_float(mix_rec.get("sharing_risk"), 0.0), 0.0, 1.0)
            # Non offrire se VCR non positivo, non finito o sotto la soglia differenziata (libero < poaching)!
            vcr_min = 0.45 if is_free else (0.90 + 0.45 * (1.0 - conv_score))
            if (not math.isfinite(vcr)) or vcr <= 0.0 or vcr < vcr_min:
                continue
        else:
            vcr = 1.0
            conv_score = 0.85 if is_free else 0.40
            cand_sh_risk = 0.0

        score = _punteggio_candidato(
            c, profilo, imp_safe, imp_competitivo, imp_brake,
            t_info=ti, offer_weights=offer_weights, sh_annuo_proj=sh_annuo_proj,
            mix_record=mix_rec, mix_signals=mix_signals,
        )
        if q1_top_hunt and mix_rec is not None:
            # Cerca i top player per valore atteso, non soltanto per fit del mix
            # del singolo tick. Il filtro VCR sopra impedisce offerte distruttive.
            strategic_quality = (
                0.35 * min(2.0, vcr)
                + 0.25 * clamp(safe_float(mix_rec.get("energy_fit_score"), 0.0), 0.0, 1.5)
                + 0.20 * clamp(safe_float(mix_rec.get("seasonal_fit_score"), 0.0), 0.0, 1.5)
                + 0.20 * clamp(safe_float(mix_rec.get("competitive_conversion_score"), 0.0), 0.0, 1.0)
            )
            score *= 1.0 + 0.22 * strategic_quality
        if score < min_score_soglia:
            continue

        arch_key = tipo if tipo in our_tassi else "famiglia_consumatrice"
        r_imm_o, r_pre_o, perm_o, _ = our_tassi[arch_key]
        kwp_c = max(0.0, safe_float(c.get("kwp"), 0.0))
        cons_eff = _stima_consumo_candidato(c)
        imm_m = kwp_c * 95.0 if kwp_c > 0.0 else (3146.0 if "produttore" in tipo else 0.0)
        pre_m = cons_eff / 12.0
        # Valutazione O(1): 2 moltiplicazioni + 1 somma!
        v_nostro = imm_m * r_imm_o + pre_m * r_pre_o + perm_o

        if not is_free:
            # Con liquidita' tesa o fine Q3 evita poaching esterno costoso
            if mix_signals["liquidity_risk"] >= 0.65:
                continue
            if ti["q"] == 3 and (turni_rimasti <= 8 or ti["frac_in_q"] >= 0.72):
                continue
            cid_cur = str(cer_cur)
            r_cur = tassi_by_cer.get(cid_cur)
            if r_cur is not None:
                ri_a, rp_a, pm_a, _ = r_cur[arch_key]
                v_attuale = imm_m * ri_a + pre_m * rp_a + pm_a
            else:
                v_attuale = 0.0
            gap_eur = (v_attuale - v_nostro) * mesi_orizzonte

            # Filtro anti-spreco: MAI bruciare slot su CER attive dove il gap > 45 EUR!
            if (cid_cur not in passive_cids) and gap_eur > 45.0:
                continue

            if gap_eur <= 0.0:
                # CER debole/passiva o li battiamo gia' sul listino -> alta conversione + mini-bonus!
                score *= clamp(0.85 + 0.35 * conv_score, 0.85, 1.15)
                bonus_c = clamp(18.0 + min(10.0, score * 0.22), 18.0, min(30.0, bonus_max))
            else:
                # 0 < gap_eur <= 45.0: bonus chirurgico SOLO se valore marginale annuo >= 2.0 * bonus e VCR adeguato!
                bonus_c = clamp(gap_eur + 15.0, 22.0, min(62.0, bonus_max))
                val_marg_annuo = (imm_m * 0.35 + pre_m * 0.45) * 12.0 * t_ref * 0.40
                if val_marg_annuo < 2.0 * bonus_c:
                    continue
                score *= clamp(0.55 + 0.45 * conv_score, 0.50, 0.95)
            # Riduci bonus progressivamente se il candidato accresce il rischio 55%
            if cand_sh_risk > 0.35:
                bonus_c = max(16.0, bonus_c * (1.0 - 0.25 * cand_sh_risk))
        else:
            # Candidato LIBERO autofinanziato (NESSUN blocco rigido < 0.99*top_util!):
            # priorita' naturale di conversione + bonus minimo compatibile col valore!
            score *= clamp(0.95 + 0.35 * conv_score, 0.95, 1.30)
            bonus_c = clamp(15.0 + score * 0.35, 15.0, bonus_cap_free)
            if cand_sh_risk > 0.35:
                bonus_c = clamp(bonus_c * (1.0 - 0.22 * cand_sh_risk), 14.0, bonus_cap_free)

        # Modulazione prudenziale limitata su value_to_cost_ratio (premia efficienza economica!)
        score *= clamp(0.75 + 0.16 * min(vcr, 3.0), 0.75, 1.22)

        is_pure_cons = (kwp_c < 0.5) and ("prosumer" not in tipo) and ("produttore" not in tipo)
        if q2_consumer_harvest and is_pure_cons:
            # La cassa trattenuta in Q1 viene impiegata nella finestra Q2 per
            # massimizzare conversione di consumatori, soprattutto 16-20.
            score *= 1.18
            bonus_c = min(bonus_max, bonus_c * 1.10)
        entry = (score, bonus_c, cid, is_pure_cons, is_free)
        if is_free:
            free_entries.append(entry)
        else:
            poach_entries.append(entry)

    # Selezione top O(N_cand log K) separata su liberi e poaching -> garantisce >= 60% slot LIBERI anche su 2500+ candidati!
    k_pool = max(1, n_target_off * 2)
    top_free = heapq.nlargest(k_pool, free_entries, key=lambda x: x[0])
    top_poach = heapq.nlargest(k_pool, poach_entries, key=lambda x: x[0])

    offerte: list[dict] = []
    spesa_off = 0.0
    visti_id: set[str] = set()
    max_non_cons_q2 = max(1, int(round(n_target_off * 0.15)))
    n_non_cons_off = 0

    def _try_add(entry: tuple[float, float, str, bool, bool]) -> bool:
        nonlocal spesa_off, n_non_cons_off
        _sc, bonus_c, cid_e, is_pc, _is_f = entry
        if len(offerte) >= n_target_off or cid_e in visti_id:
            return False
        if q2_surplus_slots and not is_pc:
            if n_non_cons_off >= max_non_cons_q2:
                return False
        if spesa_off + bonus_c > budget_off:
            return False
        if q2_surplus_slots and not is_pc:
            n_non_cons_off += 1
        offerte.append({"candidate_id": cid_e, "bonus_eur": r2(bonus_c)})
        visti_id.add(cid_e)
        spesa_off += bonus_c
        return True

    # Passo 1: riserva almeno il 60% degli slot ai migliori candidati LIBERI disponibili
    free_quota = int(math.ceil(n_target_off * 0.60))
    n_free_added = 0
    for entry in top_free:
        if n_free_added >= free_quota or len(offerte) >= n_target_off:
            break
        if _try_add(entry):
            n_free_added += 1

    # Passo 2: completa gli slot residui per miglior score effettivo tra i top_free residui e top_poach (O(K log K))
    top_merged = heapq.nlargest(k_pool, top_free + top_poach, key=lambda x: x[0])
    for entry in top_merged:
        if len(offerte) >= n_target_off:
            break
        _try_add(entry)

    # --- 2. CAMPAGNE CON BID SHADING ADATTIVO, GATE COMPETITIVITA' RILASSATO & SEGNALI MIX ---
    # L'avvio Q1 punta a offerte top-K, non a comprare contatti: risparmio
    # esplicito per il raccolto consumatori in Q2.
    if q1_top_hunt:
        return offerte, []

    camp_hi = _param_trimestrale(ti, "camp_budget_hi", 100.0)
    camp_lo = _param_trimestrale(ti, "camp_budget_lo", 50.0)
    camp_n_q = int(round(_param_trimestrale(ti, "camp_n_tipi", 2.0)))

    if (
        ti["q"] == 4
        or camp_hi < 20.0
        or camp_n_q <= 0
        or fase == "fase3_raccolta"
        or cassa_netta < 420.0 * min(1.4, turn_len_scale)
        or mix_signals["liquidity_risk"] >= 0.78
    ):
        return offerte, []

    servono_consumatori = bisogno_cons >= 0.58
    servono_generatori = bisogno_gen >= 0.58

    regime_g = str(gt.get("regime") or "CONSOLIDAMENTO_OTTIMALE")
    campagne: list[dict] = []
    budget_camp = (camp_hi if cassa_netta > 1300.0 * turn_len_scale else camp_lo) * mod_cmp_gate
    n_tipi = max(1, camp_n_q)

    if bool(gt.get("opening_quarter")):
        if ti["q"] == 1:
            budget_camp = clamp(max(budget_camp, 240.0), 160.0, 330.0)
            n_tipi = min(3, max(n_tipi, 3))
        else:
            budget_camp = clamp(budget_camp * 1.15, 45.0, 300.0)
            n_tipi = min(3, n_tipi + 1)

    if ti["q"] == 2:
        # Rispetta SEMPRE il freno RECUPERO_CASSA (mai forzare min 110 EUR in emergenza cassa!)
        min_q2_camp = 45.0 if regime_g == "RECUPERO_CASSA" else 110.0
        budget_camp = clamp(budget_camp, min_q2_camp, 270.0)
    elif ti["q"] == 3:
        frac_q3 = clamp(safe_float(ti.get("frac_in_q"), 0.0), 0.0, 1.0)
        if regime_g == "RECUPERO_CRESCITA" and cassa_netta > 4000.0:
            # Sblocco Q3: con cassa abbondante e gap crescita mantiene campagne mirate attive!
            budget_camp = clamp(max(budget_camp, 80.0), 65.0, 125.0)
            n_tipi = 2 if (frac_q3 < 0.70 and imp_safe and sh_annuo_proj < 0.50) else 1
        elif frac_q3 >= 0.70:
            if regime_g == "RECUPERO_CRESCITA" and cassa_netta > 1500.0:
                budget_camp = min(budget_camp * 0.55, 65.0)
                n_tipi = 1
            else:
                return offerte, []
        elif frac_q3 >= 0.40:
            decal = 1.0 - 0.35 * clamp((frac_q3 - 0.40) / 0.30, 0.0, 1.0)
            budget_camp *= decal
            n_tipi = 1
        else:
            n_tipi = 2 if (imp_safe and sh_annuo_proj < 0.50) else 1

    if mix_signals["liquidity_risk"] >= 0.55:
        budget_camp *= clamp(1.0 - (mix_signals["liquidity_risk"] - 0.50) * 1.6, 0.35, 0.90)

    if tipi_ammessi and budget_camp >= max(puntata_min * 10, 25.0):
        def _priorita_tipo(tipo: str) -> float:
            t = tipo.lower()
            # Gate competitivita' rilassato (0.84*top_util) + fallback listino+permanenza per non
            # bloccare le campagne in Q1-Q2 per il solo ritardo iniziale di reputazione_sociale!
            u_top_t = safe_float(top_util.get(t), 0.0)
            u_raw_top_t = safe_float(top_raw_util.get(t), 0.0)
            raw_comp_ok = (cassa_netta > 1000.0) and (u_raw_top_t > 0.5) and (u_nostra_raw_arch.get(t, 0.0) >= 0.90 * u_raw_top_t)
            if u_top_t > 0.5 and u_nostra_arch.get(t, 0.0) < 0.84 * u_top_t and not raw_comp_ok:
                return -10.0
            # Evita campagne su produttore_immissione_totale in surplus solare
            if "produttore" in t and prog < 0.65 and bisogno_gen < 0.65:
                return -10.0

            is_imp_t = any(k in t for k in ("pmi", "industr", "produttore"))
            mult_leg = imp_brake if (is_imp_t and (not imp_safe or imp_brake < 0.99)) else 1.0
            w_mix_t = clamp(safe_float(mix_type_weights.get(t), 1.0), 0.35, 1.45)

            # Priorita' Q1 (prog < 0.25): bilancia consumatori e prosumer (se carestia FV alza fam_prosumer al #1!)
            if prog < 0.25 or ti["q"] == 1:
                gen_starve_q1 = (bisogno_gen >= 0.58) or (quota_gen_off < 0.24)
                if t == "famiglia_prosumer" and (tick <= 2 or gen_starve_q1):
                    base_p = 11.8 if gen_starve_q1 else 10.8
                elif t == "pmi_consumatrice":
                    base_p = (10.4 if gen_starve_q1 else 11.6) * mult_leg
                elif t == "famiglia_consumatrice":
                    base_p = 10.6 if gen_starve_q1 else 11.2
                elif t == "pmi_prosumer" and (tick <= 2 or gen_starve_q1):
                    base_p = (10.6 if gen_starve_q1 else 9.2) * mult_leg
                else:
                    return -5.0
                return base_p * (0.65 + 0.35 * w_mix_t)
            if ti["q"] == 2:
                if t == "pmi_consumatrice":
                    base_p = (10.4 if q2_deficit_gen else 11.2) * mult_leg
                elif t == "famiglia_consumatrice":
                    base_p = 10.6 if not q2_deficit_gen else 9.6
                elif q2_deficit_gen and t == "famiglia_prosumer":
                    base_p = 11.6
                elif q2_deficit_gen and t == "pmi_prosumer":
                    base_p = 10.6 * mult_leg
                else:
                    return -5.0
                return base_p * (0.65 + 0.35 * w_mix_t)
            if ti["q"] == 3:
                if t == "famiglia_consumatrice":
                    base_p = 11.4
                elif t == "pmi_consumatrice" and imp_safe and sh_annuo_proj < 0.52:
                    base_p = 10.2 * mult_leg
                elif t == "famiglia_prosumer" and (bisogno_gen >= 0.55 or mix_signals["need_evening_storage"] >= 0.65):
                    base_p = 10.0
                else:
                    return -5.0
                return base_p * (0.65 + 0.35 * w_mix_t)
            if servono_consumatori:
                if t == "pmi_consumatrice":
                    return 10.5 * mult_leg * (0.65 + 0.35 * w_mix_t)
                if t == "famiglia_consumatrice":
                    return 10.2 * (0.65 + 0.35 * w_mix_t)
                return -5.0
            if servono_generatori:
                if t == "famiglia_prosumer":
                    return 10.0 * (0.65 + 0.35 * w_mix_t)
                if t == "pmi_prosumer":
                    return 9.5 * mult_leg * (0.65 + 0.35 * w_mix_t)
                if "produttore" in t:
                    return 7.5 * mult_leg * (0.65 + 0.35 * w_mix_t)
                return 1.0
            return 1.0

        tipi_validi = [t for t in tipi_ammessi if _priorita_tipo(t) > 1.5]
        tipi_ordinati = sorted(tipi_validi, key=lambda t: -_priorita_tipo(t))[:n_tipi]
        spesa_per_camp = budget_camp / max(1, len(tipi_ordinati))
        for tipo in tipi_ordinati:
            t_key = tipo.lower()
            puntata = clamp(_CAMP_BID_STATE.get(t_key, 1.60), puntata_min, min(puntata_max, 3.20))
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
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 25))

    inc_maturato = max(0.0, safe_float(ytd.get("incentivo_maturato"), 0.0))
    sociale_versato = max(0.0, safe_float(ytd.get("sociale"), 0.0))

    inc_proj = inc_maturato
    if tick > 0:
        media_tick = inc_maturato / tick
        if tick >= n_ticks - 3:
            inc_proj = inc_maturato + media_tick * (n_ticks - tick) * 1.10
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
    giorni = max(1, safe_int(profilo.get("giorni_turno"), 15))
    # Scala mensile reale (gestione fissa ~240 EUR/mese + 1.0 EUR/membro/mese + permanenza EUR/mese)
    scale_mese = giorni / 30.4

    gestione_attesa = (240.0 + 1.0 * n_members) * scale_mese
    perm_attesa = (
        n_ni * safe_float(permanenza.get("non_impresa_eur_mese"), 0.60)
        + n_imp * safe_float(permanenza.get("impresa_eur_mese"), 0.45)
    ) * scale_mese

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
        "giorni_turno": giorni,
    }


def calcola_sociale(
    obs: dict,
    cassa_netta: float,
    debito: float,
    spesa_campagne: float,
    flusso_op: dict | None = None,
    t_info: dict | None = None,
    gate: dict | None = None,
) -> float:
    """Gestione Fondo Sociale trimestrale spalmato su Q1-Q3 + Auto-rescaling durata turno + Scudo Cassa:
      - Se cassa_netta < 200 EUR o debito > 0: SOLO minimo legale proiettato (5.5%)!
      - ACCANTONA SEMPRE prima buco_op * 1.25 + buffer_premi (riscalato su giorni_turno/15) prima di extra.
      - Q1 (Turni 1-2): Early Rep Burst protetto per affermare reputazione_sociale alta.
      - Q2-Q3: spalmamento graduale (15-18% in Q2, 18-24% in Q3 con cassa_disp > 2000 EUR) per portare
        RepSoc a 0.55-0.65 prima di Q4 evitando accumuli inattivi seguiti da dump tardivo."""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    tick = max(0, safe_int(obs.get("tick"), 0))
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 25))
    fase, prog = fase_manche(obs)
    ti = t_info if isinstance(t_info, dict) else trimestre_e_transizione(obs)
    gt = gate if isinstance(gate, dict) else {}
    mod_soc_gate = clamp(safe_float(gt.get("mod_sociale"), 1.0), 0.55, 1.20)
    quota_q = _param_trimestrale(ti, "social_quota_base", 0.16)

    giorni_default = int(round(365.0 / max(1, n_ticks)))
    giorni_turno = max(5, safe_int((flusso_op or {}).get("giorni_turno"), giorni_default))
    turn_len_scale = clamp(giorni_turno / 15.0, 0.60, 1.85)

    inc_maturato = max(0.0, safe_float(ytd.get("incentivo_maturato"), 0.0))
    sociale_versato = max(0.0, safe_float(ytd.get("sociale"), 0.0))
    minimo_legale = calcola_minimo_sociale_proiettato(obs)

    buco_op = max(0.0, safe_float((flusso_op or {}).get("buco_operativo_atteso_eur"), 0.0))
    premi_att = max(0.0, safe_float((flusso_op or {}).get("premi_attesi_eur"), 0.0))
    buffer_premi = min(2500.0 * turn_len_scale, premi_att * (0.15 * max(1.0, turn_len_scale * 0.90)))
    cassa_disp = cassa_netta - spesa_campagne - buco_op * 1.25 - buffer_premi

    # Blocco assoluto: con cassa < 200 EUR o debito > 0 versa ESCLUSIVAMENTE il minimo legale!
    if cassa_netta < 200.0 or debito > 0.0 or cassa_disp <= 300.0 * min(1.4, turn_len_scale):
        return minimo_legale

    # Q1 — Seed reputazionale limitato: l'apertura cerca reputazione anche con
    # top player/offerte, ma preserva cassa per il grande push consumatori Q2.
    if ti["q"] == 1:
        soglia_cassa_burst = 1500.0 * (0.50 + 0.50 * turn_len_scale)
        riserva_burst = 1400.0 * turn_len_scale
        if tick <= 2 and cassa_netta > soglia_cassa_burst and debito == 0.0:
            target_burst_ytd = (110.0, 190.0, 270.0)[tick]
            burst = max(0.0, target_burst_ytd - sociale_versato)
            cap_sing = 170.0 / max(1.0, turn_len_scale * 0.85)
            cap_burst = min(cap_sing, max(0.0, cassa_netta - spesa_campagne - riserva_burst))
            return r2(max(minimo_legale, min(burst, cap_burst)))
        return minimo_legale

    # Q2 — Sociale spalmato gradualmente (15-18% con cassa_disp > 2000 EUR -> alza RepSoc gia' in primavera!)
    acconto_att = max(0.0, safe_float((flusso_op or {}).get("acconto_atteso_eur"), 0.0))
    inc_att_turno = acconto_att / 0.80 if acconto_att > 0.0 else (inc_maturato / max(1, tick))

    if ti["q"] == 2 and fase != "fase3_raccolta":
        if cassa_netta <= 400.0 * min(1.4, turn_len_scale) or cassa_disp <= 450.0 * min(1.4, turn_len_scale):
            return minimo_legale
        if cassa_disp > 2000.0 * min(1.3, turn_len_scale):
            pct_extra_q2 = _lerp(0.15, 0.19, ti["frac_in_q"])
            quota_q2 = clamp(max(quota_q, 0.155) * mod_soc_gate + 0.03 * ti["frac_in_q"], 0.13, 0.20)
            f_cassa_q2 = 0.32
        else:
            pct_extra_q2 = _lerp(0.10, 0.15, ti["frac_in_q"])
            quota_q2 = clamp(quota_q * mod_soc_gate + 0.025 * ti["frac_in_q"], 0.10, 0.17)
            f_cassa_q2 = 0.28
        extra_turno = inc_att_turno * clamp(pct_extra_q2 * mod_soc_gate, 0.09, 0.20)
        desiderato_ytd = max(minimo_legale, quota_q2 * inc_maturato - sociale_versato)
        desiderato = max(minimo_legale, min(desiderato_ytd, minimo_legale + extra_turno))
        tetto_cassa = max(minimo_legale, max(0.0, cassa_disp - 450.0 * turn_len_scale) * f_cassa_q2)
        return r2(max(minimo_legale, min(desiderato, tetto_cassa)))

    # Q3 — Fondo Sociale ADATTIVO e SPALMATO (evita 20k fermi in Q3 + dump tardivo in Q4!):
    #   * cassa_disp < 2000*scale -> 15-17% (polmone cassa Q4 prioritario)
    #   * cassa_disp >= 2000*scale -> rampa graduale 18-24% (porta RepSoc a 0.55-0.65 gia' in Q3!)
    if ti["q"] == 3 and fase != "fase3_raccolta":
        if cassa_disp < 900.0 * turn_len_scale:
            return minimo_legale
        soglia_q3_hi = 2000.0 * min(1.35, turn_len_scale)
        if cassa_disp < soglia_q3_hi:
            quota = clamp(0.15 * mod_soc_gate + 0.02 * ti["frac_in_q"], 0.13, 0.18)
            riserva_q3 = 1200.0 * turn_len_scale
            f_cassa = 0.30
            cap_singolo_turno = minimo_legale + max(450.0, inc_att_turno * 0.30)
        else:
            w_surp_cassa = clamp((cassa_disp - soglia_q3_hi) / 3000.0, 0.0, 1.0)
            quota = clamp((0.185 + 0.055 * w_surp_cassa) * mod_soc_gate, 0.17, 0.25)
            riserva_q3 = 1600.0 * turn_len_scale
            f_cassa = 0.38
            cap_singolo_turno = minimo_legale + max(650.0, inc_att_turno * 0.38)
        desiderato = max(minimo_legale, quota * inc_maturato - sociale_versato)
        tetto_cassa = max(minimo_legale, max(0.0, cassa_disp - riserva_q3) * f_cassa)
        return r2(max(minimo_legale, min(desiderato, cap_singolo_turno, tetto_cassa)))

    # Q4 / Fase 3 (calibrato su 25 round + auto-rescaled per 15 round):
    quota = clamp((quota_q + 0.03 * ti["frac_in_q"]) * mod_soc_gate, 0.20, 0.28)
    desiderato_ytd = max(minimo_legale, quota * inc_maturato - sociale_versato)

    rem_idx = n_ticks - 1 - tick  # 0 = ultimo, 1 = penultimo, 2 = terzultimo
    if rem_idx <= 2:
        fin_scale = min(1.35, turn_len_scale)
        if rem_idx == 0:
            riserva_fin, share_conv, cap_conv = 350.0 * fin_scale, 0.65, 0.72
        elif rem_idx == 1:
            riserva_fin, share_conv, cap_conv = 550.0 * fin_scale, 0.50, 0.58
        else:
            riserva_fin, share_conv, cap_conv = 850.0 * fin_scale, 0.35, 0.42
        surplus_sicuro = max(0.0, cassa_netta - buco_op * 1.30 - buffer_premi - riserva_fin)
        arb_target = surplus_sicuro * share_conv
        desiderato = max(minimo_legale, desiderato_ytd, arb_target)
        tetto_immediato = max(minimo_legale, surplus_sicuro * cap_conv)
        return r2(max(minimo_legale, min(desiderato, tetto_immediato)))

    riserva_cassa = 1250.0 * turn_len_scale
    tetto_immediato = max(minimo_legale, max(0.0, cassa_disp - riserva_cassa) * 0.42)
    return r2(max(minimo_legale, min(desiderato_ytd, tetto_immediato)))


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
    t_info = trimestre_e_transizione(obs)

    profilo = analizza_profilo_cer(obs, update_forecast_state=True)
    peers = analizza_competitor(
        obs, lim, update_history=True, tariffa=tariffa, fc_sol_ratio=profilo.get("fc_sol_ratio", 1.0)
    )
    gate = valuta_trimestre(obs, profilo, peers, cassa_netta, flusso_op=None, update_state=True)

    listino, permanenza = calcola_listino_e_permanenza(
        obs, profilo, peers, lim, cassa_netta, margine_fido, tariffa, t_info=t_info, gate=gate
    )
    offerte, campagne = calcola_offerte_e_campagne(
        obs, profilo, peers, listino, lim, cassa_netta, margine_fido,
        t_info=t_info, gate=gate, tariffa=tariffa,
    )

    spesa_campagne = sum(c["contatti"] * c["puntata_eur"] for c in campagne)
    flusso_op = stima_flusso_operativo_turno(obs, profilo, listino, permanenza, tariffa, spesa_campagne)
    # Ri-allinea l'Adaptive Gate col buco operativo reale appena stimato prima del sociale
    gate_post = valuta_trimestre(obs, profilo, peers, cassa_netta, flusso_op=flusso_op, update_state=False)
    sociale = calcola_sociale(obs, cassa_netta, debito, spesa_campagne, flusso_op=flusso_op, t_info=t_info, gate=gate_post)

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

    sh_annuo = stima_sharing_annuale_proiettato(obs, profilo["sharing_ratio"])
    diag = {
        "fase": fase,
        "quarter": t_info["q"],
        "quarter_blend": t_info["w_blend"],
        "regime": gate_post["regime"],
        "prev_q_failed": gate_post["prev_q_failed"],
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
        "sharing_annuo_proj": sh_annuo,
        "our_fiducia": peers["our_fiducia"],
        "righe_convertite_wh": profilo["righe_convertite_wh"],
        "righe_scartate": profilo["righe_scartate"],
        "n_offerte": len(decisione["offerte"]),
        "n_campagne": len(decisione["campagne"]),
        "sociale_eur": decisione["sociale_eur"],
    }
    log.info(
        "Turno %s/%s [Q%d/%s|%s] | T=%.3f cassa=%.0f€ memb=%d(imp=%d) ratio=%.2f sh=%.0f%%(ann=%.0f%%) fid=%.2f | perm=(%.2f,%.2f) off=%d cmp=%d soc=%.1f€",
        safe_int(obs.get("tick"), 0) + 1,
        safe_int(obs.get("n_ticks"), 0),
        t_info["q"],
        stagione[:3],
        gate_post["regime"][:6],
        tariffa,
        cassa_netta,
        profilo["n_members"],
        profilo["n_impresa"],
        profilo["day_ratio"],
        profilo["sharing_ratio"] * 100,
        sh_annuo * 100,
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
