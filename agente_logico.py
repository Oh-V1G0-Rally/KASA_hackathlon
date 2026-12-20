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
_QUARTER_STATE: dict[str, Any] = {
    "last_q": 1,
    "regime": "CONSOLIDAMENTO_OTTIMALE",
    "prev_q_failed": False,
    "fail_reasons": [],
    "last_eval_tick": -1,
}

# ==============================================================================
# Configurazione Modulare dei 4 Trimestri (Q1..Q4) — Pronta per tuning per-trimestre!
#   * Q1 (Gen-Mar): implementato in dettaglio da specifica v4
#   * Q2 (Apr-Giu): implementato in dettaglio (acquisizione consumatori diurni + ritenzione produttori)
#   * Q3 (Lug-Set): implementato in dettaglio (surplus estivo, anti-churn, decalage campagne, sociale adattivo)
#   * Q4 (Ott-Dic): profilo coerente, raffinabile nella prossima iterazione
# ==============================================================================
PROFILI_TRIMESTRI: dict[int, dict[str, Any]] = {
    1: {  # Q1 — Inverno / Avvio & Crescita rapida con Batterie + PMI + Boost Sociale
        "nome": "Q1_inverno_avvio",
        "bluff_0_4_ni": 0.094,
        "bluff_4_8_ni": 0.088,
        "bluff_0_4_imp": 0.044,
        "imm_20_24_boost": 1.07,        # Forte favore immissione 20-24 per batterie in inverno
        "imm_16_20_boost": 1.04,
        "imm_spalle_boost": 1.04,
        "floor_imm_12_16_ni": 0.014,
        "pre_diurno_boost": 1.00,
        "floor_pre_12_16_ni": 0.045,    # Mai azzerare prelievo 12-16 (attira consumatori!)
        "floor_pre_12_16_imp": 0.036,
        "margine_cap_mult": 0.62,       # Margini unitari snelli per fare massa critica e scala
        "perm_ni_target": 1.00,         # Permanenza competitiva fissa dal Tick 0 (fiducia alta)
        "perm_imp_target": 0.58,
        "battery_weight": 2.65,         # Priorita' forte offerte a profili con batteria!
        "bonus_free_cap": 24.0,
        "bonus_taken_cap": 52.0,
        "camp_budget_hi": 185.0,
        "camp_budget_lo": 100.0,
        "camp_n_tipi": 3,
        "camp_comp_min": 0.72,          # In Q1 spinge campagne anche con gap moderato per crescere
        "social_quota_base": 0.085,
        "social_boost_active": 1.0,     # Boost reputazione sociale nei turni 1-3
        "target_membri_fine": 125,
    },
    2: {  # Q2 — Primavera / Acquisizione Consumatori Diurni + Ritenzione Produttori Stabili
        "nome": "Q2_primavera_consumatori",
        "bluff_0_4_ni": 0.084,
        "bluff_4_8_ni": 0.076,
        "bluff_0_4_imp": 0.036,
        "imm_20_24_boost": 1.05,        # Calamita batterie serali 20-24 (condivisione ~100%)
        "imm_16_20_boost": 1.04,
        "imm_spalle_boost": 1.20,       # Spalle 8-12/16-20 remunerative (0.022-0.038) per tenere i FV
        "floor_imm_12_16_ni": 0.012,    # Pavimento dignitoso 12-16 (0.010-0.018): mai azzerare i FV!
        "pre_diurno_boost": 1.22,       # Spinta prelievo 8-16 (0.045-0.060 / 0.065-0.082) per consumatori
        "floor_pre_12_16_ni": 0.056,    # Prelievo 12-16 competitivo col leader
        "floor_pre_12_16_imp": 0.046,   # PMI consumatrici (82-88% NI)
        "margine_cap_mult": 0.60,       # Regola 80% acconto: costo premi <= 0.60 * tariffa
        "perm_ni_target": 1.00,         # Permanenza stabile (0.95-1.05 NI / 0.50-0.60 imp): scudo anti-fuga!
        "perm_imp_target": 0.58,
        "battery_weight": 1.65,         # Solo max 10-15% slot a fam_prosumer con grande batteria
        "bonus_free_cap": 22.0,         # Liberi autofinanziati (16-22 EUR vs +20 EUR ingresso)
        "bonus_taken_cap": 42.0,
        "camp_budget_hi": 210.0,        # Campagne mirate SOLO su pmi_consumatrice + famiglia_consumatrice
        "camp_budget_lo": 130.0,
        "camp_n_tipi": 2,
        "camp_comp_min": 0.78,          # Sotto 0.90 taglio 65%, sotto 0.78 taglio 100%
        "social_quota_base": 0.13,      # Sociale moderato in Q2 (8-12% extra solo con cassa > 400 EUR)
        "social_boost_active": 0.0,
        "target_membri_fine": 220,
    },
    3: {  # Q3 — Estate / Surplus Estivo, Difesa Anti-Churn, Decalage Campagne & Polmone Cassa Q4
        "nome": "Q3_estate_surplus",
        "bluff_0_4_ni": 0.084,
        "bluff_4_8_ni": 0.074,
        "bluff_0_4_imp": 0.032,
        "imm_20_24_boost": 1.05,        # Immissione serale 20-24 alta (0.085-0.100) per scarica batterie
        "imm_16_20_boost": 0.98,
        "imm_spalle_boost": 0.95,
        "floor_imm_12_16_ni": 0.005,    # Bassa in surplus estivo (0.005-0.009) per proteggere cassa!
        "pre_diurno_boost": 1.10,       # Prelievo 8-20 competitivo (12-16 agganciato al leader!)
        "floor_pre_12_16_ni": 0.052,    # 0.052-0.068 (fino a 0.078 se leader aggressivo)
        "floor_pre_12_16_imp": 0.042,
        "margine_cap_mult": 0.56,       # Margine estivo pulito (+0.02 in ondata_di_calore)
        "perm_ni_target": 1.02,
        "perm_imp_target": 0.58,
        "battery_weight": 2.05,         # Sale ulteriormente a fine Q3 (Settembre) per preparare Q4
        "bonus_free_cap": 22.0,         # 75-85% slot sui LIBERI autofinanziati (16-22 EUR)
        "bonus_taken_cap": 28.0,        # Ridotto a fine Q3 (0 EUR negli ultimi turni)
        "camp_budget_hi": 85.0,         # Decalage progressivo su frac_in_q: 85 -> 50 -> 0 EUR a Settembre
        "camp_budget_lo": 45.0,
        "camp_n_tipi": 2,
        "camp_comp_min": 0.80,
        "social_quota_base": 0.16,      # Adattivo: 14-16% sotto 2500 EUR cassa_disp, 18-22% sopra!
        "social_boost_active": 0.0,
        "target_membri_fine": 265,
    },
    4: {  # Q4 — Autunno / Difesa, Raccolta & Arbitraggio Sociale (raffinabile nella prossima iterazione)
        "nome": "Q4_autunno_raccolta",
        "bluff_0_4_ni": 0.088,
        "bluff_4_8_ni": 0.082,
        "bluff_0_4_imp": 0.032,
        "imm_20_24_boost": 1.05,
        "imm_16_20_boost": 1.02,
        "imm_spalle_boost": 1.00,
        "floor_imm_12_16_ni": 0.010,
        "pre_diurno_boost": 1.00,
        "floor_pre_12_16_ni": 0.035,
        "floor_pre_12_16_imp": 0.025,
        "margine_cap_mult": 0.58,
        "perm_ni_target": 1.02,
        "perm_imp_target": 0.56,
        "battery_weight": 2.05,
        "bonus_free_cap": 20.0,
        "bonus_taken_cap": 0.0,
        "camp_budget_hi": 0.0,
        "camp_budget_lo": 0.0,
        "camp_n_tipi": 0,
        "camp_comp_min": 1.00,
        "social_quota_base": 0.26,
        "social_boost_active": 0.0,
        "target_membri_fine": 260,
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
    """Resetta memoria EMA tariffa, forecast, stato trimestrale e mediana mobile peer a inizio manche."""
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


def trimestre_e_transizione(obs: dict) -> dict:
    """Calcola il trimestre corrente (1..4) e un peso continuo di transizione morbida
    nei turni di confine tra un trimestre e quello adiacente (zero salti a gradino!)."""
    tick = max(0, safe_int(obs.get("tick"), 0))
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 15))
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
        # Traccia il LEADER di mercato (CER rivale con piu' membri, tie-break su offerta piu' alta!)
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

    # 1. Controllo reale su pagato_imprese / inc_ytd (piu' elastico in Q1-Q2 per fare massa critica)
    cap_pct_imp = 0.42 if q_curr == 1 else (0.38 if q_curr == 2 else 0.35)
    soglia_imp = cap_pct_imp * max(inc_ytd, 3500.0)
    ratio_cap = pagato_imp / max(soglia_imp, 1.0)
    brake_pag = 1.0 if ratio_cap < 0.80 else clamp(1.0 - (ratio_cap - 0.80) / 0.30, 0.25, 1.0)

    # 2. Proiezione ANNUALE della condivisione (MAI blocco mensile in Q1!)
    sh_annuo_proj = stima_sharing_annuale_proiettato(obs, sharing_ratio)
    pag_imp_pct = (pagato_imp / inc_ytd) if inc_ytd > 500.0 else 0.0
    soc_pct = (soc_ytd / inc_ytd) if inc_ytd > 500.0 else 0.0
    # Il Fondo Sociale alto nei mesi finali compensa parte dell'eccedenza oltre il 55%
    margine_comp_sociale = clamp(max(0.0, soc_pct - 0.05) * 0.25, 0.0, 0.04)
    soglia_55_eff = 0.55 + margine_comp_sociale

    check_55_attivo = (q_curr >= 3) and (prog >= 0.52) and (ytd_imm >= 80000.0) and (pag_imp_pct >= 0.18)
    if check_55_attivo:
        brake_sh = 1.0 if sh_annuo_proj < (soglia_55_eff - 0.03) else clamp(
            1.0 - (sh_annuo_proj - (soglia_55_eff - 0.03)) / 0.08, 0.25, 1.0
        )
    else:
        brake_sh = 1.0

    # Freno duro solo in reale rischio annuale
    if ratio_cap >= 1.10 or (check_55_attivo and sh_annuo_proj >= soglia_55_eff and pag_imp_pct >= 0.26):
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

    def_boost = 1.06 if n_usc_off >= 8 else (1.03 if n_usc_off >= 4 else 1.0)
    if regime == "RECUPERO_CRESCITA" and cassa_netta > 300.0:
        def_boost = max(def_boost, 1.04)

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
    # * 00-04 e 04-08 bluff notturno guidato dal profilo trimestrale (costo reale ~0 EUR!)
    # * Q2: spalle 8-12/16-20 remunerative (0.022-0.038) + pavimento 12-16 dignitoso (0.010-0.018)
    #   per tenere stabili i produttori mentre spingiamo il prelievo diurno 8-16!
    # * 20-24 potenziata da imm_20_24_boost per le batterie!
    imm3_hi = 0.009 if (ti["q"] == 3 and not ti["in_transizione"]) else 0.018
    surp_imm = [
        clamp(bluff_0_4_ni * t_scale, 0.072, 0.105),
        clamp(bluff_4_8_ni * t_scale, 0.064, 0.098),
        clamp((0.010 + 0.021 * eff_imm[2] * t_scale) * imm_spalle_boost, 0.008, 0.034),
        clamp(max(floor_imm3_q, (0.006 + 0.007 * eff_imm[3]) * t_scale), floor_imm3_q, imm3_hi),
        clamp((0.013 + 0.024 * eff_imm[4] * t_scale) * imm_16_20_boost * (0.55 + 0.45 * imm_spalle_boost), 0.010, 0.040),
        clamp(0.090 * t_scale * (0.92 + 0.12 * eff_imm[5]) * imm_20_24_boost, 0.080, 0.112),
    ]
    surp_pre = [
        0.0,
        0.0,
        clamp(0.036 * pre_diurno_boost * t_scale * (0.88 + 0.22 * eff_pre[2]), 0.026, 0.060),
        clamp(max(floor_pre3_q, 0.058 * (0.65 + 0.35 * pre_diurno_boost) * t_scale * (0.90 + 0.20 * eff_pre[3])), floor_pre3_q, 0.082),
        clamp(0.034 * pre_diurno_boost * t_scale * (0.85 + 0.22 * eff_pre[4]) * clamp(sol_mult, 0.85, 1.12), 0.024, 0.058),
        0.0,
    ]

    # --- Profilo DEFICIT (eff_day_ratio < 0.7 — Q1 inverno / Q4 autunno!) ---
    # * Immissione 20-24 (e 16-20) massimizzata per recuperare energia serale dalle BATTERIE!
    # * Bluff notturno 00-04 / 04-08 per presentare il listino piu' competitivo a costo ~0 EUR!
    # * Prelievo 12-16 protetto dal floor trimestrale (0.045 EUR in Q1) per attirare consumatori/PMI!
    def_imm = [
        clamp(bluff_0_4_ni * 1.02 * t_scale, 0.080, 0.106),
        clamp(bluff_4_8_ni * 1.02 * t_scale, 0.074, 0.102),
        clamp(0.078 * t_scale, 0.064, 0.098),
        clamp(0.082 * t_scale, 0.068, 0.100),
        clamp(0.088 * t_scale * imm_16_20_boost, 0.074, 0.108),
        clamp(0.096 * t_scale * imm_20_24_boost, 0.086, 0.114),
    ]
    def_pre = [
        0.0,
        0.0,
        clamp(0.005 * t_scale, 0.003, 0.008),
        clamp(max(floor_pre3_q, 0.045 * t_scale), floor_pre3_q, 0.058),
        clamp(0.004 * t_scale, 0.003, 0.007),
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

    for f in (2, 3, 4):
        p75_v = p75_ni_pre[f] if isinstance(p75_ni_pre[f], (int, float)) else 0.0
        pmax_v = safe_float(max_ni_pre[f], 0.0) if f < len(max_ni_pre) else 0.0
        l_v = safe_float(lead_ni_pre[f], 0.0) if f < len(lead_ni_pre) else 0.0
        ref_top = max(pmax_v, l_v)

        if w_surp < 0.25:
            # In inverno: NON alzare 8-12 e 16-20 (risparmio!), ma aggancia 12-16 al leader entro [0.035, 0.055]!
            if f == 3 and leader_agg_pre:
                target_w = clamp(min(l_v * 0.72, 0.055), 0.035, 0.055)
                ni_pre[3] = 0.50 * ni_pre[3] + 0.50 * target_w
            continue

        # In primavera/estate (Q2/Q3): aggancia 12-16 al leader se aggressivo (>= 0.060), risparmia solo se rivali deboli!
        q2_push = (ti["q"] == 2)
        q3_curr = (ti["q"] == 3)
        if f == 3:
            if q3_curr:
                cap_p = min(tariffa * (0.43 if leader_agg_pre else 0.36), 0.078 if leader_agg_pre else 0.064)
                floor_p = 0.058 if leader_agg_pre else 0.048
            else:
                cap_p = min(tariffa * (0.45 if (leader_agg_pre or q2_push) else 0.35), 0.082 if (leader_agg_pre or q2_push) else 0.062)
                floor_p = max(floor_pre3_q, 0.052) if (leader_agg_pre or q2_push) else 0.026
        else:
            if q3_curr:
                cap_p = min(tariffa * (0.31 if leader_agg_pre else 0.27), 0.052 if leader_agg_pre else 0.048)
                floor_p = 0.034 if ti["frac_in_q"] < 0.70 else 0.024
            else:
                cap_p = min(tariffa * (0.34 if (leader_agg_pre or q2_push) else 0.28), 0.060 if (leader_agg_pre or q2_push) else 0.046)
                floor_p = 0.036 if q2_push else 0.020

        if n_attivi >= 1:
            if f == 3 and leader_agg_pre:
                # Insegui il leader sul picco 12-16 (fino a 0.068-0.078 EUR) per impedirgli il monopolio!
                target_lead = clamp(l_v * 0.94, floor_p, cap_p)
                ni_pre[3] = 0.35 * ni_pre[3] + 0.65 * target_lead
            elif ref_top < ni_pre[f] * 0.72 and n_usc_off < 4:
                # Sia p75 sia il leader sono deboli -> risparmia premi!
                comp_anchor = clamp(max(p75_v + 0.010, ref_top * 1.04 + 0.004), floor_p, cap_p)
                ni_pre[f] = 0.42 * ni_pre[f] + 0.58 * comp_anchor
            elif ref_top > 0.0:
                target = clamp(max(p75_v * 1.04, l_v * 0.85), floor_p, cap_p)
                ni_pre[f] = 0.65 * ni_pre[f] + 0.35 * target

    # Transizione Q3->Q4 (Settembre): appena il sole cala nel forecast, riduci gradualmente prelievo 8-12 e 16-20
    if ti["q"] == 3 and ti["frac_in_q"] >= 0.70 and safe_float(profilo.get("fc_sol_ratio"), 1.0) < 0.88:
        damp_q3_end = clamp(0.95 - 0.22 * ((ti["frac_in_q"] - 0.70) / 0.30), 0.72, 0.95)
        ni_pre[2] *= damp_q3_end
        ni_pre[4] *= damp_q3_end

    # --- VINCOLO MARGINE DI CASSA SU ACCONTO (80%!) guidato dal trimestre + Adaptive Gate + ondata_di_calore ---
    heat_bonus = 0.02 if (ondata_calore and ti["q"] in (2, 3)) else 0.0
    base_cap_mult = clamp(margine_cap_q + mod_cap_gate + heat_bonus, 0.48, 0.66)
    for f in (1, 2, 3, 4, 5):
        if ni_imm[f] + ni_pre[f] <= 0.0:
            continue
        if f == 3 and (leader_agg_pre or regime == "RECUPERO_CRESCITA") and w_surp >= 0.25:
            max_costo_cond = tariffa * min(0.66, base_cap_mult + 0.04)
        else:
            max_costo_cond = tariffa * (min(0.64, base_cap_mult + 0.02) if w_surp < 0.25 else base_cap_mult)
        ei = max(eff_imm[f], 0.22)
        ep = max(eff_pre[f], 0.22)
        costo_eff = ni_imm[f] / ei + ni_pre[f] / ep
        if costo_eff > max_costo_cond:
            scale = max_costo_cond / costo_eff
            if w_surp > 0.50 and f in (2, 3, 4):
                # In surplus/Q2 comprimi prima immissione (fino al pavimento dignitoso su 12-16), proteggendo prelievo diurno!
                floor_imm_f = floor_imm3_q if f == 3 else 0.012
                ni_imm[f] = max(floor_imm_f, ni_imm[f] * max(0.30, scale * 0.65))
                costo_eff2 = ni_imm[f] / ei + ni_pre[f] / ep
                if costo_eff2 > max_costo_cond:
                    scale2 = max_costo_cond / costo_eff2
                    ni_imm[f] *= scale2
                    ni_pre[f] *= scale2
            elif w_surp < 0.25 and f in (2, 4):
                # In inverno taglia subito prelievo su 8-12 e 16-20 (non condivisi!) proteggendo immissione!
                ni_pre[f] *= max(0.15, scale * 0.35)
                costo_eff2 = ni_imm[f] / ei + ni_pre[f] / ep
                if costo_eff2 > max_costo_cond:
                    scale2 = max_costo_cond / costo_eff2
                    ni_imm[f] *= scale2
                    ni_pre[f] *= scale2
            elif w_surp < 0.25 and f == 3:
                # Su 12-16 in inverno conserva il floor trimestrale (0.040-0.045 in Q1) bilanciando immissione!
                floor_pre3 = min(floor_pre3_q, 0.042) if cassa_netta > 0.0 else 0.028
                ni_pre[3] = max(floor_pre3, ni_pre[3] * scale)
                rem_budget = max(0.02, max_costo_cond - ni_pre[3] / ep)
                ni_imm[3] = min(ni_imm[3], rem_budget * ei)
            else:
                ni_imm[f] *= scale
                ni_pre[f] *= scale

    # --- B. LISTINO IMPRESA (82-88% NI su prelievo 8-20 in Q1-Q2 senza falso freno 55%, bluff notturno 0-4) ---
    pre_imp_ratio = (0.88 if ti["q"] == 1 else (0.86 if ti["q"] == 2 else 0.84)) * imp_brake
    imm_imp_ratio = _lerp(0.82, 0.46 if ti["q"] == 2 else 0.44, w_surp) * imp_brake

    imp_pre = [0.0] * 6
    imp_imm = [0.0] * 6
    for f in (2, 3, 4):
        imp_pre[f] = ni_pre[f] * pre_imp_ratio
    if imp_safe and w_surp >= 0.35:
        imp_pre[3] = max(imp_pre[3], min(floor_pre3_imp_q, ni_pre[3] * 0.88))
    for f in (0, 1, 2, 3, 4, 5):
        imp_imm[f] = ni_imm[f] * imm_imp_ratio
    # Garantisce bluff notturno competitivo [0-4] anche per imprese (costo reale ~0 EUR!)
    if imp_safe:
        imp_imm[0] = max(imp_imm[0], bluff_0_4_imp * t_scale)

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

    # --- D. PERMANENZA COMPETITIVA E FISSA FIN DA SUBITO (1.00 NI / 0.58 impresa + ratchet anti-taglio!) ---
    p75_perm_ni = peers["perm_p75"]["non_impresa"]
    p75_perm_imp = peers["perm_p75"]["impresa"]
    lead_perm_ni = safe_float((peers.get("leader_perm") or {}).get("non_impresa"), 0.0)
    lead_perm_imp = safe_float((peers.get("leader_perm") or {}).get("impresa"), 0.0)

    if tick == 0:
        target_perm_ni = perm_ni_q
        target_perm_imp = perm_imp_q
    else:
        ref_perm_ni = max(perm_ni_q, min(1.08, max(safe_float(p75_perm_ni, 0.0), lead_perm_ni)))
        target_perm_ni = clamp(ref_perm_ni, perm_ni_q, 1.08)
        # Difesa anti-churn seconda linea (evita ratchet irreversibile: scatta solo se gap_perm < -0.10 o u_off >= 6)
        gap_perm_lead = target_perm_ni - lead_perm_ni if lead_perm_ni > 0.0 else 0.0
        if (n_usc_off >= 6 or gap_perm_lead < -0.10 or regime == "RECUPERO_CRESCITA") and cassa_netta > 1200.0:
            target_perm_ni = min(1.12, target_perm_ni + 0.03)

        ref_perm_imp = max(perm_imp_q, min(0.62, max(safe_float(p75_perm_imp, 0.0), lead_perm_imp)))
        target_perm_imp = clamp(ref_perm_imp, 0.52, 0.62) if imp_safe else 0.45

        # Regola anti-taglio: confronti con obs['cer']['permanenza'].
        # Aumenti graduali consentiti entro il tetto sostenibile (1.05-1.12); max -2% SOLO in emergenza!
        prev_perm = cer.get("permanenza")
        if isinstance(prev_perm, dict):
            prev_ni = safe_float(prev_perm.get("non_impresa_eur_mese"), 0.0)
            prev_imp = safe_float(prev_perm.get("impresa_eur_mese"), 0.0)
            if prev_ni > 0:
                if emergenza_fin:
                    target_perm_ni = max(prev_ni * 0.98, min(target_perm_ni, prev_ni))
                else:
                    target_perm_ni = clamp(target_perm_ni, prev_ni, max(prev_ni, min(1.12, prev_ni + 0.05)))
            if prev_imp > 0:
                if emergenza_fin or not imp_safe:
                    target_perm_imp = max(prev_imp * 0.98, min(target_perm_imp, prev_imp))
                else:
                    target_perm_imp = clamp(target_perm_imp, prev_imp, max(prev_imp, min(0.60, prev_imp + 0.05)))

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


def _punteggio_candidato(
    c: dict,
    profilo: dict,
    imp_safe: bool,
    imp_competitivo: bool,
    imp_brake: float = 1.0,
    t_info: dict | None = None,
    offer_weights: dict[str, float] | None = None,
    sh_annuo_proj: float = 0.38,
) -> float:
    """Valuta i candidati sul PROFILO ENERGETICO + priorita' trimestrale (batterie in Q1!)
    + pesi strategici opzionali decisi da Gemini (100% numerici, ZERO campo 'nota'!)."""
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
    w_batt_q = _param_trimestrale(ti, "battery_weight", 2.0)
    w_batt_llm = clamp(safe_float(ow.get("peso_batteria"), 1.0), 0.55, 1.80)

    # Equilibrio guidato dal profilo energetico (consumo vs generazione) — 65% strutturale + 35% stagionale!
    bisogno_cons = clamp(safe_float(profilo.get("bisogno_consumo"), 0.55), 0.0, 1.0)
    bisogno_gen = 1.0 - bisogno_cons
    bilancio_strutt = safe_float(profilo.get("bilancio_strutturale"), 1.15)
    eff_dr = safe_float(profilo.get("eff_day_ratio"), safe_float(profilo.get("day_ratio"), 1.1))
    q2_surplus_mode = (ti.get("q") == 2) and (bilancio_strutt > 1.10 or eff_dr > 1.25)
    q3_mode = (ti.get("q") == 3)
    q3_late = q3_mode and (safe_float(ti.get("frac_in_q"), 0.0) >= 0.65)
    q3_pre_55 = q3_mode and (sh_annuo_proj >= 0.48 or not imp_safe)

    # STOP assoluto a produttori puri in eccesso di generazione / Q2 surplus / Q3,
    # e a pmi_prosumer senza batteria in Q2-Q3 surplus!
    if is_prod_puro and (bisogno_cons >= 0.70 or q2_surplus_mode or q3_mode):
        return 0.0
    if (q2_surplus_mode or q3_mode) and tipo == "pmi_prosumer" and batt < 5.0:
        return 0.0

    # Valutazione quantitativa pura delle 3 componenti energetiche (batterie potenziate in Q1 e da Gemini!)
    val_prod = math.sqrt(kwp) * 3.0 if kwp > 0 else 0.0
    val_cons = math.sqrt(cons_eff / 1000.0) * (3.2 + flex * 6.0) if cons_eff > 0 else 0.0
    val_batt = math.sqrt(batt) * 5.6 if batt > 0 else 0.0

    w_cons = 0.35 + 2.35 * bisogno_cons
    w_prod = 0.10 + 2.15 * bisogno_gen
    score = w_cons * val_cons + w_prod * val_prod + (w_batt_q * w_batt_llm) * val_batt

    if is_consumatore_puro:
        score *= _lerp(0.55, 1.55, bisogno_cons)
    elif is_prosumer:
        mult_pros = _lerp(1.45, 0.55, bisogno_cons)
        if batt >= 5.0:
            mult_pros = max(mult_pros, 1.30 if ti.get("q") == 1 else 1.10)
        score *= mult_pros
    elif is_prod_puro:
        score *= _lerp(1.30, 0.15, bisogno_cons)

    # Pesi per tipologia decisi dall'Agente Gemini (clampati in [0.55, 1.80] per sicurezza)
    tipo_w_key = {
        "pmi_consumatrice": "peso_pmi_cons",
        "pmi_prosumer": "peso_pmi_pros",
        "famiglia_prosumer": "peso_fam_pros",
        "famiglia_consumatrice": "peso_fam_cons",
    }.get(tipo)
    if tipo_w_key and tipo_w_key in ow:
        score *= clamp(safe_float(ow[tipo_w_key], 1.0), 0.55, 1.80)

    # Boost Q1 mirato su PMI consumatrici/prosumer e profili con batteria (fondamenta per Q2-Q4!)
    if ti.get("q") == 1:
        if batt >= 5.0:
            score *= 1.25
        elif tipo in ("pmi_consumatrice", "pmi_prosumer"):
            score *= 1.18
        elif tipo == "famiglia_prosumer":
            score *= 1.10
    # Boost Q2 mirato sui CONSUMATORI PURI DIURNI (kwp == 0) + max 10-15% a fam_prosumer con grande batteria!
    elif ti.get("q") == 2:
        if is_consumatore_puro:
            if tipo == "pmi_consumatrice":
                score *= 1.35
            elif tipo == "famiglia_consumatrice":
                score *= 1.25
            elif tipo == "piccola_industria":
                score *= 1.18 if imp_competitivo else 0.35
        elif tipo == "famiglia_prosumer" and has_big_batt:
            score *= 1.08
        elif q2_surplus_mode:
            # Penalizza fortemente profili con FV senza grande batteria (inclusi finti consumatori con kwp > 0)
            score *= 0.22
    # Boost Q3 selettivo: priorita' famiglia_consumatrice (kwp=0, zero rischio 55%), pmi_consumatrice solo se
    # sh_annuo_proj < 0.48 e imp_safe, + rialzo batterie a fine Q3 (Settembre) in preparazione di Q4!
    elif q3_mode:
        if is_consumatore_puro:
            if tipo == "famiglia_consumatrice":
                score *= 1.42 if q3_pre_55 else 1.32
            elif tipo == "pmi_consumatrice":
                score *= 0.30 if q3_pre_55 else 1.24
            elif tipo == "piccola_industria":
                score *= 0.25 if (q3_pre_55 or not imp_competitivo) else 1.05
        elif batt >= 5.0:
            # In Q3 batterie utili la sera; a Settembre (q3_late) spinta forte per preparare Q4!
            if is_impresa and q3_pre_55:
                score *= 0.40
            else:
                score *= 1.32 if q3_late else 1.12
        else:
            # Prosumer senza batteria o finti consumatori con kwp > 0: penalizzati in surplus estivo
            score *= 0.22

    # Freno legale imprese applicato SOLO quando imp_brake < 0.99 (rischio reale tetto annuale!)
    if is_impresa and (not imp_safe or imp_brake < 0.99):
        score *= clamp(imp_brake, 0.30, 0.95)
    elif tipo == "piccola_industria" and not imp_competitivo:
        score *= 0.70

    # PRIORITA' ALLE PERSONE LIBERE (cer_attuale is None):
    if c.get("cer_attuale") is None:
        score *= 1.40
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
    t_info: dict | None = None,
    gate: dict | None = None,
    offer_weights: dict[str, float] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Acquisizione trimestrale con Adaptive Gate e pesi Gemini opzionali:
      - Q1: priorita' offerte a profili con BATTERIA + PMI consumatrici/prosumer + famiglie prosumer;
        campagne mirate su pmi_consumatrice, pmi_prosumer, famiglia_prosumer!
      - Almeno il 65-70% degli slot offerte riservato a candidati LIBERI (bonus 16-24 EUR autofinanziati
        dai +20 EUR di quota_ingresso!).
      - In Q4 (o cassa < 250 EUR): STOP campagne, restano le offerte <= 20 EUR ai LIBERI."""
    tick = max(0, safe_int(obs.get("tick"), 0))
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 15))
    turni_rimasti = max(1, n_ticks - tick)
    fase, _ = fase_manche(obs)
    ti = t_info if isinstance(t_info, dict) else trimestre_e_transizione(obs)
    gt = gate if isinstance(gate, dict) else {}
    mod_off_gate = clamp(safe_float(gt.get("mod_offerte"), 1.0), 0.60, 1.40)
    mod_cmp_gate = clamp(safe_float(gt.get("mod_campagne"), 1.0), 0.35, 1.45)

    fido = lim["fido_eur"]
    # Stop assoluto SOLO se il fido e' quasi esaurito!
    if margine_fido < max(1500.0, fido * 0.20):
        return [], []

    imp_safe, imp_brake = calcola_freno_imprese(obs, profilo["sharing_ratio"])
    sh_annuo_proj = stima_sharing_annuale_proiettato(obs, profilo["sharing_ratio"])

    our_imp_pre_avg = sum(listino["impresa"]["prelievo"][2:5]) / 3.0
    p75_imp_pre_vals = [x for x in peers["pre_p75"]["impresa"][2:5] if x is not None and x > 0]
    p75_imp_pre_avg = (sum(p75_imp_pre_vals) / len(p75_imp_pre_vals)) if p75_imp_pre_vals else 0.0
    lead_imp_pre3 = safe_float(((peers.get("leader_pre") or {}).get("impresa") or [0.0] * 6)[3], 0.0)
    imp_competitivo = (
        (p75_imp_pre_avg <= 0.005 or our_imp_pre_avg >= p75_imp_pre_avg * 0.90)
        and (lead_imp_pre3 <= 0.008 or listino["impresa"]["prelievo"][3] >= lead_imp_pre3 * 0.80)
    )

    # Verifica competitivita' reale contro il LEADER (es. cer_03) sul lato target!
    lead_ni_pre = (peers.get("leader_pre") or {}).get("non_impresa", [0.0] * 6)
    lead_ni_imm = (peers.get("leader_imm") or {}).get("non_impresa", [0.0] * 6)
    lead_pre3 = safe_float(lead_ni_pre[3], 0.0)
    our_pre3 = safe_float(listino["non_impresa"]["prelievo"][3], 0.0)
    lead_imm_avg = sum(safe_float(lead_ni_imm[i], 0.0) for i in (2, 3, 4, 5)) / 4.0
    our_imm_avg = sum(safe_float(listino["non_impresa"]["immissione"][i], 0.0) for i in (2, 3, 4, 5)) / 4.0

    comp_vs_lead_pre = (our_pre3 / lead_pre3) if lead_pre3 > 0.010 else 1.2
    comp_vs_lead_imm = (our_imm_avg / lead_imm_avg) if lead_imm_avg > 0.015 else 1.2

    max_offerte = lim["max_offerte"]
    bonus_max = lim["bonus_max_eur"]
    max_contatti = lim["max_contatti"]
    puntata_min = lim["puntata_min_eur"]
    puntata_max = lim["puntata_max_eur"]
    tipi_ammessi = lim["tipi_candidato"]

    # --- 1. OFFERTE DIRETTE (slot riservati >= 65% ai LIBERI + pesi trimestrali/Gemini!) ---
    offerte: list[dict] = []
    candidati = ((obs.get("market") or {}).get("candidates") or []) if isinstance(obs.get("market"), dict) else []
    valid_cands = [c for c in candidati if isinstance(c, dict) and isinstance(c.get("id"), str)]
    free_cands = [c for c in valid_cands if c.get("cer_attuale") is None]
    taken_cands = [c for c in valid_cands if c.get("cer_attuale") is not None]

    scored_free = sorted(
        ((_punteggio_candidato(c, profilo, imp_safe, imp_competitivo, imp_brake, t_info=ti, offer_weights=offer_weights, sh_annuo_proj=sh_annuo_proj), c) for c in free_cands),
        key=lambda pair: -pair[0],
    )
    scored_taken = sorted(
        ((_punteggio_candidato(c, profilo, imp_safe, imp_competitivo, imp_brake, t_info=ti, offer_weights=offer_weights, sh_annuo_proj=sh_annuo_proj), c) for c in taken_cands),
        key=lambda pair: -pair[0],
    )

    bonus_free_q = min(bonus_max, _param_trimestrale(ti, "bonus_free_cap", 22.0))
    bonus_taken_q = min(bonus_max, _param_trimestrale(ti, "bonus_taken_cap", 40.0))
    solo_liberi_autofin = (ti["q"] == 4 and not ti["in_transizione"]) or (fase == "fase3_raccolta") or (cassa_netta < 250.0)

    if solo_liberi_autofin:
        n_target_off = min(max_offerte, 10)
        n_free_quota = n_target_off
        budget_off = min(200.0, n_target_off * 20.0)
        bonus_cap_free = min(bonus_max, 20.0)
        bonus_cap_taken = 0.0
    elif ti["q"] == 1:
        n_target_off = min(max_offerte, int(round(13 * mod_off_gate)))
        n_free_quota = max(8, int(round(n_target_off * 0.68)))
        budget_off = clamp(max(240.0, cassa_netta * 0.18) * mod_off_gate, 220.0, 560.0)
        bonus_cap_free = bonus_free_q
        bonus_cap_taken = bonus_taken_q
    elif ti["q"] == 2:
        # Q2: 65-75% slot ai LIBERI (16-22 EUR autofinanziati) + 85-90% consumatori puri (kwp == 0)!
        n_target_off = min(max_offerte, int(round(14 * mod_off_gate)))
        n_free_quota = max(9, int(round(n_target_off * 0.72)))
        budget_off = clamp(max(220.0, cassa_netta * 0.14) * mod_off_gate, 200.0, 460.0)
        bonus_cap_free = bonus_free_q
        bonus_cap_taken = bonus_taken_q
    elif ti["q"] == 3:
        # Q3: priorita' 75-85% ai LIBERI autofinanziati (16-22 EUR), taglio bonus presi da altre CER a fine Q3!
        n_target_off = min(max_offerte, int(round(11 * mod_off_gate)))
        n_free_quota = max(8, int(round(n_target_off * 0.80)))
        budget_off = clamp(max(175.0, cassa_netta * 0.10) * mod_off_gate, 160.0, 320.0)
        bonus_cap_free = min(bonus_free_q, 22.0)
        if turni_rimasti <= 6 or ti["frac_in_q"] >= 0.80:
            bonus_cap_taken = 0.0
        else:
            bonus_cap_taken = min(bonus_taken_q, 28.0)
    else:
        n_target_off = min(max_offerte, int(round(10 * mod_off_gate)))
        n_free_quota = max(7, int(round(n_target_off * 0.70)))
        budget_off = clamp(max(160.0, cassa_netta * 0.11) * mod_off_gate, 160.0, 380.0)
        bonus_cap_free = bonus_free_q
        bonus_cap_taken = bonus_taken_q

    time_factor = clamp(turni_rimasti / max(1.0, n_ticks * 0.70), 0.50, 1.0)
    spesa_off = 0.0
    visti_id: set[str] = set()
    q2_surplus_slots = (
        ti["q"] == 2
        and (
            safe_float(profilo.get("bilancio_strutturale"), 1.15) > 1.10
            or safe_float(profilo.get("eff_day_ratio"), 1.1) > 1.25
        )
    )
    max_non_cons_q2 = max(1, int(round(n_target_off * 0.15)))
    n_non_cons_off = 0

    def _ammesso_q2(cand: dict) -> bool:
        if not q2_surplus_slots:
            return True
        kwp_c = max(0.0, safe_float(cand.get("kwp"), 0.0))
        tp_c = str(cand.get("type") or "").strip().lower()
        is_pure_cons = (kwp_c < 0.5) and ("prosumer" not in tp_c) and ("produttore" not in tp_c)
        if is_pure_cons:
            return True
        return n_non_cons_off < max_non_cons_q2

    def _registra_tipo_off(cand: dict) -> None:
        nonlocal n_non_cons_off
        kwp_c = max(0.0, safe_float(cand.get("kwp"), 0.0))
        tp_c = str(cand.get("type") or "").strip().lower()
        if not ((kwp_c < 0.5) and ("prosumer" not in tp_c) and ("produttore" not in tp_c)):
            n_non_cons_off += 1

    # Passo 1A: Riempi prima gli slot riservati ai candidati LIBERI (16-22 EUR -> quasi costo zero!)
    min_score_free = 2.0 if solo_liberi_autofin else 2.5
    for score, cand in scored_free:
        if len(offerte) >= n_free_quota:
            break
        if score < min_score_free:
            break
        cid = cand["id"]
        if cid in visti_id or not _ammesso_q2(cand):
            continue
        bonus = clamp(15.0 + score * 0.45, 16.0, bonus_cap_free)
        if spesa_off + bonus > budget_off:
            break
        offerte.append({"candidate_id": cid, "bonus_eur": r2(bonus)})
        visti_id.add(cid)
        _registra_tipo_off(cand)
        spesa_off += bonus

    # Passo 1B: Slot residui (<= 20-35%) a candidati di altre CER SOLO se cassa >= 250 EUR, bonus_cap_taken > 0 e non Fase 3
    if not solo_liberi_autofin and bonus_cap_taken >= 15.0 and len(offerte) < n_target_off:
        for score, cand in scored_taken:
            if len(offerte) >= n_target_off:
                break
            if score < 5.0:
                break
            cid = cand["id"]
            if cid in visti_id or not _ammesso_q2(cand):
                continue
            tipo = str(cand.get("type") or "").strip().lower()
            is_grande_imp = tipo in ("piccola_industria", "pmi_consumatrice", "pmi_prosumer")
            cap_cand = min(bonus_cap_taken, 26.0) if (is_grande_imp and not imp_competitivo) else bonus_cap_taken
            bonus = clamp(score * 2.1 * time_factor, 18.0, cap_cand)
            if spesa_off + bonus > budget_off:
                break
            offerte.append({"candidate_id": cid, "bonus_eur": r2(bonus)})
            visti_id.add(cid)
            _registra_tipo_off(cand)
            spesa_off += bonus

    # Se ci sono ancora slot liberi e altri candidati LIBERI validi, prendili!
    if len(offerte) < n_target_off:
        for score, cand in scored_free:
            if len(offerte) >= n_target_off:
                break
            if score < min_score_free:
                break
            cid = cand["id"]
            if cid in visti_id or not _ammesso_q2(cand):
                continue
            bonus = clamp(15.0 + score * 0.45, 16.0, bonus_cap_free)
            if spesa_off + bonus > budget_off:
                break
            offerte.append({"candidate_id": cid, "bonus_eur": r2(bonus)})
            visti_id.add(cid)
            _registra_tipo_off(cand)
            spesa_off += bonus

    # --- 2. CAMPAGNE MIRATE TRIMESTRALI (Q1: PMI consumatrici + PMI prosumer + famiglie prosumer!) ---
    camp_hi = _param_trimestrale(ti, "camp_budget_hi", 100.0)
    camp_lo = _param_trimestrale(ti, "camp_budget_lo", 50.0)
    camp_n_q = int(round(_param_trimestrale(ti, "camp_n_tipi", 2.0)))
    camp_comp_min = _param_trimestrale(ti, "camp_comp_min", 0.78)

    if camp_hi < 20.0 or camp_n_q <= 0 or fase == "fase3_raccolta" or cassa_netta < 420.0:
        return offerte, []

    bisogno_cons = clamp(safe_float(profilo.get("bisogno_consumo"), 0.55), 0.0, 1.0)
    bisogno_gen = 1.0 - bisogno_cons
    servono_consumatori = bisogno_cons >= 0.58
    servono_generatori = bisogno_gen >= 0.58

    # Verifica competitivita' reale contro il leader sul lato pubblicizzato
    if ti["q"] == 1:
        comp_lato = max(comp_vs_lead_imm, comp_vs_lead_pre)
    elif ti["q"] == 2:
        # In Q2 le campagne sono solo sui consumatori -> gate obbligatorio su prelievo[12-16] vs leader!
        comp_lato = comp_vs_lead_pre
    elif ti["q"] == 3:
        comp_lato = comp_vs_lead_pre
    else:
        comp_lato = comp_vs_lead_imm if servono_generatori else comp_vs_lead_pre
    if comp_lato < camp_comp_min:
        return offerte, []

    campagne: list[dict] = []
    budget_camp = (camp_hi if cassa_netta > 1300.0 else camp_lo) * mod_cmp_gate
    n_tipi = max(1, camp_n_q)

    if ti["q"] == 2:
        budget_camp = clamp(budget_camp, 110.0, 250.0)
        if comp_lato < 0.90:
            # Gate Q2: sotto il 90% del leader taglia la spesa campagne del 65%!
            budget_camp *= 0.35
            n_tipi = min(n_tipi, 2)
    elif ti["q"] == 3:
        # Q3 Decalage progressivo del budget campagne su frac_in_q (Luglio -> Agosto -40% -> Settembre 0 EUR!)
        frac_q3 = clamp(safe_float(ti.get("frac_in_q"), 0.0), 0.0, 1.0)
        regime_q3 = str(gt.get("regime") or "CONSOLIDAMENTO_OTTIMALE")
        if frac_q3 >= 0.70:
            if regime_q3 == "RECUPERO_CRESCITA" and comp_lato >= 0.85:
                budget_camp = min(budget_camp * 0.45, 45.0)
                n_tipi = 1
            else:
                return offerte, []
        elif frac_q3 >= 0.40:
            if comp_lato < 0.85:
                return offerte, []
            # Calo lineare fino a -40% a meta' Q3, max 1 tipo!
            decal = 1.0 - 0.40 * clamp((frac_q3 - 0.40) / 0.30, 0.0, 1.0)
            budget_camp *= decal
            n_tipi = 1
        else:
            # Inizio Q3 (Luglio): max 2 tipi (famiglia_consumatrice + pmi_consumatrice se imp_safe & sh_ann < 0.50)
            if comp_lato < 0.88:
                budget_camp *= 0.55
            n_tipi = 2 if (imp_safe and sh_annuo_proj < 0.50) else 1
    elif comp_lato < 0.88:
        budget_camp *= 0.45
        n_tipi = min(n_tipi, 2 if ti["q"] == 1 else 1)

    if tipi_ammessi and budget_camp >= max(puntata_min * 10, 25.0):
        def _priorita_tipo(tipo: str) -> float:
            t = tipo.lower()
            is_imp_t = any(k in t for k in ("pmi", "industr", "produttore"))
            mult_leg = imp_brake if (is_imp_t and (not imp_safe or imp_brake < 0.99)) else 1.0
            # Q1 (Inverno / Avvio): priorita' specifica a PMI consumatrici, PMI prosumer e famiglie prosumer!
            if ti["q"] == 1:
                q1_prio = {
                    "pmi_consumatrice": 11.2 * mult_leg,
                    "pmi_prosumer": 10.4 * mult_leg,
                    "famiglia_prosumer": 10.0,
                    "famiglia_consumatrice": 8.6,
                    "piccola_industria": (8.8 if imp_competitivo else 4.5) * mult_leg,
                    "produttore_immissione_totale": 2.0 * mult_leg,
                }
                return q1_prio.get(t, 1.0)
            # Q2 (Primavera / Consumatori Diurni): campagne ESCLUSIVAMENTE su pmi_consumatrice e famiglia_consumatrice!
            if ti["q"] == 2:
                if t == "pmi_consumatrice":
                    return 11.2 * mult_leg
                if t == "famiglia_consumatrice":
                    return 10.6
                return -5.0
            # Q3 (Estate): famiglia_consumatrice sempre #1; pmi_consumatrice solo se imp_safe e sh_annuo_proj < 0.50!
            if ti["q"] == 3:
                if t == "famiglia_consumatrice":
                    return 11.4
                if t == "pmi_consumatrice" and imp_safe and sh_annuo_proj < 0.50:
                    return 10.2 * mult_leg
                return -5.0
            if servono_consumatori:
                if t == "pmi_consumatrice":
                    return 10.5 * mult_leg
                if t == "famiglia_consumatrice":
                    return 10.2
                if t == "piccola_industria":
                    return (9.0 if imp_competitivo else 4.5) * mult_leg
                return -5.0
            if servono_generatori:
                if t == "famiglia_prosumer":
                    return 10.0
                if t == "pmi_prosumer":
                    return 9.5 * mult_leg
                if "produttore" in t:
                    return 7.5 * mult_leg
                return 1.0
            if t == "pmi_consumatrice":
                return 10.0 * mult_leg
            if t == "famiglia_consumatrice":
                return 9.6
            if t == "famiglia_prosumer":
                return 9.2
            if t == "pmi_prosumer":
                return 8.5 * mult_leg
            if t == "piccola_industria":
                return (8.0 if imp_competitivo else 4.0) * mult_leg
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
    t_info: dict | None = None,
    gate: dict | None = None,
) -> float:
    """Gestione Fondo Sociale trimestrale con Boost Reputazione Iniziale (Turni 1-3) + Scudo Cassa:
      - Se cassa_netta < 200 EUR o debito > 0: SOLO minimo legale proiettato (5.5%)!
      - ACCANTONA SEMPRE prima buco_op * 1.25 + buffer_premi prima di versare sociale extra.
      - Q1 (Turni 1, 2, 3): boost sociale dedicato per affermare subito reputazione_sociale alta!
      - Q2-Q4: quota trimestrale sfumata sui confini modulata dall'Adaptive Gate."""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    tick = max(0, safe_int(obs.get("tick"), 0))
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 15))
    fase, prog = fase_manche(obs)
    ti = t_info if isinstance(t_info, dict) else trimestre_e_transizione(obs)
    gt = gate if isinstance(gate, dict) else {}
    mod_soc_gate = clamp(safe_float(gt.get("mod_sociale"), 1.0), 0.55, 1.20)
    quota_q = _param_trimestrale(ti, "social_quota_base", 0.16)

    inc_maturato = max(0.0, safe_float(ytd.get("incentivo_maturato"), 0.0))
    sociale_versato = max(0.0, safe_float(ytd.get("sociale"), 0.0))
    minimo_legale = calcola_minimo_sociale_proiettato(obs)

    buco_op = max(0.0, safe_float((flusso_op or {}).get("buco_operativo_atteso_eur"), 0.0))
    premi_att = max(0.0, safe_float((flusso_op or {}).get("premi_attesi_eur"), 0.0))
    buffer_premi = min(2500.0, premi_att * 0.15)
    cassa_disp = cassa_netta - spesa_campagne - buco_op * 1.25 - buffer_premi

    # Blocco assoluto: con cassa < 200 EUR o debito > 0 versa ESCLUSIVAMENTE il minimo legale!
    if cassa_netta < 200.0 or debito > 0.0 or cassa_disp <= 300.0:
        return minimo_legale

    # Q1 — Boost iniziale di Reputazione Sociale nei primissimi turni (tick 1, 2, 3)!
    if ti["q"] == 1:
        target_q1 = max(minimo_legale, quota_q * mod_soc_gate * inc_maturato - sociale_versato)
        if 1 <= tick <= 3 and cassa_disp > 950.0 and sociale_versato < 340.0:
            # Boost mirato: ~85-115 EUR/turno nei turni 1, 2, 3 -> reputazione sociale alta da subito!
            burst = clamp((330.0 - sociale_versato) / max(1, 4 - tick), 75.0, 120.0)
            target_q1 = max(target_q1, burst)
        return r2(min(target_q1, max(minimo_legale, (cassa_disp - 400.0) * 0.28)))

    # Q2 — Sociale moderato (leva reputazione 8-12% extra turno SOLO con cassa > 400 EUR e flusso positivo!)
    if ti["q"] == 2 and fase != "fase3_raccolta":
        if cassa_netta <= 400.0 or cassa_disp <= 450.0:
            return minimo_legale
        acconto_att = max(0.0, safe_float((flusso_op or {}).get("acconto_atteso_eur"), 0.0))
        inc_att_turno = acconto_att / 0.80 if acconto_att > 0.0 else (inc_maturato / max(1, tick))
        extra_turno = inc_att_turno * clamp(0.10 * mod_soc_gate, 0.08, 0.12)
        quota_q2 = clamp(quota_q * mod_soc_gate + 0.02 * ti["frac_in_q"], 0.08, 0.16)
        desiderato_ytd = max(minimo_legale, quota_q2 * inc_maturato - sociale_versato)
        desiderato = max(minimo_legale, min(desiderato_ytd, minimo_legale + extra_turno))
        tetto_cassa = max(minimo_legale, (cassa_disp - 400.0) * 0.28)
        return r2(max(minimo_legale, min(desiderato, tetto_cassa)))

    # Q3 — Fondo Sociale ADATTIVO alla cassa per accumulare polmone Q4 senza perdere reputazione sociale:
    #   * cassa_disp < 2500 EUR -> 14-16% (priorita' polmone cassa per Q4 e difesa anti-churn)
    #   * cassa_disp >= 2500 EUR -> sale progressivamente a 18-22% (tiene alta reputazione + 25% Sociale!)
    if ti["q"] == 3 and fase != "fase3_raccolta":
        if cassa_disp < 900.0:
            return minimo_legale
        if cassa_disp < 2500.0:
            quota = clamp(0.145 * mod_soc_gate + 0.015 * ti["frac_in_q"], 0.13, 0.17)
            riserva_q3 = 1200.0
            f_cassa = 0.28
        else:
            w_surp_cassa = clamp((cassa_disp - 2500.0) / 2500.0, 0.0, 1.0)
            quota = clamp((0.18 + 0.04 * w_surp_cassa) * mod_soc_gate, 0.16, 0.23)
            riserva_q3 = 1800.0
            f_cassa = 0.35
        desiderato = max(minimo_legale, quota * inc_maturato - sociale_versato)
        tetto_cassa = max(minimo_legale, max(0.0, cassa_disp - riserva_q3) * f_cassa)
        return r2(max(minimo_legale, min(desiderato, tetto_cassa)))

    # Q4 / Fase 3: arbitraggio prudente AL NETTO del buco operativo invernale!
    quota = clamp((quota_q + 0.04 * ti["frac_in_q"]) * mod_soc_gate, 0.14, 0.30)
    desiderato = max(minimo_legale, quota * inc_maturato - sociale_versato)
    riserva_cassa = 1400.0 if tick < n_ticks - 1 else 1000.0
    if tick == n_ticks - 1 and cassa_disp > riserva_cassa + 1200.0:
        desiderato = max(desiderato, (cassa_disp - riserva_cassa) * 0.48)

    tetto_immediato = max(minimo_legale, max(0.0, cassa_disp - riserva_cassa) * 0.40)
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
    t_info = trimestre_e_transizione(obs)

    profilo = analizza_profilo_cer(obs, update_forecast_state=True)
    peers = analizza_competitor(obs, lim, update_history=True)
    gate = valuta_trimestre(obs, profilo, peers, cassa_netta, flusso_op=None, update_state=True)

    listino, permanenza = calcola_listino_e_permanenza(
        obs, profilo, peers, lim, cassa_netta, margine_fido, tariffa, t_info=t_info, gate=gate
    )
    offerte, campagne = calcola_offerte_e_campagne(
        obs, profilo, peers, listino, lim, cassa_netta, margine_fido, t_info=t_info, gate=gate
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
