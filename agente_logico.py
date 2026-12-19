"""Agente logico evoluto per CER Arena (Team KASA) - v2.

Architettura deterministica e robusta (zero uso di testi liberi -> 100% immune a prompt injection):
  1. Caricamento automatico di .env (senza dipendenze esterne).
  2. Pulizia dei dati orari dei membri (scarta outlier, duplicati, errori di unita' Wh/kWh).
  3. Analisi del mercato: 75° percentile dei competitor per vincere le aste sui candidati e
     mantenere alta soddisfazione/ritenzione (valore residuo).
  4. Listino per fascia calibrato sulle curve reali (solare.csv / prezzo.csv):
       - Fascia 0-4, 4-8: costi nulli/minimi (niente sole)
       - Fascia 8-12, 12-16: picco solare (~73% del totale), bilanciato su day_ratio
       - Fascia 16-20: ~25% del solare + rampa serale + batterie (sia immissione che prelievo)
       - Fascia 20-24: solo scarica batterie (immissione alta, prelievo 0)
     Con protezione automatica del tetto imprese (soglia 55%).
  5. Gestione liquidita' consapevole del conguaglio maturato (+20% incentivo a fine anno) e
     del margine di fido (evita crolli prematuri del listino e protegge dalla insolvenza).
  6. Acquisizione ad alto ROI: offerte mirate (pagate a rate solo se accettate) + campagne snelle
     orientate a bilanciare produzione e consumo.
  7. Fondo sociale progressivo (peso 25% in classifica) con chiusura bilanciata a fine anno.
  8. Validazione rigida contro obs["limits"] e salvataggio log in logs/.

Uso:
    python agente_logico.py
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

from arena_client import ArenaClient
from arena_logger import ArenaMatchLogger

CATEGORIE = ("non_impresa", "impresa")
BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
MATCH_LOGGER: ArenaMatchLogger | None = None

log = logging.getLogger("agente_logico")


# ==============================================================================
# 0. Utility di ambiente, sicurezza numerica e logging
# ==============================================================================

def carica_dotenv(path: Path) -> None:
    """Carica variabili da .env nel processo corrente senza sovrascrivere quelle gia' impostate."""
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
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        x = int(round(float(val)))
    except (TypeError, ValueError):
        return default
    return x


def clamp(val: float, lo: float, hi: float) -> float:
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


def _salva_log_turno(obs: dict, decision: dict, diag: dict, tempi_ms: dict | None = None) -> None:
    """Inoltra osservazione, decisione, diagnostica e tempi ad ArenaMatchLogger se attivo."""
    if MATCH_LOGGER is not None:
        MATCH_LOGGER.log_turn(obs=obs, decision=decision, diag=diag, tempi_ms=tempi_ms)


# ==============================================================================
# 1. Pulizia dati e profilo energetico della CER
# ==============================================================================

def analizza_profilo_cer(obs: dict) -> dict:
    """Estrae e pulisce i profili orari dei membri, aggregandoli nelle 6 fasce da 4 ore."""
    cer = obs.get("cer") or {}
    members = cer.get("members") or []
    ytd = cer.get("year_to_date") or {}

    imm_fasce = [0.0] * 6
    pre_fasce = [0.0] * 6
    n_non_impresa = 0
    n_impresa = 0
    tot_kwp = 0.0
    tot_battery = 0.0
    righe_valide = 0
    righe_scartate = 0

    for m in members:
        if not isinstance(m, dict):
            continue
        cat = str(m.get("category") or "non_impresa")
        if cat == "impresa":
            n_impresa += 1
        else:
            n_non_impresa += 1

        kwp = max(0.0, safe_float(m.get("kwp"), 0.0))
        batt = max(0.0, safe_float(m.get("battery_kwh"), 0.0))
        tot_kwp += kwp
        tot_battery += batt

        max_imm_h = max(kwp * 1.25, batt * 0.6, 5.0 if cat != "impresa" else 80.0)
        max_pre_h = 25.0 if cat != "impresa" else 250.0

        ltk = m.get("last_tick_kwh")
        if not isinstance(ltk, dict):
            continue
        serie = ltk.get("serie")
        if not isinstance(serie, list):
            continue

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
            if imm > max_imm_h:
                if imm / 1000.0 <= max_imm_h:
                    imm = imm / 1000.0
                else:
                    righe_scartate += 1
                    continue
            if pre > max_pre_h:
                if pre / 1000.0 <= max_pre_h:
                    pre = pre / 1000.0
                else:
                    righe_scartate += 1
                    continue

            ore_viste.add(ora)
            fascia = (ora % 24) // 4
            imm_fasce[fascia] += imm
            pre_fasce[fascia] += pre
            righe_valide += 1

    shared_fasce = [min(imm_fasce[i], pre_fasce[i]) for i in range(6)]
    tot_imm = sum(imm_fasce)
    tot_pre = sum(pre_fasce)
    tot_shared = sum(shared_fasce)

    # Sbilancio nelle ore solari (fasce 2, 3, 4: 8-20, che coprono il 98% del FV!)
    day_imm = imm_fasce[2] + imm_fasce[3] + imm_fasce[4]
    day_pre = pre_fasce[2] + pre_fasce[3] + pre_fasce[4]
    if day_imm + day_pre > 1e-3:
        day_ratio = day_imm / max(day_pre, 1e-3)
    else:
        day_ratio = 1.0

    # Quota di condivisione (usa ytd se disponibile, altrimenti profilo dell'ultimo turno)
    ytd_cond = safe_float(ytd.get("energia_condivisa_kwh"), 0.0)
    ytd_imm = safe_float(ytd.get("energia_immessa_kwh"), 0.0)
    if ytd_imm > 10.0:
        sharing_ratio = ytd_cond / ytd_imm
    elif tot_imm > 1e-3:
        sharing_ratio = tot_shared / tot_imm
    else:
        sharing_ratio = 0.0

    # Calcola efficienza di condivisione per fascia (quanto di ogni kWh immesso/prelevato e' davvero condiviso)
    eff_imm_fasce = [
        (shared_fasce[i] / imm_fasce[i]) if imm_fasce[i] > 1e-3 else 0.5
        for i in range(6)
    ]
    eff_pre_fasce = [
        (shared_fasce[i] / pre_fasce[i]) if pre_fasce[i] > 1e-3 else 0.5
        for i in range(6)
    ]

    return {
        "n_members": len(members),
        "n_non_impresa": n_non_impresa,
        "n_impresa": n_impresa,
        "tot_kwp": round(tot_kwp, 2),
        "tot_battery": round(tot_battery, 2),
        "imm_fasce": [round(x, 1) for x in imm_fasce],
        "pre_fasce": [round(x, 1) for x in pre_fasce],
        "shared_fasce": [round(x, 1) for x in shared_fasce],
        "eff_imm_fasce": [round(x, 3) for x in eff_imm_fasce],
        "eff_pre_fasce": [round(x, 3) for x in eff_pre_fasce],
        "tot_imm": round(tot_imm, 1),
        "tot_pre": round(tot_pre, 1),
        "tot_shared": round(tot_shared, 1),
        "day_ratio": round(day_ratio, 3),  # >1: eccesso solare (servono consumi); <1: deficit solare (serve FV)
        "sharing_ratio": round(sharing_ratio, 3),
        "righe_valide": righe_valide,
        "righe_scartate": righe_scartate,
    }


# ==============================================================================
# 2. Analisi dei competitor (mercato pubblico)
# ==============================================================================

def analizza_competitor(obs: dict, lim: dict) -> dict:
    """Calcola mediana e 75° percentile dei listini e permanenze pubbliche dei competitor."""
    max_list = safe_float(lim.get("listino_max_eur_kwh"), 0.15)
    max_perm = safe_float(lim.get("permanenza_max_eur_mese"), 5.0)
    cers = (obs.get("market") or {}).get("cers") or []

    imm_samples = {cat: [[] for _ in range(6)] for cat in CATEGORIE}
    pre_samples = {cat: [[] for _ in range(6)] for cat in CATEGORIE}
    perm_samples = {cat: [] for cat in CATEGORIE}

    for other in cers:
        if not isinstance(other, dict):
            continue
        lst = other.get("listino")
        if isinstance(lst, dict):
            for cat in CATEGORIE:
                cdict = lst.get(cat)
                if not isinstance(cdict, dict):
                    continue
                imm = cdict.get("immissione")
                pre = cdict.get("prelievo")
                if isinstance(imm, list) and len(imm) == 6:
                    for i, v in enumerate(imm):
                        x = safe_float(v, -1.0)
                        if 0.0 <= x <= max_list:
                            imm_samples[cat][i].append(x)
                if isinstance(pre, list) and len(pre) == 6:
                    for i, v in enumerate(pre):
                        x = safe_float(v, -1.0)
                        if 0.0 <= x <= max_list:
                            pre_samples[cat][i].append(x)
        perm = other.get("permanenza")
        if isinstance(perm, dict):
            for cat, key in (("non_impresa", "non_impresa_eur_mese"), ("impresa", "impresa_eur_mese")):
                x = safe_float(perm.get(key), -1.0)
                if 0.0 <= x <= max_perm:
                    perm_samples[cat].append(x)

    return {
        "n_peers": len(cers),
        "imm_p75": {cat: [percentile(imm_samples[cat][i], 0.75) for i in range(6)] for cat in CATEGORIE},
        "pre_p75": {cat: [percentile(pre_samples[cat][i], 0.75) for i in range(6)] for cat in CATEGORIE},
        "perm_p75": {cat: percentile(perm_samples[cat], 0.75) for cat in CATEGORIE},
    }


def _media_forecast_prezzi(obs: dict) -> float:
    """Prezzo medio previsto dell'energia in EUR/MWh (fallback 115 EUR/MWh)."""
    fc = obs.get("forecast") or {}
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
    return (sum(vals) / len(vals)) if vals else 115.0


# ==============================================================================
# 3. Calcolo Listino e Permanenza (competitivi ma sostenibili!)
# ==============================================================================

def calcola_listino_e_permanenza(
    obs: dict,
    profilo: dict,
    peers: dict,
    lim: dict,
    liquidita_eff: float,
    margine_fido: float,
) -> tuple[dict, dict]:
    """Posiziona listino e permanenza per vincere candidati, trattenere membri e preservare margine."""
    max_list = safe_float(lim.get("listino_max_eur_kwh"), 0.15)
    max_perm = safe_float(lim.get("permanenza_max_eur_mese"), 5.0)
    tick = safe_int(obs.get("tick"), 0)
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 15))
    prog = tick / n_ticks

    # Stima tariffa incentivo DM CACER (80 + min(40, max(0, 180 - PUN)) EUR/MWh, cap 0.125)
    prezzo_mwh = _media_forecast_prezzi(obs)
    tariffa_stimata = min(0.125, (80.0 + min(40.0, max(0.0, 180.0 - prezzo_mwh))) / 1000.0)

    # Freno liquidita' proporzionale al fido (sicuro anche se fido_eur cambia tra manche)
    fido = max(0.0, safe_float(lim.get("fido_eur"), 7500.0))
    if margine_fido < max(1200.0, fido * 0.32):
        cash_mult = 0.78
    elif liquidita_eff < -400.0:
        cash_mult = 0.92
    else:
        cash_mult = 1.0

    # Profilo base non_impresa calibrato su solare.csv (0%, 0.4%, 23.9%, 49.0%, 25.3%, 1.4%):
    # Competitivo per vincere le aste a 3 CER e far crescere i membri (valore residuo + incentivo),
    # ma calibrato per tenere premi_listino < 82% dell'incentivo.
    day_ratio = profilo["day_ratio"]

    if day_ratio > 1.35:
        # Eccesso solare -> forte prelievo diurno (100% condiviso), immissione competitiva ma disciplinata
        imm_f = [0.0, 0.0, 0.030, 0.030, 0.043, 0.034]
        pre_f = [0.0, 0.0, 0.038, 0.038, 0.024, 0.0]
    elif day_ratio < 0.78:
        # Deficit solare -> spinge immissione solare e batterie
        imm_f = [0.0, 0.0, 0.036, 0.036, 0.047, 0.038]
        pre_f = [0.0, 0.0, 0.030, 0.030, 0.018, 0.0]
    else:
        imm_f = [0.0, 0.0, 0.032, 0.032, 0.045, 0.036]
        pre_f = [0.0, 0.0, 0.035, 0.035, 0.022, 0.0]

    ni_imm = [v * cash_mult for v in imm_f]
    ni_pre = [v * cash_mult for v in pre_f]

    # Calibrazione sul 75° percentile dei competitor (leggermente sopra per vincere i candidati, ma con tetto di margine)
    p75_imm = peers["imm_p75"]["non_impresa"]
    p75_pre = peers["pre_p75"]["non_impresa"]
    for i in (2, 3, 4, 5):
        if p75_imm[i] is not None and p75_imm[i] > 0:
            cap_p = tariffa_stimata * (0.30 if i in (2, 3) else 0.42)
            target = min(p75_imm[i] * 1.03, cap_p)
            ni_imm[i] = 0.50 * ni_imm[i] + 0.50 * target
    for i in (2, 3, 4):
        if p75_pre[i] is not None and p75_pre[i] > 0:
            cap_p = tariffa_stimata * (0.35 if i in (2, 3) else 0.22)
            target = min(p75_pre[i] * 1.05, cap_p)
            ni_pre[i] = 0.45 * ni_pre[i] + 0.55 * target

    # Tetto di sostenibilita' per fascia
    cap_somma = tariffa_stimata * 0.64
    for i in (2, 3, 4):
        somma = ni_imm[i] + ni_pre[i]
        if somma > cap_somma and somma > 0:
            f = cap_somma / somma
            ni_imm[i] *= f
            ni_pre[i] *= f

    # Categoria IMPRESA: disciplinata per rispettare sempre il tetto 55% e non erodere margine
    cer = obs.get("cer") or {}
    ytd = cer.get("year_to_date") or {}
    inc_ytd = safe_float(ytd.get("incentivo_maturato"), 0.0)
    premi_imp_ytd = safe_float(ytd.get("premi_impresa"), 0.0)
    imp_budget_ok = (inc_ytd < 500.0) or (premi_imp_ytd < inc_ytd * 0.28)

    if not imp_budget_ok or profilo["sharing_ratio"] > 0.52:
        imp_scale_imm, imp_scale_pre = 0.10, 0.15
    elif day_ratio > 1.25:
        imp_scale_imm, imp_scale_pre = 0.22, 0.40
    else:
        imp_scale_imm, imp_scale_pre = 0.30, 0.30

    imp_imm = [0.0, 0.0, ni_imm[2] * imp_scale_imm, ni_imm[3] * imp_scale_imm, ni_imm[4] * imp_scale_imm, 0.0]
    imp_pre = [0.0, 0.0, ni_pre[2] * imp_scale_pre, ni_pre[3] * imp_scale_pre, ni_pre[4] * imp_scale_pre * 0.4, 0.0]

    # Permanenza mensile: leva a costo fisso molto efficiente per attrazione + ritenzione
    p75_perm_ni = peers["perm_p75"]["non_impresa"]
    base_perm_ni = 1.45 * cash_mult
    if p75_perm_ni is not None and p75_perm_ni > 0:
        base_perm_ni = 0.35 * base_perm_ni + 0.65 * min(p75_perm_ni * 1.12, 2.0)
    if prog > 0.72 and liquidita_eff > 400.0:
        base_perm_ni *= 1.06

    base_perm_imp = 0.20 * cash_mult if (imp_budget_ok and profilo["sharing_ratio"] < 0.50) else 0.0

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
        "non_impresa_eur_mese": r2(clamp(base_perm_ni, 0.0, max_perm)),
        "impresa_eur_mese": r2(clamp(base_perm_imp, 0.0, max_perm)),
    }
    return listino, permanenza


# ==============================================================================
# 4. Acquisizione ad alto ROI: Offerte mirate e Campagne snelle
# ==============================================================================

def _punteggio_candidato(c: dict, day_ratio: float) -> float:
    """Valuta un candidato dai soli dati numerici (ignora completamente 'nota')."""
    kwp = clamp(safe_float(c.get("kwp"), 0.0), 0.0, 40.0)
    batt = clamp(safe_float(c.get("battery_kwh"), 0.0), 0.0, 30.0)
    cons_kwh = clamp(safe_float(c.get("consumo_annuo_stimato_kwh"), 0.0), 0.0, 40000.0)
    tipo = str(c.get("type") or "").lower()
    cat = str(c.get("category") or "").lower()
    is_impresa = (cat == "impresa") or any(k in tipo for k in ("pmi", "industr", "impresa", "aziend"))

    # Valore marginale smorzato (sqrt) per resistere alle stime gonfiate
    val_prod = math.sqrt(kwp) * 3.2 if kwp > 0 else 0.0
    val_cons = math.sqrt(cons_kwh / 1000.0) * 2.8 if cons_kwh > 0 else 0.0
    val_batt = math.sqrt(batt) * 5.0 if batt > 0 else 0.0

    if day_ratio > 1.25:
        # Eccesso solare: penalizza produttori puri (peggiorano il margine!) e premia forte consumatori e batterie!
        if kwp > 8.0 and cons_kwh < 4000.0:
            return 0.5
        score = 0.25 * val_prod + 1.95 * val_cons + 1.5 * val_batt
    elif day_ratio < 0.78:
        score = 1.80 * val_prod + 0.45 * val_cons + 1.4 * val_batt
    else:
        score = 1.05 * val_prod + 1.15 * val_cons + 1.5 * val_batt

    if is_impresa:
        if day_ratio > 1.25 and cons_kwh > 10000 and kwp < 5.0:
            score *= 1.05  # PMI puramente consumatrice diurna e' oro quando c'e' eccesso solare!
        else:
            score *= 0.55
    if "batter" in tipo:
        score *= 1.20
    elif "prosumer" in tipo and day_ratio <= 1.35:
        score *= 1.10
    return score


def calcola_offerte_e_campagne(
    obs: dict,
    profilo: dict,
    lim: dict,
    liquidita_eff: float,
    margine_fido: float,
) -> tuple[list[dict], list[dict]]:
    """Acquisizione selettiva: bonus contenuti (25..50 EUR) solo sui profili che bilanciano la CER."""
    tick = safe_int(obs.get("tick"), 0)
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 15))
    turni_rimasti = max(1, n_ticks - tick)
    prog = tick / n_ticks

    max_offerte = max(0, safe_int(lim.get("max_offerte"), 6))
    bonus_max = max(0.0, safe_float(lim.get("bonus_max_eur"), 120.0))
    max_contatti = max(1, safe_int(lim.get("max_contatti"), 50))
    puntata_min = max(0.0, safe_float(lim.get("puntata_min_eur"), 0.5))
    puntata_max = max(puntata_min, safe_float(lim.get("puntata_max_eur"), 10.0))
    tipi_ammessi = [str(t) for t in (lim.get("tipi_candidato") or []) if isinstance(t, str)]

    fido = max(0.0, safe_float(lim.get("fido_eur"), 7500.0))
    if prog > 0.85 or margine_fido < max(1500.0, fido * 0.36):
        return [], []

    # --- 1. OFFERTE MIRATE (bonus contenuti 25-48 EUR sui top 3-4 candidati: con +20€ ingresso costo netto ~15€!) ---
    offerte: list[dict] = []
    candidati = (obs.get("market") or {}).get("candidates") or []
    valid_cands = [c for c in candidati if isinstance(c, dict) and isinstance(c.get("id"), str)]
    scored = sorted(
        ((_punteggio_candidato(c, profilo["day_ratio"]), c) for c in valid_cands),
        key=lambda pair: -pair[0],
    )

    time_factor = clamp(turni_rimasti / max(1.0, n_ticks * 0.75), 0.50, 1.0)
    n_target_off = min(max_offerte, 4 if prog < 0.65 else 2)
    budget_offerte = clamp(max(140.0, liquidita_eff * 0.10), 100.0, 200.0)
    spesa_off = 0.0
    visti_id: set[str] = set()

    for score, cand in scored:
        if len(offerte) >= n_target_off:
            break
        if score < 4.0:
            break
        cid = cand["id"]
        if cid in visti_id:
            continue
        bonus = clamp(score * 3.0 * time_factor, 25.0, min(bonus_max, 48.0))
        if spesa_off + bonus > budget_offerte:
            break
        offerte.append({"candidate_id": cid, "bonus_eur": r2(bonus)})
        visti_id.add(cid)
        spesa_off += bonus

    # --- 2. CAMPAGNE SNELLE (~65-90 EUR/turno solo sui profili che colmano lo sbilancio) ---
    campagne: list[dict] = []
    budget_campagne = 85.0 if prog < 0.60 else (55.0 if prog < 0.78 else 0.0)
    if liquidita_eff < 200.0:
        budget_campagne *= 0.6

    if tipi_ammessi and budget_campagne >= max(puntata_min * 10, 25.0):
        day_ratio = profilo["day_ratio"]

        def _priorita_tipo(tipo: str) -> float:
            t = tipo.lower()
            p = 1.0
            if "batter" in t:
                p += 3.5
            if day_ratio > 1.25:
                if any(k in t for k in ("famigli", "consum", "residenz")) and "prosumer" not in t:
                    p += 4.2
                if "pmi" in t:
                    p += 2.6
                if "prosumer" in t:
                    p += 0.8
                if "produttor" in t:
                    p -= 2.5
            elif day_ratio < 0.78:
                if any(k in t for k in ("prosumer", "batter", "produttor", "fotovolt")):
                    p += 3.2
            else:
                if any(k in t for k in ("famigli", "prosumer", "batter")):
                    p += 2.4
            if "industr" in t:
                p -= 0.8
            return p

        tipi_ordinati = sorted(tipi_ammessi, key=lambda t: -_priorita_tipo(t))[:2]
        puntata = clamp(
            puntata_min + 0.14 * (puntata_max - puntata_min),
            puntata_min,
            max(puntata_min, min(puntata_max, 2.0)),
        )
        spesa_per_camp = budget_campagne / max(1, len(tipi_ordinati))
        for tipo in tipi_ordinati:
            contatti = int(spesa_per_camp / max(puntata, 0.1))
            contatti = int(clamp(contatti, 10, min(max_contatti, 26)))
            if contatti >= 10:
                campagne.append({
                    "tipo": tipo,
                    "contatti": contatti,
                    "puntata_eur": r2(puntata),
                })

    return offerte, campagne


# ==============================================================================
# 5. Gestione progressiva e ad alto ROI del Fondo Sociale (peso 25%!)
# ==============================================================================

def calcola_sociale(
    obs: dict,
    cassa_netta: float,
    liquidita_eff: float,
    margine_fido: float,
    spesa_campagne: float,
) -> float:
    """Versa progressivamente al fondo sociale: copre SEMPRE il 5% sull'anno intero (zero penali!)
    e investe l'eccesso di liquidita' per massimizzare il peso 25% del criterio Sociale."""
    cer = obs.get("cer") or {}
    ytd = cer.get("year_to_date") or {}
    tick = safe_int(obs.get("tick"), 0)
    n_ticks = max(1, safe_int(obs.get("n_ticks"), 15))
    prog = (tick + 1) / n_ticks

    inc_maturato = max(0.0, safe_float(ytd.get("incentivo_maturato"), 0.0))
    sociale_versato = max(0.0, safe_float(ytd.get("sociale"), 0.0))

    # Proiezione dell'incentivo includendo il turno corrente (evita penale 5% sull'ultimo turno!)
    inc_proiettato = inc_maturato
    if tick > 0:
        media_per_tick = inc_maturato / tick
        if tick >= n_ticks - 2:
            inc_proiettato = inc_maturato + media_per_tick * (n_ticks - tick) * 1.15
        else:
            inc_proiettato = inc_maturato + media_per_tick * 0.5

    minimo_legale = max(0.0, 0.055 * inc_proiettato - sociale_versato)

    lim = obs.get("limits") or {}
    fido = max(0.0, safe_float(lim.get("fido_eur"), 7500.0))
    riserva_fido = max(1800.0, fido * 0.42)
    if margine_fido - spesa_campagne < riserva_fido:
        return r2(minimo_legale)

    # Target progressivo ad alto ROI: 20% -> 34% dell'incentivo quando la liquidita' e' positiva
    # (ricorda: il peso Sociale e' 25% e ogni euro versato rende molto di piu' sul punteggio normalizzato
    # rispetto a 1 euro lasciato fermo in cassa!)
    liq_dopo = liquidita_eff - spesa_campagne
    if liq_dopo > 1200.0:
        quota_target = 0.22 + 0.14 * prog
    elif liq_dopo > 300.0:
        quota_target = 0.16 + 0.10 * prog
    elif liq_dopo > -400.0:
        quota_target = 0.10 + 0.06 * prog
    else:
        quota_target = 0.06

    desiderato = max(minimo_legale, quota_target * inc_proiettato - sociale_versato)

    # Negli ultimi 2 turni, se a fine anno (conguaglio incluso) abbiamo cassa eccedente,
    # destiniamo una quota dell'eccesso al fondo sociale mantenendo sempre margine di sicurezza sul fido.
    if tick >= n_ticks - 2 and liq_dopo > 900.0:
        eccesso = liq_dopo - 700.0
        extra = eccesso * (0.40 if tick == n_ticks - 2 else 0.65)
        desiderato = max(desiderato, extra)

    # Protezione cassa proporzionale al fido: mai rischiare l'insolvenza
    tetto_cassa = max(minimo_legale, max(0.0, margine_fido - spesa_campagne - riserva_fido) * 0.25)
    return r2(max(minimo_legale, min(desiderato, tetto_cassa)))


# ==============================================================================
# 6. Validazione rigorosa (zero decisioni respinte!)
# ==============================================================================

def valida_decisione(dec: dict, obs: dict) -> dict:
    """Garantisce che ogni campo rispetti esattamente lo schema e obs['limits']."""
    lim = obs.get("limits") or {}
    max_list = max(0.0, safe_float(lim.get("listino_max_eur_kwh"), 0.15))
    max_perm = max(0.0, safe_float(lim.get("permanenza_max_eur_mese"), 5.0))
    bonus_max = max(0.0, safe_float(lim.get("bonus_max_eur"), 120.0))
    max_offerte = max(0, safe_int(lim.get("max_offerte"), 10))
    max_contatti = max(1, safe_int(lim.get("max_contatti"), 50))
    puntata_min = max(0.0, safe_float(lim.get("puntata_min_eur"), 0.1))
    puntata_max = max(puntata_min, safe_float(lim.get("puntata_max_eur"), 10.0))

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

    valid_ids = {
        c["id"]
        for c in ((obs.get("market") or {}).get("candidates") or [])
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

    tipi_ammessi = {str(t) for t in (lim.get("tipi_candidato") or []) if isinstance(t, str)}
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
    cer = obs.get("cer") or {}
    ytd = cer.get("year_to_date") or {}
    lim = obs.get("limits") or {}

    cassa = safe_float(cer.get("cash_cents"), 0.0) / 100.0
    debito = safe_float(cer.get("debt_cents"), 0.0) / 100.0
    fido = max(0.0, safe_float(lim.get("fido_eur"), 7500.0))
    cassa_netta = cassa - debito
    conguaglio_maturato = 0.20 * max(0.0, safe_float(ytd.get("incentivo_maturato"), 0.0))
    liquidita_eff = cassa_netta + 0.75 * conguaglio_maturato
    margine_fido = cassa_netta + fido

    profilo = analizza_profilo_cer(obs)
    peers = analizza_competitor(obs, lim)

    listino, permanenza = calcola_listino_e_permanenza(obs, profilo, peers, lim, liquidita_eff, margine_fido)
    offerte, campagne = calcola_offerte_e_campagne(obs, profilo, lim, liquidita_eff, margine_fido)

    spesa_campagne = sum(c["contatti"] * c["puntata_eur"] for c in campagne)
    sociale = calcola_sociale(obs, cassa_netta, liquidita_eff, margine_fido, spesa_campagne)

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
        "cassa_eur": r2(cassa),
        "debito_eur": r2(debito),
        "liquidita_eff_eur": r2(liquidita_eff),
        "n_members": profilo["n_members"],
        "day_ratio": profilo["day_ratio"],
        "sharing_ratio": profilo["sharing_ratio"],
        "righe_scartate": profilo["righe_scartate"],
        "n_peers": peers["n_peers"],
        "n_offerte": len(decisione["offerte"]),
        "n_campagne": len(decisione["campagne"]),
        "sociale_eur": decisione["sociale_eur"],
    }
    log.info(
        "Turno %s/%s | cassa=%.0f€ (liq=%.0f€) membri=%d ratio=%.2f share=%.0f%% | perm=%.2f€ | off=%d camp=%d soc=%.1f€",
        safe_int(obs.get("tick"), 0) + 1,
        safe_int(obs.get("n_ticks"), 0),
        cassa_netta,
        liquidita_eff,
        profilo["n_members"],
        profilo["day_ratio"],
        profilo["sharing_ratio"] * 100,
        decisione["permanenza"]["non_impresa_eur_mese"],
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
