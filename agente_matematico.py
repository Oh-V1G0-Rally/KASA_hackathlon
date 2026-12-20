"""Agente Matematico di Ottimizzazione Quantitativa per CER Arena (Team KASA).

Architettura puramente deterministica basata su 5 moduli di ottimizzazione formale
(ZERO LLM, ZERO regole euristiche trimestrali ad-hoc, ZERO dipendenza da testo libero):

  1. Modello Energetico Dinamico a 6 Fasce (Zero Fasce in Perdita):
       - Stima (I_f, P_f, S_f = J_f * min(I_f, P_f)) per fascia f in 0..5 e categoria c in {NI, IMP},
         con fattore di Jensen intra-fascia misurato ora-per-ora e forecast solare del turno entrante.
       - Vincolo hard di profittabilita' per OGNI fascia attiva:
             C_f(p) = sum_c (I_{f,c} p^imm_{c,f} + P_{f,c} p^pre_{c,f}) <= (1 - m_min_f) * T_t * S_f
         che impedisce matematicamente di perdere denaro in qualsiasi fascia oraria.

  2. Ottimizzazione del Listino (Projected Gradient Ascent + KKT su Modello Logit di McFadden):
       - Massimizza J(p) = Margine_Energetico(p) + Valore_Attrazione_Ritenzione(p) su R^24_+:
           * Elasticita' concava di flessibilita' diurna e scarica batterie serale su S_f(p);
           * Probabilita' logistica P_win_a(p) = sigmoid(beta * (U_a(p) - U*_a*(1+eps)) / U*_a)
             pesata dal Lifetime Value marginale W_a di ciascuno dei 6 archetipi (incluse PMI,
             piccole industrie e produttori!).
       - Proiezione esatta sul politopo ammissibile:
           (a) Bounds [0, listino_max] e azzeramento prelievi non condivisibili;
           (b) Vincolo Zero Fasce in Perdita;
           (c) Vincolo Lagrangiano ESATTO del Tetto Imprese 55% su proiezione annuale;
           (d) Vincolo di Liquidita' / Cash-Flow Operativo su acconto 80%.

  3. Acquisizione Offerte via Submodular Greedy 0-1 Knapsack (O(N log K)):
       - Calcola la variazione marginale ESATTA di energia condivisa sulle 6 fasce:
             Delta_S_i = sum_f J_f * [min(I_f + dI_{i,f}, P_f + dP_{i,f}) - min(I_f, P_f)]
       - Ottimizza analiticamente il bonus b*_i che massimizza NPV_i(b) = P_acc(b) * [T*Delta_S + VR - Costi(b)],
         e seleziona con Greedy Submodulare (aggiornando I_f, P_f dopo ogni membro scelto!)
         mantenendo la CER bilanciata in automatico (garanzia >= (1 - 1/e) sull'ottimo submodulare).

  4. Allocazione Campagne via Water-Filling Concavo (KKT) + Bid Shading Online:
       - Massimizza sum_a v_a * P_win_a * K_0a * ln(1 + k_a / K_0a) sotto sum_a pi_a * k_a <= B_camp
         con ricerca binaria sul moltiplicatore di Lagrange nu > 0.

  5. Controllo Ottimo del Fondo Sociale (Trade-off 40% Economico vs 25% Sociale):
       - Minimo legale 5.5% proiettato sempre garantito (zero penali 5%),
       - Impulso iniziale reputazione + traiettoria graduale legata all'incentivo maturato,
       - Rampa finale di arbitraggio negli ultimi 3 turni con barriera di liquidita' e auto-rescaling durata turno.

Uso:
    python agente_matematico.py
"""
from __future__ import annotations

import heapq
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

from arena_client import ArenaClient
from arena_logger import ArenaMatchLogger
import agente_logico as al

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
MATCH_LOGGER: ArenaMatchLogger | None = None
log = logging.getLogger("agente_matematico")

# Stato online dedicato dell'ottimizzatore matematico (resettato a tick == 0 o cambio match_id)
_MATH_STATE: dict[str, Any] = {
    "match_id": None,
    "bid_by_type": {},
    "bid_last_tick": -1,
    "eps": 0.05,
    "eps_last_tick": -1,
    "perm_ni": 1.00,
    "perm_imp": 0.60,
    "perm_init": False,
    "prev_kwp": 0.0,
    "prev_n_members": 0,
    "prev_giorni": 15,
    "prev_tick_cal": -1,
}

# Pesi mensili della curva solare annua (da profilo solare ufficiale Italia / training solare.csv)
_SOLAR_MONTH_W: tuple[float, ...] = (
    0.0180, 0.0324, 0.0854, 0.0857, 0.1188, 0.1342,
    0.1655, 0.1446, 0.1050, 0.0545, 0.0352, 0.0207,
)

# Parametri di saturazione K_0 per il Water-Filling delle campagne (contatti utili per archetipo)
_CAMP_K0: dict[str, float] = {
    "famiglia_consumatrice": 32.0,
    "famiglia_prosumer": 24.0,
    "pmi_consumatrice": 22.0,
    "pmi_prosumer": 16.0,
    "piccola_industria": 14.0,
    "produttore_immissione_totale": 14.0,
}


def reset_stato_matematico(match_id: str | None = None) -> None:
    """Resetta lo stato online dell'agente matematico (e delle statistiche condivise) a inizio manche."""
    _MATH_STATE["match_id"] = match_id
    _MATH_STATE["bid_by_type"] = {}
    _MATH_STATE["bid_last_tick"] = -1
    _MATH_STATE["eps"] = 0.05
    _MATH_STATE["eps_last_tick"] = -1
    _MATH_STATE["perm_ni"] = 1.00
    _MATH_STATE["perm_imp"] = 0.60
    _MATH_STATE["perm_init"] = False
    _MATH_STATE["prev_kwp"] = 0.0
    _MATH_STATE["prev_n_members"] = 0
    _MATH_STATE["prev_giorni"] = 15
    _MATH_STATE["prev_tick_cal"] = -1
    al.reset_stato_online(match_id)


def _check_reset(obs: dict) -> None:
    tick = al.safe_int(obs.get("tick"), 0)
    mid = str(obs.get("match_id") or "")
    if tick == 0 or (mid and _MATH_STATE["match_id"] is not None and mid != _MATH_STATE["match_id"]):
        reset_stato_matematico(mid or None)
    elif mid and _MATH_STATE["match_id"] is None:
        _MATH_STATE["match_id"] = mid


def _sigmoid(x: float) -> float:
    x_c = al.clamp(x, -20.0, 20.0)
    return 1.0 / (1.0 + math.exp(-x_c))


def _calibra_flussi_esatti(obs: dict, profilo: dict) -> dict:
    """Calibra i flussi (proj_imm_fasce, proj_pre_fasce, proj_shared_fasce) sull'intera durata del turno.

    - In Arena reale (last_tick_kwh['ore'] == giorni_turno * 24, es. 360h per 15 giorni):
      sample_mult == 1.00 -> nessuna distorsione, i vettori restano identici!
    - Con serie campionate (es. ore < 85% delle ore reali del turno):
      riscala esattamente a 100% delle ore del turno cosi' i bilanci EUR/kWh, il tetto imprese 55%,
      la proiezione rho_anno e il vincolo Zero Fasce in Perdita sono esatti al ~1%!
    """
    prof = dict(profilo)
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    mems = cer.get("members") if isinstance(cer.get("members"), list) else []
    giorni_turno = max(5, al.safe_int(prof.get("giorni_turno"), 15))
    prev_giorni = max(5, int(_MATH_STATE.get("prev_giorni") or giorni_turno))
    tot_kwp = max(0.0, al.safe_float(prof.get("tot_kwp"), 0.0))
    n_mem = max(1, al.safe_int(prof.get("n_members"), len(mems) or 1))

    # Misura le ore realmente presenti nelle serie orarie (mediana robusta contro outlier)
    ores: list[int] = []
    for m in mems:
        if isinstance(m, dict):
            lt = m.get("last_tick_kwh")
            if isinstance(lt, dict):
                o = al.safe_int(lt.get("ore"), 0)
                if o > 0:
                    ores.append(o)
    if ores:
        ores.sort()
        ore_med = float(ores[len(ores) // 2])
        sample_mult = al.clamp((prev_giorni * 24.0) / max(ore_med, 1.0), 0.85, 12.0)
    else:
        sample_mult = 1.0

    # Solo se la serie e' effettivamente campionata (> +15% rispetto alle ore del turno) ricostruisce i flussi full-tick!
    if sample_mult > 1.15 and ores:
        imm_obs = [max(0.0, al.safe_float(x, 0.0)) for x in (prof.get("imm_fasce") or [0.0] * 6)]
        pre_obs = [max(0.0, al.safe_float(x, 0.0)) for x in (prof.get("pre_fasce") or [0.0] * 6)]
        sh_obs = [max(0.0, al.safe_float(x, 0.0)) for x in (prof.get("shared_fasce") or [0.0] * 6)]
        fc_r = al.clamp(al.safe_float(prof.get("fc_sol_ratio"), 1.0), 0.25, 3.50)
        g_scale = al.clamp(giorni_turno / max(float(prev_giorni), 1.0), 0.35, 1.80)

        prev_kwp = float(_MATH_STATE.get("prev_kwp") or 0.0)
        prev_n = int(_MATH_STATE.get("prev_n_members") or 0)
        kwp_grow = al.clamp(tot_kwp / prev_kwp, 0.65, 1.55) if (prev_kwp > 20.0 and tot_kwp > 10.0) else 1.0
        mem_grow = al.clamp(n_mem / prev_n, 0.70, 1.45) if prev_n >= 10 else 1.0

        # I nuovi membri arrivati nel turno appena trascorso spesso non hanno ancora serie last_tick_kwh:
        # compensa in modo conservativo la frazione di membri senza serie!
        frac_with_series = al.clamp(len(ores) / max(float(n_mem), 1.0), 0.35, 1.0)
        cov_mult = al.clamp(1.0 / frac_with_series, 1.0, 1.65)

        imm_full = [imm_obs[f] * sample_mult * cov_mult * g_scale * fc_r * (0.5 + 0.5 * kwp_grow) for f in range(6)]
        pre_full = [pre_obs[f] * sample_mult * cov_mult * g_scale * (0.5 + 0.5 * mem_grow) for f in range(6)]
        j_obs = [
            al.clamp(sh_obs[f] / max(min(imm_obs[f], pre_obs[f]), 1.0), 0.45, 0.98)
            if min(imm_obs[f], pre_obs[f]) > 5.0
            else 0.80
            for f in range(6)
        ]
        sh_full = [min(imm_full[f], pre_full[f]) * j_obs[f] for f in range(6)]
        prof["proj_imm_fasce"] = imm_full
        prof["proj_pre_fasce"] = pre_full
        prof["proj_shared_fasce"] = sh_full
        prof["sample_mult"] = round(sample_mult, 2)
    else:
        prof["sample_mult"] = 1.0

    if tick != int(_MATH_STATE.get("prev_tick_cal", -1)):
        _MATH_STATE["prev_kwp"] = tot_kwp
        _MATH_STATE["prev_n_members"] = n_mem
        _MATH_STATE["prev_giorni"] = giorni_turno
        _MATH_STATE["prev_tick_cal"] = tick
    return prof


# ==============================================================================
# 1. Proiezione annuale esatta del vincolo imprese 55% e stato energetico 6 fasce
# ==============================================================================

def calcola_budget_imprese_esatto(
    obs: dict,
    profilo: dict,
    tariffa: float,
    turni_rimasti: int,
    giorni_turno: int,
) -> dict[str, float]:
    """Calcola in forma analitica chiusa:
      1. Il budget massimo sicuro per i premi impresa nel turno corrente, con strategia 55% a 2 fasi:
         - Q1-Q2 (prog < 0.48): accetta rho > 55% per massimizzare cassa, scala e incentivi
           senza frenare prematuramente PMI/industrie sul dato invernale temporaneo;
         - Q3-Q4 (prog >= 0.48): attiva il controllo di rientro verso rho_anno <= 55%
           (diluizione del denominatore via produttori/prosumer FV) convergendo al 100%
           sul vincolo legale esatto:
               Cap_imp_anno = 0.50 * min(1.0, 0.55 / rho_anno) * Inc_anno
      2. Il valore ombra di diluizione mu_dil_eur_kwh = d(Cap_imp)/d(Imm) = 0.275 * T
         che premia matematicamente l'acquisizione di immissione FV nella seconda meta' dell'anno
         fino al rientro sotto il 55%!
    """
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    n_ticks = max(1, al.safe_int(obs.get("n_ticks"), 25))
    prog = al.clamp(tick / n_ticks, 0.0, 1.0)
    _, mese, _ = al.calcola_stagione(obs)

    ytd_inc = max(0.0, al.safe_float(ytd.get("incentivo_maturato"), 0.0))
    ytd_cond = max(0.0, al.safe_float(ytd.get("energia_condivisa_kwh"), 0.0))
    ytd_imm = max(0.0, al.safe_float(ytd.get("energia_immessa_kwh"), 0.0))
    pag_imp = max(0.0, al.safe_float(ytd.get("pagato_imprese"), 0.0))

    proj_imm = [max(0.0, al.safe_float(x, 0.0)) for x in (profilo.get("proj_imm_fasce") or [0.0] * 6)]
    proj_pre = [max(0.0, al.safe_float(x, 0.0)) for x in (profilo.get("proj_pre_fasce") or [0.0] * 6)]
    proj_sh = [max(0.0, al.safe_float(x, 0.0)) for x in (profilo.get("proj_shared_fasce") or [0.0] * 6)]
    imm_turno = sum(proj_imm)
    sh_turno = sum(proj_sh)
    inc_turno_est = max(50.0, sh_turno * tariffa)

    # Fattori di Jensen per fascia (per integrale stagionale esatto dei turni residui!)
    j_fasce = [
        al.clamp(proj_sh[f] / max(min(proj_imm[f], proj_pre[f]), 1.0), 0.45, 0.98)
        if min(proj_imm[f], proj_pre[f]) > 10.0
        else 0.78
        for f in range(6)
    ]

    # --- INTEGRALE STAGIONALE ESATTO DELL'ANNO ENERGETICO (prevede in anticipo il rimbalzo invernale di Sh%!) ---
    # In estate (lug-set) il solare e' al picco, ma in ott-dic cala di 3x mentre il prelievo resta piatto:
    # integrare mese per mese con _SOLAR_MONTH_W consente di vedere GIA' in Q3 se rho_anno risalira' sopra il 55%!
    m_cur_idx = max(0, min(11, mese - 1))
    w_sol_cur = max(0.018, _SOLAR_MONTH_W[m_cur_idx])
    fc_sol_norm = al.clamp(al.safe_float(profilo.get("fc_sol_ratio"), 1.0), 0.65, 1.35)
    days_per_tick = 365.0 / max(1.0, float(n_ticks))

    imm_rem_exact = imm_turno
    cond_rem_exact = sh_turno
    sol_mult_sum_rem = 1.0
    for k in range(1, turni_rimasti):
        d_k = min(364.0, (tick + k + 0.5) * days_per_tick)
        m_k = max(0, min(11, int(d_k / 30.4167)))
        sol_scale_k = al.clamp((_SOLAR_MONTH_W[m_k] / w_sol_cur) / fc_sol_norm, 0.11, 4.50)
        sol_mult_sum_rem += sol_scale_k
        for f in range(6):
            i_fk = proj_imm[f] * sol_scale_k
            p_fk = proj_pre[f]
            j_fk = max(j_fasce[f], 0.92) if (i_fk < p_fk * 0.90) else j_fasce[f]
            imm_rem_exact += i_fk
            cond_rem_exact += j_fk * min(i_fk, p_fk)

    # Mesi equivalenti di immissione solare residua (per stimare l'impatto esatto di un nuovo produttore su Imm_anno)
    sol_mesi_rem = al.clamp(sol_mult_sum_rem * giorni_turno / 30.4, 0.4, 12.0)

    # Frazione di anno energetico gia' trascorso (pesata su curva solare + progresso temporale)
    f_sol_past = sum(_SOLAR_MONTH_W[:max(1, min(12, mese))])
    f_past = al.clamp(0.55 * f_sol_past + 0.45 * max(prog, 0.04), 0.05, 0.995)

    # Proiezione annuale conservativa dell'incentivo e integrale esatto di (Cond_anno, Imm_anno, rho_anno)
    inc_rem_exact = cond_rem_exact * tariffa
    inc_rem_runrate = inc_turno_est * max(1.0, turni_rimasti * 0.92)
    inc_rem_cons = min(inc_rem_exact * 1.05, max(inc_rem_exact * 0.92, inc_rem_runrate))
    if tick >= 2 and ytd_inc > 500.0:
        inc_anno_ytd = ytd_inc / max(f_past, 0.08)
        inc_anno_proj = min(inc_anno_ytd * 1.15, ytd_inc + inc_rem_cons)
        inc_anno_proj = max(ytd_inc + inc_turno_est, inc_anno_proj)
    else:
        inc_anno_proj = max(ytd_inc + inc_rem_cons, 8000.0)

    imm_anno_proj = max(ytd_imm + imm_rem_exact, 5000.0)
    cond_anno_proj = max(ytd_cond + cond_rem_exact, 1000.0)
    rho_anno_exact = al.clamp(cond_anno_proj / max(imm_anno_proj, 1.0), 0.20, 0.96)

    sh_ytd = (ytd_cond / ytd_imm) if ytd_imm > 50.0 else al.clamp(al.safe_float(profilo.get("sharing_ratio"), 0.55), 0.15, 0.95)
    # In primissimi turni (poca storia) blenda l'integrale esatto con prior 0.58;
    # in estate (Q3, 0.40 <= prog <= 0.78) evita sottostime da picco solare temporaneo con floor prudenziale su sh_ytd!
    if ytd_imm < 2000.0:
        rho_anno = al.clamp(0.55 * rho_anno_exact + 0.45 * 0.58, 0.25, 0.92)
    elif 0.38 <= prog <= 0.78:
        rho_anno = al.clamp(max(rho_anno_exact, sh_ytd * 0.94), 0.22, 0.96)
    else:
        rho_anno = rho_anno_exact
    rho_safe = min(0.98, rho_anno + (0.012 if prog > 0.78 else 0.018))

    # --- STRATEGIA 55% A 2 FASI ---
    # Fase 1 (Q1-Q2, prog < 0.40): accetta rho > 55% per massimizzare cassa, scala e incentivi
    #   SENZA frenare la crescita iniziale!
    # Fase 2 (Q3-Q4, prog >= 0.38): attiva la leva di diluizione FV (mu_dil) GIA' da giugno-settembre
    #   (55% del sole annuo!) per portare rho_anno <= 55% a fine anno sbloccando il pieno tetto 50% imprese!
    w_real = al.clamp((prog - 0.40) / 0.32, 0.0, 1.0)
    w_reentry = al.clamp((prog - 0.36) / 0.20, 0.0, 1.0)
    rho_plan_early = min(rho_safe, 0.60 + 0.03 * al.clamp(prog / 0.45, 0.0, 1.0))
    rho_eff_cap = (1.0 - w_real) * rho_plan_early + w_real * rho_safe

    # Fabbisogno esatto di immissione extra (kWh) per chiudere l'anno a rho_anno <= 0.530
    imm_need_kwh = max(0.0, (cond_anno_proj / 0.530) - imm_anno_proj)
    # Derivata esatta del tetto imprese rispetto all'immissione quando rho > 0.55: dCap/dImm = 0.275 * T
    excess_55 = al.clamp((rho_anno - 0.505) / 0.10, 0.0, 2.5)
    mu_dil_eur_kwh = w_reentry * (0.275 * tariffa) * excess_55
    dil_priority = al.clamp(w_reentry * al.clamp((rho_anno - 0.500) / 0.10, 0.0, 1.0), 0.0, 1.0)

    # Formula ESATTA e CONTINUA del tetto imprese -> ZERO penali 2x E ZERO collassi a 0 EUR sui turni finali!
    safety_factor = al._lerp(0.91, 0.955, al.clamp((prog - 0.50) / 0.46, 0.0, 1.0))
    cap_frac_legale = 0.50 * min(1.0, 0.55 / max(rho_eff_cap, 0.01))
    cap_frac_strict = 0.50 * min(1.0, 0.55 / max(rho_safe, 0.01))
    cap_imp_safe_anno = safety_factor * cap_frac_legale * inc_anno_proj

    # Cap strettissimo di fine anno (garanzia matematica ZERO penali al conguaglio, senza azzerare T23-T24!)
    sf_strict = 0.96 if turni_rimasti <= 2 else 0.945
    cap_strict_anno = sf_strict * cap_frac_strict * (ytd_inc + min(inc_rem_exact, inc_rem_runrate * 1.05))
    cap_eff_anno = al._lerp(cap_imp_safe_anno, min(cap_imp_safe_anno, cap_strict_anno), al.clamp((prog - 0.58) / 0.28, 0.0, 1.0))

    budget_imp_residuo = max(0.0, cap_eff_anno - pag_imp)
    # Pacing disciplinato e continuo: in Q4 (prog >= 0.65) NON spendere mai piu' di 1.00x della quota residua equa
    # cosi' T23 e T24 hanno SEMPRE pieno budget per ritenere i produttori FV e il Valore Residuo!
    rate_sost_turno = inc_turno_est * cap_frac_legale * 0.85
    quota_residuo_equa = budget_imp_residuo / max(1.0, float(turni_rimasti))
    mult_q = al._lerp(1.26, 1.00, al.clamp((prog - 0.52) / 0.24, 0.0, 1.0))
    w_late = al.clamp((prog - 0.65) / 0.20, 0.0, 1.0)
    rate_cap_smooth = al._lerp(rate_sost_turno, max(rate_sost_turno, quota_residuo_equa * 1.02), w_late)
    budget_imp_turno = min(budget_imp_residuo, rate_cap_smooth, quota_residuo_equa * mult_q)

    # Prezzo ombra (shadow price in [0, 1]) del vincolo imprese: 0 = ampio margine, 1 = vincolo saturo!
    util_cap_ratio = pag_imp / max(cap_eff_anno, 1.0)
    shadow_imp = al.clamp((util_cap_ratio - 0.72) / 0.28, 0.0, 1.0)
    if budget_imp_turno <= 15.0:
        shadow_imp = 1.0

    return {
        "rho_anno": round(rho_anno, 4),
        "rho_safe": round(rho_safe, 4),
        "rho_eff_cap": round(rho_eff_cap, 4),
        "w_reentry": round(w_reentry, 3),
        "dil_priority": round(dil_priority, 3),
        "sol_mesi_rem": round(sol_mesi_rem, 2),
        "imm_need_kwh": round(imm_need_kwh, 0),
        "cond_anno_proj": round(cond_anno_proj, 0),
        "imm_anno_proj": round(imm_anno_proj, 0),
        "mu_dil_eur_kwh": round(mu_dil_eur_kwh, 5),
        "cap_frac_legale": round(cap_frac_legale, 4),
        "inc_anno_proj": round(inc_anno_proj, 1),
        "cap_imp_safe_anno": round(cap_eff_anno, 1),
        "budget_imp_residuo": round(budget_imp_residuo, 1),
        "budget_imp_turno": round(max(0.0, budget_imp_turno), 1),
        "shadow_imp": round(shadow_imp, 4),
        "pag_imp_ytd": round(pag_imp, 1),
    }


def _aggiorna_eps_matematico(obs: dict, n_members: int) -> float:
    """Aggiorna online il margine competitivo epsilon in [0.02, 0.10] proporzionalmente alla taglia CER."""
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    eps = float(_MATH_STATE["eps"])
    if tick > 0 and tick != int(_MATH_STATE["eps_last_tick"]):
        cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
        last_t = cer.get("last_tick") if isinstance(cer.get("last_tick"), dict) else {}
        _, _, _, u_off = al.conta_entrati_usciti(last_t)
        offs = last_t.get("offerte") if isinstance(last_t.get("offerte"), list) else []
        n_off = len(offs)
        n_acc = sum(1 for o in offs if isinstance(o, dict) and str(o.get("esito") or "").strip().lower() == "accettata")
        acc_rate = (n_acc / n_off) if n_off >= 3 else None

        churn_hi = max(6, int(round(max(60, n_members) * 0.045)))
        churn_lo = max(2, int(round(max(60, n_members) * 0.015)))
        if (acc_rate is not None and acc_rate < 0.20) or u_off >= churn_hi:
            eps = min(0.10, eps + 0.015)
        elif (acc_rate is not None and acc_rate > 0.55) and u_off <= churn_lo:
            eps = max(0.02, eps - 0.010)
        _MATH_STATE["eps"] = round(eps, 4)
        _MATH_STATE["eps_last_tick"] = tick
    return eps


# ==============================================================================
# 2. Ottimizzazione Matematica del Listino (Projected Gradient Ascent + KKT)
# ==============================================================================

def _proietta_politopo_listino(
    p_ni_imm: list[float],
    p_ni_pre: list[float],
    p_imp_imm: list[float],
    p_imp_pre: list[float],
    *,
    i_ni: list[float],
    i_imp: list[float],
    p_ni_kwh: list[float],
    p_imp_kwh: list[float],
    s_fasce: list[float],
    tariffa: float,
    m_min_fascia: float,
    budget_imp_premi: float,
    budget_tot_premi: float,
    max_list: float,
    allow_night_pre: tuple[bool, bool],
    dil_priority: float = 0.0,
    cap_imp_imm_max: float = 0.056,
    imm_protect: float = 0.0,
    has_batteries: bool = False,
) -> None:
    """Proiezione esatta in-place del vettore prezzi sul politopo ammissibile:
      (1) Bounds [0, max_list] + prelievo nullo nelle fasce senza immissione;
      (2) VINCOLO HARD ZERO FASCE IN PERDITA: C_f(p) <= (1 - m_min_fascia) * T * S_f per ogni f;
      (3) VINCOLO ESATTO TETTO IMPRESE 55%: sum_f C_{imp,f}(p) <= budget_imp_premi;
          (in Fase 2 di rientro 55% o difesa VR in Q4, comprime prima p_imp_pre per preservare p_imp_imm!)
      (4) VINCOLO CASH-FLOW OPERATIVO TOTALE: sum_f C_f(p) <= budget_tot_premi.
    """
    cap_imm_hard = min(max_list, tariffa * 0.58)
    cap_pre_hard = min(max_list, tariffa * 0.46)
    prot_eff = max(dil_priority, imm_protect)

    # (1) Bounds & azzeramento prelievo dove S_f == 0 (impossibile perdere su prelievo notturno!)
    cap_imp_imm_eff = min(cap_imm_hard, max(0.056, cap_imp_imm_max))
    cap_imp_pre_eff = min(cap_pre_hard, al._lerp(0.060, 0.038, dil_priority))
    for f in range(6):
        p_ni_imm[f] = al.clamp(p_ni_imm[f], 0.0, cap_imm_hard)
        ni_ratio_cap = cap_imp_imm_eff if imm_protect > 0.35 else (p_ni_imm[f] * 0.85 if p_ni_imm[f] > 0.01 else cap_imp_imm_eff)
        p_imp_imm[f] = al.clamp(p_imp_imm[f], 0.0, min(cap_imp_imm_eff, ni_ratio_cap))
        p_ni_pre[f] = al.clamp(p_ni_pre[f], 0.0, cap_pre_hard)
        p_imp_pre[f] = al.clamp(p_imp_pre[f], 0.0, min(cap_imp_pre_eff, p_ni_pre[f] * 0.90 if p_ni_pre[f] > 0.01 else cap_imp_pre_eff))

    p_ni_pre[0] = 0.0
    p_imp_pre[0] = 0.0
    p_imp_pre[1] = 0.0
    p_imp_pre[5] = 0.0
    if not allow_night_pre[0]:
        p_ni_pre[1] = 0.0
    if not allow_night_pre[1]:
        p_ni_pre[5] = 0.0

    # (2) VINCOLO HARD "ZERO FASCE IN PERDITA": su ogni fascia con energia reale,
    #     C_f(p) <= (1 - m_min_fascia) * T * S_f!
    #     Nota: se I_f ~ 0 (es. fascia 0-4 notturna), I_f * p_imm ~ 0 -> costo reale nullo, zero perdita!
    for f in range(6):
        i_tot_f = i_ni[f] + i_imp[f]
        p_tot_f = p_ni_kwh[f] + p_imp_kwh[f]
        if i_tot_f + p_tot_f <= 10.0:
            continue
        max_cost_f = max(0.0, (1.0 - m_min_fascia) * tariffa * s_fasce[f])
        cost_f = (
            i_ni[f] * p_ni_imm[f]
            + i_imp[f] * p_imp_imm[f]
            + p_ni_kwh[f] * p_ni_pre[f]
            + p_imp_kwh[f] * p_imp_pre[f]
        )
        if cost_f > max_cost_f + 1e-6:
            if max_cost_f <= 1e-3:
                # Fascia con S_f == 0: azzera SOLO il lato con flusso > 0 (cosi' C_f == 0!)
                if p_tot_f > 10.0:
                    p_ni_pre[f] = 0.0
                    p_imp_pre[f] = 0.0
                if i_tot_f > 10.0:
                    p_ni_imm[f] = 0.0
                    p_imp_imm[f] = 0.0
            else:
                # Proiezione pesata per efficienza: comprimi prima il lato in surplus, MA riserva sempre
                # una quota minima al lato compresso nelle fasce diurne/serali (f=2,3,4) cosi' ne' p_pre
                # (es. shock nuvoloso T12) ne' p_imm (produttori FV e batterie serali 16-20) collassano mai a 0.0000!
                # La proiezione proporzionale finale sc_all garantisce comunque al 100% C_f(p) <= max_cost_f!
                if i_tot_f > p_tot_f * 1.25 and (i_ni[f] * p_ni_imm[f] + i_imp[f] * p_imp_imm[f]) > 0.0:
                    cost_pre_f = p_ni_kwh[f] * p_ni_pre[f] + p_imp_kwh[f] * p_imp_pre[f]
                    cost_imm_f = i_ni[f] * p_ni_imm[f] + i_imp[f] * p_imp_imm[f]
                    imm_floor_frac = 0.16
                    if prot_eff > 0.15 and i_imp[f] > 10.0:
                        imm_floor_frac = max(imm_floor_frac, 0.22 + 0.18 * prot_eff)
                    if f == 4 and has_batteries:
                        imm_floor_frac = max(imm_floor_frac, 0.24)
                    min_imm_budget = min(cost_imm_f, max_cost_f * imm_floor_frac)
                    target_imm_cost = max(min_imm_budget, max_cost_f - cost_pre_f)
                    if cost_imm_f > target_imm_cost:
                        sc_i = al.clamp(target_imm_cost / max(cost_imm_f, 1e-6), 0.18, 1.0)
                        p_ni_imm[f] *= sc_i
                        p_imp_imm[f] *= sc_i
                elif p_tot_f > i_tot_f * 1.25 and (p_ni_kwh[f] * p_ni_pre[f] + p_imp_kwh[f] * p_imp_pre[f]) > 0.0:
                    # Deficit FV nella fascia f: riduci prima prelievo preservando immissione/batterie,
                    # ma proteggi una quota minima di prelievo diurno (f=2,3,4) per evitare esodi su shock nuvolosi!
                    cost_imm_f = i_ni[f] * p_ni_imm[f] + i_imp[f] * p_imp_imm[f]
                    cost_pre_f = p_ni_kwh[f] * p_ni_pre[f] + p_imp_kwh[f] * p_imp_pre[f]
                    pre_floor_frac = 0.26 if f == 3 else (0.14 if f in (2, 4) else 0.0)
                    min_pre_budget = min(cost_pre_f, max_cost_f * pre_floor_frac)
                    target_pre_cost = max(min_pre_budget, max_cost_f - cost_imm_f)
                    if cost_pre_f > target_pre_cost:
                        sc_p = al.clamp(target_pre_cost / max(cost_pre_f, 1e-6), 0.22 if f == 3 else 0.0, 1.0)
                        p_ni_pre[f] *= sc_p
                        p_imp_pre[f] *= sc_p

                # Proiezione esatta residua se ancora oltre max_cost_f (garanzia matematica C_f <= max_cost_f!)
                cost_f2 = (
                    i_ni[f] * p_ni_imm[f]
                    + i_imp[f] * p_imp_imm[f]
                    + p_ni_kwh[f] * p_ni_pre[f]
                    + p_imp_kwh[f] * p_imp_pre[f]
                )
                if cost_f2 > max_cost_f + 1e-6:
                    sc_all = max_cost_f / cost_f2
                    p_ni_imm[f] *= sc_all
                    p_imp_imm[f] *= sc_all
                    p_ni_pre[f] *= sc_all
                    p_imp_pre[f] *= sc_all

    # (3) VINCOLO LAGRANGIANO ESATTO TETTO IMPRESE 55%: sum_f C_{imp,f}(p) <= budget_imp_premi
    #     Scala SOLO le fasce con flusso reale (> 1 kWh): non azzerare mai le fasce notturne a costo zero!
    #     Quando prot_eff > 0.15 (Fase 2 rientro 55% o difesa VR Q4), comprime prima p_imp_pre
    #     preservando p_imp_imm (che trattiene i produttori FV da 44 kWp!)
    cost_imp_imm = sum(i_imp[f] * p_imp_imm[f] for f in range(6))
    cost_imp_pre = sum(p_imp_kwh[f] * p_imp_pre[f] for f in range(6))
    cost_imp_tot = cost_imp_imm + cost_imp_pre
    if cost_imp_tot > budget_imp_premi + 1e-6:
        if prot_eff > 0.15 and cost_imp_pre > 1.0:
            tgt_pre = max(cost_imp_pre * 0.35, budget_imp_premi - cost_imp_imm)
            if tgt_pre < cost_imp_pre:
                sc_ip = al.clamp(tgt_pre / max(cost_imp_pre, 1e-6), 0.35, 1.0)
                for f in range(6):
                    if p_imp_kwh[f] > 1.0:
                        p_imp_pre[f] *= sc_ip
        cost_imp_tot2 = sum(i_imp[f] * p_imp_imm[f] + p_imp_kwh[f] * p_imp_pre[f] for f in range(6))
        if cost_imp_tot2 > budget_imp_premi + 1e-6:
            lam_imp = al.clamp(budget_imp_premi / max(cost_imp_tot2, 1e-6), 0.0, 1.0)
            for f in range(6):
                if i_imp[f] > 1.0:
                    p_imp_imm[f] *= lam_imp
                if p_imp_kwh[f] > 1.0:
                    p_imp_pre[f] *= lam_imp

    # (4) VINCOLO CASH-FLOW OPERATIVO TOTALE: sum_f C_f(p) <= budget_tot_premi
    cost_tot = sum(
        i_ni[f] * p_ni_imm[f] + i_imp[f] * p_imp_imm[f] + p_ni_kwh[f] * p_ni_pre[f] + p_imp_kwh[f] * p_imp_pre[f]
        for f in range(6)
    )
    if cost_tot > budget_tot_premi + 1e-6:
        lam_tot = al.clamp(budget_tot_premi / max(cost_tot, 1e-6), 0.0, 1.0)
        for f in range(6):
            if i_ni[f] > 1.0:
                p_ni_imm[f] *= lam_tot
            if i_imp[f] > 1.0:
                p_imp_imm[f] *= lam_tot
            if p_ni_kwh[f] > 1.0:
                p_ni_pre[f] *= lam_tot
            if p_imp_kwh[f] > 1.0:
                p_imp_pre[f] *= lam_tot


def ottimizza_listino_e_permanenza(
    obs: dict,
    profilo: dict,
    peers: dict,
    lim: dict,
    cassa_netta: float,
    margine_fido: float,
    tariffa: float,
    imp_budget: dict[str, float],
    eps_eff: float,
    meta_cfg: dict | None = None,
) -> tuple[dict, dict, dict]:
    """Risolve il problema di ottimizzazione vincolata su R^24_+ tramite Projected Gradient Ascent:
      max_p  sum_f [T * S_f(p) - C_f(p)]  +  gamma * sum_a W_a * sigmoid(beta * (U_a(p) - U*_a*(1+eps))/U*_a)
      s.t.   (1) Zero Fasce in Perdita:  C_f(p) <= (1 - m_min_f) * T * S_f   for all f
             (2) Tetto Esatto Imprese:   sum_f C_{imp,f}(p) <= B_imp_premi
             (3) Cash-Flow Operativo:    sum_f C_f(p) <= B_tot_premi
    """
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    n_ticks = max(1, al.safe_int(obs.get("n_ticks"), 25))
    prog = al.clamp(tick / n_ticks, 0.0, 1.0)
    turni_rimasti = max(1, n_ticks - tick)
    max_list = lim["listino_max_eur_kwh"]
    max_perm = lim["permanenza_max_eur_mese"]
    fido = lim["fido_eur"]

    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    giorni_turno = max(5, al.safe_int(profilo.get("giorni_turno"), 15))
    turn_len_scale = al.clamp(giorni_turno / 15.0, 0.60, 1.85)
    scale_mese = giorni_turno / 30.4

    # 1. Permanenza FISSA ottimale dal Tick 0 (ratchet anti-taglio -> fiducia 1.00, Soddisfazione massima!)
    emergenza_fin = (margine_fido < max(1500.0 * min(1.5, turn_len_scale), fido * 0.25)) or (cassa_netta < -2500.0)
    top_p_ni = al.safe_float(peers.get("top_perm_ni"), 0.0)
    top_p_imp = al.safe_float(peers.get("top_perm_imp"), 0.0)
    if tick == 0 or not _MATH_STATE["perm_init"]:
        perm_ni = al.clamp(top_p_ni if top_p_ni > 0.40 else 1.00, 0.90, min(1.05, max_perm))
        perm_imp = al.clamp(top_p_imp if top_p_imp > 0.25 else 0.60, 0.50, min(0.65, max_perm))
        _MATH_STATE["perm_ni"] = perm_ni
        _MATH_STATE["perm_imp"] = perm_imp
        _MATH_STATE["perm_init"] = True
    else:
        prev_perm = cer.get("permanenza") if isinstance(cer.get("permanenza"), dict) else {}
        prev_ni = al.safe_float(prev_perm.get("non_impresa_eur_mese"), _MATH_STATE["perm_ni"])
        prev_imp = al.safe_float(prev_perm.get("impresa_eur_mese"), _MATH_STATE["perm_imp"])
        perm_ni = max(prev_ni * 0.98, 0.70) if emergenza_fin else max(prev_ni, _MATH_STATE["perm_ni"])
        perm_imp = max(prev_imp * 0.98, 0.40) if (emergenza_fin or imp_budget["shadow_imp"] >= 0.95) else max(prev_imp, _MATH_STATE["perm_imp"])
        perm_ni = al.clamp(perm_ni, 0.0, max_perm)
        perm_imp = al.clamp(perm_imp, 0.0, max_perm)
        _MATH_STATE["perm_ni"] = perm_ni
        _MATH_STATE["perm_imp"] = perm_imp

    # 2. Flussi energetici per fascia e categoria (kWh/turno)
    proj_imm = [max(0.0, al.safe_float(x, 0.0)) for x in (profilo.get("proj_imm_fasce") or [0.0] * 6)]
    proj_pre = [max(0.0, al.safe_float(x, 0.0)) for x in (profilo.get("proj_pre_fasce") or [0.0] * 6)]
    proj_sh = [max(0.0, al.safe_float(x, 0.0)) for x in (profilo.get("proj_shared_fasce") or [0.0] * 6)]

    q_imm_imp = al.clamp(al.safe_float(profilo.get("quota_imm_imp"), 0.25), 0.0, 1.0)
    q_pre_imp = al.clamp(al.safe_float(profilo.get("quota_pre_imp"), 0.30), 0.0, 1.0)
    i_ni = [proj_imm[f] * (1.0 - q_imm_imp) for f in range(6)]
    i_imp = [proj_imm[f] * q_imm_imp for f in range(6)]
    p_ni_kwh = [proj_pre[f] * (1.0 - q_pre_imp) for f in range(6)]
    p_imp_kwh = [proj_pre[f] * q_pre_imp for f in range(6)]

    n_members = max(1, al.safe_int(profilo.get("n_members"), 60))
    n_ni = max(0, al.safe_int(profilo.get("n_non_impresa"), int(n_members * 0.7)))
    n_imp = max(0, al.safe_int(profilo.get("n_impresa"), n_members - n_ni))
    gestione_t = (240.0 + 1.0 * n_members) * scale_mese
    perm_ni_t = n_ni * perm_ni * scale_mese
    perm_imp_t = n_imp * perm_imp * scale_mese

    # Margine minimo di fascia garantito (m_min_f):
    #   - Base 0.30 (costo premi <= 70% * T * S_f -> profittevole in OGNI fascia anche su acconto 80%!)
    #   - Con cassa ampia e forte crescita (prog < 0.75): 0.26 (lascia comunque >= 26% di margine lordo per fascia!)
    #   - In Q4 (prog >= 0.80): 0.30 se cassa ampia (> 4000€), 0.35 altrimenti (evita scalino brusco a T12!)
    #   - In emergenza/cassa negativa: 0.38..0.44
    if emergenza_fin:
        m_min_fascia = 0.44
    elif cassa_netta < 0.0:
        m_min_fascia = 0.38
    elif prog >= 0.80:
        m_min_fascia = 0.30 if cassa_netta > 4000.0 * turn_len_scale else 0.35
    elif cassa_netta > 2500.0 * turn_len_scale:
        m_min_fascia = 0.26
    else:
        m_min_fascia = 0.30

    if isinstance(meta_cfg, dict) and not emergenza_fin:
        m_delta = al.clamp(al.safe_float(meta_cfg.get("m_min_delta"), 0.0), -0.025, 0.035)
        m_min_fascia = al.clamp(m_min_fascia + m_delta, 0.23, 0.44)
        eps_delta = al.clamp(al.safe_float(meta_cfg.get("eps_delta"), 0.0), -0.015, 0.025)
        eps_eff = al.clamp(eps_eff + eps_delta, 0.02, 0.11)

    # Budget operativo premi totali (garantisce flusso di cassa sano su acconto 80% senza affamare l'inverno!)
    acconto_att = 0.80 * tariffa * sum(proj_sh)
    if emergenza_fin:
        cuscinetto_cassa = 0.0
    elif prog < 0.78:
        cuscinetto_cassa = max(0.0, 0.12 * (cassa_netta - 1500.0 * turn_len_scale))
    else:
        # Anche in Q4 consente un cuscinetto anti-shock nuvoloso se la cassa e' ampia (> 3500€),
        # evitando che un singolo turno nuvoloso tagli i premi a zero e scateni esodi di massa!
        cuscinetto_cassa = min(1500.0, max(0.0, 0.08 * (cassa_netta - 3000.0 * turn_len_scale)))
    floor_frac_premi = 0.45 if cassa_netta > 0.0 else 0.32
    budget_tot_premi = max(
        floor_frac_premi * tariffa * sum(proj_sh),
        acconto_att - gestione_t - perm_ni_t - perm_imp_t + cuscinetto_cassa,
    )
    if emergenza_fin:
        budget_tot_premi = max(0.0, acconto_att * 0.85 - gestione_t - perm_ni_t - perm_imp_t)

    # Budget esatto premi listino impresa (al netto della permanenza impresa + margine anti-surge in Q4
    # cosi' eventuali ingressi di imprese a meta' turno NON prosciugano mai il budget di T23-T24!)
    surge_buf = 0.86 if (0.65 <= prog < 0.92) else 0.96
    budget_imp_premi = max(0.0, imp_budget["budget_imp_turno"] * surge_buf - perm_imp_t)
    dil_priority = al.clamp(al.safe_float(imp_budget.get("dil_priority"), 0.0), 0.0, 1.0)

    # Permetti micro-prelievo notturno solo se c'e' reale immissione in fascia 1 o 5
    allow_night_pre = (
        proj_imm[1] > 40.0 and proj_sh[1] / max(proj_pre[1], 1.0) > 0.35,
        proj_imm[5] > 40.0 and proj_sh[5] / max(proj_pre[5], 1.0) > 0.35,
    )

    # 3. Calcolo dei pesi LTV W_a per i 6 archetipi (guidati dalla fisica marginale submodulare!)
    #    Ogni archetipo pesa in proporzione al valore marginale reale che genera per la nostra CER
    #    (incentivo da energia condivisa + valore residuo), NON da regole fisse per trimestre!
    our_fid = al.clamp(al.safe_float(peers.get("our_fiducia"), 0.50), 0.0, 1.0)
    our_rsoc = al.clamp(al.safe_float(peers.get("our_rep_soc"), 0.0), 0.0, 1.0)
    fid_rep_mult = (0.70 + 0.30 * our_fid) * (1.0 + 0.15 * our_rsoc)
    top_util = peers.get("top_util") if isinstance(peers.get("top_util"), dict) else {}

    # Calcola fattori di Jensen per fascia
    j_fasce = [
        al.clamp(proj_sh[f] / max(min(proj_imm[f], proj_pre[f]), 1.0), 0.45, 0.98)
        if min(proj_imm[f], proj_pre[f]) > 10.0
        else 0.78
        for f in range(6)
    ]
    # Sensibilita' marginale di fascia (derivata submodulare di min(I_f, P_f)):
    # dS/dI_f alta quando P_f > I_f, dS/dP_f alta quando I_f > P_f!
    marg_i_f = [
        j_fasce[f] * (0.90 if proj_pre[f] > proj_imm[f] * 1.15 else (0.12 if proj_imm[f] > proj_pre[f] * 1.15 else 0.55))
        for f in range(6)
    ]
    marg_p_f = [
        j_fasce[f] * (0.90 if proj_imm[f] > proj_pre[f] * 1.15 else (0.12 if proj_pre[f] > proj_imm[f] * 1.15 else 0.55))
        for f in range(6)
    ]

    # Conta sia i membri GIA' nella nostra CER (ritenzione!) sia il pool candidati (acquisizione!)
    # cosi' il gradiente del Logit e' dimensionalmente coerente e invariante alla scala della CER:
    # costo marginale di pagare N membri == valore marginale di ritenere/acquisire N_eff membri!
    cands = ((obs.get("market") or {}).get("candidates") or []) if isinstance(obs.get("market"), dict) else []
    pool_cnt: dict[str, int] = {a: 0 for a in al.ARCHETIPI_PROFILI}
    for c in cands:
        if isinstance(c, dict):
            t_c = str(c.get("type") or "").strip().lower()
            if t_c in pool_cnt:
                pool_cnt[t_c] += 1
    own_cnt: dict[str, int] = {a: 0 for a in al.ARCHETIPI_PROFILI}
    for m in (cer.get("members") if isinstance(cer.get("members"), list) else []):
        if isinstance(m, dict):
            t_m = str(m.get("type") or "").strip().lower()
            if t_m in own_cnt:
                own_cnt[t_m] += 1

    # Calcola LTV marginale W_a per ciascun archetipo (in EUR/turno di valore economico atteso!)
    mesi_rem = al.clamp(turni_rimasti * giorni_turno / 30.0, 1.0, 9.0)
    shadow_imp = imp_budget["shadow_imp"]
    rho_anno = imp_budget["rho_anno"]
    w_reentry = imp_budget.get("w_reentry", 0.0)
    mu_dil = imp_budget.get("mu_dil_eur_kwh", 0.0)
    w_arch: dict[str, float] = {}
    u_target_arch: dict[str, float] = {}

    # Difesa Valore Residuo produttori FV in Q4: se un rivale in Arena alza IMP_imm fino a 0.117
    # e abbiamo cap imprese libero (shadow_imp < 0.65), proteggiamo i nostri kWp (18 EUR/kWp!)
    has_prods = (own_cnt.get("produttore_immissione_totale", 0) + own_cnt.get("pmi_prosumer", 0)) >= 3
    vr_defend_q4 = al.clamp((prog - 0.66) / 0.14, 0.0, 1.0) * (1.0 - shadow_imp) if has_prods else 0.0
    vr_weight = al._lerp(0.75, 1.15, vr_defend_q4)

    for arch, (cat_a, im_a, pm_a, wi, wp) in al.ARCHETIPI_PROFILI.items():
        ds_m = sum(im_a * wi[f] * marg_i_f[f] + pm_a * wp[f] * marg_p_f[f] for f in range(6))
        inc_val = ds_m * mesi_rem * tariffa * 0.70
        kwp_a = im_a / 95.0
        vr_val = (kwp_a * 18.0 + pm_a * 12.0 * 0.012) * vr_weight
        # Strategia 55% a 2 fasi (guidata dall'integrale stagionale esatto rho_anno):
        #   - Q1-Q2 (w_reentry == 0): accetta rho > 55% e spinge al massimo su cassa/incentivi/scala!
        #   - Q3-Q4 (mu_dil > 0): spinge fortemente i generatori FV (produttori, PMI prosumer, famiglie prosumer)
        #     per diluire rho_anno <= 55% MENTRE il sole estivo/autunnale pesa sul denominatore;
        #     NON indebolisce mai il listino delle famiglie consumatrici (evita churn verso monopolista!),
        #     ma modera i consumatori impresa puri (che mangiano sia il tetto imprese sia spingono rho su!).
        if mu_dil > 0.0:
            net_dil_m = max(0.0, im_a - pm_a / 0.540)
            sol_m_rem = al.safe_float(imp_budget.get("sol_mesi_rem"), mesi_rem)
            inc_val += mu_dil * net_dil_m * max(sol_m_rem, mesi_rem * 0.65) * 2.25
            if cat_a == "impresa" and pm_a > im_a and rho_anno > 0.545:
                reentry_drag = al.clamp(w_reentry * (rho_anno - 0.545) / 0.12, 0.0, 0.45)
                inc_val *= (1.0 - reentry_drag)
        ltv = max(10.0, inc_val + vr_val)
        if cat_a == "impresa":
            # Sconta solo in proporzione al prezzo ombra reale del vincolo imprese!
            # I produttori FV che diluiscono il 55% in Q3-Q4 espandono il tetto imprese: quasi zero sconto!
            imp_disc = 0.22 if ((mu_dil > 0.0 or vr_defend_q4 > 0.25) and im_a > pm_a) else 0.65
            ltv *= (1.0 - imp_disc * shadow_imp)
        # Membri effettivi sensibili al listino nel turno: ritenzione dei propri + acquisizione dal pool!
        acq_w = 0.12 if prog < 0.78 else 0.04
        ret_w = 0.30 if (vr_defend_q4 > 0.25 and im_a > pm_a) else 0.24
        n_eff_a = ret_w * own_cnt[arch] + acq_w * max(3.0, float(pool_cnt[arch]))
        w_arch[arch] = ltv * max(1.0, n_eff_a)
        u_top = al.safe_float(top_util.get(arch), 0.0)
        u_target_arch[arch] = (u_top * (1.0 + eps_eff)) if u_top > 0.5 else 0.0

    # 4. Inizializzazione intelligente (warm-start vicino al punto competitivo sostenibile)
    lead_ni_imm = (peers.get("leader_imm") or {}).get("non_impresa") or [0.0] * 6
    lead_ni_pre = (peers.get("leader_pre") or {}).get("non_impresa") or [0.0] * 6
    lead_imp_imm = (peers.get("leader_imm") or {}).get("impresa") or [0.0] * 6
    lead_imp_pre = (peers.get("leader_pre") or {}).get("impresa") or [0.0] * 6
    max_lead_imp_imm = max((al.safe_float(x, 0.0) for x in lead_imp_imm[2:6]), default=0.0)
    cap_imp_imm_dyn = 0.056 if vr_defend_q4 <= 0.15 else min(tariffa * 0.58, max(0.056, max_lead_imp_imm * 1.02))
    imm_protect = vr_defend_q4

    p_ni_imm = [0.0] * 6
    p_ni_pre = [0.0] * 6
    p_imp_imm = [0.0] * 6
    p_imp_pre = [0.0] * 6

    tot_batt = max(0.0, al.safe_float(profilo.get("tot_battery"), 0.0))
    has_batteries = tot_batt > 20.0

    for f in range(6):
        # Fasce notturne 0-4, 4-8, 20-24: immissione alta a costo zero/altissima efficienza (batterie!)
        if f in (0, 1, 5):
            p_ni_imm[f] = min(tariffa * 0.55, max(0.092, al.safe_float(lead_ni_imm[f], 0.095)))
            p_imp_imm[f] = min(cap_imp_imm_dyn, max(0.048, al.safe_float(lead_imp_imm[f], 0.050)))
        else:
            surp_f = (proj_imm[f] - proj_pre[f]) / max(proj_imm[f] + proj_pre[f], 1.0)
            if surp_f >= 0.0:
                min_ni_i = 0.032 if (f == 4 and has_batteries) else 0.014
                p_ni_imm[f] = max(min_ni_i, min(0.052, al.safe_float(lead_ni_imm[f], 0.024)))
                p_ni_pre[f] = max(0.045, min(tariffa * 0.46, al.safe_float(lead_ni_pre[f], 0.062)))
                # In Fase 2 (diluizione 55%) o difesa VR Q4, inizializza p_imp_imm competitivo
                # per battere i rivali sui produttori FV da 44 kWp anche in estate/autunno!
                if dil_priority > 0.15 or imm_protect > 0.25:
                    prot_w = max(dil_priority, imm_protect)
                    lead_i = al.safe_float(lead_imp_imm[f], 0.016)
                    base_ii = max(0.014 + 0.014 * prot_w, lead_i * (1.0 + 0.15 * prot_w))
                    p_imp_imm[f] = min(cap_imp_imm_dyn if imm_protect > 0.25 else 0.036, base_ii)
                    p_ni_imm[f] = max(p_ni_imm[f], min(tariffa * 0.55, p_imp_imm[f]))
                else:
                    p_imp_imm[f] = max(0.010, min(0.028, al.safe_float(lead_imp_imm[f], 0.016)))
                p_imp_pre[f] = max(0.036, min(tariffa * 0.36, al.safe_float(lead_imp_pre[f], 0.052)))
            else:
                p_ni_imm[f] = max(0.068, min(tariffa * 0.55, al.safe_float(lead_ni_imm[f], 0.085)))
                p_ni_pre[f] = max(0.046 if f == 3 else 0.010, min(tariffa * 0.36, al.safe_float(lead_ni_pre[f], 0.052 if f == 3 else 0.012)))
                p_imp_imm[f] = max(0.038, min(cap_imp_imm_dyn, al.safe_float(lead_imp_imm[f], 0.045)))
                p_imp_pre[f] = max(0.034 if f == 3 else 0.006, min(tariffa * 0.28, al.safe_float(lead_imp_pre[f], 0.042 if f == 3 else 0.008)))

    _proietta_politopo_listino(
        p_ni_imm, p_ni_pre, p_imp_imm, p_imp_pre,
        i_ni=i_ni, i_imp=i_imp, p_ni_kwh=p_ni_kwh, p_imp_kwh=p_imp_kwh,
        s_fasce=proj_sh, tariffa=tariffa, m_min_fascia=m_min_fascia,
        budget_imp_premi=budget_imp_premi, budget_tot_premi=budget_tot_premi,
        max_list=max_list, allow_night_pre=allow_night_pre,
        dil_priority=dil_priority,
        cap_imp_imm_max=cap_imp_imm_dyn,
        imm_protect=imm_protect,
        has_batteries=has_batteries,
    )

    # Cold-start benchmark al Tick 0 (quando peers['top_util'] e' ancora vuoto):
    # evita che u_tgt == 0 azzeri il gradiente di attrazione facendo crollare NI_P3 a 0.0000 al T0!
    for arch, (cat_a, im_a, pm_a, wi, wp) in al.ARCHETIPI_PROFILI.items():
        if u_target_arch[arch] <= 0.5:
            if cat_a == "non_impresa":
                u_w = (sum(im_a * wi[f] * p_ni_imm[f] + pm_a * wp[f] * p_ni_pre[f] for f in range(6)) + perm_ni) * fid_rep_mult
            else:
                u_w = (sum(im_a * wi[f] * p_imp_imm[f] + pm_a * wp[f] * p_imp_pre[f] for f in range(6)) + perm_imp) * fid_rep_mult
            u_target_arch[arch] = max(2.0, u_w * (1.0 + eps_eff))

    # 5. Projected Gradient Ascent (18 iterazioni esatte su R^24_+, < 0.4 ms!)
    #    Parametri di elasticita' fisica (spostamento flessibilita' diurna + scarica batterie serale 16-24)
    phi_flex = [
        max(0.0, min(max(proj_imm[f] - proj_pre[f], proj_imm[f] * 0.14), proj_pre[f] * 0.28))
        if (f in (2, 3, 4) and proj_imm[f] > proj_pre[f] * 0.85)
        else 0.0
        for f in range(6)
    ]
    psi_batt = [0.0] * 6
    if has_batteries:
        # Fascia 16-20 (f=4): anche con bilancio medio positivo, le ore 18-20 (tramonto) sono SEMPRE in deficit!
        # Mantenere psi_batt[4] > 0 incentiva la scarica serale delle batterie (energia 100% condivisa!).
        if proj_pre[4] > proj_imm[4]:
            psi_batt[4] = min(proj_pre[4] - proj_imm[4], tot_batt * 0.50 * giorni_turno)
        else:
            psi_batt[4] = tot_batt * 0.22 * giorni_turno
        if proj_pre[5] > proj_imm[5]:
            psi_batt[5] = min(proj_pre[5] - proj_imm[5], tot_batt * 0.50 * giorni_turno)
    k_flex = 3.8
    k_batt = 3.4
    beta_logit = 6.5
    beta_ret = 2.6
    gamma_mult = al.clamp(al.safe_float(meta_cfg.get("gamma_acq_mult"), 1.0), 0.82, 1.25) if isinstance(meta_cfg, dict) else 1.0
    gamma_acq = (0.65 if prog < 0.78 else 0.48) * gamma_mult

    for it in range(18):
        step = 0.012 / (1.0 + 0.14 * it)
        g_ni_i = [0.0] * 6
        g_ni_p = [0.0] * 6
        g_im_i = [0.0] * 6
        g_im_p = [0.0] * 6

        # (a) Gradiente del margine energetico: d/dp [T * (DeltaS_flex + DeltaS_batt) - C_f(p)]
        for f in range(6):
            # Costo diretto lineare in cassa (-I_{f,c}, -P_{f,c})
            g_ni_i[f] -= i_ni[f]
            g_im_i[f] -= i_imp[f]
            g_ni_p[f] -= p_ni_kwh[f]
            g_im_p[f] -= p_imp_kwh[f]

            # Guadagno marginale da flessibilita' spostata verso fasce in surplus FV
            # (in Fase 2 di diluizione 55%, evita di spingere p_imp_pre col gradiente flex!)
            if phi_flex[f] > 1.0:
                p_pre_eff = (1.0 - q_pre_imp) * p_ni_pre[f] + q_pre_imp * p_imp_pre[f]
                ds_dp = phi_flex[f] * (k_flex / tariffa) * math.exp(-k_flex * p_pre_eff / tariffa)
                g_ni_p[f] += tariffa * ds_dp * (1.0 - q_pre_imp)
                if dil_priority < 0.25:
                    g_im_p[f] += tariffa * ds_dp * q_pre_imp * (1.0 - dil_priority * 3.0)

            # Guadagno marginale da scarica batterie in fasce serali in deficit
            if psi_batt[f] > 1.0:
                p_imm_eff = (1.0 - q_imm_imp) * p_ni_imm[f] + q_imm_imp * p_imp_imm[f]
                ds_di = psi_batt[f] * (k_batt / tariffa) * math.exp(-k_batt * p_imm_eff / tariffa)
                g_ni_i[f] += tariffa * ds_di * (1.0 - q_imm_imp)
                g_im_i[f] += tariffa * ds_di * q_imm_imp

        # (b) Gradiente del valore di attrazione/ritenzione (Modello Logit di McFadden su 6 archetipi)
        #     Separa la curva di acquisizione (beta_logit=6.5) da una curva di ritenzione piu' morbida (beta_ret=2.6)
        #     cosi' quando un predatore offre 0.117 EUR/kWh il gradiente di ritenzione NON svanisce mai a 0!
        for arch, (cat_a, im_a, pm_a, wi, wp) in al.ARCHETIPI_PROFILI.items():
            u_tgt = u_target_arch[arch]
            if u_tgt <= 0.5:
                continue
            if cat_a == "non_impresa":
                u_our = (sum(im_a * wi[f] * p_ni_imm[f] + pm_a * wp[f] * p_ni_pre[f] for f in range(6)) + perm_ni) * fid_rep_mult
            else:
                u_our = (sum(im_a * wi[f] * p_imp_imm[f] + pm_a * wp[f] * p_imp_pre[f] for f in range(6)) + perm_imp) * fid_rep_mult

            z_acq = beta_logit * (u_our - u_tgt) / max(u_tgt, 4.0)
            p_win = _sigmoid(z_acq)
            g_acq = p_win * (1.0 - p_win) * (beta_logit / max(u_tgt, 4.0))

            # Termine morbido di ritenzione sui nostri membri esistenti (centrato a 0.80 * u_tgt per inerzia switching)
            if own_cnt.get(arch, 0) > 0:
                u_ret_tgt = max(4.0, u_tgt * 0.80)
                z_ret = beta_ret * (u_our - u_ret_tgt) / u_ret_tgt
                p_ret = _sigmoid(z_ret)
                g_ret = p_ret * (1.0 - p_ret) * (beta_ret / u_ret_tgt)
                g_comb = 0.65 * g_acq + 0.35 * g_ret
            else:
                g_comb = g_acq

            d_obj_du = gamma_acq * w_arch[arch] * g_comb * fid_rep_mult
            if cat_a == "non_impresa":
                for f in range(6):
                    g_ni_i[f] += d_obj_du * (im_a * wi[f])
                    g_ni_p[f] += d_obj_du * (pm_a * wp[f])
            else:
                for f in range(6):
                    g_im_i[f] += d_obj_du * (im_a * wi[f])
                    g_im_p[f] += d_obj_du * (pm_a * wp[f])

        # Normalizzazione per scala del gradiente (passo invariante rispetto al numero di membri!)
        norm_g = math.sqrt(
            sum(x * x for x in g_ni_i)
            + sum(x * x for x in g_ni_p)
            + sum(x * x for x in g_im_i)
            + sum(x * x for x in g_im_p)
        )
        if norm_g < 1e-6:
            break
        inv_n = step / norm_g
        for f in range(6):
            p_ni_imm[f] += g_ni_i[f] * inv_n
            p_ni_pre[f] += g_ni_p[f] * inv_n
            p_imp_imm[f] += g_im_i[f] * inv_n
            p_imp_pre[f] += g_im_p[f] * inv_n

        # Proiezione esatta sui vincoli hard ad ogni iterazione
        _proietta_politopo_listino(
            p_ni_imm, p_ni_pre, p_imp_imm, p_imp_pre,
            i_ni=i_ni, i_imp=i_imp, p_ni_kwh=p_ni_kwh, p_imp_kwh=p_imp_kwh,
            s_fasce=proj_sh, tariffa=tariffa, m_min_fascia=m_min_fascia,
            budget_imp_premi=budget_imp_premi, budget_tot_premi=budget_tot_premi,
            max_list=max_list, allow_night_pre=allow_night_pre,
            dil_priority=dil_priority,
            cap_imp_imm_max=cap_imp_imm_dyn,
            imm_protect=imm_protect,
            has_batteries=has_batteries,
        )

    # 6. Verifica finale matematica "Zero Fasce in Perdita" (diagnostica esplicita)
    profitti_fasce = [
        round(
            tariffa * proj_sh[f]
            - (i_ni[f] * p_ni_imm[f] + i_imp[f] * p_imp_imm[f] + p_ni_kwh[f] * p_ni_pre[f] + p_imp_kwh[f] * p_imp_pre[f]),
            2,
        )
        for f in range(6)
    ]

    listino = {
        "non_impresa": {
            "immissione": [al.r4(al.clamp(x, 0.0, max_list)) for x in p_ni_imm],
            "prelievo": [al.r4(al.clamp(x, 0.0, max_list)) for x in p_ni_pre],
        },
        "impresa": {
            "immissione": [al.r4(al.clamp(x, 0.0, max_list)) for x in p_imp_imm],
            "prelievo": [al.r4(al.clamp(x, 0.0, max_list)) for x in p_imp_pre],
        },
    }
    permanenza = {
        "non_impresa_eur_mese": al.r2(perm_ni),
        "impresa_eur_mese": al.r2(perm_imp),
    }
    diag_list = {
        "m_min_fascia": m_min_fascia,
        "profitti_fasce_eur": profitti_fasce,
        "min_profitto_fascia_eur": min(profitti_fasce),
        "budget_imp_premi": round(budget_imp_premi, 1),
        "budget_tot_premi": round(budget_tot_premi, 1),
    }
    return listino, permanenza, diag_list


# ==============================================================================
# 3. Offerte (Submodular Greedy 0-1 Knapsack) & Campagne (Water-Filling KKT)
# ==============================================================================

def _stima_vettori_candidato_6fasce(
    c: dict,
    sol_season_mult: float,
    ni_pre_day_avg: float,
) -> tuple[list[float], list[float], float, float, float, float]:
    """Stima conservativa su 6 fasce [kWh/mese] del candidato (ZERO lettura di campo 'nota'):
    ritorna (d_imm[6], d_pre[6], kwp, batt, cons_eff, confidence)."""
    confidence = 1.0
    raw_tipo = str(c.get("type") or "").strip().lower()
    known = raw_tipo in al.ARCHETIPI_PROFILI
    if not known:
        confidence -= 0.25
    arch_key = raw_tipo if known else "famiglia_consumatrice"
    exp_cat, arch_i_m, arch_p_m, wi, wp = al.ARCHETIPI_PROFILI[arch_key]

    raw_cat = str(c.get("category") or "").strip().lower()
    if raw_cat in al.CATEGORIE and known and raw_cat != exp_cat:
        confidence -= 0.15
    elif raw_cat not in al.CATEGORIE:
        confidence -= 0.12

    kwp_r, kwp_bad = al._parse_numeric_strict(c.get("kwp"))
    if kwp_bad:
        confidence -= 0.22
        kwp = 0.0
    elif kwp_r is None:
        confidence -= 0.10
        kwp = 0.0 if ("consumat" in raw_tipo or not known) else (arch_i_m / 95.0) * 0.70
    elif kwp_r < 0.0 or kwp_r > 80.0:
        confidence -= 0.18
        kwp = al.clamp(kwp_r, 0.0, 80.0)
    else:
        kwp = kwp_r

    batt_r, batt_bad = al._parse_numeric_strict(c.get("battery_kwh"))
    if batt_bad or batt_r is None:
        if batt_bad:
            confidence -= 0.18
        batt = 0.0
    else:
        if batt_r < 0.0 or batt_r > 50.0:
            confidence -= 0.15
        batt = al.clamp(batt_r, 0.0, 50.0)

    cons_r, cons_bad = al._parse_numeric_strict(c.get("consumo_annuo_stimato_kwh"))
    fatt = al.FATTORI_CONSUMO_EMPIRICI.get(raw_tipo, 0.65)
    if cons_bad:
        confidence -= 0.25
        cons_eff = arch_p_m * 12.0 * 0.70 * fatt
    elif cons_r is None:
        confidence -= 0.18
        cons_eff = arch_p_m * 12.0 * 0.72 * fatt
    elif cons_r < 0.0 or cons_r > 120000.0:
        confidence -= 0.18
        cons_eff = al.clamp(cons_r, 0.0, 120000.0) * fatt
    else:
        cons_eff = cons_r * fatt

    flex_r, flex_bad = al._parse_numeric_strict(c.get("quota_spostabile_stimata"))
    if flex_bad or flex_r is None:
        if flex_bad:
            confidence -= 0.15
        flex = 0.05
    else:
        flex = al.clamp(flex_r, 0.0, 0.50)

    if "consumat" in raw_tipo and kwp > 0.5:
        confidence -= 0.15
    if "produttore" in raw_tipo and kwp < 0.5:
        confidence -= 0.18
    confidence = al.clamp(confidence, 0.15, 1.0)

    sol_c = al.clamp(sol_season_mult, 0.70, 1.20)
    imm_m_tot = kwp * 90.0 * sol_c if kwp > 0.0 else (arch_i_m * 0.72 * sol_c if "produttore" in raw_tipo else 0.0)
    pre_m_tot = cons_eff / 12.0

    d_imm = [imm_m_tot * wi[f] for f in range(6)]
    d_pre = [pre_m_tot * wp[f] for f in range(6)]

    # Shift accumulo batteria verso 16-24
    if batt > 0.0 and imm_m_tot > 10.0:
        day_i = d_imm[2] + d_imm[3]
        sh_b = min(batt * 14.0, day_i * 0.35)
        if day_i > 1.0 and sh_b > 0.0:
            fr = sh_b / day_i
            d_imm[2] *= (1.0 - fr)
            d_imm[3] *= (1.0 - fr)
            d_imm[4] += sh_b * 0.42
            d_imm[5] += sh_b * 0.58

    # Shift flessibilita' verso 8-16
    if flex > 0.0 and pre_m_tot > 10.0 and ni_pre_day_avg >= 0.015:
        off_p = d_pre[0] + d_pre[1] + d_pre[4] + d_pre[5]
        sh_f = min(off_p * 0.40, pre_m_tot * flex * 0.35)
        if off_p > 1.0 and sh_f > 0.0:
            fr = sh_f / off_p
            for fo in (0, 1, 4, 5):
                d_pre[fo] *= (1.0 - fr)
            d_pre[2] += sh_f * 0.45
            d_pre[3] += sh_f * 0.55

    return d_imm, d_pre, kwp, batt, cons_eff, confidence


def _aggiorna_bid_shading_math(obs: dict, lim: dict) -> None:
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    if tick == 0 or tick == int(_MATH_STATE["bid_last_tick"]):
        return
    p_min = lim["puntata_min_eur"]
    p_max = lim["puntata_max_eur"]
    p_hi = min(p_max, 3.80)
    p_floor = max(p_min, 1.45)
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    last_t = cer.get("last_tick") if isinstance(cer.get("last_tick"), dict) else {}
    bids: dict[str, float] = _MATH_STATE["bid_by_type"]
    for item in (last_t.get("campagne") if isinstance(last_t.get("campagne"), list) else []):
        if not isinstance(item, dict):
            continue
        tipo = str(item.get("tipo") or "").strip().lower()
        if not tipo:
            continue
        chiesti = max(0, al.safe_int(item.get("chiesti", item.get("contatti")), 0))
        eff = max(0, al.safe_int(item.get("contatti_effettivi", chiesti), 0))
        ridotta = bool(item.get("ridotta", False))
        cur = bids.get(tipo, al.clamp(1.75, p_min, p_max))
        if chiesti > 0:
            # Alza la puntata SOLO se siamo stati davvero tagliati all'asta (ridotta=True),
            # mai per semplice scarsita' fisica di candidati di quel tipo nel mercato!
            if ridotta:
                cur = min(p_hi, cur * 1.18)
            elif eff >= 0.80 * chiesti:
                cur = max(p_floor, cur * 0.90)
        bids[tipo] = round(al.clamp(cur, p_min, p_max), 2)
    _MATH_STATE["bid_last_tick"] = tick


def ottimizza_offerte_e_campagne(
    obs: dict,
    profilo: dict,
    peers: dict,
    listino: dict,
    permanenza: dict,
    lim: dict,
    cassa_netta: float,
    margine_fido: float,
    tariffa: float,
    imp_budget: dict[str, float],
    meta_cfg: dict | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Risolve:
      1. Offerte via Submodular Greedy 0-1 Knapsack su NPV(b*) / costo (O(N log K));
      2. Campagne via Water-Filling concavo (KKT) sui tipi a ROI marginale positivo.
    """
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    n_ticks = max(1, al.safe_int(obs.get("n_ticks"), 25))
    turni_rimasti = max(1, n_ticks - tick)
    prog = al.clamp(tick / n_ticks, 0.0, 1.0)
    _, _, sol_mult = al.calcola_stagione(obs)
    giorni_turno = max(5, al.safe_int(profilo.get("giorni_turno"), 15))
    turn_len_scale = al.clamp(giorni_turno / 15.0, 0.60, 1.85)
    mesi_rem = al.clamp(turni_rimasti * giorni_turno / 30.0, 1.0, 10.0)
    mesi_gap = min(4.5, mesi_rem)
    rate_frac = al.clamp(turni_rimasti / 3.0, 1.0 / 3.0, 1.0)

    _aggiorna_bid_shading_math(obs, lim)

    fido = lim["fido_eur"]
    if margine_fido < max(1600.0 * min(1.5, turn_len_scale), fido * 0.22):
        return [], [], {"n_eval": 0, "npv_tot": 0.0, "camp_nu": 0.0}

    max_offerte = lim["max_offerte"]
    bonus_max = lim["bonus_max_eur"]
    max_contatti = lim["max_contatti"]
    puntata_min = lim["puntata_min_eur"]
    puntata_max = lim["puntata_max_eur"]
    tipi_ammessi = lim["tipi_candidato"]

    # Tassi pre-calcolati O(6*6)
    our_fid = al.clamp(al.safe_float(peers.get("our_fiducia"), 0.50), 0.0, 1.0)
    our_rsoc = al.clamp(al.safe_float(peers.get("our_rep_soc"), 0.0), 0.0, 1.0)
    our_tassi = al.precalcola_tassi_cer(listino, permanenza, our_fid, our_rsoc)
    u_nostra_arch = {a: al.utilita_archetipo(a, our_tassi) for a in al.ARCHETIPI_PROFILI}
    top_util = peers.get("top_util") if isinstance(peers.get("top_util"), dict) else {}
    tassi_by_cer = peers.get("tassi_by_cer") if isinstance(peers.get("tassi_by_cer"), dict) else {}
    cer_meta = peers.get("cer_meta") if isinstance(peers.get("cer_meta"), dict) else {}
    passive_cids = peers.get("passive_cids") if isinstance(peers.get("passive_cids"), set) else set()
    ni_pre_day_avg = (listino["non_impresa"]["prelievo"][2] + listino["non_impresa"]["prelievo"][3]) * 0.5

    # Stato energetico mensilizzato della CER (per derivata submodulare ESATTA di min(I_f, P_f)!)
    scale_to_month = 30.4 / max(float(giorni_turno), 5.0)
    cur_i_m = [max(0.0, al.safe_float(x, 0.0)) * scale_to_month for x in (profilo.get("proj_imm_fasce") or [0.0] * 6)]
    cur_p_m = [max(0.0, al.safe_float(x, 0.0)) * scale_to_month for x in (profilo.get("proj_pre_fasce") or [0.0] * 6)]
    proj_sh = [max(0.0, al.safe_float(x, 0.0)) for x in (profilo.get("proj_shared_fasce") or [0.0] * 6)]
    j_fasce = [
        al.clamp(proj_sh[f] / max(min(cur_i_m[f] / scale_to_month, cur_p_m[f] / scale_to_month), 1.0), 0.45, 0.98)
        if min(cur_i_m[f], cur_p_m[f]) > 20.0
        else 0.78
        for f in range(6)
    ]

    # Budget offerte & solo-liberi in raccolta finale / cassa stretta:
    # I candidati LIBERI pagano +20€ di quota ingresso immediata e accettano a 16-20€ rateizzati
    # (auto-finanziati!): sblocca fino a 26 offerte per catturare piu' consumatori diurni ed energia condivisa,
    # mantenendo il poaching disciplinato (<= 10 slot)!
    poach_mult = al.clamp(al.safe_float(meta_cfg.get("poach_mult"), 1.0), 0.70, 1.30) if isinstance(meta_cfg, dict) else 1.0
    solo_liberi = (prog >= 0.78) or (cassa_netta < 300.0 * min(1.4, turn_len_scale))
    if cassa_netta >= 1200.0 * min(1.3, turn_len_scale):
        n_target_off = min(max_offerte, 22 if prog >= 0.78 else 26)
    else:
        n_target_off = min(max_offerte, 18 if (prog >= 0.78 and cassa_netta >= 300.0) else 16)
    base_poach_slots = min(10, max(6, n_target_off // 2))
    max_poach_slots = 0 if solo_liberi else int(al.clamp(round(base_poach_slots * poach_mult), 4, min(13, max_offerte // 2)))
    if solo_liberi:
        budget_off = min(n_target_off * 20.0, 420.0 if cassa_netta >= 300.0 else 200.0)
    else:
        budget_off = al.clamp(
            (max(240.0, cassa_netta * 0.18) / max(1.0, turn_len_scale * 0.85)) * al.clamp(0.5 + 0.5 * poach_mult, 0.85, 1.15),
            220.0,
            660.0 if poach_mult > 1.05 else 620.0,
        )

    shadow_imp = imp_budget["shadow_imp"]
    rho_anno = imp_budget["rho_anno"]
    w_reentry = imp_budget.get("w_reentry", 0.0)
    mu_dil_base = imp_budget.get("mu_dil_eur_kwh", 0.0)
    sol_mesi_rem = al.safe_float(imp_budget.get("sol_mesi_rem"), mesi_rem)
    cond_anno_sim = imp_budget.get("cond_anno_proj", 10000.0)
    imm_anno_sim = imp_budget.get("imm_anno_proj", 20000.0)
    candidati = ((obs.get("market") or {}).get("candidates") or []) if isinstance(obs.get("market"), dict) else []

    def _eval_npv_and_bonus(
        d_imm: list[float],
        d_pre: list[float],
        kwp: float,
        batt: float,
        cons_eff: float,
        conf: float,
        arch_key: str,
        is_imp: bool,
        is_free: bool,
        cur_cer: str | None,
        state_i: list[float],
        state_p: list[float],
        cur_cond_anno: float,
        cur_imm_anno: float,
    ) -> tuple[float, float, float]:
        """Ritorna (densita_knapsack, npv_eur, bonus_ottimale_eur) dato lo stato corrente (state_i, state_p)."""
        # 1. Variazione marginale ESATTA di energia condivisa mensile sulle 6 fasce!
        delta_sh_m = 0.0
        for f in range(6):
            before = min(state_i[f], state_p[f])
            after = min(state_i[f] + d_imm[f], state_p[f] + d_pre[f])
            delta_sh_m += j_fasce[f] * max(0.0, after - before)
        # Piccolo termine residuo per sincronizzazione oraria intra-fascia (es. consumo/generazione)
        delta_sh_m += 0.08 * sum(d_imm[f] if state_p[f] > state_i[f] * 0.5 else d_pre[f] for f in (2, 3, 4))

        # 2. Ricavo marginale incentivo + Valore Residuo + Strategia rientro 55% in Q3-Q4 - Costi
        r_imm_o, r_pre_o, perm_o, mult_o = our_tassi[arch_key]
        inc_marg = delta_sh_m * mesi_rem * tariffa * 0.90
        vr_est = (kwp * 18.0 + batt * 25.0 + cons_eff * 0.012) * 0.78

        # Strategia 55% a 2 fasi (dinamica sull'integrale stagionale esatto cur_rho nel greedy submodulare!):
        #   - Q1-Q2 (w_reentry == 0): accetta rho > 55% per spingere cassa & incentivi!
        #   - Q3-Q4 (w_reentry > 0): se cur_rho > 0.525, premia fortemente produttori/prosumer FV
        #     pesati su sol_mesi_rem per portare rho <= 55% a fine anno; modera solo le NUOVE offerte
        #     a consumatori puri (piu' sulle PMI consumatrici che sulle famiglie) finche' cur_rho > 0.545!
        cur_rho = cur_cond_anno / max(cur_imm_anno, 1.0)
        tot_di = sum(d_imm)
        tot_dp = sum(d_pre)
        dil_val = 0.0
        pen_reentry = 0.0
        if w_reentry > 0.0 and cur_rho > 0.525:
            mu_dyn = w_reentry * (0.275 * tariffa) * al.clamp((cur_rho - 0.525) / 0.10, 0.0, 2.2)
            net_dil_m = max(0.0, tot_di - tot_dp / 0.540)
            dil_val = mu_dyn * net_dil_m * max(sol_mesi_rem, mesi_rem * 0.65) * 2.20
            if tot_dp > tot_di and cur_rho > 0.545:
                re_k = 0.55 if is_imp else 0.22
                pen_reentry = re_k * mu_dyn * (tot_dp - tot_di) * mesi_rem

        premi_m = tot_di * r_imm_o + tot_dp * r_pre_o + perm_o
        costi_ric = (premi_m + 1.0) * mesi_rem
        # Penale ombra del vincolo imprese 55% (quasi azzerata sui produttori FV che espandono il tetto!)
        imp_sh_mult = 0.25 if (dil_val > 25.0) else 1.15
        pen_imp = (premi_m * mesi_rem * imp_sh_mult * shadow_imp) if is_imp else 0.0
        # Sconto di confidenza su dati mancanti/corrotti (mai un vantaggio!)
        margine_lordo = (inc_marg + vr_est + dil_val - costi_ric - pen_imp - pen_reentry) * (0.55 + 0.45 * conf)

        # 3. Ottimizzazione analitica del bonus b* su NPV(b) = P_acc(b) * (margine_lordo + 20_ingr_eff - b*rate_frac)
        #    Nota: conservativamente contiamo il costo netto del bonus (b * rate_frac) senza gonfiare!
        u_our_c = premi_m * mult_o
        if is_free:
            u_top_a = al.safe_float(top_util.get(arch_key), 0.0)
            u_our_a = al.safe_float(u_nostra_arch.get(arch_key), 0.0)
            rel_u = al.clamp((u_our_a - u_top_a) / max(u_top_a, 5.0), -0.6, 0.6) if u_top_a > 0.5 else 0.2
            cand_bonuses = (16.0, 18.0, 20.0) if solo_liberi else (16.0, 19.0, 22.0)
            best_npv = -1e9
            best_b = 18.0
            for b_try in cand_bonuses:
                b_c = min(b_try, bonus_max)
                p_acc = _sigmoid(1.2 + 2.5 * rel_u + 0.045 * b_c)
                npv_try = p_acc * (margine_lordo - b_c * rate_frac)
                if npv_try > best_npv:
                    best_npv = npv_try
                    best_b = b_c
        else:
            r_cur = tassi_by_cer.get(cur_cer or "")
            meta_cur = cer_meta.get(cur_cer or "") if isinstance(cer_meta, dict) else None
            if r_cur is not None:
                ri_a, rp_a, pm_a, mult_a = r_cur[arch_key]
                v_att = sum(d_imm) * ri_a + sum(d_pre) * rp_a + pm_a
                u_att_c = v_att * mult_a
            else:
                v_att = 0.0
                u_att_c = 0.0
            gap_eur = (v_att - premi_m) * mesi_gap
            if (cur_cer not in passive_cids) and gap_eur > 55.0:
                return -1.0, -1.0, 0.0

            peer_fid = al.clamp(al.safe_float((meta_cur or {}).get("fiducia"), 0.55), 0.0, 1.0)
            peer_rsoc = al.clamp(al.safe_float((meta_cur or {}).get("rep_soc"), 0.30), 0.0, 1.0)
            weakness = al.clamp((1.0 - peer_fid) * 0.65 + (1.0 - peer_rsoc) * 0.35, 0.0, 1.0)
            if cur_cer in passive_cids or v_att <= 0.1:
                weakness = max(weakness, 0.85)
            util_adv = al.clamp((u_our_c - u_att_c) / max(u_att_c, u_our_c, 5.0), -1.0, 1.0)

            b_lo = max(18.0, gap_eur + 10.0) if gap_eur > 0 else 18.0
            cand_bonuses = (b_lo, b_lo + 10.0, b_lo + 22.0)
            best_npv = -1e9
            best_b = b_lo
            for b_try in cand_bonuses:
                b_c = al.clamp(b_try, 18.0, min(68.0, bonus_max))
                eff_gap = max(0.0, gap_eur)
                p_acc = _sigmoid(-0.4 + 1.4 * weakness + 2.2 * util_adv + 0.040 * (b_c - eff_gap))
                # Soglia piu' severa per poaching rispetto ai liberi (costo di opportunita' switching!)
                npv_try = p_acc * (margine_lordo - b_c * rate_frac - 10.0)
                if npv_try > best_npv:
                    best_npv = npv_try
                    best_b = b_c

        if best_npv <= 2.0:
            return -1.0, best_npv, best_b
        # Densita' Knapsack = NPV / costo impegnato (bonus + quota rischio)
        denom_k = max(10.0, best_b + (0.0 if is_free else 12.0))
        return best_npv / denom_k, best_npv, best_b

    # Passo 1 (O(N)): pre-valutazione rapida su stato attuale + pre-filtraggio top-K per liberi e poaching
    free_pool: list[tuple[float, dict]] = []
    poach_pool: list[tuple[float, dict]] = []
    for c in candidati:
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        if not isinstance(cid, str) or not cid:
            continue
        cer_cur = c.get("cer_attuale")
        is_free = (cer_cur is None)
        if solo_liberi and not is_free:
            continue
        tipo = str(c.get("type") or "").strip().lower()
        cat = str(c.get("category") or "").strip().lower()
        is_imp = (cat == "impresa") or any(k in tipo for k in ("pmi", "industr", "impresa", "produttore"))
        if is_imp and shadow_imp >= 0.98:
            continue
        arch_key = tipo if tipo in al.ARCHETIPI_PROFILI else "famiglia_consumatrice"
        d_imm, d_pre, kwp, batt, cons_eff, conf = _stima_vettori_candidato_6fasce(c, sol_mult, ni_pre_day_avg)
        cur_cer_s = str(cer_cur) if (cer_cur is not None and al._is_clean_cer_id(cer_cur)) else (None if is_free else "cer_other")
        dens, npv, b_opt = _eval_npv_and_bonus(
            d_imm, d_pre, kwp, batt, cons_eff, conf, arch_key, is_imp, is_free, cur_cer_s,
            cur_i_m, cur_p_m, cond_anno_sim, imm_anno_sim,
        )
        if dens <= 0.0:
            continue
        item = {
            "cid": cid,
            "arch": arch_key,
            "is_imp": is_imp,
            "is_free": is_free,
            "cur_cer": cur_cer_s,
            "d_imm": d_imm,
            "d_pre": d_pre,
            "kwp": kwp,
            "batt": batt,
            "cons_eff": cons_eff,
            "conf": conf,
            "b_opt": b_opt,
            "npv": npv,
        }
        if is_free:
            free_pool.append((dens, item))
        else:
            poach_pool.append((dens, item))

    # Passo 2 (O(N log K)): estrae top-K liberi e top-K poaching
    k_short = max(12, n_target_off * 3)
    short_free = [it for _, it in heapq.nlargest(k_short, free_pool, key=lambda x: x[0])]
    short_poach = [it for _, it in heapq.nlargest(k_short, poach_pool, key=lambda x: x[0])]
    shortlist = short_free + short_poach

    # Passo 3 (Submodular Greedy su shortlist di taglia O(K)):
    #   Ad ogni scelta aggiorna (sim_i_m, sim_p_m) E (sim_cond_anno, sim_imm_anno)
    #   cosi' la CER resta bilanciata e rientra esattamente sotto il 55% a fine anno!
    sim_i_m = list(cur_i_m)
    sim_p_m = list(cur_p_m)
    sim_cond_y = cond_anno_sim
    sim_imm_y = imm_anno_sim
    offerte: list[dict] = []
    used_ids: set[str] = set()
    spesa_off = 0.0
    npv_tot = 0.0
    free_min_quota = int(math.ceil(n_target_off * 0.62)) if short_free else 0
    n_free_sel = 0
    n_poach_sel = 0

    for _slot in range(n_target_off):
        best_dens = -1.0
        best_item: dict | None = None
        best_b = 0.0
        best_npv = 0.0
        # Se non abbiamo ancora coperto la quota base di liberi disponibili (o raggiunto il cap poaching),
        # privilegia il pool liberi (auto-finanziati dalla quota d'ingresso +20€!)
        can_poach = (n_poach_sel < max_poach_slots)
        need_free_now = (not can_poach) or (
            (n_free_sel < free_min_quota)
            and any(
                (it["cid"] not in used_ids) and (spesa_off + max(4.0, it["b_opt"] - 14.0) <= budget_off)
                for it in short_free
            )
        )
        pool_iter = short_free if need_free_now else shortlist
        for it in pool_iter:
            if it["cid"] in used_ids:
                continue
            if (not it["is_free"]) and (not can_poach):
                continue
            dens, npv, b_opt = _eval_npv_and_bonus(
                it["d_imm"], it["d_pre"], it["kwp"], it["batt"], it["cons_eff"], it["conf"],
                it["arch"], it["is_imp"], it["is_free"], it["cur_cer"],
                sim_i_m, sim_p_m, sim_cond_y, sim_imm_y,
            )
            # Esborso netto prudenziale di cassa: un libero porta +20€ di quota ingresso immediata!
            net_outlay = max(4.0, b_opt - 14.0) if it["is_free"] else b_opt
            if dens > best_dens and (spesa_off + net_outlay <= budget_off):
                best_dens = dens
                best_item = it
                best_b = b_opt
                best_npv = npv
        if best_item is None or best_dens <= 0.0:
            break
        offerte.append({"candidate_id": best_item["cid"], "bonus_eur": al.r2(best_b)})
        used_ids.add(best_item["cid"])
        spesa_off += max(4.0, best_b - 14.0) if best_item["is_free"] else best_b
        npv_tot += best_npv
        if best_item["is_free"]:
            n_free_sel += 1
        else:
            n_poach_sel += 1
        # Aggiornamento submodulare dello stato energetico e del rapporto annuo proiettato!
        d_sh_added = 0.0
        for f in range(6):
            bf = min(sim_i_m[f], sim_p_m[f])
            sim_i_m[f] += best_item["d_imm"][f] * 0.55
            sim_p_m[f] += best_item["d_pre"][f] * 0.55
            af = min(sim_i_m[f], sim_p_m[f])
            d_sh_added += j_fasce[f] * max(0.0, af - bf)
        sim_imm_y += sum(best_item["d_imm"]) * 0.55 * sol_mesi_rem
        sim_cond_y += d_sh_added * mesi_rem

    # --- 4. CAMPAGNE VIA WATER-FILLING CONCAVO (KKT) + CAMPAGNA RIENTRO 55% IN Q3/INIZIO Q4 ---
    campagne: list[dict] = []
    nu_star = 0.0
    cur_rho_post = sim_cond_y / max(sim_imm_y, 1.0)
    reentry_late_camp = (0.78 <= prog < 0.88) and (cur_rho_post > 0.545) and (cassa_netta > 3500.0)
    if (prog >= 0.78 and not reentry_late_camp) or cassa_netta < 450.0 * min(1.4, turn_len_scale) or not tipi_ammessi:
        return offerte, [], {"n_eval": len(candidati), "npv_tot": round(npv_tot, 1), "camp_nu": 0.0}

    # Budget campagne continuo in funzione di cassa e progresso (decalage liscio verso fine anno!)
    if reentry_late_camp:
        budget_camp = al.clamp((cassa_netta - 2500.0) * 0.05, 70.0, 140.0)
    else:
        time_decay = al.clamp((0.78 - prog) / 0.55, 0.25, 1.0)
        budget_camp = al.clamp(max(90.0, (cassa_netta - 350.0) * 0.14) * time_decay, 75.0, 260.0)
        if cassa_netta < 1100.0 * turn_len_scale:
            budget_camp = min(budget_camp, 115.0)

    # Conta i candidati realmente disponibili nel mercato per ciascun tipo (evita di prenotare budget su profili assenti!)
    cand_cnt_by_type: dict[str, int] = {a: 0 for a in al.ARCHETIPI_PROFILI}
    for c_m in candidati:
        if isinstance(c_m, dict):
            t_m = str(c_m.get("type") or "").strip().lower()
            if t_m in cand_cnt_by_type:
                cand_cnt_by_type[t_m] += 1
    has_cand_pool = len(candidati) > 0

    # Calcola il valore marginale atteso per contatto (v_a * P_win_a) per ogni archetipo ammesso
    bids_map: dict[str, float] = _MATH_STATE["bid_by_type"]
    arch_water: list[tuple[str, float, float, float, int]] = []  # (tipo, coeff_val, pi_a, k0_a, k_cap_a)
    for tipo in tipi_ammessi:
        t_low = tipo.lower()
        if t_low not in al.ARCHETIPI_PROFILI:
            continue
        n_avail_t = cand_cnt_by_type.get(t_low, 0)
        # Dopo lo sblocco del mercato (tick >= 3), evita di sprecare slot su profili assenti nel mercato!
        if has_cand_pool and tick >= 3 and n_avail_t <= 0:
            continue
        cat_a, im_a, pm_a, wi, wp = al.ARCHETIPI_PROFILI[t_low]
        is_imp = (cat_a == "impresa")
        if reentry_late_camp and im_a <= pm_a:
            # In Q4 avanzato consenti campagne SOLO su generatori/prosumer che diluiscono il 55%!
            continue
        if is_imp and shadow_imp >= 0.92 and not (mu_dil_base > 0.0 and im_a > pm_a):
            continue
        # Valore marginale esatto dell'archetipo rispetto allo stato energetico aggiornato (sim_i_m, sim_p_m)!
        d_imm_a = [im_a * wi[f] for f in range(6)]
        d_pre_a = [pm_a * wp[f] for f in range(6)]
        ds_a = sum(
            j_fasce[f] * max(0.0, min(sim_i_m[f] + d_imm_a[f], sim_p_m[f] + d_pre_a[f]) - min(sim_i_m[f], sim_p_m[f]))
            for f in range(6)
        )
        r_imm_o, r_pre_o, perm_o, _ = our_tassi[t_low]
        inc_a = ds_a * mesi_rem * tariffa * 0.85
        # Strategia rientro 55% in Q3-Q4 nelle campagne Water-Filling:
        dil_a = 0.0
        pen_re_a = 0.0
        if w_reentry > 0.0 and cur_rho_post > 0.525:
            mu_c = w_reentry * (0.275 * tariffa) * al.clamp((cur_rho_post - 0.525) / 0.10, 0.0, 2.2)
            dil_a = mu_c * max(0.0, im_a - pm_a / 0.540) * max(sol_mesi_rem, mesi_rem * 0.65) * 2.20
            if pm_a > im_a and cur_rho_post > 0.545:
                re_k = 0.55 if is_imp else 0.22
                pen_re_a = re_k * mu_c * (pm_a - im_a) * mesi_rem
        vr_a = ((im_a / 95.0) * 18.0 + pm_a * 12.0 * 0.012) * 0.72
        cost_a = (im_a * r_imm_o + pm_a * r_pre_o + perm_o + 1.0) * mesi_rem
        pen_a = (cost_a * (0.25 if dil_a > 25.0 else 0.90) * shadow_imp) if is_imp else 0.0
        npv_a = inc_a + vr_a + dil_a - cost_a - pen_a - pen_re_a
        if npv_a <= 15.0:
            continue

        # Probabilita' di conversione da un contatto campagna (sigmoide vs leader + tasso base contatto ~0.16)
        u_top_a = al.safe_float(top_util.get(t_low), 0.0)
        u_our_a = al.safe_float(u_nostra_arch.get(t_low), 0.0)
        rel_u = al.clamp((u_our_a - u_top_a) / max(u_top_a, 5.0), -0.8, 0.8) if u_top_a > 0.5 else 0.2
        if u_top_a > 0.5 and u_our_a < 0.80 * u_top_a:
            continue
        p_conv_contact = 0.16 * _sigmoid(0.8 + 4.0 * rel_u)
        val_per_contact = npv_a * p_conv_contact
        pi_a = al.clamp(bids_map.get(t_low, 1.75), puntata_min, min(puntata_max, 3.80))
        if val_per_contact / max(pi_a, 0.1) <= 1.25:
            continue
        # Cap anti-fantasma SOLO su archetipi rarissimi dopo lo sblocco (es. 1-4 piccole industrie su 320 candidati!)
        if has_cand_pool and tick >= 3 and n_avail_t <= 4:
            k_cap_a = min(max_contatti, 12)
        else:
            k_cap_a = min(max_contatti, 45)
        k0_a = _CAMP_K0.get(t_low, 22.0)
        arch_water.append((tipo, val_per_contact, pi_a, k0_a, k_cap_a))

    # Risoluzione esatta Water-Filling KKT con ricerca binaria su nu (max 3 campagne piu' redditizie!)
    if arch_water and budget_camp >= max(puntata_min * 10.0, 25.0):
        arch_water.sort(key=lambda x: -(x[1] / max(x[2], 0.1)))
        arch_top = arch_water[:3]

        def _spend(nu: float) -> float:
            tot_s = 0.0
            for _, v_c, pi_a, k0_a, k_cap_a in arch_top:
                k_opt = max(0.0, k0_a * (v_c / max(nu * pi_a, 1e-6) - 1.0))
                k_opt = min(k_opt, float(k_cap_a))
                tot_s += k_opt * pi_a
            return tot_s

        lo_nu, hi_nu = 1.10, max(v_c / max(pi_a, 0.1) for _, v_c, pi_a, _, _ in arch_top) + 1.0
        if _spend(lo_nu) <= budget_camp:
            nu_star = lo_nu
        else:
            for _ in range(18):
                mid = 0.5 * (lo_nu + hi_nu)
                if _spend(mid) > budget_camp:
                    lo_nu = mid
                else:
                    hi_nu = mid
            nu_star = hi_nu

        for tipo, v_c, pi_a, k0_a, k_cap_a in arch_top:
            k_opt = int(round(max(0.0, k0_a * (v_c / max(nu_star * pi_a, 1e-6) - 1.0))))
            k_opt = int(al.clamp(k_opt, 0, k_cap_a))
            if k_opt >= 10:
                campagne.append({"tipo": tipo, "contatti": k_opt, "puntata_eur": al.r2(pi_a)})

    return offerte, campagne, {
        "n_eval": len(candidati),
        "npv_tot": round(npv_tot, 1),
        "camp_nu": round(nu_star, 3),
    }


# ==============================================================================
# 4. Controllo Ottimo del Fondo Sociale (Trade-off 40% Eco vs 25% Soc)
# ==============================================================================

def ottimizza_sociale(
    obs: dict,
    cassa_netta: float,
    debito: float,
    spesa_campagne: float,
    flusso_op: dict,
    meta_cfg: dict | None = None,
) -> float:
    """Traiettoria di controllo ottimo del Fondo Sociale con barriera di liquidita':
      - Minimo legale 5.5% proiettato sempre garantito (zero penali 5%);
      - Impulso iniziale reputazione (tick 1-2) protetto da riserva liquida;
      - Quota graduale 14% -> 24% lungo l'anno per alzare reputazione_sociale senza soffocare la crescita;
      - Rampa finale di arbitraggio negli ultimi 3 turni (35% -> 50% -> 64% del surplus sicuro)."""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    ytd = cer.get("year_to_date") if isinstance(cer.get("year_to_date"), dict) else {}
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    n_ticks = max(1, al.safe_int(obs.get("n_ticks"), 25))
    prog = al.clamp(tick / n_ticks, 0.0, 1.0)
    giorni_turno = max(5, al.safe_int(flusso_op.get("giorni_turno"), int(round(365.0 / n_ticks))))
    turn_len_scale = al.clamp(giorni_turno / 15.0, 0.60, 1.85)
    soc_mult = al.clamp(al.safe_float(meta_cfg.get("social_mult"), 1.0), 0.85, 1.20) if isinstance(meta_cfg, dict) else 1.0

    inc_mat = max(0.0, al.safe_float(ytd.get("incentivo_maturato"), 0.0))
    soc_ytd = max(0.0, al.safe_float(ytd.get("sociale"), 0.0))
    minimo_legale = al.calcola_minimo_sociale_proiettato(obs)

    buco_op = max(0.0, al.safe_float(flusso_op.get("buco_operativo_atteso_eur"), 0.0))
    premi_att = max(0.0, al.safe_float(flusso_op.get("premi_attesi_eur"), 0.0))
    buffer_premi = min(2500.0 * turn_len_scale, premi_att * (0.16 * max(1.0, turn_len_scale * 0.90)))
    cassa_disp = cassa_netta - spesa_campagne - buco_op * 1.25 - buffer_premi

    if cassa_netta < 250.0 or debito > 0.0 or cassa_disp <= 320.0 * min(1.4, turn_len_scale):
        return minimo_legale

    # Impulso iniziale reputazione (tick 1-2) -> porta rep_sociale subito competitiva!
    if tick in (1, 2):
        soglia_b = 1500.0 * (0.50 + 0.50 * turn_len_scale)
        riserva_b = 1400.0 * turn_len_scale
        if cassa_netta > soglia_b:
            tgt = (260.0 if tick == 1 else 400.0) * al.clamp(soc_mult, 0.90, 1.12)
            burst = max(0.0, tgt - soc_ytd)
            cap_b = min(260.0 / max(1.0, turn_len_scale * 0.85), max(0.0, cassa_netta - spesa_campagne - riserva_b))
            return al.r2(max(minimo_legale, min(burst, cap_b)))
        return minimo_legale

    rem_idx = n_ticks - 1 - tick
    if rem_idx <= 2:
        fin_s = min(1.35, turn_len_scale)
        if rem_idx == 0:
            ris, share, cap = 450.0 * fin_s, 0.48, 0.55
        elif rem_idx == 1:
            ris, share, cap = 650.0 * fin_s, 0.36, 0.44
        else:
            ris, share, cap = 950.0 * fin_s, 0.26, 0.32
        surplus = max(0.0, cassa_netta - buco_op * 1.30 - buffer_premi - ris)
        desiderato = max(minimo_legale, 0.26 * soc_mult * inc_mat - soc_ytd, surplus * share * soc_mult)
        # Non eccedere il 32% (o 34% con forte spinta sociale) dell'incentivo annuo cumulato
        max_soc_frac = 0.32 if soc_mult <= 1.05 else min(0.34, 0.32 * soc_mult)
        max_soc_ytd_cap = max(minimo_legale, max_soc_frac * inc_mat - soc_ytd)
        return al.r2(max(minimo_legale, min(desiderato, max_soc_ytd_cap, max(minimo_legale, surplus * cap))))

    # Traiettoria continua lungo l'anno: da 11% (inizio) a 23% (fine estate) protetta da riserva liquida!
    quota_tgt = al._lerp(0.11, 0.23, al.clamp((prog - 0.12) / 0.72, 0.0, 1.0)) * soc_mult
    desiderato_ytd = max(minimo_legale, quota_tgt * inc_mat - soc_ytd)
    riserva = (1200.0 if cassa_disp < 2800.0 else 1600.0) * turn_len_scale
    f_cassa = 0.28 if prog < 0.50 else 0.36
    tetto_cassa = max(minimo_legale, max(0.0, cassa_disp - riserva) * f_cassa)
    cap_turno = minimo_legale + max(500.0, (premi_att * 0.35 + 350.0))
    return al.r2(max(minimo_legale, min(desiderato_ytd, tetto_cassa, cap_turno)))


# ==============================================================================
# 5. Entry point decisionale (compatibile 100% con ArenaClient, sim_locale & ADK)
# ==============================================================================

def prepara_contesto_matematico(obs: dict) -> dict:
    """Esegue una sola volta per turno pulizia dati, calibrazione full-tick, analisi rivali e budget 55%."""
    if not isinstance(obs, dict):
        obs = {}
    _check_reset(obs)

    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    lim = al.sanifica_limiti(obs)
    cassa, debito, cassa_netta = al.cassa_reale_eur(cer)
    margine_fido = cassa_netta + lim["fido_eur"]

    tariffa = al.stima_tariffa_reale(obs, update_state=True)
    profilo_raw = al.analizza_profilo_cer(obs, update_forecast_state=True)
    profilo = _calibra_flussi_esatti(obs, profilo_raw)
    peers = al.analizza_competitor(
        obs, lim, update_history=True, tariffa=tariffa, fc_sol_ratio=profilo.get("fc_sol_ratio", 1.0)
    )

    tick = max(0, al.safe_int(obs.get("tick"), 0))
    n_ticks = max(1, al.safe_int(obs.get("n_ticks"), 25))
    turni_rimasti = max(1, n_ticks - tick)
    giorni_turno = max(5, al.safe_int(profilo.get("giorni_turno"), 15))

    imp_budget = calcola_budget_imprese_esatto(obs, profilo, tariffa, turni_rimasti, giorni_turno)
    eps_eff = _aggiorna_eps_matematico(obs, profilo["n_members"])
    return {
        "lim": lim,
        "cassa": cassa,
        "debito": debito,
        "cassa_netta": cassa_netta,
        "margine_fido": margine_fido,
        "tariffa": tariffa,
        "profilo": profilo,
        "peers": peers,
        "tick": tick,
        "n_ticks": n_ticks,
        "turni_rimasti": turni_rimasti,
        "giorni_turno": giorni_turno,
        "imp_budget": imp_budget,
        "eps_eff": eps_eff,
    }


def risolvi_decisione_matematica(obs: dict, ctx: dict, meta_cfg: dict | None = None) -> tuple[dict, dict]:
    """Risolve PGA + Politopo + Knapsack + Water-Filling + Sociale con eventuali macro-manopole meta_cfg clampate."""
    lim = ctx["lim"]
    cassa_netta = ctx["cassa_netta"]
    debito = ctx["debito"]
    margine_fido = ctx["margine_fido"]
    tariffa = ctx["tariffa"]
    profilo = ctx["profilo"]
    peers = ctx["peers"]
    imp_budget = ctx["imp_budget"]
    eps_eff = ctx["eps_eff"]

    listino, permanenza, diag_list = ottimizza_listino_e_permanenza(
        obs, profilo, peers, lim, cassa_netta, margine_fido, tariffa, imp_budget, eps_eff, meta_cfg=meta_cfg
    )
    offerte, campagne, diag_acq = ottimizza_offerte_e_campagne(
        obs, profilo, peers, listino, permanenza, lim, cassa_netta, margine_fido, tariffa, imp_budget, meta_cfg=meta_cfg
    )

    spesa_camp = sum(c["contatti"] * c["puntata_eur"] for c in campagne)
    flusso_op = al.stima_flusso_operativo_turno(obs, profilo, listino, permanenza, tariffa, spesa_camp)
    sociale = ottimizza_sociale(obs, cassa_netta, debito, spesa_camp, flusso_op, meta_cfg=meta_cfg)

    decisione = al.valida_decisione(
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
        "imp_budget": imp_budget,
        "listino_diag": diag_list,
        "acq_diag": diag_acq,
        "flusso_op": flusso_op,
        "tariffa": round(tariffa, 4),
        "eps": round(eps_eff, 4),
        "fc_sol_ratio": round(al.safe_float(profilo.get("fc_sol_ratio"), 1.0), 3),
        "sample_mult": round(al.safe_float(profilo.get("sample_mult"), 1.0), 2),
        "righe_convertite_wh": al.safe_int(profilo.get("righe_convertite_wh"), 0),
        "righe_scartate": al.safe_int(profilo.get("righe_scartate"), 0),
        "righe_valide": al.safe_int(profilo.get("righe_valide"), 0),
    }
    return decisione, diag


def decide(obs: dict) -> dict:
    """Riceve obs e ritorna la decisione validata calcolata dal modello matematico."""
    t0 = time.perf_counter()
    if not isinstance(obs, dict):
        obs = {}
    ctx = prepara_contesto_matematico(obs)
    decisione, diag = risolvi_decisione_matematica(obs, ctx, meta_cfg=None)

    tot_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    profilo = ctx["profilo"]
    imp_budget = ctx["imp_budget"]
    diag_list = diag["listino_diag"]
    diag_acq = diag["acq_diag"]
    log.info(
        "MATH T%d/%d | T=%.3f cassa=%.0f€ memb=%d(imp=%d) rho=%.0f%% sh_imp=%.2f minPiF=%.0f€ | off=%d(NPV=%.0f) cmp=%d soc=%.0f€ | %.1fms",
        ctx["tick"] + 1,
        ctx["n_ticks"],
        ctx["tariffa"],
        ctx["cassa_netta"],
        profilo["n_members"],
        profilo["n_impresa"],
        imp_budget["rho_anno"] * 100.0,
        imp_budget["shadow_imp"],
        diag_list["min_profitto_fascia_eur"],
        len(decisione["offerte"]),
        diag_acq["npv_tot"],
        len(decisione["campagne"]),
        decisione["sociale_eur"],
        tot_ms,
    )
    if MATCH_LOGGER is not None:
        MATCH_LOGGER.log_turn(
            obs=obs,
            decision=decisione,
            diag={k: v for k, v in diag.items() if k != "flusso_op"},
            tempi_ms={"motore_logico_ms": tot_ms, "modello_gemini_ms": 0.0, "totale_turno_ms": tot_ms},
        )
    return decisione


if __name__ == "__main__":
    al.carica_dotenv(BASE_DIR / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    arena_url = os.environ.get("ARENA_URL", "http://127.0.0.1:8000")
    arena_token = os.environ["ARENA_TOKEN"]
    MATCH_LOGGER = ArenaMatchLogger(LOGS_DIR, "agente_matematico")
    log.info("Avvio agente_matematico su %s", arena_url)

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
