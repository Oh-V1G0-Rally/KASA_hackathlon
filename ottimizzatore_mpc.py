"""MPC stocastico leggero per CER Arena.

Il modello non presume di conoscere la funzione di scoring interna dell'Arena:
usa solo osservabili, prior prudenti e il motore logico come baseline.  Tutte le
candidate sono sanificate con ``valida_decisione`` e quelle che stimano un
superamento del fido vengono escluse prima della selezione.
"""
from __future__ import annotations

import copy
import itertools
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Iterable

import agente_logico as al


@dataclass(frozen=True)
class MPCConfig:
    candidates: int = 360
    scenarios: int = 45
    time_budget_s: float = 4.5
    risk_aversion: float = 1.0
    llm_risk_discount: float = 0.45


@dataclass(frozen=True)
class MPCState:
    cash: float
    debt: float
    credit_limit: float
    credit_margin: float
    tariff: float
    profile: dict[str, Any]
    peers: dict[str, Any]
    social_minimum: float
    tick: int
    ticks_left: int
    candidate_map: dict[str, dict[str, Any]]
    ranking: list[dict[str, Any]]


@dataclass(frozen=True)
class Scenario:
    solar: float
    price: float
    acquisition: float
    competition: float


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    return int(al.clamp(al.safe_int(os.environ.get(name), default), lo, hi))


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    return al.clamp(al.safe_float(os.environ.get(name), default), lo, hi)


def config_from_env() -> MPCConfig:
    return MPCConfig(
        candidates=_env_int("ARENA_MPC_CANDIDATES", 360, 8, 1200),
        scenarios=_env_int("ARENA_MPC_SCENARIOS", 45, 3, 125),
        time_budget_s=_env_float("ARENA_MPC_TIME_BUDGET_S", 4.5, 0.05, 8.0),
        risk_aversion=_env_float("ARENA_MPC_RISK_AVERSION", 1.0, 0.25, 4.0),
        llm_risk_discount=_env_float("ARENA_MPC_LLM_RISK_DISCOUNT", 0.45, 0.20, 1.0),
    )


def build_state(obs: dict, baseline: dict, profilo: dict | None = None, peers: dict | None = None) -> MPCState:
    """Costruisce uno stato esclusivamente numerico riusando le stime del motore."""
    cer = obs.get("cer") if isinstance(obs.get("cer"), dict) else {}
    cash, debt, net = al.cassa_reale_eur(cer)
    limits = al.sanifica_limiti(obs)
    profile = profilo or al.analizza_profilo_cer(obs, update_forecast_state=False)
    tariff = al.stima_tariffa_reale(obs, update_state=False)
    peer_data = peers or al.analizza_competitor(
        obs, limits, update_history=False, tariffa=tariff, fc_sol_ratio=profile.get("fc_sol_ratio", 1.0)
    )
    tick = max(0, al.safe_int(obs.get("tick"), 0))
    n_ticks = max(1, al.safe_int(obs.get("n_ticks"), 25))
    net_cash = cash if cash < 0.0 else cash - debt
    mix = al.analizza_mix_candidati(
        obs, profile, peer_data, limits, net_cash,
        listino=baseline["listino"], permanenza=baseline["permanenza"], tariffa=tariff,
    )
    return MPCState(
        cash=cash,
        debt=debt,
        credit_limit=limits["fido_eur"],
        credit_margin=net + limits["fido_eur"],
        tariff=tariff,
        profile=profile,
        peers=peer_data,
        social_minimum=al.calcola_minimo_sociale_proiettato(obs),
        tick=tick,
        ticks_left=max(0, n_ticks - tick - 1),
        candidate_map=mix.get("candidate_map") if isinstance(mix.get("candidate_map"), dict) else {},
        ranking=mix.get("ranking") if isinstance(mix.get("ranking"), list) else [],
    )


def _campaign_cost(decision: dict) -> float:
    return sum(al.safe_int(c.get("contatti"), 0) * al.safe_float(c.get("puntata_eur"), 0.0)
               for c in decision.get("campagne", []) if isinstance(c, dict))


def _offer_cost(decision: dict) -> float:
    # I bonus sono rateizzati nell'Arena: qui una quota prudente e immediata.
    return 0.35 * sum(al.safe_float(o.get("bonus_eur"), 0.0)
                      for o in decision.get("offerte", []) if isinstance(o, dict))


def _model_uncertainty_penalty(candidate: dict, baseline: dict, risk_aversion: float) -> float:
    """Penalizza cambi non supportati da una storia osservabile sufficiente.

    Il simulatore reale è ignoto: una modifica tariffaria ha effetti ritardati su
    churn e acquisizione. Il prior quindi mantiene il controller vicino alla policy
    collaudata finché non siano disponibili coefficienti online affidabili.
    """
    movement = 0.0
    for cat in al.CATEGORIE:
        for field in ("immissione", "prelievo"):
            movement += sum(abs(al.safe_float(a) - al.safe_float(b)) for a, b in zip(
                candidate["listino"][cat][field], baseline["listino"][cat][field]
            ))
    movement += 0.03 * abs(candidate["sociale_eur"] - baseline["sociale_eur"])
    movement += 0.20 * abs(_campaign_cost(candidate) - _campaign_cost(baseline))
    return risk_aversion * 3500.0 * movement


def _fasce_diurne_mpc(obs: dict) -> tuple[int, ...]:
    """16-20 è diurna solo nella finestra metà Q2 / inizio Q3."""
    ti = al.trimestre_e_transizione(obs)
    extended = (ti["q"] == 2 and ti["frac_in_q"] >= 0.45) or (ti["q"] == 3 and ti["frac_in_q"] <= 0.50)
    return (2, 3, 4) if extended else (2, 3)


def _scaled_candidate(base: dict, obs: dict, listino_scale: float = 1.0,
                      perm_scale: float = 1.0, social_scale: float = 1.0,
                      campaign_scale: float = 1.0, offer_scale: float = 1.0,
                      daytime_only: bool = False) -> dict:
    dec = copy.deepcopy(base)
    daytime_indices = _fasce_diurne_mpc(obs)
    for cat in al.CATEGORIE:
        for field in ("immissione", "prelievo"):
            vals = dec["listino"][cat][field]
            for i, value in enumerate(vals):
                if not daytime_only or i in daytime_indices:
                    vals[i] = al.safe_float(value) * listino_scale
    for key in ("non_impresa_eur_mese", "impresa_eur_mese"):
        dec["permanenza"][key] = al.safe_float(dec["permanenza"].get(key)) * perm_scale
    dec["sociale_eur"] = max(0.0, al.safe_float(dec.get("sociale_eur")) * social_scale)
    for c in dec.get("campagne", []):
        c["contatti"] = max(1, round(al.safe_int(c.get("contatti"), 1) * campaign_scale))
    for offer in dec.get("offerte", []):
        offer["bonus_eur"] = al.safe_float(offer.get("bonus_eur")) * offer_scale
    return al.valida_decisione(dec, obs)


def _candidate_from_suggestion(baseline: dict, obs: dict, suggestion: dict) -> dict | None:
    """Traduce un suggerimento già whitelistato in una candidata, mai in una decisione finale."""
    kind = suggestion.get("kind")
    direction = suggestion.get("direction")
    if direction not in {"up", "down"}:
        return None
    strength = int(al.clamp(al.safe_int(suggestion.get("strength"), 1), 1, 5))
    sign = 1.0 if direction == "up" else -1.0
    if kind == "listino_diurno":
        return _scaled_candidate(baseline, obs, listino_scale=1.0 + sign * .025 * strength, daytime_only=True)
    if kind == "acquisizione":
        return _scaled_candidate(baseline, obs, campaign_scale=1.0 + sign * .10 * strength,
                                 offer_scale=1.0 + sign * .07 * strength)
    if kind == "sociale":
        return _scaled_candidate(baseline, obs, social_scale=1.0 + sign * .06 * strength)
    if kind == "listino_serale":
        dec = copy.deepcopy(baseline)
        factor = 1.0 + sign * .025 * strength
        serale = (5,) if 4 in _fasce_diurne_mpc(obs) else (4, 5)
        for cat in al.CATEGORIE:
            for field in ("immissione", "prelievo"):
                for i in serale:
                    dec["listino"][cat][field][i] = al.safe_float(dec["listino"][cat][field][i]) * factor
        return al.valida_decisione(dec, obs)
    return None


def _top_ranked_offer_variants(state: MPCState, baseline: dict, obs: dict,
                               preferences: dict[str, Any] | None = None) -> list[dict]:
    """Crea poche varianti offerte dai top-K del ranking portfolio esistente.

    Non assegna punteggi propri ai candidati e non legge testo libero: riusa
    ``analizza_mix_candidati`` come fonte autorevole, sostituendo al massimo due
    offerte deboli con candidati top non ancora presenti.
    """
    limits = al.sanifica_limiti(obs)
    if limits["max_offerte"] <= 0:
        return []
    preferences = preferences if isinstance(preferences, dict) else {}
    ranking = state.ranking
    market = obs.get("market") if isinstance(obs.get("market"), dict) else {}
    candidates = market.get("candidates") if isinstance(market.get("candidates"), list) else []
    source_by_id = {c.get("id"): c for c in candidates if isinstance(c, dict) and isinstance(c.get("id"), str)}
    offered = {o.get("candidate_id") for o in baseline.get("offerte", []) if isinstance(o, dict)}
    focus = preferences.get("portfolio_focus")
    focus_terms = {
        "consumatori": ("consumat",), "prosumer": ("prosumer",), "produttori": ("produttore",),
    }
    ranking_depth = int(al.clamp(al.safe_int(preferences.get("ranking_depth"), 8), 2, 16))
    eligible: list[dict] = []
    for rec in ranking:
        if not isinstance(rec, dict):
            continue
        cid = rec.get("id")
        if not isinstance(cid, str) or cid in offered or cid not in source_by_id:
            continue
        score = al.safe_float(rec.get("mix_score"), 0.0)
        vcr = al.safe_float(rec.get("value_to_cost_ratio"), 0.0)
        is_free = bool(rec.get("is_free"))
        minimum_vcr = 0.45 if is_free else 0.95
        if score <= 0.0 or vcr < minimum_vcr or al.safe_float(rec.get("enterprise_risk"), 0.0) >= 0.75:
            continue
        eligible.append(rec)
        if len(eligible) >= ranking_depth:
            break
    if not eligible:
        return []

    if focus in focus_terms:
        terms = focus_terms[focus]
        eligible.sort(key=lambda rec: (not any(term in str(rec.get("type", "")).lower() for term in terms), -al.safe_float(rec.get("mix_score"), 0.0)))
    baseline_records = state.candidate_map
    old = list(baseline.get("offerte", []))
    old.sort(key=lambda o: al.safe_float((baseline_records.get(o.get("candidate_id")) or {}).get("mix_score"), 0.0))
    variants: list[dict] = []
    for replacements in (1, 2):
        if len(eligible) < replacements:
            continue
        dec = copy.deepcopy(baseline)
        offers = list(dec.get("offerte", []))
        remove_ids = {o.get("candidate_id") for o in old[:replacements]}
        offers = [o for o in offers if o.get("candidate_id") not in remove_ids]
        for rec in eligible[:replacements]:
            # Bonus prudente: liberi prima; il VCR del ranking governa l'ammissibilità.
            base_bonus = 15.0 if bool(rec.get("is_free")) else 20.0
            bonus = base_bonus + min(10.0, 7.0 * al.safe_float(rec.get("mix_score"), 0.0))
            offers.append({"candidate_id": rec["id"], "bonus_eur": min(bonus, limits["bonus_max_eur"])})
        dec["offerte"] = offers[:limits["max_offerte"]]
        variants.append(al.valida_decisione(dec, obs))
    return variants


def _campaign_focus_candidate(baseline: dict, obs: dict, preferences: dict[str, Any]) -> dict | None:
    """Variante con tipo campagna e ripartizione budget suggeriti, sempre da enum interno."""
    focus = preferences.get("campaign_focus")
    if focus not in {"consumatori", "prosumer", "produttori"}:
        return None
    terms = {"consumatori": ("consumat",), "prosumer": ("prosumer",), "produttori": ("produttore",)}[focus]
    limits = al.sanifica_limiti(obs)
    allowed = [t for t in limits["tipi_candidato"] if any(term in t.lower() for term in terms)]
    if not allowed or not baseline.get("campagne"):
        return None
    dec = copy.deepcopy(baseline)
    intensity = int(al.clamp(al.safe_int(preferences.get("campaign_intensity"), 3), 1, 5))
    scale = 0.70 + 0.15 * intensity
    for idx, campaign in enumerate(dec["campagne"]):
        campaign["tipo"] = allowed[idx % len(allowed)]
        campaign["contatti"] = max(1, round(al.safe_int(campaign.get("contatti"), 1) * scale))
    return al.valida_decisione(dec, obs)


def generate_candidates(state: MPCState, baseline: dict, budget: int, obs: dict,
                        suggestions: list[dict] | None = None,
                        preferences: dict[str, Any] | None = None) -> list[dict]:
    """Esplorazione locale: Gemini può ordinare candidate, non modificare l'output finale."""
    raw: list[dict] = [copy.deepcopy(baseline)]
    for suggestion in suggestions or []:
        candidate = _candidate_from_suggestion(baseline, obs, suggestion)
        if candidate is not None:
            raw.append(candidate)
    raw.extend(_top_ranked_offer_variants(state, baseline, obs, preferences))
    focused_campaign = _campaign_focus_candidate(baseline, obs, preferences)
    if focused_campaign is not None:
        raw.append(focused_campaign)
    if preferences:
        intensity = int(al.clamp(al.safe_int(preferences.get("campaign_intensity"), 3), 1, 5))
        bonus_share = int(al.clamp(al.safe_int(preferences.get("bonus_share"), 3), 1, 5))
        raw.append(_scaled_candidate(
            baseline, obs,
            campaign_scale=0.70 + 0.15 * intensity,
            offer_scale=0.70 + 0.10 * bonus_share,
        ))
    for list_scale in (0.94, 0.97, 1.03, 1.06):
        raw.append(_scaled_candidate(baseline, obs, listino_scale=list_scale, daytime_only=True))
    for perm_scale in (0.94, 1.04):
        raw.append(_scaled_candidate(baseline, obs, perm_scale=perm_scale))
    # Il sociale della baseline include la traiettoria annuale: l'MPC non lo riduce
    # localmente, perché un risparmio di un tick può causare una penale finale.
    for social_scale in (1.0, 1.15):
        raw.append(_scaled_candidate(baseline, obs, social_scale=social_scale))
    for camp_scale, offer_scale in ((0.75, 0.9), (1.0, 1.05), (0.9, 1.1)):
        raw.append(_scaled_candidate(baseline, obs, campaign_scale=camp_scale, offer_scale=offer_scale))
    # Griglia fattoriale locale: usa davvero il budget configurato senza ricerca
    # combinatoria illimitata. La griglia più ricca viene interrotta sia dal
    # numero di candidate sia dal budget temporale di select_decision().
    for ls, ps, ss, cs, os in itertools.product(
        (0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12),
        (0.96, 1.00, 1.04),
        (1.00, 1.06, 1.12, 1.18),
        (0.65, 0.85, 1.00, 1.15, 1.30),
        (0.85, 0.95, 1.05, 1.15),
    ):
        raw.append(_scaled_candidate(baseline, obs, ls, ps, ss, cs, os, True))
        if len(raw) >= budget:
            break
    unique: list[dict] = []
    seen: set[str] = set()
    for dec in raw:
        key = repr(dec)
        if key not in seen:
            seen.add(key)
            unique.append(dec)
        if len(unique) >= budget:
            break
    return unique


def make_scenarios(count: int) -> list[Scenario]:
    """Scenari rappresentativi sole/prezzo/acquisizione/competizione, senza RNG."""
    # 125 combinazioni: consentono un profilo finale più robusto dei 27 scenari
    # originari, mantenendo estremi sfavorevoli e favorevoli deterministici.
    solar = (0.62, 0.82, 1.0, 1.14, 1.28)
    price = (0.82, 0.93, 1.0, 1.08, 1.18)
    behavior = ((0.60, 1.25), (0.80, 1.12), (1.0, 1.0), (1.15, 0.90), (1.28, 0.80))
    grid = [Scenario(s, p, a, c) for s in solar for p in price for a, c in behavior]
    if count >= len(grid):
        return grid
    # preserva gli estremi e poi campiona uniformemente il resto.
    indices = [round(i * (len(grid) - 1) / max(1, count - 1)) for i in range(count)]
    return [grid[i] for i in dict.fromkeys(indices)]


def simulate_candidate(state: MPCState, candidate: dict, scenario: Scenario) -> dict[str, float]:
    """Un singolo passo predittivo; coefficienti deliberatamente conservativi e isolati."""
    p = state.profile
    imm = p.get("proj_imm_fasce") or p.get("imm_fasce") or [0.0] * 6
    pre = p.get("proj_pre_fasce") or p.get("pre_fasce") or [0.0] * 6
    # Elasticità: variazioni del listino spostano poca energia nel brevissimo termine.
    ni = candidate["listino"]["non_impresa"]
    im = candidate["listino"]["impresa"]
    avg_pay = sum(ni["immissione"] + ni["prelievo"] + im["immissione"] + im["prelievo"]) / 24.0
    elasticity = al.clamp(1.0 + (avg_pay - 0.04) * 1.2, 0.90, 1.10)
    shared = sum(min(max(0.0, al.safe_float(imm[i])) * scenario.solar * elasticity,
                     max(0.0, al.safe_float(pre[i])) * elasticity) for i in range(6))
    incentive = shared * state.tariff * scenario.price
    flow = al.stima_flusso_operativo_turno(
        {"cer": {"year_to_date": {}}, "tick": state.tick}, p,
        candidate["listino"], candidate["permanenza"], state.tariff * scenario.price,
        _campaign_cost(candidate),
    )
    # Il ranking top-K entra nella simulazione: candidato, conversione, fit
    # energetico e VCR distinguono offerte con identico bonus.
    portfolio_value = 0.0
    for offer in candidate.get("offerte", []):
        if not isinstance(offer, dict):
            continue
        rec = state.candidate_map.get(offer.get("candidate_id"))
        if not isinstance(rec, dict):
            continue
        quality = (
            0.42 * al.safe_float(rec.get("mix_score"), 0.0)
            + 0.20 * al.safe_float(rec.get("competitive_conversion_score"), 0.0)
            + 0.18 * al.safe_float(rec.get("energy_fit_score"), 0.0)
            + 0.12 * al.safe_float(rec.get("seasonal_fit_score"), 0.0)
            + 0.08 * min(2.0, al.safe_float(rec.get("value_to_cost_ratio"), 0.0))
        )
        portfolio_value += max(0.0, quality) * (10.0 if bool(rec.get("is_free")) else 7.0)
    acquisition_value = (_offer_cost(candidate) * 0.35 + portfolio_value) * scenario.acquisition
    spend = _campaign_cost(candidate) + _offer_cost(candidate) + candidate["sociale_eur"]
    cash_end = state.cash + al.safe_float(flow["saldo_operativo_atteso_eur"]) - _offer_cost(candidate) - candidate["sociale_eur"]
    trust = al.clamp(al.safe_float(state.peers.get("our_fiducia"), 0.5) + 0.035 * (scenario.acquisition - scenario.competition)
                     + 0.006 * min(candidate["sociale_eur"], 100.0) - 0.20 * max(0.0, -cash_end) / 1000.0, 0.0, 1.0)
    churn_risk = al.clamp(0.12 + 0.35 * (1.0 - trust) + 0.10 * (scenario.competition - 1.0), 0.03, 0.65)
    members = max(0, al.safe_int(p.get("n_members"), 0))
    residual = members * (1.0 - churn_risk) * 8.0 + acquisition_value
    social_value = min(candidate["sociale_eur"], max(0.0, cash_end + state.credit_margin))
    satisfaction = trust * 100.0 - churn_risk * 35.0
    economic = cash_end - state.debt + residual
    score = .40 * economic + .25 * social_value + .20 * incentive + .15 * satisfaction
    return {"score": score, "cash_end": cash_end, "incentive": incentive, "churn": churn_risk, "shared": shared, "spend": spend}


def evaluate_candidate(state: MPCState, candidate: dict, scenarios: Iterable[Scenario], risk_aversion: float) -> tuple[float, dict[str, float]]:
    results = [simulate_candidate(state, candidate, sc) for sc in scenarios]
    if not results:
        return -math.inf, {}
    scores = sorted(r["score"] for r in results)
    mean = sum(scores) / len(scores)
    p20 = scores[max(0, math.ceil(len(scores) * .20) - 1)]
    insolvency = sum(r["cash_end"] < -state.credit_limit for r in results) / len(results)
    cash_hole = sum(max(0.0, -r["cash_end"]) for r in results) / len(results)
    robust = .65 * mean + .35 * p20 - risk_aversion * (10000.0 * insolvency + 0.35 * cash_hole)
    return robust, {"mean": mean, "p20": p20, "insolvency": insolvency, "cash_hole": cash_hole}


def _exploration_freedom(state: MPCState) -> float:
    """Più libertà solo quando liquidità e rischio strutturale la consentono."""
    liquidity = al.clamp((state.credit_margin - 800.0) / 5000.0, 0.0, 1.0)
    debt_penalty = 0.55 if state.debt > 0.0 else 1.0
    sharing = al.safe_float(state.profile.get("sharing_ratio"), 0.0)
    balance = al.safe_float(state.profile.get("bilancio_strutturale"), 1.0)
    structural = 1.0 if 0.70 <= balance <= 1.45 and sharing >= 0.25 else 0.75
    return al.clamp((0.65 + 0.85 * liquidity) * debt_penalty * structural, 0.35, 1.50)


def select_decision(obs: dict, baseline: dict, budget: int | None = None,
                    suggestions: list[dict] | None = None, preferences: dict[str, Any] | None = None,
                    runtime_budget_s: float | None = None) -> dict:
    """Restituisce la migliore candidata valida o *esattamente* la baseline validata."""
    baseline = al.valida_decisione(baseline, obs)
    cfg = config_from_env()
    if budget is not None:
        cfg = MPCConfig(int(al.clamp(budget, 8, 1200)), cfg.scenarios, cfg.time_budget_s, cfg.risk_aversion, cfg.llm_risk_discount)
    if runtime_budget_s is not None:
        cfg = MPCConfig(
            cfg.candidates,
            cfg.scenarios,
            al.clamp(al.safe_float(runtime_budget_s, cfg.time_budget_s), 0.05, 8.0),
            cfg.risk_aversion,
            cfg.llm_risk_discount,
        )
    state = build_state(obs, baseline)
    scenarios = make_scenarios(cfg.scenarios)
    best, best_score = baseline, -math.inf
    started = time.perf_counter()
    baseline_score: float | None = None
    base_campaign_cost = _campaign_cost(baseline)
    base_social = baseline["sociale_eur"]
    llm_guided = bool(suggestions)
    freedom = _exploration_freedom(state)
    for candidate in generate_candidates(state, baseline, cfg.candidates, obs, suggestions=suggestions, preferences=preferences):
        if time.perf_counter() - started >= cfg.time_budget_s:
            break
        candidate = al.valida_decisione(candidate, obs)
        # Sociale minimo prudenziale e liquidità hard sono controllati prima della simulazione.
        if candidate["sociale_eur"] + 1e-6 < max(state.social_minimum, base_social):
            continue
        score, diagnostics = evaluate_candidate(state, candidate, scenarios, cfg.risk_aversion)
        uncertainty = _model_uncertainty_penalty(candidate, baseline, cfg.risk_aversion)
        uncertainty /= freedom
        # Un suggerimento LLM già whitelistato allarga l'esplorazione, senza ridurre i vincoli hard.
        if llm_guided and candidate != baseline:
            uncertainty *= cfg.llm_risk_discount
        score -= uncertainty
        if diagnostics.get("insolvency", 1.0) > 0.0:
            continue
        if candidate == baseline:
            baseline_score = score
        # Con Gemini attivo concediamo una maggiore esplorazione, sempre dopo il
        # filtro di insolvenza e con budget di campagne strettamente limitato.
        campaign_cap = (1.10 + 0.20 * freedom) if llm_guided else (1.05 + 0.10 * freedom)
        if _campaign_cost(candidate) > base_campaign_cost * campaign_cap + 1e-6:
            continue
        required_gain = ((0.004 if llm_guided else 0.015) / freedom) * max(1.0, abs(baseline_score or score))
        if score > best_score and (candidate == baseline or baseline_score is None or score >= baseline_score + required_gain):
            best, best_score = candidate, score
    return al.valida_decisione(best, obs)
