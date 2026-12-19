"""Logger strutturato per le manche reali in CER Arena (v2).

Salva in logs/<YYYYMMDD_HHMMSS>_<agente>_<match_id>/ tutti i dati in chiaro:
  - eventi.jsonl             : ogni evento grezzo ricevuto dall'Arena
  - turni/tick_XX.json       : JSON leggibile per ogni turno (obs completo, decisioni, token, raw Gemini, tempi)
  - riepilogo_manche.json    : riepilogo strutturato (incluso confronto con tutte le altre CER!)
  - riepilogo_manche.txt     : tabella leggibile turno per turno + tabella membri/fiducia di TUTTE le CER + risposte raw Gemini
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger("arena_logger")


class ArenaMatchLogger:
    def __init__(self, logs_root: Path, agent_name: str):
        self.logs_root = logs_root
        self.agent_name = agent_name
        self.match_id: str | None = None
        self.our_cer_id: str | None = None
        self.match_dir: Path | None = None
        self.match_start: dict | None = None
        self.acks_by_tick: dict[int, list[dict]] = {}
        self.closed_by_tick: dict[int, dict] = {}
        self.turns_summary: dict[int, dict] = {}
        self.market_by_tick: dict[int, list[dict]] = {}
        self.free_by_tick: dict[int, dict] = {}
        self.total_in_tokens = 0
        self.total_out_tokens = 0
        self.total_all_tokens = 0

    def _ensure_dir(self, match_id: str | None = None) -> Path:
        mid = str(match_id or self.match_id or "sessione").replace("/", "_").replace("\\", "_").replace(":", "_")
        if self.match_dir is None or (match_id and mid != self.match_id):
            self.match_id = mid
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.match_dir = self.logs_root / f"{ts}_{self.agent_name}_{mid}"
            (self.match_dir / "turni").mkdir(parents=True, exist_ok=True)
            log.info("Salvataggio dati manche in: %s", self.match_dir)
        return self.match_dir

    def on_event(self, msg: dict) -> None:
        if not isinstance(msg, dict):
            return
        typ = msg.get("type")
        mid = msg.get("match_id")
        if typ == "match_start":
            self.match_start = msg
            self.our_cer_id = msg.get("cer_id")
            self.acks_by_tick.clear()
            self.closed_by_tick.clear()
            self.turns_summary.clear()
            self.market_by_tick.clear()
            self.free_by_tick.clear()
            self.total_in_tokens = 0
            self.total_out_tokens = 0
            self.total_all_tokens = 0
            self._ensure_dir(mid)
        elif mid and self.match_dir is None:
            self._ensure_dir(mid)

        if self.match_dir is None:
            self._ensure_dir("pre_match")

        try:
            ev_path = self.match_dir / "eventi.jsonl"
            rec = {"ts_locale": datetime.now().isoformat(timespec="milliseconds"), "event": msg}
            with ev_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if typ == "ack":
                t = int(msg.get("tick", -1))
                accepted = bool(msg.get("accepted"))
                late = bool(msg.get("late"))
                errors_raw = msg.get("errors")
                errors_list = [str(x) for x in errors_raw] if isinstance(errors_raw, list) else []
                ack_obj = {
                    "tick": t,
                    "accepted": accepted,
                    "late": late,
                    "errors": errors_list,
                    "ts_locale": datetime.now().isoformat(timespec="milliseconds"),
                }
                # Logging esplicito ACK (Sezione 2.3): info se OK, warning se respinto/tardivo
                if accepted and not late:
                    log.info("ACK tick=%d accepted=%s late=%s errors=%s", t, accepted, late, errors_list)
                else:
                    log.warning("ACK tick=%d accepted=%s late=%s errors=%s", t, accepted, late, errors_list)

                self.acks_by_tick.setdefault(t, []).append(ack_obj)
                if t in self.turns_summary:
                    self.turns_summary[t]["ack"] = ack_obj
                # Salva l'ACK completo anche dentro turni/tick_XX.json corrispondente!
                if t >= 0 and self.match_dir is not None:
                    tick_file = self.match_dir / "turni" / f"tick_{t:02d}.json"
                    if tick_file.is_file():
                        try:
                            td = json.loads(tick_file.read_text(encoding="utf-8"))
                            td["ack"] = ack_obj
                            td["acks"] = self.acks_by_tick[t]
                            tick_file.write_text(json.dumps(td, indent=2, ensure_ascii=False), encoding="utf-8")
                        except Exception as e_t:  # noqa: BLE001
                            log.warning("Impossibile aggiornare ACK in %s: %r", tick_file.name, e_t)
                self._scrivi_riepilogo()
            elif typ == "tick_closed":
                t = int(msg.get("tick", -1))
                self.closed_by_tick[t] = {
                    "accepted": msg.get("accepted"),
                    "status": msg.get("status"),
                    "missed_ticks": msg.get("missed_ticks"),
                }
                if t in self.turns_summary:
                    self.turns_summary[t]["tick_closed"] = self.closed_by_tick[t]
                self._scrivi_riepilogo()
            elif typ == "match_end":
                self._scrivi_riepilogo(ended=True)
        except Exception as e:  # noqa: BLE001
            log.warning("Errore salvataggio evento %s: %r", typ, e)

    def log_turn(
        self,
        obs: dict,
        decision: dict,
        diag: dict | None = None,
        base_decision: dict | None = None,
        adk_info: dict | None = None,
        tempi_ms: dict | None = None,
    ) -> None:
        try:
            mid = obs.get("match_id")
            mdir = self._ensure_dir(mid)
            tick = int(obs.get("tick", 0))
            n_ticks = int(obs.get("n_ticks", 0))
            cer = obs.get("cer") or {}
            if cer.get("id"):
                self.our_cer_id = cer["id"]

            tempi = tempi_ms or {"motore_logico_ms": 0.0, "modello_gemini_ms": 0.0, "totale_turno_ms": 0.0}
            usage = (adk_info or {}).get("usage") or {}
            in_tok = int(usage.get("in_tokens", 0) or 0)
            out_tok = int(usage.get("out_tokens", 0) or 0)
            th_tok = int(usage.get("thoughts_tokens", 0) or 0)
            tot_tok = int(usage.get("total_tokens", 0) or (in_tok + out_tok))
            n_calls = int(usage.get("calls", 0) or 0)
            raw_gemini = (adk_info or {}).get("risposta_raw_gemini", "")
            modello_usato = (adk_info or {}).get("modello_usato") or usage.get("model") or ""
            usage_arena = (adk_info or {}).get("usage_dichiarato_arena") or (
                {"input_tokens": in_tok, "output_tokens": out_tok, "calls": n_calls, "model": modello_usato}
                if (in_tok or out_tok or n_calls)
                else None
            )

            # Stato esplicito API Gemini vs Fallback (Stratega + Analista)
            if adk_info is None:
                esito_strat = "LOGICO"
                esito_anal = "-"
                fb_motivo = ""
            else:
                esito_strat = str(
                    adk_info.get("esito_api")
                    or usage.get("esito_api")
                    or ("FALLBACK_LOGICO" if adk_info.get("fallback") else "API_OK")
                )
                esito_anal = str(
                    adk_info.get("analista_esito_api")
                    or ((adk_info.get("analista") or {}).get("esito_api"))
                    or usage.get("analista_esito_api")
                    or "-"
                )
                fb_motivo = str(adk_info.get("fallback_motivo") or usage.get("fallback_motivo") or "")

            turn_payload: dict[str, Any] = {
                "ts_locale": datetime.now().isoformat(timespec="milliseconds"),
                "agent": self.agent_name,
                "match_id": mid,
                "tick": tick,
                "n_ticks": n_ticks,
                "tempi_ms": tempi,
                "esito_api": {
                    "stratega": esito_strat,
                    "analista": esito_anal,
                    "modello": modello_usato,
                    "fallback_motivo": fb_motivo,
                },
                "api_tokens": {
                    "input": in_tok,
                    "output": out_tok,
                    "thoughts": th_tok,
                    "total": tot_tok,
                    "calls": n_calls,
                    "model": modello_usato,
                },
                "usage_dichiarato_arena": usage_arena,
                "decisione_inviata": decision,
                "diagnostica": diag or {},
            }
            if base_decision is not None:
                turn_payload["decisione_base_logica"] = base_decision
            if adk_info is not None:
                turn_payload["adk"] = adk_info
            if tick in self.acks_by_tick:
                turn_payload["ack"] = self.acks_by_tick[tick][-1]
                turn_payload["acks"] = self.acks_by_tick[tick]
            turn_payload["obs"] = obs

            # Log dedicato alle persone LIBERE (cer_attuale is None) disponibili in questo round
            cands = ((obs.get("market") or {}).get("candidates") or []) if isinstance(obs.get("market"), dict) else []
            offerte_ids = {o.get("candidate_id") for o in (decision.get("offerte") or []) if isinstance(o, dict)}
            free_cands = [c for c in cands if isinstance(c, dict) and c.get("cer_attuale") is None]
            free_by_type: dict[str, int] = {}
            free_kwp = 0.0
            free_cons_kwh = 0.0
            free_contattati = 0
            for fc in free_cands:
                ft = str(fc.get("type") or "altro")
                free_by_type[ft] = free_by_type.get(ft, 0) + 1
                free_kwp += float(fc.get("kwp") or 0.0)
                free_cons_kwh += float(fc.get("consumo_annuo_stimato_kwh") or 0.0)
                if fc.get("id") in offerte_ids:
                    free_contattati += 1

            free_info = {
                "tot_candidati": len(cands),
                "n_liberi": len(free_cands),
                "liberi_con_offerta": free_contattati,
                "liberi_kwp": round(free_kwp, 1),
                "liberi_cons_mwh": round(free_cons_kwh / 1000.0, 1),
                "per_tipo": free_by_type,
            }
            self.free_by_tick[tick] = free_info
            turn_payload["persone_libere"] = free_info
            log.info(
                "Persone libere tick=%d: %d/%d (offerte ai liberi=%d | kWp=%.1f | cons=%.1f MWh | tipi=%s)",
                tick,
                free_info["n_liberi"],
                free_info["tot_candidati"],
                free_info["liberi_con_offerta"],
                free_info["liberi_kwp"],
                free_info["liberi_cons_mwh"],
                free_info["per_tipo"],
            )

            tick_file = mdir / "turni" / f"tick_{tick:02d}.json"
            tick_file.write_text(json.dumps(turn_payload, indent=2, ensure_ascii=False), encoding="utf-8")

            # Salva snapshot sintetico di tutte le CER del mercato per confronto tick-by-tick
            mkt_cers = (obs.get("market") or {}).get("cers") or []
            snap_cers = []
            for mc in mkt_cers:
                if not isinstance(mc, dict):
                    continue
                snap_cers.append({
                    "id": mc.get("id") or mc.get("cer_id") or "?",
                    "members": int(mc.get("members", mc.get("members_approx", 0)) or 0),
                    "fiducia": round(float(mc.get("fiducia", 0.0) or 0.0), 3),
                    "reputazione_sociale": round(float(mc.get("reputazione_sociale", 0.0) or 0.0), 3),
                    "perm": mc.get("permanenza") or {},
                    "ni_imm": ((mc.get("listino") or {}).get("non_impresa") or {}).get("immissione", [0] * 6),
                    "ni_pre": ((mc.get("listino") or {}).get("non_impresa") or {}).get("prelievo", [0] * 6),
                })
            self.market_by_tick[tick] = snap_cers

            ytd = cer.get("year_to_date") or {}
            last_t = cer.get("last_tick") or {}
            entrati_raw = last_t.get("entrati")
            n_entrati = len(entrati_raw) if isinstance(entrati_raw, list) else int(entrati_raw or 0)
            usc = last_t.get("usciti")
            n_usciti = len(usc) if isinstance(usc, list) else int(usc or 0)

            cond = float(ytd.get("energia_condivisa_kwh") or 0.0)
            imm = float(ytd.get("energia_immessa_kwh") or 0.0)
            sh_pct = round((cond / imm) * 100.0, 1) if imm > 1.0 else 0.0

            our_snap = next((x for x in snap_cers if x["id"] == self.our_cer_id), None)

            self.turns_summary[tick] = {
                "tick": tick,
                "cassa_eur": round((cer.get("cash_cents") or 0) / 100.0, 2),
                "debito_eur": round((cer.get("debt_cents") or 0) / 100.0, 2),
                "membri": len(cer.get("members") or []),
                "entrati": n_entrati,
                "usciti": n_usciti,
                "share_pct": sh_pct,
                "fiducia": our_snap["fiducia"] if our_snap else 0.0,
                "inc_ytd_eur": round(float(ytd.get("incentivo_maturato") or 0.0), 2),
                "soc_ytd_eur": round(float(ytd.get("sociale") or 0.0), 2),
                "pagato_imprese_eur": round(float(ytd.get("pagato_imprese") or 0.0), 2),
                "perm_ni": (decision.get("permanenza") or {}).get("non_impresa_eur_mese", 0.0),
                "perm_imp": (decision.get("permanenza") or {}).get("impresa_eur_mese", 0.0),
                "n_offerte": len(decision.get("offerte") or []),
                "n_campagne": len(decision.get("campagne") or []),
                "n_liberi": free_info["n_liberi"],
                "tot_candidati": free_info["tot_candidati"],
                "liberi_con_offerta": free_info["liberi_con_offerta"],
                "sociale_eur": decision.get("sociale_eur", 0.0),
                "modello": modello_usato,
                "esito_api": esito_strat,
                "analista_esito_api": esito_anal,
                "fallback_motivo": fb_motivo,
                "in_tokens": in_tok,
                "out_tokens": out_tok,
                "total_tokens": tot_tok,
                "tempo_logico_ms": round(float(tempi.get("motore_logico_ms", 0.0)), 1),
                "tempo_analista_ms": round(float(tempi.get("analista_gemini_ms", 0.0)), 1),
                "tempo_stratega_ms": round(float(tempi.get("stratega_gemini_ms", 0.0)), 1),
                "tempo_modello_ms": round(float(tempi.get("modello_gemini_ms", 0.0)), 1),
                "tempo_totale_ms": round(float(tempi.get("totale_turno_ms", 0.0)), 1),
                "valutazione_analista": ((adk_info or {}).get("analista") or {}).get("opinione", {}).get("valutazione_nostra", "") if adk_info else "",
                "minaccia_analista": ((adk_info or {}).get("analista") or {}).get("opinione", {}).get("minaccia_principale", "") if adk_info else "",
                "focus": (adk_info or {}).get("proposta", {}).get("focus", "logico") if adk_info else "logico",
                "nota": (adk_info or {}).get("proposta", {}).get("nota_breve", "") if adk_info else "",
                "risposta_raw_gemini": raw_gemini,
                "ack": (self.acks_by_tick.get(tick) or [None])[-1],
                "tick_closed": self.closed_by_tick.get(tick),
            }
            self.total_in_tokens = sum(r["in_tokens"] for r in self.turns_summary.values())
            self.total_out_tokens = sum(r["out_tokens"] for r in self.turns_summary.values())
            self.total_all_tokens = sum(r["total_tokens"] for r in self.turns_summary.values())
            self._scrivi_riepilogo()
        except Exception as e:  # noqa: BLE001
            log.warning("Errore salvataggio turno: %r", e)

    def _scrivi_riepilogo(self, ended: bool = False) -> None:
        if self.match_dir is None:
            return
        turns_list = [self.turns_summary[k] for k in sorted(self.turns_summary)]
        n_t = max(1, len(turns_list))
        mod_times = [r["tempo_modello_ms"] for r in turns_list]
        tot_times = [r["tempo_totale_ms"] for r in turns_list]

        tempi_agg = {
            "totale_modello_ms": round(sum(mod_times), 1),
            "media_modello_ms": round(sum(mod_times) / n_t, 1) if turns_list else 0.0,
            "max_modello_ms": round(max(mod_times), 1) if turns_list else 0.0,
            "totale_decide_ms": round(sum(tot_times), 1),
            "media_decide_ms": round(sum(tot_times) / n_t, 1) if turns_list else 0.0,
            "max_decide_ms": round(max(tot_times), 1) if turns_list else 0.0,
        }

        api_stats = {
            "stratega_api_ok": sum(1 for r in turns_list if r.get("esito_api") == "API_OK"),
            "stratega_fallback_model": sum(1 for r in turns_list if r.get("esito_api") == "API_FALLBACK_MODEL"),
            "stratega_fallback_logico": sum(1 for r in turns_list if r.get("esito_api") == "FALLBACK_LOGICO"),
            "stratega_logico_puro": sum(1 for r in turns_list if r.get("esito_api") == "LOGICO"),
            "analista_api_ok": sum(1 for r in turns_list if r.get("analista_esito_api") == "API_OK"),
            "analista_fallback_model": sum(1 for r in turns_list if r.get("analista_esito_api") == "API_FALLBACK_MODEL"),
            "analista_fallback_logico": sum(1 for r in turns_list if r.get("analista_esito_api") == "FALLBACK_LOGICO"),
        }

        summary = {
            "agent": self.agent_name,
            "match_id": self.match_id,
            "our_cer_id": self.our_cer_id,
            "ended": ended,
            "api_stats": api_stats,
            "total_llm_tokens": {"input": self.total_in_tokens, "output": self.total_out_tokens, "total": self.total_all_tokens},
            "tempi_manche_ms": tempi_agg,
            "match_start": self.match_start,
            "turns": turns_list,
            "persone_libere_by_tick": {str(k): self.free_by_tick[k] for k in sorted(self.free_by_tick)},
            "market_by_tick": {str(k): self.market_by_tick[k] for k in sorted(self.market_by_tick)},
        }
        (self.match_dir / "riepilogo_manche.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        lines = [
            f"=== RIEPILOGO MANCHE {self.match_id} ({self.agent_name} | {self.our_cer_id or '?'}) ===",
            f"Stato: {'CONCLUSA' if ended else 'IN CORSO'}",
            (
                f"Esito API Gemini: Stratega [API_OK={api_stats['stratega_api_ok']} | "
                f"ModFB={api_stats['stratega_fallback_model']} | FallbackLogico={api_stats['stratega_fallback_logico']}] | "
                f"Analista [API_OK={api_stats['analista_api_ok']} | "
                f"ModFB={api_stats['analista_fallback_model']} | Fallback={api_stats['analista_fallback_logico']}]"
            ),
            f"Token API totali: input={self.total_in_tokens} | output={self.total_out_tokens} | totale={self.total_all_tokens}",
            (
                f"Tempi modello Gemini: totale={tempi_agg['totale_modello_ms']}ms | "
                f"media={tempi_agg['media_modello_ms']}ms | max={tempi_agg['max_modello_ms']}ms"
            ),
            (
                f"Tempi totali decide(): totale={tempi_agg['totale_decide_ms']}ms | "
                f"media={tempi_agg['media_decide_ms']}ms | max={tempi_agg['max_decide_ms']}ms"
            ),
            "",
            (
                f"{'Tick':>4} {'Cassa€':>8} {'Memb':>5} {'In/Out':>7} {'Lib/Tot':>7} {'Sh%':>5} {'Fid':>4} {'IncYTD':>8} {'Perm':>9} "
                f"{'Off':>3} {'Cmp':>3} {'Soc€':>6} {'API':>5} {'AnAPI':>5} {'InTk':>5} {'Out':>4} {'Mod(ms)':>7} {'Tot(ms)':>7} {'Ack':>4} {'Focus':<11}"
            ),
            "-" * 144,
        ]
        _tag_api = {"API_OK": "API", "API_FALLBACK_MODEL": "API2", "FALLBACK_LOGICO": "FB!", "LOGICO": "LOG", "SKIP_T0": "-"}
        for r in turns_list:
            ack = r.get("ack") or {}
            ack_str = "OK" if ack.get("accepted") is True else ("ERR" if ack.get("accepted") is False else "-")
            if ack.get("late"):
                ack_str = "LATE"
            io_str = f"+{r['entrati']}/-{r['usciti']}"
            lib_str = f"{r.get('n_liberi', 0)}/{r.get('tot_candidati', 0)}"
            perm_str = f"{r['perm_ni']:.2f}/{r['perm_imp']:.2f}"
            st_api = _tag_api.get(str(r.get("esito_api", "")), "?")
            an_api = _tag_api.get(str(r.get("analista_esito_api", "")), "-")
            lines.append(
                f"{r['tick']:>4} {r['cassa_eur']:>8.1f} {r['membri']:>5} {io_str:>7} {lib_str:>7} {r['share_pct']:>4.1f}% {r['fiducia']:>4.2f} "
                f"{r['inc_ytd_eur']:>8.1f} {perm_str:>9} {r['n_offerte']:>3} {r['n_campagne']:>3} {r['sociale_eur']:>6.1f} "
                f"{st_api:>5} {an_api:>5} {r['in_tokens']:>5} {r['out_tokens']:>4} {r['tempo_modello_ms']:>7.0f} {r['tempo_totale_ms']:>7.0f} "
                f"{ack_str:>4} {str(r['focus'])[:11]:<11}"
            )
            if r.get("fallback_motivo"):
                lines.append(f"     -> FALLBACK ({r.get('esito_api')}/{r.get('analista_esito_api')}): {r['fallback_motivo']}")
            if ack.get("errors"):
                lines.append(f"     -> ERRORI ACK: {'; '.join(str(x) for x in ack['errors'])}")

        # Sezione dedicata alle persone libere per round
        if self.free_by_tick:
            lines.append("")
            lines.append("=== PERSONE LIBERE PER ROUND (cer_attuale == None) ===")
            lines.append(f"{'Tick':>4} {'Liberi':>7} {'OffLib':>7} {'kWp':>7} {'ConsMWh':>8}  Tipi")
            lines.append("-" * 96)
            for t in sorted(self.free_by_tick):
                fi = self.free_by_tick[t]
                lib_ratio_str = f"{fi['n_liberi']}/{fi['tot_candidati']}"
                lines.append(
                    f"{t:>4} {lib_ratio_str:>7} {fi['liberi_con_offerta']:>7} "
                    f"{fi['liberi_kwp']:>7.1f} {fi['liberi_cons_mwh']:>8.1f}  {fi['per_tipo']}"
                )

        # Tabella comparativa tick-by-tick di tutte le CER del mercato
        if self.market_by_tick:
            first_t = min(self.market_by_tick)
            cer_ids = [c["id"] for c in self.market_by_tick[first_t]]
            if cer_ids:
                lines.append("")
                lines.append("=== CONFRONTO TUTTE LE CER (MEMBRI PER TURNO, * = NOI) ===")
                hdr = f"{'Tick':>4} | " + " | ".join(
                    f"{cid + ('*' if cid == self.our_cer_id else ''):>8}" for cid in cer_ids
                )
                lines.append(hdr)
                lines.append("-" * len(hdr))
                for t in sorted(self.market_by_tick):
                    by_id = {c["id"]: c for c in self.market_by_tick[t]}
                    lines.append(
                        f"{t:>4} | " + " | ".join(f"{by_id.get(cid, {}).get('members', 0):>8}" for cid in cer_ids)
                    )
                last_t = max(self.market_by_tick)
                lines.append("")
                lines.append(f"=== STATO FINALE TUTTE LE CER (Tick {last_t}) ===")
                for c in self.market_by_tick[last_t]:
                    tag = " <-- NOI" if c["id"] == self.our_cer_id else ""
                    p = c.get("perm") or {}
                    lines.append(
                        f"  {c['id']:<7} memb={c['members']:>3} | fid={c['fiducia']:.2f} | rep_soc={c['reputazione_sociale']:.2f} | "
                        f"perm=({p.get('non_impresa_eur_mese', 0)},{p.get('impresa_eur_mese', 0)}) | "
                        f"imm={c['ni_imm'][2:6]} | pre={c['ni_pre'][2:5]}{tag}"
                    )

        raw_entries = [r for r in turns_list if r.get("risposta_raw_gemini")]
        if raw_entries:
            lines.append("")
            lines.append("=== RISPOSTE RAW GEMINI PER TURNO ===")
            for r in raw_entries:
                lines.append(
                    f"\n--- Tick {r['tick']} | modello={r['modello']} | "
                    f"tok={r['in_tokens']}/{r['out_tokens']} (tot {r['total_tokens']}) | "
                    f"mod={r['tempo_modello_ms']}ms tot={r['tempo_totale_ms']}ms ---"
                )
                lines.append(str(r["risposta_raw_gemini"]).strip())

        (self.match_dir / "riepilogo_manche.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
