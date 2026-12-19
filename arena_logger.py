"""Logger strutturato per le manche reali in CER Arena.

Salva in logs/<YYYYMMDD_HHMMSS>_<match_id>/ tutti i dati in chiaro:
  - eventi.jsonl             : ogni evento grezzo ricevuto dall'Arena (welcome, match_start, tick, ack, tick_closed, match_end, error)
  - turni/tick_XX.json       : file JSON leggibile per ogni turno con obs completo, decisione base, decisione inviata, proposta ADK e diagnostica
  - riepilogo_manche.json    : riepilogo strutturato dell'intera manche (inclusi esiti ack ed errori)
  - riepilogo_manche.txt     : tabella testuale immediata da leggere a fine partita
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
        self.match_dir: Path | None = None
        self.match_start: dict | None = None
        self.acks_by_tick: dict[int, list[dict]] = {}
        self.closed_by_tick: dict[int, dict] = {}
        self.turns_summary: dict[int, dict] = {}
        self.total_in_tokens = 0
        self.total_out_tokens = 0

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
        """Hook da passare a ArenaClient(..., on_event=logger.on_event)."""
        if not isinstance(msg, dict):
            return
        typ = msg.get("type")
        mid = msg.get("match_id")
        if typ == "match_start":
            self.match_start = msg
            self.acks_by_tick.clear()
            self.closed_by_tick.clear()
            self.turns_summary.clear()
            self.total_in_tokens = 0
            self.total_out_tokens = 0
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
                self.acks_by_tick.setdefault(t, []).append({
                    "accepted": msg.get("accepted"),
                    "late": msg.get("late"),
                    "errors": msg.get("errors", []),
                })
                if t in self.turns_summary:
                    self.turns_summary[t]["ack"] = self.acks_by_tick[t][-1]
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
    ) -> None:
        """Salva in chiaro l'intera osservazione, la decisione e la diagnostica del turno."""
        try:
            mid = obs.get("match_id")
            mdir = self._ensure_dir(mid)
            tick = int(obs.get("tick", 0))
            n_ticks = int(obs.get("n_ticks", 0))

            turn_payload: dict[str, Any] = {
                "ts_locale": datetime.now().isoformat(timespec="milliseconds"),
                "agent": self.agent_name,
                "match_id": mid,
                "tick": tick,
                "n_ticks": n_ticks,
                "decisione_inviata": decision,
                "diagnostica": diag or {},
            }
            if base_decision is not None:
                turn_payload["decisione_base_logica"] = base_decision
            if adk_info is not None:
                turn_payload["adk"] = adk_info
                usage = adk_info.get("usage") or {}
                self.total_in_tokens += int(usage.get("in_tokens", 0) or 0)
                self.total_out_tokens += int(usage.get("out_tokens", 0) or 0)
            turn_payload["obs"] = obs

            tick_file = mdir / "turni" / f"tick_{tick:02d}.json"
            tick_file.write_text(json.dumps(turn_payload, indent=2, ensure_ascii=False), encoding="utf-8")

            cer = obs.get("cer") or {}
            ytd = cer.get("year_to_date") or {}
            last_t = cer.get("last_tick") or {}
            usciti = last_t.get("usciti")
            n_usciti = len(usciti) if isinstance(usciti, list) else int(usciti or 0)

            self.turns_summary[tick] = {
                "tick": tick,
                "cassa_eur": round((cer.get("cash_cents") or 0) / 100.0, 2),
                "debito_eur": round((cer.get("debt_cents") or 0) / 100.0, 2),
                "membri": len(cer.get("members") or []),
                "entrati": last_t.get("entrati", 0),
                "usciti": n_usciti,
                "inc_ytd_eur": round(float(ytd.get("incentivo_maturato") or 0.0), 2),
                "soc_ytd_eur": round(float(ytd.get("sociale") or 0.0), 2),
                "perm_ni": (decision.get("permanenza") or {}).get("non_impresa_eur_mese", 0.0),
                "imm_8_20": ((decision.get("listino") or {}).get("non_impresa") or {}).get("immissione", [0] * 6)[2:5],
                "pre_8_20": ((decision.get("listino") or {}).get("non_impresa") or {}).get("prelievo", [0] * 6)[2:5],
                "n_offerte": len(decision.get("offerte") or []),
                "n_campagne": len(decision.get("campagne") or []),
                "sociale_eur": decision.get("sociale_eur", 0.0),
                "focus": (adk_info or {}).get("proposta", {}).get("focus", "logico") if adk_info else "logico",
                "nota": (adk_info or {}).get("proposta", {}).get("nota_breve", "") if adk_info else "",
                "ack": (self.acks_by_tick.get(tick) or [None])[-1],
                "tick_closed": self.closed_by_tick.get(tick),
            }
            self._scrivi_riepilogo()
        except Exception as e:  # noqa: BLE001
            log.warning("Errore salvataggio turno: %r", e)

    def _scrivi_riepilogo(self, ended: bool = False) -> None:
        if self.match_dir is None:
            return
        summary = {
            "agent": self.agent_name,
            "match_id": self.match_id,
            "ended": ended,
            "total_llm_tokens": {"input": self.total_in_tokens, "output": self.total_out_tokens},
            "match_start": self.match_start,
            "turns": [self.turns_summary[k] for k in sorted(self.turns_summary)],
        }
        (self.match_dir / "riepilogo_manche.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        lines = [
            f"=== RIEPILOGO MANCHE {self.match_id} ({self.agent_name}) ===",
            f"Stato: {'CONCLUSA' if ended else 'IN CORSO'} | Token LLM: in={self.total_in_tokens}, out={self.total_out_tokens}",
            "",
            f"{'Tick':>4} {'Cassa€':>9} {'Memb':>5} {'In/Out':>7} {'IncYTD':>9} {'SocYTD':>8} {'Perm':>6} {'Off':>4} {'Cmp':>4} {'Soc€':>7} {'Ack':>6} {'Focus':<12} Nota",
            "-" * 115,
        ]
        for t in sorted(self.turns_summary):
            r = self.turns_summary[t]
            ack = r.get("ack") or {}
            ack_str = "OK" if ack.get("accepted") is True else ("ERR" if ack.get("accepted") is False else "-")
            if ack.get("late"):
                ack_str = "LATE"
            io_str = f"+{r['entrati']}/-{r['usciti']}"
            lines.append(
                f"{t:>4} {r['cassa_eur']:>9.1f} {r['membri']:>5} {io_str:>7} {r['inc_ytd_eur']:>9.1f} "
                f"{r['soc_ytd_eur']:>8.1f} {r['perm_ni']:>6.2f} {r['n_offerte']:>4} {r['n_campagne']:>4} "
                f"{r['sociale_eur']:>7.1f} {ack_str:>6} {str(r['focus'])[:12]:<12} {str(r['nota'])[:40]}"
            )
            if ack.get("errors"):
                lines.append(f"     -> ERRORI ACK: {'; '.join(str(x) for x in ack['errors'])}")
        (self.match_dir / "riepilogo_manche.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
