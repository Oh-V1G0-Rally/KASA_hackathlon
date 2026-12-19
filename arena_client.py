"""SDK minimo per agenti CER Arena (Python 3.10+).

Dipendenze: ``pip install websockets httpx``

Uso:

    from arena_client import ArenaClient

    def decide(obs: dict) -> dict:
        # obs = osservazione del turno; ritorna la decisione SENZA tick e nonce (li aggiunge l'SDK)
        return {"listino": {...}, "permanenza": {...}, ...}

    ArenaClient("https://arena.local", "cer_xxxxxxxx_...").run(decide)

L'agente si collega alla CER Arena (modello PULL): non devi esporre nessun server.
Se non rispondi entro la scadenza il tuo CER non compie nessuna azione in quel turno.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import ssl
import time
import uuid
from typing import Any, Awaitable, Callable

log = logging.getLogger("arena_client")

Decide = Callable[[dict], "dict | None | Awaitable[dict | None]"]


class ArenaClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        transport: str = "ws",
        verify_tls: bool | str = True,
        safety_margin_s: float = 1.5,
        on_event: Callable[[dict], None] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.transport = transport
        self.verify_tls = verify_tls
        self.margin = safety_margin_s
        self.on_event = on_event or (lambda m: None)
        self.match_start: dict | None = None
        self._done_ticks: set[tuple[str, int]] = set()
        self._acked: set[int] = set()
        self._stop = False
        self.stats = {"decisions": 0, "accepted": 0, "rejected": 0, "late": 0, "errors": 0}
        # token LLM consumati e non ancora dichiarati: partono con la prossima decisione
        self._usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "model": None}

    # ------------------------------------------------------------------ API pubblica
    def run(self, decide: Decide, stop_on_match_end: bool = True) -> None:
        asyncio.run(self.arun(decide, stop_on_match_end))

    def add_usage(self, input_tokens: int = 0, output_tokens: int = 0, calls: int = 1, model: str | None = None) -> None:
        """Registra i token consumati da una chiamata a un LLM. Verranno dichiarati alla regia con la prossima decisione
        (campo ``usage``). Chiamalo dopo ogni chiamata al modello; se non usi LLM non serve."""
        u = self._usage
        u["input_tokens"] += int(input_tokens or 0)
        u["output_tokens"] += int(output_tokens or 0)
        u["calls"] += int(calls or 0)
        if model:
            u["model"] = model

    def _take_usage(self) -> dict | None:
        u = self._usage
        if not (u["input_tokens"] or u["output_tokens"] or u["calls"]):
            return None
        out = {k: v for k, v in u.items() if v}
        self._usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "model": u["model"]}
        return out

    async def arun(self, decide: Decide, stop_on_match_end: bool = True) -> None:
        backoff = 1.0
        while not self._stop:
            try:
                if self.transport == "ws":
                    await self._run_ws(decide, stop_on_match_end)
                else:
                    await self._run_rest(decide, stop_on_match_end)
                if self._stop:
                    return
                backoff = 1.0
            except asyncio.CancelledError:
                raise
            except _Fatal as e:
                log.error("errore non recuperabile: %s", e)
                raise
            except Exception as e:  # noqa: BLE001
                log.warning("connessione persa (%r), riprovo tra %.0fs", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 15.0)

    def stop(self) -> None:
        self._stop = True

    # ------------------------------------------------------------------ comuni
    async def _make_decision(self, decide: Decide, msg: dict) -> dict | None:
        obs = msg["observation"]
        tick = int(msg["tick"])
        remaining = float(msg["deadline_ts"]) - float(msg["server_ts"]) - self.margin
        if remaining <= 0:
            log.warning("turno %s: tempo insufficiente, salto", tick)
            return None
        try:
            if inspect.iscoroutinefunction(decide):
                d = await asyncio.wait_for(decide(obs), timeout=remaining)
            else:
                d = await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(None, decide, obs), timeout=remaining)
        except asyncio.TimeoutError:
            log.warning("turno %s: la tua funzione decide ha superato il tempo (%.1fs)", tick, remaining)
            return None
        except Exception as e:  # noqa: BLE001
            self.stats["errors"] += 1
            log.exception("turno %s: errore nella tua funzione decide: %r", tick, e)
            return None
        if d is None:
            return None
        d = dict(d)
        d["tick"] = tick
        d.setdefault("nonce", uuid.uuid4().hex)
        # token consumati dall'ultima dichiarazione: quelli dati da decide() (chiave "usage") si sommano a quelli di add_usage()
        mine = d.pop("usage", None)
        if isinstance(mine, dict):
            self.add_usage(mine.get("input_tokens", 0), mine.get("output_tokens", 0), mine.get("calls", 0), mine.get("model"))
        usage = self._take_usage()
        if usage:
            d["usage"] = usage
        return d

    def _handle_ack(self, ack: dict) -> None:
        self.stats["decisions"] += 1
        if ack.get("accepted"):
            self.stats["accepted"] += 1
            self._acked.add(int(ack["tick"]))
        else:
            self.stats["rejected"] += 1
            if ack.get("late"):
                self.stats["late"] += 1
            log.warning("decisione respinta (turno %s): %s", ack.get("tick"), "; ".join(ack.get("errors", [])))

    # ------------------------------------------------------------------ WebSocket
    async def _run_ws(self, decide: Decide, stop_on_match_end: bool) -> None:
        import websockets

        url = self.base_url.replace("https://", "wss://").replace("http://", "ws://") + "/agent/ws"
        ssl_ctx = None
        if url.startswith("wss://"):
            ssl_ctx = _ssl(self.verify_tls)
        async with websockets.connect(url, ssl=ssl_ctx, max_size=32 * 1024 * 1024, ping_interval=15, ping_timeout=20) as ws:
            await ws.send(json.dumps({"type": "hello", "token": self.token, "sdk": "python-1"}))
            pending: set[asyncio.Task] = set()
            async for raw in ws:
                msg = json.loads(raw)
                typ = msg.get("type")
                self.on_event(msg)
                if typ == "error":
                    if msg.get("code") in (401, 403):
                        raise _Fatal(msg.get("message", "autenticazione rifiutata"))
                    log.warning("errore dal server: %s", msg.get("message"))
                elif typ == "match_start":
                    if not self.match_start or self.match_start.get("match_id") != msg.get("match_id"):
                        self._acked.clear()
                    self.match_start = msg
                    log.info("manche %s iniziata: %s turni, scadenza %ss", msg["match_id"], msg["n_ticks"], msg["timeout_s"])
                elif typ == "tick":
                    key = (msg["match_id"], int(msg["tick"]))
                    if int(msg["tick"]) in self._acked or (key in self._done_ticks and not msg.get("resumed")):
                        continue
                    self._done_ticks.add(key)

                    async def work(m=msg):
                        d = await self._make_decision(decide, m)
                        if d is not None:
                            await ws.send(json.dumps({"type": "decision", "decision": d}))

                    t = asyncio.create_task(work())
                    pending.add(t)
                    t.add_done_callback(pending.discard)
                elif typ == "ack":
                    self._handle_ack(msg)
                elif typ == "match_end":
                    log.info("manche conclusa")
                    if stop_on_match_end:
                        self._stop = True
                        return

    # ------------------------------------------------------------------ REST long-poll
    async def _run_rest(self, decide: Decide, stop_on_match_end: bool) -> None:
        import httpx

        h = {"Authorization": f"Bearer {self.token}"}
        async with httpx.AsyncClient(base_url=self.base_url, headers=h, verify=self.verify_tls, timeout=40) as c:
            cursor: int | None = None
            while not self._stop:
                params: dict[str, Any] = {"wait": 20}
                if cursor is not None:
                    params["after"] = cursor
                r = await c.get("/api/agent/next", params=params)
                if r.status_code in (401, 403):
                    raise _Fatal("autenticazione rifiutata")
                r.raise_for_status()
                data = r.json()
                cursor = data["cursor"]
                for msg in data["messages"]:
                    typ = msg.get("type")
                    self.on_event(msg)
                    if typ == "match_start":
                        if not self.match_start or self.match_start.get("match_id") != msg.get("match_id"):
                            self._acked.clear()
                        self.match_start = msg
                    elif typ == "tick":
                        key = (msg["match_id"], int(msg["tick"]))
                        if int(msg["tick"]) in self._acked or (key in self._done_ticks and not msg.get("resumed")):
                            continue
                        self._done_ticks.add(key)
                        d = await self._make_decision(decide, msg)
                        if d is not None:
                            rr = await c.post("/api/agent/decision", json=d)
                            if rr.status_code == 200:
                                self._handle_ack(rr.json())
                            else:
                                log.warning("POST decisione: HTTP %s", rr.status_code)
                    elif typ == "match_end" and stop_on_match_end:
                        self._stop = True
                        return


class _Fatal(Exception):
    pass


def _ssl(verify: bool | str):
    if verify is True:
        return ssl.create_default_context()
    if verify is False:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    return ssl.create_default_context(cafile=str(verify))
