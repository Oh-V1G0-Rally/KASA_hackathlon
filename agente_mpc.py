"""Entry point MPC compatibile con Arena; il motore logico resta sempre il fallback."""
from __future__ import annotations

import logging
import os
import time

import agente_logico as al
from arena_client import ArenaClient
from arena_logger import ArenaMatchLogger
from ottimizzatore_mpc import select_decision

log = logging.getLogger("agente_mpc")


def decide(obs: dict) -> dict:
    baseline = al.decide(obs)
    if os.environ.get("ARENA_USE_MPC", "1").strip().lower() in {"0", "false", "no", "off"}:
        return baseline
    started = time.perf_counter()
    try:
        decision = select_decision(obs, baseline)
        # Ultima barriera: il fallback deve rimanere la baseline del motore esistente.
        return al.valida_decisione(decision, obs)
    except Exception:  # Il decisore Arena non deve mai perdere un tick per l'MPC.
        log.exception("MPC non disponibile: uso la baseline logica")
        return baseline
    finally:
        log.debug("MPC tick completato in %.1fms", (time.perf_counter() - started) * 1000.0)


if __name__ == "__main__":
    al.carica_dotenv(al.BASE_DIR / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    client = ArenaClient(
        os.environ.get("ARENA_URL", "http://127.0.0.1:8000"),
        os.environ["ARENA_TOKEN"],
        transport=os.environ.get("ARENA_TRANSPORT", "ws"),
        verify_tls=os.environ.get("ARENA_VERIFY_TLS", "1") != "0",
    )
    client.run(decide)
