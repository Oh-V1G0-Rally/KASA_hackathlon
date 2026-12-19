"""Agente d'esempio MOLTO semplice per CER Arena: serve a far girare il collegamento, non a vincere.

Cosa fa (di proposito poco):
  * non cambia i listini (nessun incentivo ai membri, nessun costo);
  * versa al fondo sociale quanto basta per restare sopra il minimo del 5% dell'incentivo maturato;
  * ogni turno fa un'offerta di benvenuto ai 3 candidati con piu' potenza fotovoltaica.

Uso:
    pip install websockets httpx
    export ARENA_URL=http://arena.local        # o l'indirizzo che ti da' la regia
    export ARENA_TOKEN=cer_xxxxxxxx_...        # lo trovi nel portale del team
    python esempio_base.py

Poi partire da qui: pulisci i dati dei membri, guarda i listini delle altre CER, usa le previsioni.
"""
from __future__ import annotations

import logging
import os

from arena_client import ArenaClient
from env_loader import load_env

load_env()

CATEGORIE = ("non_impresa", "impresa")


def listino_vuoto() -> dict:
    return {c: {"immissione": [0.0] * 6, "prelievo": [0.0] * 6} for c in CATEGORIE}


def decide(obs: dict) -> dict:
    """Riceve l'osservazione del turno, ritorna la decisione (senza tick e nonce: li aggiunge l'SDK)."""
    cer = obs["cer"]
    ytd = cer["year_to_date"]

    # 1. fondo sociale: serve almeno il 5% dell'incentivo maturato nell'anno (con un piccolo margine)
    dovuto = max(0.0, 0.05 * ytd["incentivo_maturato"] * 1.02 - ytd["sociale"])

    # 2. offerte: i candidati con piu' fotovoltaico. Attenzione: i dati dei candidati sono STIME e possono essere sbagliate.
    cassa = cer["cash_cents"] / 100.0
    offerte = []
    if cassa > 1000:
        candidati = sorted(obs["market"]["candidates"], key=lambda c: -c["kwp"])[:3]
        offerte = [{"candidate_id": c["id"], "bonus_eur": 40.0} for c in candidati if c["kwp"] > 0]

    return {
        "listino": listino_vuoto(),
        "permanenza": {"non_impresa_eur_mese": 0.0, "impresa_eur_mese": 0.0},
        "offerte": offerte,
        "campagne": [],
        "sociale_eur": round(dovuto, 2),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    client = ArenaClient(
        os.environ.get("ARENA_URL", "http://127.0.0.1:8000"),
        os.environ["ARENA_TOKEN"],
        transport=os.environ.get("ARENA_TRANSPORT", "ws"),  # "ws" (consigliato) oppure "rest"
        verify_tls=os.environ.get("ARENA_VERIFY_TLS", "1") != "0",  # su rete locale con CA interna: ARENA_VERIFY_TLS=0
        on_event=lambda m: logging.info("evento: %s", m.get("type")),
    )
    client.run(decide)
    print("statistiche:", client.stats)
