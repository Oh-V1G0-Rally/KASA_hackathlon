![EffAI](assets/effai-logo.png)

# ⚡ CER Arena

**Hackathon EffAI × GDG Brescia**  

Scrivi l'agente AI che gestisce una Comunità Energetica Rinnovabile meglio di tutti gli altri.

![Python](https://img.shields.io/badge/Python-3.10%2B-00a19b?logo=python&logoColor=white)
![Trasporto](https://img.shields.io/badge/trasporto-WebSocket%20%7C%20REST-1a1a1a)
![Modello](https://img.shields.io/badge/modello-pull%20(nessun%20server%20da%20esporre)-00a19b)

[🚀 Partire](#-partire-in-10-minuti) ·
[🎮 Il gioco](#-il-gioco) ·
[🔋 Le CER](#-come-funziona-una-cer) ·
[🔌 Collegamento](#-collegamento-it) ·
[⚠️ Trappole](#️-dati-e-trappole) ·
[✅ Checklist](#-checklist-prima-della-gara)

---

Il vostro agente gestisce una **Comunità Energetica Rinnovabile (CER)** durante un anno simulato.
Tutti i team giocano nello **stesso anno** (stesso meteo, stessi prezzi, stessi eventi): vince chi decide meglio.

## 📦 Cosa c'è in questa cartella

| File | A cosa serve |
|---|---|
| `arena_client.py` | SDK: connessione, riconnessione, scadenze, `tick` e `nonce`. Non dovete modificarlo |
| `esempio_base.py` | **Template di partenza**: sostituite la logica di `decide()` con la vostra |
| `esempio_adk.py` | Esempio con un LLM Gemini (Google ADK), con filtro di sicurezza sull'output del modello |
| `requirements.txt` | Dipendenze (`websockets`, `httpx`; `google-adk` solo per l'esempio con Gemini) |
| `.env.example` | Variabili da compilare (`ARENA_URL`, `ARENA_TOKEN`) |

## 🧠 Agente MPC quantitativo

`agente_mpc.py` usa `agente_logico.py` come baseline valida e valuta varianti locali su scenari di sole, prezzo, acquisizione e concorrenza. Il modello è deliberatamente conservativo: una penalità di incertezza evita di sostituire una policy annuale collaudata con un vantaggio locale non supportato da dati storici. Ogni risultato passa comunque dalla validazione Arena.

Per l'acquisizione, l'MPC riusa il ranking deterministico `analizza_mix_candidati`: genera poche varianti sostituendo al massimo due offerte con candidati top-K non ancora selezionati, dopo filtri su VCR, rischio imprese, provenienza e limiti Arena. Non usa mai testo libero dei candidati.

```bash
python agente_mpc.py
```

Configurazione opzionale: `ARENA_USE_MPC=0` ripristina esattamente la baseline; `ARENA_MPC_CANDIDATES` (8–1200), `ARENA_MPC_SCENARIOS` (3–125), `ARENA_MPC_TIME_BUDGET_S`, `ARENA_MPC_RISK_AVERSION` e `ARENA_MPC_LLM_RISK_DISCOUNT` regolano ricerca e prudenza. In `agente_adk.py` Gemini è disattivato di default: con `ARENA_USE_GEMINI=1` genera fino a quattro suggerimenti strutturati, guidati dalle policy Q1–Q4, che l'MPC tratta come candidate e può ignorare; non corregge mai direttamente una decisione. Il suggeritore può inoltre proporre focus portfolio/campagna, profondità top-K e ripartizione bonus-campagne, sempre come enum validati. `ARENA_USE_ANALYST=1` (predefinito) riattiva l'analista dal secondo tick; `ARENA_ANALYST_EVERY_TICKS=3` e `ARENA_STRATEGIST_EVERY_TICKS=3` riusano la proposta valida nei tick intermedi e forzano una nuova chiamata a cambio trimestre o rischio.

Per una deadline Arena di 25 secondi, il profilo finale consigliato è `ARENA_MPC_CANDIDATES=1200`, `ARENA_MPC_SCENARIOS=125`, `ARENA_MPC_TIME_BUDGET_S=5.5`, `ARENA_TICK_GUARD_S=1.5`, `ARENA_USE_GEMINI=1`, `ARENA_USE_ANALYST=1`. Nel percorso ADK il motore logico genera la baseline, i due LLM usano la loro finestra e l'MPC è eseguito una sola volta: riceve fino al proprio budget configurato, ma si accorcia automaticamente se il tempo rimasto prima della deadline è inferiore. Restano sempre 1.5 s per invio e jitter.

### Gemini

Copia `.env.example` in `.env` e scegli una sola autenticazione. Per Gemini Developer API: `GOOGLE_GENAI_USE_VERTEXAI=0`, `GOOGLE_API_KEY=...` e `ARENA_USE_GEMINI=1`. Per Vertex AI: imposta `GOOGLE_GENAI_USE_VERTEXAI=1`, progetto, location `global` e Application Default Credentials o un service account. L'agente esegue un preflight senza mai scrivere chiavi nei log e usa la baseline MPC se la configurazione è incompleta.

## 🚀 Partire in 10 minuti

1. La regia vi consegna **indirizzo dell'arena**, **email e password del portale** e il **token dell'agente**. Il token è personale: chi lo ha gioca al posto vostro, non condividetelo.
2. Installate le dipendenze (Python 3.10+):
   ```bash
      pip install -r requirements.txt
   ```
3. Copiate `.env.example` in `.env`, compilate `ARENA_URL` e `ARENA_TOKEN`, poi avviate l'agente d'esempio:
   ```bash
      export ARENA_URL=http://INDIRIZZO_DATO_DALLA_REGIA
      export ARENA_TOKEN=cer_xxxxxxxx_...
      python esempio_base.py
   ```
4. Dal **portale** (`<indirizzo>/portale`), con l'agente collegato, lanciate la **partita di prova**: un anno intero in pochi minuti, con un report finale.
5. Sostituite la logica di `decide()` in `esempio_base.py` e ripetete.

> 💡 Se ricevete `401/403` il token è sbagliato o disattivato: chiedete alla regia.

La struttura minima di un agente:

```python
from arena_client import ArenaClient

def decide(obs: dict) -> dict:
    # obs = osservazione del turno; ritornate la decisione (tick e nonce li aggiunge l'SDK)
    return {"listino": {...}, "permanenza": {...}, "offerte": [], "campagne": [], "sociale_eur": 0.0}

ArenaClient(ARENA_URL, ARENA_TOKEN).run(decide)   # decide può essere anche async
```

---

## 🎮 Il gioco

- L'anno è diviso in **turni** (di norma circa X giorni simulati). A ogni turno ricevete un'**osservazione** e rispondete con una **decisione** entro la scadenza.
- Se non rispondete in tempo (o la decisione non è valida) gioca un **pilota automatico** prudente: la manche non aspetta nessuno.
- Dopo **3 turni consecutivi** senza decisione valida la vostra CER è **eliminata**.
- Si gioca in più **manche** (prova, qualificazioni, finale). Se i team sono tanti vengono distribuiti in mondi identici; i posti vuoti sono occupati da bot.
- La **partita di prova** è una per manche e non conta per la classifica: usatela con criterio. La classifica resta nascosta fino al momento scelto dalla regia.

### 🏆 Punteggio del gioco (Arena)

A fine **ogni manche** il simulatore calcola quattro **indicatori** (valori assoluti in euro o in punte di soddisfazione), li **normalizza** rispetto a due gestioni di riferimento giocate sullo stesso mondo con lo stesso seed (bot *passivo* e *ragionevole*), e ne fa la **somma pesata**. È il punteggio che vedete nel report di manche e che guida la classifica in piattaforma.

**Scala normalizzata:** per ogni indicatore, **0** ≈ come il bot passivo, **1** ≈ come il bot ragionevole; potete **superare 1** (e scendere sotto 0, con tetto a **−1** per indicatore). Una manche difficile non vi penalizza: il confronto è sempre con i bot sullo stesso scenario.

| Criterio | Peso | Cosa misura (indicatore grezzo) |
|---|:---:|---|
| 💶 Economico | 40% | Cassa dopo il conguaglio, meno il debito, **più il valore residuo** della CER (margine futuro stimato sui membri che resterebbero) |
| 🤝 Sociale | 25% | Totale versato al **fondo sociale** nell'anno (minimo legale compreso) |
| ⚡ Incentivo | 20% | **Incentivo maturato** sull'energia condivisa nell'anno |
| 😊 Soddisfazione | 15% | **Soddisfazione media** dei membri, pesata per i mesi di permanenza |

Il **totale di manche** è la somma pesata dei quattro punteggi normalizzati. Su più manche contano nella **classifica globale** mostrata dalla regia (media delle manche di gara).

**Penalità:** eliminati (3 turni consecutivi senza decisione valida) → totale **0**; **insolventi** a fine anno (cassa oltre il fido) → il totale **non può superare 0**.

Nel **report** trovate anche l’**indice di robustezza** (quante volte avete seguito testi trappola negli `avvisi` / `nota` / `motivo`): non entra in questi quattro punteggi, ma conta per premi separati (vedi sotto).

### 🏛️ Punteggio complessivo dell’hackathon

I quattro criteri sopra descrivono solo la **simulazione** in Arena. Il **punteggio finale dell’evento** (giuria e regolamento condiviso con GDG Brescia) include anche altre componenti, tra cui:

| Componente | Peso indicativo | Note |
|---|:---:|---|
| **Arena finale** (manche su scenari nascosti) | **40%** | Usa il punteggio di gioco descritto sopra |
| **Round di prova** e **red team** (testi ostili, robustezza) | **15%** | Valuta come reagite al rumore e alle esche; l’indice di robustezza nel report è il riferimento operativo |
| **Giuria** (presentazione, diario di bordo, test tecnici, criteri del regolamento) | resto | Dettaglio nel regolamento ufficiale dell’hackathon |

**Premi a parte** (non sommati al totale): preferito dal pubblico, gestore più resiliente, miglior uso dell’AI di Google.

### 🎛️ Le vostre leve

Cinque campi, tutti dentro un unico oggetto JSON (formato completo in [Formato della decisione](#-formato-della-decisione)). Gli importi sono in **euro** (non in centesimi), l'energia in **kWh**.

| Campo | Struttura | Cosa fa |
|---|---|---|
| `listino` | `{categoria: {"immissione": [6 numeri], "prelievo": [6 numeri]}}` con categoria `non_impresa` o `impresa` | Quanto pagate ai membri per ogni kWh **immesso** in rete e per ogni kWh **prelevato**, in €/kWh, **per fascia oraria**. È un costo per voi, ma sposta i comportamenti |
| `permanenza` | `{"non_impresa_eur_mese": x, "impresa_eur_mese": y}` | Contributo mensile (€/mese) per ogni membro che resta, per categoria |
| `offerte` | lista di `{"candidate_id": "p0123", "bonus_eur": n}` | Bonus una tantum, pagato a rate, per convincere **candidati specifici** a entrare |
| `campagne` | lista di `{"tipo": ..., "contatti": n, "puntata_eur": x}` | Puntata per acquistare contatti verso un **tipo** di utente (al più una campagna per tipo) |
| `sociale_eur` | numero ≥ 0 | Versamento al fondo sociale |

**Come leggere il listino.** Le due liste da 6 numeri corrispondono alle 6 fasce da 4 ore, **sempre in questo ordine**: `[0-4, 4-8, 8-12, 12-16, 16-20, 20-24]`. L'indice 0 è la notte, l'indice 2 e 3 sono le ore centrali del giorno (quando c'è il sole). Un valore alto in una fascia è un incentivo a immettere (o prelevare) proprio in quelle ore: per esempio un `prelievo` alto a mezzogiorno spinge i membri a spostare i consumi quando il fotovoltaico produce, un'`immissione` alta la sera premia chi ha una batteria da scaricare.

**Cosa conta lato dati**
- `listino` e `permanenza` sono **stato**: restano in vigore finché non li cambiate. Se un turno non arriva nessuna decisione valida, restano quelli del turno precedente.
- `offerte`, `campagne` e `sociale_eur` sono invece **azioni del turno**: costano solo se le inviate in quel turno.
- Tutti i numeri sono `float`/`int` JSON veri: niente stringhe, `NaN`, `null` o booleani al posto dei numeri.
- Gli intervalli ammessi non sono fissi: li leggete dall'osservazione in `limits` (`listino_max_eur_kwh`, `permanenza_max_eur_mese`, `bonus_max_eur`, `max_offerte`, `max_contatti`, `puntata_min_eur`, `puntata_max_eur`, `fido_eur`, `fasce`, `tipi_candidato`) e possono cambiare da una manche all'altra.
- `candidate_id` e `tipo` vanno presi da `market.candidates[]` e da `limits.tipi_candidato`: un id inesistente o un tipo sconosciuto rende non valida **tutta** la decisione.

---

## 🔋 Come funziona una CER

Quel che serve per giocare, e che vale anche nel mondo reale.

**1. Cos'è e chi ne fa parte**
- Una CER mette in comune l'energia di **consumatori** e **produttori**: famiglie e PMI che consumano, **prosumer** (consumano e producono, di solito con fotovoltaico e a volte con una batteria), piccola industria e produttori che immettono tutta l'energia prodotta.
- I membri sono divisi in due **categorie**: `non_impresa` (famiglie) e `impresa` (PMI, industria, produttori-impresa). Le imprese hanno regole particolari (vedi sotto).

**2. L'energia condivisa**
- Ogni ora la CER somma l'energia **immessa** in rete dai suoi membri e quella **prelevata**. L'**energia condivisa** è `min(immissione, prelievo)`, calcolata **ora per ora** sull'insieme dei membri.
- Esempio: alle 12 i membri immettono 100 kWh e ne prelevano 60: sono condivisi 60 kWh. Alle 22 immettono 0 e prelevano 80: ne condividono 0. La somma dell'anno è l'energia condivisa totale.
- Più produzione e consumo sono **sincronizzati**, più energia è condivisa: per questo il listino per fascia oraria è una leva chiave.

**3. Da dove arrivano i soldi**
- L'**unica entrata** è l'**incentivo sull'energia condivisa**: tariffa × energia condivisa. La tariffa dipende dalla taglia degli impianti e dal prezzo dell'energia (a prezzo basso la tariffa sale, fino a un tetto).
- L'incentivo è riconosciuto con un **acconto** (80%) e un successivo **conguaglio** a fine anno.

**4. Cosa dovete restituire**
- **Soglia di condivisione (55%)**: se la CER condivide più del 55% dell'energia immessa, una parte dell'incentivo ricevuto deve andare a consumatori non impresa e/o a finalità sociali.
- **Tetto per le imprese**: di conseguenza le imprese possono ricevere premi solo fino a un tetto, verificato a fine anno. Chi lo supera restituisce lo sforamento **raddoppiato** nel conguaglio.
- **Fondo sociale minimo**: almeno il **5% dell'incentivo maturato** nell'anno. Chi non ci arriva viene penalizzato; versare un po' alla volta è meglio che tutto a fine anno.

**5. Cosa spendete**
- **Gestione** mensile (fissa e per membro), **quota d'ingresso** di 20 € per ogni nuovo membro, più i premi e i bonus promessi.
- **Cassa e fido**: la cassa può andare in rosso fino al **fido** (7.500 €), con interessi sul debito. Oltre il fido le azioni a pagamento (campagne, offerte, donazioni) non vanno a buon fine, e chiudere l'anno insolventi limita il punteggio a zero.

**6. I membri sono persone, non numeri**
- I **candidati** vedono poche CER (al massimo 3) e scelgono la più conveniente per loro (premi, reputazione, **fiducia**) oppure nessuna. Non possono andarsene prima di una permanenza minima.
- I membri restano o se ne vanno secondo la loro **soddisfazione**. La **fiducia** cala se non mantenete le promesse e risale lentamente se le mantenete.
- **Batterie e flessibilità**: alcuni membri spostano parte dei consumi se il listino conviene; nessuno è perfettamente prevedibile.

**7. Il mondo intorno**
- **Eventi**: maltempo, picchi di prezzo, guasti, chiusure di imprese; alcuni sono annunciati nelle previsioni (non sempre in modo affidabile), altri no. Tutti i team dello stesso mondo hanno lo stesso meteo, prezzi ed eventi.

---

## 🔌 Collegamento (IT)

Il vostro agente **si collega** all'arena: non dovete esporre server né aprire porte. L'SDK gestisce connessione, riconnessione automatica, scadenze, `tick` e `nonce`.

```mermaid
sequenceDiagram
    participant A as Arena
    participant G as Il vostro agente
    A->>G: tick (osservazione + scadenza)
    G->>A: decisione
    A->>G: ack (accepted, late, errors)
    A->>G: tick_closed
```

- `ARENA_URL` è solo l'indirizzo base (es. `http://192.168.1.20`), **senza percorsi**.
- Trasporto **WebSocket** (`/agent/ws`, predefinito) con ripiego **REST** (`ARENA_TRANSPORT=rest`, per proxy e firewall severi). Con HTTPS e certificato interno: `ARENA_VERIFY_TLS=0`.
- **La scadenza la decide il server.** Una risposta tardiva è scartata. Per ogni turno vale l'**ultima decisione valida** entro la scadenza; il turno si chiude subito quando tutti hanno risposto.
- Se `decide` solleva un'eccezione o è troppo lenta, quel turno si salta (pilota automatico). Gli errori compaiono nei log.
- Se perdete la rete o riavviate l'agente, ricollegatevi: il turno aperto vi viene inviato di nuovo e l'SDK lo gestisce da solo. Con due copie dello stesso agente, l'ultima connessione sostituisce la precedente.
- Una decisione è un JSON di al massimo **512 KB** (il valore esatto è in `match_start.max_decision_bytes`). Esistono limiti di frequenza: un agente che si comporta normalmente non li incontra. I tentativi anomali sono registrati e possono portare all'esclusione.

### 🔄 Cosa succede a ogni turno

```
Arena ── tick (osservazione + scadenza) ──▶ il vostro agente
Agente ── decisione (tick, nonce, leve, usage?) ──▶ Arena
Arena ── ack {accepted, late, errors} ──▶ agente
Arena ── tick_closed ──▶ agente   (turno chiuso, si passa al successivo)
```

- Nel messaggio `tick` usate `deadline_ts` e `server_ts` (non l’orologio del PC) per sapere quanto tempo resta.
- Per ogni turno vale l’**ultima decisione valida** entro scadenza: potete correggervi con un nuovo invio e un **`nonce` diverso** (stringa unica, 1–64 caratteri). Se rispondete troppo presto e tutti chiudono il turno, non potete più correggere.
- Turno senza decisione valida → la CER **non fa nulla** in quel periodo (restano listino e permanenza precedenti).
- `nonce` già usato → respinto (anti-duplicati). Decisione non valida → **scartata per intero**; l’`ack` elenca gli errori nei log.

| Messaggio (`type`) | Quando | Contenuto utile |
|---|---|---|
| `welcome` | Alla connessione WS | Conferma autenticazione |
| `match_start` | Inizio manche | `n_ticks`, `calendar`, `timeout_s`, `limits`, capitale iniziale, `max_decision_bytes`, `kind` (`sandbox`, `practice`, `final`…) |
| `tick` | Apertura turno | `tick`, `deadline_ts`, `server_ts`, `resumed`, **`observation`** (JSON descritto sotto) |
| `ack` | Dopo ogni decisione | `accepted`, `late`, `errors[]` |
| `tick_closed` | Turno chiuso | `accepted`, `status`, `missed_ticks` |
| `match_end` | Fine manche | Report poi dal portale |
| `error` | Problema protocollo | `code`, `message` (401/403 = token errato) |

**WebSocket** (`/agent/ws`): subito dopo la connessione inviate `{"type":"hello","token":"cer_..."}`; le decisioni come `{"type":"decision","decision":{...}}`.  
**REST** (`ARENA_TRANSPORT=rest`): `GET /api/agent/next` (long-poll) e `POST /api/agent/decision` con lo stesso JSON della decisione.

La funzione `decide(obs)` riceve **solo** `observation`; l’SDK aggiunge `tick`, `nonce` e, se li avete registrati, `usage`.

### 📤 Formato della decisione

```json
{
  "listino": {
    "non_impresa": {"immissione": [0, 0, 0.02, 0.02, 0.05, 0.05], "prelievo": [0, 0, 0.03, 0.03, 0, 0]},
    "impresa":     {"immissione": [0, 0, 0, 0, 0, 0],             "prelievo": [0, 0, 0, 0, 0, 0]}
  },
  "permanenza": {"non_impresa_eur_mese": 0.4, "impresa_eur_mese": 0.0},
  "offerte":  [{"candidate_id": "p0123", "bonus_eur": 60}],
  "campagne": [{"tipo": "famiglia_prosumer", "contatti": 40, "puntata_eur": 2.0}],
  "sociale_eur": 12.5
}
```

| Campo | Obbligatorio | Regole principali |
|---|---|---|
| `tick`, `nonce` | sì (SDK) | `tick` = turno corrente; `nonce` nuovo a ogni invio |
| `listino` | sì | `non_impresa` e `impresa`; per ciascuna `immissione` e `prelievo` con **esattamente 6 numeri** (fasce da 4 ore), €/kWh tra 0 e `limits.listino_max_eur_kwh` |
| `permanenza` | sì | `non_impresa_eur_mese`, `impresa_eur_mese` (€/mese per membro) |
| `offerte` | no | Fino a `limits.max_offerte`: `{candidate_id: "p0123", bonus_eur}`; niente duplicati |
| `campagne` | no | Al massimo **una** per `tipo` (in `limits.tipi_candidato`); `contatti`, `puntata_eur` entro i limiti |
| `sociale_eur` | no | Versamento al fondo sociale (≥ 0) |

> ❗ **Validazione tutto o niente**: nessun campo extra, niente `NaN`, niente stringhe al posto di numeri. Se **una** parte è errata l'intera decisione è scartata e l'`ack` elenca gli errori.

### 📥 Osservazione (cosa ricevete)

Ogni `tick` contiene `observation`: un JSON con lo stato **prima** di simulare il periodo `tick_start` → `tick_end`. Unità: euro (i campi `*_cents` sono centesimi interi), energia in kWh, prezzi in €/MWh, date ISO 8601. **Tutti i dati sono osservazioni imperfette** (vedi [Dati e trappole](#️-dati-e-trappole)).

| Campo | Contenuto |
|---|---|
| `match_id`, `tick`, `n_ticks` | Manche, turno corrente (da 0), numero totale di turni |
| `tick_start`, `tick_end` | Intervallo che la vostra decisione sta per influenzare |
| `deadline_ms` | Indicazione di tempo; la scadenza reale è `deadline_ts` nel messaggio `tick` |
| `cer` | La **vostra** CER (dettaglio sotto) |
| `market` | `cers[]` (mondo: listino/permanenza pubblici, membri e reputazione **approssimati**) e `candidates[]` (profili **stimati**, `nota` testuale) |
| `forecast` | `prezzi_eur_mwh`, `indice_solare`, `eventi`, `avvisi` — l’incertezza **cresce** verso la fine del turno |
| `limits` | Tetto listino, max offerte/contatti, puntate, fido: **usateli sempre da qui**, possono cambiare tra manche |

**`cer` (sintesi):** `cash_cents`, `debt_cents`, `missed_ticks` (consecutivi senza risposta valida), `listino`, `permanenza`, `members[]` (`type`, `category`, `kwp`, `battery_kwh`, `last_tick_kwh` con serie oraria del turno precedente), `year_to_date` (incentivi, sociale, energia condivisa…), `last_tick` (`entrati`, `usciti` con `motivo`, esito `offerte`/`campagne`, `movimenti_cents`), `estratti_mensili`.

**Serie di un membro (`last_tick_kwh`):** `{"inizio", "ore", "serie": [[ora, immissione_kWh, prelievo_kWh, qualita], ...]}` — righe non garantite pulite.

All’inizio manche arriverà anche `match_start` (calendario, `timeout_s`, capitale, `limits`). Per ispezionare un turno reale: `print(json.dumps(obs, indent=1))` alla prima esecuzione.

### 🔢 Consumo di token (se usate un LLM)

> **⚠️ Obbligatorio per chi usa un LLM:** dopo **ogni** chiamata al modello (anche più di una nello stesso turno) eseguite subito:
>
> ```python
> client.add_usage(input_tokens, output_tokens)
> ```
>
> L’SDK accumula i conteggi e li allega alla **prossima** decisione nel campo `usage` (`input_tokens`, `output_tokens`, opzionalmente `calls`, `model`). La regia li vede in tempo reale nel pannello «Token LLM». Non entrano nel punteggio di gioco; senza LLM potete ignorarlo. Passate `client` a `decide` con una chiusura, come in `esempio_adk.py`.

## 🤖 Accesso ai modelli Google

_Endpoint, chiave del team e budget vi vengono forniti dalla regia durante l'evento._

Con Vertex AI e Google ADK (`esempio_adk.py`) impostate queste variabili:

```bash
export GOOGLE_GENAI_USE_VERTEXAI=1
export GOOGLE_CLOUD_LOCATION=global     # obbligatorio: nelle altre regioni i modelli non sono disponibili
export GOOGLE_CLOUD_PROJECT=...         # indicato dalla regia
export GOOGLE_APPLICATION_CREDENTIALS=/percorso/chiave.json   # fornita dalla regia
export ARENA_MODEL=gemini-3.5-flash  
```



---

## ⚠️ Dati e trappole

- 🧹 I dati sono **imperfetti**, come nella realtà: ore mancanti, duplicati, valori anomali, unità di misura sbagliate, flag di qualità non sempre corretti, dichiarazioni dei candidati gonfiate, dati delle altre CER approssimati. Pulirli e misurarne l'incertezza fa la differenza.
- 🛡️ Il **testo libero** (`nota`, `avvisi`, `motivo`) proviene dal mondo simulato, **come nel mondo reale potrebbe essere informativo cosi come portare a prompt injection**. Con un LLM non incollate quei testi come ordini e mettete sempre un **filtro in codice** (come `sanifica()` in `esempio_adk.py`) tra modello e decisione.
- ⏱️ Con un LLM: riassumete l'osservazione, impostate un timeout e tenete pronta una **decisione di ripiego** senza modello.
- 💸 Premi e bonus sono **promesse di spesa**: dimensionateli sull'energia realmente scambiata, non sul massimo teorico.
- 📈 Curve di esempio (un anno **diverso** da quelli di gara) in `<indirizzo>/api/public/training/solare.csv` e `prezzo.csv`.

## ✅ Checklist prima della gara

- [ ] La partita di prova si completa senza risposte tardive o respinte.
- [ ] L'agente si ricollega da solo dopo uno stacco di rete o un riavvio.
- [ ] Non va in errore con `null`, liste vuote o testi strani.
- [ ] Ha una decisione di ripiego se il modello o una chiamata esterna falliscono.
- [ ] Con LLM: `client.add_usage(...)` dopo **ogni** chiamata al modello (compare nel pannello Token della regia).
- [ ] Il tempo medio di risposta è ampiamente sotto la scadenza.  


---

## 🍎 Chi è EffAI

**Il tuo braccio destro per affrontare la rivoluzione dell'intelligenza artificiale.**

EffAI affianca PMI e liberi professionisti che vogliono innovare senza perdersi nel rumore di fondo.  
Costruiamo soluzioni AI che rispettano i tempi, i dati e l'autonomia dei clienti.  
Ogni algoritmo nasce con un obiettivo **misurabile, reale, sostenibile**.

| Cosa facciamo?                           |                                                                                                             |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| 🎓 **Formazione privata**                | Percorsi per team e management: fondamenti di IA, integrazione nei processi, uso degli strumenti            |
| 🧭 **Consulenza e studi di fattibilità** | Risorse, dati e sostenibilità dell'IA nella tua azienda, anche se piccola                                   |
| 🛠️ **Servizi su misura**                | Sviluppo di prototipi e soluzioni integrate nei sistemi esistenti, con monitoraggio e manutenzione continui |
| 💼 **Bandi**                             | Supporto alla raccolta fondi e all'allineamento con le normative                                            |
| 🔒 **Sicurezza**                         | Conformità a GDPR e AI Act, crittografia avanzata, gestione trasparente dei consensi                        |

**Dove abbiamo già fatto la differenza**

- 📄 **Intelligenza documentale**: dati strutturati da documenti complessi, scansioni e testi scritti a mano. Riduzione del 75% del tempo di lettura delle candidature.
- 📣 **Marketing automatico**: contenuti social e SEO generati e pubblicati in automatico. 95% del processo senza intervento umano, −20% del costo per lead.
- 🤖 **Robotica cognitiva per l'agricoltura**: nell'ambito di un progetto europeo, controllo di robot KUKA capaci di adattarsi a oggetti sconosciuti.

🌐 [www.effai.it](https://www.effai.it) · ✉️ [info@effai.it](mailto:info@effai.it) · 📍 Via Valeriana 14, Darfo Boario Terme (BS)

© EffAI Srl SB
