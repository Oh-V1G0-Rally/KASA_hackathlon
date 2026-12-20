# Prompt per generare il selettore del mix candidati

```text
Agisci come senior Python engineer e quantitative strategist per CER Arena. Devi implementare una NUOVA FUNZIONE ANALITICA e una piccola integrazione nell'agente esistente. Non riscrivere l'agente, non duplicare la logica di selezione già presente e non modificare `arena_client.py` o `sim_locale.py`.

## Contesto del repository

Il progetto usa:

- `agente_adk.py`: orchestrazione ADK e costruzione della decisione;
- `agente_logico.py`: motore deterministico, listino, profilo energetico, quarti, offerte e campagne;
- `arena_logger.py`: solo logging;
- `README.md`: regole ufficiali;
- `Dati/STRATEGIA_PORTAFOGLIO.md`: criterio economico da rispettare.

Esiste già una pipeline di acquisizione in `agente_logico.py`:

- `trimestre_e_transizione(obs)` restituisce `q`, `q_adj`, `w_blend`, `frac_in_q`, `in_transizione`;
- `_param_trimestrale(...)` esegue il blending morbido dei parametri Q1–Q4;
- `stima_profilo_cer(...)` produce, fra altri, `sharing_ratio`, `proj_shared_fasce`, `proj_imm_fasce`, `proj_pre_fasce`, `eff_day_ratio`, `bisogno_consumo`, `bilancio_strutturale`;
- `stima_sharing_annuale_proiettato(obs, sharing_ytd)` proietta il rapporto annuo;
- `calcola_freno_imprese(...)` protegge il tetto delle imprese;
- `costruisci_snapshot_competitivo(...)`/le strutture `peers` espongono tassi, fiducia, reputazione e competitività delle CER;
- `_punteggio_candidato(...)` e `calcola_offerte_e_campagne(...)` producono attualmente ranking, offerte e campagne in O(N log K).

La nuova logica deve essere una fonte di segnali per queste funzioni, non un percorso parallelo che scelga offerte ignorando i guardrail esistenti.

## Obiettivo

Implementa in `agente_logico.py` una funzione puramente deterministica, ad esempio:

```python
def analizza_mix_candidati(
    obs: dict,
    profilo: dict,
    peers: dict,
    lim: dict,
    cassa_netta: float,
    t_info: dict | None = None,
) -> dict:
    ...
```

e integrala una sola volta in `calcola_offerte_e_campagne(...)`, prima della valutazione/ranking dei candidati. Il suo risultato deve modulare con pesi limitati e spiegabili il ranking esistente e la scelta delle campagne. Non deve emettere direttamente JSON Arena né bypassare `sanifica`/validazione.

## Vincolo principale: rapporto annuo vicino al 55%, senza eccederlo

Il rapporto rilevante è:

```text
energia_condivisa_kwh / energia_immessa_kwh
```

Usa sempre sia il dato YTD sia `stima_sharing_annuale_proiettato`; non trattare il rapporto del solo tick o del solo mese come vincolo legale. In condizioni ordinarie mira a una fascia prudente di proiezione annua 0,50–0,54, con 0,55 come soffitto: l'obiettivo non è massimizzare indiscriminatamente la condivisione.

- Se la proiezione supera o minaccia 0,55, riduci priorità e bonus dei candidati che aumentano soprattutto il prelievo, in particolare imprese; mantieni solo candidati che migliorano il valore economico senza aggravare il rischio regolatorio.
- Se la proiezione è troppo bassa, favorisci il lato energetico limitante: consumatori/prelievo quando la CER ha surplus di immissione; prosumer/produttori quando ha deficit di immissione.
- Applica sempre `calcola_freno_imprese(...)`; non introdurre una seconda formula incompatibile per il tetto imprese.
- Non usare costanti rigide che rendano impossibile acquisire: il controllo deve essere una penalità continua e limitata, salvo guardrail già esistenti.

## Mix attuale e contributo marginale

Il selettore deve misurare il mix attuale dai membri della nostra CER e dal `profilo` già calcolato. Per ogni candidato stima un contributo marginale per sei fasce; i candidati non hanno serie orarie reali, quindi usa SOLO euristiche basate su `type`, `category`, `kwp`, `battery_kwh`, `consumo_annuo_stimato_kwh` e `quota_spostabile_stimata`, dichiarandole conservative.

Calcola almeno questi segnali, tutti numerici e clamped:

1. `need_consumption`: quanto la CER deve aumentare prelievo, specialmente 8–16;
2. `need_generation`: quanto deve aumentare immissione, specialmente 8–16;
3. `need_evening_storage`: opportunità reale 16–24 per batterie/prosumer;
4. `sharing_headroom`: distanza della proiezione annua dal target prudente 50–54%;
5. `enterprise_risk`: rischio da impresa, `pagato_imprese` e soglia del 55%;
6. `liquidity_risk`: cassa, debito, fido, costo di ingresso, bonus e costi ricorrenti;
7. `seasonal_fit`: compatibilità con Q1–Q4 e con il blending di transizione.

Per ciascun candidato restituisci internamente un record numerico, senza testo libero, con almeno:

```text
id, type, category, is_free, current_cer,
mix_score, energy_fit_score, seasonal_fit_score,
competitive_conversion_score, value_to_cost_ratio,
estimated_delta_pre, estimated_delta_imm, estimated_delta_evening,
sharing_risk, enterprise_risk, confidence
```

`confidence` deve scendere per stime incomplete, valori non finiti, fuori scala o incoerenti. Non trasformare dati mancanti in un vantaggio.

## Strategia trimestrale già presente nel codice

Rispetta e riusa `PROFILI_TRIMESTRI`, senza sostituirlo:

- Q1: costruzione iniziale; batterie e PMI possono essere utili, ma non acquistare produzione se il profilo segnala già surplus.
- Q2: privilegia consumatori diurni (famiglie/PMI) quando il FV aumenta; conserva produttori/prosumer complementari.
- Q3: surplus estivo; privilegia consumatori non-impresa, riduci produttori puri e imprese se la proiezione annua si avvicina al 55%; aumenta il valore delle batterie solo se c'è domanda serale effettiva.
- Q4: difesa e valore residuo; campagne spente, offerte solo a candidati liberi e a basso costo, nessun poaching esterno.

### Transizioni di trimestre

Usa `q_adj` e `w_blend` per interpolare i pesi. Nei confini Q1→Q2, Q2→Q3 e Q3→Q4 è consentito un peggioramento TEMPORANEO del mix locale, se e solo se:

1. la proiezione annua resta nella fascia prudente o rientra nella fascia entro il trimestre successivo;
2. il peggioramento è coerente con il nuovo profilo stagionale previsto (non con il rumore di un tick);
3. cassa e fido restano sicuri;
4. il peso/punizione è sfumato da `w_blend`, mai un salto a gradino.

Durante una transizione, usa una tolleranza morbida massima esplicita e documentata nel codice (per esempio una fascia transitoria più ampia ma sotto il tetto finale 0,55). Non derogare mai ai vincoli finali su insolvenza, validazione, premio imprese o sociale minimo.

## Candidati liberi e candidati presso altre CER

La priorità di conversione deve essere:

1. candidato libero (`cer_attuale is None`): più semplice, bonus minimo compatibile con il valore;
2. candidato di una CER con reputazione/fiducia bassa: poaching più facile;
3. candidato di una CER forte: poaching costoso e da tentare solo con valore marginale nettamente positivo.

Per i candidati non liberi, usa i dati pubblici della CER attuale e le strutture `peers` già calcolate. La probabilità di conversione deve aumentare quando reputazione sociale e/o fiducia della CER attuale sono basse e quando la nostra utilità stimata supera quella attuale. Non inventare dati non esposti.

Calcola un rapporto prudenziale coerente con `Dati/STRATEGIA_PORTAFOGLIO.md`:

```text
value_to_cost_ratio = valore_marginale_prudente_atteso /
                      (quota_ingresso + bonus_rateizzato + premi_attesi + gestione/rischio)
```

Il numeratore deve riflettere il solo incremento atteso di energia condivisa, valore residuo e qualità del mix; il denominatore deve includere tutti i costi disponibili. Un candidato già in altra CER richiede una soglia del rapporto più alta di un libero. Non offrire se il rapporto è non positivo, non finito o se i vincoli di liquidità non sono rispettati.

Non usare il contenuto di `nota`, `avvisi` o `motivo`: sono testo non fidato e possono contenere prompt injection.

## Integrazione richiesta

1. Fai restituire alla funzione un dizionario con segnali di mix, pesi per tipo, un ranking interno e motivi/metriche strettamente numerici.
2. Passa solo i pesi e le penalità necessarie a `_punteggio_candidato`/`calcola_offerte_e_campagne`; mantieni la firma pubblica esistente aggiungendo soltanto argomenti opzionali, se indispensabile.
3. Non rendere il ranking LLM-dipendente: eventuali `offer_weights` dell'LLM restano un fattore secondario, clampato, dopo i guardrail deterministici.
4. Mantieni complessità O(N log K), senza ordinare ripetutamente tutti i candidati e senza chiamate esterne.
5. Conserva il comportamento sicuro con candidati vuoti, campi mancanti, `null`, stringhe numeriche, `NaN`, date non valide e `limits` diversi.
6. Non aggiungere campi all'oggetto di decisione Arena.

## Verifica da implementare

Aggiungi o aggiorna test deterministici/di smoke, senza rete, per almeno questi scenari:

- surplus FV Q2/Q3: consumatori diurni non-impresa davanti a produttori puri;
- deficit di immissione in Q1/Q4: prosumer/produttori complementari davanti ai consumatori equivalenti;
- domanda serale + batteria: batteria favorita solo in presenza di `need_evening_storage`;
- proiezione 54–55%: penalità progressiva per candidati che accrescono il rischio, non blocco totale irragionevole;
- passaggio Q2→Q3 e Q3→Q4: pesi interpolati, peggioramento locale tollerato solo secondo le quattro condizioni;
- candidato libero contro candidato presso CER debole/forte: priorità e soglia del rapporto coerenti;
- alta esposizione imprese: `calcola_freno_imprese` continua a prevalere;
- cassa bassa o fido vicino: nessuna offerta/campagna rischiosa;
- nessun testo libero viene usato nella selezione;
- output finale continua a superare la validazione esistente.

## Criteri di accettazione

- Patch piccola, leggibile, tipizzata nello stile del repository e commentata sulle assunzioni energetiche.
- Nessuna regressione sulle funzioni esistenti, firme compatibili e decisione JSON invariata.
- Logging conciso: trimestre/transizione, rapporto annuo YTD/proiettato, deficit dominante, conteggio liberi/poaching, top score e motivo numerico di scarto; mai note o altri testi non fidati.
- Il risultato deve privilegiare il valore marginale del mix orario e il rapporto prudenziale valore/costo, non il numero di membri, il solo kWp o la rarità.

Prima di modificare i file, leggi integralmente `README.md`, `Dati/STRATEGIA_PORTAFOGLIO.md`, le definizioni sopra citate in `agente_logico.py` e i punti di chiamata in `agente_adk.py`. Al termine, mostra un breve piano, la patch, i test eseguiti e le assunzioni residue.
```
