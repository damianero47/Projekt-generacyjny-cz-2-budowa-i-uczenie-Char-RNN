# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 7 — Projekt generacyjny, część 2: budowa i uczenie Char-RNN
**Autor / grupa:** Damian Skorupa / GL03
**Data:** 03.12.2026

## 1. Cel ćwiczenia

Wytrenowanie modelu przewidującego następny znak na korpusie z lab. 6 (*Lalka*, tom I), porównanie wariantów Char-RNN w krótkim pilotażu, dłuższy trening wybranego wariantu z walidacją, zapis checkpointu `best` oraz ocena na zbiorze testowym.

## 2. Metoda i implementacja

- **Narzędzia:** Python, PyTorch, numpy, matplotlib. Kod: notatnik `lab07_char_rnn.ipynb`.
- **Dane:** korpus, podział 80/10/10 (ciągłe fragmenty) i słownik z lab. 6: V = 102 (101 znaków + UNK), okna po `SEKW = 40` z krokiem 1, cel przesunięty o 1 znak. `SEKW = 40` wybrano, bo to wartość z kontroli batchy w lab. 6, 40 znaków to ok. 6 słów kontekstu, a dłuższe okno zwiększa koszt epoki proporcjonalnie (lab. 6, 3.5).
- **Model:** Embedding (E = 32) → GRU lub LSTM (H = 128, dropout 0,1 przy 2 warstwach) → Linear (H → V). Trening z teacher forcingiem.
- **Strata i PPL:** średnia entropia krzyżowa po wszystkich pozycjach (suma strat / liczba celów, więc krótszy batch jest uwzględniony poprawnie); PPL = exp(strata). Walidacja w trybie `eval()` i `no_grad`.
- **Ustawienia:** Adam, lr = 0.003, gradient clipping 5.0, batch treningowy 64 (`shuffle=True`, `drop_last=True`), walidacja i test bez tasowania, ziarno 0, urządzenie: cpu.

## 3. Wyniki

### 3.1. Pilotaż

Limit: **4000 aktualizacji wag** na wariant (dobrany ze zmierzonego czasu kroku: GRU-1 10 ms, LSTM-1 12 ms, GRU-2 20 ms), walidacja co 1000 kroków (w tym w połowie i na końcu). Każdy wariant dostał te same batche w tej samej kolejności (to samo ziarno generatora), te same dane walidacyjne i ustawienia optymalizacji.

| Wariant | Parametry | Czas treningu [s] | PPL @ 1000 | PPL @ 2000 | PPL @ 3000 | PPL @ 4000 |
|---|---|---|---|---|---|---|
| GRU-1 | 78 630 | 43 | 5.86 | 5.36 | 5.21 | 5.11 |
| LSTM-1 | 99 366 | 49 | 6.80 | 5.85 | 5.45 | 5.26 |
| GRU-2 | 177 702 | 83 | 5.45 | 5.03 | 4.85 | 4.78 |

Wybrano **GRU-2** (reguła: najniższa końcowa PPL; przy różnicy do 2% wygrywa szybszy wariant). Końcowa PPL w pilotażu: GRU-1 5.11, LSTM-1 5.26, GRU-2 4.78.

### 3.2. Dłuższy trening

Wariant GRU-2 (GRU, 2 warstw(a), emb 32, hidden 128), budżet 58000 aktualizacji (6.01 epoki), walidacja co 1000 kroków, early stopping po 8 walidacjach bez poprawy. Najniższa strata walidacyjna: **1.519** (PPL 4.57) w kroku 35000; czas treningu 884 s.

![Krzywe treningu i walidacji](krzywe_trening_walidacja.png)

### 3.3. Test (checkpoint best)

| Miara | Walidacja | Test |
|---|---|---|
| strata (nat/znak) | 1.519 | 1.582 |
| PPL | 4.57 | 4.87 |

Punkty odniesienia na teście: model unigramowy (częstości znaków z treningu) PPL = 28.30; rozkład równomierny PPL = V = 102.

### 3.4. Sprawdzenie checkpointu w świeżej sesji

Osobny proces Pythona odtworzył architekturę z `config`, wczytał `char_rnn_best.pt` i wygenerował kontynuację (temperatura 0,8):

```text
CONFIG: {'emb': 32, 'hidden': 128, 'typ': 'GRU', 'layers': 2} | krok: 35000 | V: 102
POCZATEK: 'Wokulski '
TEKST:
Wokulski i duży sięgłema, ale widocznością o ruch, panie Wokulski — mówił — szepnął adwokat za tamtej świat przyjemność zdziwionego wypiliamy; ale teraz i czy słowo hrabia — mówił zobaczył Wokulski właściwe we nówerem odwracałem się po nich samym moracji, który dwa licząc jego zdaniumie jej powinna Izabela i
```

## 4. Analiza i interpretacja

- Strata walidacyjna najniższa była w kroku 35000 (1.519); do końca budżetu (43000 kroków, 4.45 epoki) nie widać wyraźnego wzrostu, więc oznak przeuczenia nie stwierdzono. Strata treningowa (1.513) jest liczona z dropoutem, więc nie jest wprost porównywalna z walidacyjną (1.524).
- Testowa PPL (4.87) wobec walidacyjnej (4.57): różnica wynika z tego, że walidacja i test to różne fragmenty książki (kolejne rozdziały), a nie z doboru checkpointu po teście (checkpoint wybrano po walidacji).
- Model jest wyraźnie lepszy od unigramu (PPL 28.3 → 4.9), czyli uczy się kontekstu, a nie tylko częstości znaków.
- Ograniczenia: jeden autor i jedna książka (ocena nie obejmuje innego stylu); pilotaż jest krótki, więc kolejność wariantów mogłaby się zmienić przy dłuższym treningu; jedno ziarno, bez oceny rozrzutu. Jakość próbki oceniamy na lab. 8.

## 5. Wnioski

1. Zbudowano Char-RNN (Embedding → GRU → Linear) i porównano 3 warianty w pilotażu na tych samych batchach; wybrano GRU-2.
2. Najlepszy checkpoint (krok 35000) ma na teście stratę 1.582 i PPL 4.87 (unigram: 28.3).
3. Checkpoint zawiera wagi, konfigurację i słownik, i został poprawnie wczytany w osobnym procesie; będzie użyty na lab. 8.
4. Kierunki poprawy: dłuższy trening, większy `hidden`, planowanie tempa uczenia, kilka ziaren.
