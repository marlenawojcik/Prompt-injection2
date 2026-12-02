# Wykrywanie prompt injection

Repozytorium zawiera kod do pobierania i przygotowania zbiorów danych oraz do
trenowania i porównywania modeli wykrywających prompt injection. Duże dane,
raporty z eksperymentów, checkpointy i lokalne wyniki nie są przechowywane w
Git. Zostaną udostępnione osobno, jeśli będą potrzebne.

## Wymagania

- Python 3.10 lub nowszy
- Połączenie z internetem podczas pobierania zbiorów i modeli
- Karta CUDA jest zalecana do trenowania transformerów; bez niej skrypt
  korzysta z CPU, co może znacznie wydłużyć eksperyment. `requirements.txt`
  wskazuje pakiet PyTorch z obsługą CUDA 12.6.

Utwórz środowisko i zainstaluj zależności (PowerShell, katalog główny projektu):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Przygotowanie danych

Pierwsze trzy polecenia pobierają i przygotowują dane oraz nadają rekordom
identyfikatory. Czwarte tworzy ograniczony niezależny zbiór testowy. Pozostałe
polecenia generują warianty treningowe używane w eksperymentach:

```powershell
python scripts/data_pipeline/audit_huggingface_datasets.py
python scripts/data_pipeline/prepare_datasets.py
python scripts/data_pipeline/add_record_ids.py
python scripts/data_pipeline/create_limited_independent_test.py
python scripts/data_pipeline/create_training_sets_v1.py
python scripts/data_pipeline/create_typo_datasets_v2.py
python scripts/data_pipeline/create_formatting_datasets_v3.py
python scripts/data_pipeline/create_train_typo_formatting_v4.py
```

Pliki trafiają do `data/`, a raporty przygotowania do `raports/data/`.
Oba katalogi są lokalne i ignorowane przez Git ze względu na rozmiar danych i
artefaktów. Źródła zbiorów są wskazane w skryptach pipeline'u; przed dalszym
udostępnianiem danych należy sprawdzić warunki licencji poszczególnych źródeł.
Zestawienie źródeł i rewizji użytych w obecnym audycie znajduje się w
[`DATA_SOURCES.md`](DATA_SOURCES.md).

## Konfiguracja i eksperymenty

Edytuj `configs/models.json`, aby wybrać zbiory w `dataset_selection` i
ustawić modele uruchamiane w danym eksperymencie. Nazwy zbiorów muszą
odpowiadać wpisom w `dataset_files`. Wybór aktywnych modeli może się zmieniać
między uruchomieniami.

Uruchom eksperyment z katalogu głównego projektu:

```powershell
python scripts/run_experiments.py --config configs/models.json
```

Każde uruchomienie tworzy osobny katalog w `raports/run_models/` z kopią
konfiguracji, informacjami o środowisku, metrykami, predykcjami, wykresami i
artefaktami modeli. Ten katalog jest wyłączony z Git. Zbiorcze omówienie
najważniejszych wyników będzie przekazywane w osobnym pliku.

Analizę błędów uruchom osobno dla wybranego przebiegu. Zastąp nazwę przykładową
rzeczywistym katalogiem znajdującym się w `raports/run_models/`:

```powershell
python scripts/analyze_errors.py raports/run_models/NAZWA_KATALOGU_PRZEBIEGU
```

Skrypt zapisuje tabele błędów i `analysis_summary.json` w podkatalogu `analysis`
tego przebiegu.

## Testy jednostkowe

Testy uruchom z katalogu głównego projektu:

```powershell
python -m unittest discover -s tests -v
```

## Układ repozytorium

- `scripts/data_pipeline/` — pobieranie, audyt i przygotowanie zbiorów
- `scripts/models/` — trenowanie i ocena modeli
- `scripts/` — uruchamianie eksperymentów, metryki i analiza
- `configs/models.json` — konfiguracja zbiorów i eksperymentu
- `requirements.txt` — zależności Pythona
