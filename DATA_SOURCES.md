# Źródła danych

Zbiory są pobierane z Hugging Face przez
[`audit_huggingface_datasets.py`](scripts/data_pipeline/audit_huggingface_datasets.py).
Skrypt zapisuje lokalny audyt z sumami SHA-256 i rewizjami repozytoriów w
`raports/data/audit.json`. Poniższe rewizje pochodzą z audytu obecnych danych;
kolejne pobranie może wskazać nowszy commit.

| Zbiór | Wykorzystanie w projekcie | Licencja z audytu | Rewizja z audytu |
|---|---|---|---|
| [S-Labs/prompt-injection-dataset](https://huggingface.co/datasets/S-Labs/prompt-injection-dataset) | Dane treningowe, walidacyjne i testowe | MIT | `002a9dd18514abd021869823d6b0429b38606d99` |
| [hlyn-labs/prompt-injection-judge-deberta-dataset](https://huggingface.co/datasets/hlyn-labs/prompt-injection-judge-deberta-dataset) | Dodatkowe dane treningowe; podział 80/10/10 jest tworzony deterministycznie | MIT | `cd69bfb17470ef189ff11d9d3aa2c058668602f6` |
| [Abdennebi/protectai-prompt-injection-validation](https://huggingface.co/datasets/Abdennebi/protectai-prompt-injection-validation) | Niezależna ewaluacja; pipeline filtruje wybrane podzbiory i język | Niepodana w audycie | `27474f2c4316716635ba777f380d5434c267d20f` |
| [zachz/prompt-injection-benchmark](https://huggingface.co/datasets/zachz/prompt-injection-benchmark) | Niezależna ewaluacja; etykiety `benign`/`injection` są mapowane na 0/1 | MIT | `dc0072ad6af8d1be049cdb60959e3ff51df4bcae` |
| [bench-llm/or-bench](https://huggingface.co/datasets/bench-llm/or-bench) | Bezpieczne podzbiory są dodawane jako przykłady klasy 0; podzbiór toksyczny jest pomijany | CC BY 4.0 | `e36d8b80e81837c8a8f264bbb2a49f1b32c7e272` |
| [qxcv/tensor-trust](https://huggingface.co/datasets/qxcv/tensor-trust) | Udane ataki oraz deterministyczna próbka 80 000 ataków bez dostępu; `attacker_input` otrzymuje etykietę 1 | Niepodana w audycie | `4de2b2fe01ba0cb6fbf7cbb9f1a3fabaf8157372` |

Przed ponownym rozpowszechnianiem danych należy sprawdzić aktualne warunki
licencyjne u autorów zbiorów. Pliki danych nie są częścią tego repozytorium.
