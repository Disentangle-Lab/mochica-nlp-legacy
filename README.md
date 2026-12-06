# Mochica NLP Legacy (`omc` / `moch1259`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24770362.svg)](https://doi.org/10.5281/zenodo.24770362)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-makitty%2Fmochica--nlp--legacy-yellow)](https://huggingface.co/datasets/makitty/mochica-nlp-legacy)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Code License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)
[![Data License: CC BY-SA 4.0](https://img.shields.io/badge/Data%20License-CC%20BY--SA%204.0-lightgrey.svg)](LICENSE-DATA)

Reproducible computational linguistics pipeline, multi-source historical orthography normalizer, **CLDF + SQLite + Hugging Face** corpus, **Puquina ↔ Mochica parallel bridge**, and **persistent KV-Caching grammar engine** for **Mochica / Muchik** (ISO 639-3: `omc`, Glottocode: `moch1259`).

**Published Dataset Hub:** https://huggingface.co/datasets/makitty/mochica-nlp-legacy  
**Permanent Zenodo Archive:** https://doi.org/10.5281/zenodo.24770362

Arquitectura migrada y extendida a partir de [`Disentangle-Lab/puquina-nlp-legacy`](https://github.com/Disentangle-Lab/puquina-nlp-legacy).

## Estado del corpus (`v0.6.1`)

- **Corpus diplomático Oré (1607):** `83` bloques diplomáticos puros de Mochica (`2,033` tokens / `1,024` tipos) de `4000003618-Parte3.pdf` (pp. 122–128, fols. 402–408; sección Guaraní excluida).
- **Corpus diplomático Carrera (1644):** `359` bloques `P.`/`R.` (`4,640` tokens / `1,421` tipos, pp. 256–293) + `37` cláusulas de oraciones paralelas (pp. 201–210).
- **Listas de Eten Villarreal (1921):** `75` entradas diplomáticas manuscritas de BNP MS `2000027113.pdf` (pp. 115–128), con `48` pares cognados explícitos `1644 → 1921`.
- **CLDF + SQLite (`pycldf.Dataset.validate() == True`):** `590` atestaciones → `521` lexemas canónicos (`OMC-LEX-XXXX`), `463` parámetros y `576` entradas de corpus (`210` Leipzig IGT, `158` alineadas 1:1).
- **Benchmark morfológico (`PRPE-Mochica` vs. `Morfessor 2.0`):** `61.77%` vs. `48.75%` `MorphAcc` (`0.5146` vs. `0.3792` boundary F1) sobre `361` palabras gold IGT.
- **Análisis fonológico diacrónico (`LingPy`, `1607 → 1644 → 1892 → 1921`):** descubre automáticamente `e→æ` (8×) y `u→æ` (8×) en `1607→1644`, y cuantifica en `1644→1921` la pérdida de `<ng>` final (`10/10`), el colapso de `<æ>` (`10/10`), `l→j` inicial (`4/4`), `<xll>→<sh>` (`2/2`) y epéntesis final `∅→e` (`11×`).

---

## Arquitectura del repositorio

```text
mochica-nlp-legacy/
├── config/
│   ├── sources_catalog.json          # Catálogo verificado (Oré 1607, Carrera 1644, Altieri 1939, Middendorf 1892, Brüning)
│   └── orthography_rules.json        # Mapeo fonológico histórico -> IPA (conservando raw_form)
├── data/
│   ├── raw/
│   │   ├── README.md                 # Guía de descarga de PDFs primarios
│   │   ├── pdfs/                     # PDFs originales (ignorados por git)
│   │   └── sample_mochica_seed.json  # Semilla léxica y paralela (Carrera 1644 / Middendorf 1892 / Oré 1607)
│   ├── interim/                      # Índices de páginas y bloques diplomáticos OCR
│   ├── processed/                    # Splits sin fuga, alineación Puquina-Mochica y Parquet/JSONL HF
│   └── cldf/                         # Paquete CLDF (cldf-metadata.json, languages.csv, forms.csv, attestations.csv, corpus.csv)
├── src/
│   ├── extract/
│   │   └── ingest_raw.py             # Escáner VLM 2 fases (120 -> 300 DPI) reutilizando PDFs locales de Oré 1607
│   ├── normalize/
│   │   └── orthography.py            # Normalizador multi-fuente (carrera_1644, middendorf_1892, bruning_20c, ore_1607)
│   ├── morphology/
│   │   └── igt_schema.py             # Esquema Pydantic v2 Leipzig IGT (omc/puq/es/qu/ay) sin fuga por textual_unit_id
│   ├── lexicon/
│   │   └── entity_resolution.py      # Resolución léxica (Levenshtein fonético IPA + similitud de glosa -> lexeme_id)
│   ├── dataset/
│   │   ├── align_puquina_parallel.py # Puente paralelo Mochica <-> puquina-nlp-legacy
│   │   └── export_cldf.py            # Exportador CLDF (forms.csv, attestations.csv, corpus.csv)
│   └── inference/
│       └── kv_grammar_engine.py      # Motor KV-Caching persistente para glosado few-shot en Mochica
└── tests/
    └── test_mochica_pipeline.py      # Suite de tests unitarios (pytest)
```

## Inicio rápido

```bash
# 1. Crear entorno virtual e instalar dependencias
make setup

# 2. Ejecutar tests unitarios
make test

# 3. Exportar paquete CLDF inicial y alinear con puquina-nlp-legacy
make export-cldf
make align-puquina

# 4. Escanear páginas en Mochica dentro de tus PDFs locales de Oré (1607)
#    (reutiliza automáticamente ../puquina-nlp-legacy/data/raw/pdfs/)
python -m src.extract.ingest_raw scan-ore --provider anthropic --mode index
python -m src.extract.ingest_raw scan-ore --provider anthropic --mode transcribe
```

## Hugging Face DOI

[10.57967/hf/12213](https://doi.org/10.57967/hf/12213) — dataset page: https://huggingface.co/datasets/makitty/mochica-nlp-legacy (permanent archive: [10.5281/zenodo.24770362](https://doi.org/10.5281/zenodo.24770362)).

## License

- **Code** (pipelines, normalizer, scripts, and KV-Caching grammar engine): [Apache License 2.0](LICENSE)
- **Data & Corpora** (CLDF, IGT, lexicons, and historical transcriptions): [CC BY-SA 4.0](LICENSE-DATA)
