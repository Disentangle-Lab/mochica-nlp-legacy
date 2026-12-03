---
language:
  - omc
  - puq
  - es
  - qu
  - ay
  - en
multilinguality:
  - multilingual
  - parallel
size_categories:
  - n<1K
task_categories:
  - translation
  - token-classification
  - text-generation
tags:
  - mochica
  - muchik
  - yunga
  - puquina
  - andean-languages
  - extinct-language
  - low-resource
  - cldf
  - igt
  - interlinear-glossed-text
license: cc-by-sa-4.0
pretty_name: Mochica NLP Legacy — Multi-Source Lexicon, Leipzig IGT & Puquina Parallel Bridge
configs:
  - config_name: igt_glossed
    data_files:
      - split: train
        path: igt_glossed/train.parquet
      - split: validation
        path: igt_glossed/validation.parquet
      - split: test
        path: igt_glossed/test.parquet
  - config_name: lexicon
    data_files:
      - split: train
        path: lexicon/train.parquet
  - config_name: puquina_mochica_parallel
    data_files:
      - split: train
        path: puquina_mochica_parallel/train.parquet
  - config_name: diplomatic_1644
    data_files:
      - split: train
        path: diplomatic_1644/train.parquet
  - config_name: diplomatic_1607_ore
    data_files:
      - split: train
        path: diplomatic_1607_ore/train.parquet
  - config_name: villarreal_1921_eten
    data_files:
      - split: train
        path: villarreal_1921_eten/train.parquet
---

# Mochica NLP Legacy (`omc` / `moch1259`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24770362.svg)](https://doi.org/10.5281/zenodo.24770362)

Open, reproducible computational linguistics dataset for **Mochica / Muchik** (ISO 639-3: `omc`, Glottocode: `moch1259`), built in companion architecture with [`makitty/puquina-nlp-legacy`](https://huggingface.co/datasets/makitty/puquina-nlp-legacy).

## Corpus Statistics
- **`igt_glossed`:** 210 Leipzig IGT examples (158 exact 1:1 word-aligned) — splits: `train` (172), `validation` (20), `test` (18).
- **`lexicon`:** 590 historical attestations clustered via phonetic Levenshtein (IPA) + gloss similarity into **521** canonical `lexeme_id`s (`OMC-LEX-XXXX`).
- **`puquina_mochica_parallel`:** 37 aligned 5-language Andean parallel record(s) bridging Mochica (`omc`) with Puquina (`puq`), Quechua (`qu`), Aimara (`ay`), and Spanish (`es`).
- **`diplomatic_1644`:** 359 strict diplomatic blocks transcribed from Carrera (1644, BNP `1000009241.pdf`, pp. 256–293 Doctrina & Confesonario `P.`/`R.` dialogues).
- **`diplomatic_1607_ore`:** 90 strict diplomatic Mochica blocks transcribed from Oré (1607, BNP `4000003618-Parte3.pdf`, pp. 122–128 / fols. 402–408).
- **`villarreal_1921_eten`:** 75 diplomatic late-Mochica (Eten) vocabulary entries transcribed from Federico Villarreal (1921, BNP MS `2000027113.pdf`, pp. 115–128), including 48 explicit parenthetical cross-references to Carrera (1644).

## Primary & Secondary Sources
- Luis Jerónimo de Oré (1607), *Rituale seu Manuale Peruanum*.
- Fernando de la Carrera (1644) / Radamés A. Altieri (1939), *Arte de la lengua yunga*.
- Ernst W. Middendorf (1892), *Das Muchik oder die Chimu-Sprache*.
- Federico Villarreal (1921), *Vocabulario y Gramática de la Lengua Yunga ó Mochica* (BNP MS `2000027113`).
- Rita Silvia Eloranta-Barrera (2020), *Mochica: Grammatical topics and external relations* (LOT 563).
- Ofelia Huamanchumo de la Cuba (2024), *La lengua mochica, según la Gramática de E. W. Middendorf (1892)* (*Allpanchis* 94).
