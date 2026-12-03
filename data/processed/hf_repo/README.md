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
    default: true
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
[![GitHub](https://img.shields.io/badge/GitHub-Disentangle--Lab%2Fmochica--nlp--legacy-181717)](https://github.com/Disentangle-Lab/mochica-nlp-legacy)

Open, reproducible computational linguistics dataset for **Mochica / Muchik** (ISO 639-3: `omc`, Glottocode: `moch1259`), built in companion architecture with [`makitty/puquina-nlp-legacy`](https://huggingface.co/datasets/makitty/puquina-nlp-legacy) and validated with official `pycldf.Dataset.validate() == True`.

## Corpus Statistics (`v0.6.1`)
- **`igt_glossed` (default):** 210 Leipzig IGT examples (158 exact 1:1 word-aligned) — splits: `train` (172), `validation` (20), `test` (18).
- **`lexicon`:** 590 historical attestations clustered via phonetic Levenshtein (IPA) + gloss similarity into **521** canonical `lexeme_id`s (`OMC-LEX-XXXX`).
- **`puquina_mochica_parallel`:** 37 aligned 5-language Andean parallel records bridging Mochica (`omc`) with Puquina (`puq`), Quechua (`qu`), Aimara (`ay`), and Spanish (`es`).
- **`diplomatic_1644`:** 359 strict diplomatic blocks transcribed from Carrera (1644, BNP `1000009241.pdf`, pp. 256–293 Doctrina & Confesonario `P.`/`R.` dialogues).
- **`diplomatic_1607_ore`:** 83 strict diplomatic Mochica blocks transcribed from Oré (1607, BNP `4000003618-Parte3.pdf`, pp. 122–128 / fols. 402–408; Guaraní section starting on fol. 408 excluded).
- **`villarreal_1921_eten`:** 75 diplomatic late-Mochica (Eten) vocabulary entries transcribed from Federico Villarreal (1921, BNP MS `2000027113.pdf`, pp. 115–128), including 48 explicit parenthetical cross-references to Carrera (1644).

## Transcription & Review Methodology
- **Primary archival digitization:** High-resolution (240–300 DPI) page renders of Biblioteca Nacional del Perú (BNP) archival PDFs were transcribed via a two-phase Vision-Language Model pipeline (`claude-sonnet-4-6`, Phase 1 structural indexing → Phase 2 strict diplomatic JSON extraction).
- **Paleographic notes:** Values in the `paleographic_notes` column are **VLM-generated** observations of print wear, ink smears, ligatures, or handwriting ambiguities — not independent human paleographic editions.
- **Programmatic & manual QA (`v0.6.1`):** Automated regression audits enforce (1) zero Cyrillic/Greek homoglyphs across all text columns, (2) monotonic printed folio sequences (e.g., Oré fols. 402–408), (3) exclusion of non-Mochica sections (Guaraní on Oré fol. 408), (4) consistency passes resolving long-s (`ſ`) vs. `f` OCR confusions on high-frequency Mochica/loanword stems (`ef`, `ñof`, `çiofe`, `çiofemux`, `Dioſi`, `ynfiernongnic`), and (5) preservation of Spanish/Latin liturgical loanwords (`fiesta`, `confession`, `confirmacion`, `ynfierno`, etc.) from Mochica-specific `f → ɸ` normalization.

## Orthography Normalization Rules (`config/orthography_rules.json` v0.2.0)
Diplomatic spellings (`text_diplomatic` / `raw_form`) are always preserved verbatim. Normalized IPA representations (`text_normalized_ipa` / `ipa_form`) apply ordered deterministic rules per source orthography:

| System | Key Grapheme → IPA Mappings | Philological Basis |
|---|---|---|
| `carrera_1644` / `ore_1607` | `cɥ/cy → tʃ`, `tzh/tz/ts → ts`, `ch → tʃ`, `xll → ʎ`, `ll → ʎ`, `ñg/ng → ŋ`, `x → ʃ`, `ç/ss → s`, `f → ɸ`, `æ/œ → ɨ`, `qu/c(a,o,u) → k`, `v → u` | Carrera (1644), Salas (2002), Hovdhaugen (2004), Cerrón-Palomino (1995) |
| `middendorf_1892` | `tsch → tʃ`, `sch → ʃ`, `ñg/ng → ŋ`, `ů/û/ä/ö/ü → ɨ`, `w → β`, `j → h`, `z → ts` | Middendorf (1892), Huamanchumo (2024) |
| `bruning_20c` | `š → ʃ`, `č → tʃ`, `ŋ → ŋ`, `ä/ö/ü/ə → ɨ` | Brüning Eten manuscripts |
| *Loanword guard* | Exact Spanish/Latin doctrinal tokens (`fiesta`, `confession`, `dios`, `iesu`, `christo`, `padre`, etc.) skip Mochica `f → ɸ` | Prevents hybrid artifacts such as `ɸiesta` |

## Subset Schemas
- **`igt_glossed`:** `source_id`, `example_number`, `primary_source_id`, `citation`, `orthography_system`, `eloranta_pdf_page`, `text_diplomatic`, `text_normalized_ipa`, `morpheme_segmentation`, `gloss_en`, `translation_en`, `token_count_morph`, `token_count_gloss`, `exact_word_alignment`, `split`.
- **`lexicon`:** `attestation_id`, `lexeme_id`, `source_id`, `orthography_system`, `raw_form`, `ipa_form`, `gloss`, `folio_page`, `phonetic_score`, `gloss_score`.
- **`puquina_mochica_parallel`:** `alignment_id`, `textual_unit_id`, `liturgical_section`, `mochica_source_id`, `mochica_page`, `mochica_diplomatic`, `mochica_ipa`, `spanish`, `english`, `puquina_source_id`, `puquina_diplomatic`, `puquina_normalized`, `quechua`, `aimara`, `alignment_score_es`.
- **`diplomatic_1644`:** `source_id`, `source_pdf`, `pdf_page`, `printed_page`, `section_header`, `block_type`, `language_tag`, `text_diplomatic`, `text_normalized_ipa`, `paleographic_notes`.
- **`diplomatic_1607_ore`:** `source_id`, `source_pdf`, `pdf_page`, `printed_page`, `block_type`, `language_tag`, `text_diplomatic`, `text_normalized_ipa`, `paleographic_notes`.
- **`villarreal_1921_eten`:** `source_id`, `source_pdf`, `pdf_page`, `letter_section`, `form_1921_raw`, `gloss_es`, `carrera_1644_ref`, `paleographic_notes`.

## Limitations
- **VLM-assisted diplomatic texts:** Although audited for script homoglyphs, folio order, language boundaries, and frequent `ſ`/`f` confusions, full line-by-line human philological collation against the original 1607/1644 prints and 1921 manuscript is ongoing.
- **Mixed-language liturgical prose:** Colonial doctrinal texts contain frequent code-switching between Mochica, Spanish, and Latin; residual Spanish loans outside the explicit guard list may still undergo Mochica IPA rules.
- **Non-1:1 IGT examples:** `52` of `210` IGT entries (`exact_word_alignment == False`) come from multi-word or bracketed grammatical glosses in Eloranta (2020); in the CLDF `corpus.csv` export their `Analyzed_Word`/`Gloss` fields are left blank to preserve strict `pycldf` compliance.

## Primary & Secondary Sources
- Luis Jerónimo de Oré (1607), *Rituale seu Manuale Peruanum* (BNP `4000003618-Parte3.pdf`).
- Fernando de la Carrera (1644) / Radamés A. Altieri (1939), *Arte de la lengua yunga* (BNP `1000009241.pdf`).
- Ernst W. Middendorf (1892), *Das Muchik oder die Chimu-Sprache*.
- Federico Villarreal (1921), *Vocabulario y Gramática de la Lengua Yunga ó Mochica* (BNP MS `2000027113.pdf`).
- Rita Silvia Eloranta-Barrera (2020), *Mochica: Grammatical topics and external relations* (LOT 563).
- Ofelia Huamanchumo de la Cuba (2024), *La lengua mochica, según la Gramática de E. W. Middendorf (1892)* (*Allpanchis* 94).

## Citation (BibTeX)
```bibtex
@dataset{contreras_2026_mochica_nlp_legacy,
  author       = {Contreras, Maria},
  title        = {Mochica NLP Legacy (omc / moch1259): Multi-Source Historical Corpus, CLDF/IGT Benchmark, and Diachronic Phonology},
  year         = 2026,
  publisher    = {Zenodo / Hugging Face},
  version      = {v0.6.1},
  doi          = {10.5281/zenodo.24770362},
  url          = {https://doi.org/10.5281/zenodo.24770362}
}
```
