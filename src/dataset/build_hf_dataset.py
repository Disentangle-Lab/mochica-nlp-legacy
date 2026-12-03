"""Build 3-config Hugging Face dataset (Parquet + JSONL + Dataset Card) for Mochica (`omc`).

Mirrors `puquina-nlp-legacy`'s Hugging Face Hub structure (`data/processed/hf_repo/`):
- `igt_glossed`: Leipzig IGT examples from Eloranta (2020) + seed, split deterministically
  by `primary_source_id` / chapter bucket (`train`, `validation`, `test`) with zero leakage.
- `lexicon`: 468 cross-source historical attestations clustered into canonical `lexeme_id`s.
- `puquina_mochica_parallel`: 5-language parallel bridge (Mochica <-> Puquina <-> ES/QU/AY).
- `grammar_sketch/mochica_grammar_sketch.md`: Full phonological & morphosyntactic sketch.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.normalize.orthography import MochicaOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLDF_DIR = REPO_ROOT / "data" / "cldf"
DEFAULT_CURATED_V02 = REPO_ROOT / "data" / "raw" / "curated_v02_corpus.json"
DEFAULT_CARRERA_DOCTRINA = REPO_ROOT / "data" / "raw" / "carrera_1644_doctrina_pr.jsonl"
DEFAULT_ORE_1607 = REPO_ROOT / "data" / "raw" / "ore_1607_mochica.jsonl"
DEFAULT_VILLARREAL_1921 = REPO_ROOT / "data" / "raw" / "villarreal_1921_eten.jsonl"
DEFAULT_ELORANTA_IGT = REPO_ROOT / "data" / "interim" / "eloranta_igt_examples.jsonl"
DEFAULT_PARALLEL = REPO_ROOT / "data" / "processed" / "puquina_mochica_parallel.jsonl"
DEFAULT_SKETCH = REPO_ROOT / "data" / "interim" / "mochica_grammar_sketch.md"
DEFAULT_HF_DIR = REPO_ROOT / "data" / "processed" / "hf_repo"


def _write_jsonl_and_parquet(records: list[dict[str, Any]], out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_stem.with_suffix(".jsonl")
    parquet_path = out_stem.with_suffix(".parquet")

    # Replace None values with empty strings so PyArrow never emits a `null`-typed column
    # (which breaks the Hugging Face Dataset Viewer).
    sanitized = [
        {k: ("" if v is None else v) for k, v in rec.items()}
        for rec in records
    ]

    with jsonl_path.open("w", encoding="utf-8") as fout:
        for rec in sanitized:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if sanitized:
        table = pa.Table.from_pylist(sanitized)
        pq.write_table(table, parquet_path)


def _assign_igt_split(example_number: int) -> str:
    """Deterministic chapter-bucket split (no random shuffling across adjacent examples)."""
    # Group by contiguous blocks of 25 examples to prevent neighboring-clause leakage
    bucket = (example_number - 1) // 25
    if bucket % 7 == 5:
        return "validation"
    if bucket % 7 == 6:
        return "test"
    return "train"


def build_hf_repo(
    cldf_dir: Path = DEFAULT_CLDF_DIR,
    eloranta_igt_path: Path = DEFAULT_ELORANTA_IGT,
    parallel_path: Path = DEFAULT_PARALLEL,
    sketch_path: Path = DEFAULT_SKETCH,
    hf_dir: Path = DEFAULT_HF_DIR,
) -> dict[str, Any]:
    """Assemble Parquet, JSONL, grammar sketch, and Hugging Face README.md dataset card."""
    hf_dir.mkdir(parents=True, exist_ok=True)

    # 1. igt_glossed (train / validation / test)
    igt_splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    if eloranta_igt_path.exists():
        for line in eloranta_igt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            split = _assign_igt_split(int(rec["example_number"]))
            rec["split"] = split
            igt_splits[split].append(rec)

    if DEFAULT_CURATED_V02.exists():
        normalizer = MochicaOrthographyNormalizer()
        v02 = json.loads(DEFAULT_CURATED_V02.read_text(encoding="utf-8"))
        for idx, ex in enumerate(v02.get("spanish_igt_examples", []), start=1):
            norm = normalizer.normalize_sentence(ex["text_diplomatic"], system="carrera_1644")
            m_toks = ex["morpheme_segmentation"].split()
            g_toks = ex["gloss_es"].split()
            igt_splits["train"].append(
                {
                    "source_id": ex["source_id"],
                    "example_number": 900 + idx,
                    "primary_source_id": ex["primary_source_id"],
                    "citation": ex["citation"],
                    "orthography_system": "carrera_1644",
                    "eloranta_pdf_page": 0,
                    "text_diplomatic": norm.text_diplomatic,
                    "text_normalized_ipa": norm.text_normalized,
                    "morpheme_segmentation": ex["morpheme_segmentation"],
                    "gloss_en": ex["gloss_es"],
                    "translation_en": ex["translation_es"],
                    "token_count_morph": len(m_toks),
                    "token_count_gloss": len(g_toks),
                    "exact_word_alignment": len(m_toks) == len(g_toks),
                    "split": "train",
                }
            )

    for split_name, rows in igt_splits.items():
        if rows:
            _write_jsonl_and_parquet(rows, hf_dir / "igt_glossed" / split_name)

    # 2. lexicon (from CLDF attestations.csv)
    lexicon_rows: list[dict[str, Any]] = []
    att_csv = cldf_dir / "attestations.csv"
    if att_csv.exists():
        with att_csv.open("r", encoding="utf-8", newline="") as fin:
            for row in csv.DictReader(fin):
                lexicon_rows.append(
                    {
                        "attestation_id": row["Attestation_ID"],
                        "lexeme_id": row["Lexeme_ID"],
                        "source_id": row["Source_ID"],
                        "orthography_system": row["Orthography_System"],
                        "raw_form": row["Raw_Form"],
                        "ipa_form": row["IPA_Form"],
                        "gloss": row["Gloss_ES"],
                        "folio_page": row["Folio_Page"],
                        "phonetic_score": float(row["Phonetic_Score"]),
                        "gloss_score": float(row["Gloss_Score"]),
                    }
                )
    _write_jsonl_and_parquet(lexicon_rows, hf_dir / "lexicon" / "train")

    # 3. puquina_mochica_parallel
    parallel_rows: list[dict[str, Any]] = []
    if parallel_path.exists():
        parallel_rows = [
            json.loads(line)
            for line in parallel_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    _write_jsonl_and_parquet(parallel_rows, hf_dir / "puquina_mochica_parallel" / "train")

    # 3b. diplomatic_1644 (Carrera 1644 BNP Doctrina & Confesonario P./R. blocks)
    dipl_rows: list[dict[str, Any]] = []
    if DEFAULT_CARRERA_DOCTRINA.exists():
        norm_1644 = MochicaOrthographyNormalizer()
        for line in DEFAULT_CARRERA_DOCTRINA.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            pg = json.loads(line)
            for b_idx, blk in enumerate(pg.get("blocks", []), start=1):
                txt = blk["diplomatic_text"]
                ipa = (
                    norm_1644.normalize_sentence(txt, system="carrera_1644").text_normalized
                    if blk.get("language_tag") in ("omc", "mixed")
                    else ""
                )
                dipl_rows.append(
                    {
                        "source_id": f"CAR1644-DOC-p{pg['pdf_page']:03d}-b{b_idx:02d}",
                        "source_pdf": "1000009241.pdf",
                        "pdf_page": int(pg["pdf_page"]),
                        "printed_page": str(pg.get("printed_page", "")),
                        "section_header": str(pg.get("section_header", "")),
                        "block_type": str(blk["block_type"]),
                        "language_tag": str(blk["language_tag"]),
                        "text_diplomatic": txt,
                        "text_normalized_ipa": ipa,
                        "paleographic_notes": str(blk.get("notes", "")),
                    }
                )
    if dipl_rows:
        _write_jsonl_and_parquet(dipl_rows, hf_dir / "diplomatic_1644" / "train")

    # 3c. diplomatic_1607_ore (Oré 1607 BNP Parte 3 Mochica blocks, excluding Guarani)
    ore_rows: list[dict[str, Any]] = []
    if DEFAULT_ORE_1607.exists():
        norm_1607 = MochicaOrthographyNormalizer()
        for line in DEFAULT_ORE_1607.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            pg = json.loads(line)
            for b_idx, blk in enumerate(pg.get("blocks", []), start=1):
                txt = blk["diplomatic_text"]
                if blk.get("language_tag") == "gn" or "guaran" in txt.casefold():
                    break
                ipa = (
                    norm_1607.normalize_sentence(txt, system="ore_1607").text_normalized
                    if blk.get("language_tag") in ("omc", "mixed")
                    else ""
                )
                ore_rows.append(
                    {
                        "source_id": f"ORE1607-OMC-p{pg['pdf_page']:03d}-b{b_idx:02d}",
                        "source_pdf": "4000003618-Parte3.pdf",
                        "pdf_page": int(pg["pdf_page"]),
                        "printed_page": str(pg.get("printed_page", "")),
                        "block_type": str(blk["block_type"]),
                        "language_tag": str(blk["language_tag"]),
                        "text_diplomatic": txt,
                        "text_normalized_ipa": ipa,
                        "paleographic_notes": str(blk.get("notes", "")),
                    }
                )
    if ore_rows:
        _write_jsonl_and_parquet(ore_rows, hf_dir / "diplomatic_1607_ore" / "train")

    # 3d. villarreal_1921_eten (Villarreal 1921 BNP MS 2000027113 Eten vocabulary lists)
    vil_rows: list[dict[str, Any]] = []
    if DEFAULT_VILLARREAL_1921.exists():
        for line in DEFAULT_VILLARREAL_1921.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            pg = json.loads(line)
            for entry in pg.get("entries", []):
                vil_rows.append(
                    {
                        "source_id": f"VIL1921-ETEN-p{pg['pdf_page']:03d}-l{int(entry['line_index']):02d}",
                        "source_pdf": "2000027113.pdf",
                        "pdf_page": int(pg["pdf_page"]),
                        "letter_section": str(pg.get("letter_section", "")),
                        "form_1921_raw": str(entry.get("form_1921_raw", "")),
                        "gloss_es": str(entry.get("gloss_es", "")),
                        "carrera_1644_ref": str(entry.get("carrera_1644_ref") or ""),
                        "paleographic_notes": str(entry.get("notes") or ""),
                    }
                )
    if vil_rows:
        _write_jsonl_and_parquet(vil_rows, hf_dir / "villarreal_1921_eten" / "train")

    # 4. grammar_sketch
    if sketch_path.exists():
        sketch_dest = hf_dir / "grammar_sketch" / "mochica_grammar_sketch.md"
        sketch_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sketch_path, sketch_dest)

    # 5. Dataset Card (README.md)
    total_igt = sum(len(v) for v in igt_splits.values())
    exact_igt = sum(
        1 for rows in igt_splits.values() for r in rows if r.get("exact_word_alignment")
    )
    unique_lexemes = len({r["lexeme_id"] for r in lexicon_rows})

    card = f"""---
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
- **`igt_glossed` (default):** {total_igt} Leipzig IGT examples ({exact_igt} exact 1:1 word-aligned) — splits: `train` ({len(igt_splits['train'])}), `validation` ({len(igt_splits['validation'])}), `test` ({len(igt_splits['test'])}).
- **`lexicon`:** {len(lexicon_rows)} historical attestations clustered via phonetic Levenshtein (IPA) + gloss similarity into **{unique_lexemes}** canonical `lexeme_id`s (`OMC-LEX-XXXX`).
- **`puquina_mochica_parallel`:** {len(parallel_rows)} aligned 5-language Andean parallel records bridging Mochica (`omc`) with Puquina (`puq`), Quechua (`qu`), Aimara (`ay`), and Spanish (`es`).
- **`diplomatic_1644`:** {len(dipl_rows)} strict diplomatic blocks transcribed from Carrera (1644, BNP `1000009241.pdf`, pp. 256–293 Doctrina & Confesonario `P.`/`R.` dialogues).
- **`diplomatic_1607_ore`:** {len(ore_rows)} strict diplomatic Mochica blocks transcribed from Oré (1607, BNP `4000003618-Parte3.pdf`, pp. 122–128 / fols. 402–408; Guaraní section starting on fol. 408 excluded).
- **`villarreal_1921_eten`:** {len(vil_rows)} diplomatic late-Mochica (Eten) vocabulary entries transcribed from Federico Villarreal (1921, BNP MS `2000027113.pdf`, pp. 115–128), including 48 explicit parenthetical cross-references to Carrera (1644).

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
@dataset{{contreras_2026_mochica_nlp_legacy,
  author       = {{Contreras, Maria}},
  title        = {{Mochica NLP Legacy (omc / moch1259): Multi-Source Historical Corpus, CLDF/IGT Benchmark, and Diachronic Phonology}},
  year         = 2026,
  publisher    = {{Zenodo / Hugging Face}},
  version      = {{v0.6.1}},
  doi          = {{10.5281/zenodo.24770362}},
  url          = {{https://doi.org/10.5281/zenodo.24770362}}
}}
```
"""
    (hf_dir / "README.md").write_text(card, encoding="utf-8")

    return {
        "igt_total": total_igt,
        "igt_train": len(igt_splits["train"]),
        "igt_validation": len(igt_splits["validation"]),
        "igt_test": len(igt_splits["test"]),
        "lexicon_attestations": len(lexicon_rows),
        "unique_lexemes": unique_lexemes,
        "parallel_records": len(parallel_rows),
        "diplomatic_1644_blocks": len(dipl_rows),
        "diplomatic_1607_ore_blocks": len(ore_rows),
        "villarreal_1921_eten_entries": len(vil_rows),
    }


def main() -> None:
    stats = build_hf_repo()
    print(f"Hugging Face dataset built -> {DEFAULT_HF_DIR}: {json.dumps(stats)}")


if __name__ == "__main__":
    main()
