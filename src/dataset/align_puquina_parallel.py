"""Parallel Corpus Bridge: Mochica (omc) <-> Puquina (puq) <-> ES/QU/AY (Fase 3, Paso 4).

Connects Mochica liturgical verses (Oré 1607 / Carrera 1644) with the published
`puquina-nlp-legacy` IGT dataset (`data/processed/hf_repo/igt_glossed/train.jsonl`)
using `textual_unit_id` and Spanish translation similarity to produce an aligned
5-language Andean parallel corpus (`data/processed/puquina_mochica_parallel.jsonl`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.lexicon.entity_resolution import gloss_similarity
from src.normalize.orthography import MochicaOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOCHICA_SEED = REPO_ROOT / "data" / "raw" / "sample_mochica_seed.json"
DEFAULT_CARRERA_ORACIONES = REPO_ROOT / "data" / "raw" / "carrera_1644_oraciones.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "processed" / "puquina_mochica_parallel.jsonl"


def resolve_puquina_igt_path(puquina_repo: Path | None = None) -> Path:
    base = puquina_repo or Path(
        os.environ.get("PUQUINA_REPO_DIR", str(REPO_ROOT.parent / "puquina-nlp-legacy"))
    )
    if not base.is_absolute():
        base = (REPO_ROOT / base).resolve()
    return base / "data" / "processed" / "hf_repo" / "igt_glossed" / "train.jsonl"


def align_mochica_with_puquina(
    mochica_seed_path: Path = DEFAULT_MOCHICA_SEED,
    puquina_igt_path: Path | None = None,
    output_path: Path = DEFAULT_OUTPUT,
    min_spanish_similarity: float = 0.35,
    include_carrera_oraciones: bool = True,
) -> list[dict[str, Any]]:
    """Align Mochica liturgical clauses with Puquina 1607 IGT records by textual unit & Spanish gloss."""
    puq_path = puquina_igt_path or resolve_puquina_igt_path()
    if not puq_path.exists():
        raise FileNotFoundError(
            f"Puquina IGT dataset not found at {puq_path}. "
            "Set PUQUINA_REPO_DIR to your local puquina-nlp-legacy repository."
        )

    puq_records = [
        json.loads(line)
        for line in puq_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    normalizer = MochicaOrthographyNormalizer()

    verses: list[dict[str, Any]] = []
    if include_carrera_oraciones and DEFAULT_CARRERA_ORACIONES.exists():
        c_payload = json.loads(DEFAULT_CARRERA_ORACIONES.read_text(encoding="utf-8"))
        verses.extend(c_payload.get("clauses", []))
    else:
        mochica_payload = json.loads(mochica_seed_path.read_text(encoding="utf-8"))
        verses.extend(mochica_payload.get("parallel_verses", []))

    aligned: list[dict[str, Any]] = []
    for verse in verses:
        unit_id = verse["textual_unit_id"]
        es_text = verse["translation_es"]
        norm_omc = normalizer.normalize_sentence(
            verse["text_diplomatic"],
            system=verse.get("orthography_system", "carrera_1644"),
        )

        best_puq: dict[str, Any] | None = None
        best_score = -1.0
        for rec in puq_records:
            if rec.get("textual_unit_id") != unit_id:
                continue
            puq_es = rec.get("translation_es", "")
            score = gloss_similarity(es_text, puq_es)
            if score >= min_spanish_similarity and score > best_score:
                best_score = score
                best_puq = rec

        aligned.append(
            {
                "alignment_id": f"{unit_id}_{verse['line_number']:03d}",
                "textual_unit_id": unit_id,
                "liturgical_section": verse["liturgical_section"],
                "mochica_source_id": verse["source_id"],
                "mochica_page": verse.get("printed_page", verse.get("page", "")),
                "mochica_diplomatic": norm_omc.text_diplomatic,
                "mochica_ipa": norm_omc.text_normalized,
                "spanish": es_text,
                "english": verse.get("translation_en"),
                "puquina_source_id": best_puq.get("source_id") if best_puq else None,
                "puquina_diplomatic": best_puq.get("text_diplomatic") if best_puq else None,
                "puquina_normalized": best_puq.get("text_normalized") if best_puq else None,
                "quechua": best_puq.get("translation_qu") if best_puq else None,
                "aimara": best_puq.get("translation_ay") if best_puq else None,
                "alignment_score_es": round(best_score, 4) if best_puq else 0.0,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fout:
        for row in aligned:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    return aligned


def main() -> None:
    rows = align_mochica_with_puquina()
    matched = sum(1 for r in rows if r["puquina_source_id"] is not None)
    print(
        f"Aligned {len(rows)} Mochica verse(s) ({matched} matched with Puquina/Quechua/Aimara) "
        f"-> {DEFAULT_OUTPUT}"
    )


if __name__ == "__main__":
    main()
