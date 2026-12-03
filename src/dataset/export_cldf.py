"""Export normalized Mochica lexicon & parallel corpus to CLDF (Fase 3 -> Fase 4).

Reads `data/raw/sample_mochica_seed.json` (or any unified interim JSON), normalizes
every historical form to IPA, runs cross-source entity resolution to assign
`Lexeme_ID`, and writes:
- `data/cldf/forms.csv`
- `data/cldf/attestations.csv`
- `data/cldf/corpus.csv`
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from pathlib import Path

from src.lexicon.entity_resolution import LexicalAttestation, resolve_lexemes
from src.normalize.orthography import MochicaOrthographyNormalizer


def _slugify_param(gloss: str) -> str:
    decomposed = unicodedata.normalize("NFKD", gloss.strip().casefold())
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_only).strip("_")
    return slug or "unknown"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEED = REPO_ROOT / "data" / "raw" / "sample_mochica_seed.json"
DEFAULT_CURATED_V02 = REPO_ROOT / "data" / "raw" / "curated_v02_corpus.json"
DEFAULT_CARRERA_ORACIONES = REPO_ROOT / "data" / "raw" / "carrera_1644_oraciones.json"
DEFAULT_CARRERA_DOCTRINA = REPO_ROOT / "data" / "raw" / "carrera_1644_doctrina_pr.jsonl"
DEFAULT_ELORANTA_LEX = REPO_ROOT / "data" / "interim" / "eloranta_lexicon.jsonl"
DEFAULT_ELORANTA_IGT = REPO_ROOT / "data" / "interim" / "eloranta_igt_examples.jsonl"
DEFAULT_CLDF_DIR = REPO_ROOT / "data" / "cldf"


def export_seed_to_cldf(
    seed_path: Path = DEFAULT_SEED,
    cldf_dir: Path = DEFAULT_CLDF_DIR,
    include_eloranta: bool = True,
) -> dict[str, int]:
    """Run normalization + entity resolution and write CLDF CSV tables."""
    payload = json.loads(seed_path.read_text(encoding="utf-8"))
    normalizer = MochicaOrthographyNormalizer()

    attestations: list[LexicalAttestation] = []
    for item in payload.get("lexicon_attestations", []):
        norm = normalizer.normalize_word(
            item["raw_form"],
            system=item.get("orthography_system", "carrera_1644"),
        )
        attestations.append(
            LexicalAttestation(
                attestation_id=item["id"],
                source_id=item["source_id"],
                orthography_system=norm.system,
                raw_form=norm.text_diplomatic,
                ipa_form=norm.text_normalized,
                gloss_es=item["gloss_es"],
                folio_page=item.get("folio_page", ""),
            )
        )

    if include_eloranta and DEFAULT_CURATED_V02.exists():
        v02 = json.loads(DEFAULT_CURATED_V02.read_text(encoding="utf-8"))
        for item in v02.get("lexicon_attestations", []):
            norm = normalizer.normalize_sentence(
                item["raw_form"],
                system=item.get("orthography_system", "carrera_1644"),
            )
            attestations.append(
                LexicalAttestation(
                    attestation_id=item["id"],
                    source_id=item["source_id"],
                    orthography_system=norm.system,
                    raw_form=norm.text_diplomatic,
                    ipa_form=norm.text_normalized,
                    gloss_es=item["gloss_es"],
                    folio_page=item.get("folio_page", ""),
                )
            )

    if include_eloranta and DEFAULT_ELORANTA_LEX.exists():
        for line in DEFAULT_ELORANTA_LEX.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            attestations.append(
                LexicalAttestation(
                    attestation_id=item["id"],
                    source_id=item["source_id"],
                    orthography_system=item["orthography_system"],
                    raw_form=item["raw_form"],
                    ipa_form=item["ipa_form"],
                    gloss_es=item["gloss_en"],
                    folio_page=item.get("citation", ""),
                )
            )

    resolved = resolve_lexemes(attestations)
    cldf_dir.mkdir(parents=True, exist_ok=True)

    # 0. parameters.csv (CLDF ParameterTable)
    param_map: dict[str, str] = {}
    for row in resolved:
        gloss = row.attestation.gloss_es.strip()
        pid = _slugify_param(gloss)
        param_map.setdefault(pid, gloss)

    params_path = cldf_dir / "parameters.csv"
    with params_path.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=["ID", "Name"])
        writer.writeheader()
        for pid, name in sorted(param_map.items()):
            writer.writerow({"ID": pid, "Name": name})

    # 1. forms.csv (CLDF FormTable)
    forms_path = cldf_dir / "forms.csv"
    with forms_path.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=[
                "ID",
                "Lexeme_ID",
                "Language_ID",
                "Parameter_ID",
                "Raw_Form",
                "IPA_Form",
                "Gloss_ES",
                "Source_ID",
                "Folio_Page",
            ],
        )
        writer.writeheader()
        for row in resolved:
            att = row.attestation
            writer.writerow(
                {
                    "ID": att.attestation_id,
                    "Lexeme_ID": row.lexeme_id,
                    "Language_ID": "mochica",
                    "Parameter_ID": _slugify_param(att.gloss_es),
                    "Raw_Form": att.raw_form,
                    "IPA_Form": att.ipa_form,
                    "Gloss_ES": att.gloss_es,
                    "Source_ID": att.source_id,
                    "Folio_Page": att.folio_page,
                }
            )

    # 2. attestations.csv (explicit cross-source provenance & resolution scores)
    att_path = cldf_dir / "attestations.csv"
    with att_path.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=[
                "Attestation_ID",
                "Lexeme_ID",
                "Source_ID",
                "Orthography_System",
                "Raw_Form",
                "IPA_Form",
                "Gloss_ES",
                "Folio_Page",
                "Phonetic_Score",
                "Gloss_Score",
            ],
        )
        writer.writeheader()
        for row in resolved:
            att = row.attestation
            writer.writerow(
                {
                    "Attestation_ID": att.attestation_id,
                    "Lexeme_ID": row.lexeme_id,
                    "Source_ID": att.source_id,
                    "Orthography_System": att.orthography_system,
                    "Raw_Form": att.raw_form,
                    "IPA_Form": att.ipa_form,
                    "Gloss_ES": att.gloss_es,
                    "Folio_Page": att.folio_page,
                    "Phonetic_Score": row.phonetic_score,
                    "Gloss_Score": row.gloss_score,
                }
            )

    # 3. corpus.csv (CLDF ExampleTable)
    corpus_path = cldf_dir / "corpus.csv"
    verses = list(payload.get("parallel_verses", []))
    curated_igts: list[dict[str, object]] = []
    if include_eloranta and DEFAULT_CURATED_V02.exists():
        curated_igts = list(
            json.loads(DEFAULT_CURATED_V02.read_text(encoding="utf-8")).get(
                "spanish_igt_examples", []
            )
        )
    carrera_clauses: list[dict[str, object]] = []
    if include_eloranta and DEFAULT_CARRERA_ORACIONES.exists():
        carrera_clauses = list(
            json.loads(DEFAULT_CARRERA_ORACIONES.read_text(encoding="utf-8")).get("clauses", [])
        )
    carrera_doctrina_blocks: list[dict[str, object]] = []
    if include_eloranta and DEFAULT_CARRERA_DOCTRINA.exists():
        for line in DEFAULT_CARRERA_DOCTRINA.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            pg = json.loads(line)
            for b_idx, blk in enumerate(pg.get("blocks", []), start=1):
                if blk.get("language_tag") in ("omc", "mixed") and blk.get("block_type") != "header":
                    carrera_doctrina_blocks.append(
                        {
                            "id": f"CAR1644-DOC-p{pg['pdf_page']:03d}-b{b_idx:02d}",
                            "section": pg.get("section_header") or "Doctrina_Confesonario_1644",
                            "text": blk["diplomatic_text"],
                            "folio": f"p. {pg.get('printed_page', '?')} (BNP PDF p.{pg['pdf_page']})",
                        }
                    )
    eloranta_igts: list[dict[str, object]] = []
    if include_eloranta and DEFAULT_ELORANTA_IGT.exists():
        eloranta_igts = [
            json.loads(line)
            for line in DEFAULT_ELORANTA_IGT.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    with corpus_path.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=[
                "ID",
                "Prayer_Section",
                "Language_ID",
                "Primary_Text",
                "Analyzed_Word",
                "Gloss",
                "Translated_Text_ES",
                "Parallel_Alignment_ID",
                "Source_ID",
                "Folio_Page",
            ],
        )
        writer.writeheader()
        for v in verses:
            analyzed = "\t".join("-".join(t["morphemes"]) for t in v.get("tokens", []))
            gloss = "\t".join("-".join(t["gloss_es"]) for t in v.get("tokens", []))
            writer.writerow(
                {
                    "ID": v["source_id"],
                    "Prayer_Section": v["liturgical_section"],
                    "Language_ID": "mochica",
                    "Primary_Text": v["text_diplomatic"],
                    "Analyzed_Word": analyzed,
                    "Gloss": gloss,
                    "Translated_Text_ES": v["translation_es"],
                    "Parallel_Alignment_ID": f"{v['textual_unit_id']}_{v['line_number']:03d}",
                    "Source_ID": v["source_id"],
                    "Folio_Page": v["page"],
                }
            )
        for ex in curated_igts:
            writer.writerow(
                {
                    "ID": ex["source_id"],
                    "Prayer_Section": "Curated_Spanish_IGT_v02",
                    "Language_ID": "mochica",
                    "Primary_Text": ex["text_diplomatic"],
                    "Analyzed_Word": "\t".join(str(ex["morpheme_segmentation"]).split()),
                    "Gloss": "\t".join(str(ex["gloss_es"]).split()),
                    "Translated_Text_ES": ex["translation_es"],
                    "Parallel_Alignment_ID": "",
                    "Source_ID": ex["primary_source_id"],
                    "Folio_Page": ex["citation"],
                }
            )
        for cl in carrera_clauses:
            writer.writerow(
                {
                    "ID": cl["source_id"],
                    "Prayer_Section": cl["liturgical_section"],
                    "Language_ID": "mochica",
                    "Primary_Text": cl["text_diplomatic"],
                    "Analyzed_Word": "",
                    "Gloss": "",
                    "Translated_Text_ES": cl["translation_es"],
                    "Parallel_Alignment_ID": f"{cl['textual_unit_id']}_{int(cl['line_number']):03d}",
                    "Source_ID": "carrera1644",
                    "Folio_Page": f"{cl['printed_page']} (BNP PDF p.{cl['pdf_page']})",
                }
            )
        for doc_blk in carrera_doctrina_blocks:
            writer.writerow(
                {
                    "ID": doc_blk["id"],
                    "Prayer_Section": doc_blk["section"],
                    "Language_ID": "mochica",
                    "Primary_Text": doc_blk["text"],
                    "Analyzed_Word": "",
                    "Gloss": "",
                    "Translated_Text_ES": "",
                    "Parallel_Alignment_ID": "",
                    "Source_ID": "carrera1644",
                    "Folio_Page": doc_blk["folio"],
                }
            )
        for ex in eloranta_igts:
            is_aligned = bool(ex.get("exact_word_alignment", False))
            writer.writerow(
                {
                    "ID": ex["source_id"],
                    "Prayer_Section": "Eloranta_2020_Grammar",
                    "Language_ID": "mochica",
                    "Primary_Text": ex["text_diplomatic"],
                    "Analyzed_Word": (
                        "\t".join(str(ex["morpheme_segmentation"]).split())
                        if is_aligned
                        else ""
                    ),
                    "Gloss": (
                        "\t".join(str(ex["gloss_en"]).split())
                        if is_aligned
                        else ""
                    ),
                    "Translated_Text_ES": ex["translation_en"],
                    "Parallel_Alignment_ID": "",
                    "Source_ID": ex["primary_source_id"],
                    "Folio_Page": ex["citation"],
                }
            )

    unique_lexemes = len({r.lexeme_id for r in resolved})
    return {
        "attestations": len(resolved),
        "unique_lexemes": unique_lexemes,
        "corpus_verses": (
            len(verses)
            + len(curated_igts)
            + len(carrera_clauses)
            + len(carrera_doctrina_blocks)
            + len(eloranta_igts)
        ),
    }


def main() -> None:
    stats = export_seed_to_cldf()
    print(
        f"CLDF export complete -> {DEFAULT_CLDF_DIR}: "
        f"{stats['attestations']} attestations clustered into {stats['unique_lexemes']} lexemes, "
        f"{stats['corpus_verses']} corpus verses."
    )


if __name__ == "__main__":
    main()
