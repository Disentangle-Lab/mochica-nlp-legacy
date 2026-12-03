"""Unit and integration tests for mochica-nlp-legacy."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.dataset.align_puquina_parallel import align_mochica_with_puquina, resolve_puquina_igt_path
from src.dataset.export_cldf import export_seed_to_cldf
from src.extract.ingest_raw import discover_ore_pdfs
from src.inference.kv_grammar_engine import MochicaKVGrammarEngine
from src.lexicon.entity_resolution import LexicalAttestation, resolve_lexemes
from src.morphology.igt_schema import (
    IGTCorpus,
    IGTRecord,
    MorphemeToken,
    ParallelTranslations,
    SourceProvenance,
)
from src.normalize.orthography import MochicaOrthographyNormalizer


def test_multi_source_orthography_normalization() -> None:
    norm = MochicaOrthographyNormalizer()

    # Sixth vowel: Carrera æ/œ <-> Middendorf ö/ü
    car_water = norm.normalize_word("læc", system="carrera_1644")
    mid_water = norm.normalize_word("lök", system="middendorf_1892")
    assert car_water.text_diplomatic == "læc"
    assert car_water.text_normalized == "lɨk"
    assert mid_water.text_normalized == "lɨk"

    # Nasal velar: Carrera eng <-> Middendorf eñg
    assert norm.normalize_word("eng", system="carrera_1644").text_normalized == "eŋ"
    assert norm.normalize_word("eñg", system="middendorf_1892").text_normalized == "eŋ"

    # Postalveolar fricative: Carrera x <-> Middendorf sch
    assert norm.normalize_word("xllang", system="carrera_1644").text_normalized.startswith("ʃ")
    assert norm.normalize_word("schlang", system="middendorf_1892").text_normalized.startswith("ʃ")

    # Middendorf impure diphthongs (<ů>, <ä>), Carrera bilabial fricative (<f> -> /ɸ/) & <cɥ>/<tzh>
    assert norm.normalize_word("äp", system="middendorf_1892").text_normalized == "ɨp"
    assert norm.normalize_word("ůp", system="middendorf_1892").text_normalized == "ɨp"
    assert norm.normalize_word("ef", system="carrera_1644").text_normalized == "eɸ"
    assert norm.normalize_word("Mæcɥa", system="carrera_1644").text_normalized == "mɨtʃa"
    assert norm.normalize_word("Tzhipa", system="carrera_1644").text_normalized == "tsipa"


def test_entity_resolution_clusters_cross_source_lexemes() -> None:
    norm = MochicaOrthographyNormalizer()
    raw_entries = [
        ("CAR-1", "carrera1644", "carrera_1644", "eng", "madre"),
        ("MID-1", "middendorf1892", "middendorf_1892", "eñg", "madre"),
        ("CAR-2", "carrera1644", "carrera_1644", "læc", "agua"),
        ("MID-2", "middendorf1892", "middendorf_1892", "lök", "agua"),
        ("CAR-3", "carrera1644", "carrera_1644", "xllang", "sol"),
        ("MID-3", "middendorf1892", "middendorf_1892", "schlang", "sol"),
        ("CAR-4", "carrera1644", "carrera_1644", "ef", "padre"),
        ("MID-4", "middendorf1892", "middendorf_1892", "ef", "padre"),
    ]
    atts = [
        LexicalAttestation(
            attestation_id=aid,
            source_id=src,
            orthography_system=sys,
            raw_form=form,
            ipa_form=norm.normalize_word(form, system=sys).text_normalized,
            gloss_es=gloss,
        )
        for aid, src, sys, form, gloss in raw_entries
    ]
    resolved = resolve_lexemes(atts)
    assert len(resolved) == 8
    unique_lexemes = {r.lexeme_id for r in resolved}
    assert len(unique_lexemes) == 4


def test_igt_schema_enforces_alignment_and_no_leakage() -> None:
    with pytest.raises(ValidationError):
        MorphemeToken(
            surface_diplomatic="acaz",
            surface_normalized="akas",
            morphemes=["a", "kas"],
            gloss_en=["REL"],  # mismatch!
            gloss_es=["REL", "2SG"],
        )

    tok = MorphemeToken(
        surface_diplomatic="ef",
        surface_normalized="ef",
        morphemes=["ef"],
        gloss_en=["father"],
        gloss_es=["padre"],
    )
    r1 = IGTRecord(
        provenance=SourceProvenance(
            source_id="OMC-001",
            work="Carrera 1644",
            edition_year=1644,
            page="p. 175",
            liturgical_section="Pater Noster",
            textual_unit_id="ore_1607_pater_noster",
            line_number=1,
        ),
        text_diplomatic="ef",
        text_normalized="ef",
        tokens=[tok],
        translations=ParallelTranslations(es="padre"),
        split="train",
    )
    r2 = r1.model_copy(
        update={
            "provenance": r1.provenance.model_copy(update={"source_id": "OMC-002"}),
            "split": "test",
        }
    )
    with pytest.raises(ValidationError, match="Data leakage"):
        IGTCorpus(records=[r1, r2])


def test_kv_grammar_engine_is_deterministic() -> None:
    tok = MorphemeToken(
        surface_diplomatic="Mœich",
        surface_normalized="mɨjtʃ",
        morphemes=["mɨjtʃ"],
        gloss_en=["1PL.POSS"],
        gloss_es=["1PL.POS"],
    )
    rec = IGTRecord(
        provenance=SourceProvenance(
            source_id="ORE1607-OMC-PN-001",
            work="Oré 1607",
            edition_year=1607,
            page="p. 406",
            liturgical_section="Pater Noster",
            textual_unit_id="ore_1607_pater_noster",
            line_number=1,
        ),
        text_diplomatic="Mœich",
        text_normalized="mɨjtʃ",
        tokens=[tok],
        translations=ParallelTranslations(es="Nuestro", en="Our"),
    )
    corpus = IGTCorpus(records=[rec])
    e1 = MochicaKVGrammarEngine(corpus)
    e2 = MochicaKVGrammarEngine(corpus)
    assert e1.build_prefix().prefix_sha256 == e2.build_prefix().prefix_sha256
    req = e1.build_anthropic_request("Mœich ef")
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_cldf_export_and_puquina_bridge(tmp_path: Path) -> None:
    stats = export_seed_to_cldf(cldf_dir=tmp_path, include_eloranta=False)
    assert stats["attestations"] == 8
    assert stats["unique_lexemes"] == 4
    assert (tmp_path / "forms.csv").exists()
    assert (tmp_path / "attestations.csv").exists()
    assert (tmp_path / "corpus.csv").exists()

    puq_igt = resolve_puquina_igt_path()
    if puq_igt.exists():
        aligned = align_mochica_with_puquina(
            output_path=tmp_path / "parallel.jsonl",
            include_carrera_oraciones=False,
        )
        assert len(aligned) == 1
        assert aligned[0]["puquina_source_id"] == "ORE1607-PN-001"
        assert aligned[0]["quechua"] is not None
        assert aligned[0]["aimara"] is not None

        full_aligned = align_mochica_with_puquina(output_path=tmp_path / "parallel_full.jsonl")
        assert len(full_aligned) == 37
        matched = [r for r in full_aligned if r["puquina_source_id"] is not None]
        assert len(matched) >= 3


def test_ore_1607_pdf_discovery() -> None:
    pdfs = discover_ore_pdfs()
    # When sibling puquina-nlp-legacy has the 3 BNP scans, all 3 are detected
    if pdfs:
        assert len(pdfs) == 3


def test_cldf_validation_sqlite_hf_and_full_kv_cache(tmp_path: Path) -> None:
    from src.dataset.build_hf_dataset import build_hf_repo
    from src.dataset.validate_and_sqlite import export_cldf_to_sqlite, validate_cldf_package
    from src.inference.kv_grammar_engine import build_full_corpus_engine

    # 1. Validate live CLDF package
    report = validate_cldf_package()
    assert report["valid"] is True
    assert report["table_counts"]["forms.csv"] >= 468
    assert report["table_counts"]["parameters.csv"] >= 300

    # 2. Export SQLite into tmp_path and verify counts
    sqlite_counts = export_cldf_to_sqlite(sqlite_path=tmp_path / "mochica_test.sqlite")
    assert sqlite_counts["forms"] >= 468
    assert sqlite_counts["corpus"] >= 188

    # 3. Build Hugging Face Parquet/JSONL into tmp_path
    hf_stats = build_hf_repo(hf_dir=tmp_path / "hf_repo")
    assert hf_stats["igt_total"] >= 187
    assert (tmp_path / "hf_repo" / "igt_glossed" / "train.parquet").exists()
    assert (tmp_path / "hf_repo" / "lexicon" / "train.parquet").exists()
    assert (tmp_path / "hf_repo" / "README.md").exists()

    # 4. Full-corpus KV-Cache determinism
    art1 = build_full_corpus_engine().build_prefix()
    art2 = build_full_corpus_engine().build_prefix()
    assert art1.prefix_sha256 == art2.prefix_sha256
    assert art1.lexicon_entries >= 400
    assert art1.record_count >= 130


def test_hf_dataset_hygiene_no_cyrillic_no_null_no_guarani() -> None:
    import unicodedata

    import pyarrow as pa
    import pyarrow.parquet as pq

    hf_dir = Path(__file__).resolve().parents[1] / "data" / "processed" / "hf_repo"
    norm = MochicaOrthographyNormalizer()

    # 1. Spanish loanword guard: fiesta must NOT become ɸiesta
    assert norm.normalize_word("fiesta", system="ore_1607").text_normalized == "fiesta"
    assert norm.normalize_word("fiestangnic", system="ore_1607").text_normalized == "fiestaŋnik"
    assert norm.normalize_word("çiofemux", system="ore_1607").text_normalized == "sioɸemuʃ"

    # 2. All Parquet files: zero null-typed columns & zero Cyrillic homoglyphs
    for pq_path in sorted(hf_dir.rglob("*.parquet")):
        tbl = pq.read_table(pq_path)
        for field in tbl.schema:
            assert not pa.types.is_null(field.type), f"Null column {field.name} in {pq_path.name}"
            if pa.types.is_string(field.type):
                for val in tbl[field.name].to_pylist():
                    if not val:
                        continue
                    bad = [c for c in val if "CYRILLIC" in unicodedata.name(c, "")]
                    assert not bad, f"Cyrillic {bad} in {pq_path.name}:{field.name}"

    # 3. Oré 1607 subset: zero Guaraní blocks and p.128 printed_page == "408"
    ore_tbl = pq.read_table(hf_dir / "diplomatic_1607_ore" / "train.parquet")
    for row in ore_tbl.to_pylist():
        assert row["language_tag"] != "gn"
        assert "guaran" not in row["text_diplomatic"].casefold()
        if row["pdf_page"] == 128:
            assert row["printed_page"] == "408"
