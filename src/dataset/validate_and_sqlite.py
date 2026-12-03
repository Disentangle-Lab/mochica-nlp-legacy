"""CLDF validator & reproducible SQLite exporter for mochica-nlp-legacy (Fase 4).

1. Validates `data/cldf/cldf-metadata.json` and all CSV tables (`languages.csv`,
   `parameters.csv`, `forms.csv`, `attestations.csv`, `corpus.csv`) for:
   - Schema completeness, required columns, non-empty primary keys, and zero duplicates.
   - Referential integrity (`forms.Language_ID -> languages.ID`, `forms.Parameter_ID -> parameters.ID`).
   - Full `pycldf.Dataset.validate()` check whenever `pycldf` is installed.
2. Builds a self-contained, indexed SQLite database (`data/cldf/mochica_db.sqlite`)
   including the `puquina_mochica_parallel` table and a `v_lexeme_summary` SQL view.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLDF_DIR = REPO_ROOT / "data" / "cldf"
DEFAULT_PARALLEL = REPO_ROOT / "data" / "processed" / "puquina_mochica_parallel.jsonl"
DEFAULT_SQLITE = DEFAULT_CLDF_DIR / "mochica_db.sqlite"


def validate_cldf_package(cldf_dir: Path = DEFAULT_CLDF_DIR) -> dict[str, Any]:
    """Validate CLDF metadata, primary keys, foreign keys, and optionally `pycldf`."""
    meta_path = cldf_dir / "cldf-metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing CLDF metadata: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    table_counts: dict[str, int] = {}
    pk_sets: dict[str, set[str]] = {}

    for table_spec in meta.get("tables", []):
        url = table_spec["url"]
        csv_path = cldf_dir / url
        if not csv_path.exists():
            errors.append(f"Missing table file: {url}")
            continue

        schema = table_spec.get("tableSchema", {})
        expected_cols = [c["name"] for c in schema.get("columns", [])]
        required_cols = [c["name"] for c in schema.get("columns", []) if c.get("required")]
        pk_cols = schema.get("primaryKey", ["ID"])

        with csv_path.open("r", encoding="utf-8", newline="") as fin:
            reader = csv.DictReader(fin)
            if reader.fieldnames != expected_cols:
                errors.append(
                    f"{url}: column mismatch (got {reader.fieldnames}, expected {expected_cols})"
                )
                continue

            seen_pks: set[str] = set()
            row_count = 0
            for idx, row in enumerate(reader, start=2):
                row_count += 1
                for req in required_cols:
                    if not (row.get(req) or "").strip():
                        errors.append(f"{url}:{idx}: required column '{req}' is empty")
                pk = "|".join((row.get(c) or "").strip() for c in pk_cols)
                if pk in seen_pks:
                    errors.append(f"{url}:{idx}: duplicate primary key '{pk}'")
                seen_pks.add(pk)

            table_counts[url] = row_count
            pk_sets[url] = seen_pks

    # Foreign-key referential integrity checks
    if "forms.csv" in table_counts and "languages.csv" in pk_sets and "parameters.csv" in pk_sets:
        with (cldf_dir / "forms.csv").open("r", encoding="utf-8", newline="") as fin:
            for idx, row in enumerate(csv.DictReader(fin), start=2):
                if row["Language_ID"] not in pk_sets["languages.csv"]:
                    errors.append(f"forms.csv:{idx}: unknown Language_ID '{row['Language_ID']}'")
                if row["Parameter_ID"] not in pk_sets["parameters.csv"]:
                    errors.append(f"forms.csv:{idx}: unknown Parameter_ID '{row['Parameter_ID']}'")

    pycldf_validated = False
    try:
        import pycldf  # type: ignore[import-not-found]

        ds = pycldf.Dataset.from_metadata(meta_path)
        if not ds.validate():
            errors.append("pycldf.Dataset.validate() reported schema warnings/errors.")
        else:
            pycldf_validated = True
    except ImportError:
        pycldf_validated = False

    if errors:
        raise ValueError("CLDF validation failed:\n" + "\n".join(errors[:20]))

    return {
        "valid": True,
        "pycldf_validated": pycldf_validated,
        "table_counts": table_counts,
    }


def export_cldf_to_sqlite(
    cldf_dir: Path = DEFAULT_CLDF_DIR,
    parallel_path: Path = DEFAULT_PARALLEL,
    sqlite_path: Path = DEFAULT_SQLITE,
) -> dict[str, int]:
    """Export CLDF tables and Puquina-Mochica parallel bridge into an indexed SQLite DB."""
    if sqlite_path.exists():
        sqlite_path.unlink()

    conn = sqlite3.connect(sqlite_path)
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE languages (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            glottocode TEXT,
            iso639p3code TEXT,
            latitude REAL,
            longitude REAL
        );
        CREATE TABLE parameters (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL
        );
        CREATE TABLE forms (
            id TEXT PRIMARY KEY,
            lexeme_id TEXT NOT NULL,
            language_id TEXT NOT NULL REFERENCES languages(id),
            parameter_id TEXT NOT NULL REFERENCES parameters(id),
            raw_form TEXT NOT NULL,
            ipa_form TEXT,
            gloss_es TEXT NOT NULL,
            source_id TEXT NOT NULL,
            folio_page TEXT
        );
        CREATE TABLE attestations (
            attestation_id TEXT PRIMARY KEY,
            lexeme_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            orthography_system TEXT NOT NULL,
            raw_form TEXT NOT NULL,
            ipa_form TEXT,
            gloss_es TEXT NOT NULL,
            folio_page TEXT,
            phonetic_score REAL,
            gloss_score REAL
        );
        CREATE TABLE corpus (
            id TEXT PRIMARY KEY,
            prayer_section TEXT NOT NULL,
            language_id TEXT NOT NULL REFERENCES languages(id),
            primary_text TEXT NOT NULL,
            analyzed_word TEXT,
            gloss TEXT,
            translated_text_es TEXT,
            parallel_alignment_id TEXT,
            source_id TEXT,
            folio_page TEXT
        );
        CREATE TABLE puquina_mochica_parallel (
            alignment_id TEXT PRIMARY KEY,
            textual_unit_id TEXT NOT NULL,
            liturgical_section TEXT,
            mochica_source_id TEXT,
            mochica_diplomatic TEXT,
            mochica_ipa TEXT,
            spanish TEXT,
            english TEXT,
            puquina_source_id TEXT,
            puquina_diplomatic TEXT,
            puquina_normalized TEXT,
            quechua TEXT,
            aimara TEXT,
            alignment_score_es REAL
        );
        CREATE INDEX idx_forms_lexeme ON forms(lexeme_id);
        CREATE INDEX idx_forms_ipa ON forms(ipa_form);
        CREATE INDEX idx_attestations_source ON attestations(source_id);
        CREATE VIEW v_lexeme_summary AS
        SELECT
            lexeme_id,
            COUNT(*) AS attestation_count,
            GROUP_CONCAT(DISTINCT source_id) AS sources,
            GROUP_CONCAT(DISTINCT raw_form) AS raw_forms,
            MIN(ipa_form) AS canonical_ipa,
            MIN(gloss_es) AS primary_gloss
        FROM attestations
        GROUP BY lexeme_id;
        """
    )

    def _load_csv(filename: str, table: str, cols: list[str]) -> int:
        path = cldf_dir / filename
        if not path.exists():
            return 0
        placeholders = ",".join("?" for _ in cols)
        with path.open("r", encoding="utf-8", newline="") as fin:
            rows = [tuple(r[c] for c in cols) for r in csv.DictReader(fin)]
        cur.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)
        return len(rows)

    counts = {
        "languages": _load_csv(
            "languages.csv",
            "languages",
            ["ID", "Name", "Glottocode", "ISO639P3code", "Latitude", "Longitude"],
        ),
        "parameters": _load_csv("parameters.csv", "parameters", ["ID", "Name"]),
        "forms": _load_csv(
            "forms.csv",
            "forms",
            [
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
        ),
        "attestations": _load_csv(
            "attestations.csv",
            "attestations",
            [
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
        ),
        "corpus": _load_csv(
            "corpus.csv",
            "corpus",
            [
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
        ),
    }

    p_count = 0
    if parallel_path.exists():
        p_cols = [
            "alignment_id",
            "textual_unit_id",
            "liturgical_section",
            "mochica_source_id",
            "mochica_diplomatic",
            "mochica_ipa",
            "spanish",
            "english",
            "puquina_source_id",
            "puquina_diplomatic",
            "puquina_normalized",
            "quechua",
            "aimara",
            "alignment_score_es",
        ]
        rows = [
            tuple(json.loads(line).get(c) for c in p_cols)
            for line in parallel_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cur.executemany(
            f"INSERT INTO puquina_mochica_parallel VALUES ({','.join('?' for _ in p_cols)})",
            rows,
        )
        p_count = len(rows)
    counts["puquina_mochica_parallel"] = p_count

    conn.commit()
    conn.close()
    return counts


def main() -> None:
    report = validate_cldf_package()
    sqlite_counts = export_cldf_to_sqlite()
    print(f"CLDF validation PASSED (pycldf={report['pycldf_validated']}): {report['table_counts']}")
    print(f"SQLite release built -> {DEFAULT_SQLITE}: {sqlite_counts}")


if __name__ == "__main__":
    main()
