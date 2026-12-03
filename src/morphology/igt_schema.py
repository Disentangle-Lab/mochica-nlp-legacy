"""Pydantic v2 data models for Mochica Interlinear Glossed Text (IGT) validation.

Migrated and extended from `puquina-nlp-legacy`: enforces philological provenance,
strict 1:1 morpheme-to-gloss correspondence (Leipzig Glossing Rules), 5-language
parallel alignment (omc/puq/es/qu/ay), and leakage-free textual-unit split integrity.
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class LanguageCode(StrEnum):
    """ISO 639-3 / ISO 639-1 codes for Andean colonial parallel corpora."""

    OMC = "omc"  # Mochica / Muchik (Glottocode: moch1259)
    PUQ = "puq"  # Puquina (Glottocode: puqu1242)
    ES = "es"    # Español
    QU = "qu"    # Quechua
    AY = "ay"    # Aimara
    LA = "la"    # Latín


SplitName = Literal["train", "validation", "test"]
CertaintyLevel = Literal["high", "medium", "low", "reconstructed"]


class SourceProvenance(BaseModel):
    """Philological provenance metadata ensuring exact traceability to primary sources."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source_id: str = Field(..., min_length=3, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    work: str = Field(..., min_length=3)
    edition_year: int = Field(..., ge=1500, le=2100)
    page: str = Field(..., min_length=1)
    liturgical_section: str = Field(..., min_length=1)
    textual_unit_id: str = Field(..., min_length=2, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    line_number: int = Field(..., ge=1)
    orthography_system: str = Field(default="carrera_1644")
    philological_notes: str | None = Field(default=None)
    editorial_certainty: CertaintyLevel = Field(default="high")


class MorphemeToken(BaseModel):
    """Word-level IGT token enforcing strict 1:1 morpheme-to-gloss alignment."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    surface_diplomatic: str = Field(..., min_length=1)
    surface_normalized: str = Field(..., min_length=1)
    morphemes: list[str] = Field(..., min_length=1)
    gloss_en: list[str] = Field(..., min_length=1)
    gloss_es: list[str] = Field(..., min_length=1)
    pos: str | None = Field(default=None)

    @field_validator("morphemes", "gloss_en", "gloss_es")
    @classmethod
    def _validate_non_empty(cls, items: list[str]) -> list[str]:
        cleaned = [item.strip() for item in items]
        if any(not item for item in cleaned):
            raise ValueError("Morphemes and gloss items must be non-empty strings.")
        return cleaned

    @model_validator(mode="after")
    def _validate_alignment(self) -> MorphemeToken:
        if not (len(self.morphemes) == len(self.gloss_en) == len(self.gloss_es)):
            raise ValueError(
                f"1:1 morpheme-to-gloss mismatch in '{self.surface_diplomatic}': "
                f"morphemes={len(self.morphemes)}, gloss_en={len(self.gloss_en)}, "
                f"gloss_es={len(self.gloss_es)}."
            )
        return self

    def format_morphemes(self) -> str:
        return "-".join(self.morphemes)

    def format_gloss(self, lang: Literal["en", "es"] = "es") -> str:
        return "-".join(self.gloss_es if lang == "es" else self.gloss_en)


class ParallelTranslations(BaseModel):
    """Parallel clause translations bridging Mochica with Puquina, Spanish, Quechua, and Aimara."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    es: str = Field(..., min_length=1)
    en: str | None = Field(default=None)
    puq: str | None = Field(default=None)
    qu: str | None = Field(default=None)
    ay: str | None = Field(default=None)


class IGTRecord(BaseModel):
    """Complete Mochica IGT record combining diplomatic text, IPA normalization, and glossing."""

    model_config = ConfigDict(extra="forbid")

    provenance: SourceProvenance
    text_diplomatic: str = Field(..., min_length=1)
    text_normalized: str = Field(..., min_length=1)
    tokens: list[MorphemeToken] = Field(..., min_length=1)
    translations: ParallelTranslations
    split: SplitName = Field(default="train")

    def to_leipzig_block(self, lang: Literal["en", "es"] = "es") -> str:
        """Render a canonical 4-line Leipzig IGT block."""
        seg = " ".join(tok.format_morphemes() for tok in self.tokens)
        gl = " ".join(tok.format_gloss(lang) for tok in self.tokens)
        trans = self.translations.es if lang == "es" else (self.translations.en or self.translations.es)
        return (
            f"[{self.provenance.source_id} | {self.provenance.page}]\n"
            f"DIPL: {self.text_diplomatic}\n"
            f"NORM: {self.text_normalized}\n"
            f"MORF: {seg}\n"
            f"GLOS: {gl}\n"
            f"TRNS: '{trans}'"
        )


class IGTCorpus(BaseModel):
    """Validated collection of Mochica IGT records with zero-leakage textual-unit split check."""

    model_config = ConfigDict(extra="forbid")

    records: list[IGTRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_no_unit_leakage(self) -> IGTCorpus:
        seen_ids: set[str] = set()
        unit_splits: dict[str, SplitName] = {}
        for rec in self.records:
            sid = rec.provenance.source_id
            if sid in seen_ids:
                raise ValueError(f"Duplicate source_id detected: '{sid}'.")
            seen_ids.add(sid)

            uid = rec.provenance.textual_unit_id
            prev_split = unit_splits.get(uid)
            if prev_split is not None and prev_split != rec.split:
                raise ValueError(
                    f"Data leakage detected: textual_unit_id '{uid}' appears in both "
                    f"'{prev_split}' and '{rec.split}'."
                )
            unit_splits[uid] = rec.split
        return self

    def save_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fout:
            for rec in self.records:
                fout.write(rec.model_dump_json() + "\n")

    @classmethod
    def load_jsonl(cls, path: Path) -> IGTCorpus:
        records = [
            IGTRecord.model_validate(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(records=records)

    def summary(self) -> dict[str, Any]:
        return {
            "total_records": len(self.records),
            "total_tokens": sum(len(r.tokens) for r in self.records),
            "total_morphemes": sum(len(t.morphemes) for r in self.records for t in r.tokens),
            "textual_units": sorted({r.provenance.textual_unit_id for r in self.records}),
        }
