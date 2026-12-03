"""CLI for ingesting Mochica colonial PDFs (Oré 1607, Carrera 1644 / Altieri 1939, Middendorf 1892).

Migrated from `puquina-nlp-legacy`'s 2-phase VLM architecture:
- Automatically discovers local BNP Oré (1607) PDFs in `data/raw/pdfs/` OR
  `../puquina-nlp-legacy/data/raw/pdfs/` without duplicating 330 MB of scans.
- Phase 1 (`--mode index`): 120 DPI page scan to locate Mochica / Yunga passages.
- Phase 2 (`--mode transcribe`): 300 DPI strict diplomatic transcription preserving
  ligatures (`æ`, `œ`, `ſ`), cedillas (`ç`), and exact folio pagination.
"""

from __future__ import annotations

import json
import os
from enum import StrEnum
from pathlib import Path
from typing import Literal

import pymupdf
import typer
from pydantic import BaseModel, Field

app = typer.Typer(
    name="ingest-raw",
    help="Locate and transcribe Mochica passages in Oré (1607), Carrera (1644), and Middendorf (1892).",
    add_completion=False,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LanguageTag = Literal["omc", "puq", "es", "qu", "ay", "la", "de"]


class ScanMode(StrEnum):
    INDEX = "index"
    TRANSCRIBE = "transcribe"


class VLMProvider(StrEnum):
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"


class MochicaPageIndexResult(BaseModel):
    """Per-page Mochica detection result produced in Phase 1 (`--mode index`)."""

    page: int = Field(..., ge=1)
    has_mochica: bool = Field(
        ...,
        description="True if the page contains Mochica / Yunga text, vocabulary, or parallel prayers.",
    )
    confidence: Literal["high", "medium", "low"] = Field(default="medium")
    section_hint: str = Field(default="")
    reason: str = Field(default="")


class DiplomaticBlock(BaseModel):
    """Single diplomatic text block extracted in Phase 2 (`--mode transcribe`)."""

    page: int = Field(..., ge=1)
    language_tag: LanguageTag
    diplomatic_text: str = Field(..., min_length=1)
    notes: str = Field(default="")


MOCHICA_PALEOGRAPHY_PROMPT = """\
You are an expert paleographer specializing in 17th-century colonial Andean linguistics
(Oré 1607 *Rituale seu Manuale Peruanum*, Carrera 1644 *Arte de la lengua yunga*) and
19th-century German linguistics (Middendorf 1892).
STRICT RULES:
1. NEVER modernize historical orthography. Preserve `æ`, `œ`, `ç`, `x`, `ñg`, `ſ` (long s),
   `v/u`, `sch`, `ö`, `ü` verbatim.
2. Tag every block strictly as one of: `omc` (Mochica/Yunga), `puq` (Puquina), `es`, `qu`, `ay`, `la`, `de`.
3. Record damaged ink, marginalia, or ligature ambiguities in `notes`.
"""


def discover_ore_pdfs(pdf_dir: Path | None = None) -> list[Path]:
    """Find Oré (1607) BNP PDFs locally or in the sibling `puquina-nlp-legacy` repo."""
    candidates: list[Path] = []
    if pdf_dir is not None:
        candidates.append(pdf_dir)
    candidates.append(REPO_ROOT / "data" / "raw" / "pdfs")

    puq_dir = Path(os.environ.get("PUQUINA_REPO_DIR", str(REPO_ROOT.parent / "puquina-nlp-legacy")))
    if not puq_dir.is_absolute():
        puq_dir = (REPO_ROOT / puq_dir).resolve()
    candidates.append(puq_dir / "data" / "raw" / "pdfs")

    for directory in candidates:
        if directory.exists():
            matches = sorted(directory.glob("4000003618-Parte*.pdf"))
            if matches:
                return matches
    return []


@app.command("check-sources")
def check_sources() -> None:
    """Verify which primary Mochica PDFs are currently available on disk."""
    ore_pdfs = discover_ore_pdfs()
    local_dir = REPO_ROOT / "data" / "raw" / "pdfs"
    local_pdfs = sorted(local_dir.glob("*.pdf")) if local_dir.exists() else []

    typer.echo(f"Oré (1607) BNP PDFs detected: {len(ore_pdfs)}")
    for p in ore_pdfs:
        typer.echo(f"  - {p} ({p.stat().st_size / (1024 * 1024):.1f} MB)")

    typer.echo(f"Other local PDFs in {local_dir}: {len(local_pdfs)}")
    for p in local_pdfs:
        typer.echo(f"  - {p.name}")


@app.command("scan-ore")
def scan_ore(
    mode: ScanMode = typer.Option(ScanMode.INDEX, help="Phase 1 `index` (120 DPI) or Phase 2 `transcribe` (300 DPI)."),
    provider: VLMProvider = typer.Option(VLMProvider.ANTHROPIC, help="VLM backend (`anthropic` or `gemini`)."),
    pdf_dir: Path | None = typer.Option(None, help="Optional directory containing Oré (1607) PDFs."),
) -> None:
    """Verify PDFs & API credentials and prepare the 2-phase Mochica scan of Oré (1607)."""
    pdfs = discover_ore_pdfs(pdf_dir)
    if not pdfs:
        typer.echo("No Oré (1607) PDFs found. Place them in data/raw/pdfs/ or set PUQUINA_REPO_DIR.", err=True)
        raise typer.Exit(code=1)

    env_var = "ANTHROPIC_API_KEY" if provider == VLMProvider.ANTHROPIC else "GEMINI_API_KEY"
    if not os.environ.get(env_var):
        typer.echo(
            f"Detected {len(pdfs)} Oré (1607) PDFs ready for `{mode.value}` scan, "
            f"but `{env_var}` is not set in the environment.",
            err=True,
        )
        raise typer.Exit(code=2)

    typer.echo(f"Ready to run `{mode.value}` with `{provider.value}` on {len(pdfs)} PDF(s).")


@app.command("extract-modern")
def extract_modern(
    pdf_dir: Path = typer.Option(REPO_ROOT / "data" / "raw" / "pdfs", help="Directory with modern PDFs."),
    output: Path = typer.Option(
        REPO_ROOT / "data" / "interim" / "modern_papers_raw.jsonl",
        help="Output JSONL path for extracted page text.",
    ),
) -> None:
    """Extract selectable text & diagnostics from modern Mochica/Andean PDFs via PyMuPDF."""
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        typer.echo(f"No PDFs found in {pdf_dir}", err=True)
        raise typer.Exit(code=1)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fout:
        for pdf_path in pdfs:
            doc = pymupdf.open(pdf_path)
            total_chars = 0
            first_preview = ""
            for idx, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                total_chars += len(text)
                if idx == 1:
                    first_preview = " ".join(text.split())[:200]
                if text:
                    fout.write(
                        json.dumps(
                            {
                                "source_pdf": pdf_path.name,
                                "page": idx,
                                "char_count": len(text),
                                "text": text,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            ocr_needed = total_chars < (len(doc) * 80)
            typer.echo(
                f"{pdf_path.name} | {len(doc)}p | {total_chars} chars | ocr_needed={ocr_needed}"
            )
            if first_preview:
                typer.echo(f"  -> {first_preview}")
            doc.close()

    typer.echo(f"Saved extracted pages -> {output}")


if __name__ == "__main__":
    app()
