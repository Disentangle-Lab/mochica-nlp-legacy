"""CLI for ingesting Mochica colonial PDFs (Oré 1607, Carrera 1644 / Altieri 1939, Middendorf 1892).

Migrated from `puquina-nlp-legacy`'s 2-phase VLM architecture:
- Automatically discovers local BNP Oré (1607) PDFs in `data/raw/pdfs/` OR
  `../puquina-nlp-legacy/data/raw/pdfs/` without duplicating 330 MB of scans.
- Phase 1 (`--mode index`): 120 DPI page scan to locate Mochica / Yunga passages.
- Phase 2 (`--mode transcribe`): 300 DPI strict diplomatic transcription preserving
  ligatures (`æ`, `œ`, `ſ`), cedillas (`ç`), and exact folio pagination.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import pymupdf
import typer
from PIL import Image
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


class CarreraDialogueBlock(BaseModel):
    """Single structured block from Carrera (1644) Doctrina / Confesonario P./R. pages."""

    block_type: Literal["header", "question_P", "answer_R", "prose"]
    language_tag: Literal["omc", "es", "la", "mixed"]
    diplomatic_text: str = Field(..., min_length=1)
    notes: str = Field(default="")


class CarreraPageTranscription(BaseModel):
    """Structured diplomatic transcription for one page of Carrera (1644)."""

    pdf_page: int = Field(..., ge=1)
    printed_page: str = Field(default="")
    section_header: str = Field(default="")
    blocks: list[CarreraDialogueBlock]


def _load_dotenv_if_needed() -> None:
    """Load key=value pairs from local .env or sibling puquina-nlp-legacy/.env without printing."""
    for env_path in (REPO_ROOT / ".env", REPO_ROOT.parent / "puquina-nlp-legacy" / ".env"):
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v and not os.environ.get(k):
                os.environ[k] = v


def _render_page_jpeg_b64(page: pymupdf.Page, dpi: int = 220) -> str:
    pix = page.get_pixmap(dpi=dpi)
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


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


@app.command("scan-carrera")
def scan_carrera(
    pdf_path: Path = typer.Option(
        REPO_ROOT / "data" / "raw" / "pdfs" / "1000009241.pdf",
        help="Path to Carrera (1644) BNP scan.",
    ),
    output: Path = typer.Option(
        REPO_ROOT / "data" / "raw" / "carrera_1644_doctrina_pr.jsonl",
        help="Destination JSONL for strict diplomatic P./R. blocks.",
    ),
    start_page: int = typer.Option(256, help="1-based start PDF page (default 256)."),
    end_page: int = typer.Option(293, help="1-based end PDF page inclusive (default 293)."),
    model: str = typer.Option("claude-sonnet-4-6", help="Anthropic VLM model."),
    dpi: int = typer.Option(220, help="Render DPI for colonial print."),
    resume: bool = typer.Option(True, "--resume/--no-resume", help="Skip already-transcribed pages."),
) -> None:
    """Diplomatically transcribe Carrera (1644) Doctrina / Confesonario P./R. pages via Anthropic VLM."""
    _load_dotenv_if_needed()
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        typer.echo("ANTHROPIC_API_KEY not found in environment or .env.", err=True)
        raise typer.Exit(code=2)
    if not pdf_path.exists():
        typer.echo(f"Carrera (1644) PDF not found: {pdf_path}", err=True)
        raise typer.Exit(code=1)

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    output.parent.mkdir(parents=True, exist_ok=True)
    done_pages: set[int] = set()
    if resume and output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_pages.add(int(json.loads(line)["pdf_page"]))

    schema = CarreraPageTranscription.model_json_schema()
    tool_def: dict[str, Any] = {
        "name": "record_carrera_page",
        "description": "Record strict 1644 diplomatic transcription of one Carrera Doctrina page.",
        "input_schema": schema,
    }
    sys_prompt = (
        MOCHICA_PALEOGRAPHY_PROMPT
        + "\nADDITIONAL CARRERA (1644) DOCTRINA RULES:\n"
        "- Preserve `æ`, `cɥ` (inverted h), `ç`, `x`, `ñg`, `ss`, `tzh`, accents, and punctuation verbatim.\n"
        "- Separate each `P.` (question_P), `R.` (answer_R), and section `header` into its own block.\n"
        "- Do NOT translate or modernize Mochica text; transcribe exactly what is printed.\n"
        "- If a page is blank, return an empty `blocks` list.\n"
    )

    doc = pymupdf.open(pdf_path)
    pending = [p for p in range(start_page, min(end_page, len(doc)) + 1) if p not in done_pages]
    typer.echo(f"Scanning Carrera (1644) pages {start_page}-{end_page}: {len(pending)} pending (already done: {len(done_pages)}).")

    with output.open("a", encoding="utf-8") as fout:
        for pg in pending:
            b64 = _render_page_jpeg_b64(doc[pg - 1], dpi=dpi)
            for attempt in range(3):
                try:
                    resp = client.messages.create(
                        model=model,
                        max_tokens=4096,
                        system=[
                            {
                                "type": "text",
                                "text": sys_prompt,
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                        tools=[tool_def],
                        tool_choice={"type": "tool", "name": "record_carrera_page"},
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/jpeg",
                                            "data": b64,
                                        },
                                    },
                                    {
                                        "type": "text",
                                        "text": f"Transcribe PDF page {pg} of Carrera (1644) strictly diplomatically.",
                                    },
                                ],
                            }
                        ],
                    )
                    parsed: CarreraPageTranscription | None = None
                    for blk in resp.content:
                        if getattr(blk, "type", None) == "tool_use" and getattr(blk, "name", None) == "record_carrera_page":
                            parsed = CarreraPageTranscription.model_validate(blk.input)
                            break
                    if parsed is None:
                        raise RuntimeError("Missing tool_use in Anthropic response.")
                    parsed.pdf_page = pg
                    fout.write(parsed.model_dump_json() + "\n")
                    fout.flush()
                    typer.echo(
                        f"  p.{pg} (printed={parsed.printed_page or '?'}) -> {len(parsed.blocks)} blocks"
                    )
                    break
                except Exception as exc:
                    if attempt == 2:
                        raise
                    typer.echo(f"  p.{pg} retry {attempt + 1} after error: {exc}", err=True)
                    time.sleep(2 * (attempt + 1))

    doc.close()
    typer.echo(f"Saved Carrera (1644) diplomatic transcription -> {output}")


if __name__ == "__main__":
    app()
