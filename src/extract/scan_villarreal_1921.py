"""High-resolution VLM transcriber for Federico Villarreal (1921) Mochica/Eten lists.

Transcribes the handwritten Eten / 20th-century Mochica vocabulary lists from
BNP manuscript ``2000027113.pdf`` (pp. 115-128), preserving exact diplomatic
handwriting, Spanish glosses, and Villarreal's explicit parenthetical
cross-references to Carrera (1644).

Output: ``data/raw/villarreal_1921_eten.jsonl``
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pymupdf
from anthropic import Anthropic

REPO_ROOT = Path(__file__).resolve().parents[2]
PDF_PATH = REPO_ROOT / "data" / "raw" / "pdfs" / "2000027113.pdf"
OUT_PATH = REPO_ROOT / "data" / "raw" / "villarreal_1921_eten.jsonl"

# Load ANTHROPIC_API_KEY from sibling puquina-nlp-legacy/.env if not in env
if not os.environ.get("ANTHROPIC_API_KEY"):
    sibling_env = REPO_ROOT.parent / "puquina-nlp-legacy" / ".env"
    if sibling_env.exists():
        for line in sibling_env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("ANTHROPIC_API_KEY="):
                os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
                break

SYSTEM_PROMPT = """You are an expert paleographer and Andean historical linguist transcribing a 1921 handwritten Spanish/Mochica notebook by Dr. Federico Villarreal (Biblioteca Nacional del Perú, MS 2000027113, Lima, Enero de 1921).

These pages (pp. 115-128) contain Villarreal's alphabetical vocabulary list of late Mochica / Eten speech (left column), its Spanish gloss (middle), and often a parenthetical reference to Fernando de la Carrera's 1644 form (right, in parentheses).

RULES:
1. Transcribe EVERY single handwritten line on the page strictly diplomatically (preserve original spelling, accents, capitalization, and archaic/phonetic letters like æ, ç, xll, tzh, ss, ñg).
2. Do NOT modernize or auto-correct the Mochica/Eten spelling.
3. Return ONLY a valid JSON object with schema:
{
  "pdf_page": <int>,
  "letter_section": "<single letter or range, e.g. A, C, Ch, E, F-H, J-L, M, N, O, P, Q, R, S, T>",
  "entries": [
    {
      "line_index": <1-based int>,
      "form_1921_raw": "<exact Eten/1921 Mochica form or phrase>",
      "gloss_es": "<exact Spanish gloss>",
      "carrera_1644_ref": "<exact parenthetical 1644 form without outer parens, or null if absent>",
      "notes": "<any uncertainty or marginal note, or null>"
    }
  ]
}
"""


def render_page_b64(doc: pymupdf.Document, pdf_page: int, dpi: int = 240) -> str:
    page = doc[pdf_page - 1]
    pix = page.get_pixmap(dpi=dpi)
    return base64.b64encode(pix.tobytes("png")).decode("ascii")


def extract_json_block(text: str) -> dict[str, Any]:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    return json.loads(text)


def scan_pages(start_page: int = 115, end_page: int = 128, model: str = "claude-sonnet-4-6") -> list[dict[str, Any]]:
    client = Anthropic()
    doc = pymupdf.open(PDF_PATH)
    results: list[dict[str, Any]] = []

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for pno in range(start_page, end_page + 1):
            img_b64 = render_page_b64(doc, pno, dpi=240)
            resp = client.messages.create(
                model=model,
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": img_b64,
                                },
                            },
                            {
                                "type": "text",
                                "text": f"Transcribe all handwritten Mochica/Eten vocabulary entries on PDF page {pno}. Return ONLY valid JSON.",
                            },
                        ],
                    }
                ],
            )
            raw_text = resp.content[0].text
            parsed = extract_json_block(raw_text)
            parsed["pdf_page"] = pno
            parsed["source_pdf"] = PDF_PATH.name
            parsed["model"] = model
            fh.write(json.dumps(parsed, ensure_ascii=False) + "\n")
            fh.flush()
            n_entries = len(parsed.get("entries", []))
            print(f"p.{pno} [{parsed.get('letter_section', '?')}]: {n_entries} entries", flush=True)
            results.append(parsed)
            time.sleep(0.3)

    total = sum(len(r.get("entries", [])) for r in results)
    print(f"DONE -> {OUT_PATH} ({len(results)} pages, {total} Eten 1921 entries)")
    return results


if __name__ == "__main__":
    scan_pages()
