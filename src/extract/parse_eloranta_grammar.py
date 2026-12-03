"""Extractor for Eloranta-Barrera (2020) *Mochica: Grammatical topics and external relations* (LOT 563).

Uses PyMuPDF span-level bounding boxes (`page.get_text("dict")`) to reconstruct
true horizontal lines (preserving interlinear column alignment) and extracts:
1. Numbered Leipzig IGT examples `(N)` with diplomatic form `<...>`, primary source
   citation `(Carrera 1644: p.)` / `(Middendorf 1892: p.)` / `(Oré 1607: p.)`,
   morpheme segmentation, Leipzig gloss, and English translation.
2. Inline attested lexical entries `<form> ‘gloss’ (Source YYYY: p.)` across the
   entire 535-page dissertation, ready for IPA normalization, cross-source Entity
   Resolution, and CLDF export.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf

from src.normalize.orthography import MochicaOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PDF = (
    REPO_ROOT / "data" / "raw" / "pdfs" / "Eloranta_2020_Mochica_Grammatical_Topics_LOT563.pdf"
)
DEFAULT_IGT_OUT = REPO_ROOT / "data" / "interim" / "eloranta_igt_examples.jsonl"
DEFAULT_LEX_OUT = REPO_ROOT / "data" / "interim" / "eloranta_lexicon.jsonl"

_EX_START_RE = re.compile(r"^\((\d{1,3})\)\s*(.*)$")
_ANGLE_RE = re.compile(r"<([^<>]{1,140})>")
_SOURCE_RE = re.compile(
    r"\((Carrera\s+1644|Altieri\s+1939|Middendorf\s+1892|Or[eé]\s+1607|"
    r"Br[uü]ning\s+19\d{2}(?:-\d{4})?[a-z]?|Mart[ií]nez\s+Compa[nñ][oó]n\s+17\d{2}|"
    r"Lehmann\s+[^)]{1,20}|Salas\s+200\d|Hovdhaugen\s+200\d)([^)]*)\)"
)
_QUOTE_RE = re.compile(r"^[‘'\"](.+?)[’'\"](?:\s*/\s*[‘'\"](.+?)[’'\"])?\.?$")
_INLINE_LEX_RE = re.compile(
    r"<([^<>]{1,45})>\s*[‘']([^‘’'\n]{1,65})[’']\s*"
    r"(?:\((Carrera\s+1644|Altieri\s+1939|Middendorf\s+1892|Or[eé]\s+1607|"
    r"Br[uü]ning\s+19\d{2}(?:-\d{4})?[a-z]?|Mart[ií]nez\s+Compa[nñ][oó]n\s+17\d{2}|"
    r"Lehmann\s+[^)]{1,20})([^)]*)\))?"
)


def _detect_orthography_system(citation: str) -> str:
    low = citation.casefold()
    if "middendorf" in low:
        return "middendorf_1892"
    if "brüning" in low or "bruning" in low:
        return "bruning_20c"
    if "oré" in low or "ore" in low:
        return "ore_1607"
    return "carrera_1644"


def _source_id_from_citation(citation: str) -> str:
    low = citation.casefold()
    if "middendorf" in low:
        return "middendorf1892"
    if "brüning" in low or "bruning" in low:
        return "bruning1900s"
    if "oré" in low or "ore" in low:
        return "ore1607"
    if "altieri" in low:
        return "altieri1939"
    if "carrera" in low:
        return "carrera1644"
    if "compañón" in low or "companon" in low:
        return "martinez_companon1782"
    return "eloranta2020"


def reconstruct_horizontal_lines(page: pymupdf.Page, y_tolerance: float = 3.5) -> list[str]:
    """Reconstruct true reading-order horizontal lines from PyMuPDF span bounding boxes."""
    page_dict = page.get_text("dict")
    spans: list[tuple[float, float, str]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                txt = span.get("text", "")
                if txt.strip():
                    x0, y0 = span["bbox"][0], span["bbox"][1]
                    spans.append((y0, x0, txt))

    if not spans:
        return []

    spans.sort(key=lambda s: (s[0], s[1]))
    grouped: list[list[tuple[float, float, str]]] = []
    for sp in spans:
        if not grouped or abs(sp[0] - grouped[-1][0][0]) > y_tolerance:
            grouped.append([sp])
        else:
            grouped[-1].append(sp)

    lines: list[str] = []
    for row in grouped:
        row.sort(key=lambda s: s[1])
        joined = " ".join(s[2].strip() for s in row if s[2].strip())
        # Collapse hyphen/clitic/small-caps spacing artifacts introduced by PDF span splits
        joined = re.sub(r"-\s+", "-", joined)
        joined = re.sub(r"\s+-", "-", joined)
        joined = re.sub(r"\s*=\s*", "=", joined)
        joined = re.sub(r"(?<=[A-Z0-9])\s*\.\s*(?=[A-Z0-9])", ".", joined)
        joined = re.sub(r"\b([123])\s+(SG|PL|DU)\b", r"\1\2", joined)
        joined = re.sub(r"\s+", " ", joined).strip()
        if joined:
            lines.append(joined)
    return lines


def parse_eloranta_pdf(
    pdf_path: Path = DEFAULT_PDF,
    igt_out: Path = DEFAULT_IGT_OUT,
    lex_out: Path = DEFAULT_LEX_OUT,
) -> dict[str, int]:
    """Extract numbered Leipzig IGT examples and inline attested lexicon from Eloranta (2020)."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Eloranta (2020) PDF not found at {pdf_path}")

    normalizer = MochicaOrthographyNormalizer()
    doc = pymupdf.open(pdf_path)

    igt_records: list[dict[str, Any]] = []
    seen_ex_nums: set[int] = set()
    lex_records: list[dict[str, Any]] = []
    seen_lex_keys: set[tuple[str, str, str]] = set()

    # Main grammatical chapters start after front matter (PDF p. 29) and end before bibliography (PDF p. 455)
    for page_idx in range(28, min(455, len(doc))):
        pdf_page = page_idx + 1
        page = doc[page_idx]
        lines = reconstruct_horizontal_lines(page)

        # 1. Extract inline attested lexicon entries: <form> ‘gloss’ (Source: page)
        full_text = "\n".join(lines)
        for m in _INLINE_LEX_RE.finditer(full_text):
            raw_form = m.group(1).strip()
            gloss_en = m.group(2).strip()
            src_author = (m.group(3) or "").strip()
            src_rest = (m.group(4) or "").strip()

            # Skip long sentences, grammatical affixes-only, or pure punctuation
            if (
                not raw_form
                or len(raw_form.split()) > 3
                or raw_form.startswith("-")
                or raw_form.endswith("-")
                or len(gloss_en) < 2
            ):
                continue

            citation = f"{src_author}{src_rest}".strip() if src_author else f"Eloranta 2020: pdf p.{pdf_page}"
            source_id = _source_id_from_citation(citation)
            orth_sys = _detect_orthography_system(citation)
            key = (raw_form.casefold(), gloss_en.casefold(), source_id)
            if key in seen_lex_keys:
                continue
            seen_lex_keys.add(key)

            norm = normalizer.normalize_sentence(raw_form, system=orth_sys)
            lex_records.append(
                {
                    "id": f"ELO2020-LEX-{len(lex_records) + 1:04d}",
                    "source_id": source_id,
                    "citation": citation,
                    "orthography_system": orth_sys,
                    "raw_form": norm.text_diplomatic,
                    "ipa_form": norm.text_normalized,
                    "gloss_en": gloss_en,
                    "eloranta_pdf_page": pdf_page,
                }
            )

        # 2. Extract numbered Leipzig IGT examples: (N) <diplomatic> (Source) \n morph \n gloss \n ‘translation’
        i = 0
        while i < len(lines):
            m_start = _EX_START_RE.match(lines[i])
            if not m_start:
                i += 1
                continue

            ex_num = int(m_start.group(1))
            rest = m_start.group(2).strip()
            if ex_num in seen_ex_nums or ex_num > 600:
                i += 1
                continue

            # Collect up to 6 following lines until we hit a single-quoted translation line
            window = [rest] if rest else []
            j = i + 1
            translation_en: str | None = None
            while j < len(lines) and len(window) < 6:
                cand = lines[j]
                if _EX_START_RE.match(cand):
                    break
                m_q = _QUOTE_RE.match(cand)
                if m_q:
                    translation_en = m_q.group(1).strip()
                    if m_q.group(2):
                        translation_en = f"{translation_en} / {m_q.group(2).strip()}"
                    j += 1
                    break
                window.append(cand)
                j += 1

            if translation_en and len(window) >= 3:
                diplomatic = ""
                citation = f"Eloranta 2020: pdf p.{pdf_page}"
                remaining: list[str] = []
                for wline in window:
                    if not diplomatic:
                        m_ang = _ANGLE_RE.search(wline)
                        if m_ang:
                            diplomatic = m_ang.group(1).strip()
                            m_src = _SOURCE_RE.search(wline)
                            if m_src:
                                citation = f"{m_src.group(1)}{m_src.group(2)}".strip()
                            continue
                    m_src = _SOURCE_RE.fullmatch(wline.strip())
                    if m_src:
                        citation = f"{m_src.group(1)}{m_src.group(2)}".strip()
                        continue
                    remaining.append(wline)

                if diplomatic and len(remaining) >= 2:
                    morph_line = re.sub(r"(?:\s+\d{1,3})+\b", "", remaining[-2]).strip()
                    gloss_line = re.sub(r"(?:\s+\d{1,3})+\b", "", remaining[-1]).strip()
                    morph_tokens = morph_line.split()
                    gloss_tokens = gloss_line.split()

                    if morph_tokens and gloss_tokens:
                        orth_sys = _detect_orthography_system(citation)
                        source_id = _source_id_from_citation(citation)
                        norm = normalizer.normalize_sentence(diplomatic, system=orth_sys)
                        exact_align = len(morph_tokens) == len(gloss_tokens)
                        seen_ex_nums.add(ex_num)
                        igt_records.append(
                            {
                                "source_id": f"ELO2020-IGT-{ex_num:03d}",
                                "example_number": ex_num,
                                "primary_source_id": source_id,
                                "citation": citation,
                                "orthography_system": orth_sys,
                                "eloranta_pdf_page": pdf_page,
                                "text_diplomatic": norm.text_diplomatic,
                                "text_normalized_ipa": norm.text_normalized,
                                "morpheme_segmentation": morph_line,
                                "gloss_en": gloss_line,
                                "translation_en": translation_en,
                                "token_count_morph": len(morph_tokens),
                                "token_count_gloss": len(gloss_tokens),
                                "exact_word_alignment": exact_align,
                            }
                        )
                        i = j
                        continue
            i += 1

    doc.close()

    igt_out.parent.mkdir(parents=True, exist_ok=True)
    with igt_out.open("w", encoding="utf-8") as fout:
        for rec in igt_records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with lex_out.open("w", encoding="utf-8") as fout:
        for rec in lex_records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    exact_igt = sum(1 for r in igt_records if r["exact_word_alignment"])
    return {
        "igt_total": len(igt_records),
        "igt_exact_aligned": exact_igt,
        "lexicon_attestations": len(lex_records),
    }


def main() -> None:
    stats = parse_eloranta_pdf()
    print(
        f"Eloranta (2020) extraction complete:\n"
        f"  - Leipzig IGT examples: {stats['igt_total']} "
        f"(exact 1:1 word-aligned: {stats['igt_exact_aligned']})\n"
        f"  - Inline attested lexicon entries: {stats['lexicon_attestations']}\n"
        f"  - Outputs: {DEFAULT_IGT_OUT.name}, {DEFAULT_LEX_OUT.name}"
    )


if __name__ == "__main__":
    main()
