"""Persistent KV-Caching Grammar Engine for Mochica / Muchik (ISO 639-3: omc).

Migrated from `puquina-nlp-legacy`: serializes the Mochica grammatical sketch,
unified IPA lexicon, and Leipzig IGT records into a deterministic, byte-identical
static system prefix with a SHA-256 cache key for Anthropic Prompt Caching,
vLLM Automatic Prefix Caching, llama.cpp, and OpenAI-compatible servers.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.morphology.igt_schema import IGTCorpus, IGTRecord

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MOCHICA_GRAMMAR_SKETCH = """\
## MOCHICA / MUCHIK GRAMMATICAL SKETCH (ISO 639-3: omc | Glottocode: moch1259)
1. Typology & Core Features (Cerrón-Palomino 1995; Eloranta-Barrera 2020; Huamanchumo 2024):
   - Extinct coastal language isolate of northern Peru (Lambayeque / Trujillo / Reque / Eten).
   - Six-vowel system including the distinctive sixth vowel /ɨ/ (written `æ`/`œ` in Carrera 1644; `ů`/`ä`/`ö`/`ü` in Middendorf 1892; `ů` in Brüning; `u`/`o` in Oré 1607).
   - Prototypical bilabial fricative /ɸ/ (`<f>`) and trill /r/ (`<rr>`); late 19th-century Eten lenites `<f>` -> `<w>` (Middendorf: `ef` -> `äw`, `ñofan` -> `ñowan`).
   - Inalienable possession / construct state ("second nominative") uses the derelational suffix `<-quic>` (`DEREL`) for unpossessed absoluble nouns.
2. Multi-Source Historical Orthography -> Unified IPA:
   - Carrera (1644) / Oré (1607): `æ`/`œ` -> `/ɨ/`, `x` -> `/ʃ/`, `cy`/`ch` -> `/tʃ/`, `tz`/`ts` -> `/ts/`, `c(e,i)`/`ç`/`z`/`ss` -> `/s/`, `qu(e,i)`/`c` -> `/k/`, `ll` -> `/ʎ/`, `rr` -> `/r/`, `ñg`/`ng` -> `/ŋ/`, `f` -> `/ɸ/`.
   - Middendorf (1892): `sch` -> `/ʃ/`, `tsch` -> `/tʃ/`, `ů`/`û`/`ä`/`ö`/`ü` -> `/ɨ/`, `ch` -> `/x/`, `ñg`/`ng` -> `/ŋ/`.
3. Key Attested Morphemes, Clitics & Syntax (Eloranta-Barrera 2020):
   - Personal clitics: `eiñ` / `-iñ` (1SG), `az` / `-z` (2SG), `æng` / `-ŋ` (3SG); possessive `mœich` (`/mɨjtʃ/`, 1PL).
   - Oblique case suffixes: `<-ær(o)>`, `<-ng>`, `<-e>`, `<-i>`, `<-u>`, `<-æ>`, `<-en>`.
   - Locative postposition: `nic` (`/nik/`, `LOC`, 'in/on'), plus body-part-derived locatives.
   - Relative pronoun `<can>` / `<canang>`; future particle `<ca>`; motion verb `<t->` ('to go').
   - Specialized numeral classifier system (pairs, tens, hundreds, thousands, times, mensural).
4. Leipzig Glossing Rules (Strict 1:1 Requirement):
   - Every hyphen-separated morpheme in `MORF` MUST align 1:1 with a hyphen-separated gloss in `GLOS`.
   - Always preserve `DIPL` (verbatim historical form) alongside `NORM` (IPA).
   - Mark uncertain reconstructions with `[?]`.
"""


@dataclass(frozen=True, slots=True)
class CachedPrefixArtifact:
    """Immutable static prefix payload with deterministic SHA-256 cache key."""

    prefix_text: str
    prefix_sha256: str
    estimated_tokens: int
    record_count: int
    lexicon_entries: int


def estimate_token_count(text: str) -> int:
    words = len(text.split())
    return max(int(words * 1.35), len(text) // 4)


def extract_morpheme_lexicon(records: list[IGTRecord]) -> list[tuple[str, str, str]]:
    entries: set[tuple[str, str, str]] = set()
    for rec in records:
        for tok in rec.tokens:
            for morph, g_en, g_es in zip(tok.morphemes, tok.gloss_en, tok.gloss_es, strict=True):
                entries.add((morph, g_en, g_es))
    return sorted(entries, key=lambda item: (item[0].casefold(), item[1], item[2]))


class MochicaKVGrammarEngine:
    """Builds deterministic KV-cache-friendly prompts loaded with the Mochica corpus."""

    def __init__(
        self,
        corpus: IGTCorpus,
        *,
        grammar_sketch: str = DEFAULT_MOCHICA_GRAMMAR_SKETCH,
        extra_lexicon_lines: list[str] | None = None,
        extra_igt_blocks: list[str] | None = None,
        gloss_lang: Literal["en", "es"] = "es",
    ) -> None:
        self._corpus = corpus
        self._grammar_sketch = grammar_sketch.strip()
        self._extra_lexicon_lines = sorted(extra_lexicon_lines or [])
        self._extra_igt_blocks = list(extra_igt_blocks or [])
        self._gloss_lang: Literal["en", "es"] = gloss_lang
        self._artifact: CachedPrefixArtifact | None = None

    def build_prefix(self) -> CachedPrefixArtifact:
        if self._artifact is not None:
            return self._artifact

        lexicon = extract_morpheme_lexicon(self._corpus.records)
        lex_lines = [f"- `{m}`: {g_es} / {g_en}" for m, g_en, g_es in lexicon]
        lex_lines.extend(self._extra_lexicon_lines)

        igt_blocks = [rec.to_leipzig_block(self._gloss_lang) for rec in self._corpus.records]
        igt_blocks.extend(self._extra_igt_blocks)

        sections = [
            self._grammar_sketch,
            "## ATTESTED MOCHICA MORPHEME & LEXICON TABLE",
            "\n".join(lex_lines) if lex_lines else "(empty)",
            "## VALIDATED LEIPZIG IGT CORPUS",
            "\n\n".join(igt_blocks) if igt_blocks else "(empty)",
        ]
        prefix_text = "\n\n".join(sections).strip() + "\n"
        digest = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()

        self._artifact = CachedPrefixArtifact(
            prefix_text=prefix_text,
            prefix_sha256=digest,
            estimated_tokens=estimate_token_count(prefix_text),
            record_count=len(igt_blocks),
            lexicon_entries=len(lex_lines),
        )
        return self._artifact

    def build_anthropic_request(self, diplomatic_query: str, *, model: str = "claude-sonnet-4-20250514") -> dict[str, Any]:
        """Build an Anthropic Messages API payload with `cache_control: ephemeral` on the static prefix."""
        artifact = self.build_prefix()
        return {
            "model": model,
            "max_tokens": 1024,
            "system": [
                {
                    "type": "text",
                    "text": artifact.prefix_text,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Segment and produce a strict 1:1 Leipzig IGT gloss for the following "
                        f"Mochica passage without altering DIPL:\n\n{diplomatic_query}"
                    ),
                }
            ],
        }


def build_full_corpus_engine(
    cldf_dir: Path = REPO_ROOT / "data" / "cldf",
    eloranta_igt_path: Path = REPO_ROOT / "data" / "interim" / "eloranta_igt_examples.jsonl",
    sketch_path: Path = REPO_ROOT / "data" / "interim" / "mochica_grammar_sketch.md",
    *,
    exact_aligned_only: bool = True,
) -> MochicaKVGrammarEngine:
    """Load full Mochica sketch, 403 unified lexemes, and Eloranta IGT into the KV-Cache engine."""
    sketch = (
        sketch_path.read_text(encoding="utf-8")
        if sketch_path.exists()
        else DEFAULT_MOCHICA_GRAMMAR_SKETCH
    )

    lex_groups: dict[str, dict[str, Any]] = {}
    att_csv = cldf_dir / "attestations.csv"
    if att_csv.exists():
        with att_csv.open("r", encoding="utf-8", newline="") as fin:
            for row in csv.DictReader(fin):
                lid = row["Lexeme_ID"]
                g = lex_groups.setdefault(
                    lid,
                    {"raws": set(), "ipa": row["IPA_Form"], "gloss": row["Gloss_ES"], "sources": set()},
                )
                g["raws"].add(row["Raw_Form"])
                g["sources"].add(row["Source_ID"])

    extra_lex_lines = [
        f"- `{lid}` /{data['ipa']}/ ({', '.join(sorted(data['raws']))}): "
        f"{data['gloss']} [{', '.join(sorted(data['sources']))}]"
        for lid, data in sorted(lex_groups.items())
    ]

    extra_igt_blocks: list[str] = []
    if eloranta_igt_path.exists():
        for line in eloranta_igt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ex = json.loads(line)
            if exact_aligned_only and not ex.get("exact_word_alignment"):
                continue
            extra_igt_blocks.append(
                f"[{ex['source_id']} | {ex['citation']}]\n"
                f"DIPL: {ex['text_diplomatic']}\n"
                f"NORM: {ex['text_normalized_ipa']}\n"
                f"MORF: {ex['morpheme_segmentation']}\n"
                f"GLOS: {ex['gloss_en']}\n"
                f"TRNS: '{ex['translation_en']}'"
            )

    return MochicaKVGrammarEngine(
        IGTCorpus(records=[]),
        grammar_sketch=sketch,
        extra_lexicon_lines=extra_lex_lines,
        extra_igt_blocks=extra_igt_blocks,
    )


def main() -> None:
    engine_a = build_full_corpus_engine()
    engine_b = build_full_corpus_engine()
    art_a = engine_a.build_prefix()
    art_b = engine_b.build_prefix()
    assert art_a.prefix_sha256 == art_b.prefix_sha256, "Prefix hash is non-deterministic!"

    out_path = REPO_ROOT / "data" / "processed" / "kv_benchmark_sample.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "prefix_sha256": art_a.prefix_sha256,
        "deterministic_repeat_match": True,
        "estimated_tokens": art_a.estimated_tokens,
        "igt_record_count": art_a.record_count,
        "lexicon_entries": art_a.lexicon_entries,
        "sample_anthropic_cache_control": engine_a.build_anthropic_request("Mœich ef acaz loc cuçia nic")[
            "system"
        ][0]["cache_control"],
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Mochica KV-Cache prefix verified -> {out_path}: {json.dumps(summary)}")


if __name__ == "__main__":
    main()

