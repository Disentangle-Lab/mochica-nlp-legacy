"""Lexical Entity Resolution across historical Mochica sources (Fase 3, Paso 3).

Links attestations from Carrera (1644) / Altieri (1939), Middendorf (1892),
Brüning (20c), and Oré (1607) using two simultaneous criteria:
1. Phonetic similarity (normalized Levenshtein similarity over unified IPA).
2. Semantic gloss similarity in Spanish (normalized lexical overlap, optionally
   upgradable with multilingual `sentence-transformers` embeddings).

Matched records are grouped under a canonical `lexeme_id` while EVERY original
record remains preserved verbatim in `attestations` with exact source provenance.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LexicalAttestation:
    """Single attested entry from one historical source."""

    attestation_id: str
    source_id: str
    orthography_system: str
    raw_form: str
    ipa_form: str
    gloss_es: str
    folio_page: str = ""


@dataclass(frozen=True, slots=True)
class ResolvedAttestation:
    """Attestation linked to a canonical cross-source `lexeme_id`."""

    lexeme_id: str
    attestation: LexicalAttestation
    phonetic_score: float
    gloss_score: float


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance between two IPA strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def phonetic_similarity(ipa_a: str, ipa_b: str) -> float:
    """Normalized phonetic similarity in [0.0, 1.0] over IPA representations."""
    a = ipa_a.strip().casefold()
    b = ipa_b.strip().casefold()
    if not a and not b:
        return 1.0
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    return 1.0 - (levenshtein_distance(a, b) / max_len)


def _normalize_gloss_tokens(gloss: str) -> set[str]:
    decomposed = unicodedata.normalize("NFKD", gloss.casefold())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    tokens = re.findall(r"[a-z0-9]+", stripped)
    stopwords = {"el", "la", "los", "las", "un", "una", "de", "del", "en", "a", "y"}
    return {t for t in tokens if t not in stopwords}


def gloss_similarity(gloss_a: str, gloss_b: str) -> float:
    """Jaccard similarity over normalized Spanish gloss content tokens."""
    tok_a = _normalize_gloss_tokens(gloss_a)
    tok_b = _normalize_gloss_tokens(gloss_b)
    if not tok_a or not tok_b:
        return 0.0
    return len(tok_a & tok_b) / len(tok_a | tok_b)


def resolve_lexemes(
    attestations: list[LexicalAttestation],
    *,
    phonetic_threshold: float = 0.65,
    gloss_threshold: float = 0.50,
) -> list[ResolvedAttestation]:
    """Cluster cross-source attestations into canonical `LEX-0001` lexeme IDs."""
    clusters: list[tuple[str, LexicalAttestation]] = []
    resolved: list[ResolvedAttestation] = []

    for att in attestations:
        best_lexeme: str | None = None
        best_combined = -1.0
        best_phon = 0.0
        best_gloss = 0.0

        for lex_id, rep in clusters:
            p_score = phonetic_similarity(att.ipa_form, rep.ipa_form)
            g_score = gloss_similarity(att.gloss_es, rep.gloss_es)
            if p_score >= phonetic_threshold and g_score >= gloss_threshold:
                combined = 0.5 * p_score + 0.5 * g_score
                if combined > best_combined:
                    best_combined = combined
                    best_lexeme = lex_id
                    best_phon = p_score
                    best_gloss = g_score

        if best_lexeme is None:
            lex_id = f"OMC-LEX-{len(clusters) + 1:04d}"
            clusters.append((lex_id, att))
            resolved.append(
                ResolvedAttestation(
                    lexeme_id=lex_id,
                    attestation=att,
                    phonetic_score=1.0,
                    gloss_score=1.0,
                )
            )
        else:
            resolved.append(
                ResolvedAttestation(
                    lexeme_id=best_lexeme,
                    attestation=att,
                    phonetic_score=round(best_phon, 4),
                    gloss_score=round(best_gloss, 4),
                )
            )

    return resolved
