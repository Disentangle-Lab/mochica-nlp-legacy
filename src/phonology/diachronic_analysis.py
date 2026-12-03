"""Diachronic Phonological Alignment & Sound-Change Analysis for Mochica (1607 -> 1644 -> 1892/1920).

Uses **LingPy** (`pw_align` Needleman-Wunsch alignment) across four chronological cuts:
- **1607:** Luis Jerónimo de Oré (*Rituale seu Manuale Peruanum*, BNP Parte 3, pp. 402-408)
- **1644:** Fernando de la Carrera (*Arte de la lengua yunga*, BNP `1000009241.pdf`)
- **1892:** Ernst W. Middendorf (*Das Muchik oder die Chimu-Sprache*)
- **1905–1924:** Hans Heinrich Brüning (Eten manuscripts)

Quantifies the two hallmark diachronic shifts of Mochica historical phonology:
1. Representation & evolution of the **sixth vowel `/ɨ/`**:
   Oré (1607) `<u>/<o>` -> Carrera (1644) `<æ>/<œ>` -> Middendorf/Brüning `<ä>/<ö>/<ů>/<e>`.
2. Late-stage **bilabial fricative lenition** (`<f>` `/ɸ/` -> `<w>`) and sibilant shifts
   (`<x>` -> `<sch>` / `<š>`, `<ss>` -> `<s>`).
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from lingpy.align.pairwise import pw_align

from src.lexicon.entity_resolution import phonetic_similarity
from src.normalize.orthography import MochicaOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORE_1607 = REPO_ROOT / "data" / "raw" / "ore_1607_mochica.jsonl"
DEFAULT_CARRERA_ORACIONES = REPO_ROOT / "data" / "raw" / "carrera_1644_oraciones.json"
DEFAULT_CARRERA_DOCTRINA = REPO_ROOT / "data" / "raw" / "carrera_1644_doctrina_pr.jsonl"
DEFAULT_VILLARREAL_1921 = REPO_ROOT / "data" / "raw" / "villarreal_1921_eten.jsonl"
DEFAULT_CLDF_ATT = REPO_ROOT / "data" / "cldf" / "attestations.csv"
DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "diachronic_phonology_report.json"

_CLEAN_RE = re.compile(r"^[^\wæœçñcɥůäöüš]+|[^\wæœçñcɥůäöüš]+$", re.UNICODE)

# Documented cross-century diachronic cognate benchmark pairs (1607 -> 1644 -> 1892/1920)
DIAGNOSTIC_1607_1644_PAIRS: list[tuple[str, str, str, str]] = [
    ("vrqueng", "ærqueng", "carne/cuerpo", "sixth_vowel_u_to_ae"),
    ("lumudo", "læmædæno", "muertos", "sixth_vowel_u_to_ae"),
    ("tachom", "tachæm", "ha de venir", "sixth_vowel_o_to_ae"),
    ("much", "mæich", "nuestro", "sixth_vowel_u_to_ae"),
    ("sap", "ssap", "palabra/boca", "sibilant_s_to_ss"),
    ("cuciangnic", "cuçiangnic", "en el cielo", "cedilla_c_to_ç"),
    ("çoclunernico", "çoclunærnico", "al tercer día", "sixth_vowel_e_to_ae"),
    ("pissino", "pissin", "mal/malo", "final_vowel_syncope"),
    ("ciung", "çiung", "su/de él", "cedilla_c_to_ç"),
    ("moxquic", "moixquic", "alma", "palatal_glide_epenthesis"),
]

DIAGNOSTIC_1644_1892_PAIRS: list[tuple[str, str, str, str]] = [
    ("ef", "äw", "padre", "bilabial_lenition_f_to_w"),
    ("ñofæn", "ñowan", "hombre/persona", "bilabial_lenition_f_to_w"),
    ("læc", "lök", "agua", "sixth_vowel_ae_to_ö"),
    ("çopæt", "sopät", "tres", "sixth_vowel_ae_to_ä"),
    ("xllang", "schlang", "sol", "sibilant_x_to_sch"),
    ("eng", "eñg", "madre", "velar_nasal_orthography"),
    ("cɥætæss", "çötas", "corazón", "sixth_vowel_ae_to_ö"),
    ("pæp", "äp", "hilo/ají (sixth vowel)", "sixth_vowel_ae_to_ä"),
]


def _clean(tok: str) -> str:
    return _CLEAN_RE.sub("", tok.strip().casefold())


def _extract_ore_1607_tokens(path: Path = DEFAULT_ORE_1607) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not path.exists():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        pg = json.loads(line)
        # Stop at Guarani section header on p. 408
        for blk in pg.get("blocks", []):
            txt = blk.get("diplomatic_text", "")
            if blk.get("language_tag") == "gn" or "guaran" in txt.casefold():
                break
            if blk.get("language_tag") in ("omc", "mixed") and blk.get("block_type") != "header":
                for tok in txt.split():
                    c = _clean(tok)
                    if len(c) >= 2 and c not in ("p", "r"):
                        counts[c] += 1
    return counts


def _extract_carrera_1644_tokens() -> Counter[str]:
    counts: Counter[str] = Counter()
    if DEFAULT_CARRERA_ORACIONES.exists():
        data = json.loads(DEFAULT_CARRERA_ORACIONES.read_text(encoding="utf-8"))
        for cl in data.get("clauses", []):
            for tok in cl["text_diplomatic"].split():
                c = _clean(tok)
                if len(c) >= 2:
                    counts[c] += 1
    if DEFAULT_CARRERA_DOCTRINA.exists():
        for line in DEFAULT_CARRERA_DOCTRINA.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            pg = json.loads(line)
            for blk in pg.get("blocks", []):
                if blk.get("language_tag") in ("omc", "mixed") and blk.get("block_type") != "header":
                    for tok in blk["diplomatic_text"].split():
                        c = _clean(tok)
                        if len(c) >= 2 and c not in ("p", "r"):
                            counts[c] += 1
    return counts


def align_pair_lingpy(form_a: str, form_b: str) -> dict[str, Any]:
    """Run LingPy Needleman-Wunsch pairwise alignment and extract character substitutions."""
    alm_a, alm_b, score = pw_align(form_a, form_b, mode="global")
    subs: list[str] = []
    for ca, cb in zip(alm_a, alm_b, strict=True):
        if ca != cb:
            subs.append(f"{ca}->{cb}")
    return {
        "form_early": form_a,
        "form_late": form_b,
        "aligned_early": "".join(alm_a),
        "aligned_late": "".join(alm_b),
        "lingpy_score": round(float(score), 4),
        "substitutions": subs,
    }


def discover_1607_1644_cognates(
    ore_tokens: Counter[str],
    car_tokens: Counter[str],
    *,
    min_sim: float = 0.72,
    max_pairs: int = 40,
) -> list[dict[str, Any]]:
    """Automatically discover near-cognate pairs between Oré (1607) and Carrera (1644)."""
    norm = MochicaOrthographyNormalizer()
    car_vocab = [w for w, cnt in car_tokens.most_common(600) if len(w) >= 4]
    car_ipa = {w: norm.normalize_word(w, system="carrera_1644").text_normalized for w in car_vocab}

    discovered: list[dict[str, Any]] = []
    for o_word, o_cnt in ore_tokens.most_common(250):
        if len(o_word) < 4 or o_word in car_tokens:
            continue
        o_ipa = norm.normalize_word(o_word, system="ore_1607").text_normalized
        best_c = ""
        best_s = 0.0
        for c_word in car_vocab:
            s = phonetic_similarity(o_ipa, car_ipa[c_word])
            if s > best_s:
                best_s = s
                best_c = c_word
        if best_s >= min_sim and best_c:
            alm = align_pair_lingpy(o_word, best_c)
            discovered.append(
                {
                    **alm,
                    "ore_1607_count": o_cnt,
                    "carrera_1644_count": car_tokens[best_c],
                    "ipa_similarity": round(best_s, 4),
                }
            )
            if len(discovered) >= max_pairs:
                break
    return discovered


def _extract_villarreal_1921_pairs(
    path: Path = DEFAULT_VILLARREAL_1921,
) -> tuple[int, list[dict[str, Any]]]:
    """Load Villarreal (1921) Eten entries and align explicit 1644 -> 1921 cognate pairs."""
    if not path.exists():
        return 0, []
    total_entries = 0
    aligned_pairs: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        pg = json.loads(line)
        pno = pg.get("pdf_page")
        for entry in pg.get("entries", []):
            total_entries += 1
            ref = entry.get("carrera_1644_ref")
            form_1921 = entry.get("form_1921_raw", "").strip()
            gloss = entry.get("gloss_es", "").strip()
            if not ref or not form_1921:
                continue
            # Take primary 1644 form when multiple comma-separated variants appear
            ref_primary = ref.split(",")[0].strip().casefold()
            f21_clean = form_1921.casefold()
            alm = align_pair_lingpy(ref_primary, f21_clean)
            aligned_pairs.append(
                {
                    **alm,
                    "gloss_es": gloss,
                    "pdf_page": pno,
                    "letter_section": pg.get("letter_section"),
                }
            )
    return total_entries, aligned_pairs


def run_diachronic_analysis(output_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    ore_tokens = _extract_ore_1607_tokens()
    car_tokens = _extract_carrera_1644_tokens()
    vil_total, vil_pairs = _extract_villarreal_1921_pairs()

    # 1. Align curated 1607 -> 1644 diagnostic pairs
    axis_1607_1644 = [
        {**align_pair_lingpy(a, b), "gloss": gloss, "phenomenon": phen}
        for a, b, gloss, phen in DIAGNOSTIC_1607_1644_PAIRS
    ]

    # 2. Align curated 1644 -> 1892/1920 diagnostic pairs
    axis_1644_1892 = [
        {**align_pair_lingpy(a, b), "gloss": gloss, "phenomenon": phen}
        for a, b, gloss, phen in DIAGNOSTIC_1644_1892_PAIRS
    ]

    # 3. Auto-discovered 1607 <-> 1644 cognate pairs from transcribed texts
    auto_cognates = discover_1607_1644_cognates(ore_tokens, car_tokens)

    # 4. Aggregate substitution frequencies across 1607 -> 1644 and 1644 -> 1921
    sub_counts: Counter[str] = Counter()
    for pair in auto_cognates:
        for s in pair["substitutions"]:
            sub_counts[s] += 1

    sub_counts_1921: Counter[str] = Counter()
    for pair in vil_pairs:
        for s in pair["substitutions"]:
            sub_counts_1921[s] += 1

    # Track hallmark late-Mochica (1644 -> 1921) sound changes
    late_shifts = {
        "velar_nasal_ng_loss": sum(
            1 for p in vil_pairs if p["form_early"].endswith("ng") and not p["form_late"].endswith("ng")
        ),
        "velar_nasal_ng_total": sum(1 for p in vil_pairs if p["form_early"].endswith("ng")),
        "initial_l_to_j": sum(
            1 for p in vil_pairs if p["form_early"].startswith("l") and p["form_late"].startswith("j")
        ),
        "initial_l_total": sum(1 for p in vil_pairs if p["form_early"].startswith("l")),
        "xll_to_sh": sum(
            1 for p in vil_pairs if "xll" in p["form_early"] and "sh" in p["form_late"]
        ),
        "sixth_vowel_ae_lost": sum(
            1 for p in vil_pairs if "æ" in p["form_early"] and "æ" not in p["form_late"]
        ),
        "sixth_vowel_ae_total": sum(1 for p in vil_pairs if "æ" in p["form_early"]),
    }

    # 5. Count cross-source CLDF clusters (Carrera vs Middendorf)
    cldf_cross_clusters = 0
    if DEFAULT_CLDF_ATT.exists():
        by_lex: dict[str, set[str]] = {}
        with DEFAULT_CLDF_ATT.open("r", encoding="utf-8", newline="") as fin:
            for row in csv.DictReader(fin):
                by_lex.setdefault(row["Lexeme_ID"], set()).add(row["Source_ID"])
        cldf_cross_clusters = sum(
            1 for srcs in by_lex.values() if "carrera1644" in srcs and "middendorf1892" in srcs
        )

    report = {
        "corpus_coverage": {
            "ore_1607_tokens": sum(ore_tokens.values()),
            "ore_1607_types": len(ore_tokens),
            "carrera_1644_tokens": sum(car_tokens.values()),
            "carrera_1644_types": len(car_tokens),
            "villarreal_1921_eten_entries": vil_total,
            "villarreal_1921_explicit_1644_pairs": len(vil_pairs),
            "shared_exact_types_1607_1644": len(set(ore_tokens) & set(car_tokens)),
            "cldf_carrera_middendorf_shared_lexemes": cldf_cross_clusters,
        },
        "diagnostic_1607_to_1644": axis_1607_1644,
        "diagnostic_1644_to_1892": axis_1644_1892,
        "villarreal_1644_to_1921_pairs": vil_pairs,
        "villarreal_1644_to_1921_hallmark_shifts": late_shifts,
        "auto_discovered_1607_1644_cognates": auto_cognates,
        "top_1607_to_1644_substitutions": sub_counts.most_common(20),
        "top_1644_to_1921_substitutions": sub_counts_1921.most_common(20),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run_diachronic_analysis()
    print(json.dumps(report["corpus_coverage"], indent=2, ensure_ascii=False))
    print("Top 1607 -> 1644 substitutions:", report["top_1607_to_1644_substitutions"][:10])
    print("Top 1644 -> 1921 substitutions:", report["top_1644_to_1921_substitutions"][:10])
    print("Hallmark 1644 -> 1921 shifts:", json.dumps(report["villarreal_1644_to_1921_hallmark_shifts"]))


if __name__ == "__main__":
    main()
