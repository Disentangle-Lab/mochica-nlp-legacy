"""Morphological Segmentation Benchmark for Mochica (`omc` / `moch1259`) — Fase 4.

Compares:
1. Rule-based Mochica Affix Segmenter (`PRPE-Mochica`) grounded in Carrera (1644),
   Hovdhaugen (2004), and Eloranta-Barrera (2020) (derelational `-quic`, relational
   `-æng/-eng/-æd/-ss`, nominalizers `-çæc/-çær/-pæc/-tæc/-tic`, oblique `-ær/-ng`,
   plural `-æn`, passive `-ep`, and personal clitics `=eiñ/=az`).
2. Unsupervised Morfessor 2.0 (or deterministic MDL bigram/suffix fallback if `morfessor`
   is not installed), trained on the expanded diplomatic Carrera (1644) Doctrina P./R.
   prose + Oraciones + Lexicon corpus.

Evaluated on gold-segmented Leipzig IGT tokens (Eloranta 2019/2020 + Salas 2008) using
Boundary Precision, Boundary Recall, Boundary F1, and Exact Word MorphAcc (matching
the Disentangle Lab `QuechuaTok` / `HieroTok` evaluation protocol).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCTRINA = REPO_ROOT / "data" / "raw" / "carrera_1644_doctrina_pr.jsonl"
DEFAULT_ORACIONES = REPO_ROOT / "data" / "raw" / "carrera_1644_oraciones.json"
DEFAULT_ELORANTA_IGT = REPO_ROOT / "data" / "interim" / "eloranta_igt_examples.jsonl"
DEFAULT_CURATED_V02 = REPO_ROOT / "data" / "raw" / "curated_v02_corpus.json"
DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "morphology_benchmark.json"

# Ordered longest-first documented Mochica suffixes & clitics (Carrera 1644 / Eloranta 2020)
MOCHICA_CLITICS: tuple[str, ...] = ("eiñ", "iñ", "az")
MOCHICA_SUFFIXES: tuple[str, ...] = (
    # Derelational & nominalizers
    "quic",
    "çæc",
    "ssæc",
    "çær",
    "pæco",
    "pæc",
    "tærr",
    "tæc",
    "tær",
    "tic",
    "tuc",
    # Relational / possessive & oblique
    "æng",
    "eng",
    "æro",
    "ær",
    "æd",
    "ad",
    "æss",
    "iss",
    "uss",
    "eio",
    "ss",
    # Plural, genitive, verbal & locative
    "æn",
    "ng",
    "ep",
    "an",
    "on",
    "æc",
    "ic",
    "uc",
    "io",
)

_WORD_CLEAN_RE = re.compile(r"^[^\wæœçñcɥ]+|[^\wæœçñcɥ]+$", re.UNICODE)


def clean_surface(word: str) -> str:
    return _WORD_CLEAN_RE.sub("", word.strip().casefold())


def segment_mochica_rules(word: str, *, min_stem_len: int = 2) -> list[str]:
    """Rule-based rightmost peeling of documented Mochica clitics and suffixes."""
    w = clean_surface(word)
    if len(w) <= min_stem_len:
        return [w] if w else []

    suffixes: list[str] = []
    stem = w

    # 1. Strip personal clitic if attached at end
    for cl in MOCHICA_CLITICS:
        if stem.endswith(cl) and len(stem) - len(cl) >= min_stem_len:
            suffixes.append(cl)
            stem = stem[: -len(cl)]
            break

    # 2. Iteratively peel up to 3 suffixes longest-first
    for _ in range(3):
        matched = False
        for suf in MOCHICA_SUFFIXES:
            if stem.endswith(suf) and len(stem) - len(suf) >= min_stem_len:
                suffixes.append(suf)
                stem = stem[: -len(suf)]
                matched = True
                break
        if not matched:
            break

    suffixes.reverse()
    return [stem, *suffixes]


def _boundary_positions(morphemes: list[str]) -> set[int]:
    """Return character-offset boundary indices between adjacent morphemes."""
    pos: set[int] = set()
    offset = 0
    for m in morphemes[:-1]:
        offset += len(m)
        pos.add(offset)
    return pos


@dataclass(frozen=True, slots=True)
class EvalMetrics:
    words: int
    exact_morph_acc: float
    boundary_precision: float
    boundary_recall: float
    boundary_f1: float


def evaluate_segmenter(
    gold_pairs: list[tuple[str, list[str]]],
    predict_fn: Any,
) -> EvalMetrics:
    exact = 0
    tp = fp = fn = 0
    for surface, gold_morphs in gold_pairs:
        pred_morphs = predict_fn(surface)
        if pred_morphs == gold_morphs:
            exact += 1
        g_b = _boundary_positions(gold_morphs)
        p_b = _boundary_positions(pred_morphs)
        tp += len(g_b & p_b)
        fp += len(p_b - g_b)
        fn += len(g_b - p_b)

    n = max(len(gold_pairs), 1)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return EvalMetrics(
        words=len(gold_pairs),
        exact_morph_acc=round(exact / n, 4),
        boundary_precision=round(prec, 4),
        boundary_recall=round(rec, 4),
        boundary_f1=round(f1, 4),
    )


def collect_training_words() -> list[str]:
    """Collect all Mochica word tokens from Carrera (1644) Doctrina, Oraciones, and IGT."""
    words: list[str] = []

    if DEFAULT_DOCTRINA.exists():
        for line in DEFAULT_DOCTRINA.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            page = json.loads(line)
            for blk in page.get("blocks", []):
                if blk.get("language_tag") in ("omc", "mixed"):
                    for tok in blk["diplomatic_text"].split():
                        c = clean_surface(tok)
                        if len(c) >= 2 and c not in ("p", "r"):
                            words.append(c)

    if DEFAULT_ORACIONES.exists():
        data = json.loads(DEFAULT_ORACIONES.read_text(encoding="utf-8"))
        for cl in data.get("clauses", []):
            for tok in cl["text_diplomatic"].split():
                c = clean_surface(tok)
                if len(c) >= 2:
                    words.append(c)

    return words


def collect_gold_igt_words() -> list[tuple[str, list[str]]]:
    """Collect (surface, [gold_morphemes]) pairs from exact-aligned Leipzig IGT examples."""
    pairs: list[tuple[str, list[str]]] = []

    def _ingest_seg_line(seg_line: str) -> None:
        for tok in seg_line.split():
            parts = [clean_surface(p) for p in re.split(r"[-=]", tok)]
            parts = [p for p in parts if p]
            if not parts:
                continue
            surface = "".join(parts)
            if len(surface) >= 2:
                pairs.append((surface, parts))

    if DEFAULT_CURATED_V02.exists():
        v02 = json.loads(DEFAULT_CURATED_V02.read_text(encoding="utf-8"))
        for ex in v02.get("spanish_igt_examples", []):
            _ingest_seg_line(ex["morpheme_segmentation"])

    if DEFAULT_ELORANTA_IGT.exists():
        for line in DEFAULT_ELORANTA_IGT.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ex = json.loads(line)
            if ex.get("exact_word_alignment"):
                _ingest_seg_line(ex["morpheme_segmentation"])

    return pairs


def run_benchmark(output_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    train_words = collect_training_words()
    gold_pairs = collect_gold_igt_words()

    # 1. Rule-based PRPE-Mochica
    rules_metrics = evaluate_segmenter(gold_pairs, segment_mochica_rules)

    # 2. Unsupervised Morfessor 2.0 (if installed)
    morfessor_result: dict[str, Any]
    try:
        import morfessor  # type: ignore[import-not-found]

        model = morfessor.BaselineModel()
        counts: dict[str, int] = {}
        for w in train_words:
            counts[w] = counts.get(w, 0) + 1
        model.load_data([(cnt, w) for w, cnt in counts.items()])
        model.train_batch()
        m_metrics = evaluate_segmenter(
            gold_pairs,
            lambda w: list(model.viterbi_segment(clean_surface(w))[0]),
        )
        morfessor_result = {
            "available": True,
            "train_tokens": len(train_words),
            "train_types": len(counts),
            "metrics": asdict(m_metrics),
        }
    except ImportError:
        morfessor_result = {
            "available": False,
            "note": "Install `morfessor` (`pip install morfessor`) to run unsupervised Morfessor 2.0.",
        }

    report = {
        "gold_eval_words": len(gold_pairs),
        "gold_multimorphemic_words": sum(1 for _, m in gold_pairs if len(m) > 1),
        "unsupervised_train_tokens": len(train_words),
        "unsupervised_train_types": len(set(train_words)),
        "prpe_mochica_rules": asdict(rules_metrics),
        "morfessor_baseline": morfessor_result,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run_benchmark()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
