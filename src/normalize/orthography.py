"""Multi-source historical orthography normalizer for Mochica / Muchik (ISO 639-3: omc).

Preserves the exact historical diplomatic form (`text_diplomatic` / `raw_form`) from
17th-century colonial Spanish sources (Oré 1607, Carrera 1644 / Altieri 1939),
19th-century German transcription (Middendorf 1892), and 20th-century phonetic notes
(Brüning) while producing a unified IPA/phonemic representation (`text_normalized`)
grounded in Salas (2002), Hovdhaugen (2004), and Cerrón-Palomino (1995).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "config" / "orthography_rules.json"

# Spanish/Latin colonial liturgical & doctrinal words (and roots) that must NOT
# undergo Mochica-specific bilabial fricative (f -> ɸ) or sibilant rules.
SPANISH_LATIN_EXACT: frozenset[str] = frozenset(
    {
        "fiesta",
        "fe",
        "confession",
        "confesar",
        "confessar",
        "confirmacion",
        "confirmaçion",
        "infierno",
        "ynfierno",
        "fortaleza",
        "sancta",
        "sancto",
        "sanctos",
        "sant",
        "san",
        "christo",
        "cristo",
        "iesu",
        "iesus",
        "dios",
        "yglesia",
        "iglesia",
        "padre",
        "madre",
        "espiritu",
        "spiritu",
        "virgen",
        "maria",
        "miguel",
        "archangel",
        "pedro",
        "pablo",
        "roma",
        "mundo",
        "demonio",
        "diablo",
        "carne",
        "matrimonio",
        "baptismo",
        "communion",
        "comulgar",
        "penitencia",
        "orden",
        "extrema",
        "uncion",
        "vnçion",
        "vncion",
        "virtudes",
        "pecados",
        "peccados",
        "capitales",
        "obras",
        "misericordia",
        "esperança",
        "esperanza",
        "charidad",
        "prudencia",
        "prudençia",
        "avaricia",
        "auaricia",
        "luxuria",
        "soveruia",
        "sobueruia",
        "pregunta",
        "respuesta",
        "domingo",
        "de",
        "la",
        "los",
        "las",
        "el",
        "y",
        "en",
        "por",
        "para",
        "con",
        "su",
        "del",
        "al",
        "p",
        "r",
    }
)
_SPANISH_F_STEMS: tuple[str, ...] = (
    "fiesta",
    "confess",
    "confes",
    "confirm",
    "infiern",
    "ynfiern",
    "fortalez",
)


@dataclass(frozen=True, slots=True)
class OrthographyRule:
    """Single ordered orthographic normalization rule with philological rationale."""

    pattern: re.Pattern[str]
    replacement: str
    note: str = ""


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """Dual representation preserving diplomatic text alongside unified IPA normalization."""

    text_diplomatic: str
    text_normalized: str
    system: str
    applied_rules: tuple[str, ...] = field(default_factory=tuple)


class MochicaOrthographyNormalizer:
    """Deterministic multi-source normalizer keeping diplomatic text intact."""

    def __init__(self, rules_path: Path = DEFAULT_RULES_PATH) -> None:
        raw = json.loads(rules_path.read_text(encoding="utf-8"))
        self._systems: dict[str, tuple[OrthographyRule, ...]] = {}
        for sys_key, sys_data in raw.get("systems", {}).items():
            compiled = tuple(
                OrthographyRule(
                    pattern=re.compile(r["pattern"], flags=re.IGNORECASE),
                    replacement=r["replace"],
                    note=r.get("note", ""),
                )
                for r in sys_data.get("rules", [])
            )
            self._systems[sys_key] = compiled

        # Alias Oré (1607) to colonial 17th-century Spanish conventions (Carrera 1644)
        if "carrera_1644" in self._systems and "ore_1607" not in self._systems:
            self._systems["ore_1607"] = self._systems["carrera_1644"]

    @property
    def available_systems(self) -> tuple[str, ...]:
        return tuple(sorted(self._systems))

    @staticmethod
    def clean_diplomatic(text: str) -> str:
        """Normalize Unicode (NFC) and collapse extraneous whitespace without altering graphemes."""
        nfc = unicodedata.normalize("NFC", text)
        return re.sub(r"\s+", " ", nfc).strip()

    def normalize_word(
        self,
        word_diplomatic: str,
        *,
        system: str = "carrera_1644",
    ) -> NormalizationResult:
        """Normalize a single historical Mochica word while preserving its diplomatic form."""
        if system not in self._systems:
            raise ValueError(
                f"Unknown orthography system '{system}'. Available: {', '.join(self.available_systems)}"
            )

        diplomatic = self.clean_diplomatic(word_diplomatic)
        current = diplomatic.casefold()
        applied: list[str] = []

        # Preserve unmodified Spanish/Latin liturgical & doctrinal tokens
        bare = re.sub(r"^[^\w]+|[^\w]+$", "", current, flags=re.UNICODE)
        if bare in SPANISH_LATIN_EXACT:
            return NormalizationResult(
                text_diplomatic=diplomatic,
                text_normalized=current,
                system=system,
                applied_rules=(),
            )

        skip_f_rule = any(bare.startswith(stem) for stem in _SPANISH_F_STEMS)

        for rule in self._systems[system]:
            if skip_f_rule and rule.pattern.pattern == "f" and rule.replacement == "ɸ":
                continue
            updated = rule.pattern.sub(rule.replacement, current)
            if updated != current:
                applied.append(rule.pattern.pattern)
                current = updated

        return NormalizationResult(
            text_diplomatic=diplomatic,
            text_normalized=current,
            system=system,
            applied_rules=tuple(applied),
        )

    def normalize_sentence(
        self,
        sentence_diplomatic: str,
        *,
        system: str = "carrera_1644",
    ) -> NormalizationResult:
        """Normalize each whitespace-delimited token in a sentence while preserving diplomatic text."""
        diplomatic = self.clean_diplomatic(sentence_diplomatic)
        tokens = diplomatic.split()
        norm_tokens: list[str] = []
        all_rules: list[str] = []

        for tok in tokens:
            res = self.normalize_word(tok, system=system)
            norm_tokens.append(res.text_normalized)
            for rule_name in res.applied_rules:
                if rule_name not in all_rules:
                    all_rules.append(rule_name)

        return NormalizationResult(
            text_diplomatic=diplomatic,
            text_normalized=" ".join(norm_tokens),
            system=system,
            applied_rules=tuple(all_rules),
        )
