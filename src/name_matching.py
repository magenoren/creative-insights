"""
Match source-app names reported by ad networks to Sensor Tower app names.

Strategy: try cheap, certain matches first, and only fall back to fuzzy
matching for what is left. Every match records HOW it was made, so the
quality of each tier can be measured and reported.

Tiers:
    1. exact              identical strings
    2. normalized         same after lowercasing, removing ™/®, punctuation,
                          store subtitles ("Title: Subtitle") and spaces
    3. fuzzy              swapped-letter typo ('Hloe Sort' -> 'Hole Sort'), close
                          spelling AND clearly better than the runner-up
    -> needs_review       close spelling but a different letter ('Ball Hit' vs
                          'Ball Fit'): could be a typo OR a different app, so not
                          auto-matched
    -> ambiguous          close to more than one candidate: not matched, needs review
    -> unmatched          nothing close enough
"""

import re
import unicodedata
from dataclasses import dataclass

import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import DamerauLevenshtein

_TRADEMARKS = re.compile(r"[™®©]")
_SUBTITLE = re.compile(r"\s*:\s*|\s+-\s+")       # "Title: Sub" or "Title - Sub"
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_VERSION = re.compile(r"\d+d?")                    # "2", "3d" ...


@dataclass
class MatchConfig:
    min_similarity: float = 0.85   # Damerau-Levenshtein similarity, 0..1
    min_margin: float = 0.05       # best must beat runner-up by this much


# ---------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------
def normalize(name: str) -> str:
    """'Gem Crush™: Match 3 Puzzle' -> 'gem crush match 3 puzzle'"""
    s = unicodedata.normalize("NFKC", str(name))
    s = _TRADEMARKS.sub("", s).lower()
    return _NON_ALNUM.sub(" ", s).strip()


def base_title(name: str) -> str:
    """Drop the store subtitle: 'Gem Crush: Match 3 Puzzle' -> 'gem crush'"""
    return normalize(_SUBTITLE.split(_TRADEMARKS.sub("", str(name)))[0])


def compact(name: str) -> str:
    """Base title without spaces: 'Gem Crush' -> 'gemcrush' (handles 'GemCrush')."""
    return base_title(name).replace(" ", "")


def versions(compact_name: str) -> set:
    return set(_VERSION.findall(compact_name))


def is_edition_of(a: str, b: str) -> bool:
    """True if one compact name is the other plus extra characters at the end,
    e.g. 'stackdash' vs 'stackdashpro': a different edition, not a typo."""
    return a != b and (a.startswith(b) or b.startswith(a))


# ---------------------------------------------------------------------
# Matcher
# ---------------------------------------------------------------------
class AppNameMatcher:
    def __init__(self, st_names: pd.Series, config: MatchConfig | None = None):
        self.config = config or MatchConfig()
        self.st_names = st_names.dropna().astype(str).unique().tolist()
        self.exact = set(self.st_names)

        # compact key -> list of Sensor Tower names (a list, to detect collisions)
        self.by_compact: dict[str, list[str]] = {}
        for n in self.st_names:
            self.by_compact.setdefault(compact(n), []).append(n)
        self.compact_keys = list(self.by_compact)

    def match(self, name: str) -> dict:
        """Return a dict describing the match decision for one network name."""
        result = {"source_app": name, "st_app_name": None, "method": "unmatched",
                  "best_candidate": None, "similarity": None,
                  "runner_up": None, "runner_up_similarity": None}

        # 1. exact
        if name in self.exact:
            return {**result, "st_app_name": name, "method": "exact", "similarity": 1.0}

        # 2. normalized (case, ™, punctuation, subtitle, spacing)
        key = compact(name)
        hits = self.by_compact.get(key, [])
        if len(hits) == 1:
            return {**result, "st_app_name": hits[0], "method": "normalized", "similarity": 1.0}
        if len(hits) > 1:
            return {**result, "method": "ambiguous", "runner_up": " | ".join(hits)}

        # 3. fuzzy, with two guards against matching a *different* app:
        #    - version numbers must agree ('Gem Crush' must not match 'Gem Crush 2')
        #    - no edition matches ('Stack Dash' must not match 'Stack Dash Pro')
        candidates = [
            (cand, score)
            for cand, score, _ in process.extract(
                key, self.compact_keys,
                scorer=DamerauLevenshtein.normalized_similarity, limit=5)
            if versions(cand) == versions(key) and not is_edition_of(cand, key)
        ]
        if not candidates:
            return result

        best_key, best = candidates[0]
        second_key, second = candidates[1] if len(candidates) > 1 else (None, 0.0)
        result.update(best_candidate=self.by_compact[best_key][0],
                      similarity=round(best, 3),
                      runner_up=self.by_compact[second_key][0] if second_key else None,
                      runner_up_similarity=round(second, 3) if second_key else None)

        if best < self.config.min_similarity:
            return result
        if best - second < self.config.min_margin:
            return {**result, "method": "ambiguous"}
        # Same letters in a different order = a typing slip, almost never another
        # real title. A changed letter often IS another title, so a human (or,
        # later, the agent) should decide.
        if sorted(best_key) != sorted(key):
            return {**result, "method": "needs_review"}
        return {**result, "st_app_name": self.by_compact[best_key][0], "method": "fuzzy"}
