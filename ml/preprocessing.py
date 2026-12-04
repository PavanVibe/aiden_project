"""Text normalization, synonym resolution, and vectorization for symptom inputs."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np

# Maps common patient phrases and clinical aliases to canonical dataset tokens.
SYMPTOM_SYNONYMS: dict[str, str] = {
    "high temperature": "fever",
    "elevated temperature": "fever",
    "feverish": "fever",
    "pyrexia": "fever",
    "stuffy nose": "nasal congestion",
    "blocked nose": "nasal congestion",
    "stuffed nose": "nasal congestion",
    "congestion": "nasal congestion",
    "sinus congestion": "nasal congestion",
    "rhinorrhea": "runny nose",
    "dripping nose": "runny nose",
    "scratchy throat": "sore throat",
    "throat pain": "sore throat",
    "painful throat": "sore throat",
    "hurts to swallow": "painful swallowing",
    "trouble swallowing": "difficulty swallowing",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "exhausted": "fatigue",
    "exhaustion": "fatigue",
    "lethargy": "fatigue",
    "throwing up": "vomiting",
    "puking": "vomiting",
    "emesis": "vomiting",
    "queasy": "nausea",
    "upset stomach": "nausea",
    "sick to stomach": "nausea",
    "stomach ache": "abdominal pain",
    "stomach pain": "abdominal pain",
    "belly pain": "abdominal pain",
    "tummy ache": "abdominal pain",
    "abdominal cramps": "stomach cramps",
    "cramps": "stomach cramps",
    "loose stools": "diarrhea",
    "watery stools": "diarrhea",
    "short of breath": "shortness of breath",
    "breathless": "shortness of breath",
    "trouble breathing": "difficulty breathing",
    "hard to breathe": "difficulty breathing",
    "tight chest": "chest tightness",
    "chest pain": "chest discomfort",
    "light sensitivity": "sensitivity to light",
    "sensitive to light": "sensitivity to light",
    "photophobia": "sensitivity to light",
    "sound sensitivity": "sensitivity to sound",
    "sensitive to sound": "sensitivity to sound",
    "noise sensitivity": "sensitivity to sound",
    "painful urination": "burning urination",
    "hurts to pee": "burning urination",
    "burning when peeing": "burning urination",
    "peeing often": "frequent urination",
    "urinating frequently": "frequent urination",
    "acid reflux": "heartburn",
    "reflux": "heartburn",
    "indigestion": "heartburn",
    "very thirsty": "excessive thirst",
    "thirsty": "excessive thirst",
    "thirst": "excessive thirst",
    "dizzy": "dizziness",
    "vertigo": "dizziness",
    "lightheaded": "lightheadedness",
    "cant smell": "loss of smell",
    "can't smell": "loss of smell",
    "anosmia": "loss of smell",
    "cant taste": "loss of taste",
    "can't taste": "loss of taste",
    "ageusia": "loss of taste",
    "body ache": "body aches",
    "muscle ache": "body aches",
    "muscle aches": "body aches",
    "achy": "body aches",
    "coughing": "cough",
    "sneeze": "sneezing",
    "headaches": "headache",
    "head pain": "headache",
    "pounding headache": "throbbing headache",
    "swollen glands": "swollen lymph nodes",
    "phlegm": "mucus production",
    "mucus": "mucus production",
    "blurry vision": "blurred vision",
    "stiff neck": "neck stiffness",
    "wheeze": "wheezing",
    "chilly": "chills",
    "shivering": "chills",
}

_STOPWORDS = frozenset(
    {
        "i",
        "have",
        "having",
        "has",
        "feel",
        "feeling",
        "am",
        "is",
        "are",
        "been",
        "a",
        "an",
        "the",
        "with",
        "and",
        "or",
        "of",
        "my",
        "me",
        "very",
        "really",
        "some",
        "mild",
        "severe",
        "lot",
        "lots",
        "for",
        "days",
        "day",
        "since",
        "today",
        "yesterday",
        "experiencing",
        "symptoms",
        "symptom",
    }
)


def normalize_text(text: str) -> str:
    """Lowercase text and normalize punctuation/whitespace for symptom matching."""
    cleaned = text.lower().strip()
    cleaned = re.sub(r"[^a-z0-9\s\-']", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _deduplicate_preserving_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def extract_symptoms(
    raw_input: str | Iterable[str],
    vocabulary: Iterable[str],
) -> tuple[list[str], list[str]]:
    """
    Parse free-text or list symptom input into canonical vocabulary tokens.

    Args:
        raw_input: Comma/newline-separated symptom string, natural sentence, or list of strings.
        vocabulary: Canonical symptom tokens known to the trained classifier.

    Returns:
        A tuple of (matched_symptoms, unrecognized_segments).
    """
    vocab_set = set(vocabulary)
    if not vocab_set:
        return [], []

    if isinstance(raw_input, str):
        segments = [seg.strip() for seg in re.split(r"[,;\n]+", raw_input) if seg.strip()]
    else:
        segments = [str(seg).strip() for seg in raw_input if str(seg).strip()]

    if not segments:
        return [], []

    # Build lookup combining canonical terms and synonyms, longest phrases first so
    # multi-word phrases (e.g. "throbbing headache") match before single words ("headache").
    phrase_map: dict[str, str] = {term: term for term in vocab_set}
    for alias, canonical in SYMPTOM_SYNONYMS.items():
        if canonical in vocab_set:
            phrase_map[alias] = canonical

    sorted_phrases = sorted(phrase_map.keys(), key=len, reverse=True)

    matched: list[str] = []
    unrecognized: list[str] = []

    for segment in segments:
        norm_seg = normalize_text(segment)
        if not norm_seg:
            continue

        # Direct exact match on full segment
        if norm_seg in phrase_map:
            matched.append(phrase_map[norm_seg])
            continue

        # Phrase scan within the segment (handles sentences like "I have fever and dry cough")
        remaining = f" {norm_seg} "
        seg_matches: list[str] = []
        for phrase in sorted_phrases:
            pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
            if re.search(pattern, remaining):
                seg_matches.append(phrase_map[phrase])
                remaining = re.sub(pattern, " ", remaining)

        if seg_matches:
            matched.extend(seg_matches)
            # Check if leftover non-stopword tokens exist only for diagnostics
            leftover = [
                tok
                for tok in remaining.split()
                if tok not in _STOPWORDS and len(tok) > 1
            ]
            if leftover and not seg_matches:
                unrecognized.append(segment)
        else:
            unrecognized.append(segment)

    return _deduplicate_preserving_order(matched), unrecognized


class SymptomVectorizer:
    """Binary / weighted bag-of-symptoms vectorizer with IDF weighting."""

    def __init__(self, vocabulary: list[str] | None = None, idf: list[float] | None = None):
        self.vocabulary: list[str] = vocabulary or []
        self.token_to_index: dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.vocabulary)
        }
        self.idf: np.ndarray = np.array(idf, dtype=np.float64) if idf is not None else np.array([])

    def fit(self, samples: list[list[str]]) -> "SymptomVectorizer":
        """Learn sorted symptom vocabulary and smooth IDF weights from training samples."""
        vocab = sorted({normalize_text(sym) for sample in samples for sym in sample if normalize_text(sym)})
        self.vocabulary = vocab
        self.token_to_index = {tok: idx for idx, tok in enumerate(vocab)}

        n_docs = len(samples)
        df = np.zeros(len(vocab), dtype=np.float64)
        for sample in samples:
            unique_tokens = {normalize_text(s) for s in sample}
            for tok in unique_tokens:
                if tok in self.token_to_index:
                    df[self.token_to_index[tok]] += 1.0

        # Smooth IDF downweights very common symptoms (e.g., fatigue) relative to specific ones.
        self.idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        return self

    def transform(self, samples: list[list[str]]) -> np.ndarray:
        """Convert symptom token lists into an (N, V) TF-IDF feature matrix."""
        if not self.vocabulary:
            raise ValueError("SymptomVectorizer must be fitted before transform().")

        matrix = np.zeros((len(samples), len(self.vocabulary)), dtype=np.float64)
        for row_idx, sample in enumerate(samples):
            for raw_sym in sample:
                norm_sym = normalize_text(raw_sym)
                col_idx = self.token_to_index.get(norm_sym)
                if col_idx is not None:
                    matrix[row_idx, col_idx] += 1.0

        if self.idf.size == len(self.vocabulary):
            matrix = matrix * self.idf
        return matrix

    def to_dict(self) -> dict:
        """Serialize vectorizer state to JSON-compatible dict."""
        return {
            "vocabulary": self.vocabulary,
            "idf": self.idf.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SymptomVectorizer":
        """Restore vectorizer from serialized dict."""
        return cls(
            vocabulary=list(data["vocabulary"]),
            idf=list(data["idf"]),
        )
