from __future__ import annotations

import re
from typing import Iterable

import numpy as np

SYMPTOM_SYNONYMS: dict[str, str] = {
    "fever": "high fever",
    "high temperature": "high fever",
    "elevated temperature": "high fever",
    "feverish": "high fever",
    "pyrexia": "high fever",
    "low-grade fever": "mild fever",
    "stuffy nose": "congestion",
    "blocked nose": "congestion",
    "stuffed nose": "congestion",
    "nasal congestion": "congestion",
    "sinus congestion": "congestion",
    "rhinorrhea": "runny nose",
    "dripping nose": "runny nose",
    "sore throat": "throat irritation",
    "severe sore throat": "throat irritation",
    "scratchy throat": "throat irritation",
    "throat pain": "throat irritation",
    "painful throat": "throat irritation",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "exhausted": "fatigue",
    "exhaustion": "fatigue",
    "throwing up": "vomiting",
    "puking": "vomiting",
    "emesis": "vomiting",
    "queasy": "nausea",
    "upset stomach": "nausea",
    "sick to stomach": "nausea",
    "stomach ache": "stomach pain",
    "tummy ache": "stomach pain",
    "abdominal cramps": "abdominal pain",
    "diarrhea": "diarrhoea",
    "loose stools": "diarrhoea",
    "watery stools": "diarrhoea",
    "shortness of breath": "breathlessness",
    "short of breath": "breathlessness",
    "breathless": "breathlessness",
    "trouble breathing": "breathlessness",
    "hard to breathe": "breathlessness",
    "difficulty breathing": "breathlessness",
    "wheezing": "breathlessness",
    "wheeze": "breathlessness",
    "tight chest": "chest pain",
    "chest tightness": "chest pain",
    "chest discomfort": "chest pain",
    "light sensitivity": "visual disturbances",
    "sensitive to light": "visual disturbances",
    "sensitivity to light": "visual disturbances",
    "photophobia": "visual disturbances",
    "blurred vision": "blurred and distorted vision",
    "blurry vision": "blurred and distorted vision",
    "burning urination": "burning micturition",
    "painful urination": "burning micturition",
    "hurts to pee": "burning micturition",
    "burning when peeing": "burning micturition",
    "frequent urination": "continuous feel of urine",
    "peeing often": "continuous feel of urine",
    "urinating frequently": "continuous feel of urine",
    "heartburn": "acidity",
    "acid reflux": "acidity",
    "acid regurgitation": "acidity",
    "reflux": "acidity",
    "dizzy": "dizziness",
    "vertigo": "spinning movements",
    "lightheaded": "loss of balance",
    "lightheadedness": "loss of balance",
    "cant smell": "loss of smell",
    "can't smell": "loss of smell",
    "anosmia": "loss of smell",
    "body ache": "muscle pain",
    "body aches": "muscle pain",
    "muscle ache": "muscle pain",
    "muscle aches": "muscle pain",
    "achy": "muscle pain",
    "coughing": "cough",
    "dry cough": "cough",
    "mild cough": "cough",
    "persistent cough": "cough",
    "sneezing": "continuous sneezing",
    "sneeze": "continuous sneezing",
    "headaches": "headache",
    "head pain": "headache",
    "throbbing headache": "headache",
    "pounding headache": "headache",
    "swollen glands": "swelled lymph nodes",
    "swollen lymph nodes": "swelled lymph nodes",
    "mucus": "phlegm",
    "mucus production": "phlegm",
    "neck stiffness": "stiff neck",
    "chilly": "chills",
    "watery eyes": "watering from eyes",
    "itchy eyes": "watering from eyes",
    "rash": "skin rash",
    "itchy": "itching",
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
    cleaned = text.lower().replace("_", " ").strip()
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
    vocab_set = set(vocabulary)
    if not vocab_set:
        return [], []

    if isinstance(raw_input, str):
        segments = [seg.strip() for seg in re.split(r"[,;\n]+", raw_input) if seg.strip()]
    else:
        segments = [str(seg).strip() for seg in raw_input if str(seg).strip()]

    if not segments:
        return [], []

    # Sort longest phrases first so multi-word symptoms match before single words.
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

        if norm_seg in phrase_map:
            matched.append(phrase_map[norm_seg])
            continue

        remaining = f" {norm_seg} "
        seg_matches: list[str] = []
        for phrase in sorted_phrases:
            pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
            if re.search(pattern, remaining):
                seg_matches.append(phrase_map[phrase])
                remaining = re.sub(pattern, " ", remaining)

        if seg_matches:
            matched.extend(seg_matches)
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
    def __init__(self, vocabulary: list[str] | None = None, idf: list[float] | None = None):
        self.vocabulary: list[str] = vocabulary or []
        self.token_to_index: dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.vocabulary)
        }
        self.idf: np.ndarray = np.array(idf, dtype=np.float64) if idf is not None else np.array([])

    def fit(self, samples: list[list[str]]) -> "SymptomVectorizer":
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

        # Smooth IDF downweights common symptoms relative to specific ones.
        self.idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        return self

    def transform(self, samples: list[list[str]]) -> np.ndarray:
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
        return {
            "vocabulary": self.vocabulary,
            "idf": self.idf.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SymptomVectorizer":
        return cls(
            vocabulary=list(data["vocabulary"]),
            idf=list(data["idf"]),
        )
