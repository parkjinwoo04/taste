from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Optional

try:
    from kiwipiepy import Kiwi
except Exception:  # pragma: no cover
    Kiwi = None  # type: ignore


_RE_WHITESPACE = re.compile(r"\s+")
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_EMAIL = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
_RE_PHONE = re.compile(r"\b01[016789]-?\d{3,4}-?\d{4}\b")
_RE_REPEAT_CHAR = re.compile(r"(.)\1{4,}")
_RE_ONLY_PUNCT = re.compile(r"^[\W_]+$", re.UNICODE)

# Rough emoji ranges + common pictographs; heuristic for "excessive emojis".
_RE_EMOJI = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U0001F1E6-\U0001F1FF]",
    flags=re.UNICODE,
)


DEFAULT_KEYWORDS = {
    "혼밥": [r"\b혼밥\b", r"혼자", r"1인", r"바자리", r"카운터"],
    "주차장": [r"주차", r"주차장", r"발렛", r"parking"],
    "데이트": [r"\b데이트\b", r"분위기", r"조용", r"기념일", r"커플"],
    "가성비": [r"가성비", r"가격", r"저렴", r"양 많", r"푸짐"],
    "아이동반": [r"아이", r"아기", r"유아", r"가족", r"키즈"],
}


POS_WORDS = {
    "맛있",
    "존맛",
    "훌륭",
    "최고",
    "만족",
    "친절",
    "깔끔",
    "추천",
    "재방문",
    "가성비",
    "좋",
    "대박",
}

NEG_WORDS = {
    "별로",
    "최악",
    "불친절",
    "비싸",
    "냄새",
    "실망",
    "짜",
    "싱겁",
    "늦",
    "기다리",
    "불편",
    "위생",
    "더럽",
}


GENERIC_5STAR_SHORT = {
    "맛있어요",
    "맛있습니다",
    "좋아요",
    "최고에요",
    "최고입니다",
    "추천합니다",
    "굿",
    "굳",
    "good",
    "nice",
}


@dataclass(frozen=True)
class Review:
    text: str
    rating: Optional[float] = None  # 1~5


@dataclass(frozen=True)
class ProcessedReview:
    original_text: str
    clean_text: str
    tokens: list[str]
    rating: Optional[float]
    emoji_count: int
    is_spam_like: bool
    is_generic_short_5star: bool


def _safe_len(s: str) -> int:
    return len(s.strip())


def clean_korean_text(text: str) -> str:
    t = text or ""
    t = _RE_URL.sub(" ", t)
    t = _RE_EMAIL.sub(" ", t)
    t = _RE_PHONE.sub(" ", t)
    t = t.replace("\u200b", " ")
    t = _RE_WHITESPACE.sub(" ", t).strip()
    return t


def emoji_count(text: str) -> int:
    if not text:
        return 0
    return len(_RE_EMOJI.findall(text))


def is_spam_like(text: str) -> bool:
    """
    Heuristic spam-like patterns:
    - too many repeated chars
    - mostly punctuation
    - excessive emojis
    - extremely short
    """
    t = (text or "").strip()
    if not t:
        return True
    if _safe_len(t) <= 2:
        return True
    if _RE_ONLY_PUNCT.match(t):
        return True
    if _RE_REPEAT_CHAR.search(t):
        return True
    if emoji_count(t) >= 8:
        return True
    return False


def _get_tokenizer() -> Optional[object]:
    if Kiwi is None:
        return None
    return Kiwi()


def tokenize(text: str, *, min_len: int = 2) -> list[str]:
    t = clean_korean_text(text)
    if not t:
        return []

    kiwi = _get_tokenizer()
    if kiwi is None:
        # Fallback: extract Hangul/alpha/digit chunks.
        chunks = re.findall(r"[가-힣A-Za-z0-9]+", t)
        return [c.lower() for c in chunks if len(c) >= min_len]

    tokens: list[str] = []
    for tok in kiwi.tokenize(t):
        # Keep nouns/verbs/adjectives-ish; Kiwi tags vary, so be permissive.
        if tok.form and len(tok.form) >= min_len:
            tokens.append(tok.form.lower())
    return tokens


def simple_sentiment_score(tokens: Iterable[str]) -> float:
    """
    Lightweight lexicon sentiment: returns [-1, 1].
    """
    pos = 0
    neg = 0
    for t in tokens:
        for w in POS_WORDS:
            if w in t:
                pos += 1
                break
        for w in NEG_WORDS:
            if w in t:
                neg += 1
                break

    total = pos + neg
    if total == 0:
        return 0.0
    raw = (pos - neg) / total
    return max(-1.0, min(1.0, raw))


def keyword_matches(text: str, keywords: dict[str, list[str]] = DEFAULT_KEYWORDS) -> dict[str, int]:
    t = clean_korean_text(text).lower()
    out: dict[str, int] = {}
    for k, pats in keywords.items():
        c = 0
        for p in pats:
            try:
                if re.search(p, t, flags=re.IGNORECASE):
                    c += 1
            except re.error:
                if p.lower() in t:
                    c += 1
        if c:
            out[k] = c
    return out


def is_generic_short_5star(review_text: str, rating: Optional[float]) -> bool:
    if rating is None:
        return False
    if rating < 4.9:
        return False
    t = clean_korean_text(review_text).lower()
    if _safe_len(t) <= 12 and (t in GENERIC_5STAR_SHORT):
        return True
    # Generic + very short (no meaningful tokens)
    toks = tokenize(t)
    if _safe_len(t) <= 10 and len(toks) <= 2:
        return True
    return False


def process_reviews(reviews: list[Review]) -> list[ProcessedReview]:
    processed: list[ProcessedReview] = []
    for r in reviews:
        original = r.text or ""
        clean = clean_korean_text(original)
        toks = tokenize(clean)
        ec = emoji_count(original)
        spam = is_spam_like(clean)
        generic5 = is_generic_short_5star(clean, r.rating)
        processed.append(
            ProcessedReview(
                original_text=original,
                clean_text=clean,
                tokens=toks,
                rating=r.rating,
                emoji_count=ec,
                is_spam_like=spam,
                is_generic_short_5star=generic5,
            )
        )
    return processed


def review_quality_score(pr: ProcessedReview) -> float:
    """
    Returns [0, 1]. Longer, non-spam, token-rich reviews score higher.
    """
    if not pr.clean_text:
        return 0.0
    if pr.is_spam_like:
        return 0.05

    length = _safe_len(pr.clean_text)
    tok_n = len(pr.tokens)

    # saturating curves
    length_component = 1.0 - math.exp(-length / 80.0)  # ~0.63 at 80 chars
    token_component = 1.0 - math.exp(-tok_n / 20.0)
    base = 0.55 * length_component + 0.45 * token_component

    if pr.is_generic_short_5star:
        base *= 0.6
    return max(0.0, min(1.0, base))

