from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from modules.processing.text_ko import (
    ProcessedReview,
    Review,
    process_reviews,
    review_quality_score,
    simple_sentiment_score,
)


@dataclass(frozen=True)
class SuspicionSignals:
    suspicious_5star_ratio: float  # [0,1]
    low_rating_ratio: float  # [0,1] ratings <=2
    generic_short_5star_ratio: float  # [0,1]
    spam_like_ratio: float  # [0,1]


@dataclass(frozen=True)
class RestaurantScore:
    avg_rating: float  # [1,5] (fallback 0)
    weighted_rating: float  # [0,5]
    sentiment: float  # [-1,1]
    review_quality: float  # [0,1]
    trust: float  # [0,1]
    score: float  # [0,100] (맛집 점수)
    signals: SuspicionSignals


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _bayesian_weighted_rating(avg: float, n: int, *, m: float = 4.0, c: int = 10) -> float:
    """
    Bayesian average: (n/(n+c))*avg + (c/(n+c))*m
    - m: global mean prior
    - c: prior strength
    """
    if n <= 0:
        return 0.0
    return (n / (n + c)) * avg + (c / (n + c)) * m


def compute_signals(reviews: list[ProcessedReview]) -> SuspicionSignals:
    n = len(reviews)
    if n == 0:
        return SuspicionSignals(0.0, 0.0, 0.0, 0.0)

    five = 0
    low = 0
    generic5 = 0
    spam = 0
    rated = 0
    for r in reviews:
        if r.rating is not None:
            rated += 1
            if r.rating >= 4.9:
                five += 1
            if r.rating <= 2.0:
                low += 1
        if r.is_generic_short_5star:
            generic5 += 1
        if r.is_spam_like:
            spam += 1

    denom = max(1, rated)
    return SuspicionSignals(
        suspicious_5star_ratio=five / denom,
        low_rating_ratio=low / denom,
        generic_short_5star_ratio=generic5 / max(1, n),
        spam_like_ratio=spam / max(1, n),
    )


def trust_score(signals: SuspicionSignals, review_count: int) -> float:
    """
    Trust score [0,1]. Penalize suspicious 5-star patterns and excessive low ratings.
    Also give slight boost when review_count is reasonable.
    """
    t = 1.0

    # suspicious perfect ratings
    if signals.suspicious_5star_ratio >= 0.75 and review_count >= 8:
        t -= 0.25
    if signals.generic_short_5star_ratio >= 0.35 and review_count >= 8:
        t -= 0.20

    # too many low ratings reduces trust in "맛집"ness (not review honesty)
    if signals.low_rating_ratio >= 0.35 and review_count >= 8:
        t -= 0.20

    # spam-like ratio is a direct trust hit
    t -= 0.35 * _clamp(signals.spam_like_ratio, 0.0, 1.0)

    # small-sample uncertainty
    if review_count < 5:
        t *= 0.85
    elif review_count >= 20:
        t *= 1.05

    return _clamp(t, 0.0, 1.0)


def score_restaurant(
    *,
    reviews: list[Review],
    fallback_avg_rating: Optional[float] = None,
    weights: tuple[float, float, float] = (0.4, 0.3, 0.3),
) -> RestaurantScore:
    """
    맛집 점수 = weighted_rating*0.4 + sentiment*0.3 + review_quality*0.3
    Then apply penalties and scale to [0,100].
    """
    wr, ws, wq = weights
    if abs((wr + ws + wq) - 1.0) > 1e-6:
        raise ValueError("weights must sum to 1.0")

    processed = process_reviews(reviews)
    rated = [r for r in processed if r.rating is not None]
    n_rated = len(rated)

    if n_rated > 0:
        avg = sum(float(r.rating) for r in rated) / n_rated
    else:
        avg = float(fallback_avg_rating or 0.0)

    weighted = _bayesian_weighted_rating(avg, n_rated)
    sentiment = simple_sentiment_score(t for r in processed for t in r.tokens)

    if processed:
        quality = sum(review_quality_score(r) for r in processed) / len(processed)
    else:
        quality = 0.0

    signals = compute_signals(processed)
    trust = trust_score(signals, len(processed))

    # Core score components normalized to 0..1
    rating01 = _clamp(weighted / 5.0, 0.0, 1.0)
    sent01 = (sentiment + 1.0) / 2.0
    qual01 = _clamp(quality, 0.0, 1.0)

    base01 = wr * rating01 + ws * sent01 + wq * qual01

    # penalties (multiplicative) for suspicious patterns and excessive low ratings
    penalty = 1.0
    if signals.suspicious_5star_ratio >= 0.80 and len(processed) >= 10:
        penalty *= 0.88
    if signals.generic_short_5star_ratio >= 0.40 and len(processed) >= 10:
        penalty *= 0.90
    if signals.low_rating_ratio >= 0.40 and len(processed) >= 10:
        penalty *= 0.90

    final01 = _clamp(base01 * penalty * (0.75 + 0.25 * trust), 0.0, 1.0)
    score100 = round(final01 * 100.0, 2)

    return RestaurantScore(
        avg_rating=round(avg, 3) if avg else 0.0,
        weighted_rating=round(weighted, 3) if weighted else 0.0,
        sentiment=round(sentiment, 3),
        review_quality=round(quality, 3),
        trust=round(trust, 3),
        score=score100,
        signals=signals,
    )

