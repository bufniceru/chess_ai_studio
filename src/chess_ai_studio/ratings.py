"""Protocol-conditional strength estimates. Observations are opening pairs."""

import math
from collections import Counter
from collections.abc import Sequence
from statistics import fmean

from .persistence import Row


def expected(a: float, b: float) -> float:
    x = (b - a) * math.log(10) / 400
    return 1 / (1 + math.exp(min(700, x)))


def update(a: float, b: float, score: float, k: float = 20) -> float:
    return a + k * (score - expected(a, b))


def performance(refs: Sequence[int], p: float) -> float | None:
    if not refs or not 0 < p < 1:
        return None
    if len(set(refs)) == 1:
        return refs[0] + 400 * math.log10(p / (1 - p))
    counts = Counter(refs)
    low, high = min(refs) - 10000.0, max(refs) + 10000.0
    for _ in range(64):
        mid = (low + high) / 2
        if sum(n * expected(mid, ref) for ref, n in counts.items()) < p * len(refs):
            low = mid
        else:
            high = mid
    return (low + high) / 2


def interval(score: float, pairs: int) -> tuple[float, float]:
    if pairs <= 0:
        raise ValueError("No complete opening pairs")
    epsilon = math.sqrt(math.log(40) / (2 * pairs))
    return max(0.0, score - epsilon), min(1.0, score + epsilon)


def promote(score: float, pairs: int) -> bool:
    # Two predeclared one-sided looks, each at alpha = 0.025.
    return pairs in (50, 100) and interval(score, pairs)[0] > 0.5


def glicko2(
    results: Sequence[tuple[float, float, float]],
    r: float = 1500,
    rd: float = 350,
    volatility: float = 0.06,
    tau: float = 0.5,
) -> tuple[float, float, float]:
    """One rating period using Glickman's volatility iteration."""
    scale = 173.7178
    mu, phi = (r - 1500) / scale, rd / scale
    precision = gradient = 0.0
    for rating, deviation, score in results:
        g = 1 / math.sqrt(1 + 3 * (deviation / scale) ** 2 / math.pi**2)
        e = 1 / (1 + math.exp(g * ((rating - 1500) / scale - mu)))
        precision += g * g * e * (1 - e)
        gradient += g * (score - e)
    if not results:
        return r, math.hypot(phi, volatility) * scale, volatility
    v = 1 / precision
    delta = v * gradient
    a = math.log(volatility**2)

    def f(x: float) -> float:
        y = math.exp(x)
        return y * (delta**2 - phi**2 - v - y) / (2 * (phi**2 + v + y) ** 2) - (x - a) / tau**2

    left = a
    if delta**2 > phi**2 + v:
        right = math.log(delta**2 - phi**2 - v)
    else:
        right = a - tau
        while f(right) < 0:
            right -= tau
    for _ in range(100):
        mid = (left + right) / 2
        if f(mid) * f(left) > 0:
            left = mid
        else:
            right = mid
    sigma = math.exp(left / 2)
    new_phi = 1 / math.sqrt(1 / (phi**2 + sigma**2) + precision)
    return 1500 + scale * (mu + new_phi**2 * gradient), scale * new_phi, sigma


def summary(rows: list[Row], rated: bool, k: float = 20, include_glicko: bool = False) -> Row:
    if not rows or len(rows) % 2:
        raise ValueError("Ratings require complete paired results")
    scores = [r["score"] for r in rows]
    refs = [int(r["opponent"]) for r in rows] if rated else []
    score = fmean(scores)
    low, high = interval(score, len(rows) // 2)
    details: Row = {"pairs": len(rows) // 2, "score_low": low, "score_high": high, "opponents": {}}
    for ref in dict.fromkeys(r["opponent"] for r in rows):
        values = [r["score"] for r in rows if r["opponent"] == ref]
        details["opponents"][ref] = [values.count(1), values.count(0.5), values.count(0)]
    if refs:
        sequential = fmean(refs)
        for ref, s in zip(refs, scores, strict=True):
            sequential = update(sequential, ref, s, k)
        details["sequential"] = sequential
        if include_glicko:
            details["glicko2"] = glicko2(
                [(ref, 0.0, s) for ref, s in zip(refs, scores, strict=True)]
            )
    return dict(
        wins=scores.count(1),
        draws=scores.count(0.5),
        losses=scores.count(0),
        score=score,
        elo=performance(refs, score),
        low=performance(refs, low),
        high=performance(refs, high),
        details=details,
    )
