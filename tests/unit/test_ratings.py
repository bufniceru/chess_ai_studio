import pytest

from chess_ai_studio.config import Benchmark, TrainConfig
from chess_ai_studio.evaluation import levels, opening
from chess_ai_studio.ratings import (
    expected,
    glicko2,
    interval,
    performance,
    promote,
    summary,
    update,
)


def test_equations() -> None:
    assert expected(10, 10) == 0.5
    assert expected(0, 400) == pytest.approx(1 / 11)
    assert update(1500, 1500, 1, k=32) == 1516
    assert update(1500, 1500, 0.5) == 1500
    assert performance([1800], 0.5) == 1800
    assert performance([1800], 10 / 11) == pytest.approx(2200)
    assert performance([1000, 2000], 0.5) == pytest.approx(1500)
    refs = [1200, 1200, 1500, 2200]
    assert performance(refs, sum(expected(1600, r) for r in refs) / 4) == pytest.approx(1600)


@pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
def test_extremes(score: float) -> None:
    rows = [dict(score=score, opponent="1800") for _ in range(100)]
    r = summary(rows, True)
    if score == 0.5:
        assert r["draws"] == 100 and r["low"] < 1800 < r["high"]
    else:
        assert r["elo"] is None
        assert (r["low"] is None) == (score == 0)
        assert (r["high"] is None) == (score == 1)
    assert summary(rows, False)["elo"] is None


def test_pair_intervals_promotion_and_glicko() -> None:
    assert interval(0.5, 100)[0] > interval(0.5, 50)[0]
    assert not promote(1, 1) and not promote(0.55, 50) and promote(0.8, 50)
    assert not promote(0.61, 100)
    rating, rd, sigma = glicko2([(1400, 30, 1), (1550, 100, 0), (1700, 300, 0)], 1500, 200)
    assert rating == pytest.approx(1464.06, abs=0.02)
    assert rd == pytest.approx(151.52, abs=0.02)
    assert sigma == pytest.approx(0.059996, abs=0.00001)


def test_discovery_and_validation() -> None:
    assert levels(Benchmark(), [101, 109]) == [101, 103, 105, 107, 109]
    assert levels(Benchmark(), None) == [None]
    with pytest.raises(ValueError):
        levels(Benchmark(levels=(600,)), [101, 109])
    with pytest.raises(ValueError):
        Benchmark(games=5)
    with pytest.raises(ValueError):
        TrainConfig.model_validate({"supervised_pretraining": True})
    assert opening(1, 3).move_stack == opening(1, 3).move_stack
    assert opening(2, 3).move_stack != opening(1, 3).move_stack
