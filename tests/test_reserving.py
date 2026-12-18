import numpy as np
import pytest

from capeco.reserving import merz_wuthrich

# Triangle et résultats publiés par Merz et Wüthrich (2008).
PUBLISHED = [
    [2202584, 3210449, 3468122, 3545070, 3621627, 3644636, 3669012, 3674511, 3678633],
    [2350650, 3553023, 3783846, 3840067, 3865187, 3878744, 3898281, 3902425],
    [2321885, 3424190, 3700876, 3798198, 3854755, 3878993, 3898825],
    [2171487, 3165274, 3395841, 3466453, 3515703, 3548422],
    [2140328, 3157079, 3399262, 3500520, 3585812],
    [2290664, 3338197, 3550332, 3641036],
    [2148216, 3219775, 3428335],
    [2143728, 3158581],
    [2144738],
]


def test_published_example():
    triangle = np.zeros((9, 9))
    for i, row in enumerate(PUBLISHED):
        triangle[i, : len(row)] = row
    risk = merz_wuthrich(triangle)
    assert risk.reserve == pytest.approx(2_237_826, abs=1)
    assert risk.one_year == pytest.approx(81_080, abs=1)
    assert risk.ultimate == pytest.approx(108_401, abs=1)


def test_future_payments_are_ignored():
    rng = np.random.default_rng(0)
    square = np.cumsum(rng.uniform(50, 100, (8, 8)), axis=1)
    changed = square.copy()
    changed[np.add.outer(np.arange(8), np.arange(8)) >= 8] = 1e9
    assert merz_wuthrich(square) == merz_wuthrich(changed)
