import numpy as np
import pytest

from rare_calibration import crossfit, parts


def test_crossfit_excludes_target_labels():
    a, b = parts(201)
    y = np.arange(201) % 4 == 0
    q = np.full(201, .08)
    p, records = crossfit(q, y)
    assert np.allclose(p[a], y[b].mean()) and np.allclose(p[b], y[a].mean())
    assert records[0]['offset'] > 0
    y[a] = ~y[a]
    assert np.array_equal(crossfit(q, y)[0][a], p[a])


def test_boundary():
    with pytest.raises(ValueError):
        crossfit(np.ones(80), np.zeros(80, dtype=bool))
    q, _ = crossfit(np.arange(100) % 2, np.arange(100) % 3 == 0)
    assert np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1
