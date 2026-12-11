import numpy as np

from research import stacking


def test_nnls_weights_are_a_convex_combination_and_recover_the_mix():
    rng = np.random.default_rng(0)
    y = rng.uniform(100, 1000, 2000)
    good, bad1, bad2 = y * rng.normal(1, 0.05, y.size), y * 1.5, y * rng.normal(1, 0.5, y.size)
    P = np.c_[0.7 * good + 0.3 * y, bad1, bad2]               # column 0 is clearly best
    w = stacking.nnls_weights(P, y)
    assert (w >= 0).all() and abs(w.sum() - 1) < 1e-9
    assert w[0] > 0.9


def _folds():
    import pandas as pd
    rng = np.random.default_rng(1)
    out = {}
    for i, (f, start) in enumerate([("F0", "2024-01-19"), ("F1", "2024-07-01"), ("F2", "2025-01-01")]):
        d = pd.date_range(start, periods=60, freq="D")
        y = rng.uniform(100, 1000, d.size)
        out[f] = pd.DataFrame({"date": d, "n": y, "a": y * 1.02, "b": y * rng.normal(1, 0.3, d.size)})
    return out


def test_time_ordered_stacking_uses_only_earlier_folds():
    folds = _folds()
    res = stacking.stack(folds, ["F0", "F1", "F2"], ["a", "b"])
    assert "F0" not in res                                   # nothing earlier to learn from
    assert res["F1"]["learned_on"] == ["F0"] and res["F2"]["learned_on"] == ["F0", "F1"]
    # changing F2's actuals cannot change F1's weights (and F1's changes reach F2 only)
    changed = {k: v.copy() for k, v in folds.items()}
    changed["F2"]["n"] *= 3
    res2 = stacking.stack(changed, ["F0", "F1", "F2"], ["a", "b"])
    assert np.allclose(res["F1"]["weights"], res2["F1"]["weights"])
    assert np.allclose(res["F2"]["weights"], res2["F2"]["weights"])
    assert len(res["F2"]["pred"]) == len(folds["F2"])
