import numpy as np
import pandas as pd

from research import analyze


def test_network_day_mape():
    df = pd.DataFrame({"date": pd.to_datetime(["2024-07-01"] * 2 + ["2024-07-02"] * 2),
                       "n": [60.0, 40.0, 100.0, 100.0], "p": [55.0, 55.0, 150.0, 150.0]})
    # day 1: 110 vs 100 -> 10%; day 2: 300 vs 200 -> 50%; mean 30%
    assert np.isclose(analyze.network_day_mape(df, "p"), 30.0)


def test_pair_correlations_separate_neighbours_same_type_and_random():
    # residuals: stations 0,1 adjacent and move together; 2,3 same type as 0 but far, move with a type factor
    rng = np.random.default_rng(0)
    T = 400
    local = rng.normal(0, 1, T)
    typef = rng.normal(0, 1, T)
    R = np.c_[local + typef, local + typef, typef + rng.normal(0, 1, T), typef + rng.normal(0, 1, T),
              rng.normal(0, 1, T)]
    H = np.array([[0, 1, 5, 6, 3], [1, 0, 4, 5, 3], [5, 4, 0, 1, 3], [6, 5, 1, 0, 3], [3, 3, 3, 3, 0]], float)
    types = np.array(["a", "a", "a", "a", "b"])
    r = analyze.pair_correlations(R, H, types, rng=np.random.default_rng(1))
    assert r["相鄰站"] > r["同類型但不相鄰"] > r["隨機兩站"] - 0.05
