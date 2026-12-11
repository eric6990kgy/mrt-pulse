import numpy as np
import pandas as pd

from research import features


def one_station(days=40):
    d = pd.date_range("2024-03-01", periods=days, freq="D")
    g = pd.DataFrame({"o": "A", "hour": 8, "date": d, "zone": "z", "n": 100.0})
    by = g.n.where(d != pd.Timestamp("2024-03-15"))           # 03-15 is a special day: out of the clean history
    for k in (1, 2, 3, 4):
        g[f"lag{7 * k}"] = by.shift(7 * k).values
    g["med4"] = g[["lag7", "lag14", "lag21", "lag28"]].median(axis=1)
    g["fc_precip_day"] = 5.0
    return g


def test_base_rain_uses_exactly_the_baseline_days():
    g = one_station()
    rain = pd.Series(1.0, index=pd.MultiIndex.from_product([["z"], g.date], names=["zone", "date"]))
    rain.loc[("z", pd.Timestamp("2024-03-15"))] = 100.0      # heavy rain on the skipped special day
    rain.loc[("z", pd.Timestamp("2024-03-08"))] = 9.0
    out = features.base_rain(g, rain)
    r = out.set_index(g.date)
    # 2024-04-05: baseline days 03-29, 03-22, 03-15 (skipped), 03-08 -> mean of 1, 1, 9 = 11/3
    assert np.isclose(r.loc["2024-04-05", "base_rain_mean"], 11 / 3)
    assert np.isclose(r.loc["2024-04-05", "rain_vs_base"], 5 - 11 / 3)
    rain2 = rain.copy(); rain2.loc[("z", pd.Timestamp("2024-04-05"))] = 500.0   # today's rain must not matter
    assert np.isclose(features.base_rain(g, rain2).set_index(g.date).loc["2024-04-05", "base_rain_mean"], 11 / 3)


def test_trend2_flat_is_one_rising_is_above_one():
    g = one_station()
    assert np.allclose(features.trend2(g).dropna(), 1.0)
    rising = g.copy()
    by = pd.Series(np.arange(len(g), dtype=float) + 100)
    for k in (1, 2, 3, 4):
        rising[f"lag{7 * k}"] = by.shift(7 * k).values
    rising["med4"] = rising[["lag7", "lag14", "lag21", "lag28"]].median(axis=1)
    full = rising.lag28.notna()                     # rows with all four weeks of history
    assert (features.trend2(rising)[full] > 1).all()
