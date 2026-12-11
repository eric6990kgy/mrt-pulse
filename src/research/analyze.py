"""Post-hoc analysis on the saved walk-forward predictions (results/research/pred_<tag>_<fold>.pkl):
metrics by day type (RQ2) and station type (RQ3), network-day MAPE, DM test and block bootstrap (RQ1),
supporting analysis A (oracle network total), supporting analysis B (spatial lag + pair correlations),
M5 (top-down) and M6 (stacking). Writes results/research/analysis_<tag>.json."""
import numpy as np
import pandas as pd

import research  # noqa: F401
from common import day_type, wape


def network_day_mape(df, col):
    """mean over days of |sum pred - sum actual| / sum actual (the proposal's daily MAPE), in %"""
    d = df.groupby("date")[["n", col]].sum()
    return float((np.abs(d[col] - d.n) / d.n).mean() * 100)


def pair_correlations(R, H, types, rng=None, n_random=2000):
    """R: days x stations residual matrix (common network part removed). H: hop matrix. Mean correlation of
    adjacent pairs (1 hop), same-type pairs at least 3 hops apart, and random pairs."""
    rng = rng or np.random.default_rng(0)
    C = np.corrcoef(R.T)
    n = len(types)
    iu = np.triu_indices(n, 1)
    adj = H[iu] == 1
    same_far = (types[iu[0]] == types[iu[1]]) & (H[iu] >= 3)
    pick = rng.choice(len(iu[0]), size=min(n_random, len(iu[0])), replace=False)
    c = C[iu]
    return {"相鄰站": float(np.nanmean(c[adj])), "同類型但不相鄰": float(np.nanmean(c[same_far])),
            "隨機兩站": float(np.nanmean(c[pick])),
            "pairs": {"相鄰站": int(adj.sum()), "同類型但不相鄰": int(same_far.sum()), "隨機兩站": int(len(pick))}}


import json  # noqa: E402
from pathlib import Path  # noqa: E402

from research import OUT, ROOT  # noqa: E402
from research.folds import FOLDS, DEV  # noqa: E402
from research import network, spatial, stacking, stats  # noqa: E402
from research.station_types import station_types  # noqa: E402

DAY_LABEL = {"normal": "一般日", "holiday": "國定假日", "typhoon_off": "颱風停班", "typhoon_after": "颱風隔天",
             "makeup_workday": "補班日", "nye": "跨年"}


def load_preds(tag, folds):
    return {f: pd.read_pickle(OUT / f"pred_{tag}_{f}.pkl") for f in folds if (OUT / f"pred_{tag}_{f}.pkl").exists()}


def label(df, stypes):
    df = df.copy()
    df["day_type"] = pd.Series(day_type(df), index=df.index).map(DAY_LABEL).fillna("其他")
    df["weekend"] = df.date.dt.dayofweek >= 5
    df.loc[(df.day_type == "一般日") & df.weekend, "day_type"] = "一般週末"
    df.loc[df.day_type == "一般日", "day_type"] = "一般平日"
    df["st_type"] = df.o.astype(str).map(stypes).fillna("通勤站")
    return df


def metrics(df, cols):
    out = {}
    for c in cols:
        sd = df.groupby(["o", "date"], observed=True)[["n", c]].sum()
        nd = df.groupby("date")[["n", c]].sum()
        out[c] = {"站×時 WAPE": round(wape(df.n, df[c]), 2), "站×日 WAPE": round(wape(sd.n, sd[c]), 2),
                  "全網×日 WAPE": round(wape(nd.n, nd[c]), 2), "全網×日 MAPE": round(network_day_mape(df, c), 2),
                  "日子類型": {k: round(wape(x.n, x[c]), 2) for k, x in df.groupby("day_type")},
                  "車站類型": {k: round(wape(x.n, x[c]), 2) for k, x in df.groupby("st_type")}}
    out["天數"] = df.groupby("day_type").date.nunique().to_dict()
    out["站數"] = df.groupby("st_type").o.nunique().to_dict()
    return out


def daily_loss(df, col):
    return (df.n - df[col]).abs().groupby(df.date).sum()


def rq1_test(df, model, base="m1"):
    lb, lm = daily_loss(df, base), daily_loss(df, model)
    d = (lb - lm).sort_index()
    daily = pd.DataFrame({"date": lb.index, "err_base": lb.values, "err_model": lm.values})
    return {"DM": stats.dm_test(d.values, lag=7), "週區塊 bootstrap": stats.block_bootstrap_improvement(daily, 2000, 0)}


def analysis_a(df, cols):
    """oracle network-day total: how much of each model's error is the network level"""
    out = {}
    for c in cols:
        o = network.oracle(df, c)
        x = df.assign(o=o)
        out[c] = {k: {"WAPE": round(wape(z.n, z[c]), 2), "神諭總量後": round(wape(z.n, z.o), 2),
                      "總量誤差占比%": round(100 * (1 - wape(z.n, z.o) / max(wape(z.n, z[c]), 1e-9)), 1)}
                  for k, z in [("全部", x)] + list(x.groupby("day_type"))}
    return out


DAY_FEATS = ["dow", "weekend", "is_workday", "is_makeup_workday", "holiday", "holiday_block_len", "holiday_block_pos",
             "pre_long_holiday", "post_long_holiday", "typhoon_off", "typhoon_day_idx", "typhoon_p1", "sea_warning",
             "land_warning", "labor_day", "weekday_off", "cny", "chuxi", "long_weekend", "zhongyuan", "nye",
             "fc_precip_day", "fc_wet_hours_day", "month"]


DAY_TABLE = "model_table_allwx22_slim.pkl"     # research tables use the 22:00 cutoff


def day_table(table=None):
    """one row per date: N (actual network entries), B (network day-type baseline), day-level features.
    Cached per source table; built once from the (slim) model table."""
    table = table or DAY_TABLE
    path = OUT / f"day_{Path(table).stem}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    import train_tabular as tt
    g = pd.read_pickle(ROOT / "data" / "processed" / table)
    g["b"] = tt.base_pred(g, adj=True).values
    g["holiday"] = (~g.holiday_type.astype(str).isin(["none"])).astype(int)
    g["weekend"] = (g.dow >= 5).astype(int)
    g["month"] = g.date.dt.month
    num = [c for c in DAY_FEATS if c in g.columns]
    agg = {c: "mean" if c.startswith("fc_") else "first" for c in num}
    d = g.groupby("date").agg(N=("n", "sum"), B=("b", "sum"), **{c: (c, f) for c, f in agg.items()}).reset_index()
    d.to_pickle(path)
    return d


def m5_fold(df, dd, fold):
    """M5: network-day forecast (trained on days before the cut) x M4 shares; typhoon day-offs keep M4
    (the typhoon module is itself network ratio x hour shape x station factor)"""
    cut, lo, hi = FOLDS[fold]
    feats = [c for c in DAY_FEATS if c in dd.columns]
    p, info = network.network_forecast(dd, feats, cut, lo, hi)
    # use the fold's own baseline sum (same rows as the predictions) for the scored days
    bs = df.groupby("date").m1.sum()
    p = p * (bs / dd.set_index("date").B.reindex(bs.index))
    m5 = network.reconcile(df, "m4", p)
    ty = df.typhoon_off.values > 0
    m5[ty] = df.m4.values[ty]
    return m5.values, info


def residual_matrix(df, col):
    """days x stations: log(actual / predicted) per station-day minus the day's network-wide part"""
    sd = df.groupby(["date", "o"], observed=True)[["n", col]].sum()
    r = np.log((sd.n + 1) / (sd[col] + 1)).unstack()
    return r.sub(r.mean(axis=1), axis=0)


def spatial_select(dev, names, grid):
    """choose (distance kind, lambda, rho) on the development folds (non-typhoon days), by station-hour WAPE"""
    best, table = None, []
    for kind, lam, max_d in grid["dist"]:
        D = spatial.hop_matrix(names) if kind == "hops" else spatial.km_matrix(names)
        W = spatial.weights(D, lam, max_d)
        for rho in grid["rho"]:
            e = n = 0.0
            for df in dev:
                x = df[df.typhoon_off == 0]
                p = spatial.update_predictions(x, "m4", "m1", W, names, rho) if rho else x.m4.values
                e += np.abs(x.n.values - p).sum()
                n += x.n.sum()
            table.append({"dist": kind, "lambda": lam, "max_d": max_d, "rho": rho, "WAPE": round(100 * e / n, 3)})
            if best is None or e / n < best[0]:
                best = (e / n, kind, lam, max_d, rho, W)
    return best, table


def main(tag="base", folds=("F0", "F1", "F2", "F3", "MAIN")):
    preds = load_preds(tag, folds)
    allrows = pd.concat([df[["o", "st_weekend_ratio"]].assign(o=df.o.astype(str)) for df in preds.values()])
    ratio = allrows.groupby("o").st_weekend_ratio.first()          # union of stations over all folds
    stypes = station_types(ratio)
    names = sorted(map(str, ratio.index))
    preds = {f: label(df.assign(o=df.o.astype(str)), stypes) for f, df in preds.items()}
    res = {"車站類型": stypes.value_counts().to_dict(), "folds": {}}
    dd = day_table()
    for f, df in preds.items():
        if "m4" in df:
            df["m5"], info = m5_fold(df, dd, f)
            res["folds"].setdefault(f, {})["M5 全網模型"] = info
    # supporting analysis B: spatial lag on M4, parameters from the development folds
    dev = [preds[f] for f in DEV if f in preds]
    if dev:
        grid = {"dist": [("hops", 1.0, 2), ("hops", 2.0, 2), ("km", 0.8, 3.0), ("km", 1.5, 3.0)],
                "rho": [0.0, 0.1, 0.25, 0.5]}
        best, table = spatial_select(dev, names, grid)
        res["補充分析B 參數表"] = table
        res["補充分析B 選定"] = {"dist": best[1], "lambda": best[2], "max_d": best[3], "rho": best[4]}
        for df in preds.values():
            df["m4s"] = spatial.update_predictions(df, "m4", "m1", best[5], names, best[4])
        H = spatial.hop_matrix(names)
        types = stypes.reindex(names).fillna("通勤站").values
        corr = {}
        for k in ("一般平日", "一般週末", "國定假日", "颱風停班"):
            for col in ("m4", "m4s"):
                rows = pd.concat([d[d.day_type == k] for d in preds.values()])
                if rows.date.nunique() < 2:
                    continue
                R = residual_matrix(rows, col).reindex(columns=names).fillna(0).values
                corr[f"{k}|{col}"] = pair_correlations(R, H, types)
        res["補充分析B 誤差相關"] = corr
    # M6: time-ordered stacking of M2-M5
    order = [f for f in ("F0", "F1", "F2", "F3", "MAIN") if f in preds]
    cols6 = [c for c in ("m2", "m3", "m4", "m5") if all(c in preds[f] for f in order)]
    if len(order) > 1 and cols6:
        st = stacking.stack(preds, order, cols6)
        for f, r in st.items():
            preds[f]["m6"] = r["pred"]
            res["folds"].setdefault(f, {})["M6 權重"] = dict(zip(cols6, np.round(r["weights"], 3).tolist()))
            res["folds"][f]["M6 學自"] = r["learned_on"]
    for f, df in preds.items():
        cols = [c for c in ("m0", "m1", "m2", "m3", "m4", "m4_raw", "m5", "m4s", "m6") if c in df]
        r = res["folds"].setdefault(f, {})
        r["指標"] = metrics(df, cols)
        best_model = min((c for c in cols if c not in ("m0", "m1", "m4_raw")), key=lambda c: wape(df.n, df[c]))
        r["RQ1 檢定"] = {"模型": best_model, "對照": "m1", **rq1_test(df, best_model, "m1"),
                       "M4 對 M1": rq1_test(df, "m4", "m1") if "m4" in df else None}
        r["補充分析A"] = analysis_a(df, [c for c in ("m4", "m5") if c in df])
    (OUT / f"analysis_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    import sys
    main(*(sys.argv[1:2] or ["base"]))
