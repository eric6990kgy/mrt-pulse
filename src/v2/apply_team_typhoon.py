"""Swap in the teammate's typhoon day-off model (typhoon_final) for typhoon day-off rows.

Source: https://github.com/minix6333/ty_mrt_pt  branch typhoon-methods, folder typhoon_final/
(commit 3cf491a). Their model: Sunday baseline x network ratio (rain + gust forecast available at 20:00
the night before) x hour shape x station factor (incl. 2017-2021 typhoons) x closure adjustment
(gust >= 88 km/h -> 37 elevated stations closed, OD-based removal of trips to closed stations).
Each fold uses only earlier typhoons: 2024 days trained on 卡努 (2023) only, 2026 days on 2023-2025.
Their day-ahead predictions cover hours 06-01; hour 05 keeps our own value.

Step 1 (once): extract their typhoon-day rows from the prediction CSVs of their repo
    python src/v2/apply_team_typhoon.py --extract <ty_mrt_pt>/deliverables/model_results_v2/predictions
  -> data/external/typhoon_final_pred.csv (date, hour, o, pred)
Step 2: python src/v2/apply_team_typhoon.py
  reads wf_final_*.pkl (XGBoost + our typhoon_v2), keeps our typhoon_v2 value in column model_ty_v2,
  writes wf_team_*.pkl, walkforward_team.json, wf_team_importance.csv.
"""
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import evaluate, save  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "v2"
EXT = ROOT / "data" / "external" / "typhoon_final_pred.csv"
TYPHOON_DAYS = ["2024-07-24", "2024-07-25", "2024-10-02", "2024-10-03", "2024-10-31",
                "2026-07-10", "2026-07-11", "2026-10-23", "2026-10-24"]


def extract(folder):
    parts = []
    for f in sorted(glob.glob(str(Path(folder) / "*.csv"))):
        d = pd.read_csv(f, encoding="utf-8-sig")
        parts.append(d[d["日期"].isin(TYPHOON_DAYS)])
    d = pd.concat(parts).rename(columns={"日期": "date", "小時": "hour", "車站": "o", "預測_最終模型": "pred"})
    d = d[["date", "hour", "o", "pred"]].sort_values(["date", "hour", "o"])
    EXT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(EXT, index=False, encoding="utf-8")
    print(f"wrote {EXT} rows {len(d)} days {d.date.nunique()}")


def apply(src_tag="final", dst_tag="team"):
    t = pd.read_csv(EXT)
    t["date"] = pd.to_datetime(t.date)
    t = t[t.hour != 5]                                   # hour 05 is not theirs (copied from ours)
    m = t.set_index(["o", "hour", "date"]).pred
    res, cols = {}, ["baseline", "baseline_adj", "model"]
    for f in ["F1", "F2", "F3", "MAIN"]:
        p = pd.read_pickle(RES / f"wf_{src_tag}_{f}.pkl")
        p["model_ty_v2"] = p.model
        idx = pd.MultiIndex.from_frame(p[["o", "hour", "date"]].astype({"o": str}))
        hit = idx.isin(m.index) & (p.typhoon_off > 0).values
        p.loc[hit, "model"] = m.reindex(idx[hit]).values
        n_ty = int((p.typhoon_off > 0).sum())
        print(f"{f}: typhoon-off rows {n_ty}, replaced {int(hit.sum())}")
        p.to_pickle(RES / f"wf_{dst_tag}_{f}.pkl")
        res[f] = evaluate(p, cols)
        if f == "MAIN":
            for half, (lo, hi) in {"2026H1": ("2026-01-01", "2026-06-30"), "2026H2": ("2026-07-01", "2026-10-31")}.items():
                res[half] = evaluate(p[(p.date >= lo) & (p.date <= hi)], cols)
    for k, r in res.items():
        print(f"  {k}: model {r['model']['station_hour_wape']}  network-day {r['model']['network_day_wape']}  "
              f"{r['model']['by_day_type']}")
    save(f"walkforward_{dst_tag}.json", res)
    imp = RES / f"wf_{src_tag}_importance.csv"
    if imp.exists():
        (RES / f"wf_{dst_tag}_importance.csv").write_bytes(imp.read_bytes())


if __name__ == "__main__":
    if "--extract" in sys.argv:
        extract(sys.argv[sys.argv.index("--extract") + 1])
    else:
        apply()
