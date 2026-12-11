"""GNN experiment: does station-to-station structure help day-ahead station-hour prediction?

Same protocol as walkforward MAIN (features base+cal+wxlite+event, test 2026-01..10, cold-start rows ->
baseline_adj), except the network trains on <= 2025-10-31 and uses 2025-11..12 for early stopping.
Each sample is one (date, hour): all 120 stations at once. Target = log1p(n) - log1p(baseline_adj),
loss = |error| weighted by baseline volume (same idea as xgb_l1w).

Variants (same network, only the graph changes):
  nograph   no message passing (control)
  track     neighbours on the same line (flow_edges segs)
  walk      + stations within 1 km on foot, any line ("same district")
  corr      + stations whose daily ridership deviations co-move in 2023-01..2025-10 (learned from data)
"""
import os, sys, json, time, math, argparse
from pathlib import Path
ROOT = Path(os.environ["MRT_ROOT"]) if os.environ.get("MRT_ROOT") else Path(__file__).resolve().parents[3]   # 專案根目錄；換位置時設定環境變數 MRT_ROOT
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "v2"))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from common import load, evaluate
import train_tabular as tt

ap = argparse.ArgumentParser()
ap.add_argument("--variants", default="nograph,track,walk,corr")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--walk-km", type=float, default=1.0)
a = ap.parse_args()
torch.set_num_threads(8)

TRAIN_END, VAL_END, TEST_LO, TEST_HI = "2025-10-31", "2025-12-31", "2026-01-01", "2026-10-31"
t0 = time.time()
g, feats = load(("base", "cal", "wxlite", "event"), table=ROOT / "data" / "processed" / "model_table_allwx.pkl")
g = g.reset_index(drop=True)
num = [c for c in feats if c not in ("o", "holiday_type")]
LOGC = ["lag7", "lag14", "lag21", "lag28", "med4", "mean4", "lag1d", "sun4", "wk4", "base_adj", "st_daily_mean"]
has_hist = (g.med4.notna() | g.mean4.notna()).values
b = tt.base_pred(g, adj=True).values.astype(np.float32)

F = g[num].astype("float32")
for c in LOGC:
    F[c] = np.log1p(F[c].clip(lower=0))
F = pd.concat([F, F[LOGC].isna().astype("float32").add_suffix("_na"),
               pd.get_dummies(g.holiday_type.astype(str), prefix="ht", dtype="float32")], axis=1)
trm = (g.date <= TRAIN_END).values
mu, sd = F[trm].mean(), F[trm].std().replace(0, 1).fillna(1)
F = ((F - mu) / sd).fillna(0).astype("float32").values

STN = list(g.o.cat.categories); N = len(STN)
dates = pd.DatetimeIndex(np.sort(g.date.unique())); HOURS = sorted(g.hour.unique()); NH = len(HOURS)
di = dates.get_indexer(g.date); hi = pd.Index(HOURS).get_indexer(g.hour)
gid = di * NH + hi; node = g.o.cat.codes.values
G, D = len(dates) * NH, F.shape[1]
X = np.zeros((G, N, D), np.float32); X[gid, node] = F; del F
Mk = np.zeros((G, N), np.float32); Mk[gid, node] = 1
T = np.zeros((G, N), np.float32); T[gid, node] = np.log1p(g.n.values) - np.log1p(b)
W = np.zeros((G, N), np.float32); W[gid, node] = np.clip(b, 1, None) * has_hist
LB = np.zeros((G, N), np.float32); LB[gid, node] = np.log1p(b)
HID = np.tile(np.arange(NH), len(dates))
gdate = np.repeat(dates.values, NH)
split = np.where(gdate <= np.datetime64(TRAIN_END), 0, np.where(gdate <= np.datetime64(VAL_END), 1, 2))
split[(gdate < np.datetime64(TEST_LO)) & (split == 2)] = 1
print(f"tensors {X.shape} {X.nbytes/1e9:.2f} GB, graphs train {int((split==0).sum())} val {int((split==1).sum())} "
      f"test {int(((gdate>=np.datetime64(TEST_LO))&(gdate<=np.datetime64(TEST_HI))).sum())}  [{time.time()-t0:.0f}s]", flush=True)

# ---------------- graphs ----------------
gname = lambda s: {"BL板橋": "板橋", "Y板橋": "板橋", "大橋頭站": "大橋頭"}.get(s, s)
E = json.load(open(ROOT / "site" / "data" / "flow_edges.json", encoding="utf-8"))
byname = {}
for i, s in enumerate(STN):
    byname.setdefault(gname(s), []).append(i)
def edges_to_A(pairs):
    A = np.zeros((N, N), np.float32)
    for i, j in pairs:
        if i != j:
            A[i, j] = A[j, i] = 1
    return A
track = []
for x, y, _ in E["segs"]:
    for i in byname.get(E["stations"][x], []):
        for j in byname.get(E["stations"][y], []):
            track.append((i, j))
track += [(i, j) for v in byname.values() for i in v for j in v if i < j]          # 板橋 BL <-> Y
A_track = edges_to_A(track)

S = json.load(open(ROOT / "site" / "data" / "stations.json", encoding="utf-8"))
coord = {}
for s in S:
    coord.setdefault(s["name"], (s["lon"], s["lat"])); coord.setdefault(gname(s["name"]), (s["lon"], s["lat"]))
xy = np.array([coord.get(s, coord.get(gname(s), (np.nan, np.nan))) for s in STN])
lat = np.radians(xy[:, 1]); lon = np.radians(xy[:, 0])
dkm = 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat[:, None] - lat[None]) / 2) ** 2 +
                                   np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[:, None] - lon[None]) / 2) ** 2))
walk = [(i, j) for i in range(N) for j in range(i + 1, N) if dkm[i, j] <= a.walk_km and A_track[i, j] == 0 and gname(STN[i]) != gname(STN[j])]
A_walk = edges_to_A(walk)

# co-movement: daily residual vs baseline_adj, network-wide shock removed, correlated across training days
d = pd.DataFrame({"o": node, "date": g.date.values, "n": g.n.values, "b": b})[trm & has_hist]
dd = d.groupby(["o", "date"])[["n", "b"]].sum()
r = np.log((dd.n + 1) / (dd.b + 1)).unstack(0)
r = r.sub(r.mean(axis=1), axis=0)
C = r.corr(min_periods=200).reindex(index=range(N), columns=range(N)).values
np.fill_diagonal(C, np.nan)
corr = []
for i in range(N):
    row = np.nan_to_num(C[i], nan=-1)
    for j in np.argsort(-row)[:3]:
        if row[j] >= 0.3:
            corr.append((i, int(j)))
A_corr = edges_to_A(corr)
print(f"edges: track {int(A_track.sum()/2)}, walk(<= {a.walk_km} km, off-line) {int(A_walk.sum()/2)}, co-move {int(A_corr.sum()/2)}", flush=True)
show = lambda pairs, k: [f"{STN[i]}-{STN[j]}" for i, j in pairs[:k]]
ex = {s: [STN[j] for j in np.nonzero(A_corr[STN.index(s)])[0]] for s in ["市政府", "台北101/世貿", "中山", "台北車站", "西門", "小巨蛋", "劍潭", "動物園"] if s in STN}
ex_walk = {s: [STN[j] for j in np.nonzero(A_walk[STN.index(s)])[0]] for s in ["市政府", "中山", "西門", "台北101/世貿"] if s in STN}
print("co-move neighbours:", ex, "\nwalk neighbours:", ex_walk, flush=True)
json.dump({"walk": [f"{STN[i]}|{STN[j]}|{dkm[i,j]:.2f}" for i, j in walk],
           "corr": [f"{STN[i]}|{STN[j]}|{C[i,j]:.2f}" for i, j in corr]},
          open(HERE / "edges.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

def rownorm(A):
    s = A.sum(1, keepdims=True); return torch.tensor(np.divide(A, s, out=np.zeros_like(A), where=s > 0))
GRAPHS = {"nograph": [], "track": [A_track], "walk": [A_track, A_walk], "corr": [A_track, A_walk, A_corr]}

# ---------------- model ----------------
class Net(nn.Module):
    def __init__(s, D, R, H=128, L=2):
        super().__init__()
        s.L, s.R = L, R
        s.st = nn.Embedding(N, 16); s.hr = nn.Embedding(NH, 8)
        s.enc = nn.Sequential(nn.Linear(D + 24, H), nn.ReLU(), nn.Linear(H, H))
        s.self_ = nn.ModuleList([nn.Linear(H, H) for _ in range(L)])
        s.rel = nn.ModuleList([nn.ModuleList([nn.Linear(H, H, bias=False) for _ in range(R)]) for _ in range(L)])
        s.norm = nn.ModuleList([nn.LayerNorm(H) for _ in range(L)])
        s.head = nn.Sequential(nn.ReLU(), nn.Linear(H, 1))
        nn.init.zeros_(s.head[1].weight); nn.init.zeros_(s.head[1].bias)     # start at the baseline
    def forward(s, x, m, hid, A):
        B = x.shape[0]
        e = torch.cat([x, s.st.weight.expand(B, -1, -1), s.hr(hid)[:, None, :].expand(-1, N, -1)], -1)
        h = s.enc(e) * m[..., None]
        for l in range(s.L):
            z = s.self_[l](h)
            for k, Ak in enumerate(A):
                z = z + s.rel[l][k](torch.einsum("ij,bjd->bid", Ak, h))
            h = s.norm[l](h + torch.relu(z)) * m[..., None]
        return s.head(h).squeeze(-1)

Xt, Mt, Tt, Wt, LBt, Ht = map(torch.from_numpy, (X, Mk, T, W, LB, HID))
def predict(net, idx, A):
    net.eval(); out = []
    with torch.no_grad():
        for k in range(0, len(idx), 256):
            j = idx[k:k + 256]; out.append(net(Xt[j], Mt[j], Ht[j], A))
    return torch.cat(out)
def wape_idx(net, idx, A):
    p = torch.expm1(LBt[idx] + predict(net, idx, A)).clamp(min=0)
    nn_ = torch.expm1(LBt[idx] + Tt[idx]); m = (Wt[idx] > 0)
    return float((p - nn_).abs()[m].sum() / nn_[m].sum() * 100)

tr_idx = np.nonzero(split == 0)[0]; va_idx = np.nonzero(split == 1)[0]
te_idx = np.nonzero((gdate >= np.datetime64(TEST_LO)) & (gdate <= np.datetime64(TEST_HI)))[0]
te_rows = (g.date >= TEST_LO) & (g.date <= TEST_HI)
keep = ["o", "hour", "date", "n", "holiday_type", "is_makeup_workday", "typhoon_off", "typhoon_p1", "typhoon_p2", "nye", "st_weekend_ratio"]
ev = g.loc[te_rows, keep].copy()
ev_gid, ev_node, ev_hist = gid[te_rows.values], node[te_rows.values], has_hist[te_rows.values]
ev["baseline"] = tt.base_pred(g.loc[te_rows]).values
ev["baseline_adj"] = b[te_rows.values]
xg = pd.read_pickle(ROOT / "results" / "v2" / "wf_fixed_MAIN.pkl")[["o", "date", "hour", "model"]]
xg["o"] = xg.o.astype(str)
ev = ev.assign(o_s=ev.o.astype(str)).merge(xg.rename(columns={"o": "o_s", "model": "xgb"}), on=["o_s", "date", "hour"], how="left").drop(columns="o_s")
print(f"xgb rows matched: {ev.xgb.notna().mean():.4f}", flush=True)
pos = {v: k for k, v in enumerate(te_idx)}
ev_pos = np.array([pos[x] for x in ev_gid])

results, log = {}, {}
for v in a.variants.split(","):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    A = [rownorm(x) for x in GRAPHS[v]]
    net = Net(D, len(A)); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, bad, hist = 1e9, None, 0, []
    for ep in range(a.epochs):
        net.train(); t1 = time.time(); perm = np.random.permutation(tr_idx)
        for k in range(0, len(perm), 32):
            j = perm[k:k + 32]
            out = net(Xt[j], Mt[j], Ht[j], A)
            loss = (Wt[j] * (out - Tt[j]).abs()).sum() / Wt[j].sum()
            opt.zero_grad(); loss.backward(); opt.step()
        vw = wape_idx(net, va_idx, A); hist.append(round(vw, 3))
        print(f"  {v} ep{ep+1} val WAPE {vw:.2f}  ({time.time()-t1:.0f}s)", flush=True)
        if vw < best - 1e-3:
            best, bad = vw, 0; best_state = {k2: t.clone() for k2, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(best_state)
    P = torch.expm1(LBt[te_idx] + predict(net, te_idx, A)).clamp(min=0).numpy()
    ev[v] = np.where(ev_hist, P[ev_pos, ev_node], ev.baseline_adj.values)
    log[v] = {"val_curve": hist, "best_val": round(best, 3), "params": sum(p.numel() for p in net.parameters())}
    print(f"== {v}: best val {best:.2f}  [{time.time()-t0:.0f}s]", flush=True)

models = ["baseline", "baseline_adj", "xgb"] + a.variants.split(",")
best_gnn = a.variants.split(",")[-1]
ev["xgb+" + best_gnn] = (ev.xgb + ev[best_gnn]) / 2
models.append("xgb+" + best_gnn)
for name, (lo, hi) in {"2026-01..10": (TEST_LO, TEST_HI), "2026-07..10": ("2026-07-01", TEST_HI)}.items():
    sub = ev[(ev.date >= lo) & (ev.date <= hi)]
    results[name] = evaluate(sub, models)
    print(f"\n[{name}] station-hour / network-day / by day type")
    for m in models:
        r_ = results[name][m]
        print(f"  {m:14s} {r_['station_hour_wape']:6.2f} {r_['network_day_wape']:6.2f}  {r_['by_day_type']}", flush=True)
json.dump({"results": results, "train_log": log, "edges": {"track": int(A_track.sum()/2), "walk": int(A_walk.sum()/2), "corr": int(A_corr.sum()/2)},
           "corr_examples": ex, "walk_examples": ex_walk}, open(HERE / f"results_seed{a.seed}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
ev.to_pickle(HERE / f"preds_seed{a.seed}.pkl")
print(f"done [{time.time()-t0:.0f}s]")
