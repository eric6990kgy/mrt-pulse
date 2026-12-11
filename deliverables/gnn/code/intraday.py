"""Intraday update experiment.

At the end of hour t (t = 6..20) we know today's actual entries for hours 5..t at every station.
Update the night-before XGBoost forecast for hours t+1, t+2, t+3.

Night-before forecasts come from the walk-forward files (each fold trained only on earlier data),
so the updaters train on honest out-of-sample residuals:
  train 2024-07..2025-10, val 2025-11..12 (early stopping), test 2026-01..10.

Methods
  night     night-before forecast, no update
  ratio     forecast x exp(a_h * mean residual of last 3 observed hours), a_h fitted on train
  xgb       XGBoost on station's own recent residuals + network residual + calendar
  xgb_nb    same + neighbours' recent residuals (track / walk / co-movement)
  gru       GRU over the station's residual sequence today (no graph)
  gru_gnn   GRU + 2 relational message-passing layers (track, walk, co-movement)
"""
import os, sys, json, time, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, xgboost as xgb

ROOT = Path(os.environ["MRT_ROOT"]) if os.environ.get("MRT_ROOT") else Path(__file__).resolve().parents[3]   # 專案根目錄；換位置時設定環境變數 MRT_ROOT
HERE = Path(__file__).parent
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--rounds", type=int, default=2000)
a = ap.parse_args(); torch.set_num_threads(8); t0 = time.time()
log = lambda *x: print(f"[{time.time()-t0:5.0f}s]", *x, flush=True)

df = pd.concat([pd.read_pickle(ROOT / "results" / "v2" / f"wf_fixed_{k}.pkl") for k in ("F1", "F2", "F3", "MAIN")], ignore_index=True)
df = df[df.hour.between(5, 23)]
df["o"] = df.o.astype(str)
STN = sorted(df.o.unique()); N = len(STN); HRS = list(range(5, 24)); K = len(HRS)
dates = pd.DatetimeIndex(np.sort(df.date.unique())); ND = len(dates)
di = dates.get_indexer(df.date); si = pd.Index(STN).get_indexer(df.o); ki = df.hour.values - 5
NA = np.zeros((ND, N, K), np.float32); PA = np.zeros((ND, N, K), np.float32); M = np.zeros((ND, N, K), bool)
NA[di, si, ki] = df.n.values; PA[di, si, ki] = np.clip(df.model.values, 0, None); M[di, si, ki] = True
R = np.where(M, np.clip(np.log((NA + 1) / (PA + 1)), -3, 3), 0).astype(np.float32)
W = np.where(M, PA, 0)                                      # volume weight

day = df.drop_duplicates("date").set_index("date").reindex(dates)
dtype = np.where(day.typhoon_off == 1, "typhoon_off", np.where(day.typhoon_p1 == 1, "typhoon_after",
         np.where(day.holiday_type.astype(str) != "none", "holiday", "normal")))
dow = dates.dayofweek.values
CAL = np.stack([dow / 6, dow >= 5, day.holiday_type.astype(str).values != "none", day.typhoon_off.values,
                day.typhoon_p1.values, day.is_makeup_workday.values], 1).astype(np.float32)
split = np.where(dates <= "2025-10-31", 0, np.where(dates <= "2025-12-31", 1, 2))
log(f"days {ND} (train {int((split==0).sum())}, val {int((split==1).sum())}, test {int((split==2).sum())}), stations {N}")

# ---------------- graphs ----------------
gname = lambda s: {"BL板橋": "板橋", "Y板橋": "板橋", "大橋頭站": "大橋頭"}.get(s, s)
byname = {}
for i, s in enumerate(STN): byname.setdefault(gname(s), []).append(i)
E = json.load(open(ROOT / "site" / "data" / "flow_edges.json", encoding="utf-8"))
def A_of(pairs):
    A = np.zeros((N, N), np.float32)
    for i, j in pairs:
        if i != j: A[i, j] = A[j, i] = 1
    return A
A_track = A_of([(i, j) for x, y, _ in E["segs"] for i in byname.get(E["stations"][x], []) for j in byname.get(E["stations"][y], [])]
               + [(i, j) for v in byname.values() for i in v for j in v if i < j])
ed = json.load(open(HERE / "edges.json", encoding="utf-8")); ix = {s: i for i, s in enumerate(STN)}
pairs = lambda key: [(ix[p.split("|")[0]], ix[p.split("|")[1]]) for p in ed[key] if p.split("|")[0] in ix and p.split("|")[1] in ix]
A_walk, A_corr = A_of(pairs("walk")), A_of(pairs("corr"))
def rown(A): s = A.sum(1, keepdims=True); return np.divide(A, s, out=np.zeros_like(A), where=s > 0)
AS = [rown(A_track), rown(A_walk), rown(A_corr)]
log(f"edges track {int(A_track.sum()/2)} walk {int(A_walk.sum()/2)} corr {int(A_corr.sum()/2)}")

TS = list(range(6, 21)); HZ = (1, 2, 3)        # issue hour t (inclusive last observed), horizons

# ---------------- evaluation container: predictions on (day, station, t, h) ----------------
def wape(pred, days, sel=None):
    """pred: [len(days), N, len(TS), 3] ; returns overall and per horizon WAPE on station-hour."""
    out = {}
    act = np.zeros_like(pred); w = np.zeros_like(pred, bool)
    for a_, t in enumerate(TS):
        for b_, h in enumerate(HZ):
            k = t + h - 5
            if k < K: act[:, :, a_, b_] = NA[days][:, :, k]; w[:, :, a_, b_] = M[days][:, :, k] & (PA[days][:, :, k] > 0)
    if sel is not None: w &= sel[:, None, None, None]
    e = np.abs(pred - act) * w; s = act * w
    out["all"] = round(float(e.sum() / s.sum() * 100), 2)
    for b_, h in enumerate(HZ): out[f"h{h}"] = round(float(e[..., b_].sum() / s[..., b_].sum() * 100), 2)
    return out

def night_pred(days):
    p = np.zeros((len(days), N, len(TS), 3), np.float32)
    for a_, t in enumerate(TS):
        for b_, h in enumerate(HZ):
            k = t + h - 5
            if k < K: p[:, :, a_, b_] = PA[days][:, :, k]
    return p

def recent(days, t, L=3):
    """mean residual over last L observed hours (5..t), weighted by mask"""
    lo = max(0, t - 5 - L + 1); r = R[days][:, :, lo:t - 4]; m = M[days][:, :, lo:t - 4]
    return (r * m).sum(-1) / np.maximum(m.sum(-1), 1)

# ---------------- feature table for XGBoost ----------------
def feats(days, nb):
    rows = []
    Wd = W[days]; Rd = R[days]; Md = M[days]
    for t in TS:
        k0 = t - 5
        r0, r1, r2 = Rd[:, :, k0], Rd[:, :, max(k0 - 1, 0)], Rd[:, :, max(k0 - 2, 0)]
        cw = (Wd[:, :, :k0 + 1] * Md[:, :, :k0 + 1]); rc = (Rd[:, :, :k0 + 1] * cw).sum(-1) / np.maximum(cw.sum(-1), 1)
        netw = cw.sum(1, keepdims=True); netr = ((rc * cw.sum(-1))[:, :, None].sum(1) / np.maximum(netw.sum(-1), 1))  # [d,1]
        net0 = (Rd[:, :, k0] * Wd[:, :, k0]).sum(1) / np.maximum(Wd[:, :, k0].sum(1), 1)
        r3 = recent(days, t)
        base = [r0, r1, r2, r3, rc, np.repeat(netr, N, 1), np.repeat(net0[:, None], N, 1)]
        if nb:
            for A in AS: base += [r3 @ A.T, r0 @ A.T]
        for h in HZ:
            k = k0 + h
            if k >= K: continue
            cols = base + [np.full((len(days), N), t, np.float32), np.full((len(days), N), h, np.float32),
                           np.log1p(PA[days][:, :, k]), np.log1p(PA[days][:, :, k0]),
                           np.repeat(np.arange(N)[None], len(days), 0).astype(np.float32)]
            cols += [np.repeat(CAL[days][:, c:c + 1], N, 1) for c in range(CAL.shape[1])]
            X = np.stack(cols, -1).reshape(-1, len(cols))
            y = Rd[:, :, k].reshape(-1); w = (Wd[:, :, k] * Md[:, :, k]).reshape(-1)
            idx = np.stack(np.meshgrid(np.arange(len(days)), np.arange(N), indexing="ij"), -1).reshape(-1, 2)
            rows.append((X, y, w, idx, TS.index(t), HZ.index(h)))
    return rows

def run_xgb(nb, seed):
    tr, va, te = [np.nonzero(split == s)[0] for s in (0, 1, 2)]
    pack = lambda rows: (np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows]), np.concatenate([r[2] for r in rows]))
    Xtr, ytr, wtr = pack(feats(tr, nb)); Xva, yva, wva = pack(feats(va, nb))
    k = wtr > 0; kv = wva > 0
    m = xgb.XGBRegressor(n_estimators=a.rounds, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                         objective="reg:absoluteerror", tree_method="hist", early_stopping_rounds=50, random_state=seed, n_jobs=8)
    m.fit(Xtr[k], ytr[k], sample_weight=wtr[k], eval_set=[(Xva[kv], yva[kv])], sample_weight_eval_set=[wva[kv]], verbose=False)
    p = np.zeros((len(te), N, len(TS), 3), np.float32)
    for X, _, _, idx, a_, b_ in feats(te, nb):
        k = t_k = TS[a_] + HZ[b_] - 5
        r = m.predict(X).reshape(len(te), N)
        p[:, :, a_, b_] = (PA[te][:, :, k] + 1) * np.exp(r) - 1
    return np.clip(p, 0, None), m.best_iteration

# ---------------- GRU / GRU+GNN ----------------
class Net(nn.Module):
    def __init__(s, nrel, H=64):
        super().__init__()
        s.st = nn.Embedding(N, 16); s.te = nn.Embedding(len(TS), 8)
        s.gru = nn.GRU(4, H, batch_first=True)
        s.enc = nn.Sequential(nn.Linear(H + 16 + 8 + CAL.shape[1] + 3, H), nn.ReLU())
        s.self_ = nn.ModuleList([nn.Linear(H, H) for _ in range(2)])
        s.rel = nn.ModuleList([nn.ModuleList([nn.Linear(H, H, bias=False) for _ in range(nrel)]) for _ in range(2)])
        s.norm = nn.ModuleList([nn.LayerNorm(H) for _ in range(2)])
        s.head = nn.Linear(H, 3); nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)
    def forward(s, seq, tix, cal, lp, A):
        B = seq.shape[0]
        _, hN = s.gru(seq.reshape(B * N, K, 4)); h = hN[-1].reshape(B, N, -1)
        z = torch.cat([h, s.st.weight.expand(B, -1, -1), s.te(tix)[:, None].expand(-1, N, -1), cal[:, None].expand(-1, N, -1), lp], -1)
        h = s.enc(z)
        for l in range(2):
            u = s.self_[l](h)
            for r_, Ar in enumerate(A): u = u + s.rel[l][r_](torch.einsum("ij,bjd->bid", Ar, h))
            h = s.norm[l](h + torch.relu(u))
        return s.head(h)

def gru_tensors(days):
    """one sample per (day, t): seq [N,K,4] with future hours zeroed."""
    D = len(days); Rd, Md, Pd = R[days], M[days], PA[days]
    seq = np.zeros((D, len(TS), N, K, 4), np.float32); y = np.zeros((D, len(TS), N, 3), np.float32)
    w = np.zeros_like(y); lp = np.zeros_like(y)
    lpd = np.log1p(Pd) / 10
    for a_, t in enumerate(TS):
        k0 = t - 5; obs = np.arange(K) <= k0
        seq[:, a_, :, :, 0] = Rd * obs; seq[:, a_, :, :, 1] = lpd; seq[:, a_, :, :, 2] = Md * obs; seq[:, a_, :, :, 3] = obs
        for b_, h in enumerate(HZ):
            k = k0 + h
            if k < K: y[:, a_, :, b_] = Rd[:, :, k]; w[:, a_, :, b_] = Pd[:, :, k] * Md[:, :, k]; lp[:, a_, :, b_] = lpd[:, :, k]
    tix = np.tile(np.arange(len(TS)), D); cal = np.repeat(CAL[days], len(TS), 0)
    f = lambda x: torch.from_numpy(x.reshape(D * len(TS), *x.shape[2:]))
    return f(seq), torch.from_numpy(tix), torch.from_numpy(cal), f(lp), f(y), f(w)

def run_gru(graph, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = [np.nonzero(split == s)[0] for s in (0, 1, 2)]
    A = [torch.from_numpy(x) for x in AS] if graph else []
    net = Net(len(A)); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    T_tr, T_va = gru_tensors(tr), gru_tensors(va)
    def pred(T):
        net.eval(); out = []
        with torch.no_grad():
            for k in range(0, len(T[0]), 64): out.append(net(*(x[k:k + 64] for x in T[:4]), A))
        return torch.cat(out)
    def vloss():
        p = pred(T_va); y, w = T_va[4], T_va[5]
        return float(((p - y).abs() * w).sum() / w.sum())
    best, bad, state = 1e9, 0, None
    for ep in range(a.epochs):
        net.train(); perm = torch.randperm(len(T_tr[0]))
        for k in range(0, len(perm), 32):
            j = perm[k:k + 32]; p = net(*(x[j] for x in T_tr[:4]), A)
            loss = ((p - T_tr[4][j]).abs() * T_tr[5][j]).sum() / T_tr[5][j].sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
        v = vloss(); log(f"  {'gru_gnn' if graph else 'gru'} s{seed} ep{ep+1} val {v:.4f}")
        if v < best - 1e-5: best, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4: break
    net.load_state_dict(state); del T_tr
    T_te = gru_tensors(te); r = pred(T_te).numpy().reshape(len(te), len(TS), N, 3).transpose(0, 2, 1, 3)
    base = night_pred(te)
    return np.clip((base + 1) * np.exp(r) - 1, 0, None)

# ---------------- run ----------------
tr, va, te = [np.nonzero(split == s)[0] for s in (0, 1, 2)]
sel = {"all": None, **{k: (dtype[te] == k) for k in ("normal", "holiday", "typhoon_off", "typhoon_after")}}
res, P = {}, {}
def report(name, p):
    P[name] = p; res[name] = {k: wape(p, te, s) for k, s in sel.items()}; log(name, res[name])

report("night", night_pred(te))
# ratio: fit a_h on train by grid
a_h = []
for b_, h in enumerate(HZ):
    best = (1e9, 0)
    for al in np.linspace(0, 1, 21):
        p = np.zeros((len(tr), N, len(TS), 3), np.float32)
        for a_, t in enumerate(TS):
            k = t + h - 5
            if k < K: p[:, :, a_, b_] = (PA[tr][:, :, k] + 1) * np.exp(al * recent(tr, t)) - 1
        e = wape(p, tr)[f"h{h}"]
        best = min(best, (e, al))
    a_h.append(best[1])
log("ratio alpha per horizon", a_h)
p = np.zeros((len(te), N, len(TS), 3), np.float32)
for a_, t in enumerate(TS):
    for b_, h in enumerate(HZ):
        k = t + h - 5
        if k < K: p[:, :, a_, b_] = (PA[te][:, :, k] + 1) * np.exp(a_h[b_] * recent(te, t)) - 1
report("ratio", np.clip(p, 0, None))

seeds = [int(s) for s in a.seeds.split(",")]
for name, fn in [("xgb", lambda s: run_xgb(False, s)[0]), ("xgb_nb", lambda s: run_xgb(True, s)[0]),
                 ("gru", lambda s: run_gru(False, s)), ("gru_gnn", lambda s: run_gru(True, s))]:
    for s in (seeds if name.startswith("gru") else seeds[:1]):
        report(f"{name}_s{s}", fn(s))

json.dump({"results": res, "ratio_alpha": a_h, "days": {k: int((dtype[te] == k).sum()) for k in sel if k != "all"}},
          open(HERE / "intraday_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
log("done")
