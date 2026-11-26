import argparse, copy, math, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lfilter
# -------------- SETTINGS -----------------------------------

N_WIN, HIDDEN, DELAYS = 24, 34, (1, 2)
N_TRAIN = 500                               
BATCH, GOAL_MSE, LR = 200, 1e-5, 1e-2
ARL0, SHIFT_AT, WARMUP = 370.0, 71, 20
SEED = 2019
DTYPE = torch.float32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROFILES = {
        "paper": dict(n_sims=1000, max_rl=3000, epochs=3000, patience=60, calib_runs=300, calib_len=1500, phis=[0.0, 0.25, 0.5, 0.75, 0.95], windows=[8, 12, 16, 20, 24]),
}
CF = dict(PROFILES["paper"])
DELTAS = [0.0, 0.5, 1.0, 2.0, 3.0]
SHIFTS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
CASES = {"papermaking": dict(phi=0.8981, s2=0.1059), "viscosity": dict(phi=0.8615, s2=0.0934)}

# -------------- PAPER RESULTS (FOR COMPARISON) -----------------------------------

PAPER_T2 = {
    0.00: dict(thr=0.523, ARL=[372.33, 31.73, 10.86, 1.23, 1.00], SRL=[168.44, 19.499, 8.314, 0.621, 0.032]),
    0.25: dict(thr=0.480, ARL=[369.78, 30.83, 5.29, 1.16, 1.00], SRL=[168.62, 24.84, 5.54, 0.48, 0.03]),
    0.50: dict(thr=0.387, ARL=[371.74, 30.25, 7.36, 1.15, 1.00], SRL=[169.00, 22.16, 6.09, 0.61, 0.03]),
    0.75: dict(thr=0.241, ARL=[371.75, 112.60, 33.98, 1.24, 1.00], SRL=[167.27, 52.53, 34.34, 1.85, 0.00]),
    0.95: dict(thr=0.125, ARL=[372.38, 129.19, 73.58, 4.41, 1.01], SRL=[169.50, 47.84, 64.46, 20.54, 0.35]),
}
PAPER_T3 = {0.475: dict(thr=0.510, ARL=[371.76, 55.09, 12.88, 1.98, 1.02])}
PAPER_T45 = {
    "papermaking": {8: [135.089, 111.847, 58.596, 7.317, 1.813, 1.000, 371.993, 0.161],
                    12: [134.212, 107.653, 58.140, 13.299, 1.870, 1.000, 371.914, 0.149],
                    16: [128.775, 105.79, 56.455, 13.556, 2.093, 1.056, 371.336, 0.1665],
                    20: [127.680, 101.770, 54.544, 15.407, 2.178, 1.125, 369.982, 0.191],
                    24: [123.351, 98.258, 39.567, 14.269, 2.877, 1.150, 372.247, 0.176]},
    "viscosity": {8: [138.673, 128.732, 69.831, 26.292, 6.245, 1.328, 369.528, 0.187],
                  12: [136.271, 120.075, 78.042, 31.564, 6.326, 1.367, 370.813, 0.1874],
                  16: [135.063, 119.181, 94.637, 38.525, 6.539, 1.426, 369.790, 0.210],
                  20: [128.097, 115.909, 79.621, 32.064, 8.577, 1.656, 371.530, 0.1965],
                  24: [127.929, 113.067, 79.780, 33.275, 10.877, 2.050, 370.245, 0.1959]},
}
PAPER_FIT_ERR = {"papermaking": 17.5492, "viscosity": 14.6396}
PAPER_SUNSPOT_ERR = 5.7715  

# -------------- DATA -----------------------------------

def simulate_ar1(n_runs, length, phi, sd = 1.0, delta = 0.0, shift_at = None, rng = None):
    rng = rng if rng is not None else np.random.default_rng()

    sd_eps = sd * np.sqrt(1.0 - phi ** 2)
    eps = rng.normal(loc = 0.0, scale = sd_eps, size = (n_runs, length))

    shift = np.zeros(length)
    shift[shift_at - 1:] = delta * sd

    x = np.empty((n_runs, length))
    x[:, 0] = rng.normal(loc = 0.0, scale = sd, size = n_runs)
    for t in range(1, length):
        x[:, t] = phi * x[:. t - 1] + eps[:, t]
        x[:, t] += shift[t]

    return x

def make_windows(x, n):
    return x.unfold(1, n, 1)[:, :-1], x[:, n:]

class MinMax:
    def fit(self, x):
        self.lo, self.hi = float(x.min()), float(x.max())
        return self

    def __call__(self, x):
        return (x - self.lo) / (self.hi - self.lo)

# -------------- MODEL -----------------------------------

class LayerRecurrentNet(nn.Module):
    def __init__(self, n_in = N_WIN, hidden = HIDDEN, delays = DELAYS):
        super().__init__()
        self.window, self.hidden, self.delays, self.max_delay = n_in, hidden, tuple(delays), max(delays)
        self.W_hx = nn.Linear(n_in, hidden)
        self.W_hh = nn.ModuleList([nn.Linear(hidden, hidden, bias = False) for _ in delays])
        self.W_oh = nn.Linear(hidden, 1)
        for lin in self.W_hh:
            nn.init.orthogonal_(lin.weight, gain = 0.3)

    def forward(self, X, state = None):
        B, T, _ = X.shape
        if state is None:
            p = next(self.parameters())
            state = torch.zeros(B, self.max_delay, self.hidden, device = p.device, dtype = p.dtype)
        hist = [state[:, i] for i in range(self.max_delay)]
        U = self.W_hx(X)
        hs = []
        for t in range(T):
            pre = U[:, t]
            for d, lin in zip(self.delays, self.W_hh):
                pre = pre + lin(hist[-d])
            h = torch.tanh(pre)
            hist = (hist + [h])[-self.max_delay:]
            hs.append(h)
        return self.W_oh(torch.stack(hs, dim = 1)).squeeze(-1), torch.stack(hist, dim = 1)

def train_rnn(xs_tr, xs_va, n, seed, verbose = True):
    torch.manual_seed(seed)
    to_t = lambda a: torch.as_tensor(a, dtype = DTYPE, device = DEVICE)
    Xt, yt = make_windows(to_t(xs_tr), n)
    Xv, yv = make_windows(to_t(xs_va), n)
    model = LayerRecurrentNet(n).to(DEVICE, DTYPE)
    opt = torch.optim.Adam(model.parameters(), lr = LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor = 0.5, patience = 25, min_lr = 1e-5)
    mse, N = nn.MSELoss(), Xt.shape[1]
    chunks = [(a, min(a + BATCH, N)) for a in range(0, N, BATCH)]
    best, best_sd, bad, t0 = float("inf"), None, 0, time.time()
    for epoch in range(1, CF["epochs"] + 1):
        model.train(); state, tot = None, 0.0
        for a, b in chunks:
            opt.zero_grad(set_to_none=True)
            pred, state = model(Xt[:, a:b], state)
            state = state.detach()
            loss = mse(pred, yt[:, a:b]); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item() * (b - a)
        tr = tot / N
        model.eval()
        with torch.no_grad():
            val = mse(model(Xv)[0], yv).item()
        sched.step(val)
        if val < best - 1e-7:
            best, bad, best_sd = val, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if tr <= GOAL_MSE or (CF["patience"] and bad >= CF["patience"]):
            break
    model.load_state_dict(best_sd)
    if verbose:
        print(f"    trained n={n}: {epoch} epochs, train MSE {tr:.5f}, best val MSE {best:.5f} ({time.time() - t0:.0f}s)", flush=True)
    return model.eval()


@torch.no_grad()
def residuals(model, xs, chunk = 250):
    out = []
    for i in range(0, xs.shape[0], chunk):
        xt = torch.as_tensor(xs[i:i + chunk], dtype = DTYPE, device = DEVICE)
        X, y = make_windows(xt, model.window)
        out.append((y - model(X)[0]).cpu().numpy())
    return np.concatenate(out)

# -------------- CHART: THRESHOLD FOR ARL0 = 370 -----------------------------------

def build_chart(phi, n, rng, sd = 1.0, seed = 0, verbose = True):
    L = n + N_TRAIN
    x_tr, x_va = simulate_ar1(1, L, phi, sd, rng=rng), simulate_ar1(1, L, phi, sd, rng = rng)
    sc = MinMax().fit(x_tr)
    model = train_rnn(sc(x_tr), sc(x_va), n, seed, verbose)
    r = residuals(model, sc(simulate_ar1(CF["calib_runs"], CF["calib_len"], phi, sd, rng=rng)))[:, WARMUP:]
    center = float(r.mean())
    limit = float(np.quantile(np.abs(r - center), 1.0 - 1.0 / ARL0))
    return dict(model = model, sc = sc, n = n, phi = phi, sd = sd, center = center, limit = limit, xs_tr = sc(x_tr))

def run_stats(ch, delta, rng):
    x = simulate_ar1(CF["n_sims"], SHIFT_AT - 1 + CF["max_rl"], ch["phi"], ch["sd"], delta, SHIFT_AT, rng)
    res = residuals(ch["model"], ch["sc"](x))
    alarm = np.abs(res[:, SHIFT_AT - 1 - ch["n"]:] - ch["center"]) > ch["limit"]
    hit = alarm.any(axis = 1)
    rl = np.where(hit, alarm.argmax(axis = 1) + 1, alarm.shape[1])
    return dict(ARL = rl.mean(), SRL = rl.std(ddof = 1), detect = 100.0 * (rl == 1).mean(), censored = 1.0 - hit.mean())

# -------------- EXPERIMENTS -----------------------------------

def table_phi(phis, paper, title, fname, out, charts_out=None):
    rows = []
    for phi in phis:
        print(f"  Phi = {phi}", flush=True)
        rng = np.random.default_rng(SEED + int(1000 * phi))
        ch = build_chart(phi, N_WIN, rng, seed=int(1000 * phi) + 1)
        if charts_out is not None:
            charts_out[phi] = ch
        for i, d in enumerate(DELTAS):
            s = run_stats(ch, d, rng)
            p = paper.get(phi)
            rows.append({"Phi": phi, "delta": d, "ARL": round(s["ARL"], 2), "SRL": round(s["SRL"], 2),
                         "Threshold": round(ch["limit"], 3) if d == 0 else "",
                         "ARL (paper)": p["ARL"][i] if p else "",
                         "SRL (paper)": p["SRL"][i] if p and "SRL" in p else "",
                         "Threshold (paper)": p["thr"] if p and d == 0 else ""})
            print(f"    delta={d}: ARL {s['ARL']:.2f}  SRL {s['SRL']:.2f}", flush=True)
    df = pd.DataFrame(rows)
    print(f"\n{title}\n" + df.to_string(index=False) + "\n")
    df.to_csv(os.path.join(out, fname), index=False)
    return df

def window_sensitivity(case, out):
    p = CASES[case]
    sd = math.sqrt(p["s2"] / (1 - p["phi"] ** 2))
    rng = np.random.default_rng(SEED)
    arl, det, thr, chart24 = {}, {}, {}, None
    for n in CF["windows"]:
        print(f"  {case}: window {n}", flush=True)
        ch = build_chart(p["phi"], n, rng, sd=sd, seed=n)
        thr[n] = ch["limit"]
        if n == N_WIN:
            chart24 = ch
        for d in [0.0] + SHIFTS:
            s = run_stats(ch, d, rng)
            arl[(n, d)], det[(n, d)] = s["ARL"], s["detect"]
    cols = SHIFTS + [0.0]
    ours = pd.DataFrame([[arl[(n, d)] for d in cols] + [thr[n]] for n in CF["windows"]],
                        index=pd.Index(CF["windows"], name="Window size"),
                        columns=[f"{d} sigma" if d else "0.0 (in-control)" for d in cols] + ["Threshold"]).round(3)
    paper = pd.DataFrame([PAPER_T45[case][n] for n in CF["windows"]], index=ours.index, columns=ours.columns)
    tno = 4 if case == "papermaking" else 5
    print(f"\nTable {tno} (our): ARL of the RNN chart for different window sizes, {case}\n{ours.to_string()}")
    print(f"\nTable {tno} (paper)\n{paper.to_string()}\n")
    ours.to_csv(os.path.join(out, f"table{tno}_{case}_our.csv")); paper.to_csv(os.path.join(out, f"table{tno}_{case}_paper.csv"))
    fig, ax = plt.subplots(figsize=(6, 4))
    for n in CF["windows"]:
        ax.plot(SHIFTS, [det[(n, d)] for d in SHIFTS], marker="^", label=f"Window={n}")
    ax.set(xlabel="Shift (in sigma)", ylabel="Detection rate (%)", title=f"Fig. {tno + 3}: detection rate, {case} (alarm at first shifted point)")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig{tno + 3}_detection_rate_{case}.png"), dpi=150); plt.close(fig)
    return chart24

def single_run_charts(case, ch, out, seed = 7):
    rng = np.random.default_rng(seed)
    n = ch["n"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    for ax, d in zip(axes, (1.0, 2.0)):
        x = simulate_ar1(1, 200 + n, ch["phi"], ch["sd"], d, SHIFT_AT, rng)
        res = residuals(ch["model"], ch["sc"](x))[0]
        win = np.arange(1, len(res) + 1)
        alarm = np.abs(res - ch["center"]) > ch["limit"]
        first_ooc = SHIFT_AT - n                                
        post = win[alarm & (win >= first_ooc)]
        ax.plot(win, res, "-o", ms=2.5, lw=.8)
        ax.scatter(win[alarm], res[alarm], color="red", s=20, zorder=5)
        for s in (1, -1):
            ax.axhline(ch["center"] + s * ch["limit"], color="crimson")
        ax.axvline(first_ooc, color="darkorange", ls=":")
        ax.set(xlabel="Window number", ylabel="Residual",
               title=f"{case}: shift = {d} sigma at t = {SHIFT_AT}; threshold {ch['limit']:.3f}; first alarm after shift: "
                     f"window {post[0] if len(post) else 'none'} (first shifted window = {first_ooc})")
        ax.title.set_fontsize(8); ax.grid(alpha=.3)
        print(f"  {case}, shift {d} sigma: first alarm at window {post[0] if len(post) else 'none'} (shifted window {first_ooc})")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"fig{15 if case == 'papermaking' else 16}_rnn_chart_{case}.png"), dpi=150); plt.close(fig)
    fresh = ch["sc"](simulate_ar1(1, n + N_TRAIN, ch["phi"], ch["sd"], rng=rng))
    return dict(case=case, **{"sum|err| train": np.abs(residuals(ch["model"], ch["xs_tr"])).sum(),
                              "sum|err| fresh": np.abs(residuals(ch["model"], fresh)).sum(),
                              "paper (RNN)": PAPER_FIT_ERR[case]})

def sunspot(out, n=12, n_train=100, n_test=77):
    try:
        from statsmodels.datasets import sunspots
    except ImportError:
        print("  statsmodels not installed -> skipping sunspot (pip install statsmodels)"); return
    df = sunspots.load_pandas().data
    s = df.loc[df["YEAR"].between(1700, 1979), "SUNACTIVITY"].to_numpy(float)[: n + n_train + n_test][None, :]
    sc = MinMax().fit(s[:, : n + n_train])
    xs = sc(s)
    model = train_rnn(xs[:, : n + n_train], xs[:, : n + n_train], n, 0)       
    with torch.no_grad():
        X, y = make_windows(torch.as_tensor(xs, dtype=DTYPE, device=DEVICE), n)
        pred = model(X)[0][:, n_train:].cpu().numpy()[0]                     
    true = y[:, n_train:].cpu().numpy()[0]
    err = np.abs(true - pred).sum()
    print(f"  Sunspot test sum|error| (RNN): ours {err:.4f} | paper {PAPER_SUNSPOT_ERR}")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(true, label="true"); ax.plot(pred, "--", color="red", label="RNN prediction")
    ax.set(title=f"Fig. 22 (RNN): sunspot test set, sum|error| = {err:.3f}", xlabel="test sample"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig22_sunspot_rnn.png"), dpi=150); plt.close(fig)
    pd.DataFrame([{"sum|error| ours": round(err, 4), "paper (RNN)": PAPER_SUNSPOT_ERR}]).to_csv(os.path.join(out, "sunspot_error.csv"), index=False)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=PROFILES, default="quick")
    ap.add_argument("--only", nargs="*", choices=["table2", "table3", "window", "fig15", "sunspot"], help="default: all")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    CF.update(PROFILES[a.profile]); os.makedirs(a.out, exist_ok=True)
    todo = set(a.only or ["table2", "table3", "window", "fig15", "sunspot"])
    if "fig15" in todo:
        todo.add("window")                                          
    print(f"profile={a.profile} device={DEVICE} settings={CF}")
    t0 = time.time()
    charts = {}
    if "table2" in todo:
        print("[Table 2]"); table_phi(CF["phis"], PAPER_T2, "Table 2 (RNN): ARL, SRL and threshold", "table2_rnn.csv", a.out, charts)
    if "table3" in todo:
        print("[Table 3]"); table_phi([0.475], PAPER_T3, "Table 3 (RNN column, Phi = 0.475; Phi = 0 and 0.95 are in Table 2)", "table3_rnn.csv", a.out)
    chart24 = {}
    if "window" in todo:
        for case in CASES:
            print(f"[Tables 4/5, Figs 7/8: {case}]"); chart24[case] = window_sensitivity(case, a.out)
    if "fig15" in todo:
        print("[Figs 15/16 and fitting error]")
        fit = [single_run_charts(c, ch, a.out) for c, ch in chart24.items() if ch is not None]
        if fit:
            df = pd.DataFrame(fit).round(4); print("\nSec. 4.6.1 fitting error (RNN)\n" + df.to_string(index=False) + "\n")
            df.to_csv(os.path.join(a.out, "fit_error_rnn.csv"), index=False)
    if "sunspot" in todo:
        print("[Sunspot]"); sunspot(a.out)
    print(f"done in {time.time() - t0:.0f}s; files in ./{a.out}/")


if __name__ == "__main__":
    main()

