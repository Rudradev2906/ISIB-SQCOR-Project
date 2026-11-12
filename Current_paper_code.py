from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
import torch.nn as nn
import torch.optim as optim
from scipy import stats
from scipy.signal import lfilter
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import lilliefors
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
BASE_OUT_DIR = Path("figures")
OUT_DIR = BASE_OUT_DIR           

SIM = dict(T=1000, C=0.5, phi=0.7, lam=1.0, x0=10.0, seed=42)

SCENARIOS = [
    dict(name="csv_normal", label="CSV data (normal)",
         source="csv", path="Gunjan_data.csv", column="x_t",
         USL=90, LSL=80, TARGET=85),
    dict(name="simulated_exponential",
         label="Simulated AR(1), exponential innovations (non-normal)",
         source="simulate", column="x_t",
         USL=5.5, LSL=4.5, TARGET=None),
]

USL = LSL = TARGET = None


TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
WINDOW = 10
HIDDEN = 20
EPOCHS = 500
LR = 0.005
LOG_EVERY = 50
SEED = 42

EVAL_SET = "all"

HIST_STEP = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------------------------
def save_fig(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_series(path: str, column: str) -> np.ndarray:
    df = pd.read_csv(path)
    return np.asarray(pd.to_numeric(df[column]), dtype=float)


def simulate_ar1_exponential(T: int, C: float, phi: float, lam: float,
                             x0: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.exponential(scale=1.0 / lam, size=T)      
    u = C + eps
    u[0] = x0                                            
    return lfilter([1.0], [1.0, -phi], u)                


def get_data(cfg: dict) -> np.ndarray:
    if cfg["source"] == "simulate":
        x = simulate_ar1_exponential(**SIM)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({cfg["column"]: x}).to_csv(OUT_DIR / "simulated_data.csv", index=False)
        return x
    if cfg["source"] == "csv":
        return load_series(cfg["path"], cfg["column"])
    raise ValueError('source must be "simulate" or "csv"')


def set_spec(cfg: dict) -> None:
    global USL, LSL, TARGET
    USL, LSL, TARGET = cfg["USL"], cfg["LSL"], cfg["TARGET"]


def set_output_dir(path: Path) -> None:
    global OUT_DIR
    OUT_DIR = path
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def moment_indices_from(mean, sd):
    out = {
        "mean": mean,
        "sd": sd,
        "Cp": (USL - LSL) / (6 * sd),
        "Cpk": min((USL - mean) / (3 * sd), (mean - LSL) / (3 * sd)),
    }
    if TARGET is not None:
        out["Cpm"] = (USL - LSL) / (6 * np.sqrt(sd**2 + (mean - TARGET) ** 2))
    return out


def capability_indices(series: np.ndarray) -> dict[str, float]:
    return moment_indices_from(series.mean(), series.std(ddof=1))


def percentile_indices(series: np.ndarray) -> dict[str, float]:
    lo, med, hi = np.percentile(series, [0.135, 50, 99.865])
    return {
        "X_0.135%": lo,
        "median": med,
        "X_99.865%": hi,
        "Cnp": (USL - LSL) / (hi - lo),
        "Cnpk": min((USL - med) / (hi - med), (med - LSL) / (med - lo)),
    }


def true_process_values(n_big: int = 5_000_000) -> tuple[dict, dict]:
    C, phi, lam = SIM["C"], SIM["phi"], SIM["lam"]
    mean = (C + 1.0 / lam) / (1.0 - phi)
    sd = 1.0 / (lam * np.sqrt(1.0 - phi**2))
    rng = np.random.default_rng(SIM["seed"] + 1)
    u = C + rng.exponential(scale=1.0 / lam, size=n_big + 1000)
    big = lfilter([1.0], [1.0, -phi], u)[1000:]        
    return moment_indices_from(mean, sd), percentile_indices(big)


def report_series(label: str, series: np.ndarray, acf_fig_name: str) -> None:
    print(f"--- {label} ---")
    print(f"ACF: {acf(series)}")
    for key, value in {**capability_indices(series), **percentile_indices(series)}.items():
        print(f"{key}: {value:.6f}")
    print()
    save_fig(plot_acf(series, alpha=0.05, title=label), acf_fig_name)


def capability_tables(series_by_label: dict[str, np.ndarray],
                      truth: tuple[dict, dict] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    moment = {label: capability_indices(s) for label, s in series_by_label.items()}
    pct = {label: percentile_indices(s) for label, s in series_by_label.items()}
    if truth is not None:
        moment = {"TRUE (population)": truth[0], **moment}
        pct = {"TRUE (population)": truth[1], **pct}
    return pd.DataFrame(moment).T, pd.DataFrame(pct).T


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


# ----------------------------------------------------------------------------
# AR model
# ----------------------------------------------------------------------------
def fit_ar1(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    result = ARIMA(x, order=(1, 0, 0)).fit()
    residuals = np.asarray(result.resid)
    return x - residuals, residuals


# ----------------------------------------------------------------------------
# LSTM on the residuals
# ----------------------------------------------------------------------------
@dataclass
class MinMax:
    lo: float
    hi: float

    @classmethod
    def fit(cls, a: np.ndarray) -> "MinMax":
        return cls(float(a.min()), float(a.max()))

    def transform(self, a: np.ndarray) -> np.ndarray:
        return (a - self.lo) / (self.hi - self.lo)

    def inverse(self, a: np.ndarray) -> np.ndarray:
        return a * (self.hi - self.lo) + self.lo


def make_windows(series: np.ndarray, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    if len(series) <= window:
        raise ValueError("Data length must be greater than window size")
    windows = np.lib.stride_tricks.sliding_window_view(series, window)[:-1]
    X = torch.tensor(windows.copy(), dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor(series[window:], dtype=torch.float32)
    return X.to(DEVICE), y.to(DEVICE)


class LSTMRegressor(nn.Module):
    def __init__(self, hidden_size: int = HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 10),
            nn.ReLU(),
            nn.Linear(10, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def train_lstm(net, X_train, y_train, X_val, y_val) -> None:
    optimizer = optim.Adam(net.parameters(), lr=LR)
    criterion = nn.MSELoss()

    for epoch in range(1, EPOCHS + 1):
        net.train()
        optimizer.zero_grad()
        loss = criterion(net(X_train), y_train)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        optimizer.step()

        if epoch % LOG_EVERY == 0:
            net.eval()
            with torch.no_grad():
                val_loss = criterion(net(X_val), y_val)
            print(f"Epoch {epoch:4d} | Train loss: {loss.item():.5f} | Val loss: {val_loss.item():.5f}")


def fit_lstm(name: str, series: np.ndarray, train_end: int, val_end: int):
    torch.manual_seed(SEED)                      
    train, val = series[:train_end], series[train_end:val_end]
    scaler = MinMax.fit(train)
    X_train, y_train = make_windows(scaler.transform(train), WINDOW)
    X_val, y_val = make_windows(scaler.transform(val), WINDOW)

    print(f"\n=== Training LSTM: {name} ===")
    net = LSTMRegressor().to(DEVICE)
    train_lstm(net, X_train, y_train, X_val, y_val)
    return net, scaler


def predict_full(net, scaler: MinMax, series: np.ndarray) -> np.ndarray:
    X, _ = make_windows(scaler.transform(series), WINDOW)
    net.eval()
    with torch.no_grad():
        pred_scaled = net(X).cpu().numpy()
    return scaler.inverse(pred_scaled)


def accuracy_table(actual: np.ndarray, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = {}
    for label, p in preds.items():
        rows[label] = {"RMSE": rmse(actual, p), "MAE": float(np.mean(np.abs(actual - p)))}
    table = pd.DataFrame(rows).T
    table["RMSE vs ARIMA (%)"] = (table["RMSE"] / table.loc["ARIMA only", "RMSE"] - 1) * 100
    return table


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
STYLES = {
    "Actual":     dict(color="black",  lw=2,   ls="-"),
    "ARIMA only": dict(color="tab:blue",   lw=1.5, ls="-."),
    "LSTM only":  dict(color="tab:green",  lw=1.5, ls=":"),
    "AR + LSTM":  dict(color="red",    lw=2,   ls="--"),
}


def plot_actual_vs_pred(time_idx, actual, preds: dict, name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(time_idx, actual, label="Actual", **STYLES["Actual"])
    for label, values in preds.items():
        ax.plot(time_idx, values, label=label if label != "AR + LSTM" else "AR + RNN Prediction",
                **STYLES[label])
    ax.set(xlabel="Time", ylabel="Value", title=title)
    ax.legend(loc="upper left", frameon=False)
    save_fig(fig, name)


def plot_qq(final_pred) -> None:
    fig = sm.qqplot(final_pred, line="q")
    fig.axes[0].set_title("Q-Q Plot of final_pred")
    save_fig(fig, "qq_final_pred.png")


def normality_tests(final_pred) -> None:
    mu, sd = final_pred.mean(), final_pred.std(ddof=1)
    ks = stats.kstest(final_pred, stats.norm(loc=mu, scale=sd).cdf)
    lil = lilliefors(final_pred, dist="norm")
    print(f"KS test (mean/sd estimated from data):  D = {ks.statistic:.4f}, p = {ks.pvalue:.4f}")
    print(f"Lilliefors-corrected KS test:           D = {lil[0]:.4f}, p = {lil[1]:.4f}\n")


def plot_histogram(final_pred, step: float = HIST_STEP) -> None:
    lo = np.floor(final_pred.min() / step) * step
    hi = np.ceil(final_pred.max() / step) * step
    breaks = np.arange(lo, hi + step / 2, step)
    fig, ax = plt.subplots()
    ax.hist(final_pred, bins=breaks, density=True, color="0.8", edgecolor="0.4")
    xs = np.linspace(breaks[0], breaks[-1], 400)
    ax.plot(xs, stats.norm.pdf(xs, final_pred.mean(), final_pred.std(ddof=1)), color="red", lw=2)
    ax.set(xlim=(breaks[0], breaks[-1]), xlabel="Value", title="Histogram of final_pred")
    ax.set_ylabel("Density")
    save_fig(fig, "hist_final_pred.png")


def plot_series(x: np.ndarray, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(np.arange(len(x)), x, color="black", lw=0.8)
    ax.set(xlabel="Time Step", ylabel="Value of X_t", title=title)
    save_fig(fig, "series.png")


def plot_pacf_pair(actual, hybrid_residuals, max_lag: int = 30) -> None:
    allowed = len(actual) // 2 - 1
    if max_lag > allowed:
        print(f"Note: only {len(actual)} points, so PACF lags capped at {allowed} (requested {max_lag}).")
        max_lag = allowed
    for series, title, name in [
        (hybrid_residuals, "PACF After AR + RNN", "pacf_after_ar_rnn.png"),
        (actual, "PACF of Raw Data", "pacf_raw_data.png"),
    ]:
        fig, ax = plt.subplots()
        plot_pacf(series, lags=max_lag, alpha=0.05, zero=False, method="ywm", ax=ax, title=title)
        ax.set_ylim(-0.5, 0.5)
        save_fig(fig, name)


def plot_nn_test(y_true_scaled, y_pred_scaled, label: str = "Test Set") -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    idx = np.arange(1, len(y_true_scaled) + 1)
    ax.plot(idx, y_true_scaled, color="black", lw=1.5, label="Actual Residuals")
    ax.plot(idx, y_pred_scaled, color="blue", lw=1.5, ls="--", label="NN Prediction")
    ax.set(title=f"Window {WINDOW}: {label} Performance",
           xlabel=f"Time Step ({label})", ylabel="Rescaled Residual Value")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    save_fig(fig, "nn_test_performance.png")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def show(title: str, table: pd.DataFrame, csv_name: str) -> None:
    print(f"\n{title}")
    print(table.to_string(float_format=lambda v: f"{v:.6f}"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / csv_name)


def run_scenario(cfg: dict, x: np.ndarray, truth: tuple[dict, dict] | None):
    n = len(x)
    print(f"Length of time series: {n}\n")
    plot_series(x, cfg["label"])
    report_series("Series x", x, "acf_plot_of_series_x.png")

    ar_fitted, res_ar = fit_ar1(x)
    report_series("Fitted AR series", ar_fitted, "acf_plot_of_fitted_series.png")
    save_fig(plot_acf(res_ar, alpha=0.05, title="AR residuals"), "acf_plot_of_residual_series.png")

    train_end, val_end = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    print(f"Device: {DEVICE}")
    print(f"Train: {train_end} | Val: {val_end - train_end} | Test: {n - val_end}")

    net_res, scaler_res = fit_lstm("AR residuals (hybrid)", res_ar, train_end, val_end)
    net_x, scaler_x = fit_lstm("original series (LSTM only)", x, train_end, val_end)

    res_pred = predict_full(net_res, scaler_res, res_ar)     
    idx = np.arange(WINDOW, n)                                
    actual_all = x[WINDOW:]
    preds_all = {
        "ARIMA only": ar_fitted[WINDOW:],
        "LSTM only": predict_full(net_x, scaler_x, x),
        "AR + LSTM": ar_fitted[WINDOW:] + res_pred,
    }

    test_mask = idx >= val_end
    show(f"Out-of-sample RMSE/MAE on the test segment ({test_mask.sum()} points):",
         accuracy_table(actual_all[test_mask], {k: v[test_mask] for k, v in preds_all.items()}),
         "accuracy_test_segment.csv")

    if EVAL_SET == "all":
        mask = np.ones_like(idx, dtype=bool)
    elif EVAL_SET == "test":
        mask = test_mask
    else:
        raise ValueError('EVAL_SET must be "all" or "test"')
    time_idx = idx[mask] + 1                                
    actual = actual_all[mask]
    preds = {k: v[mask] for k, v in preds_all.items()}
    n_pred = int(mask.sum())
    print(f"\nEvaluation set '{EVAL_SET}': {n_pred} points "
          f"(time {time_idx[0]} to {time_idx[-1]})")

    show(f"One-step-ahead accuracy on the {n_pred} evaluated points:",
         accuracy_table(actual, preds), "accuracy_eval_set.csv")

    moment_tbl, pct_tbl = capability_tables(
        {f"Actual (full series, n={n})": x,
         f"Actual (evaluated {n_pred} pts)": actual,
         **preds},
        truth,
    )
    show(f"Moment-based capability (USL={USL}, LSL={LSL}, T={TARGET});",
         moment_tbl, "capability_moment_based.csv")
    show(f"Percentile-based capability (Cnp, Cnpk);",
         pct_tbl, "capability_percentile_based.csv")

    plot_actual_vs_pred(time_idx, actual, preds, "actual_vs_predicted_all_models.png",
                        "Actual vs One-Step-Ahead Predictions")
    final_pred = preds["AR + LSTM"]
    plot_actual_vs_pred(time_idx, actual, {"AR + LSTM": final_pred},
                        "actual_vs_predicted.png", "AR + RNN Model: Actual vs Predicted")

    plot_qq(final_pred)
    normality_tests(final_pred)
    plot_histogram(final_pred)
    plot_pacf_pair(actual, actual - final_pred)

    plot_nn_test(scaler_res.transform(res_ar[WINDOW:][mask]),
                 scaler_res.transform(res_pred[mask]),
                 "Full Series" if EVAL_SET == "all" else "Test Set")
    return moment_tbl, pct_tbl


def main() -> None:
    np.random.seed(SEED)

    results = {}
    for cfg in SCENARIOS:
        set_spec(cfg)
        set_output_dir(BASE_OUT_DIR / cfg["name"])
        print("\n" + "=" * 90)
        print(f"SCENARIO: {cfg['label']}")
        print(f"Specification limits: LSL={LSL}, USL={USL}, target={TARGET}")
        if cfg["source"] == "simulate":
            print(f"Simulation: {SIM}")
        print("=" * 90)

        x = get_data(cfg)
        truth = true_process_values() if cfg["source"] == "simulate" else None
        results[cfg["name"]] = run_scenario(cfg, x, truth)

    # Side-by-side summary of the four indices across scenarios
    set_output_dir(BASE_OUT_DIR)
    summary = pd.concat(
        {name: pd.concat([m[["Cp", "Cpk"]], p[["Cnp", "Cnpk"]]], axis=1)
         for name, (m, p) in results.items()},
        names=["scenario"],
    )
    show("SUMMARY (Cp, Cpk moment-based | Cnp, Cnpk percentile-based). ", summary, "summary_across_scenarios.csv")


if __name__ == "__main__":
    main()
