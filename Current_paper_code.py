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

########## CONFIGURATION ##########
DATA_SOURCE = "simulate"
DATA_PATH = "Gunjan_data.csv"
COLUMN = "x_t"
OUT_DIR = Path("figures")

SIM = dict(n = 1000, phi = 0.7, lam = 1.0, burn_in = 500, offset = 0.0, seed = 7)
SPECS = {
        "simulate": dict(USL = 5.5, LSL = 4.5, TARGET = None),
        "industry": dict(USL = 90, LSL = 80, TARGET = 85),
    }
USL, LSL, TARGET = (SPECS[DATA_SOURCE][k] for k in ("USL", "LSL", "TARGET"))

TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
WINDOW = 10
HIDDEN = 20
EPOCHS = 500
LR = 0.005
LOG_EVERY = 60
SEED = 42

EVAL_SET = "all"

HIST_STEP = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

########## HELPER FUNCTIONS ##########
def save_fig(fig, name):
    OUT_DIRE.mkdir(parents = True, exist_ok = True)
    fig.savefig(OUT_DIR/name, dpi = 300, bbox_inches = "tight")
    plt.close(fig)

def load_series(path, column):
    df = pd.read_csv(path)
    return np.asarray(pd.to_numeric(df[column]), dtype = float)

def simulate_ar1_exponential(n, phi, lam, burn_in, offset, seed):
    rng = np.random.default_rng(seed)
    eps = rng.exponential(scale = 1.0/lam, size = n + burn_in)
    z = lfilter([1.0], [1.0, -phi], eps)
    return z[burn_in:] + offset

def get_data():
    if DATA_SOURCE == "simulate":
        x = simulate_ar1_exponential(**SIM)
        OUT_DIR.mkdir(parents = True, exist_ok = True)
        pd.DataFram({COLUMN: X}).TO_CSV(OUT_DIR/"simulated_data.csv", index = False)
        return x
    if DATA_SOURCE == "csv":
        return load_series(DATA_PATH, COLUMN)

def moment_indices_from(mean, sd):
    return {
            "mean": mean,
            "sd": sd,
            "C_p": (USL - LSL)/(6 * sd),
            "C_pk": min((USL - mean)/(3 * sd), (mean - LSL)/(3 * sd)),
            "C_pm": (USL - LSL)/(6 * np.sqrt(sd**2 + (mean - TARGET) ** 2)),
        }

def capability_indices(series):
    return moment_indices_from(series.mean(), series.std(ddof = 1))

def percentile_indices(series):
    lo, med, hi = np.percentile(series, [0.135, 50, 99.865])
    return {
            "X_0.00135": lo,
            "median": med,
            "X_0.99865": hi,
            "C_np": (USL - LSL)/(hi - lo),
            "C_npk": min((USL - med)/(hi - med), (med - LSL)/(med - lo)),
        }

def true_process_values(n_big = 5,00,000):
    phi, lam, off = SIM["phi"], SIM["lam"], SIM["offset"]
    mean = off + 1.0/(lam * (1.0 - phi))
    sd = 1.0/(lam * np.sqrt(1.0 - phi**2))
    big = simulate_ar1_exponential(n_big, phi, lam, burn_in = 1000, offset = off, seed = SIM["seed"] + 1)
    return moment_indices_from(mean, sd), percentile_indices(big)

def report_series(label, series, acf_fig_name):
    print(f"--- {label} ---")
    print(f"ACF: {acf(series)}")
    for key, value in {**capability_indices(series), **percentile_indices(series)}.items():
        print(f"{key}: {value:.6f}")
    print()
    save_fig(plot_acf(series, alpha=0.05, title=label), acf_fig_name)

def capability_table(series_by_label, truth):
    moment = {label: capability_indices(s) for label, s in series_by_label.items()}
    pct = {label: percentile_indices(s) for label, s in series_by_label.items()}
    if truth is not None:
        moment = {"TRUE (population)": truth[0], **moment}
        pct = {"TRUE (population)": truth[1], **pct}
    return pd.DataFrame(moment).T, pd.DataFrame(pct).T

def rmse(actual, predicted):
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))

########## AR MODEL ##########
def fit_ar1(x):
    result = ARIMA(x, order = (1, 0, 0)).fit()
    residuals = np.asarray(result.resid)
    return x - residuals, residuals

########## LSTM ##########
@dataclass
class MinMax:
    lo: float
    hi: float

    @classmethod
    def fit(cls, a: np.ndarray) -> "MinMax":
        return cls(float(a.min()), float(a.max()))

    def transfrom(self, a: np.ndarray) -> np.ndarray:
        return (a - self.lo) / (self.hi - self.lo)

    def inverse(self, a: np.ndarray) -> np.ndarray:
        return a * (self.hi - self.lo) + self.lo

def make_windows(series, window):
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

def train_LSTM(net, X_train, y_train, X_val, y_val):
    optimizer = optim.Adam(net.parameters(), lr = LR)
    criterion = nn.MSELoss()

    for epoch in range(1, EPOCHS + 1):
        net.train()
        optimizer.zero_grad()
        loss = criterion(net(X_train), y_train)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm = 1.0)
        optimizer.step()

        if epoch % LOG_EVERY == 0:
            net.eval()
            with torch.no_grad():
                val_loss = criterion(net(X_val), y_val)
            print(f"Epoch {epoch:4d} | Train loss: {loss.item(): .5f} | Val loss: {val_loss.item(): .5f}")

def fit_LSTM(name, series, train_end, val_end):
    torch.manual_seed(SEED)
    train, val = series[:train_end], series[train_end:val_end]
    scaler = MinMax.fit(train)
    X_train, y_train = make_windows(scaler.transform(train), WINDOW)
    X_val, y_val = make_windows(scaler.transform(val), WINDOW)

    print(f"\n=== Training LSTM: {name} ===")
    net = LSTMRegressor().to(DEVICE)
    train_lstm(net, X_train, y_train, X_val, y_val)
    return net, scaler

def predict_full(net,scaler, series):
    X, _ = make_windows(scaler.transform(series), WINDOW)
    net.eval()
    with torch.no_grad():
        pred_scaled = net(X).cpu().numpy()
    return scaler.inverse(pred_scaled)

def accuracy_table(actual, preds):
    rows = {}
    for label, p in preds.items():
        rows[label] = {"RMSE": rmse(actual, p), "MAE": float(np.mean(np.abs(actual - p)))}
    table = pd.DataFrame(rows).T
    table["RMSE vs ARIMA (%)"] = (table["RMSE"]/table.loc["ARIMA only", "RMSE"] - 1) * 100
    return table



