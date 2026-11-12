import os
import random
import warnings
import yfinance as yf
import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

import torch
import torch.nn as nn
import torch.optim as optim

# Select GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_DIR = Path("2018_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

####### STOCK INDEX DATA #######

INDEX_START = "1984-01-01" # From January 1985
INDEX_END = "2018-09-01"   # Till August 2018

tickers = {
    "N225": ("^N225", "1mo"),  # Nikkei 225
    "IXIC": ("^IXIC", "1mo"),  # NASDAQ Composite Index
    "HSI": ("^HSI", "1mo"),    # Hang Seng Index
    "GSPC": ("^GSPC", "1mo"),  # S&P Commodity Price Index
    "DJI": ("^DJI", "1mo"),    # Dow-Jones Index
    "DJI-W": ("^DJI", "1wk"),  # Dow-Jones Index (Weekly)"
}

def get_tickers(ticks, interval):
    raw_data = yf.Ticker(ticks).history(start = INDEX_START, end = INDEX_END, interval = interval, auto_adjust = False)
    column = raw_data["Adj Close"].dropna()
    column.index = column.index.tz_localize(None) # stripping timezone stamp
    if interval == "1mo":
        column.index = column.index.to_period("M")
    return column

####### ECONOMIC DATA #######

ECON_END = "2017-07" # Till July 2017
fred = {
    "MC": ("CPIMEDSL", "1967-01"),  # Medical care commodities
    "HO": ("CPIHOSSL", "1967-01"),  # Housing
    "ER": ("TWEXMMTH", "1967-08"),  # Trade-weighted U.S. Dollar Index
    "FB": ("CPIFABSL", "1967-01"),  # Food and Beverages
    "MS": ("M1SL", "1959-01"),      # M1 Money Stock
    "TR": ("CPITRNSL", "1947-01"),  # Transportation
}

def get_fred(series_id, start):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    read = pd.read_csv(url, index_col = 0, parse_dates = True).iloc[:, 0]
    clean = pd.to_numeric(read, errors = "coerce").dropna()
    clean.index = clean.index.to_period("M")
    return clean[start: ECON_END]

####### HELPER FUNCTIONS #######

def train_test_split_series(series, frac = 0.70, rounding = "ceil"):
    x = np.asarray(series, dtype = float)
    x = x[~np.isnan(x)]
    n = len(x)
    size = int(np.ceil(frac * n)) if rounding == "ceil" else int(frac * n)
    return x[:size], x[size:], size # [train, test, size]

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

####### ROLLING ARIMA #######

def rolling_arima(series, order = (5, 1, 0), frac = 0.70, rounding = "ceil", verbose = False):
    """
    Walk-forward ARIMA: at every test step, refit ARIMA(order) on all data seen so far, 
    forecast one step, then append the true observation to the history.
    """
    train, test, _ = train_test_split_series(series, frac, rounding)

    history = list(train)
    predictions = []

    for t in range(len(test)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(history, order = order)
            model_fit = model.fit()
            hat = model_fit.forecast()
        predictions.append(hat)
        
        observed = test[t]
        history.append(observed)

        if verbose and (t + 1) % 25 == 0:
            print(f" ARIMA Step {t + 1}/{len(test)}")

    predictions = np.asarray(predictions)
    return rmse(test, predictions), predictions, test

####### ROLLING LSTM #######

def _set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

class StatefulLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=4, output_size=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, output_size)
        self.hidden_state = None

    def reset_states(self):
        self.hidden_state = None

    def forward(self, x):
        out, self.hidden_state = self.lstm(x, self.hidden_state)
        self.hidden_state = tuple(h.detach() for h in self.hidden_state)
        out = self.linear(out[:, -1, :])
        return out

def fit_lstm(X, y, epochs, neurons):
    model = StatefulLSTM(input_size=X.shape[1], hidden_size=neurons, output_size=1).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters())

    X_t = torch.tensor(X, dtype=torch.float32, device=device).unsqueeze(1)  # (N, 1, features)
    y_t = torch.tensor(y, dtype=torch.float32, device=device).unsqueeze(1)  # (N, 1)

    model.train()
    for _ in range(epochs):
        model.reset_states()
        for i in range(len(X_t)):
            optimizer.zero_grad()
            output = model(X_t[i:i+1])
            loss = criterion(output, y_t[i:i+1])
            loss.backward()
            optimizer.step()
        model.reset_states()
    return model

def forecast_lstm(model, X):
    """One-step forecast maintaining the recurrent state."""
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(X, dtype=torch.float32, device=device).view(1, 1, -1)
        pred = model(x_t)
        return float(pred.item())

def rolling_lstm(series, epochs=1, neurons=4, seed=7, frac=0.70, rounding="ceil", verbose=False):
    """Walk-forward LSTM fitted once on training data and walked forward."""
    _set_seeds(seed)

    raw = np.asarray(series, dtype=float)
    raw = raw[~np.isnan(raw)]
    train, test, size = train_test_split_series(raw, frac, rounding)

    # Differencing + supervised framing
    d = np.diff(raw)
    X_all, y_all = d[:-1], d[1:]
    n_train_pairs = size - 2

    # Scale on training pairs only
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(np.concatenate([X_all[:n_train_pairs], y_all[:n_train_pairs]]).reshape(-1, 1))
    X_sc = scaler.transform(X_all.reshape(-1, 1)).ravel()
    y_sc = scaler.transform(y_all.reshape(-1, 1)).ravel()

    X_train, y_train = X_sc[:n_train_pairs].reshape(-1, 1), y_sc[:n_train_pairs]

    # Fit LSTM
    lstm_model = fit_lstm(X_train, y_train, epochs, neurons)

    # Initialize hidden state
    lstm_model.eval()
    lstm_model.reset_states()
    with torch.no_grad():
        for i in range(len(X_train)):
            x_in = torch.tensor(X_train[i:i+1], dtype=torch.float32, device=device).unsqueeze(0)
            _ = lstm_model(x_in)

    # Walk-forward validation over test set
    predictions = []
    for i in range(len(test)):
        m = size + i
        x_in = X_sc[m - 2]
        yhat_sc = forecast_lstm(lstm_model, [x_in])
        yhat_diff = scaler.inverse_transform([[yhat_sc]])[0, 0]
        predictions.append(raw[m - 1] + yhat_diff)

        if verbose and (i + 1) % 25 == 0:
            print(f"  LSTM step {i + 1}/{len(test)}")

    predictions = np.asarray(predictions)
    return rmse(test, predictions), predictions, test

####### VISUAL TESTING FOR NORMALITY #######
def transform(series, kind="logret"):
    s = pd.Series(series).astype(float).dropna()
    if kind == "level":
        return s
    if kind == "diff":
        return s.diff().dropna()
    if kind == "logret":
        if (s <= 0).any():
            raise ValueError("log-returns need strictly positive values")
        return np.log(s).diff().dropna()
    raise ValueError(f"unknown transform: {kind}")

def _grid(k, ncols = 4, cell = (3.2, 2.8)):
    nrows = int(np.ceil(k/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize = (cell[0] * ncols, cell[1] * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[k:]:
        ax.axis("off")
    return fig, axes

def plot_qq(data, transform_kind="logret", path=None, ncols=4, **kw):
    """Normal Q-Q plot per series (points on the line = normal; S-shape = fat tails)."""
    transform_kind = kw.get("transform", transform_kind)
    names = [n for n, s in data.items() if _ok(s, transform_kind)]
    fig, axes = _grid(len(names), ncols)
    for ax, name in zip(axes, names):
        x = transform(data[name], transform_kind).values
        stats.probplot((x - x.mean()) / x.std(ddof=1), dist="norm", plot=ax)
        ax.set_title(f"{name} ({transform_kind})", fontsize=9)
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.get_lines()[0].set_markersize(2.5)
    fig.suptitle(f"Normal Q-Q plots - {transform_kind}", y=1.0)
    fig.tight_layout()
    if path:
        fig.savefig(OUT_DIR/path, dpi=150, bbox_inches="tight")
    return fig

def plot_hist(data, transform_kind="logret", path=None, ncols=4, bins=40, **kw):
    """Histogram per series with the fitted normal density overlaid."""
    transform_kind = kw.get("transform", transform_kind)
    names = [n for n, s in data.items() if _ok(s, transform_kind)]
    fig, axes = _grid(len(names), ncols)
    for ax, name in zip(axes, names):
        x = transform(data[name], transform_kind).values
        ax.hist(x, bins=bins, density=True, alpha=0.6)
        grid = np.linspace(x.min(), x.max(), 300)
        ax.plot(grid, stats.norm.pdf(grid, x.mean(), x.std(ddof=1)), lw=1.5)
        ax.set_title(f"{name} ({transform_kind})", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"Histogram vs fitted normal - {transform_kind}", y=1.0)
    fig.tight_layout()
    if path:
        fig.savefig(OUT_DIR/path, dpi=150, bbox_inches="tight")
    return fig


def _ok(s, kind):
    try:
        transform(s, kind)
        return True
    except ValueError:
        return False

####### P-VALUE TESTING FOR NORMALITY #######

TESTS = ["Shapiro-Wilk", "Jarque-Bera"]

def normality_tests(x, alpha = 0.05):
    x = np.asarray(x, dtype = float)
    x = x[np.isfinite(x)]
    n = len(x)

    out = {
        "n": n,
        "mean": x.mean(),
        "std": x.std(ddof = 1),
        "skew": stats.skew(x, bias = False),
        "excess_kurt": stats.kurtosis(x, fisher = True, bias = False),
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore") 
        out["Shapiro-Wilk"] = stats.shapiro(x)[1]      # Null Hypothesis (H0): The data is drawn from a normal distribution.
        out["Jarque-Bera"] = stats.jarque_bera(x)[1]   # Null Hypothesis (H0): The data is normally distributed (skewness=0, excess kurtosis=0).

    out["n_reject"] = sum(out[t] < alpha for t in TESTS)  # how many of the 2 reject?
    out["normal?"] = "yes" if out["n_reject"] == 0 else ("mixed" if out["n_reject"] < len(TESTS) else "no")
    return out

def normality_report(data, transforms = "logret", alpha = 0.05):
    rows = {}
    for name, s in data.items():
        x = transform(s, transforms)
        rows[(name, transforms)] = normality_tests(x, alpha)

    rep = pd.DataFrame.from_dict(rows, orient = "index")
    rep.index.names = ["series", "transform"]
    return rep

if __name__ == "__main__":
    print(f"PyTorch executing on: {device}")
    
    data = {}
    for name, (tkr, intrv) in tickers.items():
        data[name] = get_tickers(tkr, intrv)
    for name, (sid, start) in fred.items():
        data[name] = get_fred(sid, start)

    rows = []
    for name, s in data.items():
        r_arima, _, _ = rolling_arima(s)
        r_lstm, _, _ = rolling_lstm(s, epochs=10, neurons=4)
        rows.append({"series": name, "RMSE_ARIMA": r_arima, "RMSE_LSTM": r_lstm})
        print(rows[-1])

    print(pd.DataFrame(rows).set_index("series"))

    matplotlib.use("Agg")
    rep = normality_report(data)
    pd.set_option("display.width", 200)
    print(rep.round(4).to_string())

    plot_qq(data, "logret", path="qq_demo.png")
    plot_hist(data, "logret", path="hist_demo.png")
