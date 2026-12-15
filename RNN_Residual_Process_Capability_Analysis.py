"""
AR-RNN and AR-LSTM hybrid forecasting for residual-based process capability analysis.

Pipeline (per process):
    Stage I   : AR model (training 70 %), one-step-ahead predictions with frozen parameters
    Stage II  : stand-alone RNN and LSTM forecasting Z_t from the preceding w scaled observations
    Stage III : validation-fitted blend  Zhat = (1 - lambda) * AR + lambda * network, hybrid residuals
    Stage IV  : Ljung-Box diagnostics
    Stage V   : process capability indices (actual and potential)

Processes:
    papermaking, viscosity   simulated Gaussian AR(1) stand-ins
    sunspots                 annual sunspot numbers (statsmodels), fixed limits T = 40, LSL = 0, USL = 150
    generated AR(1)          Monte Carlo grid: 5 innovation distributions x 6 phi values x R replications

All figures and summaries are written to:

    results/
        papermaking/   figures/  summaries/
        viscosity/     figures/  summaries/
        sunspots/      figures/  summaries/
        generated_AR/
            summaries/                      (all distributions combined)
            Normal/ Skewed/ Heavy/ Exponential/ Uniform/
                figures/  summaries/
"""

# ======================================================================
# 0. SETUP
# ======================================================================

# ---- packages ----
import os, io, contextlib, warnings, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import scipy.stats as sps
import scipy.optimize as spop
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")                       # figures are written to disk, not displayed
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima_process import ArmaProcess
from statsmodels.tsa.arima.model import ARIMA
from torch.utils.data import TensorDataset, DataLoader
from statsmodels.stats.diagnostic import acorr_ljungbox

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ---- settings ----
w = 12                                      # window length
lb_lags = [1, 5, 10, 20]                    # Ljung-Box lags

# simulation grid (generated AR(1) processes)
n = 500
R = 2                                       # Monte Carlo replications per condition
mu = 0
phi = [0.0, 0.25, 0.45, 0.50, 0.75, 0.95]
distribution = ["Normal", "Skewed", "Heavy", "Exponential", "Uniform"]

# ---- output folders ----
OUT_DIR = "hybrid_analysis_results"
paper_dir = f"{OUT_DIR}/papermaking"
vis_dir = f"{OUT_DIR}/viscosity"
sun_dir = f"{OUT_DIR}/sunspots"
gen_dir = f"{OUT_DIR}/generated_AR"

for d in (paper_dir, vis_dir, sun_dir):
    os.makedirs(f"{d}/figures", exist_ok = True)
    os.makedirs(f"{d}/summaries", exist_ok = True)

os.makedirs(f"{gen_dir}/summaries", exist_ok = True)
for dist in distribution:
    os.makedirs(f"{gen_dir}/{dist}/figures", exist_ok = True)
    os.makedirs(f"{gen_dir}/{dist}/summaries", exist_ok = True)


# ======================================================================
# 1. MODEL AND HELPER DEFINITIONS
# ======================================================================

# ---- second-order RNN ----
class RNN(nn.Module):
    def __init__(self, window_size, hidden = 34):
        super().__init__()
        self.input_layer = nn.Linear(window_size, hidden)
        self.hidden_1 = nn.Linear(hidden, hidden, bias = False)
        self.hidden_2 = nn.Linear(hidden, hidden, bias = False)
        self.output_layer = nn.Linear(hidden, 1)

    def step(self, x, h1, h2):
        h = torch.tanh(self.input_layer(x) + self.hidden_1(h1) + self.hidden_2(h2))
        output = self.output_layer(h)
        return output, h

    def forward(self, x, h1, h2):
        outputs = []
        for t in range(x.shape[0]):
            output, h = self.step(x[t : t + 1], h1, h2)
            outputs.append(output)
            h2 = h1
            h1 = h
        return torch.cat(outputs, dim = 0), h1, h2


def train_rnn(model, X_train, y_train,
              X_val, y_val,
              epochs=300,
              lr=0.001,
              chunk_size=200,
              patience=20):

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    criterion = nn.MSELoss()

    n = len(X_train)

    best_loss = float("inf")
    best_weights = None
    patience_counter = 0

    history = {
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(epochs):

        model.train()

        h1 = torch.zeros(1, model.hidden_1.out_features, device=device)
        h2 = torch.zeros(1, model.hidden_2.out_features, device=device)

        epoch_loss = 0.0

        for start in range(0, n, chunk_size):

            end = min(start + chunk_size, n)

            xb = X_train[start:end]
            yb = y_train[start:end]

            optimizer.zero_grad()

            predictions, h1, h2 = model.forward(xb, h1, h2)

            loss = criterion(predictions, yb)

            loss.backward()

            optimizer.step()

            epoch_loss += loss.item() * len(xb)

            h1 = h1.detach()
            h2 = h2.detach()

        train_loss = epoch_loss / n

        model.eval()

        with torch.no_grad():

            h1 = torch.zeros(1, model.hidden_1.out_features, device=device)

            h2 = torch.zeros(1, model.hidden_2.out_features, device=device)

            all_predictions, _, _ = model.forward(torch.cat((X_train, X_val), dim=0), h1, h2)

            val_predictions = all_predictions[n:]

            val_loss = criterion(
                val_predictions, y_val
            ).item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_loss:

            best_loss = val_loss

            best_weights = copy.deepcopy(model.state_dict())

            patience_counter = 0

        else:

            patience_counter += 1

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Validation Loss: {val_loss:.6f}"
            )

        if patience_counter >= patience:

            print(f"Early stopping at epoch {epoch+1}")
            break

    model.load_state_dict(best_weights)

    print("Best validation loss:", best_loss)

    return model, history


def predict_rnn(model, X):

    model.eval()

    predictions = []

    h1 = torch.zeros(1, model.hidden_1.out_features, device = device)

    h2 = torch.zeros(1, model.hidden_2.out_features, device = device)

    with torch.no_grad():

        for t in range(len(X)):

            xb = X[t : t + 1]

            output, h = model.step(xb, h1, h2)

            predictions.append(output.item())

            h2 = h1
            h1 = h

    return np.array(predictions)


# ---- LSTM ----
class LSTM(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.lstm = nn.LSTM(input_size = 1, hidden_size = hidden, batch_first = True)
        self.fc1 = nn.Linear(hidden, hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        output, (hn, cn) = self.lstm(x)
        h_final = hn[-1]

        x = self.fc1(h_final)
        x = self.relu(x)
        x = self.fc2(x)

        return x


def train_lstm(model, train_loader, val_loader,
               epochs=300,
               lr=0.001,
               patience=20):

    optimizer = torch.optim.Adam(model.parameters(), lr = lr)

    criterion = nn.MSELoss()

    best_loss = float("inf")
    best_weights = None
    patience_counter = 0

    history = {
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(epochs):

        model.train()

        train_loss = 0.0

        for xb, yb in train_loader:

            optimizer.zero_grad()

            predictions = model(xb)

            loss = criterion(predictions, yb)

            loss.backward()

            optimizer.step()

            train_loss += loss.item() * len(xb)

        train_loss /= len(train_loader.dataset)

        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for xb, yb in val_loader:

                predictions = model(xb)

                loss = criterion(predictions, yb)

                val_loss += loss.item() * len(xb)

        val_loss /= len(val_loader.dataset)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_loss:

            best_loss = val_loss

            best_weights = copy.deepcopy(model.state_dict())

            patience_counter = 0

        else:

            patience_counter += 1

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Validation Loss: {val_loss:.6f}"
            )

        if patience_counter >= patience:

            print(f"Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(best_weights)

    print("Best validation loss:", best_loss)

    return model, history


def predict_lstm(model, X, batch_size = 64):

    model.eval()

    X = torch.tensor(X, dtype = torch.float32, device = device).unsqueeze(-1)

    predictions = []

    with torch.no_grad():

        for start in range(0, len(X), batch_size):

            xb = X[start : start + batch_size]

            output = model(xb)

            predictions.extend(output.cpu().numpy().flatten())

    return np.array(predictions)


# ---- windows and forecast accuracy ----
def create_windows(series, w):
    X, y = [], []

    for t in range(w, len(series)):
        X.append(series[t - w: t])
        y.append(series[t])

    return np.array(X), np.array(y)


def evaluate_predictions(actual, predicted, name):

    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)
    bias = np.mean(actual - predicted)

    print(f"\n{name}")
    print("-" * 35)
    print(f"MSE  : {mse:.6f}")
    print(f"RMSE : {rmse:.6f}")
    print(f"MAE  : {mae:.6f}")
    print(f"Bias : {bias:.6f}")


# ---- process capability indices ----
def spec_limits(train, offset=0.0):
    """T = mean(train); LSL/USL = T ± 3*s_train. offset=0.5 gives the off-target window."""
    s = np.std(train, ddof=1)
    T = np.mean(train) + offset * s
    return T - 3 * s, T + 3 * s, T

def normal_pci(sigma, mu, LSL, USL, T):
    d = np.sqrt(sigma**2 + (mu - T)**2)
    m = min(USL - mu, mu - LSL)
    return {"Cp": (USL - LSL) / (6 * sigma), "Cpk": m / (3 * sigma),
            "Cpm": (USL - LSL) / (6 * d),    "Cpmk": m / (3 * d)}

def percentile_pci(QL, QU, M, LSL, USL):
    return {"Cp(q)": (USL - LSL) / (QU - QL),
            "Cpk(q)": min((USL - M) / (QU - M), (M - LSL) / (M - QL))}

def capability_table(train, test, resid_dict, offset = 0.0, alpha = 0.05, apply_rule = True, limits = None):
    LSL, USL, T = limits if limits is not None else spec_limits(train, offset)
    L, M = np.mean(test), np.median(test)          # hold-out mean / median of Z
    series = {"Actual (Z)": np.asarray(test),
              **{k: np.asarray(v) for k, v in resid_dict.items()}}
    rows = []
    for name, x in series.items():
        sw_p = sps.shapiro(x).pvalue
        qL, qU = np.quantile(x, [0.00135, 0.99865])
        if name != "Actual (Z)":                   # potential: Q* = M + residual quantile
            qL, qU = M + qL, M + qU
        row = {"Series": name, "sigma": np.std(x, ddof=1), "SW p": sw_p,
               "Rule": "normal" if sw_p > alpha else "percentile"}
        row.update(normal_pci(row["sigma"], L, LSL, USL, T))
        row.update(percentile_pci(qL, qU, M, LSL, USL))
        if apply_rule:                             # keep only the family chosen by Shapiro-Wilk
            drop = ["Cp(q)", "Cpk(q)"] if row["Rule"] == "normal" \
                   else ["Cp", "Cpk", "Cpm", "Cpmk"]
            for k in drop:
                row[k] = np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("Series")


# ---- AR(1) generator with different innovation distributions ----
def generate_ar1(n, mu, phi, distribution, innovation_sd, burnin = 200, seed = 42):
    rng = np.random.default_rng(seed)
    total = n + burnin

    if distribution == "Normal":
        eps = rng.standard_normal(size = total)

    elif distribution == "Skewed":
        eps = (rng.chisquare(df = 4, size = total) - 4) / np.sqrt(8) # Standardized Chi-square(4)

    elif distribution == "Heavy":
        eps = rng.standard_t(df = 3, size = total) / np.sqrt(3) # Standardized Students-t(3)

    elif distribution == "Exponential":
        eps = rng.exponential(1, size = total) - 1 # Centered Exponential

    elif distribution == "Uniform":
        eps = rng.uniform(-np.sqrt(3), np.sqrt(3), total)

    else:
        raise ValueError("Unknown innovation distribution")

    eps = innovation_sd * eps

    x = np.zeros(total)
    x[0] = mu

    for t in range(1, total):
        x[t] = mu + phi * (x[t - 1] - mu) + eps[t]

    return x[burnin:]


# ======================================================================
# 2. PAPERMAKING PROCESS
# ======================================================================

# ---- simulate AR(1) process ----
mu_p = 32.02
phi_p = 0.8981
var_p = 0.1059

np.random.seed(42)
ar1 = np.array([1, -phi_p])
ma1 = np.array([1])
paper_model = ArmaProcess(ar1, ma1)

simulated_data_1 = mu_p + paper_model.generate_sample(nsample = 160, scale = np.sqrt(var_p))

fig_1, axes_1 = plt.subplots(1, 1, figsize=(10, 5))

axes_1.plot(simulated_data_1, linewidth=0.9)
axes_1.axhline(mu_p, color='red', linestyle='--',
                label=f'Mean = {mu_p}')
axes_1.set_title('Papermaking Process')
axes_1.set_xlabel('Observation')
axes_1.set_ylabel('X(t)')
axes_1.legend()
axes_1.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{paper_dir}/figures/01_process.png", dpi = 150)
plt.close()

# ---- Stage I: AR on 70% training split ----
paper_data = np.asarray(simulated_data_1)

p_split = int(0.70 * len(paper_data))
paper_train = paper_data[:p_split]
paper_test = paper_data[p_split:]

paper_model = ARIMA(paper_train, order = (1, 0, 0))
paper_train_fit = paper_model.fit()

print(paper_train_fit.summary())
with open(f"{paper_dir}/summaries/ar_model_summary.txt", "w") as f:
    f.write(str(paper_train_fit.summary()))

paper_full = paper_train_fit.append(paper_test, refit = False)

paper_ar_predictions = np.asarray(paper_full.fittedvalues)

paper_ar_residuals = np.asarray(paper_full.resid)

paper_res_train = paper_ar_residuals[:p_split]
paper_res_test = paper_ar_residuals[p_split:]

print(f"Training residuals: {len(paper_res_train)}")
print(f"Testing residuals: {len(paper_res_test)}")

plt.figure(figsize=(13, 5))

plt.plot(paper_ar_residuals, label="AR residuals", linewidth=0.9)
plt.axhline(0, color="red", linestyle="--")

plt.axvline(p_split, color="green", linestyle=":",
            label="Train/Test split")

plt.title("AR(1) Residuals - Papermaking")
plt.xlabel("Observation")
plt.ylabel("Residual")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{paper_dir}/figures/02_ar_residuals.png", dpi = 150)
plt.close()

# ---- Stage II: scale the process (training only) and build windows ----
paper_scaler = MinMaxScaler()

paper_res_train_scaled = paper_scaler.fit_transform(paper_train.reshape(-1, 1)).flatten()
paper_res_test_scaled  = paper_scaler.transform(paper_test.reshape(-1, 1)).flatten()

X_paper_res_train, y_paper_res_train = create_windows(paper_res_train_scaled, w)

val_paper_split = int(0.75 * len(X_paper_res_train))

X_paper_res_tr = X_paper_res_train[:val_paper_split]
y_paper_res_tr = y_paper_res_train[:val_paper_split]

X_paper_res_val = X_paper_res_train[val_paper_split:]
y_paper_res_val = y_paper_res_train[val_paper_split:]

print("Papermaking Training inputs:", X_paper_res_tr.shape)
print("Papermaking Training targets:", y_paper_res_tr.shape)
print("Papermaking Validation inputs:", X_paper_res_val.shape)
print("Papermaking Validation targets:", y_paper_res_val.shape)

paper_res_all_scaled = np.concatenate([paper_res_train_scaled, paper_res_test_scaled])

X_paper_res_test = []

for t in range(p_split, len(paper_data)):
    X_paper_res_test.append(paper_res_all_scaled[t - w: t])

X_paper_res_test = np.array(X_paper_res_test)

print(f"Hold-out input shape (papermaking): {X_paper_res_test.shape}")

# combine training and hold-out windows
X_paper_res_all = np.concatenate([
    X_paper_res_train,
    X_paper_res_test
], axis=0)

print("All input windows (papermaking):", X_paper_res_all.shape)

X_paper_res_tr_t = torch.tensor(X_paper_res_tr, dtype = torch.float32, device = device)
y_paper_res_tr_t = torch.tensor(y_paper_res_tr.reshape(-1, 1), dtype = torch.float32, device = device)
X_paper_res_val_t = torch.tensor(X_paper_res_val, dtype = torch.float32, device = device)
y_paper_res_val_t = torch.tensor(y_paper_res_val.reshape(-1, 1), dtype = torch.float32, device = device)

# ---- RNN ----
torch.manual_seed(42)
rnn_model_paper = RNN(window_size = w, hidden = 8).to(device)

rnn_model_paper, rnn_history_paper = train_rnn(
    model = rnn_model_paper,
    X_train = X_paper_res_tr_t,
    y_train = y_paper_res_tr_t,
    X_val = X_paper_res_val_t,
    y_val = y_paper_res_val_t,
    epochs = 300,
    lr = 0.001,
    chunk_size = 16,
    patience = 20
)

plt.figure(figsize=(10, 5))

plt.plot(
    rnn_history_paper["train_loss"],
    label="Training Loss"
)

plt.plot(
    rnn_history_paper["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("RNN Training - Papermaking")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{paper_dir}/figures/03_rnn_training.png", dpi = 150)
plt.close()
pd.DataFrame(rnn_history_paper).to_csv(f"{paper_dir}/summaries/training_history_rnn.csv", index_label = "epoch")

# ---- LSTM ----
X_paper_res_tr_lstm = X_paper_res_tr_t.unsqueeze(-1)
X_paper_res_val_lstm = X_paper_res_val_t.unsqueeze(-1)

print(f"LSTM Training shape: {X_paper_res_tr_lstm.shape}")
print(f"LSTM Validation shape: {X_paper_res_val_lstm.shape}")

train_paper_dataset = TensorDataset(X_paper_res_tr_lstm, y_paper_res_tr_t)
train_paper_loader = DataLoader(train_paper_dataset, batch_size = 64, shuffle = True)

val_paper_dataset = TensorDataset(X_paper_res_val_lstm, y_paper_res_val_t)
val_paper_loader = DataLoader(val_paper_dataset, batch_size = 64, shuffle = False)

torch.manual_seed(42)
lstm_model_paper = LSTM(hidden = 8).to(device)

lstm_model_paper, lstm_history_paper = train_lstm(
    model = lstm_model_paper,
    train_loader = train_paper_loader,
    val_loader = val_paper_loader,
    epochs = 300,
    lr = 0.001,
    patience = 20
)

plt.figure(figsize=(10, 5))

plt.plot(
    lstm_history_paper["train_loss"],
    label="Training Loss"
)

plt.plot(
    lstm_history_paper["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("LSTM Training - Papermaking")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{paper_dir}/figures/04_lstm_training.png", dpi = 150)
plt.close()
pd.DataFrame(lstm_history_paper).to_csv(f"{paper_dir}/summaries/training_history_lstm.csv", index_label = "epoch")

# ---- predictions (original scale, index i <-> time w+i) ----
X_paper_res_all_t = torch.tensor(X_paper_res_all, dtype = torch.float32, device = device)

rnn_paper_predictions_scaled = predict_rnn(rnn_model_paper, X_paper_res_all_t)

lstm_paper_predictions_scaled = predict_lstm(lstm_model_paper, X_paper_res_all)

rnn_paper_predictions = paper_scaler.inverse_transform(rnn_paper_predictions_scaled.reshape(-1, 1)).flatten()

lstm_paper_predictions = paper_scaler.inverse_transform(lstm_paper_predictions_scaled.reshape(-1, 1)).flatten()

test_start = p_split - w

rnn_paper_test_predictions = (rnn_paper_predictions[test_start:])

lstm_paper_test_predictions = (lstm_paper_predictions[test_start:])

print("Actual hold-out residuals (papermaking):",len(paper_res_test))

print("RNN hold-out predictions (papermaking):",len(rnn_paper_test_predictions))

print("LSTM hold-out predictions (papermaking):",len(lstm_paper_test_predictions))

# ---- Stage III: validation-fitted blend weights and hybrid residuals ----
# validation windows -> index into *_paper_predictions (index i <-> time w+i)
vs_paper = slice(val_paper_split, p_split - w)
z_val_paper  = paper_data[w + val_paper_split : p_split]
ar_val_paper = paper_ar_predictions[w + val_paper_split : p_split]

d_rnn  = rnn_paper_predictions[vs_paper]  - ar_val_paper
d_lstm = lstm_paper_predictions[vs_paper] - ar_val_paper

# closed-form least-squares weight on the network, clipped to [0, 1]
lam_rnn_paper  = np.clip(np.sum((z_val_paper - ar_val_paper) * d_rnn)  / np.sum(d_rnn ** 2),  0, 1)
lam_lstm_paper = np.clip(np.sum((z_val_paper - ar_val_paper) * d_lstm) / np.sum(d_lstm ** 2), 0, 1)
print(f"Papermaking network weight -> RNN: {lam_rnn_paper:.3f} | LSTM: {lam_lstm_paper:.3f}")

ar_test_paper = paper_ar_predictions[p_split:]
paper_hybrid_rnn_pred  = (1 - lam_rnn_paper)  * ar_test_paper + lam_rnn_paper  * rnn_paper_test_predictions
paper_hybrid_lstm_pred = (1 - lam_lstm_paper) * ar_test_paper + lam_lstm_paper * lstm_paper_test_predictions

# AR + RNN / AR + LSTM hybrid residuals: Z_t - Zhat_t
paper_hybrid_rnn_residuals  = paper_test - paper_hybrid_rnn_pred
paper_hybrid_lstm_residuals = paper_test - paper_hybrid_lstm_pred

pd.DataFrame({"network": ["RNN", "LSTM"],
              "lambda": [lam_rnn_paper, lam_lstm_paper]}).to_csv(
    f"{paper_dir}/summaries/blend_weights.csv", index = False)

# ---- figures: forecasts and hybrid residuals ----
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Actual vs predicted process
axes[0].plot(paper_test, label="Actual Z")
axes[0].plot(ar_test_paper, label="AR")
axes[0].plot(paper_hybrid_rnn_pred, label="AR + RNN (blend)")
axes[0].plot(paper_hybrid_lstm_pred, label="AR + LSTM (blend)")
axes[0].set_title("Papermaking: Actual vs Predicted Process")
axes[0].set_ylabel("X(t)")
axes[0].legend()

# Hybrid residuals
axes[1].plot(
    paper_res_test,
    label="AR Residuals"
)

axes[1].plot(
    paper_hybrid_rnn_residuals,
    label="AR + RNN"
)

axes[1].plot(
    paper_hybrid_lstm_residuals,
    label="AR + LSTM"
)

axes[1].set_title("Papermaking: Hybrid Residuals")
axes[1].set_xlabel("Hold-out Observation")
axes[1].set_ylabel("Residual")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{paper_dir}/figures/05_forecasts_and_hybrid_residuals.png", dpi = 150)
plt.close()

# ---- forecast accuracy ----
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    evaluate_predictions(paper_test, ar_test_paper,               "AR benchmark")
    evaluate_predictions(paper_test, rnn_paper_test_predictions,  "RNN (stand-alone)")
    evaluate_predictions(paper_test, lstm_paper_test_predictions, "LSTM (stand-alone)")
    evaluate_predictions(paper_test, paper_hybrid_rnn_pred,       "AR + RNN (blend)")
    evaluate_predictions(paper_test, paper_hybrid_lstm_pred,      "AR + LSTM (blend)")
print(buf.getvalue())
with open(f"{paper_dir}/summaries/forecast_accuracy.txt", "w") as f:
    f.write(buf.getvalue())

comparison = pd.DataFrame({
    "Actual": paper_test, "AR": ar_test_paper,
    "RNN": rnn_paper_test_predictions, "LSTM": lstm_paper_test_predictions,
    "AR+RNN": paper_hybrid_rnn_pred, "AR+LSTM": paper_hybrid_lstm_pred
})
print(comparison.describe().round(4))
comparison.to_csv(f"{paper_dir}/summaries/forecast_comparison_holdout.csv", index_label = "holdout_obs")
comparison.describe().round(4).to_csv(f"{paper_dir}/summaries/forecast_comparison_describe.csv")


# ======================================================================
# 3. VISCOSITY PROCESS
# ======================================================================

# ---- simulate AR(1) process ----
mu_v = 9.10
phi_v = 0.8615
var_v = 0.0934

np.random.seed(42)
ar1 = np.array([1, -phi_v])
ma1 = np.array([1])
viscosity_model = ArmaProcess(ar1, ma1)

simulated_data_2 = mu_v + viscosity_model.generate_sample(nsample = 310, scale = np.sqrt(var_v))

fig_2, axes_2 = plt.subplots(1, 1, figsize=(10, 5))

axes_2.plot(simulated_data_2, linewidth=0.9)
axes_2.axhline(mu_v, color='red', linestyle='--',
                label=f'Mean = {mu_v}')
axes_2.set_title('Viscosity Process')
axes_2.set_xlabel('Observation')
axes_2.set_ylabel('X(t)')
axes_2.legend()
axes_2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{vis_dir}/figures/01_process.png", dpi = 150)
plt.close()

# ---- Stage I: AR on 70% training split ----
vis_data = np.asarray(simulated_data_2)

v_split = int(0.70 * len(vis_data))
vis_train = vis_data[:v_split]
vis_test = vis_data[v_split:]

vis_model = ARIMA(vis_train, order = (1, 0, 0))
vis_train_fit = vis_model.fit()

print(vis_train_fit.summary())
with open(f"{vis_dir}/summaries/ar_model_summary.txt", "w") as f:
    f.write(str(vis_train_fit.summary()))

vis_full = vis_train_fit.append(vis_test, refit = False)

vis_ar_predictions = np.asarray(vis_full.fittedvalues)

vis_ar_residuals = np.asarray(vis_full.resid)

vis_res_train = vis_ar_residuals[:v_split]
vis_res_test = vis_ar_residuals[v_split:]

print(f"Training residuals: {len(vis_res_train)}")
print(f"Testing residuals: {len(vis_res_test)}")

plt.figure(figsize=(13, 5))

plt.plot(vis_ar_residuals, label="AR residuals", linewidth=0.9)
plt.axhline(0, color="red", linestyle="--")

plt.axvline(v_split, color="green", linestyle=":",
            label="Train/Test split")

plt.title("AR(1) Residuals - Viscosity")
plt.xlabel("Observation")
plt.ylabel("Residual")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{vis_dir}/figures/02_ar_residuals.png", dpi = 150)
plt.close()

# ---- Stage II: scale the process (training only) and build windows ----
vis_scaler = MinMaxScaler()

vis_res_train_scaled = vis_scaler.fit_transform(vis_train.reshape(-1, 1)).flatten()
vis_res_test_scaled  = vis_scaler.transform(vis_test.reshape(-1, 1)).flatten()

X_vis_res_train, y_vis_res_train = create_windows(vis_res_train_scaled, w)

val_vis_split = int(0.75 * len(X_vis_res_train))

X_vis_res_tr = X_vis_res_train[:val_vis_split]
y_vis_res_tr = y_vis_res_train[:val_vis_split]

X_vis_res_val = X_vis_res_train[val_vis_split:]
y_vis_res_val = y_vis_res_train[val_vis_split:]

print("Viscosity Training inputs:", X_vis_res_tr.shape)
print("Viscosity Training targets:", y_vis_res_tr.shape)
print("Viscosity Validation inputs:", X_vis_res_val.shape)
print("Viscosity Validation targets:", y_vis_res_val.shape)

vis_res_all_scaled = np.concatenate([vis_res_train_scaled, vis_res_test_scaled])

X_vis_res_test = []

for t in range(v_split, len(vis_data)):
    X_vis_res_test.append(vis_res_all_scaled[t - w: t])

X_vis_res_test = np.array(X_vis_res_test)

print(f"Hold-out input shape (viscosity): {X_vis_res_test.shape}")

# combine training and hold-out windows
X_vis_res_all = np.concatenate([
    X_vis_res_train,
    X_vis_res_test
], axis=0)

print("All input windows (viscosity):", X_vis_res_all.shape)

X_vis_res_tr_t = torch.tensor(X_vis_res_tr, dtype = torch.float32, device = device)
y_vis_res_tr_t = torch.tensor(y_vis_res_tr.reshape(-1, 1), dtype = torch.float32, device = device)
X_vis_res_val_t = torch.tensor(X_vis_res_val, dtype = torch.float32, device = device)
y_vis_res_val_t = torch.tensor(y_vis_res_val.reshape(-1, 1), dtype = torch.float32, device = device)

# ---- RNN ----
torch.manual_seed(42)
rnn_model_vis   = RNN(window_size = w, hidden = 8).to(device)

rnn_model_vis, rnn_history_vis = train_rnn(
    model = rnn_model_vis,
    X_train = X_vis_res_tr_t,
    y_train = y_vis_res_tr_t,
    X_val = X_vis_res_val_t,
    y_val = y_vis_res_val_t,
    epochs = 300,
    lr = 0.001,
    chunk_size = 16,
    patience = 20
)

plt.figure(figsize=(10, 5))

plt.plot(
    rnn_history_vis["train_loss"],
    label="Training Loss"
)

plt.plot(
    rnn_history_vis["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("RNN Training - Viscosity")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{vis_dir}/figures/03_rnn_training.png", dpi = 150)
plt.close()
pd.DataFrame(rnn_history_vis).to_csv(f"{vis_dir}/summaries/training_history_rnn.csv", index_label = "epoch")

# ---- LSTM ----
X_vis_res_tr_lstm = X_vis_res_tr_t.unsqueeze(-1)
X_vis_res_val_lstm = X_vis_res_val_t.unsqueeze(-1)

print(f"LSTM Training shape: {X_vis_res_tr_lstm.shape}")
print(f"LSTM Validation shape: {X_vis_res_val_lstm.shape}")

train_vis_dataset = TensorDataset(X_vis_res_tr_lstm, y_vis_res_tr_t)
train_vis_loader = DataLoader(train_vis_dataset, batch_size = 64, shuffle = True)

val_vis_dataset = TensorDataset(X_vis_res_val_lstm, y_vis_res_val_t)
val_vis_loader = DataLoader(val_vis_dataset, batch_size = 64, shuffle = False)

torch.manual_seed(42)
lstm_model_vis = LSTM(hidden = 8).to(device)

lstm_model_vis, lstm_history_vis = train_lstm(
    model = lstm_model_vis,
    train_loader = train_vis_loader,
    val_loader = val_vis_loader,
    epochs = 300,
    lr = 0.001,
    patience = 20
)

plt.figure(figsize=(10, 5))

plt.plot(
    lstm_history_vis["train_loss"],
    label="Training Loss"
)

plt.plot(
    lstm_history_vis["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("LSTM Training - Viscosity")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{vis_dir}/figures/04_lstm_training.png", dpi = 150)
plt.close()
pd.DataFrame(lstm_history_vis).to_csv(f"{vis_dir}/summaries/training_history_lstm.csv", index_label = "epoch")

# ---- predictions (original scale, index i <-> time w+i) ----
X_vis_res_all_t = torch.tensor(X_vis_res_all, dtype = torch.float32, device = device)

rnn_vis_predictions_scaled = predict_rnn(rnn_model_vis, X_vis_res_all_t)

lstm_vis_predictions_scaled = predict_lstm(lstm_model_vis, X_vis_res_all)

rnn_vis_predictions = vis_scaler.inverse_transform(rnn_vis_predictions_scaled.reshape(-1, 1)).flatten()

lstm_vis_predictions = vis_scaler.inverse_transform(lstm_vis_predictions_scaled.reshape(-1, 1)).flatten()

test_start_vis = v_split - w

rnn_vis_test_predictions = (rnn_vis_predictions[test_start_vis:])

lstm_vis_test_predictions = (lstm_vis_predictions[test_start_vis:])

print("Actual hold-out residuals (viscosity):",len(vis_res_test))

print("RNN hold-out predictions (viscosity):",len(rnn_vis_test_predictions))

print("LSTM hold-out predictions (viscosity):",len(lstm_vis_test_predictions))

# ---- Stage III: validation-fitted blend weights and hybrid residuals ----
vs_vis = slice(val_vis_split, v_split - w)
z_val_vis  = vis_data[w + val_vis_split : v_split]
ar_val_vis = vis_ar_predictions[w + val_vis_split : v_split]

d_rnn_v  = rnn_vis_predictions[vs_vis]  - ar_val_vis
d_lstm_v = lstm_vis_predictions[vs_vis] - ar_val_vis

lam_rnn_vis  = np.clip(np.sum((z_val_vis - ar_val_vis) * d_rnn_v)  / np.sum(d_rnn_v ** 2),  0, 1)
lam_lstm_vis = np.clip(np.sum((z_val_vis - ar_val_vis) * d_lstm_v) / np.sum(d_lstm_v ** 2), 0, 1)
print(f"Viscosity network weight -> RNN: {lam_rnn_vis:.3f} | LSTM: {lam_lstm_vis:.3f}")

ar_test_vis = vis_ar_predictions[v_split:]
vis_hybrid_rnn_pred  = (1 - lam_rnn_vis)  * ar_test_vis + lam_rnn_vis  * rnn_vis_test_predictions
vis_hybrid_lstm_pred = (1 - lam_lstm_vis) * ar_test_vis + lam_lstm_vis * lstm_vis_test_predictions

vis_hybrid_rnn_residuals  = vis_test - vis_hybrid_rnn_pred
vis_hybrid_lstm_residuals = vis_test - vis_hybrid_lstm_pred

pd.DataFrame({"network": ["RNN", "LSTM"],
              "lambda": [lam_rnn_vis, lam_lstm_vis]}).to_csv(
    f"{vis_dir}/summaries/blend_weights.csv", index = False)

# ---- figures: forecasts and hybrid residuals ----
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Actual vs predicted process
axes[0].plot(vis_test, label="Actual Z")
axes[0].plot(ar_test_vis, label="AR")
axes[0].plot(vis_hybrid_rnn_pred, label="AR + RNN (blend)")
axes[0].plot(vis_hybrid_lstm_pred, label="AR + LSTM (blend)")
axes[0].set_title("Viscosity: Actual vs Predicted Process")
axes[0].set_ylabel("X(t)")
axes[0].legend()

# Hybrid residuals
axes[1].plot(
    vis_res_test,
    label="AR Residuals"
)

axes[1].plot(
    vis_hybrid_rnn_residuals,
    label="AR + RNN"
)

axes[1].plot(
    vis_hybrid_lstm_residuals,
    label="AR + LSTM"
)

axes[1].set_title("Viscosity: Hybrid Residuals")
axes[1].set_xlabel("Hold-out Observation")
axes[1].set_ylabel("Residual")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{vis_dir}/figures/05_forecasts_and_hybrid_residuals.png", dpi = 150)
plt.close()

# ---- forecast accuracy ----
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    evaluate_predictions(vis_test, ar_test_vis,               "AR benchmark")
    evaluate_predictions(vis_test, rnn_vis_test_predictions,  "RNN (stand-alone)")
    evaluate_predictions(vis_test, lstm_vis_test_predictions, "LSTM (stand-alone)")
    evaluate_predictions(vis_test, vis_hybrid_rnn_pred,       "AR + RNN (blend)")
    evaluate_predictions(vis_test, vis_hybrid_lstm_pred,      "AR + LSTM (blend)")
print(buf.getvalue())
with open(f"{vis_dir}/summaries/forecast_accuracy.txt", "w") as f:
    f.write(buf.getvalue())

comparison = pd.DataFrame({
    "Actual": vis_test, "AR": ar_test_vis,
    "RNN": rnn_vis_test_predictions, "LSTM": lstm_vis_test_predictions,
    "AR+RNN": vis_hybrid_rnn_pred, "AR+LSTM": vis_hybrid_lstm_pred
})
print(comparison.describe().round(4))
comparison.to_csv(f"{vis_dir}/summaries/forecast_comparison_holdout.csv", index_label = "holdout_obs")
comparison.describe().round(4).to_csv(f"{vis_dir}/summaries/forecast_comparison_describe.csv")


# ======================================================================
# 4. SUNSPOTS PROCESS
# ======================================================================

# ---- data, split and Stage I: AR (order by AIC over 1..5) ----
sunspots = sm.datasets.sunspots.load_pandas().data          # annual sunspot numbers, 1700-2008
sun_data = sunspots["SUNACTIVITY"].values.astype(float)
sun_years = sunspots["YEAR"].values

s_split = int(0.70 * len(sun_data))
sun_train, sun_test = sun_data[:s_split], sun_data[s_split:]

fig_3, axes_3 = plt.subplots(1, 1, figsize=(12, 5))

axes_3.plot(sun_years, sun_data, linewidth=0.9)
axes_3.axvline(sun_years[s_split], color='green', linestyle=':', label='Train/Test split')
axes_3.set_title('Sunspots Process')
axes_3.set_xlabel('Year')
axes_3.set_ylabel('Sunspot number')
axes_3.legend()
axes_3.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{sun_dir}/figures/01_process.png", dpi = 150)
plt.close()

# AR order by AIC over 1..5; parameters frozen on the hold-out
sun_ar_fit = min((ARIMA(sun_train, order = (k, 0, 0)).fit() for k in range(1, 6)),
                 key = lambda m: m.aic)

print(sun_ar_fit.summary())
with open(f"{sun_dir}/summaries/ar_model_summary.txt", "w") as f:
    f.write(str(sun_ar_fit.summary()))

sun_full = sun_ar_fit.append(sun_test, refit = False)
sun_ar_predictions = np.asarray(sun_full.fittedvalues)
sun_ar_residuals = np.asarray(sun_full.resid)

sun_res_train = sun_ar_residuals[:s_split]
sun_res_test = sun_ar_residuals[s_split:]

print(f"AR order selected: {sun_ar_fit.model_orders['ar']}")
print(f"Training: {len(sun_train)} obs ({int(sun_years[0])}-{int(sun_years[s_split - 1])}) | "
      f"Hold-out: {len(sun_test)} obs")

plt.figure(figsize=(13, 5))

plt.plot(sun_ar_residuals, label="AR residuals", linewidth=0.9)
plt.axhline(0, color="red", linestyle="--")

plt.axvline(s_split, color="green", linestyle=":",
            label="Train/Test split")

plt.title(f"AR({sun_ar_fit.model_orders['ar']}) Residuals - Sunspots")
plt.xlabel("Observation")
plt.ylabel("Residual")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{sun_dir}/figures/02_ar_residuals.png", dpi = 150)
plt.close()

# ---- Stage II: scale the process (training only) and build windows ----
sun_scaler = MinMaxScaler()
sun_train_s = sun_scaler.fit_transform(sun_train.reshape(-1, 1)).flatten()
sun_all_s = np.concatenate([sun_train_s, sun_scaler.transform(sun_test.reshape(-1, 1)).flatten()])

X_sun_all = np.array([sun_all_s[s - w : s] for s in range(w, len(sun_data))])   # window i <-> time w+i
y_sun_all = sun_all_s[w:]

n_trw_sun = s_split - w
val_split_sun = int(0.75 * n_trw_sun)

X_sun_tr  = torch.tensor(X_sun_all[:val_split_sun], dtype = torch.float32, device = device)
y_sun_tr  = torch.tensor(y_sun_all[:val_split_sun].reshape(-1, 1), dtype = torch.float32, device = device)
X_sun_val = torch.tensor(X_sun_all[val_split_sun:n_trw_sun], dtype = torch.float32, device = device)
y_sun_val = torch.tensor(y_sun_all[val_split_sun:n_trw_sun].reshape(-1, 1), dtype = torch.float32, device = device)

sun_train_loader = DataLoader(TensorDataset(X_sun_tr.unsqueeze(-1), y_sun_tr), batch_size = 64, shuffle = True)
sun_val_loader   = DataLoader(TensorDataset(X_sun_val.unsqueeze(-1), y_sun_val), batch_size = 64, shuffle = False)

# ---- train ----
torch.manual_seed(42)
rnn_model_sun, rnn_history_sun = train_rnn(RNN(window_size = w, hidden = 8).to(device),
                                           X_sun_tr, y_sun_tr, X_sun_val, y_sun_val,
                                           epochs = 300, lr = 0.001, chunk_size = 16, patience = 20)
lstm_model_sun, lstm_history_sun = train_lstm(LSTM(hidden = 8).to(device),
                                              sun_train_loader, sun_val_loader,
                                              epochs = 300, lr = 0.001, patience = 20)

plt.figure(figsize=(10, 5))
plt.plot(rnn_history_sun["train_loss"], label="Training Loss")
plt.plot(rnn_history_sun["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("RNN Training - Sunspots")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{sun_dir}/figures/03_rnn_training.png", dpi = 150)
plt.close()
pd.DataFrame(rnn_history_sun).to_csv(f"{sun_dir}/summaries/training_history_rnn.csv", index_label = "epoch")

plt.figure(figsize=(10, 5))
plt.plot(lstm_history_sun["train_loss"], label="Training Loss")
plt.plot(lstm_history_sun["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("LSTM Training - Sunspots")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{sun_dir}/figures/04_lstm_training.png", dpi = 150)
plt.close()
pd.DataFrame(lstm_history_sun).to_csv(f"{sun_dir}/summaries/training_history_lstm.csv", index_label = "epoch")

# ---- predict (original scale, index i <-> time w+i) ----
rnn_sun_pred  = sun_scaler.inverse_transform(
    predict_rnn(rnn_model_sun, torch.tensor(X_sun_all, dtype = torch.float32, device = device)).reshape(-1, 1)).flatten()
lstm_sun_pred = sun_scaler.inverse_transform(
    predict_lstm(lstm_model_sun, X_sun_all).reshape(-1, 1)).flatten()

# ---- Stage III: validation-fitted blend weights ----
vs_sun     = slice(val_split_sun, n_trw_sun)
z_val_sun  = sun_data[w + val_split_sun : s_split]
ar_val_sun = sun_ar_predictions[w + val_split_sun : s_split]

d_rnn_s  = rnn_sun_pred[vs_sun]  - ar_val_sun
d_lstm_s = lstm_sun_pred[vs_sun] - ar_val_sun
lam_rnn_sun  = np.clip(np.sum((z_val_sun - ar_val_sun) * d_rnn_s)  / np.sum(d_rnn_s ** 2),  0, 1)
lam_lstm_sun = np.clip(np.sum((z_val_sun - ar_val_sun) * d_lstm_s) / np.sum(d_lstm_s ** 2), 0, 1)
print(f"Sunspots network weight -> RNN: {lam_rnn_sun:.3f} | LSTM: {lam_lstm_sun:.3f}")

# ---- hold-out hybrid forecasts and residuals ----
ar_test_sun = sun_ar_predictions[s_split:]
sun_hybrid_rnn_pred  = (1 - lam_rnn_sun)  * ar_test_sun + lam_rnn_sun  * rnn_sun_pred[n_trw_sun:]
sun_hybrid_lstm_pred = (1 - lam_lstm_sun) * ar_test_sun + lam_lstm_sun * lstm_sun_pred[n_trw_sun:]

sun_hybrid_rnn_residuals  = sun_test - sun_hybrid_rnn_pred
sun_hybrid_lstm_residuals = sun_test - sun_hybrid_lstm_pred

pd.DataFrame({"network": ["RNN", "LSTM"],
              "lambda": [lam_rnn_sun, lam_lstm_sun]}).to_csv(
    f"{sun_dir}/summaries/blend_weights.csv", index = False)

# ---- figures: forecasts and hybrid residuals ----
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Actual vs predicted process
axes[0].plot(sun_test, label="Actual Z")
axes[0].plot(ar_test_sun, label="AR")
axes[0].plot(sun_hybrid_rnn_pred, label="AR + RNN (blend)")
axes[0].plot(sun_hybrid_lstm_pred, label="AR + LSTM (blend)")
axes[0].set_title("Sunspots: Actual vs Predicted Process")
axes[0].set_ylabel("X(t)")
axes[0].legend()

# Hybrid residuals
axes[1].plot(sun_res_test, label="AR Residuals")
axes[1].plot(sun_hybrid_rnn_residuals, label="AR + RNN")
axes[1].plot(sun_hybrid_lstm_residuals, label="AR + LSTM")

axes[1].set_title("Sunspots: Hybrid Residuals")
axes[1].set_xlabel("Hold-out Observation")
axes[1].set_ylabel("Residual")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{sun_dir}/figures/05_forecasts_and_hybrid_residuals.png", dpi = 150)
plt.close()

# ---- forecast accuracy ----
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    evaluate_predictions(sun_test, ar_test_sun,                  "AR benchmark")
    evaluate_predictions(sun_test, rnn_sun_pred[n_trw_sun:],     "RNN (stand-alone)")
    evaluate_predictions(sun_test, lstm_sun_pred[n_trw_sun:],    "LSTM (stand-alone)")
    evaluate_predictions(sun_test, sun_hybrid_rnn_pred,          "AR + RNN (blend)")
    evaluate_predictions(sun_test, sun_hybrid_lstm_pred,         "AR + LSTM (blend)")
print(buf.getvalue())
with open(f"{sun_dir}/summaries/forecast_accuracy.txt", "w") as f:
    f.write(buf.getvalue())

comparison = pd.DataFrame({
    "Actual": sun_test, "AR": ar_test_sun,
    "RNN": rnn_sun_pred[n_trw_sun:], "LSTM": lstm_sun_pred[n_trw_sun:],
    "AR+RNN": sun_hybrid_rnn_pred, "AR+LSTM": sun_hybrid_lstm_pred
})
print(comparison.describe().round(4))
comparison.to_csv(f"{sun_dir}/summaries/forecast_comparison_holdout.csv", index_label = "holdout_obs")
comparison.describe().round(4).to_csv(f"{sun_dir}/summaries/forecast_comparison_describe.csv")


# ======================================================================
# 5. PROCESS CAPABILITY INDICES - REAL / STAND-IN PROCESSES
# ======================================================================

paper_res = {"AR": paper_res_test,
             "AR-RNN": paper_hybrid_rnn_residuals,
             "AR-LSTM": paper_hybrid_lstm_residuals}
vis_res   = {"AR": vis_res_test,
             "AR-RNN": vis_hybrid_rnn_residuals,
             "AR-LSTM": vis_hybrid_lstm_residuals}
sun_res   = {"AR": sun_res_test,
             "AR-RNN": sun_hybrid_rnn_residuals,
             "AR-LSTM": sun_hybrid_lstm_residuals}

for off in (0.0, 0.5):
    paper_cap = capability_table(paper_train, paper_test, paper_res, offset=off)
    vis_cap   = capability_table(vis_train,   vis_test,   vis_res,   offset=off)
    out = pd.concat({"Papermaking": paper_cap, "Viscosity": vis_cap})
    print(f"\nOffset = {off} * s_train")
    print(out.round(3))
    paper_cap.round(3).to_csv(f"{paper_dir}/summaries/capability_indices_offset_{off}.csv")
    vis_cap.round(3).to_csv(f"{vis_dir}/summaries/capability_indices_offset_{off}.csv")

# Sunspots: fixed limits (LSL, USL, T) = (0, 150, 40), zero offset only
sun_cap = capability_table(sun_train, sun_test, sun_res, limits = (0, 150, 40))
print("\nSunspots - fixed limits: LSL = 0, USL = 150, T = 40")
print(sun_cap.round(3))
sun_cap.round(3).to_csv(f"{sun_dir}/summaries/capability_indices.csv")


# ======================================================================
# 6. LJUNG-BOX DIAGNOSTICS - REAL / STAND-IN PROCESSES
# ======================================================================

lb_sets = {
    "Papermaking": {"Raw Z": paper_test, "AR": paper_res_test,
                    "AR-RNN": paper_hybrid_rnn_residuals, "AR-LSTM": paper_hybrid_lstm_residuals},
    "Viscosity":   {"Raw Z": vis_test, "AR": vis_res_test,
                    "AR-RNN": vis_hybrid_rnn_residuals, "AR-LSTM": vis_hybrid_lstm_residuals},
    "Sunspots":    {"Raw Z": sun_test, "AR": sun_res_test,
                    "AR-RNN": sun_hybrid_rnn_residuals, "AR-LSTM": sun_hybrid_lstm_residuals},
}
lb_dirs = {"Papermaking": paper_dir, "Viscosity": vis_dir, "Sunspots": sun_dir}

for name, series in lb_sets.items():
    lb_tab = pd.DataFrame(
        {k: acorr_ljungbox(v, lags = lb_lags, return_df = True)["lb_pvalue"].values
         for k, v in series.items()},
        index = [f"lag {l}" for l in lb_lags])
    print(f"\nLjung-Box p-values - {name}")
    print(lb_tab.round(4))
    lb_tab.round(4).to_csv(f"{lb_dirs[name]}/summaries/ljung_box_pvalues.csv")


# ======================================================================
# 7. GENERATED AR(1) PROCESSES WITH DIFFERENT INNOVATION DISTRIBUTIONS
# ======================================================================

# ---- generate R replications for every (distribution, phi) condition ----
data = {}

for i, dist in enumerate(distribution):
    data[dist] = {}

    for t in range(len(phi)):
        data[dist][phi[t]] = [
            generate_ar1(
                n = n,
                mu = mu,
                phi = phi[t],
                innovation_sd = np.sqrt(1 - phi[t] ** 2),
                distribution = dist,
                seed = 1000 * i + 100 * t + r
            )
            for r in range(R)
        ]

# ---- figures: first replication of every condition ----
for dist in distribution:

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    axes = axes.flatten()

    for t, p in enumerate(phi):

        axes[t].plot(data[dist][p][0], linewidth = 0.8)
        axes[t].set_title(f"Phi = {p}")
        axes[t].set_xlabel("Time")
        axes[t].set_ylabel("X(t)")
        axes[t].grid(alpha=0.3)

    fig.suptitle(f"AR(1) Process - {dist} Innovations",
                 fontsize=15)

    plt.tight_layout()
    plt.savefig(f"{gen_dir}/{dist}/figures/ar1_processes.png", dpi = 150)
    plt.close()

# ---- Monte Carlo loop ----
results = []
warnings.filterwarnings("ignore")

for i, dist in enumerate(distribution):
    for t, p in enumerate(phi):
        for r in range(R):

            print(f"[generated AR] {dist} | phi = {p} | replication {r + 1}/{R}")

            x = data[dist][p][r]
            x_split = int(0.70 * len(x))
            x_train, x_test = x[:x_split], x[x_split:]

            # ---- Stage I: AR, order by AIC over 1..5 (use range(1, 2) to retain AR(1)) ----
            ar_fit = min((ARIMA(x_train, order = (k, 0, 0)).fit() for k in range(1, 6)),
                         key = lambda m: m.aic)
            ar_full = ar_fit.append(x_test, refit = False)
            ar_pred = np.asarray(ar_full.fittedvalues)
            ar_res_test = np.asarray(ar_full.resid)[x_split:]

            # ---- scale the process (training only) and build all windows (times w ... n-1) ----
            scaler = MinMaxScaler()
            tr_s = scaler.fit_transform(x_train.reshape(-1, 1)).flatten()
            all_s = np.concatenate([tr_s, scaler.transform(x_test.reshape(-1, 1)).flatten()])
            X_all = np.array([all_s[s - w : s] for s in range(w, len(x))])
            y_all = all_s[w:]

            n_trw = x_split - w                       # training windows
            val_split = int(0.75 * n_trw)             # last 25% of them = validation

            X_tr_t  = torch.tensor(X_all[:val_split], dtype = torch.float32, device = device)
            y_tr_t  = torch.tensor(y_all[:val_split].reshape(-1, 1), dtype = torch.float32, device = device)
            X_val_t = torch.tensor(X_all[val_split:n_trw], dtype = torch.float32, device = device)
            y_val_t = torch.tensor(y_all[val_split:n_trw].reshape(-1, 1), dtype = torch.float32, device = device)

            train_loader = DataLoader(TensorDataset(X_tr_t.unsqueeze(-1), y_tr_t), batch_size = 64, shuffle = True)
            val_loader   = DataLoader(TensorDataset(X_val_t.unsqueeze(-1), y_val_t), batch_size = 64, shuffle = False)

            # ---- Stage II: stand-alone RNN and LSTM forecasting Z_t ----
            torch.manual_seed(1000 * i + 100 * t + r)
            with contextlib.redirect_stdout(io.StringIO()):         # silence epoch prints
                rnn_model, _ = train_rnn(RNN(window_size = w, hidden = 8).to(device),
                                         X_tr_t, y_tr_t, X_val_t, y_val_t,
                                         epochs = 300, lr = 0.001, chunk_size = 16, patience = 20)  # PDF primary: 32
                lstm_model, _ = train_lstm(LSTM(hidden = 8).to(device), train_loader, val_loader,
                                           epochs = 300, lr = 0.001, patience = 20)

            rnn_pred_s  = predict_rnn(rnn_model, torch.tensor(X_all, dtype = torch.float32, device = device))
            lstm_pred_s = predict_lstm(lstm_model, X_all)
            rnn_pred  = scaler.inverse_transform(rnn_pred_s.reshape(-1, 1)).flatten()    # index i <-> time w+i
            lstm_pred = scaler.inverse_transform(lstm_pred_s.reshape(-1, 1)).flatten()

            # ---- Stage III: validation-fitted blend weights, hybrid residuals ----
            z_val  = x[w + val_split : x_split]
            ar_val = ar_pred[w + val_split : x_split]
            vs = slice(val_split, n_trw)
            d_rnn, d_lstm = rnn_pred[vs] - ar_val, lstm_pred[vs] - ar_val
            lam_rnn  = np.clip(np.sum((z_val - ar_val) * d_rnn)  / (np.sum(d_rnn ** 2)  + 1e-12), 0, 1)
            lam_lstm = np.clip(np.sum((z_val - ar_val) * d_lstm) / (np.sum(d_lstm ** 2) + 1e-12), 0, 1)

            ar_test  = ar_pred[x_split:]
            hyb_rnn  = (1 - lam_rnn)  * ar_test + lam_rnn  * rnn_pred[n_trw:]
            hyb_lstm = (1 - lam_lstm) * ar_test + lam_lstm * lstm_pred[n_trw:]

            # ---- Stage IV: Ljung-Box on the hold-out series ----
            lb_series = [x_test, ar_res_test, x_test - hyb_rnn, x_test - hyb_lstm]   # same order as table rows
            lb = np.array([acorr_ljungbox(s_, lags = lb_lags, return_df = True)["lb_pvalue"].values
                           for s_ in lb_series])

            # ---- Stage V: PCIs (fixed limits T=0, LSL=-3, USL=3; off-target shifts by 0.5) ----
            for off in (0.0, 0.5):
                limits = (-3 + off, 3 + off, off)
                tab = capability_table(x_train, x_test,
                                       {"AR": ar_res_test,
                                        "AR-RNN": x_test - hyb_rnn,
                                        "AR-LSTM": x_test - hyb_lstm},
                                       limits = limits, apply_rule = False)

                true_act = normal_pci(1.0, 0.0, *limits)                   # Var(Z) = 1
                true_pot = normal_pci(np.sqrt(1 - p ** 2), 0.0, *limits)   # innovation sd
                for k in true_act:
                    tab[f"true_{k}"] = [true_act[k]] + [true_pot[k]] * 3

                tab["lam"] = [np.nan, np.nan, lam_rnn, lam_lstm]
                for j, l in enumerate(lb_lags):
                    tab[f"lb_p{l}"] = lb[:, j]

                tab = tab.assign(dist = dist, phi = p, rep = r, offset = off,
                                 p_ar = ar_fit.model_orders["ar"])
                results.append(tab.reset_index())

results_df = pd.concat(results, ignore_index = True)

# ---- Monte Carlo summary (mean, sd, bias, mse against the true normal-based indices) ----
idx = ["dist", "phi", "offset", "Series"]
ks = ["Cp", "Cpk", "Cpm", "Cpmk"]

for k in ks:
    results_df[f"err_{k}"] = results_df[k] - results_df[f"true_{k}"]

summary = results_df.groupby(idx).agg(
    **{f"{k}_mean": (k, "mean") for k in ks},
    **{f"{k}_sd":   (k, "std") for k in ks},
    **{f"{k}_bias": (f"err_{k}", "mean") for k in ks},
    **{f"{k}_mse":  (f"err_{k}", lambda e: np.mean(e ** 2)) for k in ks},
)
print(summary.round(3))

# ---- Ljung-Box: share of replications with no remaining autocorrelation (p > 0.05) ----
lb_cols = [f"lb_p{l}" for l in lb_lags]
lb_summary = (results_df[results_df.offset == 0.0]
              .groupby(["dist", "phi", "Series"])[lb_cols]
              .agg(lambda s_: (s_ > 0.05).mean()).round(2))
print(lb_summary)

# ---- save: one sub-folder per innovation distribution, plus the combined files ----
for dist in distribution:
    results_df[results_df.dist == dist].to_csv(
        f"{gen_dir}/{dist}/summaries/replication_results.csv", index = False)
    summary.loc[dist].round(4).to_csv(
        f"{gen_dir}/{dist}/summaries/monte_carlo_summary.csv")
    lb_summary.loc[dist].to_csv(
        f"{gen_dir}/{dist}/summaries/ljung_box_pass_rate.csv")

results_df.to_csv(f"{gen_dir}/summaries/replication_results_all.csv", index = False)
summary.round(4).to_csv(f"{gen_dir}/summaries/monte_carlo_summary_all.csv")
lb_summary.to_csv(f"{gen_dir}/summaries/ljung_box_pass_rate_all.csv")

print(f"\nAll figures and summaries saved under: {os.path.abspath(OUT_DIR)}")
