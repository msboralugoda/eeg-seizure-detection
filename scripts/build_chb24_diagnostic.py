"""
Builds 05_chb24_diagnostics.ipynb: investigates why chb24 collapsed under the CNN (AUPRC 0.010,
FA/h 1799.92) despite being one of the classical baseline's BEST patients (AUPRC 0.630, FA/h 4.98).
Reuses the cached raw_signal_cache/ and cnn_window_index.csv from the completed CNN notebook's
Output -- no EDF reprocessing, only chb24's fold is retrained (a few minutes, not the full 12-fold
run).
"""
import json

def code_cell(src):
    return {
        "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
        "source": src.strip("\n").splitlines(keepends=True),
    }

def md_cell(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}

cells = []

cells.append(md_cell("""
# Stage 3b: chb24 diagnostic (CNN-specific collapse)

chb24 was one of the classical baseline's *best* patients (AUPRC 0.630, 16/16 events, 4.98 FA/h),
but collapsed under the deep CNN (AUPRC 0.010, FA/h 1799.92 -- almost 30 false alarms a minute).
This notebook investigates why, reusing the already-cached continuous raw signal
(`raw_signal_cache/`) and `cnn_window_index.csv` from the completed `04_deep_cnn_lopo` notebook's
Output -- no EDF reprocessing. Only chb24's fold is retrained (a few minutes on GPU), not all 12.

**Before running**, attach the completed `04_deep_cnn_lopo` notebook's Output as an input data
source. Turn the GPU accelerator on (needed to retrain chb24's fold).

Two hypotheses are tested directly:
1. **Localized artifact**: chb24's per-patient z-score scaler got skewed by one bad file/segment
   (an electrode artifact, a saturation event), so the normalized signal has extreme outlier
   values concentrated in one or two files -- a data-quality explanation.
2. **Genuine generalization failure**: the false-positive rate is roughly uniform across all of
   chb24's files, meaning the model's issue isn't localized to a bad segment -- a model/signal
   explanation, structurally the same category of finding as chb06's (two independent model
   families failing on a patient, just via different mechanisms).
"""))

cells.append(code_cell("""
import os
import glob
import json as _json
from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

import torch
import torch.nn as nn

pd.set_option("display.max_rows", 40)
pd.set_option("display.width", 140)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)
"""))

cells.append(md_cell("## 1. Discover and load cached artifacts"))

cells.append(code_cell("""
def find_file(filename, search_root="/kaggle/input"):
    matches = glob.glob(os.path.join(search_root, "**", filename), recursive=True)
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} under {search_root}. Make sure the completed "
            f"04_deep_cnn_lopo notebook's Output is attached as an input to this notebook."
        )
    return matches[0]

def find_dir_containing(filename, search_root="/kaggle/input"):
    return os.path.dirname(find_file(filename, search_root))

window_index_path = find_file("cnn_window_index.csv")
cache_root = find_dir_containing("cnn_window_index.csv")
RAW_CACHE_DIR = os.path.join(cache_root, "raw_signal_cache")

print("window_index_path:", window_index_path)
print("RAW_CACHE_DIR:    ", RAW_CACHE_DIR)
assert os.path.isdir(os.path.join(RAW_CACHE_DIR, "chb24")), \\
    f"expected a chb24 subfolder under {RAW_CACHE_DIR}"
"""))

cells.append(code_cell("""
window_index = pd.read_csv(window_index_path)
print(f"{len(window_index)} total windows, patients: {sorted(window_index['patient'].unique())}")

COMMON_CHANNELS = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1',
                   'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
                   'FZ-CZ', 'CZ-PZ', 'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8']
SFREQ_NEW = 100
WINDOW_SEC = 4
STRIDE_SEC = 2
WINDOW_SAMPLES = int(round(WINDOW_SEC * SFREQ_NEW))
NEG_POS_RATIO = 30
N_VAL_PATIENTS = 2
N_EPOCHS = 15
BATCH_SIZE = 256
LR = 1e-3
ALL_PATIENTS = sorted(window_index["patient"].unique())
"""))

cells.append(md_cell("""
## 2. Hypothesis 1: is chb24's normalized signal full of extreme outliers?

Compares chb24's already-normalized (z-scored at caching time) continuous signal against two of
the classical baseline's best patients (chb01, chb09) as a reference for what "well-behaved" looks
like. A patient whose per-patient scaler got skewed by an artifact segment will show a much larger
fraction of extreme values than a healthy comparison patient.
"""))

cells.append(code_cell("""
def load_patient_continuous_signal(patient, cache_dir, max_files=None):
    patient_dir = os.path.join(cache_dir, patient)
    files = sorted(f for f in os.listdir(patient_dir) if f.endswith(".npy"))
    if max_files:
        files = files[:max_files]
    arrays = [np.load(os.path.join(patient_dir, f)).astype(np.float32) for f in files]
    return arrays, files

def channel_outlier_stats(arrays, extreme_thresh=(5, 10)):
    flat = np.concatenate([a.ravel() for a in arrays])
    t1, t2 = extreme_thresh
    return {
        "mean": float(flat.mean()), "std": float(flat.std()),
        "min": float(flat.min()), "max": float(flat.max()),
        "p999": float(np.percentile(flat, 99.9)), "p0001": float(np.percentile(flat, 0.1)),
        f"frac_abs_gt_{t1}": float((np.abs(flat) > t1).mean()),
        f"frac_abs_gt_{t2}": float((np.abs(flat) > t2).mean()),
    }

for patient in ["chb01", "chb09", "chb24"]:
    arrays, files = load_patient_continuous_signal(patient, RAW_CACHE_DIR)
    stats = channel_outlier_stats(arrays)
    print(f"{patient} ({len(files)} files): " + ", ".join(f"{k}={v:.4f}" for k, v in stats.items()))
"""))

cells.append(md_cell("""
## 3. Hypothesis 2: retrain chb24's fold and check whether false positives are localized

Reuses the exact same undersampling, patient-level validation split, model architecture and
training loop as the main notebook, just for this one fold -- fast, since no EDF reprocessing is
needed, only cached arrays are reloaded. A per-file false-positive breakdown then tells apart a
localized-artifact explanation (one bad file, everything else clean) from a uniform,
chb06-style generalization failure (every file shows a similar elevated rate).
"""))

cells.append(code_cell("""
class FileCache:
    def __init__(self, cache_dir, max_files=24):
        self.cache_dir = cache_dir
        self.max_files = max_files
        self._store = OrderedDict()

    def get(self, patient, file_name):
        key = (patient, file_name)
        if key in self._store:
            self._store.move_to_end(key)
            return self._store[key]
        path = os.path.join(self.cache_dir, patient, file_name.replace(".edf", ".npy"))
        arr = np.load(path).astype(np.float32)
        self._store[key] = arr
        self._store.move_to_end(key)
        if len(self._store) > self.max_files:
            self._store.popitem(last=False)
        return arr

def iterate_batches(window_df, cache, batch_size, shuffle, seed=0):
    rng = np.random.default_rng(seed)
    groups = list(window_df.groupby(["patient", "file_name"], sort=False))
    if shuffle:
        rng.shuffle(groups)
    buf_X, buf_y = [], []
    for (patient, file_name), g in groups:
        arr = cache.get(patient, file_name)
        starts = g["start_sample"].values
        labels = g["label"].values
        order = np.arange(len(starts))
        if shuffle:
            rng.shuffle(order)
        for idx in order:
            s = starts[idx]
            buf_X.append(arr[:, s:s + WINDOW_SAMPLES])
            buf_y.append(labels[idx])
            if len(buf_X) == batch_size:
                yield np.stack(buf_X), np.array(buf_y, dtype=np.float32)
                buf_X, buf_y = [], []
    if buf_X:
        yield np.stack(buf_X), np.array(buf_y, dtype=np.float32)

file_cache = FileCache(RAW_CACHE_DIR, max_files=24)

class SeizureCNN(nn.Module):
    def __init__(self, n_channels=len(COMMON_CHANNELS)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=5, padding=2), nn.BatchNorm1d(256), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(-1)

def undersample_idx(idx_full, y_full, neg_pos_ratio, seed):
    pos_idx = idx_full[y_full == 1]
    neg_idx = idx_full[y_full == 0]
    n_neg_keep = min(len(neg_idx), len(pos_idx) * neg_pos_ratio)
    rng = np.random.default_rng(seed)
    neg_idx_sampled = (rng.choice(neg_idx, size=n_neg_keep, replace=False)
                       if len(neg_idx) > n_neg_keep else neg_idx)
    return np.concatenate([pos_idx, neg_idx_sampled])

@torch.no_grad()
def predict_proba(model, df, cache, batch_size=512):
    assert df.index.equals(pd.RangeIndex(len(df)))
    model.eval()
    probs = np.zeros(len(df), dtype=np.float32)
    for (patient, file_name), g in df.groupby(["patient", "file_name"], sort=False):
        arr = cache.get(patient, file_name)
        starts = g["start_sample"].values
        positions = g.index.values
        for i in range(0, len(starts), batch_size):
            batch_starts = starts[i:i + batch_size]
            batch_positions = positions[i:i + batch_size]
            X = np.stack([arr[:, s:s + WINDOW_SAMPLES] for s in batch_starts])
            xb = torch.from_numpy(X).float().to(DEVICE)
            batch_probs = torch.sigmoid(model(xb)).cpu().numpy()
            probs[batch_positions] = batch_probs
    return probs
"""))

cells.append(code_cell("""
HELD_OUT = "chb24"
seed = 42
remaining = sorted(p for p in ALL_PATIENTS if p != HELD_OUT)
val_patients = remaining[:N_VAL_PATIENTS]
train_patients = remaining[N_VAL_PATIENTS:]

train_mask = window_index["patient"].isin(train_patients).values
val_mask = window_index["patient"].isin(val_patients).values
test_mask = (window_index["patient"] == HELD_OUT).values

train_idx_full = np.nonzero(train_mask)[0]
y_train_full = window_index["label"].values[train_mask]
train_idx = undersample_idx(train_idx_full, y_train_full, NEG_POS_RATIO, seed)
train_df = window_index.iloc[train_idx].reset_index(drop=True)

val_idx_full = np.nonzero(val_mask)[0]
y_val_full = window_index["label"].values[val_mask]
val_idx = undersample_idx(val_idx_full, y_val_full, NEG_POS_RATIO, seed + 1)
val_df = window_index.iloc[val_idx].reset_index(drop=True)

test_df = window_index[test_mask].reset_index(drop=True)

print(f"train rows={len(train_df)}, val rows={len(val_df)}, test rows={len(test_df)} "
      f"(pos={int((test_df['label']==1).sum())})")

torch.manual_seed(seed)
model = SeizureCNN().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.BCEWithLogitsLoss()

best_val_auprc = -1.0
best_state = None
for epoch in range(N_EPOCHS):
    model.train()
    epoch_losses = []
    for X, y in iterate_batches(train_df, file_cache, BATCH_SIZE, shuffle=True, seed=seed + epoch):
        xb = torch.from_numpy(X).float().to(DEVICE)
        yb = torch.from_numpy(y).float().to(DEVICE)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        epoch_losses.append(loss.item())
    val_proba = predict_proba(model, val_df, file_cache, batch_size=512)
    val_auprc = average_precision_score(val_df["label"].values, val_proba)
    print(f"epoch {epoch}: train loss {np.mean(epoch_losses):.4f}, val AUPRC {val_auprc:.4f}")
    if val_auprc > best_val_auprc:
        best_val_auprc = val_auprc
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
test_proba = predict_proba(model, test_df, file_cache, batch_size=512)
print(f"\\nretrained chb24 fold done, best val AUPRC {best_val_auprc:.4f}")
"""))

cells.append(code_cell("""
def best_f1_threshold(y_true, y_proba):
    precision, recall, thresh = precision_recall_curve(y_true, y_proba)
    f1 = np.where((precision + recall) > 0, 2 * precision * recall / (precision + recall + 1e-12), 0)
    if len(thresh) == 0:
        return 0.5
    best_idx = int(np.argmax(f1[:-1])) if len(f1) > 1 else 0
    return float(thresh[best_idx])

def per_file_false_positive_rate(test_df, y_pred_binary, min_windows=20):
    df = test_df.copy()
    df["pred"] = y_pred_binary
    interictal = df[df["label"] == 0]
    rows = []
    for file_name, g in interictal.groupby("file_name"):
        if len(g) < min_windows:
            continue
        rows.append({"file_name": file_name, "n_windows": len(g), "fp_rate": g["pred"].mean()})
    return pd.DataFrame(rows).sort_values("fp_rate", ascending=False).reset_index(drop=True)

y_true = test_df["label"].values
auprc = average_precision_score(y_true, test_proba)
thresh = best_f1_threshold(y_true, test_proba)
y_pred = (test_proba >= thresh).astype(int)

pos_proba = test_proba[y_true == 1]
neg_proba = test_proba[y_true == 0]
print(f"AUPRC: {auprc:.4f}, best-F1 threshold: {thresh:.6f}")
print(f"mean predicted P(seizure) | true ictal:      {pos_proba.mean():.4f} (n={len(pos_proba)})")
print(f"mean predicted P(seizure) | true interictal:  {neg_proba.mean():.4f} (n={len(neg_proba)})")
print(f"fraction of interictal windows flagged at this threshold: {(y_pred[y_true==0]==1).mean():.4f}")

print("\\n--- per-file false-positive rate (sorted, worst first) ---")
fp_table = per_file_false_positive_rate(test_df, y_pred)
print(fp_table)
"""))

cells.append(md_cell("""
## 4. Reading the results

- If section 2 shows chb24's normalized signal has a far larger fraction of extreme values
  (`frac_abs_gt_5` / `frac_abs_gt_10`) than chb01/chb09, that supports the localized-artifact
  hypothesis: something in chb24's raw recording (a saturation event, a bad electrode segment)
  skewed its per-patient scaler, and the CNN -- which sees raw amplitude directly, unlike the
  classical pipeline's hand-crafted band-power/Hjorth features, which are far less sensitive to a
  single extreme-amplitude segment -- is far more exposed to that distortion.
- If section 3's per-file false-positive table shows one or two files sitting far above the rest,
  that confirms the problem is localized to specific recording segments, not a global failure to
  generalize to this patient. If instead every file shows a broadly similar, elevated
  false-positive rate, that points to a genuine generalization failure, structurally the same kind
  of finding as chb06 (just with a different underlying cause, since chb24 is not a distributional
  outlier among the 12 patients the way chb06 was investigated to be).
- Either way, this explains why the classical pipeline was unaffected by whatever is happening
  here: hand-crafted features like Hjorth parameters and band power are normalized/relative
  quantities, inherently more robust to a single extreme-amplitude segment than a CNN operating
  directly on raw, per-patient z-scored amplitude.
"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open("05_chb24_diagnostics.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("wrote 05_chb24_diagnostics.ipynb")
