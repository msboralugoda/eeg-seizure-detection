"""
Builds 04_deep_cnn_lopo.ipynb as raw nbformat JSON, same approach used for every other
notebook in this project (no nbformat/nbclient dependency needed).
"""
import json

def code_cell(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.strip("\n").splitlines(keepends=True),
    }

def md_cell(src):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.strip("\n").splitlines(keepends=True),
    }

cells = []

cells.append(md_cell("""
# Stage 3: Deep CNN seizure detection (LOPO-CV), compared against the classical baseline

Same leave-one-patient-out protocol, same 12-patient subset, same event-level sensitivity and
false-alarms-per-hour metrics as the classical Random Forest baseline (mean AUPRC 0.537, 69/78
events detected, mean FA/h 7.74), so the two are directly comparable. This notebook trains a 1D
CNN directly on raw (filtered, resampled, per-patient normalized) EEG windows instead of hand
crafted features.

**Before running, attach two input data sources:**
1. The original CHB-MIT Kaggle mirror dataset (`abhishekinnvonix/seizure-epilepcy-chb-mit-eeg-dataset-pediatric`)
   -- needed to read raw EDF files once, to build the resampled signal cache below.
2. The completed `chbmit_seizure_detection_stage1_2_combined` notebook's Output -- reused for
   `chbmit_full_manifest.csv` and `chosen_patients.json`, so this notebook doesn't need to
   re-parse every patient's `summary.txt` file from scratch.

**Turn the accelerator ON this time** (GPU, e.g. T4 x2 or P100) -- unlike the classical baseline,
this stage trains a neural network and needs it. Use Save Version -> Save & Run All (Commit), same
reason as before: this will likely run for over an hour and an interactive session's working
directory isn't preserved if the browser disconnects.

**Why raw signal is resampled to 100 Hz instead of kept at the original 256 Hz**: storing all
1.1M+ windows at the original rate across 22 channels would be roughly 100 GB, far past Kaggle's
disk quota. Storing the continuous per-file signal (not per-window, which would double-count the
50% window overlap) at 100 Hz as float16 brings the total cache down to about 9-10 GB, comfortably
inside quota. 100 Hz keeps a Nyquist frequency of 50 Hz, safely above the 40 Hz upper cutoff
already used in preprocessing, so no information already kept by the bandpass filter is lost.
"""))

cells.append(code_cell("""
import os
import glob
import json as _json
import time
from collections import OrderedDict

import numpy as np
import pandas as pd
import mne
from scipy.signal import resample_poly
from sklearn.metrics import average_precision_score, precision_recall_curve

import torch
import torch.nn as nn

mne.set_log_level("ERROR")
pd.set_option("display.max_rows", 30)
pd.set_option("display.width", 140)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)
if DEVICE.type != "cuda":
    print("WARNING: no GPU detected. Check Settings -> Accelerator is set to GPU T4 x2 (or similar) "
          "before committing this notebook, or training will be far slower than expected.")
"""))

cells.append(md_cell("""
## 1. Discover inputs

Same auto-discovery pattern used throughout this project: search every mounted input dataset for
the files we need, rather than hardcoding an exact mount path.
"""))

cells.append(code_cell("""
def find_file(filename, search_root="/kaggle/input"):
    matches = glob.glob(os.path.join(search_root, "**", filename), recursive=True)
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} under {search_root}. Check that both input data sources "
            f"described in the intro cell are attached to this notebook."
        )
    if len(matches) > 1:
        print(f"Warning: multiple matches for {filename}, using the first:")
        for m in matches:
            print(" ", m)
    return matches[0]

def find_dataset_root(marker_dirname="chb01", search_root="/kaggle/input"):
    \"\"\"Locates the root folder of the raw CHB-MIT mirror: the directory that contains every
    patient's own subfolder (chb01/, chb02/, ..., chb24/) as siblings. Searches for the chb01
    directory itself and returns its PARENT -- not chb01-summary.txt's own folder, which IS the
    chb01 directory (the summary file lives inside each patient's own subfolder, not at the
    dataset root), a mistake the first version of this function made.\"\"\"
    matches = [
        p for p in glob.glob(os.path.join(search_root, "**", marker_dirname), recursive=True)
        if os.path.isdir(p)
    ]
    if not matches:
        raise FileNotFoundError(
            f"Could not find a '{marker_dirname}' directory under {search_root}. Make sure the "
            f"raw CHB-MIT mirror dataset is attached as an input to this notebook."
        )
    root = os.path.dirname(matches[0])
    return root

manifest_path = find_file("chbmit_full_manifest.csv")
chosen_patients_path = find_file("chosen_patients.json")
RAW_DATA_ROOT = find_dataset_root()

print("manifest_path:    ", manifest_path)
print("chosen_patients_path:", chosen_patients_path)
print("RAW_DATA_ROOT:    ", RAW_DATA_ROOT)

# Fail fast and loudly if the resolved root doesn't actually hold every chosen patient's folder,
# rather than silently skipping files one by one (as happened before this check was added) and
# wasting GPU time training on an empty or near-empty dataset.
with open(chosen_patients_path) as _f:
    _chosen_preview = _json.load(_f)
_missing_patient_dirs = [p for p in _chosen_preview if not os.path.isdir(os.path.join(RAW_DATA_ROOT, p))]
if _missing_patient_dirs:
    raise FileNotFoundError(
        f"RAW_DATA_ROOT={RAW_DATA_ROOT} does not contain a folder for: {_missing_patient_dirs}. "
        f"The dataset root was resolved incorrectly, or the mirror dataset isn't fully attached. "
        f"Contents of RAW_DATA_ROOT: {sorted(os.listdir(RAW_DATA_ROOT))[:30]}"
    )
print(f"Verified: all {len(_chosen_preview)} chosen patients have a folder under RAW_DATA_ROOT.")
"""))

cells.append(code_cell("""
manifest = pd.read_csv(manifest_path)
manifest["seizure_intervals"] = manifest["seizure_intervals"].apply(_json.loads)
manifest["channels"] = manifest["channels"].apply(_json.loads)

with open(chosen_patients_path) as f:
    CHOSEN_PATIENTS = _json.load(f)
print(f"{len(CHOSEN_PATIENTS)} chosen patients:", CHOSEN_PATIENTS)
print(manifest.head())
"""))

cells.append(md_cell("""
## 2. Constants

Same common-channel list and window/stride-in-seconds as the classical pipeline, so results are
comparable. Sampling rate is the one thing that changes (256 Hz -> 100 Hz), for the storage-budget
reason explained in the intro cell.
"""))

cells.append(code_cell("""
COMMON_CHANNELS = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1',
                   'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
                   'FZ-CZ', 'CZ-PZ', 'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8']

SFREQ_ORIG = 256
SFREQ_NEW = 100          # resampled rate for the raw-signal cache (see intro cell for why)
WINDOW_SEC = 4
STRIDE_SEC = 2
WINDOW_SAMPLES = int(round(WINDOW_SEC * SFREQ_NEW))   # 400
STRIDE_SAMPLES = int(round(STRIDE_SEC * SFREQ_NEW))   # 200

NEG_POS_RATIO = 30       # same undersampling ratio as the classical baseline, for comparability
N_VAL_PATIENTS = 2       # patients reserved for validation/best-epoch selection each fold
N_EPOCHS = 15
BATCH_SIZE = 256
LR = 1e-3

WORKING_DIR = "/kaggle/working"
RAW_CACHE_DIR = os.path.join(WORKING_DIR, "raw_signal_cache")
CNN_FOLD_CACHE_DIR = os.path.join(WORKING_DIR, "cnn_fold_cache")
os.makedirs(RAW_CACHE_DIR, exist_ok=True)
os.makedirs(CNN_FOLD_CACHE_DIR, exist_ok=True)

from math import gcd
_g = gcd(SFREQ_NEW, SFREQ_ORIG)
RESAMPLE_UP, RESAMPLE_DOWN = SFREQ_NEW // _g, SFREQ_ORIG // _g
print(f"resample_poly up={RESAMPLE_UP}, down={RESAMPLE_DOWN} (= {SFREQ_NEW}/{SFREQ_ORIG} exactly)")
"""))

cells.append(md_cell("""
## 3. Channel resolution and filtering/resampling

mne auto-renames a genuine duplicate channel name (e.g. chb01's `T8-P8` appearing twice in the
original montage) by appending a numeric suffix at load time: `T8-P8` becomes `T8-P8-0` and
`T8-P8-1`. Both copies get the suffix, so looking for a bare `T8-P8` anywhere in the channel list
to decide "is this a renamed duplicate" never finds one -- the fix below strips the suffix
whenever it's present (a trailing `-<digits>` is never a genuine CHB-MIT channel name; real names
end in things like `F7`, `O1`, `FT10`, which mix letters and digits) and then *drops* the later
occurrence, keeping the first, since mne will not allow two channels to share a name after
renaming.
"""))

cells.append(code_cell("""
import re

def strip_mne_suffix(name):
    \"\"\"Strips a trailing '-<digits>' suffix, which is exactly the pattern mne appends when it
    auto-renames a duplicate channel name. Never fires on a genuine CHB-MIT channel name, since
    those never end in a bare digit-only suffix after a dash.\"\"\"
    m = re.match(r"^(.*)-(\\d+)$", name)
    return m.group(1) if m else name

def plan_dedupe_and_rename(ch_names):
    \"\"\"Returns (to_drop, rename_map): which original channel names to drop (keeping the FIRST
    occurrence of each canonical name) and how to rename the channels that remain.\"\"\"
    seen = set()
    to_drop = []
    for name in ch_names:
        canon = strip_mne_suffix(name)
        if canon in seen:
            to_drop.append(name)
        else:
            seen.add(canon)
    remaining = [n for n in ch_names if n not in to_drop]
    return to_drop, {n: strip_mne_suffix(n) for n in remaining}

def load_filter_resample(edf_path, common_channels):
    \"\"\"Loads one EDF file, resolves/deduplicates channel names, picks/reorders to
    common_channels, applies the same 0.5-40Hz bandpass + 60Hz notch as the classical pipeline,
    then resamples to SFREQ_NEW. Returns a (n_channels, n_samples_new) float32 array. Filtering
    happens BEFORE resampling (band-limit first, then downsample) to avoid aliasing.\"\"\"
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    to_drop, rename_map = plan_dedupe_and_rename(raw.ch_names)
    if to_drop:
        raw.drop_channels(to_drop)
    raw.rename_channels(rename_map)
    raw.pick(common_channels)
    raw.reorder_channels(common_channels)
    raw.filter(l_freq=0.5, h_freq=40.0, verbose=False)
    try:
        raw.notch_filter(60.0, verbose=False)
    except Exception:
        pass
    data = raw.get_data().astype(np.float32)  # (n_channels, n_samples_orig)
    data_rs = resample_poly(data, RESAMPLE_UP, RESAMPLE_DOWN, axis=-1).astype(np.float32)
    return data_rs
"""))

cells.append(md_cell("""
## 4. Per-patient scaler (streaming, fit on interictal portions only, at the new sampling rate)

Same streaming-statistics approach as the classical pipeline's `fit_patient_scaler` (never holds
more than one file in memory at a time, which is what fixed the original OOM crash in Stage 2).
Refit at the new rate rather than reusing the classical scaler, since resampling changes the
signal's numeric scale slightly.
"""))

cells.append(code_cell("""
def _accumulate_scaler_stats(rows, common_channels):
    total_sum = np.zeros(len(common_channels), dtype=np.float64)
    total_sumsq = np.zeros(len(common_channels), dtype=np.float64)
    total_count = 0
    for _, row in rows.iterrows():
        edf_path = os.path.join(RAW_DATA_ROOT, row["patient"], row["file_name"])
        if not os.path.exists(edf_path):
            continue
        data = load_filter_resample(edf_path, common_channels)
        total_sum += data.sum(axis=1)
        total_sumsq += (data.astype(np.float64) ** 2).sum(axis=1)
        total_count += data.shape[1]
    return total_sum, total_sumsq, total_count


def fit_patient_scaler_raw(patient_rows, common_channels):
    # Prefer fully seizure-free files for fitting (same rule as the classical scaler), so
    # ictal segments don't skew the normalization stats.
    interictal_rows = patient_rows[patient_rows["n_seizures"] == 0]
    total_sum, total_sumsq, total_count = _accumulate_scaler_stats(interictal_rows, common_channels)

    if total_count == 0:
        # Some patients (e.g. chb24) genuinely have no file that is entirely seizure-free --
        # every recorded file contains at least one event. That's a real property of the
        # patient's data, not an error, so fall back to using ALL of this patient's files,
        # exactly like the classical pipeline's fit_patient_scaler already does. A handful of
        # ictal samples mixed into a scaler fit from otherwise-long recordings barely shifts
        # mean/std, and a real computed scaler from mixed data is far better than failing the
        # whole run or (as before) silently returning a fake mean=0/std=1 no-op scaler.
        patients_seen = patient_rows["patient"].unique().tolist()
        print(f"fit_patient_scaler_raw: no fully-interictal file for {patients_seen}; "
              f"falling back to all {len(patient_rows)} files for this patient's scaler.")
        total_sum, total_sumsq, total_count = _accumulate_scaler_stats(patient_rows, common_channels)

    if total_count == 0:
        # Genuinely no usable file at all, interictal or not -- every path was missing or
        # unreadable. This really is fatal and really does mean a path/data problem (wrong
        # RAW_DATA_ROOT, manifest/disk mismatch, stale cache), not a property of the patient.
        patients_seen = patient_rows["patient"].unique().tolist()
        raise RuntimeError(
            f"fit_patient_scaler_raw: found ZERO usable files of ANY kind (interictal or "
            f"not) for patient(s) {patients_seen} ({len(patient_rows)} candidate rows). "
            f"Every file for this patient is missing/unreadable on disk. Check RAW_DATA_ROOT "
            f"and the manifest paths, and delete any stale raw_signal_cache/<patient>/"
            f"_scaler.npz before rerunning, rather than relying on a placeholder scaler."
        )

    mean = total_sum / total_count
    var = total_sumsq / total_count - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-12))
    return mean, std
"""))

cells.append(md_cell("""
## 5. Raw-signal caching loop (per-patient, per-file checkpointing)

Filters, resamples, per-patient-normalizes and caches each file's continuous signal to disk as
float16 (halves storage versus float32, with negligible precision loss for this purpose). Skips
any file already cached, so an interrupted run resumes rather than restarting from scratch -- same
pattern that saved the classical pipeline's feature extraction earlier in this project.
"""))

cells.append(code_cell("""
window_index_rows = []

for patient in CHOSEN_PATIENTS:
    patient_dir = os.path.join(RAW_CACHE_DIR, patient)
    os.makedirs(patient_dir, exist_ok=True)
    patient_rows = manifest[manifest["patient"] == patient]

    scaler_path = os.path.join(patient_dir, "_scaler.npz")
    if os.path.exists(scaler_path):
        scaler = np.load(scaler_path)
        mean, std = scaler["mean"], scaler["std"]
    else:
        t0 = time.time()
        mean, std = fit_patient_scaler_raw(patient_rows, COMMON_CHANNELS)
        np.savez(scaler_path, mean=mean, std=std)
        print(f"{patient}: fit scaler in {time.time() - t0:.1f}s")

    for _, row in patient_rows.iterrows():
        file_name = row["file_name"]
        out_path = os.path.join(patient_dir, file_name.replace(".edf", ".npy"))
        edf_path = os.path.join(RAW_DATA_ROOT, patient, file_name)

        if os.path.exists(out_path):
            n_samples_new = np.load(out_path, mmap_mode="r").shape[-1]
        else:
            if not os.path.exists(edf_path):
                print(f"  skipping missing file: {edf_path}")
                continue
            t0 = time.time()
            data = load_filter_resample(edf_path, COMMON_CHANNELS)
            data = (data - mean[:, None]) / std[:, None]
            np.save(out_path, data.astype(np.float16))
            n_samples_new = data.shape[-1]
            print(f"  {patient}/{file_name}: cached {n_samples_new} samples @ {SFREQ_NEW}Hz "
                  f"in {time.time() - t0:.1f}s")

        if n_samples_new >= WINDOW_SAMPLES:
            starts = np.arange(0, n_samples_new - WINDOW_SAMPLES + 1, STRIDE_SAMPLES)
            window_start_s = starts / SFREQ_NEW
            window_end_s = (starts + WINDOW_SAMPLES) / SFREQ_NEW
            labels = np.zeros(len(starts), dtype=np.int64)
            event_ids = np.full(len(starts), None, dtype=object)
            for ev_idx, (s, e) in enumerate(row["seizure_intervals"]):
                overlap = (window_start_s < e) & (window_end_s > s)
                newly = overlap & (labels == 0)
                labels[newly] = 1
                event_ids[newly] = f\"{patient}_{file_name}_ev{ev_idx}\"
            for start, label, ev_id, w_idx in zip(starts, labels, event_ids, range(len(starts))):
                window_index_rows.append({
                    "patient": patient, "file_name": file_name, "start_sample": int(start),
                    "label": int(label), "seizure_event_id": ev_id, "window_idx": w_idx,
                })

window_index = pd.DataFrame(window_index_rows)

# Second line of defense: fail loudly here too, rather than discovering an empty or
# partial dataset only once training mysteriously has nothing to learn from.
assert len(window_index) > 0, "window_index is empty -- no files were cached, check RAW_DATA_ROOT above."
_missing_from_index = set(CHOSEN_PATIENTS) - set(window_index["patient"].unique())
assert not _missing_from_index, f"These chosen patients produced zero windows: {_missing_from_index}"

window_index_path = os.path.join(WORKING_DIR, "cnn_window_index.csv")
window_index.to_csv(window_index_path, index=False)
print(f"\\n{len(window_index)} total windows indexed, {int((window_index['label']==1).sum())} ictal")
print(window_index.head())
"""))

cells.append(md_cell("""
## 6. File cache + chunked-shuffle batch generator

A bounded LRU cache of recently used per-file arrays, so a training epoch doesn't re-read every
file from disk for every window, but also never tries to hold the whole ~9-10GB cache in RAM at
once (the exact kind of all-at-once loading that caused the classical pipeline's original OOM
crash). The batch generator groups windows by file so each file is read at most once per pass,
while still shuffling group order and within-group order for proper training randomization.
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
        arr = np.load(path).astype(np.float32)  # cached as float16 on disk, upcast for compute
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
"""))

cells.append(md_cell("""
## 7. Model

A compact 1D CNN: four conv blocks (channel counts growing 22 -> 32 -> 64 -> 128 -> 256) with
batch norm, ReLU and max pooling, global average pooling, then a small dense classification head.
Kept deliberately small given the undersampled training set size (tens of thousands of rows per
fold, not millions) to avoid overfitting a large model to a small amount of data.
"""))

cells.append(code_cell("""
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
        return self.classifier(self.features(x)).squeeze(-1)  # logits
"""))

cells.append(md_cell("""
## 8. Evaluation helpers (mirrors the classical notebook's metrics, for a fair comparison)

AUPRC is threshold-independent. Event-level sensitivity and false-alarms-per-hour are both
computed at each fold's own best-F1 threshold, same protocol as the classical baseline (see the
project notes on why this is a best-case rather than a fully held-out estimate).
"""))

cells.append(code_cell("""
def best_f1_threshold(y_true, y_proba):
    precision, recall, thresh = precision_recall_curve(y_true, y_proba)
    f1 = np.where((precision + recall) > 0, 2 * precision * recall / (precision + recall + 1e-12), 0)
    if len(thresh) == 0:
        return 0.5
    best_idx = int(np.argmax(f1[:-1])) if len(f1) > 1 else 0
    return float(thresh[best_idx])

def event_level_sensitivity(test_df, y_pred_binary):
    event_ids = test_df["seizure_event_id"].dropna().unique()
    if len(event_ids) == 0:
        return None, 0, 0
    detected = 0
    for ev in event_ids:
        ev_mask = (test_df["seizure_event_id"] == ev).values
        if y_pred_binary[ev_mask].any():
            detected += 1
    return detected / len(event_ids), detected, len(event_ids)

def false_alarms_per_hour(test_df, y_pred_binary, stride_sec=STRIDE_SEC):
    interictal_mask = (test_df["label"].values == 0)
    n_false_positives = int((y_pred_binary[interictal_mask] == 1).sum())
    interictal_hours = (interictal_mask.sum() * stride_sec) / 3600.0
    if interictal_hours == 0:
        return float("nan")
    return n_false_positives / interictal_hours

@torch.no_grad()
def predict_proba(model, df, cache, batch_size=512):
    \"\"\"df must have a clean 0..n-1 RangeIndex (e.g. via .reset_index(drop=True)) -- the result
    array is aligned to that index directly, with no index-lookup indirection needed.\"\"\"
    assert df.index.equals(pd.RangeIndex(len(df))), "predict_proba requires a reset RangeIndex"
    model.eval()
    probs = np.zeros(len(df), dtype=np.float32)
    for (patient, file_name), g in df.groupby(["patient", "file_name"], sort=False):
        arr = cache.get(patient, file_name)
        starts = g["start_sample"].values
        positions = g.index.values  # == original row positions, since df's index is 0..n-1
        for i in range(0, len(starts), batch_size):
            batch_starts = starts[i:i + batch_size]
            batch_positions = positions[i:i + batch_size]
            X = np.stack([arr[:, s:s + WINDOW_SAMPLES] for s in batch_starts])
            xb = torch.from_numpy(X).float().to(DEVICE)
            logits = model(xb)
            batch_probs = torch.sigmoid(logits).cpu().numpy()
            probs[batch_positions] = batch_probs
    return probs

def evaluate_fold(test_df, y_proba):
    y_true = test_df["label"].values
    auprc = float(average_precision_score(y_true, y_proba))
    thresh = best_f1_threshold(y_true, y_proba)
    y_pred = (y_proba >= thresh).astype(int)
    sens, detected, total_events = event_level_sensitivity(test_df, y_pred)
    fa_per_hour = false_alarms_per_hour(test_df, y_pred)
    return {
        "auprc": auprc, "threshold": thresh,
        "event_sensitivity": sens, "events_detected": detected, "total_events": total_events,
        "fa_per_hour": fa_per_hour,
    }
"""))

cells.append(md_cell("""
## 9. LOPO training loop (per-fold checkpointing, patient-level validation split)

For each held-out patient: 2 of the remaining 11 patients are reserved for validation (deterministic
choice, so this is reproducible), the other 9 are undersampled for training at the same 30:1 ratio
as the classical baseline. The held-out patient's full, untouched window set is only ever used for
the final test evaluation. Each epoch's validation AUPRC is tracked and the best epoch's weights are
restored before evaluating on the true test patient -- this is a legitimate use of a held-out
validation signal for model selection, separate from the test patient itself.

Per-fold results are saved to disk immediately after each fold completes, so an interrupted run
resumes instead of restarting from scratch (same pattern as the classical pipeline's LOPO loop).
"""))

cells.append(code_cell("""
def undersample_idx(idx_full, y_full, neg_pos_ratio, seed):
    pos_idx = idx_full[y_full == 1]
    neg_idx = idx_full[y_full == 0]
    n_neg_keep = min(len(neg_idx), len(pos_idx) * neg_pos_ratio)
    rng = np.random.default_rng(seed)
    neg_idx_sampled = (rng.choice(neg_idx, size=n_neg_keep, replace=False)
                       if len(neg_idx) > n_neg_keep else neg_idx)
    return np.concatenate([pos_idx, neg_idx_sampled])

def fold_cache_path(held_out):
    return os.path.join(CNN_FOLD_CACHE_DIR, f"{held_out}_fold_result.json")

def run_fold(window_index, held_out_patient, all_patients, seed=42):
    remaining = sorted(p for p in all_patients if p != held_out_patient)
    val_patients = remaining[:N_VAL_PATIENTS]
    train_patients = remaining[N_VAL_PATIENTS:]

    train_mask = window_index["patient"].isin(train_patients).values
    val_mask = window_index["patient"].isin(val_patients).values
    test_mask = (window_index["patient"] == held_out_patient).values

    train_idx_full = np.nonzero(train_mask)[0]
    y_train_full = window_index["label"].values[train_mask]
    train_idx = undersample_idx(train_idx_full, y_train_full, NEG_POS_RATIO, seed)
    train_df = window_index.iloc[train_idx].reset_index(drop=True)

    val_idx_full = np.nonzero(val_mask)[0]
    y_val_full = window_index["label"].values[val_mask]
    val_idx = undersample_idx(val_idx_full, y_val_full, NEG_POS_RATIO, seed + 1)
    val_df = window_index.iloc[val_idx].reset_index(drop=True)

    test_df = window_index[test_mask].reset_index(drop=True)  # full, untouched

    print(f"held_out={held_out_patient}: val_patients={val_patients}, "
          f"train rows={len(train_df)} (pos={int((train_df['label']==1).sum())}), "
          f"val rows={len(val_df)} (pos={int((val_df['label']==1).sum())}), "
          f"test rows={len(test_df)} (pos={int((test_df['label']==1).sum())})")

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
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            epoch_losses.append(loss.item())

        val_proba = predict_proba(model, val_df, file_cache, batch_size=512)
        val_auprc = average_precision_score(val_df["label"].values, val_proba)
        print(f"  epoch {epoch}: train loss {np.mean(epoch_losses):.4f}, val AUPRC {val_auprc:.4f}")

        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_proba = predict_proba(model, test_df, file_cache, batch_size=512)
    result = evaluate_fold(test_df, test_proba)
    result["held_out_patient"] = held_out_patient
    result["best_val_auprc"] = float(best_val_auprc)
    result["n_train"] = int(len(train_df))
    result["n_test"] = int(len(test_df))
    return result
"""))

cells.append(code_cell("""
fold_results = []

for held_out in CHOSEN_PATIENTS:
    cache_path = fold_cache_path(held_out)
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            result = _json.load(f)
        print(f"held_out={held_out}: loaded cached result -- AUPRC {result['auprc']:.3f}")
        fold_results.append(result)
        continue

    t0 = time.time()
    result = run_fold(window_index, held_out, CHOSEN_PATIENTS)
    print(f"held_out={held_out}: done in {time.time() - t0:.1f}s -- "
          f"AUPRC {result['auprc']:.3f}, events {result['events_detected']}/{result['total_events']}, "
          f"FA/h {result['fa_per_hour']:.2f}")

    with open(cache_path, "w") as f:
        _json.dump(result, f)
    fold_results.append(result)

results_df = pd.DataFrame(fold_results).sort_values("auprc", ascending=False)
results_df.to_csv(os.path.join(WORKING_DIR, "cnn_lopo_results.csv"), index=False)
print("\\n", results_df[["held_out_patient", "auprc", "events_detected", "total_events", "fa_per_hour"]])
"""))

cells.append(md_cell("""
## 10. Summary: deep CNN vs. classical baseline
"""))

cells.append(code_cell("""
print(f"Deep CNN mean AUPRC: {results_df['auprc'].mean():.3f} (std {results_df['auprc'].std():.3f})")
total_events = results_df["total_events"].sum()
total_detected = results_df["events_detected"].sum()
print(f"Deep CNN event sensitivity: {total_detected}/{total_events} "
      f"({100*total_detected/total_events:.1f}%)")
print(f"Deep CNN mean FA/hour: {results_df['fa_per_hour'].mean():.2f}")

print(\"\\nClassical baseline for comparison: mean AUPRC 0.537, 69/78 events (88.5%), mean FA/h 7.74\")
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

out_path = "04_deep_cnn_lopo.ipynb"
with open(out_path, "w") as f:
    json.dump(nb, f, indent=1)

print("wrote", out_path)
