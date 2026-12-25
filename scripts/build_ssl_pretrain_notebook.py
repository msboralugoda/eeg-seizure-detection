"""
Builds 06_ssl_pretrain_finetune.ipynb: SimCLR-style self-supervised contrastive pretraining on
ALL cached, unlabeled EEG windows (every patient, ictal and interictal alike -- labels are never
used during pretraining), followed by fine-tuning the pretrained encoder per LOPO fold under the
exact same protocol as the non-SSL deep CNN, for a direct 3-way comparison (classical vs. CNN vs.
CNN+SSL). Mirrors the WESAD portfolio project's own SSL stage (SimCLR-style contrastive
pretraining with jitter/scaling augmentations, fine-tuned per LOSO fold).

Needs only the completed 04_deep_cnn_lopo notebook's Output as input -- the raw signal is already
cached, filtered, resampled and per-patient normalized from Stage 3, so there is zero EDF
reprocessing here at all. No raw CHB-MIT dataset or manifest input needed this time.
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
# Stage 4: Self-supervised contrastive pretraining + fine-tuning (CNN + SSL)

Tests whether self-supervised pretraining closes the gap between the from-scratch deep CNN
(mean AUPRC 0.507) and the classical baseline (mean AUPRC 0.537) -- the same question the WESAD
portfolio project asked and found a clear "yes" for (SSL pretraining there raised a from-scratch
0.568 macro-F1 to 0.574, with one hard subject jumping from 0.405 to 0.627).

**Approach**: SimCLR-style contrastive pretraining. For every cached EEG window (across all 12
patients, ignoring labels completely -- pretraining never looks at whether a window is ictal or
interictal), generate two independently augmented views and train the encoder to recognize that
both views came from the same underlying window, using a contrastive (NT-Xent) loss, exactly the
same family of self-supervised objective used in the WESAD project's own SSL stage. The pretrained
encoder's weights are then used to *initialize* (not freeze) each LOPO fold's CNN, which is then
fine-tuned exactly as the non-SSL CNN was -- same undersampling, same per-epoch validation-AUPRC
model selection, same evaluation protocol -- so the only thing that differs between this stage and
Stage 3 is the starting point of the encoder's weights.

**Before running, attach one input**: the completed `04_deep_cnn_lopo` notebook's Output. That's
it -- no raw CHB-MIT dataset, no manifest. The cached, filtered, resampled, per-patient-normalized
signal (`raw_signal_cache/`) and the window index (`cnn_window_index.csv`) already exist from
Stage 3, and SSL pretraining only needs the signal itself, not raw EDF files.

**Turn GPU on** -- both pretraining and fine-tuning train neural networks.

**A caveat to flag in the writeup, same spirit as the per-fold threshold-selection caveat already
noted for Stages 1-3**: pretraining is run *once*, on all 12 patients pooled together, and that
single pretrained checkpoint is reused as the starting point for every fold's fine-tuning. This
means pretraining sees each fold's held-out patient's raw signal (unlabeled) before that patient is
"held out" for fine-tuning and evaluation. No labels are used during pretraining, so this isn't
label leakage in the usual sense, but it is a mild transductive setup (common and generally
accepted practice in self-supervised evaluation protocols, including the WESAD project's own SSL
stage, which did exactly the same thing) rather than a fully patient-independent pretraining split.
Pretraining per-fold (excluding the held-out patient each time) would remove this caveat entirely
but would mean re-running pretraining 12 times instead of once, at 12x the compute cost for a
free-tier GPU session -- not done here for that reason.
"""))

cells.append(code_cell("""
import os
import glob
import json as _json
import time
from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

import torch
import torch.nn as nn
import torch.nn.functional as F

pd.set_option("display.max_rows", 40)
pd.set_option("display.width", 140)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)
if DEVICE.type != "cuda":
    print("WARNING: no GPU detected. Check Settings -> Accelerator is set to GPU before "
          "committing this notebook, or both pretraining and fine-tuning will be far slower.")
"""))

cells.append(md_cell("""
## 1. Discover inputs

Same auto-discovery pattern used throughout this project. Only the completed `04_deep_cnn_lopo`
Output needs to be attached -- its `cnn_window_index.csv` and `raw_signal_cache/` are both reused
directly, with no EDF reprocessing.
"""))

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

window_index = pd.read_csv(window_index_path)
ALL_PATIENTS = sorted(window_index["patient"].unique())
print(f"{len(window_index)} total windows, {len(ALL_PATIENTS)} patients: {ALL_PATIENTS}")

_missing_patient_dirs = [p for p in ALL_PATIENTS if not os.path.isdir(os.path.join(RAW_CACHE_DIR, p))]
if _missing_patient_dirs:
    raise FileNotFoundError(
        f"RAW_CACHE_DIR={RAW_CACHE_DIR} is missing a folder for: {_missing_patient_dirs}. "
        f"Make sure the FULL completed 04_deep_cnn_lopo Output (not a partial run) is attached."
    )
print(f"Verified: all {len(ALL_PATIENTS)} patients have a cached signal folder.")
"""))

cells.append(md_cell("""
## 2. Constants

Same window geometry, channel list, undersampling ratio and fine-tuning hyperparameters as
`04_deep_cnn_lopo`, so the fine-tuned results are directly comparable -- the only thing this stage
changes is the encoder's starting weights. SSL-specific constants (pretraining epochs, batch size,
augmentation strengths, contrastive temperature) are new and specific to this stage.
"""))

cells.append(code_cell("""
COMMON_CHANNELS = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1',
                   'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
                   'FZ-CZ', 'CZ-PZ', 'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8']

SFREQ_NEW = 100
WINDOW_SEC = 4
STRIDE_SEC = 2
WINDOW_SAMPLES = int(round(WINDOW_SEC * SFREQ_NEW))   # 400, must match Stage 3's cached windows

# Fine-tuning hyperparameters -- identical to Stage 3's non-SSL CNN, for a fair comparison.
NEG_POS_RATIO = 30
N_VAL_PATIENTS = 2
N_EPOCHS = 15
BATCH_SIZE = 256
LR = 1e-3

# Pretraining-specific hyperparameters.
N_PRETRAIN_EPOCHS = 10
N_PRETRAIN_WINDOWS_PER_EPOCH = 100_000   # randomly resampled each epoch, from the full pooled set
PRETRAIN_BATCH_SIZE = 256
PRETRAIN_LR = 1e-3
PROJECTION_DIM = 64
TEMPERATURE = 0.5

# Augmentation strengths. The signal is already per-patient z-scored (std roughly 1.0), which is
# what these are calibrated against.
AUG_JITTER_SIGMA = 0.1          # Gaussian noise, in units of the signal's own std
AUG_SCALE_SIGMA = 0.1           # per-sample, per-channel multiplicative scale ~ N(1, sigma)
AUG_CHANNEL_DROPOUT_P = 0.1     # probability each channel is independently zeroed per view
AUG_TIME_MASK_MAX_FRAC = 0.15   # fraction of the window's time axis zeroed as one contiguous span

WORKING_DIR = "/kaggle/working"
SSL_DIR = os.path.join(WORKING_DIR, "ssl_pretrain")
SSL_FOLD_CACHE_DIR = os.path.join(WORKING_DIR, "cnn_ssl_fold_cache")
os.makedirs(SSL_DIR, exist_ok=True)
os.makedirs(SSL_FOLD_CACHE_DIR, exist_ok=True)
ENCODER_CHECKPOINT_PATH = os.path.join(SSL_DIR, "encoder_pretrained.pt")
"""))

cells.append(md_cell("""
## 3. File cache + batch generator (reused verbatim from Stage 3)

Identical LRU file cache and file-grouped batch generator used in `04_deep_cnn_lopo`. Reused here
for both pretraining (random windows pooled across all patients) and fine-tuning (per-fold
undersampled training/validation sets) -- the generator doesn't care which `window_df` it's given,
it just yields `(X, y)` batches grouped by file for cache efficiency.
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
"""))

cells.append(md_cell("""
## 4. Shared encoder + models

`SeizureEncoder` is the exact same convolutional feature extractor as Stage 3's `SeizureCNN`, split
out into its own class so pretraining and fine-tuning can share the identical architecture and
load weights between them cleanly. `SeizureCNN` wraps it with the same classification head as
before (for fine-tuning). `ProjectionHead` is a small two-layer MLP used only during pretraining,
standard SimCLR practice -- it's discarded afterward, since only the encoder's weights transfer to
fine-tuning.
"""))

cells.append(code_cell("""
class SeizureEncoder(nn.Module):
    def __init__(self, n_channels=len(COMMON_CHANNELS)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=5, padding=2), nn.BatchNorm1d(256), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.out_dim = 256

    def forward(self, x):
        return self.net(x).flatten(1)  # (B, 256)


class SeizureCNN(nn.Module):
    \"\"\"Encoder + classification head, used for both the non-SSL (Stage 3) and SSL-pretrained
    (this stage) fine-tuning. Pass encoder_state_dict to initialize from a pretrained checkpoint;
    leave it None for from-scratch training (matches Stage 3 exactly when None).\"\"\"
    def __init__(self, n_channels=len(COMMON_CHANNELS), encoder_state_dict=None):
        super().__init__()
        self.encoder = SeizureEncoder(n_channels)
        if encoder_state_dict is not None:
            self.encoder.load_state_dict(encoder_state_dict)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(self.encoder.out_dim, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.classifier(self.encoder(x)).squeeze(-1)


class ProjectionHead(nn.Module):
    \"\"\"Standard SimCLR-style 2-layer MLP projection head, used only during pretraining.\"\"\"
    def __init__(self, in_dim=256, hidden_dim=128, out_dim=PROJECTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)
"""))

cells.append(md_cell("""
## 5. Augmentations

Four augmentations suited to multichannel physiological time series, composed together (all four
applied per view, each with independent random parameters per sample) to generate two different
"views" of the same window:

- **Jitter**: additive Gaussian noise, simulating sensor/electrode noise.
- **Scaling**: per-sample, per-channel multiplicative amplitude scaling, simulating electrode
  contact/impedance variation.
- **Channel dropout**: each channel independently zeroed with some probability, simulating a noisy
  or disconnected electrode -- a standard augmentation in EEG self-supervised learning.
- **Time masking**: a contiguous span of the time axis zeroed out, simulating a brief artifact or
  signal dropout.

All operate on a `(batch, channels, time)` tensor already on the training device, vectorized across
the batch (the only per-sample Python loop is the small one needed for time masking's variable
start position).
"""))

cells.append(code_cell("""
def augment_batch(x, jitter_sigma, scale_sigma, channel_dropout_p, time_mask_max_frac):
    \"\"\"x: (B, C, T) tensor on the training device. Returns an augmented copy of the same shape.\"\"\"
    B, C, T = x.shape
    device = x.device
    out = x + torch.randn_like(x) * jitter_sigma
    scale = 1.0 + torch.randn(B, C, 1, device=device) * scale_sigma
    out = out * scale
    if channel_dropout_p > 0:
        keep_mask = (torch.rand(B, C, 1, device=device) > channel_dropout_p).float()
        out = out * keep_mask
    mask_len = int(round(T * time_mask_max_frac))
    if mask_len > 0:
        time_mask = torch.ones(B, 1, T, device=device)
        starts = torch.randint(0, T - mask_len + 1, (B,), device=device)
        for i in range(B):
            time_mask[i, :, starts[i]:starts[i] + mask_len] = 0.0
        out = out * time_mask
    return out


def make_two_views(x):
    \"\"\"Returns two independently augmented views of the same batch, for contrastive pretraining.\"\"\"
    view1 = augment_batch(x, AUG_JITTER_SIGMA, AUG_SCALE_SIGMA, AUG_CHANNEL_DROPOUT_P, AUG_TIME_MASK_MAX_FRAC)
    view2 = augment_batch(x, AUG_JITTER_SIGMA, AUG_SCALE_SIGMA, AUG_CHANNEL_DROPOUT_P, AUG_TIME_MASK_MAX_FRAC)
    return view1, view2
"""))

cells.append(md_cell("""
## 6. NT-Xent contrastive loss

Standard normalized-temperature-scaled cross-entropy loss (Chen et al., SimCLR): for a batch of N
windows, two augmented views each (2N total embeddings), each embedding's positive is its
counterpart view of the same window, and every other embedding in the batch serves as a negative.
Embeddings are L2-normalized before computing cosine similarities.
"""))

cells.append(code_cell("""
def nt_xent_loss(z1, z2, temperature=TEMPERATURE):
    N = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)                 # (2N, D)
    z = F.normalize(z, dim=1)
    sim = torch.mm(z, z.t()) / temperature          # (2N, 2N)
    sim.fill_diagonal_(-1e9)                        # mask self-similarity
    targets = torch.cat([
        torch.arange(N, 2 * N), torch.arange(0, N)
    ]).to(z.device)                                 # each row's positive is its paired view
    return F.cross_entropy(sim, targets)
"""))

cells.append(md_cell("""
## 7. Pretraining loop (resumable)

Each epoch samples a fresh random subset of windows from the *entire pooled set* (all 12 patients,
every label, labels never used) rather than iterating the full ~1.1M windows every epoch, to keep
per-epoch time comparable to a single fine-tuning fold's training time. Skips straight to loading
the checkpoint if pretraining has already completed and been cached to disk, so an interrupted run
resumes instead of re-pretraining from scratch.
"""))

cells.append(code_cell("""
if os.path.exists(ENCODER_CHECKPOINT_PATH):
    print(f"Found existing pretrained encoder checkpoint at {ENCODER_CHECKPOINT_PATH}, skipping pretraining.")
    pretrained_encoder_state = torch.load(ENCODER_CHECKPOINT_PATH, map_location=DEVICE)
else:
    torch.manual_seed(0)
    encoder = SeizureEncoder().to(DEVICE)
    proj_head = ProjectionHead(in_dim=encoder.out_dim).to(DEVICE)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(proj_head.parameters()), lr=PRETRAIN_LR)

    for epoch in range(N_PRETRAIN_EPOCHS):
        t0 = time.time()
        n_windows = min(N_PRETRAIN_WINDOWS_PER_EPOCH, len(window_index))
        epoch_df = window_index.sample(n=n_windows, random_state=epoch).reset_index(drop=True)

        encoder.train()
        proj_head.train()
        losses = []
        for X, _y in iterate_batches(epoch_df, file_cache, PRETRAIN_BATCH_SIZE, shuffle=True, seed=epoch):
            xb = torch.from_numpy(X).float().to(DEVICE)
            view1, view2 = make_two_views(xb)
            z1 = proj_head(encoder(view1))
            z2 = proj_head(encoder(view2))
            loss = nt_xent_loss(z1, z2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        print(f"pretrain epoch {epoch}: mean NT-Xent loss {np.mean(losses):.4f} "
              f"({len(losses)} batches, {time.time() - t0:.1f}s)")

    pretrained_encoder_state = {k: v.cpu() for k, v in encoder.state_dict().items()}
    torch.save(pretrained_encoder_state, ENCODER_CHECKPOINT_PATH)
    print(f"Saved pretrained encoder to {ENCODER_CHECKPOINT_PATH}")
"""))

cells.append(md_cell("""
## 8. Fine-tuning loop (per LOPO fold, encoder initialized from the pretrained checkpoint)

Identical protocol to Stage 3's `run_fold`: patient-level validation split, same undersampling,
same per-epoch validation-AUPRC-based best-checkpoint selection, same evaluation metrics. The only
difference from Stage 3 is that `SeizureCNN` is initialized with `pretrained_encoder_state` instead
of random weights, and the whole network (encoder + head) is fine-tuned, not frozen.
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
    assert df.index.equals(pd.RangeIndex(len(df))), "predict_proba requires a reset RangeIndex"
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

def undersample_idx(idx_full, y_full, neg_pos_ratio, seed):
    pos_idx = idx_full[y_full == 1]
    neg_idx = idx_full[y_full == 0]
    n_neg_keep = min(len(neg_idx), len(pos_idx) * neg_pos_ratio)
    rng = np.random.default_rng(seed)
    neg_idx_sampled = (rng.choice(neg_idx, size=n_neg_keep, replace=False)
                       if len(neg_idx) > n_neg_keep else neg_idx)
    return np.concatenate([pos_idx, neg_idx_sampled])

def fold_cache_path(held_out):
    return os.path.join(SSL_FOLD_CACHE_DIR, f"{held_out}_fold_result.json")

def run_fold_ssl(window_index, held_out_patient, all_patients, encoder_state_dict, seed=42):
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

    test_df = window_index[test_mask].reset_index(drop=True)

    print(f"held_out={held_out_patient}: val_patients={val_patients}, "
          f"train rows={len(train_df)} (pos={int((train_df['label']==1).sum())}), "
          f"val rows={len(val_df)} (pos={int((val_df['label']==1).sum())}), "
          f"test rows={len(test_df)} (pos={int((test_df['label']==1).sum())})")

    torch.manual_seed(seed)
    model = SeizureCNN(encoder_state_dict=encoder_state_dict).to(DEVICE)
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
ssl_fold_results = []

for held_out in ALL_PATIENTS:
    cache_path = fold_cache_path(held_out)
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            result = _json.load(f)
        print(f"held_out={held_out}: loaded cached result -- AUPRC {result['auprc']:.3f}")
        ssl_fold_results.append(result)
        continue

    t0 = time.time()
    result = run_fold_ssl(window_index, held_out, ALL_PATIENTS, pretrained_encoder_state)
    print(f"held_out={held_out}: done in {time.time() - t0:.1f}s -- "
          f"AUPRC {result['auprc']:.3f}, events {result['events_detected']}/{result['total_events']}, "
          f"FA/h {result['fa_per_hour']:.2f}")

    with open(cache_path, "w") as f:
        _json.dump(result, f)
    ssl_fold_results.append(result)

ssl_results_df = pd.DataFrame(ssl_fold_results).sort_values("auprc", ascending=False)
ssl_results_df.to_csv(os.path.join(WORKING_DIR, "cnn_ssl_lopo_results.csv"), index=False)
print("\\n", ssl_results_df[["held_out_patient", "auprc", "events_detected", "total_events", "fa_per_hour"]])
"""))

cells.append(md_cell("## 9. Summary: CNN + SSL vs. CNN (no SSL) vs. classical baseline"))

cells.append(code_cell("""
print(f"CNN + SSL mean AUPRC: {ssl_results_df['auprc'].mean():.3f} (std {ssl_results_df['auprc'].std():.3f})")
total_events = ssl_results_df["total_events"].sum()
total_detected = ssl_results_df["events_detected"].sum()
print(f"CNN + SSL event sensitivity: {total_detected}/{total_events} "
      f"({100*total_detected/total_events:.1f}%)")
print(f"CNN + SSL mean FA/hour: {ssl_results_df['fa_per_hour'].mean():.2f}")

print("\\nFor comparison:")
print("Classical baseline:  mean AUPRC 0.537, 69/78 events (88.5%), mean FA/h 7.74")
print("CNN, no SSL:         mean AUPRC 0.507, 66/78 events (84.6%), mean FA/h 3.87")
"""))

with open("06_ssl_pretrain_finetune.ipynb", "w") as f:
    json.dump({
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }, f, indent=1)

print(f"wrote 06_ssl_pretrain_finetune.ipynb ({len(cells)} cells)")
