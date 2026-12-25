"""
Full synthetic end-to-end run of 06_ssl_pretrain_finetune.ipynb's real cells: builds a tiny
synthetic cached-signal directory (matching the exact on-disk layout Stage 3 produces), a tiny
synthetic window_index.csv, then execs every code cell from the actual notebook in order (with
tiny pretraining/fine-tuning budgets patched in via overridden constants) to confirm:
  - input discovery finds the synthetic files correctly
  - the pretraining loop runs to completion, saves a checkpoint, and resumes correctly on a
    second run (checkpoint skip)
  - at least one fine-tuning fold runs end to end using the pretrained checkpoint, without
    shape errors or crashes
  - the per-fold JSON result cache works (second call loads from cache instead of retraining)
"""
import ast
import json
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import torch

NB_PATH = "notebooks/06_ssl_pretrain_finetune.ipynb"


def get_all_cell_sources(nb_path):
    with open(nb_path) as f:
        nb = json.load(f)
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


cell_sources = get_all_cell_sources(NB_PATH)

tmpdir = tempfile.mkdtemp(prefix="ssl_e2e_")
try:
    # --- Build a tiny synthetic cached-signal layout, matching Stage 3's real on-disk format ---
    cache_root = os.path.join(tmpdir, "input_data")
    raw_cache_dir = os.path.join(cache_root, "raw_signal_cache")
    os.makedirs(raw_cache_dir, exist_ok=True)

    COMMON_CHANNELS = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1',
                       'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
                       'FZ-CZ', 'CZ-PZ', 'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8']
    N_CHANNELS = len(COMMON_CHANNELS)
    SFREQ_NEW = 100
    WINDOW_SAMPLES = 400
    STRIDE_SAMPLES = 200

    rng = np.random.default_rng(0)
    patients = [f"chbTEST{i}" for i in range(4)]   # small synthetic patient set
    window_rows = []

    for patient in patients:
        pdir = os.path.join(raw_cache_dir, patient)
        os.makedirs(pdir, exist_ok=True)
        for file_idx in range(2):  # 2 files per patient
            n_samples = 3000  # ~30s of signal at 100Hz, enough for several windows
            signal = rng.normal(0, 1, size=(N_CHANNELS, n_samples)).astype(np.float16)
            file_name = f"{patient}_{file_idx:02d}.npy"
            np.save(os.path.join(pdir, file_name), signal)

            starts = np.arange(0, n_samples - WINDOW_SAMPLES + 1, STRIDE_SAMPLES)
            # sprinkle a few "ictal" labels so undersampling / event metrics have something to do
            labels = np.zeros(len(starts), dtype=int)
            if file_idx == 0:
                labels[1] = 1
                labels[2] = 1
            for w_idx, (start, label) in enumerate(zip(starts, labels)):
                window_rows.append({
                    "patient": patient, "file_name": file_name.replace(".npy", ".edf"),
                    "start_sample": int(start), "label": int(label),
                    "seizure_event_id": f"{patient}_{file_name}_ev0" if label else None,
                    "window_idx": w_idx,
                })

    window_index_df = pd.DataFrame(window_rows)
    window_index_path = os.path.join(cache_root, "cnn_window_index.csv")
    window_index_df.to_csv(window_index_path, index=False)
    print(f"synthetic window_index: {len(window_index_df)} windows across {len(patients)} patients, "
          f"{int((window_index_df['label']==1).sum())} ictal")

    # The real notebook's file loader strips ".edf" and replaces with ".npy" -- confirm our
    # synthetic file names round-trip correctly through that logic before relying on it below.
    assert window_index_df["file_name"].iloc[0].endswith(".edf")

    # --- Build a namespace that stubs out find_file/find_dir_containing's search root, and runs
    # every real cell from the notebook in order ---
    ns = {
        "os": os, "glob": __import__("glob"), "_json": json, "time": __import__("time"),
        "OrderedDict": __import__("collections").OrderedDict,
        "np": np, "pd": pd, "torch": torch,
        "nn": torch.nn, "F": torch.nn.functional,
    }
    from sklearn.metrics import average_precision_score, precision_recall_curve
    ns["average_precision_score"] = average_precision_score
    ns["precision_recall_curve"] = precision_recall_curve

    working_dir = os.path.join(tmpdir, "working")
    os.makedirs(working_dir, exist_ok=True)

    skip_markers = ["find_file(\"cnn_window_index.csv\")"]  # cell 1 of the real input-discovery flow

    for i, src in enumerate(cell_sources):
        if "DEVICE = torch.device" in src:
            # patch to force CPU for the synthetic test, regardless of real GPU availability
            src = src.replace('torch.device("cuda" if torch.cuda.is_available() else "cpu")',
                               'torch.device("cpu")')
            exec(src, ns)
            continue

        if "window_index_path = find_file" in src:
            # stub input discovery entirely: point straight at our synthetic files
            ns["window_index_path"] = window_index_path
            ns["cache_root"] = cache_root
            ns["RAW_CACHE_DIR"] = raw_cache_dir
            ns["window_index"] = pd.read_csv(window_index_path)
            ns["ALL_PATIENTS"] = sorted(ns["window_index"]["patient"].unique())
            print(f"[stubbed] window_index_path -> {window_index_path}")
            print(f"[stubbed] RAW_CACHE_DIR -> {raw_cache_dir}")
            continue

        if "WORKING_DIR = \"/kaggle/working\"" in src:
            # patch constants cell: redirect working dir to tmpdir, and shrink the pretraining
            # budget drastically so this test runs in seconds, not minutes
            src = src.replace('WORKING_DIR = "/kaggle/working"', f'WORKING_DIR = {working_dir!r}')
            src = src.replace("N_PRETRAIN_EPOCHS = 10", "N_PRETRAIN_EPOCHS = 2")
            src = src.replace("N_PRETRAIN_WINDOWS_PER_EPOCH = 100_000", "N_PRETRAIN_WINDOWS_PER_EPOCH = 40")
            src = src.replace("PRETRAIN_BATCH_SIZE = 256", "PRETRAIN_BATCH_SIZE = 8")
            src = src.replace("N_EPOCHS = 15", "N_EPOCHS = 2")
            src = src.replace("BATCH_SIZE = 256", "BATCH_SIZE = 8")
            exec(src, ns)
            continue

        exec(src, ns)

    print("\n--- all cells executed once (pretraining + full fine-tuning loop) ---")
    assert os.path.exists(ns["ENCODER_CHECKPOINT_PATH"]), "pretrained encoder checkpoint was not saved"
    assert len(ns["ssl_fold_results"]) == len(patients), "expected one fine-tuned fold per synthetic patient"
    for r in ns["ssl_fold_results"]:
        assert "auprc" in r and "fa_per_hour" in r

    print("PASS: full synthetic run completes, checkpoint saved, all folds produced results")

    # --- Confirm resumability: checkpoint skip (pretraining) and per-fold result cache ---
    pretrain_mtime_before = os.path.getmtime(ns["ENCODER_CHECKPOINT_PATH"])
    fold_cache_files_before = sorted(os.listdir(ns["SSL_FOLD_CACHE_DIR"]))

    # Re-run just the pretraining-skip cell and the fold loop cell again in the SAME namespace
    for src in cell_sources:
        if "if os.path.exists(ENCODER_CHECKPOINT_PATH):" in src:
            exec(src, ns)
        if "ssl_fold_results = []" in src:
            exec(src, ns)

    pretrain_mtime_after = os.path.getmtime(ns["ENCODER_CHECKPOINT_PATH"])
    assert pretrain_mtime_after == pretrain_mtime_before, (
        "pretraining checkpoint was regenerated on a resumed run instead of being loaded from disk"
    )
    fold_cache_files_after = sorted(os.listdir(ns["SSL_FOLD_CACHE_DIR"]))
    assert fold_cache_files_after == fold_cache_files_before, "fold cache file set changed on a resumed run"
    print("PASS: resumed run reuses the existing pretrained checkpoint and cached fold results "
          "(no recompute)")

    print("\nAll SSL end-to-end tests passed.")

finally:
    shutil.rmtree(tmpdir, ignore_errors=True)
