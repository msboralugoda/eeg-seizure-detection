"""
Builds 03_chb06_chb04_diagnostics.ipynb as raw nbformat JSON (no nbformat/nbclient
dependency needed, mirrors how the earlier notebooks in this project were assembled).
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
# Stage 2b: chb06 / chb04 diagnostics (no raw-EDF reprocessing)

This notebook does **not** reprocess any EDF files and does **not** redo feature
extraction. It loads the already-computed `classical_features.npy` and
`windows_index.csv` from the completed Stage 1+2 notebook's **Output**, retrains
just the two weak LOPO folds (chb06, chb04), and runs a few targeted diagnostics
to figure out *why* they're weak.

**Before running:** attach the completed `chbmit_seizure_detection_stage1_2_combined`
notebook's Output as an input data source to *this* notebook
(Kaggle: *File -> Add Input -> search your own notebooks -> select it*, or
*+ Add Input* in the right sidebar). The code below auto-discovers the files
under `/kaggle/input/` regardless of the exact mount path, so you don't need to
know or edit any path.

Expected runtime: a few minutes total (two Random Forest folds on an
already-undersampled training set, plus cheap pandas/numpy summaries).
"""))

cells.append(code_cell("""
import os
import glob
import json as _json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

pd.set_option("display.max_rows", 30)
pd.set_option("display.width", 140)
"""))

cells.append(md_cell("""
## 1. Auto-discover the cached artifacts

Searches every mounted input dataset for `classical_features.npy` and
`windows_index.csv`, wherever Kaggle happened to mount the attached output.
"""))

cells.append(code_cell("""
def find_file(filename, search_root="/kaggle/input"):
    matches = glob.glob(os.path.join(search_root, "**", filename), recursive=True)
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} under {search_root}. "
            f"Make sure the completed Stage 1+2 notebook's Output is attached "
            f"as an input data source to this notebook."
        )
    if len(matches) > 1:
        print(f"Warning: multiple matches for {filename}, using the first:")
        for m in matches:
            print(" ", m)
    return matches[0]

features_path = find_file("classical_features.npy")
index_path = find_file("windows_index.csv")
print("features_path:", features_path)
print("index_path:   ", index_path)
"""))

cells.append(code_cell("""
feature_matrix = np.load(features_path)
windows_index = pd.read_csv(index_path)

# seizure_event_id round-trips through CSV as float/NaN or string; normalize to
# "NaN means non-seizure window", matching the fix used in the main notebook.
if windows_index["seizure_event_id"].dtype != object:
    windows_index["seizure_event_id"] = windows_index["seizure_event_id"].astype(object)

print("feature_matrix shape:", feature_matrix.shape)
print("windows_index shape: ", windows_index.shape)
print("patients:", sorted(windows_index['patient'].unique().tolist()))
print(windows_index.head())
"""))

cells.append(md_cell("""
## 2. Feature names and sanity checks

Reconstructs the 242 `{channel}_{feature}` names from the confirmed Stage 1/2
channel list and feature list, so RF feature importances are readable instead of
just column indices. Also re-derives the window/stride constants for reference.
"""))

cells.append(code_cell("""
COMMON_CHANNELS = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1',
                   'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
                   'FZ-CZ', 'CZ-PZ', 'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8']
FEATURE_NAMES_PER_CHANNEL = ["delta", "theta", "alpha", "beta", "gamma", "line_length",
                             "hjorth_activity", "hjorth_mobility", "hjorth_complexity",
                             "variance", "zcr"]
NEG_POS_RATIO = 30  # same ratio used in the main LOPO notebook, for a fair comparison

def build_feature_names(common_channels, feat_names):
    return [f"{ch}_{f}" for ch in common_channels for f in feat_names]

FEATURE_NAMES = build_feature_names(COMMON_CHANNELS, FEATURE_NAMES_PER_CHANNEL)
assert len(FEATURE_NAMES) == feature_matrix.shape[1], (
    f"Expected {len(FEATURE_NAMES)} feature columns to match COMMON_CHANNELS x "
    f"FEATURE_NAMES_PER_CHANNEL, got {feature_matrix.shape[1]}. If this fires, the "
    f"channel list above no longer matches what Stage 1/2 actually used -- stop and "
    f"recheck before trusting the feature-importance names below."
)
print(f"{len(FEATURE_NAMES)} feature names built OK, matches feature_matrix column count.")
"""))

cells.append(md_cell("""
## 3. Fold retraining (same undersampling logic as the main notebook)

This reruns *only* the LOPO fold for a single held-out patient: same
`NEG_POS_RATIO=30` majority-class undersampling, same `RandomForestClassifier`
settings as the main notebook. Training set is ~70-80k rows, so this is a couple
of minutes per patient, not an hour.
"""))

cells.append(code_cell("""
def get_fold_masks(windows_index, held_out_patient):
    train_mask = (windows_index["patient"].values != held_out_patient)
    test_mask = (windows_index["patient"].values == held_out_patient)
    return train_mask, test_mask

def undersample_train_idx(train_idx_full, y_train_full, neg_pos_ratio, seed=42):
    pos_idx = train_idx_full[y_train_full == 1]
    neg_idx = train_idx_full[y_train_full == 0]
    n_neg_keep = min(len(neg_idx), len(pos_idx) * neg_pos_ratio)
    rng = np.random.default_rng(seed)
    neg_idx_sampled = (rng.choice(neg_idx, size=n_neg_keep, replace=False)
                       if len(neg_idx) > n_neg_keep else neg_idx)
    return np.concatenate([pos_idx, neg_idx_sampled])

def run_fold(feature_matrix, windows_index, held_out_patient, neg_pos_ratio=NEG_POS_RATIO, seed=42):
    train_mask, test_mask = get_fold_masks(windows_index, held_out_patient)
    train_idx_full = np.nonzero(train_mask)[0]
    y_train_full = windows_index["label"].values[train_mask]
    train_idx_sub = undersample_train_idx(train_idx_full, y_train_full, neg_pos_ratio, seed)

    X_train = feature_matrix[train_idx_sub]
    y_train = windows_index["label"].values[train_idx_sub]
    X_test = feature_matrix[test_mask]
    y_test = windows_index["label"].values[test_mask]

    print(f"  held_out={held_out_patient}: train rows={len(train_idx_sub)} "
          f"(pos={int((y_train==1).sum())}, neg={int((y_train==0).sum())}), "
          f"test rows={len(y_test)} (pos={int((y_test==1).sum())})")

    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  n_jobs=-1, random_state=seed)
    clf.fit(X_train, y_train)
    y_proba = clf.predict_proba(X_test)[:, 1]
    return clf, X_test, y_test, y_proba, test_mask
"""))

cells.append(md_cell("""
## 4. Diagnostic helpers

- **Probability histogram split by true label** -- does the model's output even
  separate ictal from interictal windows for this patient, or is it close to a
  coin flip?
- **Top feature importances** -- which features the forest actually leaned on
  for this fold.
- **Ictal vs. interictal separation** (z-scored mean difference within the held-out
  patient's own test set) -- is the seizure signal itself separable in feature
  space, independent of the model?
- **Cross-patient outlier ranking** -- is this patient's *interictal baseline*
  unusually far from the other 11 patients' interictal baselines? If so, a model
  trained only on the other 11 has effectively never seen this patient's normal
  background activity, which would explain both poor detection and (for chb06)
  a very high false-alarm rate.
"""))

cells.append(code_cell("""
def feature_importance_table(clf, feature_names, top_n=15):
    df = pd.DataFrame({"feature": feature_names, "importance": clf.feature_importances_})
    return df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

def ictal_vs_interictal_diff(feature_matrix, windows_index, test_mask, feature_names, top_n=15):
    y_test = windows_index["label"].values[test_mask]
    X_test = feature_matrix[test_mask]
    if (y_test == 1).sum() == 0:
        print("  (no ictal windows in this patient's test set -- skipping)")
        return None
    ictal_mean = X_test[y_test == 1].mean(axis=0)
    interictal_mean = X_test[y_test == 0].mean(axis=0)
    interictal_std = X_test[y_test == 0].std(axis=0) + 1e-9
    z = (ictal_mean - interictal_mean) / interictal_std
    df = pd.DataFrame({"feature": feature_names, "ictal_mean": ictal_mean,
                        "interictal_mean": interictal_mean, "z_separation": z})
    df = df.reindex(df["z_separation"].abs().sort_values(ascending=False).index)
    return df.head(top_n).reset_index(drop=True)

def patient_interictal_profile(feature_matrix, windows_index, patient):
    mask = (windows_index["patient"].values == patient) & (windows_index["label"].values == 0)
    return feature_matrix[mask].mean(axis=0)

def outlier_ranking(feature_matrix, windows_index, patients):
    interictal_mask = windows_index["label"].values == 0
    pop_mean = feature_matrix[interictal_mask].mean(axis=0)
    pop_std = feature_matrix[interictal_mask].std(axis=0) + 1e-9
    profiles = {p: (patient_interictal_profile(feature_matrix, windows_index, p) - pop_mean) / pop_std
                for p in patients}
    rows = []
    for p in patients:
        dists = [np.linalg.norm(profiles[p] - profiles[q]) for q in patients if q != p]
        rows.append({"patient": p, "mean_dist_to_others": float(np.mean(dists))})
    return pd.DataFrame(rows).sort_values("mean_dist_to_others", ascending=False).reset_index(drop=True)

def proba_summary(y_test, y_proba):
    pos = y_proba[y_test == 1]
    neg = y_proba[y_test == 0]
    print(f"  mean predicted P(seizure) | true label=1 (ictal):      {pos.mean():.4f}"
          f" (n={len(pos)})" if len(pos) else "  (no ictal windows)")
    print(f"  mean predicted P(seizure) | true label=0 (interictal): {neg.mean():.4f} (n={len(neg)})")
    print(f"  fraction of interictal windows with P(seizure) > 0.5:  {(neg > 0.5).mean():.4f}")
    if len(pos):
        print(f"  fraction of ictal windows with P(seizure) > 0.5:       {(pos > 0.5).mean():.4f}")
"""))

cells.append(md_cell("## 5. Run it: chb06 (the near-zero-AUPRC patient, age 1.5)"))

cells.append(code_cell("""
clf_06, X_test_06, y_test_06, y_proba_06, test_mask_06 = run_fold(feature_matrix, windows_index, "chb06")

print("\\n--- predicted-probability summary ---")
proba_summary(y_test_06, y_proba_06)

print("\\n--- top feature importances for this fold ---")
display(feature_importance_table(clf_06, FEATURE_NAMES))

print("\\n--- ictal vs interictal separation within chb06's own test set ---")
sep_06 = ictal_vs_interictal_diff(feature_matrix, windows_index, test_mask_06, FEATURE_NAMES)
display(sep_06)
"""))

cells.append(md_cell("## 6. Run it: chb04 (the second-weakest patient, age 22, by far the longest recordings)"))

cells.append(code_cell("""
clf_04, X_test_04, y_test_04, y_proba_04, test_mask_04 = run_fold(feature_matrix, windows_index, "chb04")

print("\\n--- predicted-probability summary ---")
proba_summary(y_test_04, y_proba_04)

print("\\n--- top feature importances for this fold ---")
display(feature_importance_table(clf_04, FEATURE_NAMES))

print("\\n--- ictal vs interictal separation within chb04's own test set ---")
sep_04 = ictal_vs_interictal_diff(feature_matrix, windows_index, test_mask_04, FEATURE_NAMES)
display(sep_04)
"""))

cells.append(md_cell("""
## 7. Is chb06 (or chb04) simply an outlier relative to the other patients?

Compares each patient's *interictal* feature-profile against every other
patient's, after standardizing each feature across the whole population. A
patient whose mean distance to the other 11 is much larger than everyone else's
is, in effect, "out of distribution" for a model that never trained on them --
consistent with the age-1.5 hypothesis for chb06.
"""))

cells.append(code_cell("""
ALL_PATIENTS = sorted(windows_index["patient"].unique().tolist())
rank_df = outlier_ranking(feature_matrix, windows_index, ALL_PATIENTS)
display(rank_df)
"""))

cells.append(md_cell("""
## 8. Reading the results

- If chb06's mean predicted probability for interictal windows is high (well
  above the other patients' typical false-positive rate), and/or chb06 sits at
  the top of the outlier ranking in step 7, that points to the model never
  having seen anything resembling chb06's baseline EEG during training --
  plausibly because chb06 is by far the youngest patient (age 1.5) in the
  12-patient subset, and infant/toddler EEG differs substantially from
  school-age/adult EEG in amplitude and frequency content.
- If instead chb06's ictal-vs-interictal z-separation (step 5) is small even
  within its own test set, that says the seizures themselves aren't very
  separable in this feature space for this patient, regardless of what the
  model trained on -- a different (and harder to fix) problem than an
  out-of-distribution baseline.
- For chb04, a weak-but-not-collapsed result together with a very large test
  set size is consistent with it simply having more opportunities for
  false alarms and more heterogeneous background activity across ~156 hours
  of recording, rather than a fundamentally different seizure signature.

Once you've looked at the output, let me know what you see and we can decide
whether this changes anything in the writeup, or whether it's worth excluding
chb06 from the headline numbers with this finding called out explicitly
(a cleaner, more honest portfolio narrative than silently averaging it in).
"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = "03_chb06_chb04_diagnostics.ipynb"
with open(out_path, "w") as f:
    json.dump(nb, f, indent=1)

print("wrote", out_path)
