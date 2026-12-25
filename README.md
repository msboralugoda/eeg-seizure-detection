# EEG Seizure Detection (CHB-MIT Scalp EEG)

Patient-independent seizure detection on pediatric scalp EEG, using the [CHB-MIT Scalp EEG
Database](https://physionet.org/content/chbmit/1.0.0/). Rare-event detection under severe class
imbalance (0.24% of windows are seizure activity), evaluated with leave-one-patient-out
cross-validation and clinically meaningful metrics (event-level sensitivity, false alarms/hour),
not just accuracy or AUROC.

Second project in my biomedical signal processing / ML portfolio, after a wearable stress
detection project on [WESAD](https://github.com/msboralugoda/wesad-stress-detection).

## Dataset

22 pediatric patients with intractable seizures, scalp EEG at 256 Hz, bipolar 10-20 montage. I
restricted to the 12 patients with 23-channel recordings, at least 3 seizures, and all files
present — 319 files, 78 seizures, 24.79 GB — to get a consistent-enough subset for a meaningful
leave-one-patient-out evaluation on free-tier compute.

## Method

1. Bandpass + notch filtering, per-patient z-score normalization fit on interictal data only.
2. 4s windows, 50% overlap.
3. **Classical**: 242 hand-crafted features/window (band power, Hjorth parameters, line length,
   zero-crossing rate) → Random Forest.
4. **Deep CNN**: compact 1D CNN (~242k params) trained directly on filtered raw signal, no
   hand-crafted features.
5. **Self-supervised pretraining**: the CNN's encoder pretrained with a SimCLR-style contrastive
   objective on unlabeled signal, then fine-tuned per fold under the same protocol as the CNN.
6. **Evaluation**: leave-one-patient-out CV for all three models, identical protocol throughout, so
   the comparison is fair. Primary metric is AUPRC (robust to the severe class imbalance), plus
   event-level sensitivity and false alarms/hour.

## Results

Mean across 12 leave-one-patient-out folds:

| Metric | Classical | Deep CNN | CNN + SSL |
|---|---|---|---|
| Mean AUPRC | 0.537 | 0.507 | 0.537 |
| Event-level sensitivity | 69/78 (88.5%) | 66/78 (84.6%) | 71/78 (91.0%) |
| Mean false alarms/hour | 7.74 | 3.87 | 12.66 |

**Headline findings:**
- Self-supervised pretraining closes the CNN's AUPRC gap with the classical baseline exactly and
  gives the best sensitivity of the three approaches, helping on 7 of 12 patients.
- One patient (chb06) fails at AUPRC ≈0.001 under all three approaches — classical features, a
  from-scratch CNN, and a contrastively-pretrained CNN — a triple replication pointing to a real,
  patient-specific generalization failure rather than a modeling artifact.
- SSL's worse mean false-alarm rate is concentrated almost entirely in that same degenerate patient
  (chb06); excluding it, SSL's FA/hour (~2.4) is in line with the non-SSL CNN.

Full per-patient breakdowns, the debugging narratives (including a real scaler bug that produced
an impossible-looking result), and engineering notes are in **[docs/FINDINGS.md](docs/FINDINGS.md)**.

## Limitations

- Per-fold decision thresholds are chosen from the held-out patient's own precision-recall curve,
  which inflates sensitivity/FA-hour relative to a real deployment. AUPRC doesn't have this issue.
- 12 of 24 available patients were used, selected for channel-count consistency and seizure count.
- SSL pretraining pools all 12 patients together rather than excluding each fold's held-out
  patient — no labels are used, so this isn't label leakage, but it's a mild transductive setup.

See `docs/FINDINGS.md` for the full limitations list and the reasoning behind each.

## Repo structure

```
.
├── notebooks/     # run end to end on Kaggle; this is where every result above came from
├── scripts/       # generate the notebooks above (single source of truth for their cells)
├── tests/         # regression + synthetic end-to-end tests for the non-notebook-only logic
├── docs/FINDINGS.md  # full per-patient results, debugging deep-dives, engineering notes
├── requirements.txt
└── README.md
```

- `notebooks/01`–`02`, `chbmit_seizure_detection_stage1_2_combined`: data discovery/manifest and
  the classical baseline.
- `notebooks/03`, `05`: lightweight diagnostic notebooks (reuse cached data, no raw reprocessing).
- `notebooks/04`: deep CNN stage. `notebooks/06`: self-supervised pretraining + fine-tuning stage.
- `scripts/build_*.py`: each assembles its corresponding notebook's cells from ordinary,
  ast-parseable Python functions, which is what makes the tests below possible.
- `tests/`: regression test for the chb24 scaler bug, unit tests for the SSL components, and a
  full synthetic end-to-end test of the SSL notebook (CPU only, no GPU/dataset needed).

## Reproducing

1. `pip install -r requirements.txt`
2. `pytest tests/` — no GPU or dataset needed, confirms the core logic is sound.
3. On Kaggle: attach the CHB-MIT dataset (plus the prior stage's Output for notebooks 03/05/06 —
   see each notebook's intro cell), turn the GPU on, and run `notebooks/01`–`06` in order.
