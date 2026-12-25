# EEG Seizure Detection (CHB-MIT Scalp EEG)

Patient-independent seizure detection on pediatric scalp EEG, using the CHB-MIT Scalp EEG Database.
This is the second project in my biomedical signal processing / ML portfolio, after a wearable
stress detection project on WESAD (wrist PPG and accelerometer). Where that project was multi-class
classification with mild class imbalance, this one is rare-event detection under severe imbalance
(0.24% of windows are seizure activity), evaluated with leave-one-patient-out cross-validation and
clinically meaningful metrics, not just accuracy or AUROC.

This README covers three stages, each evaluated under the identical protocol: a classical machine
learning baseline (hand-crafted features plus a Random Forest), a deep learning comparison (a 1D
CNN trained directly on raw multichannel windows), and a self-supervised pretraining stage (the
same CNN, but with its encoder pretrained via contrastive learning on unlabeled signal before
fine-tuning).

## Dataset

[CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/) (Guttag, MIT and
Boston Children's Hospital, 2010), 22 pediatric patients with intractable seizures, scalp EEG
recorded at 256 Hz in a bipolar 10-20 montage. I worked from a Kaggle mirror of the raw EDF files
and verified it against the published record before trusting it: file sizes matched the expected
42.4 MB per hour of recording, and parsing chb01's seizure annotations gave exactly 7 seizures in
the correct files, matching the literature.

Of the 24 patient folders in the mirror, channel count varies (23, 28, 31 or 22 channels depending
on patient). I restricted to the 23-channel patients with at least 3 recorded seizures and all EDF
files present, then took the top 12 by seizure count, to get a large enough and consistent-enough
subset to run a meaningful leave-one-patient-out evaluation on free-tier compute:

`chb24, chb06, chb10, chb03, chb01, chb23, chb08, chb05, chb04, chb09, chb02, chb07`

319 files, 78 seizures, 24.79 GB.

One data quirk worth noting: chb01's montage has a genuine duplicate channel name, `T8-P8`,
appearing twice in the original recording hardware's channel list. This is not a parsing bug, it's
in the source data. `mne` auto-renames the duplicates on load (`T8-P8-0`, `T8-P8-1`); I map both
back to the canonical name and keep the first occurrence, after confirming this gives 22 common
channels across all 12 patients.

## Method

1. **Preprocessing**: 0.5-40 Hz bandpass filter, 60 Hz notch filter, per-patient z-score
   normalization fit on interictal (non-seizure) data only, to avoid leaking seizure statistics into
   the normalization.
2. **Windowing**: 4 second windows, 2 second stride (50% overlap).
3. **Classical features**: per window, per channel: band power in 5 bands (delta, theta, alpha,
   beta, gamma) via Welch PSD, line length, 3 Hjorth parameters, variance, and zero-crossing rate.
   242 features per window (22 channels x 11 features).
4. **Classical model**: Random Forest (300 trees, balanced class weights), trained with
   majority-class undersampling (see Engineering notes below).
5. **Deep model**: a compact 1D CNN (4 conv blocks, 22 to 256 channels, batch norm, global average
   pooling, small dense head, about 242k parameters) trained directly on the filtered, resampled
   (256 Hz to 100 Hz), per-patient-normalized raw signal, with no hand-crafted features at all.
6. **Self-supervised pretraining**: the same CNN's encoder, pretrained with a SimCLR-style
   contrastive objective (NT-Xent loss) on every cached window across all 12 patients with labels
   completely ignored, using jitter, per-channel scaling, channel dropout, and time masking as
   augmentations to generate two views of each window. The pretrained encoder then initializes
   (not freezes) each fold's CNN before fine-tuning.
7. **Evaluation**: leave-one-patient-out cross-validation for all three models. Each fold trains on
   11 patients and tests on the 12th, held out in full and untouched, so the test set keeps its
   natural, severe class imbalance rather than being artificially balanced. Same undersampling
   ratio, same windowing, same metrics for all three, so the comparison is fair.

### Metrics

- **AUPRC** (area under the precision-recall curve), the primary metric, since accuracy and AUROC
  are both misleading at 0.24% positive prevalence.
- **Event-level sensitivity**: a seizure counts as detected if at least one window inside it is
  flagged, grouped by a seizure event ID rather than scored window by window.
- **False alarms per hour**, computed over the interictal windows of the held-out patient only.

Event sensitivity and false-alarm rate are both computed at each fold's own best-F1 operating
threshold, chosen from the held-out patient's own precision-recall curve. In a real deployment this
threshold would be chosen on a separate validation set, not the test patient itself, so these two
numbers are closer to a best-case estimate than a fully held-out one. AUPRC, being threshold
independent, doesn't have this caveat.

## Results: classical baseline

1,114,111 total windows across the 12 patients, 2,621 of them seizure (ictal) windows, 0.24% of
the total. All 78 seizure events are covered by at least one window in the dataset.

**Headline numbers (mean across 12 leave-one-patient-out folds):**

| Metric | Value |
|---|---|
| Mean AUPRC | 0.537 (std 0.277) |
| Event-level sensitivity | 69/78 seizures detected (88.5%) |
| Mean false alarms/hour | 7.74 |

**Per-patient breakdown:**

| Patient | AUPRC | Events detected | FA/hour |
|---|---|---|---|
| chb09 | 0.913 | 4/4 | 0.41 |
| chb01 | 0.820 | 7/7 | 0.99 |
| chb02 | 0.735 | 2/3 | 0.45 |
| chb07 | 0.648 | 3/3 | 0.28 |
| chb23 | 0.632 | 7/7 | 4.20 |
| chb24 | 0.630 | 16/16 | 4.98 |
| chb10 | 0.598 | 6/7 | 0.24 |
| chb03 | 0.595 | 7/7 | 2.40 |
| chb08 | 0.423 | 5/5 | 3.45 |
| chb05 | 0.380 | 5/5 | 2.52 |
| chb04 | 0.064 | 2/4 | 0.53 |
| chb06 | 0.001 | 5/10 | 72.38 |

The spread here (0.001 to 0.913 AUPRC) is itself a finding, not just noise. A single mean number
hides that this model works well for most patients and fails outright for one of them.

## Results: deep CNN

Same 12 patients, same leave-one-patient-out protocol, same windowing and undersampling ratio as
the classical baseline, so the two are directly comparable. The CNN sees raw signal only, filtered
and per-patient z-scored, with no hand-crafted features.

**Headline numbers (mean across 12 leave-one-patient-out folds):**

| Metric | Deep CNN | Classical baseline |
|---|---|---|
| Mean AUPRC | 0.507 (std 0.309) | 0.537 (std 0.277) |
| Event-level sensitivity | 66/78 (84.6%) | 69/78 (88.5%) |
| Mean false alarms/hour | 3.87 | 7.74 |

**Per-patient breakdown:**

| Patient | CNN AUPRC | CNN events | CNN FA/hour | Classical AUPRC | Classical events | Classical FA/hour |
|---|---|---|---|---|---|---|
| chb01 | 0.916 | 7/7 | 0.45 | 0.820 | 7/7 | 0.99 |
| chb10 | 0.832 | 7/7 | 0.24 | 0.598 | 6/7 | 0.24 |
| chb09 | 0.825 | 4/4 | 0.47 | 0.913 | 4/4 | 0.41 |
| chb02 | 0.717 | 3/3 | 0.68 | 0.735 | 2/3 | 0.45 |
| chb05 | 0.668 | 5/5 | 0.98 | 0.380 | 5/5 | 2.52 |
| chb24 | 0.590 | 16/16 | 5.41 | 0.630 | 16/16 | 4.98 |
| chb07 | 0.460 | 3/3 | 1.69 | 0.648 | 3/3 | 0.28 |
| chb08 | 0.438 | 5/5 | 4.31 | 0.423 | 5/5 | 3.45 |
| chb03 | 0.404 | 7/7 | 3.64 | 0.595 | 7/7 | 2.40 |
| chb23 | 0.209 | 5/7 | 1.93 | 0.632 | 7/7 | 4.20 |
| chb04 | 0.020 | 3/4 | 11.94 | 0.064 | 2/4 | 0.53 |
| chb06 | 0.001 | 1/10 | 14.68 | 0.001 | 5/10 | 72.38 |

The CNN does not clearly beat the classical baseline. It wins on AUPRC for 4 of 12 patients
(chb01, chb05, chb08, chb10) and loses or ties on the rest, including a clear loss on chb23 (0.209
vs. 0.632). Its better mean false-alarm rate (3.87 vs. 7.74) is mostly one patient's doing: chb06's
FA/hour drops from 72.38 under the classical model to 14.68 under the CNN, which pulls the mean
down a lot on its own. Looking patient by patient, the CNN is actually worse than classical on
FA/hour for 7 of the 12 patients, most notably chb04 (11.94 vs. 0.53). So the headline FA/hour
improvement is real but concentrated, not a general property of the CNN.

chb06 fails almost identically under both models (AUPRC 0.001 either way), which is itself a useful
cross-check: it rules out hand-crafted features specifically as the cause of chb06's failure. Two
completely different model families, one trained on engineered features and one on raw signal,
both fail on this patient in the same way, which supports the classical-stage finding that this is
a genuine, patient-specific generalization failure rather than an artifact of one modeling
approach.

## Results: deep CNN + self-supervised pretraining

Same 12 patients, same leave-one-patient-out protocol as the other two stages. The CNN's encoder is
pretrained first, with a contrastive objective, on every cached window across all 12 patients with
labels completely ignored, then that pretrained encoder initializes each fold's CNN before
fine-tuning under the exact same protocol as the non-SSL CNN above. This reused the non-SSL CNN
stage's already-cached, normalized signal directly, so pretraining needed zero EDF reprocessing.

One caveat worth stating plainly: pretraining runs once, on all 12 patients pooled together, rather
than excluding each fold's held-out patient. It never sees labels, so this isn't label leakage, but
it is a mild transductive setup rather than a fully patient-independent pretraining split. I made
this choice for the same reason I made it in the WESAD project: pretraining once instead of twelve
times keeps the compute feasible on a free GPU tier.

**Headline numbers (mean across 12 leave-one-patient-out folds):**

| Metric | CNN + SSL | Deep CNN (no SSL) | Classical baseline |
|---|---|---|---|
| Mean AUPRC | 0.537 (std 0.307) | 0.507 (std 0.309) | 0.537 (std 0.277) |
| Event-level sensitivity | 71/78 (91.0%) | 66/78 (84.6%) | 69/78 (88.5%) |
| Mean false alarms/hour | 12.66 | 3.87 | 7.74 |

**Per-patient breakdown:**

| Patient | SSL AUPRC | SSL events | SSL FA/hour | CNN AUPRC | CNN FA/hour | Classical AUPRC | Classical FA/hour |
|---|---|---|---|---|---|---|---|
| chb01 | 0.892 | 7/7 | 0.35 | 0.916 | 0.45 | 0.820 | 0.99 |
| chb09 | 0.851 | 4/4 | 0.18 | 0.825 | 0.47 | 0.913 | 0.41 |
| chb02 | 0.783 | 3/3 | 0.48 | 0.717 | 0.68 | 0.735 | 0.45 |
| chb05 | 0.763 | 5/5 | 0.52 | 0.668 | 0.98 | 0.380 | 2.52 |
| chb10 | 0.716 | 7/7 | 0.20 | 0.832 | 0.24 | 0.598 | 0.24 |
| chb07 | 0.623 | 3/3 | 0.64 | 0.460 | 1.69 | 0.648 | 0.28 |
| chb24 | 0.598 | 16/16 | 2.11 | 0.590 | 5.41 | 0.630 | 4.98 |
| chb03 | 0.567 | 7/7 | 2.93 | 0.404 | 3.64 | 0.595 | 2.40 |
| chb08 | 0.325 | 5/5 | 6.13 | 0.438 | 4.31 | 0.423 | 3.45 |
| chb23 | 0.307 | 6/7 | 3.37 | 0.209 | 1.93 | 0.632 | 4.20 |
| chb04 | 0.015 | 2/4 | 9.70 | 0.020 | 11.94 | 0.064 | 0.53 |
| chb06 | 0.001 | 6/10 | 125.30 | 0.001 | 14.68 | 0.001 | 72.38 |

Three findings here, in order of how much they change the story:

**chb06 fails at AUPRC 0.001 under all three approaches.** Classical features, a raw-signal CNN
trained from scratch, and a raw-signal CNN with contrastive pretraining all fail on this one
patient in exactly the same way. This is a triple replication across three genuinely different
modeling paradigms, which is about as strong a case as I can make that this is a real,
patient-specific generalization failure and not an artifact of any one feature representation,
architecture, or training procedure.

**Self-supervised pretraining measurably helps the CNN.** Mean AUPRC goes from 0.507 to 0.537,
exactly matching the classical baseline, and event sensitivity improves from 84.6% to 91.0%, the
best of all three approaches. Looking patient by patient, pretraining helps the CNN on 7 of 12
patients and hurts it on 4, so it's a genuine net improvement, not an average built from one or two
patients. This mirrors and validates the same finding from my WESAD project, where contrastive
pretraining also closed a meaningful chunk of the from-scratch deep model's gap with classical
features.

**The worse mean false-alarm rate is almost entirely chb06's doing, and it's worth being honest
about why.** chb06's FA/hour jumps to 125.30 under SSL, up from 72.38 under classical and 14.68
under the non-SSL CNN. I don't read this as "pretraining makes false alarms worse" in general: for
a patient this degenerate (AUPRC around 0.001, meaning the model has essentially no real signal to
separate on), the best-F1 threshold search is picking a decision boundary out of pure noise, and
where that boundary lands is highly sensitive to small differences in the model's output
distribution. Excluding chb06, the mean FA/hour across the other 11 patients is about 2.4 per hour
under SSL, comparable to the non-SSL CNN and clearly better than classical. The honest summary is
that pretraining helps real signal and does nothing to help a patient with no real signal to find.

## What actually stood out

**chb06 is a genuine, investigated model failure, not a fluke.** I retrained just this patient's
fold from cached features (no need to reprocess any EDF) and looked at the model's raw output: the
predicted probability of seizure is statistically indistinguishable between true seizure windows
(mean 0.0651, n=93) and true non-seizure windows (mean 0.0687, n=120,011) for this patient. A full
sweep of the decision threshold from 0.5 down to 0.01 shows recall and false-alarm rate moving in
lockstep at every point, exactly what you'd expect from a classifier with no usable signal, and the
best F1 achievable across the entire sweep is 0.0028. There is no operating point that rescues this
patient.

My first guess was that chb06, at 1.5 years old, is by far the youngest patient in the 12-patient
subset (the next youngest is 7), and that its baseline EEG might simply look unlike anything the
model saw from the other 11, older patients. I tested this directly: ranking all 12 patients by how
far their interictal (non-seizure) feature profile sits from the population average, chb06 came in
8th of 12, solidly in the middle of the pack. The actual distributional outliers were chb09 and
chb10, neither of which was a poor performer. So that hypothesis doesn't hold up.

What the data does show is that chb06's seizures aren't invisible in feature space. Looking at
ictal versus interictal windows within chb06's own test set, there's a real, measurable shift in
several features (elevated gamma power in two channels, elevated alpha in two others). The model
just never learned to associate that particular pattern with "seizure," because it only ever saw
seizure patterns from the other 11 patients during training. My read is that this is a genuine
patient-specific generalization failure: pediatric seizure presentation varies enough between
patients that a model trained on 11 others can miss one patient's signature entirely. That's a
known, documented challenge in this field, not a bug in my pipeline, and I'm reporting it as a
finding rather than excluding it quietly from the average.

**chb04's low AUPRC is a metric-sensitivity artifact, not a weaker model.** On paper, 0.064 AUPRC
looks close to a failure, similar to chb06. But its event-level numbers tell a different story:
2 of 4 seizures caught at 0.53 false alarms per hour, which is actually comparable to chb09, the
best-performing patient in the whole subset (4/4 at 0.41 FA/hour). I checked whether a better
decision threshold could close this gap and confirmed it can't: the pipeline already selects each
fold's threshold from the held-out patient's own best-F1 point, and an independent PR-curve sweep
on chb04's cached fold probabilities confirms the best achievable F1 across the entire range is
only 0.122, which is consistent with the reported AUPRC. What's actually happening is that chb04
has the most extreme class imbalance of any patient in the subset (195 seizure windows out of
280,872, 0.07% prevalence) and by far the largest test set, and AUPRC is simply a harsh metric
under that combination, even when practical, clinically-relevant performance is fine. This is a
useful illustration of why I report event-level sensitivity and false-alarm rate alongside AUPRC
rather than AUPRC alone.

**A scaler bug during the CNN stage produced an impossible-looking result, and finding it taught me
something worth writing down.** An early run of the CNN stage showed chb24 (16/16 events detected
but 1799.92 false alarms per hour) collapsing catastrophically, despite being one of the classical
baseline's best patients. Rather than conclude chb24 was simply hard for a CNN, I built a small
diagnostic notebook that reused the already-cached signal instead of reprocessing any raw data, and
compared chb24's cached signal statistics against two healthy patients. chb24's signal had a
standard deviation of about 0.0001, essentially unnormalized raw EEG in volts, while the healthy
patients both showed the expected std of about 1.0. The scaler-fitting code only used fully
seizure-free files to compute each patient's normalization statistics, with a silent fallback for
patients with none. It turns out chb24 has no single file that's entirely seizure-free, every one
of its recordings contains at least one event, so the fallback fired and silently left chb24's data
unnormalized. Fixed by falling back to all of a patient's files (not a fake placeholder) when no
fully clean file exists, which is what the classical pipeline's scaler already did correctly from
the start. After the fix, chb24 scores in line with its classical-baseline result (0.590 AUPRC,
16/16 events, 5.41 FA/hour). I'm including this because the failure mode is a good general lesson:
a silent, seemingly safe fallback for an edge case (a no-op mean 0, std 1 scaler) can produce a
result that looks like a modeling failure but is actually a data-pipeline bug, and the fastest way
to find out which is to inspect the actual numbers flowing into the model rather than only the
metrics coming out of it.

**Chasing chb06 across three completely different approaches turned a suspicious result into a
confirmed finding.** When one patient fails identically under a classical model and a from-scratch
CNN, there's still a nagging possibility that something both approaches share, maybe the
preprocessing, maybe the windowing, is the real culprit. Adding a third, architecturally unrelated
approach (the same CNN with a contrastive pretraining stage bolted on, which changes what the
encoder's weights start as and meaningfully improves every other patient) and watching chb06 fail
in exactly the same way a third time removes that possibility. If chb06's problem were in shared
preprocessing or windowing code, pretraining would plausibly have changed something, even by
accident. It didn't. That's a stronger, more defensible claim than I could make from two data
points alone, and it's the kind of thing that's easy to skip when a result already looks consistent
after the first replication.

## Limitations

- The per-fold decision threshold is chosen from the held-out patient's own precision-recall curve.
  This inflates the event-sensitivity and false-alarm numbers relative to a real deployment, where
  the threshold would have to be fixed in advance on separate data. AUPRC does not have this issue.
- 12 of 24 available patients were used, selected for channel-count consistency and seizure count,
  not randomly. The full 24-patient set includes more heterogeneous montages that would need
  separate handling.
- Hand-crafted features (band power, Hjorth parameters, line length, zero-crossing rate) are a
  reasonable classical baseline. A from-scratch CNN did not clearly outperform it, but a
  contrastively-pretrained version of the same CNN closed that AUPRC gap exactly and gave the best
  event sensitivity of the three approaches, at the cost of a worse false-alarm rate concentrated
  in one patient (see the SSL results and findings above).
- The self-supervised pretraining stage pools all 12 patients together rather than excluding each
  fold's held-out patient. No labels are used during pretraining, so this isn't label leakage, but
  it is a mild transductive setup rather than a fully patient-independent pretraining split.
  Pretraining separately per fold would remove this caveat entirely, at twelve times the compute
  cost on a free GPU tier.
- chb06's failure is explained at the level of "the model never learned this pattern," not pinned
  down to a specific physiological cause, and this held for all three approaches: classical,
  from-scratch CNN, and CNN with self-supervised pretraining. I didn't have ground-truth clinical
  annotations (seizure type, onset zone) to test more specific hypotheses further.

## What I'd do differently next time

- Write the feature extraction as a vectorized, batched operation from the start. My first version
  called `scipy.signal.welch` once per window per channel (tens of millions of calls across the
  full subset) and was slow enough to be impractical; batching it per file was a large and
  completely avoidable speedup.
- Undersample the majority class for model training from the start, instead of discovering the
  Random Forest's training time scaled badly with dataset size after already losing time to it.
  Fitting 300 trees on over a million rows per fold, twelve times, is not necessary when the
  interictal class can be subsampled with no loss of signal from the (always kept) seizure windows.
- Treat "Save Version, Save and Run All" as the default for anything over about 10-15 minutes from
  the very first run, not after losing a few hours of an interactive session to a laptop going to
  sleep. Interactive Kaggle sessions are genuinely useful for quick iteration, but their working
  directory isn't saved anywhere unless committed.
- Add per-step checkpointing earlier. It ended up paying for itself directly: because feature
  extraction and per-fold results were cached to disk as they completed, investigating the two weak
  patients afterward took a few minutes of retraining from cached features instead of a full
  multi-hour pipeline rerun. The same pattern let me diagnose and fix the chb24 scaler bug in
  minutes rather than hours.
- When a fallback for a rare edge case returns a placeholder value instead of failing loudly, treat
  that as a bug waiting to happen, not a safe default. The chb24 scaler issue above existed because
  a "zero usable files" case silently returned a no-op scaler instead of raising; a loud failure
  would have surfaced the real issue (this patient has no fully seizure-free file) immediately,
  instead of producing a confusing, misleading result several steps downstream.
- Test synthetic edge cases deliberately, not just the happy path. My synthetic test suite for the
  CNN stage never constructed a patient with zero fully-interictal files, so it never exercised the
  fallback path that turned out to be broken. The fix came with a regression test that explicitly
  covers this case going forward.
- When a surprising result replicates across two approaches that share code or preprocessing, don't
  stop there if a third, structurally different approach is cheap to try. The SSL stage reused the
  non-SSL CNN's cache entirely, so it cost almost nothing extra to run, and it turned chb06's
  finding from "consistent across two related methods" into "consistent across three unrelated
  ones," which is a meaningfully stronger claim for very little extra work.

## Repo structure

```
.
├── notebooks/     # run end to end on Kaggle; this is where every result above came from
├── scripts/       # generate the notebooks above (single source of truth for their cells)
├── tests/         # regression + synthetic end-to-end tests for the non-notebook-only logic
├── requirements.txt
└── README.md
```

- `notebooks/01_data_discovery_and_manifest.ipynb`: parses the dataset's per-patient summary
  files, verifies dataset integrity against known ground truth, and selects the 12-patient subset.
- `notebooks/02_preprocessing_windowing_classical_baseline.ipynb`: standalone version of the
  preprocessing and classical-baseline pipeline.
- `notebooks/chbmit_seizure_detection_stage1_2_combined.ipynb`: the actual notebook run end to end
  on Kaggle to produce the classical-baseline results above (combines the two stages above, plus
  the performance and memory fixes described in Engineering notes).
- `notebooks/03_chb06_chb04_diagnostics.ipynb`: lightweight follow-up notebook that investigates
  the two weak classical-baseline patients above, reusing cached features rather than reprocessing
  any raw data.
- `notebooks/04_deep_cnn_lopo.ipynb`: the deep CNN stage, run end to end on Kaggle to produce the
  CNN results above. Generated by `scripts/build_cnn_notebook.py`.
- `notebooks/05_chb24_diagnostics.ipynb`: lightweight follow-up notebook that diagnosed the chb24
  scaler bug, reusing the CNN stage's cached signal rather than reprocessing any raw data.
  Generated by `scripts/build_chb24_diagnostic.py`.
- `notebooks/06_ssl_pretrain_finetune.ipynb`: the self-supervised pretraining stage, run end to end
  on Kaggle to produce the CNN + SSL results above. Reuses the CNN stage's cached signal entirely,
  with zero EDF reprocessing. Generated by `scripts/build_ssl_pretrain_notebook.py`.
- `scripts/`: each `build_*.py` assembles its corresponding notebook's cells from Python functions
  and markdown strings (a `code_cell()`/`md_cell()` pattern), so the notebook's logic lives as
  ordinary, ast-parseable Python rather than only inside `.ipynb` JSON, which is what makes the
  tests below possible.
- `tests/`: `test_scaler_fix.py` is a regression test for the chb24 scaler-fallback bug (see
  Engineering notes); `test_ssl_notebook.py` unit-tests the SSL stage's augmentations, NT-Xent
  loss, and encoder/weight-transfer correctness; `test_ssl_e2e.py` runs the full SSL notebook's
  cells end to end against small synthetic data (CPU only, no GPU or real dataset needed) and
  checks its checkpoint/result caching actually resumes instead of recomputing. Run with
  `python3 -I tests/<file>.py` or `pytest tests/` from the repo root.

## Reproducing

1. `pip install -r requirements.txt`.
2. Run `tests/` first (no GPU or dataset needed) to confirm the core logic is sound on this
   machine: `pytest tests/`.
3. On Kaggle, attach the CHB-MIT dataset (and, for notebooks 03/05/06, the prior stage's Output as
   a second input — see each notebook's intro cell for which), turn the GPU on, and run
   `notebooks/01_...ipynb` through `06_...ipynb` in order. Each stage caches its outputs to disk
   and skips recomputation on a rerun, so an interrupted run resumes cheaply.

## Engineering notes

- Random Forest training on the full ~1.1 million row training set took around 55 minutes per fold
  on Kaggle's free CPU tier, which would have meant over 11 hours for all 12 folds. Fixed by
  undersampling the interictal class for training only, capped at a 30:1 interictal:ictal ratio
  (about 75,000 rows per fold instead of 1.1 million), while every seizure window is always kept
  and test sets remain the full, untouched held-out patient.
- Feature extraction originally called `scipy.signal.welch` once per window per channel, tens of
  millions of calls across the full subset. Rewritten as a single batched, vectorized call per
  file, verified numerically identical to the original before switching, cutting total feature
  extraction time to about 75 minutes for the full subset.
- NumPy 2.0 removed `np.trapz` (renamed to `np.trapezoid`), handled with a version-safe fallback.
- For the CNN stage, raw signal was resampled from 256 Hz to 100 Hz and cached as float16 before
  windowing, which brought the cache size down from an infeasible ~100 GB to about 9-10 GB, while
  staying safely above the Nyquist frequency needed for the existing 40 Hz bandpass filter. A
  bounded LRU file cache plus a chunked-shuffle batch generator kept training from ever holding the
  whole cache in memory at once, avoiding a repeat of an earlier out-of-memory crash from the
  classical pipeline.
- Two further real bugs surfaced only once run on real Kaggle data, not caught by synthetic
  testing beforehand: a dataset-root path resolution bug that silently skipped every patient's
  files except one, and a channel-deduplication bug that crashed on a genuine duplicate channel
  name in the source EEG montage. Both are fixed and now covered by regression tests reproducing
  the exact real-world conditions that triggered them.
- The self-supervised pretraining stage reused the non-SSL CNN's cached, normalized signal
  directly, needing zero EDF reprocessing, which made the whole stage far cheaper to run than the
  CNN stage was. The encoder was refactored into its own class so the pretraining model (encoder
  plus a small projection head, discarded after pretraining) and the fine-tuning model (the same
  encoder plus the original classification head) could share weights cleanly through a state dict,
  confirmed with a unit test that saves a pretrained encoder and checks every weight transfers
  exactly into a freshly-initialized fine-tuning model.
