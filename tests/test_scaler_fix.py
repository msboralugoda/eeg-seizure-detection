"""
Regression test for fit_patient_scaler_raw's two-stage fallback:
  1. Normal case: some fully-interictal files exist -> fit from those only.
  2. chb24-like case: NO fully-interictal file exists, but files do exist on disk
     -> fall back to using ALL of this patient's files (loud print, real computed scaler),
     mirroring the classical pipeline's fit_patient_scaler fallback.
  3. Truly-broken case: no usable files at all (every path missing) -> raise RuntimeError.

Run directly (no pytest needed):
    python3 -I test_scaler_fix.py
"""
import ast
import sys
import numpy as np
import pandas as pd


def extract_function_source(py_file, func_name):
    with open(py_file) as f:
        src = f.read()
    tree = ast.parse(src)
    needle = f"def {func_name}("
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "code_cell":
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if needle in arg.value:
                    return arg.value
    raise AssertionError(f"could not find {func_name} in {py_file}")


ns = {"np": np, "pd": pd, "RAW_DATA_ROOT": "/fake/root"}

calls = {"n": 0}
rng = np.random.default_rng(0)


def fake_load_filter_resample(edf_path, common_channels):
    calls["n"] += 1
    return rng.normal(loc=5.0, scale=2.0, size=(len(common_channels), 1000))


ns["load_filter_resample"] = fake_load_filter_resample

# both helper and main function live in the same code_cell string
src = extract_function_source("scripts/build_cnn_notebook.py", "fit_patient_scaler_raw")
exec(src, ns)
fit_patient_scaler_raw = ns["fit_patient_scaler_raw"]

import os
_real_exists = os.path.exists
common_channels = ["CH1", "CH2"]

# --- Test 1: normal case, some interictal files present -> fit from those only ---
os.path.exists = lambda p: True
ns["os"] = os
calls["n"] = 0
patient_rows_ok = pd.DataFrame({
    "patient": ["chbXX"] * 3,
    "file_name": ["f1.edf", "f2.edf", "f3.edf"],
    "n_seizures": [0, 0, 1],  # 2 interictal, 1 ictal
})
mean, std = fit_patient_scaler_raw(patient_rows_ok, common_channels)
assert calls["n"] == 2, f"expected 2 load calls (interictal-only), got {calls['n']}"
assert np.allclose(mean, 5.0, atol=0.5) and np.allclose(std, 2.0, atol=0.5)
print("PASS: normal case fits from interictal-only files:", mean, std)

# --- Test 2: chb24-like case: NO interictal-only file, but files exist -> fallback to ALL ---
calls["n"] = 0
patient_rows_chb24 = pd.DataFrame({
    "patient": ["chb24"] * 4,
    "file_name": [f"chb24_0{i}.edf" for i in range(1, 5)],
    "n_seizures": [1, 1, 1, 1],  # every single file has a seizure
})
mean, std = fit_patient_scaler_raw(patient_rows_chb24, common_channels)
assert calls["n"] == 4, f"expected fallback to use all 4 files, got {calls['n']} calls"
assert np.allclose(mean, 5.0, atol=0.5) and np.allclose(std, 2.0, atol=0.5), (
    "fallback should still produce a REAL computed scaler, not a placeholder"
)
print("PASS: chb24-like case (no interictal file) falls back to all files, real scaler:", mean, std)

# --- Test 3: truly broken case, no files exist at all anywhere -> must raise ---
os.path.exists = lambda p: False
calls["n"] = 0
patient_rows_missing = pd.DataFrame({
    "patient": ["chb24"] * 2,
    "file_name": ["chb24_01.edf", "chb24_02.edf"],
    "n_seizures": [0, 1],
})
try:
    fit_patient_scaler_raw(patient_rows_missing, common_channels)
    print("FAIL: expected RuntimeError when no files exist at all")
    sys.exit(1)
except RuntimeError as e:
    assert "chb24" in str(e)
    assert calls["n"] == 0, "load_filter_resample should never be called when paths don't exist"
    print("PASS: genuinely-missing-files case still raises RuntimeError naming the patient")

os.path.exists = _real_exists
print("\nAll scaler regression tests passed.")
