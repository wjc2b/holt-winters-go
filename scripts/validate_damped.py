#!/usr/bin/env python3
"""
Validate Go Fortran Holt-Winters against Python statsmodels.
Config: additive trend + additive seasonal + damped trend.

Usage:
    # Step 1 — generate Python reference:
    python3 validate_damped.py --python-only

    # Step 2 — generate Go output (on Windows with lbfgsb.dll):
    cd .. && go run scripts/validate_damped.go > go_damped.json

    # Step 3 — compare:
    python3 validate_damped.py --compare ../go_damped.json
"""

import json, os, sys, warnings, argparse
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
from statsmodels.tsa.holtwinters import ExponentialSmoothing

DATASET_DIR = Path(__file__).parent.parent / "SMD_DF_ES_HW"

def load_datasets():
    """Load all .tab files from SMD_DF_ES_HW."""
    datasets = {}
    for d in sorted(os.listdir(DATASET_DIR)):
        dpath = DATASET_DIR / d
        if not dpath.is_dir():
            continue
        tabs = list(dpath.glob("*.tab"))
        if not tabs:
            continue
        df = pd.read_csv(tabs[0], sep="\t", header=None, names=["year", "period", "value"])
        df = df.dropna(subset=["value"])
        data = df["value"].values.astype(np.float64)
        periods = int(df["period"].nunique())
        if periods < 2:
            continue
        datasets[d] = {"data": data, "periods": periods, "nobs": len(data)}
    return datasets


def run_python(datasets):
    """Run statsmodels on all datasets with damped additive HW config."""
    results = {}
    for name, ds in sorted(datasets.items()):
        data = ds["data"]
        sp = ds["periods"]
        try:
            model = ExponentialSmoothing(
                data,
                trend="add",
                seasonal="add",
                damped_trend=True,
                seasonal_periods=sp,
            )
            fit = model.fit(optimized=True)
            fc = fit.forecast(336)

            results[name] = {
                "name": name,
                "nobs": len(data),
                "seasonal_period": sp,
                "params": {
                    "alpha": float(fit.params.get("smoothing_level", np.nan)),
                    "beta": float(fit.params.get("smoothing_trend", np.nan)),
                    "gamma": float(fit.params.get("smoothing_seasonal", np.nan)),
                    "phi": float(fit.params.get("damping_trend", np.nan)),
                    "initial_level": float(fit.params.get("initial_level", np.nan)),
                    "initial_trend": float(fit.params.get("initial_trend", np.nan)),
                    "initial_seasonal": [float(x) for x in fit.params.get("initial_seasons", [])]
                },
                "sse": float(fit.sse),
                "aic": float(fit.aic),
                "bic": float(fit.bic),
                "fitted_values": fit.fittedvalues.tolist(),
                "forecast": fc.tolist(),
            }
            print(f"  OK  {name:20s}  nobs={len(data):4d}  periods={sp:2d}  SSE={fit.sse:12.4f}")
        except Exception as e:
            print(f"  FAIL {name:20s}  {e}")
            results[name] = {"name": name, "error": str(e)}
    return results


def compare(py_results, go_results):
    """Compare Python and Go results."""
    print()
    print("=" * 90)
    print("  VALIDATION: Go Fortran vs Python statsmodels (damped additive HW)")
    print("=" * 90)
    print(f"  {'Dataset':20s} {'Py SSE':>14s} {'Go SSE':>14s} {'ΔSSE%':>10s} {'α Py→Go':>18s} {'Verdict':>8s}")
    print("-" * 90)

    rows = []
    for name in sorted(py_results.keys()):
        py = py_results[name]
        go = go_results.get(name)

        if py.get("error"):
            print(f"  {name:20s}  Python ERROR: {py['error']}")
            continue
        if go is None:
            print(f"  {name:20s}  Go MISSING")
            continue

        sse_rel = abs(go["sse"] - py["sse"]) / py["sse"] * 100 if py["sse"] > 0 else 0
        verdict = "✓" if sse_rel < 0.1 else ("~" if sse_rel < 1.0 else "✗")

        alpha_str = f"{py['params']['alpha']:.4f}→{go['params']['alpha']:.4f}"

        print(f"  {name:20s} {py['sse']:14.4f} {go['sse']:14.4f} {sse_rel:9.4f}% {alpha_str:>18s} {verdict:>8s}")

        rows.append({
            "name": name, "sse_rel": sse_rel,
            "py_sse": py["sse"], "go_sse": go["sse"],
            "verdict": verdict,
        })

    # Summary
    passed = sum(1 for r in rows if r["verdict"] == "✓")
    near = sum(1 for r in rows if r["verdict"] == "~")
    failed = sum(1 for r in rows if r["verdict"] == "✗")
    rels = [r["sse_rel"] for r in rows]

    print("-" * 90)
    print(f"  ✓={passed} (Δ<0.1%)  ~={near} (Δ<1%)  ✗={failed}")
    if rels:
        print(f"  Median ΔSSE%: {np.median(rels):.6f}%")
        print(f"  Max ΔSSE%:    {np.max(rels):.6f}%")
        print(f"  Mean ΔSSE%:   {np.mean(rels):.6f}%")
    print(f"  Total datasets: {len(rows)}")
    print("=" * 90)

    # Detailed comparison for the first 3 datasets
    print()
    print("=" * 90)
    print("  DETAILED PARAMETER COMPARISON (first 3 datasets)")
    print("=" * 90)
    for name in sorted(py_results.keys())[:3]:
        py = py_results[name]
        go = go_results.get(name)
        if py.get("error") or go is None:
            continue

        print(f"\n  Dataset: {name}")
        print(f"  {'Param':20s} {'Python':>18s} {'Go':>18s} {'Diff':>18s}")
        print(f"  {'-'*20} {'-'*18} {'-'*18} {'-'*18}")

        for key in ["alpha", "beta", "gamma", "phi"]:
            pv = py["params"].get(key, 0)
            gv = go["params"].get(key, 0)
            if isinstance(pv, float) and not np.isnan(pv):
                print(f"  {key:20s} {pv:18.10f} {gv:18.10f} {abs(pv-gv):18.2e}")

        pv = py["params"]["initial_level"]
        gv = go["params"]["initial_level"]
        print(f"  {'initial_level':20s} {pv:18.6f} {gv:18.6f} {abs(pv-gv):18.2e}")

        pv = py["params"]["initial_trend"]
        gv = go["params"]["initial_trend"]
        if not (isinstance(pv, float) and np.isnan(pv)):
            print(f"  {'initial_trend':20s} {pv:18.6f} {gv:18.6f} {abs(pv-gv):18.2e}")

    return rows


def main():
    parser = argparse.ArgumentParser(description="Validate Go Holt-Winters against Python statsmodels")
    parser.add_argument("--python-only", action="store_true", help="Generate Python reference only")
    parser.add_argument("--compare", type=str, help="Path to Go output JSON for comparison")
    args = parser.parse_args()

    print("Loading datasets...")
    datasets = load_datasets()
    print(f"  {len(datasets)} datasets with seasonal periods\n")

    # Always run Python
    print("Running Python statsmodels...")
    py_results = run_python(datasets)

    # Save Python results
    py_path = Path(__file__).parent / "py_damped.json"
    with open(py_path, "w") as f:
        json.dump(py_results, f, indent=2)
    print(f"\nPython results saved to {py_path}")

    if args.compare:
        print(f"\nLoading Go results from {args.compare}...")
        with open(args.compare) as f:
            go_list = json.load(f)
        go_results = {r["name"]: r for r in go_list}
        compare(py_results, go_results)
    elif args.python_only:
        print("\nDone. Run on Windows to generate Go output:")
        print("  go run scripts/validate_damped.go > go_damped.json")
        print("  python3 scripts/validate_damped.py --compare go_damped.json")


if __name__ == "__main__":
    main()
