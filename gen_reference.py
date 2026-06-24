"""
Generate reference output from statsmodels Holt-Winters for Go test validation.

Usage: python3 gen_reference.py
Output: reference.json (one entry per dataset with params, fitted values, SSE, AIC, etc.)
"""
import json
import os
import sys
import warnings
import numpy as np
import pandas as pd

# Suppress statsmodels warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.holtwinters import ExponentialSmoothing

DATASET_DIR = "SMD_DF_ES_HW"

def parse_filename(name):
    """Parse directory name like L_M1008_E10 into (model_type, npoints, extra)."""
    parts = name.split("_")
    model_type = parts[0]  # L, M, S
    npoints = int(parts[1][1:])  # M1008 -> 1008
    extra = int(parts[2][1:]) if len(parts) > 2 else 0  # E10 -> 10
    return model_type, npoints, extra

def model_config(model_type, seasonal_periods=None):
    """Map model type to statsmodels ExponentialSmoothing config."""
    if model_type == "L":
        return {"trend": None, "seasonal": None, "damped_trend": False, "seasonal_periods": None}
    elif model_type == "M":
        # Holt's linear trend (additive), could also be multiplicative
        return {"trend": "add", "seasonal": None, "damped_trend": False, "seasonal_periods": None}
    elif model_type == "S":
        # Holt-Winters with seasonal
        return {"trend": "add", "seasonal": "add", "damped_trend": False, "seasonal_periods": seasonal_periods}
    return {}

def read_tab(filepath):
    """Read .tab file, return values array.

    File format: year<TAB>period<TAB>value (3 columns, no index column).
    """
    df = pd.read_csv(filepath, sep="\t", header=None, names=["year", "period", "value"])
    # Drop trailing empty rows
    df = df.dropna(subset=["value"])
    return df["value"].values.astype(np.float64), df

def main():
    results = {}
    base = DATASET_DIR
    dirs = sorted(os.listdir(base))

    for d in dirs:
        dpath = os.path.join(base, d)
        if not os.path.isdir(dpath):
            continue
        tab_files = [f for f in os.listdir(dpath) if f.endswith(".tab")]
        if not tab_files:
            continue

        model_type, npoints, extra = parse_filename(d)
        filepath = os.path.join(dpath, tab_files[0])
        data, df = read_tab(filepath)

        # Determine seasonal_periods
        if model_type == "S":
            periods = df["period"].unique()
            seasonal_periods = len(periods)
        else:
            seasonal_periods = None

        config = model_config(model_type, seasonal_periods)

        try:
            model = ExponentialSmoothing(
                data,
                trend='add',
                seasonal='add',
                damped_trend=True,
                seasonal_periods=config["seasonal_periods"],
            )
            fit = model.fit(optimized=True)

            # Forecast 4 steps ahead
            h = 4
            fc = fit.forecast(h)

            results[d] = {
                "model_type": model_type,
                "nobs": int(len(data)),
                "config": {
                    "trend": config["trend"],
                    "seasonal": config["seasonal"],
                    "damped_trend": config["damped_trend"],
                    "seasonal_periods": config["seasonal_periods"],
                },
                "params": {
                    "alpha": float(fit.params.get("smoothing_level", np.nan)),
                    "beta": float(fit.params.get("smoothing_trend", np.nan)),
                    "gamma": float(fit.params.get("smoothing_seasonal", np.nan)),
                    "phi": float(fit.params.get("damping_trend", np.nan)),
                    "initial_level": float(fit.params.get("initial_level", np.nan)),
                    "initial_trend": float(fit.params.get("initial_trend", np.nan)),
                    "initial_seasonal": [float(x) for x in fit.params.get("initial_seasons", [])] if fit.params.get("initial_seasons") is not None else [],
                },
                "sse": float(fit.sse),
                "aic": float(fit.aic),
                "aicc": float(fit.aicc),
                "bic": float(fit.bic),
                "fitted_values": fit.fittedvalues.tolist(),
                "forecast": fc.tolist(),
            }
            print(f"OK: {d} (nobs={len(data)}, type={model_type}, periods={seasonal_periods})")
        except Exception as e:
            print(f"FAIL: {d} - {e}", file=sys.stderr)
            results[d] = {"error": str(e)}

    # Replace NaN/Inf with sensible defaults for JSON compatibility
    def sanitize(obj):
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [sanitize(v) for v in obj]
        elif isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return 0.0
        return obj

    # Fix phi: NaN means no damping, use 1.0
    for key in results:
        if "params" in results[key]:
            p = results[key]["params"]
            phi = p.get("phi")
            if isinstance(phi, float) and (np.isnan(phi) or phi == 0.0):
                if not results[key]["config"].get("damped_trend", False):
                    p["phi"] = 1.0

    results = sanitize(results)

    outpath = "reference.json"
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {len(results)} results to {outpath}")

if __name__ == "__main__":
    main()
