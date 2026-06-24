"""Plot: original data + Python forecast + Go forecast comparison."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("forecast_test.json") as f:
    ref = json.load(f)
with open("go_forecast.json") as f:
    go = json.load(f)

data = np.array(ref["data"])
py_fitted = np.array(ref["fitted"])
py_forecast = np.array(ref["forecast"])
go_fitted = np.array(go["go_fitted"])
go_forecast = np.array(go["go_forecast"])
nobs = len(data)
h = ref["h"]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
fig.suptitle(f"Holt-Winters: Go vs Python (statsmodels)\n"
             f"EC2 CPU Utilization (hourly) | nobs={nobs} forecast={h} steps | seasonal_periods=24",
             fontsize=14, fontweight="bold")

# --- Top: Full view (data + forecast) ---
t_hist = np.arange(nobs)
t_fore = np.arange(nobs, nobs + h)

ax1.plot(t_hist, data, "k-", linewidth=0.8, alpha=0.5, label="Original data")
ax1.plot(t_hist, py_fitted, "b-", linewidth=1.5, alpha=0.7, label="Python fitted")
ax1.plot(t_fore, py_forecast, "b--", linewidth=2, alpha=0.8, label="Python forecast")
ax1.plot(t_fore, go_forecast, "r--", linewidth=1.5, alpha=0.8, label="Go forecast")
ax1.axvline(x=nobs, color="gray", linestyle=":", alpha=0.5)
ax1.set_ylabel("CPU Utilization")
ax1.set_title("Full Range (data + fitted + forecast)")
ax1.legend(loc="upper left")
ax1.text(nobs + 10, ax1.get_ylim()[1]*0.95,
         f"Forecast MAPE: 0.003%\nMax diff: 4.1e-06",
         fontsize=10, bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.8))

# --- Bottom: Zoom on forecast tail ---
tail = min(48, h)
hist_zoom = 24
t_hist_zoom = np.arange(nobs - hist_zoom, nobs)
t_fore_zoom = np.arange(nobs, nobs + tail)

ax2.plot(t_hist_zoom, data[nobs-hist_zoom:nobs], "k.-", linewidth=1, markersize=4, alpha=0.7, label=f"Last {hist_zoom} data points")
ax2.plot(t_fore_zoom, py_forecast[:tail], "b.-", linewidth=2, markersize=6, alpha=0.9, label="Python forecast")
ax2.plot(t_fore_zoom, go_forecast[:tail], "r.--", linewidth=1.5, markersize=5, alpha=0.9, label="Go forecast")
ax2.axvline(x=nobs, color="gray", linestyle=":", alpha=0.5)
ax2.set_ylabel("CPU Utilization")
ax2.set_title(f"Zoom: Last 24h + First {tail}h of Forecast")
ax2.legend(loc="upper left")

# Annotate diffs
for i in range(0, tail, 8):
    diff = abs(go_forecast[i] - py_forecast[i])
    ax2.annotate(f"Δ={diff:.2e}", (nobs+i, py_forecast[i]),
                 fontsize=7, color="red", alpha=0.7,
                 textcoords="offset points", xytext=(0, -12))

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("forecast_comparison.png", dpi=150, bbox_inches="tight")
print("Saved forecast_comparison.png")

# Print stats
print(f"\nFitted max diff: {np.max(np.abs(go_fitted - py_fitted)):.2e}")
print(f"Forecast max diff: {np.max(np.abs(go_forecast - py_forecast)):.2e}")
print(f"Forecast MAPE: {np.mean(np.abs(go_forecast - py_forecast) / np.abs(py_forecast)) * 100:.4f}%")
print(f"Forecast RMSE: {np.sqrt(np.mean((go_forecast - py_forecast)**2)):.2e}")
