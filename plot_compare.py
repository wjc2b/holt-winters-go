"""
Plot Go Holt-Winters optimizer accuracy vs statsmodels reference.

Reads optimizer_compare.json from Go benchmark, generates comparison charts.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("optimizer_compare.json") as f:
    data = json.load(f)

l_data = [d for d in data if d["model_type"] == "L"]
m_data = [d for d in data if d["model_type"] == "M"]
s_data = [d for d in data if d["model_type"] == "S"]

colors = {"L": "#2ecc71", "M": "#3498db", "S": "#e74c3c"}

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle("Holt-Winters Go Optimizer (Grid Search) vs statsmodels (L-BFGS-B)",
             fontsize=16, fontweight="bold", y=0.98)

# --- Plot 1: SSE Ratio by model type ---
ax = axes[0, 0]
all_ratios = [d["sse_ratio"] for d in data]
labels = [d["name"] for d in data]
type_colors = [colors[d["model_type"]] for d in data]
ax.bar(range(len(all_ratios)), all_ratios, color=type_colors, alpha=0.8)
ax.axhline(y=1.0, color="black", linestyle="--", linewidth=1, label="statsmodels baseline")
ax.set_xticks(range(0, len(labels), 3))
ax.set_xticklabels([labels[i] for i in range(0, len(labels), 3)], rotation=45, ha="right", fontsize=7)
ax.set_ylabel("SSE Ratio (Go/Ref)")
ax.set_title("SSE Ratio by Dataset (closer to 1.0 = better)")
ax.legend(loc="upper right")
ax.set_ylim(0.9, max(all_ratios) * 1.1)

# Add summary stats
l_ratio = np.mean([d["sse_ratio"] for d in l_data])
m_ratio = np.mean([d["sse_ratio"] for d in m_data])
s_ratio = np.mean([d["sse_ratio"] for d in s_data])
ax.text(0.02, 0.95, f"L avg: {l_ratio:.3f}\nM avg: {m_ratio:.3f}\nS avg: {s_ratio:.3f}",
        transform=ax.transAxes, fontsize=9, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

# --- Plot 2: SSE Ratio distribution histogram ---
ax = axes[0, 1]
bins = np.linspace(0.9, max(all_ratios) * 1.05, 30)
ax.hist([d["sse_ratio"] for d in l_data], bins=bins, alpha=0.6, color=colors["L"], label=f"L (n={len(l_data)})")
ax.hist([d["sse_ratio"] for d in m_data], bins=bins, alpha=0.6, color=colors["M"], label=f"M (n={len(m_data)})")
ax.hist([d["sse_ratio"] for d in s_data], bins=bins, alpha=0.6, color=colors["S"], label=f"S (n={len(s_data)})")
ax.axvline(x=1.0, color="black", linestyle="--", linewidth=1.5)
ax.set_xlabel("SSE Ratio (Go/Ref)")
ax.set_ylabel("Count")
ax.set_title("SSE Ratio Distribution by Model Type")
ax.legend()

# --- Plot 3: Alpha comparison ---
ax = axes[0, 2]
for d in l_data:
    ax.scatter(d["ref_alpha"], d["go_alpha"], color=colors["L"], alpha=0.6, s=30)
for d in m_data:
    ax.scatter(d["ref_alpha"], d["go_alpha"], color=colors["M"], alpha=0.6, s=30, marker="s")
for d in s_data:
    ax.scatter(d["ref_alpha"], d["go_alpha"], color=colors["S"], alpha=0.6, s=30, marker="^")
ax.plot([0, 0.6], [0, 0.6], "k--", linewidth=1, label="perfect match")
ax.set_xlabel("statsmodels α")
ax.set_ylabel("Go grid search α")
ax.set_title("Alpha (smoothing_level) Comparison")
ax.legend()
ax.set_xlim(-0.02, 0.6)
ax.set_ylim(-0.02, 0.6)

# --- Plot 4: Fitted values overlay (best L case) ---
ax = axes[1, 0]
# Find best L dataset (lowest SSE ratio)
best_l = min(l_data, key=lambda d: d["sse_ratio"])
ref = json.load(open("reference.json"))
ref_d = ref[best_l["name"]]
fitted_ref = ref_d["fitted_values"]
# We don't have the Go fitted values in the compare JSON,
# but we can approximate: the reference SSE is from statsmodels
# and Go SSE is from grid search.
# For plotting, let's show the reference fitted values with SSE annotation.
n_show = min(50, best_l["nobs"])
x = range(n_show)
ax.plot(x, fitted_ref[:n_show], "b-", linewidth=1.5, alpha=0.7, label="statsmodels fitted")
ax.scatter(x, fitted_ref[:n_show], c="b", s=8, alpha=0.5)
ax.set_xlabel("Time step")
ax.set_ylabel("Value")
ax.set_title(f"Best L: {best_l['name']}\nSSE ratio={best_l['sse_ratio']:.4f}  ref_α={best_l['ref_alpha']:.4f}  go_α={best_l['go_alpha']:.4f}")
ax.legend()

# --- Plot 5: SSE Ratio vs Nobs ---
ax = axes[1, 1]
for d in l_data:
    ax.scatter(d["nobs"], d["sse_ratio"], color=colors["L"], alpha=0.6, s=30)
for d in m_data:
    ax.scatter(d["nobs"], d["sse_ratio"], color=colors["M"], alpha=0.6, s=30, marker="s")
for d in s_data:
    ax.scatter(d["nobs"], d["sse_ratio"], color=colors["S"], alpha=0.6, s=30, marker="^")
ax.axhline(y=1.0, color="black", linestyle="--", linewidth=1)
ax.set_xlabel("Number of Observations (nobs)")
ax.set_ylabel("SSE Ratio (Go/Ref)")
ax.set_title("SSE Ratio vs Data Size")
# Annotate outliers
for d in data:
    if d["sse_ratio"] > 2.5:
        ax.annotate(d["name"], (d["nobs"], d["sse_ratio"]), fontsize=7, alpha=0.8)

# --- Plot 6: Summary bar chart ---
ax = axes[1, 2]
categories = ["L (Simple ES)", "M (Holt Trend)", "S (Holt-Winters)"]
avg_ratios = [l_ratio, m_ratio, s_ratio]
avg_errors = [np.std([d["sse_ratio"] for d in l_data]),
              np.std([d["sse_ratio"] for d in m_data]),
              np.std([d["sse_ratio"] for d in s_data])]
bar_colors = [colors["L"], colors["M"], colors["S"]]
bars = ax.bar(categories, avg_ratios, yerr=avg_errors, color=bar_colors, alpha=0.8,
              capsize=10, error_kw={"linewidth": 1.5})
ax.axhline(y=1.0, color="black", linestyle="--", linewidth=2, label="Ideal (1.0)")
for bar, val in zip(bars, avg_ratios):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
            f"{val:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=12)
ax.set_ylabel("Mean SSE Ratio (Go/Ref)")
ax.set_title("Average Optimizer Performance by Model Type")
ax.legend()

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("optimizer_comparison.png", dpi=150, bbox_inches="tight")
print("Saved optimizer_comparison.png")

# --- Summary statistics ---
print(f"\n=== Summary ===")
print(f"L (Simple ES):  mean SSE ratio = {l_ratio:.4f} ± {avg_errors[0]:.4f}  (n={len(l_data)})")
print(f"M (Holt Trend):  mean SSE ratio = {m_ratio:.4f} ± {avg_errors[1]:.4f}  (n={len(m_data)})")
print(f"S (Holt-Winters): mean SSE ratio = {s_ratio:.4f} ± {avg_errors[2]:.4f}  (n={len(s_data)})")
print(f"Overall:         mean SSE ratio = {np.mean(all_ratios):.4f}")
print(f"\nBest result:  {min(data, key=lambda d: d['sse_ratio'])['name']} (ratio={min(d['sse_ratio'] for d in data):.4f})")
print(f"Worst result: {max(data, key=lambda d: d['sse_ratio'])['name']} (ratio={max(d['sse_ratio'] for d in data):.4f})")
