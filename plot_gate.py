"""Draw figs/fig_gate.pdf (the Tier-1 fidelity gate figure in the paper) from results/gate_scores_seed0.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
d = json.load(open(os.path.join(HERE, "results", "gate_scores_seed0.json")))
tau = d["tau"]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": "#888888",
                     "axes.spines.top": False, "axes.spines.right": False})
series = [("legit_passed", "Legitimate, passed by classifier", "#257de0"),
          ("pgd_evaded", "Frauds after Q-PGD that evade the classifier", "#f47230"),
          ("adaptive_evaded", "Frauds after adaptive attack that evade it", "#00b894")]
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for key, label, col in series:
    gap = np.sort(np.maximum(1.0 - np.asarray(d[key]), 1e-3))  # gaps below 1e-3 are drawn at 1e-3
    y = np.arange(1, len(gap) + 1) / len(gap)
    ax.step(np.r_[1e-3, gap], np.r_[0, y], where="post", lw=2, color=col, label=f"{label} (n={len(gap)})")
ax.axvline(1 - tau, ls=":", color="#333333", lw=1)
ax.text(1 - tau, 0.12, r" $1-\tau$", fontsize=8)
ax.set_xscale("log"); ax.set_ylim(-0.03, 1.05)
ax.set_xlabel(r"Fidelity gap $1-\max_k \hat F_k$ (log scale)"); ax.set_ylabel("Cumulative share")
ax.grid(color="#e3e3e3", lw=0.6)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.34), frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_gate.pdf"), bbox_inches="tight"); plt.close(fig)
print("wrote", os.path.join(OUT, "fig_gate.pdf"))
