"""Aggregate the 5 seeds into tables (LaTeX snippets + JSON) and figures for the paper."""
import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "results", "seed*.json")))]
print("seeds:", [r["seed"] for r in runs])
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, GRID = "#333333", "#e3e3e3"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": "#888888",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 2, "lines.markersize": 5})


def ms(vals):
    a = np.array(vals, dtype=float)
    return a.mean(axis=0), a.std(axis=0)


S = {}
# ---------------------------------------------------------------- clean table
clean = {}
for k in ["base", "fs", "fs_qat", "base+filter", "fs_qat+filter"]:
    clean[k] = {m: ms([r["clean"][k][m] for r in runs]) for m in ["recall", "fpr", "bal_acc", "auc", "precision"]}
S["clean"] = {k: {m: [float(v[0]), float(v[1])] for m, v in d.items()} for k, d in clean.items()}
S["features"] = [r["features"] for r in runs]
S["readout"] = [r["readout"] for r in runs]
S["eps_to_raw_seed0"] = runs[0]["eps_to_raw"]
S["tau"] = [r["filter_tau"] for r in runs]

# ---------------------------------------------------------------- evasion
eps = [row["eps"] for row in runs[0]["evasion"]["base"]]
ev = {}
for k in ["base", "fs", "fs_qat"]:
    ev[k] = {}
    for key in runs[0]["evasion"][k][0]:
        if key == "eps":
            continue
        ev[k][key] = ms([[row[key] for row in r["evasion"][k]] for r in runs])
S["evasion"] = {k: {key: [v[0].tolist(), v[1].tolist()] for key, v in d.items()} for k, d in ev.items()}
S["eps"] = eps

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
for i, (key, lab) in enumerate([("pgd_asr", "Q-PGD"), ("mifgsm_asr", "Q-MIFGSM"),
                                ("fgsm_asr", "Q-FGSM"), ("random_asr", "Random sign noise")]):
    m, s = ev["base"][key]
    ax[0].plot(eps, m, marker="o", color=C[i], label=lab)
    ax[0].fill_between(eps, m - s, m + s, color=C[i], alpha=0.12, linewidth=0)
m, s = ev["base"]["certified"]
ax[0].plot(eps, 1 - m, color="#666666", linestyle="--")
ax[0].text(0.99, 0.93, "uncertified share\n(upper bound on ASR)", fontsize=7, color="#555555", ha="right", va="top")
ax[0].axvline(0.1, color="#999999", linewidth=1, linestyle=":")
ax[0].set_xlabel(r"Perturbation budget $\epsilon$ (rad, $\ell_\infty$)")
ax[0].set_ylabel("Attack success rate")
ax[0].set_ylim(0, 1.0); ax[0].grid(axis="y", color=GRID, linewidth=0.6)
ax[0].legend(fontsize=7, loc="upper left")
ax[0].set_title("(a) Evasion of the baseline VQC", fontsize=9)
rows = [("base", "pgd_recall", "Baseline", C[0], "-"),
        ("base", "pgd_recall_filter", "Baseline + fidelity gate (non-adaptive)", C[1], "-"),
        ("base", "adaptive_recall_filter", "Baseline + fidelity gate (adaptive)", C[1], "--"),
        ("fs_qat", "pgd_recall", "Fail-safe + Q-AT", C[2], "-"),
        ("fs_qat", "adaptive_recall_filter", "Full Q-SAFE (adaptive)", C[3], "--")]
for k, key, lab, col, ls in rows:
    m, s = ev[k][key]
    ax[1].plot(eps, m, marker="o", color=col, linestyle=ls, label=lab)
ax[1].set_xlabel(r"Perturbation budget $\epsilon$ (rad, $\ell_\infty$)")
ax[1].set_ylabel("Fraud recall under attack")
ax[1].set_ylim(0.3, 1.02); ax[1].grid(axis="y", color=GRID, linewidth=0.6)
ax[1].legend(fontsize=6.5, loc="lower left")
ax[1].set_title("(b) Recall of attacked frauds", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_evasion.pdf")); plt.close(fig)

# ---------------------------------------------------------------- noise
noise = {}
for k in ["base", "fs", "fs_qat"]:
    noise[k] = {}
    for ch, key in [("dep", "p"), ("amp", "g")]:
        xs = [d[key] for d in runs[0]["noise"][k][ch]]
        rec = ms([[d["recall"] for d in r["noise"][k][ch]] for r in runs])
        fpr = ms([[d["fpr"] for d in r["noise"][k][ch]] for r in runs])
        noise[k][ch] = (xs, rec, fpr)
S["noise"] = {k: {ch: {"x": v[0], "recall": [v[1][0].tolist(), v[1][1].tolist()],
                       "fpr": [v[2][0].tolist(), v[2][1].tolist()]} for ch, v in d.items()} for k, d in noise.items()}
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
for j, (ch, name, xl) in enumerate([("dep", "(a) Depolarising injection", r"Depolarising probability $p$ per layer"),
                                    ("amp", "(b) Amplitude-damping injection", r"Damping rate $\gamma$ per layer")]):
    for k, lab, col in [("base", "Baseline", C[0]), ("fs", "Fail-safe readout", C[2])]:
        xs, rec, fpr = noise[k][ch]
        ax[j].plot(xs, rec[0], marker="o", color=col, label=f"{lab}: fraud recall")
        ax[j].plot(xs, fpr[0], marker="s", color=col, linestyle="--", label=f"{lab}: legit FPR")
    ax[j].set_xlabel(xl); ax[j].set_ylim(-0.03, 1.03); ax[j].grid(axis="y", color=GRID, linewidth=0.6)
    ax[j].set_title(name, fontsize=9)
ax[0].set_ylabel("Rate")
ax[0].legend(fontsize=6.5, loc=(0.36, 0.28))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_noise.pdf")); plt.close(fig)

# ---------------------------------------------------------------- interplay, canary, ablation
inter = {}
for i, row in enumerate(runs[0]["interplay"]):
    key = (row["p"], row["eps"])
    vals = [r["interplay"][i] for r in runs]
    inter[key] = {m: ms([v[m] for v in vals]) for m in ["clean_recall", "asr_whitebox", "asr_transfer"]}
S["interplay"] = [{"p": k[0], "eps": k[1], **{m: [float(v[0]), float(v[1])] for m, v in d.items()}} for k, d in inter.items()]
can = {"dep": [], "amp": []}
for ch, key in [("dep", "p"), ("amp", "g")]:
    for i, row in enumerate(runs[0]["canary"][ch]):
        pur = ms([r["canary"][ch][i]["purity"] for r in runs]); det = ms([r["canary"][ch][i]["detect"] for r in runs])
        can[ch].append({key: row[key], "purity": [float(pur[0]), float(pur[1])], "detect": [float(det[0]), float(det[1])]})
can["nominal_purity"] = float(np.mean([r["canary"]["nominal_purity"] for r in runs]))
can["threshold"] = float(np.mean([r["canary"]["threshold"] for r in runs]))
S["canary"] = can
abl = []
for i, row in enumerate(runs[0]["filter_ablation"]):
    rec = ms([r["filter_ablation"][i]["recall_eps05"] for r in runs]); fpr = ms([r["filter_ablation"][i]["fpr"] for r in runs])
    abl.append({"K": row["K"], "shots": row["shots"], "recall": [float(rec[0]), float(rec[1])], "fpr": [float(fpr[0]), float(fpr[1])]})
S["ablation"] = abl
json.dump(S, open(os.path.join(HERE, "results", "summary.json"), "w"), indent=1)
print(json.dumps({k: S[k] for k in ["clean", "interplay"]}, indent=0)[:3000])
