"""Full experiment grid for one seed. Usage: python run_experiments.py SEED"""
import sys, json, time, os
import numpy as np
import jax.numpy as jnp
import qfraud as Q
import qsim

seed = int(sys.argv[1])
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
EPS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
EPS_TRAIN = 0.3
EPOCHS = 60
t0 = time.time()
R = {"seed": seed}


def log(*a):
    print(f"[seed {seed} | {time.time()-t0:6.0f}s]", *a, flush=True)


S = Q.make_split(seed)
R["features"] = S["features"]; R["mi"] = S["mi"].tolist()
R["eps_to_raw"] = {f: (S["hi"][i] - S["lo"][i]) / np.pi for i, f in enumerate(S["features"])}
Xte, yte = S["Xte"], S["yte"]
Fte, Lte = Xte[yte == 1], Xte[yte == 0]

# ------------------------------------------------------------------ train
models = {}
models["base"], h1 = Q.adam_train(Q.init_params(seed), S["Xtr"], S["ytr"], epochs=EPOCHS, seed=seed)
models["fs"], h2 = Q.adam_train(Q.init_params(seed, True), S["Xtr"], S["ytr"], epochs=EPOCHS, seed=seed)
adv = lambda p, X: Q.pgd(p, X, EPS_TRAIN, steps=7, seed=seed)
models["fs_qat"], h3 = Q.adam_train(Q.init_params(seed, True), S["Xtr"], S["ytr"], epochs=EPOCHS,
                                    seed=seed, adv_fn=adv, adv_mix=0.5)
R["loss_hist"] = {"base": h1, "fs": h2, "fs_qat": h3}
R["readout"] = {k: [float(v) for v in Q.readout(p)] for k, p in models.items()}
log("trained", R["readout"])

R["clean"] = {k: Q.metrics(Q.scores(p, Xte), yte) for k, p in models.items()}
log("clean", {k: round(v["recall"], 3) for k, v in R["clean"].items()})

# ------------------------------------------------------------------ Tier-1 filter
filt = Q.FidelityFilter(S["Xref"], K=16, fpr=0.05, shots=1024, seed=seed)
R["filter_tau"] = filt.tau
for k, p in models.items():
    z = Q.scores(p, Xte)
    flags = (z <= 0) & filt.flag(Xte)
    R["clean"][k + "+filter"] = Q.metrics(z, yte, flags)

# ------------------------------------------------------------------ evasion sweep
def robust_recall(p, Xadv_f, use_filter):
    z = Q.scores(p, Xadv_f)
    det = z > 0
    if use_filter:
        det = det | filt.flag(Xadv_f)
    return float(det.mean())


R["evasion"] = {}
for k, p in models.items():
    z0 = Q.scores(p, Fte)
    det0 = z0 > 0
    a, _ = Q.readout(p)
    rows = []
    for eps in EPS:
        row = {"eps": eps}
        Xp = Q.pgd(p, Fte, eps, steps=40, seed=seed)
        row["pgd_recall"] = robust_recall(p, Xp, False)
        row["pgd_recall_filter"] = robust_recall(p, Xp, True)
        # ASR on frauds that the clean model detected
        row["pgd_asr"] = float((Q.scores(p, Xp[det0]) <= 0).mean())
        row["certified"] = float(Q.certified_radius_ok(z0[det0], float(a), eps).mean())
        if k == "base":
            for name, fn in [("fgsm", lambda: Q.fgsm(p, Fte, eps)),
                             ("mifgsm", lambda: Q.mifgsm(p, Fte, eps, steps=40)),
                             ("random", lambda: Q.random_noise(p, Fte, eps, seed=seed))]:
                Xa = fn()
                row[name + "_asr"] = float((Q.scores(p, Xa[det0]) <= 0).mean())
        # adaptive attacker against the filter: minimise z + lam * soft-min distance to prototypes
        best = None
        for lam in [0.25, 1.0, 4.0]:
            Xad = Q.adaptive_pgd(p, Fte, eps, filt.protos, lam=lam, seed=seed + 1)
            rr = robust_recall(p, Xad, True)
            if best is None or rr < best:
                best = rr
        row["adaptive_recall_filter"] = best
        rows.append(row)
    R["evasion"][k] = rows
    log("evasion", k, [(r["eps"], round(r["pgd_recall"], 2), round(r["pgd_recall_filter"], 2),
                        round(r["adaptive_recall_filter"], 2)) for r in rows])

# ------------------------------------------------------------------ noise (natural + injected)
Lsub = Lte[:1000]
R["noise"] = {}
for k in ["base", "fs", "fs_qat"]:
    p = models[k]
    dep, amp = [], []
    for pd in [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]:
        dep.append({"p": pd, "recall": float((Q.scores(p, Fte, (pd, 0.0)) > 0).mean()),
                    "fpr": float((Q.scores(p, Lsub, (pd, 0.0)) > 0).mean())})
    for g in [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]:
        amp.append({"g": g, "recall": float((Q.scores(p, Fte, (0.0, g)) > 0).mean()),
                    "fpr": float((Q.scores(p, Lsub, (0.0, g)) > 0).mean())})
    R["noise"][k] = {"dep": dep, "amp": amp}
log("noise done")

# interplay: evasion under natural device noise (white-box noisy gradients vs transfer)
p = models["base"]
inter = []
for pd in [0.0, 0.005, 0.01, 0.02]:
    nz = (pd, 0.0)
    z0 = Q.scores(p, Fte, nz); det0 = z0 > 0
    for eps in [0.3, 0.5]:
        Xw = Q.pgd(p, Fte[det0], eps, steps=40, seed=seed, noise=nz)
        Xt = Q.pgd(p, Fte[det0], eps, steps=40, seed=seed)
        inter.append({"p": pd, "eps": eps, "clean_recall": float(det0.mean()),
                      "asr_whitebox": float((Q.scores(p, Xw, nz) <= 0).mean()),
                      "asr_transfer": float((Q.scores(p, Xt, nz) <= 0).mean())})
R["interplay"] = inter
log("interplay done")

# ------------------------------------------------------------------ purity canary (noise-injection detector)
import jax
canary = jnp.full((Q.N,), np.pi / 2)
W = models["fs_qat"]["W"]
purity = jax.jit(lambda pd, g: jnp.real(jnp.trace(qsim.final_rho(canary, W, pd, g) @ qsim.final_rho(canary, W, pd, g))))
rng = np.random.default_rng(seed)
SHOTS, REPS = 1024, 4                         # 4 SWAP-test batches of 1024 shots per check
nominal = 0.002                               # assumed baseline device depolarisation
pur_nom = float(purity(nominal, 0.0))


def est(pur, n):
    p0 = 0.5 * (1 + pur)
    return 2 * rng.binomial(SHOTS * REPS, p0, size=n) / (SHOTS * REPS) - 1


thr = float(np.quantile(est(pur_nom, 20000), 0.01))   # 1% false alarms at nominal noise
can = {"nominal_purity": pur_nom, "threshold": thr, "dep": [], "amp": []}
for pd in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]:
    pu = float(purity(pd, 0.0)); can["dep"].append({"p": pd, "purity": pu, "detect": float((est(pu, 5000) < thr).mean())})
for g in [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]:
    pu = float(purity(nominal, g)); can["amp"].append({"g": g, "purity": pu, "detect": float((est(pu, 5000) < thr).mean())})
R["canary"] = can
log("canary", can["dep"][:3])

# ------------------------------------------------------------------ filter ablation (eps = 0.5, base model)
p = models["base"]
Xp = Q.pgd(p, Fte, 0.5, steps=40, seed=seed)
abl = []
for K in [4, 8, 16, 32]:
    for shots in [256, 1024, 4096]:
        f2 = Q.FidelityFilter(S["Xref"], K=K, fpr=0.05, shots=shots, seed=seed)
        z = Q.scores(p, Xp)
        rec = float(((z > 0) | f2.flag(Xp)).mean())
        zl = Q.scores(p, Lte)
        fpr_total = float(((zl > 0) | ((zl <= 0) & f2.flag(Lte))).mean())
        abl.append({"K": K, "shots": shots, "recall_eps05": rec, "fpr": fpr_total})
R["filter_ablation"] = abl

# per-feature raw change for the attacks (seed reporting)
json.dump(R, open(os.path.join(OUT, f"seed{seed}.json"), "w"), indent=1)
log("done")
