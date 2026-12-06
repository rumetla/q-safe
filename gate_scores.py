"""Fidelity-gate score distributions (seed 0): clean legit, clean frauds the model misses,
frauds after Q-PGD (eps=0.5) that evade the classifier, and after the adaptive attack."""
import json, numpy as np, qfraud as Q
S = Q.make_split(0)
p, _ = Q.adam_train(Q.init_params(0), S["Xtr"], S["ytr"], epochs=60, seed=0)
filt = Q.FidelityFilter(S["Xref"], K=16, fpr=0.05, shots=1024, seed=0)
Xte, yte = S["Xte"], S["yte"]; F, L = Xte[yte == 1], Xte[yte == 0]
out = {"tau": filt.tau}
zl = Q.scores(p, L); out["legit_passed"] = filt.score(L[zl <= 0]).tolist()
Xp = Q.pgd(p, F, 0.5, steps=40, seed=0); ev = Q.scores(p, Xp) <= 0
out["pgd_evaded"] = filt.score(Xp[ev]).tolist()
best = None
for lam in [0.25, 1.0, 4.0]:
    Xa = Q.adaptive_pgd(p, F, 0.5, filt.protos, lam=lam, seed=1)
    ev_a = Q.scores(p, Xa) <= 0
    caught = ~filt.flag(Xa[ev_a])
    n_pass = int(caught.sum())
    if best is None or n_pass > best[0]: best = (n_pass, Xa[ev_a])
out["adaptive_evaded"] = filt.score(best[1]).tolist()
json.dump(out, open("results/gate_scores_seed0.json", "w"))
print({k: (len(v) if isinstance(v, list) else v) for k, v in out.items()})
