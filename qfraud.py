"""Data pipeline, VQC model, attacks and the two-tier defense for the BLG472E paper."""
import os
import numpy as np
import pandas as pd
import jax
import jax.flatten_util
import jax.numpy as jnp
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans

import qsim

jax.config.update("jax_enable_x64", True)
DATA = os.environ.get("QFRAUD_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "creditcard.csv"))
N = qsim.N_QUBITS
LAYERS = 3
PI = np.pi

_df_cache = {}


def load_df():
    if "df" not in _df_cache:
        _df_cache["df"] = pd.read_csv(DATA)
    return _df_cache["df"]


# ---------------------------------------------------------------- data
def make_split(seed, n_test_legit=5000):
    """Balanced training set (all training frauds + equal number of legit), realistic test set.
    70/30 split of the 492 frauds; legit test set is a random sample of unseen legit rows."""
    df = load_df()
    rng = np.random.default_rng(seed)
    feats = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    fraud = df.index[df.Class == 1].to_numpy().copy()
    legit = df.index[df.Class == 0].to_numpy().copy()
    rng.shuffle(fraud); rng.shuffle(legit)
    n_tr_f = int(round(0.7 * len(fraud)))
    tr_f, te_f = fraud[:n_tr_f], fraud[n_tr_f:]
    tr_l = legit[:n_tr_f]
    pool_l = legit[n_tr_f:]
    ref_l = pool_l[:2000]                       # unlabelled-by-attacker legit pool for prototypes/calibration
    te_l = pool_l[2000:2000 + n_test_legit]
    tr = np.concatenate([tr_f, tr_l])
    Xtr_raw, ytr = df.loc[tr, feats].to_numpy(), df.loc[tr, "Class"].to_numpy()
    mi = mutual_info_classif(Xtr_raw, ytr, random_state=seed)
    top = np.argsort(mi)[::-1][:N]
    chosen = [feats[i] for i in top]
    lo = np.percentile(Xtr_raw[:, top], 1, axis=0)
    hi = np.percentile(Xtr_raw[:, top], 99, axis=0)

    def to_angle(idx):
        x = df.loc[idx, chosen].to_numpy()
        return np.clip(PI * (x - lo) / (hi - lo), 0, PI)

    te = np.concatenate([te_f, te_l])
    return dict(
        features=chosen, mi=mi[top], lo=lo, hi=hi,
        Xtr=to_angle(tr), ytr=ytr,
        Xte=to_angle(te), yte=df.loc[te, "Class"].to_numpy(),
        Xref=to_angle(ref_l),
    )


# ---------------------------------------------------------------- model
def init_params(seed, failsafe=False):
    """failsafe=False: free readout z = a<Z0> + b.
    failsafe=True : z = softplus(a') <Z0> + softplus(b'), so a > 0 and b > 0. Both noise
    attractors (<Z0> -> 0 under depolarisation, <Z0> -> +1 under amplitude damping) then give
    z > 0, i.e. 'fraud / send to review' (fail-safe)."""
    k = jax.random.PRNGKey(seed)
    W = jax.random.uniform(k, (LAYERS, N, 3), minval=-0.1, maxval=0.1, dtype=jnp.float64)
    if failsafe:
        return {"W": W, "ar": jnp.array(1.0), "br": jnp.array(0.0)}
    return {"W": W, "a": jnp.array(-3.0), "b": jnp.array(0.0)}


def readout(params):
    if "ar" in params:
        return jax.nn.softplus(params["ar"]) * 3.0, jax.nn.softplus(params["br"])
    return params["a"], params["b"]


def logit(params, theta):
    """Fraud logit z = a * <Z_0> + b; predict fraud iff z > 0."""
    a, b = readout(params)
    return a * qsim.expval_z0(theta, params["W"]) + b


def logit_noisy(params, theta, p_dep, g_amp):
    a, b = readout(params)
    return a * qsim.expval_z0_noisy(theta, params["W"], p_dep, g_amp) + b


batch_logit = jax.jit(jax.vmap(logit, in_axes=(None, 0)))
batch_logit_noisy = jax.jit(jax.vmap(logit_noisy, in_axes=(None, 0, None, None)))


def bce(z, y):
    return jnp.mean(jnp.logaddexp(0.0, z) - y * z)


def _loss(params, X, y):
    return bce(jax.vmap(logit, in_axes=(None, 0))(params, X), y)


_loss_grad = jax.jit(jax.value_and_grad(_loss))


def adam_train(params, X, y, epochs=80, lr=0.05, batch=64, seed=0, adv_fn=None, adv_mix=0.5):
    """Mini-batch Adam. If adv_fn is given (minimax Q-AT), each fraud sample in a batch is
    replaced by its PGD adversarial version with probability adv_mix (inner maximisation)."""
    rng = np.random.default_rng(seed)
    flat, unravel = jax.flatten_util.ravel_pytree(params)
    m = jnp.zeros_like(flat); v = jnp.zeros_like(flat)
    b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
    hist = []
    for ep in range(epochs):
        order = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y[idx]
            if adv_fn is not None:
                params_now = unravel(flat)
                sel = (yb == 1) & (rng.random(len(idx)) < adv_mix)
                if sel.any():
                    Xb = Xb.copy()
                    Xb[sel] = adv_fn(params_now, Xb[sel])
            val, g = _loss_grad(unravel(flat), jnp.array(Xb), jnp.array(yb, dtype=jnp.float64))
            gflat, _ = jax.flatten_util.ravel_pytree(g)
            t += 1
            m = b1 * m + (1 - b1) * gflat
            v = b2 * v + (1 - b2) * gflat ** 2
            flat = flat - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps)
        hist.append(float(_loss(unravel(flat), jnp.array(X), jnp.array(y, dtype=jnp.float64))))
    return unravel(flat), hist


# ---------------------------------------------------------------- attacks
# The attacker wants a fraud transaction (y=1) to be scored legit: minimise the logit z.
_grad_logit = jax.jit(jax.vmap(jax.grad(logit, argnums=1), in_axes=(None, 0)))
_grad_logit_noisy = jax.jit(jax.vmap(jax.grad(logit_noisy, argnums=1), in_axes=(None, 0, None, None)))


def _g(params, X, noise):
    if noise is None:
        return np.array(_grad_logit(params, jnp.array(X)))
    return np.array(_grad_logit_noisy(params, jnp.array(X), *noise))


def fgsm(params, X, eps, noise=None):
    return np.clip(X - eps * np.sign(_g(params, X, noise)), 0, PI)


def pgd(params, X, eps, steps=20, alpha=None, seed=0, noise=None, extra_grad=None):
    """L_inf PGD with random start, projected onto the eps-ball and onto [0, pi]."""
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    rng = np.random.default_rng(seed)
    Xa = np.clip(X + rng.uniform(-eps, eps, X.shape), 0, PI)
    for _ in range(steps):
        g = _g(params, Xa, noise)
        if extra_grad is not None:
            g = g + extra_grad(Xa)
        Xa = Xa - alpha * np.sign(g)
        Xa = np.clip(np.clip(Xa, X - eps, X + eps), 0, PI)
    return Xa


def mifgsm(params, X, eps, steps=20, mu=1.0, noise=None):
    """Momentum iterative FGSM (Q-MIFGSM style, Pan et al. 2026)."""
    alpha = eps / steps
    Xa = X.copy(); gmom = np.zeros_like(X)
    for _ in range(steps):
        g = _g(params, Xa, noise)
        gmom = mu * gmom + g / (np.sum(np.abs(g), axis=1, keepdims=True) + 1e-12)
        Xa = np.clip(np.clip(Xa - alpha * np.sign(gmom), X - eps, X + eps), 0, PI)
    return Xa


def random_noise(params, X, eps, draws=20, seed=0, noise=None):
    """Noise-injection baseline: best of `draws` random sign-corner perturbations."""
    rng = np.random.default_rng(seed)
    best = X.copy(); bestz = np.array(scores(params, X, noise))
    for _ in range(draws):
        Xa = np.clip(X + eps * rng.choice([-1.0, 1.0], X.shape), 0, PI)
        z = np.array(scores(params, Xa, noise))
        upd = z < bestz
        best[upd], bestz[upd] = Xa[upd], z[upd]
    return best


def scores(params, X, noise=None):
    if noise is None:
        return np.array(batch_logit(params, jnp.array(X)))
    return np.array(batch_logit_noisy(params, jnp.array(X), *noise))


# ---------------------------------------------------------------- Tier 1: SWAP fidelity filter
class FidelityFilter:
    """Ancilla SWAP-test filter. Reference states are K prototypes of legit traffic (k-means
    centroids in angle space, encoded with the same RY map). A transaction the classifier scores
    as legit is flagged for review when its best SWAP-test fidelity to any legit prototype falls
    below tau. tau is calibrated on held-out legit traffic so that `fpr` of it is flagged."""

    def __init__(self, Xref, K=16, fpr=0.05, shots=1024, seed=0, p_eff=0.0):
        self.K, self.shots, self.p_eff = K, shots, p_eff
        self.rng = np.random.default_rng(seed)
        half = len(Xref) // 2
        km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Xref[:half])
        self.protos = km.cluster_centers_
        cal = self.score(Xref[half:])
        self.tau = float(np.quantile(cal, fpr))

    def exact_fidelity(self, X):
        d = X[:, None, :] - self.protos[None, :, :]
        return np.prod(np.cos(d / 2) ** 2, axis=2)          # (n, K)

    def score(self, X):
        """Shot-based SWAP-test estimate: P(ancilla=0) = (1 + c*F)/2, F_hat = 2*P0_hat - 1.
        c = (1 - p_eff) models global depolarisation of the test circuit."""
        F = self.exact_fidelity(X)
        p0 = 0.5 * (1 + (1 - self.p_eff) * F)
        if self.shots:
            p0 = self.rng.binomial(self.shots, p0) / self.shots
        return (2 * p0 - 1).max(axis=1)

    def flag(self, X):
        return self.score(X) < self.tau


def soft_fid_grad(protos, temp=0.02):
    """Gradient (w.r.t. theta) of -T*logsumexp(log F_k / T): pushes toward the nearest prototype.
    Used by the adaptive attacker, who knows the filter and its prototypes (worst case)."""
    def f(theta):
        logF = jnp.sum(jnp.log(jnp.cos((theta[None, :] - protos) / 2) ** 2 + 1e-12), axis=1)
        return -temp * jax.scipy.special.logsumexp(logF / temp)
    g = jax.jit(jax.vmap(jax.grad(f)))
    return lambda X: np.array(g(jnp.array(X)))


# ---------------------------------------------------------------- certified margin
def certified_radius_ok(z, a, eps, n=N):
    """Proposition 1: for RY product encoding, ||delta||_inf <= eps implies
    |<Z>(theta) - <Z>(theta+delta)| <= 2*sqrt(1 - cos^{2n}(eps/2)). The decision cannot flip
    when |z| > |a| * that bound."""
    bound = 2 * np.sqrt(1 - np.cos(eps / 2) ** (2 * n))
    return np.abs(z) > np.abs(a) * bound


def metrics(z, y, flags=None):
    pred = (z > 0).astype(int)
    if flags is not None:
        pred = np.maximum(pred, flags.astype(int))
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    rec = tp / max(tp + fn, 1); fpr = fp / max(fp + tn, 1)
    return dict(recall=rec, fpr=fpr, bal_acc=0.5 * (rec + 1 - fpr),
                precision=tp / max(tp + fp, 1), auc=float(roc_auc_score(y, z)))


def adaptive_pgd(params, X, eps, protos, lam=1.0, kappa=0.5, steps=80, seed=0, temp=0.02):
    """Filter-aware attack (attacker knows the prototypes and tau). Objective:
    max(z + kappa, 0) - lam * T*logsumexp(log F_k / T). Once the logit is below -kappa only the
    fidelity term drives the update, pulling the sample toward the nearest legit prototype."""
    fg = soft_fid_grad(jnp.array(protos), temp)
    rng = np.random.default_rng(seed)
    alpha = 2.5 * eps / steps
    Xa = np.clip(X + rng.uniform(-eps, eps, X.shape), 0, PI)
    best = Xa.copy(); best_obj = np.full(len(X), np.inf)
    for _ in range(steps):
        z = scores(params, Xa)
        gz = _g(params, Xa, None) * (z > -kappa)[:, None]
        g = gz + lam * fg(Xa)
        Xa = np.clip(np.clip(Xa - alpha * np.sign(g), X - eps, X + eps), 0, PI)
        F = np.prod(np.cos((Xa[:, None, :] - protos[None]) / 2) ** 2, axis=2).max(axis=1)
        obj = np.where(scores(params, Xa) <= 0, -F, np.inf)
        upd = obj < best_obj
        best[upd], best_obj[upd] = Xa[upd], obj[upd]
    keep = np.isinf(best_obj)
    best[keep] = Xa[keep]
    return best
