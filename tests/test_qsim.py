"""Cross-check the JAX simulator against PennyLane (pure, noisy, SWAP test, parameter-shift)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pennylane as qml
import jax
import jax.numpy as jnp
import qsim

rng = np.random.default_rng(0)
n, L = qsim.N_QUBITS, 3


def pl_circuit(dev, theta, W, p=0.0, g=0.0, noisy=False):
    @qml.qnode(dev)
    def c():
        for q in range(n):
            qml.RY(theta[q], wires=q)
        if noisy:
            for q in range(n):
                qml.DepolarizingChannel(p, wires=q); qml.AmplitudeDamping(g, wires=q)
        for l in range(L):
            for q in range(n):
                qml.Rot(*W[l, q], wires=q)
            for q in range(n):
                qml.CNOT(wires=[q, (q + 1) % n])
            if noisy:
                for q in range(n):
                    qml.DepolarizingChannel(p, wires=q); qml.AmplitudeDamping(g, wires=q)
        return qml.expval(qml.PauliZ(0))
    return c()


def swap_test_p0(theta, ref):
    dev = qml.device("default.qubit", wires=2 * n + 1)

    @qml.qnode(dev)
    def c():
        for q in range(n):
            qml.RY(theta[q], wires=1 + q)
            qml.RY(ref[q], wires=1 + n + q)
        qml.Hadamard(wires=0)
        for q in range(n):
            qml.CSWAP(wires=[0, 1 + q, 1 + n + q])
        qml.Hadamard(wires=0)
        return qml.probs(wires=0)
    return float(c()[0])


def main():
    dq, dm = qml.device("default.qubit", wires=n), qml.device("default.mixed", wires=n)
    worst = {"pure": 0, "noisy": 0, "swap": 0, "shift": 0}
    for _ in range(25):
        theta = rng.uniform(0, np.pi, n)
        W = rng.uniform(-np.pi, np.pi, (L, n, 3))
        a = float(qsim.expval_z0(jnp.array(theta), jnp.array(W)))
        b = float(pl_circuit(dq, theta, W))
        worst["pure"] = max(worst["pure"], abs(a - b))
        p, g = rng.uniform(0, 0.05), rng.uniform(0, 0.05)
        a = float(qsim.expval_z0_noisy(jnp.array(theta), jnp.array(W), p, g))
        b = float(pl_circuit(dm, theta, W, p, g, noisy=True))
        worst["noisy"] = max(worst["noisy"], abs(a - b))
        ref = rng.uniform(0, np.pi, n)
        F = float(qsim.product_fidelity(jnp.array(theta), jnp.array(ref)))
        worst["swap"] = max(worst["swap"], abs(swap_test_p0(theta, ref) - (1 + F) / 2))
        # parameter-shift on the *input* angles equals the autodiff input gradient
        gad = np.array(jax.grad(qsim.expval_z0)(jnp.array(theta), jnp.array(W)))
        gps = np.zeros(n)
        for i in range(n):
            e = np.zeros(n); e[i] = np.pi / 2
            gps[i] = 0.5 * (float(qsim.expval_z0(jnp.array(theta + e), jnp.array(W)))
                            - float(qsim.expval_z0(jnp.array(theta - e), jnp.array(W))))
        worst["shift"] = max(worst["shift"], float(np.max(np.abs(gad - gps))))
    print({k: f"{v:.2e}" for k, v in worst.items()})
    assert all(v < 1e-6 for v in worst.values()), worst
    print("all simulator checks passed")


if __name__ == "__main__":
    main()
