"""Small exact simulator for the 4-qubit angle-encoded variational classifier.

Pure-state path for training and attacks, density-matrix path for NISQ noise.
Gate conventions follow PennyLane (Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi));
tests/test_qsim.py checks both paths against PennyLane's default.qubit / default.mixed.
"""
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

N_QUBITS = 4
I2 = jnp.eye(2, dtype=jnp.complex128)
X = jnp.array([[0, 1], [1, 0]], dtype=jnp.complex128)
Y = jnp.array([[0, -1j], [1j, 0]], dtype=jnp.complex128)
Z = jnp.array([[1, 0], [0, -1]], dtype=jnp.complex128)


def ry(t):
    c, s = jnp.cos(t / 2), jnp.sin(t / 2)
    return jnp.array([[c, -s], [s, c]], dtype=jnp.complex128)


def rz(t):
    return jnp.array([[jnp.exp(-0.5j * t), 0], [0, jnp.exp(0.5j * t)]], dtype=jnp.complex128)


def rot(phi, theta, omega):
    return rz(omega) @ ry(theta) @ rz(phi)


# ---------------------------------------------------------------- pure states
def _apply1(psi, U, w):
    out = jnp.tensordot(U, psi, axes=([1], [w]))
    return jnp.moveaxis(out, 0, w)


def _cnot(psi, c, t):
    p = jnp.moveaxis(psi, (c, t), (0, 1))
    p = p.at[1].set(p[1, ::-1])
    return jnp.moveaxis(p, (0, 1), (c, t))


def encode(theta):
    """Product state  (x)_i RY(theta_i)|0>  as a (2,)*n tensor."""
    vecs = [jnp.array([jnp.cos(theta[i] / 2), jnp.sin(theta[i] / 2)], dtype=jnp.complex128)
            for i in range(N_QUBITS)]
    psi = vecs[0]
    for v in vecs[1:]:
        psi = jnp.tensordot(psi, v, axes=0)
    return psi


def ansatz_state(psi, W):
    L = W.shape[0]
    for l in range(L):
        for q in range(N_QUBITS):
            psi = _apply1(psi, rot(W[l, q, 0], W[l, q, 1], W[l, q, 2]), q)
        for q in range(N_QUBITS):
            psi = _cnot(psi, q, (q + 1) % N_QUBITS)
    return psi


def expval_z0(theta, W):
    psi = ansatz_state(encode(theta), W)
    prob = jnp.abs(psi) ** 2
    return jnp.sum(prob[0]) - jnp.sum(prob[1])


# ------------------------------------------------------------- mixed states
def _apply1_rho(rho, U, w):
    n = N_QUBITS
    rho = jnp.moveaxis(jnp.tensordot(U, rho, axes=([1], [w])), 0, w)
    rho = jnp.moveaxis(jnp.tensordot(jnp.conj(U), rho, axes=([1], [w + n])), 0, w + n)
    return rho


def _cnot_rho(rho, c, t):
    n = N_QUBITS
    rho = _cnot(rho, c, t)
    rho = _cnot(rho, c + n, t + n)
    return rho


def _channel(rho, kraus, w):
    out = jnp.zeros_like(rho)
    for K in kraus:
        out = out + _apply1_rho(rho, K, w)
    return out


def depolarizing_kraus(p):
    return [jnp.sqrt(1 - p) * I2, jnp.sqrt(p / 3) * X, jnp.sqrt(p / 3) * Y, jnp.sqrt(p / 3) * Z]


def amp_damping_kraus(g):
    K0 = jnp.array([[1, 0], [0, jnp.sqrt(1 - g)]], dtype=jnp.complex128)
    K1 = jnp.array([[0, jnp.sqrt(g)], [0, 0]], dtype=jnp.complex128)
    return [K0, K1]


def _noise_layer(rho, p_dep, g_amp):
    for q in range(N_QUBITS):
        rho = _channel(rho, depolarizing_kraus(p_dep), q)
        rho = _channel(rho, amp_damping_kraus(g_amp), q)
    return rho


def final_rho(theta, W, p_dep, g_amp):
    """Density matrix after encoding + ansatz under the per-layer noise model (d x d)."""
    psi = encode(theta)
    rho = jnp.tensordot(psi, jnp.conj(psi), axes=0)
    rho = _noise_layer(rho, p_dep, g_amp)
    for l in range(W.shape[0]):
        for q in range(N_QUBITS):
            rho = _apply1_rho(rho, rot(W[l, q, 0], W[l, q, 1], W[l, q, 2]), q)
        for q in range(N_QUBITS):
            rho = _cnot_rho(rho, q, (q + 1) % N_QUBITS)
        rho = _noise_layer(rho, p_dep, g_amp)
    d = 2 ** N_QUBITS
    return rho.reshape(d, d)


def expval_z0_noisy(theta, W, p_dep, g_amp):
    """Noise model: after the encoding layer and after every ansatz layer, each qubit
    goes through a depolarizing channel (p_dep) followed by amplitude damping (g_amp)."""
    psi = encode(theta)
    rho = jnp.tensordot(psi, jnp.conj(psi), axes=0)
    rho = _noise_layer(rho, p_dep, g_amp)
    for l in range(W.shape[0]):
        for q in range(N_QUBITS):
            rho = _apply1_rho(rho, rot(W[l, q, 0], W[l, q, 1], W[l, q, 2]), q)
        for q in range(N_QUBITS):
            rho = _cnot_rho(rho, q, (q + 1) % N_QUBITS)
        rho = _noise_layer(rho, p_dep, g_amp)
    d = 2 ** N_QUBITS
    mat = rho.reshape(d, d)
    diag = jnp.real(jnp.diag(mat)).reshape((2,) * N_QUBITS)
    return jnp.sum(diag[0]) - jnp.sum(diag[1])


# ------------------------------------------------------------ fidelity / SWAP
def product_fidelity(theta, ref):
    """|<psi(theta)|psi(ref)>|^2 for RY product states = prod_i cos^2((theta_i - ref_i)/2)."""
    return jnp.prod(jnp.cos((theta - ref) / 2) ** 2)
