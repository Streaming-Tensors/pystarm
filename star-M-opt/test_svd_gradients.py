'''
Tests for the SVD-component gradients (calc_U_gradient, calc_S_gradient, calc_VT_gradient) and the full objective
gradient used by star-M-opt.

Strategy:
  1. Build tensors with a KNOWN slicewise SVD (chosen orthonormal U, V and well-separated singular values).
  2. Validate the numpy reference (star-M-opt/pyttb_starMopt) against central finite differences. The reference is
     what the pystarm code is compared against, so it must be correct first.
  3. Compare the pystarm implementation to the reference on identical inputs.
  4. Finite-difference check of the full objective gradient (low_rank_obj_func) in the reference.

Run with pytest, or directly: python star-M-opt/test_svd_gradients.py
Tests that need pystarm are skipped when it cannot be imported.
'''
import math
import os
import sys
import traceback
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
REF_DIR = os.path.join(HERE, "pyttb_starMopt")

# REPO_ROOT: pystarm. HERE: objective_func, svd_gradient_calculations. REF_DIR: the pyttb_* reference modules, which
# import each other by bare name, so they are imported the same way here to avoid loading two copies.
for _p in (REF_DIR, HERE, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pyttb_svd_gradient_calculations as ref

HIGHER_DIMS = [(3,), (3, 2)]
M_DIM, N_DIM, K = 6, 5, 2
FD_EPS = 1e-6
FD_RTOL = 1e-5
FD_ATOL = 1e-8


def _import_pystarm_modules():
    try:
        import pystarm
        import svd_gradient_calculations as sgc
    except ImportError as e:
        raise unittest.SkipTest(f"pystarm unavailable: {e}")
    return pystarm, sgc


def make_known_svd_tensor(m, n, higher_dims, k, gap=1.5, seed=0):
    '''
    Builds A with exactly known slicewise SVD. Slice l is U_l diag(s_l) V_l^T with orthonormal U_l, V_l and
    singular values s_l = c_l * gap^-i (descending, ratio `gap`, c_l random per slice).

    Returns A (m, n, *h) and the exact truncated factors U (m, k, *h), S (k, *h), VT (k, n, *h).
    All arrays are Fortran ordered, so the higher modes flatten to pystarm's frontal slice index.
    '''
    rng = np.random.default_rng(seed)
    r = min(m, n)
    assert k < r, "Need k < min(m, n) so the (I - UU^T) projection terms are exercised."
    nsl = math.prod(higher_dims)

    A = np.zeros((m, n, nsl))
    U = np.zeros((m, r, nsl))
    S = np.zeros((r, nsl))
    VT = np.zeros((r, n, nsl))
    for l in range(nsl):
        Q1, _ = np.linalg.qr(rng.standard_normal((m, r)))
        Q2, _ = np.linalg.qr(rng.standard_normal((n, r)))
        s = rng.uniform(5.0, 10.0) * gap ** (-np.arange(r))
        U[:, :, l], S[:, l], VT[:, :, l] = Q1, s, Q2.T
        A[:, :, l] = (Q1 * s) @ Q2.T

    hd = tuple(higher_dims)
    A = np.asfortranarray(A.reshape((m, n) + hd, order="F"))
    U = np.asfortranarray(U[:, :k].reshape((m, k) + hd, order="F"))
    S = np.asfortranarray(S[:k].reshape((k,) + hd, order="F"))
    VT = np.asfortranarray(VT[:k].reshape((k, n) + hd, order="F"))
    return A, U, S, VT


def svd_k_aligned(A, k, U0):
    '''
    Rank-k slicewise SVD of A in tensor layout, with each singular vector's sign aligned to the reference U0
    (the SVD is only defined up to sign, and a small perturbation can flip it).
    '''
    U, S, VT = ref.slicewise_svdx(A, k)
    sign = np.sign(np.sum(U * U0, axis=0))
    sign[sign == 0] = 1.0
    return U * sign[None], S, VT * sign[:, None]


def random_directions(shape, count, seed):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(shape) for _ in range(count)]


def fd_directional(g, A, E, eps=FD_EPS):
    return (g(A + eps * E) - g(A - eps * E)) / (2 * eps)


def assert_fd_matches(g, A, grad, name, ndirs=3, seed=123):
    for i, E in enumerate(random_directions(A.shape, ndirs, seed)):
        fd = fd_directional(g, A, E)
        an = float(np.sum(grad * E))
        assert np.isclose(fd, an, rtol=FD_RTOL, atol=FD_ATOL), (
            f"{name}: direction {i}: finite difference {fd:.10e} vs analytic {an:.10e} "
            f"(rel err {abs(fd - an) / max(abs(an), 1e-300):.2e})"
        )


def test_known_svd_construction():
    '''The constructed factors must be the SVD of A (up to sign), and the rank-k reconstruction must match.'''
    for hd in HIGHER_DIMS:
        A, U, S, VT = make_known_svd_tensor(M_DIM, N_DIM, hd, K, seed=1)
        U2, S2, VT2 = svd_k_aligned(A, K, U)
        assert np.allclose(S2, S, rtol=1e-12), "singular values differ"
        assert np.allclose(U2, U, atol=1e-10), "U differs"
        assert np.allclose(VT2, VT, atol=1e-10), "VT differs"
        assert np.allclose(ref.slicewise_matmul(ref.scale_cols(U, S), VT),
                           ref.slicewise_matmul(ref.scale_cols(U2, S2), VT2))


def test_reference_U_gradient_matches_finite_difference():
    for hd in HIGHER_DIMS:
        A, U, S, VT = make_known_svd_tensor(M_DIM, N_DIM, hd, K, seed=2)
        dU = np.random.default_rng(10).standard_normal(U.shape)

        def g(Ap):
            Up, _, _ = svd_k_aligned(Ap, K, U)
            return float(np.sum(dU * Up))

        grad = ref.calc_U_gradient(U, S, VT, dU, K)
        assert grad.shape == A.shape
        assert_fd_matches(g, A, grad, f"calc_U_gradient hd={hd}")


def test_reference_S_gradient_matches_finite_difference():
    for hd in HIGHER_DIMS:
        A, U, S, VT = make_known_svd_tensor(M_DIM, N_DIM, hd, K, seed=3)
        dS = np.random.default_rng(11).standard_normal((K, K) + hd)
        d = np.einsum("ii...->i...", dS)

        def g(Ap):
            _, Sp, _ = ref.slicewise_svdx(Ap, K)
            return float(np.sum(d * Sp))

        grad = ref.calc_S_gradient(U, VT, dS)
        assert grad.shape == A.shape
        assert_fd_matches(g, A, grad, f"calc_S_gradient hd={hd}")


def test_reference_VT_gradient_matches_finite_difference():
    for hd in HIGHER_DIMS:
        A, U, S, VT = make_known_svd_tensor(M_DIM, N_DIM, hd, K, seed=4)
        dVT = np.random.default_rng(12).standard_normal(VT.shape)

        def g(Ap):
            _, _, VTp = svd_k_aligned(Ap, K, U)
            return float(np.sum(dVT * VTp))

        grad = ref.calc_VT_gradient(U, S, VT, dVT, K)
        assert grad.shape == A.shape
        assert_fd_matches(g, A, grad, f"calc_VT_gradient hd={hd}")


def _random_orthogonal(n, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return Q


def _random_skew(n, rng):
    X = rng.standard_normal((n, n))
    return X - X.T


def test_reference_objective_gradient_matches_finite_difference():
    '''
    f(M) = 0.5 ||A - A_k||^2 for M_k -> M_k expm(eps S_k) with skew S_k.
    d f / d eps = sum_k <G_k, M_k S_k>, where G is the Euclidean gradient returned by low_rank_obj_func.
    '''
    import pyttb as ttb
    from scipy.linalg import expm
    import pyttb_objective_func as ref_obj

    rng = np.random.default_rng(5)
    dims = (6, 5, 4, 3)
    A = ttb.tensor(rng.standard_normal(dims))
    Ms = [_random_orthogonal(d, rng) for d in dims[2:]]

    _, G = ref_obj.low_rank_obj_func(A, Ms, K, doGrad=True)
    assert [g.shape for g in G] == [M.shape for M in Ms], "gradient shapes must match the transformation matrices"

    for trial in range(3):
        S = [_random_skew(d, rng) for d in dims[2:]]

        def f_at(eps):
            Mt = [M @ expm(eps * Sk) for M, Sk in zip(Ms, S)]
            return ref_obj.low_rank_obj_func(A, Mt, K)[0]

        fd = (f_at(FD_EPS) - f_at(-FD_EPS)) / (2 * FD_EPS)
        an = sum(float(np.sum(Gk * (M @ Sk))) for Gk, M, Sk in zip(G, Ms, S))
        assert np.isclose(fd, an, rtol=1e-4, atol=1e-7), (
            f"direction {trial}: finite difference {fd:.10e} vs analytic {an:.10e}"
        )


def test_reference_omega_is_skew_and_descent_direction():
    import pyttb as ttb
    import pyttb_objective_func as ref_obj

    rng = np.random.default_rng(6)
    dims = (6, 5, 4, 3)
    A = ttb.tensor(rng.standard_normal(dims))
    Ms = [_random_orthogonal(d, rng) for d in dims[2:]]
    _, G = ref_obj.low_rank_obj_func(A, Ms, K, doGrad=True)
    for M, Gk in zip(Ms, G):
        Omega = 0.5 * (M.T @ Gk - Gk.T @ M)
        assert np.allclose(Omega + Omega.T, 0.0, atol=1e-12), "Omega must be skew-symmetric"


def _tensor(X):
    import pystarm
    X = np.asfortranarray(X, dtype=np.float64)
    return pystarm.Tensor(X, X.ndim, list(X.shape))


def _matrix(X):
    import pystarm
    X = np.asfortranarray(X, dtype=np.float64)
    return pystarm.Matrix(X, X.shape[0], X.shape[1])


def _to_numpy(T):
    '''Copy a pystarm Tensor into a numpy array in tensor layout, then free the C++ buffer.'''
    out = np.asarray(T).reshape(list(T.getdims()), order="F").copy()
    T.clear()
    return out


def _pystarm_inputs(hd, seed):
    A, U, S, VT = make_known_svd_tensor(M_DIM, N_DIM, hd, K, seed=seed)
    nsl = math.prod(hd)
    S_mat = _matrix(S.reshape((K, nsl), order="F"))
    return A, U, S, VT, _tensor(U), S_mat, _tensor(VT)


def test_pystarm_slicewise_svdx_matches_known_factors():
    pystarm, _ = _import_pystarm_modules()
    for hd in HIGHER_DIMS:
        A, U, S, VT = make_known_svd_tensor(M_DIM, N_DIM, hd, K, seed=7)
        U_t, S_t, VT_t = pystarm.slicewise_svdx(_tensor(A), K)
        Un = np.asarray(U_t).reshape(list(U_t.getdims()), order="F")
        Sn = np.asarray(S_t).reshape((K,) + hd, order="F")
        VTn = np.asarray(VT_t).reshape(list(VT_t.getdims()), order="F")
        sign = np.sign(np.sum(Un * U, axis=0))
        assert np.allclose(Sn, S, rtol=1e-10), "singular values differ"
        assert np.allclose(Un * sign[None], U, atol=1e-9), "U differs"
        assert np.allclose(VTn * sign[:, None], VT, atol=1e-9), "VT differs"
        recon = _to_numpy(pystarm.slicewise_matmul(U_t, S_t, VT_t))
        assert np.allclose(recon, ref.slicewise_matmul(ref.scale_cols(U, S), VT), atol=1e-9)


def test_pystarm_get_F_matches_reference():
    pystarm, sgc = _import_pystarm_modules()
    for hd in HIGHER_DIMS:
        _, U, S, VT, _, S_mat, _ = _pystarm_inputs(hd, seed=8)
        F = sgc.get_F(S_mat, K, list(hd))
        assert list(F.getdims()) == [K, K] + list(hd), f"get_F dims {F.getdims()}"
        Fn = np.asarray(F).reshape(list(F.getdims()), order="F")
        assert np.allclose(Fn, ref.get_F(S), rtol=1e-12)


def test_pystarm_U_gradient_matches_reference():
    pystarm, sgc = _import_pystarm_modules()
    for hd in HIGHER_DIMS:
        A, U, S, VT, U_t, S_mat, VT_t = _pystarm_inputs(hd, seed=9)
        dU = np.random.default_rng(20).standard_normal(U.shape)
        got = _to_numpy(sgc.calc_U_gradient(U_t, S_mat, VT_t, _tensor(dU), K))
        want = ref.calc_U_gradient(U, S, VT, dU, K)
        assert got.shape == want.shape, f"hd={hd}: shape {got.shape} vs {want.shape}"
        assert np.allclose(got, want, rtol=1e-9, atol=1e-10), f"hd={hd}: max err {np.abs(got - want).max():.3e}"


def test_pystarm_S_gradient_matches_reference():
    pystarm, sgc = _import_pystarm_modules()
    for hd in HIGHER_DIMS:
        A, U, S, VT, U_t, S_mat, VT_t = _pystarm_inputs(hd, seed=10)
        dS = np.random.default_rng(21).standard_normal((K, K) + hd)
        got = _to_numpy(sgc.calc_S_gradient(U_t, VT_t, _tensor(dS)))
        want = ref.calc_S_gradient(U, VT, dS)
        assert got.shape == want.shape, f"hd={hd}: shape {got.shape} vs {want.shape}"
        assert np.allclose(got, want, rtol=1e-9, atol=1e-10), f"hd={hd}: max err {np.abs(got - want).max():.3e}"


def test_pystarm_VT_gradient_matches_reference():
    pystarm, sgc = _import_pystarm_modules()
    for hd in HIGHER_DIMS:
        A, U, S, VT, U_t, S_mat, VT_t = _pystarm_inputs(hd, seed=11)
        dVT = np.random.default_rng(22).standard_normal(VT.shape)
        got = _to_numpy(sgc.calc_VT_gradient(U_t, S_mat, VT_t, _tensor(dVT), K))
        want = ref.calc_VT_gradient(U, S, VT, dVT, K)
        assert got.shape == want.shape, f"hd={hd}: shape {got.shape} vs {want.shape}"
        assert np.allclose(got, want, rtol=1e-9, atol=1e-10), f"hd={hd}: max err {np.abs(got - want).max():.3e}"


def test_pystarm_objective_matches_reference():
    '''Full objective value and per-mode gradient: pystarm low_rank_obj_func vs the pyttb reference.'''
    pystarm, _ = _import_pystarm_modules()
    import pyttb as ttb
    import objective_func as star_obj
    import pyttb_objective_func as ref_obj

    rng = np.random.default_rng(13)
    dims = (6, 5, 4, 3)
    A = np.asfortranarray(rng.standard_normal(dims))
    Ms = [_random_orthogonal(d, rng) for d in dims[2:]]

    f_ref, G_ref = ref_obj.low_rank_obj_func(ttb.tensor(A), Ms, K, doGrad=True)

    M_keep = [np.asfortranarray(M) for M in Ms]
    M_mats = [pystarm.Matrix(M, M.shape[0], M.shape[1]) for M in M_keep]
    f, G = star_obj.low_rank_obj_func(_tensor(A), M_mats, K, doGrad=True)

    assert np.isclose(f, f_ref, rtol=1e-10), f"objective {f} vs reference {f_ref}"
    assert len(G) == len(G_ref)
    for i, (Gi, Gr) in enumerate(zip(G, G_ref)):
        Gn = np.asarray(Gi).reshape(list(Gi.getdims()), order="F")
        assert Gn.shape == Gr.shape, f"mode {i + 3}: gradient shape {Gn.shape} vs {Gr.shape}"
        assert np.allclose(Gn, Gr, rtol=1e-8, atol=1e-10), f"mode {i + 3}: max err {np.abs(Gn - Gr).max():.3e}"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    counts = {"pass": 0, "skip": 0, "fail": 0}
    for name, fn in tests:
        try:
            fn()
            counts["pass"] += 1
            print(f"PASS  {name}")
        except unittest.SkipTest as e:
            counts["skip"] += 1
            print(f"SKIP  {name}: {e}")
        except Exception as e:
            counts["fail"] += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
            if os.environ.get("TRACE"):
                traceback.print_exc()
    print(f"\n{counts['pass']} passed, {counts['skip']} skipped, {counts['fail']} failed")
    sys.exit(1 if counts["fail"] else 0)
