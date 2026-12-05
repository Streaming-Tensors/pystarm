import numpy as np
import pystarm
from objective_func import low_rank_obj_func


def _fro_sq(X):
    # Squared Frobenius norm of a pystarm matrix. The buffer protocol exposes it as a flat 1D array,
    # so the dot product of the buffer with itself is the sum of squared entries.
    v = np.asarray(X)
    return float(v @ v)


def armijo_linesearch(A, M, k, Omega, f0, obj_func=low_rank_obj_func, alpha=1.0, beta=0.5, gamma=1e-4, max_iter=20, alpha_tol=1e-12):
    '''
    Armijo backtracking linesearch on the Stiefel (orthogonal) manifold, one transformation matrix per mode >= 3.
    Input:
    - A: input tensor.
    - obj_func: Callable taking a python list of pystarm matrices and returning the objective value (float).
    - M: Python list of current orthogonal pystarm matrices (mode - 2 of them).
    - k: rank to approximate at. 
    - Omega: Python list of skew-symmetric search direction pystarm matrices, same length as M.
    - f0: Objective value at M.
    - alpha: Initial step size.
    - beta: Backtracking factor.
    - gamma: Armijo sufficient decrease constant.
    - max_iter: Max number of backtracking iterations.
    - alpha_tol: Smallest allowed step size.

    Output:
    - M_new: Updated list of pystarm matrices (M unchanged if no step was accepted).
    - mu: Accepted step size.
    - next_alpha: Suggested initial step size for the next call.
    - flag: 1 = success, -1 = max_iter reached, -2 = step size below alpha_tol.
    '''
    # tau is the directional derivative along Omega, summed over every mode's matrix.
    # It is -||Omega||_F^2 in total, so it must be negative for Omega to be a descent direction.
    tau = -sum(_fro_sq(W) for W in Omega)
    if tau >= 0:
        # Not a descent direction. No step is taken.
        return M, 0.0, alpha, -2

    mu = alpha
    flag = -1
    M_new = M
    it = 1
    while it <= max_iter:
        # Take a trial step on the manifold for every mode: M_k <- M_k * expm(mu * Omega_k).
        # Since Omega_k is skew-symmetric, expm(mu * Omega_k) is orthogonal, so M_trial stays orthogonal.
        
        M_trial = []
        for M_k, W_k in zip(M, Omega):
            scaled = pystarm.matrix_times_scalar(W_k, -mu)
            E = pystarm.matrix_exponential(scaled)
            M_trial.append(pystarm.matmul(M_k, E))
            # The intermediates are not needed after the product, so free their buffers.
            scaled.clear()
            E.clear()

        # Evaluate the objective at the trial point (all modes at once).
        ft, _ = obj_func(A, M_trial, k)
        
        # Armijo sufficient decrease condition. Since tau < 0, the right-hand side is below f0.
        if ft < f0 + mu * gamma * tau:
            M_new = M_trial
            flag = 1
            break

        # Step rejected: free the trial matrices and shrink the step size.
        for X in M_trial:
            X.clear()
        mu = beta * mu
        it += 1
        if mu < alpha_tol:
            # Step size has collapsed; give up.
            flag = -2
            break

    # Step size warm start for the next call: if the very first step was accepted, try a larger one next time.
    next_alpha = 2 * mu if it == 1 else mu
    return M_new, mu, next_alpha, flag
