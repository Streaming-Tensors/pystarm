import numpy as np
from scipy.linalg import expm
from pyttb_objective_func import low_rank_obj_func


def _fro_sq(X):
    return float(np.sum(X * X))


def armijo_linesearch(A, M, k, Omega, f0, obj_func=low_rank_obj_func, alpha=1.0, beta=0.5, gamma=1e-4, max_iter=20, alpha_tol=1e-12):
    '''
    pyttb/numpy version of armijo_linesearch. Armijo backtracking on the Stiefel manifold, one matrix per mode >= 3.
    Input:
    - A: pyttb tensor.
    - M: Python list of current orthogonal numpy matrices (mode - 2 of them).
    - k: rank to approximate at.
    - Omega: Python list of skew-symmetric numpy matrices, same length as M.
    - f0: Objective value at M.
    - obj_func: Callable (A, Ms, k) -> (f, grads).
    - alpha: Initial step size.
    - beta: Backtracking factor.
    - gamma: Armijo sufficient decrease constant.
    - max_iter: Max number of backtracking iterations.
    - alpha_tol: Smallest allowed step size.

    Output:
    - M_new: Updated list of numpy matrices (M unchanged if no step was accepted).
    - mu: Accepted step size.
    - next_alpha: Suggested initial step size for the next call.
    - flag: 1 = success, -1 = max_iter reached, -2 = step size below alpha_tol.
    '''
    tau = -sum(_fro_sq(W) for W in Omega)
    if tau >= 0:
        return M, 0.0, alpha, -2

    mu = alpha
    flag = -1
    M_new = M
    it = 1
    while it <= max_iter:
        M_trial = [M_k @ expm(-mu * W_k) for M_k, W_k in zip(M, Omega)]

        ft, _ = obj_func(A, M_trial, k)

        if ft < f0 + mu * gamma * tau:
            M_new = M_trial
            flag = 1
            break

        mu = beta * mu
        it += 1
        if mu < alpha_tol:
            flag = -2
            break

    next_alpha = 2 * mu if it == 1 else mu
    return M_new, mu, next_alpha, flag
