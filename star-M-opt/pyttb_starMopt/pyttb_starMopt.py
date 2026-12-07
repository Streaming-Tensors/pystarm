'''
pyttb/numpy reference implementation of star-M-opt.py. Runs the same Riemannian gradient descent loop as the pystarm
version so the two can be compared on identical inputs (use the same --seed, dims and k).
'''
import sys, os, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pyttb as ttb
import argparse

from pyttb_objective_func import low_rank_obj_func
from pyttb_linesearch import armijo_linesearch

def calc_omega(M, G):
    '''
    Compute Omega = (M^T * G - G^T * M) / 2
    '''
    return 0.5 * (M.T @ G - G.T @ M)


def riemannian_gradient_descent(A_ttb, M_0, max_iter=100, k=1):
    '''
    Performs riemannian gradient descent to optimize transformation matrices.
    Input:
    - A_ttb: pyttb tensor of order >= 3. This is your raw data.
    - M_0: Initial orthogonal transformation matrices. Python list of numpy matrices.
    - max_iter: Number of gradient descent iterations. Defaults to 100.
    - k: Rank approximation for A. Defaults to 1.

    Output:
    - M_opt: Optimal transformation matrices for A. Python list of numpy matrices.
    '''
    M = M_0
    alpha = 1.0

    for i in range(max_iter):
        M_old = M
        f, G = low_rank_obj_func(A_ttb, M_old, k, doGrad=True)
        print(f"ITERATION #{i}, CURRENT ERROR = {f}")
        Omega = [calc_omega(matrix, grad) for matrix, grad in zip(M_old, G)]
        M, mu, new_alpha, flag = armijo_linesearch(A_ttb, M_old, k, Omega, f, alpha=alpha)
        alpha = new_alpha

    original_error, _ = low_rank_obj_func(A_ttb, M_0, k)
    new_error, _ = low_rank_obj_func(A_ttb, M, k)

    print(f"ERROR BEFORE OPTIMIZATION: {original_error}\nERROR AFTER OPTIMIZATION: {new_error}")
    return M


def optimize_transformation_matrix_pyttb(A: np.ndarray, M_0, max_iter=100, k=1):
    '''
    Runs a full optimization of M. Also does sanity checks on all of the inputs.
    Inputs:
    - A: numpy array/tensor. This is the data you want the transformation matrices to be optimized to.
    - M_0: A python list of numpy matrices. These are your initial transformation matrices.
    - max_iter: Default is 100. This is the number of gradient descent iterations you want to run.
    - k: Default is 1. The rank you want to approximate at.
    '''
    mode = A.ndim
    assert mode >= 3, "A must be a tensor! i.e A.ndim >= 3."
    assert len(M_0) == mode - 2, f"M_0 must be a python array of mode-2 transformation matrices. len(M_0) = {len(M_0)}, mode-2 = {mode - 2}"

    dims = A.shape
    for m in range(2, mode):
        assert dims[m] == M_0[m-2].shape[0]
        assert np.allclose(np.dot(M_0[m-2], M_0[m-2].T), np.identity(len(M_0[m-2]))), f"All M's must be orthogonal matrices. M[{m-2}] violates this."

    A_ttb = ttb.tensor(A)
    return riemannian_gradient_descent(A_ttb, M_0, max_iter, k)


def initialize_vars(dims: tuple, seed=None):
    '''
    Sets up the initial tensor and transformation matrices.
    Input:
    - dims: Dimensions of the starting tensor.
    - seed: Optional seed for the random starting tensor.

    Output:
    - A: Starting tensor, numpy array, with shape of `dims`
    - M: Python list of length mode-2 with identity transformation matrices.
    '''
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    A = rng.random(dims)

    M = [np.identity(dim) for dim in dims[2:]]
    return A, M


def parse_arguments():
    '''
    Parse user supplied command line arguments and return their values.
    '''
    parser = argparse.ArgumentParser(description="pyttb reference implementation of star-M-opt for rank-k approximation of higher-order tensors.")

    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[20, 20, 20, 20], help="Dimensions of randomly-generated starting tensor, e.g. -d 5 4 3 2. Default = 20 20 20 20")
    parser.add_argument("-M", "--M", default="I", help="Starting transformation matrix. Default = 'I' ")
    parser.add_argument("-n", "--num_iter", type=int, default=10, help="Number of gradient descent iterations.")
    parser.add_argument("-k", "--k", type=int, default=1, help="Rank to approximate original tensor at.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the random starting tensor.")
    parser.add_argument("--output_path", type=str, default="M-opt-pyttb", help="Path prefix for output files. Each optimal M is stored as <prefix>_mode<m>.csv.")

    args = parser.parse_args()

    print(f"Dims: {tuple(args.dims)}")
    print(f"Starting matrix: {args.M}")
    print(f"Num iter = {args.num_iter}")
    print(f"k = {args.k}")
    print(f"Seed = {args.seed}")
    print(f"Output path = {args.output_path}")

    return tuple(args.dims), args.M, args.num_iter, args.k, args.seed, args.output_path


if __name__ == "__main__":
    dims, M_0, num_iter, k, seed, output_path = parse_arguments()
    A, M = initialize_vars(dims, seed)
    M_opt = optimize_transformation_matrix_pyttb(A, M, max_iter=num_iter, k=k)
    for i, matrix in enumerate(M_opt):
        np.savetxt(f"{output_path}_mode{i + 3}.csv", matrix, delimiter=",")
