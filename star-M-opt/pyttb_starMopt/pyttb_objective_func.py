import numpy as np
import pyttb as ttb
from pyttb_svd_gradient_calculations import (
    calc_U_gradient, calc_S_gradient, calc_VT_gradient,
    slicewise_matmul, slicewise_svdx, scale_cols,
)


def contract_all_but_one(A, B, mode):
    '''
    Mode-`mode` unfoldings of A and B multiplied as A_(mode) B_(mode)^T. Result is A.shape[mode] x B.shape[mode].
    '''
    A_unf = np.moveaxis(A, mode, 0).reshape(A.shape[mode], -1, order='F')
    B_unf = np.moveaxis(B, mode, 0).reshape(B.shape[mode], -1, order='F')
    return A_unf @ B_unf.T


def low_rank_obj_func(A, Ms, k, doGrad=False):
    '''
    pyttb version of low_rank_obj_func.
    Input:
    - A: pyttb tensor.
    - Ms: python list of numpy matrices. There should be (mode - 2) of them.
    - k: rank to truncate at.
    - doGrad: If False, the returned gradient list is empty.

    Output:
    - f: The current value of the objective function: 0.5 fronorm2(A - Ak)
    - M_grads: Gradient of the objective function for each transformation matrix (numpy matrices).
    '''
    M_grads = []
    mode = 2
    A_hat = A
    for M in Ms:
        A_hat = A_hat.ttm(M, dims=mode)
        mode += 1

    Uk_hat, Sk_hat, Vkt_hat = slicewise_svdx(A_hat.data, k)
    Ak_hat = slicewise_matmul(scale_cols(Uk_hat, Sk_hat), Vkt_hat)
    mode = 2
    Ak = ttb.tensor(Ak_hat)
    for M in Ms:
        Ak = Ak.ttm(M, dims=mode, transpose=True)
        mode += 1

    mode = 2
    R = A - Ak
    f = (R.norm() ** 2) / 2
    if doGrad:
        A_np = A.data
        R_np = R.data
        for M in Ms:
            grd_Ak_wrt_Minv = contract_all_but_one(R_np, Ak_hat, mode)
            grd_Ak_wrt_Akhat = R.ttm(M, dims=mode, transpose=True).data

            grd_Akhat_wrt_B = slicewise_matmul(grd_Ak_wrt_Akhat, Vkt_hat, transpose_B=True)
            grd_Akhat_wrt_VT = slicewise_matmul(scale_cols(Uk_hat, Sk_hat), grd_Ak_wrt_Akhat, transpose_A=True)
            grd_B_wrt_U = scale_cols(grd_Akhat_wrt_B, Sk_hat)
            grd_B_wrt_S = slicewise_matmul(Uk_hat, grd_Akhat_wrt_B, transpose_A=True)

            grd_U = calc_U_gradient(Uk_hat, Sk_hat, Vkt_hat, grd_B_wrt_U, k)
            grd_S = calc_S_gradient(Uk_hat, Vkt_hat, grd_B_wrt_S)
            grd_VT = calc_VT_gradient(Uk_hat, Sk_hat, Vkt_hat, grd_Akhat_wrt_VT, k)
            grd_AkHat = grd_U + grd_S + grd_VT

            grd_Ahat_wrt_M = contract_all_but_one(grd_AkHat, A_np, mode)
            M_grads.append(grd_Ahat_wrt_M + grd_Ak_wrt_Minv)
            mode += 1

    return f, M_grads
