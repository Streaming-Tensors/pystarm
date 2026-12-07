'''
pyttb/numpy reference version of svd_gradient_calculations.py, used to validate the pystarm implementation.

Tensors are numpy arrays in "tensor layout": shape (rows, cols, *higher_modes). Singular values S are stored
with shape (k, *higher_modes), i.e. the k x nslices matrix used by pystarm with its columns unflattened.
'''
import numpy as np


def to_slices(X):
    return np.moveaxis(X, (0, 1), (-2, -1))


def from_slices(X):
    return np.moveaxis(X, (-2, -1), (0, 1))


def slicewise_matmul(A, B, transpose_A=False, transpose_B=False):
    '''
    Slicewise product op(A) @ op(B) of two tensors with identical higher modes.
    '''
    A_s = to_slices(A)
    B_s = to_slices(B)
    if transpose_A:
        A_s = np.swapaxes(A_s, -1, -2)
    if transpose_B:
        B_s = np.swapaxes(B_s, -1, -2)
    return from_slices(A_s @ B_s)


def slicewise_svdx(A, k):
    '''
    Truncated slicewise SVD. Returns U (m, k, *h), S (k, *h), VT (k, n, *h).
    '''
    U, S, VT = np.linalg.svd(to_slices(A), full_matrices=False)
    U = from_slices(U[..., :, :k])
    VT = from_slices(VT[..., :k, :])
    S = np.moveaxis(S[..., :k], -1, 0)
    return U, S, VT


def scale_cols(U, S):
    '''
    U * diag(S) slicewise. U is (m, k, *h), S is (k, *h).
    '''
    return U * S[None]


def scale_rows(X, S):
    '''
    diag(S) * X slicewise. X is (k, n, *h), S is (k, *h).
    '''
    return S[:, None] * X


def get_F(S):
    '''
    F[i, j, ...] = 1 / (S[j]^2 - S[i]^2) for i != j, 0 on the diagonal. Shape (k, k, *h).
    '''
    k = S.shape[0]
    s2 = S ** 2
    diff = s2[None, :] - s2[:, None]
    off_diag = ~np.eye(k, dtype=bool).reshape((k, k) + (1,) * (S.ndim - 1))
    off_diag = np.broadcast_to(off_diag, diff.shape)
    F = np.zeros_like(diff)
    np.divide(1.0, diff, out=F, where=off_diag)
    return F


def get_I(n, higher_dims):
    '''
    Identity tensor with n x n identity frontal slices, shape (n, n, *higher_dims).
    '''
    I = np.eye(n).reshape((n, n) + (1,) * len(higher_dims))
    return np.broadcast_to(I, (n, n) + tuple(higher_dims)).copy()


def calc_U_gradient(U, S, VT, dU, k):
    F = get_F(S)
    Utrans_dU = slicewise_matmul(U, dU, transpose_A=True)
    dUtrans_U = slicewise_matmul(dU, U, transpose_A=True)
    U_Utrans = slicewise_matmul(U, U, transpose_B=True)

    pointwise_prod = F * (Utrans_dU - dUtrans_U)
    tmp1 = slicewise_matmul(U, scale_cols(pointwise_prod, S))

    I = get_I(U.shape[0], U.shape[2:])
    dU_Sinv = scale_cols(dU, 1.0 / S)
    tmp2 = slicewise_matmul(I - U_Utrans, dU_Sinv)

    return slicewise_matmul(tmp1 + tmp2, VT)


def calc_S_gradient(U, VT, dS):
    d = np.einsum('ii...->i...', dS)
    return slicewise_matmul(scale_cols(U, d), VT)


def calc_VT_gradient(U, S, VT, dVT, k):
    F = get_F(S)
    VT_dV = slicewise_matmul(VT, dVT, transpose_B=True)
    dVTtrans_V = slicewise_matmul(dVT, VT, transpose_B=True)

    F_hadamard = F * (VT_dV - dVTtrans_V)
    tmp1 = slicewise_matmul(scale_rows(F_hadamard, S), VT)

    X = scale_rows(dVT, 1.0 / S)
    XV = slicewise_matmul(X, VT, transpose_B=True)
    XVVT = slicewise_matmul(XV, VT)
    tmp2 = X - XVVT

    return slicewise_matmul(U, tmp1 + tmp2)
