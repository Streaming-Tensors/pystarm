'''
These are helper functions for calculating SVD gradients in objective_func.py.

You can find the derivations for these gradient calculations in the supplementary materials of 
OPTIMAL MATRIX-MIMETIC TENSOR ALGEBRAS VIA VARIABLE PROJECTION (2025) by Elizabeth Newman and 
Katherine Keegan.
'''
import numpy as np
import pystarm
from pystarm import slicewise_matmul, hadamard_pointwise, tensor_minus_tensor
import itertools as it
import math

def get_F(S, k, higher_dims):
    '''
    Builds the F tensor used in the U and V gradients. F has dimensions (k, k, *higher_dims), i.e. one k x k
    slice for every frontal slice of the original tensor, for any tensor order >= 3.

    Input:
    - S: pystarm Matrix of size k x nslices holding the singular values of every frontal slice.
    - k: Rank of the approximation.
    - higher_dims: Sizes of modes 3 and up (dims[2:] of the tensor), so math.prod(higher_dims) == nslices.

    for slice in F:
        for i, j in slice:
            if i != j:
                slice[i][j] = ((S[j][slice_num] ** 2) - (S[i][slice_num] ** 2)) ** -1
            else:
                slice[i][j] = 0
    '''
    higher_dims = list(higher_dims)
    n_slices = math.prod(higher_dims)
    # S is stored column-major, so each column is the singular values of one slice.
    s2 = np.asarray(S).reshape((k, n_slices), order='F') ** 2

    # diff[i, j, l] = s2[j, l] - s2[i, l]
    diff = s2[None, :, :] - s2[:, None, :]
    F_np = np.zeros((k, k, n_slices), order='F')
    off_diag = ~np.eye(k, dtype=bool)[:, :, None]
    np.divide(1.0, diff, out=F_np, where=off_diag & np.ones((1, 1, n_slices), dtype=bool))

    dims = [k, k] + higher_dims
    F_np = np.asfortranarray(F_np.reshape(dims, order='F'))
    return pystarm.Tensor(F_np, len(dims), dims)

def get_I(dims, n=None):
    '''
    Builds an identity tensor: every frontal slice is the n x n identity matrix.

    Input:
    - dims: Dimensions of the tensor this identity is meant to match (order >= 3).
    - n: Size of each identity slice. Defaults to dims[0]. Pass dims[1] for an identity matching the column mode.

    Output:
    - pystarm Tensor of dimensions (n, n, *dims[2:]).
    '''
    n = dims[0] if n is None else n
    higher_dims = list(dims[2:])
    n_slices = math.prod(higher_dims)

    I_np = np.zeros((n, n, n_slices), order='F')
    idx = np.arange(n)
    I_np[idx, idx, :] = 1.0

    out_dims = [n, n] + higher_dims
    I_np = np.asfortranarray(I_np.reshape(out_dims, order='F'))
    return pystarm.Tensor(I_np, len(out_dims), out_dims)

def calc_U_gradient(U, S, VT, dU, k):
    '''
    MATLAB CODE:
    s      = facewiseDiag(S);
    szS    = [1,k,szA(3:end)];
    s2     = s.^2;
    F      = -s2 + tran(s2);
    UUT = facewise(U,tran(U));
    tmp1 = @(y) facewise(
                    U,
                    facewise(
                        F .* (facewise(tran(U),y) - facewise(tran(y),U)),
                        S
                    )
                );
    tmp2 = @(y) facewise(eye(m) - UUT,y ./ reshape(s,szS));
    Here, it's computing the inverse by doing elementwise division. Maybe I could add an inverse flag to the 
    kernel? Perhaps.
    JacU.AT = @(y) facewise(tmp1(y) + tmp2(y),tran(V));

    Note the .* is elementwise multiplication
    compute_F:
    F is size k x k x nslices
    F[i,j,l] = (S[j, l]**2 - S[i, l]**2)**-1 if i != j else 0
    '''
    F = get_F(S, k, U.getdims()[2:])
    Utrans_dU = slicewise_matmul(U, dU, transpose_A=True, transpose_B=False)
    dUtrans_U = slicewise_matmul(dU, U, transpose_A=True, transpose_B=False)
    U_Utrans = slicewise_matmul(U, U, transpose_A=False, transpose_B=True)
    # Utrans_dU -= dUtrans_U in place; Utrans_dU now holds U^T y - y^T U.
    pystarm.tensor_minus_tensor_(Utrans_dU, dUtrans_U)
    pointwise_prod = hadamard_pointwise(F, Utrans_dU)
    pointwise_prod_S = slicewise_matmul(pointwise_prod, S)

    tmp1 = slicewise_matmul(U, pointwise_prod_S)
    I = get_I(U_Utrans.getdims())
    # I -= U U^T in place. I is a fresh numpy-backed tensor built above, so it is safe to overwrite (but not to clear).
    pystarm.tensor_minus_tensor_(I, U_Utrans)
    I_minus_U_Utrans = I
    dU_Sinv = slicewise_matmul(dU, S, inv_flag=True)
    tmp2 = slicewise_matmul(
        I_minus_U_Utrans,
        dU_Sinv
    )
    # tmp1 += tmp2 in place.
    pystarm.tensor_plus_tensor_(tmp1, tmp2)
    dU = slicewise_matmul(
            tmp1,
            VT
        )

    # Clear all C++ allocated memory.
    for T in (Utrans_dU, dUtrans_U, U_Utrans, pointwise_prod, pointwise_prod_S, tmp1, dU_Sinv, tmp2):
        T.clear()

    return dU

def calc_S_gradient(U, VT, dS):
    '''
    MATLAB CODE:
    facewise(facewise(U,(eye(k) .* y)),tran(V));
    '''
    # This is the same as multiplying elementwise by the identity. We represent as a matrix to save space,
    # and because we already have an operation that does Tensor * diagTensor * Tensor
    S = pystarm.get_slicewise_diagonals(dS)

    grad = pystarm.slicewise_matmul(U, S, VT)
    S.clear()
    return(grad)

def _diag_tensor(S, dims, inv=False):
    '''
    Expands S (k x nslices pystarm matrix of singular values) into a k x k x (higher modes) diagonal tensor.
    If inv is True, the diagonal holds 1 / S instead.
    '''
    k, n_slices = S.getdims()
    s = np.asarray(S).reshape((k, n_slices), order='F')
    if inv:
        s = 1.0 / s
    D = np.zeros((k, k, n_slices), order='F')
    idx = np.arange(k)
    D[idx, idx, :] = s
    tdims = [k, k] + list(dims[2:])
    D = np.asfortranarray(D.reshape(tdims, order='F'))
    return pystarm.Tensor(D, len(tdims), tdims)

def calc_VT_gradient(U, S, VT, dVT, k):
    '''
    MATLAB CODE:
    s      = facewiseDiag(S);
    szS    = [1,k,szA(3:end)];
    s2     = s.^2;
    F      = -s2 + tran(s2);

    tmp1 = @(y) facewise(
                        facewise(
                            S,
                            (F .* (facewise(tran(V),y) - facewise(tran(y),V)))
                        ),
                        tran(V)
                );
    tmp2 = @(y) facewise(
                        tran(y ./ reshape(s,szS)),
                        eye(n) - VVT
                );
    JacV.AT = @(y) facewise(U,tmp1(y) + tmp2(y));
    '''
    
    F = get_F(S, k, VT.getdims()[2:])
    # Here V = VT^T and y = dV = dVT^T. All tensors are k x k x nslices unless noted.
    #  S^-1 is expanded into full diagonal tensors so only Tensor-Tensor slicewise_matmul is needed.
    S_inv_diag = _diag_tensor(S, VT.getdims(), inv=True)

    VT_dV = slicewise_matmul(VT, dVT, transpose_A=False, transpose_B=True)         # V^T y
    dVTtrans_V = slicewise_matmul(dVT, VT, transpose_A=False, transpose_B=True)    # y^T V

    # tmp1 = S * (F .* (V^T y - y^T V)) * V^T.  Result is k x n x nslices.
    # VT_dV -= dVTtrans_V in place; VT_dV now holds V^T y - y^T V.
    pystarm.tensor_minus_tensor_(VT_dV, dVTtrans_V)
    F_hadamard = hadamard_pointwise(F, VT_dV)
    S_F_hadamard = slicewise_matmul(F_hadamard, S, ten_left=False)
    tmp1 = slicewise_matmul(S_F_hadamard, VT)

    # tmp2 = (y ./ s)^T * (I - V V^T) = X - (X V) V^T, where X = S^-1 * dVT (k x n x nslices).
    # Expanding the product avoids having to build an n x n identity tensor.
    X = slicewise_matmul(S_inv_diag, dVT)
    XV = slicewise_matmul(X, VT, transpose_A=False, transpose_B=True)              # k x k
    XVVT = slicewise_matmul(XV, VT)                                                # k x n
    # X -= XVVT in place; X now holds tmp2.
    pystarm.tensor_minus_tensor_(X, XVVT)

    # tmp1 += tmp2 (X) in place; tmp1 now holds tmp1 + tmp2.
    pystarm.tensor_plus_tensor_(tmp1, X)

    # JacV.AT(y) = U * (tmp1 + tmp2).  Result is m x n x nslices.
    VT_grad = slicewise_matmul(U, tmp1)

    # Free only the buffers allocated in C++. numpy-backed tensors (F, S_inv_diag) must not be cleared.
    for T in (VT_dV, dVTtrans_V, F_hadamard, S_F_hadamard, tmp1, X, XV, XVVT):
        T.clear()

    return VT_grad