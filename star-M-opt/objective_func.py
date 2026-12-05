import numpy as np
from svd_gradient_calculations import calc_U_gradient, calc_S_gradient, calc_VT_gradient
import pystarm

# def tensor_times_matrix(A, M, inv_flag=False):
#     '''
#     Performs a tensor-times-matrix (TTM) operation for modes >= 3.
#     Input:
#     - A: pystarm tensor
#     - M: python list of pystarm matrices.

#     Returns:
#     - A_hat: A moved into the transform domain.
#     '''
#     # Move A and B into transform domain
#     current_mode = 2 # start with mode 3-1=2
#     A_hat = pystarm.ttm(A, M[0], current_mode) # Args: tensor, matrix, mode (index 0, so if you put 1 it will be mode 1+1=2)
#     # For higher orders (>= 4), move those modes into transform domain. 
#     if len(A.getdims()) > 3:
#         for matrix in M[1:]:
#             current_mode += 1
#             # Move A into the transform domain for the current mode.
#             A_hat = pystarm.ttm(A_hat, matrix, current_mode) # Args: tensor, matrix, mode (index 0, so if you put 1 it will be mode 1+1=2)
    
#     return A_hat

def low_rank_obj_func(A, Ms, k, doGrad=False):
    '''
    Calculates the gradient of the star-M SVD. 
    Input:
    - A: Pystarm tensor.
    - M: python list of pystarm matrices. There should be (mode - 2) M's.
    So, if you have a tensor of mode 5, you will need a python array with 3 pystarm Matrices.
    - k: rank to truncate at.
    - doGrad: Decide whether or not to compute gradients for each of the transformation matrices. If False the function will return the objective 
    function value and an empty list.

    Output: 
    - f: The current value of the objective function: 0.5 fronorm2(A - Ak) 
    - M_grad: Gradient of the objective function for each transformation matrix.
    '''
    # TODO: Add some assert statements, like making sure 
    # Since we have to redo these calculations a lot, will we need to clear all of the tensors used here?
    # Forward pass
    M_grads= []
    mode = 2 # It's 2 because the modes are index 0. We are really starting with mode 3.
    A_hat = A
    for M in Ms:
        A_hat = pystarm.ttm(A_hat, M, mode)
        mode +=1

    Uk_hat, Sk_hat, Vkt_hat = pystarm.slicewise_svdx(A_hat, k)
    Ak_hat = pystarm.slicewise_matmul(Uk_hat, Sk_hat, Vkt_hat)
    mode = 2
    Ak = Ak_hat
    for M in Ms:
        print(f"CHECKING TTM DIMS LINE 57. Ak dims = {Ak.getdims()}, M dims = {M.getdims()}")
        Ak = pystarm.ttm(Ak, M, mode, M_transpose=True) 
        mode += 1

    mode = 2
    R = pystarm.tensor_minus_tensor(A, Ak)
    f = (R.norm() ** 2) / 2
    if doGrad:
        for M in Ms:
            # Backwards pass
            # Step 4
            grd_Ak_wrt_Minv = pystarm.tensor_contract_all_but_one(R, Ak_hat, k, naive=False)
            print(f"CHECKING TTM DIMS LINE 68. R dims = {R.getdims()}, M dims = {M.getdims()}")
            grd_Ak_wrt_Akhat = pystarm.ttm(R, M, mode, M_transpose=True)
            # Step 3

            # Here, we need to represent Ak_hat as two different products: B = U * S, Ak_hat = B * VT
            grd_Akhat_wrt_B = pystarm.slicewise_matmul(grd_Ak_wrt_Akhat, Vkt_hat, transpose_A=False, transpose_B=True)
            grd_Akhat_wrt_VT = pystarm.slicewise_matmul(pystarm.slicewise_matmul(Uk_hat, Sk_hat), grd_Ak_wrt_Akhat, transpose_A=True, transpose_B=False)
            # I guess this doesn't really need a transpose now, does it. S is diagonal. 
            grd_B_wrt_U = pystarm.slicewise_matmul(grd_Akhat_wrt_B, Sk_hat)
            grd_B_wrt_S = pystarm.slicewise_matmul(Uk_hat, grd_Akhat_wrt_B, transpose_A=True, transpose_B=False)
            print(grd_B_wrt_S.getdims())
            print("Step three finished. Computing gradients....")
            # Step 2
            grd_U = calc_U_gradient(Uk_hat, Sk_hat, Vkt_hat, grd_B_wrt_U, k)
            print("Or perhaps S?")
            grd_S = calc_S_gradient(Uk_hat, Vkt_hat, grd_B_wrt_S)
            print("I think VT gradient is causing problems...")
            grd_VT = calc_VT_gradient(Uk_hat, Sk_hat, Vkt_hat, grd_Akhat_wrt_VT, k)
            print("Gradients computed. Hooray. Adding them and performing tensor contraction.")
            grd_AkHat = pystarm.tensor_plus_tensor(grd_U, grd_S, grd_VT)
            # Step 1
            grd_Ahat_wrt_M = pystarm.tensor_contract_all_but_one(grd_AkHat, A, k, naive=False)
            print("Contraction done. Adding the resulting matrices and going to next Matrix.")
            M_grad = pystarm.matrix_plus_matrix(grd_Ahat_wrt_M, grd_Ak_wrt_Minv)
            M_grads.append(M_grad)
            mode +=1


    return f, M_grads
    

    

