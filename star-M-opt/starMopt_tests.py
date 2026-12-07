'''
Tests the pystarm implementation of starMOpt against the pyttb/numpy reference implementation. The two should produce identical results on identical inputs.
'''

import numpy as np
from pyttb_starMopt.pyttb_starMopt import optimize_transformation_matrix_pyttb
from starMopt import initialize_vars, optimize_transformation_matrix

dims = (5, 5, 5, 5)
A, M = initialize_vars(dims)

M_opt_pyttb = optimize_transformation_matrix_pyttb(A, M, max_iter=10, k=2)
M_opt_pystarm = optimize_transformation_matrix(A, M, max_iter=10, k=2)

