// ops.cpp
// Tensor and matrix operation implementation

#ifndef OPS_CPP
#define OPS_CPP

#include <numeric>
#include <tuple>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <vector>
#include "utils.hpp"
#include "matrix.hpp"
#include "tensor.hpp"

Matrix matmul(Matrix& A, Matrix& B, bool transpose_A=false, bool transpose_B=false) {
    size_t A_inner_dim = (transpose_A) ? A.nrow : A.ncol;
    size_t B_inner_dim = (transpose_B) ? B.ncol : B.nrow;
    assert(A_inner_dim == B_inner_dim && "Inner dimensions of A and B must match for matrix multiplication.");

    size_t C_nrow = (transpose_A) ? A.ncol : A.nrow;
    size_t C_ncol = (transpose_B) ? B.nrow : B.ncol; 

    Matrix C(C_nrow*C_ncol, C_nrow, C_ncol);
    //for(size_t i = 0; i < C.nrow; i++){
        //for(size_t j = 0; j < C.ncol; j++){
            //C.set(i, j, 0);
            //for (size_t k = 0; k < A.ncol; k++){
                //C.set(i, j, C.get(i, j) + A.get(i, k)*B.get(k, j) );
            //}
        //}
    //}

    cblas_dgemm(
        CblasColMajor, // Column major order. `Layout` parameter of MKL cblas call.
        (transpose_A) ? CblasTrans : CblasNoTrans, // A matrix is not transpose. `transa` param of MKL cblas call.
        (transpose_B) ? CblasTrans : CblasNoTrans, // B matrix is not transpose. `transb` param of MKL cblas call.
        C.nrow, // Number of rows of A or C. `m` param of MKL cblas call.
        C.ncol, // Number of cols of B or C. `n` param of MKL cblas call.
        A_inner_dim, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
        1.0, // Scalar `alpha` param of MKL cblas call.
        A.data_ptr, // Data buffer of A. `a` param of MKL cblas call.
        A.nrow, // Leading dimension of A. `lda` param of MKL cblas call.
        B.data_ptr, // Data buffer of B. `b` param of MKL cblas call.
        B.nrow, // Leading dimension of B. `ldb` param of MKL cblas call.
        0.0, // Scalar `beta` param of MKL cblas call.
        C.data_ptr, // Data buffer of C. `c` param of MKL cblas call.
        C.nrow // Leading dimension of C. `ldc` param of MKL cblas call.
    );

    return C;
}
Matrix matrix_minus_matrix(const Matrix &A, const Matrix &B){
  /*
  Subtract two matrices elementwise and return a new result matrix.
  Parameters:
  A : Matrix
      The first matrix to subtract. Will be modified if inplace is True, i.e. A -= B.
  B : Matrix
      The second matrix to subtract. Must have the same dimensions as A.
  */
  assert(A.nrow == B.nrow && "Matrices A and B must have the same dimensions.");
  assert(A.ncol == B.ncol && "Matrices A and B must have the same dimensions.");
  // Get resulting matrix dimensions.
  
  size_t TObuflen = A.buflen;
  Matrix TO(TObuflen, A.nrow, A.ncol);
  std::memset(TO.data_ptr, 0, TObuflen * sizeof(double));

  // Only use openMP fork/join for large matrices. Otherwise the cost isn't worth it.
  #pragma omp parallel for simd schedule(static) if(TObuflen > 100000)
  for(size_t i = 0; i < TObuflen; ++i){
    TO.data_ptr[i] = A.data_ptr[i] - B.data_ptr[i];
  }

  return TO;
}

void matrix_minus_matrix_(Matrix &A, const Matrix &B){
  /*
  Subtract two matrices elementwise in-place; A -= B
  Parameters:
  A : Matrix
      The first matrix to subtract. Will be modified, i.e. A -= B.
  B : Matrix
      The second matrix to subtract. Must have the same dimensions as A.
  */
  assert(A.nrow == B.nrow && "Matrices A and B must have the same dimensions.");
  assert(A.ncol == B.ncol && "Matrices A and B must have the same dimensions.");
  // Get resulting matrix dimensions.
  
  size_t TObuflen = A.buflen;

  #pragma omp parallel for simd schedule(static) if(TObuflen > 100000)
  for(size_t i = 0; i < TObuflen; ++i){
    A.data_ptr[i] -= B.data_ptr[i];
  }

}

Matrix matrix_plus_matrix(const Matrix &A, const Matrix &B){
  assert(A.nrow == B.nrow && "Matrices A and B must have the same dimensions.");
  assert(A.ncol == B.ncol && "Matrices A and B must have the same dimensions.");
  // Get resulting matrix dimensions.
  
  size_t TObuflen = A.buflen;
  Matrix TO(TObuflen, A.nrow, A.ncol);
  std::memset(TO.data_ptr, 0, TObuflen * sizeof(double));

  // Only use openMP fork/join for large matrices. Otherwise the cost isn't worth it.
  #pragma omp parallel for simd schedule(static) if(TObuflen > 100000)
  for(size_t i = 0; i < TObuflen; ++i){
    TO.data_ptr[i] = A.data_ptr[i] + B.data_ptr[i];
  }

  return TO;
}

void matrix_plus_matrix_(Matrix &A, const Matrix &B){
  /*
  Add two matrices elementwise in-place; A += B
  Parameters:
  A : Matrix
      The first matrix to add. Will be modifiede, i.e. A += B.
  B : Matrix
      The second matrix to add. Must have the same dimensions as A.
  */
  assert(A.nrow == B.nrow && "Matrices A and B must have the same dimensions.");
  assert(A.ncol == B.ncol && "Matrices A and B must have the same dimensions.");
  // Get resulting matrix dimensions.
  
  size_t TObuflen = A.buflen;

  // Only use openMP fork/join for large matrices. Otherwise the cost isn't worth it.
  #pragma omp parallel for simd schedule(static) if(TObuflen > 100000)
  for(size_t i = 0; i < TObuflen; ++i){
    A.data_ptr[i] += B.data_ptr[i];
  }

}
Matrix matrix_times_scalar(const Matrix &X, double alpha){
  /*
  Multiply all elements of a tensor with a scalar and return a new Matrix
  */
 
  size_t X_buflen = X.buflen;

  Matrix Y = Matrix(X_buflen, X.nrow, X.ncol);
  std::memset(Y.data_ptr, 0, Y.buflen * sizeof(double));

  #pragma omp parallel for simd schedule(static) if(X_buflen > 100000)
  for(size_t i = 0; i < X_buflen; ++i){
    Y.data_ptr[i] = alpha * X.data_ptr[i];
  }
  
  return Y;
}
void matrix_times_scalar_(Matrix &X, double alpha){
  /*
  Multiply all elements of a tensor with a scalar in-place; X *= alpha
  */
 
  size_t X_buflen = X.buflen;

  #pragma omp parallel for simd schedule(static) if(X_buflen > 100000)
  for(size_t i = 0; i < X_buflen; ++i){
    X.data_ptr[i] *= alpha;
  }
  
}

std::tuple<Matrix, std::vector<double>, Matrix> svd(Matrix A, 
                                                    bool verbose=false) {
  size_t r = std::min(A.nrow, A.ncol);
  Matrix U(A.nrow*r, A.nrow, r);
  Matrix Vt(r*A.ncol, r, A.ncol);
  std::vector<double> s(r);

  // sizes in int for DGESVD
  lapack_int m = A.nrow, n = A.ncol;
  lapack_int lda = m, ldu = m, ldvt = r;
  
  if (verbose) {
    //A.print();
    printf("A.nrow, A.ncol, r: %zu %zu %zu\n", A.nrow, A.ncol, r);
    printf("m, n: %d %d\n", m, n);
    printf("lda, ldu, ldvt: %d %d %d\n", lda, ldu, ldvt);
  }

  // Workspace options
  lapack_int info, lwork;
  double *work, wkopt;

  lwork = -1; // Optimal workspace query
  
  // Workspace query
  dgesvd(
    "S", // JOBU: Option for computing all or part of U. 'S' is the first (m,n) columns. 
    "S", // JOBVT: Option for computing all or part of Vt. 'S' is the first (m,n) rows.
    &m, // M: No. of rows of the input matrix.
    &n, // N: No. of columns of the input matrix.
    A.data_ptr, // A: Input matrix.
    &lda, // LDA: Leading dimension of A.
    s.data(), // S: Array holding the singular values of A.
    U.data_ptr, // U: Matrix holding left singular vectors of A.
    &ldu, // LDU: Leading dimension of U.
    Vt.data_ptr, // Vt: Matrix holding the right singular vectors of A.
    &ldvt, // LDVT: Leading dimension of Vt.
    &wkopt, // WORK: Work array containing uncoverged elements on failure.
    &lwork, // LWORK: Dimension of the array WORK.
    &info // INFO: Exit code.
  );

  lwork = (lapack_int) wkopt;
  work  = (double*) malloc(lwork * sizeof(double));

  if (verbose) {
    printf("Size of the array: %d\n", lwork);
    printf("Exit code for DGESVD: %d\n", info);
  }

  // Compute the thin SVD
  dgesvd(
    "S", // JOBU: Option for computing all or part of U. 'S' is the first (m,n) columns. 
    "S", // JOBVT: Option for computing all or part of Vt. 'S' is the first (m,n) rows.
    &m, // M: No. of rows of the input matrix.
    &n, // N: No. of columns of the input matrix.
    A.data_ptr, // A: Input matrix. Contents destroyed during the computation.
    &lda, // LDA: Leading dimension of A.
    s.data(), // S: Array holding the singular values of A.
    U.data_ptr, // U: Matrix holding left singular vectors of A.
    &ldu, // LDU: Leading dimension of U.
    Vt.data_ptr, // Vt: Matrix holding the right singular vectors of A.
    &ldvt, // LDVT: Leading dimension of Vt.
    work, // WORK: Work array containing uncoverged elements on failure.
    &lwork, // LWORK: Dimension of the array WORK.
    &info // INFO: Exit code.
  );

  if (verbose) {
    printf("Exit code for DGESVD: %d\n", info);
    //A.print();
  }

  // Free workspace and the copied matrix
  free(work);
  A.clear();

  return std::make_tuple(std::move(U), std::move(s), std::move(Vt));
}

std::vector<double> svdvals(Matrix A, bool verbose=false) {
  size_t r = std::min(A.nrow, A.ncol);
  std::vector<double> s(r);

  // sizes in int for DGESVD
  lapack_int m = A.nrow, n = A.ncol;
  lapack_int lda = m, ldu = m, ldvt = r;
  
  if (verbose) {
    //A.print();
    printf("A.nrow, A.ncol, r: %zu %zu %zu\n", A.nrow, A.ncol, r);
    printf("m, n: %d %d\n", m, n);
    printf("lda, ldu, ldvt: %d %d %d\n", lda, ldu, ldvt);
  }

  // Workspace options
  lapack_int info, lwork;
  double *work, wkopt;

  lwork = -1; // Optimal workspace query
  
  // Workspace query
  dgesvd(
    "N", // JOBU: Option for computing all or part of U. 'N' is no columns. 
    "N", // JOBVT: Option for computing all or part of Vt. 'N' is the no rows.
    &m, // M: No. of rows of the input matrix.
    &n, // N: No. of columns of the input matrix.
    A.data_ptr, // A: Input matrix.
    &lda, // LDA: Leading dimension of A.
    s.data(), // S: Array holding the singular values of A.
    NULL, // U: Matrix holding left singular vectors of A.
    &ldu, // LDU: Leading dimension of U.
    NULL, // Vt: Matrix holding the right singular vectors of A.
    &ldvt, // LDVT: Leading dimension of Vt.
    &wkopt, // WORK: Work array containing uncoverged elements on failure.
    &lwork, // LWORK: Dimension of the array WORK.
    &info // INFO: Exit code.
  );

  lwork = (lapack_int) wkopt;
  work  = (double*) malloc(lwork * sizeof(double));

  if (verbose) {
    printf("Size of the array: %d\n", lwork);
    printf("Exit code for DGESVD: %d\n", info);
  }

  // Compute the thin SVD
  dgesvd(
    "N", // JOBU: Option for computing all or part of U. 'N' is no columns. 
    "N", // JOBVT: Option for computing all or part of Vt. 'N' is no rows.
    &m, // M: No. of rows of the input matrix.
    &n, // N: No. of columns of the input matrix.
    A.data_ptr, // A: Input matrix. Contents destroyed during the computation.
    &lda, // LDA: Leading dimension of A.
    s.data(), // S: Array holding the singular values of A.
    NULL, // U: Matrix holding left singular vectors of A.
    &ldu, // LDU: Leading dimension of U.
    NULL, // Vt: Matrix holding the right singular vectors of A.
    &ldvt, // LDVT: Leading dimension of Vt.
    work, // WORK: Work array containing uncoverged elements on failure.
    &lwork, // LWORK: Dimension of the array WORK.
    &info // INFO: Exit code.
  );

  if (verbose) {
    printf("Exit code for DGESVD: %d\n", info);
    //A.print();
  }

  // Free workspace and the copied matrix
  free(work);
  A.clear();

  return s;
}

std::tuple<Matrix, std::vector<double>, Matrix> svdx(Matrix A, size_t k,
                                                    bool verbose=false) {
  Matrix U(A.nrow*k, A.nrow, k);
  Matrix Vt(k*A.ncol, k, A.ncol);
  size_t r   = std::min(A.nrow, A.ncol);
  size_t pad = 1; // Padding for times DBDSVDX fails
  std::vector<double> s(r+pad);

  // sizes in int for DGESVDX
  lapack_int m = A.nrow, n = A.ncol;
  lapack_int lda = m, ldu = m, ldvt = k;
  
  if (verbose) {
    //A.print();
    printf("A.nrow, A.ncol, k: %zu %zu %zu\n", A.nrow, A.ncol, k);
    printf("m, n: %d %d\n", m, n);
    printf("lda, ldu, ldvt: %d %d %d\n", lda, ldu, ldvt);
  }

  // Workspace options
  lapack_int info, lwork;
  lapack_int *iwork;
  double *work, wkopt;

  lwork = -1; // Optimal workspace query
  iwork = (lapack_int*) malloc((12 * r) * sizeof(lapack_int));

  // Options for DGESVDX
  double vl = 0.0, vu = 0.0;
  lapack_int il = 1, iu = k, ns;
  
  // Workspace query
  dgesvdx(
    "V", // JOBU: Option for computing all or part of U. 'V' is the columns specified by RANGE. 
    "V", // JOBVT: Option for computing all or part of Vt. 'V' is the rows specified by RANGE.
    "I", // RANGE: Option for computing range of singular values. 'I' is [IL, IU] range.
    &m, // M: No. of rows of the input matrix.
    &n, // N: No. of columns of the input matrix.
    A.data_ptr, // A: Input matrix.
    &lda, // LDA: Leading dimension of A.
    &vl, // VL: Lower bound for singular value to search. Not referenced for RANGE "I".
    &vu, // VU: Upper bound for singular value to search. Not referenced for RANGE "I".
    &il, // IL: Lower index of singular values returned. 1 <= IL <= IU <= min(M, N).
    &iu, // IU: Upper index of singular values returned. 1 <= IL <= IU <= min(M, N).
    &ns, // NS: Number of singular values found. Should be IU - IL + 1.
    s.data(), // S: Array holding the singular values of A.
    U.data_ptr, // U: Matrix holding left singular vectors of A.
    &ldu, // LDU: Leading dimension of U.
    Vt.data_ptr, // Vt: Matrix holding the right singular vectors of A.
    &ldvt, // LDVT: Leading dimension of Vt.
    &wkopt, // WORK: Work array containing size of extra memory needed.
    &lwork, // LWORK: Dimension of the array WORK.
    iwork, // IWORK: Iwork array containing indices of uncoverged elements on failure.
    &info // INFO: Exit code.
  );

  lwork = (lapack_int) wkopt;
  work  = (double*) malloc(lwork * sizeof(double));

  if (verbose) {
    printf("Size of the work array: %d\n", lwork);
    printf("Size of the iwork array: %d\n", 12 * std::min(m, n));
    printf("Exit code for DGESVDX: %d\n", info);
  }

  // Compute the truncated SVD
  dgesvdx(
    "V", // JOBU: Option for computing all or part of U. 'V' is the columns specified by RANGE. 
    "V", // JOBVT: Option for computing all or part of Vt. 'V' is the rows specified by RANGE.
    "I", // RANGE: Option for computing range of singular values. 'I' is [IL, IU] range.
    &m, // M: No. of rows of the input matrix.
    &n, // N: No. of columns of the input matrix.
    A.data_ptr, // A: Input matrix. Contents destroyed during the computation.
    &lda, // LDA: Leading dimension of A.
    &vl, // VL: Lower bound for singular value to search. Not referenced for RANGE "I".
    &vu, // VU: Upper bound for singular value to search. Not referenced for RANGE "I".
    &il, // IL: Lower index of singular values returned. 1 <= IL <= IU <= min(M, N).
    &iu, // IU: Upper index of singular values returned. 1 <= IL <= IU <= min(M, N).
    &ns, // NS: Number of singular values found. Should be IU - IL + 1.
    s.data(), // S: Array holding the singular values of A.
    U.data_ptr, // U: Matrix holding left singular vectors of A.
    &ldu, // LDU: Leading dimension of U.
    Vt.data_ptr, // Vt: Matrix holding the right singular vectors of A.
    &ldvt, // LDVT: Leading dimension of Vt.
    work, // WORK: Additional scratch space.
    &lwork, // LWORK: Dimension of the array WORK.
    iwork, // IWORK: Iwork array containing indices of uncoverged elements on failure.
    &info // INFO: Exit code.
  );

  if (verbose) {
    printf("Exit code for DGESVDX: %d\n", info);
    #ifdef _MEMPRINT
    printf("Memory location of work: %p\n", work);
    printf("Memory location of iwork: %p\n", iwork);
    #endif
    //A.print();
    //U.print();
    //Vt.print();
  }

  // Resize the singular values to k
  s.resize(k);

  // Free workspace and the copied matrix
  free(work);
  free(iwork);
  A.clear();

  return std::make_tuple(std::move(U), std::move(s), std::move(Vt));
}

double threshold(const Matrix& A, double tol, bool verbose=false) {
  // (sum of squares of discarded singular values) 
  //                  < (tol)^2 * (sum of squares of all singular values)
  assert(tol > 0.0);
  assert(tol < 1.0);
  std::vector<double> svals;
  // Working with the square of singular values
  double energy = std::pow(tol, 2); 

  // Copy values into a vector
  for (size_t i = 0; i < A.nrow; i++) {
    for (size_t j = 0; j < A.ncol; j++) {
      svals.push_back(A.get(i, j));
    }
  }
 
  // Sort and square the singular values
  std::sort(svals.begin(), svals.end());
  std::vector<double> sqsvals;
  sqsvals.resize(svals.size());
  for (size_t i = 0; i < svals.size(); i++) {
    sqsvals[i] = svals[i] * svals[i];
  }

  // Compute the partial sums
  std::partial_sum(sqsvals.begin(), sqsvals.end(), sqsvals.begin());
  for (size_t i = 0; i < sqsvals.size(); i++) {
    sqsvals[i] = sqsvals[i] / sqsvals.back();
  }

  // Find the position
  // First iterator iter in [first, last) where bool(value < *iter) 
  auto ub = std::upper_bound(sqsvals.begin(), sqsvals.end(), energy, 
              std::less<double>());

  double thr, thr_energy, thr_relerr;
  size_t s;
  if (ub != sqsvals.begin()) {
    s   = (ub - sqsvals.begin()) - 1;
    thr = svals[s];
  } else {
    thr = 0.0; // Need all the singular values!
    s   = -1;
  }

  if (verbose) {
    double thr_energy, thr_relerr;
    thr_relerr = std::sqrt(sqsvals[s]);
    thr_energy = 1.0 - sqsvals[s];
    std::cout << "Threshold        : " << thr << std::endl;
    std::cout << "Threshold index  : " << s << std::endl;
    std::cout << "Threshold energy : " << thr_energy << std::endl;
    std::cout << "Threshold relerr : " << thr_relerr << std::endl;
  }
  return thr;
}

std::vector<size_t> thresholds(const Matrix& A, double tol, bool verbose=false) {
  std::vector<size_t> slice_ranks;
  
  // Compute the minimum singular value to keep
  double thr = threshold(A, tol, verbose);

  // Find the slicewise ranks
  slice_ranks.resize(A.ncol);
  for (size_t j = 0; j < slice_ranks.size(); j++) {
    std::vector<double> col_svals;
    col_svals = A.getcol(j);

    // Find the position
    // First iterator iter in [first, last) where bool(value > *iter) 
    auto ub   = std::upper_bound(col_svals.begin(), col_svals.end(), thr, 
                  std::greater<double>());
    slice_ranks[j] = ub - col_svals.begin();
  }

  if (verbose) {
    std::cout << "Slice ranks: " << std::endl;
    for (size_t i = 0; i < slice_ranks.size(); i++)
      std::cout << slice_ranks[i] << " ";

    std::cout << std::endl;
  }
  return slice_ranks;
}

Tensor slicewise_matmul(const Tensor& U, const Matrix& S, const Tensor& VT){
    // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/cblas-dgmm-batch.html
    // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/cblas-dgmm-batch-strided.html
    assert(U.nslices == VT.nslices);
    assert(U.nslices == S.ncol);
    assert(U.dims[1] == S.nrow);

    // Scale U with S
    std::vector<size_t> USdims(U.dims); // US is the scaled version of U
                                        // where columns of the frontal slices of U is scaled by singular values of the corresponding slice in S
                                        // Dimensions of US would be same as U
    size_t USbuflen = std::accumulate(USdims.begin(), USdims.end(), (size_t)1, std::multiplies<size_t>());
    //size_t USbuflen = 1;
    //for (int i = 0; i < USdims.size(); i++){
        //USbuflen = USbuflen * USdims[i];
    //}
    Tensor US(USbuflen, U.ndim, USdims);

    {
        // Multiplying each slice of U with the diagonal matrix corresponding to the corresponding column of matrix S (which is compact format of tensor S)
        // Use MKL ddgmm_batch_strided: https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/cblas-dgmm-batch-strided.html
        CBLAS_LAYOUT cblas_layout = CblasColMajor;
        CBLAS_SIDE cblas_left_right = CblasRight;
        MKL_INT cblas_m = (MKL_INT) U.dims[0];
        MKL_INT cblas_n = (MKL_INT) U.dims[1];
        double* cblas_a = U.data_ptr;
        MKL_INT cblas_lda = (MKL_INT) U.dims[0];
        MKL_INT cblas_stridea = (MKL_INT) (U.dims[0] * U.dims[1]);
        double* cblas_x = S.data_ptr;
        MKL_INT cblas_incx = 1;
        MKL_INT cblas_stridex = (MKL_INT) S.nrow; //Same as U.dims[1]
        double* cblas_c = US.data_ptr;
        MKL_INT cblas_ldc = (MKL_INT) US.dims[0];
        MKL_INT cblas_stridec = (MKL_INT) (US.dims[0] * US.dims[1]);
        MKL_INT cblas_batch_size = (MKL_INT) U.nslices;
        
        cblas_ddgmm_batch_strided(
                cblas_layout,
                cblas_left_right,
                cblas_m,
                cblas_n,
                cblas_a,
                cblas_lda,
                cblas_stridea,
                cblas_x,
                cblas_incx,
                cblas_stridex,
                cblas_c,
                cblas_ldc,
                cblas_stridec,
                cblas_batch_size
                );

    }

    std::vector<size_t> TOdims(US.dims);
    TOdims[0] = US.dims[0];
    TOdims[1] = VT.dims[1];
    //printf("TOdims[1]: %lld\n", TOdims[1]);
    size_t TObuflen = std::accumulate(TOdims.begin(), TOdims.end(), (size_t)1, std::multiplies<size_t>());
    //printf("TO buflen: %lld\n", TObuflen);
    Tensor TO(TObuflen, US.ndim, TOdims);

    {
        // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2023-0/cblas-gemm-batch-strided.html
        CBLAS_LAYOUT cblas_layout = CblasColMajor;
        CBLAS_TRANSPOSE cblas_transa = CblasNoTrans;
        CBLAS_TRANSPOSE cblas_transb = CblasNoTrans;
        MKL_INT cblas_m = (MKL_INT) US.dims[0];
        MKL_INT cblas_k = (MKL_INT) US.dims[1]; 
        MKL_INT cblas_n = (MKL_INT) VT.dims[1];
        double cblas_alpha = 1.0;
        double cblas_beta = 0.0;
        double* cblas_a = US.data_ptr;
        MKL_INT cblas_lda = (MKL_INT) US.dims[0];
        MKL_INT cblas_stridea = (MKL_INT)(US.dims[0] * US.dims[1]);
        double* cblas_b = VT.data_ptr;
        MKL_INT cblas_ldb = (MKL_INT) VT.dims[0];
        MKL_INT cblas_strideb = (MKL_INT)(VT.dims[0] * VT.dims[1]);
        double* cblas_c = TO.data_ptr; 
        MKL_INT cblas_ldc = (MKL_INT) TO.dims[0];
        MKL_INT cblas_stridec = (MKL_INT)(TO.dims[0] * TO.dims[1]);
        MKL_INT cblas_batch_size = (MKL_INT)  TO.nslices;

        cblas_dgemm_batch_strided(
            cblas_layout, // Column major order. `Layout` parameter of MKL cblas call.
            cblas_transa, // A matrix is not transpose. `transa` param of MKL cblas call.
            cblas_transb, // B matrix is transpose. `transb` param of MKL cblas call.
            cblas_m, // Number of rows of A or C. `m` param of MKL cblas call.
            cblas_n, // Number of cols of B or C. `n` param of MKL cblas call.
            cblas_k, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
            cblas_alpha, // Scalar `alpha` param of MKL cblas call.
            cblas_a, // Data buffer of A. `a` param of MKL cblas call.
            cblas_lda, // Leading dimension of A. `lda` param of MKL cblas call.
            cblas_stridea,
            cblas_b, // Data buffer of B. `b` param of MKL cblas call.
            cblas_ldb, // Leading dimension of B. `ldb` param of MKL cblas call.
            cblas_strideb,
            cblas_beta, // Scalar `beta` param of MKL cblas call.
            cblas_c, // Data buffer of C. `c` param of MKL cblas call.
            cblas_ldc, // Leading dimension of C. `ldc` param of MKL cblas call.
            cblas_stridec,
            cblas_batch_size
        );
    }
    US.clear();
    return TO;
}

Tensor slicewise_matmul(const Tensor& A, const Tensor& B, bool transpose_A=false, bool transpose_B=false){
    // OVERLOADED OPERATOR!!! This one simply does slicewise matrix multiplication on two tensors.
    // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/cblas-dgmm-batch.html
    // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/cblas-dgmm-batch-strided.html
    assert(A.nslices == B.nslices);

    const size_t A_rows = transpose_A ? A.dims[1] : A.dims[0];  // m
    const size_t A_cols = transpose_A ? A.dims[0] : A.dims[1];  // k
    const size_t B_rows = transpose_B ? B.dims[1] : B.dims[0];  // k
    const size_t B_cols = transpose_B ? B.dims[0] : B.dims[1];  // n

    assert(A_cols == B_rows && "Inner dimensions must match for op(A) * op(B).");
    // Get resulting tensor dimensions.
    std::vector<size_t> TOdims(A.dims);
    // Set output dimensions based on the transpose flags supplied by the user.
    TOdims[0] = A_rows;
    TOdims[1] = B_cols;

    // printf("TOdims[1]: %lld\n", TOdims[1]);
    size_t TObuflen = std::accumulate(TOdims.begin(), TOdims.end(), (size_t)1, std::multiplies<size_t>());
    // printf("TO buflen: %lld\n", TObuflen);
    Tensor TO(TObuflen, A.ndim, TOdims);
    {
        // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2023-0/cblas-gemm-batch-strided.html
        CBLAS_LAYOUT cblas_layout = CblasColMajor;
        CBLAS_TRANSPOSE cblas_transa = (transpose_A) ? CblasTrans: CblasNoTrans;
        CBLAS_TRANSPOSE cblas_transb = (transpose_B) ? CblasTrans: CblasNoTrans;
        MKL_INT cblas_m = (MKL_INT) A_rows;
        MKL_INT cblas_k = (MKL_INT) A_cols; 
        MKL_INT cblas_n = (MKL_INT) B_cols;
        double cblas_alpha = 1.0;
        double cblas_beta = 0.0;
        double* cblas_a = A.data_ptr;
        MKL_INT cblas_lda = (MKL_INT) A.dims[0];
        MKL_INT cblas_stridea = (MKL_INT)(A.dims[0] * A.dims[1]);
        double* cblas_b = B.data_ptr;
        MKL_INT cblas_ldb = (MKL_INT) B.dims[0];
        MKL_INT cblas_strideb = (MKL_INT)(B.dims[0] * B.dims[1]);
        double* cblas_c = TO.data_ptr; 
        MKL_INT cblas_ldc = (MKL_INT) TO.dims[0];
        MKL_INT cblas_stridec = (MKL_INT)(TO.dims[0] * TO.dims[1]);
        MKL_INT cblas_batch_size = (MKL_INT)  TO.nslices;

        cblas_dgemm_batch_strided(
            cblas_layout, // Column major order. `Layout` parameter of MKL cblas call.
            cblas_transa, // A matrix is not transpose. `transa` param of MKL cblas call.
            cblas_transb, // B matrix is transpose. `transb` param of MKL cblas call.
            cblas_m, // Number of rows of A or C. `m` param of MKL cblas call.
            cblas_n, // Number of cols of B or C. `n` param of MKL cblas call.
            cblas_k, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
            cblas_alpha, // Scalar `alpha` param of MKL cblas call.
            cblas_a, // Data buffer of A. `a` param of MKL cblas call.
            cblas_lda, // Leading dimension of A. `lda` param of MKL cblas call.
            cblas_stridea,
            cblas_b, // Data buffer of B. `b` param of MKL cblas call.
            cblas_ldb, // Leading dimension of B. `ldb` param of MKL cblas call.
            cblas_strideb,
            cblas_beta, // Scalar `beta` param of MKL cblas call.
            cblas_c, // Data buffer of C. `c` param of MKL cblas call.
            cblas_ldc, // Leading dimension of C. `ldc` param of MKL cblas call.
            cblas_stridec,
            cblas_batch_size
        );
    }
    return TO;
}

Tensor slicewise_matmul(const Tensor& U, const Matrix& S, bool inv_flag=false, bool ten_left=true){
    /* 
    Another overloaded operator, this one just does slicewise matrix multiply on a tensor and a diagonal tensor stored as a matrix.
    // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/cblas-dgmm-batch.html
    // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/cblas-dgmm-batch-strided.html

    PARAMS:
    U: Tensor of size (m x n x n_slices)
    S: Diagonal tensor stored as matrix of size (n x n_slices)
    inv_flag: Whether or not you want matrix S to be inverse. 
    ten_left: True if doing U * S, False if doing S * U
    */
    assert(U.nslices == S.ncol);
    assert(U.dims[1] == S.nrow);
    // assert(!(inv_flag == true && ten_left == true));
    if(!ten_left){
      assert(U.dims[0] == S.nrow);
    }

    // Scale U with S
    std::vector<size_t> USdims(U.dims); // US is the scaled version of U
                                        // where columns of the frontal slices of U is scaled by singular values of the corresponding slice in S
                                        // Dimensions of US would be same as U
    USdims[1] = S.nrow; // Because we are not multiplying by VT in the end, we will not have the same dimensions as U.
    size_t USbuflen = std::accumulate(USdims.begin(), USdims.end(), (size_t)1, std::multiplies<size_t>());
    //size_t USbuflen = 1;
    //for (int i = 0; i < USdims.size(); i++){
        //USbuflen = USbuflen * USdims[i];
    //}
    Tensor US(USbuflen, U.ndim, USdims);
    Matrix S_inv(S.nrow * S.ncol, S.nrow, S.ncol);
    if(inv_flag){
      for (size_t idx = 0; idx < S_inv.buflen; ++idx){
        S_inv.data_ptr[idx] = 1.0 / S.data_ptr[idx];
      }
    }
    // Multiplying each slice of U with the diagonal matrix corresponding to the corresponding column of matrix S (which is compact format of tensor S)
    // Use MKL ddgmm_batch_strided: https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/cblas-dgmm-batch-strided.html
    CBLAS_LAYOUT cblas_layout = CblasColMajor;
    CBLAS_SIDE cblas_left_right = (ten_left) ? CblasRight: CblasLeft;
    MKL_INT cblas_m = (MKL_INT) U.dims[0];
    MKL_INT cblas_n = (MKL_INT) U.dims[1];
    double* cblas_a = U.data_ptr;
    MKL_INT cblas_lda = (MKL_INT) U.dims[0];
    MKL_INT cblas_stridea = (MKL_INT) (U.dims[0] * U.dims[1]);
    double* cblas_x = (inv_flag) ? S_inv.data_ptr : S.data_ptr;
    MKL_INT cblas_incx = 1;
    MKL_INT cblas_stridex = (MKL_INT) S.nrow; //Same as U.dims[1]
    double* cblas_c = US.data_ptr;
    MKL_INT cblas_ldc = (MKL_INT) US.dims[0];
    MKL_INT cblas_stridec = (MKL_INT) (US.dims[0] * US.dims[1]);
    MKL_INT cblas_batch_size = (MKL_INT) U.nslices;

    cblas_ddgmm_batch_strided(
            cblas_layout,
            cblas_left_right,
            cblas_m,
            cblas_n,
            cblas_a,
            cblas_lda,
            cblas_stridea,
            cblas_x,
            cblas_incx,
            cblas_stridex,
            cblas_c,
            cblas_ldc,
            cblas_stridec,
            cblas_batch_size
            );

      // #pragma omp parallel for simd schedule(static) if(USbuflen > 100000)
      // for(size_t j = 0; j < S.ncol; ++j){
      //   for(size_t i = 0; i < S.nrow; ++i){
      //     size_t U_index = ((i % U_n_cols) + (i * U_n_cols));
      //     US.data_ptr[U_index] = U.data_ptr[U_index] / S.get(i, j);
      //   }
    S_inv.clear();
    return US;
  }


Tensor slicewise_matmulks(const JaggedTensor& U, const JaggedMatrix& S, const JaggedTensor& VT){
    // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/cblas-dgmm-batch.html
    // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/cblas-dgmm-batch-strided.html
    assert(U.nslices == VT.nslices);
    assert(U.nslices == S.ncol);
    
    // US would have same size as U just scaled by S
    size_t USbuflen = 0;
    for (size_t i = 0; i < U.nslices; i++){
        USbuflen = USbuflen + U.fixed_dim_size * U.slice_ranks[i];
    }
    JaggedTensor US(USbuflen, U.fixed_dim_size, U.slice_ranks, U.variable_first_mode);

    {
        // Multiplying each slice of U with the diagonal matrix corresponding to the corresponding column of matrix S (which is compact format of tensor S)
        // Use MKL ddgmm_batch: https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-0/cblas-dgmm-batch.html
        MKL_INT cblas_group_count = (MKL_INT)US.nslices;
        MKL_INT* cblas_group_size = new MKL_INT[cblas_group_count];

        CBLAS_LAYOUT cblas_layout = CblasColMajor;
        CBLAS_SIDE* cblas_left_right_array = new CBLAS_SIDE[cblas_group_count];
        MKL_INT* cblas_m_array = new MKL_INT[cblas_group_count];
        MKL_INT* cblas_n_array = new MKL_INT[cblas_group_count];
        const double** cblas_a_array = new const double*[cblas_group_count];
        MKL_INT* cblas_lda_array = new MKL_INT[cblas_group_count];
        const double** cblas_x_array = new const double*[cblas_group_count];
        MKL_INT* cblas_incx_array = new MKL_INT[cblas_group_count];
        double** cblas_c_array = new double*[cblas_group_count];
        MKL_INT* cblas_ldc_array = new MKL_INT[cblas_group_count];

        for(MKL_INT i = 0; i < cblas_group_count; i++){ 
            cblas_left_right_array[i] = CblasRight; 
            cblas_m_array[i] = US.fixed_dim_size; 
            cblas_n_array[i] = US.slice_ranks[i]; 
            if (i == 0)
                cblas_a_array[i] = U.data_ptr ; 
            else
                cblas_a_array[i] = cblas_a_array[i-1] + U.fixed_dim_size * U.slice_ranks[i-1] ; 
            cblas_lda_array[i] = U.fixed_dim_size; 
            if (i == 0)
                cblas_x_array[i] = S.data_ptr ; 
            else
                cblas_x_array[i] = cblas_x_array[i-1] +  US.slice_ranks[i-1] ; 
            cblas_incx_array[i] = 1; 
            if (i == 0)
                cblas_c_array[i] = US.data_ptr; 
            else
                cblas_c_array[i] = cblas_c_array[i-1] + US.fixed_dim_size * US.slice_ranks[i-1] ; 
            cblas_ldc_array[i] = US.fixed_dim_size; 
            cblas_group_size[i] = 1;
        }

        cblas_ddgmm_batch (
                cblas_layout, 
                cblas_left_right_array, 
                cblas_m_array, 
                cblas_n_array, 
                cblas_a_array, 
                cblas_lda_array, 
                cblas_x_array, 
                cblas_incx_array, 
                cblas_c_array, 
                cblas_ldc_array, 
                cblas_group_count, 
                cblas_group_size
        );

        delete[] cblas_left_right_array;
        delete[] cblas_m_array;
        delete[] cblas_n_array;
        delete[] cblas_a_array;
        delete[] cblas_lda_array;
        delete[] cblas_x_array;
        delete[] cblas_incx_array;
        delete[] cblas_c_array;
        delete[] cblas_ldc_array;
        delete[] cblas_group_size;

    }
    
    // Because JaggedTensors are simplified as 3-way tensors, TO would be a 3-way regular tensor
    std::vector<size_t> TOdims(3);
    TOdims[0] = US.fixed_dim_size;
    TOdims[1] = VT.fixed_dim_size;
    TOdims[2] = US.nslices;
    size_t TObuflen = std::accumulate(TOdims.begin(), TOdims.end(), (size_t)1, std::multiplies<size_t>());
    Tensor TO(TObuflen, 3, TOdims);
    {
        MKL_INT cblas_m;
        MKL_INT cblas_k;
        MKL_INT cblas_n;
        double* cblas_a;
        double* cblas_b;
        double* cblas_c;
        MKL_INT cblas_lda;
        MKL_INT cblas_ldb;
        MKL_INT cblas_ldc;
        double cblas_alpha = 1.0;
        double cblas_beta = 0.0;

        for (size_t i = 0; i < US.nslices; i++){
            cblas_m = (MKL_INT) US.fixed_dim_size; 
            cblas_k = (MKL_INT) US.slice_ranks[i]; 
            cblas_n = (MKL_INT) VT.fixed_dim_size; 
            cblas_alpha = 1.0;
            cblas_beta = 0.0;
            if (i == 0)
                cblas_a = US.data_ptr; 
            else
                cblas_a = cblas_a + US.fixed_dim_size * US.slice_ranks[i-1] ; 

            cblas_lda = (MKL_INT)US.fixed_dim_size; 

            if (i == 0)
                cblas_b = VT.data_ptr; 
            else
                cblas_b = cblas_b + VT.fixed_dim_size * VT.slice_ranks[i-1] ; 

            cblas_ldb = VT.slice_ranks[i]; 

            if (i == 0)
                cblas_c = TO.data_ptr; 
            else
                cblas_c = cblas_c + US.fixed_dim_size * VT.fixed_dim_size ; 

            cblas_ldc = US.fixed_dim_size; 
                                                 
            if(US.slice_ranks[i] > 0){
                cblas_dgemm(
                    CblasColMajor, // Column major order. `Layout` parameter of MKL cblas call.
                    CblasNoTrans, // A matrix is not transpose. `transa` param of MKL cblas call.
                    CblasNoTrans, // B matrix is not transpose. `transb` param of MKL cblas call.
                    cblas_m, // Number of rows of A or C. `m` param of MKL cblas call.
                    cblas_n, // Number of cols of B or C. `n` param of MKL cblas call.
                    cblas_k, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
                    cblas_alpha, // Scalar `alpha` param of MKL cblas call.
                    cblas_a, // Data buffer of A. `a` param of MKL cblas call.
                    cblas_lda, // Leading dimension of A. `lda` param of MKL cblas call.
                    cblas_b, // Data buffer of B. `b` param of MKL cblas call.
                    cblas_ldb, // Leading dimension of B. `ldb` param of MKL cblas call.
                    cblas_beta, // Scalar `beta` param of MKL cblas call.
                    cblas_c, // Data buffer of C. `c` param of MKL cblas call.
                    cblas_ldc // Leading dimension of C. `ldc` param of MKL cblas call.
                );
            }
        }
    }

    //{
        //// Use cblas_dgemm_batch: https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2023-0/cblas-gemm-batch.html
        ////
        
        //MKL_INT cblas_group_count = (MKL_INT)US.nslices;
        //MKL_INT* cblas_group_size = new MKL_INT[cblas_group_count];

        //CBLAS_LAYOUT cblas_layout = CblasColMajor;
        //CBLAS_TRANSPOSE* cblas_transa_array = new CBLAS_TRANSPOSE[cblas_group_count];
        //CBLAS_TRANSPOSE* cblas_transb_array = new CBLAS_TRANSPOSE[cblas_group_count];
        //MKL_INT* cblas_m_array = new MKL_INT[cblas_group_count];
        //MKL_INT* cblas_n_array = new MKL_INT[cblas_group_count];
        //MKL_INT* cblas_k_array = new MKL_INT[cblas_group_count];
        //double* cblas_alpha_array = new double[cblas_group_count];
        //const double** cblas_a_array = new const double*[cblas_group_count];
        //MKL_INT* cblas_lda_array = new MKL_INT[cblas_group_count];
        //const double** cblas_b_array = new const double*[cblas_group_count];
        //MKL_INT* cblas_ldb_array = new MKL_INT[cblas_group_count];
        //double* cblas_beta_array = new double[cblas_group_count];
        //double** cblas_c_array = new double*[cblas_group_count];
        //MKL_INT* cblas_ldc_array = new MKL_INT[cblas_group_count];

        //for(MKL_INT i = 0; i < cblas_group_count; i++){ 
            //cblas_group_size[i] = 1;
            //cblas_transa_array[i] = CblasNoTrans;
            //cblas_transb_array[i] = CblasNoTrans;
            //cblas_m_array[i] = US.fixed_dim_size; 
            //cblas_k_array[i] = US.slice_ranks[i]; 
            //cblas_n_array[i] = VT.fixed_dim_size; 

            //if (i == 0)
                //cblas_a_array[i] = US.data_ptr; 
            //else
                //cblas_a_array[i] = cblas_a_array[i-1] + US.fixed_dim_size * US.slice_ranks[i-1] ; 

            //cblas_lda_array[i] = US.fixed_dim_size; 

            //if (i == 0)
                //cblas_b_array[i] = VT.data_ptr; 
            //else
                //cblas_b_array[i] = cblas_b_array[i-1] + VT.fixed_dim_size * VT.slice_ranks[i-1] ; 

            //cblas_ldb_array[i] = VT.slice_ranks[i]; 

            //if (i == 0)
                //cblas_c_array[i] = TO.data_ptr; 
            //else
                //cblas_c_array[i] = cblas_c_array[i-1] + US.fixed_dim_size * VT.fixed_dim_size ; 
            //cblas_ldc_array[i] = US.fixed_dim_size; 

            //cblas_alpha_array[i] = 1.0;
            //cblas_beta_array[i] = 0.0;
        //}
        
        //cblas_dgemm_batch (
                //cblas_layout, 
                //cblas_transa_array, 
                //cblas_transb_array, 
                //cblas_m_array, 
                //cblas_n_array, 
                //cblas_k_array, 
                //cblas_alpha_array, 
                //cblas_a_array, 
                //cblas_lda_array, 
                //cblas_b_array, 
                //cblas_ldb_array, 
                //cblas_beta_array, 
                //cblas_c_array, 
                //cblas_ldc_array, 
                //cblas_group_count, 
                //cblas_group_size
        //);

        //delete[] cblas_transa_array;
        //delete[] cblas_transb_array;
        //delete[] cblas_m_array;
        //delete[] cblas_n_array;
        //delete[] cblas_k_array;
        //delete[] cblas_alpha_array;
        //delete[] cblas_a_array;
        //delete[] cblas_lda_array;
        //delete[] cblas_b_array;
        //delete[] cblas_ldb_array;
        //delete[] cblas_beta_array;
        //delete[] cblas_c_array;
        //delete[] cblas_ldc_array;
        //delete[] cblas_group_size;
    //}
    US.clear();
    return TO;
}

Tensor ttm_loop(Tensor& T, Matrix& M, size_t mode){
    std::vector<size_t> ten_dims = T.getdims();
    std::vector<size_t> mat_dims = M.getdims();
    assert(mat_dims[1] == ten_dims[mode]);

    std::vector<size_t> out_ten_dims(ten_dims);
    out_ten_dims[mode] = mat_dims[0];
    size_t buflen = 1;
    for (size_t i = 0; i<out_ten_dims.size(); i++) buflen = buflen * out_ten_dims[i];

    Tensor TO(buflen, out_ten_dims.size(), out_ten_dims);

    if(mode == 0) {
        // TTM on first mode
        MKL_INT cblas_m = (MKL_INT) mat_dims[0];
        MKL_INT cblas_k = (MKL_INT) ten_dims[mode]; // Or mat_dims[1]
        MKL_INT cblas_n = 1;
        for (size_t i = mode+1; i<out_ten_dims.size(); i++){
            cblas_n = cblas_n * (MKL_INT) out_ten_dims[i];
        }
        double cblas_alpha = 1.0;
        double cblas_beta = 0.0;
        double* cblas_a = M.data_ptr;
        MKL_INT cblas_lda = (MKL_INT) mat_dims[0];
        double* cblas_b = T.data_ptr;
        MKL_INT cblas_ldb = (MKL_INT) ten_dims[0];
        double* cblas_c = TO.data_ptr; 
        MKL_INT cblas_ldc = (MKL_INT) out_ten_dims[0]; // Number of rows of the matrix
                                         
        cblas_dgemm(
            CblasColMajor, // Column major order. `Layout` parameter of MKL cblas call.
            CblasNoTrans, // A matrix is not transpose. `transa` param of MKL cblas call.
            CblasNoTrans, // B matrix is not transpose. `transb` param of MKL cblas call.
            cblas_m, // Number of rows of A or C. `m` param of MKL cblas call.
            cblas_n, // Number of cols of B or C. `n` param of MKL cblas call.
            cblas_k, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
            cblas_alpha, // Scalar `alpha` param of MKL cblas call.
            cblas_a, // Data buffer of A. `a` param of MKL cblas call.
            cblas_lda, // Leading dimension of A. `lda` param of MKL cblas call.
            cblas_b, // Data buffer of B. `b` param of MKL cblas call.
            cblas_ldb, // Leading dimension of B. `ldb` param of MKL cblas call.
            cblas_beta, // Scalar `beta` param of MKL cblas call.
            cblas_c, // Data buffer of C. `c` param of MKL cblas call.
            cblas_ldc // Leading dimension of C. `ldc` param of MKL cblas call.
        );
    }
    //else if(mode == ten_dims.size()-1) {
        //// TTM on last mode
    //}
    else {
        // Variable names are following Algorithm 3.1 from Tensor textbook
        size_t Mk = 1;
        for (size_t i = 0; i<mode; i++){
            Mk = Mk * ten_dims[i];
        }
        size_t Pk = 1;
        for (size_t i = mode+1; i<ten_dims.size(); i++){
            Pk = Pk * ten_dims[i];
        }
        size_t T_stride_len = Mk * ten_dims[mode];
        size_t TO_stride_len = Mk * out_ten_dims[mode];
        for(size_t l = 0; l < Pk; l++){
            MKL_INT cblas_m = (MKL_INT) Mk;
            MKL_INT cblas_k = (MKL_INT) ten_dims[mode]; // Or mat_dims[1]
            MKL_INT cblas_n = (MKL_INT) mat_dims[0];
            double cblas_alpha = 1.0;
            double cblas_beta = 0.0;
            double* cblas_a = T.data_ptr + T_stride_len * l;
            MKL_INT cblas_lda = (MKL_INT) Mk;
            double* cblas_b = M.data_ptr;
            MKL_INT cblas_ldb = (MKL_INT) mat_dims[0];
            double* cblas_c = TO.data_ptr + TO_stride_len * l; 
            MKL_INT cblas_ldc = (MKL_INT) Mk;
          
            cblas_dgemm(
                CblasColMajor, // Column major order. `Layout` parameter of MKL cblas call.
                CblasNoTrans, // A matrix is not transpose. `transa` param of MKL cblas call.
                CblasTrans, // B matrix is transpose. `transb` param of MKL cblas call.
                cblas_m, // Number of rows of A or C. `m` param of MKL cblas call.
                cblas_n, // Number of cols of B or C. `n` param of MKL cblas call.
                cblas_k, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
                cblas_alpha, // Scalar `alpha` param of MKL cblas call.
                cblas_a, // Data buffer of A. `a` param of MKL cblas call.
                cblas_lda, // Leading dimension of A. `lda` param of MKL cblas call.
                cblas_b, // Data buffer of B. `b` param of MKL cblas call.
                cblas_ldb, // Leading dimension of B. `ldb` param of MKL cblas call.
                cblas_beta, // Scalar `beta` param of MKL cblas call.
                cblas_c, // Data buffer of C. `c` param of MKL cblas call.
                cblas_ldc // Leading dimension of C. `ldc` param of MKL cblas call.
            );
            
        }

    }

    return TO;
}

Tensor ttm_parfor(Tensor& T, Matrix& M, size_t mode){
    std::vector<size_t> ten_dims = T.getdims();
    std::vector<size_t> mat_dims = M.getdims();
    assert(mat_dims[1] == ten_dims[mode]);

    std::vector<size_t> out_ten_dims(ten_dims);
    out_ten_dims[mode] = mat_dims[0];
    size_t buflen = 1;
    for (size_t i = 0; i<out_ten_dims.size(); i++) buflen = buflen * out_ten_dims[i];

    Tensor TO(buflen, out_ten_dims.size(), out_ten_dims);

    if(mode == 0) {
        // TTM on first mode — identical to ttm_loop
        MKL_INT cblas_m = (MKL_INT) mat_dims[0];
        MKL_INT cblas_k = (MKL_INT) ten_dims[mode];
        MKL_INT cblas_n = 1;
        for (size_t i = mode+1; i<out_ten_dims.size(); i++){
            cblas_n = cblas_n * (MKL_INT) out_ten_dims[i];
        }
        double cblas_alpha = 1.0;
        double cblas_beta = 0.0;
        double* cblas_a = M.data_ptr;
        MKL_INT cblas_lda = (MKL_INT) mat_dims[0];
        double* cblas_b = T.data_ptr;
        MKL_INT cblas_ldb = (MKL_INT) ten_dims[0];
        double* cblas_c = TO.data_ptr;
        MKL_INT cblas_ldc = (MKL_INT) out_ten_dims[0];

        cblas_dgemm(
            CblasColMajor,
            CblasNoTrans,
            CblasNoTrans,
            cblas_m,
            cblas_n,
            cblas_k,
            cblas_alpha,
            cblas_a,
            cblas_lda,
            cblas_b,
            cblas_ldb,
            cblas_beta,
            cblas_c,
            cblas_ldc
        );
    }
    else {
        // Variable names are following Algorithm 3.1 from Tensor textbook
        size_t Mk = 1;
        for (size_t i = 0; i<mode; i++){
            Mk = Mk * ten_dims[i];
        }
        size_t Pk = 1;
        for (size_t i = mode+1; i<ten_dims.size(); i++){
            Pk = Pk * ten_dims[i];
        }
        size_t T_stride_len = Mk * ten_dims[mode];
        size_t TO_stride_len = Mk * out_ten_dims[mode];

#pragma omp parallel
        {
            mkl_set_num_threads_local(1);
#pragma omp for
            for(size_t l = 0; l < Pk; l++){
                MKL_INT cblas_m = (MKL_INT) Mk;
                MKL_INT cblas_k = (MKL_INT) ten_dims[mode];
                MKL_INT cblas_n = (MKL_INT) mat_dims[0];
                double cblas_alpha = 1.0;
                double cblas_beta = 0.0;
                double* cblas_a = T.data_ptr + T_stride_len * l;
                MKL_INT cblas_lda = (MKL_INT) Mk;
                double* cblas_b = M.data_ptr;
                MKL_INT cblas_ldb = (MKL_INT) mat_dims[0];
                double* cblas_c = TO.data_ptr + TO_stride_len * l;
                MKL_INT cblas_ldc = (MKL_INT) Mk;

                cblas_dgemm(
                    CblasColMajor,
                    CblasNoTrans,
                    CblasTrans,
                    cblas_m,
                    cblas_n,
                    cblas_k,
                    cblas_alpha,
                    cblas_a,
                    cblas_lda,
                    cblas_b,
                    cblas_ldb,
                    cblas_beta,
                    cblas_c,
                    cblas_ldc
                );
            }
            mkl_set_num_threads_local(0);
        }
    }

    return TO;
}
/* TODO: modify to have an m_transpose flag here. Ensure correct dimension checking and whatnot. */
Tensor ttm(Tensor& T, Matrix& M, size_t mode, bool M_transpose=false){
    std::vector<size_t> ten_dims = T.getdims();
    std::vector<size_t> mat_dims = M.getdims();
    if(M_transpose){
      assert(mat_dims[0] == ten_dims[mode]);
      // mat_dims = [mat_dims[1], mat_dims[0]];
    }
    else {
      assert(mat_dims[1] == ten_dims[mode]);
    }
    

    std::vector<size_t> out_ten_dims(ten_dims);
    out_ten_dims[mode] = (M_transpose) ? mat_dims[1] : mat_dims[0];
    size_t buflen = 1;
    for (size_t i = 0; i<out_ten_dims.size(); i++) buflen = buflen * out_ten_dims[i];

    Tensor TO(buflen, out_ten_dims.size(), out_ten_dims);

    #ifdef _MEMPRINT
    std::cout << "ttm" << std::endl;
    std::cout << "T Pointing to: " << T.data_ptr << std::endl;
    std::cout << "M Pointing to: " << M.data_ptr << std::endl;
    std::cout << "TO Pointing to: " << TO.data_ptr << std::endl;
    #endif

    if(mode == 0) {
        // TTM on first mode
        CBLAS_TRANSPOSE transa = (M_transpose) ? CblasTrans : CblasNoTrans;
        CBLAS_TRANSPOSE transb = CblasNoTrans;
        MKL_INT cblas_m = (MKL_INT) (M_transpose) ? mat_dims[1] : mat_dims[0];
        MKL_INT cblas_k = (MKL_INT) ten_dims[mode]; // Or mat_dims[1]
        MKL_INT cblas_n = 1;
        for (size_t i = mode+1; i<out_ten_dims.size(); i++){
            cblas_n = cblas_n * (MKL_INT) out_ten_dims[i];
        }
        double cblas_alpha = 1.0;
        double cblas_beta = 0.0;
        double* cblas_a = M.data_ptr;
        MKL_INT cblas_lda = (MKL_INT) mat_dims[0];
        double* cblas_b = T.data_ptr;
        MKL_INT cblas_ldb = (MKL_INT) ten_dims[0];
        double* cblas_c = TO.data_ptr; 
        MKL_INT cblas_ldc = (MKL_INT) (M_transpose) ? mat_dims[1]: mat_dims[0] ; // Number of rows of the matrix
                                         
        cblas_dgemm(
            CblasColMajor, // Column major order. `Layout` parameter of MKL cblas call.
            transa, // A matrix is not transpose. `transa` param of MKL cblas call.
            transb, // B matrix is not transpose. `transb` param of MKL cblas call.
            cblas_m, // Number of rows of A or C. `m` param of MKL cblas call.
            cblas_n, // Number of cols of B or C. `n` param of MKL cblas call.
            cblas_k, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
            cblas_alpha, // Scalar `alpha` param of MKL cblas call.
            cblas_a, // Data buffer of A. `a` param of MKL cblas call.
            cblas_lda, // Leading dimension of A. `lda` param of MKL cblas call.
            cblas_b, // Data buffer of B. `b` param of MKL cblas call.
            cblas_ldb, // Leading dimension of B. `ldb` param of MKL cblas call.
            cblas_beta, // Scalar `beta` param of MKL cblas call.
            cblas_c, // Data buffer of C. `c` param of MKL cblas call.
            cblas_ldc // Leading dimension of C. `ldc` param of MKL cblas call.
        );
    }
    else {
        // Variable names are following Algorithm 3.1 from Tensor textbook
        size_t Mk = 1;
        for (size_t i = 0; i<mode; i++){
            Mk = Mk * ten_dims[i];
        }
        size_t Pk = 1;
        for (size_t i = mode+1; i<ten_dims.size(); i++){
            Pk = Pk * ten_dims[i];
        }
        //size_t T_stride_len = Mk * ten_dims[mode];
        //size_t TO_stride_len = Mk * out_ten_dims[mode];

        // MKL Strided Batched BLAS documentation: 
        // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2023-0/cblas-gemm-batch-strided.html
        CBLAS_TRANSPOSE transa = CblasNoTrans;
        CBLAS_TRANSPOSE transb = (M_transpose) ? CblasNoTrans : CblasTrans; // Inverted because normally you multiply by M^T. See algorithm 3.1 of tensor textbook
        MKL_INT cblas_m = (MKL_INT) Mk;
        MKL_INT cblas_k = (MKL_INT) ten_dims[mode]; // Or mat_dims[1]
        MKL_INT cblas_n = (MKL_INT) (M_transpose) ? mat_dims[1] : mat_dims[0];
        double cblas_alpha = 1.0;
        double cblas_beta = 0.0;
        double* cblas_a = T.data_ptr;
        MKL_INT cblas_lda = (MKL_INT) Mk;
        MKL_INT cblas_stridea = (MKL_INT) (Mk * ten_dims[mode]);
        double* cblas_b = M.data_ptr;
        MKL_INT cblas_ldb = (MKL_INT) mat_dims[0];
        MKL_INT cblas_strideb = 0;
        double* cblas_c = TO.data_ptr; 
        MKL_INT cblas_ldc = (MKL_INT) Mk;
        MKL_INT cblas_stridec = (MKL_INT) (Mk * out_ten_dims[mode]);
        MKL_INT cblas_batch_size = (MKL_INT) Pk;

        cblas_dgemm_batch_strided(
            CblasColMajor, // Column major order. `Layout` parameter of MKL cblas call.
            transa, // A matrix is not transpose. `transa` param of MKL cblas call.
            transb, // B matrix is transpose. `transb` param of MKL cblas call.
            cblas_m, // Number of rows of A or C. `m` param of MKL cblas call.
            cblas_n, // Number of cols of B or C. `n` param of MKL cblas call.
            cblas_k, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
            cblas_alpha, // Scalar `alpha` param of MKL cblas call.
            cblas_a, // Data buffer of A. `a` param of MKL cblas call.
            cblas_lda, // Leading dimension of A. `lda` param of MKL cblas call.
            cblas_stridea,
            cblas_b, // Data buffer of B. `b` param of MKL cblas call.
            cblas_ldb, // Leading dimension of B. `ldb` param of MKL cblas call.
            cblas_strideb,
            cblas_beta, // Scalar `beta` param of MKL cblas call.
            cblas_c, // Data buffer of C. `c` param of MKL cblas call.
            cblas_ldc, // Leading dimension of C. `ldc` param of MKL cblas call.
            cblas_stridec,
            cblas_batch_size
        );

    }
    
    return TO;
}

Tensor ttm_to_existing_buffer(const Tensor& T, Matrix& M, size_t mode, Tensor& TO){
    std::vector<size_t> ten_dims = T.dims;
    //auto ten_dims = T.getdims();
    std::vector<size_t> mat_dims = M.getdims();
    assert(mat_dims[1] == ten_dims[mode]);

    std::vector<size_t> out_ten_dims = TO.dims;
    //auto out_ten_dims = TO.getdims();
    //out_ten_dims[mode] = mat_dims[0];
    //size_t buflen = 1;
    //for (size_t i = 0; i<out_ten_dims.size(); i++) buflen = buflen * out_ten_dims[i];

    //Tensor TO(buflen, out_ten_dims.size(), out_ten_dims);

    #ifdef _MEMPRINT
    std::cout << "ttm" << std::endl;
    std::cout << "T Pointing to: " << T.data_ptr << std::endl;
    std::cout << "M Pointing to: " << M.data_ptr << std::endl;
    std::cout << "TO Pointing to: " << TO.data_ptr << std::endl;
    #endif

    if(mode == 0) {
        // TTM on first mode
        MKL_INT cblas_m = (MKL_INT) mat_dims[0];
        MKL_INT cblas_k = (MKL_INT) ten_dims[mode]; // Or mat_dims[1]
        MKL_INT cblas_n = 1;
        for (size_t i = mode+1; i<out_ten_dims.size(); i++){
            cblas_n = cblas_n * (MKL_INT) out_ten_dims[i];
        }
        double cblas_alpha = 1.0;
        double cblas_beta = 0.0;
        double* cblas_a = M.data_ptr;
        MKL_INT cblas_lda = (MKL_INT) mat_dims[0];
        double* cblas_b = T.data_ptr;
        MKL_INT cblas_ldb = (MKL_INT) ten_dims[0];
        double* cblas_c = TO.data_ptr; 
        MKL_INT cblas_ldc = (MKL_INT) out_ten_dims[0]; // Number of rows of the matrix
                                         
        cblas_dgemm(
            CblasColMajor, // Column major order. `Layout` parameter of MKL cblas call.
            CblasNoTrans, // A matrix is not transpose. `transa` param of MKL cblas call.
            CblasNoTrans, // B matrix is not transpose. `transb` param of MKL cblas call.
            cblas_m, // Number of rows of A or C. `m` param of MKL cblas call.
            cblas_n, // Number of cols of B or C. `n` param of MKL cblas call.
            cblas_k, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
            cblas_alpha, // Scalar `alpha` param of MKL cblas call.
            cblas_a, // Data buffer of A. `a` param of MKL cblas call.
            cblas_lda, // Leading dimension of A. `lda` param of MKL cblas call.
            cblas_b, // Data buffer of B. `b` param of MKL cblas call.
            cblas_ldb, // Leading dimension of B. `ldb` param of MKL cblas call.
            cblas_beta, // Scalar `beta` param of MKL cblas call.
            cblas_c, // Data buffer of C. `c` param of MKL cblas call.
            cblas_ldc // Leading dimension of C. `ldc` param of MKL cblas call.
        );
    }
    else {
        // Variable names are following Algorithm 3.1 from Tensor textbook
        size_t Mk = 1;
        for (size_t i = 0; i<mode; i++){
            Mk = Mk * ten_dims[i];
        }
        size_t Pk = 1;
        for (size_t i = mode+1; i<ten_dims.size(); i++){
            Pk = Pk * ten_dims[i];
        }
        //size_t T_stride_len = Mk * ten_dims[mode];
        //size_t TO_stride_len = Mk * out_ten_dims[mode];

        // MKL Strided Batched BLAS documentation: 
        // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2023-0/cblas-gemm-batch-strided.html
        MKL_INT cblas_m = (MKL_INT) Mk;
        MKL_INT cblas_k = (MKL_INT) ten_dims[mode]; // Or mat_dims[1]
        MKL_INT cblas_n = (MKL_INT) mat_dims[0];
        double cblas_alpha = 1.0;
        double cblas_beta = 0.0;
        double* cblas_a = T.data_ptr;
        MKL_INT cblas_lda = (MKL_INT) Mk;
        MKL_INT cblas_stridea = (MKL_INT) (Mk * ten_dims[mode]);
        double* cblas_b = M.data_ptr;
        MKL_INT cblas_ldb = (MKL_INT) mat_dims[0];
        MKL_INT cblas_strideb = 0;
        double* cblas_c = TO.data_ptr; 
        MKL_INT cblas_ldc = Mk;
        MKL_INT cblas_stridec = Mk * out_ten_dims[mode];
        MKL_INT cblas_batch_size = Pk;

        cblas_dgemm_batch_strided(
            CblasColMajor, // Column major order. `Layout` parameter of MKL cblas call.
            CblasNoTrans, // A matrix is not transpose. `transa` param of MKL cblas call.
            CblasTrans, // B matrix is transpose. `transb` param of MKL cblas call.
            cblas_m, // Number of rows of A or C. `m` param of MKL cblas call.
            cblas_n, // Number of cols of B or C. `n` param of MKL cblas call.
            cblas_k, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
            cblas_alpha, // Scalar `alpha` param of MKL cblas call.
            cblas_a, // Data buffer of A. `a` param of MKL cblas call.
            cblas_lda, // Leading dimension of A. `lda` param of MKL cblas call.
            cblas_stridea,
            cblas_b, // Data buffer of B. `b` param of MKL cblas call.
            cblas_ldb, // Leading dimension of B. `ldb` param of MKL cblas call.
            cblas_strideb,
            cblas_beta, // Scalar `beta` param of MKL cblas call.
            cblas_c, // Data buffer of C. `c` param of MKL cblas call.
            cblas_ldc, // Leading dimension of C. `ldc` param of MKL cblas call.
            cblas_stridec,
            cblas_batch_size
        );

    }
    printf("Norm difference after TTM: %.16e\n", (T.norm()-TO.norm()) / T.norm() );   
    return TO;
}


Tensor transform(const Tensor& T, std::vector<Matrix> M, std::vector<int> order){
    //printf("[transform]\n");
    assert( M.size() == order.size() );
    for(int i =0; i < order.size(); i++){
        assert( order[i] < T.ndim );
    }

    size_t buflen  = 1;
    for (size_t i = 0; i < T.ndim; i++) {
      buflen = buflen * T.dims[i];
    }
    
    Tensor TO(buflen, T.ndim, T.dims);
    if(M.size() == 1){
        ttm_to_existing_buffer(T, M[0], order[0], TO);
    }
    else{
        Tensor TO_temp(buflen, T.ndim, T.dims);
        //TO_temp = T; // Should be copy
        
        //printf("[transform ]Norm diff: %0.16e\n", (T.norm()-TO_temp.norm())/T.norm());
        ttm_to_existing_buffer(T, M[0], order[0], TO);
        //if (order.size() > 1)  std::swap(TO.data_ptr, TO_temp.data_ptr);

        for(int i=1; i < order.size(); i++){
            std::swap(TO.data_ptr, TO_temp.data_ptr);
            ttm_to_existing_buffer(TO_temp, M[i], order[i], TO);
            //TO.print();
            //if(i < order.size()-1) std::swap(TO.data_ptr, TO_temp.data_ptr);
        }
        TO_temp.clear();
    }
    return TO;
}

std::tuple<Tensor, Matrix, Tensor> slicewise_svd(const Tensor &A, bool verbose=false) {
  size_t r = std::min(A.dims[0], A.dims[1]);

  // Create the variables
  std::vector<size_t> Udims = A.dims;
  Udims[1] = r;
  size_t Ubuflen = std::accumulate(Udims.begin(), Udims.end(), (size_t)1, std::multiplies<size_t>());
  Tensor U(Ubuflen, A.ndim, Udims);

  std::vector<size_t> Vtdims = A.dims;
  Vtdims[0] = r;
  size_t Vtbuflen = std::accumulate(Vtdims.begin(), Vtdims.end(), (size_t)1, std::multiplies<size_t>());
  Tensor Vt(Vtbuflen, A.ndim, Vtdims);
  Matrix S(r*A.nslices, r, A.nslices);

  // Call slice-wise SVDs
#pragma omp parallel
  {
      mkl_set_num_threads_local(1);
      // Temporary slicewise SVD objects
      //Matrix Us(Udims[0] * r, Udims[0], r);
      //Matrix Vst(r * Vtdims[1], r, Vtdims[1]);
      Matrix Us;
      Matrix Vst;
      std::vector<double> s(r);
#pragma omp for
      for (size_t i = 0; i < A.nslices; i++) {

        // Compute the SVD
        //double t0 = omp_get_wtime();
        std::tie(Us, s, Vst) = svd(A.getfrontalslice_copy(i), verbose);
        //double t1 = omp_get_wtime();
        //printf("[slicewise_svd] slice %zu: %.6f s\n", i, t1 - t0);

        // Set the output tensors
        U.setfrontalslice(Us, i);
        S.setcol(s, i);
        Vt.setfrontalslice(Vst, i);
      }

      // Clear temporary stuff
      Us.clear();
      Vst.clear();
      mkl_set_num_threads_local(0);
  }

  return std::make_tuple(std::move(U), std::move(S), std::move(Vt));
}

/* TODO: Need to work around instabilities in MKL SVD batch strided
std::tuple<Tensor, Matrix, Tensor> slicewise_svd_mkl(const Tensor &A, bool verbose=false) {
  size_t r = std::min(A.dims[0], A.dims[1]);

  // Create the variables
  std::vector<size_t> Udims = A.dims;
  Udims[1] = r;
  size_t Ubuflen = std::accumulate(Udims.begin(), Udims.end(), (size_t)1, std::multiplies<size_t>());
  Tensor U(Ubuflen, A.ndim, Udims);

  std::vector<size_t> Vtdims = A.dims;
  Vtdims[0] = r;
  size_t Vtbuflen = std::accumulate(Vtdims.begin(), Vtdims.end(), (size_t)1, std::multiplies<size_t>());
  Tensor Vt(Vtbuflen, A.ndim, Vtdims);
  Matrix S(r*A.nslices, r, A.nslices);

  // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-fortran/2025-0/gesvda-batch-strided.html

  // Input parameters
  size_t nparams  = 16;

  MKL_INT *iparm, *irank;
  iparm = (MKL_INT*) malloc(nparams * sizeof(MKL_INT));
  irank = (MKL_INT*) malloc(A.nslices * sizeof(MKL_INT));

  MKL_INT m, n, lda, stride_a, stride_s, ldu, stride_u, ldvt, stride_vt;
  MKL_INT batch_size, lwork, info;

  double *work, wkopt, tol;

  // Set params
  iparm[0] = 0; // Compute truncated SVD with help of array irank
  iparm[1] = 0; // Only compute singular values
  iparm[2] = 0; // SVD is computed as product of three matrices (should not matter)
  iparm[3] = 0; // Residual not computed

  // Compute all singular values
  for (size_t ii = 0; ii < A.nslices; ii++) {
    irank[ii] = r;
  }
  m          = (MKL_INT) A.dims[0];
  n          = (MKL_INT) A.dims[1];
  lda        = (MKL_INT) A.dims[0];
  stride_a   = m * n;
  stride_s   = (MKL_INT) r;
  ldu        = (MKL_INT) A.dims[0];
  stride_u   = m * m;
  ldvt       = (MKL_INT) r;
  stride_vt  = n * n;
  batch_size = (MKL_INT) A.nslices;
  tol        = 0.0;

  // Workspace query
  lwork = -1;

  dgesvda_batch_strided(
    iparm,        // iparm: Options for truncated SVD
    irank,        // irank: Specifies ranks to compute for each batch
    &m,           // m: No. of rows in the matrices A_i
    &n,           // n: No. of columns in the matrices A_i
    A.data_ptr,   // A: Array of input matrices A_i
    &lda,         // lda: Leading dimension of A_i
    &stride_a,    // stride_a: Stride between two A_i matrices
    S.data_ptr,   // S: Array containing the S_i matrices
    &stride_s,    // stride_s: Stride between two S_i matrices
    U.data_ptr,   // U: Array to hold U_i matrices (not needed)
    &ldu,         // ldu: Leading dimension of U_i
    &stride_u,    // stride_u: Stride between two U_i matrices
    Vt.data_ptr,  // Vt: Array to hold Vt_i matrices (not needed)
    &ldvt,        // ldvt: Leading dimension of Vt_i
    &stride_vt,   // stride_vt: Stride between two Vt_i matrices
    &tol,         // tolerance: Used for stopping SVD (not referenced)
    nullptr,      // residual: Store residuals here (not referenced)
    &wkopt,       // work: Scratch space
    &lwork,       // lwork: Dimension of the array work
    &batch_size,  // batch_size: No. of problems in a batch
    &info         // info: Exit code.
  );

  lwork = (MKL_INT) wkopt;
  work  = (double*) malloc(lwork * sizeof(double));

  if (verbose) {
    std::cout << "Size of the work array: " << lwork << std::endl;
  }

  // Compute the batch SVD
  dgesvda_batch_strided(
    iparm,        // iparm: Options for truncated SVD
    irank,        // irank: Specifies ranks to compute for each batch
    &m,            // m: No. of rows in the matrices A_i
    &n,            // n: No. of columns in the matrices A_i
    A.data_ptr,   // A: Array of input matrices A_i
    &lda,          // lda: Leading dimension of A_i
    &stride_a,     // stride_a: Stride between two A_i matrices
    S.data_ptr,   // S: Array containing the S_i matrices
    &stride_s,     // stride_s: Stride between two S_i matrices
    U.data_ptr,   // U: Array to hold U_i matrices (not needed)
    &ldu,          // ldu: Leading dimension of U_i
    &stride_u,     // stride_u: Stride between two U_i matrices
    Vt.data_ptr,  // Vt: Array to hold Vt_i matrices (not needed)
    &ldvt,         // ldvt: Leading dimension of Vt_i
    &stride_vt,    // stride_vt: Stride between two Vt_i matrices
    &tol,          // tolerance: Used for stopping SVD (not referenced)
    nullptr,      // residual: Store residuals here (not referenced)
    work,         // work: Scratch space
    &lwork,       // lwork: Dimension of the array work
    &batch_size,   // batch_size: No. of problems in a batch
    &info          // info: Exit code.
  );

  // Free temporaries
  free(work);
  free(iparm);
  free(irank);

  return std::make_tuple(std::move(U), std::move(S), std::move(Vt));
}
*/

// slicewise_svd_seq: sequential variant of slicewise_svd for benchmarking purposes.
// Processes one slice at a time (no OMP parallelism), so each dgesvd call inside
// svd() runs with all available MKL threads. Contrast with slicewise_svd which
// runs OMP threads in parallel each doing a single-threaded dgesvd.
std::tuple<Tensor, Matrix, Tensor> slicewise_svd_seq(const Tensor &A, bool verbose=false) {
  size_t r = std::min(A.dims[0], A.dims[1]);

  std::vector<size_t> Udims = A.dims;
  Udims[1] = r;
  size_t Ubuflen = std::accumulate(Udims.begin(), Udims.end(), (size_t)1, std::multiplies<size_t>());
  Tensor U(Ubuflen, A.ndim, Udims);

  std::vector<size_t> Vtdims = A.dims;
  Vtdims[0] = r;
  size_t Vtbuflen = std::accumulate(Vtdims.begin(), Vtdims.end(), (size_t)1, std::multiplies<size_t>());
  Tensor Vt(Vtbuflen, A.ndim, Vtdims);
  Matrix S(r*A.nslices, r, A.nslices);

  Matrix Us;
  Matrix Vst;
  std::vector<double> s(r);

  //printf("[slicewise_svd_seq] mkl_get_max_threads = %d, mkl_domain_get_max_threads(LAPACK) = %d\n",
  //       mkl_get_max_threads(), mkl_domain_get_max_threads(MKL_DOMAIN_LAPACK));

  //double t0, t1;
  for (size_t i = 0; i < A.nslices; i++) {
    //t0 = omp_get_wtime();
    std::tie(Us, s, Vst) = svd(A.getfrontalslice_copy(i), verbose);
    //t1 = omp_get_wtime();
    //printf("[slicewise_svd_seq] slice %zu: %.6f s\n", i, t1 - t0);
    U.setfrontalslice(Us, i);
    S.setcol(s, i);
    Vt.setfrontalslice(Vst, i);
  }

  Us.clear();
  Vst.clear();

  return std::make_tuple(std::move(U), std::move(S), std::move(Vt));
}

std::tuple<Tensor, Matrix, Tensor> slicewise_svdx(const Tensor &A, size_t k,
                                                    bool verbose=false) {
  // Create the variables
  std::vector<size_t> Udims = A.dims;
  Udims[1] = k;
  size_t Ubuflen = std::accumulate(Udims.begin(), Udims.end(), (size_t)1, std::multiplies<size_t>());
  Tensor U(Ubuflen, A.ndim, Udims);

  std::vector<size_t> Vtdims = A.dims;
  Vtdims[0] = k;
  size_t Vtbuflen = std::accumulate(Vtdims.begin(), Vtdims.end(), (size_t)1, std::multiplies<size_t>());
  Tensor Vt(Vtbuflen, A.ndim, Vtdims);

  Matrix S(k*A.nslices, k, A.nslices);

  // Call slice-wise SVDs
#pragma omp parallel
  {
    mkl_set_num_threads_local(1);
    // Temporary slicewise SVD objects
    //Matrix Us(Udims[0] * k, Udims[0], k);
    //Matrix Vst(k * Vtdims[1], k, Vtdims[1]);
    Matrix Us;
    Matrix Vst;
    std::vector<double> s(k);
#pragma omp for
    for (size_t i = 0; i < A.nslices; i++) {

        // Compute the SVD
        std::tie(Us, s, Vst) = svdx(A.getfrontalslice_copy(i), k, verbose);

        // Set the output tensors
        U.setfrontalslice(Us, i);
        S.setcol(s, i);
        Vt.setfrontalslice(Vst, i);
    }

    // Clear temporary stuff
    Us.clear();
    Vst.clear();
    mkl_set_num_threads_local(0);
  }

  return std::make_tuple(std::move(U), std::move(S), std::move(Vt));
}

Matrix slicewise_svdvals(const Tensor &A, bool verbose=false) {
  size_t r = std::min(A.dims[0], A.dims[1]);
  Matrix S(r*A.nslices, r, A.nslices);

  // Call slice-wise SVD values
#pragma omp parallel
  {
      mkl_set_num_threads_local(1);
      // Temporary slicewise SVD objects
      std::vector<double> s(r);
#pragma omp for
      for (size_t i = 0; i < A.nslices; i++) {

        // Compute the SVD
        s = svdvals(A.getfrontalslice_copy(i), verbose);

        // Set the output tensors
        S.setcol(s, i);
      }
      mkl_set_num_threads_local(0);
  }

  return S;
}

/* TODO: Need to work around instabilities in MKL SVD batch strided
Matrix slicewise_svdvals_mkl(const Tensor &A, bool verbose=false) {
  size_t r = std::min(A.dims[0], A.dims[1]);
  Matrix S(r*A.nslices, r, A.nslices);

  // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-fortran/2025-0/gesvda-batch-strided.html

  // Input parameters
  size_t nparams = 16;

  MKL_INT *iparm, *irank;
  iparm = (MKL_INT*) malloc(nparams * sizeof(MKL_INT));
  irank = (MKL_INT*) malloc(A.nslices * sizeof(MKL_INT));

  MKL_INT m, n, lda, stride_a, stride_s, ldu, stride_u, ldvt, stride_vt;
  MKL_INT batch_size, lwork, info;

  double *work, wkopt, tol;

  // Set params
  iparm[0] = 0; // Compute truncated SVD with help of array irank
  iparm[1] = 1; // Only compute singular values
  iparm[2] = 0; // SVD is computed as product of three matrices (should not matter)
  iparm[3] = 0; // Residual not computed

  // Compute all singular values
  for (size_t ii = 0; ii < A.nslices; ii++) {
    irank[ii] = r;
  }
  m          = (MKL_INT) A.dims[0];
  n          = (MKL_INT) A.dims[1];
  lda        = (MKL_INT) A.dims[0];
  stride_a   = m * n;
  stride_s   = (MKL_INT) r;
  ldu        = (MKL_INT) A.dims[0];
  stride_u   = m * m;
  ldvt       = (MKL_INT) r;
  stride_vt  = n * n;
  batch_size = (MKL_INT) A.nslices;
  tol        = 0.0;

  // Workspace query
  lwork = -1;

  dgesvda_batch_strided(
    iparm,        // iparm: Options for truncated SVD
    irank,        // irank: Specifies ranks to compute for each batch
    &m,           // m: No. of rows in the matrices A_i
    &n,           // n: No. of columns in the matrices A_i
    A.data_ptr,   // A: Array of input matrices A_i
    &lda,         // lda: Leading dimension of A_i
    &stride_a,    // stride_a: Stride between two A_i matrices
    S.data_ptr,   // S: Array containing the S_i matrices
    &stride_s,    // stride_s: Stride between two S_i matrices
    nullptr,      // U: Array to hold U_i matrices (not needed)
    &ldu,         // ldu: Leading dimension of U_i
    &stride_u,    // stride_u: Stride between two U_i matrices
    nullptr,      // Vt: Array to hold Vt_i matrices (not needed)
    &ldvt,        // ldvt: Leading dimension of Vt_i
    &stride_vt,   // stride_vt: Stride between two Vt_i matrices
    &tol,         // tolerance: Used for stopping SVD (not referenced)
    nullptr,      // residual: Store residuals here (not referenced)
    &wkopt,       // work: Scratch space
    &lwork,       // lwork: Dimension of the array work
    &batch_size,  // batch_size: No. of problems in a batch
    &info         // info: Exit code.
  );

  lwork = (MKL_INT) wkopt;
  work  = (double*) malloc(lwork * sizeof(double));

  if (verbose) {
    std::cout << "Size of the work array: " << lwork << std::endl;
  }

  // Compute the batch SVD
  dgesvda_batch_strided(
    iparm,        // iparm: Options for truncated SVD
    irank,        // irank: Specifies ranks to compute for each batch
    &m,           // m: No. of rows in the matrices A_i
    &n,           // n: No. of columns in the matrices A_i
    A.data_ptr,   // A: Array of input matrices A_i
    &lda,         // lda: Leading dimension of A_i
    &stride_a,    // stride_a: Stride between two A_i matrices
    S.data_ptr,   // S: Array containing the S_i matrices
    &stride_s,    // stride_s: Stride between two S_i matrices
    nullptr,      // U: Array to hold U_i matrices (not needed)
    &ldu,         // ldu: Leading dimension of U_i
    &stride_u,    // stride_u: Stride between two U_i matrices
    nullptr,      // Vt: Array to hold Vt_i matrices (not needed)
    &ldvt,        // ldvt: Leading dimension of Vt_i
    &stride_vt,   // stride_vt: Stride between two Vt_i matrices
    &tol,         // tolerance: Used for stopping SVD (not referenced)
    nullptr,      // residual: Store residuals here (not referenced)
    work,         // work: Scratch space
    &lwork,       // lwork: Dimension of the array work
    &batch_size,  // batch_size: No. of problems in a batch
    &info         // info: Exit code.
  );

  // Free temporaries
  free(work);
  free(iparm);
  free(irank);

  return S;
}
*/

std::tuple<JaggedTensor, JaggedMatrix, JaggedTensor> truncate_factors(
  const Tensor &U, const Matrix &S, const Tensor &Vt, std::vector<size_t> ks) {
  // Create the variables
  size_t Uk_fixed_dim = U.dims[0];
  size_t Uk_buflen    = 0;
  for (size_t r = 0; r < ks.size(); r++) {
    Uk_buflen += Uk_fixed_dim * ks[r];
  }
  JaggedTensor Uk(Uk_buflen, Uk_fixed_dim, ks);

  size_t Vkt_fixed_dim = Vt.dims[1];
  size_t Vkt_buflen    = 0;
  for (size_t r = 0; r < ks.size(); r++) {
    Vkt_buflen += Vkt_fixed_dim * ks[r];
  }
  JaggedTensor Vkt(Vkt_buflen, Vkt_fixed_dim, ks, true);

  size_t Sk_buflen = std::accumulate(ks.begin(), ks.end(), (size_t) 0);
  JaggedMatrix Sk(Sk_buflen, ks);

  // Truncate the factors
#pragma omp parallel
  {
    // Temporary slicewise SVD objects
    Matrix Us, Uks;
    Matrix Vst, Vkst;
#pragma omp for
    for (size_t i = 0; i < ks.size(); i++) {
      if (ks[i] > 0) {
        // Get copies to the full tensors
        // TODO: need to modify interface to get views of const Tensor
        Us  = U.getfrontalslice_copy(i);
        Vst = Vt.getfrontalslice_copy(i);

        // Note: U matrix need not be copied (can be optimised later)
        // Vt matrix needs to be copied (due to column-major ordering)
        Uks  = Matrix(Uk_fixed_dim * ks[i], Uk_fixed_dim, ks[i]);
        Vkst = Matrix(ks[i] * Vkt_fixed_dim, ks[i], Vkt_fixed_dim);

        for (size_t rr = 0; rr < ks[i]; rr++) {
          Uks.setcol(Us.getcol(rr), rr);
          Vkst.setrow(Vst.getrow(rr), rr);
        }

        std::vector<double> s = S.getcol(i);
        s.resize(ks[i]);

        // Set the output tensors
        Uk.setfrontalslice(Uks, i);
        Sk.setcol(s, i);
        Vkt.setfrontalslice(Vkst, i);
      }
    }

    // Clear temporary stuff
    Uks.clear();
    Vkst.clear();
    Us.clear();
    Vst.clear();
  }

  return std::make_tuple(std::move(Uk), std::move(Sk), std::move(Vkt));
}

std::tuple<JaggedTensor, JaggedMatrix, JaggedTensor> slicewise_svdks(
  const Tensor &A, std::vector<size_t> ks, bool verbose=false) {
  // Create the variables
  size_t U_fixed_dim = A.dims[0];
  size_t U_buflen    = 0;
  for (size_t r = 0; r < ks.size(); r++) {
    U_buflen += U_fixed_dim * ks[r];
  }
  JaggedTensor U(U_buflen, U_fixed_dim, ks);

  size_t Vt_fixed_dim = A.dims[1];
  size_t Vt_buflen    = 0;
  for (size_t r = 0; r < ks.size(); r++) {
    Vt_buflen += Vt_fixed_dim * ks[r];
  }
  JaggedTensor Vt(Vt_buflen, Vt_fixed_dim, ks, true);

  size_t S_buflen = std::accumulate(ks.begin(), ks.end(), (size_t) 0);
  JaggedMatrix S(S_buflen, ks);

  // Call slice-wise SVDs
#pragma omp parallel
  {
    mkl_set_num_threads_local(1);
    // Temporary slicewise SVD objects
    Matrix Us;
    Matrix Vst;
#pragma omp for
    for (size_t i = 0; i < A.nslices; i++) {
      if (ks[i] > 0) {
        std::vector<double> s(ks[i]);

        // Compute the SVD
        std::tie(Us, s, Vst) = svdx(A.getfrontalslice_copy(i), ks[i], verbose);

        // Set the output tensors
        U.setfrontalslice(Us, i);
        S.setcol(s, i);
        Vt.setfrontalslice(Vst, i);
      }
    }

    // Clear temporary stuff
    Us.clear();
    Vst.clear();
    mkl_set_num_threads_local(0);
  }

  return std::make_tuple(std::move(U), std::move(S), std::move(Vt));
}

std::tuple<JaggedTensor, JaggedMatrix, JaggedTensor> slicewise_svd_thr(
  const Tensor &A, double tol, bool verbose=false) {

  #pragma omp barrier
  double t0, t1;
  t0 = omp_get_wtime();

  // STAGE 0: Preprocessing
  //Tensor A_copy(A); // call a copy tensor
  Tensor A_copy(A.buflen, A.ndim, A.dims);

  /*
#pragma omp for
  for (size_t ii = 0; ii < A.nslices; ii++) {
    Matrix As = A.getfrontalslice_copy(ii);
    A_copy.setfrontalslice(A.getfrontalslice_copy(ii), ii);
    As.clear();
  }
  */

  // Scale the data
  // Get the machine constants
  double eps = dlamch("P");
  double smlnum = std::sqrt(dlamch("S")) / eps;
  double bignum = 1.0 / smlnum;

  //std::cout << eps << " " << smlnum << " " << bignum << std::endl;
  // Scale A if max element outside range [smlnum, bignum]
  lapack_int li_buflen = A_copy.buflen;
  lapack_int li_one = 1, li_zero = 0;
  lapack_int info = 0;
  // Get max(abs(a(i,j)))
  double anrm = dlange("M", &li_buflen, &li_one, 
                  A_copy.data_ptr, &li_buflen, nullptr);

  bool lscl = false;
  if (anrm > 0.0 && anrm < smlnum) {
    lscl = true;
    //std::cout << "Reached SMLNUM" << std::endl;
    dlascl(
      "G",              // G: A is a full matrix.
      &li_zero,         // KL: Not referenced.
      &li_zero,         // KU: Not referenced.
      &anrm,            // CFROM: Matrix scaled as A(i, j) * CTO/CFROM.
      &smlnum,          // CTO: Matrix scaled as A(i, j) * CTO/CFROM.
      &li_buflen,       // M: No. of rows of the matrix. Treat as a long array.
      &li_one,          // N: No. of columns of the matrix. Treat as a long array.
      A_copy.data_ptr,  // A: The data array.
      &li_buflen,       // LDA: Leading dimension of A.
      &info             // INFO: Exit code.
    );
  } else if (anrm > bignum) {
    lscl = true;
    //std::cout << "Reached BIGNUM" << std::endl;
    dlascl( 
      "G",              // G: A is a full matrix.
      &li_zero,         // KL: Not referenced.
      &li_zero,         // KU: Not referenced.
      &anrm,            // CFROM: Matrix scaled as A(i, j) * CTO/CFROM.
      &bignum,          // CTO: Matrix scaled as A(i, j) * CTO/CFROM.
      &li_buflen,       // M: No. of rows of the matrix. Treat as a long array.    ,
      &li_one,          // N: No. of columns of the matrix. Treat as a long array.
      A_copy.data_ptr,  // A: The data array.
      &li_buflen,       // LDA: Leading dimension of A.
      &info             // INFO: Exit code.
    );
  }

  #pragma omp barrier
  t1 = omp_get_wtime();
  double pre_time = t1 - t0;

  if (verbose) {
    std::cout << "Maximum entry in tensor: " << anrm << std::endl;
    if (lscl) {
      printf("Exit code for DLASCL: %d\n", info);
      double anrm2 = dlange("M", &li_buflen, &li_one, 
                      A_copy.data_ptr, &li_buflen, nullptr);
      std::cout << "Maximum entry in tensor: " << anrm2 << std::endl;
    }
  }

  #pragma omp barrier
  double qr_time = 0.0, brd_time = 0.0, svd_time = 0.0;
  t0 = omp_get_wtime(); 

  // STAGE 1: Compute the singular values, thresholds, and save computations
  // Get dimensions and workspace for paths
  lapack_int m = A_copy.dims[0];
  lapack_int n = A_copy.dims[1];
  
  lapack_int li_opt = 6;
  lapack_int mnthr = ilaenv(&li_opt, "DGESVD", "VV", &m, &n, &li_zero, &li_zero);
  lapack_int minmn = std::min(m, n);

  lapack_int qrwork = 0, brdwork = 0;
  lapack_int dbdsvdwork = 0; // Only for svdvals

  if (m >= n) {
    if (m >= mnthr) { // Path 1 : M >> N (approx M >= 1.6 N)
      // Workspace query for QR stage
      lapack_int qr_info, qr_lwork;
      double qr_wkopt;

      qr_lwork = -1;
      dgeqrf(&m, &n, nullptr, &m, nullptr, &qr_wkopt, &qr_lwork, &qr_info);
      qrwork = (lapack_int) qr_wkopt;

      // Workspace query for bidiagonal reduction stage
      lapack_int brd_info, brd_lwork;
      double brd_wkopt;

      brd_lwork = -1;
      dgebrd(&m, &n, nullptr, &m, nullptr, nullptr, nullptr, nullptr, 
        &brd_wkopt, &brd_lwork, &brd_info);
      brdwork = (lapack_int) brd_wkopt;

      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork  = 4*n;
    } else { // Path 2 : M >= N
      // Workspace query for bidiagonal reduction stage
      lapack_int brd_info, brd_lwork;
      double brd_wkopt;

      brd_lwork = -1;
      dgebrd(&m, &n, nullptr, &m, nullptr, nullptr, nullptr, nullptr, 
        &brd_wkopt, &brd_lwork, &brd_info);
      brdwork = (lapack_int) brd_wkopt;

      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork  = 4*n;
    }
  } else {
    if (n >= mnthr) { // Path 1t : N >> M (approx N >= 1.6 M)
      // Workspace query for QR stage
      lapack_int qr_info, qr_lwork;
      double qr_wkopt;

      qr_lwork = -1;
      dgelqf(&m, &n, nullptr, &m, nullptr, &qr_wkopt, &qr_lwork, &qr_info);
      qrwork = (lapack_int) qr_wkopt;

      // Workspace query for bidiagonal reduction stage
      lapack_int brd_info, brd_lwork;
      double brd_wkopt;

      brd_lwork = -1;
      dgebrd(&m, &n, nullptr, &m, nullptr, nullptr, nullptr, nullptr, 
        &brd_wkopt, &brd_lwork, &brd_info);
      brdwork = (lapack_int) brd_wkopt;

      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork  = 4*m;
    } else { // Path 2t : N >= M
      // Workspace query for bidiagonal reduction stage
      lapack_int brd_info, brd_lwork;
      double brd_wkopt;

      brd_lwork = -1;
      dgebrd(&m, &n, nullptr, &m, nullptr, nullptr, nullptr, nullptr, 
        &brd_wkopt, &brd_lwork, &brd_info);
      brdwork = (lapack_int) brd_wkopt;

      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork  = 4*m;
    }
  }

  if (verbose) {
    std::cout << "Stage 1: Workspace query outputs:" << std::endl;
    std::cout << "QR stage     : " << qrwork << std::endl;
    std::cout << "BRD stage    : " << brdwork << std::endl;
    std::cout << "DBDSVD stage : " << dbdsvdwork << std::endl;
  }

  // Saved temporaries
  double *tau, *taup, *tauq; // Norms of householder reflectors
  double *Tmats;             // Copying over the R/L if a QR is used
  double *Dvecs, *Evecs;     // Diagonal and Sup/subdiagonal vectors

  // Tensor traversal
  size_t slice_size = m*n;            // Strides for a slice of the tensor
  size_t nslices    = A_copy.nslices; // No. of slices of the tensor

  // Full singular values matrix
  Matrix Sfull(minmn*nslices, minmn, nslices);

  // Padding for s vector in DBDSVDX call
  size_t pad = 1;

  // Loop through the slices and compute singular values
  if (m >= n) {
    if (m >= mnthr) { // Path 1
      /*
        A = Q * R = Q * ( QB * B * PB**T )
                  = Q * ( QB * ( UB * S * VB**T ) * PB**T )
        U = Q * QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 1: Path 1" << std::endl;

      // QR stage      
      tau = (double*) malloc(minmn * nslices * sizeof(double));

      // BRD stage
      Tmats = (double*) malloc(n * n * nslices * sizeof(double));
      tauq  = (double*) malloc(minmn * nslices * sizeof(double));
      taup  = (double*) malloc(minmn * nslices * sizeof(double));
      Dvecs = (double*) malloc(minmn * nslices * sizeof(double));
      Evecs = (double*) malloc((minmn-1) * nslices * sizeof(double));

      // Set the triangle matrices to zero
      std::memset(Tmats, 0.0, n * n * nslices * sizeof(double));

#pragma omp parallel
      {
        // Capture thread id
        int tid = omp_get_thread_num();

        // Create temporaries
        // QR stage
        double* workqr = (double*) malloc(qrwork * sizeof(double));

        // BRD stage
        double* workbrd  = (double*) malloc(brdwork * sizeof(double));

        // DBSVD stage
        double* workdbdsvd;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          // Copy over a slice
          Matrix As = A.getfrontalslice_copy(i);
          A_copy.setfrontalslice(A.getfrontalslice_copy(i), i);
          As.clear();

          //#pragma omp barrier
          double t0_qr = omp_get_wtime();

          // QR stage
          double* slice_loc = A_copy.data_ptr + (i * slice_size);
          double* tau_loc   = tau + (i * minmn);

          // LAPACK variables
          lapack_int info = 0;

          dgeqrf(
            &m,        // M: No. of rows of the slice.
            &n,        // N: No. of columns of the slice.
            slice_loc, // A: Starting of slice data (overwritten with QR stuff).
            &m,        // LDA: Leading dimension of the slice.
            tau_loc,   // TAU: Scalar factors of the reflectors.
            workqr,    // WORK: Scratch space.
            &qrwork,   // LWORK: Dimension of the array WORK.
            &info      // INFO: Exit code.
          );

          //#pragma omp barrier
          double t1_qr = omp_get_wtime();
          if (tid == 0) {
            qr_time += t1_qr - t0_qr;
          }

          //#pragma omp barrier
          double t0_brd = omp_get_wtime();

          // BRD stage
          // Copy over R from the QR stage to a temporary
          double* A_loc = A_copy.data_ptr + (i * slice_size);
          double* T_loc = Tmats + (i * n * n);

          dlacpy(
            "U",    // UPLO: Upper triangular part of A.
            &n,     // M: No. of rows of the matrix A.
            &n,     // N: No. of columns of the matrix A.
            A_loc,  // A: Matrix to copy from.
            &m,     // LDA: Leading dimension of A.
            T_loc,  // B: Matrix to copy to.
            &n      // LDB: Leading dimension of B.
          );

          // Reduce to BRD form
          double* tauq_loc = tauq + (i * minmn);
          double* taup_loc = taup + (i * minmn);
          double* D_loc    = Dvecs + (i * minmn);
          double* E_loc    = Evecs + (i * (minmn-1));

          // LAPACK variables
          info = 0;

          dgebrd(
            &n,       // M: No. of the rows in A.
            &n,       // N: No. of columns in A.
            T_loc,    // A: Matrix to bidiagonalise.
            &n,       // LDA: Leading dimension of A.
            D_loc,    // D: Diagonal elements of B.
            E_loc,    // E: Superdiagonal elements of B.
            tauq_loc, // TAUQ: Scalar factors of the QB reflectors.
            taup_loc, // TAUP: Scalar factors of the PB reflectors.
            workbrd,  // WORK: Scratch space.
            &brdwork, // LWORK: Dimension of the array WORK.
            &info     // INFO: Exit code.
          );

          //#pragma omp barrier
          double t1_brd = omp_get_wtime();
          if (tid == 0) {
            brd_time += t1_brd - t0_brd;
          }

          //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn; ii++) {
          //  std::cout << Dvecs[i*minmn + ii] << " ";
          //}
          //std::cout << std::endl;

          //std::cout << "Printing Evecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn-1; ii++) {
          //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
          //}
          //std::cout << std::endl;
          //#pragma omp barrier
          double t0_svd = omp_get_wtime();

          // DBDSVD stage
          std::vector<double> s(minmn+pad);
          D_loc       = Dvecs + (i * minmn);
          E_loc       = Evecs + (i * (minmn-1));
          double zero = 0.0;

          // Copying over D and E (destroyed by DBDSQR)
          std::vector<double> s2(minmn-1+pad);
          for (int jj = 0; jj < minmn - 1; jj++) {
            s[jj] = *(D_loc + jj);
            s2[jj] = *(E_loc + jj);
          }
          s[minmn-1] = *(D_loc + minmn - 1);

          // LAPACK variables
          info = 0;
          lapack_int ns = 0;

          dbdsqr(
            "U",        // UPLO: B is upper bidiagonal.
            &n,         // N: Order of the bidiagonal matrix.
            &li_zero,   // NCVT: No. of columns of VT (0 for only singular values).
            &li_zero,   // NRU: No. of rows of U (0 for only singular values).
            &li_zero,   // NCVT: No. of columns of C (0 for only singular values).
            s.data(),   // D: Diagonal elements of B (overwritten with singular values).
            s2.data(),  // E: Superdiagonal elements of B (destroyed if successful).
            nullptr,    // VT: Not referenced.
            &li_one,    // LDVT: Leading dimension of VT.
            nullptr,    // U: Not referenced.
            &li_one,    // LDU: Leading dimension of U.
            nullptr,    // C: Not referenced.
            &li_one,    // LDC: Leading dimension of C.
            workdbdsvd, // WORK: Scratch space.
            &info       // INFO: Exit code.
          );

          // Set the full matrix singular values
          s.resize(minmn);
          Sfull.setcol(s, i);

          //#pragma omp barrier
          double t1_svd = omp_get_wtime();
          if (tid == 0) {
            svd_time += t1_svd - t0_svd;
          }
        }

        // Free temporaries (if any)
        // QR stage
        free(workqr);

        // BRD stage
        free(workbrd);

        // DBSVD stage
        free(workdbdsvd);
      }

      //std::cout << "Printing Dvecs" << std::endl;
      //for (size_t i = 0; i < minmn*nslices; i++) {
      //  if (i % minmn == 0) std::cout << std::endl;
      //  std::cout << Dvecs[i] << " ";
      //}
      //std::cout << std::endl;

      //std::cout << "Printing Evecs" << std::endl;
      //for (size_t i = 0; i < (minmn - 1) *nslices; i++) {
      //  if (i % (minmn - 1) == 0) std::cout << std::endl;
      //  std::cout << Evecs[i] << " ";
      //}
      //std::cout << std::endl;

    } else { // Path 2
      /*
        A = QB * B * PB**T = QB * ( UB * S * VB**T ) * PB**T
        U = QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 1: Path 2" << std::endl;

      // BRD stage
      tauq  = (double*) malloc(minmn * nslices * sizeof(double));
      taup  = (double*) malloc(minmn * nslices * sizeof(double));
      Dvecs = (double*) malloc(minmn * nslices * sizeof(double));
      Evecs = (double*) malloc((minmn-1) * nslices * sizeof(double));

#pragma omp parallel
      {
        // Capture thread id
        int tid = omp_get_thread_num();

        // Create temporaries
        // BRD stage
        double* workbrd  = (double*) malloc(brdwork * sizeof(double));

        // DBSVD stage
        double* workdbdsvd;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          // Copy over a slice
          Matrix As = A.getfrontalslice_copy(i);
          A_copy.setfrontalslice(A.getfrontalslice_copy(i), i);
          As.clear();

          //#pragma omp barrier
          double t0_brd = omp_get_wtime();

          // BRD stage
          double* A_loc    = A_copy.data_ptr + (i * slice_size);
          double* tauq_loc = tauq + (i * minmn);
          double* taup_loc = taup + (i * minmn);
          double* D_loc    = Dvecs + (i * minmn);
          double* E_loc    = Evecs + (i * (minmn-1));

          // LAPACK variables
          lapack_int info = 0;

          dgebrd(
            &m,       // M: No. of the rows in A.
            &n,       // N: No. of columns in A.
            A_loc,    // A: Matrix to bidiagonalise.
            &m,       // LDA: Leading dimension of A.
            D_loc,    // D: Diagonal elements of B.
            E_loc,    // E: Superdiagonal elements of B.
            tauq_loc, // TAUQ: Scalar factors of the QB reflectors.
            taup_loc, // TAUP: Scalar factors of the PB reflectors.
            workbrd,  // WORK: Scratch space.
            &brdwork, // LWORK: Dimension of the array WORK.
            &info
          );

          //#pragma omp barrier
          double t1_brd = omp_get_wtime();
          if (tid == 0) {
            brd_time += t1_brd - t0_brd;
          }

          //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn; ii++) {
          //  std::cout << Dvecs[i*minmn + ii] << " ";
          //}
          //std::cout << std::endl;
          //std::cout << "Printing Evecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn-1; ii++) {
          //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
          //}
          //std::cout << std::endl;

          //#pragma omp barrier
          double t0_svd = omp_get_wtime();

          // DBDSVD stage
          std::vector<double> s(minmn+pad);
          D_loc       = Dvecs + (i * minmn);
          E_loc       = Evecs + (i * (minmn-1));
          double zero = 0.0;

          // Copying over D and E (destroyed by DBDSQR)
          std::vector<double> s2(minmn-1+pad);
          for (int jj = 0; jj < minmn - 1; jj++) {
            s[jj] = *(D_loc + jj);
            s2[jj] = *(E_loc + jj);
          }
          s[minmn-1] = *(D_loc + minmn - 1);

          // LAPACK variables
          info = 0;
          lapack_int ns = 0;

          dbdsqr(
            "U",        // UPLO: B is upper bidiagonal.
            &n,         // N: Order of the bidiagonal matrix.
            &li_zero,   // NCVT: No. of columns of VT (0 for only singular values).
            &li_zero,   // NRU: No. of rows of U (0 for only singular values).
            &li_zero,   // NCVT: No. of columns of C (0 for only singular values).
            s.data(),   // D: Diagonal elements of B (overwritten with singular values).
            s2.data(),  // E: Superdiagonal elements of B (destroyed if successful).
            nullptr,    // VT: Not referenced.
            &li_one,    // LDVT: Leading dimension of VT.
            nullptr,    // U: Not referenced.
            &li_one,    // LDU: Leading dimension of U.
            nullptr,    // C: Not referenced.
            &li_one,    // LDC: Leading dimension of C.
            workdbdsvd, // WORK: Scratch space.
            &info       // INFO: Exit code.
          );

          // Set the full matrix singular values
          s.resize(minmn);
          Sfull.setcol(s, i);

          //#pragma omp barrier
          double t1_svd = omp_get_wtime();
          if (tid == 0) {
            svd_time += t1_svd - t0_svd;
          }
        }
        // Free temporaries (if any)
        // BRD stage
        free(workbrd);

        // DBSVD stage
        free(workdbdsvd);
      }

      //std::cout << "Printing Dvecs" << std::endl;
      //for (size_t i = 0; i < minmn*nslices; i++) {
      //  if (i % minmn == 0) std::cout << std::endl;
      //  std::cout << Dvecs[i] << " ";
      //}
      //std::cout << std::endl;

      //std::cout << "Printing Evecs" << std::endl;
      //for (size_t i = 0; i < (minmn - 1) *nslices; i++) {
      //  if (i % (minmn - 1) == 0) std::cout << std::endl;
      //  std::cout << Evecs[i] << " ";
      //}
      //std::cout << std::endl;
    }
  } else {
    if (n >= mnthr) { // Path 1t
      /*
        A = L * Q = ( QB * B * PB**T ) * Q
                  = ( QB * ( UB * S * VB**T ) * PB**T ) * Q
        U = QB * UB ; V**T = VB**T * PB**T * Q
      */
      //std::cout << "Stage 1: Path 1t" << std::endl;
      
      // LQ stage
      tau = (double*) malloc(minmn * nslices * sizeof(double));

      // BRD stage
      Tmats = (double*) malloc(m * m * nslices * sizeof(double));
      tauq  = (double*) malloc(minmn * nslices * sizeof(double));
      taup  = (double*) malloc(minmn * nslices * sizeof(double));
      Dvecs = (double*) malloc(minmn * nslices * sizeof(double));
      Evecs = (double*) malloc((minmn-1) * nslices * sizeof(double));

      // Set the triangle matrices to zero
      std::memset(Tmats, 0.0, m * m * nslices * sizeof(double));

#pragma omp parallel
      {
        // Capture thread id
        int tid = omp_get_thread_num();

        // Create temporaries
        // LQ stage
        double* workqr = (double*) malloc(qrwork * sizeof(double));

        // BRD stage
        double* workbrd = (double*) malloc(brdwork * sizeof(double));

        // DBSVD stage
        double* workdbdsvd;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          // Copy over a slice
          Matrix As = A.getfrontalslice_copy(i);
          A_copy.setfrontalslice(A.getfrontalslice_copy(i), i);
          As.clear();

          //#pragma omp barrier
          double t0_qr = omp_get_wtime();

          // LQ stage
          double* slice_loc = A_copy.data_ptr + (i * slice_size);
          double* tau_loc   = tau + (i * minmn);

          // LAPACK variables
          lapack_int info = 0;
  
          dgelqf(
            &m,        // M: No. of rows of the slice.
            &n,        // N: No. of columns of the slice.
            slice_loc, // A: Starting of slice data (overwritten with QR stuff).
            &m,        // LDA: Leading dimension of the slice.
            tau_loc,   // TAU: Scalar factors of the reflectors.
            workqr,    // WORK: Scratch space.
            &qrwork,   // LWORK: Dimension of the array WORK.
            &info      // INFO: Exit code.
          );

          //#pragma omp barrier
          double t1_qr = omp_get_wtime();
          if (tid == 0) {
            qr_time += t1_qr - t0_qr;
          }

          //#pragma omp barrier
          double t0_brd = omp_get_wtime();

          // BRD stage
          // Copy over L from the LQ stage to a temporary
          double* A_loc = A_copy.data_ptr + (i * slice_size);
          double* T_loc = Tmats + (i * m * m);

          dlacpy(
            "L",    // UPLO: Lower triangular part of A.
            &m,     // M: No. of rows of the matrix A.
            &m,     // N: No. of columns of the matrix A.
            A_loc,  // A: Matrix to copy from.
            &m,     // LDA: Leading dimension of A.
            T_loc,  // B: Matrix to copy to.
            &m      // LDB: Leading dimension of B.
          );

          // Reduce to BRD form
          double* tauq_loc = tauq + (i * minmn);
          double* taup_loc = taup + (i * minmn);
          double* D_loc    = Dvecs + (i * minmn);
          double* E_loc    = Evecs + (i * (minmn-1));

          // LAPACK variables
          info = 0;

          dgebrd(
            &m,       // M: No. of the rows in A.
            &m,       // N: No. of columns in A.
            T_loc,    // A: Matrix to bidiagonalise.
            &m,       // LDA: Leading dimension of A.
            D_loc,    // D: Diagonal elements of B.
            E_loc,    // E: Superdiagonal elements of B.
            tauq_loc, // TAUQ: Scalar factors of the QB reflectors.
            taup_loc, // TAUP: Scalar factors of the PB reflectors.
            workbrd,  // WORK: Scratch space.
            &brdwork, // LWORK: Dimension of the array WORK.
            &info
          );

          //#pragma omp barrier
          double t1_brd = omp_get_wtime();
          if (tid == 0) {
            brd_time += t1_brd - t0_brd;
          }

          //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn; ii++) {
          //  std::cout << Dvecs[i*minmn + ii] << " ";
          //}
          //std::cout << std::endl;
          //std::cout << "Printing Evecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn-1; ii++) {
          //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
          //}
          //std::cout << std::endl;
          //#pragma omp barrier
          double t0_svd = omp_get_wtime();

          // DBDSVD stage
          std::vector<double> s(minmn+pad);
          D_loc       = Dvecs + (i * minmn);
          E_loc       = Evecs + (i * (minmn-1));
          double zero = 0.0;

          // Copying over D and E (destroyed by DBDSQR)
          std::vector<double> s2(minmn-1+pad);
          for (int jj = 0; jj < minmn - 1; jj++) {
            s[jj] = *(D_loc + jj);
            s2[jj] = *(E_loc + jj);
          }
          s[minmn-1] = *(D_loc + minmn - 1);

          // LAPACK variables
          info = 0;
          lapack_int ns = 0;

          dbdsqr(
            "U",        // UPLO: B is upper bidiagonal.
            &m,         // N: Order of the bidiagonal matrix.
            &li_zero,   // NCVT: No. of columns of VT (0 for only singular values).
            &li_zero,   // NRU: No. of rows of U (0 for only singular values).
            &li_zero,   // NCVT: No. of columns of C (0 for only singular values).
            s.data(),   // D: Diagonal elements of B (overwritten with singular values).
            s2.data(),  // E: Superdiagonal elements of B (destroyed if successful).
            nullptr,    // VT: Not referenced.
            &li_one,    // LDVT: Leading dimension of VT.
            nullptr,    // U: Not referenced.
            &li_one,    // LDU: Leading dimension of U.
            nullptr,    // C: Not referenced.
            &li_one,    // LDC: Leading dimension of C.
            workdbdsvd, // WORK: Scratch space.
            &info       // INFO: Exit code.
          );

          // Set the full matrix singular values
          s.resize(minmn);
          Sfull.setcol(s, i);

          //#pragma omp barrier
          double t1_svd = omp_get_wtime();
          if (tid == 0) {
            svd_time += t1_svd - t0_svd;
          }
        }
        // Free temporaries (if any)
        // LQ stage
        free(workqr);

        // BRD stage
        free(workbrd);

        // DBSVD stage
        free(workdbdsvd);
      }

      //std::cout << "Printing Dvecs" << std::endl;
      //for (size_t i = 0; i < minmn*nslices; i++) {
      //  if (i % minmn == 0) std::cout << std::endl;
      //  std::cout << Dvecs[i] << " ";
      //}
      //std::cout << std::endl;

      //std::cout << "Printing Evecs" << std::endl;
      //for (size_t i = 0; i < (minmn - 1) *nslices; i++) {
      //  if (i % (minmn - 1) == 0) std::cout << std::endl;
      //  std::cout << Evecs[i] << " ";
      //}
      //std::cout << std::endl;

    } else { // Path 2t
      /*
        A = QB * B * PB**T = QB * ( UB * S * VB**T ) * PB**T
        U = QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 1: Path 2t" << std::endl;

      // BRD stage
      tauq  = (double*) malloc(minmn * nslices * sizeof(double));
      taup  = (double*) malloc(minmn * nslices * sizeof(double));
      Dvecs = (double*) malloc(minmn * nslices * sizeof(double));
      Evecs = (double*) malloc((minmn-1) * nslices * sizeof(double));

#pragma omp parallel
      {
        // Capture thread id
        int tid = omp_get_thread_num();

        // Create temporaries
        // BRD stage
        double* workbrd = (double*) malloc(brdwork * sizeof(double));

        // DBSVD stage
        double* workdbdsvd;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          // Copy over a slice
          Matrix As = A.getfrontalslice_copy(i);
          A_copy.setfrontalslice(A.getfrontalslice_copy(i), i);
          As.clear();

          //#pragma omp barrier
          double t0_brd = omp_get_wtime();

          // BRD stage
          double* A_loc = A_copy.data_ptr + (i * slice_size);
          double* tauq_loc = tauq + (i * minmn);
          double* taup_loc = taup + (i * minmn);
          double* D_loc    = Dvecs + (i * minmn);
          double* E_loc    = Evecs + (i * (minmn-1));

          // LAPACK variables
          lapack_int info = 0;

          dgebrd(
            &m,       // M: No. of the rows in A.
            &n,       // N: No. of columns in A.
            A_loc,    // A: Matrix to bidiagonalise.
            &m,       // LDA: Leading dimension of A.
            D_loc,    // D: Diagonal elements of B.
            E_loc,    // E: Superdiagonal elements of B.
            tauq_loc, // TAUQ: Scalar factors of the QB reflectors.
            taup_loc, // TAUP: Scalar factors of the PB reflectors.
            workbrd,  // WORK: Scratch space.
            &brdwork, // LWORK: Dimension of the array WORK.
            &info
          );

          //#pragma omp barrier
          double t1_brd = omp_get_wtime();
          if (tid == 0) {
            brd_time += t1_brd - t0_brd;
          }

          //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn; ii++) {
          //  std::cout << Dvecs[i*minmn + ii] << " ";
          //}
          //std::cout << std::endl;
          //std::cout << "Printing Evecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn-1; ii++) {
          //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
          //}
          //std::cout << std::endl;
          //#pragma omp barrier
          double t0_svd = omp_get_wtime();

          // DBDSVD stage
          std::vector<double> s(minmn+pad);
          D_loc       = Dvecs + (i * minmn);
          E_loc       = Evecs + (i * (minmn-1));
          double zero = 0.0;

          // Copying over D and E (destroyed by DBDSQR)
          std::vector<double> s2(minmn-1+pad);
          for (int jj = 0; jj < minmn - 1; jj++) {
            s[jj] = *(D_loc + jj);
            s2[jj] = *(E_loc + jj);
          }
          s[minmn-1] = *(D_loc + minmn - 1);

          // LAPACK variables
          info = 0;
          lapack_int ns = 0;

          dbdsqr(
            "L",        // UPLO: B is upper bidiagonal.
            &m,         // N: Order of the bidiagonal matrix.
            &li_zero,   // NCVT: No. of columns of VT (0 for only singular values).
            &li_zero,   // NRU: No. of rows of U (0 for only singular values).
            &li_zero,   // NCVT: No. of columns of C (0 for only singular values).
            s.data(),   // D: Diagonal elements of B (overwritten with singular values).
            s2.data(),  // E: Subdiagonal elements of B (destroyed if successful).
            nullptr,    // VT: Not referenced.
            &li_one,    // LDVT: Leading dimension of VT.
            nullptr,    // U: Not referenced.
            &li_one,    // LDU: Leading dimension of U.
            nullptr,    // C: Not referenced.
            &li_one,    // LDC: Leading dimension of C.
            workdbdsvd, // WORK: Scratch space.
            &info       // INFO: Exit code.
          );

          // Set the full matrix singular values
          s.resize(minmn);
          Sfull.setcol(s, i);

          //#pragma omp barrier
          double t1_svd = omp_get_wtime();
          if (tid == 0) {
            svd_time += t1_svd - t0_svd;
          }
        }
        // Free temporaries (if any)
        // BRD stage
        free(workbrd);

        // DBSVD stage
        free(workdbdsvd);
      }

      //std::cout << "Printing Dvecs" << std::endl;
      //for (size_t i = 0; i < minmn*nslices; i++) {
      //  if (i % minmn == 0) std::cout << std::endl;
      //  std::cout << Dvecs[i] << " ";
      //}
      //std::cout << std::endl;

      //std::cout << "Printing Evecs" << std::endl;
      //for (size_t i = 0; i < (minmn - 1) *nslices; i++) {
      //  if (i % (minmn - 1) == 0) std::cout << std::endl;
      //  std::cout << Evecs[i] << " ";
      //}
      //std::cout << std::endl;
    }
  }

  //std::cout << "Singular values computed." << std::endl;
  //Sfull.print();
  #pragma omp barrier
  t1 = omp_get_wtime();
  double stage1_time = t1 - t0;

  #pragma omp barrier
  t0 = omp_get_wtime();
  // Compute the thresholds
  std::vector<size_t> ks = thresholds(Sfull, tol);
  if (verbose) {
    std::cout << "Ranks found." << std::endl;
    for (size_t ii = 0; ii < ks.size(); ii++) {
      std::cout << ks[ii] << " ";
    }
    std::cout << std::endl;
  }
  Sfull.clear();
  #pragma omp barrier
  t1 = omp_get_wtime();
  double thr_time = t1 - t0;
  
  #pragma omp barrier
  t0 = omp_get_wtime();
  // STAGE 2: Recompute singular values and vectors with correct ranks

  // Create the output variables
  size_t U_fixed_dim = m;
  size_t U_buflen    = 0;
  for (size_t r = 0; r < ks.size(); r++) {
    U_buflen += U_fixed_dim * ks[r];
  }
  JaggedTensor U(U_buflen, U_fixed_dim, ks);

  size_t Vt_fixed_dim = n;
  size_t Vt_buflen    = 0;
  for (size_t r = 0; r < ks.size(); r++) {
    Vt_buflen += Vt_fixed_dim * ks[r];
  }
  JaggedTensor Vt(Vt_buflen, Vt_fixed_dim, ks, true);

  size_t S_buflen = std::accumulate(ks.begin(), ks.end(), (size_t) 0);
  JaggedMatrix S(S_buflen, ks);

  // Get dimensions and workspaces for paths
  lapack_int qrwork2 = 0, pbrwork = 0, qbrwork = 0;
  lapack_int dbdsvdwork2 = 0, dbdsvdiwork2 = 0, dbdsvdzwork = 0;

  // Find the largest rank
  size_t kmax        = *std::max_element(ks.begin(), ks.end());
  lapack_int li_kmax = kmax;

  if (m >= n) {
    if (m >= mnthr) { // Path 1: M >> N (approx M >= 1.6 N)
      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork2  = 14*n;
      dbdsvdiwork2 = 12*n;
      dbdsvdzwork  = li_kmax*(n*2+1);

      // Workspace query for bidiagonal reduction stage (max work)
      lapack_int br_info, br_lwork;
      double br_wkopt;
      
      br_lwork = -1;
      dormbr("Q", "L", "N", &n, &li_kmax, &n, nullptr, &n, nullptr, 
        nullptr, &m, &br_wkopt, &br_lwork, &br_info);
      qbrwork = (lapack_int) br_wkopt;

      br_lwork = -1;
      dormbr("P", "R", "T", &li_kmax, &n, &n, nullptr, &n, nullptr, 
        nullptr, &li_kmax, &br_wkopt, &br_lwork, &br_info);
      pbrwork = (lapack_int) br_wkopt;

      // Workspace query for QR stage
      lapack_int qr_info, qr_lwork;
      double qr_wkopt;
      
      qr_lwork = -1;
      dormqr("L", "N", &m, &li_kmax, &n, nullptr, &m, nullptr, nullptr,
        &m, &qr_wkopt, &qr_lwork, &qr_info);
      qrwork2 = (lapack_int) qr_wkopt;
    } else { // Path 2 : M >= N
      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork2  = 14*n;
      dbdsvdiwork2 = 12*n;
      dbdsvdzwork  = li_kmax*(n*2+1);

      // Workspace query for bidiagonal reduction stage (max work)
      lapack_int br_info, br_lwork;
      double br_wkopt;
      
      br_lwork = -1;
      dormbr("Q", "L", "N", &m, &li_kmax, &n, nullptr, &m, nullptr, 
        nullptr, &m, &br_wkopt, &br_lwork, &br_info);
      qbrwork = (lapack_int) br_wkopt;

      br_lwork = -1;
      dormbr("P", "R", "T", &li_kmax, &n, &m, nullptr, &m, nullptr, 
        nullptr, &li_kmax, &br_wkopt, &br_lwork, &br_info);
      pbrwork = (lapack_int) br_wkopt;
    }
  } else { 
    if (n >= mnthr) { // Path 1t: N >> M (approx N >= 1.6 M)
      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork2  = 14*m;
      dbdsvdiwork2 = 12*m;
      dbdsvdzwork  = li_kmax*(m*2+1);

      // Workspace query for bidiagonal reduction stage (max work)
      lapack_int br_info, br_lwork;
      double br_wkopt;
      
      br_lwork = -1;
      dormbr("Q", "L", "N", &m, &li_kmax, &m, nullptr, &m, nullptr, 
        nullptr, &m, &br_wkopt, &br_lwork, &br_info);
      qbrwork = (lapack_int) br_wkopt;

      br_lwork = -1;
      dormbr("P", "R", "T", &li_kmax, &m, &m, nullptr, &m, nullptr, 
        nullptr, &li_kmax, &br_wkopt, &br_lwork, &br_info);
      pbrwork = (lapack_int) br_wkopt;

      // Workspace query for QR stage
      lapack_int qr_info, qr_lwork;
      double qr_wkopt;

      qr_lwork = -1;
      dormlq("R", "N", &li_kmax, &n, &m, nullptr, &m, nullptr, nullptr,
        &li_kmax, &qr_wkopt, &qr_lwork, &qr_info);
      qrwork2 = (lapack_int) qr_wkopt;
    } else { // Path 2t : N >= M
      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork2  = 14*m;
      dbdsvdiwork2 = 12*m;
      dbdsvdzwork  = li_kmax*(m*2+1);

      // Workspace query for bidiagonal reduction stage (max work)
      lapack_int br_info, br_lwork;
      double br_wkopt;
      
      br_lwork = -1;
      dormbr("Q", "L", "N", &m, &li_kmax, &n, nullptr, &m, nullptr, 
        nullptr, &m, &br_wkopt, &br_lwork, &br_info);
      qbrwork = (lapack_int) br_wkopt;

      br_lwork = -1;
      dormbr("P", "R", "T", &li_kmax, &n, &m, nullptr, &m, nullptr, 
        nullptr, &li_kmax, &br_wkopt, &br_lwork, &br_info);
      pbrwork = (lapack_int) br_wkopt;
    }
  }

  if (verbose) {
    std::cout << "Stage 2: Workspace query outputs:" << std::endl;
    std::cout << "DBDSVD stage : " << dbdsvdwork2 << " " 
              << dbdsvdiwork2 << " " << dbdsvdzwork << std::endl;
    std::cout << "BRD stage    : " << qbrwork << " " << pbrwork << std::endl;
    std::cout << "QR stage     : " << qrwork2 << std::endl;
  }

  // Loop through the slices and compute the truncated SVD
  if (m >= n) {
    if (m >= mnthr) { // Path 1
      /*
        A = Q * R = Q * ( QB * B * PB**T )
                  = Q * ( QB * ( UB * S * VB**T ) * PB**T )
        U = Q * QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 2: Path 1" << std::endl;

#pragma omp parallel
      {
        // Create temporaries
        // DBDSVD stage
        double *workdbdsvd, *workdbdsvdz;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork2 * sizeof(double));
        workdbdsvdz = (double*) malloc(dbdsvdzwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork2 * sizeof(lapack_int));

        // Computing U stage
        double *workqbr = (double*) malloc(qbrwork * sizeof(double));
        double *workqr2 = (double*) malloc(qrwork2 * sizeof(double));

        // Computing Vt stage
        double *workpbr = (double*) malloc(pbrwork * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          if (ks[i] > 0) {
            // Inputs for DBDSVD
            //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn; ii++) {
            //  std::cout << Dvecs[i*minmn + ii] << " ";
            //}
            //std::cout << std::endl;

            //std::cout << "Printing Evecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn-1; ii++) {
            //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
            //}
            //std::cout << std::endl;
            
            // Outputs for this slice
            size_t k = ks[i];
            Matrix Uk(m*k, m, k);
            Matrix Vkt(k*n, k, n);
            std::vector<double> s(minmn+pad);
            
            lapack_int ldu = m, ldvt = k;

            // Ensure matrices are zero initialised
            std::memset(Uk.data_ptr, 0.0, m * k * sizeof(double));
            std::memset(Vkt.data_ptr, 0.0, k * n * sizeof(double));

            // DBDSVD stage (recalculate the singular values and vectors)
            double *D_loc = Dvecs + (i * minmn);
            double *E_loc = Evecs + (i * (minmn - 1));
            double zero   = 0.0;
            
            // LAPACK variables
            lapack_int info = 0;
            lapack_int ns = 0, il = 1, iu = k, ldz = 2*n;

            dbdsvdx(
              "U",         // UPLO: B is upper bidiagonal.
              "V",         // JOBZ: Compute singular values and vectors.
              "I",         // RANGE: Compute singular values in index range.
              &n,          // N: Order of the bidiagonal matrix.
              D_loc,       // D: Diagonal elements of B.
              E_loc,       // E: Superdiagonal elements of B.
              &zero,       // VL: Not referenced.
              &zero,       // VU: Not referenced.
              &il,         // IL: Lower index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &iu,         // IU: Upper index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &ns,         // NS: No. of singular values found.
              s.data(),    // S: Array holding the singular values.
              workdbdsvdz, // Z: Array containing the singular vectors.
              &ldz,        // LDZ: Leading dimension of Z.
              workdbdsvd,  // WORK: Scratch space.
              iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
              &info        // INFO: Exit code.
            );

            // Resize the singular values to k
            s.resize(k);

            // Copy over UB and VB**T
            for (size_t jj = 0; jj < k; jj++) {
              // Go through the Z array column by column
              for (size_t ii = 0; ii < n; ii++) {
                Uk.set(ii, jj, workdbdsvdz[(jj * (2 * n)) + ii]);
                Vkt.set(jj, ii, workdbdsvdz[(jj * (2 * n)) + n + ii]);
              }
            }
          
            // Compute the left singular vectors : U = Q * QB * UB
            double *T_loc    = Tmats + (i * n * n);
            double *tauq_loc = tauq + (i * minmn);

            // LAPACK variables
            lapack_int nk = k;
            info = 0;
           
            // Compute QB * UB
            // Here C = UB
            dormbr(
              "Q",         // VECT: Applying a QB matrix to UB.
              "L",         // SIDE: From the left.
              "N",         // TRANS: Not transposed.
              &n,          // M: No. of rows of the matrix UB.
              &nk,         // N: No. of columns of the matrix UB.
              &n,          // K: No. of columns in matrix reduced by DGEBRD.
              T_loc,       // A: Matrix overwritten by DGEBRD.
              &n,          // LDA: Leading dimension of A.
              tauq_loc,    // TAU: Scalar factors of the QB reflector.
              Uk.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldu,        // LDC: Leading dimension of UB.
              workqbr,     // WORK: Scratch space.
              &qbrwork,    // LWORK: Dimension of the array WORK.
              &info        // INFO: Exit code.
            );

            // Compute Q * QB * UB
            double *A_loc   = A_copy.data_ptr + (i * slice_size);
            double *tau_loc = tau + (i * minmn);

            // LAPACK variables
            info = 0;

            dormqr(
              "L",         // SIDE: Apply a Q matrix from the left.
              "N",         // TRANS: Q is not transposed.
              &m,          // M: No. of rows QB * UB.
              &nk,         // N: No. of columns of QB * UB.
              &n,          // K: No. of elementary reflectors in Q.
              A_loc,       // A: Matrix overwritten by DGEQRF.
              &m,          // LDA: Leading dimension of A.
              tau_loc,     // TAU: Scalar factors of the Q reflector.
              Uk.data_ptr, // C: The QB * UB matrix containing the left singular vectors.
              &ldu,        // LDC: Leading dimension of C.
              workqr2,     // WORK: Scratch space.
              &qrwork2,    // LWORK: Dimension of the array WORK.
              &info        // INFO: Exit code. 
            );

            // Compute the right singular vectors: V**T = VB**T * PB**T
            double *taup_loc = taup + (i * minmn);

            // LAPACK variables
            nk = k;
            info = 0;
           
            // Compute VB**T * PB**T
            // Here C = VB**T
            dormbr(
              "P",          // VECT: Applying a PB**T matrix to VB**T.
              "R",          // SIDE: From the right.
              "T",          // TRANS: Transposed.
              &nk,          // M: No. of rows of the matrix VB**T.
              &n,           // N: No. of columns of the matrix VB**T.
              &n,           // K: No. of rows in matrix reduced by DGEBRD.
              T_loc,        // A: Matrix overwritten by DGEBRD.
              &n,           // LDA: Leading dimension of A.
              taup_loc,     // TAU: Scalar factors of the PB reflector.
              Vkt.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldvt,        // LDC: Leading dimension of UB.
              workpbr,      // WORK: Scratch space.
              &pbrwork,     // LWORK: Dimension of the array WORK.
              &info         // INFO: Exit code.
            );

            // Save the output
            U.setfrontalslice(Uk, i);
            S.setcol(s, i);
            Vt.setfrontalslice(Vkt, i);

            // Clear the temporaries
            Uk.clear();
            Vkt.clear();
          }
        }
        // Free temporaries (if any)
        // DBDSVD stage
        free(workdbdsvdz);
        free(workdbdsvd);
        free(iworkdbdsvd);

        // Computing U
        free(workqbr);
        free(workqr2);

        // Computing Vt
        free(workpbr);
      }

      // Free saved computations
      // QR stage
      free(tau);

      // BRD stage
      free(Tmats);
      free(tauq);
      free(taup);
      free(Dvecs);
      free(Evecs);

    } else { // Path 2
      /*
        A = QB * B * PB**T = QB * ( UB * S * VB**T ) * PB**T
        U = QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 2: Path 2" << std::endl;

#pragma omp parallel
      {
        // Create temporaries
        double *workdbdsvd, *workdbdsvdz;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork2 * sizeof(double));
        workdbdsvdz = (double*) malloc(dbdsvdzwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork2 * sizeof(lapack_int));

        // Computing U stage
        double *workqbr = (double*) malloc(qbrwork * sizeof(double));

        // Computing Vt stage
        double *workpbr = (double*) malloc(pbrwork * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          if (ks[i] > 0) {
            // Inputs for DBDSVD
            //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn; ii++) {
            //  std::cout << Dvecs[i*minmn + ii] << " ";
            //}
            //std::cout << std::endl;

            //std::cout << "Printing Evecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn-1; ii++) {
            //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
            //}
            //std::cout << std::endl;
            
            // Outputs for this slice
            size_t k = ks[i];
            Matrix Uk(m*k, m, k);
            Matrix Vkt(k*n, k, n);
            std::vector<double> s(minmn+pad);
            
            lapack_int ldu = m, ldvt = k;

            // Ensure matrices are zero initialised
            std::memset(Uk.data_ptr, 0.0, m * k * sizeof(double));
            std::memset(Vkt.data_ptr, 0.0, k * n * sizeof(double));

            // DBDSVD stage (recalculate the singular values and vectors)
            double *D_loc = Dvecs + (i * minmn);
            double *E_loc = Evecs + (i * (minmn - 1));
            double zero   = 0.0;
            
            // LAPACK variables
            lapack_int info = 0;
            lapack_int ns = 0, il = 1, iu = k, ldz = 2*n;

            dbdsvdx(
              "U",         // UPLO: B is upper bidiagonal.
              "V",         // JOBZ: Compute singular values and vectors.
              "I",         // RANGE: Compute singular values in index range.
              &n,          // N: Order of the bidiagonal matrix.
              D_loc,       // D: Diagonal elements of B.
              E_loc,       // E: Superdiagonal elements of B.
              &zero,       // VL: Not referenced.
              &zero,       // VU: Not referenced.
              &il,         // IL: Lower index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &iu,         // IU: Upper index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &ns,         // NS: No. of singular values found.
              s.data(),    // S: Array holding the singular values.
              workdbdsvdz, // Z: Array containing the singular vectors.
              &ldz,        // LDZ: Leading dimension of Z.
              workdbdsvd,  // WORK: Scratch space.
              iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
              &info        // INFO: Exit code.
            );

            // Resize the singular values to k
            s.resize(k);

            // Copy over UB and VB**T
            for (size_t jj = 0; jj < k; jj++) {
              // Go through the Z array column by column
              for (size_t ii = 0; ii < n; ii++) {
                Uk.set(ii, jj, workdbdsvdz[(jj * (2 * n)) + ii]);
                Vkt.set(jj, ii, workdbdsvdz[(jj * (2 * n)) + n + ii]);
              }
            }
            
            // Compute the left singular vectors : U = Q * QB * UB
            double *A_loc   = A_copy.data_ptr + (i * slice_size);
            double *tauq_loc = tauq + (i * minmn);

            // LAPACK variables
            lapack_int nk = k;
            info = 0;
           
            // Compute QB * UB
            // Here C = UB
            dormbr(
              "Q",         // VECT: Applying a QB matrix to UB.
              "L",         // SIDE: From the left.
              "N",         // TRANS: Not transposed.
              &m,          // M: No. of rows of the matrix UB.
              &nk,         // N: No. of columns of the matrix UB.
              &n,          // K: No. of columns in matrix reduced by DGEBRD.
              A_loc,       // A: Matrix overwritten by DGEBRD.
              &m,          // LDA: Leading dimension of A.
              tauq_loc,    // TAU: Scalar factors of the QB reflector.
              Uk.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldu,        // LDC: Leading dimension of UB.
              workqbr,     // WORK: Scratch space.
              &qbrwork,    // LWORK: Dimension of the array WORK.
              &info        // INFO: Exit code.
            );

            // Compute the right singular vectors: V**T = VB**T * PB**T
            double *taup_loc = taup + (i * minmn);

            // LAPACK variables
            nk = k;
            info = 0;
           
            // Compute VB**T * PB**T
            // Here C = VB**T
            dormbr(
              "P",          // VECT: Applying a PB**T matrix to VB**T.
              "R",          // SIDE: From the right.
              "T",          // TRANS: Transposed.
              &nk,          // M: No. of rows of the matrix VB**T.
              &n,           // N: No. of columns of the matrix VB**T.
              &m,           // K: No. of rows in matrix reduced by DGEBRD.
              A_loc,        // A: Matrix overwritten by DGEBRD.
              &m,           // LDA: Leading dimension of A.
              taup_loc,     // TAU: Scalar factors of the PB reflector.
              Vkt.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldvt,        // LDC: Leading dimension of UB.
              workpbr,      // WORK: Scratch space.
              &pbrwork,     // LWORK: Dimension of the array WORK.
              &info         // INFO: Exit code.
            );

            // Save the output
            U.setfrontalslice(Uk, i);
            S.setcol(s, i);
            Vt.setfrontalslice(Vkt, i);

            // Clear the temporaries
            Uk.clear();
            Vkt.clear();
          }
        }
        // Free temporaries (if any)
        // DBDSVD stage
        free(workdbdsvdz);
        free(workdbdsvd);
        free(iworkdbdsvd);

        // Computing U
        free(workqbr);

        // Computing Vt
        free(workpbr);
      }
      // Free saved computations
      // BRD stage
      free(tauq);
      free(taup);
      free(Dvecs);
      free(Evecs);
    }
  } else {
    if (n >= mnthr) { // Path 1t
      /*
        A = L * Q = ( QB * B * PB**T ) * Q
                  = ( QB * ( UB * S * VB**T ) * PB**T ) * Q
        U = QB * UB ; V**T = VB**T * PB**T * Q
      */
      //std::cout << "Stage 2: Path 1t" << std::endl;

#pragma omp parallel
      {
        // Create temporaries
        // DBDSVD stage
        double *workdbdsvd, *workdbdsvdz;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork2 * sizeof(double));
        workdbdsvdz = (double*) malloc(dbdsvdzwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork2 * sizeof(lapack_int));

        // Computing U stage
        double *workqbr = (double*) malloc(qbrwork * sizeof(double));

        // Computing Vt stage
        double *workpbr = (double*) malloc(pbrwork * sizeof(double));
        double *workqr2 = (double*) malloc(qrwork2 * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          if (ks[i] > 0) {
            // Inputs for DBDSVD
            //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn; ii++) {
            //  std::cout << Dvecs[i*minmn + ii] << " ";
            //}
            //std::cout << std::endl;

            //std::cout << "Printing Evecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn-1; ii++) {
            //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
            //}
            //std::cout << std::endl;
            
            // Outputs for this slice
            size_t k = ks[i];
            Matrix Uk(m*k, m, k);
            Matrix Vkt(k*n, k, n);
            std::vector<double> s(minmn+pad);
            
            lapack_int ldu = m, ldvt = k;

            // Ensure matrices are zero initialised
            std::memset(Uk.data_ptr, 0.0, m * k * sizeof(double));
            std::memset(Vkt.data_ptr, 0.0, k * n * sizeof(double));

            // DBDSVD stage (recalculate the singular values and vectors)
            double *D_loc = Dvecs + (i * minmn);
            double *E_loc = Evecs + (i * (minmn - 1));
            double zero   = 0.0;
            
            // LAPACK variables
            lapack_int info = 0;
            lapack_int ns = 0, il = 1, iu = k, ldz = 2*m;

            dbdsvdx(
              "U",         // UPLO: B is upper bidiagonal.
              "V",         // JOBZ: Compute singular values and vectors.
              "I",         // RANGE: Compute singular values in index range.
              &m,          // N: Order of the bidiagonal matrix.
              D_loc,       // D: Diagonal elements of B.
              E_loc,       // E: Superdiagonal elements of B.
              &zero,       // VL: Not referenced.
              &zero,       // VU: Not referenced.
              &il,         // IL: Lower index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &iu,         // IU: Upper index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &ns,         // NS: No. of singular values found.
              s.data(),    // S: Array holding the singular values.
              workdbdsvdz, // Z: Array containing the singular vectors.
              &ldz,        // LDZ: Leading dimension of Z.
              workdbdsvd,  // WORK: Scratch space.
              iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
              &info        // INFO: Exit code.
            );

            // Resize the singular values to k
            s.resize(k);

            // Copy over UB and VB**T
            for (size_t jj = 0; jj < k; jj++) {
              // Go through the Z array column by column
              for (size_t ii = 0; ii < m; ii++) {
                Uk.set(ii, jj, workdbdsvdz[(jj * (2 * m)) + ii]);
                Vkt.set(jj, ii, workdbdsvdz[(jj * (2 * m)) + m + ii]);
              }
            }
          
            // Compute the left singular vectors : U = QB * UB
            double *T_loc    = Tmats + (i * m * m);
            double *tauq_loc = tauq + (i * minmn);

            // LAPACK variables
            lapack_int nk = k;
            info = 0;
           
            // Compute QB * UB
            // Here C = UB
            dormbr(
              "Q",         // VECT: Applying a QB matrix to UB.
              "L",         // SIDE: From the left.
              "N",         // TRANS: Not transposed.
              &m,          // M: No. of rows of the matrix UB.
              &nk,         // N: No. of columns of the matrix UB.
              &m,          // K: No. of columns in matrix reduced by DGEBRD.
              T_loc,       // A: Matrix overwritten by DGEBRD.
              &m,          // LDA: Leading dimension of A.
              tauq_loc,    // TAU: Scalar factors of the QB reflector.
              Uk.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldu,        // LDC: Leading dimension of UB.
              workqbr,     // WORK: Scratch space.
              &qbrwork,    // LWORK: Dimension of the array WORK.
              &info        // INFO: Exit code.
            );

            // Compute the right singular vectors: V**T = VB**T * PB**T * Q
            double *taup_loc = taup + (i * minmn);

            // LAPACK variables
            nk = k;
            info = 0;
           
            // Compute VB**T * PB**T
            // Here C = VB**T
            dormbr(
              "P",          // VECT: Applying a PB**T matrix to VB**T.
              "R",          // SIDE: From the right.
              "T",          // TRANS: Transposed.
              &nk,          // M: No. of rows of the matrix VB**T.
              &m,           // N: No. of columns of the matrix VB**T.
              &m,           // K: No. of rows in matrix reduced by DGEBRD.
              T_loc,        // A: Matrix overwritten by DGEBRD.
              &m,           // LDA: Leading dimension of A.
              taup_loc,     // TAU: Scalar factors of the PB reflector.
              Vkt.data_ptr, // C: The VB**T matrix containing the right singular vectors.
              &ldvt,        // LDC: Leading dimension of C.
              workpbr,      // WORK: Scratch space.
              &pbrwork,     // LWORK: Dimension of the array WORK.
              &info         // INFO: Exit code.
            );

            // Compute VB**T * PB**T * Q
            double *A_loc   = A_copy.data_ptr + (i * slice_size);
            double *tau_loc = tau + (i * minmn);

            // LAPACK variables
            info = 0;

            // Vkt is k x n and is C in this context
            // C = [VB**T * PB**T 0]
            dormlq(
              "R",          // SIDE: Apply a Q matrix to the right.
              "N",          // TRANS: Q is not transposed.
              &nk,          // M: No. of rows of the matrix C.
              &n,           // N: No. of columns of the matrix C.
              &m,           // K: No. of elementary reflectors in Q.
              A_loc,        // A: Matrix overwritten by DGELQF.
              &m,           // LDA: Leading dimension of A.
              tau_loc,      // TAU: Scalar factors of the Q reflector.
              Vkt.data_ptr, // C: The Vkt matrix containing the right singular vectors.
              &ldvt,        // LDC: Leading dimension of C.
              workqr2,      // WORK: Scratch space.
              &qrwork2,     // LWORK: Dimension of the array WORK.
              &info         // INFO: Exit code.
            );

            // Save the output
            U.setfrontalslice(Uk, i);
            S.setcol(s, i);
            Vt.setfrontalslice(Vkt, i);

            // Clear the temporaries
            Uk.clear();
            Vkt.clear();
          }
        }
        // Free temporaries (if any)
        // DBDSVD stage
        free(workdbdsvdz);
        free(workdbdsvd);
        free(iworkdbdsvd);

        // Computing U
        free(workqbr);

        // Computing Vt
        free(workpbr);
        free(workqr2);
      }
      // Free saved computations
      // QR stage
      free(tau);

      // BRD stage
      free(Tmats);
      free(tauq);
      free(taup);
      free(Dvecs);
      free(Evecs);
    } else { // Path 2t
      /*
        A = QB * B * PB**T = QB * ( UB * S * VB**T ) * PB**T
        U = QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 2: Path 2t" << std::endl;

#pragma omp parallel
      {
        // Create temporaries
        // DBDSVD stage
        double *workdbdsvd, *workdbdsvdz;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork2 * sizeof(double));
        workdbdsvdz = (double*) malloc(dbdsvdzwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork2 * sizeof(lapack_int));

        // Computing U stage
        double *workqbr = (double*) malloc(qbrwork * sizeof(double));

        // Computing Vt stage
        double *workpbr = (double*) malloc(pbrwork * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          if (ks[i] > 0) {
            // Inputs for DBDSVD
            //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn; ii++) {
            //  std::cout << Dvecs[i*minmn + ii] << " ";
            //}
            //std::cout << std::endl;

            //std::cout << "Printing Evecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn-1; ii++) {
            //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
            //}
            //std::cout << std::endl;
            
            // Outputs for this slice
            size_t k = ks[i];
            Matrix Uk(m*k, m, k);
            Matrix Vkt(k*n, k, n);
            std::vector<double> s(minmn+pad);
            
            lapack_int ldu = m, ldvt = k;

            // Ensure matrices are zero initialised
            std::memset(Uk.data_ptr, 0.0, m * k * sizeof(double));
            std::memset(Vkt.data_ptr, 0.0, k * n * sizeof(double));

            // DBDSVD stage (recalculate the singular values and vectors)
            double *D_loc = Dvecs + (i * minmn);
            double *E_loc = Evecs + (i * (minmn - 1));
            double zero   = 0.0;
            
            // LAPACK variables
            lapack_int info = 0;
            lapack_int ns = 0, il = 1, iu = k, ldz = 2*m;

            dbdsvdx(
              "L",         // UPLO: B is lower bidiagonal.
              "V",         // JOBZ: Compute singular values and vectors.
              "I",         // RANGE: Compute singular values in index range.
              &m,          // N: Order of the bidiagonal matrix.
              D_loc,       // D: Diagonal elements of B.
              E_loc,       // E: Subdiagonal elements of B.
              &zero,       // VL: Not referenced.
              &zero,       // VU: Not referenced.
              &il,         // IL: Lower index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &iu,         // IU: Upper index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &ns,         // NS: No. of singular values found.
              s.data(),    // S: Array holding the singular values.
              workdbdsvdz, // Z: Array containing the singular vectors.
              &ldz,        // LDZ: Leading dimension of Z.
              workdbdsvd,  // WORK: Scratch space.
              iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
              &info        // INFO: Exit code.
            );

            // Resize the singular values to k
            s.resize(k);

            // Copy over UB and VB**T
            for (size_t jj = 0; jj < k; jj++) {
              // Go through the Z array column by column
              for (size_t ii = 0; ii < m; ii++) {
                Uk.set(ii, jj, workdbdsvdz[(jj * (2 * m)) + ii]);
                Vkt.set(jj, ii, workdbdsvdz[(jj * (2 * m)) + m + ii]);
              }
            }
          
            // Compute the left singular vectors : U = QB * UB
            double *A_loc    = A_copy.data_ptr + (i * slice_size);
            double *tauq_loc = tauq + (i * minmn);

            // LAPACK variables
            lapack_int nk = k;
            info = 0;
           
            // Compute QB * UB
            // Here C = UB
            dormbr(
              "Q",         // VECT: Applying a QB matrix to UB.
              "L",         // SIDE: From the left.
              "N",         // TRANS: Not transposed.
              &m,          // M: No. of rows of the matrix UB.
              &nk,         // N: No. of columns of the matrix UB.
              &n,          // K: No. of columns in matrix reduced by DGEBRD.
              A_loc,       // A: Matrix overwritten by DGEBRD.
              &m,          // LDA: Leading dimension of A.
              tauq_loc,    // TAU: Scalar factors of the QB reflector.
              Uk.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldu,        // LDC: Leading dimension of UB.
              workqbr,     // WORK: Scratch space.
              &qbrwork,    // LWORK: Dimension of the array WORK.
              &info        // INFO: Exit code.
            );

            // Compute the right singular vectors: V**T = VB**T * PB**T * Q
            double *taup_loc = taup + (i * minmn);

            // LAPACK variables
            nk = k;
            info = 0;
           
            // Compute VB**T * PB**T
            // Here C = VB**T
            dormbr(
              "P",          // VECT: Applying a PB**T matrix to VB**T.
              "R",          // SIDE: From the right.
              "T",          // TRANS: Transposed.
              &nk,          // M: No. of rows of the matrix VB**T.
              &n,           // N: No. of columns of the matrix VB**T.
              &m,           // K: No. of rows in matrix reduced by DGEBRD.
              A_loc,        // A: Matrix overwritten by DGEBRD.
              &m,           // LDA: Leading dimension of A.
              taup_loc,     // TAU: Scalar factors of the PB reflector.
              Vkt.data_ptr, // C: The VB**T matrix containing the right singular vectors.
              &ldvt,        // LDC: Leading dimension of C.
              workpbr,      // WORK: Scratch space.
              &pbrwork,     // LWORK: Dimension of the array WORK.
              &info         // INFO: Exit code.
            );

            // Save the output
            U.setfrontalslice(Uk, i);
            S.setcol(s, i);
            Vt.setfrontalslice(Vkt, i);

            // Clear the temporaries
            Uk.clear();
            Vkt.clear();
          }
        }
        // Free temporaries (if any)
        // DBDSVD stage
        free(workdbdsvdz);
        free(workdbdsvd);
        free(iworkdbdsvd);

        // Computing U
        free(workqbr);

        // Computing Vt
        free(workpbr);
      }
      // Free saved computations
      // BRD stage
      free(tauq);
      free(taup);
      free(Dvecs);
      free(Evecs);
    }
  }
  #pragma omp barrier
  t1 = omp_get_wtime();
  double stage2_time = t1 - t0;

  #pragma omp barrier
  t0 = omp_get_wtime();

  // Undo scaling
  if (lscl) {
    lapack_int li_sbuflen = S_buflen;
    if (anrm > 0.0 && anrm < smlnum) {
      //std::cout << "Reached SMLNUM" << std::endl;
      dlascl(
        "G",         // G: A is a full matrix.
        &li_zero,    // KL: Not referenced.
        &li_zero,    // KU: Not referenced.
        &smlnum,     // CFROM: Matrix scaled as A(i, j) * CTO/CFROM.
        &anrm,       // CTO: Matrix scaled as A(i, j) * CTO/CFROM.
        &li_sbuflen, // M: No. of rows of the matrix. Treat as a long array.
        &li_one,     // N: No. of columns of the matrix. Treat as a long array.
        S.data_ptr,  // A: The data array.
        &li_sbuflen, // LDA: Leading dimension of A.
        &info        // INFO: Exit code.
      );
    } else if (anrm > bignum) {
      //std::cout << "Reached BIGNUM" << std::endl;
      dlascl( 
        "G",         // G: A is a full matrix.
        &li_zero,    // KL: Not referenced.
        &li_zero,    // KU: Not referenced.
        &bignum,     // CFROM: Matrix scaled as A(i, j) * CTO/CFROM.
        &anrm,       // CTO: Matrix scaled as A(i, j) * CTO/CFROM.
        &li_sbuflen, // M: No. of rows of the matrix. Treat as a long array.    ,
        &li_one,     // N: No. of columns of the matrix. Treat as a long array.
        S.data_ptr,  // A: The data array.
        &li_sbuflen, // LDA: Leading dimension of A.
        &info        // INFO: Exit code.
      );
    }
  }

  // Free the copied tensor
  A_copy.clear();

  #pragma omp barrier
  t1 = omp_get_wtime();
  double post_time = t1 - t0;

  std::cout << "Pre time    : " << pre_time << std::endl
            << "Stage 1 time: " << stage1_time << std::endl
            << "  QR time   : " << qr_time << std::endl
            << "  BRD time  : " << brd_time << std::endl
            << "  SVD time  : " << svd_time << std::endl
            << "Thr time    : " << thr_time << std::endl
            << "Stage 2 time: " << stage2_time << std::endl
            << "Post time   : " << post_time << std::endl;

  return std::make_tuple(std::move(U), std::move(S), std::move(Vt));
}

std::tuple<JaggedTensor, JaggedMatrix, JaggedTensor> slicewise_svd_thr2(
  const Tensor &A, double tol, bool verbose=false) {

  #pragma omp barrier
  double t0, t1;
  t0 = omp_get_wtime();

  // STAGE 0: Preprocessing
  Tensor A_copy(A); // call a copy tensor

  // Scale the data
  // Get the machine constants
  double eps = dlamch("P");
  double smlnum = std::sqrt(dlamch("S")) / eps;
  double bignum = 1.0 / smlnum;

  //std::cout << eps << " " << smlnum << " " << bignum << std::endl;
  // Scale A if max element outside range [smlnum, bignum]
  lapack_int li_buflen = A_copy.buflen;
  lapack_int li_one = 1, li_zero = 0;
  lapack_int info = 0;
  // Get max(abs(a(i,j)))
  double anrm = dlange("M", &li_buflen, &li_one, 
                  A_copy.data_ptr, &li_buflen, nullptr);

  bool lscl = false;
  if (anrm > 0.0 && anrm < smlnum) {
    lscl = true;
    //std::cout << "Reached SMLNUM" << std::endl;
    dlascl(
      "G",              // G: A is a full matrix.
      &li_zero,         // KL: Not referenced.
      &li_zero,         // KU: Not referenced.
      &anrm,            // CFROM: Matrix scaled as A(i, j) * CTO/CFROM.
      &smlnum,          // CTO: Matrix scaled as A(i, j) * CTO/CFROM.
      &li_buflen,       // M: No. of rows of the matrix. Treat as a long array.
      &li_one,          // N: No. of columns of the matrix. Treat as a long array.
      A_copy.data_ptr,  // A: The data array.
      &li_buflen,       // LDA: Leading dimension of A.
      &info             // INFO: Exit code.
    );
  } else if (anrm > bignum) {
    lscl = true;
    //std::cout << "Reached BIGNUM" << std::endl;
    dlascl( 
      "G",              // G: A is a full matrix.
      &li_zero,         // KL: Not referenced.
      &li_zero,         // KU: Not referenced.
      &anrm,            // CFROM: Matrix scaled as A(i, j) * CTO/CFROM.
      &bignum,          // CTO: Matrix scaled as A(i, j) * CTO/CFROM.
      &li_buflen,       // M: No. of rows of the matrix. Treat as a long array.    ,
      &li_one,          // N: No. of columns of the matrix. Treat as a long array.
      A_copy.data_ptr,  // A: The data array.
      &li_buflen,       // LDA: Leading dimension of A.
      &info             // INFO: Exit code.
    );
  }

  #pragma omp barrier
  t1 = omp_get_wtime();
  double pre_time = t1 - t0;

  if (verbose) {
    std::cout << "Maximum entry in tensor: " << anrm << std::endl;
    if (lscl) {
      printf("Exit code for DLASCL: %d\n", info);
      double anrm2 = dlange("M", &li_buflen, &li_one, 
                      A_copy.data_ptr, &li_buflen, nullptr);
      std::cout << "Maximum entry in tensor: " << anrm2 << std::endl;
    }
  }

  #pragma omp barrier
  double qr_time = 0.0, brd_time = 0.0, svd_time = 0.0;
  t0 = omp_get_wtime(); 

  // STAGE 1: Compute the singular values, thresholds, and save computations
  // Get dimensions and workspace for paths
  lapack_int m = A_copy.dims[0];
  lapack_int n = A_copy.dims[1];
  
  lapack_int li_opt = 6;
  lapack_int mnthr = ilaenv(&li_opt, "DGESVD", "VV", &m, &n, &li_zero, &li_zero);
  lapack_int minmn = std::min(m, n);

  lapack_int qrwork = 0, brdwork = 0;
  lapack_int dbdsvdwork = 0, dbdsvdiwork = 0; // Only for svdvals

  if (m >= n) {
    if (m >= mnthr) { // Path 1 : M >> N (approx M >= 1.6 N)
      // Workspace query for QR stage
      lapack_int qr_info, qr_lwork;
      double qr_wkopt;

      qr_lwork = -1;
      dgeqrf(&m, &n, nullptr, &m, nullptr, &qr_wkopt, &qr_lwork, &qr_info);
      qrwork = (lapack_int) qr_wkopt;

      // Workspace query for bidiagonal reduction stage
      lapack_int brd_info, brd_lwork;
      double brd_wkopt;

      brd_lwork = -1;
      dgebrd(&m, &n, nullptr, &m, nullptr, nullptr, nullptr, nullptr, 
        &brd_wkopt, &brd_lwork, &brd_info);
      brdwork = (lapack_int) brd_wkopt;

      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork  = 14*n;
      dbdsvdiwork = 12*n;
    } else { // Path 2 : M >= N
      // Workspace query for bidiagonal reduction stage
      lapack_int brd_info, brd_lwork;
      double brd_wkopt;

      brd_lwork = -1;
      dgebrd(&m, &n, nullptr, &m, nullptr, nullptr, nullptr, nullptr, 
        &brd_wkopt, &brd_lwork, &brd_info);
      brdwork = (lapack_int) brd_wkopt;

      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork  = 14*n;
      dbdsvdiwork = 12*n;
    }
  } else {
    if (n >= mnthr) { // Path 1t : N >> M (approx N >= 1.6 M)
      // Workspace query for QR stage
      lapack_int qr_info, qr_lwork;
      double qr_wkopt;

      qr_lwork = -1;
      dgelqf(&m, &n, nullptr, &m, nullptr, &qr_wkopt, &qr_lwork, &qr_info);
      qrwork = (lapack_int) qr_wkopt;

      // Workspace query for bidiagonal reduction stage
      lapack_int brd_info, brd_lwork;
      double brd_wkopt;

      brd_lwork = -1;
      dgebrd(&m, &n, nullptr, &m, nullptr, nullptr, nullptr, nullptr, 
        &brd_wkopt, &brd_lwork, &brd_info);
      brdwork = (lapack_int) brd_wkopt;

      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork  = 14*m;
      dbdsvdiwork = 12*m;
    } else { // Path 2t : N >= M
      // Workspace query for bidiagonal reduction stage
      lapack_int brd_info, brd_lwork;
      double brd_wkopt;

      brd_lwork = -1;
      dgebrd(&m, &n, nullptr, &m, nullptr, nullptr, nullptr, nullptr, 
        &brd_wkopt, &brd_lwork, &brd_info);
      brdwork = (lapack_int) brd_wkopt;

      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork  = 14*m;
      dbdsvdiwork = 12*m;
    }
  }

  if (verbose) {
    std::cout << "Stage 1: Workspace query outputs:" << std::endl;
    std::cout << "QR stage     : " << qrwork << std::endl;
    std::cout << "BRD stage    : " << brdwork << std::endl;
    std::cout << "DBDSVD stage : " << dbdsvdwork << " " << dbdsvdiwork << std::endl;
  }

  // Saved temporaries
  double *tau, *taup, *tauq; // Norms of householder reflectors
  double *Tmats;             // Copying over the R/L if a QR is used
  double *Dvecs, *Evecs;     // Diagonal and Sup/subdiagonal vectors

  // Tensor traversal
  size_t slice_size = m*n;            // Strides for a slice of the tensor
  size_t nslices    = A_copy.nslices; // No. of slices of the tensor

  // Full singular values matrix
  Matrix Sfull(minmn*nslices, minmn, nslices);

  // Padding for s vector in DBDSVDX call
  size_t pad = 1;

  // Loop through the slices and compute singular values
  if (m >= n) {
    if (m >= mnthr) { // Path 1
      /*
        A = Q * R = Q * ( QB * B * PB**T )
                  = Q * ( QB * ( UB * S * VB**T ) * PB**T )
        U = Q * QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 1: Path 1" << std::endl;

      // QR stage      
      tau = (double*) malloc(minmn * nslices * sizeof(double));

      // BRD stage
      Tmats = (double*) malloc(n * n * nslices * sizeof(double));
      tauq  = (double*) malloc(minmn * nslices * sizeof(double));
      taup  = (double*) malloc(minmn * nslices * sizeof(double));
      Dvecs = (double*) malloc(minmn * nslices * sizeof(double));
      Evecs = (double*) malloc((minmn-1) * nslices * sizeof(double));

      // Set the triangle matrices to zero
      std::memset(Tmats, 0.0, n * n * nslices * sizeof(double));

#pragma omp parallel
      {
        // Capture thread id
        int tid = omp_get_thread_num();

        // Create temporaries
        // QR stage
        double* workqr = (double*) malloc(qrwork * sizeof(double));

        // BRD stage
        double* workbrd  = (double*) malloc(brdwork * sizeof(double));

        // DBSVD stage
        double* workdbdsvd;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork * sizeof(lapack_int));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          //#pragma omp barrier
          double t0_qr = omp_get_wtime();

          // QR stage
          double* slice_loc = A_copy.data_ptr + (i * slice_size);
          double* tau_loc   = tau + (i * minmn);

          // LAPACK variables
          lapack_int info = 0;

          dgeqrf(
            &m,        // M: No. of rows of the slice.
            &n,        // N: No. of columns of the slice.
            slice_loc, // A: Starting of slice data (overwritten with QR stuff).
            &m,        // LDA: Leading dimension of the slice.
            tau_loc,   // TAU: Scalar factors of the reflectors.
            workqr,    // WORK: Scratch space.
            &qrwork,   // LWORK: Dimension of the array WORK.
            &info      // INFO: Exit code.
          );

          //#pragma omp barrier
          double t1_qr = omp_get_wtime();
          if (tid == 0) {
            qr_time += t1_qr - t0_qr;
          }

          //#pragma omp barrier
          double t0_brd = omp_get_wtime();

          // BRD stage
          // Copy over R from the QR stage to a temporary
          double* A_loc = A_copy.data_ptr + (i * slice_size);
          double* T_loc = Tmats + (i * n * n);

          dlacpy(
            "U",    // UPLO: Upper triangular part of A.
            &n,     // M: No. of rows of the matrix A.
            &n,     // N: No. of columns of the matrix A.
            A_loc,  // A: Matrix to copy from.
            &m,     // LDA: Leading dimension of A.
            T_loc,  // B: Matrix to copy to.
            &n      // LDB: Leading dimension of B.
          );

          // Reduce to BRD form
          double* tauq_loc = tauq + (i * minmn);
          double* taup_loc = taup + (i * minmn);
          double* D_loc    = Dvecs + (i * minmn);
          double* E_loc    = Evecs + (i * (minmn-1));

          // LAPACK variables
          info = 0;

          dgebrd(
            &n,       // M: No. of the rows in A.
            &n,       // N: No. of columns in A.
            T_loc,    // A: Matrix to bidiagonalise.
            &n,       // LDA: Leading dimension of A.
            D_loc,    // D: Diagonal elements of B.
            E_loc,    // E: Superdiagonal elements of B.
            tauq_loc, // TAUQ: Scalar factors of the QB reflectors.
            taup_loc, // TAUP: Scalar factors of the PB reflectors.
            workbrd,  // WORK: Scratch space.
            &brdwork, // LWORK: Dimension of the array WORK.
            &info     // INFO: Exit code.
          );

          //#pragma omp barrier
          double t1_brd = omp_get_wtime();
          if (tid == 0) {
            brd_time += t1_brd - t0_brd;
          }

          //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn; ii++) {
          //  std::cout << Dvecs[i*minmn + ii] << " ";
          //}
          //std::cout << std::endl;

          //std::cout << "Printing Evecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn-1; ii++) {
          //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
          //}
          //std::cout << std::endl;
          //#pragma omp barrier
          double t0_svd = omp_get_wtime();

          // DBDSVD stage
          std::vector<double> s(minmn+pad);
          D_loc       = Dvecs + (i * minmn);
          E_loc       = Evecs + (i * (minmn-1));
          double zero = 0.0;

          // LAPACK variables
          info = 0;
          lapack_int ns = 0;

          dbdsvdx(
            "U",         // UPLO: B is upper bidiagonal.
            "N",         // JOBZ: Compute singular values only.
            "A",         // RANGE: Compute all singular values.
            &n,          // N: Order of the bidiagonal matrix.
            D_loc,       // D: Diagonal elements of B.
            E_loc,       // E: Superdiagonal elements of B.
            &zero,       // VL: Not referenced.
            &zero,       // VU: Not referenced.
            &li_zero,    // IL: Not referenced.
            &li_zero,    // IU: Not referenced.
            &ns,         // NS: No. of singular values found.
            s.data(),    // S: Array holding the singular values.
            nullptr,     // Z: Not referenced.
            &li_one,     // LDZ: Leading dimension of Z.
            workdbdsvd,  // WORK: Scratch space.
            iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
            &info        // INFO: Exit code.
          );

          // Set the full matrix singular values
          s.resize(minmn);
          Sfull.setcol(s, i);

          //#pragma omp barrier
          double t1_svd = omp_get_wtime();
          if (tid == 0) {
            svd_time += t1_svd - t0_svd;
          }
        }

        // Free temporaries (if any)
        // QR stage
        free(workqr);

        // BRD stage
        free(workbrd);

        // DBSVD stage
        free(workdbdsvd);
        free(iworkdbdsvd);
      }

      //std::cout << "Printing Dvecs" << std::endl;
      //for (size_t i = 0; i < minmn*nslices; i++) {
      //  if (i % minmn == 0) std::cout << std::endl;
      //  std::cout << Dvecs[i] << " ";
      //}
      //std::cout << std::endl;

      //std::cout << "Printing Evecs" << std::endl;
      //for (size_t i = 0; i < (minmn - 1) *nslices; i++) {
      //  if (i % (minmn - 1) == 0) std::cout << std::endl;
      //  std::cout << Evecs[i] << " ";
      //}
      //std::cout << std::endl;

    } else { // Path 2
      /*
        A = QB * B * PB**T = QB * ( UB * S * VB**T ) * PB**T
        U = QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 1: Path 2" << std::endl;

      // BRD stage
      tauq  = (double*) malloc(minmn * nslices * sizeof(double));
      taup  = (double*) malloc(minmn * nslices * sizeof(double));
      Dvecs = (double*) malloc(minmn * nslices * sizeof(double));
      Evecs = (double*) malloc((minmn-1) * nslices * sizeof(double));

#pragma omp parallel
      {
        // Capture thread id
        int tid = omp_get_thread_num();

        // Create temporaries
        // BRD stage
        double* workbrd  = (double*) malloc(brdwork * sizeof(double));

        // DBSVD stage
        double* workdbdsvd;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork * sizeof(lapack_int));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          //#pragma omp barrier
          double t0_brd = omp_get_wtime();

          // BRD stage
          double* A_loc    = A_copy.data_ptr + (i * slice_size);
          double* tauq_loc = tauq + (i * minmn);
          double* taup_loc = taup + (i * minmn);
          double* D_loc    = Dvecs + (i * minmn);
          double* E_loc    = Evecs + (i * (minmn-1));

          // LAPACK variables
          lapack_int info = 0;

          dgebrd(
            &m,       // M: No. of the rows in A.
            &n,       // N: No. of columns in A.
            A_loc,    // A: Matrix to bidiagonalise.
            &m,       // LDA: Leading dimension of A.
            D_loc,    // D: Diagonal elements of B.
            E_loc,    // E: Superdiagonal elements of B.
            tauq_loc, // TAUQ: Scalar factors of the QB reflectors.
            taup_loc, // TAUP: Scalar factors of the PB reflectors.
            workbrd,  // WORK: Scratch space.
            &brdwork, // LWORK: Dimension of the array WORK.
            &info
          );

          //#pragma omp barrier
          double t1_brd = omp_get_wtime();
          if (tid == 0) {
            brd_time += t1_brd - t0_brd;
          }

          //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn; ii++) {
          //  std::cout << Dvecs[i*minmn + ii] << " ";
          //}
          //std::cout << std::endl;
          //std::cout << "Printing Evecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn-1; ii++) {
          //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
          //}
          //std::cout << std::endl;

          //#pragma omp barrier
          double t0_svd = omp_get_wtime();

          // DBDSVD stage
          std::vector<double> s(minmn+pad);
          D_loc       = Dvecs + (i * minmn);
          E_loc       = Evecs + (i * (minmn-1));
          double zero = 0.0;

          // LAPACK variables
          info = 0;
          lapack_int ns = 0;

          dbdsvdx(
            "U",         // UPLO: B is upper bidiagonal.
            "N",         // JOBZ: Compute singular values only.
            "A",         // RANGE: Compute all singular values.
            &n,          // N: Order of the bidiagonal matrix.
            D_loc,       // D: Diagonal elements of B.
            E_loc,       // E: Superdiagonal elements of B.
            &zero,       // VL: Not referenced.
            &zero,       // VU: Not referenced.
            &li_zero,    // IL: Not referenced.
            &li_zero,    // IU: Not referenced.
            &ns,         // NS: No. of singular values found.
            s.data(),    // S: Array holding the singular values.
            nullptr,     // Z: Not referenced.
            &li_one,     // LDZ: Leading dimension of Z.
            workdbdsvd,  // WORK: Scratch space.
            iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
            &info        // INFO: Exit code.
          );

          // Set the full matrix singular values
          s.resize(minmn);
          Sfull.setcol(s, i);

          //#pragma omp barrier
          double t1_svd = omp_get_wtime();
          if (tid == 0) {
            svd_time += t1_svd - t0_svd;
          }
        }
        // Free temporaries (if any)
        // BRD stage
        free(workbrd);

        // DBSVD stage
        free(workdbdsvd);
        free(iworkdbdsvd);
      }

      //std::cout << "Printing Dvecs" << std::endl;
      //for (size_t i = 0; i < minmn*nslices; i++) {
      //  if (i % minmn == 0) std::cout << std::endl;
      //  std::cout << Dvecs[i] << " ";
      //}
      //std::cout << std::endl;

      //std::cout << "Printing Evecs" << std::endl;
      //for (size_t i = 0; i < (minmn - 1) *nslices; i++) {
      //  if (i % (minmn - 1) == 0) std::cout << std::endl;
      //  std::cout << Evecs[i] << " ";
      //}
      //std::cout << std::endl;
    }
  } else {
    if (n >= mnthr) { // Path 1t
      /*
        A = L * Q = ( QB * B * PB**T ) * Q
                  = ( QB * ( UB * S * VB**T ) * PB**T ) * Q
        U = QB * UB ; V**T = VB**T * PB**T * Q
      */
      //std::cout << "Stage 1: Path 1t" << std::endl;
      
      // LQ stage
      tau = (double*) malloc(minmn * nslices * sizeof(double));

      // BRD stage
      Tmats = (double*) malloc(m * m * nslices * sizeof(double));
      tauq  = (double*) malloc(minmn * nslices * sizeof(double));
      taup  = (double*) malloc(minmn * nslices * sizeof(double));
      Dvecs = (double*) malloc(minmn * nslices * sizeof(double));
      Evecs = (double*) malloc((minmn-1) * nslices * sizeof(double));

      // Set the triangle matrices to zero
      std::memset(Tmats, 0.0, m * m * nslices * sizeof(double));

#pragma omp parallel
      {
        // Capture thread id
        int tid = omp_get_thread_num();

        // Create temporaries
        // LQ stage
        double* workqr = (double*) malloc(qrwork * sizeof(double));

        // BRD stage
        double* workbrd = (double*) malloc(brdwork * sizeof(double));

        // DBSVD stage
        double* workdbdsvd;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork * sizeof(lapack_int));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          //#pragma omp barrier
          double t0_qr = omp_get_wtime();

          // LQ stage
          double* slice_loc = A_copy.data_ptr + (i * slice_size);
          double* tau_loc   = tau + (i * minmn);

          // LAPACK variables
          lapack_int info = 0;
  
          dgelqf(
            &m,        // M: No. of rows of the slice.
            &n,        // N: No. of columns of the slice.
            slice_loc, // A: Starting of slice data (overwritten with QR stuff).
            &m,        // LDA: Leading dimension of the slice.
            tau_loc,   // TAU: Scalar factors of the reflectors.
            workqr,    // WORK: Scratch space.
            &qrwork,   // LWORK: Dimension of the array WORK.
            &info      // INFO: Exit code.
          );

          //#pragma omp barrier
          double t1_qr = omp_get_wtime();
          if (tid == 0) {
            qr_time += t1_qr - t0_qr;
          }

          //#pragma omp barrier
          double t0_brd = omp_get_wtime();

          // BRD stage
          // Copy over L from the LQ stage to a temporary
          double* A_loc = A_copy.data_ptr + (i * slice_size);
          double* T_loc = Tmats + (i * m * m);

          dlacpy(
            "L",    // UPLO: Lower triangular part of A.
            &m,     // M: No. of rows of the matrix A.
            &m,     // N: No. of columns of the matrix A.
            A_loc,  // A: Matrix to copy from.
            &m,     // LDA: Leading dimension of A.
            T_loc,  // B: Matrix to copy to.
            &m      // LDB: Leading dimension of B.
          );

          // Reduce to BRD form
          double* tauq_loc = tauq + (i * minmn);
          double* taup_loc = taup + (i * minmn);
          double* D_loc    = Dvecs + (i * minmn);
          double* E_loc    = Evecs + (i * (minmn-1));

          // LAPACK variables
          info = 0;

          dgebrd(
            &m,       // M: No. of the rows in A.
            &m,       // N: No. of columns in A.
            T_loc,    // A: Matrix to bidiagonalise.
            &m,       // LDA: Leading dimension of A.
            D_loc,    // D: Diagonal elements of B.
            E_loc,    // E: Superdiagonal elements of B.
            tauq_loc, // TAUQ: Scalar factors of the QB reflectors.
            taup_loc, // TAUP: Scalar factors of the PB reflectors.
            workbrd,  // WORK: Scratch space.
            &brdwork, // LWORK: Dimension of the array WORK.
            &info
          );

          //#pragma omp barrier
          double t1_brd = omp_get_wtime();
          if (tid == 0) {
            brd_time += t1_brd - t0_brd;
          }

          //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn; ii++) {
          //  std::cout << Dvecs[i*minmn + ii] << " ";
          //}
          //std::cout << std::endl;
          //std::cout << "Printing Evecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn-1; ii++) {
          //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
          //}
          //std::cout << std::endl;
          //#pragma omp barrier
          double t0_svd = omp_get_wtime();

          // DBDSVD stage
          std::vector<double> s(minmn+pad);
          D_loc       = Dvecs + (i * minmn);
          E_loc       = Evecs + (i * (minmn-1));
          double zero = 0.0;

          // LAPACK variables
          info = 0;
          lapack_int ns = 0;

          dbdsvdx(
            "U",         // UPLO: B is upper bidiagonal.
            "N",         // JOBZ: Compute singular values only.
            "A",         // RANGE: Compute all singular values.
            &m,          // N: Order of the bidiagonal matrix.
            D_loc,       // D: Diagonal elements of B.
            E_loc,       // E: Superdiagonal elements of B.
            &zero,       // VL: Not referenced.
            &zero,       // VU: Not referenced.
            &li_zero,    // IL: Not referenced.
            &li_zero,    // IU: Not referenced.
            &ns,         // NS: No. of singular values found.
            s.data(),    // S: Array holding the singular values.
            nullptr,     // Z: Not referenced.
            &li_one,     // LDZ: Leading dimension of Z.
            workdbdsvd,  // WORK: Scratch space.
            iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
            &info        // INFO: Exit code.
          );

          // Set the full matrix singular values
          s.resize(minmn);
          Sfull.setcol(s, i);

          //#pragma omp barrier
          double t1_svd = omp_get_wtime();
          if (tid == 0) {
            svd_time += t1_svd - t0_svd;
          }
        }
        // Free temporaries (if any)
        // LQ stage
        free(workqr);

        // BRD stage
        free(workbrd);

        // DBSVD stage
        free(workdbdsvd);
        free(iworkdbdsvd);
      }

      //std::cout << "Printing Dvecs" << std::endl;
      //for (size_t i = 0; i < minmn*nslices; i++) {
      //  if (i % minmn == 0) std::cout << std::endl;
      //  std::cout << Dvecs[i] << " ";
      //}
      //std::cout << std::endl;

      //std::cout << "Printing Evecs" << std::endl;
      //for (size_t i = 0; i < (minmn - 1) *nslices; i++) {
      //  if (i % (minmn - 1) == 0) std::cout << std::endl;
      //  std::cout << Evecs[i] << " ";
      //}
      //std::cout << std::endl;

    } else { // Path 2t
      /*
        A = QB * B * PB**T = QB * ( UB * S * VB**T ) * PB**T
        U = QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 1: Path 2t" << std::endl;

      // BRD stage
      tauq  = (double*) malloc(minmn * nslices * sizeof(double));
      taup  = (double*) malloc(minmn * nslices * sizeof(double));
      Dvecs = (double*) malloc(minmn * nslices * sizeof(double));
      Evecs = (double*) malloc((minmn-1) * nslices * sizeof(double));

#pragma omp parallel
      {
        // Capture thread id
        int tid = omp_get_thread_num();

        // Create temporaries
        // BRD stage
        double* workbrd = (double*) malloc(brdwork * sizeof(double));

        // DBSVD stage
        double* workdbdsvd;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork * sizeof(lapack_int));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          //#pragma omp barrier
          double t0_brd = omp_get_wtime();

          // BRD stage
          double* A_loc = A_copy.data_ptr + (i * slice_size);
          double* tauq_loc = tauq + (i * minmn);
          double* taup_loc = taup + (i * minmn);
          double* D_loc    = Dvecs + (i * minmn);
          double* E_loc    = Evecs + (i * (minmn-1));

          // LAPACK variables
          lapack_int info = 0;

          dgebrd(
            &m,       // M: No. of the rows in A.
            &n,       // N: No. of columns in A.
            A_loc,    // A: Matrix to bidiagonalise.
            &m,       // LDA: Leading dimension of A.
            D_loc,    // D: Diagonal elements of B.
            E_loc,    // E: Superdiagonal elements of B.
            tauq_loc, // TAUQ: Scalar factors of the QB reflectors.
            taup_loc, // TAUP: Scalar factors of the PB reflectors.
            workbrd,  // WORK: Scratch space.
            &brdwork, // LWORK: Dimension of the array WORK.
            &info
          );

          //#pragma omp barrier
          double t1_brd = omp_get_wtime();
          if (tid == 0) {
            brd_time += t1_brd - t0_brd;
          }

          //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn; ii++) {
          //  std::cout << Dvecs[i*minmn + ii] << " ";
          //}
          //std::cout << std::endl;
          //std::cout << "Printing Evecs[" << i << "]" << std::endl;
          //for (size_t ii = 0; ii < minmn-1; ii++) {
          //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
          //}
          //std::cout << std::endl;
          //#pragma omp barrier
          double t0_svd = omp_get_wtime();

          // DBDSVD stage
          std::vector<double> s(minmn+pad);
          D_loc       = Dvecs + (i * minmn);
          E_loc       = Evecs + (i * (minmn-1));
          double zero = 0.0;

          // LAPACK variables
          info = 0;
          lapack_int ns = 0;

          dbdsvdx(
            "L",         // UPLO: B is lower bidiagonal.
            "N",         // JOBZ: Compute singular values only.
            "A",         // RANGE: Compute all singular values.
            &m,          // N: Order of the bidiagonal matrix.
            D_loc,       // D: Diagonal elements of B.
            E_loc,       // E: Subdiagonal elements of B.
            &zero,       // VL: Not referenced.
            &zero,       // VU: Not referenced.
            &li_zero,    // IL: Not referenced.
            &li_zero,    // IU: Not referenced.
            &ns,         // NS: No. of singular values found.
            s.data(),    // S: Array holding the singular values.
            nullptr,     // Z: Not referenced.
            &li_one,     // LDZ: Leading dimension of Z.
            workdbdsvd,  // WORK: Scratch space.
            iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
            &info        // INFO: Exit code.
          );

          // Set the full matrix singular values
          s.resize(minmn);
          Sfull.setcol(s, i);

          //#pragma omp barrier
          double t1_svd = omp_get_wtime();
          if (tid == 0) {
            svd_time += t1_svd - t0_svd;
          }
        }
        // Free temporaries (if any)
        // BRD stage
        free(workbrd);

        // DBSVD stage
        free(workdbdsvd);
        free(iworkdbdsvd);
      }

      //std::cout << "Printing Dvecs" << std::endl;
      //for (size_t i = 0; i < minmn*nslices; i++) {
      //  if (i % minmn == 0) std::cout << std::endl;
      //  std::cout << Dvecs[i] << " ";
      //}
      //std::cout << std::endl;

      //std::cout << "Printing Evecs" << std::endl;
      //for (size_t i = 0; i < (minmn - 1) *nslices; i++) {
      //  if (i % (minmn - 1) == 0) std::cout << std::endl;
      //  std::cout << Evecs[i] << " ";
      //}
      //std::cout << std::endl;
    }
  }

  //std::cout << "Singular values computed." << std::endl;
  //Sfull.print();
  #pragma omp barrier
  t1 = omp_get_wtime();
  double stage1_time = t1 - t0;

  #pragma omp barrier
  t0 = omp_get_wtime();
  // Compute the thresholds
  std::vector<size_t> ks = thresholds(Sfull, tol);
  if (verbose) {
    std::cout << "Ranks found." << std::endl;
    for (size_t ii = 0; ii < ks.size(); ii++) {
      std::cout << ks[ii] << " ";
    }
    std::cout << std::endl;
  }
  Sfull.clear();
  #pragma omp barrier
  t1 = omp_get_wtime();
  double thr_time = t1 - t0;
  
  #pragma omp barrier
  t0 = omp_get_wtime();
  // STAGE 2: Recompute singular values and vectors with correct ranks

  // Create the output variables
  size_t U_fixed_dim = m;
  size_t U_buflen    = 0;
  for (size_t r = 0; r < ks.size(); r++) {
    U_buflen += U_fixed_dim * ks[r];
  }
  JaggedTensor U(U_buflen, U_fixed_dim, ks);

  size_t Vt_fixed_dim = n;
  size_t Vt_buflen    = 0;
  for (size_t r = 0; r < ks.size(); r++) {
    Vt_buflen += Vt_fixed_dim * ks[r];
  }
  JaggedTensor Vt(Vt_buflen, Vt_fixed_dim, ks, true);

  size_t S_buflen = std::accumulate(ks.begin(), ks.end(), (size_t) 0);
  JaggedMatrix S(S_buflen, ks);

  // Get dimensions and workspaces for paths
  lapack_int qrwork2 = 0, pbrwork = 0, qbrwork = 0;
  lapack_int dbdsvdwork2 = 0, dbdsvdiwork2 = 0, dbdsvdzwork = 0;

  // Find the largest rank
  size_t kmax        = *std::max_element(ks.begin(), ks.end());
  lapack_int li_kmax = kmax;

  if (m >= n) {
    if (m >= mnthr) { // Path 1: M >> N (approx M >= 1.6 N)
      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork2  = 14*n;
      dbdsvdiwork2 = 12*n;
      dbdsvdzwork  = li_kmax*(n*2+1);

      // Workspace query for bidiagonal reduction stage (max work)
      lapack_int br_info, br_lwork;
      double br_wkopt;
      
      br_lwork = -1;
      dormbr("Q", "L", "N", &n, &li_kmax, &n, nullptr, &n, nullptr, 
        nullptr, &m, &br_wkopt, &br_lwork, &br_info);
      qbrwork = (lapack_int) br_wkopt;

      br_lwork = -1;
      dormbr("P", "R", "T", &li_kmax, &n, &n, nullptr, &n, nullptr, 
        nullptr, &li_kmax, &br_wkopt, &br_lwork, &br_info);
      pbrwork = (lapack_int) br_wkopt;

      // Workspace query for QR stage
      lapack_int qr_info, qr_lwork;
      double qr_wkopt;
      
      qr_lwork = -1;
      dormqr("L", "N", &m, &li_kmax, &n, nullptr, &m, nullptr, nullptr,
        &m, &qr_wkopt, &qr_lwork, &qr_info);
      qrwork2 = (lapack_int) qr_wkopt;
    } else { // Path 2 : M >= N
      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork2  = 14*n;
      dbdsvdiwork2 = 12*n;
      dbdsvdzwork  = li_kmax*(n*2+1);

      // Workspace query for bidiagonal reduction stage (max work)
      lapack_int br_info, br_lwork;
      double br_wkopt;
      
      br_lwork = -1;
      dormbr("Q", "L", "N", &m, &li_kmax, &n, nullptr, &m, nullptr, 
        nullptr, &m, &br_wkopt, &br_lwork, &br_info);
      qbrwork = (lapack_int) br_wkopt;

      br_lwork = -1;
      dormbr("P", "R", "T", &li_kmax, &n, &m, nullptr, &m, nullptr, 
        nullptr, &li_kmax, &br_wkopt, &br_lwork, &br_info);
      pbrwork = (lapack_int) br_wkopt;
    }
  } else { 
    if (n >= mnthr) { // Path 1t: N >> M (approx N >= 1.6 M)
      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork2  = 14*m;
      dbdsvdiwork2 = 12*m;
      dbdsvdzwork  = li_kmax*(m*2+1);

      // Workspace query for bidiagonal reduction stage (max work)
      lapack_int br_info, br_lwork;
      double br_wkopt;
      
      br_lwork = -1;
      dormbr("Q", "L", "N", &m, &li_kmax, &m, nullptr, &m, nullptr, 
        nullptr, &m, &br_wkopt, &br_lwork, &br_info);
      qbrwork = (lapack_int) br_wkopt;

      br_lwork = -1;
      dormbr("P", "R", "T", &li_kmax, &m, &m, nullptr, &m, nullptr, 
        nullptr, &li_kmax, &br_wkopt, &br_lwork, &br_info);
      pbrwork = (lapack_int) br_wkopt;

      // Workspace query for QR stage
      lapack_int qr_info, qr_lwork;
      double qr_wkopt;

      qr_lwork = -1;
      dormlq("R", "N", &li_kmax, &n, &m, nullptr, &m, nullptr, nullptr,
        &li_kmax, &qr_wkopt, &qr_lwork, &qr_info);
      qrwork2 = (lapack_int) qr_wkopt;
    } else { // Path 2t : N >= M
      // Optimal work size needed for bidiagonal SVD
      dbdsvdwork2  = 14*m;
      dbdsvdiwork2 = 12*m;
      dbdsvdzwork  = li_kmax*(m*2+1);

      // Workspace query for bidiagonal reduction stage (max work)
      lapack_int br_info, br_lwork;
      double br_wkopt;
      
      br_lwork = -1;
      dormbr("Q", "L", "N", &m, &li_kmax, &n, nullptr, &m, nullptr, 
        nullptr, &m, &br_wkopt, &br_lwork, &br_info);
      qbrwork = (lapack_int) br_wkopt;

      br_lwork = -1;
      dormbr("P", "R", "T", &li_kmax, &n, &m, nullptr, &m, nullptr, 
        nullptr, &li_kmax, &br_wkopt, &br_lwork, &br_info);
      pbrwork = (lapack_int) br_wkopt;
    }
  }

  if (verbose) {
    std::cout << "Stage 2: Workspace query outputs:" << std::endl;
    std::cout << "DBDSVD stage : " << dbdsvdwork2 << " " 
              << dbdsvdiwork2 << " " << dbdsvdzwork << std::endl;
    std::cout << "BRD stage    : " << qbrwork << " " << pbrwork << std::endl;
    std::cout << "QR stage     : " << qrwork2 << std::endl;
  }

  // Loop through the slices and compute the truncated SVD
  if (m >= n) {
    if (m >= mnthr) { // Path 1
      /*
        A = Q * R = Q * ( QB * B * PB**T )
                  = Q * ( QB * ( UB * S * VB**T ) * PB**T )
        U = Q * QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 2: Path 1" << std::endl;

#pragma omp parallel
      {
        // Create temporaries
        // DBDSVD stage
        double *workdbdsvd, *workdbdsvdz;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork2 * sizeof(double));
        workdbdsvdz = (double*) malloc(dbdsvdzwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork2 * sizeof(lapack_int));

        // Computing U stage
        double *workqbr = (double*) malloc(qbrwork * sizeof(double));
        double *workqr2 = (double*) malloc(qrwork2 * sizeof(double));

        // Computing Vt stage
        double *workpbr = (double*) malloc(pbrwork * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          if (ks[i] > 0) {
            // Inputs for DBDSVD
            //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn; ii++) {
            //  std::cout << Dvecs[i*minmn + ii] << " ";
            //}
            //std::cout << std::endl;

            //std::cout << "Printing Evecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn-1; ii++) {
            //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
            //}
            //std::cout << std::endl;
            
            // Outputs for this slice
            size_t k = ks[i];
            Matrix Uk(m*k, m, k);
            Matrix Vkt(k*n, k, n);
            std::vector<double> s(minmn+pad);
            
            lapack_int ldu = m, ldvt = k;

            // Ensure matrices are zero initialised
            std::memset(Uk.data_ptr, 0.0, m * k * sizeof(double));
            std::memset(Vkt.data_ptr, 0.0, k * n * sizeof(double));

            // DBDSVD stage (recalculate the singular values and vectors)
            double *D_loc = Dvecs + (i * minmn);
            double *E_loc = Evecs + (i * (minmn - 1));
            double zero   = 0.0;
            
            // LAPACK variables
            lapack_int info = 0;
            lapack_int ns = 0, il = 1, iu = k, ldz = 2*n;

            dbdsvdx(
              "U",         // UPLO: B is upper bidiagonal.
              "V",         // JOBZ: Compute singular values and vectors.
              "I",         // RANGE: Compute singular values in index range.
              &n,          // N: Order of the bidiagonal matrix.
              D_loc,       // D: Diagonal elements of B.
              E_loc,       // E: Superdiagonal elements of B.
              &zero,       // VL: Not referenced.
              &zero,       // VU: Not referenced.
              &il,         // IL: Lower index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &iu,         // IU: Upper index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &ns,         // NS: No. of singular values found.
              s.data(),    // S: Array holding the singular values.
              workdbdsvdz, // Z: Array containing the singular vectors.
              &ldz,        // LDZ: Leading dimension of Z.
              workdbdsvd,  // WORK: Scratch space.
              iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
              &info        // INFO: Exit code.
            );

            // Resize the singular values to k
            s.resize(k);

            // Copy over UB and VB**T
            for (size_t jj = 0; jj < k; jj++) {
              // Go through the Z array column by column
              for (size_t ii = 0; ii < n; ii++) {
                Uk.set(ii, jj, workdbdsvdz[(jj * (2 * n)) + ii]);
                Vkt.set(jj, ii, workdbdsvdz[(jj * (2 * n)) + n + ii]);
              }
            }
          
            // Compute the left singular vectors : U = Q * QB * UB
            double *T_loc    = Tmats + (i * n * n);
            double *tauq_loc = tauq + (i * minmn);

            // LAPACK variables
            lapack_int nk = k;
            info = 0;
           
            // Compute QB * UB
            // Here C = UB
            dormbr(
              "Q",         // VECT: Applying a QB matrix to UB.
              "L",         // SIDE: From the left.
              "N",         // TRANS: Not transposed.
              &n,          // M: No. of rows of the matrix UB.
              &nk,         // N: No. of columns of the matrix UB.
              &n,          // K: No. of columns in matrix reduced by DGEBRD.
              T_loc,       // A: Matrix overwritten by DGEBRD.
              &n,          // LDA: Leading dimension of A.
              tauq_loc,    // TAU: Scalar factors of the QB reflector.
              Uk.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldu,        // LDC: Leading dimension of UB.
              workqbr,     // WORK: Scratch space.
              &qbrwork,    // LWORK: Dimension of the array WORK.
              &info        // INFO: Exit code.
            );

            // Compute Q * QB * UB
            double *A_loc   = A_copy.data_ptr + (i * slice_size);
            double *tau_loc = tau + (i * minmn);

            // LAPACK variables
            info = 0;

            dormqr(
              "L",         // SIDE: Apply a Q matrix from the left.
              "N",         // TRANS: Q is not transposed.
              &m,          // M: No. of rows QB * UB.
              &nk,         // N: No. of columns of QB * UB.
              &n,          // K: No. of elementary reflectors in Q.
              A_loc,       // A: Matrix overwritten by DGEQRF.
              &m,          // LDA: Leading dimension of A.
              tau_loc,     // TAU: Scalar factors of the Q reflector.
              Uk.data_ptr, // C: The QB * UB matrix containing the left singular vectors.
              &ldu,        // LDC: Leading dimension of C.
              workqr2,     // WORK: Scratch space.
              &qrwork2,    // LWORK: Dimension of the array WORK.
              &info        // INFO: Exit code. 
            );

            // Compute the right singular vectors: V**T = VB**T * PB**T
            double *taup_loc = taup + (i * minmn);

            // LAPACK variables
            nk = k;
            info = 0;
           
            // Compute VB**T * PB**T
            // Here C = VB**T
            dormbr(
              "P",          // VECT: Applying a PB**T matrix to VB**T.
              "R",          // SIDE: From the right.
              "T",          // TRANS: Transposed.
              &nk,          // M: No. of rows of the matrix VB**T.
              &n,           // N: No. of columns of the matrix VB**T.
              &n,           // K: No. of rows in matrix reduced by DGEBRD.
              T_loc,        // A: Matrix overwritten by DGEBRD.
              &n,           // LDA: Leading dimension of A.
              taup_loc,     // TAU: Scalar factors of the PB reflector.
              Vkt.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldvt,        // LDC: Leading dimension of UB.
              workpbr,      // WORK: Scratch space.
              &pbrwork,     // LWORK: Dimension of the array WORK.
              &info         // INFO: Exit code.
            );

            // Save the output
            U.setfrontalslice(Uk, i);
            S.setcol(s, i);
            Vt.setfrontalslice(Vkt, i);

            // Clear the temporaries
            Uk.clear();
            Vkt.clear();
          }
        }
        // Free temporaries (if any)
        // DBDSVD stage
        free(workdbdsvdz);
        free(workdbdsvd);
        free(iworkdbdsvd);

        // Computing U
        free(workqbr);
        free(workqr2);

        // Computing Vt
        free(workpbr);
      }

      // Free saved computations
      // QR stage
      free(tau);

      // BRD stage
      free(Tmats);
      free(tauq);
      free(taup);
      free(Dvecs);
      free(Evecs);

    } else { // Path 2
      /*
        A = QB * B * PB**T = QB * ( UB * S * VB**T ) * PB**T
        U = QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 2: Path 2" << std::endl;

#pragma omp parallel
      {
        // Create temporaries
        double *workdbdsvd, *workdbdsvdz;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork2 * sizeof(double));
        workdbdsvdz = (double*) malloc(dbdsvdzwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork2 * sizeof(lapack_int));

        // Computing U stage
        double *workqbr = (double*) malloc(qbrwork * sizeof(double));

        // Computing Vt stage
        double *workpbr = (double*) malloc(pbrwork * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          if (ks[i] > 0) {
            // Inputs for DBDSVD
            //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn; ii++) {
            //  std::cout << Dvecs[i*minmn + ii] << " ";
            //}
            //std::cout << std::endl;

            //std::cout << "Printing Evecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn-1; ii++) {
            //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
            //}
            //std::cout << std::endl;
            
            // Outputs for this slice
            size_t k = ks[i];
            Matrix Uk(m*k, m, k);
            Matrix Vkt(k*n, k, n);
            std::vector<double> s(minmn+pad);
            
            lapack_int ldu = m, ldvt = k;

            // Ensure matrices are zero initialised
            std::memset(Uk.data_ptr, 0.0, m * k * sizeof(double));
            std::memset(Vkt.data_ptr, 0.0, k * n * sizeof(double));

            // DBDSVD stage (recalculate the singular values and vectors)
            double *D_loc = Dvecs + (i * minmn);
            double *E_loc = Evecs + (i * (minmn - 1));
            double zero   = 0.0;
            
            // LAPACK variables
            lapack_int info = 0;
            lapack_int ns = 0, il = 1, iu = k, ldz = 2*n;

            dbdsvdx(
              "U",         // UPLO: B is upper bidiagonal.
              "V",         // JOBZ: Compute singular values and vectors.
              "I",         // RANGE: Compute singular values in index range.
              &n,          // N: Order of the bidiagonal matrix.
              D_loc,       // D: Diagonal elements of B.
              E_loc,       // E: Superdiagonal elements of B.
              &zero,       // VL: Not referenced.
              &zero,       // VU: Not referenced.
              &il,         // IL: Lower index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &iu,         // IU: Upper index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &ns,         // NS: No. of singular values found.
              s.data(),    // S: Array holding the singular values.
              workdbdsvdz, // Z: Array containing the singular vectors.
              &ldz,        // LDZ: Leading dimension of Z.
              workdbdsvd,  // WORK: Scratch space.
              iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
              &info        // INFO: Exit code.
            );

            // Resize the singular values to k
            s.resize(k);

            // Copy over UB and VB**T
            for (size_t jj = 0; jj < k; jj++) {
              // Go through the Z array column by column
              for (size_t ii = 0; ii < n; ii++) {
                Uk.set(ii, jj, workdbdsvdz[(jj * (2 * n)) + ii]);
                Vkt.set(jj, ii, workdbdsvdz[(jj * (2 * n)) + n + ii]);
              }
            }
            
            // Compute the left singular vectors : U = Q * QB * UB
            double *A_loc   = A_copy.data_ptr + (i * slice_size);
            double *tauq_loc = tauq + (i * minmn);

            // LAPACK variables
            lapack_int nk = k;
            info = 0;
           
            // Compute QB * UB
            // Here C = UB
            dormbr(
              "Q",         // VECT: Applying a QB matrix to UB.
              "L",         // SIDE: From the left.
              "N",         // TRANS: Not transposed.
              &m,          // M: No. of rows of the matrix UB.
              &nk,         // N: No. of columns of the matrix UB.
              &n,          // K: No. of columns in matrix reduced by DGEBRD.
              A_loc,       // A: Matrix overwritten by DGEBRD.
              &m,          // LDA: Leading dimension of A.
              tauq_loc,    // TAU: Scalar factors of the QB reflector.
              Uk.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldu,        // LDC: Leading dimension of UB.
              workqbr,     // WORK: Scratch space.
              &qbrwork,    // LWORK: Dimension of the array WORK.
              &info        // INFO: Exit code.
            );

            // Compute the right singular vectors: V**T = VB**T * PB**T
            double *taup_loc = taup + (i * minmn);

            // LAPACK variables
            nk = k;
            info = 0;
           
            // Compute VB**T * PB**T
            // Here C = VB**T
            dormbr(
              "P",          // VECT: Applying a PB**T matrix to VB**T.
              "R",          // SIDE: From the right.
              "T",          // TRANS: Transposed.
              &nk,          // M: No. of rows of the matrix VB**T.
              &n,           // N: No. of columns of the matrix VB**T.
              &m,           // K: No. of rows in matrix reduced by DGEBRD.
              A_loc,        // A: Matrix overwritten by DGEBRD.
              &m,           // LDA: Leading dimension of A.
              taup_loc,     // TAU: Scalar factors of the PB reflector.
              Vkt.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldvt,        // LDC: Leading dimension of UB.
              workpbr,      // WORK: Scratch space.
              &pbrwork,     // LWORK: Dimension of the array WORK.
              &info         // INFO: Exit code.
            );

            // Save the output
            U.setfrontalslice(Uk, i);
            S.setcol(s, i);
            Vt.setfrontalslice(Vkt, i);

            // Clear the temporaries
            Uk.clear();
            Vkt.clear();
          }
        }
        // Free temporaries (if any)
        // DBDSVD stage
        free(workdbdsvdz);
        free(workdbdsvd);
        free(iworkdbdsvd);

        // Computing U
        free(workqbr);

        // Computing Vt
        free(workpbr);
      }
      // Free saved computations
      // BRD stage
      free(tauq);
      free(taup);
      free(Dvecs);
      free(Evecs);
    }
  } else {
    if (n >= mnthr) { // Path 1t
      /*
        A = L * Q = ( QB * B * PB**T ) * Q
                  = ( QB * ( UB * S * VB**T ) * PB**T ) * Q
        U = QB * UB ; V**T = VB**T * PB**T * Q
      */
      //std::cout << "Stage 2: Path 1t" << std::endl;

#pragma omp parallel
      {
        // Create temporaries
        // DBDSVD stage
        double *workdbdsvd, *workdbdsvdz;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork2 * sizeof(double));
        workdbdsvdz = (double*) malloc(dbdsvdzwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork2 * sizeof(lapack_int));

        // Computing U stage
        double *workqbr = (double*) malloc(qbrwork * sizeof(double));

        // Computing Vt stage
        double *workpbr = (double*) malloc(pbrwork * sizeof(double));
        double *workqr2 = (double*) malloc(qrwork2 * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          if (ks[i] > 0) {
            // Inputs for DBDSVD
            //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn; ii++) {
            //  std::cout << Dvecs[i*minmn + ii] << " ";
            //}
            //std::cout << std::endl;

            //std::cout << "Printing Evecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn-1; ii++) {
            //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
            //}
            //std::cout << std::endl;
            
            // Outputs for this slice
            size_t k = ks[i];
            Matrix Uk(m*k, m, k);
            Matrix Vkt(k*n, k, n);
            std::vector<double> s(minmn+pad);
            
            lapack_int ldu = m, ldvt = k;

            // Ensure matrices are zero initialised
            std::memset(Uk.data_ptr, 0.0, m * k * sizeof(double));
            std::memset(Vkt.data_ptr, 0.0, k * n * sizeof(double));

            // DBDSVD stage (recalculate the singular values and vectors)
            double *D_loc = Dvecs + (i * minmn);
            double *E_loc = Evecs + (i * (minmn - 1));
            double zero   = 0.0;
            
            // LAPACK variables
            lapack_int info = 0;
            lapack_int ns = 0, il = 1, iu = k, ldz = 2*m;

            dbdsvdx(
              "U",         // UPLO: B is upper bidiagonal.
              "V",         // JOBZ: Compute singular values and vectors.
              "I",         // RANGE: Compute singular values in index range.
              &m,          // N: Order of the bidiagonal matrix.
              D_loc,       // D: Diagonal elements of B.
              E_loc,       // E: Superdiagonal elements of B.
              &zero,       // VL: Not referenced.
              &zero,       // VU: Not referenced.
              &il,         // IL: Lower index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &iu,         // IU: Upper index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &ns,         // NS: No. of singular values found.
              s.data(),    // S: Array holding the singular values.
              workdbdsvdz, // Z: Array containing the singular vectors.
              &ldz,        // LDZ: Leading dimension of Z.
              workdbdsvd,  // WORK: Scratch space.
              iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
              &info        // INFO: Exit code.
            );

            // Resize the singular values to k
            s.resize(k);

            // Copy over UB and VB**T
            for (size_t jj = 0; jj < k; jj++) {
              // Go through the Z array column by column
              for (size_t ii = 0; ii < m; ii++) {
                Uk.set(ii, jj, workdbdsvdz[(jj * (2 * m)) + ii]);
                Vkt.set(jj, ii, workdbdsvdz[(jj * (2 * m)) + m + ii]);
              }
            }
          
            // Compute the left singular vectors : U = QB * UB
            double *T_loc    = Tmats + (i * m * m);
            double *tauq_loc = tauq + (i * minmn);

            // LAPACK variables
            lapack_int nk = k;
            info = 0;
           
            // Compute QB * UB
            // Here C = UB
            dormbr(
              "Q",         // VECT: Applying a QB matrix to UB.
              "L",         // SIDE: From the left.
              "N",         // TRANS: Not transposed.
              &m,          // M: No. of rows of the matrix UB.
              &nk,         // N: No. of columns of the matrix UB.
              &m,          // K: No. of columns in matrix reduced by DGEBRD.
              T_loc,       // A: Matrix overwritten by DGEBRD.
              &m,          // LDA: Leading dimension of A.
              tauq_loc,    // TAU: Scalar factors of the QB reflector.
              Uk.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldu,        // LDC: Leading dimension of UB.
              workqbr,     // WORK: Scratch space.
              &qbrwork,    // LWORK: Dimension of the array WORK.
              &info        // INFO: Exit code.
            );

            // Compute the right singular vectors: V**T = VB**T * PB**T * Q
            double *taup_loc = taup + (i * minmn);

            // LAPACK variables
            nk = k;
            info = 0;
           
            // Compute VB**T * PB**T
            // Here C = VB**T
            dormbr(
              "P",          // VECT: Applying a PB**T matrix to VB**T.
              "R",          // SIDE: From the right.
              "T",          // TRANS: Transposed.
              &nk,          // M: No. of rows of the matrix VB**T.
              &m,           // N: No. of columns of the matrix VB**T.
              &m,           // K: No. of rows in matrix reduced by DGEBRD.
              T_loc,        // A: Matrix overwritten by DGEBRD.
              &m,           // LDA: Leading dimension of A.
              taup_loc,     // TAU: Scalar factors of the PB reflector.
              Vkt.data_ptr, // C: The VB**T matrix containing the right singular vectors.
              &ldvt,        // LDC: Leading dimension of C.
              workpbr,      // WORK: Scratch space.
              &pbrwork,     // LWORK: Dimension of the array WORK.
              &info         // INFO: Exit code.
            );

            // Compute VB**T * PB**T * Q
            double *A_loc   = A_copy.data_ptr + (i * slice_size);
            double *tau_loc = tau + (i * minmn);

            // LAPACK variables
            info = 0;

            // Vkt is k x n and is C in this context
            // C = [VB**T * PB**T 0]
            dormlq(
              "R",          // SIDE: Apply a Q matrix to the right.
              "N",          // TRANS: Q is not transposed.
              &nk,          // M: No. of rows of the matrix C.
              &n,           // N: No. of columns of the matrix C.
              &m,           // K: No. of elementary reflectors in Q.
              A_loc,        // A: Matrix overwritten by DGELQF.
              &m,           // LDA: Leading dimension of A.
              tau_loc,      // TAU: Scalar factors of the Q reflector.
              Vkt.data_ptr, // C: The Vkt matrix containing the right singular vectors.
              &ldvt,        // LDC: Leading dimension of C.
              workqr2,      // WORK: Scratch space.
              &qrwork2,     // LWORK: Dimension of the array WORK.
              &info         // INFO: Exit code.
            );

            // Save the output
            U.setfrontalslice(Uk, i);
            S.setcol(s, i);
            Vt.setfrontalslice(Vkt, i);

            // Clear the temporaries
            Uk.clear();
            Vkt.clear();
          }
        }
        // Free temporaries (if any)
        // DBDSVD stage
        free(workdbdsvdz);
        free(workdbdsvd);
        free(iworkdbdsvd);

        // Computing U
        free(workqbr);

        // Computing Vt
        free(workpbr);
        free(workqr2);
      }
      // Free saved computations
      // QR stage
      free(tau);

      // BRD stage
      free(Tmats);
      free(tauq);
      free(taup);
      free(Dvecs);
      free(Evecs);
    } else { // Path 2t
      /*
        A = QB * B * PB**T = QB * ( UB * S * VB**T ) * PB**T
        U = QB * UB; V**T = VB**T * PB**T
      */
      //std::cout << "Stage 2: Path 2t" << std::endl;

#pragma omp parallel
      {
        // Create temporaries
        // DBDSVD stage
        double *workdbdsvd, *workdbdsvdz;
        lapack_int* iworkdbdsvd;
        workdbdsvd  = (double*) malloc(dbdsvdwork2 * sizeof(double));
        workdbdsvdz = (double*) malloc(dbdsvdzwork * sizeof(double));
        iworkdbdsvd = (lapack_int*) malloc(dbdsvdiwork2 * sizeof(lapack_int));

        // Computing U stage
        double *workqbr = (double*) malloc(qbrwork * sizeof(double));

        // Computing Vt stage
        double *workpbr = (double*) malloc(pbrwork * sizeof(double));

#pragma omp for
        for (size_t i = 0; i < nslices; i++) {
          if (ks[i] > 0) {
            // Inputs for DBDSVD
            //std::cout << "Printing Dvecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn; ii++) {
            //  std::cout << Dvecs[i*minmn + ii] << " ";
            //}
            //std::cout << std::endl;

            //std::cout << "Printing Evecs[" << i << "]" << std::endl;
            //for (size_t ii = 0; ii < minmn-1; ii++) {
            //  std::cout << Evecs[i*(minmn-1) + ii] << " ";
            //}
            //std::cout << std::endl;
            
            // Outputs for this slice
            size_t k = ks[i];
            Matrix Uk(m*k, m, k);
            Matrix Vkt(k*n, k, n);
            std::vector<double> s(minmn+pad);
            
            lapack_int ldu = m, ldvt = k;

            // Ensure matrices are zero initialised
            std::memset(Uk.data_ptr, 0.0, m * k * sizeof(double));
            std::memset(Vkt.data_ptr, 0.0, k * n * sizeof(double));

            // DBDSVD stage (recalculate the singular values and vectors)
            double *D_loc = Dvecs + (i * minmn);
            double *E_loc = Evecs + (i * (minmn - 1));
            double zero   = 0.0;
            
            // LAPACK variables
            lapack_int info = 0;
            lapack_int ns = 0, il = 1, iu = k, ldz = 2*m;

            dbdsvdx(
              "L",         // UPLO: B is lower bidiagonal.
              "V",         // JOBZ: Compute singular values and vectors.
              "I",         // RANGE: Compute singular values in index range.
              &m,          // N: Order of the bidiagonal matrix.
              D_loc,       // D: Diagonal elements of B.
              E_loc,       // E: Subdiagonal elements of B.
              &zero,       // VL: Not referenced.
              &zero,       // VU: Not referenced.
              &il,         // IL: Lower index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &iu,         // IU: Upper index of singular values returned. 1 <= IL <= IU <= min(M, N).
              &ns,         // NS: No. of singular values found.
              s.data(),    // S: Array holding the singular values.
              workdbdsvdz, // Z: Array containing the singular vectors.
              &ldz,        // LDZ: Leading dimension of Z.
              workdbdsvd,  // WORK: Scratch space.
              iworkdbdsvd, // IWORK: Integer work containing indices of unconverged elements on failure.
              &info        // INFO: Exit code.
            );

            // Resize the singular values to k
            s.resize(k);

            // Copy over UB and VB**T
            for (size_t jj = 0; jj < k; jj++) {
              // Go through the Z array column by column
              for (size_t ii = 0; ii < m; ii++) {
                Uk.set(ii, jj, workdbdsvdz[(jj * (2 * m)) + ii]);
                Vkt.set(jj, ii, workdbdsvdz[(jj * (2 * m)) + m + ii]);
              }
            }
          
            // Compute the left singular vectors : U = QB * UB
            double *A_loc    = A_copy.data_ptr + (i * slice_size);
            double *tauq_loc = tauq + (i * minmn);

            // LAPACK variables
            lapack_int nk = k;
            info = 0;
           
            // Compute QB * UB
            // Here C = UB
            dormbr(
              "Q",         // VECT: Applying a QB matrix to UB.
              "L",         // SIDE: From the left.
              "N",         // TRANS: Not transposed.
              &m,          // M: No. of rows of the matrix UB.
              &nk,         // N: No. of columns of the matrix UB.
              &n,          // K: No. of columns in matrix reduced by DGEBRD.
              A_loc,       // A: Matrix overwritten by DGEBRD.
              &m,          // LDA: Leading dimension of A.
              tauq_loc,    // TAU: Scalar factors of the QB reflector.
              Uk.data_ptr, // C: The UB matrix containing the left singular vectors.
              &ldu,        // LDC: Leading dimension of UB.
              workqbr,     // WORK: Scratch space.
              &qbrwork,    // LWORK: Dimension of the array WORK.
              &info        // INFO: Exit code.
            );

            // Compute the right singular vectors: V**T = VB**T * PB**T * Q
            double *taup_loc = taup + (i * minmn);

            // LAPACK variables
            nk = k;
            info = 0;
           
            // Compute VB**T * PB**T
            // Here C = VB**T
            dormbr(
              "P",          // VECT: Applying a PB**T matrix to VB**T.
              "R",          // SIDE: From the right.
              "T",          // TRANS: Transposed.
              &nk,          // M: No. of rows of the matrix VB**T.
              &n,           // N: No. of columns of the matrix VB**T.
              &m,           // K: No. of rows in matrix reduced by DGEBRD.
              A_loc,        // A: Matrix overwritten by DGEBRD.
              &m,           // LDA: Leading dimension of A.
              taup_loc,     // TAU: Scalar factors of the PB reflector.
              Vkt.data_ptr, // C: The VB**T matrix containing the right singular vectors.
              &ldvt,        // LDC: Leading dimension of C.
              workpbr,      // WORK: Scratch space.
              &pbrwork,     // LWORK: Dimension of the array WORK.
              &info         // INFO: Exit code.
            );

            // Save the output
            U.setfrontalslice(Uk, i);
            S.setcol(s, i);
            Vt.setfrontalslice(Vkt, i);

            // Clear the temporaries
            Uk.clear();
            Vkt.clear();
          }
        }
        // Free temporaries (if any)
        // DBDSVD stage
        free(workdbdsvdz);
        free(workdbdsvd);
        free(iworkdbdsvd);

        // Computing U
        free(workqbr);

        // Computing Vt
        free(workpbr);
      }
      // Free saved computations
      // BRD stage
      free(tauq);
      free(taup);
      free(Dvecs);
      free(Evecs);
    }
  }
  #pragma omp barrier
  t1 = omp_get_wtime();
  double stage2_time = t1 - t0;

  #pragma omp barrier
  t0 = omp_get_wtime();

  // Undo scaling
  if (lscl) {
    lapack_int li_sbuflen = S_buflen;
    if (anrm > 0.0 && anrm < smlnum) {
      //std::cout << "Reached SMLNUM" << std::endl;
      dlascl(
        "G",         // G: A is a full matrix.
        &li_zero,    // KL: Not referenced.
        &li_zero,    // KU: Not referenced.
        &smlnum,     // CFROM: Matrix scaled as A(i, j) * CTO/CFROM.
        &anrm,       // CTO: Matrix scaled as A(i, j) * CTO/CFROM.
        &li_sbuflen, // M: No. of rows of the matrix. Treat as a long array.
        &li_one,     // N: No. of columns of the matrix. Treat as a long array.
        S.data_ptr,  // A: The data array.
        &li_sbuflen, // LDA: Leading dimension of A.
        &info        // INFO: Exit code.
      );
    } else if (anrm > bignum) {
      //std::cout << "Reached BIGNUM" << std::endl;
      dlascl( 
        "G",         // G: A is a full matrix.
        &li_zero,    // KL: Not referenced.
        &li_zero,    // KU: Not referenced.
        &bignum,     // CFROM: Matrix scaled as A(i, j) * CTO/CFROM.
        &anrm,       // CTO: Matrix scaled as A(i, j) * CTO/CFROM.
        &li_sbuflen, // M: No. of rows of the matrix. Treat as a long array.    ,
        &li_one,     // N: No. of columns of the matrix. Treat as a long array.
        S.data_ptr,  // A: The data array.
        &li_sbuflen, // LDA: Leading dimension of A.
        &info        // INFO: Exit code.
      );
    }
  }

  // Free the copied tensor
  A_copy.clear();

  #pragma omp barrier
  t1 = omp_get_wtime();
  double post_time = t1 - t0;

  std::cout << "Pre time    : " << pre_time << std::endl
            << "Stage 1 time: " << stage1_time << std::endl
            << "  QR time   : " << qr_time << std::endl
            << "  BRD time  : " << brd_time << std::endl
            << "  SVD time  : " << svd_time << std::endl
            << "Thr time    : " << thr_time << std::endl
            << "Stage 2 time: " << stage2_time << std::endl
            << "Post time   : " << post_time << std::endl;

  return std::make_tuple(std::move(U), std::move(S), std::move(Vt));
}

std::tuple<JaggedTensor, JaggedMatrix, JaggedTensor> tsvdmii_compress(const Tensor &A, 
        std::vector<Matrix> M, double tol) {
    std::vector<int> order;
    for(int i = 0; i < A.ndim; i++){
        if(i < 2) continue;
        else order.push_back(i);
    }
    Tensor A_hat = transform(A, M, order);

    // Compute the slicewise ranks
    Matrix Sv    = slicewise_svdvals(A_hat);
    std::vector<size_t> ks = thresholds(Sv, tol);

    // Perform the SVD
    JaggedTensor U, Vt;
    JaggedMatrix S;
    std::tie(U, S, Vt) = slicewise_svdks(A_hat, ks);

    // Clear temporary stuff
    A_hat.clear();
    Sv.clear();

    return std::make_tuple(std::move(U), std::move(S), std::move(Vt));
}

std::tuple<Tensor, Matrix, Tensor> tsvdmi_compress(const Tensor &A, std::vector<Matrix> M, int k) {
    std::vector<int> order;
    for(int i = 0; i < A.ndim; i++){
        if(i < 2) continue;
        else order.push_back(i);
    }
    Tensor A_hat = transform(A, M, order);

    Tensor U, Vt;
    Matrix S;
    std::tie(U, S, Vt) = slicewise_svdx(A_hat, k);
    A_hat.clear();
    return std::make_tuple(std::move(U), std::move(S), std::move(Vt));
}

Tensor tsvdmi_reconstruct(const Tensor& U, const Matrix& S, const Tensor& VT, std::vector<Matrix> M){
    Tensor A_hat = slicewise_matmul(U, S, VT);   
    std::vector<int> order;
    for(int i = 0; i < A_hat.ndim; i++){
        if(i < 2) continue;
        else order.push_back(i);
    }
    Tensor A_tilde = transform(A_hat, M, order);
    A_hat.clear();
    return A_tilde;
}

Matrix tensor_contract_all_but_one(Tensor& A, Tensor& B, size_t mode, bool naive=false){
    /*
    *
    * Unfolds two tensors A and B in the same mode, and computes A_(k) B_(k)^T, storing the result C
    * in column-major order.
    *   - Instead of manually unfolding these two tensors, we can get "blocks" from each of the buffers, multiply them, 
    *     and then sum the result.
    *   - In CblasColMajor mode, treat A's memory as A^T (num_cols x n_k, lda = n_k)
    *     and B's memory as B (p x n_k, ldb = n).
    *   - We want C (n_k x p, col-major, ldc = m) = A * B^T = (A^T)^T * (B)^T
    *   - So call: C(n_k x p) = Trans(A^T) * Trans(B)
    *     i.e., cblas_dgemm(CblasColMajor, CblasTrans, CblasTrans, n_k, , k,
    *                       1.0, A, k, B, n, 0.0, C, m)
    */
    
    size_t i = 0; 

    // Take into account the mode which both are unfolding for. Remember this is A(k) (B(k))^T
    // The dimensions of the final tensor will be n_k x p. 
    // Get necessary dimensions
    std::vector<size_t> A_dims = A.getdims();
    std::vector<size_t> B_dims = B.getdims();

    size_t n_k = A_dims[mode];
    size_t p = B_dims[mode];

    // Determine the number of columns for each block and set dimensions accordingly. 
    size_t num_cols = 1;
    for (i = 0; i < mode; ++i) { 
      assert(A_dims[i] == B_dims[i] && "Dimensions of A and B must be equal except at n_k.");
      num_cols *= A_dims[i];
    }

    // This will be a cumulative matrix, makes the buffer all zeros to start.
    Matrix C(p*n_k, n_k, p);
    std::memset(C.data_ptr, 0, C.buflen * sizeof(double));

    // Get the number of "blocks" we are multiplying.
    size_t num_blocks = 1;
    for (i = mode + 1; i < A.ndim; ++i){ 
      assert(A_dims[i] == B_dims[i] && "Dimensions of A and B must be equal except at n_k.");
      num_blocks *= A_dims[i];
    }

    // Matrix multiply each block and sum in C.
    // A blocks have dimensions n_k X num_cols, B blocks have dimensions p X num_cols, hence why we transpose B by default.
    // std::cout << "p = " << p << "\nn_k = " << n_k << "\nnum_blocks = " << num_blocks << "\nnum_cols = " << num_cols << std::endl;

    if(naive){
      for (i = 0; i < num_blocks; ++i) {
        cblas_dgemm(
            CblasColMajor,                
            CblasTrans,                      
            CblasNoTrans,                         
            n_k,                                  
            p,                                
            num_cols,                          
            1.0,
            A.data_ptr + i * (n_k * num_cols),  // Change the start of the data pointer based on which block we are on.
            num_cols,                           // lda, since it's row-major, it's the number of columns.
            B.data_ptr + i * (p   * num_cols),
            num_cols,                            // ldb, since it's row-major, it's the number of columns.
            1.0,                                // accumulate into C
            C.data_ptr,
            n_k                              // ldc,  columns of C.
        );
      }
    } else {

      // Pin MKL to 1 thread per outer-OpenMP thread to avoid nested libgomp/mkl_gnu_thread
      // oversubscription.
      mkl_set_num_threads_local(1);

      // parallel version.
      double* C_data_ptr = C.data_ptr;
      size_t C_buflen = C.buflen;

      #pragma omp parallel for reduction(+:C_data_ptr[:C_buflen])
      for (size_t b = 0; b < num_blocks; ++b) {
        cblas_dgemm(
            CblasColMajor,                
            CblasTrans,                      
            CblasNoTrans,                         // B_block transposed
            n_k,                                  // m = rows of C
            p,                                // n = cols of C
            num_cols,                           // k = inner dim
            1.0,
            A.data_ptr + b * (n_k * num_cols),  // Change the start of the data pointer based on which block we are on.
            num_cols,                           // lda, since it's row-major, it's the number of columns.
            B.data_ptr + b * (p   * num_cols),
            num_cols,                            // ldb, since it's row-major, it's the number of columns.
            1.0,                                // accumulate into C
            C_data_ptr,
            n_k                              // ldc,  columns of C.
        );
      }
    }
    
    mkl_set_num_threads_local(0);

    return C;
}

Matrix tensor_contract_all_but_one_batched(const Tensor& A, const Tensor& B, size_t mode, size_t num_threads=3){
    /*
    * SAME AS TENSOR_CONTRACT_ALL_BUT_ONE, but instead, it's batched.
    * Unfolds two tensors A and B in the same mode, and computes A_(k) B_(k)^T, storing the result C
    * in column-major order.
    *   - Instead of manually unfolding these two tensors, we can get "blocks" from each of the buffers, multiply them, 
    *     and then sum the result.
    *   - In CblasColMajor mode, treat A's memory as A^T (num_cols x n_k, lda = n_k)
    *     and B's memory as B (p x n_k, ldb = n).
    *   - We want C (n_k x p, col-major, ldc = m) = A * B^T = (A^T)^T * (B)^T
    *   - So call: C(n_k x p) = Trans(A^T) * Trans(B)
    *     i.e., cblas_dgemm(CblasColMajor, CblasTrans, CblasTrans, n_k, , k,
    *                       1.0, A, k, B, n, 0.0, C, m)
    */
    
    size_t i = 0; 
    // Just making a temporary variable to store the number of "threads" we are using. 

    // Take into account the mode which both are unfolding for. Remember this is A(k) (B(k))^T
    // The dimensions of the final tensor will be n_k x p. 
    // Get necessary dimensions
    std::vector<size_t> A_dims = A.dims;
    std::vector<size_t> B_dims = B.dims;

    size_t n_k = A_dims[mode];
    size_t p = B_dims[mode];

    // Determine the number of columns for each block and set dimensions accordingly. 
    size_t num_cols = 1;
    for (i = 0; i < mode; ++i) { 
      assert(A_dims[i] == B_dims[i] && "Dimensions of A and B must be equal except at n_k.");
      num_cols *= A_dims[i];
    }

    // Get the number of "blocks" we are multiplying.
    size_t num_blocks = 1;
    for (i = mode + 1; i < A.ndim; ++i){ 
      assert(A_dims[i] == B_dims[i] && "Dimensions of A and B must be equal except at n_k.");
      num_blocks *= A_dims[i];
    }

    // The number of "leftover blocks", meaning the number of blocks in the last iteration which are not covered by all threads.
    // I.e. if num_blocks = 26 and num_threads = 4, then only the first two threads will have blocks to multiply on the last iteration.
    
    size_t leftover_blocks = num_blocks % num_threads;
    // Edge case for very small tensors.
    if (leftover_blocks == num_blocks){
      num_threads = num_blocks;
      leftover_blocks = 0;
    }

    // This will be a cumulative matrix, makes the buffer all zeros to start.
    // Storing as one matrix with n_k rows and p*num_threads columns, because there are num_threads "blocks", which will be summed later.
    Matrix C(p*n_k*num_threads, n_k, p*num_threads);
    std::memset(C.data_ptr, 0, C.buflen * sizeof(double));

    // MKL Strided Batched BLAS documentation: 
    // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2023-0/cblas-gemm-batch-strided.html
    // A blocks have dimensions n_k X num_cols, B blocks have dimensions p X num_cols, hence why we transpose B by default.
    MKL_INT cblas_m = (MKL_INT) n_k;
    MKL_INT cblas_k = (MKL_INT) num_cols;
    MKL_INT cblas_n = (MKL_INT) p;
    double cblas_alpha = 1.0;
    double cblas_beta = 1.0;
    double* cblas_a = A.data_ptr;
    MKL_INT cblas_lda = (MKL_INT) num_cols; 
    MKL_INT cblas_stridea = (MKL_INT) (n_k * num_cols);
    double* cblas_b = B.data_ptr;
    MKL_INT cblas_ldb = (MKL_INT) num_cols;
    MKL_INT cblas_strideb = (MKL_INT) (p * num_cols);
    double* cblas_c = C.data_ptr; 
    MKL_INT cblas_ldc = (MKL_INT) n_k;
    MKL_INT cblas_stridec = (MKL_INT) n_k * p;
    MKL_INT cblas_batch_size = (MKL_INT) num_threads;


    // TODO: CONSIDER CASES WHERE num_blocks % num_threads != 0.
    for(i = 0; i < num_blocks; i += num_threads){

      // Modify the batch size for the last set of blocks where not all threads have an assigned block.
      size_t batch_size = std::min(num_threads, num_blocks - i);
      cblas_batch_size = (MKL_INT) batch_size;
      // Matrix multiply each block and sum in C.
      cblas_dgemm_batch_strided(
          CblasColMajor, // Column major order. `Layout` parameter of MKL cblas call.
          CblasTrans, // A matrix is not transpose. `transa` param of MKL cblas call.
          CblasNoTrans, // B matrix is transpose. `transb` param of MKL cblas call.
          cblas_m, // Number of rows of A or C. `m` param of MKL cblas call.
          cblas_n, // Number of cols of B or C. `n` param of MKL cblas call.
          cblas_k, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
          cblas_alpha, // Scalar `alpha` param of MKL cblas call.
          cblas_a, // Data buffer of A. `a` param of MKL cblas call.
          cblas_lda, // Leading dimension of A. `lda` param of MKL cblas call.
          cblas_stridea,
          cblas_b, // Data buffer of B. `b` param of MKL cblas call.
          cblas_ldb, // Leading dimension of B. `ldb` param of MKL cblas call.
          cblas_strideb,
          cblas_beta, // Scalar `beta` param of MKL cblas call.
          cblas_c, // Data buffer of C. `c` param of MKL cblas call.
          cblas_ldc, // Leading dimension of C. `ldc` param of MKL cblas call.
          cblas_stridec,
          cblas_batch_size
      );
      // Update beginning of buffer pointers. 
      cblas_a += (n_k * num_cols * num_threads);
      cblas_b += (p * num_cols * num_threads);
    }

    // TODO: SUM C MATRICES IN PARALLEL.
    // Non-parallel implementation just to test the original, for now.
    Matrix C_sum(p*n_k, n_k, p);
    std::memset(C_sum.data_ptr, 0, C_sum.buflen * sizeof(double));

    // #pragma omp parallel for
    for(i = 0; i < C_sum.buflen; ++i){
      size_t offset;
      for(size_t t = 0; t < num_threads; ++t){
        // find where in C this index is. 
        offset = i + (t * p*n_k);
        C_sum.data_ptr[i] += C.data_ptr[offset];
        // std::cout << "C.data_ptr[" << offset << "] = " << C.data_ptr[offset] << std::endl;

      }
    }
    // C is no longer needed. 
    C.clear();
    return C_sum;
}


Matrix tensor_contract_all_but_one_old(Tensor& A, Tensor& B, size_t mode){
    /*
    * SAME AS TENSOR_CONTRACT_ALL_BUT_ONE, but instead, it's batched.
    * Unfolds two tensors A and B in the same mode, and computes A_(mode) B_(mode)^T, storing the result C
    * in column-major order.
    *   - Instead of manually unfolding these two tensors, we can get "blocks" from each of the buffers, multiply them, 
    *     and then sum the result.
    *   - In CblasColMajor mode, treat A's memory as A^T (num_cols x n_k, lda = n_k)
    *     and B's memory as B (p x n_k, ldb = n).
    *   - We want C (n_k x p, col-major, ldc = m) = A * B^T = (A^T)^T * (B)^T
    *   - So call: C(n_k x p) = Trans(A^T) * Trans(B)
    *     i.e., cblas_dgemm(CblasColMajor, CblasTrans, CblasTrans, n_k, , k,
    *                       1.0, A, k, B, n, 0.0, C, m)
    */
    
    size_t i = 0; 

    // Take into account the mode which both are unfolding for. Remember this is A(k) (B(k))^T
    // The dimensions of the final tensor will be n_k x p. 
    // Get necessary dimensions
    std::vector<size_t> A_dims = A.getdims();
    std::vector<size_t> B_dims = B.getdims();

    size_t n_k = A_dims[mode];
    size_t p = B_dims[mode];

    // Determine the number of columns for each block and set dimensions accordingly. 
    size_t num_cols = 1;
    for (i = 0; i < mode; ++i) { 
      assert(A_dims[i] == B_dims[i] && "Dimensions of A and B must be equal except at n_k.");
      num_cols *= A_dims[i];
    }

    // This will be a cumulative matrix, makes the buffer all zeros to start.
    Matrix C(p*n_k, n_k, p);
    std::memset(C.data_ptr, 0, C.buflen * sizeof(double));

    // Get the number of "blocks" we are multiplying.
    size_t num_blocks = 1;
    for (i = mode + 1; i < A.ndim; ++i){ 
      assert(A_dims[i] == B_dims[i] && "Dimensions of A and B must be equal except at n_k.");
      num_blocks *= A_dims[i];
    }

    // Matrix multiply each block and sum in C.
    // A blocks have dimensions n_k X num_cols, B blocks have dimensions p X num_cols, hence why we transpose B by default.
    // std::cout << "p = " << p << "\nn_k = " << n_k << "\nnum_blocks = " << num_blocks << "\nnum_cols = " << num_cols << std::endl;
    // MKL Strided Batched BLAS documentation: 
    // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2023-0/cblas-gemm-batch-strided.html
    MKL_INT cblas_m = (MKL_INT) n_k;
    MKL_INT cblas_k = (MKL_INT) num_cols;
    MKL_INT cblas_n = (MKL_INT) p;
    double cblas_alpha = 1.0;
    double cblas_beta = 1.0;
    double* cblas_a = A.data_ptr;
    MKL_INT cblas_lda = (MKL_INT) num_cols;
    MKL_INT cblas_stridea = (MKL_INT) (n_k * num_cols);
    double* cblas_b = B.data_ptr;
    MKL_INT cblas_ldb = (MKL_INT) num_cols;
    MKL_INT cblas_strideb = (MKL_INT) (p * num_cols);
    double* cblas_c = C.data_ptr; 
    MKL_INT cblas_ldc = (MKL_INT) n_k;
    MKL_INT cblas_stridec = (MKL_INT) 0;
    MKL_INT cblas_batch_size = (MKL_INT) num_blocks;
    
   // Make a for loop here. The "num_threads" we need to test to see what the best value is here. 
    cblas_dgemm_batch_strided(
        CblasColMajor, // Column major order. `Layout` parameter of MKL cblas call.
        CblasNoTrans, // A matrix is not transpose. `transa` param of MKL cblas call.
        CblasTrans, // B matrix is transpose. `transb` param of MKL cblas call.
        cblas_m, // Number of rows of A or C. `m` param of MKL cblas call.
        cblas_n, // Number of cols of B or C. `n` param of MKL cblas call.
        cblas_k, // Inner dimension - number of columns of A or number of rows of B. `k` param of MKL cblas call.
        cblas_alpha, // Scalar `alpha` param of MKL cblas call.
        cblas_a, // Data buffer of A. `a` param of MKL cblas call.
        cblas_lda, // Leading dimension of A. `lda` param of MKL cblas call.
        cblas_stridea,
        cblas_b, // Data buffer of B. `b` param of MKL cblas call.
        cblas_ldb, // Leading dimension of B. `ldb` param of MKL cblas call.
        cblas_strideb,
        cblas_beta, // Scalar `beta` param of MKL cblas call.
        cblas_c, // Data buffer of C. `c` param of MKL cblas call.
        cblas_ldc, // Leading dimension of C. `ldc` param of MKL cblas call.
        cblas_stridec,
        cblas_batch_size
    );

    // TODO: SUM C MATRICES IN PARALLEL.
    

    return C;
}


Tensor tensor_minus_tensor(Tensor &A, Tensor &B){
  assert(A.getdims() == B.getdims() && "Tensors A and B must have the same dimensions.");
  // Get resulting tensor dimensions.
  std::vector<size_t> TOdims(A.dims);
  
  size_t TObuflen = A.buflen;
  Tensor TO(TObuflen, A.ndim, TOdims);
  std::memset(TO.data_ptr, 0, TObuflen * sizeof(double));

  // Only use openMP fork/join for large tensors. Otherwise the cost isn't worth it.
  #pragma omp parallel for simd schedule(static) if(TObuflen > 100000)
  for(size_t i = 0; i < TObuflen; ++i){
    TO.data_ptr[i] = A.data_ptr[i] - B.data_ptr[i];
  }

  return TO;

}
void tensor_minus_tensor_(Tensor &A, Tensor &B){
  /*
  Subtract two tensors elementwise, storing the result in A; A -= B.
  */
  assert(A.getdims() == B.getdims() && "Tensors A and B must have the same dimensions.");

  size_t TObuflen = A.buflen;
  // Only use openMP fork/join for large tensors. Otherwise the cost isn't worth it.
  #pragma omp parallel for simd schedule(static) if(TObuflen > 100000)
  for(size_t i = 0; i < TObuflen; ++i){
    A.data_ptr[i] -= B.data_ptr[i];
  }
}

void tensor_plus_tensor_(Tensor &A, Tensor &B){
  /* 
  Add two tensors elementwise, storing the result in A; A += B.
  */
  assert(A.getdims() == B.getdims() && "Tensors A and B must have the same dimensions.");

  size_t TObuflen = A.buflen;
  // Only use openMP fork/join for large tensors. Otherwise the cost isn't worth it.
  #pragma omp parallel for simd schedule(static) if(TObuflen > 100000)
  for(size_t i = 0; i < TObuflen; ++i){
    A.data_ptr[i] += B.data_ptr[i];
  }
}
Tensor tensor_plus_tensor(Tensor &A, Tensor &B){
  assert(A.getdims() == B.getdims() && "Tensors A and B must have the same dimensions.");
  // Get resulting tensor dimensions.
  std::vector<size_t> TOdims(A.dims);

  size_t TObuflen = A.buflen;
  Tensor TO(TObuflen, A.ndim, TOdims);
  std::memset(TO.data_ptr, 0, TObuflen * sizeof(double));

  // Only use openMP fork/join for large tensors. Otherwise the cost isn't worth it.
  #pragma omp parallel for simd schedule(static) if(TObuflen > 100000)
  for(size_t i = 0; i < TObuflen; ++i){
    TO.data_ptr[i] = A.data_ptr[i] + B.data_ptr[i];
  }

  return TO;

}

Tensor hadamard_pointwise(Tensor &A, Tensor &B){
  /*
  Multiply two tensors elementwise.
  */
  assert(A.getdims() == B.getdims() && "Tensors A and B must have the same dimensions.");
  // Get resulting tensor dimensions.
  std::vector<size_t> TOdims(A.dims);
  
  size_t TObuflen = A.buflen;
  Tensor TO(TObuflen, A.ndim, TOdims);
  std::memset(TO.data_ptr, 0, TObuflen * sizeof(double));

  // Only use openMP fork/join for large tensors. Otherwise the cost isn't worth it.
  #pragma omp parallel for simd schedule(static) if(TObuflen > 100000)
  for(size_t i = 0; i < TObuflen; ++i){
    TO.data_ptr[i] = A.data_ptr[i] * B.data_ptr[i];
  }

  return TO;

}
Matrix get_slicewise_diagonals(Tensor &A){
  /*
  Return the diagonal values of a tensor as a matrix.
  */
  std::vector<size_t> A_dims = A.getdims();
  size_t M_rows = A_dims[0]; // This will give us k.
  size_t A_cols = A_dims[1];
  Matrix M(M_rows * A.nslices, M_rows, A.nslices);
  std::memset(M.data_ptr, 0, M.buflen * sizeof(double));

  // Only use openMP fork/join for large tensors. Otherwise the cost isn't worth it.
  #pragma omp parallel for simd schedule(static) if(M.buflen > 100000)
  for(size_t i = 0; i < M.buflen; ++i){
    int diag_index = (i % A_cols) + (i * A_cols);
    M.data_ptr[i] = A.data_ptr[diag_index];
  }

  return M;
}


// ---------------------------------------------------------------------------
// Matrix exponential, following the structure of MATLAB's expm():
//   - Higham (2005) scaling and squaring with diagonal Pade approximants of
//     degree m in {3, 5, 7, 9, 13}, selected from norm(A, 1) using the
//     theta_m thresholds.
//   - Diagonal inputs are handled directly with exp() of the diagonal.
//   - Triangular inputs have the diagonal and first superdiagonal of the
//     result recomputed exactly after the Pade evaluation and after every
//     squaring (recompute_block_diag).
// ---------------------------------------------------------------------------

static const int expm_m_vals[5] = {3, 5, 7, 9, 13};

// theta_m: largest 1-norm for which the degree m Pade approximant meets double precision unit roundoff.
static const double expm_theta[5] = {
  1.495585217958292e-002, // m = 3
  2.539398330063230e-001, // m = 5
  9.504178996162932e-001, // m = 7
  2.097847961257068e+000, // m = 9
  5.371920351148152e+000  // m = 13
};

// Pade coefficients b_0, ..., b_m (same ordering as c(1:m+1) in MATLAB).
static std::vector<double> expm_pade_coefficients(int m){
  switch(m){
    case 3:
      return {120.0, 60.0, 12.0, 1.0};
    case 5:
      return {30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0};
    case 7:
      return {17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0};
    case 9:
      return {17643225600.0, 8821612800.0, 2075673600.0, 302702400.0, 30270240.0,
              2162160.0, 110880.0, 3960.0, 90.0, 1.0};
    case 13:
      return {64764752532480000.0, 32382376266240000.0, 7771770303897600.0,
              1187353796428800.0, 129060195264000.0, 10559470521600.0,
              670442572800.0, 33522128640.0, 1323241920.0, 40840800.0,
              960960.0, 16380.0, 182.0, 1.0};
    default:
      throw std::invalid_argument("expm: unsupported Pade degree");
  }
}

// Y += alpha * X
static void expm_axpy(size_t N, double alpha, const double* X, double* Y){
  #pragma omp parallel for simd schedule(static) if(N > 100000)
  for(size_t i = 0; i < N; ++i){
    Y[i] += alpha * X[i];
  }
}

// Add alpha * I to the n x n column-major matrix Y.
static void expm_add_identity(size_t n, double alpha, double* Y){
  for(size_t i = 0; i < n; ++i){
    Y[i + i * n] += alpha;
  }
}

// C = A * B for n x n column-major matrices.
static void expm_gemm(size_t n, const double* A, const double* B, double* C){
  cblas_dgemm(
    CblasColMajor, CblasNoTrans, CblasNoTrans,
    (lapack_int) n, (lapack_int) n, (lapack_int) n,
    1.0, A, (lapack_int) n, B, (lapack_int) n,
    0.0, C, (lapack_int) n
  );
}

// 1-norm (maximum absolute column sum).
static double expm_norm1(size_t n, const double* A){
  double nrm = 0.0;
  bool nonfinite = false;
  #pragma omp parallel for schedule(static) reduction(max:nrm) reduction(||:nonfinite) if(n * n > 100000)
  for(size_t j = 0; j < n; ++j){
    double colsum = 0.0;
    for(size_t i = 0; i < n; ++i){
      colsum += std::abs(A[i + j * n]);
    }
    if(!std::isfinite(colsum)){
      nonfinite = true;
    } else if(colsum > nrm){
      nrm = colsum;
    }
  }
  return nonfinite ? std::numeric_limits<double>::infinity() : nrm;
}

// sinh(x)/x with the removable singularity at 0 handled.
static double expm_sinch(double x){
  return (x == 0.0) ? 1.0 : std::sinh(x) / x;
}

// Replace the diagonal and first superdiagonal of F (an approximation of exp(scale * T) for upper triangular T) 
// with their exact values.
static void expm_recompute_block_diag(const double* T, size_t n, double scale, double* F){
  for(size_t i = 0; i < n; ++i){
    F[i + i * n] = std::exp(scale * T[i + i * n]);
  }
  for(size_t i = 0; i + 1 < n; ++i){
    double a1 = scale * T[i + i * n];
    double a2 = scale * T[(i + 1) + (i + 1) * n];
    double t  = scale * T[i + (i + 1) * n];
    F[i + (i + 1) * n] = t * std::exp(0.5 * (a1 + a2)) * expm_sinch(0.5 * (a1 - a2));
  }
}

// Evaluate the degree m diagonal Pade approximant r_m(A) = (V - U)^{-1} (V + U), where U contains the odd
// powers of A and V the even powers. Result is written to F (n x n, column-major).
static void expm_pade_approximant(size_t n, const double* A, int m, std::vector<double>& F){
  const size_t N = n * n;
  std::vector<double> c = expm_pade_coefficients(m);
  std::vector<double> U(N, 0.0), V(N, 0.0);

  if(m == 3 || m == 5 || m == 7 || m == 9){
    // Apowers[j] = A^(2j) for j >= 1 (A^0 = I is applied implicitly).
    size_t nP = (size_t)((m + 1) / 2);
    std::vector< std::vector<double> > Apowers(nP);
    Apowers[1].resize(N);
    expm_gemm(n, A, A, Apowers[1].data());
    for(size_t j = 2; j < nP; ++j){
      Apowers[j].resize(N);
      expm_gemm(n, Apowers[j - 1].data(), Apowers[1].data(), Apowers[j].data());
    }

    // U = A * sum_{j = m+1, m-1, ..., 2} c(j) * A^(j-2)
    for(int j = m + 1; j >= 2; j -= 2){
      size_t k = (size_t)(j / 2 - 1);
      if(k == 0) expm_add_identity(n, c[j - 1], U.data());
      else       expm_axpy(N, c[j - 1], Apowers[k].data(), U.data());
    }
    std::vector<double> AU(N);
    expm_gemm(n, A, U.data(), AU.data());
    U.swap(AU);

    // V = sum_{j = m, m-2, ..., 1} c(j) * A^(j-1)
    for(int j = m; j >= 1; j -= 2){
      size_t k = (size_t)((j + 1) / 2 - 1);
      if(k == 0) expm_add_identity(n, c[j - 1], V.data());
      else       expm_axpy(N, c[j - 1], Apowers[k].data(), V.data());
    }
  } else if(m == 13){
    // For optimal evaluation need different formula for m >= 12.
    std::vector<double> A2(N), A4(N), A6(N), W(N), T(N);
    expm_gemm(n, A,  A,  A2.data());
    expm_gemm(n, A2.data(), A2.data(), A4.data());
    expm_gemm(n, A2.data(), A4.data(), A6.data());

    // U = A * (A6*(c14*A6 + c12*A4 + c10*A2) + c8*A6 + c6*A4 + c4*A2 + c2*I)
    std::fill(W.begin(), W.end(), 0.0);
    expm_axpy(N, c[13], A6.data(), W.data());
    expm_axpy(N, c[11], A4.data(), W.data());
    expm_axpy(N, c[9],  A2.data(), W.data());
    expm_gemm(n, A6.data(), W.data(), T.data());
    expm_axpy(N, c[7], A6.data(), T.data());
    expm_axpy(N, c[5], A4.data(), T.data());
    expm_axpy(N, c[3], A2.data(), T.data());
    expm_add_identity(n, c[1], T.data());
    expm_gemm(n, A, T.data(), U.data());

    // V = A6*(c13*A6 + c11*A4 + c9*A2) + c7*A6 + c5*A4 + c3*A2 + c1*I
    std::fill(W.begin(), W.end(), 0.0);
    expm_axpy(N, c[12], A6.data(), W.data());
    expm_axpy(N, c[10], A4.data(), W.data());
    expm_axpy(N, c[8],  A2.data(), W.data());
    expm_gemm(n, A6.data(), W.data(), V.data());
    expm_axpy(N, c[6], A6.data(), V.data());
    expm_axpy(N, c[4], A4.data(), V.data());
    expm_axpy(N, c[2], A2.data(), V.data());
    expm_add_identity(n, c[0], V.data());
  } else {
    throw std::invalid_argument("expm: unsupported Pade degree");
  }

  // F = (-U + V) \ (U + V)
  std::vector<double> L(N);
  F.resize(N);
  #pragma omp parallel for simd schedule(static) if(N > 100000)
  for(size_t i = 0; i < N; ++i){
    L[i] = V[i] - U[i];
    F[i] = V[i] + U[i];
  }

  lapack_int nn = (lapack_int) n, nrhs = (lapack_int) n, info = 0;
  std::vector<lapack_int> ipiv(n);
  dgesv(&nn, &nrhs, L.data(), &nn, ipiv.data(), F.data(), &nn, &info);
  if(info != 0){
    throw std::runtime_error("expm: Pade denominator is singular or dgesv failed (info = " + std::to_string((long long) info) + ")");
  }
}

Matrix matrix_exponential(const Matrix &M){
  /*
  Compute the matrix exponential exp(M) of a square, column-major matrix using the scaling and squaring algorithm
  with diagonal Pade approximants, mirroring MATLAB's expm().

  Methodology (Higham-style scaling and squaring):
    1. Special-case structure: diagonal matrices are exponentiated entrywise; lower triangular matrices are
       transposed so only the upper triangular case is handled.
    2. Compute normA = ||A||_1 (maximum absolute column sum).
    3. If normA <= theta_13, no scaling is needed. Choose the smallest Pade degree
       m in {3, 5, 7, 9, 13} with normA <= theta_m, and evaluate r_m(A) directly.
       theta_m is the largest 1-norm for which the degree m Pade approximant has a backward error below double
       precision unit roundoff (u = 2^-53), so the approximation error is at roundoff level and the cheapest
       adequate degree is used.
    4. Otherwise (normA > theta_13), use degree m = 13 and pick the smallest integer s >= 0 such that
       ||A / 2^s||_1 <= theta_13, i.e. s = ceil(log2(normA / theta_13)).
       This is computed exactly with frexp. Then compute r_13(A / 2^s) ~= exp(A / 2^s).
    5. Undo the scaling by repeated squaring, using exp(A) = (exp(A / 2^s))^(2^s), which takes s matrix products.
    6. For triangular inputs, the diagonal and first superdiagonal of the result have closed forms
       (exp(t_ii) and t_ij * exp((t_ii + t_jj)/2) * sinh((t_ii - t_jj)/2) / ((t_ii - t_jj)/2) with the scale
       factor applied). They are overwritten after the Pade evaluation and after every squaring so that
       rounding error does not accumulate on those entries.

  Pade evaluation (expm_pade_approximant): r_m(A) = (V - U)^{-1} (V + U), where U holds the odd-power terms
  of the numerator polynomial and V the even-power terms. For m = 3, 5, 7, 9 the even powers A^2, A^4, ... are
  formed once and reused. For m = 13 the evaluation uses the three products A^2, A^4, A^6 and a factored form of the
  degree 13 polynomials (the Paterson-Stockmeyer-like scheme) to minimise matrix multiplications. The final
  rational function is evaluated with a single LU solve (dgesv) rather than an explicit inverse.

  Differences from the later Al-Mohy & Higham (2009) algorithm: this implementation selects m and s from
  ||A||_1 alone. The 2009 algorithm instead estimates ||A^k||_1^(1/k) with a 1-norm estimator to choose the
  (m, s) pair, which can avoid over-scaling for non-normal matrices. That refinement is not implemented here.
  */
  if(M.nrow != M.ncol){
    throw std::invalid_argument("matrix_exponential: matrix must be square");
  }
  const size_t n = M.nrow;
  const size_t N = n * n;

  Matrix E(N, n, n);
  if(n == 0){
    return E;
  }

  const double* Ain = M.data_ptr;

  // Structure detection.
  bool isUpper = true, isLower = true;
  for(size_t j = 0; j < n && (isUpper || isLower); ++j){
    for(size_t i = 0; i < n; ++i){
      if(i == j || Ain[i + j * n] == 0.0) continue;
      if(i > j) isUpper = false;
      else      isLower = false;
    }
  }

  // Diagonal (including 1x1): exp of the diagonal.
  if(isUpper && isLower){
    std::memset(E.data_ptr, 0, N * sizeof(double));
    for(size_t i = 0; i < n; ++i){
      E.data_ptr[i + i * n] = std::exp(Ain[i + i * n]);
    }
    return E;
  }

  // Lower triangular: use exp(A^T) = exp(A)^T so only the upper triangular path is needed.
  const bool transposed = !isUpper && isLower;
  const bool isTriangular = isUpper || isLower;

  std::vector<double> A(N);
  if(transposed){
    for(size_t j = 0; j < n; ++j){
      for(size_t i = 0; i < n; ++i){
        A[j + i * n] = Ain[i + j * n];
      }
    }
  } else {
    std::copy(Ain, Ain + N, A.begin());
  }

  // Stage 2: 1-norm of A, used to choose the Pade degree m and the scaling exponent s.
  const double normA = expm_norm1(n, A.data());
  // A non-finite norm means A contains Inf or NaN, so exp(A) is undefined. Return NaNs as MATLAB does.
  if(!std::isfinite(normA)){
    std::fill(E.data_ptr, E.data_ptr + N, std::numeric_limits<double>::quiet_NaN());
    return E;
  }

  std::vector<double> F;
  const double theta_max = expm_theta[4];

  if(normA <= theta_max){
    // Stage 3: no scaling and squaring is required (s = 0).
    // Pick the cheapest Pade degree whose threshold covers normA. Degrees are tried in increasing order
    // (3, 5, 7, 9, 13) so the first satisfied threshold is the lowest adequate degree.
    int m = expm_m_vals[4];
    for(int i = 0; i < 5; ++i){
      if(normA <= expm_theta[i]){
        m = expm_m_vals[i];
        break;
      }
    }
    // F = r_m(A) ~= exp(A).
    expm_pade_approximant(n, A.data(), m, F);
    // Triangular inputs: overwrite diagonal and first superdiagonal with their exact values.
    if(isTriangular){
      expm_recompute_block_diag(A.data(), n, 1.0, F.data());
    }
  } else {
    // Stage 4: scaling. normA > theta_13, so use degree 13 on A / 2^s.
    // Choose the smallest s >= 0 with normA / 2^s <= theta_13, i.e. s = ceil(log2(normA / theta_13)).
    // frexp returns normA/theta_13 = t * 2^s with t in [0.5, 1), so s = floor(log2(.)) + 1 already equals
    // the ceiling except when the ratio is an exact power of two (t == 0.5), where one is subtracted.
    int s = 0;
    double t = std::frexp(normA / theta_max, &s);
    if(t == 0.5) s -= 1; // normA / theta_max is an exact power of 2.
    if(s < 0) s = 0;

    // Scaling by a power of two is exact in floating point, so it introduces no rounding error.
    const double scale = std::ldexp(1.0, -s);
    std::vector<double> As(A);
    #pragma omp parallel for simd schedule(static) if(N > 100000)
    for(size_t i = 0; i < N; ++i){
      As[i] *= scale;
    }

    // F = r_13(A / 2^s) ~= exp(A / 2^s).
    expm_pade_approximant(n, As.data(), expm_m_vals[4], F);
    // Triangular inputs: restore exact diagonal / superdiagonal of exp(A / 2^s) (original A, scale 2^-s).
    if(isTriangular){
      expm_recompute_block_diag(A.data(), n, scale, F.data());
    }

    // Stage 5: squaring. exp(A) = (exp(A / 2^s))^(2^s), computed as s successive squarings F <- F * F.
    // After squaring k times, F approximates exp(A / 2^(s-k)); this is the scale used when refreshing the
    // triangular entries. After k = s, F approximates exp(A).
    std::vector<double> F2(N);
    for(int k = 1; k <= s; ++k){
      expm_gemm(n, F.data(), F.data(), F2.data());
      F.swap(F2);
      // Stage 6: refresh exact diagonal / superdiagonal so rounding errors do not compound across squarings.
      if(isTriangular){
        expm_recompute_block_diag(A.data(), n, std::ldexp(1.0, -(s - k)), F.data());
      }
    }
  }

  // Copy the result out. If the input was lower triangular we computed exp(A^T) = exp(A)^T, so transpose back.
  if(transposed){
    for(size_t j = 0; j < n; ++j){
      for(size_t i = 0; i < n; ++i){
        E.data_ptr[j + i * n] = F[i + j * n];
      }
    }
  } else {
    std::copy(F.begin(), F.end(), E.data_ptr);
  }

  return E;
}


#endif
