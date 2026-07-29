
# assemble the fast low-rank representation of a globally LR covariance matrix
# with a diagonal perturbation.  This gives us a fast matrix representation for
# Σ + τ^2 I.
function lr_covmat(kernel, pts, tau2; maxrank=500)
  km   = kernelmatrix(pts, pts, kernel)
  psvd = aca_psvd(km, max(1e-14, tau2*1e-8); maxrank=maxrank)
  SymWoodbury(Diagonal(fill(tau2, length(pts))), psvd.U, Diagonal(psvd.S))
end

# C_{j,k} = kernel(pts[j], pred_pt[k]).
#
# This matrix C will be very low rank, so we can write C ≈ U*V' where U and V
# are tall and skinny. This function returns (U, V).
function lr_crosscov(kernel, pts, pred_pt_grid, maxrank)
  km = kernelmatrix(pts, pred_pt_grid, kernel)
  aca(km, 1e-11; maxrank=maxrank)
end

# A method that assembles the cross-covariance low rank approximation _to
# machine precision_, so that pulling out the non-degenerate column space
# reduces to just a simple lr factorization of the cross-cov and then a solve
# with the covariance matrix.
function global_lr_Q(kernel, pts, pred_region_center, 
                     pred_region_radius, tau2, maxrank)
  K = lr_covmat(kernel, pts, tau2)
  pred_region_grid = prediction_domain_mesh(pred_region_center, pred_region_radius)
  (U,V) = lr_crosscov(kernel, pts, pred_region_grid, maxrank) 
  A = K \ U # A is (Σ + τ^2I)^{-1}*U
  qA = qr!(A); QA = qA.Q; RA = qA.R #QA is nxcols and RA is colsxcols
  qV = qr!(V); QV = qV.Q; RV = qV.R #QV is mxcols and RV is colsxcosl
  #to do svd of KUV' = AV' = QA*RA*RV'*QV'
  #Qa,Qv are orthonormal so svd of RA*RV'
  X = RA * RV'
  U_X, S_X, V_X = svd(X)
  #so after svd M = QA* U_X * S_X * V_X' * QV'
  # we need only the left orthonormal part of M so we need only QA * U_X 
  Q  = QA * U_X  
  ΣQ = K*Q
  (Q, ΣQ)
end


function global_lr_Q(kernel, pts, pred_grid, tau2, maxrank)
  K = lr_covmat(kernel, pts, tau2; maxrank=maxrank)
  U, V = lr_crosscov(kernel, pts, pred_grid, maxrank)
  A = K \ U
  qA = qr(A)
  qV = qr(V)
  X = Matrix(qA.R * qV.R')
  U_X, _, _ = svd(X)
  Q = Matrix(qA.Q * U_X)
  ΣQ = K * Q
  (Q, ΣQ)
end

function general_Q(kernel, pts, pred_region_center,
                   pred_region_radius, maxrank::Int; rtol=1e-9)
  pred_region_grid = prediction_domain_mesh(pred_region_center, pred_region_radius)
  M  = generic_threaded_dense_assembly(kernel, pts, pts)
  Mf = cholesky(Symmetric(M))
  C  = generic_threaded_dense_assembly(kernel, pts, pred_region_grid)
  general_Q(M, Mf, C, maxrank, rtol)
end

# TODO (cg 2026/03/03 14:44): try to think about the best way to specify this
# interface. Really there should be some routine where users provide methods
# that _build_ the fast approximations to M_solve and C_apply based on the
# geometry points that prediction_domain_mesh provides or something.
function general_Q(M_apply, M_solve, C_apply, maxrank::Int, rtol::Float64)
  op = ΛOperator(M_solve, C_apply)
  Q  = if iszero(rtol)
    pqr(op; atol=0.0, rtol=0.0, rank=maxrank, sketchfact_adap=false)[1]
  else
    pqr(op; atol=1e-14, rtol=rtol, rank=maxrank)[1]
  end
  (Q, M_apply*Q)
end

# TODO (cg 2026/04/21 16:50): debug this.
function global_lr_partial_Q(kernel, pts, pred_grid, tau2, maxrank, rtol)
  @warn "This routine is only partially developed and has known bugs"
  K    = lr_covmat(kernel,  pts,  tau2; maxrank=maxrank)
  U, V = lr_crosscov(kernel, pts, pred_grid, maxrank)
  C_apply = LowRankMatrix(U, V)
  #general_Q(K, K, C_apply, maxrank, rtol)
end

