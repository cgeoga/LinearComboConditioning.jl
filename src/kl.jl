
function mvn_x_cond_y(y, σ2x, Σy, Σxy)
  Σyf = cholesky(Σy)
  solved_cross = Σyf \ Σxy
  Normal(dot(solved_cross, y), sqrt(σ2x - dot(Σxy, solved_cross)))
end

struct ExactKLComparison{D}
  pts::Vector{SVector{D,Float64}}
  pred_pt::SVector{D,Float64}
  sorted_ixs::Vector{Int64}
  Σ_cond::Matrix{Float64}
  Σ_cross::Vector{Float64}
  cond_data::Vector{Float64}
  σ2_pred::Float64
  exact_dist::Normal{Float64}
end

# Compute the KL divergence between the exact conditional distribution and the
# conditional distribution with Q^T y.
function (qkl::ExactKLComparison{D})(Q::Matrix) where{D}
  Σ_H  = Symmetric(Q'*qkl.Σ_cond*Q)
  Σ_cH = Q'*qkl.Σ_cross
  Hy   = Q'*qkl.cond_data
  H_dist = mvn_x_cond_y(Hy, qkl.σ2_pred, Σ_H, Σ_cH)
  (kldivergence(qkl.exact_dist, H_dist), H_dist)
end

# Compute the KL divergence between the exact conditional distribution and the
# conditional distribution with k nearest neighbors.
function (qkl::ExactKLComparison{D})(k::Int) where{D}
  k_ixs  = qkl.sorted_ixs[1:k]
  Σ_H    = Symmetric(qkl.Σ_cond[k_ixs, k_ixs])
  Σ_cH   = qkl.Σ_cross[k_ixs,:]
  Hy     = qkl.cond_data[k_ixs]
  H_dist = mvn_x_cond_y(Hy, qkl.σ2_pred, Σ_H, Σ_cH)
  (kldivergence(qkl.exact_dist, H_dist), H_dist)
end

# Compute the KL divergence between the exact conditional distribution and the
# conditional distribution that uses a Q _and_ k nearest neighbors.
function (qkl::ExactKLComparison{D})(Q::Matrix, k::Int) where{D}
  H     = hcat(Q, zeros(size(Q,1), k))
  k_ixs = qkl.sorted_ixs[1:k]
  for (j, k) in zip((size(Q,2)+1):size(H,2), k_ixs)
    H[k, j] = 1.0
  end
  Σ_H  = Symmetric(H'*(qkl.Σ_cond*H))
  Σ_cH = H'*qkl.Σ_cross
  Hy   = H'*qkl.cond_data
  H_dist = mvn_x_cond_y(Hy, qkl.σ2_pred, Σ_H, Σ_cH)
  (kldivergence(qkl.exact_dist, H_dist), H_dist)
end

function ExactKLComparison(kernel, pred_pt::SVector{D,Float64}, 
                           cond_pts::Vector{SVector{D,Float64}}, 
                           cond_data) where{D}
  Σ_cond  = [kernel(x, y)       for x in cond_pts, y in cond_pts]
  Σ_cross = [kernel(x, pred_pt) for x in cond_pts]
  # TODO (cg 2026/04/01 17:04): figure out a more elegant way to handle the
  # nugget in stuff like this.
  σ2_pred = kernel(pred_pt, pred_pt) - kernel.tau2
  s_ixs   = sortperm([norm(x-pred_pt) for x in cond_pts]) 
  ExactKLComparison(cond_pts, pred_pt, s_ixs, Σ_cond, Σ_cross, cond_data, σ2_pred, 
                    mvn_x_cond_y(cond_data, σ2_pred, Σ_cond, Σ_cross))
end

