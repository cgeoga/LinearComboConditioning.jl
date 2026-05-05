
struct Anterpolator{F}
  itp::F
end

function Anterpolator(pts::Vector{SVector{2,Float64}}, qv,
                      kernel, center, radius; tol=1e-8)
  lb = center .- SVector{2,Float64}([radius/sqrt(2), radius/sqrt(2)])
  ub = center .+ SVector{2,Float64}([radius/sqrt(2), radius/sqrt(2)])
  fn(t) = sum(j->qv[j]*kernel(pts[j], t), eachindex(pts, qv))
  Anterpolator(chebinterp(fn, lb, ub; tol, max_order=(32,32)))
end

(atp::Anterpolator)(x) = atp.itp(x)

function dense_predict(kernel, pts_have, data_have, pts_want)
  Σ  = [kernel(x, y) for x in pts_have, y in pts_have]
  C  = [kernel(x, y) for x in pts_want, y in pts_have]
  Σf = cholesky!(Symmetric(Σ))
  cmean = C*(Σf\data_have)
  # TODO (cg 2026/04/01 17:04): figure out a more elegant way to handle the
  # nugget in stuff like this.
  cvar  = ([kernel(x, y) for x in pts_want, y in pts_want] - kernel.tau2*I) - C*(Σf\C')
  return (cmean, cvar)
  MvNormal(cmean, Symmetric(cvar))
end

struct LCPredictor{K,D,G}
  kernel::K
  pts::Vector{SVector{D,Float64}}
  Q::Matrix{Float64}
  QtΣQ::Cholesky{Float64, Matrix{Float64}}
  solved_data::Vector{Float64}
  anterpolators::Vector{Anterpolator{G}}
end

function LCPredictor(kernel, pts, data::Vector, pred_region_center,
                     pred_region_radius, maxrank::Int; rtol=1e-9)
  # Extract Q and Σ*Q:
  (Q, ΣQ) = general_Q(kernel, pts, pred_region_center, pred_region_radius,
                      maxrank; rtol)
  QtΣQ = cholesky!(Symmetric(Q'*ΣQ))
  # Compute data products to save for later:
  Qty  = Q'*data
  solved_data = QtΣQ\Qty
  # Compute anterpolated cross-covariances:
  anterpolators = map(eachcol(Q)) do Qj
    Anterpolator(pts, Qj, kernel, pred_region_center, pred_region_radius; tol=rtol)
  end
  LCPredictor(kernel, pts, Q, QtΣQ, solved_data, anterpolators)
end

# O(1) runtime cost (after O(n) precomputation)!
function (lcp::LCPredictor{K,D})(pred_pt::SVector{D,Float64}) where{K,D}
  k    = [lcp.kernel(x, pred_pt) for x in lcp.pts]
  Qtk  = [fun(pred_pt) for fun in lcp.anterpolators]
  # TODO (cg 2026/04/01 17:04): figure out a more elegant way to handle the
  # nugget in stuff like this.
  k0  = lcp.kernel(pred_pt, pred_pt) - lcp.kernel.tau2
  Normal(dot(Qtk, lcp.solved_data), sqrt(k0 - dot(Qtk, lcp.QtΣQ\Qtk)))
end

struct KNNPredictor{K,D,T}
  kernel::K
  pts::Vector{SVector{D,Float64}}
  data::Vector{Float64}
  tree::T
end

function KNNPredictor(kernel, pts, data)
  tree = KDTree(pts)
  KNNPredictor(kernel, pts, data, tree)
end

function (knnp::KNNPredictor{K,D})(x::SVector{D,Float64}, k) where{K,D}
  ixs   = knn(knnp.tree, x, k)[1]
  (cpts, cdata) = (knnp.pts[ixs], knnp.data[ixs])
  Σ  = Symmetric([knnp.kernel(xj,xk) for xj in cpts, xk in cpts])
  k  = [knnp.kernel(xj,x) for xj in cpts]
  # TODO (cg 2026/04/01 17:04): figure out a more elegant way to handle the
  # nugget in stuff like this.
  σ2 = knnp.kernel(x, x) - knnp.kernel.tau2
  mvn_x_cond_y(cdata, σ2, Σ, k)
end

