
using LinearAlgebra, Random, DelimitedFiles, StableRNGs, StaticArrays, Vecchia, sequentialknn_jll, NearestNeighbors, Distributions, Statistics
using LinearComboConditioning, GriddedKernelMatrices, Krylov, BandlimitedOperators, LowRankApprox
import LinearComboConditioning: generic_threaded_dense_assembly

Random.seed!(1234) 

function load_data()
  raw_have  = readdlm("ssta_have.csv", ',')
  raw_pred  = readdlm("ssta_pred.csv", ',')
  pts_have  = SVector{2,Float64}.(eachrow(raw_have[:,1:2]))
  pts_pred  = SVector{2,Float64}.(eachrow(raw_pred[:,1:2]))
  data_have = raw_have[:,3]
  data_pred = raw_pred[:,3]
  (;pts_have, data_have, pts_pred, data_pred)
end

function crps(y::AbstractVector, μ::AbstractVector, σ²::AbstractVector)
  σ = sqrt.(σ²)
  z = @. (y - μ) / σ
  d = Normal()
  Φ = cdf.(d, z)
  ϕ = pdf.(d, z)
  crps = @. σ * (z * (2Φ - 1) + 2ϕ - 1 / sqrt(π))
  mean(crps)
end

const mle = [0.705, 1.965, 0.321, 0.326, 0.341]
function kernel(x, y, params)
  (sig, alpha, beta, range_x, range_y) = params
  x == y && return sig^2
  sc = SA[range_x, range_y]
  r  = norm(x./sc-y./sc)
  (sig^2)*(1 + r^alpha)^(-beta/alpha)
end
mle_kernel(h)    = kernel(zero(h), h, mle)
mle_kernel(x, y) = mle_kernel(x-y)

# Split the prediction data into far points and near points, because we
# certainly would not contend that predicting a place with points _right_ nearby
# is more efficiently done with this method.
(;pts_have, data_have, pts_pred, data_pred) = load_data()

pts_missing_box = findall(x-> 12.0 <= x[1] <= 21.0 && -113.0 <= x[2] <= -105.0, pts_have)
pts_pred_ix     = findall(x-> (12.0 <= x[1] <= 21.0 && -113.0 <= x[2] <= -105.0), pts_pred)
pts_pred        = pts_pred[pts_pred_ix]
data_pred       = data_pred[pts_pred_ix]

const pts_have_box    = pts_have[pts_missing_box]
const data_have_box   = data_have[pts_missing_box]
const pts_have_nobox  = pts_have[setdiff(eachindex(pts_have), pts_missing_box)]
const data_have_nobox = data_have[setdiff(eachindex(pts_have), pts_missing_box)]

# Use the LC-conditioning method for the far-away points
function lc_pred_and_cvar(;rank=50, rtol=0.0)
  nodes       = BandlimitedOperators.glquadrule((24,24), (12.0, -113.0), (21.0, -105.0))[1]
  marginal_op = lattice_kernel_matrix(pts_have_nobox, mle_kernel, VecchiaPreconditioner(k=60))
  cross_op    = [mle_kernel(x-y) for x in pts_have_nobox, y in nodes]
  (Q, ΣQ)     = LinearComboConditioning.general_Q(marginal_op, marginal_op, 
                                                  cross_op, rank, rtol)
  # Carefully predict with the conditioning information of 
  # vcat(data_have_box, Q^T*data_have_nobox).
  M11     = generic_threaded_dense_assembly(mle_kernel, pts_have_box, pts_have_box)
  C12     = lattice_kernel_matrix(pts_have_box, pts_have_nobox, mle_kernel)
  B       = C12*Q
  qdat    = vcat(data_have_box, Q'*data_have_nobox)
  M       = [M11 B
             B' Q'*ΣQ]
  # TODO (cg 2026/07/07 21:15): debug what's going on here
  display(eigvals(Symmetric(M)))
  Mf      = cholesky!(Symmetric(M))
  solve   = Mf \ qdat
  cross1  = generic_threaded_dense_assembly(mle_kernel, pts_pred, pts_have_box)
  cross2  = lattice_kernel_matrix(pts_pred, pts_have_nobox, mle_kernel)*Q
  cross12 = hcat(cross1, cross2)
  preds  = cross12*solve
  # conditional variances:
  V      = Mf.L\cross12'
  k0     = mle_kernel(SA[0.0, 0.0])
  cvars  = k0 .- vec(sum(abs2, V, dims=1))
  (;preds, cvars)
end

function vc_pred_and_cvar(;k_data=250, k_pred=250)
  pcfg  = VecchiaApproximation(pts_have, kernel, data_have;
                               conditioning=KNNConditioning(k_data),
                               ordering=RandomOrdering(StableRNG(123)))
  pobj  = predict(pcfg, pts_pred, mle,
                  conditioning=KNNConditioning(k_pred),
                  ordering=RandomOrdering(StableRNG(1234)))
  preds = vec(conditional_mean(pobj))
  cvars = vec(collect(conditional_variances(pobj)))
  (;preds, cvars)
end

if !(@isdefined predictions_ve)
@time predictions_lc = lc_pred_and_cvar()
@time predictions_ve = vc_pred_and_cvar()
end

rmse_lc = norm(pred_data_far - predictions_lc.preds)/sqrt(length(pred_data_far))
rmse_ve = norm(pred_data_far - predictions_ve.preds)/sqrt(length(pred_data_far))
crps_lc = crps(pred_data_far, predictions_lc.preds, predictions_lc.cvars)
crps_ve = crps(pred_data_far, predictions_ve.preds, predictions_ve.cvars)

have_ptsm = permutedims(reduce(hcat, pts_have))
pred_ptsm = permutedims(reduce(hcat, pred_pts_far))

writedlm("given_data.csv", hcat(have_ptsm, data_have),     ',')
writedlm("pred_data.csv",  hcat(pred_ptsm, pred_data_far), ',')
writedlm("pred_lc.csv",    hcat(pred_ptsm, predictions_lc.preds), ',')
writedlm("pred_ve.csv",    hcat(pred_ptsm, predictions_ve.preds), ',')

