
using LinearComboConditioning, StaticArrays, StableRNGs, BenchmarkTools, Distributions

Base.@kwdef struct GaussKernel
  params::NTuple{1,Float64} = (1.0,)
  tau2::Float64
end
(gk::GaussKernel)(x,y) = exp(-(norm(x-y)/gk.params[1])^2) + Float64(x==y)*gk.tau2

const pts = rand(StableRNG(12), SVector{2,Float64}, 5_000)
filter!(x->norm(x - SA[0.5, 0.5]) > 0.2, pts)

const base_kernel = GaussKernel(;params=(0.25,), tau2=0.1)

const data = let dummy = 0
  K  = Symmetric([base_kernel(x,y) for x in pts, y in pts])
  Kf = cholesky!(Symmetric(K))
  Kf.U'*randn(StableRNG(23), length(pts))
end

function gen_pred_pts(n)
  tmp  = rand(StableRNG(1234567), SVector{2,Float64}, n)
  tmp  = [x .- SA[0.5, 0.5] for x in tmp]
  tmp  = [(rand()/8)*(x ./ norm(x)) for x in tmp]
  [x .+ SA[0.5, 0.5] for x in tmp]
end

function Q_predict_at(pred_pts, pts, data)
  Q_predictor = LinearComboConditioning.LCPredictor(base_kernel, pts, data,
                                                    SA[0.5, 0.5], 0.2, 500)
  Q_predictor.(pred_pts)
end

function k_predict_at(pred_pts, pts, data, k)
  k_predictor = LinearComboConditioning.KNNPredictor(base_kernel, pts, data)
  [k_predictor(x, k) for x in pred_pts]
end

const pred_pts_samples = [gen_pred_pts(2^k) for k in 10:15]

Q_times = map(pred_pts_samples) do pj
  @belapsed Q_predict_at($pj, $pts, $data)
end

k_times_100 = map(pred_pts_samples) do pj
  @belapsed k_predict_at($pj, $pts, $data, $(100))
end

k_times_200 = map(pred_pts_samples) do pj
  @belapsed k_predict_at($pj, $pts, $data, $(200))
end

k_times_400 = map(pred_pts_samples) do pj
  @belapsed k_predict_at($pj, $pts, $data, $(400))
end

