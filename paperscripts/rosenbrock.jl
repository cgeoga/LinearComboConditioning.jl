
using LinearComboConditioning, StaticArrays, LowRankApprox, BesselK, StableRNGs, Statistics

Base.@kwdef struct Rosenbrock
  params::NTuple{2,Float64} = (1.0, 100.0)
end
(rf::Rosenbrock)(x) = sqrt((rf.params[1] - x[1])^2 + rf.params[2]*(x[2] - x[1]^2)^2)

Base.@kwdef struct GaussKernel
  M::SMatrix{2, 2, Float64, 4} = SMatrix{2,2,Float64,4}(Diagonal(ones(2)))
  tau2::Float64
end
(gk::GaussKernel)(x,y) = 2325*exp(-dot(x-y, gk.M, x-y)) + Float64(x==y)*gk.tau2

g1d = range(-2.0, 2.0, length=128)
pts = vec(SVector{2,Float64}.(Iterators.product(g1d, g1d)))

θ      = 1.374 
rot    = @SMatrix [cos(θ) -sin(θ)
                   sin(θ)  cos(θ)]
ev     = @SMatrix [0.021 0.0
                   0.0 0.26]
aniso  = rot*ev*rot'

results = map((0.01, 2.0)) do tau2

  kernel = GaussKernel(M=aniso, tau2=tau2)

  rf        = Rosenbrock()
  data_pure = [rf(x + SA[1.0, 1.0]) for x in pts] 
  noise     = randn(StableRNG(12345), length(pts)).*sqrt(tau2)
  data      = data_pure .+ noise

  center    = SA[0.0, 0.0]
  ix        = findall(x->norm(x-center) > 0.75, pts)
  pts_have  = pts[ix]
  data_have = data[ix]

  non_ix      = findall(x->norm(x-center) < 0.75, pts)
  pts_nohave  = pts[non_ix]
  data_nohave = data[non_ix]

  truth = LinearComboConditioning.dense_predict(kernel, pts_have, data_have, pts_nohave)

  exact = ExactKLComparison(kernel, center, pts_have, data_have)

  knn_pred = LinearComboConditioning.KNNPredictor(kernel, pts_have, data_have)
  Q_pred   = LinearComboConditioning.LCPredictor(kernel, pts_have, data_have,
                                                 center, 0.45, 30)

  knn_preds_10   = [knn_pred(x, 10)   for x in pts_nohave] 
  knn_preds_100  = [knn_pred(x, 100)  for x in pts_nohave] 
  knn_preds_1000 = [knn_pred(x, 1000) for x in pts_nohave] 
  Q_preds        = [Q_pred(x)         for x in pts_nohave]

  (;data_pure, data, ix, pts_have, data_have, pts_nohave, data_nohave, truth,
   exact, knn_preds_10, knn_preds_100, knn_preds_1000, Q_preds)

end

# Warning: this serialized result is several gigs in size.
using Serialization
serialize("rosenbrock_results.jls", results)

