
using DelimitedFiles, StableRNGs, StaticArrays, Vecchia, sequentialknn_jll, ForwardDiff, NLPModels, UnoSolver

function load_data()
  raw_have  = readdlm("ssta_have.csv", ',')
  raw_pred  = readdlm("ssta_pred.csv", ',')
  pts_have  = SVector{2,Float64}.(eachrow(raw_have[:,1:2]))
  pts_pred  = SVector{2,Float64}.(eachrow(raw_pred[:,1:2]))
  data_have = raw_have[:,3]
  data_pred = raw_pred[:,3]
  (;pts_have, data_have, pts_pred, data_pred)
end

# MLE: [0.705, 1.965, 0.321, 0.326, 0.341]
function kernel(x, y, params)
  (sig, alpha, beta, range_x, range_y) = params
  x == y && return sig^2
  sc = SA[range_x, range_y]
  r  = norm(x./sc-y./sc)
  (sig^2)*(1 + r^alpha)^(-beta/alpha)
end

function fit_cauchy()
  processed = load_data()
  pts  = processed.pts_have
  data = processed.data_have
  cfg  = VecchiaApproximation(pts, kernel, data;
                              conditioning=KNNConditioning(15),
                              ordering=RandomOrdering(StableRNG(123)))
  solver = NLPModelsSolver(uno; preset="filtersqp")
  vecchia_estimate(cfg, [0.705, 1.965, 0.321, 0.326, 0.341], solver;
                   box_lower=[1e-5,  1.0, 1e-5, 1e-5, 1e-5],
                   box_upper=[100.0, 2.0, 10.0, 1e3,  1e3])
end

mle = fit_cauchy() # -223028

