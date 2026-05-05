
using StaticArrays, StableRNGs
using Vecchia, ForwardDiff, NLPModels, UnoSolver 

Base.@kwdef struct Rosenbrock
  params::NTuple{2,Float64} = (1.0, 100.0)
end
(rf::Rosenbrock)(x) = sqrt((rf.params[1] - x[1])^2 + rf.params[2]*(x[2] - x[1]^2)^2)

function kernel(x, y, params)
  (σ2, θ, λ1, λ2, tau2) = params
  rot = @SMatrix [cos(θ) -sin(θ)
                  sin(θ)  cos(θ)]
  ev  = @SMatrix [λ1 0.0
                  0.0 λ2]
  M   = rot*ev*rot'
  σ2*exp(-dot(x-y, M, x-y)) + Float64(x==y)*tau2
end

g1d = range(-2.0, 2.0, length=128)
pts = vec(SVector{2,Float64}.(Iterators.product(g1d, g1d)))

rf        = Rosenbrock()
data_pure = [rf(x + SA[1.0, 1.0]) for x in pts] 
noise     = randn(StableRNG(12345), length(pts)).*sqrt(2.0)
data      = data_pure .+ noise

center = SA[0.0, 0.0]

ix        = findall(x->norm(x-center) > 0.75, pts)
pts_have  = pts[ix]
data_have = data[ix]

cfg    = VecchiaApproximation(pts_have, kernel, data_have)
solver = NLPModelsSolver(uno; preset="funnelsqp")
init   = [5.0, 1.15*pi/3, 0.1, 5.0, 1.0]
mle    = vecchia_estimate(cfg, init, solver;
                          box_lower=[1e-5,    -pi/2, 1e-5, 1e-5, 0.0],
                          box_upper=[10_000.0, pi/2, 100.0, 100.0, 5.0])

