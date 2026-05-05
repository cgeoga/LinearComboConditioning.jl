
using StableRNGs, StaticArrays, BesselK, Statistics
using LinearComboConditioning

Base.@kwdef struct MaternKernel
  params::NTuple{3,Float64} = (1.0, 0.25, 0.75)
  tau2::Float64
end
(mk::MaternKernel)(x,y) = matern(x, y, mk.params) + Float64(x==y)*mk.tau2

function genpts(seed, center, radius)
  filter(x->norm(x-center) > radius, 
         rand(StableRNG(seed), SVector{2,Float64}, 1_000))
end

results  = Dict(map((0.0, 0.01, 0.1, 0.25)) do tau2
  center = SA[0.5, 0.5]
  kernel = MaternKernel(;tau2)
  tau2 => mean([1234 + j for j in 0:50]) do seed 
    pts = genpts(seed, center, 0.15)
    M   = [kernel(x, y) for x in pts, y in pts]
    sim = cholesky(Symmetric(M)).U'*randn(StableRNG(2*seed), length(pts))
    compare = ExactKLComparison(kernel, center, pts, sim)
    getindex.(compare.(5:5:100), 1)
  end
end)

Q_results  = Dict(map((0.0, 0.01, 0.1, 0.25)) do tau2
  center = SA[0.5, 0.5]
  kernel = MaternKernel(;tau2)
  tau2 => mean([1234 + j for j in 0:50]) do seed 
    pts = genpts(seed, center, 0.15)
    M   = [kernel(x, y) for x in pts, y in pts]
    sim = cholesky(Symmetric(M)).U'*randn(StableRNG(2*seed), length(pts))
    compare = ExactKLComparison(kernel, center, pts, sim)
    map(5:5:30) do rnk
      Q = general_Q(kernel, pts, center, 0.1, rnk; rtol=0.0)[1]
      compare(Q)[1]
    end
  end
end)

# For first panel:
kernel = MaternKernel(;tau2=0.1)
pts = genpts(123, SA[0.5, 0.5], 0.15)
M   = [kernel(x, y) for x in pts, y in pts]
sim = cholesky(Symmetric(M)).U'*randn(StableRNG(2*123), length(pts))


