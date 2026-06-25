
using StableRNGs, StaticArrays, Vecchia

Base.@kwdef struct Rosenbrock
  params::NTuple{2,Float64} = (1.0, 100.0)
end
(rf::Rosenbrock)(x) = sqrt((rf.params[1] - x[1])^2 + rf.params[2]*(x[2] - x[1]^2)^2)

Base.@kwdef struct GaussKernel
  M::SMatrix{2, 2, Float64, 4} = SMatrix{2,2,Float64,4}(Diagonal(ones(2)))
  tau2::Float64
end
(gk::GaussKernel)(x,y)   = 2325*exp(-dot(x-y, gk.M, x-y)) + Float64(x==y)*gk.tau2
(gk::GaussKernel)(x,y,p) = gk(x,y)

g1d = range(-2.0, 2.0, length=128)
pts = vec(SVector{2,Float64}.(Iterators.product(g1d, g1d)))

θ      = 1.374 
rot    = @SMatrix [cos(θ) -sin(θ)
                   sin(θ)  cos(θ)]
ev     = @SMatrix [0.021 0.0
                   0.0 0.26]
aniso  = rot*ev*rot'

kernel    = GaussKernel(M=aniso, tau2=2.0)
rf        = Rosenbrock()
data_pure = [rf(x + SA[1.0, 1.0]) for x in pts] 
noise     = randn(StableRNG(12345), length(pts)).*sqrt(2.0)
data      = data_pure .+ noise

center    = SA[0.0, 0.0]
ix        = findall(x->norm(x-center) > 0.75, pts)
pts_have  = pts[ix]
data_have = data[ix]

non_ix      = findall(x->norm(x-center) < 0.75, pts)
pts_nohave  = pts[non_ix]
data_nohave = data[non_ix]

appx = VecchiaApproximation(pts_have, kernel, data_have;
                            conditioning=KNNConditioning(100))
pred = predict(appx, pts_nohave, Float64[];
               conditioning=KNNConditioning(250))
cmu  = conditional_mean(pred)
cvs  = conditional_variances(pred)

