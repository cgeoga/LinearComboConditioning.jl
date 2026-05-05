
using LinearComboConditioning, StaticArrays, StableRNGs, BenchmarkTools

Base.@kwdef struct GaussKernel
  params::NTuple{1,Float64} = (1.0,)
  tau2::Float64
end
(gk::GaussKernel)(x,y) = exp(-(norm(x-y)/gk.params[1])^2) + Float64(x==y)*gk.tau2

function keep_box(pt::SVector{2,Float64}) 
  (p1, p2) = pt
  !((0.3 <= p1 <= 0.7) && (0.3 <= p2 <= 0.7))
end

const pts = rand(StableRNG(123), SVector{2,Float64}, 5_000)
filter!(keep_box, pts)
ptsm = permutedims(reduce(hcat, pts))

kernel1 = GaussKernel(;params=(0.75,), tau2=0.0)
Q1      = global_lr_Q(kernel1, pts, SA[0.5, 0.5], sqrt(2)*0.2, 0.1, 500)[1]

kernel2 = GaussKernel(;params=(0.25,), tau2=0.0)
Q2      = global_lr_Q(kernel2, pts, SA[0.5, 0.5], sqrt(2)*0.2, 0.1, 500)[1]

writedlm("Q_more_correlated.csv", hcat(ptsm, Q1[:,[1,2,9,11]]), ',')
writedlm("Q_less_correlated.csv", hcat(ptsm, Q2[:,[1,6,9,13]]), ',')

