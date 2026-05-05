
using LinearComboConditioning, StaticArrays, StableRNGs, BenchmarkTools

Base.@kwdef struct GaussKernel
  params::NTuple{1,Float64} = (1.0,)
  tau2::Float64
end
(gk::GaussKernel)(x,y) = exp(-(norm(x-y)/gk.params[1])^2) + Float64(x==y)*gk.tau2

const center       = SA[0.5, 0.5]
const data_sizes   = [2^k for k in 10:20]

function Q_timing(range_param, radius, ::Val{D}) where{D}
  map(data_sizes) do n
    kernel = GaussKernel(;params=(range_param,), tau2=0.1)
    pts = rand(StableRNG(1234), SVector{D,Float64}, n)
    @show length(pts)
    filter!(x->norm(x - center) > radius*1.05, pts)
    el = @belapsed global_lr_Q($kernel, $pts, $center, $radius, $(0.1), $(10_000))
    result = global_lr_Q(kernel, pts, center, radius, 0.1, 10_000)
    size(result[1], 2) == 10_000 && throw(error("Invalid result: max rank hit"))
    (length(pts), size(result[1],2), el)
  end
end

Q_2d_vals_rad1 = [Q_timing(r, 0.1, Val(2)) for r in (0.1, 1.0, 10.0)]
Q_2d_vals_rad2 = [Q_timing(r, 0.2, Val(2)) for r in (0.1, 1.0, 10.0)]
Q_2d_vals_rad3 = [Q_timing(r, 0.3, Val(2)) for r in (0.1, 1.0, 10.0)]

using Serialization
serialize("timing_results.jls", (Q_2d_vals_rad1, Q_2d_vals_rad2, Q_2d_vals_rad3))

