module LinearComboConditioning

  using LinearAlgebra, StaticArraysCore, ACAFact, WoodburyMatrices, LowRankApprox, Distributions, FastChebInterp, NearestNeighbors

  include("utils.jl")

  include("domains.jl")

  include("operator.jl")

  include("lr_assembly.jl")
  export global_lr_Q, general_Q

  include("kl.jl")
  export ExactKLComparison

  include("predict.jl")

end 
