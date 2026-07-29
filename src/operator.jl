
# representing v ↦ Σ^{-1} C v, where Σ^{-1} v (via ldiv!(M_solve, v)) may or may
# not include a nugget.
struct ΛOperator{M,C}
  M_solve::M
  C_apply::C
  x_buf::Vector{Float64}
end

ΛOperator(M_solve, C_apply) = ΛOperator(M_solve, C_apply, zeros(size(M_solve, 1)))

Base.size(lo::ΛOperator{M,C})    where{M,C}   = size(lo.C_apply)
Base.size(lo::ΛOperator{M,C}, j) where{M,C}   = size(lo.C_apply, j)
Base.eltype(lo::ΛOperator{M,C}) where{M,C}    = Float64

LinearAlgebra.issymmetric(lo::ΛOperator{M,C}) where{M,C} = false
LinearAlgebra.ishermitian(lo::ΛOperator{M,C}) where{M,C} = false
LinearAlgebra.adjoint(lo::ΛOperator{M,C}) where{M,C} = Adjoint{Float64, ΛOperator{M,C}}(lo)

function LinearAlgebra.mul!(buf::AbstractVector{Float64}, lo::ΛOperator{M,C}, 
                            v::AbstractVector{Float64}) where{M,C}
  mul!(lo.x_buf, lo.C_apply, v)
  ldiv!(buf, lo.M_solve, lo.x_buf)
end

function LinearAlgebra.mul!(buf::AbstractVector{Float64}, 
                            alo::Adjoint{Float64, ΛOperator{M,C}}, 
                            v::AbstractVector{Float64}) where{M,C}
  lo = alo.parent
  ldiv!(lo.x_buf, lo.M_solve, v)
  mul!(buf, lo.C_apply', lo.x_buf)
end

function LinearAlgebra.mul!(buf, lo::ΛOperator{M,C}, v) where{M,C}
  buf .= lo.M_solve\(lo.C_apply*v)
  buf
end

function LinearAlgebra.mul!(buf, alo::Adjoint{Float64, ΛOperator{M,C}}, v) where{M,C}
  lo   = alo.parent
  buf .= lo.C_apply'*(lo.M_solve\v)
  buf
end

function Base.:*(lo::ΛOperator{M,C}, v) where{M,C}
  out = Matrix{Float64}(undef, size(lo, 1), size(v, 2))
  mul!(out, lo, v)
end

function Base.:*(alo::Adjoint{Float64, ΛOperator{M,C}}, v) where{M,C}
  out = Matrix{Float64}(undef, size(lo, 2), size(v, 2))
  mul!(out, alo, v)
end

# U*V', represented implicitly.
struct LowRankMatrix
  U::Matrix{Float64}
  V::Matrix{Float64}
end

Base.size(lrm::LowRankMatrix)    = (size(lrm.V, 1), size(lrm.U, 1))
Base.size(lrm::LowRankMatrix, j) = size(lrm)[j]
Base.eltype(lrm::LowRankMatrix)  = Float64

LinearAlgebra.issymmetric(lrm::LowRankMatrix) = (lrm.U == lrm.V)
LinearAlgebra.ishermitian(lrm::LowRankMatrix) = (lrm.U == lrm.V)
LinearAlgebra.adjoint(lrm::LowRankMatrix) = Adjoint{Float64, LowRankMatrix}(lrm)

function LinearAlgebra.mul!(buf::AbstractVector{Float64}, lrm::LowRankMatrix, 
                            v::AbstractVector{Float64})
  buf .= lrm.U*(lrm.V'*v)
end

function LinearAlgebra.mul!(buf::AbstractVector{Float64}, 
                            alrm::Adjoint{Float64, LowRankMatrix}, 
                            v::AbstractVector{Float64})
  lrm = alrm.parent
  buf .= lrm.V*(lrm.U'*v)
end

function LinearAlgebra.mul!(buf, lrm::LowRankMatrix, v)
  buf .= lrm.U*(lrm.V'*v)
end

function LinearAlgebra.mul!(buf, alrm::Adjoint{Float64, LowRankMatrix}, v)
  lrm = alrm.parent
  buf .= lrm.V*(lrm.U'*v)
end

