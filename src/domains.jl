
# For now, specializing this to 2D to make the code simpler.
function prediction_domain_mesh(center::SVector{2,Float64}, radius::Float64; sqrtn=100)
  g1 = range(center[1]-radius, center[1]+radius, length=sqrtn)
  g2 = range(center[2]-radius, center[2]+radius, length=sqrtn)
  g  = vec(SVector{2,Float64}.(Iterators.product(g1, g2)))
  filter(x->norm(x-center) < radius, g)
end

