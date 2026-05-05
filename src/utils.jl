
function generic_threaded_dense_assembly(kernel, pts1, pts2)
  out = zeros(length(pts1), length(pts2))
  @inbounds begin
    Threads.@threads for k in eachindex(pts2)
      for j in eachindex(pts1)
        out[j,k] = kernel(pts1[j], pts2[k])
      end
    end
  end
  out
end

