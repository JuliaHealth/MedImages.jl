module MedImagesMetalExt

# Loaded automatically when both MedImages and Metal are loaded.

using MedImages
using Metal

import MedImages.Utils: device_enum, backend_eltype, reverse_dims

device_enum(::Metal.MetalBackend) = MedImages.METAL_current_device

# Metal has no 64-bit floats. `to_backend` narrows voxel data with these methods;
# origin, spacing and direction are not arrays and stay Float64 on the CPU.
backend_eltype(::Metal.MetalBackend, ::Type{Float64}) = Float32
backend_eltype(::Metal.MetalBackend, ::Type{ComplexF64}) = ComplexF32

# Metal.jl with GPUArrays 11 has no GPU `reverse`; indexing with reversed ranges
# runs as one kernel and returns an MtlArray.
function reverse_dims(::Metal.MetalBackend, arr::AbstractArray, dims)
    idx = ntuple(d -> d in dims ? (size(arr, d):-1:1) : Colon(), ndims(arr))
    return arr[idx...]
end

end # module MedImagesMetalExt
