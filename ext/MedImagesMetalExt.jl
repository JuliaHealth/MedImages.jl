module MedImagesMetalExt

# Loaded automatically when both MedImages and Metal are loaded.

using MedImages
using Metal

import MedImages.Utils: device_enum, backend_eltype

device_enum(::Metal.MetalBackend) = MedImages.METAL_current_device

# Metal has no 64-bit floats. `to_backend` narrows voxel data with these methods;
# origin, spacing and direction are not arrays and stay Float64 on the CPU.
backend_eltype(::Metal.MetalBackend, ::Type{Float64}) = Float32
backend_eltype(::Metal.MetalBackend, ::Type{ComplexF64}) = ComplexF32

end # module MedImagesMetalExt
