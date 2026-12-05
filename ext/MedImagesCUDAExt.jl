module MedImagesCUDAExt

# Loaded automatically when both MedImages and CUDA are loaded.
# Everything else in MedImages reaches the GPU through KernelAbstractions and
# Adapt, so only the CUDA-specific names live here.

using MedImages
using CUDA

import MedImages.Utils: is_cuda_array, device_enum

is_cuda_array(::CUDA.CuArray) = true

device_enum(::CUDA.CUDABackend) = MedImages.CUDA_current_device

end # module MedImagesCUDAExt
