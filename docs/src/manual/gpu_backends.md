# GPU Backends

A `MedImage` keeps its voxels in the `voxel_data` array, and a `BatchedMedImage` keeps a 4D array with one image per slice of the last dimension. MedImages.jl writes its interpolation kernels with KernelAbstractions.jl, so a transform runs on the device that holds that array: the CPU for an `Array`, an NVIDIA GPU for a `CuArray`, an Apple GPU for an `MtlArray`.

CUDA.jl and Metal.jl are weak dependencies. `using MedImages` loads neither of them. Add the one for your GPU to the same environment and load it yourself.

## Support table

Every image records its device in the `current_device` field, whose type is the enum `current_device_enum`.

| Backend | Package to load | `current_device_enum` member | Status |
|---|---|---|---|
| CPU | none | `CPU_current_device` | The CI jobs on Linux and on macOS (Apple Silicon) run the CPU tests. |
| Apple Metal | `Metal.jl` | `METAL_current_device` | The parity suite passes on an Apple M5 Pro (macOS 27.2, Julia 1.11, Metal.jl 1.11.1). The macOS CI job runs it when `Metal.functional()` is true on the runner. |
| NVIDIA CUDA | `CUDA.jl` | `CUDA_current_device` | The parity suite runs when `nvidia-smi` is on the path. CI has no NVIDIA runner, so run `Pkg.test()` on your own machine to check this backend. |
| AMD ROCm | not supported | `AMD_current_device` | The enum member exists. There is no extension and nothing is tested. |
| Intel oneAPI | not supported | `ONEAPI_current_device` | The enum member exists. There is no extension and nothing is tested. |

The parity suite is `test/backend_tests/test_backend_parity.jl`. It runs every operation in the first six rows of the next table on the CPU and on the GPU, then compares the voxels and every metadata field. With `Nearest_neighbour_en` the voxels must be identical. With `Linear_en` and `B_spline_en` the two devices can round the last bits of a `Float32` differently, so the voxels must agree within an absolute difference of `5f-3` on a phantom whose values run from -1000 to 1200.

| Operation | On a GPU array | `BatchedMedImage` |
|---|---|---|
| `rotate_mi`, `translate_mi`, `scale_mi`, `crop_mi`, `pad_mi`, `affine_transform_mi` | Runs on the device. | yes |
| `resample_to_spacing`, `resample_to_image` | Runs on the device. | yes |
| `pad_or_crop_mi`, `change_orientation` | Runs on the device. | no batched method |
| `z_score_normalize`, `min_max_normalize`, `apply_dicom_rescale` | Runs on the device. | yes, except `apply_dicom_rescale` |
| `one_hot_encode`, `calculate_barycenter`, `calculate_max_radius` | Runs on the device. | these take arrays |
| `extract_points_from_mask` | Copies the mask to the CPU and returns CPU points. | takes an array |
| `create_nii_from_medimage`, `save_med_image` | Copies the voxels to the CPU and writes the file. | no batched method |
| `histogram_match`, `nyul_train`, `nyul_transform` | CPU only. They sort and index on the host and throw on a Metal array. Move the image to the CPU first (next section). | no batched method |

Selecting `B_spline_en` gives trilinear interpolation in these transforms, on the CPU and on GPUs.

## Moving an image to a device

`to_backend(backend, im)` returns a new image whose voxels live on `backend` and whose `current_device` names it. The argument is not modified. It accepts `MedImage` and `BatchedMedImage`.

```julia
using MedImages, KernelAbstractions
using Metal            # on NVIDIA: using CUDA

ct = load_image("ct.nii.gz", "CT")
gpu_ct = to_backend(MetalBackend(), ct)     # on NVIDIA: CUDABackend()

rotated = rotate_mi(gpu_ct, 3, 45.0, Linear_en)                        # 45 degrees about axis 3
resampled = resample_to_spacing(gpu_ct, (1.5, 1.5, 3.0), Linear_en)    # new spacing in mm

cpu_result = to_backend(CPU(), resampled)   # voxels back in an Array
```

`device_enum(backend)` returns the `current_device_enum` member for a backend. `is_gpu_array(x)` returns `true` when the array `x` is on a GPU.

## NVIDIA

```julia
using Pkg
Pkg.add(["MedImages", "CUDA"])
```

Then `using CUDA` and `to_backend(CUDABackend(), ct)` as above.

## Apple Silicon

```julia
using Pkg
Pkg.add(["MedImages", "Metal"])
```

Metal has no 64-bit floats. `to_backend(MetalBackend(), im)` converts `Float64` voxels to `Float32` and `ComplexF64` voxels to `ComplexF32`. Other element types move unchanged.

You can also build the `MtlArray` yourself and attach it with `update_voxel_data`. Convert to `Float32` first. This route leaves `current_device` as it was:

```julia
gpu_ct = update_voxel_data(ct, MtlArray(Float32.(ct.voxel_data)))
```

`origin`, `spacing` and `direction` are tuples of `Float64` and never move to the GPU. The geometry of a transformed image is computed on the CPU in `Float64`, so a Metal result has the same metadata as the CPU result.

## Differentiation

On the CPU, Zygote differentiates the transforms through the `ChainRulesCore` rules that MedImages defines. The rules for the transforms that launch an interpolation kernel call Enzyme on that kernel.

On Metal:

| Transform | Zygote gradient on `MtlArray` input |
|---|---|
| `translate_mi`, `crop_mi`, `pad_mi`, `change_orientation` | Works and equals the CPU gradient. |
| `rotate_mi`, `scale_mi`, `affine_transform_mi`, `resample_to_spacing` | Fails in Enzyme with the error below. |

```
EnzymeCore.compiler_job_from_backend is not yet implemented for MetalBackend, please file an issue.
```

For the second row, compute the gradient on the CPU: move the image with `to_backend(CPU(), im)`, differentiate, and move the result back if you need it on the GPU. CUDA.jl implements the missing function in its `EnzymeCoreExt` extension, and the repository has a CUDA gradient script, `test/differentiability_tests/test_gradients_cuda.jl`.

### Why the kernel gradients fail on Metal

This part is for maintainers. It records what was tried in December 2026.

Enzyme asks the GPU package for a compiler job through `EnzymeCore.compiler_job_from_backend`. Metal.jl 1.11.1 does not implement it. Metal.jl 1.13.0 does, in an `EnzymeCoreExt` extension, and cannot be installed in the same environment as MedImages: `Project.toml` caps KernelAbstractions at 0.9, and Metal.jl 1.13 needs KernelAbstractions 0.10. The cap exists because the CPU backend of KernelAbstractions 0.10 compiles kernels through POCL, and the Enzyme call in the MedImages rules then stops with `LLVM error: broken gc calling conv fix` (KernelAbstractions 0.10.9, Enzyme 0.13.221, Julia 1.11.9).

A newer Metal.jl would not be enough. The kernel behind these transforms, `Utils.interpolate_kernel`, was copied into a separate environment with Metal.jl 1.13.0, KernelAbstractions 0.10.9 and Enzyme 0.13.221, and differentiated in reverse mode with the same `Enzyme.autodiff` call that the MedImages rule makes:

| Kernel source | Result on Metal |
|---|---|
| Unchanged | `InvalidIRError: unsupported call to the Julia runtime (call to jl_throw)`. The throwing branches come from `floor(Int, x)` and `Int(round(x))`. |
| `unsafe_trunc(Int, floor(x))` and `unsafe_trunc(Int, round(x))` in their place | Enzyme compiles the kernel. Metal's shader compiler then crashes with `unable to legalize instruction`. |

Two things stand between MedImages and kernel gradients on Metal: the throwing integer conversions in MedImages' own kernels, and a crash in Metal's compiler on the code Enzyme generates.

The same experiment showed a third problem that is not about Metal. With KernelAbstractions 0.10 the `CPU()` backend is POCL, and Enzyme failed on it with an LLVM verifier error, `Stored value type does not match pointer operand type`. The CPU gradients of MedImages should be rechecked before its compat allows KernelAbstractions 0.10.

## Running the GPU tests

`Pkg.test()` always runs the CPU tests. The environment variable `MEDIMAGES_TEST_BACKENDS` selects the GPU backends for the parity suite:

| Value | GPU backends |
|---|---|
| `auto` (default) | Metal on Apple Silicon, CUDA when `nvidia-smi` is on the path. |
| `none` | None. |
| `metal`, `cuda`, `metal,cuda` | The named ones. |

```
MEDIMAGES_TEST_BACKENDS=metal julia --project -e 'using Pkg; Pkg.test()'
```

`test/Project.toml` does not list Metal.jl or CUDA.jl. The run adds a selected backend to the temporary test environment with `Pkg.add` before it loads MedImages, which needs network access the first time. A backend whose `functional()` returns `false` is skipped with a log message. Any other failure to set up a selected backend fails the parity testset.
