# test/backend_tests/test_backend_parity.jl
# Runs every spatial transform on the CPU and on each available GPU backend and
# compares voxel values and metadata. The GPU result must stay on the device.

using Test
using MedImages
using KernelAbstractions
using Adapt
using Random
using Statistics

if !isdefined(@__MODULE__, :GPU_BACKENDS)
    include(joinpath(@__DIR__, "gpu_backends.jl"))
end

module BackendParity

using Test
using MedImages
using KernelAbstractions
using Adapt
using Random

# The KernelAbstractions path interpolates B_spline_en trilinearly, on the CPU
# and on GPUs alike; it is listed so that a backend-specific branch would show.
const INTERPOLATORS = (MedImages.Nearest_neighbour_en, MedImages.Linear_en, MedImages.B_spline_en)

# 15 degrees about z, so that direction is not the identity
const OBLIQUE = let c = cosd(15.0), s = sind(15.0)
    (c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
end
const IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

"""
A CT-like phantom: air at -1000, a soft-tissue block with a smooth gradient, and
one dense off-centre insert, so that flips and axis swaps change the result.
"""
function phantom(dims; seed=1)
    rng = Random.MersenneTwister(seed)
    arr = fill(-1000.0f0, dims)
    lo = max.(dims .÷ 5, 1) .+ 1
    hi = dims .- max.(dims .÷ 5, 1)
    for k in lo[3]:hi[3], j in lo[2]:hi[2], i in lo[1]:hi[1]
        arr[i, j, k] = 40.0f0 + 2.0f0 * i - 1.5f0 * j + 3.0f0 * k + 5.0f0 * rand(rng, Float32)
    end
    c = dims .÷ 2
    arr[c[1]+1:c[1]+3, c[2]-2:c[2], c[3]:c[3]+1] .= 1200.0f0
    return arr
end

function make_image(data; origin=(12.5, -40.0, 7.25), spacing=(0.8, 1.1, 2.5), direction=IDENTITY, patient_id="parity")
    return MedImage(voxel_data=data, origin=origin, spacing=spacing, direction=direction,
        image_type=MedImages.CT_type, image_subtype=MedImages.CT_subtype, patient_id=patient_id)
end

on_backend(im, backend) = MedImages.update_voxel_data(im, Adapt.adapt(backend, im.voxel_data))

const NON_VOXEL_FIELDS = Tuple(f for f in fieldnames(MedImage) if f !== :voxel_data)

"""
Compare a CPU result with the result of the same call on a GPU backend.
Linear interpolation may differ by a few ulp (fused multiply-add), so it is
compared with `atol`. Nearest-neighbour results must be identical.
"""
function check_parity(cpu_res, gpu_res, backend; exact::Bool, atol::Float32)
    @test KernelAbstractions.get_backend(gpu_res.voxel_data) isa typeof(backend)
    @test size(gpu_res.voxel_data) == size(cpu_res.voxel_data)
    if size(gpu_res.voxel_data) == size(cpu_res.voxel_data)
        cpu_vox = Float32.(Array(cpu_res.voxel_data))
        gpu_vox = Float32.(Array(gpu_res.voxel_data))
        @test all(isfinite, gpu_vox)
        if exact
            @test gpu_vox == cpu_vox
        else
            @test maximum(abs.(gpu_vox .- cpu_vox)) <= atol
        end
    end
    # spatial metadata is Float64 and computed on the CPU for both, so it must match exactly
    for f in NON_VOXEL_FIELDS
        @test getfield(gpu_res, f) == getfield(cpu_res, f)
    end
end

function run_parity(name, backend)
    @testset "$name vs CPU" begin
        dims = (40, 36, 24)
        cases = (
            ("identity direction", make_image(phantom(dims))),
            ("oblique direction", make_image(phantom(dims; seed=2); direction=OBLIQUE)),
        )
        atol = 5.0f-3 # voxel values span 2200, Float32 eps there is 2.4e-4

        for (case_name, cpu_im) in cases
            gpu_im = on_backend(cpu_im, backend)
            @testset "$case_name" begin
                for itp in INTERPOLATORS
                    exact = itp == MedImages.Nearest_neighbour_en
                    chk(c, g) = check_parity(c, g, backend; exact=exact, atol=atol)
                    @testset "$itp" begin
                        @testset "rotate_mi axis=$axis" for axis in 1:3
                            chk(rotate_mi(cpu_im, axis, 0.35, itp), rotate_mi(gpu_im, axis, 0.35, itp))
                        end
                        @testset "translate_mi" begin
                            chk(translate_mi(cpu_im, 4, 2, itp), translate_mi(gpu_im, 4, 2, itp))
                        end
                        @testset "scale_mi $s" for s in (0.7, (1.3, 0.8, 1.0))
                            chk(scale_mi(cpu_im, s, itp), scale_mi(gpu_im, s, itp))
                        end
                        @testset "crop_mi" begin
                            chk(crop_mi(cpu_im, (3, 4, 2), (20, 18, 12), itp), crop_mi(gpu_im, (3, 4, 2), (20, 18, 12), itp))
                        end
                        @testset "pad_mi" begin
                            chk(pad_mi(cpu_im, (2, 0, 3), (1, 4, 0), -1000.0, itp), pad_mi(gpu_im, (2, 0, 3), (1, 4, 0), -1000.0, itp))
                        end
                        @testset "pad_or_crop_mi" begin
                            chk(pad_or_crop_mi(cpu_im, (48, 30, 24)), pad_or_crop_mi(gpu_im, (48, 30, 24)))
                        end
                        @testset "affine_transform_mi" begin
                            M = create_affine_matrix(translation=(1.5, 0.0, -2.0), rotation=(5.0, 10.0, -8.0), scale=(1.1, 0.9, 1.0), shear=(0.05, 0.0, 0.02))
                            chk(affine_transform_mi(cpu_im, M, itp), affine_transform_mi(gpu_im, M, itp))
                        end
                        @testset "resample_to_spacing $sp" for sp in ((1.0, 1.0, 1.0), (1.7, 0.6, 3.1))
                            chk(resample_to_spacing(cpu_im, sp, itp), resample_to_spacing(gpu_im, sp, itp))
                        end
                        @testset "resample_to_image" begin
                            fixed_cpu = make_image(phantom((32, 32, 20); seed=3); origin=(10.0, -38.0, 9.0), spacing=(1.0, 1.2, 2.0), direction=cpu_im.direction)
                            fixed_gpu = on_backend(fixed_cpu, backend)
                            chk(resample_to_image(fixed_cpu, cpu_im, itp), resample_to_image(fixed_gpu, gpu_im, itp))
                        end
                    end
                end
            end
        end

        # permutes and flips axes; no interpolation, so the result must be identical
        @testset "change_orientation $o" for o in instances(MedImages.Orientation_code)
            cpu_im = make_image(phantom(dims; seed=7))
            check_parity(change_orientation(cpu_im, o), change_orientation(on_backend(cpu_im, backend), o), backend; exact=true, atol=0.0f0)
        end

        @testset "batched" begin
            a = make_image(phantom(dims); patient_id="a")
            b = make_image(phantom(dims; seed=4); origin=(0.0, 5.0, -3.0), spacing=(1.0, 1.0, 2.0), direction=OBLIQUE, patient_id="b")
            cpu_batch = create_batched_medimage([a, b])
            gpu_batch = create_batched_medimage([on_backend(a, backend), on_backend(b, backend)])
            @test KernelAbstractions.get_backend(gpu_batch.voxel_data) isa typeof(backend)

            for itp in INTERPOLATORS
                exact = itp == MedImages.Nearest_neighbour_en
                chk(c, g) = check_batched_parity(c, g, backend; exact=exact, atol=atol)
                @testset "$itp" begin
                    @testset "rotate_mi" begin
                        chk(rotate_mi(cpu_batch, 3, [0.2, -0.4], itp), rotate_mi(gpu_batch, 3, [0.2, -0.4], itp))
                    end
                    @testset "scale_mi" begin
                        chk(scale_mi(cpu_batch, 0.8, itp), scale_mi(gpu_batch, 0.8, itp))
                    end
                    @testset "translate_mi" begin
                        chk(translate_mi(cpu_batch, [2, -3], 1, itp), translate_mi(gpu_batch, [2, -3], 1, itp))
                    end
                    @testset "crop_mi" begin
                        chk(crop_mi(cpu_batch, (3, 4, 2), (20, 18, 12), itp), crop_mi(gpu_batch, (3, 4, 2), (20, 18, 12), itp))
                    end
                    @testset "pad_mi" begin
                        chk(pad_mi(cpu_batch, (2, 0, 3), (1, 4, 0), -1000.0, itp), pad_mi(gpu_batch, (2, 0, 3), (1, 4, 0), -1000.0, itp))
                    end
                    @testset "affine_transform_mi" begin
                        Ms = [create_affine_matrix(rotation=(0.0, 0.0, 12.0)), create_affine_matrix(translation=(2.0, -1.0, 0.5), scale=(0.9, 1.1, 1.0))]
                        chk(affine_transform_mi(cpu_batch, Ms, itp), affine_transform_mi(gpu_batch, Ms, itp))
                    end
                    @testset "resample_to_spacing" begin
                        # one target spacing per item, at the same ratio, so that both
                        # items resample to the same grid size
                        targets = [1.7 .* a.spacing, 1.7 .* b.spacing]
                        chk(resample_to_spacing(cpu_batch, targets, itp), resample_to_spacing(gpu_batch, targets, itp))
                    end
                    @testset "resample_to_image" begin
                        f1 = make_image(phantom((30, 30, 20); seed=5); origin=(11.0, -39.0, 8.0), spacing=(1.0, 1.2, 2.0))
                        f2 = make_image(phantom((30, 30, 20); seed=6); origin=(1.0, 6.0, -2.0), spacing=(1.2, 0.9, 2.2), direction=OBLIQUE)
                        fixed_cpu = create_batched_medimage([f1, f2])
                        fixed_gpu = create_batched_medimage([on_backend(f1, backend), on_backend(f2, backend)])
                        chk(resample_to_image(fixed_cpu, cpu_batch, itp), resample_to_image(fixed_gpu, gpu_batch, itp))
                    end
                end
            end
        end
    end
end

function run_device_api(name, backend, device)
    @testset "$name to_backend" begin
        @test device_enum(backend) == device

        # Float64 voxels: kept as is where the backend has Float64, narrowed to Float32 where it has not
        cpu_im = make_image(Float64.(phantom((16, 14, 10))))
        gpu_im = to_backend(backend, cpu_im)
        stored = MedImages.Utils.backend_eltype(backend, Float64)
        @test KernelAbstractions.get_backend(gpu_im.voxel_data) isa typeof(backend)
        @test eltype(gpu_im.voxel_data) == stored
        @test gpu_im.current_device == device
        @test is_gpu_array(gpu_im.voxel_data)
        @test !is_gpu_array(cpu_im.voxel_data)
        @test Array(gpu_im.voxel_data) == stored.(cpu_im.voxel_data)
        # spatial metadata is never narrowed and never leaves the CPU
        @test gpu_im.origin === cpu_im.origin
        @test gpu_im.spacing === cpu_im.spacing
        @test gpu_im.direction === cpu_im.direction
        @test gpu_im.origin isa NTuple{3,Float64}
        for f in NON_VOXEL_FIELDS
            f === :current_device && continue
            @test getfield(gpu_im, f) == getfield(cpu_im, f)
        end

        back = to_backend(KernelAbstractions.CPU(), gpu_im)
        @test back.voxel_data isa Array
        @test back.current_device == MedImages.CPU_current_device
        @test back.voxel_data == stored.(cpu_im.voxel_data)

        batch = to_backend(backend, create_batched_medimage([cpu_im, cpu_im]))
        @test KernelAbstractions.get_backend(batch.voxel_data) isa typeof(backend)
        @test batch.current_device == device
        @test batch.origin == [cpu_im.origin, cpu_im.origin]
    end
end

function run_helper_parity(name, backend)
    @testset "$name helpers vs CPU" begin
        mask = zeros(Int32, 20, 18, 12)
        mask[5:12, 4:9, 3:8] .= 1
        mask[15:16, 10:12, 9:10] .= 2
        gpu_mask = Adapt.adapt(backend, mask)

        @testset "one_hot_encode" begin
            gpu_res = one_hot_encode(gpu_mask, 2)
            @test KernelAbstractions.get_backend(gpu_res) isa typeof(backend)
            @test Array(gpu_res) == one_hot_encode(mask, 2)
        end
        @testset "calculate_barycenter" begin
            cpu_bc = calculate_barycenter(mask)
            @test all(isapprox.(calculate_barycenter(gpu_mask), cpu_bc; atol=1.0f-4))
            mask4 = cat(mask, 2 .* mask; dims=4)
            cpu_bc4 = calculate_barycenter(mask4)
            gpu_bc4 = calculate_barycenter(Adapt.adapt(backend, mask4))
            @test all(all(isapprox.(g, c; atol=1.0f-4)) for (g, c) in zip(gpu_bc4, cpu_bc4))
        end
        @testset "calculate_max_radius" begin
            bc = calculate_barycenter(mask)
            @test isapprox(calculate_max_radius(gpu_mask, bc), calculate_max_radius(mask, bc); atol=1.0f-4)
        end
        @testset "extract_points_from_mask" begin
            @test extract_points_from_mask(gpu_mask, 50) == extract_points_from_mask(mask, 50)
            @test extract_points_from_mask(gpu_mask, 1000) == extract_points_from_mask(mask, 1000)
        end

        cpu_im = make_image(phantom((24, 20, 12)))
        gpu_im = on_backend(cpu_im, backend)
        # Normalised values are O(1); the CPU path promotes to Float64 where the GPU keeps Float32
        chk(c, g) = check_parity(c, g, backend; exact=false, atol=1.0f-4)
        @testset "z_score_normalize" begin
            chk(z_score_normalize(cpu_im), z_score_normalize(gpu_im))
        end
        @testset "min_max_normalize" begin
            chk(min_max_normalize(cpu_im), min_max_normalize(gpu_im))
            chk(min_max_normalize(cpu_im; range=(-1.0, 1.0)), min_max_normalize(gpu_im; range=(-1.0, 1.0)))
        end
        @testset "apply_dicom_rescale" begin
            check_parity(apply_dicom_rescale(cpu_im; slope=2.0, intercept=-1024.0), apply_dicom_rescale(gpu_im; slope=2.0, intercept=-1024.0), backend; exact=false, atol=5.0f-3)
        end
        @testset "batched normalisation" begin
            second = make_image(phantom((24, 20, 12); seed=7))
            cpu_batch = create_batched_medimage([cpu_im, second])
            gpu_batch = create_batched_medimage([gpu_im, on_backend(second, backend)])
            check_batched_parity(z_score_normalize(cpu_batch), z_score_normalize(gpu_batch), backend; exact=false, atol=1.0f-4)
            check_batched_parity(min_max_normalize(cpu_batch), min_max_normalize(gpu_batch), backend; exact=false, atol=1.0f-4)
        end
    end
end

const NON_VOXEL_BATCH_FIELDS = Tuple(f for f in fieldnames(BatchedMedImage) if f !== :voxel_data)

function check_batched_parity(cpu_res, gpu_res, backend; exact::Bool, atol::Float32)
    @test KernelAbstractions.get_backend(gpu_res.voxel_data) isa typeof(backend)
    @test size(gpu_res.voxel_data) == size(cpu_res.voxel_data)
    if size(gpu_res.voxel_data) == size(cpu_res.voxel_data)
        cpu_vox = Float32.(Array(cpu_res.voxel_data))
        gpu_vox = Float32.(Array(gpu_res.voxel_data))
        @test all(isfinite, gpu_vox)
        if exact
            @test gpu_vox == cpu_vox
        else
            @test maximum(abs.(gpu_vox .- cpu_vox)) <= atol
        end
    end
    for f in NON_VOXEL_BATCH_FIELDS
        @test getfield(gpu_res, f) == getfield(cpu_res, f)
    end
end

end # module BackendParity

@testset "GPU backend parity" begin
    # a selected backend that failed to set up is a failure, never a silent skip
    @test isempty(GPU_BACKEND_SETUP_ERRORS)
    if isempty(GPU_BACKENDS)
        @info "No functional GPU backend on this machine; GPU parity tests skipped"
        @test_skip "no functional GPU backend"
    end
    for b in GPU_BACKENDS
        BackendParity.run_device_api(b.name, b.backend, b.device)
        BackendParity.run_parity(b.name, b.backend)
        BackendParity.run_helper_parity(b.name, b.backend)
    end
end
