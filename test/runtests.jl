# test/runtests.jl
# Main test entry point for MedImages.jl comprehensive test suite

using Test

# GPU backends that can run here (Metal on Apple Silicon, CUDA with an NVIDIA
# driver). This comes before `using MedImages`: it may add Metal.jl or CUDA.jl
# to the test environment, which has to happen before MedImages is loaded.
include("backend_tests/gpu_backends.jl")

using LinearAlgebra
using Dates
using MedImages

# Include test infrastructure
include("test_helpers.jl")
include("test_config.jl")

using .TestHelpers
using .TestConfig

# Check for optional dependencies
HDF5_AVAILABLE = try
    using HDF5
    true
catch e
    @warn "HDF5.jl not available: $e"
    false
end

using PyCall
PYCALL_AVAILABLE = SITK_AVAILABLE
if !PYCALL_AVAILABLE
    # Most of the suite compares MedImages with SimpleITK and reads image files
    # that SimpleITK writes (test/phantom.jl). Without it those testsets are
    # skipped. CI sets MEDIMAGES_TEST_REQUIRE_SITK so that a broken Python setup
    # fails the job instead of passing with a fraction of the tests.
    if lowercase(get(ENV, "MEDIMAGES_TEST_REQUIRE_SITK", "false")) in ("1", "true", "yes")
        error("MEDIMAGES_TEST_REQUIRE_SITK is set but SimpleITK or numpy cannot be imported through PyCall")
    end
    @warn "SimpleITK not available through PyCall - the tests that need it will be skipped"
end

# verbose = true prints the result and the wall time of every nested testset.
@testset verbose = true "MedImages.jl Complete Test Suite" begin

    # Module structure tests
    @testset "Module Structure Tests" begin
        @test isa(MedImages, Module)
        @test isdefined(MedImages, :MedImage_data_struct)
        @test isdefined(MedImages, :Load_and_save)
        @test isdefined(MedImages, :Basic_transformations)
        @test isdefined(MedImages, :Spatial_metadata_change)
        @test isdefined(MedImages, :Resample_to_target)
        @test isdefined(MedImages, :Utils)
        @info "Module structure verified"
    end

    # Test data availability
    @testset "Test Data Availability" begin
        @test isdir(TEST_DATA_DIR)
        @test isdir(TEST_DICOM_DIR)

        if PYCALL_AVAILABLE
            @info "Primary test image: $(FULL_RES ? "clinical CT volume-0.nii.gz (MEDIMAGES_TEST_FULL_RES)" : "generated CT phantom")"
            @test isfile(TEST_NIFTI_FILE)
            @test isfile(TEST_SYNTHETIC_FILE)

            # The primary image has the properties the transform tests rely on.
            sitk_image = pyimport("SimpleITK").ReadImage(TEST_NIFTI_FILE)
            @test collect(sitk_image.GetDirection()) == [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]
            @test length(unique(sitk_image.GetSpacing())) > 1
            if !FULL_RES
                @test sitk_image.GetSize() == TestHelpers.CT_PHANTOM_SIZE
                @test all(isapprox.(sitk_image.GetSpacing(), TestHelpers.CT_PHANTOM_SPACING; atol=1e-6))
                @test all(isapprox.(sitk_image.GetOrigin(), TestHelpers.CT_PHANTOM_ORIGIN; atol=1e-4))
                phantom = MedImages.load_image(TEST_NIFTI_FILE, "CT")
                @test phantom.voxel_data == TestHelpers.ct_phantom_array()
                @test all(==(TestHelpers.CT_PHANTOM_BACKGROUND), MedImages.Utils.extract_corners(phantom.voxel_data))
            end
        end
    end

    # Python dependencies
    if PYCALL_AVAILABLE
        @testset "Python Dependencies" begin
            @test begin
                sitk = pyimport("SimpleITK")
                isa(sitk, PyObject)
            end
            @test begin
                np = pyimport("numpy")
                isa(np, PyObject)
            end
            @info "Python dependencies verified"
        end
    end

    # MedImage Data Struct Tests
    @testset "MedImage Data Struct Tests" begin
        include("medimage_data_struct_tests/test_medimage_struct.jl")
        include("medimage_data_struct_tests/test_enums.jl")
    end

    # Orientation Dicts Tests
    @testset "Orientation Dicts Tests" begin
        include("orientation_dicts_tests/test_orientation_conversion.jl")
    end

    # Utils Tests
    @testset "Utils Tests" begin
        include("utils_tests/test_get_base_indicies_arr.jl")
        include("utils_tests/test_ensure_tuple.jl")
        include("utils_tests/test_interpolate_my.jl")
        include("utils_tests/test_resample_kernel_launch.jl")
        include("utils_tests/test_cuda_utils.jl")
    end

    # Kernel Validity Tests
    @testset "Kernel Validity Tests" begin
        include("kernel_validity_tests/test_kernel_validity.jl")
    end

    # CPU versus GPU parity for every spatial transform. Skipped when
    # GPU_BACKENDS is empty.
    include("backend_tests/test_backend_parity.jl")

    # Load and Save Tests - require test data
    if isfile(TEST_NIFTI_FILE)
        @testset "Load and Save Tests" begin
            include("load_and_save_tests/test_load_image.jl")
            include("load_and_save_tests/test_update_voxel_and_spatial_data.jl")
            include("load_and_save_tests/test_update_voxel_data.jl")

            if PYCALL_AVAILABLE
                include("load_and_save_tests/test_create_nii_from_medimage.jl")
            end
        end
    else
        @testset "Load and Save Tests" begin
            @test_skip "Primary test file not available"
        end
    end

    @testset "Non-Isovolumetric Rotation Tests" begin
        include("test_rotation_non_iso.jl")
    end

    # Basic Transformations Tests - require test data and PyCall
    if isfile(TEST_NIFTI_FILE) && PYCALL_AVAILABLE
        @testset "Basic Transformations Tests" begin
            include("basic_transformations_tests/test_rotate_mi.jl")
            include("basic_transformations_tests/test_crop_mi.jl")
            include("basic_transformations_tests/test_pad_mi.jl")
            include("basic_transformations_tests/test_translate_mi.jl")
            include("basic_transformations_tests/test_scale_mi.jl")
            include("basic_transformations_tests/test_affine_transform_mi.jl")
        end
    else
        @testset "Basic Transformations Tests" begin
            @test_skip "Test data or PyCall not available"
        end
    end

    # Spatial Metadata Change Tests - require test data and PyCall
    if isfile(TEST_NIFTI_FILE) && PYCALL_AVAILABLE
        @testset "Spatial Metadata Change Tests" begin
            include("spatial_metadata_change_tests/test_resample_to_spacing.jl")
            include("spatial_metadata_change_tests/test_change_orientation.jl")
            include("integrated_spatial_tests.jl")
        end
    else
        @testset "Spatial Metadata Change Tests" begin
            @test_skip "Test data or PyCall not available"
        end
    end

    # Resample to Target Tests - require both test files and PyCall
    if isfile(TEST_NIFTI_FILE) && isfile(TEST_SYNTHETIC_FILE) && PYCALL_AVAILABLE
        @testset "Resample to Target Tests" begin
            include("resample_to_target_tests/test_resample_to_image.jl")
        end
    else
        @testset "Resample to Target Tests" begin
            @test_skip "Test data or PyCall not available"
        end
    end

    # HDF5 Management Tests - require HDF5 and test data
    if HDF5_AVAILABLE && isfile(TEST_NIFTI_FILE)
        @testset "HDF5 Management Tests" begin
            include("hdf5_manag_tests/test_save_med_image.jl")
            include("hdf5_manag_tests/test_load_med_image.jl")
        end
    else
        @testset "HDF5 Management Tests" begin
            @test_skip "HDF5 or test data not available"
        end
    end

    # Brute Force Orientation Tests - require test data and PyCall
    if isfile(TEST_NIFTI_FILE) && PYCALL_AVAILABLE
        @testset "Brute Force Orientation Tests" begin
            include("brute_force_orientation_tests/test_change_image_orientation.jl")
            include("brute_force_orientation_tests/test_brute_force_find_perm_rev.jl")
        end
    else
        @testset "Brute Force Orientation Tests" begin
            @test_skip "Test data or PyCall not available"
        end
    end

    # Differentiability Tests
    if get(ENV, "SKIP_DIFFERENTIABILITY", "false") != "true"
        @testset "Differentiability Tests" begin
            include("differentiability_tests/test_gradients.jl")
        end
    else
        @testset "Differentiability Tests" begin
            @test_skip "Differentiability tests skipped via environment variable"
        end
    end

    # Normalization Tests
    @testset "Normalization Tests" begin
        include("normalization_tests/test_normalization.jl")
    end

    # Batched Processing Tests
    @testset "Batched Processing Tests" begin
        include("test_batched.jl")
    end

    # SUV Calculation Tests
    @testset "SUV Calculation Tests" begin
        include("experiments/test_suv.jl")
        include("experiments/test_suv_stats.jl")
        include("experiments/test_suv_stats_extended.jl")
    end

    # SciML Experiment Tests
    include("experiments/test_sciml_experiment.jl")

    # Lesion Tracker Tests
    include("experiments/test_lesion_tracker.jl")

end # main testset

# Summary output
@info """
==========================================
MedImages.jl Test Suite Completed
==========================================

Test Configuration:
- Primary test image: $(FULL_RES ? "clinical CT test_data/volume-0.nii.gz (MEDIMAGES_TEST_FULL_RES)" : "generated CT phantom") $(isfile(TEST_NIFTI_FILE) ? "(present)" : "(missing)")
- Synthetic 32^3 image: $(isfile(TEST_SYNTHETIC_FILE) ? "generated" : "missing")
- DICOM test directory: $(isdir(TEST_DICOM_DIR) ? "Found" : "Missing")
- HDF5 available: $HDF5_AVAILABLE
- SimpleITK available through PyCall: $PYCALL_AVAILABLE
- GPU backends: $(isempty(GPU_BACKENDS) ? "none" : join((b.name for b in GPU_BACKENDS), ", "))

Test output directories created in:
$(joinpath(@__DIR__, "*_tests", "outputs"))

==========================================
"""
