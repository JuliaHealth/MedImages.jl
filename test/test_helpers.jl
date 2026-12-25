# test/test_helpers.jl
# Shared test utilities for MedImages.jl test suite

module TestHelpers

using Test
using PyCall
using MedImages
using LinearAlgebra
using Dates
using Random

export TEST_DATA_DIR
export TEST_NIFTI_FILE, TEST_SYNTHETIC_FILE, FULL_RES, SITK_AVAILABLE
export scratch_copy
export setup_test_output_dir
export with_temp_output_dir
export test_object_equality
export resample_grid_regions, resample_tie_free_indices, test_resample_against_sitk
export load_test_image
export assert_medimage_valid
export compare_medimage_metadata
export create_nii_from_medimage_for_test
export get_sitk_modules

# Test data base path
const TEST_DATA_DIR = joinpath(@__DIR__, "..", "test_data")

include("phantom.jl")

# ---------------------------------------------------------------------------
# Image files the tests read
#
# By default the suite runs on two volumes that it generates itself (see
# phantom.jl), so it needs no image file from the repository and runs the same
# way on every machine.
#
# MEDIMAGES_TEST_FULL_RES=true switches the primary image to the clinical CT
# test_data/volume-0.nii.gz (512 x 512 x 75). That file is not tracked in the
# repository; see CONTRIBUTING.md for where to get it.
#
# In both modes the tests read copies in a temporary directory, never a file
# under test_data/: some functions under test write to the path they are given.
# ---------------------------------------------------------------------------
const FULL_RES = lowercase(strip(get(ENV, "MEDIMAGES_TEST_FULL_RES", "false"))) in ("1", "true", "yes")
const FULL_RES_NIFTI_FILE = joinpath(TEST_DATA_DIR, "volume-0.nii.gz")
const GENERATED_DATA_DIR = mktempdir(; prefix="medimages_testdata_")
const TEST_NIFTI_FILE = joinpath(GENERATED_DATA_DIR, FULL_RES ? "volume-0.nii.gz" : "ct_phantom.nii.gz")
const TEST_SYNTHETIC_FILE = joinpath(GENERATED_DATA_DIR, "synthetic_small.nii.gz")

const SITK_AVAILABLE = try
    pyimport("SimpleITK")
    pyimport("numpy")
    true
catch
    false
end

if FULL_RES
    isfile(FULL_RES_NIFTI_FILE) || error(
        "MEDIMAGES_TEST_FULL_RES is set but $FULL_RES_NIFTI_FILE does not exist. " *
        "Unset the variable to run on the generated phantom.")
    cp(FULL_RES_NIFTI_FILE, TEST_NIFTI_FILE)
elseif SITK_AVAILABLE
    write_ct_phantom(TEST_NIFTI_FILE)
end
SITK_AVAILABLE && write_synthetic_small(TEST_SYNTHETIC_FILE)

"""
    scratch_copy(path) -> String

Copy `path` into a fresh temporary directory and return the copy's path. Use it
for functions that write to the file they are given, such as
`Brute_force_orientation.change_image_orientation`.
"""
function scratch_copy(path::String)
    target = joinpath(mktempdir(; prefix="medimages_scratch_"), basename(path))
    cp(path, target)
    return target
end

"""
    get_sitk_modules()

Import and return SimpleITK and NumPy modules.
Returns (sitk, np) tuple.
"""
function get_sitk_modules()
    sitk = pyimport("SimpleITK")
    np = pyimport("numpy")
    return (sitk, np)
end

"""
    setup_test_output_dir(module_name::String, function_name::String)

Create a unique output directory for a specific test module and function.
Directory structure: test/<module>_tests/outputs/<function>/<timestamp>/

Returns the path to the created directory.
"""
function setup_test_output_dir(module_name::String, function_name::String)
    base_dir = joinpath(@__DIR__, "$(module_name)_tests", "outputs", function_name)
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS_") * string(rand(1000:9999))
    output_dir = joinpath(base_dir, timestamp)
    mkpath(output_dir)
    return output_dir
end

"""
    with_temp_output_dir(f::Function, module_name::String, function_name::String)

Run a test block with automatic output directory setup.
The output directory is passed to the function f.
Outputs are preserved for artifact upload in CI.
"""
function with_temp_output_dir(f::Function, module_name::String, function_name::String)
    output_dir = setup_test_output_dir(module_name, function_name)
    f(output_dir)
    return output_dir
end

"""
    test_object_equality(med_im, sitk_image; spacing_atol=0.1, direction_atol=0.2, origin_atol=0.1, voxel_rtol=0.15, voxel_atol=1.0, allow_dimension_mismatch=false, skip_voxel_comparison=false)

Compare MedImage with SimpleITK image for equality.
Uses configurable tolerances for metadata and voxel data comparison.
Handles dimension mismatches gracefully by failing the test instead of throwing an exception.

When `allow_dimension_mismatch=true`, dimension differences are allowed and voxel comparison is skipped.
This is useful for operations like scale_mi where MedImages intentionally changes array dimensions
while SimpleITK keeps dimensions fixed.

When `skip_voxel_comparison=true`, voxel comparison is skipped entirely. This is useful for
operations where implementations differ fundamentally (e.g., rotation algorithms).

When `voxel_exact=true`, the dimensions and every voxel must be equal. Use it for operations
that do not interpolate (crop, pad, change of orientation).
"""
function test_object_equality(med_im::MedImages.MedImage_data_struct.MedImage, sitk_image;
                               spacing_atol=0.1, direction_atol=0.2, origin_atol=0.1,
                               voxel_rtol=0.25,
                               voxel_atol=2.0,
                               allow_dimension_mismatch=false,
                               skip_voxel_comparison=false,
                               voxel_exact=false)
    sitk = pyimport("SimpleITK")

    @testset "Metadata Comparison" begin
        @test isapprox(collect(sitk_image.GetSpacing()), collect(med_im.spacing); atol=spacing_atol)
        @test isapprox(collect(sitk_image.GetDirection()), collect(med_im.direction); atol=direction_atol)
        @test isapprox(collect(sitk_image.GetOrigin()), collect(med_im.origin); atol=origin_atol)
    end

    @testset "Voxel Data Comparison" begin
        if skip_voxel_comparison
            # Voxel comparison skipped due to fundamental implementation differences.
            # Report the skip instead of passing an assertion that checks nothing.
            @test_skip "voxel comparison skipped for this comparison"
        else
            arr = sitk.GetArrayFromImage(sitk_image)
            vox = permutedims(med_im.voxel_data, (3, 2, 1))

            # Check dimensions first to avoid DimensionMismatch exception
            sitk_dims = size(arr)
            med_dims = size(vox)

            if voxel_exact
                # Operations that only move voxels (crop, pad, reorient) must
                # reproduce SimpleITK voxel for voxel.
                @test sitk_dims == med_dims
                @test sitk_dims == med_dims && arr == vox
            elseif sitk_dims == med_dims
                # Use both rtol and atol for numerical stability
                # atol handles cases where values are near zero
                @test isapprox(arr, vox; rtol=voxel_rtol, atol=voxel_atol)
            elseif allow_dimension_mismatch
                # Dimension mismatch is expected (e.g., scale_mi changes array dimensions)
                # Just verify both arrays are valid (non-empty)
                @test !isempty(arr)
                @test !isempty(vox)
            else
                # Dimensions differ unexpectedly - fail the test
                @info "Dimension mismatch: SimpleITK=$sitk_dims, MedImages=$med_dims"
                @test sitk_dims == med_dims  # This will fail and show the mismatch
            end
        end
    end
end

"""
    resample_grid_regions(old_size, old_spacing, new_size, new_spacing)

Classify the voxels of a `resample_to_spacing` output by the position of their centre in the
source grid. Returns the BitArrays `(inside, band, beyond)`:

- `inside`: at or before the last source voxel centre on every axis.
- `beyond`: more than half a voxel past the last source voxel centre on at least one axis.
- `band`: the rest, up to half a voxel past the last source voxel centre.

MedImages and SimpleITK agree on `inside` (both interpolate) and on `beyond` (both write the
fill value). In `band` SimpleITK still counts the point as inside the image and interpolates
with the edge voxels, the MedImages nearest-neighbour kernel does the same (it rounds to the
last voxel), and the MedImages trilinear kernel writes the fill value.

Positions use the Float32 formula of the MedImages kernels.
"""
function resample_grid_regions(old_size, old_spacing, new_size, new_spacing)
    position(d, i) = (Float32(i) - 1.0f0) * (Float32(new_spacing[d]) / Float32(old_spacing[d])) + 1.0f0
    inside = falses(new_size...)
    beyond = falses(new_size...)
    for I in CartesianIndices(inside)
        p = ntuple(d -> position(d, I[d]), 3)
        inside[I] = all(d -> p[d] <= old_size[d], 1:3)
        beyond[I] = any(d -> p[d] > old_size[d] + 0.5f0 + 1.0f-3, 1:3)
    end
    band = .!inside .& .!beyond
    return inside, band, beyond
end

"""
    resample_tie_free_indices(old_spacing, new_size, new_spacing)

For each axis, the output indices whose centre does not lie halfway between two source voxel
centres. At such a tie both neighbours are nearest: the MedImages kernel rounds half to even
(Julia's `round`) and SimpleITK rounds half up, so the two pick different voxels at every
second tie. On the clinical CT (5 mm slices) the spacings 0.5, 0.7 and 1.1 mm produce ties
along z; the generated phantom has none for the spacings in `SPACING_TEST_VALUES`.
"""
function resample_tie_free_indices(old_spacing, new_size, new_spacing)
    return ntuple(3) do d
        ratio = new_spacing[d] / old_spacing[d]
        filter(1:new_size[d]) do i
            position = (i - 1) * ratio + 1
            abs(position - floor(position) - 0.5) > 1e-3
        end
    end
end

"""
    test_resample_against_sitk(source, resampled, sitk_image, interpolator)

Compare the output of `MedImages.resample_to_spacing(source, ...)` with the SimpleITK
`ResampleImageFilter` output for the same spacing, interpolator and fill value.

- Nearest neighbour: every voxel is equal, except in the planes where the two libraries break
  a tie differently (see `resample_tie_free_indices`).
- Linear: voxels `inside` agree to 1e-4 of the intensity range (the MedImages kernel computes
  coordinates in Float32, SimpleITK in Float64) and voxels `beyond` are equal. The `band`
  (see `resample_grid_regions`) is left out.
- B-spline: `resample_to_spacing` has no B-spline kernel and interpolates trilinearly for
  `B_spline_en`, so against SimpleITK's B-spline only the relative L2 difference of the
  `inside` voxels is bounded (0.1; 0.036 to 0.042 measured on the phantom).
"""
function test_resample_against_sitk(source::MedImages.MedImage_data_struct.MedImage,
                                    resampled::MedImages.MedImage_data_struct.MedImage,
                                    sitk_image, interpolator)
    sitk = pyimport("SimpleITK")

    @testset "Metadata Comparison" begin
        @test isapprox(collect(sitk_image.GetSpacing()), collect(resampled.spacing); atol=1e-6)
        @test isapprox(collect(sitk_image.GetDirection()), collect(resampled.direction); atol=1e-6)
        @test isapprox(collect(sitk_image.GetOrigin()), collect(resampled.origin); atol=1e-4)
    end

    @testset "Voxel Data Comparison" begin
        reference = permutedims(sitk.GetArrayFromImage(sitk_image), (3, 2, 1))
        voxels = resampled.voxel_data
        @test size(reference) == size(voxels)
        size(reference) == size(voxels) || return

        if interpolator == MedImages.Nearest_neighbour_en
            keep = resample_tie_free_indices(source.spacing, size(voxels), resampled.spacing)
            @test all(!isempty, keep)
            @test view(voxels, keep...) == view(reference, keep...)
            return
        end

        inside, band, beyond = resample_grid_regions(size(source.voxel_data), source.spacing,
                                                     size(voxels), resampled.spacing)
        @test any(inside)
        @test voxels[beyond] == reference[beyond]
        difference = Float64.(voxels[inside]) .- Float64.(reference[inside])
        if interpolator == MedImages.Linear_en
            intensity_range = Float64(maximum(source.voxel_data)) - Float64(minimum(source.voxel_data))
            @test maximum(abs, difference) <= 1e-4 * intensity_range
        else
            @test norm(difference) <= 0.1 * norm(reference[inside])
        end
    end
end

"""
    load_test_image(path::String=TEST_NIFTI_FILE; image_type::String="CT")

Load a test image. The default is the primary test image: the generated CT
phantom, or the clinical CT when MEDIMAGES_TEST_FULL_RES is set. A relative
`path` is looked up in the test_data directory.
Returns a MedImage object.
"""
function load_test_image(path::String=TEST_NIFTI_FILE; image_type::String="CT")
    path = isabspath(path) ? path : joinpath(TEST_DATA_DIR, path)
    if !isfile(path)
        error("Test file not found: $path")
    end
    return MedImages.load_image(path, image_type)
end

"""
    assert_medimage_valid(im::MedImages.MedImage_data_struct.MedImage)

Assert that a MedImage object is valid and has expected structure.
Checks voxel data dimensions, metadata fields, and constraints.
"""
function assert_medimage_valid(im::MedImages.MedImage_data_struct.MedImage)
    @testset "MedImage Validity" begin
        @test !isempty(im.voxel_data)
        @test ndims(im.voxel_data) == 3
        @test length(im.origin) == 3
        @test length(im.spacing) == 3
        @test length(im.direction) == 9
        @test all(s -> s > 0, im.spacing)
    end
end

"""
    compare_medimage_metadata(im1, im2; spacing_atol=1e-6, origin_atol=1e-6, direction_atol=1e-6)

Compare metadata between two MedImage objects.
"""
function compare_medimage_metadata(im1, im2;
                                    spacing_atol=1e-6, origin_atol=1e-6, direction_atol=1e-6)
    @testset "Metadata Comparison" begin
        @test isapprox(collect(im1.spacing), collect(im2.spacing); atol=spacing_atol)
        @test isapprox(collect(im1.origin), collect(im2.origin); atol=origin_atol)
        @test isapprox(collect(im1.direction), collect(im2.direction); atol=direction_atol)
    end
end

"""
    create_nii_from_medimage_for_test(med_image, file_path::String)

Create a NIfTI file from MedImage for test verification.
Appends .nii.gz extension if not present.
Returns the full path to the created file.
"""
function create_nii_from_medimage_for_test(med_image, file_path::String)
    sitk, np = get_sitk_modules()

    # Convert voxel_data to numpy array with axis permutation for SimpleITK compatibility
    # Julia uses column-major (Fortran) ordering, SimpleITK uses row-major (C) ordering
    voxel_data_permuted = permutedims(med_image.voxel_data, (3, 2, 1))
    voxel_data_np = np.array(voxel_data_permuted)
    image_sitk = sitk.GetImageFromArray(voxel_data_np)

    # Set spatial metadata
    image_sitk.SetOrigin(med_image.origin)
    image_sitk.SetSpacing(med_image.spacing)
    image_sitk.SetDirection(med_image.direction)

    # Ensure proper extension
    full_path = endswith(file_path, ".nii.gz") ? file_path : file_path * ".nii.gz"
    sitk.WriteImage(image_sitk, full_path)

    return full_path
end

end # module TestHelpers
