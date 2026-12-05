# test/spatial_metadata_change_tests/test_resample_to_spacing.jl
# Tests for resample_to_spacing function from Spatial_metadata_change module

using Test
using LinearAlgebra
using Statistics
using PyCall
using MedImages

# Import test infrastructure (conditionally include if not already defined)
if !isdefined(@__MODULE__, :TestHelpers)
    include(joinpath(@__DIR__, "..", "test_helpers.jl"))
    include(joinpath(@__DIR__, "..", "test_config.jl"))
end
using .TestHelpers
using .TestConfig

# Map MedImages interpolator to SimpleITK interpolator
function get_sitk_interpolator(interp)
    sitk = pyimport("SimpleITK")
    if interp == MedImages.Nearest_neighbour_en
        return sitk.sitkNearestNeighbor
    elseif interp == MedImages.Linear_en
        return sitk.sitkLinear
    elseif interp == MedImages.B_spline_en
        return sitk.sitkBSpline
    end
end

# SimpleITK reference implementation
# default_value is what SimpleITK writes into output voxels outside the source image.
function sitk_resample(path_nifti, targetSpac, sitk_interp, default_value=0.0)
    sitk = pyimport("SimpleITK")
    image = sitk.ReadImage(path_nifti)
    origSize = image.GetSize()
    orig_spacing = image.GetSpacing()
    new_size = Tuple{Int64,Int64,Int64}([
        Int64(ceil(origSize[1] * (orig_spacing[1] / targetSpac[1]))),
        Int64(ceil(origSize[2] * (orig_spacing[2] / targetSpac[2]))),
        Int64(ceil(origSize[3] * (orig_spacing[3] / targetSpac[3])))
    ])

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(targetSpac)
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetDefaultPixelValue(default_value)
    resample.SetInterpolator(sitk_interp)
    py_size = PyObject((Int(new_size[1]), Int(new_size[2]), Int(new_size[3])))
    resample.SetSize(py_size)
    return resample.Execute(image)
end

@testset "resample_to_spacing Tests" begin
    sitk = pyimport("SimpleITK")

    if !isfile(TEST_NIFTI_FILE)
        @test_skip "Test file not found: $TEST_NIFTI_FILE"
        return
    end

    with_temp_output_dir("spatial_metadata_change", "resample_to_spacing") do output_dir
        med_im = load_test_image()

        # Output voxels outside the source image: resample_to_spacing fills them
        # with the median of the 8 corner voxels of the source (-3024 on a CT
        # with padding outside the reconstruction circle) unless the caller
        # passes value_to_extrapolate. SimpleITK has no such default; it takes
        # the value from SetDefaultPixelValue. Both cases are compared with the
        # same fill value on both sides. test_resample_against_sitk documents
        # what is compared for each interpolator.
        corner_fill = Float64(median(MedImages.Utils.extract_corners(med_im.voxel_data)))

        for interp in INTERPOLATORS
            interp_name = INTERPOLATOR_NAMES[interp]
            sitk_interp = get_sitk_interpolator(interp)

            @testset "Interpolator: $interp_name" begin
                for (index, spac) in enumerate(SPACING_TEST_VALUES)
                    @testset "spacing=$spac" begin
                        # SimpleITK reference
                        sitk_image = sitk_resample(TEST_NIFTI_FILE, spac, sitk_interp, corner_fill)

                        # Save reference output
                        output_file = joinpath(output_dir, "resampled_$(interp_name)_$(index)_sitk.nii.gz")
                        sitk.WriteImage(sitk_image, output_file)

                        # MedImages implementation
                        med_im_resampled = MedImages.resample_to_spacing(med_im, spac, interp)

                        # Save MedImages output
                        mi_output_file = joinpath(output_dir, "resampled_$(interp_name)_$(index)_mi.nii.gz")
                        create_nii_from_medimage_for_test(med_im_resampled, mi_output_file)

                        # Compare results
                        test_resample_against_sitk(med_im, med_im_resampled, sitk_image, interp)
                    end

                    @testset "spacing=$spac, value_to_extrapolate=0.0" begin
                        sitk_image = sitk_resample(TEST_NIFTI_FILE, spac, sitk_interp, 0.0)
                        med_im_resampled = MedImages.resample_to_spacing(med_im, spac, interp, 0.0)
                        test_resample_against_sitk(med_im, med_im_resampled, sitk_image, interp)
                    end
                end
            end
        end
    end
end

@testset "resample_to_spacing Fill Value" begin
    if !isfile(TEST_NIFTI_FILE)
        @test_skip "Test file not found: $TEST_NIFTI_FILE"
        return
    end

    med_im = load_test_image()
    corner_fill = median(MedImages.Utils.extract_corners(med_im.voxel_data))
    old_size = size(med_im.voxel_data)

    for interp in (MedImages.Nearest_neighbour_en, MedImages.Linear_en)
        @testset "$(INTERPOLATOR_NAMES[interp])" begin
            # A spacing that is not a divisor of the image extent: the output
            # grid is rounded up, so its last layer along each axis lies beyond
            # the last source voxel.
            spac = Tuple(0.7 .* med_im.spacing)
            by_default = MedImages.resample_to_spacing(med_im, spac, interp)
            with_value = MedImages.resample_to_spacing(med_im, spac, interp, 123.0)
            new_size = size(by_default.voxel_data)
            @test size(with_value.voxel_data) == new_size

            # The trilinear kernel fills every voxel past the last source voxel
            # centre. The nearest-neighbour kernel rounds to the last voxel for
            # up to half a voxel past it and fills beyond that.
            inside, band, beyond = resample_grid_regions(old_size, med_im.spacing, new_size, spac)
            outside = interp == MedImages.Nearest_neighbour_en ? beyond : (band .| beyond)
            @test any(outside)
            @test all(==(123.0f0), with_value.voxel_data[outside])
            @test all(==(Float32(corner_fill)), by_default.voxel_data[outside])
            # The fill value changes nothing inside the source image
            @test with_value.voxel_data[.!outside] == by_default.voxel_data[.!outside]
        end
    end
end

@testset "resample_to_spacing Spacing Verification" begin
    if !isfile(TEST_NIFTI_FILE)
        @test_skip "Test file not found: $TEST_NIFTI_FILE"
        return
    end

    with_temp_output_dir("spatial_metadata_change", "resample_spacing_verify") do output_dir
        med_im = load_test_image()

        @testset "Output spacing matches target" begin
            target_spacing = (2.0, 2.0, 2.0)
            result = MedImages.resample_to_spacing(med_im, target_spacing, MedImages.Linear_en)

            @test isapprox(collect(result.spacing), collect(target_spacing); atol=0.01)
        end

        @testset "Isotropic resampling" begin
            iso_spacing = (1.0, 1.0, 1.0)
            result = MedImages.resample_to_spacing(med_im, iso_spacing, MedImages.Linear_en)

            @test isapprox(result.spacing[1], result.spacing[2]; atol=0.01)
            @test isapprox(result.spacing[2], result.spacing[3]; atol=0.01)
        end

        @testset "Anisotropic resampling" begin
            aniso_spacing = (1.0, 2.0, 3.0)
            result = MedImages.resample_to_spacing(med_im, aniso_spacing, MedImages.Linear_en)

            @test isapprox(collect(result.spacing), collect(aniso_spacing); atol=0.01)
        end
    end
end

@testset "resample_to_spacing Dimension Changes" begin
    if !isfile(TEST_NIFTI_FILE)
        @test_skip "Test file not found: $TEST_NIFTI_FILE"
        return
    end

    with_temp_output_dir("spatial_metadata_change", "resample_dim") do output_dir
        med_im = load_test_image()
        original_dims = size(med_im.voxel_data)
        original_spacing = collect(med_im.spacing)

        @testset "Upsampling increases voxel count" begin
            # Halving spacing should approximately double each dimension
            smaller_spacing = Tuple(s / 2 for s in original_spacing)
            result = MedImages.resample_to_spacing(med_im, smaller_spacing, MedImages.Linear_en)

            new_dims = size(result.voxel_data)
            # Each dimension should be roughly 2x larger
            for i in 1:3
                @test new_dims[i] >= original_dims[i]
            end
        end

        @testset "Downsampling decreases voxel count" begin
            # Doubling spacing should approximately halve each dimension
            larger_spacing = Tuple(s * 2 for s in original_spacing)
            result = MedImages.resample_to_spacing(med_im, larger_spacing, MedImages.Linear_en)

            new_dims = size(result.voxel_data)
            # Each dimension should be roughly half
            for i in 1:3
                @test new_dims[i] <= original_dims[i]
            end
        end
    end
end
