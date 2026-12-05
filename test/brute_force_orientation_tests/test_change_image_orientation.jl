# test/brute_force_orientation_tests/test_change_image_orientation.jl
# Tests for change_image_orientation function from Brute_force_orientation module

using Test
using PyCall
using MedImages

# Import test infrastructure (conditionally include if not already defined)
if !isdefined(@__MODULE__, :TestHelpers)
    include(joinpath(@__DIR__, "..", "test_helpers.jl"))
    include(joinpath(@__DIR__, "..", "test_config.jl"))
end
using .TestHelpers
using .TestConfig

@testset "change_image_orientation Tests" begin
    sitk = pyimport("SimpleITK")

    with_temp_output_dir("brute_force_orientation", "change_image_orientation") do output_dir

        @testset "Basic orientation change via SimpleITK" begin
            if !isfile(TEST_NIFTI_FILE)
                @test_skip "Test file not found"
                return
            end

            # change_image_orientation writes the reoriented image back to the
            # path it is given, so it gets a scratch copy of the test image.
            scratch_file = scratch_copy(TEST_NIFTI_FILE)
            original = sitk.ReadImage(TEST_NIFTI_FILE)
            reference_filter = sitk.DICOMOrientImageFilter()

            for orient_str in ["RAS", "LAS", "RPI", "LPI"]
                @testset "Orientation: $orient_str" begin
                    result = MedImages.Brute_force_orientation.change_image_orientation(
                        scratch_file, orient_str)

                    @test result isa PyObject
                    reference_filter.SetDesiredCoordinateOrientation(orient_str)
                    expected = reference_filter.Execute(original)
                    @test collect(result.GetDirection()) == collect(expected.GetDirection())
                    @test isapprox(collect(result.GetOrigin()), collect(expected.GetOrigin()); atol=1e-3)
                    @test sitk.GetArrayFromImage(result) == sitk.GetArrayFromImage(expected)
                end
            end
        end
    end
end

@testset "brute_force_find_perm_rev Tests" begin
    with_temp_output_dir("brute_force_orientation", "brute_force_perm") do output_dir

        @testset "Find permutation for identical arrays" begin
            arr1 = rand(Float32, 10, 10, 10)
            arr2 = copy(arr1)

            perm, rev = MedImages.Brute_force_orientation.brute_force_find_perm_rev(arr1, arr2)
            @test perm == ()
            @test rev == ()
        end

        @testset "Find permutation for permuted array" begin
            arr1 = rand(Float32, 8, 10, 12)
            arr2 = permutedims(arr1, (2, 1, 3))

            perm, rev = MedImages.Brute_force_orientation.brute_force_find_perm_rev(arr1, arr2)
            @test perm == (2, 1, 3)
            @test rev == ()
        end
    end
end
