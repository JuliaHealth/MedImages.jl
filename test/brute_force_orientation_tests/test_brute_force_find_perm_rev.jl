# test/brute_force_orientation_tests/test_brute_force_find_perm_rev.jl
# Tests for brute_force_find_perm_rev and related functions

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

@testset "brute_force_find_perm_spacing Tests" begin
    @testset "Identical spacings" begin
        result = MedImages.Brute_force_orientation.brute_force_find_perm_spacing(
            (1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
        @test result == (1, 2, 3)
    end

    @testset "Permuted spacings" begin
        spacing_src = (1.0, 2.0, 3.0)
        spacing_tgt = (2.0, 3.0, 1.0)

        result = MedImages.Brute_force_orientation.brute_force_find_perm_spacing(
            spacing_src, spacing_tgt)
        @test result == (2, 3, 1)
        @test ntuple(i -> spacing_src[result[i]], 3) == spacing_tgt
    end
end

# The two functions below reorient an image file with SimpleITK and write the
# result back to the path they are given (see change_image_orientation), so each
# test hands them a scratch copy.

@testset "get_orientations_vectors Tests" begin
    @testset "Get orientation vectors from NIfTI" begin
        if !isfile(TEST_NIFTI_FILE)
            @test_skip "Test file not found"
            return
        end

        result = MedImages.Brute_force_orientation.get_orientations_vectors(scratch_copy(TEST_NIFTI_FILE))
        orientation_codes = collect(instances(MedImages.Orientation_code))
        @test first.(result) == orientation_codes
        # The direction cosines SimpleITK gives for each code are the ones in
        # the lookup table that change_orientation uses.
        for (orientation, direction) in result
            @test collect(direction) == collect(MedImages.Orientation_dicts.orientation_dict_enum_to_number[orientation])
        end
    end
end

@testset "brute_force_find_from_sitk Tests" begin
    @testset "Find all orientation operations" begin
        # Use the small 32^3 volume: brute_force_find_from_sitk searches every
        # orientation pair with a 531k-combination origin search per pair, so on
        # the full 512 x 512 x 75 clinical volume it takes hours. The 32^3 image
        # exercises the same logic in seconds.
        if !isfile(TEST_SYNTHETIC_FILE)
            @test_skip "Test file not found"
            return
        end

        result = MedImages.Brute_force_orientation.brute_force_find_from_sitk(scratch_copy(TEST_SYNTHETIC_FILE))
        orientation_codes = collect(instances(MedImages.Orientation_code))
        @test length(result) == length(orientation_codes)^2
        @test Set(first.(result)) == Set((a, b) for a in orientation_codes for b in orientation_codes)

        # The axis permutation, the reversed axes and the spacing permutation
        # found by the search are the ones stored in the table that
        # change_orientation uses.
        table = MedImages.Orientation_dicts.orientation_pair_to_operation_dict
        for (pair, (perm, reversed_axes, origin_transform, spacing_perm)) in result
            stored = table[pair]
            @test collect(perm) == collect(stored[1])
            @test collect(reversed_axes) == collect(stored[2])
            @test collect(spacing_perm) == collect(stored[4])
        end
    end
end
