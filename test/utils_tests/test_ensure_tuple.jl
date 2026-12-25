# test/utils_tests/test_ensure_tuple.jl
# Tests for ensure_tuple function from Utils module

using Test
using MedImages

# Import test infrastructure (conditionally include if not already defined)
if !isdefined(@__MODULE__, :TestHelpers)
    include(joinpath(@__DIR__, "..", "test_helpers.jl"))
    include(joinpath(@__DIR__, "..", "test_config.jl"))
end
using .TestHelpers
using .TestConfig

@testset "ensure_tuple Tests" begin
    with_temp_output_dir("utils", "ensure_tuple") do output_dir

        @testset "Already a tuple" begin
            t = (1.0, 2.0, 3.0)
            result = MedImages.Utils.ensure_tuple(t)
            @test result === t
            @test result isa Tuple
        end

        @testset "Vector to tuple" begin
            v = [1.0, 2.0, 3.0]
            result = MedImages.Utils.ensure_tuple(v)
            @test result isa Tuple
            @test result == (1.0, 2.0, 3.0)
        end

        @testset "Integer vector to tuple" begin
            v = [1, 2, 3]
            result = MedImages.Utils.ensure_tuple(v)
            @test result isa Tuple
            @test length(result) == 3
        end

        @testset "9-element vector (direction matrix)" begin
            v = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            result = MedImages.Utils.ensure_tuple(v)
            @test result isa Tuple
            @test length(result) == 9
        end

        @testset "Empty cases handled" begin
            # The tuple of an empty vector is the empty tuple
            @test MedImages.Utils.ensure_tuple(Float64[]) === ()

            # Input that is neither a tuple nor an array is rejected
            @test_throws ErrorException MedImages.Utils.ensure_tuple(1.0)
        end

        @testset "Type preservation" begin
            v_float = [1.0, 2.0, 3.0]
            result_float = MedImages.Utils.ensure_tuple(v_float)
            @test all(x -> x isa Float64, result_float)

            v_int = [1, 2, 3]
            result_int = MedImages.Utils.ensure_tuple(v_int)
            # Result might be Int or converted
            @test length(result_int) == 3
        end
    end
end
