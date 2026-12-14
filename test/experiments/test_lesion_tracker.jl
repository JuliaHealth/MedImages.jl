using Test
using MedImages

# Basic test to ensure the module loads and function is accessible
@testset "LesionTracker" begin
    # Create a dummy DataFrame to verify return type if we had real files
    # For now, we just test that the function exists and can be called with empty array.
    mrb_paths = String[]
    df = track_lesions_over_time(mrb_paths)
    
    @test size(df, 1) == 0
    @test "TimePoint" in names(df)
    @test "LesionName" in names(df)
    @test "MeanSUV" in names(df)
end
