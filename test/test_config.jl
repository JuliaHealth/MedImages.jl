# test/test_config.jl
# Test configuration constants for MedImages.jl test suite

module TestConfig

using MedImages

export TEST_NIFTI_FILE, TEST_SYNTHETIC_FILE, TEST_DICOM_DIR
export TEST_HDF5_FILE, TEST_FUNC_DATA_FILE, DEBUG_DIR
export ROTATION_AXES, ROTATION_ANGLES
export INTERPOLATORS, INTERPOLATOR_NAMES
export CROP_TEST_CASES, PAD_TEST_CASES
export TRANSLATION_VALUES, TRANSLATION_AXES
export SCALE_ZOOM_VALUES
export SPACING_TEST_VALUES
export AVAILABLE_ORIENTATIONS

# The image files are set up in test_helpers.jl: generated phantoms by default,
# the clinical CT when MEDIMAGES_TEST_FULL_RES is set.
using ..TestHelpers: TEST_DATA_DIR, TEST_NIFTI_FILE, TEST_SYNTHETIC_FILE, FULL_RES

const TEST_DICOM_DIR = joinpath(TEST_DATA_DIR, "ScalarVolume_0")
const TEST_HDF5_FILE = joinpath(TEST_DATA_DIR, "debug.h5")
const TEST_FUNC_DATA_FILE = joinpath(TEST_DATA_DIR, "filtered_func_data.nii.gz")
const DEBUG_DIR = joinpath(TEST_DATA_DIR, "debug")

# Interpolation methods to test
const INTERPOLATORS = [
    MedImages.Nearest_neighbour_en,
    MedImages.Linear_en,
    MedImages.B_spline_en
]

const INTERPOLATOR_NAMES = Dict(
    MedImages.Nearest_neighbour_en => "Nearest",
    MedImages.Linear_en => "Linear",
    MedImages.B_spline_en => "BSpline"
)

# Rotation test parameters
const ROTATION_AXES = [1, 2, 3]
const ROTATION_ANGLES = [30.0, 60.0, 90.0]

# Crop test cases: [(crop_beginning, crop_size), ...]
# One crop from the first voxel and one from an offset. The sizes fit the image
# in use: 512 x 512 x 75 at full resolution, 64 x 56 x 24 for the phantom.
const CROP_TEST_CASES = FULL_RES ? [
    ((0, 0, 0), (151, 156, 50)),
    ((15, 17, 7), (150, 150, 53))
] : [
    ((0, 0, 0), (19, 20, 7)),
    ((5, 6, 3), (40, 31, 12))
]

# Pad test cases: [(pad_begin, pad_end, pad_value), ...]
const PAD_TEST_CASES = [
    ((10, 11, 13), (10, 11, 13), 0.0),
    ((10, 11, 13), (15, 17, 19), 0.0),
    ((10, 11, 13), (10, 11, 13), 111.5),
    ((10, 11, 13), (15, 17, 19), 111.5)
]

# Translation test parameters
const TRANSLATION_VALUES = [1, 10]
const TRANSLATION_AXES = [1, 2, 3]

# Scale zoom values
const SCALE_ZOOM_VALUES = [0.6, 0.9, 1.3]

# Spacing test values for resampling
const SPACING_TEST_VALUES = [
    (5.0, 0.9, 0.7),
    (1.0, 2.0, 1.1),
    (0.5, 0.5, 0.5),
    (2.0, 2.0, 2.0)
]

# Orientation test values (from MedImage_data_struct submodule)
const AVAILABLE_ORIENTATIONS = [
    MedImages.MedImage_data_struct.ORIENTATION_RAS,
    MedImages.MedImage_data_struct.ORIENTATION_LAS,
    MedImages.MedImage_data_struct.ORIENTATION_RPI,
    MedImages.MedImage_data_struct.ORIENTATION_LPI,
    MedImages.MedImage_data_struct.ORIENTATION_RAI,
    MedImages.MedImage_data_struct.ORIENTATION_LAI,
    MedImages.MedImage_data_struct.ORIENTATION_RPS,
    MedImages.MedImage_data_struct.ORIENTATION_LPS
]

end # module TestConfig
