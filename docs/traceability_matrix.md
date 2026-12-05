# Compliance Traceability Matrix (CTM)

This matrix maps project requirements to their corresponding implementation artifacts and verification tests, following the V-Model methodology. It covers the four Med*3D packages: MedImages.jl, MedPipe3D.jl, MedEval3D.jl and MedEye3d.jl, and the requirements that span them.

How to read it:

- The prefix of a Req ID names the package: `REQ` is MedImages.jl (the original seven rows keep their IDs), `PIPE` is MedPipe3D.jl, `EVAL` is MedEval3D.jl, `EYE` is MedEye3d.jl and `ECO` is a requirement across packages.
- Paths are relative to the root of the repository in the Package column. In the `ECO` rows every path starts with its repository.
- `Verified` means that the verification artifact ran and passed on the CPU, on macOS (Apple Silicon) with Julia 1.11. A status names every other platform or backend it covers, and every part of the row that did not run.
- `Not verified` means that no run of the verification artifact exists yet.

## MedImages.jl

| Req ID | Package | Requirement Description | Implementation Artifact | Verification Level | Verification Artifact | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **REQ-001** | MedImages.jl | High-throughput 3D PET/CT Preprocessing (Scalability) | `src/Basic_transformations.jl`, `src/Load_and_save.jl` | System Testing | `test/test_batched.jl`, `experiments/benchmark/gpu_benchmarks.jl` | Verified for `test/test_batched.jl`; the benchmark script was not run |
| **REQ-002** | MedImages.jl | GPU-accelerated Spatial Transformations (Performance) | `src/Basic_transformations.jl` (KernelAbstractions.jl), `ext/MedImagesMetalExt.jl`, `ext/MedImagesCUDAExt.jl` | Integration Testing | `test/backend_tests/test_backend_parity.jl`, `experiments/benchmark/run_gpu_benchmarks.jl` | Verified on Metal against the CPU (`test/backend_tests/test_backend_parity.jl`); not verified on CUDA; the benchmark script was not run |
| **REQ-003** | MedImages.jl | End-to-end Differentiability for SciML | `src/Basic_transformations.jl`, `src/Utils.jl`, `src/Resample_to_target.jl` (ChainRulesCore rules, Enzyme on the kernels) | Unit Testing | `test/differentiability_tests/test_gradients.jl`, included by `test/runtests.jl` | Verified |
| **REQ-004** | MedImages.jl | Metadata-Voxel binding and SUV Accuracy | `src/MedImage_data_struct.jl`, `src/SUV.jl` | Acceptance Testing | `test/experiments/test_suv.jl`, `experiments/suv_consistency/run_batch_consistency.jl` | Verified for `test/experiments/test_suv.jl`; the consistency script was not run |
| **REQ-005** | MedImages.jl | Repository Structural Integrity (Refactor) | Project Root Reorganization | Static Analysis | Directory Structure Review | Not verified: the root still holds files the Refactor Plan below moves (`check_diff.jl`, `SITK_vs_MedImages.png`) |
| **REQ-006** | MedImages.jl | Julia 1.10+ Compatibility | `Project.toml` (compat section) | Unit Testing | `test/runtests.jl` on Julia 1.10 and 1.11 (`.github/workflows/CI.yml`) | Verified on Julia 1.10 and 1.11; not verified on 1.12 |
| **REQ-007** | MedImages.jl | Automated Test Data Synthesis | `test/phantom.jl` | Verification Testing | `test/runtests.jl` (testset "Test Data Availability") | Verified |
| **REQ-008** | MedImages.jl | NIfTI and HDF5 round trips return voxels, spacing, origin and direction | `src/Load_and_save.jl`, `src/HDF5_manag.jl` | Unit Testing | `test/load_and_save_tests/test_load_image.jl`, `test/load_and_save_tests/test_create_nii_from_medimage.jl`, `test/hdf5_manag_tests/test_save_med_image.jl`, `test/hdf5_manag_tests/test_load_med_image.jl` | Verified |
| **REQ-009** | MedImages.jl | Orientation change, resampling, crop and pad agree with SimpleITK in voxels and metadata | `src/Spatial_metadata_change.jl`, `src/Resample_to_target.jl`, `src/Basic_transformations.jl`, `src/Brute_force_orientation.jl` | Integration Testing | `test/spatial_metadata_change_tests/test_change_orientation.jl`, `test/spatial_metadata_change_tests/test_resample_to_spacing.jl`, `test/basic_transformations_tests/test_crop_mi.jl`, `test/basic_transformations_tests/test_pad_mi.jl`, `test/brute_force_orientation_tests/test_change_image_orientation.jl` | Verified on a synthetic phantom with a diagonal direction matrix; the comparison of linear resampling leaves out the half voxel past the last voxel centre |
| **REQ-010** | MedImages.jl | The CPU suite passes on hosted Linux runners in under 30 minutes | `.github/workflows/CI.yml` | System Testing | hosted run of `.github/workflows/CI.yml` | Not verified |

## MedPipe3D.jl

| Req ID | Package | Requirement Description | Implementation Artifact | Verification Level | Verification Artifact | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PIPE-001** | MedPipe3D.jl | The package loads in a fresh process and selects the CPU without a GPU package | `src/MedPipe3D.jl`, `src/device.jl` | Unit Testing | `test/test_package.jl` | Verified |
| **PIPE-002** | MedPipe3D.jl | A config can be created, read and modified | `src/Configuration/configuration.jl` | Unit Testing | `test/test_config.jl` | Verified; `create_config` and `main_loop` use two key schemas (`test/test_known_issues.jl`, issue 1) |
| **PIPE-003** | MedPipe3D.jl | NIfTI folders become one HDF5 dataset with resampling, normalisation and a common size | `src/Data_loading_to_HDF5_with_pre-processing/batch_main.jl`, `src/utils/io_utils.jl` | Integration Testing | `test/batch.jl`, `test/utils/test_io_utils.jl` | Verified |
| **PIPE-004** | MedPipe3D.jl | Spacing, origin and direction survive the HDF5 round trip and the NIfTI export | `src/utils/io_utils.jl`, `src/Train_Validation_Test/test.jl` | Integration Testing | `test/test_spatial_metadata.jl` | Verified for two diagonal direction matrices; see ECO-006 for other directions |
| **PIPE-005** | MedPipe3D.jl | Batches and patches are loaded with their class labels | `src/batch_loader.jl` | Unit Testing | `test/test_batch_loader.jl` | Verified |
| **PIPE-006** | MedPipe3D.jl | Train, validation and test splits follow ratios, attributes or a JSON file | `src/Train_Validation_Test/splits.jl` | Unit Testing | `test/test_splits.jl` | Verified |
| **PIPE-007** | MedPipe3D.jl | Augmentations transform arrays and keep the metadata of a `MedImage` | `src/Augmentations/` | Unit Testing | `test/test_augmentations.jl`, `test/backend_tests/` | Verified on the CPU and on Metal; blur and scaling are pinned as known issues 9 and 10 |
| **PIPE-008** | MedPipe3D.jl | Dice loss and the Dice and accuracy metrics match hand-computed values | `src/Train_Validation_Test/get_loss_function.jl`, `src/Train_Validation_Test/validation.jl` | Unit Testing | `test/test_losses_metrics.jl` | Verified; Hausdorff, l1, mse and crossentropy are pinned as known issues 3 and 4 |
| **PIPE-009** | MedPipe3D.jl | Training lowers the loss, is reproducible from a seed, and a saved model resumes | `src/Train_Validation_Test/main_loop.jl`, `src/Train_Validation_Test/train.jl`, `src/utils/model_utils.jl` | Integration Testing | `test/test_training_synthetic.jl` | Verified |
| **PIPE-010** | MedPipe3D.jl | Inference by patches and invertible test-time augmentation return the volume on its grid | `src/Train_Validation_Test/test.jl` | Unit Testing | `test/test_inference.jl` | Verified; identical ensemble members are pinned as known issue 7 |
| **PIPE-011** | MedPipe3D.jl | Post-processing: largest connected components, dilation, erosion | `src/Post-processing/`, `src/Morphology_operations/` | Unit Testing | `test/utils/test_postprocessing_utils.jl`, `test/backend_tests/test_backend_parity.jl` | Verified on the CPU and on Metal; winding components are pinned as known issue 12 |
| **PIPE-012** | MedPipe3D.jl | NIfTI in, trained model, predicted mask out as NIfTI on the source grid, Dice above 0.8 | whole package | System Testing | `test/test_end_to_end.jl` | Verified |
| **PIPE-013** | MedPipe3D.jl | Known defects are pinned and described | `src/` | Unit Testing | `test/test_known_issues.jl` | 14 defects open, each asserted as the code behaves today |
| **PIPE-014** | MedPipe3D.jl | The pipeline runs on CUDA | `src/device.jl`, `Project.toml` (weak dependencies) | Integration Testing | `test/backend_tests/` with `MEDPIPE3D_TEST_BACKENDS=cuda` | Not verified |
| **PIPE-015** | MedPipe3D.jl | The CPU suite passes on hosted Ubuntu and macOS runners | `.github/workflows/CI.yml` (job `test`) | System Testing | hosted run of `.github/workflows/CI.yml` | Not verified |

## MedEval3D.jl

| Req ID | Package | Requirement Description | Implementation Artifact | Verification Level | Verification Artifact | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EVAL-001** | MedEval3D.jl | Confusion counts of one label, any array type and size | `src/kernels/ConfusionCounts.jl`, `src/utils/KAUtils.jl` | Unit Testing | `test/portable/testConfusionCounts.jl`, `test/portable/testHostUtils.jl` | Verified on the CPU and on Metal |
| **EVAL-002** | MedEval3D.jl | Count metrics follow the formulas of Taha and Hanbury 2015 | `src/overLap/MainOverlap.jl`, `src/volume/VolumeMetric.jl`, `src/PairCounting/RandIndex.jl`, `src/Probabilistic/ProbabilisticMetrics.jl`, `src/InformationTheorhetic/InformationTheorhetic.jl`, `src/kernels/InterClassCorrKernel.jl` | Unit Testing | `test/portable/testFormulas.jl` | Verified |
| **EVAL-003** | MedEval3D.jl | `calcMetricGlobal` on degenerate and non-cubic masks | `src/MainAbstractions.jl` | Integration Testing | `test/portable/testEdgeCases.jl`, `test/portable/testMetrics.jl` | Verified on the CPU and on Metal |
| **EVAL-004** | MedEval3D.jl | Mahalanobis distance equals the physical value for any spacing, direction and origin | `src/distanceMetrics/MeansMahalinobis.jl` | Unit Testing | `test/portable/testMahalanobis.jl`, `test/portable/testEdgeCases.jl` | Verified |
| **EVAL-005** | MedEval3D.jl | Segmentation losses | `src/losses/Loss.jl` | Unit Testing | `test/portable/testLosses.jl`, `test/portable/testLossesReference.jl` | Verified on the CPU and on Metal |
| **EVAL-006** | MedEval3D.jl | Package loads without CUDA.jl | `src/MedEval3D.jl`, `ext/MedEval3DCUDAExt.jl` | Unit Testing | `test/portable/testPackageLoading.jl` | Verified |
| **EVAL-007** | MedEval3D.jl | CUDA kernels and Hausdorff distance | `ext/MedEval3DCUDAExt.jl`, `src/distanceMetrics/Housdorff/` | Unit Testing | `test/runtests.jl` with `MEDEVAL3D_LEGACY_CUDA_TESTS=true`, `test/distanceMetr/` (NVIDIA GPU, PyCall, MONAI) | Not verified |
| **EVAL-008** | MedEval3D.jl | Documented examples run | `docs/src/` | System Testing | `docs/make.jl` (doctests and `@example` blocks) | Verified in a local build |
| **EVAL-009** | MedEval3D.jl | Masks are scored only on a shared grid | the caller; `docs/src/howto/spatial_metadata.md` | Acceptance Testing | see ECO-004 | MedEval3D compares array sizes only; the check by the caller is verified in ECO-004 |

## MedEye3d.jl

| Req ID | Package | Requirement Description | Implementation Artifact | Verification Level | Verification Artifact | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EYE-001** | MedEye3d.jl | Image loading and display orientation | `src/display/GLFW/SegmentationDisplay.jl` | Unit Testing | `test/headless/test_loading.jl` (testset "image loading") | Verified |
| **EYE-002** | MedEye3d.jl | Masks are written to and read from the displayed voxels | `src/higherAbstractions/DisplayDataManag.jl` | Integration Testing | `test/headless/test_display_data.jl`, `test/display/test_single_image.jl` (testset "reading and replacing the displayed voxels") | Verified without a window and in a window on macOS |
| **EYE-003** | MedEye3d.jl | Spacing and origin of the loaded image are in the viewer state | `src/display/GLFW/SegmentationDisplay.jl`, `src/structs/ForDisplayStructs.jl` | Integration Testing | `test/display/test_single_image.jl`, `test/display/test_two_images.jl` (testset "state after opening") | Verified in a window on macOS; the state has no field for direction (ECO-005) |
| **EYE-004** | MedEye3d.jl | Rendering against the synthetic pattern, scrolling, windowing, visibility, painting, plane change | `src/display/` | System Testing | `test/display/test_single_image.jl` (testset "single CT image") | Verified in a window on macOS (OpenGL 4.1); not verified on Linux under Xvfb |
| **EYE-005** | MedEye3d.jl | Crosshair between two images shown side by side | `src/display/GLFW/shadersEtc/ShadersAndVerticiesForLine.jl` | Integration Testing | `test/display/test_two_images.jl`, `test/headless/test_crosshair_math.jl` | Verified in a window on macOS for images with the same direction |
| **EYE-006** | MedEye3d.jl | PET colour scale; CT with PET overlay | `src/display/GLFW/SegmentationDisplay.jl` | Integration Testing | `test/display/test_pet_and_overlay.jl` (testsets "PET image", "PET over CT") | Verified in a window on macOS |
| **EYE-007** | MedEye3d.jl | Keyboard shortcuts set the viewer flags | `src/display/reactingToMouseKeyboard/reactToKeyboard/ReactToKeyboard.jl` | Unit Testing | `test/headless/test_keyboard.jl` | Verified |

## Across the four packages

`MedPipe3D.jl/test/ecosystem/runtests.jl` takes one synthetic dataset through MedImages, MedPipe3D, MedEval3D and MedEye3d and compares array size, spacing, origin and direction at every hand-off with values written out by hand. The names in quotation marks are its testsets.

| Req ID | Package | Requirement Description | Implementation Artifact | Verification Level | Verification Artifact | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ECO-001** | MedImages.jl | A NIfTI file written by MedImages holds the size, spacing, origin and direction of the image, for MedImages and for a reader of the raw header | `MedImages.jl/src/Load_and_save.jl` | Integration Testing | `MedPipe3D.jl/test/ecosystem/runtests.jl` ("MedImages") | Verified |
| **ECO-002** | MedImages.jl | `change_orientation`, `resample_to_spacing` and `crop_mi` change spacing, origin, direction and size by the rule computed by hand, and a marker voxel keeps its position in millimetres | `MedImages.jl/src/Spatial_metadata_change.jl`, `MedImages.jl/src/Resample_to_target.jl`, `MedImages.jl/src/Basic_transformations.jl` | Integration Testing | `MedPipe3D.jl/test/ecosystem/runtests.jl` ("MedImages") | Verified for diagonal direction matrices |
| **ECO-003** | MedImages.jl to MedPipe3D.jl | MedPipe3D stores the grid of the files it reads in the HDF5 attributes and gives it to the stored prediction and to the predicted mask written as NIfTI | `MedPipe3D.jl/src/Data_loading_to_HDF5_with_pre-processing/batch_main.jl`, `MedPipe3D.jl/src/utils/io_utils.jl`, `MedPipe3D.jl/src/Train_Validation_Test/test.jl` | System Testing | `MedPipe3D.jl/test/ecosystem/runtests.jl` ("MedPipe3D: HDF5 dataset", "MedPipe3D: training and prediction") | Verified |
| **ECO-004** | MedPipe3D.jl to MedEval3D.jl | A predicted mask is scored against the reference mask only on a shared grid; Dice and Jaccard equal the values counted from the two arrays | `MedEval3D.jl/src/MainAbstractions.jl`; the grid check belongs to the caller | Acceptance Testing | `MedPipe3D.jl/test/ecosystem/runtests.jl` ("MedEval3D") | Verified: the test's grid check catches a prediction on a shifted grid; MedEval3D itself scores it without an error |
| **ECO-005** | MedPipe3D.jl to MedEye3d.jl | MedEye3d loads the image and the predicted mask into its display state without a window: dimension 2 reversed, `Float32` voxels, spacing and origin kept | `MedEye3d.jl/src/display/GLFW/SegmentationDisplay.jl`, `MedEye3d.jl/src/higherAbstractions/DisplayDataManag.jl`, `MedEye3d.jl/src/structs/ForDisplayStructs.jl` | Integration Testing | `MedPipe3D.jl/test/ecosystem/runtests.jl` ("MedEye3d: display state without a window") | Verified; the state has no field for direction, and origin and direction are not adjusted for the reversal (both asserted as the code behaves today) |
| **ECO-006** | all four | A direction matrix with off-diagonal entries passes through NIfTI files, HDF5 attributes and the MedEye3d loader | `MedImages.jl/src/Load_and_save.jl`, `MedImages.jl/src/Basic_transformations.jl`, `MedPipe3D.jl/src/utils/img_utils.jl` | Integration Testing | `MedPipe3D.jl/test/ecosystem/runtests.jl` ("direction matrices that are not diagonal", "current behaviour: MedPipe3D crops a quarter-turned image and stores the origin of the uncropped one") | Verified for a quarter turn and a turn of 30 degrees about z without cropping. Open defect: `crop_mi` and `pad_mi` move the origin with the diagonal of the matrix only, so the origin after a crop is wrong; `change_orientation` does not accept such a matrix |
| **ECO-007** | all four | The worked example of the ecosystem guide runs | `MedPipe3D.jl/docs/src/ecosystem.md` | System Testing | `MedPipe3D.jl/docs/make.jl` (`@example` blocks) | Verified in a local build for the MedImages, MedPipe3D and MedEval3D steps; the MedEye3d step is a pasted run, not part of the build |
| **ECO-008** | all four | The end-to-end test runs on the CPU in hosted CI | `MedPipe3D.jl/.github/workflows/CI.yml` (job `ecosystem`) | System Testing | hosted run of the job `ecosystem` | Not verified |

## Refactor Plan (V-Model Architecture Design)

| Source Path | Destination Path | Justification |
| :--- | :--- | :--- |
| `*.py`, `*.jl`, `*.sh` (root) | `test/` or `article/scripts/` | Clean root directory, separate scripts from library core. |
| `val_outputs*/` | `data/validation/` | Centralize transient validation artifacts under `data/`. |
| `viz_options/` | `article/viz_options/` | Group visualization assets with the manuscript. |
| `*.png`, `*.csv` (root) | `article/figures/` or `data/results/` | Move results to artifact folders. |
