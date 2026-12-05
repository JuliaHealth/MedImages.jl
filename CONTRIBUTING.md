# Contributing Guidelines

Thanks for taking the time to contribute to MedImages.jl! ❤️

We appreciate your interest in improving this project. Before you start contributing, please take a moment to review the following guidelines.


## Reporting Issues

First off, we assume that you have read the available [documentation](https://juliahealth.org/MedImages.jl/dev).

Before you report an issue, it is best to search for existing [issues](https://github.com/JuliaHealth/MedImages.jl/issues) that might help you. In case you have found a suitable issue and still need clarification, you can write your question in this issue.

If you then still feel the need to report an issue, we recommend the following:

- Open an [issue](https://github.com/JuliaHealth/MedImages.jl/issues/new).
- Provide as much context as you can about what you're running into.
- Provide project and platform versions, depending on what seems relevant.

We will then take care of the issue as soon as possible.


## How to Contribute

- **Implement Code Changes**: Introduce your modifications, ensuring adherence to the [Julia Blue Style Guidelines](https://github.com/invenia/BlueStyle). For new features, include informative comments, docstrings, and consider enriching the documentation with relevant examples.

- **Validate Changes with Tests**: Execute existing tests to verify the compatibility of your alterations with the current functionality. If applicable, incorporate additional tests to validate your new contributions.

- **Undergo Code Review**: Subject your code to review by maintainers, who will provide feedback and may request further adjustments before merging.


## Running the Tests

Run the suite from the repository root. CI runs it on Julia 1.10 and 1.11.

```bash
python -m pip install SimpleITK numpy
PYTHON=$(which python) julia --project=. -e 'using Pkg; Pkg.build("PyCall"); Pkg.test()'
```

Most tests compare a MedImages.jl result with the result of SimpleITK, a Python library, called through PyCall.jl. `Pkg.build("PyCall")` points PyCall at the Python named in `PYTHON`; run it once, and again when that Python changes. Without SimpleITK the comparisons are skipped and reported as "Broken" in the test summary. Set `MEDIMAGES_TEST_REQUIRE_SITK=true` to get an error at start-up in that case.

`test/phantom.jl` generates the two input volumes at start-up and writes them to a temporary directory:

- a synthetic CT volume (a phantom) of 64 x 56 x 24 voxels with anisotropic spacing, flipped y and z axes and a background of -3024, the input of the transform tests;
- a 32 x 32 x 32 volume with unit spacing, the input of the orientation search and the second image of the `resample_to_image` tests.

The one image the default run reads from the repository is the DICOM series in `test_data/ScalarVolume_0`, which a plain `git clone` contains. No test input comes from Git LFS.

On an Apple M5 Pro the suite takes 2 minutes 56 seconds on the CPU once the dependencies are precompiled; 1 minute 53 seconds of that is the gradient testset.

Environment variables that change what runs:

| Variable | Values | Effect |
| :--- | :--- | :--- |
| `MEDIMAGES_TEST_BACKENDS` | `auto` (default), `none`, `metal`, `cuda`, `metal,cuda` | GPU backends for `test/backend_tests/test_backend_parity.jl`, which runs each transform on the CPU and on a GPU and compares the results. `auto` selects Metal on Apple Silicon and CUDA when `nvidia-smi` is on the path, and neither elsewhere. The suite adds Metal.jl or CUDA.jl to the test environment when a selected one is missing. `none` runs on the CPU only. |
| `MEDIMAGES_TEST_FULL_RES` | `true`, `false` (default) | Use a clinical CT scan, `test_data/volume-0.nii.gz` (512 x 512 x 75 voxels), in place of the phantom. The run stops with an error when the file is missing. |
| `MEDIMAGES_TEST_REQUIRE_SITK` | `true`, `false` (default) | Stop with an error when SimpleITK cannot be imported. CI sets it. |
| `SKIP_DIFFERENTIABILITY` | `true`, `false` (default) | Skip `test/differentiability_tests/test_gradients.jl`, the Zygote gradient tests. They are the slowest testset. |

### Full-resolution run

Only `MEDIMAGES_TEST_FULL_RES=true` needs `test_data/volume-0.nii.gz`. The file is not tracked on `main` (`*.nii.gz` is in `.gitignore`). It is a Git LFS object on the `fix/test-suite-complete` branch, so fetching it needs `git-lfs`:

```bash
git fetch https://github.com/JuliaHealth/MedImages.jl fix/test-suite-complete
git show FETCH_HEAD:test_data/volume-0.nii.gz | git lfs smudge > test_data/volume-0.nii.gz
shasum -a 256 test_data/volume-0.nii.gz
```

Expected output of the last command:

```
47dc2312b925a69d270521ae7d0aa9d68aa6f8cb95b6be523bd7ab2855810f35  test_data/volume-0.nii.gz
```

The tests work on a copy in the temporary directory, because some functions under test write to the path they are given.


## Before You Open a Pull Request

Run the tests. A test that fails must not be marked `@test_broken` or wrapped in `try`/`catch` to make the run pass. Find out whether the code or the expectation is wrong and fix that one.

Formatting follows `.JuliaFormatter.toml` (Blue style), which JuliaFormatter.jl reads. Format the files you change. Do not reformat the whole code base in a pull request that changes behaviour.


## License

By contributing to MedImages.jl, you agree that your contributions will be licensed under the [Apache License 2.0](https://github.com/JuliaHealth/MedImages.jl/blob/main/LICENSE).

Thank you for contributing to MedImages.jl! 🌟
