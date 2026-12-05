# test/phantom.jl
# Synthetic test volumes, generated at test time so the suite needs no image
# file from the repository. Included into module TestHelpers.
#
# Two volumes are written with SimpleITK (the reference implementation the
# tests compare against):
#
#   CT phantom       64 x 56 x 24 voxels, spacing (0.75, 0.75, 2.5) mm,
#                    direction diag(1, -1, -1), non-zero origin. It mirrors the
#                    properties of the clinical CT `test_data/volume-0.nii.gz`
#                    that the transforms react to: anisotropic spacing, flipped
#                    y and z axes, and -3024 HU outside the reconstruction
#                    circle, so the eight corner voxels are -3024.
#   synthetic small  32^3 voxels, unit spacing, identity direction, origin 0,
#                    values in [0, 1). Same geometry as the historical
#                    `test_data/synthethic_small.nii.gz`.
#
# Both are deterministic (no random number generator) and asymmetric along
# every axis, so a wrong flip or axis permutation changes the voxel array.

const CT_PHANTOM_SIZE = (64, 56, 24)
const CT_PHANTOM_SPACING = (0.75, 0.75, 2.5)
const CT_PHANTOM_ORIGIN = (-23.5, 20.25, 12.0)
const CT_PHANTOM_DIRECTION = (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0)
const CT_PHANTOM_BACKGROUND = -3024.0f0

const SYNTHETIC_SMALL_SIZE = (32, 32, 32)

"""
    ct_phantom_array() -> Array{Float32,3}

Voxel array of the CT phantom in (x, y, z) order.
"""
function ct_phantom_array()
    nx, ny, nz = CT_PHANTOM_SIZE
    arr = fill(CT_PHANTOM_BACKGROUND, nx, ny, nz)
    cx, cy = (nx + 1) / 2, (ny + 1) / 2
    for z in 1:nz, y in 1:ny, x in 1:nx
        # Reconstruction circle: voxels outside it keep the padding value.
        ((x - cx) / (nx / 2))^2 + ((y - cy) / (ny / 2))^2 > 1 && continue
        value = -1000.0f0                                   # air
        # Body: an ellipse shifted towards +x and -y, wider at higher z.
        bx = (x - (cx + 3)) / (20 + 0.25 * z)
        by = (y - (cy - 2)) / (17 + 0.15 * z)
        if bx^2 + by^2 <= 1
            value = 40.0f0 + 2.0f0 * z + 0.5f0 * x          # soft tissue with a ramp
            # Low-density block ("lung") in the -x, -y part of the body
            if 16 <= x <= 27 && 14 <= y <= 27 && 4 <= z <= 15
                value = -750.0f0 + 3.0f0 * y
            end
            # Dense sphere ("bone") in the +x, +y part
            if (x - 42)^2 + (y - 38)^2 + (2.0 * (z - 9))^2 <= 36
                value = 900.0f0
            end
            # Small bright marker close to the first slice
            if 30 <= x <= 33 && 20 <= y <= 22 && z <= 2
                value = 1300.0f0
            end
            value += 15.0f0 * Float32(sin(0.9 * x + 0.37 * y + 1.3 * z))
        end
        arr[x, y, z] = value
    end
    return arr
end

"""
    synthetic_small_array() -> Array{Float32,3}

Voxel array of the 32^3 volume: hash noise in [0, 1).
"""
function synthetic_small_array()
    nx, ny, nz = SYNTHETIC_SMALL_SIZE
    arr = Array{Float32}(undef, nx, ny, nz)
    for z in 1:nz, y in 1:ny, x in 1:nx
        h = sin(12.9898 * x + 78.233 * y + 37.719 * z) * 43758.5453
        arr[x, y, z] = Float32(h - floor(h))
    end
    return arr
end

function write_nifti_with_sitk(arr::Array{Float32,3}, path::String; origin, spacing, direction)
    sitk = pyimport("SimpleITK")
    np = pyimport("numpy")
    # SimpleITK takes numpy arrays in (z, y, x) order
    image = sitk.GetImageFromArray(np.array(permutedims(arr, (3, 2, 1)), dtype=np.float32))
    image.SetOrigin(origin)
    image.SetSpacing(spacing)
    image.SetDirection(direction)
    sitk.WriteImage(image, path)
    return path
end

"""
    write_ct_phantom(path) -> path

Write the CT phantom to `path` (a `.nii.gz` file).
"""
write_ct_phantom(path::String) = write_nifti_with_sitk(ct_phantom_array(), path;
    origin=CT_PHANTOM_ORIGIN, spacing=CT_PHANTOM_SPACING, direction=CT_PHANTOM_DIRECTION)

"""
    write_synthetic_small(path) -> path

Write the 32^3 synthetic volume to `path` (a `.nii.gz` file).
"""
write_synthetic_small(path::String) = write_nifti_with_sitk(synthetic_small_array(), path;
    origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0),
    direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
