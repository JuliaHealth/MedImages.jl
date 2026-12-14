module MedImagesPyCallExt

# Loaded automatically when both MedImages and PyCall are loaded.
# Provides SimpleITK-backed brute-force orientation utilities without requiring
# PyCall or Python SimpleITK in the core MedImages package dependencies.

using MedImages
using PyCall
using Combinatorics

using MedImages.MedImage_data_struct: Orientation_code
using MedImages.Load_and_save: load_image
using MedImages.Spatial_metadata_change: change_orientation_main
import MedImages.Brute_force_orientation:
    orientation_enum_to_string,
    brute_force_find_perm_rev,
    brute_force_find_perm_spacing,
    change_image_orientation,
    establish_orginn_transformation,
    brute_force_find_from_sitk_single,
    brute_force_find_from_sitk,
    get_orientations_vectors

function change_image_orientation(path_nifti, orientation)
    sitk = pyimport("SimpleITK")

    # Read the image
    image = sitk.ReadImage(path_nifti)

    # Create a DICOMOrientImageFilter
    orient_filter = sitk.DICOMOrientImageFilter()

    # Convert the orientation enum to a string if needed
    orientation_str = orientation isa String ? orientation : orientation_enum_to_string[orientation]

    # Set the desired orientation (ensure it's a string)
    orient_filter.SetDesiredCoordinateOrientation(orientation_str)

    # Apply the filter to the image
    oriented_image = orient_filter.Execute(image)

    # Write the oriented image back to the file
    sitk.WriteImage(oriented_image, path_nifti)
    return oriented_image
end

function establish_orginn_transformation(medim, sitk_image2, new_orientation, perm_main, reverse_axes, spacing_transforms)
    sizz = size(medim.voxel_data)
    origin1 = medim.origin
    origin2 = sitk_image2.GetOrigin()
    spacing1 = medim.spacing
    spacing2 = sitk_image2.GetSpacing()

    res_list = []

    # spac_axis, sizz_axis, prim_origin_axis, op_sign
    spac_axises = [1, 2, 3]
    sizz_axises = [3, 2, 1]
    prim_origin_axises = [3, 2, 1]
    op_signs = [0, 1, -1]

    for sp in spac_axises
        for sz in sizz_axises
            for po in prim_origin_axises
                for op in op_signs
                    push!(res_list, [sp, sz, po, op])
                end
            end
        end
    end
    res_list_fin = []
    for i in res_list, j in res_list, k in res_list
        push!(res_list_fin, [i, j, k])
    end

    for res in res_list_fin
        reorient_operation = (perm_main, reverse_axes, res, spacing_transforms)
        re_im = change_orientation_main(medim, new_orientation, reorient_operation)

        if isapprox(collect(re_im.origin), collect(origin2); atol=0.1)
            res_tuple = (Tuple(res[1]), Tuple(res[2]), Tuple(res[3]))
            return res_tuple
        end
    end

    return ((1, 1, 1, 0), (1, 1, 1, 0), (1, 1, 1, 0))
end

function brute_force_find_from_sitk_single(path_nifti, or_enum_1::Orientation_code, or_enum_2::Orientation_code)
    sitk = pyimport("SimpleITK")
    or_enum_1_str = orientation_enum_to_string[or_enum_1]
    or_enum_2_str = orientation_enum_to_string[or_enum_2]
    sitk_image1 = change_image_orientation(path_nifti, or_enum_1_str)
    sitk_image2 = change_image_orientation(path_nifti, or_enum_2_str)

    sitk_image1_arr = sitk.GetArrayFromImage(sitk_image1)
    sitk_image2_arr = sitk.GetArrayFromImage(sitk_image2)

    sitk_image1_arr = permutedims(sitk_image1_arr, (3, 2, 1))
    sitk_image2_arr = permutedims(sitk_image2_arr, (3, 2, 1))

    # Find what permutation of axis and reversing is needed to get the same result as in sitk
    p, c = brute_force_find_perm_rev(sitk_image1_arr, sitk_image2_arr)

    p_spac = brute_force_find_perm_spacing(collect(sitk_image1.GetSpacing()), collect(sitk_image2.GetSpacing()))
    path_nifti_temp = path_nifti * "_temp.nii.gz"
    sitk.WriteImage(sitk_image1, path_nifti_temp)
    med_im = load_image(path_nifti_temp, "CT")

    # Get transformation for origin
    origin_perm = establish_orginn_transformation(med_im, sitk_image2, or_enum_2, p, c, p_spac)
    return ((or_enum_1, or_enum_2), (p, c, origin_perm, p_spac))
end

function brute_force_find_from_sitk(path_nifti)
    opts = []
    for value_out in collect(instances(Orientation_code))
        for value_in in collect(instances(Orientation_code))
            push!(opts, (value_out, value_in))
        end
    end

    return map(el -> brute_force_find_from_sitk_single(path_nifti, el[1], el[2]), opts)
end

function get_orientations_vectors(path_nifti)
    opts = []

    for orientation in collect(instances(Orientation_code))
        push!(opts, (orientation, change_image_orientation(path_nifti, orientation_enum_to_string[orientation]).GetDirection()))
    end
    return opts
end

end # module MedImagesPyCallExt
