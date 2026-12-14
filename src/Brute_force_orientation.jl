module Brute_force_orientation
using ..Orientation_dicts, ..MedImage_data_struct, ..Load_and_save, ..Spatial_metadata_change

using Interpolations
using Combinatorics
using JLD

export orientation_enum_to_string
export change_image_orientation
export brute_force_find_perm_rev
export brute_force_find_perm_spacing
export establish_orginn_transformation
export brute_force_find_from_sitk_single
export brute_force_find_from_sitk
export get_orientations_vectors

orientation_enum_to_string = Dict(
    # ORIENTATION_RIP=>"RIP",
    # ORIENTATION_LIP=>"LIP",
    # ORIENTATION_RSP=>"RSP",
    # ORIENTATION_LSP=>"LSP",
    # ORIENTATION_RIA=>"RIA",
    # ORIENTATION_LIA=>"LIA",
    # ORIENTATION_RSA=>"RSA",
    # ORIENTATION_LSA=>"LSA",
    # ORIENTATION_IRP=>"IRP",
    # ORIENTATION_ILP=>"ILP",
    # ORIENTATION_SRP=>"SRP",
    # ORIENTATION_SLP=>"SLP",
    # ORIENTATION_IRA=>"IRA",
    # ORIENTATION_ILA=>"ILA",
    # ORIENTATION_SRA=>"SRA",
    # ORIENTATION_SLA=>"SLA",
    MedImage_data_struct.ORIENTATION_RPI => "RPI",
    MedImage_data_struct.ORIENTATION_LPI => "LPI",
    MedImage_data_struct.ORIENTATION_RAI => "RAI",
    MedImage_data_struct.ORIENTATION_LAI => "LAI",
    MedImage_data_struct.ORIENTATION_RPS => "RPS",
    MedImage_data_struct.ORIENTATION_LPS => "LPS",
    MedImage_data_struct.ORIENTATION_RAS => "RAS",
    MedImage_data_struct.ORIENTATION_LAS => "LAS",
    # ORIENTATION_PRI=>"PRI",
    # ORIENTATION_PLI=>"PLI",
    # ORIENTATION_ARI=>"ARI",
    # ORIENTATION_ALI=>"ALI",
    # ORIENTATION_PRS=>"PRS",
    # ORIENTATION_PLS=>"PLS",
    # ORIENTATION_ARS=>"ARS",
    # ORIENTATION_ALS=>"ALS",
    # ORIENTATION_IPR=>"IPR",
    # ORIENTATION_SPR=>"SPR",
    # ORIENTATION_IAR=>"IAR",
    # ORIENTATION_SAR=>"SAR",
    # ORIENTATION_IPL=>"IPL",
    # ORIENTATION_SPL=>"SPL",
    # ORIENTATION_IAL=>"IAL",
    # ORIENTATION_SAL=>"SAL",
    # ORIENTATION_PIR=>"PIR",
    # ORIENTATION_PSR=>"PSR",
    # ORIENTATION_AIR=>"AIR",
    # ORIENTATION_ASR=>"ASR",
    # ORIENTATION_PIL=>"PIL",
    # ORIENTATION_PSL=>"PSL",
    # ORIENTATION_AIL=>"AIL",
    # ORIENTATION_ASL=>"ASL"
)

string_to_orientation_enum = Dict(value => key for (key, value) in orientation_enum_to_string)





function _require_pycall(fn_name::AbstractString)
    error("$fn_name requires PyCall and Python SimpleITK. Load `using PyCall` (with SimpleITK installed) to enable the MedImagesPyCallExt extension.")
end

change_image_orientation(args...) = _require_pycall("change_image_orientation")


"""
force solution get all direction combinetions put it in sitk and try all possible ways to permute and reverse axis to get the same result as sitk then save the result in json or sth and use; do the same with the origin
Additionally in similar manner save all directions in a form of a vector and associate it with 3 letter codes
"""
function brute_force_find_perm_rev(sitk_image1_arr, sitk_image2_arr)
    comb = collect(combinations([1, 2, 3]))
    push!(comb, [])

    perm = collect(permutations([1, 2, 3]))
    perm = filter(x -> x != [1, 2, 3], perm)
    push!(perm, [])
    for p in perm
        for c in comb
            if (length(p) > 0)
                curr = permutedims(sitk_image2_arr, (p[1], p[2], p[3]))
            else
                curr = sitk_image2_arr
            end

            if (length(c) == 1)
                curr = reverse(curr; dims=c[1])
            elseif (length(c) > 1)
                curr = reverse(curr; dims=Tuple(c))
            end
            if (curr == sitk_image1_arr)
                # println("Found")
                # println(p)
                # println(c)
                # Convert vectors to tuples for type consistency
                p_tuple = isempty(p) ? () : Tuple(p)
                c_tuple = isempty(c) ? () : Tuple(c)
                return (p_tuple, c_tuple)
            end

        end
    end
    # Return empty tuples if no match found
    return ((), ())
end


function brute_force_find_perm_spacing(spacing_source, spacing_target)
    comb = collect(combinations([1, 2, 3]))
    push!(comb, [])

    perm = collect(permutations([1, 2, 3]))
    # perm = filter(x -> x != [1,2,3], perm)
    # push!(perm,[])
    for p in perm
        if (length(p) > 0)
            curr = [spacing_source[p[1]], spacing_source[p[2]], spacing_source[p[3]]]
        else
            curr = spacing_source
        end

        # collect: spacing_target may be a Tuple, and a Vector never equals a Tuple
        if (curr == collect(spacing_target))
            # println("Found spacing perm")
            # println(p)
            # println(c)
            # Convert vector to tuple for type consistency
            return Tuple(p)
        end

    end
    # Return identity permutation tuple if no match found
    return (1, 2, 3)
end



establish_orginn_transformation(args...) = _require_pycall("establish_orginn_transformation")
brute_force_find_from_sitk_single(args...) = _require_pycall("brute_force_find_from_sitk_single")
brute_force_find_from_sitk(args...) = _require_pycall("brute_force_find_from_sitk")
get_orientations_vectors(args...) = _require_pycall("get_orientations_vectors")

# path_nifti = "/home/jm/projects_new/MedImage.jl/test_data/volume-0.nii.gz"
# path_nifti = "/home/jm/projects_new/MedImage.jl/test_data/synthethic_small.nii.gz"

# # im=sitk.ReadImage("/home/jm/projects_new/MedImage.jl/test_data/volume-0.nii.gz")
# im=sitk.GetImageFromArray(rand(8,10,16))
# # im.SetSpacing([1.0,2.0,3.0])
# # im.SetOrigin((5.0,7.0,11.0))
# im.SetSpacing([1.06,2.055,3.13])
# im.SetOrigin((1.012,-2.2130,3.041))
# im.SetDirection([-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0])
# sitk.WriteImage(im,"/home/jm/projects_new/MedImage.jl/test_data/synthethic_small.nii.gz")


# oo=get_orientations_vectors(path_nifti)
# oo
# dict_curr=Dict(oo)


# save("/home/jakubmitura/projects/MedImage.jl/test_data/dict_code_to_vector.jld", "dict_code_to_vector", dict_curr)
# loaded_dict = load("/home/jakubmitura/projects/MedImage.jl/test_data/my_dict.jld")

# for el in collect(loaded_dict)
#     println(",$(el)")
# end


# dict_enum_to_number=Dict(
#     ORIENTATION_ASR => (0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
#     ,ORIENTATION_AIL => (0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0)
#     ,ORIENTATION_PSR => (0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
#     ,ORIENTATION_ASL => (0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
#     ,ORIENTATION_RAS => (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)
#     ,ORIENTATION_AIR => (0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0)
#     ,ORIENTATION_LIP => (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0)
#     ,ORIENTATION_LAS => (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)
#     ,ORIENTATION_SPL => (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0)
#     ,ORIENTATION_PLS => (0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
#     ,ORIENTATION_ARI => (0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0)
#     ,ORIENTATION_LPI => (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
#     ,ORIENTATION_RAI => (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0)
#     ,ORIENTATION_IRP => (0.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0)
#     ,ORIENTATION_SRP => (0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
#     ,ORIENTATION_ALI => (0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0)
#     ,ORIENTATION_PRS => (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
#     ,ORIENTATION_RSP => (-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0)
#     ,ORIENTATION_PRI => (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0)
#     ,ORIENTATION_IRA => (0.0, -1.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0)
#     ,ORIENTATION_SLA => (0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0)
#     ,ORIENTATION_IAR => (0.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0)
#     ,ORIENTATION_PIR => (0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0)
#     ,ORIENTATION_ILP => (0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0)
#     ,ORIENTATION_ALS => (0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
#     ,ORIENTATION_PIL => (0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0)
#     ,ORIENTATION_PSL => (0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
#     ,ORIENTATION_RSA => (-1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0)
#     ,ORIENTATION_IPR => (0.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0)
#     ,ORIENTATION_RIP => (-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0)
#     ,ORIENTATION_LAI => (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0)
#     ,ORIENTATION_PLI => (0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0)
#     ,ORIENTATION_LSA => (1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0)
#     ,ORIENTATION_SPR => (0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0)
#     ,ORIENTATION_IAL => (0.0, 0.0, 1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0)
#     ,ORIENTATION_SAL => (0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0)
#     ,ORIENTATION_ARS => (0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
#     ,ORIENTATION_LPS => (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
#     ,ORIENTATION_LSP => (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0)
#     ,ORIENTATION_RIA => (-1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0)
#     ,ORIENTATION_ILA => (0.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0)
#     ,ORIENTATION_SRA => (0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0)
#     ,ORIENTATION_RPS => (-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
#     ,ORIENTATION_SAR => (0.0, 0.0, -1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0)
#     ,ORIENTATION_RPI => (-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
#     ,ORIENTATION_LIA => (1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0)
#     ,ORIENTATION_IPL => (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0)
#     ,ORIENTATION_SLP => (0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
# )

# all_res=brute_force_find_from_sitk(path_nifti)
# dict_curr=Dict(all_res)
# for el in collect(dict_curr)
#     println(",$(el)")
# end


# save("/home/jakubmitura/projects/MedImage.jl/test_data/my_dict.jld", "my_dict", dict_curr)
# # krowa now create a dictionary that will map orientation vector of numbers into orientation enum
end
