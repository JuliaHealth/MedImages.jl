module LesionTracker

using ..MedImage_data_struct: MedImage, Nearest_neighbour_en
using ..Load_and_save: load_mrb
using ..SUV_calc: calculate_suv_statistics
using ..Resample_to_target: resample_to_image
using DataFrames
using LinearAlgebra

export track_lesions_over_time

"""
    track_lesions_over_time(mrb_paths::Vector{String})::DataFrame

Iterates over a list of `.mrb` file paths (representing different time points),
loads the images and segmentation masks, calculates SUV and volume statistics 
for each lesion, and aggregates the results into a DataFrame.
"""
function track_lesions_over_time(mrb_paths::Vector{String})::DataFrame
    df = DataFrame(
        TimePoint = String[],
        LesionName = String[],
        ImageName = String[],
        MeanSUV = Float64[],
        TotalSUV = Float64[],
        Volume_mm3 = Float64[]
    )

    for (tp_idx, path) in enumerate(mrb_paths)
        time_point_name = basename(path)
        
        # Load the mrb file
        # results is a Dict{String, Any} with names mapping to MedImage objects
        mrb_data = load_mrb(path)
        
        images = Dict{String, MedImage}()
        masks = Dict{String, MedImage}()
        
        for (name, img) in mrb_data
            if occursin(r"(?i)seg|lesion|mask", name)
                masks[name] = img
            else
                images[name] = img
            end
        end
        
        # We try to find a PET image to calculate SUV, fallback to first image found
        pet_images = filter(p -> occursin(r"(?i)pet", p.first), images)
        target_image = if !isempty(pet_images)
            first(pet_images).second
        elseif !isempty(images)
            first(images).second
        else
            nothing
        end
        
        target_image_name = if !isempty(pet_images)
            first(pet_images).first
        elseif !isempty(images)
            first(images).first
        else
            ""
        end

        for (mask_name, mask) in masks
            if target_image === nothing
                # Can still calculate volume, but no SUV
                voxel_vol = mask.spacing[1] * mask.spacing[2] * mask.spacing[3]
                mask_bool = mask.voxel_data .!= 0
                volume = sum(mask_bool) * voxel_vol
                
                push!(df, (time_point_name, mask_name, "", 0.0, 0.0, volume))
                continue
            end
            
            # Resample mask to target image space to ensure alignment
            # Using Nearest_neighbour_en for masks
            resampled_mask = resample_to_image(target_image, mask, Nearest_neighbour_en, 0.0)
            
            # Calculate SUV
            try
                stats = calculate_suv_statistics(target_image, resampled_mask)
                
                voxel_vol = target_image.spacing[1] * target_image.spacing[2] * target_image.spacing[3]
                mask_bool = resampled_mask.voxel_data .!= 0
                volume = sum(mask_bool) * voxel_vol
                
                push!(df, (time_point_name, mask_name, target_image_name, stats.mean_suv, stats.total_suv, volume))
            catch e
                println("Failed to calculate SUV for $mask_name in $time_point_name: ", e)
                # Still push the volume
                voxel_vol = target_image.spacing[1] * target_image.spacing[2] * target_image.spacing[3]
                mask_bool = resampled_mask.voxel_data .!= 0
                volume = sum(mask_bool) * voxel_vol
                push!(df, (time_point_name, mask_name, target_image_name, 0.0, 0.0, volume))
            end
        end
    end
    
    return df
end

end # module
