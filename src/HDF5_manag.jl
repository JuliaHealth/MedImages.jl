using HDF5
using JSON
using Dates
using UUIDs
using .MedImage_data_struct: MedImage

"""
    save_med_image(f::HDF5.File, group_name::String, image::MedImage)

Save a `MedImage` object to an HDF5 group.

Voxel data is stored as a dataset, while all metadata fields are stored as attributes.
Dictionaries (display_data, clinical_data, metadata) are serialized to JSON strings
for attribute compatibility.

# Arguments
- `f::HDF5.File`: Open HDF5 file handle.
- `group_name::String`: Name of the group (e.g., patient or study ID).
- `image::MedImage`: The image object to save.

# Returns
- `String`: The unique dataset name (UUID) generated for this image.

# Notes
- HDF5 is recommended for its speed and efficient handling of large multidimensional arrays.
"""
function save_med_image(f::HDF5.File, group_name::String, dataset_name::String, image::MedImage; compress::Int=0)
    if group_name in keys(f)
        g = f[group_name]
    else
        g = create_group(f, group_name)
    end

    if dataset_name in keys(g)
        delete_object(g, dataset_name)
    end

    # Ensure voxel_data is a standard Array for HDF5 compatibility
    voxel_data_arr = collect(image.voxel_data)
    if compress > 0 && ndims(voxel_data_arr) >= 1
        sz = size(voxel_data_arr)
        chunk_sz = ntuple(i -> min(64, sz[i]), ndims(voxel_data_arr))
        dset = create_dataset(g, dataset_name, datatype(eltype(voxel_data_arr)), dataspace(sz), chunk=chunk_sz, deflate=compress)
        write(dset, voxel_data_arr)
    else
        g[dataset_name] = voxel_data_arr
        dset = g[dataset_name]
    end
    attrs = attributes(dset)
    attrs["origin"] = collect(image.origin)
    attrs["spacing"] = collect(image.spacing)
    attrs["direction"] = collect(image.direction)
    attrs["image_type"] = Int(image.image_type)
    attrs["image_subtype"] = Int(image.image_subtype)
    attrs["date_of_saving"] = string(image.date_of_saving)
    attrs["acquistion_time"] = string(image.acquistion_time)
    attrs["patient_id"] = image.patient_id
    attrs["current_device"] = Int(image.current_device)
    attrs["study_uid"] = image.study_uid
    attrs["patient_uid"] = image.patient_uid
    attrs["series_uid"] = image.series_uid
    attrs["study_description"] = image.study_description
    attrs["legacy_file_name"] = image.legacy_file_name
    attrs["is_contrast_administered"] = image.is_contrast_administered
    attrs["display_data"] = string(JSON.json(image.display_data))
    attrs["clinical_data"] = string(JSON.json(image.clinical_data))
    attrs["metadata"] = string(JSON.json(image.metadata))

    return dataset_name
end

function save_med_image(f::HDF5.File, group_name::String, image::MedImage; compress::Int=0)
    dataset_name = string(UUIDs.uuid4())
    return save_med_image(f, group_name, dataset_name, image; compress=compress)
end

"""
    save_med_image(file_path::String, group_name::String, dataset_name::String, image::MedImage; compress::Int=0)

Convenience method to save a `MedImage` directly to a file path.
"""
function save_med_image(file_path::String, group_name::String, dataset_name::String, image::MedImage; compress::Int=0)
    mode = isfile(file_path) ? "r+" : "w"
    h5open(file_path, mode) do f
        save_med_image(f, group_name, dataset_name, image; compress=compress)
    end
    return dataset_name
end

function save_med_image(file_path::String, group_name::String, image::MedImage; compress::Int=0)
    mode = isfile(file_path) ? "r+" : "w"
    h5open(file_path, mode) do f
        save_med_image(f, group_name, image; compress=compress)
    end
end

"""
    load_med_image(f::HDF5.File, group_name::String, dataset_name::String)

Load a `MedImage` object from an HDF5 group and dataset.

Deserializes internal dictionaries from JSON and restores all spatial metadata
into a standard `MedImage` struct.

# Arguments
- `f::HDF5.File`: Open HDF5 file handle.
- `group_name::String`: Group name where the image is stored.
- `dataset_name::String`: The unique dataset name (UUID or named identifier).

# Returns
- `MedImage`: The reconstructed image object.
"""
function load_med_image(f::HDF5.File, group_name::String, dataset_name::String)
    g = f[group_name]
    dset = g[dataset_name]

    voxel_data = read(dset)
    origin = read_attribute(dset, "origin")
    spacing = read_attribute(dset, "spacing")
    direction = read_attribute(dset, "direction")
    image_type = instances(Image_type)[read_attribute(dset, "image_type")+1]
    image_subtype = instances(Image_subtype)[read_attribute(dset, "image_subtype")+1]
    date_of_saving = DateTime(read_attribute(dset, "date_of_saving"))
    acquistion_time = DateTime(read_attribute(dset, "acquistion_time"))
    patient_id = read_attribute(dset, "patient_id")
    current_device = instances(current_device_enum)[read_attribute(dset, "current_device")+1]
    study_uid = read_attribute(dset, "study_uid")
    patient_uid = read_attribute(dset, "patient_uid")
    series_uid = read_attribute(dset, "series_uid")
    study_description = read_attribute(dset, "study_description")
    legacy_file_name = read_attribute(dset, "legacy_file_name")
    display_data = JSON.parse(read_attribute(dset, "display_data"))
    clinical_data = JSON.parse(read_attribute(dset, "clinical_data"))
    is_contrast_administered = read_attribute(dset, "is_contrast_administered")
    metadata = JSON.parse(read_attribute(dset, "metadata"))

    return MedImage(voxel_data=voxel_data, origin=ensure_tuple(origin), spacing=ensure_tuple(spacing), direction=ensure_tuple(direction), image_type=image_type, image_subtype=image_subtype, date_of_saving=date_of_saving, acquistion_time=acquistion_time, patient_id=patient_id, current_device=current_device, study_uid=study_uid, patient_uid=patient_uid, series_uid=series_uid, study_description=study_description, legacy_file_name=legacy_file_name, display_data=display_data, clinical_data=clinical_data, is_contrast_administered=is_contrast_administered, metadata=metadata)
end

"""
    load_med_image(file_path::String, group_name::String, dataset_name::String)

Convenience method to load a `MedImage` directly from a file path.
"""
function load_med_image(file_path::String, group_name::String, dataset_name::String)
    h5open(file_path, "r") do f
        load_med_image(f, group_name, dataset_name)
    end
end
