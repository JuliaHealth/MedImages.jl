# References and Further Reading

MedImages.jl reads and writes NIfTI and DICOM through ITKIOWrapper.jl, so most of what you see when a file loads comes from the format itself and from ITK's readers. This page collects the sources worth reading when a file does not behave the way you expect, or when you need to know what a header field means before you build on it.

Each entry says what the source covers and when to reach for it. None of them is a MedImages.jl API reference; for that, see the [API Reference](../api.md) and the [Data Structures](../reference/data_structures.md) page.

## The NIfTI-1 format

- **[The NIfTI file format](https://brainder.org/2012/09/23/the-nifti-file-format/)** - a chapter-length walk through the header: the dimensions, the `pixdim` and `xyzt_units` fields, `scl_slope` and `scl_inter`, and the `qform`/`sform` pair that carries the affine. Reach for it when a NIfTI image loads with an origin or spacing you did not expect, since it explains where each of those numbers comes from in the file.
- **[NIfTI-1: the specification and reference files](https://nifti.nimh.nih.gov/nifti-1)** - the official format description and the reference implementation links maintained by the NIfTI group. Reach for it when you need the exact meaning or allowed values of a field, rather than a summary of it.
- **[NIfTI test data](https://nifti.nimh.nih.gov/nifti-1/data)** - the canonical example files the format's authors publish, including images that exercise the `qform` and `sform` conventions. Reach for it when you want a file whose correct interpretation is known, to compare against your own loader.
- **[nifti_clib](https://github.com/NIFTI-Imaging/nifti_clib)** - the reference C library, `nifti1_io.c` and `nifti1_io.h` among it, which is what ITK's NIfTI reader is built on. Reach for it when you want to see exactly how a reader turns a quaternion into an affine, or decides which of `qform` and `sform` wins; the same logic runs underneath `load_image`.
- **[NIfTI images in nibabel](https://nipy.org/nibabel/nifti_images.html)** - how a widely used Python reader presents the same header, with the affine it derives and the fields it exposes. Reach for it when you are checking MedImages.jl against another tool, or debugging a file that another tool wrote.
- **[Image manipulation with nibabel](https://peerherholz.github.io/workshop_weizmann/data/image_manipulation_nibabel.html)** - a hands-on workshop page that loads, slices and reorients NIfTI images step by step. Reach for it when you are new to the format and want to see the header fields change as an image is manipulated, before doing the same in Julia.

## The DICOM standard

- **[DICOM standard, current edition](https://www.dicomstandard.org/current)** - the index to the parts of the standard. Reach for it to find the part that governs a tag or a file feature you are looking at; the two below are the ones most often needed.
- **[PS3.5, Data Structures and Encoding](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/PS3.5.html)** - transfer syntaxes, explicit and implicit VR, byte ordering, and how pixel data is packed. Reach for it when a series fails to load, or when the voxel values that come back look byte-swapped or rescaled.
- **[PS3.3, Information Model](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/PS3.3.html)** - the patient, study, series and image hierarchy, and the spatial tags under it: `ImagePositionPatient`, `ImageOrientationPatient`, `PixelSpacing`, `SliceThickness`. Reach for it when you are rebuilding an image geometry from a series, or wondering which tag holds the number you need.
- **[pydicom: dataset basics](https://pydicom.github.io/pydicom/stable/tutorials/dataset_basics.html)** - how the Python DICOM library exposes a dataset, its elements and their values. Reach for it when you want to dump and inspect the tags of a file before asking MedImages.jl to load it.
- **[dicom2nifti](https://github.com/icometrix/dicom2nifti/tree/main/tests/data)** - a converter with a small test data set that includes awkward series: gantry tilt, mosaics, multiple echoes. Reach for the data when you want a DICOM series that stresses a loader, rather than a clean one that does not.

## Geometry, orientation and resampling

- **[SimpleITK: fundamental concepts](https://simpleitk.readthedocs.io/en/master/fundamentalConcepts.html)** - the image model MedImages.jl follows: an origin, a spacing, a direction matrix, and the mapping between index space and physical space. Start here when you need to reason about what a transform does to an image's geometry.
- **[SimpleITK notebooks: image basics](https://simpleitk.org/SimpleITK-Notebooks/01_Image_Basics.html)** - the same model as runnable Python, covering origin, spacing, direction and the physical points they produce. Reach for it when you want worked examples to check your understanding of the coordinate conventions.
- **[ITK example: change image origin, spacing or direction](https://examples.itk.org/src/filtering/imagegrid/changeimageoriginspacingordirection/documentation)** - the smallest complete program that sets an image's geometry explicitly. Reach for it when you want to see a geometry change in isolation, without a transform wrapped around it.
- **[Coordinate Systems](coordinate_systems.md)** - how MedImages.jl maps array indices to `(x, y, z)`, why the first array dimension is the axial one, and how orientation conversion works. Read it alongside the two SimpleITK pages above when a transform produces an image that looks flipped or transposed.

## Reading and converting between the two formats

- **[ITK's NIfTI reader, `itkNiftiImageIO.cxx`](https://github.com/InsightSoftwareConsortium/ITK/blob/master/Modules/IO/NIFTI/src/itkNiftiImageIO.cxx)** - the class MedImages.jl reaches through ITKIOWrapper.jl when it loads or saves a NIfTI file. Reach for it when you need to know exactly what the reader does with a header, including the units and the `qform`/`sform` precedence, rather than what the specification allows.
- **[dcm2niix](https://github.com/rordenlab/dcm2niix)** - the converter most pipelines use, with notes on how it orders slices, groups series into 4D volumes, and handles the awkward cases. Reach for it when a DICOM series has to become NIfTI before analysis, and when you want to know why a conversion produced the number of volumes it did.
- **[DICOM to NIfTI with pydicom and nibabel](https://gist.github.com/dgobbi/ab71f5128aa43f0d33a41775cb2bcca6)** - a short script that reads a series with pydicom, stacks the slices and writes a NIfTI file with nibabel. Reach for it when you want to see the conversion spelled out, or when you need a reference implementation to compare a suspicious result against.

## The Julia ecosystem

- **[DICOM.jl](https://github.com/JuliaHealth/DICOM.jl)** - a DICOM reader and writer in Julia, without Python or ITK underneath. Reach for it when you want to inspect tags at a lower level than MedImages.jl exposes, or when a load problem looks like it is in the binding rather than in the format.
- **[ITKIOWrapper.jl](https://github.com/JuliaHealth/ITKIOWrapper.jl)** - the wrapper MedImages.jl calls for NIfTI and DICOM input and output. Reach for it when you need to know whether a load or save problem belongs to MedImages.jl or to the layer below it.
- **[Geospatial Data Science with Julia, chapter 5: transforms](https://juliaearth.github.io/geospatial-data-science-with-julia/05-transforms.html)** - affine transforms over gridded arrays, with orientation and spacing handled explicitly. Reach for it when you want the array-and-affine view of an image, which is the same view the coordinate system pages describe for medical data.

## Public data sets

- **[RIDER Lung PET-CT](https://wiki.cancerimagingarchive.net/display/Public/RIDER+Lung+PET-CT)** - repeat CT and PET series of the same patients, in DICOM. Reach for it when you need a realistic multi-series DICOM directory to load, rather than a single clean volume.
- **[SPIE-AAPM-NCI PROSTATEx](https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=23691656)** - prostate MRI in DICOM, with several series per patient. Reach for it when you need more than one series per study, for example to test that a loader picks the series you meant.

## Where to start when a load looks wrong

| What you see | Read first |
| :--- | :--- |
| Voxel values are rescaled, shifted or saturating | PS3.5 for DICOM rescale slope and intercept; the brainder chapter for NIfTI `scl_slope` and `scl_inter` |
| The image is flipped, transposed or rotated relative to another tool | [Coordinate Systems](coordinate_systems.md), then SimpleITK's fundamental concepts |
| The origin or spacing is not the one you set | The brainder chapter for `qform` and `sform`, then `itkNiftiImageIO.cxx` for which one ITK prefers |
| A folder of DICOM files loads as one volume when it should be several | PS3.3 for the series hierarchy, then dcm2niix's notes on grouping slices into volumes |
| A series will not load at all | PS3.5 for the transfer syntax, then ITKIOWrapper.jl to see whether the failure is in the binding |
| The number of slices or volumes does not match the study | dcm2niix's notes on ordering and grouping, and PS3.3 for the tags that record the position of each slice |

Links on this page were checked in December 2026. If one has moved, an issue or a pull request that corrects it is welcome.
