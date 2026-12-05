# test/backend_tests/gpu_backends.jl
# Finds the GPU backends that can run on this machine.
#
# MEDIMAGES_TEST_BACKENDS selects them:
#   "auto" (default)  Metal on Apple Silicon, CUDA when an NVIDIA driver is present
#   "none"            CPU only
#   "metal", "cuda", or "metal,cuda"
#
# Metal.jl and CUDA.jl are weak dependencies of MedImages and are not listed in
# test/Project.toml, so a Linux CPU runner never downloads them. A selected
# backend that is missing from the test environment is added with Pkg.
#
# Include this file at top level, before `using MedImages`:
#   - Adding a GPU package can change the resolved versions of packages that
#     MedImages loads (LLVM.jl, GPUCompiler.jl, Enzyme.jl). If they are already
#     loaded, the GPU package precompiles against one version and runs with
#     another, and fails. So the package is added first and everything is
#     loaded afterwards.
#   - The packages are loaded with `@eval`, and their names only become
#     callable in statements that start after this file returns.
#
# A selected backend whose package reports `functional() == false` (for example
# Metal on a hosted macOS runner without a usable GPU) is skipped with a log
# message. Any other failure to set a selected backend up is kept in
# GPU_BACKEND_SETUP_ERRORS, and the parity testset fails on it.

import Pkg

const GPU_BACKEND_SETUP_ERRORS = Pair{String,String}[]

# (name, package, backend type, device enum member), filled in after loading
const GPU_BACKEND_SPECS = let requested = lowercase(strip(get(ENV, "MEDIMAGES_TEST_BACKENDS", "auto")))
    names = requested == "auto" ? String[] : String.(strip.(split(requested, ",")))
    want_metal = requested == "auto" ? (Sys.isapple() && Sys.ARCH === :aarch64) : ("metal" in names)
    want_cuda = requested == "auto" ? (Sys.which("nvidia-smi") !== nothing) : ("cuda" in names)
    specs = Tuple{String,String,Symbol,Symbol}[]
    want_metal && push!(specs, ("Metal", "Metal", :MetalBackend, :METAL_current_device))
    want_cuda && push!(specs, ("CUDA", "CUDA", :CUDABackend, :CUDA_current_device))
    specs
end

let missing_pkgs = [spec[2] for spec in GPU_BACKEND_SPECS if Base.find_package(spec[2]) === nothing]
    if !isempty(missing_pkgs)
        already_loaded = any(k -> k.name in ("MedImages", "KernelAbstractions", "GPUCompiler"), keys(Base.loaded_modules))
        if already_loaded
            for pkg in missing_pkgs
                push!(GPU_BACKEND_SETUP_ERRORS, pkg => "$pkg.jl is not in the active environment and MedImages is already loaded. Add $pkg.jl before loading MedImages.")
            end
        else
            @info "Adding $(join(missing_pkgs, ", ")) to the test environment"
            try
                Pkg.add(missing_pkgs)
            catch e
                for pkg in missing_pkgs
                    push!(GPU_BACKEND_SETUP_ERRORS, pkg => sprint(showerror, e))
                end
            end
        end
    end
end

using KernelAbstractions
using MedImages
using Adapt

const GPU_BACKENDS = NamedTuple{(:name, :backend, :device),Tuple{String,Any,MedImages.current_device_enum}}[]

function backend_runs(backend)
    x = Adapt.adapt(backend, Float32[1, 2, 3])
    return Array(x .+ 1.0f0) == Float32[2, 3, 4]
end

for (name, pkg, backend_type, device) in GPU_BACKEND_SPECS
    any(p -> first(p) == pkg, GPU_BACKEND_SETUP_ERRORS) && continue
    try
        @eval Main using $(Symbol(pkg))
        mod = Base.invokelatest(getfield, Main, Symbol(pkg))
        if !Base.invokelatest(mod.functional)
            @info "$pkg.jl loaded but $pkg.functional() is false; skipping $name tests"
            continue
        end
        backend = Base.invokelatest(getfield(mod, backend_type))
        if !Base.invokelatest(backend_runs, backend)
            push!(GPU_BACKEND_SETUP_ERRORS, pkg => "$pkg.functional() is true but a one-line broadcast gave a wrong result")
            continue
        end
        push!(GPU_BACKENDS, (name=name, backend=backend, device=getfield(MedImages, device)))
    catch e
        push!(GPU_BACKEND_SETUP_ERRORS, pkg => sprint(showerror, e))
    end
end

for (pkg, msg) in GPU_BACKEND_SETUP_ERRORS
    @error "GPU backend $pkg was selected but could not be set up" error = first(msg, 2000)
end
@info "GPU backends under test: $(isempty(GPU_BACKENDS) ? "none" : join((b.name for b in GPU_BACKENDS), ", "))"
