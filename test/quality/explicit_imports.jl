using ExplicitImports
using GeometricMachineLearning
using HDF5
using Test

# Each name in an ignore tuple carries its owner in a comment.
# Every name this package reaches in `GeometricOptimizers` is public there; the names below are
# deliberate accesses to non-public names in other upstream packages.
const NON_PUBLIC_IMPORTS = (
    :AbstractExplicitLayer,  # AbstractNeuralNetworks
    :Architecture,           # AbstractNeuralNetworks
    :_compute_loss,          # AbstractNeuralNetworks
    :dim,                    # AbstractNeuralNetworks
    :model,                  # AbstractNeuralNetworks
    :load,                   # NeuralNetworkParameters
    :save                    # NeuralNetworkParameters
)
const NON_PUBLIC_QUALIFIED = (
    :Initializer,                 # AbstractNeuralNetworks
    :dim,                         # AbstractNeuralNetworks
    :zeros,                       # KernelInterface (via KernelAbstractions)
    :jacobian!,                   # ForwardDiff
    :derivative,                  # ForwardDiff
    :gradient,                    # ForwardDiff
    :isconverged,                 # SimpleSolvers
    :JacobianResult,              # DiffResults
    :jacobian,                    # DiffResults
    :value,                       # DiffResults
    Symbol("@deprecate_binding")  # Base
)

const HDF5_EXT_NON_PUBLIC_IMPORTS = (
    :LeftInverseAutoencoderLayer,  # GeometricMachineLearning
)
const HDF5_EXT_NON_PUBLIC_QUALIFIED = (
    :H5DataStore,  # HDF5
)

# `no_implicit_imports` is off while bare `using` statements in the module header remain.
# `update!` is deliberately imported so callers reach `GeometricMachineLearning.update!`
# (checked in `test/quality/exports.jl`).
# `KernelAbstractions.zeros` is owned by `KernelInterface`, which `KernelAbstractions` 0.10 builds
# on and this package does not depend on.
# `test_explicit_imports` on the package also walks loaded extensions, so the extension's
# non-public names are included here too.
test_explicit_imports(GeometricMachineLearning;
    no_implicit_imports = false,
    no_stale_explicit_imports = (; ignore = (:update!,)),
    all_qualified_accesses_via_owners = (; ignore = (:zeros,)),
    all_explicit_imports_are_public = (;
        ignore = (NON_PUBLIC_IMPORTS..., HDF5_EXT_NON_PUBLIC_IMPORTS...)),
    all_qualified_accesses_are_public = (;
        ignore = (NON_PUBLIC_QUALIFIED..., HDF5_EXT_NON_PUBLIC_QUALIFIED...)))

const HDF5_EXT = Base.get_extension(
    GeometricMachineLearning, :GeometricMachineLearningHDF5Ext)
@test HDF5_EXT isa Module

test_explicit_imports(HDF5_EXT;
    all_explicit_imports_are_public = (; ignore = HDF5_EXT_NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = HDF5_EXT_NON_PUBLIC_QUALIFIED))
