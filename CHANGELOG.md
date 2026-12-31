# Changelog

All notable changes to GeometricMachineLearning.jl are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (pre-1.0, so a minor bump is a
breaking release).

> [!NOTE]
> Entries for 0.1.0 through 0.4.8 were reconstructed from git history, the release tags and the
> merged pull requests, not written at the time. They are accurate about *what* changed and are
> deliberately coarser about detail than the 0.5.0 and later sections below, which were written
> alongside the work. Where a release removed exported names the list is given; where it is a
> reconstruction of intent, it says so.

## [Unreleased]

### Changed

- **Allocation assertions across the test suite read through shared `min_allocated` and
  `n_independent` helpers in `test/helpers/allocations.jl`.** `min_allocated(f, args...; kw...)`
  warms the call once and takes the minimum of 5 readings (or a positional `n`) behind a function
  barrier, and `n_independent(a, b; tolerance = 4096)` compares two figures under an inclusive
  tolerance. All allocation checks in `test/layers/bilinear_and_low_rank_stiefel.jl`,
  `test/layers/multi_head_attention_allocation.jl`, `test/optimizers/optimization_step.jl` (with
  fresh per-reading parameter and optimizer copies for stateful `optimization_step!` calls) and
  `test/parametric.jl` (with unit tests for `min_allocated` and `n_independent`) use the shared
  helpers, leaving no `@allocated` or `@allocations` call in `test/` outside
  `test/helpers/allocations.jl`. Known issue K48 stays open. No source files change.

- **`train!` passes the 1-based epoch index to `GeometricOptimizers.optimization_step!` on every
  minibatch of an epoch, so `DecayingStatic` and `AdamOptimizerWithDecay(n_epochs)` advance once per
  epoch rather than once per minibatch.** A subsequent `train!` call on the same optimizer resumes
  the schedule from `GeometricOptimizers.epoch_number(opt) + 1`. Under `DecayingStatic` and
  `AdamOptimizerWithDecay(n_epochs)`, the step size stays constant across all minibatches of an
  epoch and reaches `η₂` at epoch `n_epochs`, while `opt.state.iterations` and Adam's bias
  correction continue to count minibatch steps. Trained results change under `DecayingStatic` and
  `AdamOptimizerWithDecay` whenever there is more than one minibatch per epoch, because the
  schedule holds its step size across the minibatches of each epoch rather than decaying per
  minibatch. `[compat]` bumps `GeometricOptimizers` to `"0.10.4"`, which provides `epoch_number`
  and the optional `epoch` argument on `optimization_step!`. `docs/src/optimizers/optimizer.md`
  describes the per-epoch schedule under `train!`. This closes known issue **K45**, which is removed
  from `KNOWN_ISSUES.md`.

### Fixed

- **`docs/src/tutorials/symplectic_autoencoder.md` passes `n_epochs` instead of
  `integrator_train_epochs` to `AdamOptimizerWithDecay` for the autoencoder, and the GPU tutorials
  record the provenance of their six committed `.h5` weight files without retraining them.**
  `docs/src/tutorials/symplectic_autoencoder.md` and
  `docs/src/tutorials/volume_preserving_transformer_rigid_body.md` record that their committed
  weights (`sae_parameters.h5`, `integrator_parameters.h5`, `integrator_parameters_psd.h5`,
  `transformer_rigid_body_nn_vpff.h5`, `transformer_rigid_body_nn_vpt.h5` and
  `transformer_rigid_body_nn_st.h5`) come from the `GeometricOptimizers < 0.10.4` per-minibatch
  `AdamOptimizerWithDecay` schedule (converted from `.jld2` without retraining).
- **`scripts/reproduction/volume_preserving_feedforward/rigid_body.jl` passes the state vector
  `ic.q` to `GeometricProblems.RigidBody.odeproblem`.** `numerical_solution` passed the named
  tuple `ic`, which `odeproblem` rejects as a state vector of length 1; the script now runs end to
  end in smoke mode (#447).

## [0.10.3] — 2026-12-21

### Added

- **Eighteen `claim:<id>` testsets test the claims of Formal's registry on the package's layers.**
  Each testset asserts the claim's statement on the package's own output, and, where the claim
  has a hypothesis that can fail, on an input that violates it, for which the statement fails.
  A claim with no such hypothesis is checked on a second, distinct input. The testsets are:
  - the gradient layers, in `test/layers/gradient_layer_tests.jl`:
    `claim:sae:upper-gradient-layer-symplectic` and `claim:sae:lower-gradient-layer-symplectic`;
  - the cotangent lift and the composition of symplectic immersions, in
    `test/layers/inverse_layers.jl`: `claim:sae:cotangent-lift-symplectic`,
    `claim:sae:cotangent-lift-left-inverse`, `claim:sae:cotangent-lift-inverse-poisson`,
    `claim:sae:cotangent-lift-inverse-transpose` and `claim:sae:symplectic-immersion-comp`;
  - the autoencoder, in `test/architectures/symplectic_autoencoder_tests.jl`:
    `claim:sae:decoder-symplectic-immersion` and `claim:sae:encoder-poisson-submersion`;
  - the reduced system of `build_v_reduced` and `build_f_reduced`, in
    `test/reduced_system/reference_shift_and_vjp.jl`: `claim:sae:reduced-hamiltonian-field`,
    `claim:sae:reduced-left-inverse` and `claim:sae:reduced-reproduces`;
  - the Cayley transform `tensor_cayley`, in `test/kernels/cayley.jl`:
    `claim:vpt:cayley-orthogonal`;
  - the volume-preserving attention, in `test/layers/volume_preserving_attention.jl`:
    `claim:vpt:layer` and `claim:vpt:invariant`;
  - the symplectic attention, in `test/layers/symplectic_attention.jl`:
    `claim:stn:gradient-global`, `claim:stn:gradient-rowwise` and `claim:stn:shears`.

  The testsets of the gradient layers, the cotangent lift and the composition, the autoencoder and
  the reduced system run in `Rational{BigInt}` and compare with `==`. `tensor_cayley` and
  `VolumePreservingAttention` take an `isbits` element type, so their testsets run in
  `Rational{Int64}`, whose arithmetic raises an `OverflowError` rather than round. The softmax of
  the symplectic attention takes `exp`, so its testsets run in `BigFloat`, within `8 * eps(T)` and
  `4096 * eps(T)`. No source file changes.

### Changed

- **Standardised ExplicitImports quality tests in `test/quality/explicit_imports.jl`.** Moved
  the ExplicitImports checks out of `test/quality/aqua.jl` into their own `quality`-group test
  file, running all enabled checks (including `all_explicit_imports_are_public` and
  `all_qualified_accesses_are_public` with owner-annotated ignore lists, with
  `no_implicit_imports = false` on the main package) through `test_explicit_imports`, and added
  direct `test_explicit_imports` checks for the `GeometricMachineLearningHDF5Ext` extension.

## [0.10.2] — 2026-12-19

### Changed

- **The package allows AbstractNeuralNetworks 0.11.** `AbstractNeuralNetworks = "0.10"` becomes
  `"0.10, 0.11"`. The breaking change of 0.11 adds `input_dimension` and `output_dimension`
  methods for a `Chain`; this package imports both functions and calls them on single layers
  only, and defines no method of them for a `Chain`, so its code does not change. A package that
  needs AbstractNeuralNetworks 0.11 can now resolve together with this package and
  ReducedComplexityModeling 0.6.2, the first ReducedComplexityModeling release that admits 0.11.

- **Removed the temporary `JULIA_PKG_SERVER: ""` workaround from `.github/workflows/Latex.yml`.**
  The package-server registry lag that required bypassing it is resolved, matching `CI.yml`.

## [0.10.1] — 2026-11-25

### Added

- **`BiorthogonalPSDLayer` and `TransposeBiorthogonalPSDLayer`: a symplectic lift with a biorthogonal pair, and `LeftInverseSymplecticAutoencoder(...; biorthogonal = true)` (#390).** The lift applies `Φ` to `q` and `Ψ` to `p` with `ΨᵀΦ = I`, in place of one Stiefel matrix for both, as the biorthogonal weights of Otto, Macchio and Rowley (2023) and Friedl et al. (2026); its symplectic inverse applies `Ψᵀ` to `q` and `Φᵀ` to `p`. The pair is the layer's one weight, a `GeometricOptimizers.BiorthogonalManifold` that stores `[Φ Ψ]`, and the manifold optimizers of GeometricOptimizers train it on the manifold of biorthogonal pairs; the layers invert no matrix. A new layer is the point `(U, U)`, with `U` the matrix that a `PSDLayer` drawn from the same generator applies, its Stiefel weight or, when the latent dimension equals the ambient one, the transpose of it, so it starts as that `PSDLayer`. `parameterlength` is the dimension `2Nn - n²` of the manifold of biorthogonal pairs. With `biorthogonal = true` every lift of the left-inverse SAE is a `BiorthogonalPSDLayer`, and the encoder is still an exact left inverse of the decoder. `LeftInverseSymplecticAutoencoder` gains a third type parameter, `:Stiefel` (the default) or `:Biorthogonal`. A biorthogonal left-inverse SAE saves and loads with `save` and `load(NeuralNetwork, path, arch)`, and `LatentVectorFieldLoss` takes it as it takes the Stiefel one; `test/integration/hdf5_support.jl` and `test/loss/latent_vector_field_loss.jl` check both at a point of the manifold where `Φ ≠ Ψ`, the latter also the parameter gradient of the lift against a central difference. The new documentation page *Biorthogonal PSD-Like Layers* describes the layers and links to the page *The Biorthogonal Manifold* of GeometricOptimizers (JuliaGNI/GeometricOptimizers.jl#187) for the symplecticity of the lift, the homogeneous space `GL(N)/GL(N - n)` and the optimizers on it, and says that `Adam`'s step on this manifold depends on the global section, where `GradientMethod`'s and `MomentumMethod`'s do not. `[compat]` takes `GeometricOptimizers = "0.10.1"`, the first release with `BiorthogonalManifold`.

- **`ReducedHamiltonianLoss` and `LatentVectorFieldLoss` are tested on an Apple GPU.** The new
  `test/devices/metal_losses.jl`, in the `metal` group, evaluates both losses on `MtlArray`s in
  `Float32`, with scalar indexing off. It compares each value with the host value within the
  round-off of the central differences, `20 eps(Float32)^(2/3)`, and checks that every leaf of the
  parameter gradient is an `MtlArray{Float32}`. `test/devices/jlarray_losses.jl` checks the same on a
  `JLArray`, which has no Metal kernels.

### Changed

- **With `λ = 0`, `ReducedHamiltonianLoss` and `LatentVectorFieldLoss` skip the central differences
  of the gradient and vector-field term.** The Hamiltonian is not evaluated for that term, so the
  loss costs only its other terms. Where that term is finite, the value of the loss is unchanged.

- **The central differences of `ReducedHamiltonianLoss` and `LatentVectorFieldLoss` evaluate the
  decoder twice, on all `2n` shifted copies of the batch at once.** Before, they evaluated it `4n`
  times, once per direction and sign, on the batch. On the host, with a `SymplecticAutoencoder` and
  `B` latent points, the parameter gradient of `ReducedHamiltonianLoss` allocates 2–10 % less and
  takes 15–45 % less time than at `0a3740f4` at `(2N, 2n, B) = (20, 4, 50)` and `(100, 10, 200)`; the other figures
  change by less than 10 %. A single decoder call now holds `2n` times the batch, so the peak memory
  of the value without a gradient grows with `n`.

- **`LeftInverseSymplecticAutoencoder` has a third type parameter, `:Stiefel` or `:Biorthogonal`
  (#390).** The undocumented positional constructor
  `LeftInverseSymplecticAutoencoder{Init, AT}(full_dim, reduced_dim, n_blocks, n_layers,
  n_ambient_layers, sympnet_upscale, activation)` is gone; it now takes the third parameter too.
  The keyword constructor `LeftInverseSymplecticAutoencoder(full_dim, reduced_dim; kwargs...)`, and
  every `isa` test and method on `LeftInverseSymplecticAutoencoder{Init, AT}`, work as before.

### Fixed

- **`load(NeuralNetwork, path, arch)` for a `LeftInverseSymplecticAutoencoder` rejects a file saved from another architecture (#390).** It compares the file's parameter tree with the one `arch` builds, the layers, the names of each layer's parameters and the type and size of each parameter, and raises an `ArgumentError` that names the first layer or parameter that differs and says to load the file with the architecture it was saved with. Without the check, a file read with an architecture of other lift sizes, such as a biorthogonal network read with a Stiefel architecture or the reverse, loads and fails only at the first call, with a bare `DimensionMismatch`. The check draws no number from the global random generator.

The next three are defects of the 0.10.0 code, found by review of pull request #390.

- **`solve!(::NeuralNetwork{<:PODArch}, input)` checks the shape of `input` before it writes a
  weight.** An `input` without `full_dim` rows throws an `ArgumentError` and leaves the network
  unchanged. Before, `solve!` did not check the row count, and a wrong one could overwrite the
  weights of the encoder and the decoder.

- **`ReducedHamiltonianLoss` and `LatentVectorFieldLoss` refuse a step `h` that the data cannot
  represent.** An `h` that rounds to 0 or `Inf` in the element type of the data, such as `h = 1e-50`
  with `Float32` data, raises an `ArgumentError` when the loss is evaluated, at every `λ`. Before, a
  step that rounds to 0 made the loss `NaN`.

- **Both losses work on device arrays.** The central-difference shift is built on the device of the
  latent points; it was a host `Vector`, which raised `Scalar indexing is disallowed` on a `JLArray`.
  `LatentVectorFieldLoss` copies its reference state to the device of the input; it raised `Illegal
  conversion of a JLArray to a Ptr`. `test/devices/jlarray_losses.jl` covers both on a `JLArray`.

## [0.10.0] — 2026-11-24

### Breaking Changes

- **KernelAbstractions 0.10.** `[compat]` takes `KernelAbstractions = "0.10.5"` and no 0.9 release,
  together with `AbstractNeuralNetworks = "0.10"` and `GeometricOptimizers = "0.10"`, their first
  releases on KernelAbstractions 0.10, and `NNlib = "0.9.52"`, the first NNlib release that admits
  KernelAbstractions 0.10, so the Downgrade resolve cannot reach a lower one. An environment that holds KernelAbstractions 0.9 does not
  resolve this version. On 0.10 the `CPU()` backend is PoCL, which compiles every kernel to SPIR-V.
  For a caller:
  - `GPU` is no longer exported. KernelAbstractions 0.10 deprecates `GPU` as an alias of `Backend`,
    the supertype of `CPU`, so `CPU() isa GPU` is `true`, and AbstractNeuralNetworks 0.10 no longer
    exports it. Test for a device backend with `!(backend isa CPU)`. `CPU` stays exported.
  - `CPU(; static = true)` does not exist on 0.10: `CPU()` takes no keyword.
  - The kernels of this package (`tensor_cayley`, `tensor_tensor_mul` and its two transposed
    products, `tensor_mat_skew_sym_assign` and its pullback) compile for a host array too, so their
    element type must be `isbits`. A `BigFloat` tensor, which went through them on 0.9, raises a
    `GPUCompiler.InvalidIRError` when the kernel compiles. The `BigFloat` reference of
    `test/kernels/cayley.jl` is a host solve and does not reach a kernel.
  - The kernel-backed operations of the structured matrices of GeometricOptimizers 0.10 refuse an
    element type that is not `isbits` with an `ArgumentError`; its CHANGELOG lists them.

- **The internal model layer `WeightTiedAutoencoderLayer` is renamed `LeftInverseAutoencoderLayer`,
  with no deprecated binding.** It was not exported. Code that names
  `GeometricMachineLearning.WeightTiedAutoencoderLayer` uses the new name. The exported
  `WeightTiedSymplecticAutoencoder` remains as a deprecated binding of
  `LeftInverseSymplecticAutoencoder` and takes the same keywords (see *Changed*).

### Changed

- **The test environment takes the GPU stack of KernelAbstractions 0.10.** `test/Project.toml` has
  `JLArrays = "0.5"`, `Metal = "1.12"` and `GPUArraysCore = "0.2.1"`, the first releases that accept
  KernelAbstractions 0.10. JLArrays 0.5 refuses to hand a `JLArray` to LAPACK, as a device array
  does, so `test/helpers/jlarray_cholesky.jl` gives the stand-in device the Cholesky factorization
  that a real device has from its vendor library; the `JLArray` training tests of a `StiefelLayer`
  chain and of a `SymplecticAutoencoder` build their global section through it. A `JLArray`
  broadcast is a compiled kernel too, so the device rows of `test/layers/positional_encoding.jl`
  compare with the host within `8 eps(T)` rather than exactly. `KernelAbstractions.zeros` is owned
  by `KernelInterface` on 0.10, so `test/quality/aqua.jl` exempts that one qualified access from
  the owner check.

- **The tests are split into the groups `core`, `layers`, `architectures`, `reducedsystem`,
  `training` and `slow`.** `test/ci-groups.toml` lists them, and `Pkg.test()` with no arguments
  runs all of them (and `metal` on Apple silicon). No CI.yml job runs the `metal` group; the jobs of
  `Metal.yml` run it and are required checks. `.github/workflows/CI.yml`, `codecov.yml` and the git
  hooks in `.githooks/` follow the Harness template, which reads the group file and checks the
  group files.

- **ParallelTestRunner runs the test files, each in a worker process, and each CI matrix entry
  runs all its groups in one job.** `test/runtests.jl` is the parallel form of the Harness convention: one table `TESTS` of
  group, label and path, with the 111 files and labels of the serial form. `test/Project.toml`
  takes `ParallelTestRunner = "2.10"` in place of `SafeTestsets`. The five files under
  `test/quality/` other than `doctests.jl` (Aqua, JET, the exports, the reachability guard and the
  `@ref` check of `docs/make.jl`) leave `core` for a new group `quality`.
  `test/ci-groups.toml` sets `split = false`, so the required checks are the five of a repository
  without groups and the two jobs of `Metal.yml`, and `once = ["quality"]`, so a pull request and
  a push run `quality` on Ubuntu with Julia 1 only. `Pkg.test()` with no arguments runs every
  group of `groups` and, on Apple silicon, `metal` after them, its files one at a time;
  `Pkg.test(; test_args = ["quality"])` runs one group, and an argument that starts with `--`,
  such as `--jobs=4`, goes to the runner. `test/quality/reachability.jl` counts a path of `TESTS`
  as reached, with its own `include` closure.

- **The Buildkite pipeline `.buildkite/pipeline.yml` is removed.** It was never used. Its CUDA step
  passed `test_args: "--quickfail"`, which names no test group, so it would have run no test.

- **The headers of `.github/workflows/Metal.yml` and `Scripts.yml` name the command that installs
  `CI.yml`.** They pointed to an installer script that does not exist, and to the directories of a
  local checkout. The header of `Scripts.yml` also says why its job is not a required check:
  `test/ci-groups.toml` does not name the file. It named a `ci-protection.sh` that does not exist.
  The workflows themselves are unchanged.

- **The documentation links resolve against the GeometricOptimizers 0.10.1 manual.**
  `docs/inventories/GeometricOptimizers.toml` is the deployed inventory of v0.10.1, where it was
  v0.9.2. The `InterLinks` root in `docs/make.jl` is the v0.10.1 manual, where it was `stable/`,
  and the regeneration command names v0.10.1 for both the inventory and the root, so a later
  release of GeometricOptimizers does not move a link. 0.10.1 splits the API page into sub-pages
  and moves each docstring anchor from `api/` to its sub-page: the 32 links of this manual to ten
  docstrings, among them `StiefelManifold`, `SymmetricMatrix` and `TrainingOptimizer`, go to
  `api/manifolds/`, `api/special_matrices/`, `api/optimizers/` and `api/optimizer_methods/`. The
  docstrings of `unit_matrix` and of `rand` on a manifold type print their backend argument as
  `KernelInterface.Backend`, where 0.9.2 printed `KernelAbstractions.Backend`. No page of this
  manual links to either anchor, or to an entry that 0.10.1 removes.

- **`WeightTiedSymplecticAutoencoder` is renamed `LeftInverseSymplecticAutoencoder`, after what it guarantees and not how it is built.** Its encoder is an exact left inverse of its decoder, `encoder(nn)(decoder(nn)(ξ)) ≈ ξ` to floating-point round-off for every value of the parameters, because the encoder applies the analytic inverses of the decoder's layers with the decoder's weights. `LeftInverseSymplecticAutoencoder` is exported, and `WeightTiedSymplecticAutoencoder`, the name 0.9.0 exported, remains as an exported deprecated binding (`Base.@deprecate_binding`) that is the same type. Under `--depwarn=yes` a qualified use (`GeometricMachineLearning.WeightTiedSymplecticAutoencoder`) and an explicit import (`using GeometricMachineLearning: WeightTiedSymplecticAutoencoder`) warn; an unqualified use after a plain `using GeometricMachineLearning` does not, even under `--depwarn=error`. The deprecated name will be removed in a later breaking release. The source file is `src/architectures/left_inverse_symplectic_autoencoder.jl` and the test file, which also tests the deprecated name, is `test/architectures/left_inverse_symplectic_autoencoder.jl`; the internal model layer is `LeftInverseAutoencoderLayer` (was `WeightTiedAutoencoderLayer`), and the documentation calls the architecture a left-inverse SAE.

- **The `[compat]` lower bounds of `Project.toml` and `test/Project.toml` are the versions the CI Downgrade job resolves when it resolves both projects together at Julia 1.12.** Each old bound named a version that no resolution at the floors reaches:
  - `ChainRulesCore` 1 → 1.25.1, because `GeometricOptimizers` 0.9.2 requires it;
  - `KernelAbstractions` 0.9 → 0.9.38, because `GeometricOptimizers` 0.9.2 requires it; the move to KernelAbstractions 0.10 under Breaking Changes then raises it to 0.10.5;
  - `NeuralNetworkParameters` 0.5 → 0.5.3, because `GeometricOptimizers` 0.9.2 requires it;
  - `NNlib` "0.8, 0.9" → 0.9.30, the version the resolution reaches: 0.9.30 is the first release whose `ForwardDiff` weak-dependency bound admits `ForwardDiff` 1, and 0.8.21, the last 0.8 release, requires `GPUArraysCore` 0.1 where `AbstractNeuralNetworks` 0.9.2 requires 0.2; the move to KernelAbstractions 0.10 then raises it to 0.9.52;
  - `Zygote` 0.7 → 0.7.5, the first 0.7 release that admits `ForwardDiff` 1;
  - `ProgressMeter` 1 → 1.5, the first release whose `Progress` takes the `enabled` keyword that `train!` passes;
  - in `test/Project.toml`, `GeometricIntegrators` 0.18.2 → 0.18.6 and `GeometricProblems` "0.8, 0.9" → 0.9.1, the first releases that admit `GeometricBase` 0.15;
  - in `test/Project.toml`, `FiniteDifferences` 0.12 → 0.12.31, because the `FiniteDifferences` extension of `DifferentiationInterface` requires it;
  - in `test/Project.toml`, `HDF5` "0.16, 0.17" → 0.17, because `AbstractNeuralNetworks` 0.9.2, `NeuralNetworkParameters` 0.5.3 and `GeometricSolutions` 0.6.8 require it for their `HDF5` extensions;
  - in `test/Project.toml`, `Aqua` 0.8 → 0.8.18. At 0.8.0 the Downgrade job failed two Aqua checks: the piracy check reads the field `mt` of `Core.TypeName`, which Julia 1.12 does not have, and the persistent-tasks check resolves its subprocess's environment anew, so it gets newer versions than the tests load. 0.8.14 fixes the first and 0.8.17 the second; 0.8.18 also passes where the manifest lists a weak dependency that is not installed, which made 0.8.17 fail in the Downgrade jobs of other packages with the same `LogExpFunctions` 0.3.29. The Aqua testset passes at the floors with 0.8.18.

- **`test/Project.toml` gives `Documenter` and `JET` a `[compat]` entry.** Without one the downgrade resolution takes their oldest release. `Documenter` = "1" is the bound `GeometricProblems` 0.9.1 sets, and 1.0 has `doctest` and `DocMeta.setdocmeta!`, which `test/quality/doctests.jl` calls. `JET` = "0.10.1, 0.11, 0.12, 0.13" starts at 0.10.1: JET 0.10.0, the release the Julia 1.12 resolution reaches, raises `unhandled LimitedAccuracy` in 18 of the 34 assertions of `test/quality/jet.jl`, and 0.10.1 is the bound that `ReducedComplexityModeling` 0.6.0 sets for the same error.

### Added

- **`ReducedHamiltonianLoss` fits a decoder to states and to the gradient of the reduced Hamiltonian.** For latent points ``z`` with targets ``x^*`` and ``g^*``, the loss is ``\lVert\Psi^\mathrm{dec}(z)-x^*\rVert/\lVert x^*\rVert + \lambda\lVert\nabla_z(H\circ\Psi^\mathrm{dec})(z)-g^*\rVert/(\sqrt{B}\,s)``, for a Hamiltonian `H` on the full space that the user supplies as a function of a matrix of states. The norms are taken over the batch of ``B`` latent points, and ``s`` is the keyword `gradient_scale` (default `1`). The gradient term is the root-mean-square error of the gradient over the batch in a scale fixed when the loss is built, so it is continuous in ``g^*``, also at ``g^* = 0``, and a minibatch and the whole data set give values of the same size; the root-mean-square of ``g^*`` over the data set, ``\lVert g^*\rVert/\sqrt{N_\mathrm{data}}`` for ``N_\mathrm{data}`` latent points, makes it a relative error over the data set. For a symplectic decoder the second term is the reduced vector field up to ``\mathbb{J}``, so it fits the reduced vector field at the sampled points, which a fit of the states alone does not control. The gradient in ``z`` is taken by central differences, so the parameter gradient needs no nested automatic differentiation; the step `h` defaults to `cbrt(eps(T))` for the element type `T` of the data. The loss has the element type of the data, and it accepts matrices and the 3-tensors of a `DataLoader` built from an input and an output matrix. The constructor raises an `ArgumentError` for a weight `λ` that is negative or not finite and for a step `h` or a `gradient_scale` that is not positive or not finite, and the loss raises one for an output whose number of rows is not that of ``x^*`` and ``g^*`` together. `test/loss/reduced_hamiltonian_loss.jl` checks, in `Float32` and `Float64`, the central differences against Zygote at the default step, that a given step reaches them (their error falls by four when the step halves), that a decoder has a loss of the size of the difference error on its own targets, that with `λ = 0` the loss is the relative error of the states and that `λ` weighs only the gradient term, the value against the formula with the gradient taken by Zygote, that the loss for ``g^* = \sigma\mathbb{1}`` tends to the loss for ``g^* = 0`` as ``\sigma \to 0``, that the batch `[z z]` has the loss of `z`, that `gradient_scale` divides the gradient term and nothing else, that the 3-tensor method gives the loss of the matrices, and that one `train!` step gives a finite loss of the network's element type and moves every parameter. It also checks the Zygote gradient with respect to the parameters against a central difference in a random direction, and each guard with its message.
- **`LatentVectorFieldLoss` trains a symplectic autoencoder on states and on the full vector field there.** For states ``x`` with the vector field ``X_H(x)`` of a Hamiltonian `H` that the user supplies as a function of a matrix of states, and ``\xi=\Psi^\mathrm{enc}(x)``, the loss is ``\lVert\Psi^\mathrm{dec}(\xi)-x\rVert/\lVert x\rVert + \lambda\lVert\mathbb{J}_{2n}\nabla_\xi(H\circ\Psi^\mathrm{dec})(\xi)-\nabla\Psi^\mathrm{enc}(x)X_H(x)\rVert/(\sqrt{B}\,s)``, with the norms over the batch of ``B`` states and ``s`` the keyword `vector_field_scale` (default `1`): the reduced vector field is compared in the latent space with the full one pushed forward by the encoder, so encoder and decoder are trained on the dynamics without latent targets. As for `ReducedHamiltonianLoss`, the vector-field term is the root-mean-square error over the batch in a scale fixed when the loss is built, so it is continuous in ``X_H``, also where ``X_H`` vanishes. With `reconstruction = false` the reconstruction term is left out. With `energy = true` the loss also has the root-mean-square error of the energy differences ``(H\circ\Psi^\mathrm{dec})(\xi)-(H\circ\Psi^\mathrm{dec})(\xi_\mathrm{ref})`` against ``H(x)-H(x_\mathrm{ref})``, divided by `energy_scale` (default `1`), for the keyword `reference_state` ``x_\mathrm{ref}`` and its encoding ``\xi_\mathrm{ref}``; the term does not depend on the additive constant of ``H``, as in the normalisation of Offen and Ober-Blöbaum (Chaos 32, 013122, 2022, doi:10.1063/5.0065913). Both derivatives are central differences with the step `h`, which defaults to `cbrt(eps(T))` for the element type `T` of the data, so the parameter gradient needs no nested automatic differentiation; the central differences in ``\xi`` are those of `ReducedHamiltonianLoss`. The loss is built from a `SymplecticAutoencoder`, a `PSDArch` or a `LeftInverseSymplecticAutoencoder`, which fixes the number of layers of the encoder and of the decoder; for a `LeftInverseSymplecticAutoencoder`, whose encoder and decoder share one parameter tree, the decoder takes the tree and the encoder the reversed tree, as in the network's forward pass. The loss has the element type of the data, and accepts matrices and the 3-tensors of a `DataLoader` built from an input and an output matrix. The constructor raises an `ArgumentError` for another symplectic architecture, a weight `λ` that is negative or not finite, a step `h`, a `vector_field_scale` or an `energy_scale` that is not positive or not finite, `energy = true` without a `reference_state`, and a `reference_state` that is not finite or not of the full dimension; the loss raises one for an output of another size than the input, a network with another number of layers than the architecture, and an encoder that does not give its latent dimension. `test/loss/latent_vector_field_loss.jl` checks, in `Float32` and `Float64` and on a `SymplecticAutoencoder` and a `LeftInverseSymplecticAutoencoder`, the value against the formula with the derivatives taken by Zygote for each combination of `reconstruction` and `energy` (with `@inferred`), that a given step reaches the central differences (the error falls by four when the step halves) and that the default step is `cbrt(eps(T))`, that the loss for ``X_H = \sigma\mathbb{1}`` tends to the loss for ``X_H = 0`` as ``\sigma \to 0``, that the batch `[x x]` has the loss of `x`, that a constant added to `H` leaves the loss unchanged, that `λ`, `vector_field_scale` and `energy_scale` each weigh their own term and nothing else, that the 3-tensor method gives the loss of the matrices, and that one `train!` step gives a finite loss of the network's element type and moves every parameter. It also checks, on both architectures, the Zygote gradient with respect to the parameters against a central difference in a random direction, and it checks each guard with its message, the layer-count guard and the latent-dimension guard also for left-inverse networks. The docstring example, a proper symplectic decomposition on a state in the range of its decoder, whose loss vanishes up to the error of the central differences, is also in `test/integration/docstrings/losses.jl`.
- **`CompositeMethod` and `FactoredStiefelAdam` of GeometricOptimizers are re-exported**, beside `Adam` and the other methods. `using GeometricMachineLearning` alone now builds `TrainingOptimizer(nn.params; algorithm = CompositeMethod(; manifold = FactoredStiefelAdam(), array = Adam()))`, which trains the Stiefel leaves of a network on the manifold and its other leaves with `Adam`. Both names are the objects of GeometricOptimizers, so a caller who loads both packages has one binding of each.
- **The documentation states what the particle frontends are symmetric under, and cites their sources.** The page on permutation-symmetric particle layers defines the permutation matrix and the relabelling ``P_σ`` (with the convention of the `perm` that `CanonicalSortLayer` returns), the latent action ``R_σ``, permutation-symmetric and permutation-invariant encoders, permutation-symmetric decoders and reconstruction modulo relabelling, and says why `SymmetricSymplecticAutoencoder` is called symmetric and not invariant. It cites Deep Sets for relabelling, Janossy pooling and learned canonicalization for sorting, Janossy pooling for the pairwise (order-two) shears, Lancaster for the Helmert matrices and Slot Attention for the term slot. The symplectic autoencoder page describes `LeftInverseSymplecticAutoencoder` and cites the constrained autoencoders of Otto, Macchio and Rowley, whose encoder is also a left inverse of the decoder. No code changes.
- **`EquivariantSymplecticAutoencoder`, `ParticlePSDLayer` and `TransposeParticlePSDLayer` make a symplectic autoencoder for `M` particles whose encoder and decoder are permutation-equivariant (#385).** `ParticlePSDLayer(M, d_in, d_out)` is the cotangent lift `(q_i, p_i) ↦ (Φ q_i, Φ p_i)` of `I_M ⊗ Φ`, with one `Φ ∈ St(d_in, d_out)` shared by all particles, and `TransposeParticlePSDLayer(M, d_out, d_in)` applies `Φᵀ` with the same parameters; `inverse_layer` maps one to the other. `EquivariantSymplecticAutoencoder(M, d, d_latent; n_blocks = 2, n_layers = 3, n_ambient_layers = 2, pairwise_upscale = 3, activation = tanh, init_q = true)` has a latent space of `M` latent particles in `ℝ^d_latent`; its decoder alternates `n_layers` pairwise shears (`PairwiseSymplecticLayerQ`/`PairwiseSymplecticLayerP`) with a `ParticlePSDLayer` from `d_latent` up to `d` and ends with `n_ambient_layers` pairwise shears at `d`, and its encoder applies the exact inverses in reverse order with one shared parameter tree, as `LeftInverseSymplecticAutoencoder` does. Every layer commutes with a relabelling of the particles, so `encoder(nn)` maps a relabelled state to the same relabelling of the latent particles, `decoder(nn)` maps a relabelled latent state to the relabelled state, `encoder(nn) ∘ decoder(nn)` is the identity and the decoder is symplectic. `SymmetricSymplecticAutoencoder` with `frontend = :pairwise` is equivariant only in its frontend. The networks take vectors and matrices in the flattened particle layout and `(q, p)` pairs of particle arrays of size `(d, M)` or `(d, M, B)`, and a `(q, p)` input gives a `(q, p)` output in the same layout.
- **`StandardAutoencoder` is an autoencoder without structure.** Its encoder and its decoder are feedforward networks of `Dense` layers: `n_encoder_layers` (resp. `n_decoder_layers`) layers with activation at the hidden width `width`, then an affine output layer. Nothing makes the decoder symplectic, and neither dimension has to be even. It is the unstructured counterpart of `SymplecticAutoencoder`, for comparing the two at a similar number of parameters. `encoder` and `decoder` split it as they split any `AutoEncoder`, and it saves and loads with `save` and `load(NeuralNetwork, path, arch)`. The constructor raises an `ArgumentError` for `reduced_dim < 1`, `full_dim < reduced_dim`, `width < 1` and `n_encoder_layers` or `n_decoder_layers` below 1. `test/architectures/standard_autoencoder.jl` checks, in `Float32` and `Float64`, each guard, the split (also for `full_dim == reduced_dim` and `(1, 1)`), the parameter count, the layers that the default keywords and a non-default `activation` build (the output layer of each part is affine), that one `train!` step moves every parameter and gives a finite loss, and that the decoder is not symplectic at a random point; `test/architectures/forward_inference.jl` checks that its forward pass infers, and `test/integration/hdf5_support.jl` checks the save/load round trip.
- **`PODArch` implements proper orthogonal decomposition.** It is an `AutoEncoder` whose encoder and decoder are each one `StiefelLayer` holding the same basis `V`, and `solve!` sets `V` to the leading left singular vectors of the snapshot matrix, as `solve!` does for `PSDArch`. It accepts a matrix, a 3-tensor or a `DataLoader` of regular data, either an array or `(q, p)`; the methods for the last three are shared with `PSDArch`. The constructor raises an `ArgumentError` for `reduced_dim < 1` and `full_dim <= reduced_dim`, and `solve!` raises one for a snapshot matrix with fewer columns than `reduced_dim`. `test/architectures/pod.jl` checks each guard, and, in `Float32` and `Float64`, that the error equals the norm of the discarded singular values relative to the norm of the snapshot matrix, that the encoder and the decoder hold the same basis, that the 3-tensor, `DataLoader` and `(q, p)` `DataLoader` methods give the basis and the error of the matrix method, that `encoder` and `decoder` compose to the network, and that the error never exceeds the `PSDArch` error. For two uncoupled oscillators (`GeometricProblems.CoupledHarmonicOscillator` with `k = 0`) it checks that POD keeps `[e₁ e₄]` where PSD keeps `[e₁ e₃]`; the docstring has the same example as a doctest. `test/architectures/forward_inference.jl` checks that its forward pass infers.
### Fixed

- **`load(NeuralNetwork, path, arch)` reads a `LeftInverseSymplecticAutoencoder`.** It raised the `ArgumentError` of `Chain(arch)`, which this architecture refuses: its model is one `LeftInverseAutoencoderLayer`, whose encoder and decoder share one parameter tree. The new HDF5 extension `GeometricMachineLearningHDF5Ext` rebuilds that layer around the parameters read back, for a file and for an open store, with and without a prototype parameter set. HDF5 is a weak dependency of the package (`HDF5 = "0.17"`), and `test/Project.toml` takes its bound from there. `test/integration/hdf5_support.jl` checks, in `Float32` and `Float64`, that a saved network loads with its model layer, its parameters, its element type, its encoder and its decoder, from a file and from an open store, and that a file whose leaf types no package registered loads against a prototype.

- **`PSDArch(N, N)` raises an `ArgumentError`.** The constructor accepted `full_dim == reduced_dim`, and `NeuralNetwork` then failed with `ArgumentError: step cannot be zero`; the two `PSDLayer`s of such a network would not compose to the identity either. It also accepted `reduced_dim = 0`. The guards of the constructor are `ArgumentError`s with a message, where they were `@assert`s: `reduced_dim >= 1`, `full_dim > reduced_dim`, and both dimensions even. `solve!` on a `PSDArch` network raises an `ArgumentError` where the cotangent lift `[q p]` of the snapshot matrix, with two columns per snapshot, has fewer than `reduced_dim ÷ 2` columns; it raised a `BoundsError`. `test/architectures/psd_architecture_tests.jl` checks each guard.

- **`SymplecticAttentionQ` and `SymplecticAttentionP` with `symmetric = true` are symplectic with `VectorSoftmax`.** The shear increment was `2 A X σ(XᵀAX)`, which is the gradient of the attention potential only when `σ(XᵀAX)` is symmetric. `MatrixSoftmax`, the default, gives a symmetric matrix, so it was correct; the column-wise `VectorSoftmax` does not, and with it the Jacobian of the layer was not symplectic (`JᵀΩJ − Ω` is of order one at the default initialisation). The increment is now `A X (σ + σᵀ)`, the gradient for both activations. With `MatrixSoftmax` the output is unchanged up to round-off. With `VectorSoftmax` and `symmetric = true` a trained model keeps its parameters but gives different outputs. `InverseSymplecticAttentionQ` and `InverseSymplecticAttentionP` use the same formula, so they still invert the layer. The `symmetric = false` layers were already correct and are unchanged. The symplectic attention documentation page carries the corrected formula.

- **Four statements of the documentation say what the code computes.** The docstring of `VolumePreservingFeedForwardLayer` prints `x + σ(Lx + b)` and `x + σ(Ux + b)`, with the input that the layers add, and the volume-preserving transformer page prints `z + σ(Lz + b)` for the same layer; they printed `σ(Lx + b)`, `σ(Ux + b)` and `σ(Lz + b)`. The minimisation problem of the proper orthogonal decomposition prints the projection `ψ_i⟨u_j, ψ_i⟩`; it printed `ψ_i⟨u_j, u_i⟩`. The data loader page says in both places that a minibatch samples without replacement. No code changes.

- **The two transformer tutorials say what their figures show and name no winner.** `symplectic_transformer.md` and `linear_symplectic_transformer.md` said which network outperforms which, on one draw of the initial conditions and of the parameters. The text states what is plotted and under which conditions, and the chapter summary lists the comparisons without a result. The symplectic page calls its network the symplectic transformer in the captions, where it said linear symplectic transformer. `docs/src/optimizers/optimizer.md` passes `n_epochs` to `AdamOptimizerWithDecay`, as its `train!` line does; known issue K45 records what the horizon counts.

- **The references of `README.md` and `docs/src/GeometricMachineLearning.bib` match their records.** The README cites the published volume-preserving transformer paper (ESAIM: Proceedings and Surveys 81, 2025, doi:10.1051/proc/202581123) where it cited the arXiv preprint *Structure-Preserving Transformers for Learning Parametrized Hamiltonian Systems*, and links the two arXiv identifiers. The bibliography drops the uncited entry `brantner2023structure`, gives `brantner2025volume` its DOI, and gives `Brantner:2023` and `brantner2023symplectic` the capitalisation of their arXiv titles. No code changes.

- **A sandboxed `Pkg.test` on an Apple-silicon Mac with no Metal cache built outside the sandbox reaches the tests, and the `metal` group records its device skip.** Metal.jl 1.11.1 ran its precompile workload where the device list is empty, as in a sandbox, and stopped with `BoundsError: attempt to access 0-element Vector{Metal.MTL.MTLDevice} at index [1]`. Metal is a test dependency, and `Pkg.test` precompiles the whole test environment first, so a run of any group failed before the first test. Metal.jl 1.12, which `test/Project.toml` requires, runs the workload only where a device exists (JuliaGPU/Metal.jl#1000). This closes known issue K4, which leaves `KNOWN_ISSUES.md`.

- **The batch-scaling allocation checks of `test/layers/bilinear_and_low_rank_stiefel.jl` take the minimum of five `@allocated` readings per batch size.** A single reading of a warm call can carry an extra allocation that the call does not make — about 100 KB of small objects, in one of several thousand readings on Julia 1.13.4, with no garbage collection in the reading — and one such reading failed a check of `n_independent` at random. Its source is not found. The minimum is the steady value of the call: in the context of the test file it equals the single reading of a steady state for each of the 13 measured expressions, on Julia 1.12.7. The tolerance stays 4096 B, and every check stays. Known issue K48 records the extra allocation, whose source is open.

- **The step "Metal is functional" of `.github/workflows/Metal.yml` loads Metal at the bound of `test/Project.toml`, `1.12`.** It installed `"1.10 - 1"`, so its probe could load a Metal release that the tests do not, and a functional probe did not show that the tests can run. No code changes.

- **`README.md` no longer lists the caches among what this package re-exports from GeometricOptimizers.** No cache type is imported or exported here; the methods, the manifold types, the global sections and the retractions are. No code changes.

## [0.9.0] — 2026-10-31

### Removed (breaking)

- **`PoissonTensor` is removed, with its `GPUArraysCore` extension and the `[weakdeps]` and `[extensions]` entries of `Project.toml` that declared it.** A site that needs the canonical Poisson tensor builds the dense matrix `[zeros(n, n) I; -I zeros(n, n)]` of `n2 × n2`, with `n = n2 ÷ 2`; a site that used the 2-form `𝕁(v₁, v₂)` writes `v₁.q' * v₂.p - v₁.p' * v₂.q` instead, because a `Matrix` is not callable on one argument.

- **The seven trajectory methods are `integrate`'s, not `Base.iterate`'s: `GeometricMachineLearning` exports `integrate` and no longer exports `iterate`.** They are methods of `GeometricBase.integrate`, so `GeometricIntegrators.integrate` is the same function object and a file that loads both packages resolves one verb rather than two. Migrate `iterate(nn, ics; n_points = 100)` to `integrate(nn, ics; n_points = 100)`.

- **`update!` and `solve!` are no longer exported; both keep their binding here.** `update!` is `GeometricOptimizers.update!`, on which this package defines no method, and `solve!` is the verb a caller takes from `GeometricOptimizers` or from `SimpleSolvers`; the `solve!(::NeuralNetwork{<:PSDArch}, …)` methods this package defines on it stay. Migrate `using GeometricMachineLearning; solve!(nn, dl)` to `using GeometricMachineLearning, GeometricOptimizers` (or `using GeometricMachineLearning: solve!`), and reach `update!` the same way.

- **The three `HRedSys` constructors require the `integrator` keyword, and the positional one defaults `parameters` to `NullParameters()`.** No constructor picks an integrator for the caller, so a call that names neither raises `UndefKeywordError(:integrator)`. Migrate `HRedSys(N, n, encoder, decoder, v, f, h, timespan, timestep, ics)` to `HRedSys(N, n, encoder, decoder, v, f, h, timespan, timestep, ics; integrator = ImplicitMidpoint())`.

- **`InteractiveUtils` and `TimerOutputs` leave `[deps]` and `[compat]`.** Neither is imported by `src/`. A script that names one declares it in its own project.

- **The Hamiltonian and the Lagrangian neural networks move to two new packages, and SymbolicNeuralNetworks and Symbolics leave `[deps]` and `[compat]`.** [HamiltonianNeuralNetworks.jl](https://github.com/JuliaGML/HamiltonianNeuralNetworks.jl) takes `HamiltonianArchitecture`, `StandardHamiltonianArchitecture`, `GeneralizedHamiltonianArchitecture`, `HNNLoss`, `SymplecticEulerLoss` and `SymbolicPullback(::HamiltonianArchitecture)`, with their tests, the architecture page and the tutorial of the Hamiltonian neural network, and the scripts `hnn_pendulum.jl`, `hnn_pendulum_simulation.jl` and `symplectic_euler_loss_modified_hamiltonian.jl`. [LagrangianNeuralNetworks.jl](https://github.com/JuliaGML/LagrangianNeuralNetworks.jl) takes `LagrangianNeuralNetwork`, `LNNLoss` and `VariationalMidpointLoss`, with their tests, the architecture page of the Lagrangian neural network and the script `lnn_pendulum.jl`. GeometricMachineLearning no longer defines or exports these names, nor re-exports `SymbolicPullback`, and `scripts/utilities/plots.jl` and `scripts/utilities/data_problem.jl`, which only those scripts included, go with them, as do `∇H`, `dH` and `get_data_set` of `scripts/utilities/pendulum.jl`, which only `hnn_pendulum.jl` and `hnn_pendulum_simulation.jl` called. Migrate code that uses these names to `using GeometricMachineLearning, HamiltonianNeuralNetworks` or `using GeometricMachineLearning, LagrangianNeuralNetworks`; `DataLoader`, `Batch` and `train!` stay here. Known issues C7 and K15 are in HamiltonianNeuralNetworks.jl now; C20, a missing Knet.jl example of the Hamiltonian neural network, and K21, the field name `act` of `LagrangianNeuralNetwork`, leave this package's `KNOWN_ISSUES.md` because the code they describe leaves it; neither new package records them yet. Where another entry of this section names these types, losses or `SymbolicPullback`, that part describes code that ships in the two new packages, not in GeometricMachineLearning, and the `SymbolicNeuralNetworks` bound of the `[compat]` entry below does not apply.

- **`NetworkLoss(::TransformerIntegrator, prediction_window)` is gone; the default loss is `NetworkLoss(nn.architecture, batch)`.** `train!`'s default is now the two-argument `NetworkLoss(arch, batch)`, so a transformer's prediction window comes from the `Batch` it trains on instead of from the architecture. The old method took `prediction_window = 1`, which against `Batch`'s default `seq_length` was a conflict; `NetworkLoss(transformer, Batch(seq, pred))` replaces it, and `NetworkLoss(transformer, n::Integer)` is a `MethodError`. Migrate `NetworkLoss(transformer)` and `NetworkLoss(transformer, n)` to `NetworkLoss(transformer, batch)` or `TransformerLoss(batch)`.

- **`train!`'s `pullback` keyword is gone.** `loss` takes a `NetworkLoss` or an `AbstractPullback`, and a `NetworkLoss` is trained through a `ZygotePullback`. Migrate `train!(nn, o, dl, batch, n; loss = HNNLoss(arch), pullback = SymbolicPullback(arch))` to `train!(nn, o, dl, batch, n; loss = SymbolicPullback(arch))`. `train!` builds the pullback once per call, not once per step.

- **`_processing`, `_get_contents` and `_get_params` are gone**, together with `_only_set`. `ZygotePullback`'s `back(Δ)` returns a `NetworkParameters` directly, as `SymbolicPullback`'s does, so a caller no longer unwraps it. Migrate `pb(ps, model, data)[2](1) |> _processing` to `pb(ps, model, data)[2](1)`.

- **`Optimizer`, the callable optimizers and their aliases are gone; training uses GeometricOptimizers' `TrainingOptimizer`.** `TrainingOptimizer`, re-exported by GeometricMachineLearning from GeometricOptimizers 0.9, is built on the parameters of a network: `TrainingOptimizer(nn.params; algorithm = Adam(), linesearch = default_step_size(algorithm), retraction = Cayley())`. Migrate `Optimizer(method, nn; step_size = η, retraction = cayley)` to `TrainingOptimizer(nn.params; algorithm = method, linesearch = η, retraction = Cayley())`, and `Optimizer(nn; AdamOptimizerWithDecay(n, T)...)` to `TrainingOptimizer(nn.params; AdamOptimizerWithDecay(n)...)`. The `n` of `AdamOptimizerWithDecay` counts optimization steps, one per minibatch. One cache and one state now cover the whole parameter set; 0.8 had one per layer. `Optimizer` is no longer exported by GeometricMachineLearning, so with both packages loaded, `Optimizer` is GeometricOptimizers' solver.

- **`train!` replaces the four callable methods of `Optimizer`.** `train!(nn, opt, dl, batch, n_epochs; loss, show_progress = true)` replaces `(o::Optimizer)(nn, dl, batch, n_epochs[, loss, pullback])` and `optimize_for_one_epoch!`, which is removed from the exports. Migrate `o(nn, dl, batch, n, loss; kw...)` to `train!(nn, o, dl, batch, n; loss, kw...)`. `loss` is a `NetworkLoss` or an `AbstractPullback`, and a `NetworkLoss` is trained through a `ZygotePullback`: a Hamiltonian network trains with `loss = SymbolicPullback(arch)`. The sixth positional `AbstractPullback` that 0.8 allowed is gone, and so is the `pullback` keyword — pass the pullback as `loss`. Without `loss`, a `TransformerIntegrator` with a `Batch{:Transformer}` trains on `TransformerLoss(batch)`, a `NeuralNetworkIntegrator` with a `Batch{:FeedForward}` on `FeedForwardLoss()`, and an autoencoder with a `Batch{:FeedForward}` on `AutoEncoderLoss()`; any other combination raises an `ArgumentError` that asks for `loss`. The `λY` argument and the per-call `GlobalSection` are gone: `opt` holds the sections, moments and iteration number, so a second `train!` call with the same `opt` resumes the first, and `train!` draws no random numbers beyond the minibatch shuffle. `n_epochs < 1` raises an `ArgumentError` before any step. The loss history has the element type of the loss value, so a `Float64` network on `Float32` data gives a `Vector{Float64}`.

- **A hand-written loop steps with `GeometricOptimizers.optimization_step!(nn.params, opt, dp)`.** The 0.8 method `optimization_step!(opt, λY, ps, dp)` is removed. GeometricMachineLearning imports `optimization_step!` but does not export it, so a caller qualifies it.

- **A gradient leaf that is all zero is stepped, not skipped.** NeuralNetworkParameters 0.5 gives a layer the loss does not read a zero leaf of its own type, not `nothing`, and the step takes the whole gradient. A leaf the loss never reads stays where it is under `GradientMethod`, `MomentumMethod` and `Adam`, and a Stiefel leaf stays under all four methods; under `AdamWithEuclideanDecay` a Euclidean leaf decays. A leaf the loss reads for some steps and then not keeps moving on its momentum under `MomentumMethod`, `Adam` and `AdamWithEuclideanDecay`, and stays under `GradientMethod`. `scripts/verification/all_zero_leaf.jl` asserts them.

- **This closes known issues C1, C2 and D4.** C1 and C2 close because GML's own parameter-tree traversal and `_leaf_optim_step!` are deleted; D4 closes because the per-layer caches it measured are deleted.

- **The aliases `GradientOptimizer`, `MomentumOptimizer` and `AdamOptimizer` are removed**; use `GradientMethod`, `MomentumMethod` and `Adam`. These are no longer exported: `OptimizerMethod`, `GradientState`, `MomentumState`, `AdamState`, `optimization_step!`, `optimize_for_one_epoch!` and `Optimizer`. `TrainingOptimizer` (re-exported from GeometricOptimizers), `train!` and `AdamWithEuclideanDecay` are newly exported, and the package re-exports `GradientMethod`, `MomentumMethod`, `Adam`, `AdamOptimizerWithDecay`, `DecayingStatic`, `Cayley` and `Geodesic` from GeometricOptimizers. Methods carry no element type in GeometricOptimizers 0.9: `Adam(T)` becomes `Adam()`, and `MomentumMethod(α)` becomes `MomentumMethod(; α)`. `check(::Optimizer)` is removed.

- **The three 3-tensor functors of `Dense` and `Linear` and the HDF5 `save` and `load` methods on `NeuralNetwork` are removed**, because AbstractNeuralNetworks 0.9 provides them. The HDF5 extension and the HDF5 weak dependency are gone; with HDF5 loaded, AbstractNeuralNetworks' extension provides `save` and `load`. Its `load` has no `backend` keyword: load on the CPU, then call `changebackend(backend, nn)`. Aqua's `piracies` check runs again, with `Batch` given as this package's own, which keeps the two deliberate methods that take it — `train!` on a network and the `NetworkLoss` fallback — out of its report; the ambiguity count is 0 (was 1). This closes issue #145 and known issue B7.

- **`Batch(::Int, ::Nothing, ::Int)` is removed.** It existed only to raise `"Cannot provide prediction window alone. Need sequence length!"`, and `Batch(batch_size, sequence_length, prediction_window)` is unchanged, so a caller of that form gets a `MethodError` where it got the error.

### Changed (breaking)

- **The data loader is `ReducedComplexityModeling`'s, and `DataLoader`, `Batch` and `train!` are re-exported from it.** `parentmodule` of all three is that package, this package's method of `train!` extends its generic, and `using GeometricMachineLearning` alone still gives the three names. The loader's routines and their reference documentation move with the code: `GeometricMachineLearning.number_of_batches`, `.convert_input_and_batch_indices_to_array`, `.accuracy`, `.assign_output_estimate`, `.data_tensors_from_geometric_solution`, `.map_to_type` and `.map_to_new_backend` are `ReducedComplexityModeling`'s, and the docstrings of `DataLoader`, `Batch`, `number_of_batches`, `convert_input_and_batch_indices_to_array`, `accuracy` and `assign_output_estimate` are in that package's manual, and so are those of `data_tensors_from_geometric_solution`, `map_to_type` and `map_to_new_backend`, which ReducedComplexityModeling 0.4.1 adds. That release also declares these seven routines `public`. This package's `[compat]` entry for it is `"0.5"`: ReducedBasisMethods 0.4 and VlasovMethods from its next release bind ReducedComplexityModeling 0.5, so an environment that holds them resolves this package only on 0.5, and 0.5 changes none of the data-loader code that this package imports. `accuracy`, `number_of_batches`, `map_to_type` and `map_to_new_backend` leave this package's namespace with them; `assign_output_estimate`, `convert_input_and_batch_indices_to_array` and `data_tensors_from_geometric_solution` keep a binding here, because this package's own code calls them. `ParametricDataLoader` is public there and not here, so `using GeometricMachineLearning: ParametricDataLoader` becomes `using ReducedComplexityModeling: ParametricDataLoader`. A package that names one of these routines declares `ReducedComplexityModeling` in its own `[deps]`, as this one now does; `GeometricSolutions` leaves `[deps]` and `[compat]` with the code that read its types.

- **`DataLoader`'s `autoencoder` defaults to `false` in every constructor that takes it, except the copying constructor, where `autoencoder = nothing` inherits the loader's kind, and a loader given an input and an output is a set of samples.** A matrix or a vector is a time series unless `autoencoder = true` is passed: that keyword is what reads a matrix's second axis as the parameter index, and the matrix and the vector method defaulted to `true`, so migrate `DataLoader(matrix)` to `DataLoader(matrix; autoencoder = true)` where the columns are samples — `scripts/reproduction/symplectic_autoencoders/training.jl` and the tutorials do. `DataLoader(input, output)` builds a `:RegularData` loader whatever its kind, so its target is its output and never the input shifted by the sequence length: in 0.8.0 a `DataLoader(x, y)` of ten pairs drew the samples 1 to 9 and, where the input and the output differed in array type, returned one minibatch holding the whole data set. The count is `cld(n · n_params, batch_size)` with `n` the start positions of one parameter index, and a loader and a `Batch` that leave no start position raise an `ArgumentError` naming the time steps, the sequence length and the prediction window, where 0.8.0 asserted and an epoch could be empty. `Batch(batch_size, dl)` takes its two lengths from the loader, so a classifier's minibatch holds the whole patch sequence and the whole one-hot output of each of its samples. On a loader whose output's time axis differs from its input's, such as a classifier's with one output column, `Batch(batch_size)` raises an `ArgumentError` that names `Batch(batch_size, dl)`, where 0.8.0's minibatch held the whole input sequence; migrate it to `Batch(batch_size, dl)`. That batch is a `Batch{:Transformer}`, so `train!` on a `NeuralNetworkIntegrator` with it needs an explicit `loss`. `suppress_info` is a keyword of every constructor that takes a data set, which makes `DataLoader(solution, true)` a `MethodError`.

- **`QPT` and `QPTOAT` are gone; the `(q, p)` methods dispatch on AbstractNeuralNetworks' `NamedTupleOfArrays` and `ArrayOrNamedTuple`.** `GeometricMachineLearning.QPT{T}` becomes `NamedTupleOfArrays{T, (:q, :p)}` and `GeometricMachineLearning.QPTOAT{T}` becomes `ArrayOrNamedTuple{T}`. Both names are public in AbstractNeuralNetworks from 0.9.2, so its `[compat]` floor is `"0.9.2"`. `NamedTupleOfArrays` ties the element types of `q` and `p` together but not their array types, so `Dense`, `ResNetLayer`, `MultiHeadAttention`, `PositionalEncoding`, `TransformerLoss`, `AutoEncoderLoss`, `ReducedLoss`, `ZygotePullback` and `DataLoader(dl, T)` take `(q, p)` data whose `q` is a view and whose `p` is an `Array`, which `QPT` did not admit. The signatures that took `QPTOAT` — `AutoEncoderLoss`, `ReducedLoss`, `HNNLoss`, `ZygotePullback`, `SymbolicPullback(arch)` and `DataLoader(dl, T)` — admit a named tuple of arrays with any keys, as AbstractNeuralNetworks' own methods do. Migrate `using GeometricMachineLearning: QPT, QPTOAT` to `using AbstractNeuralNetworks: NamedTupleOfArrays, ArrayOrNamedTuple`, `QPT` to `NamedTupleOfArrays{<:Any, (:q, :p)}` and `QPTOAT` to `ArrayOrNamedTuple`.

- **The two output fields of `DataLoader` carry a fifth type parameter.** `output_dim` and `output_time_steps` are the type `S <: Union{Int, Nothing}` of the loader, so `DataLoader{T, AT, OT, :TimeSeries}` still names a loader and a *full* type name gains `, Nothing` for a loader without an output; a four-parameter constructor `DataLoader{T, AT, OT, K}(input, output, input_dim, input_time_steps, n_params, output_dim, output_time_steps)` fills `S` in from the fields.

- **`ZygotePullback`'s `back(Δ)` is a `NetworkParameters`, not a one-tuple of one, as `SymbolicPullback`'s already was.** A structured leaf holds its storage gradient: a `SymmetricMatrix` leaf comes back as a `SymmetricMatrix` whose off-diagonal entries are twice those of the projection of the dense gradient, which is the quantity an optimizer step needs (issue #319, closed). Both `ZygotePullback` methods take `ps::NetworkParameters`, so a bare `NamedTuple` of parameters is not a `MethodError`: it misses both and reaches AbstractNeuralNetworks' untyped `AbstractPullback` fallback, which raises `ErrorException("Pullback not implemented for input-output pair!")` for an (input, output) pair and `ErrorException("Pullback not implemented for single input!")` for a single input.

- **A loss functor takes a `NetworkParameters`.** The `Union{NetworkParameters, NamedTuple}` arm of `HNNLoss`, `LNNLoss`, `SymplecticEulerLoss` and `VariationalMidpointLoss` is gone, and `AutoEncoderLoss`, `TransformerLoss` and `ReducedLoss` annotate theirs `::NetworkParameters`. NeuralNetworkParameters 0.5's Zygote rule keeps the wrapper on the forward pass, so the annotation is dispatchable under AD and a gradient set of another shape can no longer reach a loss silently. Migrate a custom loss's `params::Union{NetworkParameters, NamedTuple}` to `ps::NetworkParameters`, and a hand-rolled pullback that unwraps its result to one that does not.

- **The four-argument `AutoEncoderLoss` ignores its target and reconstructs its input.** `AutoEncoderLoss()(model, ps, x, y)` is now `AutoEncoderLoss()(model, ps, x)`, which is the formula of the two-argument method. Migrate a call that wanted the four-argument loss to compare an input against a different target to `FeedForwardLoss()`.

- **`LowerTriangular` and `UpperTriangular` are renamed `StrictlyLowerTriangular` and `StrictlyUpperTriangular`**, as in GeometricOptimizers 0.9, and are re-exported under the new names. A file saved with the old names no longer loads through the registry. The rigid-body tutorial registers the two old names for its committed files.

- **`ResNetLayer` encodes its bias as a `Symbol` type parameter, the two volume-preserving feedforward layers are one struct, and two fields and a keyword are renamed.** `ResNetLayer`'s third type parameter is `:bias` or `:no_bias`, as in the volume-preserving feedforward layers, where it was `true` or `false`; its keyword `use_bias::Bool` stays. `VolumePreservingFeedForwardLayer{M, N, bias, AT, Triangle}` is now the one struct of the two volume-preserving feedforward layers, with `Triangle` `:lower` or `:upper`, where it was their abstract supertype; `VolumePreservingLowerLayer{M, N, bias, AT}` and `VolumePreservingUpperLayer{M, N, bias, AT}` are its aliases and keep their constructors. Their `initialparameters` takes the bias initializer as the keyword `init_bias`, as `ResNetLayer` and the gradient layers do, where it took `init_bias!`. `GSympNet` stores its activation in the field `activation`, as `LASympNet` does, where it was `act`. `StandardTransformerIntegrator`'s field `upsacling_activation` is spelled `upscaling_activation`. `GradientLayer` stores `second_dim` as an `Int`, and the six SympNet layer constructors (`GradientLayerQ`/`P`, `ActivationLayerQ`/`P`, `LinearLayerQ`/`P`) convert the dimension to an `Int`, so `GradientLayerQ(Int32(4), Int32(8), tanh) === GradientLayerQ(4, 8, tanh)` and `ActivationLayerQ(Int32(4), tanh) === ActivationLayerQ(4, tanh)`.

- **The `[compat]` bounds move to the versions the training API needs**: GeometricOptimizers `"0.9.2"`, AbstractNeuralNetworks `"0.9.2"`, NeuralNetworkParameters `"0.5"`, GeometricBase `"0.15"` and GeometricEquations `"0.21.5"`. HDF5 leaves `[compat]` and `[weakdeps]`.

### Fixed

- **`accuracy` returns `float` of the element type of the loader's input.** `size(dl.output, 3)` is an `Int` and the loader's label type an `Integer`, so the result was a `Float64` for every loader: a `Float32` loader of six correctly labelled samples gave `1.0` where it gives `one(Float32)`, and a `Float64` model over a `Float32` loader's data gave a `Float64` measure where it now reads `Float32`. The difference is counted in an integer and halved in floating point, so a `Bool` one-hot target gives the same value as an `Int64` one, and the fraction is computed in `F = float(T)`, where `T` is the element type of the loader's input — `n = size(dl.output, 3)`, `errors = sum(abs.(dl.output - tensor_of_maximum_elements)) / 2`, `F = float(T)`, `F(n - errors) / F(n)` — so the value of the fraction does not move, an integer input gives a `Float64`, and a sample that carries no label still counts as half an error, because its one-hot column differs from the prediction in one entry where a wrong label differs in two. The test is `ReducedComplexityModeling`'s `test/data_loader/accuracy.jl`.

- **`map_to_cpu` returns a network whose backend is the host's.** The copy rebuilt every parameter leaf as a host `Array` but kept the network's backend and its fourth type parameter, so a network that came from a device held host data behind a device backend and its next forward pass sent that data to the device it came from. It is now `NeuralNetwork{AT, MT, typeof(ps), typeof(backend)}(nn.architecture, nn.model, ps, backend)` with `backend = nn.backend isa CPU ? nn.backend : CPU()`: a device network comes back on `CPU()`, a network already on a host backend keeps the one it was handed, so `CPU(; static = true)` comes back static, and the fourth type parameter is the backend's type. `test/map_to_cpu.jl` pins both halves on a `JLArray` — a `JLBackend` network, and `CPU()` and `CPU(; static = true)`.

- **The symbolic HNN pullback is the gradient of `HNNLoss` on the batch**. `SymbolicPullback(arch)` generates the per-sample gradient of the surrogate `½‖rᵢ‖²` with `reduce = +` and scales the sum by `1/(‖R‖‖Y‖)`, taken from the residual of the loss value, so a step evaluates the Hamiltonian vector field once. Each norm divides every gradient entry on its own: their product overflows in `Float32` when both norms are about `1.8e19`, where neither norm does, and the scalar `1/(‖R‖‖Y‖)` is subnormal once that product passes `1/floatmin(Float32) ≈ 8.5e37`. At a zero residual the scale is `pinv(‖R‖)`, which is zero, so the gradient is the zero set as `ZygotePullback`'s is. Measured on a `StandardHamiltonianArchitecture(2, 4, 1, SigmoidActivation())` against a `Zygote` gradient of the same batch, at `Random.seed!(1)` with `N = 5` in `Float64`:

  | | `dL/dW₁[1]` | value |
  |:--|--:|--:|
  | `3484c6a7`, symbolic | `-0.31944922367924455` | `1.1255393024461056` |
  | `3484c6a7`, Zygote | `-0.06758902470068295` | `1.1255393024461056` |
  | this branch, symbolic | `-0.06758902470068295` | `1.1255393024461056` |

  The symbolic gradient was `4.73`× the Zygote one before and is the same number as it now.

- **This closes issues #319 and #343.**

- **The gradients of the structured kernel products are no longer doubled.** At the base `2a63f26a`, the structured kernel rrules returned a structural cotangent that NeuralNetworkParameters 0.5's `storage_gradient` doubled again. A `LinearLayerQ(4)` weight's gradient on a 4×1×7 tensor was 30.888, where the same data as a 4×7 matrix gave 15.444, and the finite-difference value is 15.444; `LinearSymplecticAttentionQ` gave 15.33 against 7.666, and `SymplecticAttentionQ` 0.9359 against 0.468. A `SymmetricMatrix` or `SkewSymMatrix` weight through `mat_tensor_mul` was off by a factor of two on the off-diagonal storage entries and on all of them, respectively. Every structured gradient now equals `central_fdm(5, 1)` on the storage, at `rtol = 1e-8` in Float64 and `√eps(Float32)` in Float32. The test is `test/integration/product_gradients.jl`.

- **`assign_q_and_p` splits its input by slicing, and a loss that reads one half no longer raises.** It takes `x[1:N, …]` and `x[N+1:2N, …]` with `N::Integer`, where it took `N::Int`. Its six kernels, its rrule and `_vcat_qp` are gone. The old rrule built a cotangent of `N + 1` rows, `vcat(ZeroTangent(), p̄)`, and raised `DimensionMismatch` when a loss read only one of the two halves. The test is `test/kernels/assign_q_and_p.jl`.

- **The kernel rrules accept a zero seed and a seed of the other float type.** Each remaining kernel rrule (`tensor_tensor_mul`, `tensor_transpose_tensor_mul`, `tensor_mat_skew_sym_assign`, `tensor_inverse2` to `tensor_inverse5`, and `_mul(::Adjoint, x)`) answers a zero seed (`ZeroTangent`, `NoTangent` or a thunk of one) with `NoTangent()` or `ZeroTangent()`, where it raised a `MethodError`. It converts a seed of the other float type to the element type of the primal, where a Float64 seed on a Float32 primal raised a `MethodError`. `init_output` already did this. The style is the same in every rule: eager, with no `@thunk`. The four generated `tensor_inverseN` rrules call one hand-written `_tensor_inverse_pullback`, in `src/kernels/inverses/tensor_inverse_pullback.jl`, and `scripts/utilities/inverse_generator.jl` emits that call. The tests are in `test/kernels/kernel_pullbacks.jl`: `test_rrule` in Float64, Float32 against a Float64 finite-difference reference, zero seeds, and seeds of the other precision.

- **A network with a Stiefel leaf trains on data of the other precision.** Training on data whose element type differs from the network's raised `AssertionError: eltype(A) == eltype(B)` in `mat_tensor_mul`. `_mul` checks no element type, because GEMM promotes. This closes known issue K7, which leaves `KNOWN_ISSUES.md`. The test is `test/integration/mixed_precision_training.jl`.

- **A `DataLoader`'s two output fields are concrete, its minibatch index set is concrete and draws every sample, and a loader of one sample batches.** `output_dim` and `output_time_steps` were `Union{Int, Nothing}` whatever the loader held, which made a kernel launch read a value of no single type (issue #211); the copies of a solution and of an ensemble both go through one helper, `data_tensor`, which builds a 1-based tensor, and the batch indices are one host-built `2 × n` matrix copied to the backend once, with no `@views` (issue #212, which asked for `@views`). A `DataLoader` of one sample drew no minibatch (known issue K8) and a loader of matrices never drew its last sample (known issue K12); both now draw every pair, and the count of a trajectory is `cld(n · n_params, batch_size)`, so a seeded run draws the minibatches it drew before, except the ones the last sample joins. The `JET.report_opt` line of `test/quality/jet.jl` for a launcher that reads a `Union{Int, Nothing}` field is a `@test` rather than a `@test_broken`: the batch half of issue #325 is fixed here. This closes known issues B10, C17, K8 and K12, which leave `KNOWN_ISSUES.md`. B10's `DataLoader(::EnsembleSolution{T, T1, Vector{ST}})` for a `dataser` of `(t, q, q̇)` is reachable — a rigid-body `odeensemble` produces one, and the tutorial and three scripts call it — and `test/data_loader/data_loader.jl` tests it, so the method stays.

- **`LinearSymplecticTransformer` keeps the activation it is given.** Its constructor built `new{typeof(tanh)}`, so `LinearSymplecticTransformer(4, 3; activation = sin)` raised a `MethodError`; the gradient layers of its chain now carry `sin`. The test is `test/architectures/architecture_structure.jl`.

- **`PositionalEncoding` allocates its encoding on the backend of its input.** The layer built a host `Matrix` and added it to its input, which a GPU kernel cannot read. It now fills `similar(x, eltype(x), dim, seq_length)` by one broadcast over the indices, so the layer runs on a `JLArray` with scalar indexing disallowed, and the matrix it adds is a `JLArray` there; `positional_encoding(T, dim, seq_length)` fills a host `Matrix` the same way, and the layer's output matches that of `4c4a8320` at 16 ULPs of the largest magnitude (`test/layers/layer_pins.jl`). The "CPU only" warnings of the `PositionalEncoding` docstring and of the `positional_encoding` keyword of `Transformer` are gone. This closes known issues B11 and K5, which leave `KNOWN_ISSUES.md`. The test is `test/layers/positional_encoding.jl`.

- **`assign_output_estimate` is a crop of the last `prediction_window` columns, and its gradient is Zygote's `getindex` adjoint.** Its kernel, `augment_zeros` and the `rrule` are gone: the adjoint is zero on the cropped columns, runs on a device with scalar indexing off, and gives a `Float32` cotangent for a `Float64` seed on `Float32` data, where `augment_zeros` returned the seed's type. The docstring's formula starts at column `T − pw + 1`, which is what the code does.

- **The decoder of an `AutoEncoder` stores the decoder's block count in `n_decoder_blocks`, where it stored the encoder's.** `decoder` passed `arch.n_encoder_blocks` to `UnknownDecoder` and `UnknownSymplecticDecoder`, so an `AutoEncoder` with two encoder blocks and three decoder blocks had the decoder architecture `UnknownDecoder(6, 2, 2)`; it is now `UnknownDecoder(6, 2, 3)`. The decoder's model and parameters already used the decoder's count, so no output changes, and the stored field changes only where the two counts differ. This affects every `AutoEncoder` that is not a `SymplecticAutoencoder`, `PSDArch` included. This closes known issue K24, which leaves `KNOWN_ISSUES.md`. The test is `test/architectures/architecture_pins.jl`, testset "encoder and decoder types of each autoencoder family".

- **A `(q, p)` input whose `p` has the wrong size raises the layer's own `ErrorException("Dimension mismatch.")`.** The forward methods of `ActivationLayer`, `GradientLayer` and `LinearLayer` checked the size of `q` and not the size of `p`, so a `p` of the wrong size raised whichever error its first operation produced: a `DimensionMismatch` from a matrix product or a broadcast, or an `AssertionError` from the `SymmetricMatrix` product. Each method now checks `q` and `p` together. No valid input changes. This closes known issue K23, which leaves `KNOWN_ISSUES.md`. The test is `test/layers/layer_structure.jl`, testset "a SympNet layer raises on a half of the wrong size".

- **This closes known issues K1, K11, K18, K22, K25, K26 and K27, which leave `KNOWN_ISSUES.md`.** Comments, docstrings and the DataLoader manual now state the current code: the reduced-system test names C21 in `KNOWN_ISSUES.md`; the `AdamOptimizerWithDecay` test states the present constraint; the symplectic attention comment cites the real test path; the transformer docstrings give the gradient layers of one unit as the chain builds them; the `SymplecticAutoencoder` docstring says `decoder_init_q` gives a q-type first layer; the `UnknownDecoder` docstring names `n_decoder_blocks` and links `UnknownEncoder`; and the tensor-sampling formula gains the `+ 1` of its upper bound. No behaviour changes, and C21 stays open.

- **The `GSympNet` docstring renders its keyword defaults.** Its keyword list rendered `n_layers::Int2`, `activationtanh` and `init_upper::Booltrue` in 0.8.0, because the ` = ` between each keyword's type or name and its default was missing. It now renders `n_layers::Int = 2`, `activation = tanh` and `init_upper::Bool = true`, as the `LASympNet` docstring does. No behaviour changes.

### Added

- **`ForcingLayer`, `ForcingLayerQ`, `ForcingLayerP`, `ForcingLayerQP` and `ForcedSympNet` add a learned non-conservative term to a symplectic integrator.** The five names are `public` and not exported. A forcing layer changes `p` and leaves `q` alone, by adding the output of a `Chain` of its own to `p`; the `Q`, `P` or `QP` of its type says what that network reads — `q`, `p`, or both — and `parameters` fixes the length of the flat vector of system parameters it takes beside the state. `return_parameters = true` makes it return `(output, μ)` instead of the output, so that the layer after it in a `Chain` takes the system parameters too. `dim` is the full phase-space dimension, as for `GradientLayerQ`, and the forcing has `dim ÷ 2` rows; an odd dimension and a forcing type other than `:Q`, `:P` and `:QP` are `ArgumentError`s at construction. `ForcedSympNet(d; upscaling_dimension = 2d, n_layers = 2, n_forcing_layers = 2, activation = tanh, init_upper = true, forcing_type = :P)` is the chain of a `GSympNet` with a forcing layer in front of every layer that changes `p`: it holds `n_layers` gradient layers and one forcing layer per step that changes `p`, it takes no parameters of the system, and it answers `dim` as the `SympNet`s do. A forcing layer holds a `Chain`, so its parameters are a set within the set of the network, which `train!`, `ZygotePullback` and `optimization_step!` carry as they carry any nested set. `scripts/reproduction/damped_oscillator_forced_sympnet.jl` trains one on the damped harmonic oscillator through `TrainingOptimizer` and `train!`. The code is ported from pull request #207 by Benedikt Brantner (relates to #207); there a forcing layer raised "This shouldn't be the case!" for any other tuple, which is a `MethodError` now, the forcing type of the architecture was accepted unchecked and failed at the first call, and the script trained through `Optimizer(AdamOptimizer(), nn)`.

- **`apply_parametric`, `ParametricLoss` and `ParametricDataLoader` train a network whose forward pass takes the parameters of the system beside its input.** `apply_parametric` and `ParametricLoss` are `public` and not exported, so a caller qualifies them or names them in a `using GeometricMachineLearning: …`; `ParametricDataLoader` is `ReducedComplexityModeling`'s and is public there, not here, so a caller takes it from that package or writes `GeometricMachineLearning.ParametricDataLoader`. `apply_parametric(model, x, μ, ps)` applies a `Chain` to one sample — a vector or a `(q, p)` pair of vectors — with one `μ`, or to a batch — a `2d × 1 × k` tensor or a `(q, p)` pair of `d × 1 × k` tensors — with a vector of `k` values of `μ`, sample by sample; the output has the shape of the input. The `Chain` receives the pair `(x, μ)`, and the `public` `concatenate_array_with_parameters` puts the flattened `μ` below the state in the element type of the state, side by side for a matrix and a vector of `μ`, repeated in every column for a matrix and one `μ`, and repeated in every column of every slice for a 3-tensor and one `μ`. `ParametricLoss()(model, ps, input, output, μ)` is the relative norm of the error of `apply_parametric`, and `ZygotePullback` takes the triple `(input, output, μ)` with one `μ` or a vector of them. `ParametricDataLoader(data, parameters)` takes a `2d × nt × m` array or a `(q, p)` pair of `d × nt × m` arrays of one array type with a vector of `m` named tuples, and `ParametricDataLoader(ensemble_solution)` takes an `EnsembleSolution` of `(q, p)` states with the parameters of its problem. A `Batch(b)` draws each pair of a start position and a trajectory once per epoch, as for `DataLoader`, and a minibatch is the state, the state one time step later and the `μ` of each sample. `train!` takes a `ParametricDataLoader` and trains on `ParametricLoss()` when no `loss` is given. A `Batch` with a sequence length or a prediction window other than one, a parameter vector whose length is not the number of trajectories, no trajectory, too few time steps for the batch, a `μ` whose element type is not the data's, and a `μ` whose keys, their order or the sizes of its leaves differ from the first `μ`'s raise an `ArgumentError`; a `(q, p)` pair of two array types is a `MethodError`, as for `DataLoader` (K20). The code is ported from pull request #207 by Benedikt Brantner (relates to #207); there `concatenate_array_with_parameters` promoted a `Float32` state to `Float64`, rejected a matrix of more than one column with one `μ`, and the loader and the batch checked their counts with `@assert`.

- **`WideResNetLayer`, `ParametricResNetLayer` and `ParametricResNet` add a ResNet whose hidden layer has a width of its own, and a baseline whose blocks take the parameters of the system.** The three names are `public` and not exported, so a caller qualifies them or names them in a `using GeometricMachineLearning: …`. `WideResNetLayer(dim, width, activation)` computes `x + σ.(W_down σ.(W_up x .+ b_up) .+ b)` for a vector, a matrix, a tensor or a `(q, p)` pair, and `ResNet(dim, n_blocks, width, activation)` and `ResNet(dl, n_blocks, width)` build it wherever `width` differs from the system dimension; a width equal to the dimension keeps the plain `ResNetLayer`, so `ResNet(dim, n_blocks, activation)` and its recorded outputs are unchanged. `ParametricResNet(dim; width = dim, n_blocks = 1, activation = tanh, parameters)` appends the flattened `μ` below the state at the input of every upscaling weight, through `ParametricResNetLayer`s that pass `μ` on to the next layer, and the `NeuralNetwork` built around it gains the functor `nn(x, μ)`, which forwards to `apply_parametric` and so takes one sample with one `μ` or a batch with a vector of `μ`; an input shape that `apply_parametric` does not take raises its `MethodError`. `parameterlength` of both layers counts what `initialparameters` allocates: `width·(dim + 1) + dim·(width + 1)` without system parameters, and `width·(dim + |μ|) + width + dim·(width + 1)` with them. `scripts/reproduction/parametric_resnet.jl` trains the baseline on the analytic data of the harmonic oscillator, with the time as the parameter of the system, through `ParametricDataLoader`, `ParametricLoss` and `train!`. This is the port of pull request #207 by Benedikt Brantner (relates to #207), with `parameterlength(::ParametricResNetLayer)` corrected -- #207's `(width + |μ|)(dim + 1) + dim(width + 1)` counts the entries only at `width = dim + 1` -- and the two defects that #207's own test turned up kept fixed: `ParametricResNet(::DataLoader, …)` forwards `parameters` and `activation` instead of dropping them, and `nn(x, μ)` is the functor of the network and not AbstractNeuralNetworks' generic one.

- **`ParametricResNet(dl::ParametricDataLoader, n_blocks, width = <system dimension>; activation = tanh)` builds the baseline from the loader it trains on.** The system dimension is read off the loader, as the rows of its `2d × nt × m` tensor or, for a `(q, p)` loader, of `q` and `p` together, and `width` defaults to it. The loader's first `μ` becomes the network's `parameters`, used only for its shape, so this constructor takes no `parameters` keyword; a different set of system parameters goes through `ParametricResNet(dim; width, n_blocks, activation, parameters)`. The result is the architecture that call builds from the same dimension and `μ`, and `train!` on the loader uses `ParametricLoss` by default.

- **`KernelAbstractions.get_backend` is defined for `PoissonTensor`.** GeometricOptimizers 0.9 asks every operand of a checked product for its backend, so `𝕁 * Y` with a `StiefelManifold` raised `ArgumentError: Implement KernelAbstractions.get_backend(::PoissonTensor...)` without it.

- **The test suite runs on an Apple GPU in its `metal` group.** `test/devices/metal.jl` checks the device paths that were measured by hand and not tested before: in the testset "_mul and tensor_tensor_mul on Metal match the host", `_mul` with a dense and a `SymmetricMatrix` weight from the left, a dense one from the right, and `tensor_tensor_mul` on `MetalBackend()`; and in "tensor_cayley and VolumePreservingAttention on Metal", the Cayley kernel and the layer that uses it, at every sequence length from 2 to 8. Each result must stay on the device and match the host in `Float32`, with scalar indexing off. `Pkg.test(test_args = ["metal"])` runs them without the subject tests, and a missing device records a skip, which happens inside a sandbox. Metal (1.10 or later) is a test dependency on every platform; it installs and precompiles on Linux and Windows, and nothing there loads it. On an Apple M4 Max with Metal 1.11.1 and Julia 1.13.1, the `_mul` and `tensor_tensor_mul` testset passes in a cold process, 8 of 8 assertions.
- **A `Metal` workflow runs the Metal tests on GitHub's `macos-15` runner**, for the `min` and `1` Julia versions. The runner's GPU is Apple's paravirtual device, which Metal.jl supports from 1.10 and on macOS 15 or later. The workflow includes a step "Metal is functional" before the tests that fails the job where the device is unavailable, so it cannot pass without having run the tests. The job is not a required check. However, the Metal tests also run in two required checks—CI.yml's `Julia min - macOS-latest - default` and `Julia 1 - macOS-latest - default`—which execute `test/runtests.jl` with no test arguments on Apple silicon, selecting the `metal` group.
- **`test/quality/jet.jl` checks the kernel launchers with JET.** It runs in `core`, directly after `quality/aqua.jl`, and takes about 6 s. Each function that launches a kernel of `src/` on the `CPU()` backend, the pullbacks among them, gets one `JET.report_opt` line per element type that the tests use, with `target_modules = (GeometricMachineLearning,)`. Each `@kernel` method also gets a line that analyses its generated `cpu_<kernel>` function at the launcher's context, because JET drops the reports of a kernel body when it analyses the launcher. Its 34 assertions all pass on Julia 1.13.3 (JET 0.13.1), and none is `@test_broken`. Where JET does not work, the file records one `@test_skip`. JET joins `test/Project.toml` with no `[compat]` bound. `KNOWN_ISSUES.md` K2 records the Revise `EMFILE` messages that JET brings into the test log, and K3 the dispatch that the lines do not see: an unstable argument of a kernel launch.
- **A test calls `integrate` on `(q,)` initial conditions.** No test reached the `NeuralNetworkIntegrator` `integrate` method that takes `ics::NamedTuple{(:q,), Tuple{AT}}`. `test/integration/docstrings/layers_and_architectures.jl` runs the docstring's `ResNet` from `(q = [1, 1, 1],)` for four points and expects the same trajectory as the vector form, `[1 2 4 8; 1 3 9 27; 1 3 7 15]`.

- **`NetworkLoss(arch)` is defined for a `NeuralNetworkIntegrator` `arch` and returns `FeedForwardLoss()`.** It is the default loss of that architecture: `train!` takes it for a `Batch{:FeedForward}` when no `loss` is given. A caller can name the default, or pass it explicitly, without relying on `train!`'s keyword default.

- **`Pkg.test` gains a `JLArray` device test in the `core` group.** `test/devices/jlarray.jl` runs `tensor_tensor_mul` and its pullback, `_mul` with each structured weight in the forward pass and in the storage gradient, and `assign_q_and_p` on a `JLArray` under `allowscalar(false)`. `JLArrays`, `GPUArraysCore` and `ChainRulesCore` join `test/Project.toml`, with `JLArrays = "0.3"`. `NNlib.batched_mul` is not used for `tensor_tensor_mul`, because on a backend with no NNlib extension, JLArray and Metal among them, it falls back to scalar indexing.

- **`DataLoader(input, output)` accepts two element types, one of them an integer, for 3-tensors.** It is one method, `DataLoader(input::AbstractArray{T, 3}, output::AbstractArray{T1, 3}) where {T, T1 <: Union{T, Integer}}`, so the output's element type is the input's or an integer: a classifier's data — a real input, an integer one-hot target — are one call and `accuracy` is reachable without naming the parametric type (known issue C17, which leaves `KNOWN_ISSUES.md`). Any other pair of element types is a `MethodError` for 3-tensors. The matrix and vector `(input, output)` methods take one element type `T` for both arrays, so a `Float32` matrix input with an `Int` matrix output is a `MethodError`.

- **The test suite trains a network on a device array, and `test/devices/metal_check.jl` sweeps eight architectures on an Apple GPU.** Five new files under `test/devices/` work on a `JLArray` with scalar indexing off, `allowscalar(false)`. Four of them train a network for two epochs under `Adam`, in `Float32` and in `Float64`, and assert that the loss history has the element type of the network, one entry per epoch, every entry finite, every parameter leaf a `JLArray` of that element type, and that the parameters moved: a Dense chain and a StiefelLayer chain in `test/devices/jlarray_layers.jl`, `GSympNet`, `LASympNet` and `VolumePreservingFeedForward` in `test/devices/jlarray_sympnet.jl`, `SymplecticAutoencoder` in `test/devices/jlarray_autoencoder.jl`, and `StandardTransformerIntegrator` in `test/devices/jlarray_transformer.jl`. The two networks with a manifold weight train under `Geodesic()`, because `Cayley()` is built on `lu` and `JLArrays` has none. The parameter set reaches the device through `test/helpers/device.jl`, which rebuilds each structured leaf around `JLArray` storage, because `changebackend(::JLBackend, …)` raises a `MethodError` naming `copyto!` (K31). The fifth, `test/devices/jlarray_gradient_backend.jl`, asserts the invariant of GML #258 — one pullback of a device network returns every gradient leaf on the backend of its parameter leaf — over `SymmetricMatrix`, the two strict triangular types, `SkewSymMatrix`, `StiefelManifold` and a plain array. All five files sit in the `core` group of `test/runtests.jl`.

  `test/devices/metal_check.jl` is the same sweep on Metal, where `Float32` is the only element type: a forward pass, a pullback and two epochs under `Adam` and under `GradientMethod` for each of the eight architectures, every row against a host twin. Each row is a nested testset that asserts its distance is at most `2e-6`, where a row's distance is the largest absolute difference over the larger of one and the largest host magnitude. The file is a `metal`-group test in `test/runtests.jl`, and the `Metal` CI workflow (`.github/workflows/Metal.yml`) runs that group on the macOS-15 runner; where Metal is not functional it records one `@test_skip`. Before the first row it prints the `pkgversion` and `pkgdir` of the `GeometricOptimizers` the process loaded, and it warns when that directory is a registered release under a depot's `packages/` rather than a checkout, so that a row that fails is read against the code that ran it. The two defects it works around — a `SymplecticAutoencoder` whose latent dimension leaves a manifold weight of one column, and a device epoch that advances the CPU random stream further than the host's — are recorded as K34 and K33 in `KNOWN_ISSUES.md`, and neither is closed.

- **`inverse_layer`, `InverseGradientLayer`, `InverseGradientLayerQ`, `InverseGradientLayerP`, `InverseSymplecticAttention`, `InverseSymplecticAttentionQ`, `InverseSymplecticAttentionP`, `TransposePSDLayer`, and `WeightTiedSymplecticAutoencoder` add analytic symplectic layer inversion and a weight-tied symplectic autoencoder.** All nine names are exported. `inverse_layer(l)` maps `GradientLayerQ(n, upscaling_dimension, σ)` to `InverseGradientLayerQ(n, upscaling_dimension, σ)` and conversely (`(q, p) -> (q - K^T(a .* σ(K p + b)), p)` with the layer's own `ps = (weight = K, bias = b, scale = a)`), `GradientLayerP(n, upscaling_dimension, σ)` to `InverseGradientLayerP(n, upscaling_dimension, σ)` and conversely (`(q, p) -> (q, p - K^T(a .* σ(K q + b)))`), so that `inverse_layer(inverse_layer(l)) === l`, `SymplecticAttentionQ` to `InverseSymplecticAttentionQ` and conversely, `SymplecticAttentionP` to `InverseSymplecticAttentionP` and conversely, and `PSDLayer{2n, 2N}()` to `TransposePSDLayer{2N, 2n}()` and conversely, evaluating the transpose of whichever branch `PSDLayer` took using the same parameter `NamedTuple` `ps = (weight = Φ,)` with `Φ ∈ St(n, N)` (`M == N` included). `InverseGradientLayer`, `InverseSymplecticAttention` and `TransposePSDLayer` check input dimensions on both `AbstractArray` and `(q, p)` `NamedTuple` inputs, and `GradientLayer` checks them on a `(q, p)` `NamedTuple` input only. `TransposePSDLayer(M, N)` raises an `ArgumentError` when `M` or `N` is non-positive or odd. `WeightTiedSymplecticAutoencoder(full_dim, reduced_dim; n_blocks = 2, n_layers = 3, n_ambient_layers = 2, sympnet_upscale = 5, activation = tanh, init_q = true) <: SymplecticCompression` stores one parameter tree from `reduced_dim` up to `full_dim`; `decoder(nn)` applies the stage blocks in forward order, and `encoder(nn)` applies `reverse(map(inverse_layer, ...))` with the reversed parameter tree sharing the same leaf arrays, so `encoder(nn)(decoder(nn)(ξ))` equals `ξ` to floating-point round-off (`n_blocks == 1` and `full_dim == reduced_dim` included). Its model is one layer that holds both halves, so `Chain(arch)` raises an `ArgumentError` that points to `NeuralNetwork(arch)`, `encoder(nn)` and `decoder(nn)`. An odd or non-positive dimension, `full_dim < reduced_dim`, `n_blocks < 1`, a negative `n_layers` or `n_ambient_layers`, or `sympnet_upscale < 1` raises an `ArgumentError`. The tests are `test/layers/inverse_layers.jl`, `test/architectures/weight_tied_symplectic_autoencoder.jl`, and `test/architectures/forward_inference.jl`.

- **`scripts/utilities/metal_abort_runs.jl` counts whether one of the two Metal process aborts recurs, one fresh process per counted run, and `scripts/utilities/metal_abort_session.jl` runs the arm that needs two requests to one session.** Two processes died in the first Adam call of a structured network on `MetalBackend()` in `Float32` — `LASympNet(4)` from a command-encoder assertion while a second evaluation read a Julia vector, and `VolumePreservingFeedForward(4)` from host-heap corruption detected in the LLVM JIT — and neither had a reproducer when the runs began. **One death of the session arm has the signature of the `LASympNet(4)` item:** run 18 died with `SIGSEGV` in `AGX::ComputeContext…::endComputePass` under `-[AGXG16XFamilyCommandBuffer commit]` and Metal.jl's `commit_with_queue_key!`, from `flush_batched_queues!` inside a task's `device_synchronize`, with no GeometricMachineLearning frame in the stack. It happened in the load phase, before the overlap stamps and outside the arm's counted window, so it is recorded as a death and not as a reproduction, and the arm stays open. A counted run prints its pid, `MTL_DEBUG_LAYER`, `Threads.nthreads()`, the version and path of every package of the stack, `Metal.functional()` and the device's name before any Metal work; it takes a forward pass and a Zygote pullback on one network and times the *first* training call of a new one with `@timed Base.invokelatest`, so that the compilation is inside the timer, and a `compile_time` of 0 makes the run void. `N` is 59 per arm, and a run's crash report counts only when the report's `"pid"` is the run's own, so the sixteen reports of other Julia processes in `~/Library/Logs/DiagnosticReports` are not counted; `audit` recounts an arm from its logs and the reports directory. Neither arm that a shell process runs aborted in 59 of 59 runs, on Julia 1.13.3 and Metal.jl 1.11.1, the Metal.jl of the aborts, and the third arm, a private session's two `ex` calls, has 16 counted runs, all clean, and the one recorded death. The session script appends `M8-TRAIN-START` and `M8-READ-START` to the run's log file before the timed call can finish, `audit` counts a death of that arm as its abort only when they show the overlap, and a child that dies before it prints its pid is counted from the pid that the parent logs. An issue for `JuliaGPU/Metal.jl` is drafted and not filed, on the hypothesis that `flush_batched_queues!` commits another task's open command buffer with no lock. `KNOWN_ISSUES.md` K35 records the counts, both stacks, the procedure and the draft.

- **`CanonicalSortLayer`, `InvertCanonicalSortLayer`, `PairwiseSymplecticLayer`, `PairwiseSymplecticLayerQ`, `PairwiseSymplecticLayerP`, `InversePairwiseSymplecticLayerQ`, `InversePairwiseSymplecticLayerP`, `CanonicalSlotLayer`, `InverseCanonicalSlotLayer`, and `SymmetricSymplecticAutoencoder` add particle symplectic layers that are invariant or equivariant under relabelling of the particles, and a weight-tied symplectic autoencoder with three particle frontends.** All ten names are exported. `CanonicalSortLayer(M, d, axis = 1)` makes `CanonicalSortLayer{N, M, Axis}` with `N = 2Md`, sorts `M` particles in ``\mathbb{R}^d`` along coordinate row `axis` of `q` using a stable merge sort (`MergeSort`), applies the same permutation ``\sigma \in S_M`` to both `q` and `p`, and returns `(q = q_sorted, p = p_sorted, perm = σ)` on `(q, p)` `NamedTuple` inputs of shape `(d, M)` or `(d, M, B)` (or the sorted state on flattened `2Md` vectors and `(2Md, B)` matrices). `InvertCanonicalSortLayer(M, d)` makes `InvertCanonicalSortLayer{N, M}` and applies ``\sigma^{-1}`` (`invperm`) to restore the original particle ordering; `inverse_layer` pairs it with `CanonicalSortLayer`. `CanonicalSortLayer`, `InvertCanonicalSortLayer`, `CanonicalSlotLayer` and `InverseCanonicalSlotLayer` carry the phase-space dimension of the flattened state as their first type parameter, `N = 2Md`, so `input_dimension` and `output_dimension` return the length of that state, and their inputs are checked against the fixed `d`, with the first dimension of an input exactly its input dimension. `PairwiseSymplecticLayerQ(M, d, upscale, σ)` and `PairwiseSymplecticLayerP(M, d, upscale, σ)` apply ``S_M``-equivariant canonical shears combining a self term ``K_{\mathrm{self}}^T \sigma(K_{\mathrm{self}} u_i + b_{\mathrm{self}})`` and a skew-symmetric pairwise relative potential term ``\frac{1}{M}\sum_{j=1}^M K_{\mathrm{pair}}^T \tau(K_{\mathrm{pair}}(u_i - u_j))`` with ``\tau(x) = \sigma(x) - \sigma(-x)``, conserving total canonical momentum (or position) when ``K_{\mathrm{self}} = 0`` and pairing with `InversePairwiseSymplecticLayerQ` and `InversePairwiseSymplecticLayerP` through `inverse_layer`. `CanonicalSlotLayer(M, d, NSlots)` (`M >= 2`, `1 <= NSlots <= M`, `CanonicalSlotLayer{N, NOut, M, NSlots}` with `NOut = 2 NSlots d`) first sorts the particles along coordinate row 1 of `q` with `CanonicalSortLayer`, so its slots are invariant under a relabelling of particles with distinct first coordinates. It then separates the center-of-mass mode ``(Q_{\mathrm{cm}}, P_{\mathrm{cm}}) = \frac{1}{\sqrt{M}}\sum_{i=1}^M (q_i, p_i)`` from the ``M - 1`` zero-sum Helmert relative modes, sorts the ``M - 1`` relative modes canonically by descending squared phase-space norm ``\|q_{\mathrm{rel}, k}\|_2^2 + \|p_{\mathrm{rel}, k}\|_2^2`` (`MergeSort`), and projects the sorted relative modes onto ``N_{\mathrm{slots}} - 1`` slots via a learned `StiefelManifold` parameter ``\Phi_{\mathrm{rel}} \in \mathrm{St}(N_{\mathrm{slots}} - 1, M - 1)`` (`NSlots == 1` keeps only the center-of-mass slot with no parameter leaf). `InverseCanonicalSlotLayer(M, d, NSlots)` takes the same type parameters, with input dimension `NOut` and output dimension `N`, and lifts the slots back symplectically via ``\Phi_{\mathrm{rel}}`` and the transpose Helmert matrix. `SymmetricSymplecticAutoencoder(M, d, reduced_dim; frontend = :sort | :pairwise | :slot, ...) <: SymplecticCompression` combines one of the three particle frontends with the weight-tied `WeightTiedSymplecticAutoencoder` core. With `:sort` and `:slot` the latent state is invariant under a relabelling of particles with distinct coordinates along the sorting axis (`sort_axis` for `:sort`, coordinate 1 for `:slot`). With `:pairwise` only the frontend is permutation-equivariant, because the core is not, so the latent state is not invariant. Right-inversion ``\mathrm{encoder}(nn)(\mathrm{decoder}(nn)(\xi)) = \xi`` holds to machine precision for every ``\xi`` with `:pairwise`; with `:sort` and `:slot` it holds only for ``\xi`` whose decoded state lies in the canonical chamber, where the sorting permutations on the decoded state are the identity, because the decoder does not map into that chamber in general. Sorting is discontinuous where two particles cross, so the `:sort` and `:slot` frontends suit systems that keep their particle order, and the slot layer is a linear projection of the sorted states for a fixed particle count; the docstrings state both limits. The tests are `test/layers/symmetric_particle_layers.jl`.

- **`BilinearStiefelLayer`, `TransposeBilinearStiefelLayer`, `LowRankStiefelLayer`, `DecodeLowRankStiefelLayer`, `FastDLRATraceLoss`, and `solve!` on `BilinearStiefelLayer` add two-sided velocity-parity Stiefel frontends, a gauge-invariant dynamical low-rank Stiefel frontend and decoder, a fast low-rank trace loss, and Tucker-2 HOSVD initialization.** The five new types are exported. `BilinearStiefelLayer(Nx, Nv, mx, mv; metric_factors = nothing)` (`Nx >= 1`, even `Nv >= 2`, `1 <= mx <= Nx`, `1 <= mv <= Nv ÷ 2`) allocates `(Φx = StiefelManifold(...), Φv = StiefelManifold(...))` with ``\Phi_x \in \mathrm{St}(m_x, N_x)`` and ``\Phi_v \in \mathrm{St}(m_v, N_v / 2)``, splits an input array ``F`` of shape `(Nx, Nv)` or `(Nx, Nv, B)` into velocity-even ``F^+ = \frac{1}{\sqrt{2}}(F_{:, 1:N_v/2} + F_{:, N_v:-1:N_v/2+1})`` and velocity-odd ``F^- = \frac{1}{\sqrt{2}}(F_{:, 1:N_v/2} - F_{:, N_v:-1:N_v/2+1})`` components (or accepts a pre-split `(q, p)` `NamedTuple` of shape `(Nx, Nv ÷ 2)` or `(Nx, Nv ÷ 2, B)`), applies optional Cholesky mass factors `(Rx, Rv)` when `metric_factors` is supplied, and projects ``Q_{\mathrm{red}} = \Phi_x^T F^+ \Phi_v`` and ``P_{\mathrm{red}} = \Phi_x^T F^- \Phi_v`` to return vectorized `(q = vec(Q_red), p = vec(P_red))` of half-dimension ``n = m_x m_v``; `TransposeBilinearStiefelLayer` (`inverse_layer(l)`) is its exact right-inverse. `LowRankStiefelLayer(Nx, Nv, mx, mv; r_out = mx * mv, metric_factors = nothing)` takes a DLRA `NamedTuple` `(X = X, S = S, V = V)` of arbitrary rank ``r_{\mathrm{in}} \ge 1`` and evaluates ``Q_{\mathrm{red}} = (\Phi_x^T X) S ((V^+)^T \Phi_v)`` and ``P_{\mathrm{red}} = (\Phi_x^T X) S ((V^-)^T \Phi_v)`` in ``O(r_{\mathrm{in}}(m_x N_x + m_v N_v))`` operations without forming ``X S V^T``, matching `BilinearStiefelLayer` on ``F = X S V^T`` identically and remaining invariant under ``O(r_{\mathrm{in}}) \times O(r_{\mathrm{in}})`` gauge transformations, while `DecodeLowRankStiefelLayer` (`inverse_layer(l)`) computes the truncated SVD of ``[Q_{\mathrm{red}}\;\; P_{\mathrm{red}}]`` of rank ``r_{\mathrm{eff}} = \min(r_{\mathrm{out}}, m_x, 2 m_v)`` and QR re-orthonormalizes the lifted factors to return `(X = X_hat, S = S_hat, V = V_hat)` on the Stiefel manifold. `FastDLRATraceLoss()` evaluates ``\|X S V^T - \hat{X} \hat{S} \hat{V}^T\|_F^2`` in ``O(r^2(N_x + N_v))`` operations via Gram-matrix traces clamped at `zero(T)`. `solve!(nn, F_snapshots)` and `solve!(l, ps, F_snapshots)` initialize `Φx` and `Φv` on a `BilinearStiefelLayer` from the top-``m_x`` spatial and top-``m_v`` parity-velocity left singular vectors of `F_snapshots`. The `(q, p)` of the parity frontends is canonical only for the structure that they declare on the parity coordinates, not for the Vlasov bracket, and the docstrings say so. The tests are `test/layers/bilinear_and_low_rank_stiefel.jl`.

- **`MultiModalSymplecticAutoencoder`, `encode`, `decode`, `translate`, `CharbonnierRelativeLoss`, `IsometricRolloutLoss`, and `CrossModalLoss` add multi-modal symplectic compression and multi-modal training losses, and `HRedSys` gains reference-state shifting, reverse-mode VJP vector fields, and preallocated work buffers.** All seven new names are exported. `MultiModalSymplecticAutoencoder(frontends::NamedTuple, core::SymplecticCompression) <: SymplecticCompression` combines a non-empty `NamedTuple` of modality frontends (individual layers or `Chain`s of symplectic particle layers) whose canonical output dimension matches `core.full_dim` with a shared `SymplecticCompression` core; `encode(nn, modality, x)` (with `modality` a `Symbol` or `Val(modality)`) applies `frontends[modality]` followed by `encoder(core)`, `decode(nn, modality, ξ)` applies `decoder(core)` followed by `inverse_layer(frontends[modality])`, and `translate(nn, from, to, x)` computes `decode(nn, to, encode(nn, from, x))`, raising an `ArgumentError` on an empty or dimension-mismatched `frontends` or an unknown modality symbol. `CharbonnierRelativeLoss(; ε = 1e-3, λ_lat = 1e-2)` evaluates, for an external reconstruction `x̂`, the exact-zero Charbonnier relative reconstruction loss ``(\sqrt{\|\hat{x} - x\|_F^2 + \varepsilon^2} - \varepsilon) / \sqrt{\|x\|_F^2 + \varepsilon^2} + \lambda_{\mathrm{lat}} \|\mathrm{encode}(nn, m, \hat{x}) - \mathrm{encode}(nn, m, x)\|_F^2 / (\|x\|_F^2 + \varepsilon^2)``, and without `x̂` the same formula for ``\hat{x} = \mathrm{decode}(nn, m, \mathrm{encode}(nn, m, x))`` (supporting low-rank `(X, S, V)` inputs via `FastDLRATraceLoss`). Both forms of `CharbonnierRelativeLoss`, the cross-reconstruction term of `CrossModalLoss` and the `α_rec` term of `IsometricRolloutLoss` compare fields in the form that `decode` returns, so a pre-split pair `(q = F⁺, p = F⁻)` of a `BilinearStiefelLayer` modality is recombined into the full field first. The two halves of a pre-split pair need one element type: halves of different element types raise an `ArgumentError` naming both types, with the message `A pre-split pair (q = F⁺, p = F⁻) needs one element type, got q of element type Float64 and p of element type Float32.` `IsometricRolloutLoss(integrator; α_lat = 1.0, α_rec = 1.0, α_H = 0.0, H = nothing)` evaluates multi-step latent rollout error, decoded trajectory error, and latent Hamiltonian conservation penalty. `IsometricRolloutLoss(integrator)` has no energy term. `α_H > 0` requires `H`, and the constructor raises an `ArgumentError` without one, because a fixed latent energy such as ``\frac{1}{2}\|\hat{z}\|_2^2`` is not the energy of the system. With `α_H = 0` the loss takes no `H`, and a given `H` raises an `ArgumentError` with the message `IsometricRolloutLoss: H has no effect when α_H = 0, got α_H = 0.0 and a latent Hamiltonian H. Set α_H > 0, or pass no H.` `CrossModalLoss(mod_a, mod_b; β_align = 1.0, β_cross = 1.0)` evaluates paired latent alignment ``\|z_a - z_b\|_F^2`` plus the cross-reconstruction error ``\|\mathrm{decode}(nn, b, z_a) - x_b\|_F^2``. A negative or `NaN` weight raises an `ArgumentError`, and `x_a` and `x_b` whose latent states have different sizes, such as one sample against a batch, raise a `DimensionMismatch`. `IsometricRolloutLoss` raises an `ArgumentError` naming both element types when the data or the output of `integrator` has another element type than the network's parameters, or when `H` does so with `α_H > 0`, and `CrossModalLoss` does so for `x_a` or `x_b`. `HRedSys`, `build_v_reduced`, and `build_f_reduced` accept optional reference states `q_ref` and `p_ref` (converted to the state element type, shifting the decoder lift by ``(q_{\mathrm{ref}}, p_{\mathrm{ref}})`` and subtracting ``(q_{\mathrm{ref}}, p_{\mathrm{ref}})`` before `rs.encoder` in `integrate_reduced_system`) and `pullback_mode::Symbol = :jacobian | :vjp`, where `:vjp` evaluates ``(\nabla_\xi \Psi^{\mathrm{dec}})^T \mathbb{J}_{2N}^T [v(z); f(z)]`` in one reverse-mode pullback `Zygote.pullback(decoder, ξ)` and both modes use the preallocated buffers of `cache` (`ξ_buf`, `v_intermediate`, `f_intermediate`, and `jac_result` for `:jacobian`, with a per-element-type `IdDict{DataType, Any}` of caches for `ForwardDiff.Dual` Newton states). The default `cache` of `build_v_reduced` and `build_f_reduced` has the element type of the decoder's parameters, and the default `cache` of `HRedSys` has the element type of `ics.q`; a state of another floating-point element type than the cache's raises an `ArgumentError`. The tests are `test/architectures/multimodal_symplectic_autoencoder.jl` and `test/reduced_system/reference_shift_and_vjp.jl`.

- **The tutorial *Multi-Modal Symplectic Autoencoders* and the script `scripts/reproduction/multimodal_symplectic_autoencoder.jl` train a `MultiModalSymplecticAutoencoder` with a grid, a DLRA and a particle frontend in three stages, on synthetic 1D1V data, in `Float32` and `Float64`.** Stage I sets the bases of the grid frontend and the symplectic lift of the core with `solve!`, and the bases of the DLRA frontend start at the grid frontend's plus 0.1 times a random matrix, orthonormalized. Stage II trains the `CharbonnierRelativeLoss` of the grid modality, `CrossModalLoss(:dlra, :grid)` and the error of the particle states translated from the grid modality, with `CompositeMethod(; manifold = FactoredStiefelAdam(), array = Adam())`. Stage III integrates the reduced system of a pendulum Hamiltonian on the frontend coordinates with `HRedSys`, `ImplicitMidpoint()`, `pullback_mode = :vjp` and the background as `q_ref, p_ref`. The script asserts that the projection error after Stage I is below `1e-2`; that Stage II halves the sum of the reconstruction and `CrossModalLoss` terms and keeps every Stiefel leaf orthonormal to `50 eps(T)`; that halving the time step divides the largest energy error by 3 to 5; and that the decoded initial field equals the snapshot to the Stage I projection error. `test/integration/multimodal_pipeline.jl`, in the group `slow`, runs the stages and four defects of them, each of which one of these assertions catches, and checks that the cross-reconstruction term of `CrossModalLoss` alone halves its value where a cycle term in its place does not. The data test the pipeline, not the physics. The script needs `GeometricOptimizers` 0.9.2 for `FactoredStiefelAdam`. The tutorial links `FactoredStiefelAdam` into the `GeometricOptimizers` manual, whose committed inventory, at v0.9.2, holds it.

- **`flatten_system_parameters`, `concatenate_array_with_parameters`, `assign_q_and_p` and `check_forcing_type` are `public` and documented, and are not exported.** [HamiltonianNeuralNetworks.jl](https://github.com/JuliaGML/HamiltonianNeuralNetworks.jl) calls the four functions by their qualified names, so they are part of the API of this package. Each has a docstring that names its methods, what they return and what they throw, in the *Library Functions* section of the neural network integrators, SympNet and tensors pages; `using GeometricMachineLearning` does not bring them in.

### Changed

- **`SymplecticAttentionQ` and `SymplecticAttentionP` accept a single sample.** A `(q, p)` `NamedTuple` of vectors, and a plain vector, are reshaped to one column, passed through the matrix method and returned as vectors, so the forward layer accepts the same inputs as its inverse. On `main` a `NamedTuple` of vectors and a plain vector raised `MethodError: no method matching _custom_transpose(::Vector{Float64})`. The test is `test/layers/symplectic_attention.jl`.

- **`SymplecticAutoencoder` builds with one encoder or decoder block, and names the limit when there are too many.** `compute_iterations_for_symplectic_system`, which `SymplecticAutoencoder` and `WeightTiedSymplecticAutoencoder` share, divided by `n_blocks - 1` and raised `DivideError` for `n_blocks = 1`; it now returns `[reduced_dim, full_dim]`, one block. A block count whose spacing `(full_dim - reduced_dim) ÷ 2 ÷ (n_blocks - 1)` rounds to zero raised Base's `ArgumentError: step cannot be zero`, and now raises an `ArgumentError` that names the largest allowed count: `SymplecticAutoencoder(8, 4; n_decoder_blocks = 4)` gives "n_blocks (4) must be at most 3 for full_dim (8) and reduced_dim (4).", and a block count below 1 gives "n_blocks (0) must be at least 1.". As before, the `SymplecticAutoencoder` constructor accepts these block counts, and the error is raised when the network is built. The tests are `test/architectures/symplectic_autoencoder_tests.jl` and `test/architectures/weight_tied_symplectic_autoencoder.jl`.

- **`VolumePreservingAttention` computes the Cayley transform with the kernel `tensor_cayley` at every sequence length, 0 included, and on device arrays; the batch inverses are deleted.** `tensor_cayley(C)` is internal and not exported. It computes `(I + Cₖ)⁻¹(I − Cₖ)` for every slice `k` by row-pivoted Gauss–Jordan elimination, one work item per slice. Its `rrule` computes `C̄ = −(I + Λ)ᵀ Λ̄ (I + Λ)ᵀ / 2` from `Λ` alone, with no second solve and no identity tensor.

  `cpu_inverse`, its `rrule` and `cpu_tensor_cayley` are deleted, and so are the closed forms `tensor_cayley2` to `tensor_cayley5`, the symbolic inverses `tensor_inverse2` to `tensor_inverse5` with their pullback, the identity tensor `init_output`, and `scripts/utilities/inverse_generator.jl`. This closes known issues C18 and K16, which leave `KNOWN_ISSUES.md`.

  New tests: `test/kernels/cayley.jl` checks the kernel's orthogonality and value, and its pullback against a central difference, for N = 2 to 8. `test/layers/volume_preserving_attention.jl` checks the layer's forward pass and gradients for N = 2 to 8, on the host and on a `JLArray`. `test/devices/jlarray.jl`, `test/devices/metal.jl` and `test/quality/jet.jl` reach the kernel, the last in `Float16`, `Float32` and `Float64`.

  The closed forms went because the kernel is not meaningfully slower. Against them, on 1000 skew slices of size N = 2 to 5 on an Apple M-series CPU under load, the kernel's forward time lay between 0.83 and 1.42 of theirs and its backward time between 0.40 and 0.57. On Metal, in `Float32`, the forward ratio lay between 0.28 and 1.28 and the backward ratio between 0.44 and 0.99. These are two cold CPU runs and four warm Metal runs, and one Metal ratio moved by up to 4.6× at N = 2, so the figures are noisy; no ratio exceeded 2.

  The orthogonality check in `test/kernels/cayley.jl` compares the kernel's `‖ΛₖᵀΛₖ − I‖∞` with that of the pivoted reference `(I + Cₖ) \ (I − Cₖ)`, for N = 2 to 8, both element types and two scales, on three input sets. The ratio of the kernel's error to the reference's is held to a limit of 4 on all three sets. On the two exactly skew sets the kernel's error must also lie within `10·n·eps(T)·(1 + ‖Cₖ‖₂²)`; on the `:skew_sym` set, where `C` is skew only to rounding, the ratio is the only check. The value rows compare each `Λₖ` with a `BigFloat` solve rounded to `T` on the same three sets.

- `Pkg.test()` no longer runs the doctests. `test/quality/doctests.jl` is now the group `doctests`, which an empty `ARGS` does not run; `Pkg.test(test_args = ["doctests"])` runs it. In CI the Doctests job stays their runner, so the test matrix no longer runs them a second time.
- **CI uploads coverage from the `Julia 1 - ubuntu-latest` job instead of `Julia min`, and a test job saves the Julia cache only when it succeeds.**
- **The package needs Julia 1.12 or later** (`[compat] julia = "1.12"`, was `"1.11"`). The floor comes from `[compat] GeometricOptimizers = "0.9.2"`: every GeometricOptimizers 0.9 release has `julia = "1.12"`. It also closes #327, a `StackOverflowError` in type inference of the gradient of an `LNNLoss` on Julia 1.11.9, where the overflow came from SymbolicUtils 4.49.0's `rrule` for `SymbolicUtils.Code.create_array`; it failed the `Julia min` jobs on macOS and Windows in the *Lagrangian Neural Network* testset from 2026-10-01, and every testset after it never ran there. That loss now ships in LagrangianNeuralNetworks.jl, not here, so the floor does not rest on it.
- **`test/Project.toml` has no `[compat]` entry for a dependency of the package.** The entries for AbstractNeuralNetworks, GeometricOptimizers, KernelAbstractions, LinearAlgebra, NeuralNetworkParameters, Random and Zygote are gone: the test environment contains the package, so the bounds of `Project.toml` apply there, and an entry in `test/Project.toml` can only repeat or narrow them. `NeuralNetworkParameters = "0.3"` was narrower than the package's `"0.3, 0.4"`.
- **The test suite follows one flat layout.** `test/runtests.jl` is one list of `@safetestset "<label>" include("<path>")` lines in the groups `core`, `slow` and `metal`, selected by `ARGS`; with no arguments it runs `core` and `slow`, and `metal` too on an Apple-silicon Mac, so `Pkg.test()` and CI run every test they ran before. The 14 nested `test/<subject>/runtests.jl` drivers are gone. A test file sits where the source it tests sits: `test/attention/` and `test/transformers/` went into `test/layers/`, `test/architectures/` and `test/kernels/`; `test/reduced_order_modeling/` into `test/architectures/` and `test/reduced_system/`; the tests that span the package, the docstring examples among them, into `test/integration/`; and `aqua.jl`, `exports.jl` and `reachability.jl` into `test/quality/`. `test/docstrings/layers_and_architectures.jl`, named in *Added* above, is now `test/integration/docstrings/layers_and_architectures.jl`. `test/layers/sympnet_upscaling.jl` is in `slow`. Thirteen files that drew random numbers without a seed now call `Random.seed!(1234)`. The shared helper of the two gradient-structure tests is `test/helpers/network_parameters_gradient_structure.jl`, and its `@test_broken` names issue #319.
- **The doctests run in the test suite.** `test/quality/doctests.jl`, in the `slow` group, runs `doctest(GeometricMachineLearning)` as the `Doctests` job of `CI.yml` does. `Documenter` joins `test/Project.toml`, with no `[compat]` bound, as a test-only dependency.
- **The test suite compiles less.** `test/layers/sympnet_upscaling.jl` checks its three symplectic identities on 12 pairs `(N, N2)` instead of all 120 with `N` in `2:2:20` and `N2` in `(2N):2:(4N)`: `(2, 4)`, `(2, 6)`, `(2, 8)`, `(4, 10)`, `(6, 12)`, `(6, 20)`, `(8, 24)`, `(10, 30)`, `(12, 36)`, `(14, 42)`, `(20, 40)` and `(20, 80)`. They keep the smallest pair, `N2 = 2N`, `N2 = 4N`, `N2` not a multiple of `N`, and the largest `N`. The layers carry the sizes in their types, so each pair is a new compilation (about 1.3 s per pair, not once per file as the [0.8.0] entry assumed); the file has 36 assertions instead of 360, and takes 19.7 s cold; it stays in `slow`. Every `core` file takes at most 37.9 s cold. The times are cold, from one fresh Julia process that runs the `core` files in the order of `test/runtests.jl` (and from one fresh process for the file named), on an Apple M4 Max with Julia 1.13.1, at a load average below 4 at the start.
- **The optimizer reads `show_progress` as a `Bool`** instead of comparing it with `== true`. A non-`Bool` value now raises a `TypeError`: before, `nothing`, `0` or a string hid the progress bar with no error, and `1` or `1.0` showed it. Every call in the tests and the manual passes `false`, and every call in `scripts/` passes `true`.
- **fatou reports no finding in `src/` or `test/`.** Only tests and one lint suppression changed; no behaviour of the package changed. `test/layers/multi_head_attention_stiefel_setup.jl` defined `check_setup(ps::NetworkParameters)` twice, and the later method silently replaced the `mapparameters` one, which never ran. The later method is deleted, and the test now asserts that the matrix method of `check_setup` runs once per leaf of the parameters, counted with `foldparameters`. The unused destructured values `Σ`, `Vt` and `Ũ₂` in `test/optimizers/psd_optim.jl` and `test/optimizers/svd_optim.jl` are now `_`; those files check `Ũ₁` and `Ũ₃` and never checked `Ũ₂`. The unreachable `new{…}(…)` after the `error` in the `GeneralizedHamiltonianArchitecture` constructor stays, because it records the field order for the future constructor, under `# fatou-ignore unreachable-code`.
- **Three test files left the top level of `test/`**, because a test file sits there only where it mirrors `src/<name>.jl`. `test/norm_eltype.jl` tests `_norm` of `src/utils.jl` and is now `test/utils.jl`; `test/map_to_cpu_tests.jl` tests `src/map_to_cpu.jl` and is now `test/map_to_cpu.jl`; `test/documented_defaults.jl` tests the keyword defaults of `src/layers/symplectic_attention.jl`, `src/architectures/symplectic_transformer.jl` and `src/architectures/standard_transformer_integrator.jl`, whose deepest common directory is `src/` itself, and is now `test/integration/documented_defaults.jl`. Only the paths in `test/runtests.jl` changed; the labels, groups and order are the same.
- **The matrix and tensor products are one internal product, `_mul`.** `src/kernels/mul.jl` defines `_mul(W, x)` as `W * x` for a vector or matrix `x`, so a structured weight is multiplied by its own `*`, and as one GEMM over `reshape(x, size(x, 1), :)` for a 3-tensor `x`; `_mul(x3, W)` as one GEMM between two `permutedims` of `x3`; and `_mul(x3, y3) = tensor_tensor_mul`. It replaces `mat_tensor_mul` and `mat_tensor_mul!`, `tensor_mat_mul` and `tensor_mat_mul!`, `symmetric_mat_mul`, `symmetric_mat_right_mul`, `lo_mat_mul`, `up_mat_mul`, `skew_mat_mul`, `tensor_transpose_mat_mul`, `custom_mat_mul`, `_custom_mul`, `_matrix_cotangent` and the Stiefel methods of `mat_tensor_mul`, together with their kernels and rrules. `custom_vec_mul` is `.*` now, and `vec_tensor_mul` and `tensor_scalar_product` are gone; a broadcast, and Zygote's rule for it, replaces them. A `SymmetricMatrix`, `SkewSymMatrix`, `StrictlyLowerTriangular` or `StrictlyUpperTriangular` weight is made dense once per call, as `W * one(W)` on its own backend, in a 3-tensor left product and in every right product; a vector or matrix `x` in a left product takes the weight's own `*` instead. A structured matrix as the right argument of a left product is made dense the same way. Its gradient reaches the storage through GeometricOptimizers' `ProjectTo` and NeuralNetworkParameters' `storage_gradient`. A short rrule on `_mul(::Adjoint, x)` keeps the cotangent of a `Matrix` parameter that is used as `W'` a `Matrix`, at every rank of `x` and for a Stiefel leaf. `ManifoldLayer`, `ResNetLayer` and `VolumePreservingFeedForwardLayer` each have one `x::AbstractArray` method in place of a matrix method and a tensor method. `tensor_transpose`, with its kernel and rrule, is gone: callers write `permutedims(x, (2, 1, 3))`. The four kernel files that survive lose the file-top strings that described the removed kernels. No exported name changes, so this is not a breaking change.

  Measured with `scripts/utilities/product_timings.jl` at 10×10×1000, in µs, before → after. The script's `x` is a 3-tensor, so this table does not cover a vector or matrix `x`. The before column is the same script run at `2a63f26a` with the old names, `mat_tensor_mul` for the left product and `tensor_mat_mul` for the right, with base and branch processes alternated. BLAS ran on one thread. Each variant ran in five fresh processes, each doing one warm-up and taking the minimum of 100 calls, and the table gives the median of the five. The backward column is `Zygote.gradient` through a `NetworkParameters`. The machine was an Apple M-series with Julia 1.13.1, GeometricOptimizers 0.9.0, NeuralNetworkParameters 0.5.2 and Zygote 0.7.13, shared with other work, at a load average between 8 and 37.

  | variant | T | forward | backward |
  |:--|:--|--:|--:|
  | left, Matrix | Float32 | 350.2 → 66.6 | 773.1 → 231.0 |
  | left, Matrix | Float64 | 345.2 → 83.2 | 779.0 → 282.2 |
  | left, SymmetricMatrix | Float32 | 602.4 → 70.1 | 2567.8 → 237.5 |
  | left, SymmetricMatrix | Float64 | 592.3 → 85.1 | 2529.0 → 286.3 |
  | left, SkewSymMatrix | Float32 | 534.0 → 71.7 | 4700.2 → 236.4 |
  | left, SkewSymMatrix | Float64 | 528.6 → 84.3 | 4709.5 → 279.9 |
  | left, StrictlyLowerTriangular | Float32 | 318.0 → 63.8 | 3421.3 → 237.6 |
  | left, StrictlyLowerTriangular | Float64 | 312.8 → 84.0 | 3420.0 → 280.1 |
  | left, StrictlyUpperTriangular | Float32 | 302.8 → 68.8 | 1462.0 → 229.3 |
  | left, StrictlyUpperTriangular | Float64 | 303.9 → 90.3 | 1427.5 → 288.0 |
  | right, Matrix | Float32 | 350.8 → 99.6 | 794.7 → 300.2 |
  | right, Matrix | Float64 | 346.2 → 122.8 | 785.4 → 370.4 |
  | right, SymmetricMatrix | Float32 | 534.0 → 86.9 | 7919.9 → 279.1 |
  | right, SymmetricMatrix | Float64 | 538.3 → 121.5 | 8022.2 → 355.3 |
  | `tensor_mat_skew_sym_assign` pullback (C15) | Float32 | — | 8365.5 → 8315.0 |
  | `tensor_mat_skew_sym_assign` pullback (C15) | Float64 | — | 8387.2 → 8354.8 |

- **A pair of layers or architectures that differed in one choice shares one method, and the outputs do not change.** One function, `_shift(Val(C), z, f)`, adds `f` of one half of a `(q, p)` input to the other half, so `src/layers/sympnets.jl` has three forward methods on a `(q, p)` input where it had six, `src/layers/symplectic_attention.jl` two where it had four, and `src/layers/linear_symplectic_attention.jl` one where it had two. Each `Bool` keyword of `VolumePreservingAttention`, the two volume-preserving feedforward layers, `SymplecticAttentionQ`/`SymplecticAttentionP` and `SymplecticAutoencoder` picks its type parameter in one expression. The two volume-preserving feedforward layers have one `initialparameters` where they had four. `MultiHeadAttention` has one `initialparameters` for both weight kinds, and it draws in the same order as before: head by head, and in each head the query, the key and the value projection, so no seeded value moves. Its forward pass still finds each head by its name `head_i`, but takes the names from a tuple that is built once for each number of heads, where it built `Symbol("head_", i)` for every head on every pass; at `4c4a8320`, 1000 passes of a two-head layer allocated 384 000 B more than the same products with constant keys (Julia 1.13.2). `LASympNet` has one `Chain` method where it had four; one `_gradient_layers` builds the alternating gradient layers of `GSympNet`, `LinearSymplecticTransformer` and `SymplecticTransformer`, and replaces the two methods of `_make_block_for_initialization`; the `DataLoader` constructors of `LASympNet`, `GSympNet` and `ClassificationTransformer` call the dimension constructors; and one `encoder` and one `decoder` serve every `AutoEncoder` that is not a `SymplecticAutoencoder`. Every type argument under `src/layers/` is spelled `::Type{T}`, and the aliases `LinearLayerQ` and `LinearLayerP` no longer name an unused third parameter, which Julia drops from an alias anyway. The outputs of 27 layer cases, 13 architecture cases and the encoders and decoders of two autoencoders, each in `Float32` and `Float64`, are compared at 16 ULPs of the largest magnitude of the pinned vector with the outputs that `4c4a8320` gives for the same seeds and inputs, in `test/layers/layer_pins.jl` and `test/architectures/architecture_pins.jl`; `test/architectures/forward_inference.jl` checks that the forward pass of every exported architecture with a chain infers, `StandardTransformerIntegrator(32)` with its default of 32 heads among them. This closes known issue C19, which leaves `KNOWN_ISSUES.md`.

- **The kernels that zero their output are gone, and `tensor_mat_skew_sym_assign`'s pullback allocates without zeroing.** After the deletions in the entry above, the only zeroed buffers left under `src/kernels/kernel_ad_routines/` were the two of `tensor_mat_skew_sym_assign`'s pullback. Both kernels assign every element once over `ndrange = size`, so both now use `similar` or `KernelAbstractions.allocate`, and no accumulating rule remains. This closes known issue C15, which leaves `KNOWN_ISSUES.md`.

- **The reduced vector fields of an `HRedSys` evaluate the decoder one evaluation fewer per call.** `v_reduced` and `f_reduced` took the decoded point from one call of the decoder and its Jacobian from a second call inside `ForwardDiff.jacobian`; one `ForwardDiff.jacobian!` into a `DiffResults.JacobianResult` now gives both. The decoder runs once per chunk of the Jacobian: once up to a reduced dimension of 12, ForwardDiff's default chunk threshold, and once per further chunk above it. The saving is therefore one evaluation per call at every size, the separate value call of the old code. DiffResults joins `[deps]` with the `[compat]` bound `"1.1"`, because every ForwardDiff 1.x requires DiffResults 1.1 or later, so a floor of `"1.0"` never resolves; it was already in every manifest, through ForwardDiff. Neither package declares the names this reaches public, so `ForwardDiff.jacobian!` and `DiffResults`' `JacobianResult`, `jacobian` and `value` join the list of non-public qualified accesses in `test/quality/aqua.jl`, which holds 7 names where it held 4; its `:jacobian` is now DiffResults' function, where it was ForwardDiff's. A call of `v_reduced` with the decoders of `test/reduced_system/reduced_system.jl` takes 2.19 µs where it took 3.56 µs for the `SymplecticAutoencoder` and 0.48 µs where it took 0.68 µs for `PSDArch` (median of 21 samples, warm, Julia 1.13.2, one BLAS thread, against `0753a94c`), and at `(q̃, p̃) = (0.3, 0.7)` its values agree with the old code to round-off, and at that point with the test decoders they are bit-identical in `Float64` and `Float32`. The cold run of that test file does not change: about 42 s on both commits, more than half of it in loading the packages, in `hodeproblem()` and in integrating the full system. The decoded `q` and `p` reach `v_full` and `f_full` as views into the `DiffResults` value, so a full vector field must accept an `AbstractVector`, as the vector fields of GeometricProblems do. This closes known issue C14, which leaves `KNOWN_ISSUES.md`.

- **Every numeric test that ran one element type now runs both, and reads the element types from one tuple.** `test/helpers/eltypes.jl` holds `const REAL_ELTYPES = (Float32, Float64)`; a test loops over it rather than over a literal, so one line sets the precisions of the suite, and the literal `(Float32, Float64)` occurs three times under `test/` — the definition and the two loops that walk ordered pairs of the two types, `test/kernels/kernel_pullbacks.jl` and `test/integration/mixed_precision_training.jl`. A test file that fixed `Float64` now runs `Float32` too, and the other way round, and asserts the `eltype` of a value it computes against the file's `T`. Tolerances are written in the file's `T` — `eps(T)`, `sqrt(eps(T))`, `100 * sqrt(eps(T))` — so a `Float32` run is held to a `Float32` bound. The convergence tests `test/optimizers/svd_optim.jl` and `test/optimizers/psd_optim.jl` seed before each call, so a call does not inherit its predecessor's stream. `test/optimizers/adam_with_learning_rate_decay.jl` builds its `DataLoader` per element type and loops both of its training testsets over `REAL_ELTYPES`. `test/reduced_system/reduced_system.jl` asserts the ordering of `projection_error` under `ImplicitMidpoint()` and `ExplicitMidpoint()`, with both `reduction_error`s finite under `ImplicitMidpoint()`, in both precisions, and its divergence-free testset runs over `REAL_ELTYPES` too; the `reduction_error` ordering and the `compare_reduction_error` keyword that produced it are gone, because the reduced system of an untrained `SymplecticAutoencoder` comes back `NaN` under an explicit integrator and `NaN` orders against nothing. This closes known issue K10, which leaves `KNOWN_ISSUES.md`. C21 stays open: the projection-error ordering is one seeded draw, and it fails for some seeds in each element type.

### Fixed

- **Aqua's `unbound_args` check passes on Julia nightly.** The `integrate` method for a `NeuralNetworkIntegrator` on `(q, p)` initial conditions, in `src/architectures/neural_network_integrator.jl`, took `ics::BT` with `BT <: NamedTuple{(:q, :p), Tuple{AT, AT}}` and `AT <: AbstractVector{T}`. `T` sat only inside the bound of `AT`, which sat only inside the bound of `BT`, and the body reads `T` to allocate the trajectory. Julia 1.14's `Test.detect_unbound_args` reports such a method; 1.11 to 1.13 do not. The argument is now `ics::NamedTuple{(:q, :p), Tuple{AT, AT}}` with `where {T, AT <: AbstractVector{T}}`: `AT` occurs in the argument type, so `T` is one step away and bound. The two signatures are the same type, so dispatch does not change. The `(q,)` method just above it takes `ics::NamedTuple{(:q,), Tuple{AT}}` in the same way, also with no change to its type. This closes *B9*, and the `nightly` CI job's Aqua testset no longer fails. Seven other methods in `src/` have parameters one level deep in the signature — each in the bound of a type variable appearing in an argument type — and are bound by `Base.Compiler.constrains_var`; nightly does not report them.

### Documentation

- **The *GPU Support* section of `docs/src/index.md` names the two device paths the suite now tests**, where it said that nothing on the GPU path was tested.
- **The manual's 27 TikZ figures and its logo come from [GeometricFigures](https://juliagni.github.io/GeometricFigures.jl/), and `docs/src/tikz/` with its 65 sources is gone.** Each page links the published light and dark SVG of a figure, and the 300-dpi PNG of the Grassmann sampling figure; `docs/make.jl` loads GeometricFigures' `figures.css` as a remote asset to show the one that the theme needs, and `extra_styles.css` loses its two `prefers-color-scheme` image rules. `make.jl` downloads the logo, and a failed download throws. Documenter's LaTeX writer does not fetch a remote image, so for `latex_output` `make.jl` downloads the light PDF of each figure that the `.tex` files name into `docs/build/` and puts the file name in place of the URL; `Latex.yml` and `docs/Makefile` no longer build the TikZ sources, and `docs/Makefile` drops its `latex_no_images`, `latex_no_pdf_no_images` and `html_no_images` targets: `latex`, `latex_no_pdf` and `html` run their recipes. `docs/check_references.jl` runs at the top of `make.jl`, before `makedocs`, and throws on an unresolved reference instead of calling `exit`; `test/quality/docs_make_checks_references.jl` checks that a bad `@ref` in a docstring stops `make.jl` there. `.github/workflows/Documenter.yml` is the canonical template again, without its TeX, TikZ and reference-check steps.
- **The manual documents `_mul` in place of the removed products.** `docs/src/arrays/tensors.md` lists `GeometricMachineLearning._mul` where it listed nine `@docs` lines for the old products, and its docstring carries the doctests of the old `mat_tensor_mul` and `tensor_mat_mul`, a left and a right product. The *GPU Support* section of `docs/src/index.md` is updated to match.
- **No comment or docstring in `src/` states a release, a version or an issue number any more: the module header's import justifications are cut to the fact each one keeps, and `KNOWN_ISSUES.md` is re-checked entry by entry against the code.** C16 now counts the implicit imports: 33 names arrive through ten bare `using` statements, which ten modules export and eleven modules own, and its title and evidence say that three of ExplicitImports' checks run with a list of names, `no_stale_explicit_imports` with `update!` on its ignore list. The gate comment in `test/quality/aqua.jl` gives the same counts. C6 locates the three MNIST PDFs at `docs/src/tutorials/mnist/*.pdf` and says that they were added to and untracked from the tree in history, that eight commits of `origin/main` still carry their blobs, and that no build compiles them. K4's line number is corrected. In `docs/make.jl`, the comments on the InterLinks inventory, the Manifolds chapter, the optimizer page, the LaTeX chapter list and the tutorial weight files state what each one does now; the manual's GeometricOptimizers inventory is regenerated at v0.9.2, the floor of the `[compat]` entry `"0.9.2"`, and the comment beside it no longer says that the URL is fetched.

## [0.8.0] — 2026-09-21

**The traversal of a parameter set now belongs to the package that owns the parameters, and the
traversal of a `NamedTuple` belongs to `Base`.** 0.6.0 handed the HDF5 walk over to
[NeuralNetworkParameters.jl][nnp] and `GeometricOptimizers`; this release finishes the job for the
remaining walks. `map_to_cpu` becomes one walk, `apply_toNT` turns out to have been `Base.map` all
along, and `_eltype` turns out to have been a hand-rolled `parameter_eltype`.

**Most of the rest is a whole-package audit, closed.** Nine of the twelve type piracies are gone,
three of them on `Base`; thirty-two names under `src/` that had no user anywhere are gone, and with
them `legacy/`, `src/backends/` and the whole `train!` subsystem; a `Float32` network stays
`Float32` through training, `_norm` and the optimizer cache; and the advertised GPU support works
on a device, where five architectures threw at construction. This release deletes far more than it
adds, so read *Removed (breaking)* before upgrading.

**It also makes the optimizer cache immune to a change coming in `GeometricOptimizers`**, which is
the half of this release with no visible effect today — see *Fixed*.

**Requires `GeometricOptimizers` 0.8**, which is where the GPU half of this release comes from: 0.8
deletes `assign_columns`, so the three manifold layers draw their initial weight through
`orthonormal_columns` rather than a host `qr!`, and it gives the triangular types and
`StiefelProjection` the kernel products a device needs. 0.7 does not resolve against the `src/`
this release ships. See *Dependencies*.

### Removed (breaking)

- **Nine of the package's twelve type piracies are deleted, and three of them were on `Base`.**
  Aqua's `piracies` count goes from 12 to 3, and `test/aqua.jl` asserts the new number. What
  remains is the three `Dense`/`Linear` three-axis functors of *B7*, which are an API question
  rather than a deletion.

  **The three on `Base` changed every Julia process that loaded this package**, which is what makes
  removing them breaking for a caller who had come to rely on them:

  | method | `src` | with GML, before |
  |:--|:--|:--|
  | `+(::Float64, ::Tuple{Float64})` | `utils.jl:33` | `1.0 + (2.0,)` returned `3.0`; a `MethodError` without the package |
  | `+(::Vector{Float64}, ::Tuple{Float64})` | `utils.jl:39` | `[1.0] + (2.0,)` returned `3.0` — a **scalar**, silently discarding every element but the first |
  | `isapprox(::@NamedTuple{q, p}, ::@NamedTuple{q, p})` | `utils.jl:104` | `(q = …, p = …) ≈ (q = …, p = …)` returned a `Bool` |

  The two `+` methods had no caller in `src/`, `ext/`, `test/`, `docs/` or `scripts/`, and the
  second was wrong on its own terms. The `≈` had exactly one, in `test/arrays/poisson_tensor.jl`,
  which now compares the two fields instead. A caller who wants the old behaviour writes
  `a.q ≈ b.q && a.p ≈ b.p`.

  **The other six are the `add!` family on `GeometricOptimizers`' structured matrix types** —
  `SkewSymMatrix`, `SymmetricMatrix`, the triangular family and the two Lie-algebra-horizontal
  lifts — together with the `AbstractVecOrMat` base case they recursed into. `src/arrays/gml_extensions.jl`
  is deleted with them, as is the `import AbstractNeuralNetworks: add!` that made them piracy in
  the first place.

  This corrects what *B7* said about them. That entry called four of the six load-bearing, because
  the upstream generic is a `CanonicalIndexError` on those types. The reasoning is right and the
  conclusion is not: **nothing called them.** `add!` had no occurrence in `src/`, `ext/`, `test/`,
  `docs/src` or `scripts/` beyond the definitions and their own recursion, and
  `AbstractNeuralNetworks` itself calls only the two-argument form on plain arrays. A caller who
  wants these reaches `GeometricOptimizers`, which defines the identical set against its own
  generic.

  **`add!` is no longer exported, but it was until recently, and the deleted file's comment was
  stale rather than wrong.** That comment read "It is exported by GML and has been since 0.1".
  `export _add, apply_toNT, add!` stands at v0.5.0 and v0.6.0, and at v0.4.8 with
  `split_and_flatten` beside it; the export went **earlier in this same release**, which is the
  change recorded under *Removed (breaking)* as "`_add` and `add!` are gone from the export list".
  So at this branch's base `:add! ∉ names(GeometricMachineLearning)` and the module file imports
  the generic without re-exporting it — which is why deleting the methods is safe — but a 0.6.0
  caller could reach them by name. That is what keeps this entry under a breaking heading.

  `AbstractTriangular` goes from the module file's imports with them: it was there for
  `gml_extensions.jl` and for nothing else.

- **`PoissonTensor`'s `Base.:*` and `Base.getindex` no longer claim every argument type.** The
  three array methods of `*` take `StridedVector`, `StridedMatrix` and `StridedArray{T, 3}` in
  place of the `Abstract…` equivalents, and `getindex` takes `Union{Int, Colon, AbstractVector{<:Integer}}`
  indices in place of untyped ones. The second type parameter is constrained to `AT <: AbstractMatrix{T}`
  at the same time.

  **The `getindex` narrowing forwards bulk indices whole**, so `𝕁[1:2, :]` and `𝕁[:, 1]` work on a
  GPU backend exactly as they do on a CPU backend — the wrapped array receives the whole index and
  answers or throws with no scalar indexing in between. This was measured on a real Apple GPU
  (`MetalBackend()`, `MtlArray`, `Float32`), where both operations return the correct value.

  **The breaking part comes from the `*` narrowing on the CPU side.** On a non-strided CPU
  right-hand side a call falls back to Julia's generic `AbstractMatrix` multiply, which gives the same
  result — `PoissonTensor` carries `getindex` and `size` and is the matrix it claims to be, and `𝕁 *
  (q; p) = (p; -q)` either way — but gives up the fast path: 48 scalar index reads for a 4×3 argument
  where the strided path reads none. A 3-tensor has no generic fallback, so a non-strided one is now a
  `MethodError`; nothing in this repository passes one. `StridedArray` covers `Array`, a strided
  `SubArray`, and the GPU arrays, since `CuArray` and `MtlArray` are `DenseArray`s. An `Adjoint` or a
  `Transpose` of a `Matrix` is **not** strided and takes this fallback path.

  **On a GPU backend, the `*` narrowing is now closed by a package extension.** `ext/GPUArraysCoreExt.jl`
  adds three methods for `*(::PoissonTensor{T}, ::AnyGPUVector{T})`, `AnyGPUMatrix{T}` and `AnyGPUArray{T, 3}`;
  they restore the fast path for wrapped GPU arrays — `view(A, [1, 2, 3, 4], :)` and `A'` — which do not
  satisfy `Strided…` and would otherwise raise "Scalar indexing is disallowed." on a device. `AnyGPUArray`
  is the union of `AbstractGPUArray` and `WrappedGPUArray`, the latter being what covers the non-strided
  wrapping cases; the extension adds no ambiguity to the 1-ambiguity total measured in a cold process with
  Zygote, GeometricIntegrators and HDF5 loaded (the configuration `test/aqua.jl` runs in). This was verified
  on an Apple GPU (`MetalBackend()`, `MtlArray`, `Float32`), where `𝕁 * view(A, [1, 2, 3, 4], :)` and
  `𝕁 * B'` both return the correct value. The `(q, p)` `NamedTuple` method is untouched.

  What it buys is under *Fixed*.

- **Thirty-two names under `src/` had no user anywhere, and are gone** — twenty-five removed from
  files that survive, and seven that went with the five files below. `src/` goes from 82 files and
  9,022 lines to 76 and 8,732. Eighty-nine of the 290 lines moved rather than went — see the kernel
  generator under *Changed*. The count is of names rather than of methods, because several of them
  are a generic with two, three or four arms and a method count would say more about how they were
  written than about how much is gone.

  **The breaking part is two exported names**, `UnknownProblem` and `NothingFunction`, which stood
  in the module file under the comment `# are these needed?`. The answer is
  no, and the evidence is that the comment's own question had two occurrences in the repository: the
  definition and the export. `NothingFunction`'s only reader was `is_NothingFunction`, which nothing
  called either. Both types are removed with the export.

  **The thirteen removed imports are the second breaking part**, because an `import` in the module
  file makes a name resolve as `GeometricMachineLearning.<name>` whether or not the package exports
  it. Dropping them closes thirteen such paths. Two had users in this repository, and this branch
  repairs all ten occurrences: four `GeometricMachineLearning.layer` in
  `test/layers/sympnet_upscaling.jl`, four more in
  `scripts/verification/sympnet_upscaling_symplecticity.jl` and two
  `GeometricMachineLearning.Ω` in `test/docstrings/manifolds.jl` now name
  `AbstractNeuralNetworks.layer` and `GeometricOptimizers.Ω`, which is where both are defined. The
  other eleven had no user here, so an outside caller is the only one that can notice. What does
  *not* change is dispatch: no removed definition extends a foreign generic, so no name that
  survives resolves to a different method.

  **Five files, none of them included from anywhere or included and never called:**

  | file | what it held |
  |:--|:--|
  | `kernels/vector_matrix.jl` | `vec_add!`, 5 lines, never `include`d — and written in **CUDA.jl** syntax (`threadIdx().x`) for a package that does not depend on CUDA |
  | `kernels/tensor_transpose_tensor_transpose_mul.jl` | a closed cluster: the kernel launched only from the wrapper, the wrapper called only from the constructor, and the constructor's only other occurrence the `include` string |
  | `data_loader/matrix_assign.jl` | `draw_batch!`, uncalled — and carrying a latent index bug, `Int.(ceil.(rand(T, n) * n_params))` yielding index **0** whenever `rand` returns 0, exactly 1 draw in 2,048 at `Float16` — `rand(Float16)` is uniform over the 2,048 multiples of `2^-11` in `[0, 1)`, and 0 is one of them |
  | `architectures/fixed_width_network.jl` | `struct FixedWidthNetwork <: Architecture end`, and nothing else |
  | `architectures/variable_width_network.jl` | `struct VariableWidthNetwork <: Architecture end`, and nothing else |

  **`tensor_exponential` goes but its file stays**, because `init_output` below it is live —
  `tensor_cayley.jl` calls it five times and `cpu_inverse.jl` once — and `init_output` is in turn
  the only caller of `assign_ones!` next to it. That also retires an unbounded
  `while true`: the Taylor series had no iteration cap, so an input converging more slowly than
  `eps(T)` would not have terminated.

  **The rest, by where they were.** `src/utils.jl` loses 63 of its 167 lines, 38 % —
  `is_NothingFunction`, `∞`, `next`, `tuplejoin`, `rdevelop`, `develop`, `_tuplediff`, `_add`,
  `write_ones_kernel!`, `_similar`, `type_without_brace` and `center_align_text`, leaving 104.
  `_similar`'s three methods had exactly two call sites and both were inside itself. Elsewhere:
  `assign_batch_kernel!` and `assign_output_kernel!` (`data_loader/tensor_assign.jl`, both `@kernel`
  and never launched — `data_loader/batch.jl` carries its own pair for that job); the `AbstractCache`
  backward-compat alias, whose export went in 0.5.0 (`optimizers/optimizer.jl`); `default_retr`
  (`layers/psd_like_layer.jl`, also a non-`const`, untyped module global, so a performance trap as
  well as dead); `SymplecticDimensionChange` (`architectures/autoencoder.jl`);
  `ClassificationTransformerLoss` and its functor (`loss/losses.jl`, never constructed, its docstring
  already commented out, and the line that would have cropped the output to the classification
  dimension commented out too); the deprecated `Gradient` constructor that `@warn`ed on every call
  (`layers/sympnets.jl`); and `∇L`, `∇∇L`, `∇q̇∇q̇L` (`architectures/lagrangian_neural_network.jl`).

  **The three Lagrangian derivatives are the one judgement call in the list.** A comment described
  them as the reference for what `LNNLoss` computes by a different route, and kept them "for checking
  that route by hand". No test ever took the comparison, and nothing called them, so what stood there
  was an intention rather than a check. Restoring it means a test; the definitions are in the history
  either way.

  **Thirteen stale explicit imports and one imported from the wrong module** go with them, in
  `src/GeometricMachineLearning.jl`: `AbstractLieAlgHorMatrix`, `AbstractNeuralNetwork`,
  `AbstractRetraction`, `DataSeries`, `EnsembleProblem`, `Model`, `ODEEnsemble`, `ODEProblem`,
  `OptimizerSolution`, `UnknownArchitecture`, `architecture`, `layer` and `Ω` were imported and never
  used; `StateVariable` was imported from `GeometricSolutions`, which re-exports it, and now comes
  from `GeometricBase`, which defines it. This is not tidiness: a live-but-useless `using` keeps a
  dependency reachable from the module file, so Aqua's `stale_deps` reads it as in use. That check
  passes today and only means something now that this list is empty — which is why *Added* gates it.

  **How the set was found, and what it does not cover.** Two independent sweeps agreed on it: a
  parser-based enumeration of all 692 top-level definitions in `src/` and `ext/` against `src/`,
  `ext/`, `test/`, `docs/src` and `scripts/`, and `julia-methods.jl` over the candidate names. Each
  name above was then re-grepped across the whole working tree at `e732ff0b` before deletion.
  **Extensions of foreign generics and callable-object methods — 139 definitions — were not
  classified and are not in this list**, because a text search cannot answer a dispatch question: an
  empty grep for one of those is unknown, not a negative. `julia-callers.jl` was not run, and for the
  names above it is not needed, since none of them extends a foreign generic.

- **`legacy/` no longer exists.** Its last file, `embeddings/sin_cos.jl`, is not deleted but
  promoted: it is `src/layers/positional_encoding.jl` now, rewritten, documented, tested and with a
  caller. See *Added*. **The directory held thirty files at `v0.7.0` and holds none**, emptied over
  this release in five steps: the kernel generator moved out to `scripts/`, `legacy/hnn/` and
  `legacy/mtk/` went together, then the seven superseded files, then the four that moved to
  `GeometricOptimizers`, then this one.

- **The symplectic groundwork leaves `legacy/` for `GeometricOptimizers` — four files, 553
  lines.** It is the last of this repository's symplectic Stiefel material, and it is not deleted
  but *moved*: `GeometricOptimizers` owns `manifolds/`, `lie_algebras/`, `global_sections/` and
  `retractions/`, and the code implements the interface those already define. Nothing here
  referenced any of it, so no API changes and nothing breaks.

  | file | lines | where it went |
  |:--|--:|:--|
  | `orthogonalization_procedures/symplectic_householder.jl` | 287 | `GeometricOptimizers/src/decompositions/symplectic_sr.jl` — `sr`, `sr!`, `Sfac`, `Rfac`, `SR` |
  | `symplectic_stiefel_manifold.jl` | 69 | `GeometricOptimizers/src/manifolds/symplectic_stiefel_manifold.jl` — `SymplecticStiefelManifold` |
  | `orthogonalization_procedures/gram_schmidt.jl` | 54 | **in part** — `sympl_gram_schmidt` is `symplectic_gram_schmidt` there |
  | `orthogonalization_procedures/householder.jl` | 143 | **nowhere** |

  **Two of the four did not move in full, and that is a loss rather than a tidy-up.** The plain
  `gram_schmidt`/`gram_schmidt!` and all nine definitions of `householder.jl` are dropped, because
  they duplicate `LinearAlgebra.qr`, which is what `rand(::Manifold, …)` already calls. Both were
  measured correct first, over eight seeds at 6×4: `‖QᵀQ - I‖` runs `1.6e-16` to `7.4e-16`
  for the Gram-Schmidt and `3.8e-16` to `1.4e-15` for `householderQ`.

  The duplication is exact where it matters, and `householder.jl`'s own header is wrong about it.
  That header — which is an `s"""` substitution string rather than a docstring, so it documents
  nothing — claims the file implements "the regular Householder **and the symplectic Householder**
  reflection", and that the multiplications are "different from what is normally done with
  Householder transforms and specific for our optimizers". It implements no symplectic reflection;
  that is `symplectic_householder.jl`, which did move. And both of its operators are reproduced by
  `qr` to about `1e-15`: `qr(A).Q * X` against `HouseDecom(A)(X)`, and `Matrix(qr(A).Q)' * Y`
  against `adjoint(HouseDecom(A))(Y)`.

  **One thing is genuinely lost.** `gram_schmidt!(A, start)` orthonormalises columns `start:n`
  against columns `1:start-1` taken as already orthonormal — extending a partial orthonormal set,
  which `qr` has no single-call equivalent for. Nothing here used it, and no caller is left behind,
  but "a second implementation, not a capability" would be too strong for that one method.

  `gram_schmidt.jl`'s local `normalize` is `symplectic_normalize` upstream. The rename is not
  cosmetic: defined inside a module that does `using LinearAlgebra`, that name **shadows
  `LinearAlgebra.normalize` for the whole module**, so `normalize(v)` becomes a `MethodError` —
  measured in a throwaway module rather than argued.

  **The move repaired seven defects**, none of which this repository would ever have found, because
  nothing had run the code since 2023: six `PoissonTensor` calls in four methods, with the arguments
  in the wrong order or half the dimension; two methods returning an undefined variable; wrong
  element types in two places; a `Float64` literal `.5` in `metric` that widened a `Float32` point's
  metric to `Float64`; a struct declaring only an inner constructor, which made `copy` and
  everything built on it a `MethodError`; the `normalize` shadowing above; and a `global_section`
  that returned the whole ``2N\times2N`` factor instead of the completion. The details are in
  [GeometricOptimizers#90](https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/90).

  **Know what you are getting before you reach for it there.** The decomposition is **not backward
  stable** — no re-orthogonalization step, a residual that grows with the size, and `Float32`
  unusable at every size tested — and `SymplecticStiefelManifold` has no `Ω` and no `zero`, so it
  cannot yet be optimized over. Both are recorded as *Open Issues* A22 and A23 there.

  `legacy/` held one file after this, `embeddings/sin_cos.jl`; the entry above took it, and the
  directory is gone.

- **Seven more files leave `legacy/` — 579 lines that the package already provides, or that no
  longer refer to anything that exists.** Nothing under `src/`, `test/`, `scripts/`, `docs/` or
  `.github/` references `legacy/`, so this removes no API and breaks no caller; it is in this
  section because the directory's other removals are.

  **Five of the seven cannot load.** Each was `include`d on its own in a fresh process with the
  package and `LinearAlgebra` loaded, and the first error recorded. `LinearAlgebra` is part of the
  method rather than an aside: the two triangular files call `LinearAlgebra.mul!` qualified and
  raise `UndefVarError: LinearAlgebra` without it, so "loads" below is a statement about a process
  that has both:

  | file | lines | first error | what the package has instead |
  |:--|--:|:--|:--|
  | `layers/activ_symp_layer.jl` | 43 | `UndefVarError: NeuralNetworkLayer` | `ActivationLayerQ`/`ActivationLayerP` |
  | `layers/grad_symp_layer.jl` | 44 | `UndefVarError: NeuralNetworkLayer` | `GradientLayerQ`/`GradientLayerP` |
  | `layers/resnet.jl` | 30 | `UndefVarError: NeuralNetworkLayer` | `ResNetLayer` |
  | `layers/linear_symplectic.jl` | 46 | `Package Lux not found` | `LinearLayerQ`/`LinearLayerP` |
  | `arrays/sympl_st_E_ts.jl` | 206 | `UndefVarError: SymplecticLieAlgMatrix` | nothing — see below |
  | `arrays/triang_lower.jl` | 104 | loads | `GeometricOptimizers.LowerTriangular` |
  | `arrays/triang_upper.jl` | 106 | loads | `GeometricOptimizers.UpperTriangular` |

  The line counts are git's, as the 866 of the entry below is. `wc -l` gives 205 and 103 for the
  two `arrays/` files, because neither ends in a newline; the two conventions differ by one per such
  file, and by two over the seven.

  `NeuralNetworkLayer` is defined in no repository under `Packages/`, and neither is
  `SymplecticLieAlgMatrix` or `SymplecticLieAlgHorMatrix`. The two triangular matrices do load and
  are duplicates: `GeometricOptimizers`' pair has the same design — the entries in a vector, the
  dimension beside them — and is documented and tested, which these were not.

  **`sympl_st_E_ts.jl` is the one deletion that loses something nothing replaces.** It is `πₑ`, the
  projection onto the tangent space of the symplectic Stiefel manifold at `E`, and it is the next
  piece of the symplectic line of work rather than dead weight — but it is written against two Lie
  algebra types that were never committed anywhere, so it cannot be moved with the rest of that
  line until they exist. It is recoverable at `6a8e19a7:legacy/arrays/sympl_st_E_ts.jl`, and the
  place it belongs is `GeometricOptimizers/src/lie_algebras/`, beside the Stiefel and Grassmann
  horizontal components.

  **What stayed in `legacy/` at that point** was `symplectic_householder.jl`, `gram_schmidt.jl`,
  `householder.jl` and `symplectic_stiefel_manifold.jl`, pending the move into
  `GeometricOptimizers` — which has since landed, so they are gone too; see the entry above. That
  left `embeddings/sin_cos.jl`, the sinusoidal positional encoding of the original transformer
  paper, which this package had no counterpart to and no caller for. That decision is taken: it is
  `PositionalEncoding` in `src/layers/` now, and `legacy/` no longer exists.

- **`PoissonTensor(backend::Backend, n2::Int)` and `PoissonTensor(backend::CPU, n2::Int)` are
  gone.** They defaulted to `Float32` and `Float64` respectively — an undocumented split, added in
  one 2024 commit with no stated reason, so the CPU and GPU paths silently disagreed on the
  element type of a Poisson tensor built without one (`eltype(PoissonTensor(CPU(), 4)) == Float64`
  against `eltype(PoissonTensor(SomeGPUBackend(), 4)) == Float32`). Every call site in `scripts/`,
  `docs/` and `test/` that names a `backend` already names a `T` too, so a caller now has to as
  well: `PoissonTensor(backend, n2, T)`. `PoissonTensor(n2)` (no backend at all) is unaffected and
  keeps its documented `Float64` default.

- **`legacy/hnn/` and `legacy/mtk/` are gone — 17 files, of which 14 are Julia and 866 lines, and
  the package's last Flux and ModelingToolkit code.** Neither name now appears anywhere outside
  this file. **Lux does**, so it is deliberately not claimed here. The one file that *used* Lux,
  `legacy/layers/linear_symplectic.jl`, went with the entry above; what is left is
  `scripts/Project.toml:15`, which declares a dependency no script loads, and two comments —
  `scripts/reproduction/sympnets/sympnet_pendulum.jl:30-31`, which records that `Lux.Chain`
  *rejects* these layers and that the `Chain` used is this package's, and
  `.github/workflows/Scripts.yml:28`. They held the first implementation of Hamiltonian neural
  networks here, written four ways: by hand with `Zygote`, with Flux, with Lux, and with
  ModelingToolkit generating the derivatives as committed source. Every one of those routes is now
  either inside the package or replaced by a dependency, and **this closes *C9*** — all 28 of the
  `include` sites it counted were in these two directories, so the `data.jl` question it was waiting
  on is moot rather than answered.

  Sixteen capabilities were audited before deleting anything: **seven covered, eight obsolete, one
  missing**.

  **The seven covered**: the scalar-network-plus-`𝕁∇H` architecture, by
  `src/architectures/hamiltonian_neural_network.jl:125-135` with the identical topology; the loss,
  by `src/loss/hnn_loss.jl` — on a relative norm where the legacy summed squares; the loss gradient
  by *both* routes, `Zygote` and symbolic; mini-batch selection, by `Batch`, which partitions an
  epoch where the legacy sampled with replacement; the contour plot, by
  `scripts/utilities/plots.jl`; the pendulum training data, by
  `scripts/utilities/pendulum.jl:30-41`; and the pendulum `H`, `∇H` and `dH` the plots need as
  ground truth, by `scripts/utilities/pendulum.jl:4-11`.

  **The eight obsolete** are obsolete for the framework rather than for the mathematics: the
  hand-rolled SGD loops; the `init_adam`/`apply!` wiring; the Flux front end; the manual
  `Lux.setup` and its `NamedTuple`→`Tuple` parameter conversion; the `@generated Lux.applychain`
  workaround for nested `Zygote` differentiation — which the package sidesteps entirely by taking
  the second derivative symbolically; the Metal port; the ModelingToolkit generation step; and the
  hard-wired three-layer MLP with its `expand` parameter flattening, which `NetworkParameters`
  replaces.

  The `legacy/mtk/` mapping onto `SymbolicNeuralNetworks` is four for four: `est.jl` is the network
  itself, `field.jl` is `hamiltonian_vector_field`, `loss.jl` is `HNNLoss`, `step.jl` is
  `SymbolicPullback`. Two things genuinely differ, and neither argues for keeping it. The MTK route
  was frozen at `n_in = 2`, `ld = 5`, `tanh` and three layers, where
  `StandardHamiltonianArchitecture` is generic in all four; and it wrote generated source to disk,
  `step.jl` being 896 kB of scalarised expression, where `SymbolicNeuralNetworks` builds in memory.
  `generate_hnn_mt.jl` could not be re-run in any case: it calls the removed `@derivatives` macro,
  and ModelingToolkit is a dependency of nothing in this repository.

  Two things found along the way are worth recording rather than losing. `hnn_lux_metal.jl:57-58`
  commented the Poisson tensor out and returned the plain gradient, so that file was **not an HNN**
  at all. And the legacy training data was inconsistent with the legacy loss: `data.jl` set
  `target = ∇H.(data)`, the plain gradient, while every *other* loss compared against `𝕁∇H`.
  `scripts/utilities/pendulum.jl:38` uses `dH.(points)`, the symplectic gradient — so the current
  file fixed a bug rather than merely reshaping the data.

  **One capability was missing, and it is added below rather than dropped.**

- **`src/backends/` is gone. Lux is not an operational backend, and it never was one here.** The
  directory held a backend abstraction with exactly one backend, which could not run, and two
  exported generics with no methods.

  **`src/backends/lux.jl` was unreachable for two independent reasons, either of which was
  sufficient.** `Lux` is in no `[deps]`, so every method in the file threw `UndefVarError: Lux` on
  first call — and `NeuralNetwork(::Architecture, ::LuxBackend)` called `chain(arch, back)`, a
  function defined in **neither this package nor `AbstractNeuralNetworks`**, so it would have failed
  there first, before reaching `Lux.setup`. The file also carried a commented-out
  `@generated Lux.applychain` and two commented-out `Lux.apply` methods.

  **`src/backends/backends.jl` was the abstraction around it**: `abstract type AbstractBackend end`,
  whose only subtype was `LuxBackend`, plus `function apply! end` and `function jacobian! end` —
  both exported, both with **zero methods**. An exported name that resolves to a generic no method
  implements is a promise the package cannot keep.

  **Removed exports: `LuxBackend`, `arch`, `apply!` and `jacobian!`.** `AbstractBackend`,
  `LuxNeuralNetwork` and `apply` were never exported. Nothing under `src/`, `test/`, `docs/` or
  `scripts/` referenced any of the seven names outside the deleted files themselves — `arch`
  survives all over the tree, but only ever as a local variable or parameter name, never as a call
  to the removed generic. Backends otherwise reach this package as `KernelAbstractions` devices,
  `CPU()` and `CUDABackend()`, which this abstraction never described.

  **`AbstractNeuralNetworks.dim(nn::NeuralNetwork)` goes with it, and it was the one live line in
  the directory.** It let `dim` take a *network* where the three architecture methods take an
  architecture, and it was type piracy: both the generic and the type belong to
  `AbstractNeuralNetworks`, so it changed behaviour for every user of that package rather than only
  for users of this one. Without this package `dim(nn)` is a clean `MethodError`, because upstream
  defines exactly one `dim` — the `@error` fallback on `Architecture` at
  `AbstractNeuralNetworks/src/architecture.jl:8`. With it loaded the call forwards to the
  architecture, so it answers correctly where that architecture implements `dim`, and logs an error
  and returns `nothing` where it does not. Both are behaviour the owning package did not choose.

  It is dropped rather than moved because nothing calls it. The only `dim(` call in the package is
  `src/loss/lnn_loss.jl:55`, which passes an *architecture* and dispatches to
  `dim(::LagrangianNeuralNetwork)`. **`dim` remains exported** — it is imported from
  `AbstractNeuralNetworks` at `src/GeometricMachineLearning.jl:80` and re-exported, and the three
  architecture methods are untouched.

  This takes the type-piracy count from **13 to 12**, measured with `Aqua.Piracy.hunt` before and
  after; the hit that disappears is exactly this one.

- **`scripts/test/` is gone — 15 files, a third copy of the retired test suite.** Its own
  `runtests.jl` errored 9 testsets, and every file in it tested the `train!` subsystem this release
  deletes. Nothing replaces it: the package's suite is `test/`.

  This closes **C8**, whose remaining half was `scripts/test/test_symbolic.jl` calling `Symbolize`,
  a name no installed version of SymbolicNeuralNetworks defines. It is deleted rather than ported,
  because porting it would have meant rewriting it around three further retired names — it builds
  its input with `get_batch` from a `TrainingData` and names `SEulerA()` as its method — and what
  would survive that is the assertion that a `SymbolicNeuralNetwork` agrees with the network it
  wraps. `test/hamiltonian_neural_network_tests.jl` is the file that exercises the symbolic path
  today; it covers `SymbolicPullback` and not that agreement, so the coverage is not carried over.

- **`scripts/Script_using_fully_GML/hnn_script.jl` and `sympnet_script.jl` are gone**, each replaced
  by a tutorial that is built and checked with the documentation:
  `docs/src/tutorials/hamiltonian_neural_network.md` for the first,
  `docs/src/tutorials/sympnet_tutorial.md` for the second. `hnn_script.jl:30` read
  `hnn = NeuralNetwork(hnn, Float64)`, a self-reference that cannot ever have run.

- **The `train!` subsystem is gone.** `src/training/` (7 files), `src/nnsolution/` (3), `src/data/`
  (5), `src/training_method/` (7) and `src/architectures/default_architecture.jl` are deleted —
  1,438 lines of `src/` — together with their `include` sites and export blocks. The package now
  exports **130 names where it exported 218**: 88 removed, none added, counted from
  `names(GeometricMachineLearning)` before and after rather than from the diff, which over-reports
  because some names are exported on more than one line.

  `DataLoader` + `Batch` + `Optimizer` is the training path. What the harness could do that it
  cannot is nothing, now that `LNNLoss`, `SymplecticEulerLoss` and
  `VariationalMidpointLoss` exist — those three ports are the reason this deletion is not a loss of
  capability, and they landed first for exactly that reason.

  Gone with it: `train!`, `TrainingData`, `TrainingMethod`, `TrainingParameters`, `TrainingSet`,
  `NeuralNetSolution`, `EnsembleNeuralNetSolution`, `EnsembleTraining`, `History`, `SingleHistory`,
  the data shapes and symbols (`TrajectoryData`, `SampledData`, `PositionSymbol`,
  `PhaseSpaceSymbol`, `DerivativePhaseSpaceSymbol`, `PosVeloSymbol`, `PosVeloAccSymbol`,
  `DataSymbol`), the six training methods and their constructors (`SEuler`, `SEulerA`, `SEulerB`,
  `ExactHnn`, `ExactLnn`, `VariaMidPoint`, `BasicSympNet`), `default_arch`, `default_method`,
  `matching`, `loss_single`, `loss_gradient`, and the accessors that went with them.

  **Note that `src/data/batch.jl` was the old batch machinery.** The modern `Batch` is
  `src/data_loader/batch.jl` and is untouched.

  **`Distances` is no longer a dependency.** `sqeuclidean` was the default distance of every
  `TrainingMethod`, and nothing under `src/`, `test/`, `docs/src/` or `ext/` reaches for the package
  once those are gone. Both the `[deps]` and the `[compat]` entry go with the `using`.

  **`∇q∇q̇L` is gone from `src/architectures/lagrangian_neural_network.jl`** as well. It is
  unexported, and its one caller was `src/training_method/lnn_exact_method.jl:10`. What it returned
  is the mixed Hessian block `LNNLoss` now takes from a compiled symbolic expression instead of
  from `Zygote`, so keeping it would leave two implementations of one formula. Its neighbours in
  that file — `∇L`, `∇∇L` and `∇q̇∇q̇L` — were dead before this release and are kept as the
  `Zygote` reference for what `LNNLoss` computes symbolically; the constant `DEFAULT_LNN_NRUNS`
  beside them is removed. Both decisions are under *Changed*.

- **Seven exported names that were defined nowhere are no longer exported**, and one that should
  have resolved now does. `Device`, `CPUDevice`, `convert_to_dev`, `ResidualLayer`,
  `LinearSymplecticLayerP` and `LinearSymplecticLayerQ` had no definition anywhere under `src/` —
  reaching for any of them raised `UndefVarError` from a name the package advertised. `timestep`
  went with the block that exported it. `description` keeps its export and gains the
  `import GeometricBase: description` it always needed: `GeometricBase` defines that generic but does
  not export it, so `using GeometricBase` never brought it into scope.

  This closes **C10**. `test/exports.jl`'s allowlist is now **empty**, so the guard asserts outright
  that every exported name resolves, with no exceptions to trust. The one name here that still had
  a definition was `ResidualLayer`, at `legacy/layers/resnet.jl`, which nothing under `src/`
  included; that file is deleted by the entry above, so `ResidualLayer` now has no definition
  anywhere in the repository. The loaded layer of that shape is `ResNetLayer`.

- **The `train!` tests are gone, and six of them were passing.** Deleted: `test/train!/` (5 files),
  `test/integrator/test_integrator.jl`, `test/training_parameters.jl`, `test/data/test_data.jl`,
  `test/data/test_batch.jl`, `test/data/test_matching.jl`, `test/data/data_generation.jl` and
  `test/macro_testerror.jl` — 820 lines.

  **What that removes is real coverage, not just dead files.** `test/data/test_data.jl`,
  `test/data/test_batch.jl`, `test/data/test_matching.jl` and `test/training_parameters.jl` ran on
  every suite and passed: they covered `TrainingData` construction from arrays and from a
  `GeometricSolution`, the old `get_batch` partitioning, `matching` between a network and a data
  set, and `TrainingParameters` including the step size handed to `train!`. `test/macro_testerror.jl`
  covered a test-only macro. All of it tested code that no longer exists, so none of it could be
  kept — but the subsystem leaves with its tests, rather than its tests having been absent.

  The five files under `test/train!/` and `test/integrator/test_integrator.jl` were **not** running:
  `runtests.jl` never included them, and *C11* recorded them as unreachable. `test/reachability.jl`'s
  allowlist is now **empty** as well, so every file under `test/` is reached from `runtests.jl`.

- **The five `changebackend` methods for `GeometricOptimizers`' types are gone, and so is
  `GeometricOptimizers.GlobalSection(::NetworkParameters)`.** Both were type piracy of the same shape:
  the generic belongs to one package, the types to another, and this package owns neither. Both now
  live in `GeometricOptimizers` 0.5, which is what the compat floor moves for.

  The `changebackend` methods also sat inside the **HDF5 extension**, which had nothing to do with
  HDF5 — so `changebackend(GPU(), nn)` on a network with a manifold weight was a `MethodError` unless
  HDF5 happened to be loaded. And they enumerated five types where upstream dispatches on
  `Manifold`, `VectorStorageMatrix` and `AbstractLieAlgHorMatrix` in one method, so three families
  had no method here at all: `GrassmannManifold` and both horizontal lifts.

  Nothing under `src/` referenced `changebackend`, and the tests needed no rewriting — they import it
  from `AbstractNeuralNetworks`, so upstream's methods answer by dispatch. They did move, to
  `test/changebackend_tests.jl`, because coverage of a device transfer has no business being
  reachable only through the HDF5 testset; the three previously uncovered families are asserted
  there now.

- **`apply_toNT` is gone from the export list and from the package. It was `Base.map`.**

  ```julia
  apply_toNT(f, a, b)   →   map(f, a, b)
  ```

  `map` over `NamedTuple`s takes any number of arguments and already throws
  `ArgumentError: Named tuple names do not match.` on mismatched *or* reordered keys — which is what
  the hand-rolled `@assert keys(ps[1]) == keys(p)` was approximating, except that Base's check cannot
  be compiled out the way an `@assert` can. Heterogeneous values map fine, so a `StiefelManifold`
  beside an ordinary `Matrix` is no obstacle. Verified on Julia 1.10, the compat floor, as well as on
  1.13.

  `_norm`, `_diff` and `_add` use `map` directly; that is the faithful translation, not a
  simplification, because `_diff` and `_add` recurse through their own `NamedTuple` methods and
  `_norm` divides by `√length` one level down. (`_add` is itself removed later in this release, as
  the only one of the three with no caller — see *Removed (breaking)*.) `GeometricOptimizers` carried a
  character-identical copy of the same function, reached from here by qualified call; that copy goes
  in its own release, and this change is what frees it.

- **`_eltype` is gone; `NeuralNetworkParameters.parameter_eltype` replaces it.** The two are not the
  same function — `_eltype` returned the element type of the *first* leaf and read a structured leaf's
  dense interface, where `parameter_eltype` promotes across every leaf and descends through
  `freeparameters` — but at the four call sites this package had they cannot disagree, and it is worth
  saying why rather than claiming a fix that could not fire.

  `_eltype` was only ever asked for a `T` in two places: under `_use_go_cache`, which requires
  `x isa GeometricOptimizers.OptimizerSolution`, and on the `ps_leaf` that reaches
  `_leaf_optim_step!`, which is such an `x`. And `OptimizerSolution{T}` is homogeneous in `T` by
  construction — its `NamedTuple` arm is
  `ArrayNamedTuple{T} = NamedTuple{S,<:Tuple{Vararg{AbstractArray{T}}}}`. A layer mixing `Float32`
  and `Float64` weights therefore *fails* that test and recurses to one cache per weight, so a
  first-leaf answer and a promoted one were never different answers. What the substitution buys is
  four fewer methods to own and the upstream spelling at the point where the walk is upstream's.
  Unexported, so this is breaking only for code reaching into the package.

- **`add!(::NamedTuple, ::NamedTuple, ::NamedTuple)` is gone, and `_add` and `add!` are gone from the
  export list.** The container arm of `add!` had no caller in the package, the tests, the docs or the
  scripts, and `AbstractNeuralNetworks.add!` — whose generic it was a method of — is about a
  destination and two summands, which a parameter *tree* is not. `add!` remains available from the
  package that owns the generic, this one only adding methods for the structured matrix types:

  ```julia
  using AbstractNeuralNetworks: add!
  ```

  Those structured-type methods went too, later in this same release — see *Removed (breaking)*
  above, where the whole `add!` family is deleted as piracy with no caller. This package now adds
  no method to `AbstractNeuralNetworks.add!` at all, and the import above is still how a caller
  reaches the generic.

  `_add`'s two siblings `_norm` and `_diff` were never exported, and they are the two of the three
  that anything in `src/` actually calls; `_add` was the odd one out. Qualified, it still works.

- **`_add(::History, ::SingleHistory)` is now `_push_history!`.** Unexported and internal, one caller.
  Two unrelated meanings on one name is one too many, and the new name says that it mutates its first
  argument, which the old one hid.

- **`AbstractNeuralNetworks.NetworkLoss(nn::NeuralNetwork)` is deleted, as type piracy.** The
  function and the argument type both belong to `AbstractNeuralNetworks`, so the method owned
  neither, and nothing in the package, the tests, the docs or the scripts called it. A
  `NetworkLoss(::NeuralNetwork)` forwarding to `architecture(nn)` belongs in
  `AbstractNeuralNetworks` itself.

  The four `NetworkLoss` methods that remain are unaffected, because each dispatches on a GML-owned
  architecture rather than on the container: `NetworkLoss(::HamiltonianArchitecture)`
  (`src/loss/hnn_loss.jl:29`), `NetworkLoss(::LagrangianNeuralNetwork)` (`src/loss/lnn_loss.jl:122`),
  `NetworkLoss(::TransformerIntegrator, prediction_window)` (`src/loss/losses.jl:59`) and
  `NetworkLoss(::AutoEncoder)` (`src/loss/losses.jl:146`).

### Changed

- **`MultiHeadAttention` concatenates its heads once instead of once per head.** Both
  `compute_output_of_mha` methods grew the output by `vcat` inside the head loop, so the
  intermediate rows grew with the square of the head count. They build the head outputs first and
  `vcat` over all of them once. The tensor method also allocated a `single_head_output` buffer that
  was unconditionally reassigned before any read; that is gone, and the head key is
  `Symbol("head_", i)` rather than `Symbol("head_" * string(i))`.

  **The two methods concatenate differently, and the difference is forced.** `reduce(vcat, …)`
  takes Base's linear path only for `AbstractVecOrMat`. The matrix method therefore uses it. On the
  3-tensor method it folds pairwise and stays quadratic — concatenating 32 head tensors of 4×64×16
  costs 8,646,272 B that way against 539,344 B for a variadic `vcat` — so the tensor method splats
  instead. A preallocated output written into per head would serve both, but it raises *"Mutating
  arrays is not supported -- called setindex!"* under Zygote: these are forward passes, so the
  concatenation has to stay differentiable.

  **The splat needs its result type asserted**, `vcat(head_outputs...)::eltype(head_outputs)`.
  Splatting a vector hides the argument count from inference: without the assertion the tensor
  method infers as `Any`, where it was concrete before, and that `Any` propagates out through the
  layer functor into the whole forward pass. A concatenation has the type of the pieces it
  concatenates, so the assertion states what is already true, and allocations are identical with it
  and without. `reduce` needs no assertion, which is the second reason the matrix method uses it.

  `test/attention/multi_head_attention_inference.jl` pins the inferred return type of both methods
  and of the functor. Nothing else in `test/` asserts the inference of a forward pass, so without it
  a regression here is invisible to the suite: the layer keeps returning the right numbers.

  Allocations per call, cold processes, the output's checksum unchanged at every size:

  | dimension, heads, length, data | path | before | after |
  |:--|:--|--:|--:|
  | 64, 8, 32, 16 | matrix | 176,592 B | 150,096 B |
  | 64, 8, 32, 16 | tensor | 2,732,208 B | 2,261,296 B |
  | 128, 16, 64, 16 | matrix | 1,221,424 B | 974,864 B |
  | 128, 16, 64, 16 | tensor | 19,308,848 B | 15,306,992 B |
  | 128, 32, 64, 16 | matrix | 2,311,760 B | 1,802,128 B |
  | 128, 32, 64, 16 | tensor | 36,233,776 B | 28,008,560 B |

  **At 4 heads on an 8×6 matrix the change costs 480 bytes more** — 6,832 against 6,352 — which is
  the fixed cost of the vector the heads are collected into. The saving only outgrows it once the
  quadratic term is worth removing, and it grows with the head count: −15 % at 8 heads, −22 % at 32.

- **Buffers the kernels write in full are allocated rather than zeroed.**
  `KernelAbstractions.zeros` becomes `KernelAbstractions.allocate` in `mat_tensor_mul`,
  `tensor_mat_mul`, `tensor_tensor_mul`, `tensor_transpose_mat_mul`,
  `tensor_transpose_tensor_mul` and `tensor_tensor_transpose_mul`; `copy(B)` in
  `symmetric_mat_mul` and `zero(B)` in `lo_mat_mul`, `up_mat_mul` and `skew_mat_mul` become
  `similar(B)`. Each of the ten kernels was read first: every one writes every element of `C` over
  `ndrange = size(C)` — six index it `C[i, j, k]` and four `C[i, j, l]` — so nothing reads an
  uninitialised element.

  **The honest size of this is small.** In isolation at 64³ `Float32`, `zeros` costs 31.3 µs
  against `allocate`'s 1.08 µs, `copy` 12.4 µs and `zero` 8.5 µs against `similar`'s 0.04 µs. Inside
  the multiplies those precede — 3.5 ms to 8 ms at the same size — the saving is under half a
  percent and does not clear the measurement noise. `mat_tensor_mul` and `tensor_tensor_mul` do drop
  12,400 bytes per call, because `KernelAbstractions.zeros` allocates more than the array.

  Two buffers that look the same are untouched, for different reasons. `augment_zeros` in
  `src/data_loader/tensor_assign.jl` zeroes a tensor its kernel writes only a slice of, so there the
  zeroing carries load. The `kernel_ad_routines` buffers do not: their kernels sum into a local and
  assign `dA[l, m, h]` or `dS[l, h]` once, over the full `ndrange`, exactly as the forward kernels
  do. They are left because this part was scoped to the forward path, and they are catalogued as
  *C15*.

- **Two pieces of dead code beside the buffers are gone.** `convert_input_and_batch_indices_to_array`
  in `src/data_loader/batch.jl` built a `time_indices` comprehension that nothing read, and
  `augment_zeros` in `src/data_loader/tensor_assign.jl` destructured `size(output_diff)` twice into
  the same three names. Neither changes behaviour.

- **The minibatch copies in `optimize_for_one_epoch!` are gone, with `_copy` and its three
  methods.** They were there under the comment *"these `copy`s should not be necessary! coming from
  a Zygote problem!"*, which named no issue, no Zygote version and no reproducer — and Zygote has
  moved from 0.6 to 0.7 since it was written. It no longer applies: training runs without them for
  `GSympNet` on matrix and on `(q, p)` data, `SymplecticAutoencoder`,
  `StandardTransformerIntegrator`, `LinearSymplecticTransformer`, and a `DataLoader` carrying a
  separate output, and the suite is green. Every minibatch of every epoch was being copied for this.

- **`DEFAULT_LNN_NRUNS` is gone from `src/architectures/lagrangian_neural_network.jl`, and the three
  `Zygote` derivatives beside it stay.** This closes *C13*, and it splits three-to-one against what
  that entry expected.

  The constant was the default `ntraining` of an architecture-local `train!` removed in `a27140af`,
  when the shared harness took that job over, and it has had no caller since 2023-06-08. It was
  never exported, and nothing under `src`, `test`, `docs` or `scripts` named it.

  `∇L` and `∇q̇∇q̇L` have had no caller either, and `∇∇L` only the one inside `∇q̇∇q̇L` — so the
  group is unreachable from outside the file. They were kept at first, as the hand-checkable
  `Zygote` reference for the quantities `LNNLoss` reaches through
  `SymbolicNeuralNetworks.Jacobian`, which is the route it has to take because a nested
  `Zygote.gradient` inside a loss breaks the parameter gradient. **They are removed later in this
  same release** — see *Removed (breaking)*: nothing ever took that comparison, so what stood there
  was an intention rather than a check, and restoring it wants a test rather than three uncalled
  definitions.

- **The pendulum scripts train through `DataLoader` + `Batch` + `Optimizer` now, and they run.**
  `scripts/reproduction/hnn_pendulum.jl` is where *B6* was diagnosed, and this file recorded that it
  "still does not run to completion, and what stops it is this". It now runs to completion on
  `HNNLoss`: the training loss falls from `1.0017` to `0.0041` over 2000 epochs and the script
  writes its plot.

  `scripts/reproduction/lnn_pendulum.jl` is rebuilt on `LNNLoss`. It had never run under any API
  generation — it referenced `TrainingIntegrator` and `DataTrajectory`, neither of which exists,
  and included `../data_problem.jl`, a path that does not exist either. It now trains a Lagrangian
  neural network on the pendulum, `3.248` down to `0.175` over 200 epochs.

  `LNNLoss` needs a larger step size than `HNNLoss` — `1e-2` against `1e-3` — because its gradient
  reaches the parameters through a solve against the velocity Hessian, where `HNNLoss` is linear in
  the gradient of the learned Hamiltonian. At `1e-3` the loss moved from `1.190` to `1.188` over 3%
  of a run whose own estimate was 48 minutes.

  `get_data_set` in `scripts/utilities/pendulum.jl` returns `(input, output)` matrices for
  `DataLoader(input, output)` instead of a `TrainingData`. `pendulum_data`, which `README.md:29`
  depends on, is unchanged.

- **`get_LNN_data` in `scripts/utilities/data_problem.jl` was missing a transpose.** It computes the
  Euler–Lagrange acceleration as `inv(∇q̇∇q̇L) * (∇qL - ∇q∇q̇L * q̇)`, but `∇q∇q̇L` is
  indexed `[i, j] = ∂²L/∂qᵢ∂q̇ⱼ` and the chain rule contracts the *first* index, so the term is
  `∇q∇q̇L' * q̇`. The two agree exactly for the pendulum, whose position and velocity do not couple,
  and that is the only Lagrangian in `dict_problem_L` — so nothing this function ever produced was
  wrong. It is corrected because `LNNLoss` solves the same equation in `src/`, and one correct copy
  of a formula beside one wrong copy is worse than either alone.

- **`map_to_cpu` is one walk instead of eight methods.** `NeuralNetworkParameters.mapstorage` hands a
  function the storage of a leaf and rebuilds the leaf around the result, so the five methods that
  existed to unwrap and reconstruct a `StiefelManifold`, a `SymmetricMatrix`, a `SkewSymMatrix` and
  the two triangular types collapse into one, the two that recursed into a `NetworkParameters` and a
  layer go with them, and the plain-array one is all that is left — as `_to_host`, the function handed
  to the walk. `GeometricOptimizers` supplies the protocol for its own types, so nothing here knows
  which structured types exist and one added upstream is covered without a change on this side.

  `mapstorage` and not `mapparameters`: the latter hands the function *whole* leaves, which would
  still need a method per type to reach the storage. The `NeuralNetwork` method stays — the docs
  tutorials and several scripts call it on a whole network.

  It was **untested**, which is why the rewrite comes with `test/map_to_cpu_tests.jl`: that every
  structured leaf comes back as the type it went in as, that the `n` a structured leaf carries
  survives although it is not in its storage, that element types are preserved, that the leaves are
  copies rather than the same arrays, and that a whole network keeps its architecture, model and
  backend.

- **Every tracked file is Unicode NFC-normalised.** Nineteen files across `src/`, `test/`,
  `scripts/` and `docs/` stored `Ñ` (39 times), `ṗ` (18), `Ũ` (10) and `ȳ` (3) as a base letter plus
  a combining mark, inherited from macOS rather than chosen. `q̇`, `q̈`, `f̄` and `b̄` have no
  precomposed codepoint and are unchanged.

  Nothing about the compiled code changes: Julia's parser normalises identifiers to NFC, so the
  symbols were already precomposed and dispatch, field names and method resolution are untouched.
  No string literal was affected, and no changed line falls inside a `jldoctest` block. Two changed
  lines do sit in fenced blocks — `docs/src/tutorials/symplectic_autoencoder.md:65` in an
  `@example` block, and `docs/src/reduced_order_modeling/reduced_order_modeling.md:79` in an
  `@eval` block, which Documenter does execute. Both are accesses to `GeometricProblems`' `Ñ`,
  which is defined precomposed there, so both blocks run exactly as before; Documenter compares the
  output of neither.

  What changes is that the source now matches what a keyboard, an editor search or a `grep` pattern
  produces; in an NFD file a pattern typed in NFC matches nothing at all, silently. Every changed
  file is exactly the NFC normalisation of its predecessor.

- **The four `tensor_inverseN` kernels are regenerated with common-subexpression elimination.**
  `Symbolics.build_function` defaults `cse` to `false`, and without it each entry of the inverse is
  one deeply nested expression. JuliaFormatter then indents every level of that nesting — up to 512
  columns on the 5×5 — at a cost quadratic in the depth. The 5×5 kernel was 25 495 007 bytes and
  91 625 lines, of which **97.8 % was leading whitespace**; with CSE it is 26 657 bytes and 487
  lines. All four generated kernels together now come to 42 510 bytes, down from 25 586 095.

  **This unblocks the commit hook.** `fatou lint` did not terminate on
  `src/kernels/inverses/inverse_5x5.jl`, nor on `src/GeometricMachineLearning.jl`, which reaches it
  through the include chain. The shared `.githooks/pre-commit` runs `fatou lint` on staged files
  with no timeout, so staging either file hung the commit. The regenerated 5×5 lints in 45 ms, and
  the whole `src/` tree in 0.1 s. Every checkout, working tree and `Pkg.add` also stops carrying a
  25 MB file. The clone barely moves, and that is the answer to whether the old revisions are worth
  rewriting out of `.git`: they are not. The 25 495 007-byte blob packs to 464 650 bytes, and all
  five revisions of the file together come to 0.5 MB of a 420 MB pack.

  **The 5×5 is also about thirty times faster.** Without CSE the kernel rebuilds the whole
  determinant for each of the 25 entries: one output entry alone is 624 multiplications, the fully
  expanded 120-monomial Leibniz sum. With CSE the determinant is one shared temporary and the whole
  kernel is 419 multiplications. `tensor_inverse5!` drops from 969.7 ns to 31.7 ns per slice, and
  its first call in a fresh process from 10.785 s to 0.350 s — ten seconds of compile time, for one
  kernel. The 4×4 goes from 55.8 ns to 11.1 ns and the 3×3 from 12.2 ns to 3.1 ns. `Float64`, 4096
  slices, minimum of 200 repeats after warm-up, a cold process each time.

  The expressions are different, so results move in the last digits, but the inverse is the same
  one. Checked against `LinearAlgebra.inv` for all four sizes in `Float64` and `Float32`: maximum
  relative error 7.1e-15 and 2.5e-6 over 64 random well-conditioned slices per size, and 8.0e-13
  over 2000 `rand(5, 5)` slices. `tensor_cayley5` output is orthogonal to 1.5e-15 with a determinant
  of 1. Against a `Float64` reference over 2000 slices per size, taken over the whole draw, mean
  relative error is the same or lower than before at every size and precision: in `Float16`, 5.6e-4
  against 6.0e-4 (3×3), 9.1e-4 against 9.3e-4 (4×4) and 1.9e-3 against 3.0e-3 (5×5); in `Float32`,
  2.1e-7 against 4.6e-7 (5×5). The 2×2 is bit-identical.

  **Where it is worse is the ill-conditioned tail, and only there.** Over 4000 slices per size with
  condition number above 100, three cases regress slightly: `Float64` 3×3 (2.4e-14 against 1.7e-14),
  `Float32` 3×3 (7.9e-6 against 6.5e-6) and `Float32` 4×4 (4.6e-6 against 4.1e-6). In `Float16` the
  5×5 overflows to `Inf` on two slices in 4000, at condition numbers 4.5e3 and 7.8e3. That is not a
  zero denominator — the determinant is a normal number there — but inverse entries of order 1e4
  against a `Float16` ceiling of 65504. The failure is not new in kind: the old kernel overflows the
  same way at 3×3, which this change fixes, and at 2×2 the two overflow on the same slice, that size
  being bit-identical. None of it is reachable from the package. `tensor_inverse5` is called only
  from `tensor_cayley5`, whose `I + S` has a condition number between 1.08 and 2.18.

- **`volume_preserving_attention_tests` compares each determinant against the exact one instead of
  against the other.** It asserted `det₁ ≈ det₂` and then `det₂ ≈ det₃` — two independently computed
  approximations, so their errors add. At N = 3 in `Float16` each is about 2 % out, inside the
  3.1 % `Float16` tolerance on its own; the second assertion passed only while the two errors
  pointed the same way. It now asserts `det₁ ≈ det₂` and `det₁ ≈ det₃`, which is what
  volume preservation means and which does not double the error budget. The 2 % is not new: `det₃`'s
  deviation is bit-identical before and after the kernel regeneration above.

  **The 5×5 had no test coverage at all.** `test55_inverse()` and `test55_inverse_pullback()` in
  `test/kernels/tensor_inverse.jl`, and `test_tensor_cayley5` in `test/kernels/tensor_cayley.jl`,
  were defined and never called. All three are enabled and pass.

  **The `invNN_kernel!` kernels no longer constrain their two arguments to the same array type.**
  The 2×2, 3×3 and 4×4 were `(ˍ₋out::AT, A::AT) where {T, AT <: AbstractArray{T, 3}}`, so
  `tensor_inverseN!(out, A)` with a plain `Array` output and a `SubArray` input was a `MethodError`
  — the same defect class as the `::AT` cotangent signatures above. They now match the 5×5, which
  never carried the annotation.

  **The generator is recovered from `legacy/codegen/matrixinverse.jl`** and lives as
  `scripts/utilities/inverse_generator.jl`. It is not legacy and it is not dead: it is the
  authoritative source of the four committed kernels, and anyone editing one of them needs to find
  it. It sits under `scripts/` because nothing includes it and it is run by hand — `Symbolics` stays
  out of the package's dependencies, the kernels being committed precisely so that building the
  package never needs a symbolic stack. It is outside `verification/` and `reproduction/`, so the
  script gate does not run it.

  It emits the complete kernel file — the slice index, the Cartesian output index, the
  `tensor_inverseN` wrappers and the `rrule` — rather than a `build_function` body that a human then
  wraps, so regenerating it reproduces what is committed.

- **`scripts/loss/` is deleted, and with it the symbolic training-loss experiment.** The four files
  were 3,391 lines, 39% of `scripts/`. What is abandoned is an attempt to differentiate a `train!`
  training-method loss *symbolically* and commit the result. `build_loss.jl` holds a
  `build_gradloss` that builds `Symbolics.gradient(los(ti, nn, …))` and returns the pair
  `(sloss, ∇loss)`. `build_loss_test.jl` carries its own copy of `build_gradloss`, and it is that
  copy which renames the emitted function to `∇loss_single` and writes the method source to a
  hard-coded absolute path under a previous author's home directory, after comparing the raw
  `build_function` output against the rewritten form of the same symbolic expression (`r1==r2`).
  `write_loss_1.jl` (2,909 lines) and `write_loss_2.jl` (298) are two such emissions.

  Two facts decided the deletion. `build_loss.jl` calls `symbolic_params`, which no installed
  version of SymbolicNeuralNetworks defines, so the generator does not run here. Both emissions
  dispatch on
  `TrainingIntegrator{SymplecticEulerA, PhaseSpaceSymbol, TrajectoryData, SqEuclidean}`, and no file
  under `src/` defines `TrainingIntegrator`, so they do not load. Whether either half could be
  repaired was not investigated, and this entry claims nothing either way.

  The emissions were also not general: each is frozen onto one concrete signature, a
  `NeuralNetwork{HamiltonianArchitecture{typeof(tanh)}, Chain{…}}` of fixed width and depth, so a
  network of any other shape had no method. This is the opposite case to `inverse_generator.jl`
  above, which is kept because it still reproduces what is committed beside it.

  Symbolic differentiation of a loss is not lost as a capability — SymbolicNeuralNetworks'
  `SymbolicPullback`, which this package already uses, is where it lives now. What is lost is this
  particular ahead-of-time, commit-the-gradient approach to it.

  **A sweep for orphans found three**, none repaired here. It covered the names the deleted files
  defined, the packages they imported, the names they consumed from `src/`, and references to the
  deleted paths and filenames — of which it found none. It is not a guarantee that nothing else was
  missed.

  `src/training/train.jl:13-14` holds a commented-out `loss_gradient` method — the signature on `:13`
  and the body on `:14` — whose body calls `∇loss_single`, a name the two emitted files defined. The
  lines are left exactly as they were, inert. The `loss_single` generic in `src/training_method/` is
  a *different* function, still defined, still called there and still exported.

  `src/utils.jl` defined eight unexported methods — four of `rdevelop`, four of `develop` — whose
  only references outside their own definition lines were in `build_loss.jl` (`:11`, `:13`, `:14`,
  `:20`, `:25`). The `develop` in `scripts/test/test.jl` is that script's own local definition,
  `build_loss_test.jl:5` took its `develop` from its `using` list rather than from `src/utils.jl`,
  and the `Pkg.develop` calls elsewhere in the repository are a different function. Deleting
  `scripts/loss/` therefore left all eight without a caller, and **they are removed later in this
  same release** — see *Removed (breaking)*.

  `Distances` in `scripts/Project.toml` is left declared but is no longer used under `scripts/`. The
  references the sweep found were `using Distances` at `build_loss_test.jl:8`, two `sqeuclidean`
  calls at `build_loss_test.jl:101`, and the `SqEuclidean` type parameter in the emitted files.
  Nothing under `scripts/` uses `BenchmarkTools` or `KernelAbstractions` either, but that was already
  so before this change — `Distances` is the one this deletion newly orphans.

- **Six research one-off scripts are deleted.** Each named a symbol the package no longer has, or a
  data file that does not exist anywhere in this tree; running each one confirmed the failure.

  - `scripts/ForcedHamiltonianSystem.jl` and `scripts/TimeDependentHarmonicOscillator_Analytic.jl`
    import `QPT2` from `GeometricMachineLearning`, and the second also imports `ParametricLoss`;
    neither name is defined or exported anywhere in `src/`. The first also calls `ForcedSympNet`,
    likewise absent. Both raise `UndefVarError: QPT2 not defined`, not at the `using` line but at
    the docstring'd function definition that uses `QPT2` as a type parameter (line 37 of the first
    script, line 49 of the second).
  - `scripts/normal_forms/non_rev_ham.jl`'s first failure is `Chain` at line 4, a three-way
    ambiguity: `Lux.Chain`, `AbstractNeuralNetworks.Chain` (re-exported by
    `GeometricMachineLearning`), and `SymbolicUtils.Rewriters.Chain`, declared `public` and loaded
    transitively — the script never `using`s `SymbolicUtils` itself. Patching that around shows the
    next blocker is
    `Gradient`, called bare but never exported (`GradientLayerQ`/`GradientLayerP` are the exported
    names). `SymplecticMatrix`, removed from the package in `444e6fac` (2023-05-31), sits only
    inside a function the script never calls, so it is not what stops this script.
  - `scripts/psd_auto_toda.jl` calls `SymplecticMatrix`, `SymplecticStiefelLayer` (never exported —
    `src/GeometricMachineLearning.jl:169` says so directly) and `StandardOptimizer`, none of which
    exist in `src/`. Even the 2026-08-16 commit that replaced this file's `GLMakie`/`Plots` calls
    with `CairoMakie` left these breaks in place.
  - `scripts/particles.jl` and `scripts/particles_cuda.jl` read
    `../[../]ReducedBasisMethods/runs/BoT_Np5e4_k_010_050_np_10_T25.h5`. The sibling
    `Packages/ReducedBasisMethods` repository exists but has no `runs/` directory and no file of
    that name in its git history; both scripts fail at `h5open` before either reaches a training
    step, and `particles_cuda.jl` fails there before any CUDA call.

  None of the six has a replacement inside the package a reader could substitute, so none is a
  one-line repair. This is filed here rather than under *Removed (breaking)*: `scripts/` is not part
  of the package, so no user of `GeometricMachineLearning` can break on it — the same reasoning that
  put the `scripts/loss/` deletion above in this section.

  `NLsolve` and `NNlib` in `scripts/Project.toml` are left declared but are no longer used under
  `scripts/`, exactly as `Distances` is above. The references were `using NLsolve` at
  `psd_auto_toda.jl:5`, and `using NNlib: relu` at `ForcedHamiltonianSystem.jl:5` and
  `TimeDependentHarmonicOscillator_Analytic.jl:6`. A grep for either name over the surviving
  `scripts/` tree now returns only the `[deps]` lines themselves.

- **`scripts/reproduction/harmonic_oscillator.jl` trains through `DataLoader` + `Batch` +
  `Optimizer` instead of `TrainingData` + `TrainingSet` + `train!`.** The old path no longer ran: it
  failed inside `src/data/data_training.jl:57`, `UndefVarError: timestep not defined in
  GeometricMachineLearning`, before ever reaching the neural network. `BasicSympNetMethod` needed no
  modern successor — `GSympNet` already trains through the generic `Optimizer` functor, as
  `scripts/reproduction/sympnets/sympnet_toda_lattice.jl` already does — so this is the same
  substitution, not a new one. The script now builds `DataLoader(ensemble_solution)` directly (a
  method for exactly this `EnsembleSolution` shape already exists at
  `src/data_loader/data_loader.jl:369`).

  **`plots.jl`'s seven plotting functions are retyped onto `DataLoader` and `NeuralNetwork`, and
  `plot_result` is called again.** Each keeps its original purpose — the two-form `plot_*!`/`plot_*`
  convention is unchanged — and only how it reaches its data moves: `_trajectory` reads a
  trajectory straight out of `dl.input.q`/`dl.input.p` instead of `get_data`;
  `plot_verification!` and `plot_prediction!` roll a trajectory out with `iterate(nn, ...)` instead
  of repeated calls to `nns.nn`; `plot_result`'s bounding box and trajectory sampling read
  `dl.n_params` and `dl.input` instead of `get_nb_trajectory`/`get_data`. The script now ends by
  calling `plot_result(dl, nn, H; ...)` again, producing the same four-panel PNG
  (`GSympNet_4-10_on_Harmonic_Oscillator.png`) as before, verified by running it and inspecting the
  four panels. The whole script runs to completion in about 40 s in an isolated process.

  Two details of `plot_result` are not a straight translation. The bounding box is now
  `minimum(dl.input.q[:, 1, :])` and its three siblings, over **every** component of every initial
  condition. The old code built a vector of `NamedTuple`s and called `min(vectors...)`, which
  compares vectors lexicographically — for the one-degree-of-freedom harmonic oscillator this is
  the same number, but the lexicographic form is not what a bounding box wants. And the first
  panel's title is `"Data"`, not `"Datas"`.

  **`plot_loss` is implemented rather than left an empty stub**, and `plot_prediction!` no longer
  takes a `DataLoader`. `plot_loss!`/`plot_loss` follow the file's two-form convention and draw the
  `loss_array` the `Optimizer` functor returns on a logarithmic axis; the script saves it as
  `GSympNet_4-10_on_Harmonic_Oscillator_loss.png`, which is what
  `scripts/reproduction/sympnets/sympnet_toda_lattice.jl` already does with its own loss array.
  Before this, `loss_array` was bound and never read. `plot_prediction!` and `plot_prediction` drop
  their `dl` argument because neither body ever touched it — every initial condition reaches them
  through `initial_cond`.

  `scripts/reproduction/harmonic_oscillator.jl` also drops `using GeometricSolutions` and
  `using GeometricEquations`. No name from either package appears in the file: `hodeensemble` and
  `exact_solution` both come from `GeometricProblems.HarmonicOscillator`.

- **Default constants now use the lowercase `<prefix>_<name>_default` naming convention.**
  Seven constants are renamed: `ST_N_SYMPNET_DEFAULT`, `ST_L_DEFAULT`,
  `ST_SYMPNET_ACTIVATION_DEFAULT` and `ST_ATTENTION_ACTIVATION_DEFAULT` in
  `src/architectures/symplectic_transformer.jl`, `STI_ATTENTION_ACTIVATION_DEFAULT` in
  `src/architectures/standard_transformer_integrator.jl`, and
  `SYMPLECTICATTENTION_SYMMETRIC_DEFAULT` and `SYMPLECTICATTENTION_ACTIVATION_DEFAULT` in
  `src/layers/symplectic_attention.jl`. Each takes the lowercase form its neighbours already use —
  `st_n_sympnet_default`, `sti_attention_activation_default`, `sa_symmetric_default` and so on —
  joining the 31 constants in `src/` that spell it that way. The first two files had both spellings
  side by side. None of the seven is exported.

  `src/architectures/hamiltonian_neural_network.jl`'s three (`HNN_nhidden_default`,
  `HNN_activation_default`, `GHNN_integrator_default`) are deliberately left: they are internally
  consistent in an acronym-prefixed form, and PR #207 rewrites that file.

### Changed (breaking)

- **`SymplecticAttentionQ(M)` and `SymplecticAttentionP(M)` now default to `symmetric = true`.** They
  defaulted to `false` before, while their docstrings interpolated a constant saying `true` — the
  documented default was not the one a caller got. The only in-tree caller, `SymplecticTransformer`,
  passes `symmetric = arch.symmetric` at `src/architectures/symplectic_transformer.jl:90` and `:94`,
  where that value is `true` only because the constructor defaults to `st_symmetric_default`, which is
  `true` at `src/architectures/symplectic_transformer.jl:6`, so nothing in the package, the tests, the
  docs or the scripts changes behaviour. An external caller of either layer now gets a
  `SymplecticAttention{M, M, LayerType, :symmetric}` with a `SymmetricMatrix` weight instead of a plain
  matrix, and a `parameterlength` that reflects the symmetric constraint — for `M = 4` (i.e. `M2 = 2`),
  `(2+1)*2÷2 = 3` instead of `2*2 = 4`.

  The keyword is now also typed `::Bool`, so passing a non-boolean value is a `MethodError` rather
  than silently taking the `:arbitrary` branch.

- **`VolumePreservingLowerLayer` and `VolumePreservingUpperLayer` applied to a vector return a
  vector.** They returned an `n × 1` `Matrix`. Neither layer does the shaping: their `:no_bias`
  method is `x + d.activation.(ps.weight * x)`, and `GeometricOptimizers` 0.8 is where
  `LowerTriangular * ::AbstractVector` stopped returning an `n × 1` matrix — which is what
  `LinearAlgebra` returns for every other matrix type, so the old shape was the anomaly. The
  broadcast then widened `x` to match it. The two doctests on those layers and the two assertions
  in `test/layers/volume_preserving_feedforward.jl` are corrected to the vector. A caller who
  needs the old shape writes `reshape(y, :, 1)`.

  A matrix or a 3-tensor argument is unaffected; only the vector shape moves.

### Fixed

- **Multiplying a `PoissonTensor` by a `StiefelManifold` threw a `MethodError`, and twenty-five
  other ambiguities went with it.** Both names are exported by this package, so this was two
  exported types that could not be multiplied:

  ```julia
  𝕁 = PoissonTensor(4, Float32)
  Y = StiefelManifold(Matrix(qr!(rand(Float32, 4, 2)).Q)[:, 1:2])
  𝕁 * Y      # MethodError: *(::PoissonTensor{Float32, …}, ::StiefelManifold{…}) is ambiguous
  ```

  The cause was that `PoissonTensor <: AbstractMatrix{T}` while `*(𝕁::PoissonTensor{T},
  v::AbstractMatrix{T})` claimed the whole right-hand side, so it collided with every
  `*(::AbstractMatrix, ::X)` that `ArrayLayouts`, `FillArrays`, `Symbolics` and
  `GeometricOptimizers` define for their own special array type `X`. Narrowing the three array
  methods to a `Strided…` right-hand side excludes each `X` — see *Removed (breaking)* — and the
  call above now resolves to `GeometricOptimizers`' own `*(::AbstractMatrix, ::StiefelManifold)`,
  so the answer comes from the package that owns the type.

  **Nine more were the same defect on the same type, through `getindex`**, and they were visible
  only from inside `Pkg.test()`: `runtests.jl` loads `Zygote`, `GeometricIntegrators` and `HDF5`
  before `aqua.jl`, which pulls in `BandedMatrices` and `BlockArrays` as transitive extension
  dependencies, and neither loads with this package alone. Both add `getindex` methods to
  `AbstractMatrix` for their own index types, and `getindex(𝕁::PoissonTensor, i, j)` was exactly as
  generic on its indices. Typing them `::Int` — the one method an `AbstractArray` has to supply,
  with every other index shape built on it by `Base` — excludes them.

  | measured on | before | after |
  |:--|--:|--:|
  | `GeometricMachineLearning` loaded alone | 18 | 1 |
  | with everything `runtests.jl` loads before `aqua.jl` | 27 | 1 |

  The two numbers agreeing is the point, and it is what lets `test/aqua.jl` assert the count now:
  the one pair left is this package's `Dense` functor against `AbstractNeuralNetworks.Affine`, and
  nothing outside this repository's own `[compat]` moves it. That pair is benign — `Dense` is not a
  subtype of `Affine` and the two have no common instance, so no call can reach it — and it is
  recorded as *B7*. **This closes *B8*.**

  The five ambiguities that had already been triaged for witnesses were fixed earlier in this
  release, and took the count from 23 to 18: `_GMLGradient` against `SimpleSolvers.Gradient`, and
  the four loss functors against `AbstractNeuralNetworks.NetworkLoss`.

- **Building the minibatch index set is linear again, and its return type is concrete.**
  `batch_over_two_axes` grew a tuple by splatting, `batches = (batches..., …)`, once per minibatch.
  Every iteration built a new tuple type, so the function inferred as
  `Tuple{Vararg{Vector{Tuple{Int, Int}}}}` — not concrete — and the `for batch_indices in batches`
  loop in `optimize_for_one_epoch!` dispatched dynamically once per batch. It returns a
  `Vector{Vector{Tuple{Int, Int}}}` now.

  Measured in cold `--check-bounds=auto` processes, on `DataLoader(rand(Float32, 4, n))` with
  `Batch(8)`:

  | columns | minibatches | before | after |
  |--:|--:|--:|--:|
  | 200 | 25 | 13,904 B, 0.014 ms | 10,464 B, 0.001 ms |
  | 2,000 | 250 | 369,824 B, 0.587 ms | 99,440 B, 0.009 ms |
  | 8,000 | 1,000 | 4,530,736 B, 41.77 ms | 397,088 B, 0.032 ms |

  Four times the minibatches used to cost fifteen times the wall clock; it now costs four times the
  memory and the wall clock grows with it. `test/data_loader/batch_index_set.jl` asserts both
  properties — that the inferred return type is concrete, and that the allocation ratio between 250
  and 1,000 minibatches stays below six — so neither can come back unnoticed.

  **The functor's output is a vector, not a tuple, which is visible to callers.** The docstrings of
  `Batch` and `number_of_batches`, the `data_loader` documentation page and the two tests that
  mirror those doctests all say so now; `length.(batch(dl))` returns `[2, 2, 1]` where it returned
  `(2, 2, 1)`. Everything that iterates the result, takes its `length` or `vcat`s it is unaffected.

- **A `Float32` network stays `Float32` through training, `_norm` and a few more corners that used
  to promote silently to `Float64`.**

  - **The training history `(o::Optimizer)(nn, dl, batch, n_epochs, loss)` returns is now
    `float(eltype(dl))`.** `zeros(n_epochs)` at `src/data_loader/optimize.jl` had no element type,
    so a `Float32` network's loss curve came back `Vector{Float64}` even when every loss value
    written into it was `Float32`. It is `float(eltype(dl))` rather than `eltype(dl)` because a
    loader over integer data would otherwise get an integer history, and the first `Float` loss
    written into it would raise `InexactError` where the untyped `zeros` did not. `float` is the
    identity on every floating-point type, so the `Float32` case is unaffected. (Some losses widen the accumulator to `Float64` regardless — see
    `AbstractNeuralNetworks`' own `_norm(::NamedTuple)`, which has the identical `√length(dx)`
    defect this release fixes in this package's `_norm` below — but the returned array is typed
    now, so it narrows back to `T` on write either way.)
  - **`_norm` returns the element type of its argument for all three of its methods.** The `(q, p)`
    arm divided by `√2` and the generic `NamedTuple` arm by `√length(dx)`, both `Float64` literals
    that widened a `Float32` sum; the plain-`AbstractArray` arm was already correct. This reaches
    users through `reduction_error` and `projection_error`
    (`src/reduced_system/reduced_system.jl`), so a `Float32` reduced-order model used to report its
    error in `Float64`. **The test asserts `_norm` itself, not those two callers** — their element
    type follows from `_norm`'s, and nothing pins it.
  - **`DataLoader(::EnsembleSolution)` types its zero-filled buffer.** The `zeros(sys_dim,
    input_time_steps, n_params)` in `src/data_loader/data_loader.jl` had no element type, unlike
    the three sibling constructors in the same file that all write `zeros(T, ...)`. The fix is
    correct by inspection — it matches the three siblings character for character — but the method
    it fixes is unreachable with this package's current dependencies, so no test exercises it. See
    *Open Issues* below.
  - **The GO-native leaf optimizer step now scales in the parameter's own element type.**
    `_leaf_optim_step!` (`src/optimizers/optimizer.jl`) called `GeometricOptimizers._rmul!(
    direction(cache), step_size)` with the raw `step_size`, which the step-size funnel always hands
    over as a `Float64` regardless of the parameters' type — unlike the three `_euclidean_update!`
    methods a few lines below, which all convert with `T(step_size)` first. A `Float32` layer was
    therefore scaled at `Float64` precision and only rounded back to `Float32` on write. The
    step-size funnel itself, including `_default_step_size`'s two literals, stays in `Float64` and
    converts at the point of use, which is the pattern the rest of this file already follows.
  - **`parameterlength` for `PSDLayer` and `MultiHeadAttention{M,M,true}` no longer routes an
    integer count through `Float64` division and back through `Int(...)`.** Both are rewritten
    with `÷` alone, which is exact by construction; the value does not change for any size the
    existing tests use, but the old `Float64` path silently rounds to the wrong integer once the
    intermediate product exceeds `2^53` (verified against `BigInt` arithmetic).
  - **`parameterlength(::GrassmannLayer{M, N})` returned a `UnitRange` whenever `M >= N`.** A
    colon stood where the product belongs — `(M - N):N` instead of `(M - N) * N` — so
    `parameterlength(GrassmannLayer(10, 4))` was `6:5`, an empty range, rather than `24`. It was
    the third member of the set audited here and the only one that was wrong in kind rather than
    in rounding. Nothing asserted it: `parameterlength` is reported, not used to size an array,
    and the layer's own test only trains a chain containing it. The count is now the dimension of
    the Grassmann manifold, `k * (n - k)` for `n = max(M, N)` and `k = min(M, N)`, and the test
    derives that independently and checks it is symmetric in the two sizes.
  - **`ClassificationLayer`'s `average = true` and `average = false` methods were inspected for
    the same class of defect and found not to have it.** Their two doctests
    (`src/layers/classification.jl`) show different element types — `Matrix{Float64}` for
    `average = true`, `Matrix{Int64}` for `average = false` — because both doctests hand the layer
    a hand-written `Int` weight and an `Int` input directly, bypassing `initialparameters`. Through
    any real construction the weight is `KernelAbstractions.allocate(device, T, ...)` for the
    network's own `T`, and both methods then return `T`, checked here for `T = Float32` on a
    2-axis and a 3-axis input: `sum(mat_tensor_mul(weight, output), dims = 2) / size(output, 2)`
    (the average) and `weight * @view output[:, end:end]` (the last column) both promote an `Int`
    weight the same way a `Float32` one does not need to be promoted at all. Left as intended, not
    fixed: an average is a division and must turn an all-`Int` input into a float, the same as
    `Base.mean` does, while picking the last column is a plain selection and need not, the same as
    `last` does not — the doctests are the one place both operands are `Int` at once, and they are
    left unchanged.

- **`ReducedLoss` is trainable through the `Optimizer` functor.** Its functor annotated the
  parameter argument `params::NetworkParameters`, and it was the only loss in
  `src/loss/losses.jl` that annotated it at all. `Zygote.pullback` evaluates the forward pass with
  the parameters **unwrapped** — the closure body receives the underlying `NamedTuple`, not the
  `NetworkParameters` handed to `pullback` — so the annotated method did not match there and the
  call fell through to the untyped `NetworkLoss` fallback in `AbstractNeuralNetworks`. That
  fallback's body is an `error`, so what a caller saw was `Functor not defined for NetworkLoss of
  type ReducedLoss{…}` rather than a `MethodError` naming the argument types.

  Measured, with one closure and one argument: called plainly it receives a `NetworkParameters`,
  and through `Zygote.pullback` it receives a `NamedTuple`. The failure is therefore in the
  forward pass, which is also what the original stack trace shows — Zygote differentiating the
  `error` call, having already selected the fallback going forwards. The reverse pass is not
  implicated: the tangent comes back as a `NetworkParameters`, correctly wrapped.

  This is the path the symplectic autoencoder tutorial documents, so it was wrong for every user
  who followed it, not only for the two scripts here. Nothing had caught it because nothing ran
  it: the only `ReducedLoss` use under `test/` was a docstring example that calls the loss
  directly, which dispatches either way, and the tutorial's training sits in a plain ```julia
  fence that Documenter renders and never executes.

  `test/losses/reduced_loss_optimization.jl` closes that hole — it trains a reduced integrator
  through the functor, and it was checked to fail, with exactly that message, when the annotation
  is put back.

- **All 25 entry points run to completion, where seven did.** The survey above ran over the 25
  files that were there then, and found seven completing, five still computing at the ceiling and
  13 failing. One of those 25 is deleted below, leaving 24, and
  `verification/symplectic_euler_loss_modified_hamiltonian.jl` arrives with the HNN tutorial entry
  above — 25 in total, three under `verification/` and 22 under `reproduction/` — and every one of
  them now runs. Each
  failure was found by the new CI gate rather than by reading, and each cause was measured. The
  classes that recur across several files:

  - **`save` and `load` are not exported names any more.** Seven scripts called a bare `save` and
    one a bare `load`; they mean `CairoMakie.save` for a figure and `JLD2.save`/`JLD2.load` for
    weights.
  - **Eight scripts write into an output directory they do not create** — `comparison_plots/`,
    `phase_space_samples/`, `plots/`, `abc_flow/`, `rigid_body/` and
    `symplectic_autoencoder_validation/`. Each now calls `mkpath` first. This is the class that
    cannot be found locally: once any earlier run has made the directory, every later run passes,
    and only a fresh checkout fails. Four of them surfaced as gate failures; the other four were
    found by reading the save sites of the scripts those four sat beside.
  - **Two scripts built a `Float64` network against a `Float32` `DataLoader`.** The networks now
    name their element type.

  The rest, one by one:

  - `scripts/utilities/convert_jld2_to_h5.jl` **corrupted `docs/Project.toml`.** It activated the
    documentation environment and called `Pkg.develop(path = "..")` on it, which writes a
    machine-local absolute path into that file's `[sources]` table — where a relative `{path =
    ".."}` already stood. It runs in the scripts environment now, which has the three packages it
    needs, and activates nothing.
  - `scripts/verification/network_parameters_gradient_projection.jl` could not load:
    `ChainRulesCore` and `NeuralNetworkParameters` were not in `scripts/Project.toml`. Both are now.
  - `scripts/reproduction/symplectic_autoencoders/training.jl` called
    `AdamOptimizer(η, β₁, β₂, δ)`. `Adam` dropped the `η` field it never applied to the direction,
    and made the other three keywords precisely so that the old positional call fails instead of
    silently reading `η` as `β₁`. The learning rate is the `Optimizer`'s `step_size` now.
  - `scripts/reproduction/symplectic_autoencoders/plot_waves.jl` wrote into a `plots/` directory
    that does not exist, and read a snapshot matrix it never said anything about producing. It
    creates the directory, and runs `integration.jl` itself when the matrix is absent.
  - `scripts/reproduction/symplectic_transformer/double_pendulum_phase_space_plot.jl` and
    `double_pendulum_short_integration.jl` imported `timespan` and `timestep` from
    `GeometricProblems.DoublePendulum`, which declares neither: they are `DEFAULT_TIMESPAN` and
    `DEFAULT_TIMESTEP`. The sibling `double_pendulum.jl` was repaired earlier in this release; these
    two carried the same defect and were not in that sub-task's list.
  - `double_pendulum_short_integration.jl` also had `const` on a local, which is a lowering error
    that stops the whole file, and a `dl` that the same function assigned after using the outer one
    — so the repaired file would have failed on an undefined local. The inner one is `dl_short`.
  - `scripts/reproduction/sympnets/sympnet_pendulum.jl` indexed its data from zero. `pendulum_data`
    returns `1 × n_time_steps` matrices and once returned `OffsetArray`s; the script now flattens
    them with `vec` and counts from one, and its loss draws the predicted index from `2:ntime`
    rather than `1:ntime`, since it reads the point before.
  - `scripts/reproduction/volume_preserving_feedforward/abc_flow.jl` loaded `Metal`, which is not a
    dependency and does not install on the Linux runner, and then built `Batch(batch_size, 1)` — a
    `Batch{:Transformer}` of sequence length one — for a `NeuralNetworkIntegrator`, whose loss
    defaults only for a `Batch{:FeedForward}`. It runs on the CPU, with the Apple-GPU setup it was
    written for recorded in a comment beside the backend constant. **It reproduces its figure in
    `Float64` on the CPU now, where the committed one was made in `Float32` on the GPU.**
  - `scripts/reproduction/sympnets/sympnet_pendulum.jl` was three API generations behind.
    `Gradient(n, upscaling, activation; change_q)` split into `GradientLayerQ` and
    `GradientLayerP`; `Lux.Chain` rejects those with "Encountered a non-AbstractLuxLayer in Chain",
    because they are `AbstractNeuralNetworks` layers, so the container is the `Chain` this package
    exports and the network applies to `(input, parameters)` with no state to thread; and
    `optimization_step!` takes `GlobalSection(ps)` where the script passed the model. `using Lux`
    goes with them — nothing in the file needed Lux once the container changed, and while both were
    loaded a bare `Chain` was ambiguous and resolved to nothing.
  - **`scripts/reproduction/symplectic_autoencoders/training.jl` is rewritten onto the current
    API, and its reduction-error study runs again.** It was the furthest behind of any script here,
    and every layer only became visible once the one above it was repaired: `AdamOptimizer`'s
    signature, `PSDLayer`'s `retraction` keyword (the retraction is the `Optimizer`'s now),
    `GradientQ`/`GradientP`, `initialparameters`' signature, the bare `loss` that is
    `AutoEncoderLoss`, its output directory, and then the two structural ones below.

    Its **training** was a hand-rolled loop over `redraw_batch!(dl)` that counted its own iterations
    from `dl.batch_size`. A `DataLoader` carries neither: the batch is a `Batch` and the loop is the
    `Optimizer` functor. That loop also wrapped both the pullback and the optimization step in
    `try … catch; continue`, so a run in which *every* step failed was indistinguishable from one
    that worked — which is why the script could be this far out of date without anyone noticing.

    Its **reduced systems** were built from closures over hand-sliced parameters. `ReducedSystem`,
    `Symplectic`, `perform_integration_full`, `perform_integration_reduced` and
    `reduced_vector_field_from_full_explicit_vector_field` are all gone, and the replacement
    `HRedSys` takes a `NeuralNetwork{<:SymplecticEncoder}` and a
    `NeuralNetwork{<:SymplecticDecoder}`. So the reductions are neural networks now: `PSDArch` with
    `solve!` for the proper orthogonal decomposition the script computed by hand with `svd`, and
    `SymplecticAutoencoder` for the encoder/decoder chain it spelled out layer by layer.
    `integrate_full_system`, `integrate_reduced_system`, `reduction_error` and `projection_error`
    replace the four retired entry points.

    One thing changes shape. The full solution came from a `ReducedSystem` built with `nothing` for
    both encoder and decoder; `HRedSys` will not take that, so the first reduced system of each `μ`
    sweep supplies it. It is the same quantity — the full system does not depend on the reduction —
    computed once per `μ` as before.

    **It is not deleted in favour of `online_sympnet.jl`, because that script does not cover it**:
    a different problem (the parametrised wave equation against the Toda lattice), a sweep over
    fourteen reduced dimensions and four parameter values against one of each, and the PSD-versus-
    autoencoder projection and reduction error that is this script's whole product, which
    `online_sympnet.jl` has commented out. The run produces its four `plots/v3mu*.png` again.
  - Both `scripts/reproduction/symplectic_autoencoders/online_*.jl` get their element types, their
    backend switch, their `JLD2.save`/`CairoMakie.save` qualifications and, for
    `online_transformer_for_sae.jl`, an explicit statement of the weights dependency it has on
    `online_sympnet.jl`. Both then ran once the `ReducedLoss` annotation above was removed; neither
    is skipped.

- **The reproduction scripts call `default_parameters()` rather than passing the name.**
  `GeometricProblems` defines `default_parameters(::Type{T} = Float64) where {T}` in each problem
  module, so the bare name is the function itself, not the parameter `NamedTuple` the scripts want.
  Fourteen sites across seven files in `scripts/` now call it. The sites under `docs/src/tutorials/`
  were already correct.

- **The Hamiltonian passed to `plot_result` in `scripts/reproduction/harmonic_oscillator.jl` takes
  its arguments in the right order.** `HarmonicOscillator.hamiltonian` is
  `(t, q, p, params)`, but `H` passed the momentum slice as `t`, `0.0` as `q` and the whole state
  vector as `p`, so every call was a `MethodError` and no contour was ever drawn. `H` now evaluates
  to `p² / 2m + k q² / 2`, which is what `plots.jl` expects to contour over the phase space grid.

- **Three reproduction scripts run again; two more get one blocker removed but still fail.**
  `GeometricProblems.DoublePendulum` no longer defines `timespan` or `timestep` — the values are
  `DEFAULT_TIMESPAN` and `DEFAULT_TIMESTEP` — so
  `scripts/reproduction/volume_preserving_feedforward/double_pendulum.jl` and
  `scripts/reproduction/symplectic_transformer/double_pendulum.jl` import `DEFAULT_TIMESPAN`
  instead. The first of the two also dropped an unused `hamiltonian` from that import. Both
  `CairoMakie` and `GeometricMachineLearning` export `save`, which makes the bare name ambiguous, so
  `scripts/reproduction/sympnets/sympnet_toda_lattice.jl` and
  `scripts/reproduction/symplectic_transformer/double_pendulum.jl` write `CairoMakie.save`. The
  second wrote into a `comparison_plots/` directory that nothing creates, and now calls `mkpath`
  first. Those three now run to completion, or past two minutes of training without error.

  The two `scripts/reproduction/sympnets/sympnet_pendulum*.jl` included a `pendulum.jl` beside them,
  where the file is `scripts/utilities/pendulum.jl`. Correcting the path only moves their failure:
  both now abort on their first `lines!` call, because `pendulum_data` returns 1×N matrices and
  Makie wants vectors. Further back they still name `Gradient`, which this package no longer
  exports, and `Chain`, which is ambiguous with `Lux`'s. They are stale against an API several
  releases old and need a rewrite, not a repair. **Neither runs.** The CUDA variant fails at the
  same `lines!` call, before it reaches any CUDA code, so this is not about absent hardware.

- **The double pendulum validation problem got the wrong keyword, and its training the wrong batch.**
  `GeometricProblems.DoublePendulum.hodeproblem` takes `parameters`, and
  `scripts/reproduction/volume_preserving_feedforward/double_pendulum.jl` passed `params`, so the
  corrected `default_parameters()` above never reached it. The same script built its feedforward
  batch with `Batch(batch_size, 1)`, which is a `Batch{:Transformer}`; an `Optimizer` call on a
  `VolumePreservingFeedForward` network has no method for that, and the training threw a
  `MethodError`. It is `Batch(batch_size)` now.
  `scripts/reproduction/volume_preserving_feedforward/rigid_body.jl` built the same wrong batch for
  the same kind of network, and is corrected with it. That script needs a CUDA driver to reach the
  call, which is why the fault survived this long.

- **The tensor Cayley kernels are checked for orthonormality in `Float32`.**
  `test_tensor_cayley2` through `test_tensor_cayley5` each took a `T::Type` argument and then
  ignored it: every one built its input with `rand(n, n, third_dim)`, which is always `Float64`.
  `check_all(Float32)` therefore ran exactly the same arithmetic as `check_all(Float64)`. The four
  now build with `rand(T, n, n, third_dim)`.

  What this adds is the orthonormality assertion in single precision, and at the time of this
  change the 5×5 was exercised nowhere but here.
  `tensor_cayley2` through `tensor_cayley4` did already run in
  `Float32`: `test/attention_layer/attention_setup.jl` sends `Float32` parameters through
  `VolumePreservingAttention` at sequence lengths 2, 3 and 4, which is what selects those three
  kernels. Those tests assert volume preservation and parameter element type, never `B * B' ≈ I`.
  They did not reach `tensor_cayley5` at all — their fourth case is sequence length 10, which takes
  the generic `cpu_tensor_cayley` branch instead. The *Infrastructure* entry
  *The volume-preserving attention tests cover sequence length 5* closes both gaps.

  The kernels pass the orthonormality assertion in single precision with a wide margin, and no
  tolerance was touched. Over 40 000 random slices per size, the quantity `B * B' ≈ one(B)` actually
  compares — `norm(B * B' - I)` against `rtol * max(norm(B * B'), norm(I))`, with
  `rtol = sqrt(eps(Float32))` = 3.45e-4 — reaches at most 0.07% of what it is allowed for the 2×2,
  0.12% for the 3×3, 0.14% for the 4×4 and 0.15% for the 5×5. The kernels are also type-preserving:
  a `Float32` input gives a `Float32` result rather than silently promoting.

  `check_all` calls all four sizes, so every Cayley kernel is now exercised in both precisions.
  `check_orthonormal_property` takes an `AbstractArray` rather than an `Array`, so a GPU backend
  can reuse it.

- **The `*_inverse_pullback` tests checked one slice ten times.** All five loop `for i in 1:k` but
  indexed every slice with `k` — the slice count, which is the function's own argument, not the loop
  variable — so each iteration re-compared the last slice. The `rrule`s for `tensor_inverse2`,
  `tensor_inverse3`, `tensor_inverse4` and `cpu_inverse` were asserted on a tenth of the slices they
  named; `tensor_inverse5`'s on none, its two entries being commented out. The indices are `i` now,
  and all five pass slice by slice, the 5×5 pair included — the kernel regeneration entry above
  enables it.

  Two consequences of the wrong index go with it. The per-slice pullback is `pullback_i` rather than
  `pullback_k`, a name that was accurate only while the loop compared slice `k`. And the whole-tensor
  cotangent is computed once into `in_diff` above the loop rather than rebuilt on each of the ten
  iterations, nine of which were redundant.

- **The shape of the optimizer cache no longer depends on which types `GeometricOptimizers` happens
  to accept.** `_make_optimizer_cache` and `_make_optimizer_state` asked the capability question
  (`x isa GeometricOptimizers.OptimizerSolution`, via `_use_go_cache`) *before* the structural one, so
  a `NetworkParameters` reached the container branch only because it is not currently a member of that
  union. The moment `GeometricOptimizers` adopts the container — which is the next thing it does — the
  root of a network would have matched `_use_go_cache` instead, and a whole network would have been
  given one cache rather than one per layer, with `_leaf_optim_step!` handed the entire tree and
  `_GMLGradient` handed a `NetworkParameters` it has no method for. A `MethodError` on the first step
  of every training run, from a change that reads as purely additive upstream.

  The `NetworkParameters` branch now comes first. The `NamedTuple` branch deliberately stays *after*
  `_use_go_cache`, and that asymmetry is the fix rather than an oversight: a layer is a `NamedTuple` of
  arrays, which is exactly what one `GeometricOptimizers` cache is for, so hoisting it too would
  descend into the individual weights. Behaviour today is unchanged, which is what makes it safe to
  land before the upstream release rather than with it.

  `_tree_optim_step!` had the same inversion in its descent into `λY`, and it is fixed the same way:
  the test now names both container types, because a tree of sections is something to descend into
  whichever type carries it. Today only a `NamedTuple` arrives, since this package's own
  `GlobalSection(::NetworkParameters)` unwraps the container first — but that method is the one it
  gives back next, and its replacement upstream returns a container, at which point a single
  `isa NamedTuple` would have handed every layer the whole tree instead of its own section.

  `test/optimizers/utils/optimization_step.jl` is the regression net, and pins the shape rather than
  the run: a network's cache and state are `NamedTuple`s keyed by its layers, with one
  `GeometricOptimizers` cache and one state per layer — not one for the root, and not one per weight.
  `test/optimizers/structured_array_parameters.jl`, four architectures × four methods, covers the step
  itself.

- **`test/runtests.jl` ran the tensor-inverse tests twice.** It included
  `test/kernels/tensor_inverse.jl` from two `@safetestset` blocks — `"Custom inverse for 2x2, 3x3,
  4x4, 5x5 matrices"` and `"Test parallel inverses"` — with no GPU guard, no version guard and no
  other condition on either, so a full `Pkg.test()` evaluated the same 140 assertions 280 times for
  no added coverage. `"Test parallel inverses"` is the one that stays: it entered with the two kernel
  test files themselves, alongside its `"Test parallel Cayley"` sibling, and still sits next to it.
  `"Custom inverse for 2x2, 3x3, 4x4, 5x5 matrices"` arrived four days later inside an unrelated
  data-loader commit, which added a second `include` of `test/arrays/triangular.jl` in the same
  breath — a slip, not a second configuration, and the two halves of the file were never a CPU/GPU
  split. `test/kernels/tensor_cayley.jl` was included once already, and no `include` in
  `test/runtests.jl` is repeated now.

- **`git status` no longer reports the data file that a script generates.**
  `scripts/reproduction/symplectic_autoencoders/integration.jl` writes a snapshot matrix of about
  7.9 MiB at its full size, and still writes one on every run. `.gitignore` did not cover it, so the
  working tree came back dirty each time and the artefact sat one staging sweep away from entering
  the history. It is ignored now; deleting it is still a manual step.

  Where it lands depends on how the script is started: the file name reaches `h5open` as a bare
  relative string, so it is written to the process working directory rather than beside the script.
  Started from the repository root it appears at the root; started from
  `scripts/symplectic_autoencoders/`, it appears there. Both invocations are covered — the root by
  an anchored `/snapshot_matrix*.h5`, which also takes in the `snapshot_matrix2.h5` named by the
  script's `p_zero` branch, a branch not taken as committed; the script's own directory by
  `scripts/**/*.h5`.

  Neither pattern matches the six committed network weights under `docs/src/tutorials/` —
  `sae_parameters.h5`, `integrator_parameters.h5`, `integrator_parameters_psd.h5` and
  `transformer_rigid_body_nn_{st,vpff,vpt}.h5` — which the tutorials load in `@setup` and `@example`
  blocks instead of retraining. Keeping the patterns off that directory is what leaves room for a
  *new* weight file to be committed there: a bare `*.h5` would leave the six already-tracked files
  alone, but would make `git add` refuse a seventh.

- **`MatrixSoftmax` no longer overflows to `NaN` on ordinary input.** Both its methods computed
  `exp.(x)` directly, with no subtraction of the maximum, so
  `MatrixSoftmax()(Float32[100 0; 0 0])` came back `Float32[NaN 0.0; 0.0 0.0]` — and
  `MatrixSoftmax` is the default `attention_activation` of `SymplecticAttentionQ`/`P` and
  `SymplecticTransformer`, applied to an unbounded learned weight, so this was reachable in
  training rather than a corner case. Both methods now subtract the maximum over the axes the sum
  runs over, matching what `VectorSoftmax` already gets from `NNlib.softmax`; well-scaled input is
  unaffected, because the shift is exact in exact arithmetic.

- **The four training losses' three-argument functor no longer collides with
  `AbstractNeuralNetworks`' `(::NetworkLoss)(::NeuralNetwork, input, output)`.** `HNNLoss`,
  `LNNLoss`, `SymplecticEulerLoss` and `VariationalMidpointLoss` all defined `(loss)(ps, input,
  output)` with an untyped `ps`, exactly as specific as upstream's method taking a `NeuralNetwork`
  in that slot — so `loss(nn, input, output)` was a run-time `MethodError: ... is ambiguous` for
  every one of them, not a call. `ps` is now `Union{NetworkParameters, NamedTuple}`, which excludes
  a `NeuralNetwork`; the call now resolves to upstream's method and returns the same number as
  calling with the parameters directly.

- **`_GMLGradient` gained the `AbstractVector` method it was missing.** It is a
  `GeometricOptimizers.Gradient{T}`, and `SimpleSolvers` defines
  `(::Gradient{T})(::AbstractVector{T})`; without a method of its own on a bare vector, this
  package's `(::_GMLGradient{T})(::AbstractArray{T})` and that one were equally specific, so
  `g(::Vector{Float32})` was a run-time ambiguity — the same defect the neighbouring `Manifold`
  method already fixed, for the same reason, and now fixed the same way.
  `Test.detect_ambiguities(GeometricMachineLearning; recursive = true)` drops from 23 to 18 with
  this and the loss-functor fix above, when `GeometricMachineLearning` is the only package loaded.
  The remaining 18 are the 17 `PoissonTensor * v` ambiguities (section 12 of the audit, out of
  scope on this branch) and one benign `Dense`/`Affine` pair with no witness — both recorded under
  *Open Issues* below. Inside `Pkg.test()` itself the true count is 27: loading `Zygote`,
  `GeometricIntegrators` and `HDF5` for earlier subjects pulls in `BandedMatrices` and
  `BlockArrays`, which specialise `getindex` on an `AbstractMatrix` and collide with
  `PoissonTensor`'s own equally generic one 9 more times — the same class of defect, on the same
  type, invisible when `GeometricMachineLearning` is measured alone. `test/aqua.jl` records both
  numbers and asserts neither: a count that moves with six upstream packages, and with which of
  them a given process happens to have loaded, cannot tell a regression from an upgrade.

  **Both of those 26 are closed later in this same release**, by narrowing `PoissonTensor`'s `*`
  and `getindex` — see *Fixed* above. The count is 1 afterwards, the same alone and in the suite,
  and `test/aqua.jl` does then assert it: the objection here was to asserting a number that moved
  with six upstream packages, and the pair that remains moves with none of them. *B8* is closed and
  no longer under *Open Issues*; the benign pair is recorded as part of *B7*.

- **Four `DataLoader` constructors no longer return `nothing` on an unexpected `autoencoder`
  keyword.** Each was `if autoencoder == false … elseif autoencoder == true … end` with no `else`,
  so `DataLoader(data; autoencoder = nothing)` fell through the branch and returned `nothing`
  instead of a `DataLoader`, with nothing pointing back at the keyword — the failure then surfaced
  far away, as a `MethodError` on `nothing` or a stray `DataLoader{…, Nothing}` type parameter. The
  keyword is now `autoencoder::Bool` on the `AbstractArray{<:Number, 3}`, `AbstractMatrix` and both
  `NamedTuple{(:q, :p)}` constructors, and each is restructured as `if/else`, so the mistake is a
  `TypeError` at the constructor. The fifth affected site, the `DataLoader(dl, backend)`
  changebackend method, keeps `nothing` as its keyword's default — there it is the documented
  sentinel for "inherit from `dl`", not a caller mistake — so it is typed
  `Union{Nothing, Bool}` instead, and its `DT = if …` block gained the `else` the others gained a
  type for, closing the same silent fallthrough without changing what `nothing` means there.

  Two further entry points still declare the keyword untyped: `DataLoader(::AbstractVector)` and
  `DataLoader(::EnsembleSolution)`. Both only reshape or repack their argument and then forward to
  one of the constructors above, so a bad `autoencoder` is now caught rather than swallowed — but
  it is caught one call deeper, and the `TypeError` names the inner constructor rather than the
  entry point the caller used. Typing them is left for the pass that revisits the two docstrings
  covering the same keyword.

- **`HRedSys.timespan` no longer truncates to `Int`.** The field was declared `Tuple{Int, Int}`
  while the constructor takes `timespan::Tuple` and forwards it unchanged: a conventional
  `(0.0, 1.0)` was silently truncated to `(0, 1)`, and `(0.0, 1.5)` threw
  `InexactError: Int64(1.5)` at construction. The field now has its own type parameter, `TT <:
  Tuple`, and follows the constructor's argument — the pattern the neighbouring `timestep::T` field
  already used.

- **`PoissonTensor` now handles wrapped GPU arrays via a package extension.** The `*` narrowing to
  `Strided…` right-hand sides recorded under *Removed (breaking)* was a breaking change on a GPU
  backend, where non-strided GPU arrays raised "Scalar indexing is disallowed." A `SubArray` wrapping
  a `CuArray` or `MtlArray`, such as `view(A, [1, 2, 3, 4], :)` or `A'`, is non-strided and fell
  through to the generic multiply. `ext/GPUArraysCoreExt.jl` now carries three methods of `*` for
  `AnyGPUVector{T}`, `AnyGPUMatrix{T}` and `AnyGPUArray{T, 3}`, covering the wrapped cases while
  leaving the fast path untouched: `AnyGPUArray` is the union of `AbstractGPUArray` and
  `WrappedGPUArray`, the latter being what wraps a strided array in an indexing operation that hides
  its stride. An unwrapped `CuArray` or `MtlArray` is a `DenseArray` and `Strided`, so it already
  took the fast path and is unchanged.

  Measured on an Apple GPU (`MetalBackend()`, `MtlArray`, `Float32`): `𝕁 * view(A, [1, 2, 3, 4], :)`
  and `𝕁 * B'` (an `Adjoint` of an `MtlMatrix`) both return the correct value. **This behaviour was
  verified locally and is not exercised by CI**, which has no GPU runner. The extension adds no
  ambiguity to the count: measured in a cold process with Zygote, GeometricIntegrators and HDF5
  loaded (the configuration `test/aqua.jl` runs under), the ambiguity count is 1 with the extension
  and 1 without. See `src/arrays/poisson_tensor.jl:114-120` for the source comments documenting the
  design, and `test/arrays/poisson_tensor.jl` "the GPU extension loads and carries the three
  wrapped-array methods" for the CI-exercisable gate.

- **`SymplecticTransformer`'s docstring and `n_sympnet`'s rendering were corrected.** The
  `symmetric` keyword's bullet had no description at all, and said `symmetric::Bool=false` where
  the constructor defaults to `true`. Both the description and the default are now correct,
  interpolating the constant like the other four keywords do.

  `n_sympnet`'s bullet rendered its default as `(2)` because of a stray opening paren in the
  interpolation string. It now renders as `2`.

- **Several typos are fixed.** `create_layers_for_transformer_dimension_eqaul_system_dimension` and
  its `uneqaul` sibling are corrected to `equal`; both are internal to
  `src/architectures/symplectic_transformer.jl`, which holds all five occurrences, and
  `linear_symplectic_transformer.jl` never had the pair. The two softmax docstrings in
  `src/activations/softmax.jl` wrote `\sum_{i'=1}^d e^{a_i}` and
  `\sum_{i'=1,j'=1}^{d,\bar{d}} e^{A_{ij}}`, summing a term that does not depend on the summation
  index; they now read `e^{a_{i'}}` and `e^{A_{i'j'}}`. `src/data_loader/batch.jl`'s "this is
  neeced" says what a kernel needs and why.

- **Three more docstring typos, of two kinds the entry above missed.** That sweep read the prose and
  the identifiers; these are single characters inside the argument bullets, where a reader sees a
  rendering defect rather than a misspelling.

  `StandardTransformerIntegrator`'s `n_blocks` bullet had a space before its colon —
  `raw""" : the number of …` where its five siblings write `raw""":` — so it rendered as
  `` `n_blocks::Int = 1` : the number of … ``. It was the only one of the 38 interpolated bullets in
  `src/` with that defect; the `attention_activation` bullet beside it had the same one and was
  fixed earlier in this release.

  Two bullets annotated a keyword's type with one colon instead of two:
  `add_connection:Bool` in the same docstring, and `average:Bool=false` in
  `src/layers/classification.jl`. Both now read `::Bool`, and the `classification.jl` one also takes
  the spacing its neighbours use. These were the only two such bullets in `src/`.

### Added

- **A package extension for `GPUArraysCore` restores `PoissonTensor * wrapped_gpu_array`.**
  `ext/GPUArraysCoreExt.jl` adds `GPUArraysCore = "0.2"` as a weak dependency under `[weakdeps]` and
  `[compat]`. The bound introduces no new floor: `AbstractNeuralNetworks`, a hard dependency, already
  pins `GPUArraysCore = "0.2.0"`. The extension carries the three methods of `*` for wrapped GPU
  arrays — `AnyGPUVector{T}`, `AnyGPUMatrix{T}` and `AnyGPUArray{T, 3}` — that the `Strided…` bound
  excludes. `AnyGPUArray` is the union of `AbstractGPUArray` and `WrappedGPUArray` from `GPUArraysCore`,
  and the distinction is the whole point: unwrapped `CuArray` and `MtlArray` are `DenseArray`s and
  already `Strided`, so they took the fast path all along. The wrapping case — a `SubArray` hiding a
  GPU array's stride, or an `Adjoint` or `Transpose` wrapping one — is what failed and what the
  extension recovers. See `ext/GPUArraysCoreExt.jl:1-23` for the source comments documenting why the
  bound is `AnyGPU…` and not `AbstractGPUArray`.

- **An `ExplicitImports` gate in `test/aqua.jl`, and a test for `accuracy`.** The gate closes the
  import half of the pass above: an `import` that nothing uses now fails the suite, so the thirteen
  cannot come back. **It does not close the other half.** `ExplicitImports` reads imports, not
  definitions, so re-adding any of the thirty-two removed definitions leaves the suite green.
  Nothing here gates a definition, and nothing cheap could: telling a dead definition from a live
  one is the dispatch question that took two sweeps above. The `accuracy` test is not a gate on the
  removal either. It covers a function that survives it.

  `test_explicit_imports` runs with three of its seven checks on:
  `no_stale_explicit_imports`, `all_explicit_imports_via_owners` and `no_self_qualified_accesses`.
  The first two were red before this branch — 13 stale imports and one name imported from a
  re-exporter — and adding an unused `import` to the module file now fails the suite. The other
  four are off, each with its count and its reason written above the call: 37 implicit
  imports, 11 non-public explicit imports, 2 qualified accesses through a non-owner module, and 22
  non-public qualified accesses. None of the four is a taste, and none is closed here. The test
  environment gains `ExplicitImports = "1.15"`, a tight lower bound because that is the version the
  four keyword switches were read from.

  `test/data_loader/accuracy.jl` exercises `accuracy`, which `docs/src/data_loader/data_loader.md`
  renders and nothing called. The two assertions are exact and independent of the seed: label every
  sample with the class the untrained network already predicts and the accuracy is 1; rotate every
  label one class on and it is 0. A third checks that the `NeuralNetwork` method agrees with the
  `Chain` method.

  **The test also records what writing it exposed.** No two-argument `DataLoader` constructor
  produces the type `accuracy` dispatches on. Its signature is
  `DataLoader{T, AT <: AbstractArray{T}, BT <: AbstractArray{T1}}` with `T1 <: Integer`, and every
  `DataLoader(input, output)` method requires both arrays to share one element type — which a
  classifier's data, real inputs against integer one-hot targets, never do. The test therefore calls
  the parametric constructor, not as a shortcut past a public one but because it is the only way in.
  Closing that gap is a constructor this branch does not add.

- **`PositionalEncoding`, the sinusoidal encoding of [vaswani2017attention], as a layer** — plus the
  exported `positional_encoding(T, dim, seq_length)` that builds the matrix. Attention is
  permutation-equivariant, so on its own it cannot tell one ordering of a sequence from another;
  this is the standard remedy.

  **It is off by default.** `Transformer` gains a `positional_encoding::Bool = false` keyword that
  puts the layer at the front of the chain. The default is `false` because the transformers here are
  usually applied to phase-space trajectories, where the ordering is carried by the data.

  **The layer holds no parameters and stores no sequence length.** The length is read from the
  input's second axis at every call, because a network here is applied to trajectories of whatever
  length the data has — the same network to a 3-step and a 9-step series, which the tests assert.
  The cost is one `dim × seq_length` allocation per call, and a second for the sum.

  **It takes a matrix, a batch of matrices or a `(q, p)` pair — the same inputs as the rest of the
  chain.** A vector is rejected, as it is without the keyword, and so is a `(q, p)` pair of vectors:
  a vector has no second axis to read a sequence length from, and broadcasting one against the
  `dim × 1` encoding would return a matrix, so accepting it would let the keyword change the rank of
  the output.

  **`positional_encoding` is declared `@non_differentiable`**, because its arguments are a type and
  two lengths and none of them is a differentiable quantity. Without the declaration Zygote traces
  into the builder's loop and refuses the `setindex!`, so no network carrying the layer could be
  trained at all. The test takes a gradient through a `Transformer` both ways.

  **It builds a host `Matrix`, so a network carrying it is CPU-only.** Every other layer allocates
  through the backend, and on a GPU array the broadcast does not merely slow down — it fails to
  compile. The docstrings of both the layer and the `Transformer` keyword carry this. No test can
  catch it, because the suite has no GPU test.

  **It does not disturb the geometry.** The layer adds a constant, so its Jacobian is the identity,
  so a structure-preserving architecture with it in front preserves exactly what it preserved
  without it. The test asserts that directly, and *not* with `==`: the identity
  ``(x + \delta + P) - (x + P) = \delta`` is exact in ``\mathbb{R}`` and not in floating point,
  because each addition rounds and the two round differently. The bound is eight machine epsilons,
  and the first draft of that test failed by asserting equality.

  **It is written from the paper, not carried over.** `legacy/embeddings/sin_cos.jl` paired its rows
  off by one — its first row was an unpaired cosine, so rows 2 and 3 shared a frequency instead of
  rows 1 and 2. The test discriminates on exactly that: it asserts
  ``P_{2j+1,i}^2 + P_{2j+2,i}^2 = 1``, which holds only when a pair really is the sine and cosine of
  one angle. Positions are counted from zero — the paper gives no base for ``pos``, and zero is the
  standard reading — so the first column is ``(0, 1, 0, 1, \ldots)``.

- **`scripts/reproduction/hnn_pendulum_simulation.jl` integrates the vector field an HNN learned and
  plots the energy drift.** This is the one capability the `legacy/hnn/` deletion would otherwise
  have dropped. `hnn_mt_sim.jl` trained a Hamiltonian network and then *stepped* with it, comparing
  the trajectory and the energy drift against the true Hamiltonian — and the two questions come
  apart: a network can match `H` closely on the training grid and still drift in energy over a long
  integration, which `hnn_pendulum.jl`'s contour plot cannot show.

  Nothing else asked it. `plot_network_sim` in `scripts/utilities/plots.jl` is the plotting half and
  had survived with **no caller outside `legacy/`**, and no test in the suite touches energy
  conservation. So deleting the directory without this would have orphaned 57 lines of plotting code
  and removed the only executable record of the comparison.

  `plot_network_sim` **takes the two solutions now instead of integrating them**. Its old signature
  took the two vector fields and called `integrate(ODE(v, x₀), TableauGLRK(2), Δt, nt)` with
  `v(t, x, v)` — an interface that predates `ODEProblem(v, timespan, timestep, q₀)` and `v(v, t, q,
  params)`, and `TableauGLRK` no longer exists. Since the function had no working caller, nothing
  had executed that code in a long time. Moving the integration into the script puts the choice of
  method and step size where it belongs and leaves the utility needing no solver at all.

  One trap it hides: a comprehension over a `DataSeries` keeps that series' 0-based axes, while
  `collect` on the same series returns a 1-based vector. Broadcasting the two together is a
  `DimensionMismatch`, so the energy drift is built through `parent`.

- **`LagrangianNeuralNetwork` is trainable through `DataLoader` + `Batch` + `Optimizer` now.**
  `LNNLoss` is its loss and `NetworkLoss(::LagrangianNeuralNetwork)` returns one, so the architecture
  no longer reaches training only through the `train!` harness. The network output is a scalar
  Lagrangian ``L(q, \dot{q})``; the loss solves that Lagrangian's Euler–Lagrange equations for the
  acceleration and compares the result against the acceleration in the data, relative to the norm of
  the data, the way `HNNLoss` compares a vector field. `input` stacks ``q`` on ``\dot{q}`` and has
  ``2n`` rows; `output` is ``\ddot{q}`` and has ``n``.

  **This repairs the training method it replaces rather than transcribing it.** `loss_single` in
  `src/training_method/lnn_exact_method.jl` reads `abs(sum(∇q∇q̇L(nn, qₙ, q̇ₙ, params)))`, and it
  takes a `q̈ₙ` argument it never uses: sweeping that argument over `-5`, `0` and `5` returns
  `0.291075` every time. It is a penalty on the mixed Hessian block, minimised by any Lagrangian
  whose position and velocity do not couple, and it fits no data at all. What the method meant to
  compute is the rest of that same line, commented out — and that expression is incomplete too,
  contracting with neither ``\dot{q}`` nor ``\ddot{q}``. What `LNNLoss` uses is the Euler–Lagrange
  equation written out:

  ```
  ∇q̇∇q̇L q̈ + (∇q∇q̇L)' q̇ = ∇qL
  ```

  The transpose is load-bearing, because ``\nabla_q\nabla_{\dot{q}}L`` is indexed
  ``[i, j] = \partial^2L/\partial{}q_i\partial\dot{q}_j`` while the chain rule contracts the first
  index. `test/lagrangian_neural_network_tests.jl` checks the solve against a closed form for
  ``L = \tfrac12\dot{q}^TM\dot{q} + q^TC\dot{q} - \tfrac12q^TKq`` with `C` deliberately *not*
  symmetric, and also checks that the same expression with the transpose dropped does **not**
  reproduce that closed form — so the assertion cannot pass for a reason unrelated to the index
  convention.

  **The derivatives come from a compiled symbolic expression, not from `Zygote` inside the loss.**
  Differentiating a loss that itself calls `Zygote.gradient` with respect to the network parameters
  fails with `MethodError: no method matching getindex(::IdDict{Any, Any})`; measured in two separate
  processes. `SymbolicNeuralNetworks.Jacobian` applied to its own result gives the input-Hessian
  instead, and it agrees with `Zygote.hessian` to `2.8e-17`. This is the route
  `hamiltonian_vector_field` already took, and this is why.

  The solve inverts ``\nabla_{\dot{q}}\nabla_{\dot{q}}L``, so its conditioning is what decides
  whether the solved form is usable at all rather than an un-inverted residual. It is asserted in
  the suite, not merely measured once: `test_velocity_hessian_is_well_conditioned` draws fresh
  parameters and fresh evaluation points and requires the condition number of that block to stay
  below `1e8`. On the draws behind the choice it never came close — median between `1.0` and `7.9`,
  worst `3332`.

  What is **not** added is a `SymbolicPullback` for this architecture. `HNNLoss` has one, and *B5*
  under *Open Issues* records why that machinery is not trustworthy for a loss that is not additive
  over the batch — which this one, dividing by `norm(output)`, is not.

- **`SymplecticEulerLoss` and `VariationalMidpointLoss` carry the training methods' numerical content
  onto `NetworkLoss`.** Of the four methods the `train!` harness held that had no modern counterpart,
  two are ported here, one is judged not worth porting, and the fourth — `HnnExactMethod` — was
  already `HNNLoss`. These three ports landed before the deletion under *Removed (breaking)* above,
  so the subsystem leaves with its numerical content already carried over rather than lost with it.

  `SymplecticEulerLoss(arch, timestep)` trains a Hamiltonian neural network on a *trajectory*.
  `HNNLoss` needs ``(\dot{q}, \dot{p})`` in the data; this one needs two consecutive states and the
  timestep between them, and asks that one symplectic Euler step of the learned Hamiltonian carry the
  first state to the second. Variant `:A` evaluates the vector field at ``(q_{n+1}, p_n)`` and `:B`
  at ``(q_n, p_{n+1})``, which is the whole difference between the two methods it replaces.

  **The manual has described this loss since before it could be run.**
  `docs/src/architectures/hamiltonian_neural_network.md` has a section *HNN Loss for Phase Space
  Data* giving the formula with the field at ``(q^{(t)}, p^{(t+1)})`` — symplectic Euler B — and the
  only implementations of it were `SEulerA`/`SEulerB`, which raise a `MethodError` on `vectorfield`
  before computing anything. The page now points at a loss that runs.

  `VariationalMidpointLoss(arch, timestep)` trains a Lagrangian neural network on positions alone,
  through the discrete Euler–Lagrange equations
  ``D_2L_d(q_n, q_{n+1}) + D_1L_d(q_{n+1}, q_{n+2}) = 0`` of the midpoint discrete Lagrangian. It
  needs neither velocities nor accelerations in the data.

  **`BasicSympNetMethod` gets no port, and nothing is lost by that.** It goes with the rest of the
  subsystem under *Removed (breaking)* above, and it is the one method whose content does not need
  carrying over first, because the package already has it. Its `loss_single` is
  `sqeuclidean(q̃ₙ₊₁, qₙ₊₁) + sqeuclidean(p̃ₙ₊₁, pₙ₊₁)` on a one-step prediction — which is
  `FeedForwardLoss`, unnormalised and squared. Measured on one network and one pair of states, the
  method returns `sum(abs2, prediction - target)` and `FeedForwardLoss` returns
  `norm(prediction - target) / norm(target)`. It also only ever ran at one degree of freedom:
  `q̃ₙ₊₁, p̃ₙ₊₁ = nn([qₙ..., pₙ...], params)` destructures the output vector into two scalars, so at
  two degrees of freedom it raises `DimensionMismatch: first collection has length 1 which does not
  match the length of the second, 2`. A SympNet trained through `DataLoader` + `Batch` + `Optimizer`
  already uses `FeedForwardLoss`.

  **Neither ported method could be ported by transcription, because neither ran.** `SymplecticEulerA`
  and `SymplecticEulerB` are *B6*: both call `vectorfield`, which is defined nowhere.
  `hamiltonian_vector_field` is what they meant, and it is what the loss uses.
  `VariationalMidPointMethod` failed for two reasons of its own. `discrete_lagrangian` returns the
  network output, an array, so `Zygote.gradient` refuses it outright — "Output is an array, so the
  gradient is not defined". And `DL₁`/`DL₂` slice the 2-tuple of gradients `DL` returns with
  `1:length(qₙ)` and `(1 + length(qₙ)):end`, selecting *tuple entries* rather than vector components,
  which happens to coincide with the intent at one degree of freedom and is wrong at every other.

  **The derivatives come from compiled symbolic expressions, not from `Zygote` inside the loss.**
  Differentiating a loss that itself calls `Zygote.gradient` with respect to the parameters fails
  with `MethodError: no method matching getindex(::IdDict{Any, Any})`, measured in two separate
  processes. For the variational loss this is avoided by writing the chain rule through the midpoint
  out by hand — ``D_1L_d = \tfrac{\Delta{}t}{2}\nabla_qL - \nabla_{\dot{q}}L`` and
  ``D_2L_d = \tfrac{\Delta{}t}{2}\nabla_qL + \nabla_{\dot{q}}L``, both at the midpoint — so that only
  the network's first input derivative is needed. `test/training_method_losses.jl` checks those two
  expressions against a `Zygote` gradient of ``L_d`` itself, which is the call they exist in order
  not to make.

  Each loss is asserted to vanish on a trajectory that satisfies it and to *not* vanish on a
  perturbed one, so neither assertion can pass for a reason unrelated to the method. One limit is
  worth stating: the discrete Euler–Lagrange equations of an arbitrary neural-network Lagrangian are
  a root-finding problem with no guaranteed solution near a given starting pair, so the variational
  test searches for a starting pair that admits one instead of assuming that any will.

- **`test/exports.jl` asserts that every name the package exports is actually defined.** Julia only
  errors on a dangling `export` when the name is *resolved*, so an exported name that nothing defines
  is silent: the package loads, the docs build and the suite passes, and a user who reaches for the
  name gets an `UndefVarError` from something the package advertises. Ten such names are in the
  export list today — `CPUDevice`, `Device`, `LinearSymplecticLayerP`, `LinearSymplecticLayerQ`,
  `ResidualLayer`, `aresame`, `convert_to_dev`, `description`, `symbol` and `timestep` — and each
  carries a short reason in the allowlist, so the ten stay visible instead of being rediscovered.
  This is the assertion *C10* asked for; the model is `GeometricOptimizers`' `test/exports.jl`.
  C10 itself is closed by this release — see *Removed (breaking)* above, where the allowlist ends up
  empty — so it is no longer under *Open Issues*.

  The ten are not one case. `ResidualLayer`'s definition existed, at `legacy/layers/resnet.jl`,
  which nothing under `src/` included — and that file is deleted in this same release, so the name
  now resolves nowhere. The loaded layer of that shape is `ResNetLayer`. `description` and
  `timestep` are `GeometricBase` generics that package defines but does not export, so each needs an
  `import` rather than a definition. `Device`, `CPUDevice` and `convert_to_dev` have call sites under
  `test/performance_tests/`, which *C11* records as unreachable from `runtests.jl`.

  Nothing about the package's surface changes — the ten are still exported and still undefined, and
  deciding each one (define it, or drop the export) remains to be done. What changes is that the
  class is closed in both directions: an eleventh cannot be added without the suite saying so, and
  an allowlist entry whose name later resolves, or stops being exported, fails until it is removed.
  So the ten cannot be decided one by one and their stale reasons left behind.

- **`scripts/test_attention.jl` and `scripts/test_double_multiplication_derivative.jl` are testsets
  under `test/` now, not scripts nothing ran.** Both failed identically on evaluating `ps.params`:
  `NetworkParameters` overloads `getproperty` to reach into the wrapped `NamedTuple`, so `.params`
  looks up `:params` as a key of that `NamedTuple` instead of returning it, and raises a
  `FieldError`. The accessor for the wrapped `NamedTuple` is the free function `params(ps)` —
  imported by this package but not exported.

  Fixing that access was enough to run both, and what they actually probe, once running, is
  *structure preservation through Zygote*, not a derivative identity: a gradient taken with respect
  to a `NetworkParameters` wrapper comes back as a `NetworkParameters` whose `SymmetricMatrix` leaf
  is preserved when the loss expression performs a single `getproperty` on that wrapper
  (`symplectic_attention_simplified`, `symplectic_linear_map`, `single_multiplication`), and
  degrades to a plain `Matrix` on the second access (`symplectic_attention`,
  `double_multiplication`). The `SymplecticAttentionQ` layer's own forward pass also keeps the
  structure, but by way of a second route described below.

  **The count that decides this is of accesses on the wrapper, not of uses of the leaf.** The two
  coincide in every case above, which is what makes the weaker reading easy to adopt and wrong.
  `gradient(p -> (A = p.L1.A; sum(A) + sum(A)), ps)` uses the leaf twice through one access and
  returns a `SymmetricMatrix`; `gradient(p -> sum(p.L1.A) + sum(p.L1.A), ps)` uses it twice through
  two accesses and returns a `Matrix`. On this route accesses *below* the wrapper do not count:
  `p -> (L = p.L1; sum(L.A) + sum(L.A))` reads the inner `NamedTuple` twice and keeps the structure.
  A third access behaves as the second. The same expressions against `params(ps)`, the bare
  wrapped `NamedTuple`, keep the structure at any access count — but not because the reverse pass
  treats them differently. `Zygote.pullback` drops the leaf to a `Matrix` on the second access for
  the bare `NamedTuple` exactly as it does for the wrapper; what differs is what happens after it.
  `Zygote.gradient` finishes by projecting, and `ChainRulesCore.ProjectTo` of a `NamedTuple` is a
  structured projector whose leaf maps the raw `Matrix` back to a `SymmetricMatrix`. `ProjectTo` of
  a `NetworkParameters` falls back to `identity`, because `NeuralNetworkParameters` defines no
  method for it, so nothing restores the wrapper's leaf. `_custom_mul` is not involved either —
  neither expression above calls it. Defining that `ProjectTo` method upstream would close both
  gaps. Until then the two-access cases are `@test_broken`, honestly, rather than deleted or
  asserted to work; every other case asserts the `SymmetricMatrix` survives.

  **`getproperty` is not the only route in, and the other one counts at a different level.** A
  `Chain` reaches its layers through `values(ps)` rather than through `ps.L1`
  (`AbstractNeuralNetworks/src/chain.jl:56`, `applychain(layers, x, ps::NetworkParameters) =
  applychain(layers, x, values(ps))`). On that route the accesses that decide the split are the ones
  on the plain `NamedTuple` the layer is handed, and the wrapper count no longer shields them:
  `p -> (L = values(p)[1]; sum(L.A) + sum(L.A))` returns a `Matrix`, where the `getproperty` form of
  the same expression returns a `SymmetricMatrix`. So "below the wrapper is free" holds for
  `getproperty` and fails for `values`.

  That is what the `SymplecticAttentionQ` case rests on, and it settles what the local binding at
  `src/layers/symplectic_attention.jl` does — which the comment there calls unexplained. The binding
  collapses the layer body's two reads of `A` into one access on that `NamedTuple`, and on the
  `values` route it is load-bearing: an A/B toggling only the binding, same closure, same input,
  same route, returns a `SymmetricMatrix` with it and a plain `Matrix` without it. The comment is
  left in place rather than rewritten, since this measures structure preservation only and says
  nothing about whatever else the binding may have been added for.

  Every case, working or broken, also asserts what the original scripts' "this works" / "this
  doesn't work" comments never actually stated: the gradient taken with respect to the
  `NetworkParameters` wrapper is `isapprox` the gradient taken with respect to the bare wrapped
  `NamedTuple` — measured as exact agreement (`0.0` maximum absolute difference) in every case,
  including the ones that lose the `SymmetricMatrix` structure. Losing the structure is cosmetic
  here, not a wrong gradient.

  One of the scripts' "this works" / "this doesn't work" comments was **inverted**, not carried
  over. `scripts/test_attention.jl` marked the `SymplecticAttentionQ` layer case `# this doesn't
  work`; it works, and the testset asserts that it does. Re-running that line as the script wrote
  it returns a `SymmetricMatrix`, and so does the form the testset uses — the script differentiated
  with respect to a separate hand-built `NetworkParameters` rather than the network's own, and
  neither choice loses the structure. Why the comment said otherwise is not recoverable from the
  script, and nothing in it was ever run under a test. Every other case kept the polarity the
  script gave it.

  `test/attention_layer/symplectic_attention_network_parameters_gradient.jl` and
  `test/custom_ad_rules/double_multiplication_network_parameters_gradient.jl` are wired into
  `runtests.jl` directly; `test/reachability.jl`'s allowlist needs no change, since neither file was
  ever unreachable. The assertion helper both of them call is
  `test/network_parameters_gradient_structure.jl`, included by each rather than copied into both:
  a `@safetestset` is its own module, so sharing means including, and the rule the helper's
  docstring states is the one thing here that must not be allowed to drift between two copies.
  `test/reachability.jl` reaches it through that include, as it does any other shared file.

- **A bulk `getindex` testset for `PoissonTensor` now verifies device array compatibility.**
  `test/arrays/poisson_tensor.jl` gains a testset "a bulk index reaches the wrapped array whole"
  with a stand-in array type that refuses scalar `getindex` (mirroring a GPU array's behaviour) and
  asserts four operations: `𝕁[1:2, :]`, `𝕁[:, 1]`, `𝕁[[1, 3], [2, 4]]` and a comprehension.
  Each was verified to raise with the earlier pre-fix commit `158f26d9` and to pass with the fix.
  The stand-in is `NoScalarIndexMatrix`, an `AbstractMatrix` wrapper that forwards bulk indices
  whole and raises on any scalar `getindex` — a property that is gated here, not in CI, which has
  no GPU runner. The point of the testset is that the property is checked: `PoissonTensor`'s narrowed
  `getindex` forwards the whole index to its wrapped array, so a GPU array backend stays usable
  without requiring a GPU machine to run the gate.

- **`test/attention/documented_defaults.jl` reads each keyword default off a constructed object
  and compares it with the constant.** A keyword default written as a literal and documented
  through a constant can drift apart silently — the docstring interpolates the constant, the
  caller gets the literal, and nothing compares the two. Only a test that constructs the object
  and reads the default it actually got can catch that.

  The file covers `SymplecticAttentionQ`/`SymplecticAttentionP` (which carry `symmetric` in a
  type parameter, so the default is read off the type), `SymplecticTransformer` (which carries
  it in a field), and `StandardTransformerIntegrator` — sixteen assertions total. **Two of them
  fail on `main`**: the `symmetric` type parameter of each attention layer, recorded under
  *Removed (breaking)* above, where `symmetric` now defaults to `true` and the constant was
  documented as `true` all along. The other fourteen pass on `main` and are drift guards, not
  reproductions: they establish the baseline and will catch the defect if it happens again.

- **`test/transformers/symplectic_transformer_chain.jl` builds both `Chain(::SymplecticTransformer)`
  method shapes and asserts the layer count and sequence of layer types.** `SymplecticTransformer(4)`
  takes the `:NoUpscale` path and yields 6 layers; `SymplecticTransformer(4; transformer_dim = 8)`
  takes `:Upscale` and yields 8 — the six, plus a `PSDLayer` at each end.

  Both shapes were unreached by any test before: `create_layers_for_transformer_dimension_equal_system_dimension`
  and its `unequal` sibling are only called by these chain constructors. `git grep 'SymplecticTransformer' -- test/`
  found only two comments and the construction at `test/attention/documented_defaults.jl`, and nothing
  built a `Chain` from one. The file is wired into `test/transformers/runtests.jl` as the safetestset
  "Symplectic Transformer chain construction". 12 assertions, all passing.

### Documentation

- **A *Positional Encoding* page**, `docs/src/layers/positional_encoding.md`, joins the
  *Special Neural Network Layers* chapter. It gives the formula, says why attention needs it at all
  — permutation-equivariance — and says why this package leaves it off by default, which is the part
  a reader would otherwise have to infer from the keyword's value.

- `_tree_optim_step!` records why it is *not* written with
  `NeuralNetworkParameters.foreachparameters`, having been an obvious candidate. It walks the **cache**
  tree, which stops at the layer where a cache sits, whereas `foreachparameters` walks the leaf
  protocol and would descend past the layer into individual weights and re-pair every cache with the
  wrong object. And `λY` is broadcast rather than zipped — a single `GlobalSection` may stand in for a
  whole subtree — which `foreachparameters` cannot express, because it takes `values` of each trailing
  argument. The `nothing`-skip is the only thing the two have in common, and it is one line here.

- **The committed `GeometricOptimizers` inventory tracks 0.5.0**, the version this release requires.
  0.5.0 moved the docstrings off the index page onto a dedicated `api/` page, so every one of the 168
  `jl.*` anchors changed — a stale fallback would not have failed the build, it would have silently
  produced 168 links to anchors that no longer exist, which is worse than having no fallback at all.
  The file also gains the `ScalarMomentAdam` family, `NativePade` and `unit_matrix`, and loses the
  `Index` label. All 26 `@extref GeometricOptimizers` targets used here resolve against it unchanged.

  `docs/make.jl` documents regenerating it from the *deployed* inventory of the required version
  rather than from a sibling checkout's `docs/build`, which is only as current as the last local
  docs build — here, one release behind. The old one-liner also called `save` unqualified, and
  `DocInventories` does not export it.

- **The HNN tutorial's phase space section exists.** `docs/src/tutorials/hamiltonian_neural_network.md`
  ended at the bare heading *Training a HNN Based on Phase Space Data*, so the page named a second
  method of training a Hamiltonian neural network and then stopped. `SymplecticEulerLoss` is
  implemented in `src/loss/symplectic_euler_loss.jl`, documented in
  `docs/src/architectures/hamiltonian_neural_network.md` and tested in
  `test/losses/training_method_losses.jl`; only the tutorial's promise of it was empty.

  The section trains the *same* Hamiltonian as the first one, so the two differ only in the format of
  the data: the first takes the vector field ``\mathbb{J}z`` on a grid, the second takes pairs of
  points that grid is carried to by the exact flow ``\exp(\Delta{}t\mathbb{J})``. It also names the
  variant the two-argument constructor gives, which the architecture page leaves to the docstring:
  that page's formula is written for `:B` and the constructor defaults to `:A`.

  The section says what it is training towards. The data comes from the exact flow and the loss holds
  the network to one symplectic Euler step, so the minimiser is not the Hamiltonian of the system,
  ``H(q, p) = (q^2 + p^2)/2``, but the Hamiltonian whose symplectic Euler step reproduces that flow;
  the two differ at order ``\Delta{}t``. Without
  that note a trained loss below the true Hamiltonian's own residual reads as a fit better than exact.
  `scripts/verification/symplectic_euler_loss_modified_hamiltonian.jl` establishes the rule: the true
  Hamiltonian leaves a residual of 0.05 at ``\Delta{}t = 0.1`` for both variants, and that residual
  halves when the timestep does.

  It is written as `@example` blocks rather than a fenced `julia` block, which is rendered and never
  run. The four added blocks cost about **half** of what the four already on the page cost. That is
  not a comparison of the two losses: the added blocks run second, so they do not pay the compilation
  the first four have already paid. Timed like for like instead, one fresh process per loss at 441
  samples, 100 epochs and batch size of 10, the two cost the same within a few percent.

  Two smaller things on the same page. `QPT`, `norm` and `gradient` were imported in the first block
  and used nowhere, so they are gone — that is the block the seed below is added to. And the link to
  the architecture page's loss formula now says that the formula states the `:B` evaluation points and
  that the warning beside it holds, rather than sending the reader to a formula the target page
  disowns.

  The added loss falls from 1.36 to 0.016, and the first section's from 1.15 to 0.027, so both plots
  show something. Both losses are relative residuals, which is why both start near 1.

- **The HNN tutorial seeds its randomness.** `import Random` and `Random.seed!(1234)`, at the top of
  the page's first `@example` block, in the form `docs/src/tutorials/sympnet_tutorial.md` already
  uses. The network initialisation was a fresh draw on every build, so both loss plots changed from
  one build of the manual to the next and no figure on the page could be quoted. Two independent cold
  processes now reproduce both curves to every printed digit.

  This changes the vector-field plot of the first section as well as the new one, which is why it is
  a point of its own rather than part of the entry above.

- **The `Documentation` job is green again.** It had been red since 2026-08-26, for three
  independent causes. `docs/make.jl` passes no `warnonly`, so it defaults to `Symbol[]` and each of
  them is fatal: the build ends `encountered errors [:cross_references, :example_block]`.

  **62 `invalid local image` errors, and not one of them was a wrong path.** All 62 name a
  `tikz/*.png`. Every one of those files is a build product — `.gitignore` carries a bare `*.png`,
  and `git ls-files docs/src/tikz` returns 68 tracked files of which zero are PNGs — and every name
  has a tracked `.tex` source and a line in `docs/src/tikz/Makefile`. The workflow simply stopped
  building them: `4281732c` ("Unify the shared GitHub workflows", 2026-08-31) replaced this
  repository's `Documenter.yml` with the canonical body and removed the TeX-toolchain install and
  the `make all -C docs/src/tikz` step with it. `.github/workflows/Documenter.yml` has both again.

  **The make step runs after the documentation environment, not before it**, and that ordering is
  load-bearing rather than incidental. `grassmann_sampling_light.tex` and `grassmann_sampling_dark.tex`
  call `julia --project="../.." rosenbrock_plot.jl` through xelatex's shell-escape to draw a Makie
  surface, and `../..` from `docs/src/tikz` is `docs/`. Run before that environment exists, both
  fail with `CairoMakie ... does not seem to be installed`, the figure they `\includegraphics` is
  missing, and the `png` target then dies on the absent PDF — `make` exits 2 and the job fails one
  step earlier than it used to. The workflow says so at the step, because the obvious tidy-up is to
  move it up beside the apt install.

  Keeping this file out of the installer's way needs a change outside the repository:
  `GeometricMachineLearning` is now in `DOCS_EXCEPTIONS` in `Knowledge/AI/githooks/install-workflows.sh`
  and in `DOCS_ADDITIONS` in `verify-workflows.jl`, beside `GeometricOptimizers` and `SimpleSolvers`,
  which have the same figure pipeline. Without that the next `--apply` deletes these steps again.
  The file's header comment now says all of this, in place of the canonical one it inherited, which
  claimed the file was a verbatim copy and named two other repositories as the only exceptions.
  `verify-workflows.jl` ignores comments and checks the behavioural lines instead, which is what
  makes a rewritten header the right place to record the difference.

  **An `@example` in `docs/src/tutorials/optimizer_comparison.md` called `Optimizer` on a bare
  `NamedTuple`.** `Optimizer` takes a `NeuralNetwork` or a `NetworkParameters`, so the weights are
  wrapped in the latter. The block also ends with `fig` now, so the page shows its surface rather
  than the `repr` of an `Optimizer`.

  **Two `@ref`s were missing their backticks**, `[solve!](@ref)` in
  `docs/src/tutorials/symplectic_autoencoder.md` and
  `[GeometricMachineLearning.ResNetLayer](@ref)` in `docs/src/architectures/transformer.md`.
  Unbackticked, Documenter looks for a *section* of that title, finds none, and fails
  `cross_references`. Both names are documented and their backticked forms elsewhere on the same
  pages resolve.

- **`docs/check_references.jl` runs in the job again, and no longer misses the case above.** The
  workflow step that invoked it went with the unification too, leaving the script tracked and called
  by nothing. It is the cheap half of this job — `@docs` and code `@ref` resolution need only the
  loaded package, so it fails in seconds where the build takes the better part of an hour.

  It reported `0 unresolved` while the build was dying on two of them, because `ref_targets`
  matches ``[`x`](@ref)`` and nothing else. It now also reads unbackticked `[text](@ref)`, and
  flags one only when `text` matches no markdown heading **and** does resolve as a documented
  binding. That pair of conditions is what keeps it quiet about `[Some Section](@ref)`, which is the
  legitimate way to link a section by title. Checked by reverting both fixes: it exits 1 and names
  `architectures/transformer.md:15` and `tutorials/symplectic_autoencoder.md:114`.

  **It is a fail-fast pass, not a replacement for the build.** The second condition is what bounds
  it: a `[text](@ref)` that names no heading *and* no documented binding — a mistyped or renamed
  section title — is the other way Documenter reports `Cannot resolve @ref`, and this script stays
  quiet about it. Flagging that case would mean re-implementing Documenter's anchor map, including
  the duplicate-heading ambiguity a set of titles cannot see. `@example` blocks are likewise only
  checked by the build itself.

  **It now reads the pages `make.jl` builds, rather than everything under `docs/src`.** Two files
  there are in no `pages =` entry — `data_loader/TODO.md` and `tutorials/softmax_comparison.md` —
  so Documenter never sees them. Their headings could excuse a section `@ref` the build rejects,
  and their own references were checked against a manual that does not contain them. The page list
  is read off `make.jl`'s syntax tree, because `_html_pages` and `_latex_pages` are assembled from
  nested variables and a copy here would drift; 50 of the 52 files are named, all of them exist,
  and an empty extraction is an error rather than a silent pass.

  **Fence detection allows leading whitespace, and the unbackticked scan uses it too.** A fence
  indented inside a list or an admonition was read as ordinary text. Where both sides were indented
  that leaked the block's contents into the scan — which is why a `[Not A Ref](@ref)` shown in a
  code block would have been flagged — and where only one side was, the toggle stayed inverted and
  every remaining line of the file was dropped. Both failures were reproduced against the old code
  on probe pages before the fix. No page in the manual triggers either today.

- **The logo is vector, and the documentation it deploys is about 3 MB smaller.** The `logo` target
  of `docs/src/tikz/Makefile` rendered three PNGs at 500 dpi and copied them into `docs/src/assets/`:
  4880×1892 pixels, `1594077`, `1599170` and `1587689` bytes, for a sidebar image about 240 px wide.

  `logo.svg` and `logo-dark.svg` replace the first two. Documenter searches
  `assets/logo.{svg,png,webp,gif,jpg,jpeg}` in that order, so the SVG is found first, and GitHub
  Pages serves it gzipped: `222480` bytes on disk and `30986` over the wire, against `1594077` for
  the PNG, which is already compressed and does not shrink further. The two together go from about
  3.19 MB to about 62 kB, and are sharp at any size instead of at one.

  The LaTeX manual gets `logo_without_jl.pdf` — `15225` bytes — because xelatex includes PDF
  natively and cannot include SVG. `docs/src/assets/preamble.tex` names it, and
  `assets/logo_tum.pdf` was already reaching that build the same way.

  `.gitignore` names the three generated files exactly rather than sweeping `*.svg` and `*.pdf`,
  because the tracked `logo_tum.pdf` sits beside them. It also covers `/docs/src/tikz/*.pdf` now:
  `make` writes one PDF per `.tex` and removes them in its `clean` target, and there are 65 `.tex`
  sources, so an interrupted run left 65 untracked files behind. The Makefile's `empty` target now
  also removes the three logo outputs it writes into `docs/src/assets/`; it swept only `*.png`
  there, which was every logo it wrote before this change and none of them after.

- **`docs/make.jl` loses `const buildpath`**, which had no reader.

- **The six plain ```` ```julia ```` fences in the tutorials say why they are not run.** Four are on
  the symplectic-autoencoder page and two on the volume-preserving-transformer page, and Documenter
  renders every one of them without executing it. Each is followed by a block that loads the
  *committed* result of that run from an `.h5` file, so the figures come from the trained networks
  rather than from a token re-training — but nothing on the page said so, and a reader had no way to
  tell a displayed-and-skipped block from an executed one. One callout per page now does, in the
  pages' own `Main.remark` idiom, and it names where each path *is* covered instead: the test suite,
  and the reproduction scripts CI runs at smoke size.

  **The `ReducedLoss` block is deliberately not converted to an `@example`**, which closes *C1*. It
  trains at `integrator_train_epochs = 65536`, so an `@example` would need a token epoch count; the
  very next block loads the committed weights, so the network trained during the build would be
  discarded on the next line; and the path is already gated by
  `test/losses/reduced_loss_optimization.jl`, which trains `ReducedLoss` through the `Optimizer`
  functor on the CPU. Converting it would add training to a job that already takes the better part
  of an hour and would establish only what a test establishes in seconds.

- **The binding `A = ps.A` in `SymplecticAttentionQ{:symmetric}` is load-bearing, not an
  incidental allocation.** The comment that stood there asked "for some reason we have to
  allocate a local variable here. This should be further investigated." The reason: reading
  `ps.A` twice degrades the Zygote gradient leaf from a `SymmetricMatrix` to a
  plain `Matrix`. This was measured — removing the binding makes
  `test/parameters/symplectic_attention_network_parameters_gradient.jl` fail with
  `Matrix{Float64} <: SymmetricMatrix` evaluated false. The comment now states that
  and points at the test. The binding costs no allocation; it is the number of
  accesses that decides the structure.

- **Historical comment blocks are rewritten or removed.** Everything but `CHANGELOG.md`
  describes the package as it is, not how it got that way. Where a block carried only an account
  of deletion (a tombstone) it is gone; where it carried a present-tense fact, the fact stays and
  the history goes. Most were written by earlier parts of this same release, as
  tombstones for what they removed.

  Gone entirely, each already carried by the release notes above: the `AbstractCache` alias, the
  `ClassificationTransformerLoss` and `NetworkLoss(::NeuralNetwork)` removals, the deprecated
  `Gradient` constructor, `go_bridges.jl`, `assign_batch_kernel!`/`assign_output_kernel!`, the
  `SymplecticLieAlgMatrix` exports and the `∇L`/`∇∇L`/`∇q̇∇q̇L` definitions. Kept as a present-tense
  fact with the history dropped: `_euclidean_update!` has three methods and not four because Adam
  with a decaying learning rate *is* Adam, only `step_size` differing; `update!` is not imported from
  `AbstractNeuralNetworks` because that is a different generic from the `GeometricBase.update!` with
  methods for the optimizer caches; and `LNNLoss` reaches its derivatives through
  `SymbolicNeuralNetworks.Jacobian` because a nested `Zygote.gradient` inside a loss breaks the
  parameter gradient.

  **One of the historical comment blocks was false.** `src/GeometricMachineLearning.jl` claimed "ten exported names
  are still undefined, which is issue C10". Aqua's `undefined_exports` passes, `test/exports.jl`'s
  allowlist is empty, and C10 is closed by this release — see *Removed (breaking)* above.

- **One comment, copied into five kernel files, named the wrong operation in four of them.** `#
  Simple kernel for tensor-matrix multiplication (maybe you need to add a block index here!)`
  headed `mat_tensor_mul.jl`, `tensor_mat_mul.jl`, `tensor_tensor_mul.jl`,
  `tensor_transpose_tensor_mul.jl` and `tensor_tensor_transpose_mul.jl`. Only the second is a
  tensor-matrix multiplication. Each now states its own operation as an indexed assignment — for
  example `C[:, :, k] = A[:, :, k]' * B[:, :, k]` for `tensor_transpose_tensor_mul.jl` — and the
  parenthesis, which was a musing rather than a statement, is dropped.

- **Commented-out code is removed.** Two dead `retraction` methods and a `#= … =#` block holding a
  `Base.:*` and an `rgrad` method in `src/layers/manifold_layer.jl`; a superseded positional
  constructor in `src/architectures/standard_transformer_integrator.jl`; a superseded
  `orthonormal_activation_cayley(::AbstractMatrix)` in `src/layers/volume_preserving_attention.jl`;
  and two commented-out lines, an `import` and an `export`, in `src/GeometricMachineLearning.jl`.
  None has a live call site.

  Five commented-out docstrings — `# @doc raw"""` blocks — are separate. Four said something the
  function name does not and become ordinary comments, in `src/layers/multi_head_attention.jl`
  (two), `src/kernels/assign_q_and_p.jl` and `src/layers/sympnets.jl`. The fifth, on the
  `SympNetLayer` functor, said only that it calls the helper above it, and is deleted.
  `assign_q_and_p.jl` and `sympnets.jl` were not on the audit's list; they are the same defect,
  found by the same sweep.

  Eight plain commented-out docstrings — `# """` blocks — are swept separately. Four said
  something the function name does not and become ordinary comments, in
  `src/architectures/autoencoder.jl` (three) and `src/architectures/symplectic_autoencoder.jl`.
  Three said something already carried by the name and signature below and are deleted, in
  `src/layers/stiefel_layer.jl` and `src/architectures/autoencoder.jl` (on `encoder_parameters`
  and `decoder_parameters`). One, in `src/data_loader/tensor_assign.jl`, was already resolved
  earlier on this branch.

- **`TODO.md` is deleted from the repository root.** Of its three items, two are already done —
  `LagrangianNeuralNetwork` is exported and tested, and `PoissonTensor` generalises the symplectic
  matrix to any even dimension — and the third goes to `## Open Issues` as a follow-up item rather
  than being silently left behind.

- **The *GPU Support* section of `docs/src/index.md` no longer claims that every layer and
  architecture works on a GPU.** It claimed exactly that, and named `CUDA.jl`, `AMDGPU.jl`,
  `Metal.jl` and `oneAPI.jl` as packages the package "naturally integrates". Two of the four things
  a reader would try first do not run at all — see **B12** and **B13** below — and the sentence had
  nothing behind it either way, because **no test in this repository runs on a device, and there is
  no GPU job in CI**. Six scripts under `scripts/` select a device backend. Five of them
  use `smoke_size(CUDABackend(), CPU())` and drop to `CPU()` under `GML_SMOKE`, which is
  how CI runs them, including `scripts/reproduction/linear_symplectic_transformer_gpu.jl:17`.
  The sixth, `scripts/reproduction/symplectic_autoencoders/training.jl`, does not use
  `smoke_size`; it tries `gpu_backend()` at lines 46-70 and falls back to `cpu_backend()`
  when CUDA is absent. And `test/arrays/poisson_tensor.jl:150` asserts that
  `ext/GPUArraysCoreExt.jl` loads and defines its three `*` methods, and says in its own comment
  that the behaviour behind them is not what it stands for.

  The section now separates what the package is *written against* — any `KernelAbstractions`
  backend — from what has been *run*, says in bold that none of it is tested, and names the two
  failures. What replaced the claim was measured on 2026-09-20 on an Apple M4 Max through
  `Metal.jl`, in `Float32`, at `e1d44f0b` with the registered `GeometricOptimizers` 0.7.0:

  | | matrix input | tensor input |
  |:--|:--|:--|
  | `GSympNet`, `LASympNet` | ✓ | ✓ |
  | `StandardTransformerIntegrator` | ✓ | ✓ |
  | `SymplecticTransformer` at its default `transformer_dim` | ✓ | ✓ |
  | `LinearSymplecticTransformer` | ✓ | ✓ |
  | `VolumePreservingFeedForward`, `VolumePreservingTransformer` | **B12** | ✓ |
  | `SymplecticAutoencoder`, `PSDArch`, `MultiHeadAttention(…; Stiefel = true)` | **B13**, at construction | **B13**, at construction |
  | `SymplecticTransformer` with `transformer_dim ≠ dim`, `ClassificationTransformer`, `Transformer(…; Stiefel = true)` | **B13**, at construction | **B13**, at construction |

  `mat_tensor_mul`, `tensor_tensor_mul`, `tensor_transpose`, `tensor_transpose_tensor_mul` and
  `map_to_cpu` all run, and so does training: `Optimizer(AdamOptimizer(), nn)(nn, dl, Batch(8), 2,
  FeedForwardLoss())` on a `GSympNet(4)` returns a finite `Vector{Float32}` and leaves the
  parameters as `MtlMatrix{Float32}` (weight) and `MtlVector{Float32}` (bias, scale) in
  `Metal.PrivateStorage`. That last one is new in this release and
  is two other entries meeting: `T(step_size)` at the optimizer call site, and the training history
  that now carries the network's own element type.

- **The *GPU Support* section is rewritten a second time, against the released
  `GeometricOptimizers` 0.8.0.** The first rewrite, above, named two things that did not run on a
  device and said the fix for both sat on an upstream branch in no release. That release exists
  now, this package requires it — see *Dependencies* — and both failures are gone, so a section
  that still listed them would be wrong in the same way the sentence it replaced was.

  Re-measured on 2026-09-21 on an Apple M4 Max through `Metal.jl` in `Float32`, at
  `GeometricOptimizers` 0.8.0. Every architecture tried was constructed on `MetalBackend()` and
  applied to both a matrix and a 3-tensor, and every one answered: `GSympNet`, `LASympNet`,
  `StandardTransformerIntegrator`, `LinearSymplecticTransformer`, `SymplecticTransformer` at both
  its default `transformer_dim` and an upscaling one, `VolumePreservingFeedForward`,
  `VolumePreservingTransformer`, `SymplecticAutoencoder`, `PSDArch` and
  `Transformer(…; Stiefel = true)`. `ClassificationTransformer` was constructed only, its input
  being an image. `mat_tensor_mul`, `tensor_tensor_mul`, `tensor_transpose` and
  `tensor_transpose_tensor_mul` return an `MtlArray`, `mat_tensor_mul` agreeing with its host
  result exactly, and `map_to_cpu` returns a host `Matrix`. Training reaches the manifold weights
  as well:
  `Optimizer(AdamOptimizer(), nn)(nn, dl, Batch(8), 2, AutoEncoderLoss())` on a `PSDArch(8, 4)`
  returns a finite `Vector{Float32}` and leaves the weight a
  `StiefelManifold{Float32, MtlMatrix{Float32, Metal.PrivateStorage}}`.

  **The paragraph saying none of this is tested stays, and is still the important one.** There is
  still no GPU test under `test/` and no GPU job in CI, so every line above is a hand measurement
  on one vendor's device, not something the matrix would catch going red.

### Dependencies

- **`GeometricOptimizers = "0.8"`** (was `"0.7"`), in `Project.toml` and `test/Project.toml`. This
  is the release that closes **B12** and **B13**, the two GPU failures that stood under
  `## Open Issues` and that were never this package's to fix. The bound is a floor rather than a
  preference: 0.7 does not resolve against the `src/` this release ships.

  **`assign_columns` is deleted upstream, so the three manifold layers are rewritten.**
  `src/layers/stiefel_layer.jl`, `src/layers/grassmann_layer.jl` and `src/layers/psd_like_layer.jl`
  each wrote `assign_columns(typeof(weight)(qr!(weight).Q), size(weight)...)`. `LinearAlgebra.qr!`
  is a host factorization and `Metal.jl` implements no `qr` for an `MtlArray`, which is why the
  call threw at construction on a device and took `SymplecticAutoencoder`, `PSDArch`,
  `ClassificationTransformer`, `Transformer(…; Stiefel = true)` and `SymplecticTransformer` with
  `transformer_dim ≠ dim` with it. They now draw through `orthonormal_columns`, which
  orthonormalizes with CholeskyQR2 — matrix products and triangular solves only — and so runs
  wherever the draw was allocated. `import GeometricOptimizers: assign_columns` in
  `src/GeometricMachineLearning.jl` becomes `import GeometricOptimizers: orthonormal_columns`.

  The layers hand it a closure that refills the buffer they allocated and returns it. That is the
  contract the function documents: a breakdown is answered by drawing *again*, so what it needs is
  fresh entries and not a fresh array.

  `test/layers/manifold_layer_orthonormality.jl` is new, and asserts what the rewrite has to keep:
  the initial weight of `StiefelLayer`, `GrassmannLayer` and `PSDLayer` satisfies
  `check(Y) < 100 * eps(T)` at `Float32` and `Float64`, over both branches of each layer's
  `N > M ? (N, M) : (M, N)` allocation. The bound is against a worst residual of `3.7 * eps(T)`
  measured over 300 draws per element type. **It cannot catch what B13 was**, because a host `qr!`
  produces an orthonormal factor too; catching that needs a device, and nothing in CI supplies
  one.

  **B12 needed no change to `src/` at all.** `LowerTriangular * ::AbstractMatrix` had no method of
  its own and fell through to a generic multiply that reads one entry at a time, which
  `GPUArraysCore` refuses; 0.8 gives both triangulars and `StiefelProjection` kernel products.

  The one consequence that is not about GPUs is in *Changed (breaking)* above: the same release
  makes `LowerTriangular * ::AbstractVector` return a vector.

  **One test reacted to the new orthonormalization rather than to any of that.**
  `test/reduced_order_modeling/reduced_system.jl` asserted an ordering that holds for four of the
  twelve seeds it was measured on. The committed seed is not one of those twelve — it is a
  thirteenth draw, and it passed at 0.7.0. CholeskyQR2 draws a different network from Householder
  `qr!`, so at 0.8.0 that seed gives `NaN` and the assertion fails. It is not a property, it was as
  fragile at 0.7.0, and it is now **C21** under `## Open Issues` with the measurement. The seed was
  not touched.

  > Both were confirmed on the device on 2026-09-21 against the registered 0.8.0, not against a
  > branch. See the *GPU Support* entry under *Documentation*.

### Infrastructure

- **Aqua runs in the suite, on the six of the eight checks it runs by default that this package
  passes.** `Aqua.test_all` has nine; `undocumented_names` is off by default. It had never run:
  it was in neither `Project.toml` nor `test/`, so the package had no package-level baseline at all.
  `test/aqua.jl` is included from `test/runtests.jl` as `@safetestset "Aqua's package-level
  checks"`, after the subject drivers rather than beside the other two tree-level guards: a
  top-level testset throws when it closes on a failure, so a package-level finding placed first
  costs every subject result in the run. `Aqua` joins `test/Project.toml` at `0.8`.

  `unbound_args`, `undefined_exports`, `project_extras`, `stale_deps`, `deps_compat` and
  `persistent_tasks` all pass on the released Julia versions, reporting `Pass 9, Total 9` between
  them — `deps_compat` emits four assertions and the other five one each. With the piracy gate
  below, the testset totals `Pass 10, Total 10`. **`persistent_tasks` passes** — the known false
  failure of that check comes from a TestRunner shim's one-entry `JULIA_LOAD_PATH`, and a plain
  `Pkg.test()` does not have one.

  **`unbound_args` fails on Julia nightly**, on one method, for one failing assertion there. That is
  the CI matrix's `nightly` job, which is advisory by construction and not a required check. It is
  recorded under *Open Issues* as *B9*, because a figure quoted without its Julia version is a
  figure no reader can match against a red job.

  **`deps_compat` had to be fixed to get there, and the fix is three lines.** `InteractiveUtils`,
  `LinearAlgebra` and `Random` were in the root `[deps]` with no `[compat]` bound. Each is now
  `"1"`, which is what `test/Project.toml` already did for its own stdlibs.

  **`ambiguities` and `piracies` are switched off by name, and not marked `broken = true`.** They
  report 23 and 12. Both counts are recorded under *Open Issues* as *B8* and *B7*, and the 12
  piracies are recorded there **with a witness each** — a call whose behaviour differs between a
  process holding only the owning packages and the same process with this one loaded. Three of them
  change `Base`, so they change every Julia process that loads this package. Fixing them is a
  change to `src/` that this file does not own, and `broken = true` would leave a check reporting
  success while the defects stand — which is the failure mode the two guards below exist to remove.
  Six checks that fail on a real regression are worth more than eight that are all switched off.

  Those were the numbers when this file was added, and **both fell later in this same release**:
  the ambiguity triage took 23 to 18, and the piracy and `PoissonTensor` passes then took the two
  counts to **3 and 1** — see *Removed (breaking)* and *Fixed* above. *B8* is closed and gone from
  *Open Issues*; *B7* now covers only the three `resnet.jl` functors. Both checks are still off by
  name, for the reason given here, and both counts are now asserted instead.

  **`Aqua.test_all` needs an enclosing testset, and the one it gets is `runtests.jl`'s
  `@safetestset`.** It wraps each check in a `@testset` of its own and adds no parent, and a testset
  with no parent finalises as soon as it closes — so called bare, the first failing check throws a
  `TestSetException` and the rest never run. That is how the first measurement of this package
  reported `ambiguities` and stopped. `test/aqua.jl` keeps a `@testset` of its own as well, which is
  the parent when that file is run alone, and which is what lets the piracy gate below sit beside
  `test_all` as a second assertion rather than as a top-level `@test` that ends the file when it
  fails.

  **A switched-off check detects nothing, so `piracies` gets a gate.** `test/aqua.jl` asserts
  `length(Aqua.Piracy.hunt(GeometricMachineLearning)) == 12`, which fails when a piracy is added and
  fails when one is removed without the *B7* entry going with it. `ambiguities` gets no such gate:
  17 of its 23 are against methods in ArrayLayouts, FillArrays, Symbolics and GeometricOptimizers,
  so the count moves with those packages' versions rather than with anything in this tree, and an
  exact assertion would turn the suite red on an unrelated upgrade.

  The asserted piracy count is **3** later in this same release, and `ambiguities` **does** get a
  gate there. The objection above was specific to the `PoissonTensor` pile rather than to gating
  ambiguities as such, and narrowing that type's `*` and `getindex` removed the pile: the one pair
  left is between this package and `AbstractNeuralNetworks`, and nothing outside this repository's
  own `[compat]` moves it.

- **Test files are guarded for inclusion completeness.** `test/reachability.jl` verifies that every
  `.jl` file under `test/` is either in the transitive `include` closure of `test/runtests.jl` or
  named in an `ALLOWED_ORPHANS` allowlist with a one-line reason. The closure is read off the parsed
  syntax tree, so an `include` that is commented out — with `#` or with `#= … =#` — or that appears
  inside a string literal is not a live include, without the guard having to re-implement Julia's
  lexer to say so.

  Unreachable test files are never run, and such files have been repaired by hand from time to
  time and regressed in silence. Adding a new test file without wiring it in now fails the suite.
  `test/runtests.jl` runs the new testset first, as `@safetestset "Reachability of every file under
  test/"`.

  The allowlist is closed in both directions, as `test/exports.jl`'s is: an entry whose file is
  later wired into `runtests.jl`, or deleted, fails until the entry goes with it. So the 40 cannot
  be worked through one at a time and their stale reasons left behind.

  At the time of writing, `test/` holds 103 `.jl` files: 63 reachable from `runtests.jl`, 40
  unreachable. All 40 are seeded into the allowlist, and each was run on its own in the test
  environment so that its reason states what the file actually does rather than what its name
  suggests. Only **two** still run and assert anything —
  `custom_ad_rules/matrix_vector_multiplication.jl` and `transformer_related/transformer_setup.jl`.
  Of the rest, 23 stop at `using` a package that is neither a dependency nor a test target (14
  CUDA, 6 Lux, and one each of GPUArrays, Flux and OffsetArrays), 13 stop on a name or method the
  package no longer provides — among them `Attention`, `GradientQ` (the layer is `GradientLayerQ`),
  `SymplecticStiefelManifold`, `Rfac`, `timestep`, a non-existent `src/optimizers/householder.jl`,
  and `GeometricProblems`' `default_parameters` after it became a function — and two load without
  error while asserting nothing: `orthogonalization_procedures/gram_schmidt.jl` defines two test
  functions and calls neither, and one Zygote timing loop runs for minutes without an assertion.

  The walk follows `include` calls whose argument is a string literal. An `include` built from a
  variable or an interpolation is not followed; no file in `test/` does that today, and the effect
  if one did would be to report the target as an orphan rather than to pass it silently.

- **The 23 allowlisted files that could not load a required package are deleted, not repaired.**
  `test/performance_tests/` (20 files), `test/cuda/` (2 files) and `test/kernels/vec_add.jl` are
  gone, along with their entries in `test/reachability.jl`'s `ALLOWED_ORPHANS` — 40 entries down
  to 17. None of CUDA, Lux, Flux, GPUArrays or Optimisers is a dependency of this package or of its
  test environment, and no CI job runs on a GPU, so none of these files ever ran there. (`CUDA` and
  `Lux` are dependencies of `scripts/Project.toml`, which these deleted files did not use.)

  What is lost is not test coverage that ran, but coverage that was only ever advertised. 12 of
  the 23 are bare `@time`/`@printf` scratch pads with no `@test` at all. The other 11 —
  `test/cuda/resnet.jl`, `test/cuda/stiefel_manifold.jl`, and 9 files under
  `test/performance_tests/` — do contain `@test` assertions on GPU array types, but every one of
  them loads `CUDA`, `GPUArrays` or `Lux` in its first few lines, well before any `@test`, so the
  load error stops the file before a single assertion runs. None of these 23 files ever exercised
  the checks they contain. GPU coverage, if wanted, is separate work: writing new tests that run,
  against a test environment that can load the packages they need.

- **Nine orphaned test files are deleted from the repository.** These lay unreachable from
  `test/runtests.jl` and appeared in the `ALLOWED_ORPHANS` allowlist. Only one exercises real,
  passing coverage today: `custom_ad_rules/matrix_vector_multiplication.jl` runs 10 assertions and
  all 10 pass — its deletion loses that coverage, and it is deleted anyway because the assertions
  are a ChainRulesCore tutorial example copied verbatim onto a local type, not
  GeometricMachineLearning content. `orthogonalization_procedures/gram_schmidt.jl` only *defines*
  `gram_schmidt_test` and `sympl_gram_schmidt_test` and calls neither, so including it runs no
  computation and checks nothing; nothing is lost by deleting it. It and its four siblings in
  `orthogonalization_procedures/` are remains from when the module's implementation moved to
  `legacy/orthogonalization_procedures/`, leaving test fragments behind — though only three of the
  five had a source counterpart there, and `global_symplectic_section.jl` and
  `symplectic_householder_aux.jl` did not. (That directory is gone as of the entry above, so none
  has one now.) The remaining seven files
  fail when tested in isolation: `global_symplectic_section.jl` on
  `SymplecticStiefelManifold` (undefined), `householder.jl` on a missing include target
  `src/optimizers/householder.jl`, `symplectic_householder.jl` on `Rfac` (undefined),
  `symplectic_householder_aux.jl` on a missing `PoissonTensor` method for `Float32`,
  `apply_multi_head_attention.jl` on `Attention`, a name the package does not define at all,
  `linear_wave_equation.jl` because its includes depend on OffsetArrays (not in the test
  environment), and `training_phnn.jl` on a `MethodError` in its own locally-defined
  `make_alternative_parameters_by_adding_constant(params::NamedTuple, ...)`: the file passes it
  `GeometricProblems.CoupledHarmonicOscillator.default_parameters` unevaluated, which used to be a
  `NamedTuple` constant of that name and is now a function, so it no longer matches the
  `NamedTuple` dispatch.

  The `test/reachability.jl` allowlist is shortened to match — 17 entries down to 8 — and
  `Pkg.test()` continues to pass. Two of the allowlist's four groups lose their last entry and their
  headings go with them: nothing under `test/` now stops at a package the test environment cannot
  load, and nothing now loads without asserting anything.

- **Two more orphaned test files are wired in, not deleted.** `test/layers/sympnet_upscaling.jl` and
  `test/transformer_related/transformer_setup.jl` are now included from `test/runtests.jl`; their
  `test/reachability.jl` allowlist entries are removed — 8 entries down to 6.

  `sympnet_upscaling.jl` needed two fixes before it could even run. The layers it built were renamed
  from `GradientQ`/`GradientP` to `GradientLayerQ`/`GradientLayerP` at some point, which is the
  `UndefVarError` the allowlist recorded. Its own loop, `for N in 2:2:20, N2 in (2N):2:(4N)`, called
  `test_symplecticity()` with no arguments, so the two loop variables were dead and the same default
  case (`N=4, N2=20`) ran 100 times. Fixing the call to `test_symplecticity(N, N2)` exposed a third
  problem the naming error had always hidden, because the broken loop never reached it: `𝕁 =
  PoissonTensor(N÷2)` compared an `N×N` round-trip Jacobian against an `(N÷2)×(N÷2)` matrix. The fix,
  `PoissonTensor(N)`, is confirmed correct by tracing the layer chain — `PSDLayer(N, N2)` upscales,
  the two `GradientLayer{N2,N2}`s preserve dimension, `PSDLayer(N2, N)` downscales back to `N`, so
  the Jacobian of the whole chain is `N×N`.

  **With those three fixes, the test still failed intermittently at small `N`.** Measured over 150
  trials: 12.7% of random draws at `N=2`, 2.7% at `N=4`, 0% at `N≥6`. This is not floating-point
  noise — the same 150 trials re-run in Float64 gave the same failure rate (11.7%, within sampling
  noise of the Float32 figure) and the same error magnitudes (mean relative error 0.052 in Float32
  vs 0.057 in Float64); Float64 would have crushed a rounding artefact by nine orders of magnitude,
  and did not. It is not conditioning either: `cond(Φ)` for the layer's Stiefel factor is exactly
  `1.0` in every trial, pass or fail, since `Φ` comes from `qr!(...).Q` and is orthonormal by
  construction. The actual mechanism: each layer *is* exactly symplectic to Float32 machine
  precision — the encoder satisfies `E'𝕁_{N2}E = 𝕁_N`, the shear layers satisfy `G'𝕁_{N2}G =
  𝕁_{N2}`, and `PSDLayer`'s symmetric construction gives the decoder the same identity in the other
  direction, `Dec·𝕁_{N2}·Dec' = 𝕁_N` — all three confirmed to hold to within `1e-5` of the
  theoretical identity (measured max deviation `7.8e-7`, at `N=20, N2=80`, over 20 draws at each of
  the 120 swept pairs) — but the round trip
  needs `G` to preserve `P = E𝕁_NE'`, and `P` has rank `N < N2` while `𝕁_{N2}` is full rank: they
  cannot be equal, by a rank argument, regardless of how `Φ` is drawn. Round-trip relative error runs
  `0.011`–`0.275` across the swept `N`, shrinking with `N` but with no reason to vanish at any finite
  `N2`.

  So the test asserts what is actually true — the encoder identity `E'𝕁_{N2}E = 𝕁_N`, the shear
  identity `G'𝕁_{N2}G = 𝕁_{N2}` and the decoder identity `Dec·𝕁_{N2}·Dec' = 𝕁_N`, each to `atol =
  1e-5` — instead of the round-trip composition, which is only ever approximately symplectic and is
  neither computed nor asserted. An earlier version of this fix added `Random.seed!(1234)` to pin
  the round-trip check against this variance; that is removed, since asserting only the exact
  identities leaves nothing to pin.

  The old version also tied the two `PSDLayer` weights, `ps[4].weight.A = ps[1].weight.A`, with the
  comment that the first and last layer must share a weight or they map to a different symplectic
  potential. The tying goes with the round-trip assertion it supported, so its effect is recorded
  here. It is real but not sufficient: over 100 draws at each of three pairs it pulls the round-trip
  deviation down by an order of magnitude — median `3.4e-2` against `4.7e-1` at `(N, N2) = (2, 4)`,
  `5.2e-2` against `7.9e-1` at `(4, 8)`, `3.3e-2` against `7.7e-1` at `(10, 20)` — and the deviation
  still exceeds the `1e-5` tolerance in 299 of those 300 draws. The rank argument above is what
  rules the round trip out, and no choice of weights escapes it. The three layer identities the test
  now asserts each hold whatever the other layers' weights are, so nothing needs tying.

  The testset runs 120 distinct `(N, N2)` pairs — 360 assertions, three per case — in `2m49.1s`.
  Almost all of that is Zygote compiling the three Jacobian closures, which happens once for the
  whole file: with those closures already compiled, the same 120-pair sweep takes `0.3s`. The pair
  count is therefore nearly free, and shrinking the sweep would not make the testset faster.

  `test/runtests.jl`'s testset for `layers/sympnet_layers_test.jl` was labelled "Test symplecticity
  of upscaling layer", though that file only checks tensor-slice consistency — the guarantee it
  advertised was never checked anywhere. It is relabelled "Test tensor-slice consistency of sympnet
  layers", and `layers/sympnet_upscaling.jl`'s new testset carries the actual symplecticity claim as
  "Test symplecticity of the sympnet upscaling layer".

- **`test/` is one directory per subject, and the test environment is `test/Project.toml`.** The
  suite was 15 test files loose at the top of `test/`, four single-file directories (`batch/`,
  `network_losses/`, `parameterlength/`, `optimizers/utils/`) and 62 `@safetestset` blocks written
  out inline in `test/runtests.jl`; a reader looking for the attention tests found them split across
  `attention_layer/`, `transformer_related/` and `volume_preserving_attention/`, with
  `linear_symplectic_attention.jl` loose at the top level. There are now twelve subject directories,
  none holding a single file, and each carries its own driver naming the testsets it runs.
  `test/runtests.jl` is twelve `include` lines and the two guards.

  The drivers are `include`d at top level rather than wrapped in a testset of their own, because
  `@safetestset` expands to a `module` and a module may not appear inside a testset body. The two
  guards stay beside `runtests.jl` rather than moving into a directory: they check the tree rather
  than a subject in it, and `test/reachability.jl` reads `test/` off its own `@__DIR__`.

  **The suite runs exactly what it ran before**: 62 testsets, 4085 passes and 2 `@test_broken`,
  before and after, with every testset name and every per-testset pass count the same. The names
  did lose their trailing padding — every one of the 62 was padded with spaces to align the summary
  column, which the drivers do not reproduce — so the `Test` summary columns are narrower and the
  names are otherwise unchanged. The seven `@info "Starting …"` progress markers are gone with the
  inline blocks; each `@safetestset` already prints its own summary as it finishes.

  Every moved file is a `git mv`: `git diff -M origin/main...HEAD` gives 35 renames, 30 of them at
  100% similarity. Five files carry a content change. Two are an `include` path —
  `parameters/double_multiplication_network_parameters_gradient.jl` and
  `parameters/symplectic_attention_network_parameters_gradient.jl` now include the helper they share
  from their own directory instead of from `../`. Three are a comment naming a path this change
  moved: `parameters/network_parameters_gradient_structure.jl:24`,
  `reduced_order_modeling/sae_error_lower_than_psd_error.jl:9` and
  `parameters/changebackend_tests.jl:5`.

  `test/Project.toml` replaces the `[extras]`/`[targets]` pair in the package's own `Project.toml`,
  following `GeometricIntegrators`. The difference is that the test environment is now exactly what
  it declares. Under `[targets]` it was the package's own `[deps]` plus the extras, so a test file
  could load `ForwardDiff` or `Symbolics` without anyone declaring it for the tests, and the day the
  package dropped that dependency the suite would break for a reason nothing connects to the change.
  It cannot now: `julia --project=test -e 'using ForwardDiff'` fails, and the sixteen `[deps]`
  entries are precisely what the files under `test/` load, derived from their `using`/`import`
  lines. `ChainRulesTestUtils` and `GeometricIntegrators` move their `[compat]` bounds across with
  them, and `SafeTestsets`' bound goes too: all three were bounds on packages the package itself
  does not depend on.
- **`scripts/` is gated by CI, for the first time.** `.github/workflows/Scripts.yml` runs
  `scripts/runscripts.jl`, which runs every `.jl` file under `scripts/verification/` in full and
  every one under `scripts/reproduction/` with `GML_SMOKE` set, each in its own process. Nothing
  had ever run these files: the package's suite loads not one of them, and the figures in the
  manual and the committed weights under `docs/src/tutorials/` were produced by these scripts and
  by nothing else. They were repaired by hand from time to time — "Bring the scripts to the new
  AdamOptimizerWithDecay", "`tspan` -> `timespan`" — and each repair regressed in silence.

  **Run as a tree for the first time since the restructuring began, 34 files gave 14 that ran to
  completion, 5 still computing at a 300 s ceiling, and 15 that failed.** Of the 15, six wanted a
  GPU this machine does not have, one was an include-only helper that was never an entry point,
  and eight were rot.

  The gate then found eleven more failures the survey could not, because a survey with a timeout
  cannot tell "still training" from "works". `transformer_integrator/symplectic_transformer.jl` and
  `symplectic_transformer_vector_softmax.jl` both read as passes at 300 s — they were still
  training. At the smoke size they run past the training and fail on `UndefVarError: save`. Four
  more write into an output directory they never create, which is invisible on any machine where an
  earlier run has made it and fails on every fresh checkout.

  The job is not a required status check: its name does not begin with `Julia `, and the required
  list is static across the tree.

  Three properties of the driver are what make a red run mean something:

  - **Discovery finding nothing fails.** A renamed or emptied `reproduction/` would otherwise give
    a loop with nothing to fail on, and the driver would report success over a gate that had
    stopped running anything.
  - **The per-script ceiling is per mode** — 900 s for a `verification/` script, which runs in
    full, and 300 s for a smoke run, which takes seconds and where five minutes already means
    something is wrong.
  - **A whole-mode budget of 3600 s stops the run and names what it did not reach.** The ceiling
    alone does not keep its own promise: 22 reproduction scripts each entitled to it outlast any
    runner, and the job then dies at `timeout-minutes` with no verdict at all, which is the
    outcome the ceiling exists to prevent.

- **The sympnet upscaling chain is meant to be *approximately* symplectic end to end, and
  `sympnet_upscaling_symplecticity.jl` now says so.** This closes *C12*. The measured behaviour is
  the designed behaviour: exact end-to-end symplecticity is not the intent. The header states how
  the approximation moves with `N`, which is in one direction only — over the 20 random chains the
  worst `Float64` round trip falls from 0.84 at `N = 2, N2 = 4` to 0.072 at `N = 20, N2 = 40`,
  while the best rises from 0.0018 to 0.026. The deviation concentrates; it does not vanish. So the
  script's header states the intent, and states which of the two things it
  prints is the exact one. It asserts neither: the three layerwise identities come out at
  `5.6e-16`–`1.4e-15` in `Float64` and `2.4e-7`–`7.6e-7` in `Float32`, and the round-trip deviation
  is reported beside them. What the gate checks is that the script runs to completion, which is all
  a script with no assertions can offer. Nothing about the measurement changed; what changed is that
  a reader no longer meets it as an open question.

- **`scripts/` is three directories with stated purposes.** `verification/` holds the checks that
  establish a mathematical claim — `sympnet_upscaling_symplecticity.jl`, which measures the
  upscaling chain's symplecticity, `network_parameters_gradient_projection.jl`, and
  `symplectic_euler_loss_modified_hamiltonian.jl`.
  `reproduction/` holds the runs that produced the
  committed weights and the manual's figures. `utilities/` holds what the other two include, plus
  `convert_jld2_to_h5.jl`.

  The split is what lets the gate have no list of what to run: every file under `verification/` and
  `reproduction/` is an entry point, so a script added to either is gated from the moment it lands,
  and a file that is included rather than run belongs in `utilities/`. `ensemblesolution/plots.jl`
  is what made the rule concrete — run on its own it fails with `UndefVarError: DataLoader`,
  because it was only ever meant to be included from a script that had already loaded the package.
  It is `utilities/ensemble_plots.jl` now, renamed because `utilities/` is flat and `plots.jl` was
  taken.

  `scripts/Script_using_fully_GML/plots.jl` is deleted. It was three lines that included
  `../plots.jl` so that the scripts in that directory could say `include("plots.jl")`; with the
  directory gone, they include `../utilities/plots.jl` directly. `lnn_script.jl` is
  `reproduction/lnn_pendulum.jl`, beside the `hnn_pendulum.jl` it mirrors.

  `README.md`'s example includes `scripts/utilities/pendulum.jl` now.

- **Every reproduction script states two sizes, and CI runs the small one.** `utilities/smoke.jl`
  defines `smoke_size(full, smoke)`, which returns the second when `GML_SMOKE` is set in the
  environment. A script writes `const n_epochs = smoke_size(2048, 2)` and reproduces its result
  when run normally. A smoke run establishes that the script still executes end to end and nothing
  about the result — which is the honest limit of what a runner can check for a job that belongs on
  a GPU.

  Two reproduction scripts carry no size constant of their own.
  `symplectic_autoencoders/analytic_solution.jl` defines functions and computes nothing at top
  level, so it costs nothing to run. `symplectic_autoencoders/plot_waves.jl` plots the snapshot
  matrix that `symplectic_autoencoders/integration.jl` writes, and includes that script when the
  file is absent, so the size it runs at is the one `integration.jl` states. The three scripts
  under `verification/` state no size either, by design: the gate runs them in full, because a
  check that establishes a mathematical claim has nothing to establish at a smoke size.

  Two of the sizes bound an *integration* rather than a training, and both were added late, after
  review found the two scripts still running at their full size on every pull request.
  `symplectic_transformer/double_pendulum_phase_space_plot.jl` integrates an ensemble and saves one
  figure per member — 500 at the full size, four in a smoke run — and
  `symplectic_autoencoders/integration.jl` integrates a 128-site lattice at 20 parameter values,
  where a smoke run does 16 sites at two.

  Because that snapshot matrix now has two shapes, its *name* carries the mode:
  `utilities/snapshot_matrix.jl` returns `snapshot_matrix.h5` or `snapshot_matrix_smoke.h5`, and
  `training.jl` and `plot_waves.jl` ask their `isfile` guard for the one they need. The autoencoder
  weights the two `online_*.jl` scripts cache are named the same way, for the same reason. Without
  it a full run reads whatever an earlier run of the other mode left in the directory, and the
  `isfile` guard is exactly what makes that silent instead of loud. CI never sees this — a fresh
  checkout has no such file — so it is a hazard for whoever reproduces a result locally.

  Five scripts take their *backend* from the same switch: `volume_preserving_feedforward/rigid_body.jl`,
  `volume_preserving_transformer/rigid_body.jl`, the two `symplectic_autoencoders/online_*.jl` and
  `linear_symplectic_transformer_gpu.jl` read `smoke_size(CUDABackend(), CPU())`, so a full run
  still trains on the GPU it was written for and a smoke run exercises the same code on the CPU.

  **`SKIPPED` is empty: all 25 entry points run.** The list is closed in both directions, as the
  two test guards' allowlists are — an entry naming a file that is no longer an entry point fails
  the driver. It stays empty by intent. An entry there is a backlog item, not a design, and the
  only honest reason for one is hardware the runner does not have; a script skipped because it is
  broken is a script nobody is fixing.

- **`lnn_pendulum.jl` takes its network size from `smoke_size` too, and the job stopped going red.**
  The script hit the 300 s per-script ceiling in `Scripts - ubuntu-latest` on two of six observed
  runs — 300.1 s and 300.2 s — while the other four passed at 176.8 s, 207.4 s, 235.1 s and
  262.0 s. Nothing about it was broken. The runner's own speed is what varies: over those same six
  runs `harmonic_oscillator.jl` spans 53.0–82.3 s and `hnn_pendulum.jl` 100.4–154.2 s, a factor of
  1.55, and at 262 s this script had no headroom left to absorb that.

  **The epoch count was never the cost.** `nepochs = smoke_size(200, 2)` was already there, and an
  instrumented smoke run at the full size spends 106.4 s on the first epoch against 1.8 s on the
  second. What it pays for once is the compilation of the `LNNLoss` pullback:
  `lagrangian_acceleration` builds a *symbolic* gradient and Hessian of the chain with
  `SymbolicNeuralNetworks.Jacobian` and compiles both, and those expressions grow with the chain
  rather than with the number of epochs or of samples. The other phases of that 138.8 s run are the
  package load at 1.9 s, the data at 3.6 s, building `LNNLoss` at 5.8 s, loading CairoMakie at 3.6 s
  and the figure at 14.3 s, with 1.4 s in the includes and the two constructors. The figure does not
  move with its grid either — 14.3 s at `nsamples = 10` against 14.0 s at 100 — because that too is
  compilation.

  **So the size that costs time is the network.** First-epoch cost in a smoke run: 106.4 s at
  width 5 with 3 hidden layers, 49.0 s at (5, 1), 36.9 s at (3, 1) and 21.4 s at (2, 1).
  `ld = smoke_size(5, ninput)` and `ln = smoke_size(3, 1)` are `LagrangianNeuralNetwork`'s own
  constructor defaults, `width = dimin` and `nhidden = 1`, so a smoke run trains through the same
  symbolic path as the full one. Measured end to end on the script itself, three fresh processes
  took 135.5 s, 136.1 s and 136.8 s before, and four take 50.8 s, 51.1 s, 51.5 s and 52.2 s after —
  a 2.6× reduction, with a 1.4 s spread over four random initialisations. The reproduction size is
  untouched: with `GML_SMOKE` unset the script still trains width 5 with 3 hidden layers for 200
  epochs, so the committed figure comes out of the same run as before.

  **The ceiling stays at 300 s.** Widening it would have bought this script room out of a budget the
  mode does not have — the reproduction scripts already take 30.1–50.9 minutes against
  `BUDGET_SECONDS = 3600`, and the job 39.9–66.0 minutes against `timeout-minutes: 90` — and it
  would have turned a real cost into a silent one instead of removing it.

- **The two scripts the gate did not cover are now one repaired and one deleted, and `SKIPPED` is
  empty.**

  `linear_symplectic_transformer_gpu.jl` **is repaired, not deleted**, because the coverage was not
  there: it is the only script that builds a `LinearSymplecticTransformer`, and the
  `transformer_integrator/symplectic_transformer.jl` it was compared against builds a
  `SymplecticTransformer` — a different architecture — and no `GSympNet`. It takes
  `backend = smoke_size(CUDABackend(), CPU())` like its four siblings now, with `T = Float32`
  named once, the `cu` on the input made conditional, and smoke sizes on `n_init_con` and
  `batch_size` as well: 1000 `ImplicitMidpoint` trajectories was the cost here, not the training.

  `sympnets/sympnet_pendulum_cuda.jl` **is deleted.** Repairing the `lines!` call it stopped at
  would have left a file that still cannot run on a GPU, because it is broken in four further
  independent places past that point: `Lux.setup(CUDA.device(), rng, model)`, where `setup` takes
  `(rng, model)`; `optimization_step!(opt, model, ps, dp)`, whose second argument is a
  `GlobalSection` now; `q_learned[0] = q[0]` on a 1-based array, which cannot ever have run; and a
  `@cuda threads=length(q)` kernel writing `z[i], z[i+1]` into a 2-element `CUDA.zeros(2)`. Its CPU
  sibling `sympnet_pendulum.jl` is a full port of the same script and runs. What it demonstrated
  that the sibling does not — `CUDA.device()` and a hand-written kernel — it demonstrated in code
  that never executed.

  `scripts/README.md`'s *What the gate does not cover* now answers "nothing", and says why an entry
  in that list is a backlog item rather than a design.

- **Two defects the gate found in passing are fixed.**

  `volume_preserving_feedforward/abc_flow.jl`'s `make_validation_plot(t_validation, nn)` never used
  `nn` — the body read the global `nn₁`, and it was harmless only because both call sites passed
  `nn₁`. It uses the argument now. Three unused imports go with it, in the two files this change
  already touches: `norm` and `gradient` in `abc_flow.jl`, and `default_parameters` in
  `linear_symplectic_transformer_gpu.jl`, where it shared its line with `hodeensemble`. None of the
  three appeared anywhere in its file but on that import line.

  **`test/data_loader/batch_data_loader_qp_test.jl` asserted nothing** — no `@test` at all, so its
  testset reported `Total 0`. It reports `Pass 10, Total 10` now, from seven `@test` expressions,
  three of which run once per data shape. Four state the shape bookkeeping that is the file's
  subject and that nothing else in `test/data_loader/` covers: a `(q, p)` pair of *matrices* is one
  trajectory, so the second axis is time and `n_params` is 1, where a *bare* matrix of the same
  shape has its second axis read as the parameter index. Six state that both the matrix and the
  tensor shape reach the training loop — the loss array has the requested length and is finite, and
  the parameters moved.

  The assertion this file does *not* make is that the loss fell. `loss_array[end] <
  loss_array[begin]` was measured and it fails at the file's own seed and sizes,
  `0.7160869905795496 → 0.716345187420339` on the tensor path: ten plain gradient steps on random
  data do not reliably descend. An assertion that fails for a reason unconnected to the data loader
  is the same defect as an assertion that cannot fail.

- **`.gitignore` covers the `.jld2` weights and `.pdf` figures the scripts write.** The `.h5` and
  `.png` patterns were added when nothing ran these scripts; the CI job runs all of them on every
  pull request, and without the two new patterns each run left the tree dirty. Nothing tracked under
  `scripts/` has either extension, and both patterns are scoped to `scripts/` so that neither can
  reach the tracked `.pdf` files under `docs/src/assets/` and `legacy/`.

- **Ten dependencies leave `scripts/Project.toml` and two join it.** `BenchmarkTools`, `Distances`,
  `GeometricSolutions`, `KernelAbstractions`, `NLsolve`, `NNlib`, `SafeTestsets`,
  `SymbolicNeuralNetworks`, `Symbolics` and `Test` are declared and used by no file under
  `scripts/` — the earlier entries in this release record several of them as "left declared", and
  this is the change that owns the file. `ChainRulesCore` and `NeuralNetworkParameters` join it
  because `network_parameters_gradient_projection.jl` loads both and neither was declared, which is
  why that script could not run in the scripts environment at all.

- **Aqua is bounded to `0.8.0 - 0.8.16` in `test/Project.toml`, because 0.8.17 breaks the
  `persistent_tasks` check.** Every job of the matrix went red on `main` at `a5c0a1ee`, on Linux,
  macOS and Windows alike, reporting from `Aqua/src/persistent_tasks.jl:102` that it could not
  locate `EnzymeCore`, a dependency of `KernelAbstractions`. Nothing in this package moved, and
  neither did KernelAbstractions — 0.9.42 in the last green run and in the red one. Only Aqua did,
  0.8.16 to 0.8.17.

  Both versions generate a wrapper package with `Pkg.generate` and precompile it. 0.8.16 resolved
  that wrapper's environment with `Pkg.develop`. 0.8.17 writes the `Manifest.toml` itself instead,
  built by walking each package's own `Project.toml`, calling `Base.locate_package` for every entry
  of its `[deps]` table and `error` on the first one that does not resolve. KernelAbstractions
  0.9.42 declares `EnzymeCore` in both `[deps]` and `[weakdeps]`. Pkg treats it as weak and does not
  install it, so the lookup returns `nothing` and the walk stops there.

  **The bound is a hyphen range because the two obvious forms do not bite.** Under Julia's compat
  semantics `0.8.16` and `~0.8.16` both still admit 0.8.17, and an exact `=0.8.16` would close the
  floor as well as the ceiling. The check is bounded rather than switched off, for the reason the
  `ambiguities` and `piracies` entries give above: a switched-off check detects nothing. Raise the
  bound once Aqua handles a weak dependency in that position.

- **The Aqua bound above is lifted.** `test/Project.toml` now reads plain `Aqua = "0.8"` again.
  Aqua 0.8.18, released 2026-09-18, fixes exactly the case the bound above describes — its own
  release notes say `test_persistent_tasks` "no longer errors on a weak dependency that is also
  listed in `[deps]` but not installed" — so `EnzymeCore` behind `KernelAbstractions` no longer
  stops the manifest walk.

- **C5 is removed from *Open Issues*: its premise no longer holds.**
  `.github/workflows/CI.yml` no longer pins an explicit `1.13` job — only `pre` and `nightly` are
  `experimental: true` — resolved by `4281732c` ("Unify the shared GitHub workflows", 2026-08-31),
  which carries no changelog entry of its own. That predates and is unrelated to every sub-task in
  this release's test/script restructuring; this close-out only noticed it, and fixed nothing.

- **The volume-preserving attention tests cover sequence length 5, so `tensor_cayley5` is reached
  through the attention layer.** `VolumePreservingAttention` dispatches on its sequence length to
  `tensor_cayley2` through `tensor_cayley5`, and falls back to the generic `cpu_tensor_cayley` for
  every other length. `check_all` in `test/attention/attention_setup.jl` ran lengths 10, 2, 3 and 4,
  and 10 takes the fallback — so `tensor_cayley5`, and through it the generated
  `src/kernels/inverses/inverse_5x5.jl`, was exercised only by the direct kernel tests in
  `test/kernels/tensor_cayley.jl` and `test/kernels/tensor_inverse.jl`. This retires two statements
  in *The tensor Cayley kernels are checked for orthonormality in `Float32`* above: that the
  attention tests do not reach `tensor_cayley5` at all, and that the 5×5 is exercised nowhere but
  the direct kernel tests. Both are marked there as describing the state at that time.

  The new case asserts what every other length asserts: the parameter element types, and volume
  preservation as `det₁ ≈ det₂` and `det₁ ≈ det₃`, each computed determinant against the exact one.
  The testset goes from 48 assertions to 60 — four tests, three element types, five lengths instead
  of four.

  **`Float16` is the precision that could have failed, and no tolerance was widened to make it
  pass.** At N = 5, against `det₁ = -0.08386`, the `skew_sym = false` model deviates by 0.73 %
  relative and the `skew_sym = true` model by 2.26 %, which is 23 % and 72 % of what `≈` allows.
  That is the tightest case in the file, and it is the same order as N = 3, which already sat at
  60 % for both models — `Float16` at these sizes has always been close, and N = 5 does not change
  the picture. `Float32` uses at most 0.62 % of its budget and `Float64` at most 2.5e-6 %.

  The comment above those assertions warns that the two computed determinants must never be
  compared against each other. N = 5 does not add a new instance of that: `det₂` and `det₃` differ
  by 49 % of the allowed tolerance there, where at N = 3 they differ by 119 % and the comparison
  would fail outright.

  `Random.seed!(1234)` is set once at the top of the file and the new call is last in `check_all`,
  so lengths 10, 2, 3 and 4 draw the same matrices as before within any one `check_all`. But
  `check_all(Float32)` and `check_all(Float64)` now start from a shifted state and test different
  matrices. Both pass.

## [0.7.0]

**A layer is wrapped at the `GeometricOptimizers` boundary, and a whole set of parameters is a
`NetworkParameters`.** Breaking: this release tracks `NeuralNetworkParameters` 0.3.0,
`AbstractNeuralNetworks` 0.8.0, `SymbolicNeuralNetworks` 0.8.0 and `GeometricOptimizers` 0.7.0.

### Changed

- **`GeometricOptimizers = "0.7"`.** 0.6.0 is what takes a whole `NetworkParameters` through the
  optimizer, and it was breaking: four `outer!`/`_mul!` methods, one `update!(::BFGSState, …)` and
  `add!` on a parameter set are gone, and two `l2norm` methods moved upstream to `GeometricBase`. None
  of them had a caller here — the `add!` arm was deleted on this side in 0.7 for the same reason.

  0.7.0 goes further and **does** need code here: a whole set of parameters reaches that package only
  as a `NetworkParameters` now, and a bare `NamedTuple` is turned away. This package hands it one
  **layer** at a time, so it cannot convert by wrapping at the root; see the entry below. The full
  suite is green against it, `test/reduced_system.jl` aside — that one needs `GeometricIntegrators`,
  which still pins `SimpleSolvers` 0.12 and is the ecosystem-wide blocker.

- **`ParameterSet` is gone from the signatures here.** `NeuralNetworkParameters` 0.3.0 removes it, so
  `Optimizer` and `optimize_for_one_epoch!` take a `NetworkParameters`, `_get_contents` has a method
  per shape, and the loss functors drop the annotation entirely — it dispatched nothing there, since
  the model and the input/output types settle every method, and both a container and the bare
  `NamedTuple` a reverse pass produces reach them.

  `_tree_optim_step!`'s test for a section tree is now `_is_section_tree`, a named predicate rather than
  an `isa` against a union. It answers one question — descend, or hand this whole section to the layer
  — and naming it is what keeps the container arm from looking like breadth for its own sake.

- **A *flat* set of parameters gets one optimizer cache again, and the branch order is what decides it.**
  `_make_optimizer_cache` asks `_is_layer` — "is this one cache's worth?" — *before* asking whether the
  argument is a tree to descend into. A flat set answers yes to both, and the tree reading is wrong: it
  gives every individual weight its own cache, and for a manifold weight that is not merely wasteful,
  because a bare `Manifold` then reaches `_GMLGradient` where a whole layer should have, which is
  ambiguous against `GeometricOptimizers`' own `Gradient` functor. `_is_layer` accepts a container as
  well as a bare `NamedTuple` for this reason.

- **A layer is wrapped at the `GeometricOptimizers` boundary, and the flatness rule is written out
  here.** `_as_go_solution` wraps a layer in a `NetworkParameters` before handing it to
  `OptimizerCache`, `OptimizerState` or `update!`, and `_leaf_optim_step!` uses the wrapped form
  throughout. The wrap **shares the leaf arrays**, so the step still writes through to the network's
  own weights and nothing is copied back — which is what makes this a boundary change and not a
  change of behaviour.

  What did have to be restated is the test that separates a *layer* from a *subtree*. Upstream made it
  by dispatch: `ArrayNamedTuple{T}` bounded a `NamedTuple`'s values by `AbstractArray{T}`, so a
  `NamedTuple` of branches was not one and got a cache per layer rather than one for the whole of it.
  That alias is gone — it was an alias for `Base.NamedTuple`, so every method on it was a method on a
  `Base` type — so `_is_layer` says it here, where it is this package's rule rather than a property of
  whichever types upstream happens to accept this month.

  **One behaviour follows from the wrap rather than from the old bound.** A layer whose weights do not
  share an element type is now one cache with a promoted `T`, where the `Vararg` bound admitted no `T`
  at all and the layer fell through to one `GMLEuclideanState` per weight — i.e. no manifold handling.
  `_adapt_method_to_T` reads the promotion, so the cache is built for the type the layer actually has.

  `_GMLGradient` gains its `NetworkParameters` method as part of this, and `_gml_rgrad` walks with
  `mapparameters` instead of `Base.map`: it recurses on the branches, so `_gml_rgrad` is only ever
  called on leaves, and it rebuilds in the shape of its first argument — a container, which is what
  `GeometricOptimizers._copyto!(gradient_array(cache), ·)` has a method for.

### Fixed

- **`_GMLGradient` on a bare `Manifold` was ambiguous, and the branch ordering was the only thing
  preventing it.** `_GMLGradient{T}` is a `GeometricOptimizers.Gradient{T}` and `Manifold{T}` is an
  `AbstractMatrix{T}`, so `(::_GMLGradient{T})(::AbstractArray{T})` here and upstream's
  `(::Gradient{T})(::Manifold{T})` are neither of them more specific on the intersection —
  `MethodError: … is ambiguous`, several frames into a solve. Asking `_is_layer` before descending
  keeps a bare `Manifold` from arriving, and that ordering is a correctness fix in its own right, but
  a routing decision must not be the only thing standing between a caller and an ambiguity.

  There is now a method for it, and the answer it gives is this package's: the Euclidean gradient is
  already computed and carried in `dp`, so the projection is `rgrad(x, dp)` rather than upstream's
  `rgrad(x, reshape(grad(vec(x)), …))`, which would evaluate an inner gradient this functor does not
  have. `test/optimizers/gml_gradient_dispatch.jl` pins it, along with the shapes the optimizer
  actually produces.

- **An empty set was one cache's worth.** `all` over an empty collection is vacuously true, so
  `_is_layer(NamedTuple())` was `true` and `OptimizerCache` would have been asked for the element type
  of a set with no leaves to promote. An empty set is *zero* caches' worth and descends.

- `_get_contents` takes a method per shape in its wrapped forms too, rather than a `Tuple` and an
  `AbstractVector` over a union of the two. Same rule as everywhere else in this release.

## [0.6.1]

### Changed

- **Julia 1.11 is the minimum**, up from the 1.10 LTS, in step with the rest of this family of
  packages. Nothing here was accommodating 1.10; the two places that name it —
  `test/training_parameters.jl` and `test/optimizers/optimizer_convergence_tests/psd_optim.jl` — record
  where a measurement was taken and how a defect was found, and both stay as the history they are.

- **`GeometricOptimizers = "0.6"`.** 0.6.0 is what takes a whole `NetworkParameters` through the
  optimizer, and it is breaking: four `outer!`/`_mul!` methods, one `update!(::BFGSState, …)` and
  `add!` on a parameter set are gone, and two `l2norm` methods moved upstream to `GeometricBase`. None
  of them had a caller here — the `add!` arm was deleted on this side in 0.7 for the same reason — so
  the bump is a compat entry and no code. The full suite is green against it.

- **The fifteen sites spelling `Union{NamedTuple, NetworkParameters}` inline now name it.** It is
  `NeuralNetworkParameters.ParameterSet`, added upstream in 0.2.2: the same union, in the package that
  owns the type. `SymbolicNeuralNetworks` had it as `EquationSet`, `AbstractNeuralNetworks` spelled it
  out eight times and `GeometricOptimizers` sixteen; all four name one thing now. Definitionally
  identical, so no dispatch changes anywhere. Compat is `NeuralNetworkParameters = "0.2.2"`.
- **The fifteen sites spelling `Union{NamedTuple, NetworkParameters}` inline now name it.** It is
  `NeuralNetworkParameters.ParameterSet`, added upstream in 0.2.2: the same union, in the package that
  owns the type. `SymbolicNeuralNetworks` had it as `EquationSet`, `AbstractNeuralNetworks` spelled it
  out eight times and `GeometricOptimizers` sixteen; all four name one thing now. Definitionally
  identical, so no dispatch changes anywhere. Compat is `NeuralNetworkParameters = "0.2.2"`.

### Fixed

- **The comment on `_make_optimizer_cache`'s branch ordering had been wrong for a release.** It said
  `NetworkParameters` is not one of the types `GeometricOptimizers.OptimizerSolution` unions, and
  therefore that asking the structural question before the capability question was invisible. 0.5.0 made
  the container a member, so `_use_go_cache` is true at the *root* now and the ordering is load-bearing:
  without it a whole network would get one cache instead of one per layer, silently, with
  `_leaf_optim_step!` handed the entire tree. The code was already right — the ordering was put in
  ahead of the change it anticipated — and only the comment needed correcting. Found in the review of
  [GeometricOptimizers #68](https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/68).

  It also records what the better end state is, now that `GeometricOptimizers` takes a whole container
  as one solution: one cache for the network. `_GMLGradient` has its `NetworkParameters` method as of
  this release, but that is one wrapped **layer** and not the tree — the container branch still splits
  the network first. Dropping `_tree_optim_step!` and handing the whole tree to one cache is a change
  of behaviour — one `GlobalSection` tree and one `Q` across every layer instead of one per layer — so
  it still wants its own release rather than being folded in here.

## [0.6.0] — 2026-08-24

**The parameter container moves out to [NeuralNetworkParameters.jl][nnp].**
`AbstractNeuralNetworks` 0.7 took the tree that holds a network's parameters out into its own
package, and removed the old name rather than leaving an alias, so that one type has one name across
the ecosystem. This package follows: what was `NeuralNetworkParameters` is `NetworkParameters`, at
every call site and in the export list. The HDF5 extension follows further — it no longer carries
its own traversal of the parameter set, because the packages that own the pieces now say how each of
them is written and rebuilt.

**Requires Zygote 0.7**, which is the other half of this release. 0.7 stopped unthunking cotangents
eagerly, and thunks reaching this package's `rrule`s exposed three real defects — one of them a
*silently zeroed* Jacobian through `assign_q_and_p`, on every symplectic-autoencoder and PSD path.
The type piracy that had been covering for another of them is gone with it. See *Fixed*.

Three exports go — `RecurrentNeuralNetwork`, `LSTMNeuralNetwork` and `NeuralNetworkParameters` —
and `NetworkParameters` arrives in place of the last. Read *Removed (breaking)* before upgrading.

[nnp]: https://github.com/JuliaGNI/NeuralNetworkParameters.jl

### Removed (breaking)

- **`RecurrentNeuralNetwork` and `LSTMNeuralNetwork`**, along with
  `src/architectures/recurrent_neural_network.jl`, `src/architectures/LSTM_neural_network.jl` and the
  driver scripts under `scripts/Script_using_fully_GML/{RNN,LSTM}/`.

  Both were already unusable. `Chain(::RecurrentNeuralNetwork)` returned an
  `AbstractNeuralNetworks.GridCell` rather than a `Chain`, and the cells it held still defined the
  pre-0.6 `initialparameters(cell, backend, T; init, rng)` signature, so building a `NeuralNetwork`
  from one errored out. Nothing in the test suite touched them. AbstractNeuralNetworks 0.7 removes
  `src/cells/` — `Recurrent`, `LSTM`, `GRU`, `IdentityCell` and `GridCell` — so the imports have to go
  regardless. The transformer-derived architectures are what GML maintains for time series; the docs
  had flagged the LSTM implementation as likely to be deprecated since it was written.

  `import AbstractNeuralNetworks: IdentityActivation, ZeroVector` went with them.
  `Chain(::RecurrentNeuralNetwork)` was the only thing in `src/` that named `IdentityActivation`,
  and `ZeroVector`'s last use moved to `legacy/` in `ec8e8fa5`. Neither was ever exported by GML,
  and `IdentityActivation` is an `AbstractNeuralNetworks` export that the blanket `using` at the top
  of the module already provides, so `GeometricMachineLearning.IdentityActivation` still resolves —
  the line was redundant, not load-bearing.

- **`NeuralNetworkParameters` is no longer exported; the name is `NetworkParameters`.** The parameter
  container moved out of `AbstractNeuralNetworks` into
  [NeuralNetworkParameters.jl](https://github.com/JuliaGNI/NeuralNetworkParameters.jl) in
  `AbstractNeuralNetworks` 0.7, which removed the old name outright rather than leaving an alias, so
  that one type has one name across the ecosystem. This package follows, at every call site — 31 in
  `src/`, `docs/` and `test/`, seven more in `scripts/` — and in its export list. It is the same type
  object, so `::Type{}` dispatch, `<:` bounds and `NetworkParameters{keys}(vals)` construction are
  unaffected; only the spelling changes.

  ```julia
  # before
  using GeometricMachineLearning        # brought NeuralNetworkParameters into scope
  # after
  using GeometricMachineLearning        # brings NetworkParameters into scope
  ```

- **The HDF5 extension no longer carries its own traversal.** Five `h5save` methods tagging a
  `gml_type` attribute, the `_gml_h5load` reader and the `_natural_sort_keys` key-order heuristic are
  gone — 73 of the extension's 187 lines. Each job now sits with the package that owns the pieces:

  - `NeuralNetworkParameters` walks the parameter set and writes it, recording each group's key order
    in a `keys` attribute. `_natural_sort_keys` was standing in for that, and it *guessed*: it sorted
    on a trailing integer when every name in the group had one and fell back to lexicographic order
    otherwise, so a group whose names do not end in a digit came back in whatever order sorting gave.
  - `GeometricOptimizers` says where each structured matrix keeps its numbers, through
    `freeparameters`/`rebuild`, and registers the types so a file loads with no prototype.
    `StiefelManifold` and `SymmetricMatrix` are its types, not this package's, so the methods here
    were type piracy twice over — on `h5save` and on the type.

  Existing files still load. `NeuralNetworkParameters` recognises the `gml_type` tag and rebuilds
  through the same registry, and `test/hdf5_support.jl` now writes a file in the old layout by hand
  and reads it back, so the deletion cannot quietly make old files unreadable.

### Fixed

- **Zygote 0.7 silently zeroed every gradient that flows through `assign_q_and_p`.** Its `rrule`
  built the cotangent of the split with `vcat(qp_diff...)`. Under Zygote 0.6 the two components had
  always been unthunked by the time they arrived, so that concatenated a `q` block and a `p` block
  into one gradient vector. Zygote 0.7 stopped unthunking eagerly, so the components arrive as
  `Thunk`s, and `vcat` of two thunks concatenates nothing — it builds a two-element `Vector{Thunk}`.
  Zygote then maps `unthunk` over *that*, and the caller gets a two-element `Vector{Vector{T}}`
  where a length-`2n` vector was due.

  `gradient` catches it (`ProjectTo` throws `DimensionMismatch`), but **`jacobian` does not**: it
  returns a matrix of zeros. Every symplectic-autoencoder and PSD path runs through
  `assign_q_and_p`, so the first thing the test suite reported on 0.7 was
  `test/psd_architecture_tests.jl` failing its symplecticity check against an all-zero Jacobian.

  The rule now unthunks the tangent and both of its components. On 0.7 the PSD decoder Jacobian is
  again bit-identical to what 0.6 produced.

- **Three kernel `rrule`s returned a cotangent of the wrong rank**, and the type piracy that
  covered for it is gone. `tensor_mat_mul`, `mat_tensor_mul` and `tensor_transpose_mat_mul` each
  take a *matrix* argument `B` and gave back an `n×m×1` array for it — `sum(_, dims = 3)` with the
  trailing singleton axis left on, where the sibling rules for the structured types (`lo_mat_mul`
  and friends) `reshape` it away. A cotangent has to have the shape of the primal it belongs to.

  That wrong rank is what forced the `ChainRules._adjoint_mat_pullback` method in
  `src/layers/multi_head_attention.jl`, whose own comment called it `# type pyracy!`: a 3-tensor
  method added to another package's unexported internal, so that differentiating
  `mat_tensor_mul(ps.PQ[key]', x)` in `MultiHeadAttention` would not hit a `MethodError`. Fixing
  the rank at the source makes it unnecessary.

  The pirated method was also, incidentally, the only reason the gradient of a *non*-manifold
  transformer weight came back as a `Matrix` rather than an `Adjoint{T, Matrix{T}}` — it
  materialised the transpose on the way through, where `ChainRules`' own rule does not. (This is not
  GML-specific: plain `Zygote.gradient(W -> sum(W' * x), W)` returns an `Adjoint` too.) Deleting it
  without more would have quietly changed the type of every such gradient and broken the invariant
  `test/transformer_related/transformer_gradient.jl` asserts, so the three rules now put their
  matrix cotangent through `_matrix_cotangent`, which fixes the rank *and* gives it the array type
  of the primal.

### Changed

- **The kernel `rrule`s honour the ChainRules interface for thunked cotangents.** Twelve pullbacks
  declared their cotangent as `::AbstractArray{T, 3}` — and the four `tensor_inverse` ones as `::AT`,
  the primal's *exact* array type, so even a plain `Array` cotangent for a `SubArray` primal was a
  `MethodError`. A `Thunk` satisfies none of those. They now take the tangent unconstrained and
  `unthunk` it.

  Eleven `f(::Thunk, ...)` forwarding methods existed to route around the same problem one call site
  at a time (`tensor_mat_mul(::Thunk, ::AbstractMatrix)`, `tensor_transpose(::Thunk)`,
  `augment_zeros(::Thunk, _)` and so on), each wrapping the kernel back up in a fresh `Thunk`. Two
  things were wrong with that. They dispatched on `Thunk` alone, so `InplaceableThunk` — which is an
  `AbstractThunk` but not a `Thunk`, and which ChainRules also emits — went straight past them into
  a `MethodError`. And they nested: the rule bodies already wrap the call in `@thunk`, so forwarding
  built a `Thunk` inside a `Thunk`, and `unthunk` removes one layer of thunking. The caller got a
  thunk where an array was due — the same silent failure as the `assign_q_and_p` case above.

  Unthunking where the tangent is consumed replaces all eleven, and handles both kinds of thunk.

  `test/custom_ad_rules/kernel_pullbacks.jl` had recorded the gap as six
  `check_thunked_output_tangent = false` opt-outs. Those are deleted, and the rules pass with the
  check on.

- `init_output`'s pullback had a `where T` on the inner function that shadowed the `T` of the `rrule`
  it sits in, on a signature it did not need — the body ignores its argument and returns
  `ZeroTangent()` regardless.

- **`save(filename, nn)` returns `filename`.** It used to return whatever the `h5open` block left
  behind — the value of the innermost `h5save`, an implementation detail of the traversal. Returning
  the path is what `NeuralNetworkParameters.save(filename, ps)` does, so the two now agree.

### Added

- **`load(NeuralNetwork, h5, arch, prototype)`** — a parameter set of the right shape to rebuild the
  structured leaves against. It is the form that needs no registration: `rebuild` has a prototype to
  take the non-differentiable fields from, so the file's type tags and
  `NeuralNetworkParameters.register_parameter_type!` are not consulted at all. Both the store and the
  filename overloads take it.

### Dependencies

- **`NeuralNetworkParameters = "0.1"`** added, and **`AbstractNeuralNetworks = "0.7"`** (was
  `"0.6.4"`). The parameter container is defined in the former as of the latter; see *Removed* above.

- **`GeometricOptimizers = "0.4.1"`** (was `"0.4"`). 0.4.1 is the release that carries the
  `NeuralNetworkParameters` leaf protocol for the manifolds, storage matrices and horizontal lifts,
  which is what lets this package's HDF5 extension drop its own copy of the traversal.

- **`SymbolicNeuralNetworks = "0.6"`** (was `"0.5"`). 0.5 caps `AbstractNeuralNetworks` at `"0.6.4 -
  0.6"`, so leaving the bound would have made this package's `[compat]` unsatisfiable rather than
  merely unresolved. 0.6 is the release that follows the container out to `NeuralNetworkParameters`.

  > **Upstream releases.** All four bounds this release tightens resolve from the General
  > registry. Every one of them was registered on 2026-08-23, which is why this release is dated
  > the day after.
  >
  > | bound | version | registered (UTC) |
  > | --- | --- | --- |
  > | `AbstractNeuralNetworks = "0.7"` | 0.7.0 | 04:00 |
  > | `NeuralNetworkParameters = "0.1"` | 0.1.1 | 04:12 |
  > | `GeometricOptimizers = "0.4.1"` | 0.4.1 | 06:10 |
  > | `SymbolicNeuralNetworks = "0.6"` | 0.6.0 | 16:11 |

- **`Zygote = "0.7"`** (was `"0.6"`). 0.7 replaced the eager unthunking in `wrap_chainrules_output`
  with `unthunk_tangent` at the `gradient`/`pullback` boundaries, which is what let thunks reach
  GML's `rrule`s and surfaced everything under *Fixed* above. Implicit parameters are deprecated in
  0.7; GML never used them, so nothing here changes on that account.

  0.6 is dropped rather than kept alongside. The resolver always takes the newest admissible
  version, so `"0.6, 0.7"` is a bound CI would never exercise — the same reasoning that dropped
  SymbolicNeuralNetworks 0.3 in 0.5.0. Zygote 0.7 requires Julia 1.10, which this package already
  does.

- **`ChainRules` dropped from `[deps]`.** Removing the `_adjoint_mat_pullback` piracy left it with
  no reference anywhere under `src/` or `ext/`; only `ChainRulesCore` is used, for `rrule`,
  `NoTangent`, `ZeroTangent`, `@thunk` and `unthunk`. It still arrives in the manifest through
  Zygote, so the rules it defines are loaded as before.

- **`LazyArrays` dropped from `[deps]`, and the exact pin with it.** Nothing under `src/`, `test/`,
  `ext/`, `docs/` or `scripts/` referenced it. The last use was `LazyArrays.Vcat` in
  `Base.vec(::StiefelLieAlgHorMatrix)`, which left with the Lie algebras when 0.5.0 stopped keeping a
  second copy of GeometricOptimizers' geometry, and `3d2b4887` had already turned the module-level
  `using` into a bare `import` ("Set LazyArrays to imported (not used)") — which is why 0.5.0's sweep
  for dead dependencies, done by grepping for `using`, kept this one.

  An exact pin on an unused package is not inert, either. GeometricOptimizers *does* use
  `LazyArrays.Vcat`, in `Base.vec(::AbstractLieAlgHorMatrix)`, and declares `LazyArrays = "2"`;
  versions resolve per environment, so GML's `"=2.3.2"` was holding the shared LazyArrays at its
  January 2025 release for the one package in the graph that has a use for it. It arrives through
  GeometricOptimizers now, free to float. This is also what
  [#187](https://github.com/JuliaGNI/GeometricMachineLearning.jl/pull/187) asked about: CompatHelper
  proposed widening the entry to `"=2.3.2, 2"`, a range whose `=2.3.2` clause `2` already contains.

- **`ForwardDiff = "1"`** (was `"0.10, 1"`). GeometricOptimizers requires 1, so the resolver never
  had a reason to pick 0.10 and that branch was untestable — the same reasoning that dropped
  SymbolicNeuralNetworks 0.3 in 0.5.0. The dependency itself is real: `ForwardDiff.jacobian` in
  `src/reduced_system/reduced_system.jl` is its one call site.

  Together these close **C4**.

### Infrastructure

- **The GitHub Actions are current, and Dependabot keeps them there**
  ([#248](https://github.com/JuliaGNI/GeometricMachineLearning.jl/pull/248)). Nothing under
  `.github/workflows/` had been bumped since it was written, and two of the actions had aged past
  working. `julia-actions/cache@v1` speaks a cache-service API GitHub has retired, so every job
  logged `Cache service responded with 400` and CI had been running with **no dependency cache at
  all** — every job rebuilding and re-precompiling the whole tree from scratch. And three of the
  pins were `@latest`, which is not a moving alias but a literal tag that neither upstream still
  moves: `julia-actions/setup-julia@latest` is a November 2024 commit matching no release, and
  `julia-actions/RegisterAction@latest` a November 2022 one, older than that action's own v0.3.2.
  Both read as if they track upstream and do not.

  `actions/checkout` v4 → v7, `actions/upload-artifact` v4 → v7, `julia-actions/setup-julia` v1 →
  v3, `julia-actions/cache` v1 → v3, `codecov/codecov-action` v3 → v7, and
  `julia-actions/RegisterAction` `@latest` → v0.3.2. `julia-buildpkg`, `julia-runtest`,
  `julia-processcoverage`, `julia-docdeploy` and `TagBot` were already on their current major.

  The `arch: x64` matrix pin went with them, which **renames every CI job** — the `- x64` component
  is gone. `macOS-latest` is aarch64, and setup-julia v3 refuses `x64` there unless `force-arch` is
  set, because that build runs under Rosetta, which is not the platform anyone deploys on. No name
  was load-bearing: `main`'s branch protection lists no required status checks.

- **CI resolves the registry over git rather than through a package server** (`JULIA_PKG_SERVER: ""`,
  with `cache-registries: false` so that a restored depot cannot put the staleness straight back).
  The package servers' snapshot of General lags the registry by hours to days:
  `AbstractNeuralNetworks` 0.7.0 was registered at 04:00 UTC on 2026-08-23 and jobs were still
  resolving against a copy that stopped at 0.6.4 hours later, dying in `Pkg.resolve` before running
  anything. It is not a matter of picking a better server — all eight official mirrors, in both
  flavours, and the third-party ones too were serving the identical tree; the lag is at the storage
  server they all pull from.

  This is a workaround, and it is marked as one in `CI.yml`: the cost is the CDN and the registry
  tarball. That comment also records how to check whether it is still needed —
  `curl -sL https://pkg.julialang.org/registries` against
  `gh api repos/JuliaRegistries/General/commits/master --jq .commit.tree.sha`. As of this release it
  still is: the served snapshot stops at `AbstractNeuralNetworks` 0.6.4 and
  `SymbolicNeuralNetworks` 0.5.0, both of which this release's `[compat]` excludes.

## [0.5.0] — 2026-08-19

**The optimizer machinery moves to [GeometricOptimizers][go].** GML no longer implements its own
optimizers: the methods, caches, states, global sections and retractions all come from
GeometricOptimizers, and GML keeps only the parts that are about neural networks — walking a
`NeuralNetworkParameters` tree, and the manifold layer types.

**Requires GeometricOptimizers 0.4.** The eleven geometry types GML used to define itself are
`import`ed from there now, and the interface it needs — `metric`, `check`, `Ω`, `global_section`,
`apply_section!`, `update_section!`, the retraction types, `AdamOptimizerWithDecay` — only became
public API in [GeometricOptimizers 0.4.0][go50]. GML does not load against 0.3.

This is a breaking release and the break is not mechanical. Read *Changed (breaking)* before
upgrading.

[go]: https://github.com/JuliaGNI/GeometricOptimizers.jl
[go45]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/45
[go50]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/50

### Removed (breaking)

- **GML's copies of eleven types GeometricOptimizers also defines.** `Manifold`, `StiefelManifold`,
  `GrassmannManifold`, `SkewSymMatrix`, `SymmetricMatrix`, `AbstractTriangular`, `LowerTriangular`,
  `UpperTriangular`, `AbstractLieAlgHorMatrix`, `StiefelLieAlgHorMatrix`,
  `GrassmannLieAlgHorMatrix` and `StiefelProjection` are now *imported* from GeometricOptimizers and
  re-exported. Twelve files go with them — all of `src/arrays/` bar `poisson_tensor.jl`, all of
  `src/manifolds/`, and `src/optimizers/go_bridges.jl` — about 2500 lines.

  The copies were near-verbatim, but Julia saw them as *distinct types*, so none of
  GeometricOptimizers' generic machinery dispatched on them: GML re-implemented
  `geodesic`, `cayley`, `apply_section!`, `global_rep` and `update_section!` once per manifold, and
  `go_bridges.jl` held some thirty more methods reconnecting the two hierarchies. All of that is
  gone. This closes **B2**
  ([#234](https://github.com/JuliaGNI/GeometricMachineLearning.jl/issues/234)).

  `import` rather than `const X = GeometricOptimizers.X`: GML adds constructor methods to several of
  these types, and extending a type reached through `using` warns on every such method since Julia
  1.12.

  Not a source break for a caller — the names are still exported and mean the same thing — but the
  *types* are now GeometricOptimizers', so `x isa GeometricMachineLearning.StiefelManifold` and
  `x isa GeometricOptimizers.StiefelManifold` are the same question, where before they were
  different ones with different answers.

- **`AdamOptimizerWithDecay` is GeometricOptimizers'**, and GML's own is deleted. This closes **B1**:
  both packages exported the name, so `using GeometricMachineLearning, GeometricOptimizers` failed
  outright on it. It was the same algorithm — Adam's direction with a learning rate decaying by the
  same `γ = exp(log(η₂/η₁)/n)` — packaged differently, and upstream's packaging is the right one:
  the direction is an `Adam` method and the schedule is a `DecayingStatic` line search.

  **What a call has to change.** It is now a `(algorithm, linesearch)` pairing rather than an
  `OptimizerMethod`, so it splats into `Optimizer` instead of being passed positionally, `T` is
  positional and defaults to `Float64` rather than being taken from `η₁` (so `Float32`), and the
  moment coefficients are the keywords `β₁`, `β₂` rather than positional `ρ₁`, `ρ₂`:

  ```julia
  Optimizer(AdamOptimizerWithDecay(n_epochs), nn)                      # before
  Optimizer(nn; AdamOptimizerWithDecay(n_epochs, Float32)...)          # after
  ```

- **The optimizer caches stop being exported.** `AbstractCache`, `GradientCache`, `MomentumCache`
  and `AdamCache`. They are `solver_step!` scratch and stay internal to GeometricOptimizers, for
  every method alike; reach one as `GeometricOptimizers.AdamCache` if you genuinely need to name it.

- **`update!` stops being exported.** GML imported `AbstractNeuralNetworks.update!` and never added a
  method to it, so all the export did was shadow `GeometricOptimizers.update!` — a *different*
  generic function, and the one that actually has methods for the optimizer caches. That one is
  re-exported now instead.

- **`SymplecticLieAlgMatrix`, `SymplecticLieAlgHorMatrix` and `SymplecticProjection` stop being
  exported.** Nothing has defined them for as long as the git history goes back, so the exports were
  silent `UndefVarError`s waiting for a caller.

- **Twelve test files that duplicated GeometricOptimizers' suite**, under `test/arrays/`,
  `test/manifolds/` and `test/optimizers/utils/`. They tested the shared types, which upstream tests
  itself; what they covered and upstream did not was ported there first (see its changelog — it
  turned up four defects in the upstream suite, including a test file that never tested the Stiefel
  global section). `test/arrays/triangular.jl` keeps the half that tests GML's tensor kernels.

  Eight further files went with them — `test/optimizers/{exponential_retractions, riemannian_gradients,
  hor_lift, lie_alg_lifts, manifold_optim, momentum_optim_test, standard_optim_test}.jl` and
  `test/optimizers/manifold_related/legacy_functions.jl`. All were unreachable from `runtests.jl`,
  and most could not have run: two `include` paths deleted years ago, three `using Lux`.

- **`BFGSOptimizer` and `BFGSCache`**, along with `docs/src/optimizers/bfgs_optimizer.md`.

  This entry used to say that GeometricOptimizers "has `_BFGS()` and its own cache" and that GML's
  copies "were a replication of it". **That is wrong, and BFGS training of a neural network is
  currently lost rather than relocated.** The two are different algorithms:

  | | GML's `BFGSOptimizer(η, δ)` | GeometricOptimizers' `BFGS` |
  |---|---|---|
  | driven by | `optimization_step!`, gradient only | a cache holding an inverse-Hessian approximation |
  | step | fixed learning rate `η` | quasi-Newton direction, `Q` sized by the *flattened* parameters |
  | fits GML's per-leaf tree update? | yes — that is what it was for | no |

  `_is_go_native_method` therefore sends `BFGS` down GML's Euclidean path, where
  `_euclidean_update!` has no method for it and the step raises a `MethodError`. That work is not
  done.

  It did get cheaper, though. This entry used to add that bridging it needs `_fill!`,
  `_difference!`, `outer!` and the `ParameterHandling.flatten` round-trip *taught about GML's
  manifold and lift types*, because those were different types from GeometricOptimizers' and none of
  its `Manifold` methods applied. After the type unification above that half is simply gone —
  upstream's `flatten`, `_fill!`, `_difference!` and `outer!` already work on these types, because
  they are now the same types. What remains is routing `BFGS` through the per-leaf tree update at
  all, which is the same question as **C1**.

  Until it is, use `AdamOptimizer()`, `MomentumOptimizer()` or `GradientOptimizer()`.
- **`SymplecticStiefelManifold`.** Never reachable — the file that defined it was commented out of
  the module.
- **`default_optimizer`.** The optimizer is now always given explicitly.
- **`𝔄` and `𝔄exp`**, and `src/optimizers/manifold_related/modified_exponential.jl` with them.
  `𝔄` was already GeometricOptimizers'; `𝔄exp` moved there in
  [GeometricOptimizers#45](https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/45), where it now
  defaults to `ScaledSquaring()` rather than the unscaled Taylor series. Neither was exported.
- **`split_and_flatten` and `onehotbatch`**, together with `src/data_loader/mnist_utils.jl` and the
  unexported index arithmetic behind them (`patch_index`, `within_patch_index`, `index_conversion`).
- **`DataLoader(::AbstractArray{T, 3}, ::AbstractVector)`**, the image-classification constructor.
  Its own docstring described it as "tailored towards being used with the package MLDatasets.jl",
  which is what made it the cut. Every other `DataLoader` constructor is unchanged.

**The MNIST material moved to [GMLDatasets](https://github.com/JuliaGNI/GMLDatasets.jl).** That is
the last two entries above, along with the MNIST tutorial and the MNIST scripts. GML is a library
for scientific machine learning and had no business pulling an image-dataset package into its
documentation build to document itself — the MNIST tutorial *downloaded the data set every time the
docs were built*. `MLDatasets` is now absent from `docs/Project.toml` and `scripts/Project.toml`,
and the docs build is offline again.

No deprecation shims: GMLDatasets depends on GML, so a forwarding shim here would be a dependency
cycle. To port a script, add GMLDatasets and change the data-loading lines:

```julia
# before
using GeometricMachineLearning
import MLDatasets
train_x, train_y = MLDatasets.MNIST(split = :train)[:]
dl = DataLoader(train_x, train_y; patch_length = 7)

# after
using GeometricMachineLearning, GMLDatasets
dl = mnist_data_loader(:train; patch_length = 7)
```

What stayed: `ClassificationTransformer`, `ClassificationLayer`, `ClassificationTransformerLoss` and
`accuracy`. None of them is specific to image data, and they are what GMLDatasets' tutorial trains.

`BFGSOptimizer`, `BFGSCache`, `SymplecticStiefelManifold`, `default_optimizer`, `split_and_flatten`
and `onehotbatch` are the whole of the change to the exported surface, checked against
`names(GeometricMachineLearning)` rather than by reading the export list — the list spans
continuation lines, and reading it misses them.

### Changed

- **GeometricOptimizers 0.4.** The bound was `"0.2.1"` and the resolved version 0.2.2. It moved to
  `"0.3"` first and to `"0.4"` here, but 0.5.0 is the first release either lands in, so the only
  move a caller sees is `"0.2.1"` → `"0.4"`. Why the bound cannot stop at 0.3 is above: the
  interface this release imports only became public API in 0.4.0.

  GO 0.3.0 was a breaking release and **none of what it broke is reachable from here**. It renamed
  `_BFGS` and `_DFP` to `BFGS` and `DFP` and exported them together with `BFGSState`/`DFPState`, and
  it removed the exports `NewtonOptimizer`, `BFGSOptimizer` and `DFPOptimizer`, none of which had
  ever been defined. GML calls no name in either group — its quasi-Newton entry point was its own
  `BFGSOptimizer`, which this release removes for the reasons above — and `git diff v0.2.2..v0.3.1
  -- src/` in GO is that rename and its docstrings, and nothing else.

  This entry used to add that GO's `BFGS`/`DFP` exports could not collide because a blanket `using
  GeometricOptimizers` would make redefining the ~20 names GML defined itself an error on Julia
  1.10, so there was no blanket `using` to collide with. Neither half of that is true any more: the
  named `using` list is gone, and so are the types GML defined itself. The names still do not
  collide, for the plainer reason that GML neither imports nor exports either of them.

### Changed (breaking)

- **The optimizer constructor takes the method first, and the step size separately.** The learning
  rate is no longer part of the method:

  ```julia
  o = Optimizer(nn, AdamOptimizer(1e-1))              # before
  o = Optimizer(Adam(Float64), nn; step_size = 1e-1)  # after
  ```

  The old signatures were deliberately not kept as deprecations: optimizer functionality belongs in
  GeometricOptimizers, and a compatibility layer here would have had to be removed again.

- **The method types are GeometricOptimizers'.** `GradientMethod`, `MomentumMethod`, `Adam` and
  their caches and states are re-exported from there. `GradientOptimizer`, `MomentumOptimizer` and
  `AdamOptimizer` survive as aliases for the first three.

- **`Adam` is constructed with the element type of the parameters**, e.g. `Adam(Float32)`. Passing a
  mismatched type is caught with a message naming what to pass instead.

- **Two default hyper-parameters changed with the move to GeometricOptimizers' methods**, and a
  script that relied on the old defaults will train differently:

  | | before | after |
  |---|---|---|
  | momentum step size | `MomentumOptimizer()` → `η = 1e-3` | `_default_step_size` → `1e-2` |
  | Adam's `δ` | `AdamOptimizer()` → `3f-7` | GeometricOptimizers' `Adam` default |

  The gradient method's default step size is unchanged at `1e-2`, and Adam's is unchanged at `1e-3`.
  Pass `step_size` and `δ` explicitly if the old values matter.

- **Julia 1.10 is the minimum** (`julia = "1.9"` → `"1.10"`), inherited from GeometricOptimizers.
  1.9 was never satisfiable with this dependency set in practice. The claim is measured, not
  inferred: the full suite is green on 1.10 on Linux, macOS and Windows alike on the release tree
  ([CI run 32219315656](https://github.com/JuliaGNI/GeometricMachineLearning.jl/actions/runs/32219315656)),
  which is what closes what used to be open issue **D2**.

- **`GeometricIntegrators` gains a `[compat]` bound of `0.18.2`.** It is a test-only dependency and
  had none, which let the resolver pick a version whose `SimpleSolvers` requirement conflicts with
  GeometricOptimizers' — a confusing resolver tree instead of a clear "no such version yet".

- **`TrainingParameters` and `TrainingSet` take the optimizer explicitly**, which is the *Removed*
  entry on `default_optimizer` reaching the constructors that still called it:

  ```julia
  TrainingParameters(nruns, method)          # before — raised UndefVarError
  TrainingParameters(nruns, method, mopt)    # after

  TrainingParameters(nn, data)                                    # before — raised UndefVarError
  TrainingParameters(nn, data, mopt; method = …, nruns = …)       # after

  TrainingSet(es)                            # before
  TrainingSet(es, mopt = GradientOptimizer())  # after
  ```

  The two-argument `TrainingParameters(nn, data)` called `default_optimizer()` *and*
  `default_integrator(nn, data)`, neither of which exists — the second has been `default_method` for
  some time — so it could not be called at all. The optimizer is a required argument there;
  `TrainingSet(::EnsembleSolution)` keeps a default, since it is the constructor that exists to fill
  everything in from a solution.

- **CairoMakie is the only plotting library.** GLMakie is gone from `docs/Project.toml` and the six
  documentation pages that used it, and Plots from `scripts/` and the legacy `hnn/` scripts. Every
  2D figure already used CairoMakie and `docs/src/manifolds/manifolds.md` already rendered a 3D
  scene with it; the six holdouts are static `Axis3` renders with no interactivity or animation, so
  CairoMakie's lack of per-pixel depth resolution does not bite. The one visible difference is that
  GLMakie dimmed arrows on the far side of a semi-transparent sphere and CairoMakie draws them at
  full strength.

  This is what removes `xvfb` from CI: the Documentation and LaTeX workflows no longer install
  `xorg-dev mesa-utils xvfb libgl1 freeglut3-dev libx*` or wrap anything in `xvfb-run`, and
  `docs/gl_makie_transparent_background_hack.jl` — a `colorbuffer` trick for saving a transparent
  background, which CairoMakie does natively — is deleted.

- **`code_generation`, `mt_fun` and `hnn` moved to `legacy/codegen`, `legacy/mtk` and `legacy/hnn`.**
  None is reachable from the package, its tests or its documentation; they sat next to `src/` and
  `scripts/` as though they were current, and `hnn/` predates two generations of the optimizer and
  architecture APIs.

### Documentation

- **The `Manifolds` and `Optimizer` chapters move to GeometricOptimizers**, together with the two
  `Special Arrays and AD` pages whose data structures are its — `arrays/skew_symmetric_matrix.md` and
  `arrays/global_tangent_spaces.md`. Thirteen pages, ~3050 lines, documenting types that live there
  now. `arrays/tensors.md` and `pullbacks/computation_of_pullbacks.md` stay: they document GML's own
  tensor kernels and AD.

  `optimizers/optimizer_framework.md` splits. Its framework theory merges into upstream's
  `manifold_optimizers.md`; what is left is a new `optimizers/optimizer.md` covering GML's own
  `Optimizer`, `optimize_for_one_epoch!` and `optimization_step!` — the parameter tree and the
  training loop.

- **What the PDF book loses.** `_latex_pages` drops the whole `Background → Manifolds` chapter and
  the four-page `Optimizers` part, keeping a one-page `Optimizer` chapter, and the Appendix's
  `Special Arrays, Tensors and Pullbacks` becomes `Tensors and Pullbacks`. The book now opens on
  geometric structure and takes the manifold optimizers as given, citing them.

- **`DocumenterInterLinks`** enters `docs/Project.toml` and `docs/make.jl`, with a committed
  inventory under `docs/inventories/`. Thirty-six references from the chapters that stayed into the
  ones that moved are now real cross-references rather than dangling `@ref`s, and the seven
  de-referenced code spans C3 complained about (`𝔄`, `cayley`, `update!` …) can be links again.
  This closes **C3**.

### Fixed

- **`Matrix + SkewSymMatrix` was a `StackOverflowError`.** `Base.:+(B::AbstractMatrix,
  A::SkewSymMatrix)` read `B + A`, which is itself. Fixed by the type unification above: upstream's
  method, which reads `A + B`, has always been right. GeometricOptimizers' suite now asserts that
  addition against a dense matrix commutes, for all four structured types rather than for the one
  instance.

- **`parent(::StiefelLieAlgHorMatrix)` referenced an unbound variable.** It returned `(A, B)` where
  `B` was never defined — an `UndefVarError` for any caller. Also fixed by the unification;
  upstream returns `(A.A, A.B)`, which is what its `vec(::AbstractLieAlgHorMatrix)` builds on.

- **A decaying step size was read one step early.** `optimization_step!` read the step size *before*
  incrementing `opt.iterations`, so the first step of a run took `α(0) = η₁` where the pre-0.5
  `AdamOptimizerWithDecay` incremented first and took `α(1) = γη₁`. Every step of a run was therefore
  one place early in the schedule. The increment now comes first, which is also how
  `DecayingStatic` counts and how `GeometricOptimizers.solve!` counts (it calls
  `increase_iteration_number!` before `solver_step!`) — and what upstream's
  `test/adam_optimizer_with_decay.jl` asserts GML does. Pinned by `schedule_starts_at_one` in
  `test/optimizers/optimizer_convergence_tests/adam_with_learning_rate_decay.jl`.

  It affected only a decaying step size; a fixed one is the same at every `t`.

- **A pullback test asserted nothing.** The loop in `test/arrays/triangular.jl` comparing the batched
  `mat_tensor_mul` pullback against the single-slice one was written as bare expressions rather than
  `@test`s, so it ran and discarded its results. They are `@test`s now, and they pass.

- **`solve!` was a second generic function.** GML's `solve!(::NeuralNetwork{<:PSDArch}, …)` — solve
  for the parameters directly, by SVD, rather than training for them — created a new function of that
  name rather than adding a method to the one a caller already had. It is imported from
  GeometricOptimizers now, so `using GeometricMachineLearning, GeometricOptimizers` no longer
  collides on it either.

- **The optimizer path no longer takes ten hours to compile through a function.** Inference spun in
  method-table intersection whenever `GeometricOptimizers.update!` was reached through GML's
  optimizer tree, and it produced no error — CI showed jobs running past 1 h 15 min against ~25–48
  min on `main`, and one cancelled at 6 h. A run of the repro left going to completion took
  **10 h 11 min**; the same work is ~14.5 s now.

  The cause was upstream and is fixed in [GeometricOptimizers#45][go45]: the optimizer cache and
  state structs bounded their type parameters by the `OptimizerSolution`,
  `GradientArrayOrNamedTuple` and `GlobalSectionSingleOrNamedTuple` aliases, which tied all four
  parameters to one `T` underneath nested `Vararg` unions, so every method-table intersection
  re-solved that constraint system in `subtype_unionall`. This release requires the version that
  carries the fix. **It is a user-facing bug, not only a CI one**: the workload is fast at the REPL,
  where every intermediate is concrete, and pathological for anyone who wraps training in a
  function.


- **GML precompiles on Julia 1.10 again.** `using GeometricOptimizers` was a blanket import, and
  GeometricOptimizers exports about twenty names GML defines itself (`Manifold`, `StiefelManifold`,
  `SkewSymMatrix`, `Optimizer`, `rgrad`, …). Julia 1.12's binding partitions tolerate redefining an
  imported binding; 1.10 raises `cannot assign a value to imported variable
  GeometricOptimizers.Manifold` and does not precompile at all. Replaced with `import
  GeometricOptimizers` and an explicit `using GeometricOptimizers: …` list.

- **The Riemannian gradient is applied on manifold parameters again.** `include("utils.jl")` ran at
  line 71 and `include("manifolds/abstract_manifold.jl")` at line 142, so `Manifold` in

  ```julia
  _gml_rgrad(x::Manifold, dp) = rgrad(x, dp)
  ```

  resolved to **`GeometricOptimizers.Manifold`**. GML's `StiefelManifold` does not subtype that, so
  the method never matched: the `_gml_rgrad(x, dp) = dp` fallback caught it and the raw Euclidean
  gradient was passed through unprojected. The optimizer machinery moved out of `utils.jl` into
  `src/optimizers/optimizer.jl`, included after the manifolds. This is the same type split as
  [#234](https://github.com/JuliaGNI/GeometricMachineLearning.jl/issues/234), showing up somewhere
  it silently changed results.

- **Adam's bias correction was wrong on the Euclidean path, and stopped training almost
  immediately.** The first moment coefficient was written `β/(1 - βᵗ)` where it should be
  `(β - βᵗ)/(1 - βᵗ)`. At `t = 2` that is 49.7 instead of 0.497 — a factor of 100 — and it compounds
  every step, inflating the second moment until `m₁ / (√m₂ + δ)` is indistinguishable from zero.

  Only `AdamOptimizerWithDecay` showed it. Plain `Adam` is one of the methods GeometricOptimizers
  owns, so it takes the upstream cache and update; the decaying variant is not, so it falls back to
  GML's own `_euclidean_update!`, which carried the error. On the regression test the decaying
  optimizer plateaued at 0.386 from epoch 5 while plain Adam reached 0.115. The trajectory now
  matches `main` to five significant figures at every epoch sampled.

  Found by the pre-push hook running the full suite — the first time it has ever run to this point,
  because the compile-time stall used to hang it three groups earlier.

- **The transformer tests no longer import GeometricOptimizers wholesale.** Three
  `multi_head_attention_stiefel_*` files opened with `using GeometricMachineLearning,
  GeometricOptimizers` and then used `StiefelManifold` unqualified, which is ambiguous on Julia
  1.12. `Pkg.test` puts the tested package's dependencies in the test environment, so this failed in
  CI too. It had never been seen because the compile-time stall above hung the suite in the
  reduced-order-modeling group, which runs first.

- **A docstring index that stopped being a list.** Deleting the BFGS page left
  `value_for_key(_optimizers, "Optimizer Methods")` with a single key, and that method returns a
  `String` where the multi-key one returns a `Vector{String}`. `docstring_index.md` passes the result
  straight to `@index` as `Pages`, so the Documentation and PDF builds died with
  `Cannot convert an object of type String to an object of type Vector{String}`. Wrapped in `[ ]`,
  as the one other single-entry chapter already was.

- **Four wrong assertions in the `batch.jl` doctests.** The doctests were rewritten on this branch
  to assert rather than print, and three of the assertions compared a `Tuple` against a `Vector`
  (`length.(batches) == [2, 2, 1]`, where the value is `(2, 2, 1)` — never equal in Julia), while a
  fourth expected five index pairs from a time-series `DataLoader` that yields four. They failed the
  Documentation and PDF workflows, which run `make test_docs`; `makedocs` itself has
  `doctest = false`, so nothing else would have caught them.

- **Seven unresolvable documentation cross-references.** With no `@autodocs` block anywhere, an
  `@ref` resolves only if some `@docs` entry documents that binding. `GeometricMachineLearning.𝔄`,
  `cayley`, `cayley(::StiefelLieAlgHorMatrix)`, `cayley(::StiefelManifold, ::AbstractMatrix)`,
  `Adam`, `MomentumMethod` and `update!` had none; `AdamOptimizerWithDecay` lost its `@docs` entry
  when `optimizer_methods.md` was rewritten into prose, dangling two tutorial references.

- **Duplicate BibTeX keys** `Kraus:2020:GeometricIntegrators` and `greydanus2019hamiltonian`, which
  had been failing the Documentation workflow on `main` since 2026-07-21.

- **Doctests no longer abort the test suite.** `src/data_loader/batch.jl`'s doctests hardcode
  `shuffle` output and the RNG stream changed in 1.13. The doctest testset is removed from
  `test/runtests.jl` — the docs workflow owns doctest validation, and the examples' behaviour is
  covered by structural assertions under `test/`.

- **The Hamiltonian vector field is built out-of-place.** `SymbolicNeuralNetworks.build_nn_function`
  returns an `InPlaceBatchedFunction` by default in 0.5, and its result is produced by mutation.
  `HNNLoss` wraps that function and is differentiated with `Zygote`, which raises `Mutating arrays
  is not supported`. `hamiltonian_vector_field` now passes `inplace = false`.

- **`SymbolicPullback(::HamiltonianArchitecture)` produced a gradient of the wrong loss.**
  `SymbolicNeuralNetworks.SymbolicPullback(nn, loss)` sizes the symbolic target of the loss with
  `output_dimension(nn.model)`, which for a Hamiltonian network is `1` — the scalar Hamiltonian.
  `HNNLoss` compares against the Hamiltonian *vector field*, whose dimension is that of the network
  *input*. Under SymbolicNeuralNetworks 0.3 the mismatch was hidden by `Symbolics.Arr` broadcasting
  and gave a wrong gradient; 0.5's scalar variables turn it into a `DimensionMismatch`. GML now
  builds the pullback itself with the correct dimension.

- **The symbolic vector field is a vector.** It used to be an ``n\times{}1`` matrix, so evaluating
  it on a single sample returned a matrix where `HNNLoss` compares it against a vector.

- **`test_hnn_loss_derivative` was never called.** It is defined in
  `test/hamiltonian_neural_network_tests.jl` and was never invoked, so nothing exercised the
  `Zygote` gradient of the HNN loss — the one thing that catches the in-place break above. It also
  asserted on a `.params` field that the gradient has not had since AbstractNeuralNetworks 0.6.
  Called and repaired, and joined by a test for `SymbolicPullback(::HamiltonianArchitecture)`, which
  had no coverage at all.

- **`input_dimension` and `output_dimension` are one generic function again.** They used to exist
  twice: AbstractNeuralNetworks defines and exports them on `AbstractLayer`, SymbolicNeuralNetworks
  0.3 defined its own by pirating AbstractNeuralNetworks' types, and GML imported
  SymbolicNeuralNetworks'. 0.5 stopped doing that — it `import`s AbstractNeuralNetworks' and adds
  the `Chain` methods to them — so GML imports both from AbstractNeuralNetworks now. The `Chain`
  methods still live in SymbolicNeuralNetworks and still belong upstream, which is
  [SymbolicNeuralNetworks#35](https://github.com/JuliaGNI/SymbolicNeuralNetworks.jl/issues/35).

- **The step size can be set through `train!` again.** It moved from the optimizer method onto
  `Optimizer` (see *Changed*), and `train!` kept building `Optimizer(m, nn)` without forwarding one
  — so every run silently took `_default_step_size(m)` and the documented way of choosing a learning
  rate did nothing. There is a `step_size` keyword now, defaulting to what the method asks for.

- **The three-argument `train!` always raised.** Its training method defaulted to
  `default_method(nn, data)` while the parameter is named `_data`, so `data` resolved to GML's
  exported accessor *function* of that name and the call died with a `MethodError` before it began.

- **`test/training_parameters.jl` is new and is in `runtests.jl`.** Nothing caught either of the two
  bugs above, or the `default_optimizer` one under *Removed*, because everything that touches
  `TrainingParameters` lives under `test/train!/`, which `runtests.jl` does not include. The new file
  pins the step size by asserting that `step_size = 0` leaves the loss — which `train!` recomputes
  over the whole data set after every step — identical at every step.

- **Four convergence tests seed per invocation instead of once per file.** `svd_optim.jl` and
  `sae_error_lower_than_psd_error.jl` failed on Julia 1.10 and 1.12 respectively, and neither was a
  numerical regression: given the same starting point the new optimizer stack agrees with the old to
  13 significant digits. Each file seeded once at the top and then called its helper *twice*, so the
  second call started from whatever RNG state the first happened to leave behind — and `Optimizer`
  now draws more randomness than it did. `GeometricOptimizers._similar` of a manifold parameter is
  `rand(manifold_constructor(a){T}, size(a)...)`, a fresh random point on the manifold, because
  upstream makes `Base.similar(::Manifold)` an error on the grounds that uninitialised storage is not
  a manifold point; `GradientState` allocates its `x̄` slot with it. GML's `StiefelManifold` *is*
  `GeometricOptimizers`' type now, so that method applies where on `main` the call fell through to
  `similar(a)` and GML's own `Base.similar(::StiefelManifold)`, which allocated uninitialised storage
  and drew nothing. Constructing one optimizer over two Stiefel weights draws six batches of normals
  where it drew four — the four `global_section` batches are unchanged, and each manifold parameter
  adds one random manifold point. Every draw after the first `Optimizer` construction shifted, and
  both tests were passing on a thin margin: the `svd_optim.jl` gradient run went from 2% above the
  optimum to 21%, against a 10% tolerance.

  Seeding each invocation makes the starting point independent of what ran before it. The two
  assertions clear by 23× and by 2.6–4.5%, and are now stable to 13 digits across 1.10, 1.12 and
  1.13 — 1.13 had been passing the autoencoder comparison by 0.7%, i.e. by luck. `psd_optim.jl` and
  `adam_with_learning_rate_decay.jl` have the same shape and get the same treatment; the latter's
  manifold run also goes from 32 to 128 epochs, because `AdamOptimizerWithDecay(n_epochs)` fixes
  `γ = exp(log(η₂/η₁)/n_epochs)` and a 32-epoch budget collapses the learning rate to `η₂` before
  the run has trained — the loss fell by under 2% on 1.13 and *rose* on 1.12. The unused
  `tol = .35` keyword of `sae_error_lower_than_psd_error.jl`'s `test_accuracy` is gone; the
  same-named helpers in `psd_architecture_tests.jl` and `symplectic_autoencoder_tests.jl` do use
  theirs and keep it.

- **`test/training_parameters.jl` seeds its second testset.** Its `step_size = 1e-2` half asserts
  `!all(loss_moving .== loss_moving[1])`, and the file's comment claimed the assertion needed no
  seed. That is true of the `step_size = 0` half and false of this one: `tra_ps_data` contains an
  all-zero trajectory, and a draw that takes only zero samples for all five runs gives a zero
  gradient every time and a loss array that never moves. Measured over 60 seeds it happens for one
  initialisation in sixty, on 1.10 and 1.12 alike — and it duly took out `Julia 1.12 - windows` on a
  commit that changed nothing but this file's neighbours in the CHANGELOG. Seeded at 123, where the
  loss spreads by 0.16 on all three versions.

### Added

- **`test/runtests.jl` emits seven `@info` markers**, one per testset group, so that a long job can
  be told from a hung one. The suite runs to completion, all seven markers and no failures, on
  Julia 1.13.0-rc2 — the first time it has been observed end to end. Getting there took four rounds,
  each uncovering a bug the previous one had been hiding (`_gml_rgrad` skipping the Riemannian
  projection, the transformer tests importing both modules, Adam's bias correction, the docstring
  tests' missing import): none of the four was related to the others, and none was visible until the
  one before it was cleared.
- **Generated-artifact patterns in `.gitignore`**, including `docs/src/tutorials/mnist/*.pdf`. The
  existing rules covered the `.aux` and `.log` siblings but not the compiled PDFs.

### Dependencies

- `GeometricOptimizers` added; the `[sources]` entry that pointed at its `main` branch is gone now
  that it is registered, which also makes GML registrable again. The bound is
  `GeometricOptimizers = "0.2.1"` — a floor rather than tidiness, since `"0.2"` lets the resolver
  pick 0.2.0 and silently reinstate the ten-hour compile below, which presents as a job that
  outlasts its timeout rather than one that fails.
- `GeometricIntegrators = "0.18.2"`. Until it was registered, GeometricOptimizers' `SimpleSolvers =
  "0.12"` and `GeometricIntegrators 0.18.1`'s `"0.11"` had no overlap, and since
  `GeometricIntegrators` is in both the test target and `docs/Project.toml`, *every* job died at
  resolution in about 40 seconds.
- `SimpleSolvers` and `ParameterHandling` arrive through GeometricOptimizers but are not referenced
  under `src/`, `ext/` or `test/`, so they get no `[compat]` entries of their own.
- **`SymbolicNeuralNetworks = "0.5"`** (was `"0.3"`). 0.5 is a refactor of the whole package; what
  GML relies on is that `_get_params` and `_get_contents` are gone — they were never about
  symbolics, they clean up what `Zygote` returns, and GML now defines the three methods it uses next
  to `_processing` in `src/pullbacks/zygote_pullback.jl` — and that generated functions are in-place
  by default (see *Fixed*). 0.3 is dropped rather than kept alongside: the two APIs differ in the
  type of `nn.input` as well, so a single source tree cannot serve both, and CI would only ever
  exercise whichever the resolver picks.
- **`AbstractNeuralNetworks = "0.6.4"`** (was `"0.5, 0.6"`). SymbolicNeuralNetworks 0.5 requires
  `"0.6.4"`, so `0.5` could never resolve alongside it.
- **Four dependencies dropped as unused**: `BandedMatrices` (no `BandedMatrix`, no `bandwidth`),
  `SparseArrays` (no occurrence at all — the only matches for `sparse` are the word in two
  docstrings), `StatsBase`, and `ZygoteRules` (no `@adjoint`, no `@nograd`). `BandedMatrices` also
  had a module-level `using` that nothing needed.

  `Distances` looked equally dead and is **not**: `sqeuclidean` is the default distance of every
  `TrainingMethod` in `src/training_method/`, reached through the module-level `using` rather than a
  qualified call. It stays, with a comment saying why, and the test suite is what caught it —
  `test/data/test_batch.jl` failed with `UndefVarError: sqeuclidean` when it went.
- **`Printf`, `ChainRulesTestUtils` and `SafeTestsets` move from `[deps]` to `[extras]`.** All three
  are test-only; the last two were already duplicated in `[extras]`. `Printf` joins the test target
  because `test/custom_ad_rules/kernel_pullbacks.jl` uses it and *is* in `runtests.jl`.
- **`Aqua` and `RungeKutta` dropped from `[extras]`** — they appear nowhere in the repository and
  were in no target — along with `GeometricEquations` and `Random`, which are already in `[deps]`.
  `Documenter` leaves the test target: there is no `doctest` or `DocMeta` anywhere under `test/`, and
  the documentation workflow owns doctest validation.
- **`GLMakie` and `Plots` dropped from `docs/Project.toml`**; `Plots`, `Functors`, `Parameters` and
  `ProfileView` from `scripts/Project.toml`, which also gains the ten packages its own scripts use
  without declaring (`StatsBase`, `Lux`, `ProgressMeter`, `Distances`, `KernelAbstractions`,
  `NLsolve`, `BenchmarkTools`, `OffsetArrays`, `SafeTestsets`, `Test`). Several scripts could not run
  in that environment at all.

## [0.4.8] — 2026-07-07

- HDF5 becomes a weak dependency with an `HDF5Ext` extension, and saving and loading is extended to
  GML's special array types (`SkewSymMatrix`, `SymmetricMatrix`, the triangular and
  Lie-algebra-horizontal types). The tutorials move off JLD2 for parameter storage.
- The symplectic autoencoder gains a highly nonlinear decoder.

## [0.4.7] — 2026-04-21

Dependency updates, a corrected proof for the volume-preserving transformer, and documentation
reference fixes.

## [0.4.6] — 2025-12-10

Typo fix in the symplectic attention documentation.

## [0.4.5] — 2025-07-09

`GeometricIntegrators` is removed as a hard dependency, remaining only as a test and documentation
dependency.

## [0.4.4] — 2025-06-05

Dependency compatibility updates.

## [0.4.3] — 2025-06-04

`FeedForwardLoss` is imported from `AbstractNeuralNetworks` rather than defined here.

## [0.4.2] — 2025-05-14

Symbolic and Hamiltonian neural network work, via `SymbolicNeuralNetworks`.

**Breaking.** `HamiltonianNeuralNetwork` and `tstep` stopped being exported somewhere in the 0.4.x
series; this is the release whose changes concern them. Semantic versioning would have called for a
minor bump.

## [0.4.1] — 2025-02-19

The symplectic transformer architecture, dark-mode figure handling and a simplified documentation
workflow.

## [0.4.0] — 2025-02-14

**Breaking.** These names stopped being exported: `Classification`, `HNNProblem`, `LNNProblem`,
`NeuralNetMethod`, `RegularTransformerIntegrator`, `SympNetMethod`, `SymplecticPotential`,
`accuracy`, `integrate`, `integrate_step!` and `method`. Some were deleted outright; others
(`accuracy`, `integrate`) survive as internals, so code reaching them through the export broke while
`GeometricMachineLearning.accuracy` still works.

- `GeometricIntegrators` and `Documenter` leave `[deps]`.
- The linear symplectic transformer and the standard transformer integrator are added.
- An abstract pullback interface; the loss gradient becomes an optional input argument.
- Several `if` chains are replaced by dispatch.
- Documentation is substantially reworked (arrays, manifolds, optimizers).

## [0.3.0] — 2024-05-07

**Breaking.** These names stopped being exported: `Attention`, `Iterate_Sympnet`,
`ReducedSystem`, `compute_projection_error`, `compute_reduction_error`, `nn`,
`perform_integration_full`, `perform_integration_reduced` and
`reduced_vector_field_from_full_explicit_vector_field`.

- Volume-preserving feedforward networks and the volume-preserving transformer.
- Neural network integrators, the transformer integrator, PSD, the symplectic autoencoder and
  ResNet as first-class architectures.
- Adam with learning-rate decay.
- Neural network loss types, replacing the earlier loss routines.
- Adjusted to a new `AbstractNeuralNetworks` interface.

## [0.2.0] — 2024-01-12

- Recurrent and LSTM architectures, and the transformer neural network.
- The BFGS optimizer.
- SympNet layers are unified; retractions are simplified.
- Custom neural network types are removed in favour of `AbstractNeuralNetworks`, and several
  dependencies are dropped.
- MNIST and symplectic-autoencoder scripts; substantially expanded documentation and test coverage.

## [0.1.0] — 2023-08-15

First release: manifold types (`StiefelManifold`, `GrassmannManifold`), the structured array types
(`SkewSymMatrix`, `SymmetricMatrix`, the triangular and Lie-algebra-horizontal families), SympNets,
manifold layers, multi-head attention, the data loader, and Riemannian optimizers with geodesic and
Cayley retractions.
