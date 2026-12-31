- **The tests in the `metal` group run with scalar indexing off.** The entries for
  `test/devices/metal.jl` and `test/devices/metal_losses.jl` said so, but `allowscalar(false)`
  applies only to `MtlArray`s in private storage, and Metal.jl allocates in shared storage by
  default, which the host can always index. `test/Project.toml` now sets Metal's `default_storage`
  preference to `"private"`, which also covers the arrays that the package allocates through
  `KernelAbstractions.allocate`. A new testset in `test/devices/metal.jl` checks that both kinds of
  array are in private storage and that a scalar index throws.
