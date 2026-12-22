using Aqua
using GeometricMachineLearning
using Test

# Aqua's package-level checks. Seven of the eight `Aqua.test_all` enables by default run; `ambiguities`
# is switched off by name, and the reason is below rather than in the changelog alone.
#
# `Aqua.test_all` wraps each of its checks in a `@testset` of its own and adds no enclosing one, and
# a testset with no parent finalises as soon as it closes -- so called bare, the first failing check
# throws a `TestSetException` and the rest never run. On the suite path the test set in which
# ParallelTestRunner runs this file is that parent. The `@testset` below is that parent when this
# file is run on its own, and it is also what lets the count at the end be a further assertion
# rather than a top-level `@test` that aborts the file the moment it fails.
#
# `piracies` runs through `test_all` with `treat_as_own = [Batch]`, the one type this package
# re-exports from `ReducedComplexityModeling` that its deliberate methods on another package's
# function need. Two methods are reported without the list, and each names a `Batch`: this
# package's `train!` on a network (`src/data_loader/train.jl:34-35`) and the keyword wrapper Julia
# derives from that method. Both are deliberate -- the training loop is this package's, and the
# other package owns the loader and the generic -- so naming `Batch` as this package's own keeps
# Aqua's check on and passing rather than switching it off. An architecture and a batch with no
# default loss are reported by `default_loss`, this package's own function, and not by a
# `NetworkLoss` method that names only foreign types.
#
# `Batch` alone is the whole list. `train!` also names `DataLoader`, but in a `Union` with
# `ParametricDataLoader`, which the list does not hold, so `DataLoader` in the list exempts no
# method and hides a real piracy: a `Base.zero(::DataLoader)` fails this file under `[Batch]` and
# passes under `[DataLoader, Batch]`. The check stays blind to a signature that names only
# `Batch`, and to a symbol type parameter, which Aqua reads as a type of the package's own:
# `Batch{:Transformer}` is such a parameter, so the method of `integrate` on that batch is gated in
# `test/data_loader/batch.jl` instead. A piracy of any other foreign function, and a further method
# of `train!` or `NetworkLoss` that names neither `Batch` nor a type of this package, still fails
# here.
#
# `ambiguities` stays off, and the assertion below replaces it. Aqua's check runs in a process of its
# own and asks about whatever that process loaded, so its count moves with the versions of the
# packages a run loads, and with *which* of them a given process had loaded. `detect_ambiguities` on
# this package, in this process, asks only about the methods it defines, and its count is zero. The
# switch stays off rather than becoming a gate on an upstream count that no line of this package
# controls.
@testset "Aqua" begin
    Aqua.test_all(GeometricMachineLearning; ambiguities = false,
        piracies = (treat_as_own = [Batch],))

    @test isempty(Test.detect_ambiguities(GeometricMachineLearning; recursive = true))
end
