# Both `compute_output_of_mha` methods build the head outputs as a tuple and concatenate it in one
# call. An inference regression in either method returns the right numbers, and the `Any` propagates
# out through the functor into everything downstream, so this file pins the inference of both
# methods, at 4 heads and at 32: a `map` over a tuple of more than 31 heads no longer infers.
# `test/architectures/forward_inference.jl` pins the forward pass of each architecture.
#
# What a process inferred before can hide a regression here: an earlier test file in the same worker
# can make a call infer that does not infer in a fresh process. Run this file alone to check it.

using GeometricMachineLearning
using Test
import Random, KernelAbstractions

include("../helpers/eltypes.jl")

GML = GeometricMachineLearning

Random.seed!(1234)

mha_parameters(d, T) = GML.params(NeuralNetwork(
    Chain(d), KernelAbstractions.CPU(), T))[1]

@testset "compute_output_of_mha infers concretely, $n_heads heads, Stiefel = $Stiefel, $T" for n_heads in (
        4, 32),
    Stiefel in (false, true),
    T in REAL_ELTYPES
    dim, seq_length, n_data = 2n_heads, 6, 3
    d = MultiHeadAttention(dim, n_heads; Stiefel = Stiefel)
    ps = mha_parameters(d, T)

    x_matrix = rand(T, dim, seq_length)
    x_tensor = rand(T, dim, seq_length, n_data)

    @test (@inferred GML.compute_output_of_mha(d, x_matrix, ps)) isa Matrix{T}
    @test (@inferred GML.compute_output_of_mha(d, x_tensor, ps)) isa Array{T, 3}
    @test eltype(GML.compute_output_of_mha(d, x_matrix, ps)) === T

    # The functor is what the rest of the network calls, so it is the type that actually propagates.
    @test (@inferred d(x_matrix, ps)) isa Matrix{T}
    @test (@inferred d(x_tensor, ps)) isa Array{T, 3}
end

@testset "compute_output_of_mha rejects mismatched parameter head counts" begin
    d2 = MultiHeadAttention(8, 2)
    d4 = MultiHeadAttention(8, 4)
    ps2 = mha_parameters(d2, Float64)
    ps4 = mha_parameters(d4, Float64)
    x_matrix = ones(Float64, 8, 3)
    x_tensor = ones(Float64, 8, 3, 2)
    re = r"^AssertionError: length\(ps\.PQ\) == d\.n_heads$"

    for (d, ps) in ((d4, ps2), (d2, ps4)), x in (x_matrix, x_tensor)

        @test_throws re GML.compute_output_of_mha(d, x, ps)
        @test_throws re d(x, ps)
    end
end
