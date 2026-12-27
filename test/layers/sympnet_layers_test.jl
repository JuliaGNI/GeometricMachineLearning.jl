using GeometricMachineLearning, Test
using GeometricOptimizers: SymmetricMatrix
using LinearAlgebra: I
import Random

include("../helpers/eltypes.jl")
include("../helpers/poisson.jl")

Random.seed!(1234)

"""
This test checks if the sympnets handle tensors the right way.
"""
function sympnet_tests(::Type{T}, N, N2 = 2*N, second_dim = 10, third_dim = 10) where {T}
    model₁ = Chain(LinearLayerQ(N), LinearLayerP(N))
    model₂ = Chain(ActivationLayerQ(N, tanh), ActivationLayerP(N, tanh))
    model₃ = Chain(GradientLayerQ(N, N2, tanh), GradientLayerP(N, N2, tanh))
    ps₁ = NeuralNetwork(model₁, CPU(), T).params
    ps₂ = NeuralNetwork(model₂, CPU(), T).params
    ps₃ = NeuralNetwork(model₃, CPU(), T).params

    # evaluate functions 
    x_vec = rand(T, N)
    x_mat = rand(T, N, second_dim)
    x_ten = rand(T, N, second_dim, third_dim)
    model₁(x_vec, ps₁)
    model₁(x_mat, ps₁)
    model₁(x_ten, ps₁)
    model₂(x_vec, ps₂)
    model₂(x_mat, ps₂)
    model₂(x_ten, ps₂)
    model₃(x_vec, ps₃)
    model₃(x_mat, ps₃)
    model₃(x_ten, ps₃)

    @test eltype(model₁(x_ten, ps₁)) === T
    @test eltype(model₂(x_ten, ps₂)) === T
    @test eltype(model₃(x_ten, ps₃)) === T

    @test isapprox(model₁(x_ten[:, :, 1], ps₁), model₁(x_ten, ps₁)[:, :, 1])
    @test isapprox(model₂(x_ten[:, :, 1], ps₂), model₂(x_ten, ps₂)[:, :, 1])
    @test isapprox(model₃(x_ten[:, :, 1], ps₃), model₃(x_ten, ps₃)[:, :, 1])
end

for T in REAL_ELTYPES
    sympnet_tests(T, 10)
end

# The claims of Formal's registry on the linear layers, in exact arithmetic: for a symmetric
# weight `S`, the matrix `[I S; O I]` of `LinearLayerQ` (Formal's `upperShear`) and the matrix
# `[I O; S I]` of `LinearLayerP` (`lowerShear`) are symplectic. A layer is linear, so its value at
# the identity is its matrix. The symmetry of the weight is the claims' only hypothesis: a layer
# given a dense weight that is not symmetric fails them. `SymmetricMatrix`'s CPU kernels require
# an `isbits` element type, so the testsets use `Rational{Int}` and the packed-vector constructor
# `SymmetricMatrix(S, n)` that `initialparameters` calls.
const CLAIM_Q = Rational{Int}
const CLAIM_SYMMETRIC_PACKED = SymmetricMatrix(CLAIM_Q[2, 1, -3] // 4, 2)
const CLAIM_SYMMETRIC = CLAIM_Q[2 1; 1 -3] // 4
const CLAIM_NOT_SYMMETRIC = CLAIM_Q[2 1; 5 -3] // 4

claim_layer_matrix(l, S) = l(Matrix{CLAIM_Q}(I, 4, 4), (weight = S,))

@testset "claim:sae:upper-linear-layer-symplectic" begin
    J₂ = poisson_matrix(4, CLAIM_Q)
    for S in (CLAIM_SYMMETRIC_PACKED, CLAIM_SYMMETRIC)
        D = claim_layer_matrix(LinearLayerQ(4), S)
        @test D == [I CLAIM_SYMMETRIC; zeros(CLAIM_Q, 2, 2) I]
        @test D' * J₂ * D == J₂
    end
    D = claim_layer_matrix(LinearLayerQ(4), CLAIM_NOT_SYMMETRIC)
    @test D' * J₂ * D != J₂
end

@testset "claim:sae:lower-linear-layer-symplectic" begin
    J₂ = poisson_matrix(4, CLAIM_Q)
    for S in (CLAIM_SYMMETRIC_PACKED, CLAIM_SYMMETRIC)
        D = claim_layer_matrix(LinearLayerP(4), S)
        @test D == [I zeros(CLAIM_Q, 2, 2); CLAIM_SYMMETRIC I]
        @test D' * J₂ * D == J₂
    end
    D = claim_layer_matrix(LinearLayerP(4), CLAIM_NOT_SYMMETRIC)
    @test D' * J₂ * D != J₂
end
