using GeometricMachineLearning
using GeometricMachineLearning: ForwardDiff, params
using GeometricOptimizers: optimization_step!
using LinearAlgebra: I
using Test
using KernelAbstractions
import Random, Zygote

include("../helpers/eltypes.jl")
include("../helpers/poisson.jl")

Random.seed!(1234)

function test_gradient_layer_application(T, M, N, batch_size = 10)
    dummy_model = Chain(GradientLayerQ(M, N, tanh))
    ps = params(NeuralNetwork(dummy_model, CPU(), T))

    x = rand(T, M)
    x_applied = dummy_model(x, ps)
    @test typeof(x_applied) == typeof(x)
    @test size(x_applied) == size(x)

    X = rand(T, M, batch_size)
    X_applied = dummy_model(X, ps)
    @test typeof(X_applied) == typeof(X)
    @test size(X_applied) == size(X)
end

function test_gradient_layer_derivative_and_update(T, M, N, batch_size = 10)
    dummy_model = Chain(GradientLayerP(M, N, tanh), GradientLayerQ(M, N, tanh))
    ps = params(NeuralNetwork(dummy_model, CPU(), T))
    o = TrainingOptimizer(ps; algorithm = Adam(; β₁ = 0.9, β₂ = 0.999, δ = 3e-7),
        linesearch = T(0.1))

    # test for vector
    x = rand(T, M)
    gs = Zygote.gradient(ps -> sum(dummy_model(x, ps)), ps)[1]
    optimization_step!(ps, o, gs)

    # test for matrix
    X = rand(T, M, batch_size)
    gs = Zygote.gradient(ps -> sum(dummy_model(X, ps)), ps)[1]
    optimization_step!(ps, o, gs)
end

types = REAL_ELTYPES
for T in types
    for M in 4:2:10
        for N in M:2:(2 * M)
            test_gradient_layer_application(T, M, N)
            test_gradient_layer_derivative_and_update(T, M, N)
        end
    end
end

# The claims of Formal's registry on the gradient layers, in exact arithmetic: for a
# differentiable activation, the Jacobian of `GradientLayerQ` (Formal's `upperGradLayer`) and of
# `GradientLayerP` (`lowerGradLayer`) is symplectic. The activations are polynomials, so the layer
# and its `ForwardDiff` Jacobian stay in `Rational{BigInt}`. Differentiability is the claims' only
# hypothesis, so no case fails them: each checks two weights, with and without a bias, and two
# activations, and that the Jacobian is not the identity.
const CLAIM_Q = Rational{BigInt}
const CLAIM_ACTIVATIONS = (x -> x^3 / 3, x -> x^2 - x)
const CLAIM_GRADIENT_PARAMETERS = (
    (weight = CLAIM_Q[1 2; 0 1; 3 -1],
        bias = CLAIM_Q[1, -1, 2] / 2, scale = CLAIM_Q[1, 2, -1]),
    (weight = CLAIM_Q[2 -1; 1 1; 0 3],
        bias = zeros(CLAIM_Q, 3), scale = CLAIM_Q[-1, 1, 1] / 2))

function claim_gradient_layer_jacobians(layer_type)
    z = CLAIM_Q[1, 2, -1, 3] / 3
    [ForwardDiff.jacobian(x -> layer_type(4, 6, σ)(x, ps), z)
     for σ in CLAIM_ACTIVATIONS, ps in CLAIM_GRADIENT_PARAMETERS]
end

@testset "claim:sae:upper-gradient-layer-symplectic" begin
    J₂ = poisson_matrix(4, CLAIM_Q)
    for D in claim_gradient_layer_jacobians(GradientLayerQ)
        @test D' * J₂ * D == J₂
        @test D != I
        @test D[3:4, 1:2] == zeros(CLAIM_Q, 2, 2)
    end
end

@testset "claim:sae:lower-gradient-layer-symplectic" begin
    J₂ = poisson_matrix(4, CLAIM_Q)
    for D in claim_gradient_layer_jacobians(GradientLayerP)
        @test D' * J₂ * D == J₂
        @test D != I
        @test D[1:2, 3:4] == zeros(CLAIM_Q, 2, 2)
    end
end
