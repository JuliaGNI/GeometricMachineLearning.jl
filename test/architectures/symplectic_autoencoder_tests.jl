using GeometricMachineLearning
using GeometricMachineLearning: ForwardDiff, NetworkParameters
using Test
using Zygote: jacobian
import Random

include("../helpers/poisson.jl")
include("../helpers/eltypes.jl")

Random.seed!(123)

function test_accuracy(::Type{T}, N::Integer, n::Integer; tol::Real = 0.35,
        n_epochs::Integer = 100) where {T}
    dl = DataLoader(rand(T, N, 10 * N); autoencoder = true)

    sae_nn = NeuralNetwork(SymplecticAutoencoder(N, n), T)

    o = TrainingOptimizer(sae_nn.params; algorithm = Adam())
    sae_error = train!(sae_nn, o, dl, Batch(10), n_epochs; show_progress = false)[end]

    @test eltype(sae_error) === T
    @test sae_error < tol
end

function test_encoder_and_decoder(::Type{T}, N::Integer, n::Integer) where {T}
    sae_nn = NeuralNetwork(SymplecticAutoencoder(N, n), T)
    sae_encoder = encoder(sae_nn)
    sae_decoder = decoder(sae_nn)

    test_vec = rand(T, N)
    test_mat = rand(T, N, N)

    @test eltype(sae_nn(test_vec)) === T
    @test sae_nn(test_vec) ≈ sae_decoder(sae_encoder(test_vec))
    @test sae_nn(test_mat) ≈ sae_decoder(sae_encoder(test_mat))
end

function test_symplecticity(::Type{T}, N::Integer, n::Integer) where {T}
    sae_nn = NeuralNetwork(SymplecticAutoencoder(N, n), T)
    sae_decoder = decoder(sae_nn)
    test_vector = rand(T, n)

    # this matrix should be symplectic
    sympl_mat = jacobian(vec -> sae_decoder(vec), test_vector)[1]
    @test eltype(sympl_mat) === T
    @test eltype(sympl_mat' * poisson_matrix(N, T) * sympl_mat) === T
    @test poisson_matrix(n, T) ≈ sympl_mat' * poisson_matrix(N, T) * sympl_mat

    # test if it's still symplectic after training
    dl = DataLoader(rand(T, N, 10 * N); autoencoder = true)
    o = TrainingOptimizer(sae_nn.params; algorithm = Adam())
    train!(sae_nn, o, dl, Batch(10), 10; show_progress = false)
    sympl_mat = jacobian(vec -> sae_decoder(vec), test_vector)[1]
    @test poisson_matrix(n, T) ≈ sympl_mat' * poisson_matrix(N, T) * sympl_mat
end

function test_decoder_output_layers(::Type{T}, N::Integer, n::Integer,
        n_output_layers::Integer) where {T}
    sae_nn = NeuralNetwork(
        SymplecticAutoencoder(N, n; n_decoder_output_layers = n_output_layers), T)
    sae_encoder = encoder(sae_nn)
    sae_decoder = decoder(sae_nn)

    # composition still works
    test_vec = rand(T, N)
    test_mat = rand(T, N, N)
    @test eltype(sae_nn(test_vec)) === T
    @test sae_nn(test_vec) ≈ sae_decoder(sae_encoder(test_vec))
    @test sae_nn(test_mat) ≈ sae_decoder(sae_encoder(test_mat))

    # decoder has exactly n_output_layers more layers than the baseline (n_output_layers = 0) decoder
    baseline_nn = NeuralNetwork(SymplecticAutoencoder(N, n; n_decoder_output_layers = 0), T)
    baseline_decoder = decoder(baseline_nn)
    @test length(sae_decoder.model.layers) ==
          length(baseline_decoder.model.layers) + n_output_layers

    # symplecticity still holds
    test_vector = rand(T, n)
    sympl_mat = jacobian(vec -> sae_decoder(vec), test_vector)[1]
    @test poisson_matrix(n, T) ≈ sympl_mat' * poisson_matrix(N, T) * sympl_mat
end

function all_tests(::Type{T}, N::Integer, n::Integer; kwargs...) where {T}
    test_accuracy(T, N, n; kwargs...)
    test_encoder_and_decoder(T, N, n; kwargs...)
    test_symplecticity(T, N, n)
end

for T in REAL_ELTYPES
    all_tests(T, 10, 6)
    all_tests(T, 20, 10)

    # test the nonlinear decoder output layers
    test_decoder_output_layers(T, 10, 6, 1)
    test_decoder_output_layers(T, 10, 6, 2)
    test_decoder_output_layers(T, 20, 10, 3)
end

@testset "block counts at the edges" begin
    # One block builds; no block, or a spacing that rounds to zero, is refused
    @test NeuralNetwork(SymplecticAutoencoder(8, 4; n_encoder_blocks = 1), Float64) isa
          NeuralNetwork
    re = r"^(?:ArgumentError: )?n_blocks \(4\) must be at most 3 for full_dim \(8\) and reduced_dim \(4\)\.$"
    @test_throws re NeuralNetwork(SymplecticAutoencoder(8, 4; n_decoder_blocks = 4), Float64)
    re0 = r"^(?:ArgumentError: )?n_blocks \(0\) must be at least 1\.$"
    @test_throws re0 NeuralNetwork(SymplecticAutoencoder(8, 4; n_decoder_blocks = 0), Float64)
end

# The claims of Formal's registry on the architectures, in exact arithmetic: the decoder of a
# `SymplecticAutoencoder(6, 4)` is a symplectic immersion and its encoder a Poisson submersion.
# The network is the encoder `GradientLayerQ(6)`, `PSDLayer(6, 4)` and the decoder
# `GradientLayerQ(4)`, `PSDLayer(4, 6)`, with a polynomial activation and parameters in
# `Rational{BigInt}`. Formal's architectures take cotangent lifts with `ΦᵀΦ = I`; a PSD weight
# `[1 1; 0 1; 0 0]` violates it.
const CLAIM_Q = Rational{BigInt}
const CLAIM_Φ = CLAIM_Q[3//5 0; 4//5 0; 0 1]
const CLAIM_Φ_NOT_ORTHONORMAL = CLAIM_Q[1 1; 0 1; 0 0]

function claim_autoencoder(Φ_encoder, Φ_decoder)
    arch = SymplecticAutoencoder(6, 4; n_encoder_layers = 1, n_encoder_blocks = 1,
        n_decoder_layers = 1, n_decoder_blocks = 1, sympnet_upscale = 1,
        activation = x -> x^3 / 3)
    nn = NeuralNetwork(arch, Float64)
    ps = (
        L1 = (weight = CLAIM_Q[1 2 0; 0 1 -1; 1 0 1], bias = CLAIM_Q[1, 0, -1] / 2,
            scale = CLAIM_Q[1, -1, 2] / 3),
        L2 = (weight = Φ_encoder,),
        L3 = (weight = CLAIM_Q[1 2; -1 1],
            bias = CLAIM_Q[1, -1] / 2, scale = CLAIM_Q[2, 1] / 3),
        L4 = (weight = Φ_decoder,))
    NeuralNetwork(arch, nn.model, NetworkParameters(ps), nn.backend)
end

@testset "claim:sae:decoder-symplectic-immersion" begin
    J₂, J₃ = poisson_matrix(4, CLAIM_Q), poisson_matrix(6, CLAIM_Q)
    for z in (CLAIM_Q[1, -2, 1 // 2, 3] / 5, CLAIM_Q[2, 0, -1, 1] / 3)
        B = ForwardDiff.jacobian(decoder(claim_autoencoder(CLAIM_Φ, CLAIM_Φ)), z)
        @test B' * J₃ * B == J₂
        B = ForwardDiff.jacobian(
            decoder(claim_autoencoder(CLAIM_Φ, CLAIM_Φ_NOT_ORTHONORMAL)), z)
        @test B' * J₃ * B != J₂
    end
end

@testset "claim:sae:encoder-poisson-submersion" begin
    J₂, J₃ = poisson_matrix(4, CLAIM_Q), poisson_matrix(6, CLAIM_Q)
    for x in (CLAIM_Q[1, 2, -1, 0, 1, 3] / 4, CLAIM_Q[-1, 1, 2, 3, 0, 1] / 5)
        E = ForwardDiff.jacobian(encoder(claim_autoencoder(CLAIM_Φ, CLAIM_Φ)), x)
        @test E * J₃ * E' == J₂
        E = ForwardDiff.jacobian(
            encoder(claim_autoencoder(CLAIM_Φ_NOT_ORTHONORMAL, CLAIM_Φ)), x)
        @test E * J₃ * E' != J₂
    end
end
