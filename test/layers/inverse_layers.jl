using GeometricMachineLearning
using GeometricMachineLearning: ForwardDiff, output_dimension, params
using KernelAbstractions
using LinearAlgebra
using Test
import Random

include("../helpers/eltypes.jl")
include("../helpers/poisson.jl")

Random.seed!(1234)

@testset "inverse_layer mapping and wrapper types" begin
    gl_q = GradientLayerQ(6, 12, tanh)
    gl_p = GradientLayerP(6, 12, tanh)
    igl_q = inverse_layer(gl_q)
    igl_p = inverse_layer(gl_p)

    @test igl_q isa InverseGradientLayerQ{6, 6, typeof(tanh)}
    @test igl_p isa InverseGradientLayerP{6, 6, typeof(tanh)}
    @test igl_q.second_dim == igl_p.second_dim == 12
    @test igl_q === InverseGradientLayerQ(6, 12, tanh)
    @test igl_p === InverseGradientLayerP(6, 12, tanh)
    @test inverse_layer(igl_q) === gl_q
    @test inverse_layer(igl_p) === gl_p
    @test hash(inverse_layer(igl_q)) == hash(gl_q)
    @test output_dimension(igl_q) == output_dimension(inverse_layer(igl_q)) == 6
    @test inverse_layer(GradientLayerQ) === InverseGradientLayerQ
    @test inverse_layer(InverseGradientLayerQ) === GradientLayerQ
    @test inverse_layer(GradientLayerP) === InverseGradientLayerP
    @test inverse_layer(InverseGradientLayerP) === GradientLayerP
    @test inverse_layer(GradientLayerQ{6, 6}) === InverseGradientLayerQ{6, 6}
    @test inverse_layer(InverseGradientLayerQ{6, 6}) === GradientLayerQ{6, 6}
    @test inverse_layer(GradientLayerP{6, 6}) === InverseGradientLayerP{6, 6}
    @test inverse_layer(InverseGradientLayerP{6, 6}) === GradientLayerP{6, 6}
    @test inverse_layer(typeof(gl_q)) === typeof(igl_q)
    @test inverse_layer(typeof(igl_p)) === typeof(gl_p)

    sa_q = SymplecticAttentionQ(6)
    sa_p = SymplecticAttentionP(6)
    isa_q = inverse_layer(sa_q)
    isa_p = inverse_layer(sa_p)

    @test isa_q isa InverseSymplecticAttentionQ{6, 6}
    @test isa_p isa InverseSymplecticAttentionP{6, 6}
    @test isa_q === InverseSymplecticAttentionQ(6)
    @test isa_p === InverseSymplecticAttentionP(6)
    @test inverse_layer(isa_q) === sa_q
    @test inverse_layer(isa_p) === sa_p
    @test inverse_layer(SymplecticAttentionQ) === InverseSymplecticAttentionQ
    @test inverse_layer(InverseSymplecticAttentionQ) === SymplecticAttentionQ
    @test inverse_layer(SymplecticAttentionP) === InverseSymplecticAttentionP
    @test inverse_layer(InverseSymplecticAttentionP) === SymplecticAttentionP
    @test inverse_layer(SymplecticAttentionQ{6, 6}) === InverseSymplecticAttentionQ{6, 6}
    @test inverse_layer(InverseSymplecticAttentionQ{6, 6}) === SymplecticAttentionQ{6, 6}
    @test inverse_layer(SymplecticAttentionP{6, 6}) === InverseSymplecticAttentionP{6, 6}
    @test inverse_layer(InverseSymplecticAttentionP{6, 6}) === SymplecticAttentionP{6, 6}

    psd = PSDLayer{4, 10}()
    tpsd = inverse_layer(psd)
    @test tpsd === TransposePSDLayer{10, 4}()
    @test tpsd === TransposePSDLayer(10, 4)
    @test inverse_layer(tpsd) === psd
    @test inverse_layer(PSDLayer{4, 10}) === TransposePSDLayer{10, 4}
    @test inverse_layer(TransposePSDLayer{10, 4}) === PSDLayer{4, 10}
end

@testset "TransposePSDLayer input validation" begin
    r1 = r"^(?:ArgumentError: )?TransposePSDLayer dimensions \(3, 4\) must be positive even integers\.$"
    r2 = r"^(?:ArgumentError: )?TransposePSDLayer dimensions \(4, 5\) must be positive even integers\.$"
    r3 = r"^(?:ArgumentError: )?TransposePSDLayer dimensions \(0, 4\) must be positive even integers\.$"
    r4 = r"^(?:ArgumentError: )?TransposePSDLayer dimensions \(-2, 4\) must be positive even integers\.$"
    r5 = r"^(?:ArgumentError: )?TransposePSDLayer dimensions \(4, 0\) must be positive even integers\.$"
    r6 = r"^(?:ArgumentError: )?TransposePSDLayer dimensions \(:?a, 4\) must be integers\.$"
    @test_throws r1 TransposePSDLayer(3, 4)
    @test_throws r2 TransposePSDLayer(4, 5)
    @test_throws r3 TransposePSDLayer(0, 4)
    @test_throws r4 TransposePSDLayer(-2, 4)
    @test_throws r5 TransposePSDLayer{4, 0}()
    @test_throws r6 TransposePSDLayer{:a, 4}()
end

@testset "exact layerwise inversion ($T)" for T in REAL_ELTYPES
    layers = (
        GradientLayerQ(6, 12, tanh),
        GradientLayerP(6, 12, tanh),
        SymplecticAttentionQ(6),
        SymplecticAttentionP(6),
        SymplecticAttentionQ(6; symmetric = false),
        SymplecticAttentionP(6; symmetric = false),
        SymplecticAttentionQ(6; activation = VectorSoftmax()),
        SymplecticAttentionP(6; activation = VectorSoftmax()),
        SymplecticAttentionQ(6; symmetric = false, activation = VectorSoftmax()),
        SymplecticAttentionP(6; symmetric = false, activation = VectorSoftmax()))
    zv = randn(T, 6)
    zm = randn(T, 6, 3)
    zt = randn(T, 6, 3, 2)
    nt_v = (q = zv[1:3], p = zv[4:6])
    nt_m = (q = zm[1:3, :], p = zm[4:6, :])
    nt_t = (q = zt[1:3, :, :], p = zt[4:6, :, :])

    for l in layers
        l_inv = inverse_layer(l)
        ps = params(NeuralNetwork(Chain(l), CPU(), T)).L1
        ps_inv = params(NeuralNetwork(Chain(l_inv), CPU(), T)).L1
        @test parameterlength(l_inv) == parameterlength(l)
        @test keys(ps_inv) == keys(ps)

        for z in (zv, zm, zt)
            z_fwd = @inferred l(z, ps)
            z_rec1 = @inferred l_inv(z_fwd, ps)
            z_rec2 = @inferred l(l_inv(z, ps), ps)
            @test eltype(z_fwd) === T
            @test eltype(z_rec1) === T
            @test eltype(z_rec2) === T
            @test !(z_fwd ≈ z)
            @test norm(z_rec1 - z) <= 10 * eps(T) * max(one(T), norm(z))
            @test norm(z_rec2 - z) <= 10 * eps(T) * max(one(T), norm(z))
        end

        for nt in (nt_v, nt_m, nt_t)
            nt_fwd = @inferred l(nt, ps)
            nt_rec1 = @inferred l_inv(nt_fwd, ps)
            nt_rec2 = @inferred l(l_inv(nt, ps), ps)
            @test eltype(nt_fwd.q) === T && eltype(nt_fwd.p) === T
            @test eltype(nt_rec1.q) === T && eltype(nt_rec1.p) === T
            @test eltype(nt_rec2.q) === T && eltype(nt_rec2.p) === T
            @test norm(nt_rec1.q - nt.q) <= 10 * eps(T) * max(one(T), norm(nt.q))
            @test norm(nt_rec1.p - nt.p) <= 10 * eps(T) * max(one(T), norm(nt.p))
            @test norm(nt_rec2.q - nt.q) <= 10 * eps(T) * max(one(T), norm(nt.q))
            @test norm(nt_rec2.p - nt.p) <= 10 * eps(T) * max(one(T), norm(nt.p))
        end
    end
end

@testset "PSDLayer and TransposePSDLayer ($T)" for T in REAL_ELTYPES
    l = PSDLayer(4, 10)
    l_inv = inverse_layer(l)
    ps = params(NeuralNetwork(Chain(l), CPU(), T)).L1
    @test parameterlength(l_inv) == parameterlength(l)
    @test eltype(ps.weight) === T

    ξv = randn(T, 4)
    ξm = randn(T, 4, 3)
    ξt = randn(T, 4, 3, 2)
    for ξ in (ξv, ξm, ξt)
        z = @inferred l(ξ, ps)
        ξ_rec = @inferred l_inv(z, ps)
        @test eltype(z) === T
        @test eltype(ξ_rec) === T
        @test norm(ξ_rec - ξ) <= 20 * eps(T) * max(one(T), norm(ξ))
    end

    nt_v = (q = ξv[1:2], p = ξv[3:4])
    nt_m = (q = ξm[1:2, :], p = ξm[3:4, :])
    nt_t = (q = ξt[1:2, :, :], p = ξt[3:4, :, :])
    for nt in (nt_v, nt_m, nt_t)
        nt_fwd = @inferred l(nt, ps)
        nt_rec = @inferred l_inv(nt_fwd, ps)
        @test eltype(nt_fwd.q) === T && eltype(nt_fwd.p) === T
        @test eltype(nt_rec.q) === T && eltype(nt_rec.p) === T
        @test norm(nt_rec.q - nt.q) <= 20 * eps(T) * max(one(T), norm(nt.q))
        @test norm(nt_rec.p - nt.p) <= 20 * eps(T) * max(one(T), norm(nt.p))
    end

    ∇l = ForwardDiff.jacobian(ξ -> l(ξ, ps), ξv)
    J10 = poisson_matrix(10, T)
    J4 = poisson_matrix(4, T)
    @test norm(transpose(∇l) * J10 * ∇l - J4) <= 20 * eps(T)

    # Square n == N case where PSDLayer{M, M} takes the else branch ps.weight'
    l_sq = PSDLayer(4, 4)
    l_sq_inv = inverse_layer(l_sq)
    θ = T(0.7)
    R = T[cos(θ) -sin(θ); sin(θ) cos(θ)]
    ps_sq = (weight = StiefelManifold(R),)
    @test norm(l_sq_inv(l_sq(ξv, ps_sq), ps_sq) - ξv) <= 20 * eps(T) * norm(ξv)
    @test norm(l_sq(l_sq_inv(ξv, ps_sq), ps_sq) - ξv) <= 20 * eps(T) * norm(ξv)

    # Downscaling PSDLayer(10, 4) and its inverse TransposePSDLayer(4, 10)
    l_down = PSDLayer(10, 4)
    l_down_inv = inverse_layer(l_down)
    @test norm(l_down(l_down_inv(ξv, ps), ps) - ξv) <= 20 * eps(T) * norm(ξv)
end

@testset "Error cases" begin
    igl = InverseGradientLayerQ(6, 12, tanh)
    ps_gl = (weight = randn(6, 3), bias = randn(6), scale = randn(6))
    @test_throws ErrorException("Dimension mismatch.") igl(randn(7, 3), ps_gl)
    @test_throws ErrorException("Dimension mismatch.") igl(
        (q = randn(4, 3), p = randn(3, 3)), ps_gl)
    even_gl = AssertionError("iseven(M) && iseven(upscaling_dimension)")
    @test_throws even_gl InverseGradientLayerQ(5, 12, tanh)
    @test_throws even_gl InverseGradientLayerP(6, 11, tanh)
    @test inverse_layer(InverseGradientLayerQ(6, 12, tanh)) != GradientLayerQ(6, 8, tanh)
    @test_throws MethodError SymplecticAttentionQ(6, 3)
    @test_throws MethodError InverseSymplecticAttentionQ(6, 3)
    @test_throws AssertionError("Dimension must be even!") InverseSymplecticAttentionQ(5)
    @test_throws AssertionError("Dimension must be even!") InverseSymplecticAttentionP(5)

    isa_l = InverseSymplecticAttentionQ(6; symmetric = false)
    ps_sa = (A = randn(3, 3),)
    @test_throws ErrorException("Dimension mismatch.") isa_l(randn(7, 3), ps_sa)
    @test_throws ErrorException("Dimension mismatch.") isa_l(
        (q = randn(4, 3), p = randn(3, 3)), ps_sa)

    tpsd = TransposePSDLayer(10, 4)
    ps_psd = params(NeuralNetwork(Chain(tpsd), CPU(), Float64)).L1
    @test_throws AssertionError("M == dim") tpsd(randn(7, 3), ps_psd)
    @test_throws ErrorException("Dimension mismatch.") tpsd(
        (q = randn(4, 3), p = randn(5, 3)), ps_psd)
end

# The claims of Formal's registry on the cotangent lift, in exact arithmetic. `A = diag(Φ, Φ)` is
# the matrix of `PSDLayer(4, 6)` and `A⁺` the matrix of `TransposePSDLayer(6, 4)`, each read off
# the layer applied to the identity. `Φ` has the orthonormal columns `(3/5, 4/5, 0)` and
# `(0, 0, 1)`; `[1 1; 0 1; 0 0]` violates the claims' hypothesis `ΦᵀΦ = I`.
const CLAIM_Q = Rational{BigInt}
const CLAIM_Φ = CLAIM_Q[3//5 0; 4//5 0; 0 1]
const CLAIM_Φ_NOT_ORTHONORMAL = CLAIM_Q[1 1; 0 1; 0 0]
const CLAIM_J₂ = poisson_matrix(4, CLAIM_Q)
const CLAIM_J₃ = poisson_matrix(6, CLAIM_Q)

claim_identity(n) = Matrix{CLAIM_Q}(I, n, n)
claim_lift(Φ) = PSDLayer(4, 6)(claim_identity(4), (weight = Φ,))
claim_inverse(Φ) = TransposePSDLayer(6, 4)(claim_identity(6), (weight = Φ,))

@testset "claim:sae:cotangent-lift-symplectic" begin
    A = claim_lift(CLAIM_Φ)
    @test A' * CLAIM_J₃ * A == CLAIM_J₂
    B = claim_lift(CLAIM_Φ_NOT_ORTHONORMAL)
    @test B' * CLAIM_J₃ * B != CLAIM_J₂
end

@testset "claim:sae:cotangent-lift-left-inverse" begin
    for (Φ, holds) in ((CLAIM_Φ, true), (CLAIM_Φ_NOT_ORTHONORMAL, false))
        A⁺A = TransposePSDLayer(6, 4)(claim_lift(Φ), (weight = Φ,))
        @test (A⁺A == claim_identity(4)) == holds
    end
end

@testset "claim:sae:cotangent-lift-inverse-poisson" begin
    A⁺ = claim_inverse(CLAIM_Φ)
    @test A⁺ * CLAIM_J₃ * A⁺' == CLAIM_J₂
    B⁺ = claim_inverse(CLAIM_Φ_NOT_ORTHONORMAL)
    @test B⁺ * CLAIM_J₃ * B⁺' != CLAIM_J₂
end

# No hypothesis: `A⁺ = Aᵀ = J₂ᵀAᵀJ₃` for every `Φ`, so the testset checks both.
@testset "claim:sae:cotangent-lift-inverse-transpose" begin
    for Φ in (CLAIM_Φ, CLAIM_Φ_NOT_ORTHONORMAL)
        A = claim_lift(Φ)
        @test claim_inverse(Φ) == A'
        @test claim_inverse(Φ) == CLAIM_J₂' * A' * CLAIM_J₃
    end
end

# The composition `g ∘ f` of two symplectic immersions is one: `f = PSDLayer(4, 6)` and
# `g = GradientLayerP(6, 6, σ)`. Each hypothesis fails alone as in Formal's two counterexamples:
# the round trip `PSDLayer(4, 6) ∘ TransposePSDLayer(6, 4)`, whose inner map is no immersion, and
# the upscaling chain `E⁺ ∘ G ∘ E` of `E = PSDLayer(2, 4)`, the SympNet
# `G = GradientLayerP(4, 4, σ) ∘ GradientLayerQ(4, 4, σ)` and `E⁺ = TransposePSDLayer(4, 2)`, whose
# outer map is none. With one gradient layer for `G` the chain is a shear, which is symplectic.
@testset "claim:sae:symplectic-immersion-comp" begin
    σ(x) = x^3 / 3
    G6 = (weight = CLAIM_Q[1 2 0; 0 1 -1; 1 0 1], bias = CLAIM_Q[1, 0, -1] / 2,
        scale = CLAIM_Q[1, -1, 2] / 3)
    G4 = (weight = CLAIM_Q[2 1; -1 3], bias = CLAIM_Q[1, -2] / 3, scale = CLAIM_Q[1, 2])
    φ = reshape(CLAIM_Q[3 // 5, 4 // 5], 2, 1)

    c = Chain(PSDLayer(4, 6), GradientLayerP(6, 6, σ))
    D = ForwardDiff.jacobian(x -> c(x, (L1 = (weight = CLAIM_Φ,), L2 = G6)),
        CLAIM_Q[1, -2, 1, 3] / 4)
    @test D' * CLAIM_J₃ * D == CLAIM_J₂

    round_trip = Chain(TransposePSDLayer(6, 4), PSDLayer(4, 6))
    D = ForwardDiff.jacobian(
        x -> round_trip(x, (L1 = (weight = CLAIM_Φ,), L2 = (weight = CLAIM_Φ,))),
        CLAIM_Q[1, -2, 1, 3, 0, 2] / 4)
    @test D' * CLAIM_J₃ * D != CLAIM_J₃

    upscaling = Chain(PSDLayer(2, 4), GradientLayerQ(4, 4, σ), GradientLayerP(4, 4, σ),
        TransposePSDLayer(4, 2))
    D = ForwardDiff.jacobian(
        x -> upscaling(x, (L1 = (weight = φ,), L2 = G4, L3 = G4, L4 = (weight = φ,))),
        CLAIM_Q[1, 2] / 3)
    J₁ = poisson_matrix(2, CLAIM_Q)
    @test D' * J₁ * D != J₁
end
