using GeometricMachineLearning
using GeometricMachineLearning: ForwardDiff, params
using KernelAbstractions
using LinearAlgebra: I
using Test
using Zygote: jacobian
import Random

include("../helpers/eltypes.jl")

Random.seed!(1234)

# A single sample gives the column of the one-column matrix result, as a vector or a pair of vectors.
@testset "single sample ($T, symmetric = $symmetric)" for T in REAL_ELTYPES,
    symmetric in (true, false)

    for l in (SymplecticAttentionQ(6; symmetric = symmetric),
        SymplecticAttentionP(6; symmetric = symmetric))
        ps = params(NeuralNetwork(Chain(l), CPU(), T)).L1
        z = randn(T, 6)
        zm = reshape(z, :, 1)
        ym = l(zm, ps)

        y = @inferred l(z, ps)
        @test y isa Vector{T}
        @test y ≈ vec(ym) rtol = 8 * eps(T)

        nt = @inferred l((q = z[1:3], p = z[4:6]), ps)
        @test nt isa NamedTuple{(:q, :p), Tuple{Vector{T}, Vector{T}}}
        @test vcat(nt.q, nt.p) ≈ vec(ym) rtol = 8 * eps(T)
        @test !(y ≈ z)
    end
end

# The Jacobian of the layer on a sequence `(Q, P)` of `L` vectors preserves the canonical form
# that pairs `vec(Q)` with `vec(P)`, for either activation.
function sequence_jacobian(l, ps, Q::AbstractMatrix, P::AbstractMatrix)
    n = length(Q)
    function f(w)
        out = l((q = reshape(w[1:n], size(Q)), p = reshape(w[(n + 1):end], size(P))), ps)
        vcat(vec(out.q), vec(out.p))
    end
    jacobian(f, vcat(vec(Q), vec(P)))[1]
end

@testset "symplecticity ($(nameof(typeof(activation))), symmetric = $symmetric)" for activation in (
        MatrixSoftmax(), VectorSoftmax()),
    symmetric in (true, false)

    d, L = 2, 4
    Ω = [zeros(d * L, d * L) I; -I zeros(d * L, d * L)]
    for l in (SymplecticAttentionQ(2d; symmetric = symmetric, activation = activation),
        SymplecticAttentionP(2d; symmetric = symmetric, activation = activation))
        ps = params(NeuralNetwork(Chain(l), CPU(), Float64)).L1
        J = sequence_jacobian(l, ps, randn(d, L), randn(d, L))
        @test J' * Ω * J ≈ Ω atol = 1e-12
        @test !(J ≈ I)
    end
end

# The claims of Formal's registry on the attention heads and shears. The softmax takes `exp`,
# so the testsets run in `BigFloat`, with the tolerances of this file in units of `eps(T)`: the
# single-sample identity's `8 * eps(T)`, and for the symplecticity the `1e-12` above, which is
# 4504 `eps(Float64)`, as `4096 * eps(T)`. Formal's heads are `globalHead A X = log ∑ₘₙ exp(XᵀAX)ₘₙ`
# and `rowwiseHead A X = ∑ₘ log ∑ₙ exp(XᵀAX)ₘₙ`; `VectorSoftmax` normalises the columns of `XᵀAX`,
# so the layer with the weight `Aᵀ` is the row-wise head of `A`.
const CLAIM_T = BigFloat
const CLAIM_X = CLAIM_T[1 -2 1; 3 1 -1] / 4
const CLAIM_P = CLAIM_T[2 1 0; -1 1 2] / 5
const CLAIM_SYMMETRIC = CLAIM_T[2 1; 1 -2] / 2
const CLAIM_NOT_SYMMETRIC = CLAIM_T[1 2; -1 1] / 2

claim_score(A, X) = X' * A * X
claim_global_head(A, X) = log(sum(exp.(claim_score(A, X))))
claim_rowwise_head(A, X) = sum(log(sum(exp.(claim_score(A, X)[m, :]))) for m in axes(X, 2))

# The increment `σ_q(X, P).q - X` of the `q` layer at `P`, the gradient of a head at `P`.
claim_increment(l, A) = l((q = CLAIM_X, p = CLAIM_P), (A = A,)).q - CLAIM_X

# No hypothesis: the testset checks the `:arbitrary` layer on a symmetric and a non-symmetric
# weight, and the `:symmetric` layer on a symmetric one.
@testset "claim:stn:gradient-global" begin
    ∇head(A) = ForwardDiff.gradient(X -> claim_global_head(A, X), CLAIM_P)
    for (symmetric, A) in ((false, CLAIM_SYMMETRIC), (false, CLAIM_NOT_SYMMETRIC), (
        true, CLAIM_SYMMETRIC))
        l = SymplecticAttentionQ(4; symmetric = symmetric, activation = MatrixSoftmax())
        @test claim_increment(l, A) ≈ ∇head(A) rtol = 8 * eps(CLAIM_T)
    end
end

@testset "claim:stn:gradient-rowwise" begin
    ∇head(A) = ForwardDiff.gradient(X -> claim_rowwise_head(A, X), CLAIM_P)
    for (symmetric, A) in ((false, CLAIM_SYMMETRIC), (false, CLAIM_NOT_SYMMETRIC), (
        true, CLAIM_SYMMETRIC))
        l = SymplecticAttentionQ(4; symmetric = symmetric, activation = VectorSoftmax())
        @test claim_increment(l, Matrix(A')) ≈ ∇head(A) rtol = 8 * eps(CLAIM_T)
    end
end

# The Jacobians of the momentum shear `SymplecticAttentionP`, of the position shear
# `SymplecticAttentionQ` and of the layer `σ_q ∘ σ_p` are symplectic where the Hessian of the head
# is symmetric. The `:symmetric` layer given a non-symmetric weight shifts by `A X (σ + σᵀ)`, which
# is no gradient: its Jacobian is a shear by a matrix that is not symmetric.
@testset "claim:stn:shears" begin
    d, L = 2, 3
    Ω = [zeros(CLAIM_T, d * L, d * L) I; -I zeros(CLAIM_T, d * L, d * L)]
    unpack(z) = (q = reshape(z[1:(d * L)], d, L), p = reshape(z[(d * L + 1):end], d, L))
    pack(o) = vcat(vec(o.q), vec(o.p))
    z = vcat(vec(CLAIM_X), vec(CLAIM_P))
    for activation in (MatrixSoftmax(), VectorSoftmax()),
        (symmetric, A, holds) in ((true, CLAIM_SYMMETRIC, true), (
            false, CLAIM_SYMMETRIC, true),
            (false, CLAIM_NOT_SYMMETRIC, true), (true, CLAIM_NOT_SYMMETRIC, false))

        σq = SymplecticAttentionQ(2d; symmetric = symmetric, activation = activation)
        σp = SymplecticAttentionP(2d; symmetric = symmetric, activation = activation)
        for f in (x -> pack(σp(unpack(x), (A = A,))), x -> pack(σq(unpack(x), (A = A,))),
            x -> pack(σq(σp(unpack(x), (A = A,)), (A = A,))))
            J = ForwardDiff.jacobian(f, z)
            @test isapprox(J' * Ω * J, Ω; atol = 4096 * eps(CLAIM_T)) == holds
            @test !(J ≈ I)
        end
    end
end
