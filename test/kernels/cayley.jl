# `tensor_cayley`: that its rows are skew on every input the layer sends it, that its orthogonality
# error is the error of a row-pivoted elimination, that its value is the value of the transform, and
# that its pullback is the derivative of that value.
#
# The three input sets are the ones the layer produces: a hand-built skew tensor, the `:arbitrary`
# path and the `:skew_sym` path, both of them through the layer's own functions. The reference is the
# per-slice solve `(I + Cₖ) \ (I - Cₖ)` in the working precision, independent of the kernel.

using GeometricMachineLearning
using GeometricMachineLearning: tensor_cayley, arbitrary_operand,
                                tensor_transpose_tensor_mul, _mul
using ChainRulesCore: AbstractZero, ZeroTangent, rrule
using LinearAlgebra: BLAS, I, opnorm
using Test
import Random

include("../helpers/eltypes.jl")

# The bound `10 n eps(T) (1 + ‖Cₖ‖₂²)` of the orthogonality and value rows, and the dense reference
# `cayley_reference`, shared with the device rows of the kernel and with the layer's tests.
include("../helpers/cayley.jl")

Random.seed!(1234)

# The references below are solves of up to 8×8 systems, thousands of them, and threaded LAPACK spends
# more time waking its threads than solving: the file pins one thread for its own work and restores
# the count it found at the end, so no later testset inherits it.
const BLAS_THREADS = BLAS.get_num_threads()
BLAS.set_num_threads(1)

const SLICES = 1000
const SCALES = (1, 1e2)

# The largest `‖Cₖ‖₂` over the slices of `C`, as a `Float64`.
function largest_norm(C::AbstractArray)
    maximum(Float64(opnorm(@view(C[:, :, k]), 2)) for k in axes(C, 3))
end

# The tensor scaled so that its largest `‖Cₖ‖₂` is `s`.
scale_to(C::AbstractArray{T}, s) where {T} = C * T(s / largest_norm(C))

# (i) A hand-built skew tensor, `R - Rᵀ` for `R = s * randn`, which is exactly skew.
function skew_tensor(::Type{T}, n::Int, s, k::Int = SLICES) where {T}
    R = T(s) * randn(T, n, n, k)
    R - permutedims(R, (2, 1, 3))
end

# (ii) The `:arbitrary` path of the layer, which is its own `arbitrary_operand`:
# `tensor_mat_skew_sym_assign(x, A) / √M`, then `x_interim - permutedims(x_interim, (2, 1, 3))`. The
# path is linear in `A`, so scaling the tensor it returns by one factor puts its largest `‖Cₖ‖₂` at
# `s`, which is all `scale_to` needs.
function arbitrary_tensor(::Type{T}, n::Int, s) where {T}
    x = randn(T, n, n, SLICES)
    A = randn(T, n, n)
    scale_to(arbitrary_operand(x, (A = A,)), s)
end

# (iii) The `:skew_sym` path of the layer: `Zᵀ A Z` for a `SkewSymMatrix` `A`. That is quadratic in
# `Z`, so `Z` is scaled by the square root of the factor that puts the largest `‖Cₖ‖₂` at `s`.
function skew_sym_tensor(::Type{T}, n::Int, s) where {T}
    x = randn(T, n, n, SLICES)
    A = rand(SkewSymMatrix{T}, n)
    C = skew_sym_path(x, A)
    skew_sym_path(x * T(sqrt(s / largest_norm(C))), A)
end

function skew_sym_path(x::AbstractArray{T, 3}, A::AbstractMatrix) where {T}
    tensor_transpose_tensor_mul(x, _mul(A, x))
end

# The per-slice reference of the orthogonality rows is `cayley_reference`, the solve
# `(I + Cₖ) \ (I - Cₖ)` in the working precision. The value row solves in `BigFloat` and rounds to
# `T`, so its reference approximates the transform itself rather than another elimination in the
# working precision.
function big_reference_solve(::Type{T}, Ck::AbstractMatrix) where {T}
    T.(cayley_reference(BigFloat.(Ck)))
end

# The orthogonality error of one slice, `‖ΛᵀΛ − I‖∞`: the matrix infinity norm, which is the norm the
# kernel's bound and the ratio clause are written in.
function orthogonality_error(Λ::AbstractMatrix{T}) where {T}
    Id = Matrix{T}(I, size(Λ))
    Float64(opnorm(Λ' * Λ - Id, Inf))
end

# The batch maximum of that error over the pivoted references, which is what the ratio clause
# compares against.
function reference_orthogonality_error(C::AbstractArray{T, 3}) where {T}
    # Every slice is measured with `opnorm(ΛᵀΛ − I, Inf)`, the metric the kernel's own error is
    # measured in, so the ratio is a ratio of like quantities.
    worst = 0.0
    for k in axes(C, 3)
        worst = max(worst, orthogonality_error(cayley_reference(@view(C[:, :, k]))))
    end
    worst
end

# Every row of the check, on each of the three input sets: the orthogonality ratio against the
# pivoted reference, the absolute orthogonality bound on the two exactly skew sets, and the value.
function cayley_rows(::Type{T}, n::Int, s) where {T}
    for (set, C) in (("hand-built", skew_tensor(T, n, s)),
        ("arbitrary", arbitrary_tensor(T, n, s)),
        ("skew_sym", skew_sym_tensor(T, n, s)))
        @test eltype(C) === T
        Λ = tensor_cayley(C)
        kernel_error = maximum(orthogonality_error(@view Λ[:, :, k]) for k in axes(C, 3))
        reference_error = reference_orthogonality_error(C)

        # The ratio clause holds on every input set; the reference's own error is not zero, so the
        # factor is a real bound rather than an equality.
        @test kernel_error <= 4 * reference_error

        # The absolute clause is per slice; `:skew_sym` carries the ratio clause alone, because its
        # own reference breaks the absolute bound there.
        if set != "skew_sym"
            worst = 0.0
            for k in axes(C, 3)
                error_k = orthogonality_error(@view Λ[:, :, k])
                worst = max(worst, error_k / cayley_bound(T, @view(C[:, :, k]), n))
            end
            @test worst <= 1
        end

        # The value: per slice, the distance from the `BigFloat` solve, rounded to `T`, under the
        # same bound. `Λᵀ` is orthogonal wherever `Λ` is, so the orthogonality rows alone do not pin
        # the value.
        worst = 0.0
        for k in axes(C, 3)
            bound = cayley_bound(T, @view(C[:, :, k]), n)
            error_k = Float64(maximum(abs, (@view Λ[:, :, k]) .-
                                           big_reference_solve(T, @view(C[:, :, k]))))
            worst = max(worst, error_k / bound)
        end
        @test worst <= 1
    end
end

@testset "tensor_cayley: the input of the layer is always skew" begin
    for T in REAL_ELTYPES, n in (2, 3, 5)

        x = randn(T, n, n, 7)
        A = randn(T, n, n)
        # The layer's own `:arbitrary` operand is exactly skew: one subtraction of a permutation of
        # the same array. The sizes leave out `M = 4`, whose `√M` is exact, so that each of them
        # exercises the rounding of the divisor as well.
        C = arbitrary_operand(x, (A = A,))
        @test iszero(C + permutedims(C, (2, 1, 3)))
        # The `:skew_sym` path is skew only to rounding, so nothing is asserted exactly on it. Its
        # deviation is far below the orthogonality rows' bound, which is what those rows measure.
        C2 = skew_sym_path(x, rand(SkewSymMatrix{T}, n))
        deviation = maximum(abs, C2 + permutedims(C2, (2, 1, 3)))
        @test deviation <= 100 * eps(T) * n * maximum(abs, C2)
    end
end

@testset "tensor_cayley: the orthogonality error and the value, N = $n, s = $s" for T in REAL_ELTYPES,
    s in SCALES, n in 2:8

    cayley_rows(T, n, s)
end

@testset "tensor_cayley: the pullback, N = $n" for T in REAL_ELTYPES, n in 2:8

    C = skew_tensor(T, n, 1, 7)
    Λ̄ = randn(T, n, n, 7)

    if T === Float64
        # The relative error against a central difference of `⟨Λ̄, tensor_cayley(·)⟩` along a random
        # direction, with `h = cbrt(eps)`.
        C̄ = rrule(tensor_cayley, C)[2](Λ̄)[2]
        D = randn(T, size(C))
        h = cbrt(eps(T))
        loss(X) = sum(Λ̄ .* tensor_cayley(X))
        fd = (loss(C + h * D) - loss(C - h * D)) / (2h)
        @test abs(sum(C̄ .* D) - fd) / abs(fd) <= 1e-6
    else
        # The `Float32` pullback against the `Float64` one, under the bound of the orthogonality
        # rows: the cotangent is compared relatively, because its scale is the data's.
        C̄32 = rrule(tensor_cayley, C)[2](Λ̄)[2]
        C̄64 = rrule(tensor_cayley, Float64.(C))[2](Float64.(Λ̄))[2]
        bound = cayley_bound(C)
        @test maximum(abs, C̄32 - Float32.(C̄64)) <= bound * maximum(abs, C̄64)
    end

    # The seed handling of every kernel rule: a zero seed, and a seed of the other precision.
    @test all(c -> c isa AbstractZero, rrule(tensor_cayley, C)[2](ZeroTangent()))
    @test eltype(rrule(tensor_cayley, C)[2](Float64.(Λ̄))[2]) === T
end

@testset "tensor_cayley: the result's element type, backend and shape" begin
    for T in REAL_ELTYPES, n in 2:8

        C = skew_tensor(T, n, 1)
        Λ = @inferred tensor_cayley(C)
        @test Λ isa Array{T, 3}
        @test size(Λ) == size(C)
        @test @inferred(tensor_cayley(C))[1, 1, 1] isa T
    end
    for T in REAL_ELTYPES
        @test_throws DimensionMismatch tensor_cayley(rand(T, 3, 4, 2))
        @test_throws DimensionMismatch tensor_cayley(rand(T, 4, 3, 2))
    end
end

# The claim of Formal's registry on the Cayley transform, in exact arithmetic: the transform of a
# skew-symmetric matrix is orthogonal. `tensor_cayley` returns `(I + C)⁻¹(I - C)`, Formal's
# `cayley (-C)`, and `-C` is skew where `C` is. The kernels of the CPU backend take an `isbits`
# element type, so the testset runs in `Rational{Int64}`, whose arithmetic raises an
# `OverflowError` rather than round. The failing case is Formal's `diag(2, 0)`, which is not skew.
const CLAIM_Q = Rational{Int64}
const CLAIM_SKEW = cat(CLAIM_Q[0 1//2 2; -1//2 0 -1//3; -2 1//3 0],
    CLAIM_Q[0 -3 1; 3 0 2//5; -1 -2//5 0]; dims = 3)
const CLAIM_NOT_SKEW = reshape(CLAIM_Q[2 0; 0 0], 2, 2, 1)

@testset "claim:vpt:cayley-orthogonal" begin
    Λ = tensor_cayley(CLAIM_SKEW)
    for k in 1:2
        @test Λ[:, :, k]' * Λ[:, :, k] == Matrix{CLAIM_Q}(I, 3, 3)
        @test Λ[:, :, k] * Λ[:, :, k]' == Matrix{CLAIM_Q}(I, 3, 3)
        @test Λ[:, :, k] != Matrix{CLAIM_Q}(I, 3, 3)
    end
    Λ = tensor_cayley(CLAIM_NOT_SKEW)[:, :, 1]
    @test Λ' * Λ != Matrix{CLAIM_Q}(I, 2, 2)
end

BLAS.set_num_threads(BLAS_THREADS)
