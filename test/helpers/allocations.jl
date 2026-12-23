# Shared allocation-measurement helpers for the test suite.
#
# A single `@allocated` reading of a warm call can carry an extra runtime or cross-thread
# allocation that the code under test does not make. `min_allocated` warms the call once and takes
# the minimum of `n` (default 5) readings behind a function barrier so isolated spikes do not fail
# an assertion while deterministic allocations still register.
#
# `n_independent` compares two allocation figures under an inclusive byte tolerance rather than
# exact equality, which fails under platform allocation quantisation (such as 16 B on Windows).

const N_INDEPENDENCE_TOLERANCE = 4096

function min_allocated(n::Int, f::F, args...; kw...) where {F}
    n >= 1 || throw(ArgumentError("min_allocated requires n >= 1, got $n"))
    f(args...; kw...)
    bytes = typemax(Int)
    for _ in 1:n
        bytes = min(bytes, @allocated f(args...; kw...))
    end
    return bytes
end
min_allocated(f::F, args...; kw...) where {F} = min_allocated(5, f, args...; kw...)

function n_independent(a::Real, b::Real; tolerance::Real = N_INDEPENDENCE_TOLERANCE)
    !(tolerance isa Bool) && isfinite(tolerance) && tolerance >= 0 ||
        throw(ArgumentError("n_independent requires finite tolerance >= 0, got $tolerance"))
    return abs(big(a) - big(b)) <= tolerance
end
