@doc raw"""
    Ridge(direction, coefficients)

The *ridge Hamiltonian* ``\phi(w^Tz)`` with direction ``w = `` `direction` ``\in\mathbb{R}^{2n}`` and the
polynomial profile

```math
\phi(u) = \sum_{k=1}^d c_ku^k, \qquad c = \mathtt{coefficients}.
```

A constant term would not change the flow and is left out. As ``w^T\mathbb{J}w = 0``, the value ``w^Tz`` is
constant along the flow of ``\phi(w^Tz)``, which is therefore the shear

```math
z \mapsto z + t\,\phi'(w^Tz)\,\mathbb{J}w.
```

A `Ridge` is callable: `r(z)` returns ``\phi(w^Tz)``. See [`ClosedFormSympNet`](@ref).

# Examples

```jldoctest
using GeometricMachineLearning: Ridge

r = Ridge([1, 1], [0, 1 / 2])   # φ(u) = u²/2 with u = q + p
r([1.0, 2.0])

# output

4.5
```
"""
struct Ridge{T <: AbstractFloat}
    direction::Vector{T}
    coefficients::Vector{T}

    function Ridge(direction::AbstractVector, coefficients::AbstractVector)
        iseven(length(direction)) ||
            throw(ArgumentError("The direction of a ridge has even length 2n, got $(length(direction))."))
        iszero(direction) && throw(ArgumentError("The direction of a ridge is nonzero."))
        isempty(coefficients) &&
            throw(ArgumentError("A ridge has at least one coefficient."))
        T = float(promote_type(eltype(direction), eltype(coefficients)))
        new{T}(collect(T, direction), collect(T, coefficients))
    end
end

(r::Ridge)(z::AbstractVector) = (u = dot(r.direction, z); u * evalpoly(u, r.coefficients))

degree(r::Ridge) = length(r.coefficients)

# The two halves `a` and `b` of the direction `w = [a; b]`, which multiply `q` and `p`.
function _halves(r::Ridge)
    n = length(r.direction) ÷ 2
    r.direction[1:n], r.direction[(n + 1):end]
end

# The activation `x ↦ x^P` of the gradient layers.
struct PowerActivation{P} end

(::PowerActivation{P})(x) where {P} = x^P

@doc raw"""
    ClosedFormSympNet(ridges; composition = :strang, bias_bound = 1)

Make a SympNet whose weights are computed from the Hamiltonian ``H(z) = \sum_{i=1}^N \phi_i(w_i^Tz)`` and not
trained. `ridges` is a vector of [`Ridge`](@ref)s ``\phi_i(w_i^Tz)`` with polynomial profiles.

The network for a time step ``h`` is a composition of the exact flows of the ridges, the shears
``z \mapsto z + t\,\phi_i'(w_i^Tz)\,\mathbb{J}w_i`` with ``t`` a fraction of ``h``:

- `composition = :strang`: the Strang splitting, of order two. The ridges ``1, \ldots, N`` run for ``h/2`` each,
  then ``N, \ldots, 1``; the two flows of ridge ``N`` in the middle merge into one.
- `composition = :triple_jump`: the symmetric composition of three Strang steps with fractions
  ``\gamma_1, \gamma_2, \gamma_1`` of ``h``, ``\gamma_1 = 1/(2 - 2^{1/3})`` and ``\gamma_2 = 1 - 2\gamma_1``, of
  order four.

Each shear is one gradient layer with weights in closed form:

- For ``w = (a, 0)`` it is the [`GradientLayerP`](@ref) ``p \mapsto p - t\,\phi'(a^Tq)\,a``. The layer has
  ``d`` neurons, where ``d`` is the degree of ``\phi``, every row of its weight is ``a^T``, its biases
  ``\beta_j`` are ``d`` equispaced points of ``[-\beta, \beta]`` (``\beta = `` `bias_bound`, nonzero for
  ``d > 1``), and its activation is
  ``x \mapsto x^{d-1}``. Its scales ``s_j = -t\alpha_j`` solve ``\phi'(u) = \sum_j \alpha_j(u + \beta_j)^{d-1}``,
  which holds for all ``u`` since the powers ``(u + \beta_j)^{d-1}`` of ``d`` distinct ``\beta_j`` span the
  polynomials of degree ``d - 1``.
- For ``w = (0, b)`` it is the [`GradientLayerQ`](@ref) ``q \mapsto q + t\,\phi'(b^Tp)\,b``, with the same
  biases, activation and ``s_j = t\alpha_j``.
- For any other ``w = (a, b)`` with ``\lVert a\rVert \geq \lVert b\rVert`` it is the gradient layer of ``(a, 0)``
  between the [`LinearLayerQ`](@ref)s of ``-A`` and ``A``, where ``A`` is symmetric with ``Aa = -b``. The linear
  layer ``L(q, p) = (q + Ap, p)`` of ``A`` is symplectic and has ``w^TLz = a^Tq``, so the flow of
  ``\phi(w^Tz)`` is ``L`` composed with the flow of ``\phi(a^Tq)`` and ``L^{-1}``.
- For ``\lVert b\rVert > \lVert a\rVert \neq 0`` it is likewise the gradient layer of ``(0, b)`` between the
  [`LinearLayerP`](@ref)s of ``-B`` and ``B``, where ``B`` is symmetric with ``Bb = -a``, and
  ``L(q, p) = (q, p + Bq)`` has ``w^TLz = b^Tp``.

The gradient layer acts on the larger half, so that the weight of the linear layers has a spectral norm of at most
``2/\sqrt{3}``. A ridge with a small half then has small linear weights, and the network for ``t = 0`` is the
identity up to rounding, in `Float32` as well.

The scales of the gradient layers are the only parameters that depend on the time ``t``, and they are linear in
it. [`closed_form_scales`](@ref) returns them for ``t = 1``, and [`closed_form_parameters`](@ref) the
parameters for any ``t``.

# Examples

The Hamiltonian ``H(q, p) = (q^2 + p^2)/2`` is the sum of the two ridges ``q^2/2`` and ``p^2/2``. Its flow is a
rotation, and the network of one Strang step is ``p \mapsto p - hq/2``, ``q \mapsto q + hp``,
``p \mapsto p - hq/2``:

```jldoctest
using GeometricMachineLearning
using GeometricMachineLearning: Ridge, ClosedFormSympNet, closed_form_network

arch = ClosedFormSympNet([Ridge([1, 0], [0, 1 / 2]), Ridge([0, 1], [0, 1 / 2])])
nn = closed_form_network(arch, 0.1)
nn([1.0, 0.0])

# output

2-element Vector{Float64}:
  0.995
 -0.09975
```
"""
struct ClosedFormSympNet{T} <: SympNet{PowerActivation}
    dim::Int
    ridges::Vector{Ridge{T}}
    # the ridge of each shear and the fraction of the time step for which it runs
    stages::Vector{Tuple{Int, T}}
    bias_bound::T

    function ClosedFormSympNet(
            ridges::AbstractVector{<:Ridge}; composition::Symbol = :strang,
            bias_bound::Real = 1)
        isempty(ridges) &&
            throw(ArgumentError("A ClosedFormSympNet needs at least one ridge."))
        dim = length(first(ridges).direction)
        all(r -> length(r.direction) == dim, ridges) ||
            throw(ArgumentError("All ridges have directions of the same length."))
        T = mapreduce(r -> eltype(r.direction), promote_type, ridges)
        rs = [Ridge(T.(r.direction), T.(r.coefficients)) for r in ridges]
        β = T(bias_bound)
        # d > 1 equispaced biases of [-β, β] are distinct only for β ≠ 0
        iszero(β) && any(r -> degree(r) > 1, rs) &&
            throw(ArgumentError("bias_bound is nonzero in the element type of the ridges when a ridge has degree greater than one."))
        new{T}(dim, rs, _stages(T, length(rs), composition), β)
    end
end

# The ridges 1, …, N for γ/2 each, then N, …, 1.
_strang(N, γ) = vcat([(i, γ / 2) for i in 1:N], [(i, γ / 2) for i in N:-1:1])

function _stages(::Type{T}, N::Integer, composition::Symbol) where {T}
    stages = if composition == :strang
        _strang(N, one(T))
    elseif composition == :triple_jump
        γ₁ = 1 / (2 - cbrt(T(2)))
        γ₂ = 1 - 2γ₁
        vcat(_strang(N, γ₁), _strang(N, γ₂), _strang(N, γ₁))
    else
        throw(ArgumentError("composition is :strang or :triple_jump, got :$(composition)."))
    end
    # two consecutive flows of the same ridge are one flow
    merged = Tuple{Int, T}[]
    for (i, γ) in stages
        if !isempty(merged) && first(last(merged)) == i
            merged[end] = (i, last(merged[end]) + γ)
        else
            push!(merged, (i, γ))
        end
    end
    merged
end

# Whether the shear of `w = (a, b)` is a `GradientLayerQ` in `p`, between `LinearLayerP`s if `a ≠ 0`, and not a
# `GradientLayerP` in `q`, between `LinearLayerQ`s if `b ≠ 0`. The larger half carries the gradient layer: the
# weight of the linear layers then has a spectral norm of at most 2/√3 times the ratio of the smaller to the
# larger half.
_acts_on_q(a::AbstractVector, b::AbstractVector) = norm(b) > norm(a)

# The layers of the shear of ridge `r`.
function _shear_layers(dim::Integer, r::Ridge)
    a, b = _halves(r)
    d = degree(r)
    σ = PowerActivation{d - 1}()
    if _acts_on_q(a, b)
        iszero(a) ? (GradientLayerQ(dim, 2d, σ),) :
        (LinearLayerP(dim), GradientLayerQ(dim, 2d, σ), LinearLayerP(dim))
    else
        iszero(b) ? (GradientLayerP(dim, 2d, σ),) :
        (LinearLayerQ(dim), GradientLayerP(dim, 2d, σ), LinearLayerQ(dim))
    end
end

function Chain(arch::ClosedFormSympNet)
    Chain((layer for (i, _) in arch.stages
    for layer in _shear_layers(arch.dim, arch.ridges[i]))...)
end

function _biases(::Type{T}, d::Integer, β) where {T}
    d == 1 ? [zero(T)] : collect(T, range(-β, β; length = d))
end

# The coefficients `α` of `φ'(u) = Σⱼ αⱼ (u + βⱼ)^(d-1)`.
function _profile_coefficients(r::Ridge{T}, β) where {T}
    d = degree(r)
    biases = _biases(T, d, β)
    # column j: the coefficients of u⁰, …, u^(d-1) in (u + βⱼ)^(d-1)
    V = [binomial(d - 1, m) * βj^(d - 1 - m) for m in 0:(d - 1), βj in biases]
    dφ = [k * r.coefficients[k] for k in 1:d]
    V \ dφ
end

@doc raw"""
    closed_form_scales(arch::ClosedFormSympNet)

The scales of the gradient layers of `arch` for the time ``t = 1``, in layer order. The network for the time
``t`` has the scales ``t`` times these. See [`ClosedFormSympNet`](@ref).
"""
function closed_form_scales(arch::ClosedFormSympNet)
    reduce(vcat,
        (let r = arch.ridges[i]
             # a GradientLayerQ adds t φ' b to q, a GradientLayerP subtracts t φ' a from p
             orientation = _acts_on_q(_halves(r)...) ? 1 : -1
             orientation * γ * _profile_coefficients(r, arch.bias_bound)
         end
        for (i, γ) in arch.stages))
end

# The symmetric `A` with `A a = -b`.
function _shear_matrix(a::AbstractVector, b::AbstractVector)
    aa = dot(a, a)
    -(b * a' + a * b') / aa + dot(a, b) * (a * a') / aa^2
end

# The parameters of the shear of ridge `r`, with the scales `s` of its gradient layer.
function _shear_parameters(::Type{T}, r::Ridge, s::AbstractVector, β) where {T}
    a, b = _halves(r)
    d = degree(r)
    gradient(c) = (weight = repeat(T.(c'), d), bias = _biases(T, d, β), scale = T.(s))
    # the half `c` of the gradient layer, and the other half `e`
    c, e = _acts_on_q(a, b) ? (b, a) : (a, b)
    iszero(e) && return (gradient(c),)
    A = T.(_shear_matrix(c, e))
    ((weight = SymmetricMatrix(-A),), gradient(c), (weight = SymmetricMatrix(A),))
end

@doc raw"""
    closed_form_parameters(arch::ClosedFormSympNet, t, scales = closed_form_scales(arch))

The parameters of `Chain(arch)` for the time ``t``: the scales of the gradient layers are ``t`` times `scales`,
and all other parameters are those in closed form of [`ClosedFormSympNet`](@ref). With other `scales`, as a
refinement of the closed form computes them, the network for ``t = 0`` is still the identity.

The element type of the parameters is promoted from those of `t`, `scales` and `arch`, so that a derivative in
`t` or `scales` can be taken with `ForwardDiff`.
"""
function closed_form_parameters(arch::ClosedFormSympNet, t::Real,
        scales::AbstractVector = closed_form_scales(arch))
    n_scales = sum(degree(arch.ridges[i]) for (i, _) in arch.stages)
    n_scales == length(scales) ||
        throw(DimensionMismatch("scales has length $(length(scales)), the gradient layers have $(n_scales) scales."))
    T = promote_type(typeof(t), eltype(scales), eltype(arch.bias_bound))
    layer_parameters = ()
    k = 0
    for (i, _) in arch.stages
        r = arch.ridges[i]
        s = t * @view(scales[(k + 1):(k + degree(r))])
        k += degree(r)
        layer_parameters = (
            layer_parameters..., _shear_parameters(T, r, s, arch.bias_bound)...)
    end
    keys = ntuple(j -> Symbol("L$(j)"), length(layer_parameters))
    NetworkParameters(NamedTuple{keys}(layer_parameters))
end

@doc raw"""
    closed_form_network(arch::ClosedFormSympNet, h)

The `NeuralNetwork` of `arch` for the time step `h`, with the parameters of [`closed_form_parameters`](@ref).
"""
function closed_form_network(arch::ClosedFormSympNet, h::Real)
    NeuralNetwork(arch, Chain(arch), closed_form_parameters(arch, h), CPU())
end

# The Hamiltonian of `arch`, the sum of its ridges.
_hamiltonian(arch::ClosedFormSympNet, z::AbstractVector) = sum(r(z) for r in arch.ridges)

# The nodes and weights of the Gauss–Legendre rule with `r` nodes on [0, 1], by the Golub–Welsch algorithm.
function _gauss_legendre(::Type{T}, r::Integer) where {T}
    J = SymTridiagonal(zeros(T, r), [k / sqrt(T(4k^2 - 1)) for k in 1:(r - 1)])
    λ, V = eigen(J)
    (λ .+ 1) ./ 2, V[1, :] .^ 2
end

@doc raw"""
    variational_step(arch::ClosedFormSympNet, z, h; n_nodes = 8, regularization_factor = 1e-12)

One step of length `h` from ``z = (q_n, p_n)`` of a variational integrator whose ansatz is the curve
``t \mapsto \Phi_\lambda(t)(\zeta)`` of the network of `arch`, with the closed-form weights as the initial
guess.

``\Phi_\lambda(t)`` is the network for the time ``t`` whose ``k``-th gradient layer has ``\lambda_k`` times its
closed-form scales. The last gradient layer keeps ``\lambda = 1``. In both compositions it is a flow of the first
ridge, as is the first gradient layer. To first order in ``t`` the network depends on the ``\lambda_k`` of the
flows of one ridge only through their sum weighted by the fractions of the step, so in the Strang composition
the ``\lambda`` of the last layer is degenerate with that of the first to this order, and fixing it removes this
degeneracy. The flows of the other ridges that a composition runs more than once, and the other flows of the
first ridge in the triple jump, keep their ``\lambda_k`` and stay degenerate to first order. With
``\zeta = (q_n, \zeta_p)`` and ``z(t) = (q(t), p(t)) = \Phi_\lambda(t)(\zeta)``, the discrete action is

```math
A = \sum_j hw_j\left[p^T\dot{q} - H(z)\right](z(h\beta_j)) + p_n^T\zeta_q - \bar{p}^Tq(h),
```

with the Gauss–Legendre nodes ``\beta_j`` and weights ``w_j`` of `n_nodes` points on ``[0, 1]``. Newton's method
(`SimpleSolvers`' `NewtonSolver`, with `regularization_factor` added to the diagonal of the Jacobian) solves
the stationarity of ``A`` in ``(\lambda, \zeta)`` for the unknowns ``(\lambda, \zeta_p, \bar{p})``, a square
system, from ``\lambda = 1``, ``\zeta_p = p_n`` and ``\bar{p}`` the momentum of the closed-form step. The step
is ``q_{n+1} = q(h)``, ``p_{n+1} = \bar{p}``.

The step weights are in general not unique: on a short step the curve depends on few combinations of them, and
the Jacobian of the system is close to singular. It is singular where a gradient layer acts trivially, such as
a ridge with ``\phi'(w^Tz) = 0`` along the step, as the action does not depend on its ``\lambda`` there. The
regularisation keeps the Newton steps finite, and Newton's method returns one of the solutions. Near a singular
Jacobian it converges slowly, and it can stop at its iteration limit with the residual above round-off. Close to
a state where a gradient layer acts trivially it can also stop far from any solution, with a large residual and a
step less accurate than the closed-form one.

The solve has converged when the residual where Newton's method stops, within its limit of 1000 iterations, is at
most ``\sqrt{\varepsilon}`` times that of the initial guess, ``\varepsilon`` the machine epsilon of the element
type. This test is on the residual alone: a solve that stops at the iteration limit with such a residual has
converged, as the iterates need not settle where the step weights are close to undetermined. If it has not
converged, the step is the closed-form step `closed_form_network(arch, h)(z)`. The solver runs with
`verbosity = 0` and does not warn about every step that misses convergence, so the returned flag is the check of
each step.

Return the named tuple `(z = [q_{n+1}; p_{n+1}], residual, converged)`, where `residual` is the norm of the
gradient of ``A`` where the solve stopped, and `converged` is `false` where `z` is the closed-form step.
"""
function variational_step(
        arch::ClosedFormSympNet, z::AbstractVector, h::Real; n_nodes::Integer = 8,
        regularization_factor::Real = 1e-12)
    n = arch.dim ÷ 2
    T = promote_type(eltype(z), typeof(h), eltype(arch.bias_bound))
    β, w = _gauss_legendre(T, n_nodes)
    model = Chain(arch)
    a₀ = closed_form_scales(arch)
    # the gradient layer of each scale
    layer = reduce(vcat, [fill(k, degree(arch.ridges[i]))
                          for (k, (i, _)) in enumerate(arch.stages)])
    m = length(arch.stages) - 1
    scales(λ) = a₀ .* [k ≤ m ? λ[k] : one(eltype(λ)) for k in layer]
    curve(a, ζ, t) = model(ζ, closed_form_parameters(arch, t, a))

    # the discrete action as a function of x = (λ, ζ)
    function action(x, p̄)
        a, ζ = scales(x[1:m]), x[(m + 1):end]
        S = zero(eltype(x))
        for (βj, wj) in zip(β, w)
            zj = curve(a, ζ, h * βj)
            żj = ForwardDiff.derivative(t -> curve(a, ζ, t), h * βj)
            S += h * wj *
                 (dot(@view(zj[(n + 1):end]), @view(żj[1:n])) - _hamiltonian(arch, zj))
        end
        S + dot(z[(n + 1):end], ζ[1:n]) - dot(p̄, curve(a, ζ, h)[1:n])
    end
    # the unknowns u = (λ, ζ_p, p̄), with ζ_q = q_n held fixed in the curve
    function residual!(y, u)
        x = vcat(u[1:m], z[1:n], u[(m + 1):(m + n)])
        y .= ForwardDiff.gradient(x -> action(x, u[(m + n + 1):end]), x)
    end

    # The type of the network's output is not inferred; the assertions keep it out of the unknowns and the result.
    closed_form_step = collect(T, curve(a₀, z, h))::Vector{T}
    u = T[ones(T, m); z[(n + 1):end]; closed_form_step[(n + 1):end]]::Vector{T}
    F!(y, u, _) = residual!(y, u)
    # A tagged Jacobian of its own: the default one of `SimpleSolvers` uses untagged duals, which cannot be
    # ordered against the derivatives in t and in x inside the residual.
    DF!(J, u, _) = ForwardDiff.jacobian!(J, residual!, similar(u), u)
    solver = SimpleSolvers.NewtonSolver(
        u, similar(u); F = F!, DF! = DF!, verbosity = 0,
        regularization_factor = regularization_factor)
    y = similar(u)
    residual₀ = norm(residual!(y, u))
    SimpleSolvers.solve!(u, solver)
    residual!(y, u)
    converged = norm(y) ≤ sqrt(eps(T)) * residual₀
    converged || return (z = closed_form_step, residual = norm(y), converged)
    q₁ = curve(scales(u[1:m]), vcat(z[1:n], u[(m + 1):(m + n)]), h)[1:n]
    (z = T[q₁; u[(m + n + 1):end]]::Vector{T}, residual = norm(y), converged)
end
