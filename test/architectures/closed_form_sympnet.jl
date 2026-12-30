# The SympNet whose weights are computed from a Hamiltonian made of ridges, H(z) = Σᵢ φᵢ(wᵢᵀz). Each ridge
# has the exact flow z ↦ z + t φᵢ'(wᵢᵀz) J wᵢ, and the network composes these flows. The checks compare the
# network with that formula, with GeometricIntegrators' Strang and triple-jump splittings of the same flows,
# and with a Gauss reference solution of Hamilton's equations, and test the per-step variational solve and
# a collocation refinement of the scales.

using GeometricMachineLearning
using GeometricMachineLearning: Ridge, ClosedFormSympNet, closed_form_scales,
                                closed_form_parameters,
                                closed_form_network, variational_step
using GeometricIntegrators: ODEProblem, SODEProblem, Gauss, Strang, TripleJump, integrate
using GeometricOptimizers: Optimizer, OptimizerState, BFGS, solve!
using GeometricMachineLearning: ForwardDiff
using LinearAlgebra
using Random
using Test

Jmat(n) = [zeros(n, n) I(n); -I(n) zeros(n, n)]

# φ'(u) and the exact flow of a ridge, written out from the formula
dφ(r, u) = sum(k * r.coefficients[k] * u^(k - 1) for k in eachindex(r.coefficients))
shear(r, z, t) = z + t * dφ(r, dot(r.direction, z)) * Jmat(length(z) ÷ 2) * r.direction

# H = (q²p² + q² + p² + 1)/2, a nonseparable oscillator. With 12q²p² = (q + p)⁴ + (q - p)⁴ - 2q⁴ - 2p⁴,
# H - 1/2 is the sum of four ridges.
H(z) = (z[1]^2 * z[2]^2 + z[1]^2 + z[2]^2 + 1) / 2
function vector_field!(v, t, z, params)
    (v[1] = z[2] * (z[1]^2 + 1); v[2] = -z[1] * (z[2]^2 + 1); nothing)
end
const ridges = [
    Ridge([1, 0], [0, 1 / 2, 0, -1 / 12]), Ridge([0, 1], [0, 1 / 2, 0, -1 / 12]),
    Ridge([1, 1], [0, 0, 0, 1 / 24]), Ridge([1, -1], [0, 0, 0, 1 / 24])]

function reference(z, T)
    collect(integrate(ODEProblem(vector_field!, (0.0, T), 1e-3, z), Gauss(4)).q[end])
end

function iterate_map(f, z, n)
    for _ in 1:n
        z = f(z)
    end
    z
end

function symplecticity_defect(f, z)
    (A = ForwardDiff.jacobian(f, z); n = length(z) ÷ 2;
        opnorm(A' * Jmat(n) * A - Jmat(n)))
end

@testset "Ridge" begin
    r = Ridge([1, 2], [0.5, -1, 2])
    @test r isa Ridge{Float64}
    u = 0.3 + 2 * 0.7
    @test r([0.3, 0.7]) ≈ 0.5u - u^2 + 2u^3
    @test_throws ArgumentError Ridge([1, 2, 3], [1.0])
    @test_throws ArgumentError Ridge([0, 0], [1.0])
    @test_throws ArgumentError Ridge([1, 0], Float64[])
    # the four ridges of the oscillator add up to H - 1/2
    for z in ([0.3, -1.2], [2.0, 0.5], [-1.0, -3.0])
        @test sum(r(z) for r in ridges) ≈ H(z) - 1 / 2
    end
end

@testset "one gradient layer per ridge in direction (a, 0) or (0, b), three otherwise" begin
    # the three cases on two degrees of freedom: w = (0, b), w = (a, 0) and a general w
    for (w, layers) in (([0, 0, 0.7, -0.4], (GradientLayerQ,)), (
        [1.2, -0.5, 0, 0], (GradientLayerP,)),
        ([0.8, -0.3, 0.5, 1.1], (LinearLayerQ, GradientLayerP, LinearLayerQ)))
        r = Ridge(w, [0.3, -0.2, 0.5, 0.1])
        arch = ClosedFormSympNet([r])
        @test arch.stages == [(1, 1.0)]
        model = Chain(arch)
        @test length(model.layers) == length(layers)
        @test all(map((l, L) -> l isa L, model.layers, layers))
        for z in ([0.2, -0.4, 0.9, 0.1], [-1.5, 0.3, 0.2, 2.0]), t in (0.37, -1.1)

            @test model(z, closed_form_parameters(arch, t)) ≈ shear(r, z, t) atol = 1e-14
        end
    end
    # a linear profile gives a gradient layer with one neuron and a constant shift
    r = Ridge([1.0, 2.0], [3.0])
    @test Chain(ClosedFormSympNet([r]))([0.5, 0.5], closed_form_parameters(ClosedFormSympNet([r]), 0.1)) ≈
          shear(r, [0.5, 0.5], 0.1)
end

@testset "the network is GeometricIntegrators' $(composition) splitting of the ridge flows" for (
    composition, method) in ((:strang, Strang()), (:triple_jump, TripleJump()))
    vs = Tuple((v, t, z, params) -> (
                   v .= dφ(r, dot(r.direction, z)) * Jmat(1) * r.direction; nothing)
    for r in ridges)
    qs = Tuple((z₁, t₁, z₀, t₀, params) -> (z₁ .= shear(r, z₀, t₁ - t₀); nothing)
    for r in ridges)
    arch = ClosedFormSympNet(ridges; composition = composition)
    for h in (0.1, 0.01), z in ([0.3, -1.2], [0.0, -3.0])

        splitting = collect(integrate(SODEProblem(vs, qs, (0.0, h), h, z), method).q[end])
        @test closed_form_network(arch, h)(z) ≈ splitting atol = 1e-14
    end
end

@testset "Strang and the triple jump converge with orders two and four" begin
    z₀, T = [0.5, -0.5], 1.0
    ref = reference(z₀, T)
    error(composition, h) = norm(iterate_map(
        closed_form_network(ClosedFormSympNet(ridges; composition = composition), h), z₀,
        round(Int, T / h)) - ref)
    for (composition, order) in ((:strang, 2), (:triple_jump, 4))
        e₁, e₂ = error(composition, 0.1), error(composition, 0.05)
        @test log2(e₁ / e₂) ≈ order atol = 0.1
    end
end

@testset "the network is symplectic and is the identity at t = 0" begin
    for composition in (:strang, :triple_jump), z in ([0.4, -0.7], [-2.0, 1.5])

        @test symplecticity_defect(closed_form_network(ClosedFormSympNet(ridges; composition), 0.1), z) <
              1e-13
    end
    arch₂ = ClosedFormSympNet([
        Ridge([0.8, -0.3, 0.5, 1.1], [0, 1, -0.5]), Ridge([0, 0, 1, 2], [0, 0, 1]),
        Ridge([1, 0, 0, 0], [0, 1 / 2, 0, 1 / 4])])
    @test symplecticity_defect(closed_form_network(arch₂, 0.2), [0.3, -0.2, 0.5, 0.7]) <
          1e-13

    # with any scales the network for t = 0 is the identity
    arch = ClosedFormSympNet(ridges)
    rng = Random.Xoshiro(123)
    scales = [randn(rng) for _ in closed_form_scales(arch)]
    @test Chain(arch)([0.3, -1.2], closed_form_parameters(arch, 0.0, scales)) ≈ [0.3, -1.2]
    @test_throws DimensionMismatch closed_form_parameters(arch, 0.1, scales[2:end])
end

@testset "argument checks of ClosedFormSympNet" begin
    @test_throws ArgumentError ClosedFormSympNet(Ridge{Float64}[])
    @test_throws ArgumentError ClosedFormSympNet([
        Ridge([1, 0], [1.0]), Ridge([1, 0, 0, 0], [1.0])])
    @test_throws ArgumentError ClosedFormSympNet(ridges; composition = :yoshida)
    # d > 1 biases of [0, 0] coincide; a linear profile has the one bias 0 for any bias_bound
    @test_throws ArgumentError ClosedFormSympNet([Ridge([1, 0], [0, 1 / 2])]; bias_bound = 0)
    r = Ridge([1.0, 2.0], [3.0])
    arch = ClosedFormSympNet([r]; bias_bound = 0)
    @test Chain(arch)([0.5, 0.5], closed_form_parameters(arch, 0.1)) ≈
          shear(r, [0.5, 0.5], 0.1)
end

@testset "the shear does not depend on bias_bound" begin
    r = Ridge([0.8, -0.3, 0.5, 1.1], [0.3, -0.2, 0.5, 0.1])
    z = [0.2, -0.4, 0.9, 0.1]
    for β in (0.5, 3.0, -1.0)
        arch = ClosedFormSympNet([r]; bias_bound = β)
        @test arch.bias_bound == β
        @test Chain(arch)(z, closed_form_parameters(arch, 0.37)) ≈ shear(r, z, 0.37) atol = 1e-13
    end
end

@testset "the Gauss–Legendre rule with r nodes integrates degree 2r - 1 exactly" begin
    for r in (1, 4, 8)
        β, w = GeometricMachineLearning._gauss_legendre(Float64, r)
        @test all(0 .< β .< 1)
        @test sum(w .* β .^ (2r - 1)) ≈ 1 / (2r) atol = 1e-14
        @test abs(sum(w .* β .^ (2r)) - 1 / (2r + 1)) > 1e-12
    end
end

@testset "variational_step solves its system and improves on the closed-form step" begin
    arch = ClosedFormSympNet(ridges)
    h = 0.1
    nn = closed_form_network(arch, h)
    # From (0, -3), on the level set H = 5, the first ridge acts trivially on the first step (φ₁'(0) = 0), and
    # the Jacobian of the system is singular there. On the second step from (0.5, -0.5) the step weights are
    # close to undetermined: Newton's method stops at its limit of 1000 iterations with a residual near 1e-10,
    # and warns.
    for z in ([0.5, -0.5], [0.0, -3.0])
        ref = reference(z, 2h)
        step = variational_step(arch, z, h)
        @test step.residual < 1e-8
        step₂ = variational_step(arch, step.z, h)
        @test step₂.residual < 1e-8
        @test norm(step₂.z - ref) < norm(iterate_map(nn, z, 2) - ref) / 10
    end
end

@testset "collocation of Hamilton's equations refines the scales" begin
    # The network t ↦ Φ(t) is asked to satisfy ∂ₜΦ(t)(z) = J∇H(Φ(t)(z)) at the Gauss nodes of [0, h] and at
    # sample states z. No trajectories are used. Only the scales are refined, so Φ(0) stays the identity.
    arch = ClosedFormSympNet(ridges)
    model = Chain(arch)
    h = 0.1
    β, w = GeometricMachineLearning._gauss_legendre(Float64, 4)
    samples = [[q, p]
               for q in range(-2, 2; length = 9), p in range(-3.5, 3.5; length = 11)
               if 2 ≤ H([q, p]) ≤ 8]
    function loss(scales)
        s = zero(eltype(scales))
        for z in samples, (βj, wj) in zip(β, w)

            Φ(t) = model(z, closed_form_parameters(arch, t, scales))
            s += wj * sum(abs2, ForwardDiff.derivative(Φ, h * βj) -
                           Jmat(1) * ForwardDiff.gradient(H, Φ(h * βj)))
        end
        s / length(samples)
    end
    trajectory_error(scales) = (T = 10.0; z₀ = [0.0, -3.0];
        norm(iterate_map(z -> model(z, closed_form_parameters(arch, h, scales)), z₀, round(Int, T /
                                                                                                h)) -
             reference(z₀, T)))

    scales₀ = closed_form_scales(arch)
    scales = copy(scales₀)
    solve!(scales, OptimizerState(BFGS(), scales),
        Optimizer(scales, loss; algorithm = BFGS(), max_iterations = 30))
    @test loss(scales) < loss(scales₀) / 10
    @test trajectory_error(scales) < trajectory_error(scales₀) / 2
end
