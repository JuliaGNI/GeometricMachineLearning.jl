# SympNets with Weights in Closed Form

A [`SympNet`](@ref) is usually trained on trajectories of the system it approximates. If the Hamiltonian
``H`` is known and is a sum of *ridges*,

```math
H(z) = \sum_{i=1}^N \phi_i(w_i^Tz), \qquad w_i\in\mathbb{R}^{2n},
```

a SympNet for its flow can be written down without any training. As ``w_i^T\mathbb{J}w_i = 0``, the value
``w_i^Tz`` is constant along the flow of ``\phi_i(w_i^Tz)``, which is therefore the shear

```math
z \mapsto z + t\,\phi_i'(w_i^Tz)\,\mathbb{J}w_i.
```

For ``w_i = (a, 0)`` this is a [`GradientLayerP`](@ref), ``p \mapsto p - t\,\phi_i'(a^Tq)\,a``, for
``w_i = (0, b)`` a [`GradientLayerQ`](@ref), and for any other direction a gradient layer between two
[`LinearLayerQ`](@ref)s that turn ``w_i`` into ``(a, 0)``, or, where ``b`` is the larger half, between two
[`LinearLayerP`](@ref)s that turn it into ``(0, b)``. For a polynomial profile ``\phi_i`` of degree ``d``
the weights of the gradient layer follow from one small linear solve: with the activation ``x \mapsto x^{d-1}``
and ``d`` distinct biases ``\beta_j``, the identity ``\phi_i'(u) = \sum_j\alpha_j(u + \beta_j)^{d-1}`` holds for
all ``u``, and the scales of the layer are ``\mp{}t\alpha_j``. A Strang or triple-jump composition of the
shears is then a SympNet for the time step ``h`` that is an explicit symplectic integrator of order two or
four. [`ClosedFormSympNet`](@ref GeometricMachineLearning.ClosedFormSympNet) builds this network from a
vector of [`Ridge`](@ref GeometricMachineLearning.Ridge)s.

## A nonseparable oscillator

The Hamiltonian

```math
H(q, p) = \frac{1}{2}(q^2 + 1)(p^2 + 1)
```

is not separable, and its flow has no explicit symplectic integrator of the usual kind. With
``12q^2p^2 = (q + p)^4 + (q - p)^4 - 2q^4 - 2p^4``, the dynamics of ``H`` are those of four ridges:

```math
H(q, p) - \frac{1}{2} = \frac{q^2}{2} - \frac{q^4}{12} + \frac{p^2}{2} - \frac{p^4}{12} + \frac{(q + p)^4}{24}
+ \frac{(q - p)^4}{24}.
```

```@example closed_form
using GeometricMachineLearning
using GeometricMachineLearning: Ridge, ClosedFormSympNet, closed_form_network, closed_form_scales,
                                closed_form_parameters, variational_step

H(z) = (z[1]^2 + 1) * (z[2]^2 + 1) / 2
ridges = [Ridge([1, 0], [0, 1 / 2, 0, -1 / 12]), Ridge([0, 1], [0, 1 / 2, 0, -1 / 12]),
    Ridge([1, 1], [0, 0, 0, 1 / 24]), Ridge([1, -1], [0, 0, 0, 1 / 24])]

arch = ClosedFormSympNet(ridges)
Chain(arch).layers
```

The Strang composition runs the ridges ``1, 2, 3`` for ``h/2``, ridge ``4`` for ``h``, and ridges ``3, 2, 1``
for ``h/2``, so the chain has seven gradient layers, and each shear of a ridge in the direction ``(1, 1)`` or
``(1, -1)`` adds two linear layers. The network for one time step is a `NeuralNetwork` like any other, and
`integrate` iterates it:

```@example closed_form
using GeometricIntegrators: ODEProblem, Gauss, integrate as integrate_ode

vector_field!(v, t, z, params) = (v[1] = z[2] * (z[1]^2 + 1); v[2] = -z[1] * (z[2]^2 + 1); nothing)
reference(z, T) = collect(integrate_ode(ODEProblem(vector_field!, (0.0, T), 1e-3, z), Gauss(4)).q[end])

z₀, T = [0.5, -0.5], 1.0
errors = map((:strang, :triple_jump)) do composition
    map((0.1, 0.05, 0.025)) do h
        nn = closed_form_network(ClosedFormSympNet(ridges; composition), h)
        trajectory = integrate(nn, z₀; n_points = round(Int, T / h) + 1)
        sqrt(sum(abs2, trajectory[:, end] - reference(z₀, T)))
    end
end
```

Halving the time step divides the error by four for the Strang composition and by sixteen for the triple
jump.

## Refining the weights

The scales of the gradient layers are the only parameters that depend on the time, and they are linear in it:
[`closed_form_scales`](@ref GeometricMachineLearning.closed_form_scales) returns them for ``t = 1``, and
[`closed_form_parameters`](@ref GeometricMachineLearning.closed_form_parameters) the parameters of
``\Phi(t)`` for any ``t`` and any scales. The curve ``t \mapsto \Phi(t)(z)`` starts at ``z`` for all scales, so
the closed-form scales can serve as the starting point of a refinement that uses the equations of motion and no
trajectories. Two such refinements follow.

### A variational step

[`variational_step`](@ref GeometricMachineLearning.variational_step) takes the curve
``t \mapsto \Phi_\lambda(t)(\zeta)`` as the ansatz of a discrete action on one step, where ``\lambda_k``
multiplies the closed-form scales of the ``k``-th gradient layer, and solves the discrete Euler-Lagrange
equations with Newton's method. The map is symplectic up to the residual of the solve, as it comes from a
discrete action, but it is implicit.
On the level set ``H = 5``, where the closed-form network is far from the flow at ``h = 0.1``:

```@example closed_form
h, z = 0.1, [0.0, -3.0]
nn = closed_form_network(arch, h)
step = variational_step(arch, z, h)
(variational = sqrt(sum(abs2, step.z - reference(z, h))),
    closed_form = sqrt(sum(abs2, nn(z) - reference(z, h))), residual = step.residual,
    converged = step.converged)
```

The step weights are in general not unique, since on a short step the curve depends on few combinations of them;
the docstring of `variational_step` describes what this means for Newton's method. Where the solve does not
reduce the residual to ``\sqrt{\varepsilon}`` times that of the initial guess, `variational_step` returns the
closed-form step and `converged = false`. Next to this initial state,
from ``(10^{-4}, -3)``, Newton's method stops at its iteration limit far from a solution, and the step is the
closed-form one:

```@example closed_form
step = variational_step(arch, [1e-4, -3.0], h)
(step.converged, step.z == nn([1e-4, -3.0]))
```

### Collocation

Instead of solving a system in every step, the scales can be refined once, by asking the network
``t \mapsto \Phi(t)`` to satisfy Hamilton's equations ``\partial_t\Phi(t)(z) = \mathbb{J}\nabla{}H(\Phi(t)(z))``
at the Gauss nodes of ``[0, h]`` and at sample states ``z`` in the region of phase space of interest. The loss
is minimised with BFGS from `GeometricOptimizers`:

```@example closed_form
using ForwardDiff
using GeometricOptimizers: Optimizer, OptimizerState, BFGS, solve!

model = Chain(arch)
J = [0 1; -1 0]
nodes, weights = [0.5 - sqrt(3) / 6, 0.5 + sqrt(3) / 6], [0.5, 0.5]   # Gauss–Legendre on [0, 1]
samples = [[q, p] for q in range(-2, 2; length = 9), p in range(-3.5, 3.5; length = 11) if 2 ≤ H([q, p]) ≤ 8]

function collocation_loss(scales)
    s = zero(eltype(scales))
    for z in samples, (β, w) in zip(nodes, weights)
        Φ(t) = model(z, closed_form_parameters(arch, t, scales))
        s += w * sum(abs2, ForwardDiff.derivative(Φ, h * β) - J * ForwardDiff.gradient(H, Φ(h * β)))
    end
    s / length(samples)
end

scales₀ = closed_form_scales(arch)
scales = copy(scales₀)
solve!(scales, OptimizerState(BFGS(), scales),
    Optimizer(scales, collocation_loss; algorithm = BFGS(), max_iterations = 30))

function trajectory_error(scales; z₀ = [0.0, -3.0], T = 10.0)
    ps = closed_form_parameters(arch, h, scales)
    z = z₀
    for _ in 1:round(Int, T / h)
        z = model(z, ps)
    end
    sqrt(sum(abs2, z - reference(z₀, T)))
end

(loss = (collocation_loss(scales₀), collocation_loss(scales)),
    error_at_T = (trajectory_error(scales₀), trajectory_error(scales)))
```

The refined network is still an explicit symplectic map, and it is determined from ``H`` alone.

## Library Functions

```@docs
GeometricMachineLearning.Ridge
GeometricMachineLearning.ClosedFormSympNet
GeometricMachineLearning.closed_form_scales
GeometricMachineLearning.closed_form_parameters
GeometricMachineLearning.closed_form_network
GeometricMachineLearning.variational_step
```
