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

## Turaev's construction

The universality of SympNets [jin2020sympnets; Section 4](@cite) is proved through Turaev's theorem
[Turaev:2003; Theorem 2](@cite), whose constructive proof is where sums of ridges arise. The theorem is
stated for the *Hénon-like maps*

```math
\mathcal{H}[V]: (q, p) \mapsto (p, -q + \nabla{}V(p)), \qquad V:\mathbb{R}^n\to\mathbb{R},
```

which are symplectic for every ``V``. The estimate in the proof of Turaev's theorem that bounds the
error of a composition of layers by a weighted sum of the errors of the layers does not hold in ``C^r`` for
``r\geq1``, even after a missing term is added, and a counterexample with ``r = 1`` and two layers is given in
[janik2025time; Section 3](@cite). The derivatives of a composition carry the further terms of Faà di Bruno's
formula; the correction keeps the partial compositions in a compact neighbourhood of the exact orbit and their
derivatives in a compact set, and bounds these terms with constants that depend on the two sets
[janik2025time; Lemmas 2 to 5](@cite). The resulting estimate, whose constant does not depend on the number of
layers [janik2025time; Theorem 3 and Corollary 2](@cite), takes the place of Turaev's, and the rest of the proof
is unchanged.

```@eval
Main.theorem(raw"""Let ``U\subset\mathbb{R}^{2n}`` be an open ball, ``r\geq1``, and ``F:U\to\mathbb{R}^{2n}`` a symplectic map of class ``C^r``. For every compact set ``W\subset{}U`` and every ``\varepsilon > 0`` there are polynomials ``V_1, \ldots, V_m`` on ``\mathbb{R}^n`` such that
""" * Main.indentation * raw"""```math
""" * Main.indentation * raw"""\|F - \mathcal{H}[V_m]\circ\cdots\circ\mathcal{H}[V_1]\|_{C^r(W)} < \varepsilon.
""" * Main.indentation * raw"""```"""; name = "Turaev")
```

```@eval
Main.proof(raw"""The proof of Turaev's theorem is constructive; we give its steps and leave the estimates to the reference. On ``W``, ``F`` is approximated by a composition of time-``\tau`` maps of polynomial Hamiltonians ``H``, so, with the corrected estimate for compositions stated above the theorem, it suffices to approximate the time-``\tau`` map of such an ``H`` by Hénon-like maps up to ``O(\tau^2)``.

""" * Main.indentation * raw"""Let ``\Omega = \mathrm{diag}(\Omega_j)`` with positive integers ``\Omega_j``, let ``H_0(q, p) = \frac{1}{2}|p|^2 + \frac{1}{2}q^T\Omega^2q``, and let ``R(s)`` be the time-``s`` map of ``H_0``. As the ``\Omega_j`` are integers, ``R(2\pi)`` is the identity. Let ``K(q, p, s) = H_0(q, p) + \tau{}V(q, s)``, with a potential ``V`` that is ``2\pi``-periodic in ``s``. The *interaction picture* writes a solution of ``K`` as ``z(s) = R(s)\xi(s)``. Since ``R(s)`` is linear and symplectic, ``\xi`` solves
""" * Main.indentation * raw"""```math
""" * Main.indentation * raw"""\dot{\xi} = \tau\,\mathbb{J}\nabla_\xi\big(V(R(s)\xi, s)\big),
""" * Main.indentation * raw"""```
""" * Main.indentation * raw"""where ``V(z, s)`` depends on ``z`` only through ``q``. The variable ``\xi`` moves at speed ``O(\tau)``, so over one period
""" * Main.indentation * raw"""```math
""" * Main.indentation * raw"""\xi(2\pi) = \xi(0) + 2\pi\tau\,\mathbb{J}\nabla\bar{V}(\xi(0)) + O(\tau^2), \qquad \bar{V}(\xi) = \frac{1}{2\pi}\int_0^{2\pi}V(R(s)\xi, s)\,ds,
""" * Main.indentation * raw"""```
""" * Main.indentation * raw"""and ``z(2\pi) = \xi(2\pi)``. Hence the time-``2\pi`` map of ``K`` is the time-``2\pi\tau`` map of ``\bar{V}`` up to ``O(\tau^2)``. For frequencies ``\Omega_j`` chosen according to the degree of ``H``, a potential ``V(q, s) = \sum_k a_k(s)q^k`` with ``2\pi\bar{V} = H`` is found in closed form, with one linear solve with a Gram matrix for each multidegree ``k``. The time-``2\pi`` map of ``K`` is then the time-``\tau`` map of ``H`` up to ``O(\tau^2)``.

""" * Main.indentation * raw"""Last, the time-``2\pi`` map of ``K`` is split into symplectic Euler steps of size ``\delta``, small enough that the splitting error stays of order ``\tau^2``. Each step is the linear shear ``q \mapsto q + \delta{}p`` followed by the polynomial shear
""" * Main.indentation * raw"""```math
""" * Main.indentation * raw"""p \mapsto p - \delta\nabla_q\big(\tfrac{1}{2}q^T\Omega^2q + \tau{}V(q, s_i)\big).
""" * Main.indentation * raw"""```
""" * Main.indentation * raw"""As ``\mathcal{H}[0]^2 = -\mathrm{id}``, a shear ``p \mapsto p - \nabla{}G(q)`` equals ``\mathcal{H}[0]^2\circ\mathcal{H}[\tilde{G}]\circ\mathcal{H}[0]`` with ``\tilde{G}(x) = -G(-x)``, and conjugating it, ``\mathcal{H}[0]^{-1}\circ(\cdot)\circ\mathcal{H}[0]``, gives the shear ``q \mapsto q + \nabla{}G(p)``. So every step is a composition of Hénon-like maps with polynomial potentials, and in a SympNet it is a composition of linear and gradient layers.""")
```

A potential term ``\phi(a^Tq)`` at time ``s`` is, in the variable ``\xi``, the ridge
``\phi\big((R(s)^T(a, 0))^T\xi\big)``, whose direction ``R(s)^T(a, 0)`` rotates through the ``(q, p)``-planes,
and the average ``\bar{V}`` superposes ridges in a continuum of directions. A quadrature of the average
replaces this continuum by finitely many directions ``w_i``, which gives a Hamiltonian that is a sum of
ridges as above, and the exact shears of these ridges are the layers that `ClosedFormSympNet` composes.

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
