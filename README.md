<picture>
  <source media="(prefers-color-scheme: light)" srcset="https://github.com/JuliaGNI/GeometricMachineLearning.jl/assets/55493704/8d6d1410-b857-4e0f-8609-50e43be9a268">
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/JuliaGNI/GeometricMachineLearning.jl/assets/55493704/014929d1-2297-4b2c-9359-58cadbb03a0e">
  <img alt="Shows a black logo in light color mode and a white one in dark color mode.">
</picture>


[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://juliagni.github.io/GeometricMachineLearning.jl/stable)
[![Latest](https://img.shields.io/badge/docs-latest-blue.svg)](https://juliagni.github.io/GeometricMachineLearning.jl/latest)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![PkgEval Status](https://juliaci.github.io/NanosoldierReports/pkgeval_badges/G/GeometricMachineLearning.svg)](https://juliaci.github.io/NanosoldierReports/pkgeval_badges/G/GeometricMachineLearning.html)
[![Build Status](https://github.com/JuliaGNI/GeometricMachineLearning.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaGNI/GeometricMachineLearning.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaGNI/GeometricMachineLearning.jl/branch/main/graph/badge.svg?token=CFT76RROW2)](https://codecov.io/gh/JuliaGNI/GeometricMachineLearning.jl)

`GeometricMachineLearning.jl` offers a flexible tool for designing neural networks for dynamical systems with geometric structure, such as Hamiltonian (symplectic) or divergence-free (volume-preserving) systems. Hamiltonian and Lagrangian neural networks are in [HamiltonianNeuralNetworks.jl](https://juliagml.github.io/HamiltonianNeuralNetworks.jl/latest/) and [LagrangianNeuralNetworks.jl](https://juliagml.github.io/LagrangianNeuralNetworks.jl/dev/).

At its core every neural network comprises three components: a neural network architecture, a loss function and an optimizer. 

Traditionally, physical properties have been encoded into the loss function (PINN approach), but in `GeometricMachineLearning.jl` this is exclusively done through the architectures and the optimizers of the neural network, thus giving theoretical guarantees that these properties are actually preserved.

The optimizer methods themselves (`GradientMethod`, `MomentumMethod`, `Adam`, the manifold types they act on, and the global sections and retractions that go with them) come from [`GeometricOptimizers.jl`](https://github.com/JuliaGNI/GeometricOptimizers.jl) and are re-exported here. `GeometricMachineLearning.jl` supplies the part that is specific to neural networks: the architectures, the layers, and walking the parameter tree of a network during training.

Using the package is very straightforward and is very flexible with respect to the device `(CPU, CUDA, Metal, ...)` and the type `(Float16, Float32, Float64, ...)` you want to use. The following is a simple example to learn a SympNet on data coming from a pendulum:
```julia
using GeometricMachineLearning
using CUDA # Metal
using CairoMakie

include("scripts/utilities/pendulum.jl")

type = Float32 # Float16 etc.
# get data 
qp_data = map(a -> CuArray(type.(a)), pendulum_data((q=[0.], p=[1.]); timespan=(0.,100.)))
# call the DataLoader
dl = DataLoader(qp_data)

# call the SympNet architecture
gsympnet = GSympNet(dl)

# specify the backend
backend = CUDABackend()

# initialize the network (i.e. the parameters of the network)
g_nn = NeuralNetwork(gsympnet, backend, type)

# set up the optimizer: the method and the step size are keywords
g_opt = TrainingOptimizer(g_nn.params; algorithm = Adam(), linesearch = 1e-3)

const nepochs = 300
const batch_size = 100

# train the network
g_loss_array = train!(g_nn, g_opt, dl, Batch(batch_size), nepochs)

# plot the result
ics = (q=qp_data.q[:,1], p=qp_data.p[:,1])
const steps_to_plot = 200
g_trajectory = integrate(g_nn, ics; n_points = steps_to_plot)
fig = Figure()
ax = Axis(fig[1, 1]; xlabel = "q", ylabel = "p")
lines!(ax, vec(qp_data.q')[1:steps_to_plot], vec(qp_data.p')[1:steps_to_plot]; label = "training data")
lines!(ax, vec(g_trajectory.q'), vec(g_trajectory.p'); label = "G Sympnet")
axislegend(ax)
fig
```
More examples like this can be found in the docs.

### Structure-preserving generalization on the pendulum

Training a `GSympNet` and an unconstrained residual MLP on a short noisy pendulum trajectory
($p_0 = 1.35$, $\Delta t = 0.1$) and rolling both out for 600 steps from a higher-energy initial
condition ($p_0 = 1.55$) shows the advantage of hard-wired symplecticity. The unconstrained
residual MLP collapses back toward the training orbit with ~25% energy error, while `GSympNet`
generalizes smoothly across energies and stays locked on the exact pendulum orbit:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://juliagni.github.io/GeometricFigures.jl/animations/gml/sympnet_pendulum_dark.webp">
  <source media="(prefers-color-scheme: light)" srcset="https://juliagni.github.io/GeometricFigures.jl/animations/gml/sympnet_pendulum_light.webp">
  <img alt="GSympNet versus unconstrained residual MLP rolled out for 600 steps from an out-of-distribution pendulum energy: GSympNet generalizes smoothly along the exact orbit with bounded energy error, while the residual MLP collapses onto the training orbit." src="https://juliagni.github.io/GeometricFigures.jl/animations/gml/sympnet_pendulum_light.webp" width="100%">
</picture>

Reproduce this animation from the repository root (requiring `img2webp` on `PATH`, or pass
`--keyframes-only` for static PNGs):

```sh
julia --startup-file=no --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=scripts scripts/readme_animations.jl --results-dir results
```

## References
- Brantner B. Generalizing Adam to Manifolds for Efficiently Training Transformers. arXiv preprint [arXiv:2305.16901](https://arxiv.org/abs/2305.16901), 2023.
- Brantner B., Kraus M. Symplectic Autoencoders for Model Reduction of Hamiltonian Systems. arXiv preprint [arXiv:2312.10004](https://arxiv.org/abs/2312.10004), 2023.
- Brantner B., Kraus M., Li Z., de Romemont G. Volume-preserving transformers for learning time series data with structure. ESAIM: Proceedings and Surveys 81, 123–144, 2025. [doi:10.1051/proc/202581123](https://doi.org/10.1051/proc/202581123)


## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for git-hook setup.
