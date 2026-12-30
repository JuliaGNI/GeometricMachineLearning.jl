- **`ClosedFormSympNet` builds a SympNet for the flow of a Hamiltonian made of polynomial ridges,
  $H(z) = \sum_i \phi_i(w_i^T z)$, with its weights computed from $H$ and not trained.** Each ridge
  has the exact flow $z \mapsto z + t\,\phi_i'(w_i^T z)\,\mathbb{J}w_i$, which is one
  `GradientLayerQ` or `GradientLayerP` with the activation $x \mapsto x^{d-1}$ and scales from one
  small linear solve. For a direction $w = (a, b)$ with both a $q$ part and a $p$ part, the gradient
  layer acts on the larger half: a `GradientLayerP` between two `LinearLayerQ`s if
  $\|a\| \ge \|b\|$, a `GradientLayerQ` between two `LinearLayerP`s if $\|b\| > \|a\|$. A Strang
  (order two) or triple-jump (order four) composition of these layers gives an explicit symplectic
  integrator. `Ridge`, `ClosedFormSympNet`, `closed_form_scales`, `closed_form_parameters` and
  `closed_form_network` are public and not exported. The constructor checks `bias_bound` after its
  conversion to the element type of the ridges. The new `variational_step` refines the network per
  step by a discrete action with the network as ansatz, solved by `SimpleSolvers`' Newton method, and
  returns `(z, residual, converged)`: where `SimpleSolvers` does not report convergence, including at
  its iteration limit, `z` is the closed-form step and `converged` is `false`. The new manual page
  "SympNets with Weights in Closed Form" also refines the scales by collocation of Hamilton's
  equations. `SimpleSolvers`, already loaded through `GeometricOptimizers`, becomes a direct
  dependency.
