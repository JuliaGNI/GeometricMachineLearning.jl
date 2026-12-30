- **`ClosedFormSympNet` builds a SympNet for the flow of a Hamiltonian made of polynomial ridges,
  $H(z) = \sum_i \phi_i(w_i^T z)$, with its weights computed from $H$ and not trained.** Each ridge
  has the exact flow $z \mapsto z + t\,\phi_i'(w_i^T z)\,\mathbb{J}w_i$, which is one
  `GradientLayerQ` or `GradientLayerP` (between two `LinearLayerQ`s for a direction with both a $q$
  and a $p$ part) with the activation $x \mapsto x^{d-1}$ and scales from one small linear solve; a
  Strang (order two) or triple-jump (order four) composition of these layers gives an explicit
  symplectic integrator. `Ridge`, `ClosedFormSympNet`, `closed_form_scales`,
  `closed_form_parameters` and `closed_form_network` are public and not exported. The new
  `variational_step` refines the network per step by a discrete action with the network as ansatz,
  solved by `SimpleSolvers`' Newton method, and the new manual page "SympNets with Weights in
  Closed Form" also refines the scales by collocation of Hamilton's equations. `SimpleSolvers`,
  already loaded through `GeometricOptimizers`, becomes a direct dependency.
