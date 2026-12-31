- **`scripts/reproduction/volume_preserving_feedforward/rigid_body.jl` passes the state vector
  `ic.q` to `GeometricProblems.RigidBody.odeproblem`.** `numerical_solution` passed the named
  tuple `ic`, which `odeproblem` rejects as a state vector of length 1; the script now runs end to
  end in smoke mode (#447). `abc_flow.jl` in the same directory passes `ic.q` to
  `ABCFlow.odeproblem` too, which accepts the named tuple only because it does not check the
  length of the state vector.
