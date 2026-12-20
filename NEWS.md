# ProximalBase.jl release notes

## v0.6.0

ProximalBase 0.6 is a breaking release. The package was reduced to a minimal
core of function objects, oracles and iterate storage
([#850](https://github.com/mlakolar/ProximalBase.jl/pull/850)), and a subset of
the 0.5 families was then restored with explicit numerical contracts. Of the 152
names exported by v0.5.4, 61 remain exported; 91 are removed and 8 are new.
Several retained functions change signatures, argument checks or results.
Read the [migration guide](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/)
before upgrading.

### Breaking changes

#### Removed exported names

The following names exported by v0.5.4 are no longer defined. See
[Retained and removed scope](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Retained-and-removed-scope)
and [Names, coordinates and writes](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Names,-coordinates-and-writes).

- Iterates: `AtomIterate`, `atom`. Use `BlockIterate`, `blockview` and
  `blockindices`; there are no aliases.
- Losses: `GLMLoss`, `HuberLoss`, `CheckLoss`, `HingeLoss`,
  `EpsInsensitiveLoss`.
- Penalties: `NormL1Fused`, `FusedLasso`, `TotalVariation1D`, `SLOPE`,
  `NuclearNorm`, `TracePSD`, `SingularValue`, `NegEntropy`, `KLDivergence`,
  `NegLog`, `Berhu`, `CappedL1`, `LogPenalty`, `NormLq`, `GroupMCP`,
  `GroupSCAD`. `GroupMCP` and `GroupSCAD` are planned for 0.7.
- Indicators: `IndSimplex`, `IndIntersection`, `IndHyperplane`,
  `IndHalfspace`, `IndAffine`, `IndPSD`, `IndBallRank`, `IndIsotonic`,
  `IndSphereL2`, `IndBallGroupL0`, `IndPattern`, `IndBanded`, `IndToeplitz`.
- Wrappers and compositions: `Tilt`, `Translate`, `Conjugate`, `SeparableSum`,
  `Sum`, `Constrained`, `Spectral`, `MoreauEnvelope`, `Precompose`,
  `Regularize`, `SliceSum`, `FiberSum`. `Scaled` remains. To evaluate
  `f(x) + g(x)`, keep two function objects and add their values.
- Coordinate and second-order interface: `prox_entry`, `prox_coordinate!`,
  `gradient_mapping`, `gradient_mapping!`, `hashessian`, `hessian_vec`,
  `hessian_vec!`, `quadratic_model`, `quadratic_model!`,
  `coordinate_lipschitz`, `coordinate_lipschitz!`, `lla_weight`,
  `lla_weights`, `lla_weights!`. Replace `prox_entry(f, v, i, γ)` with
  `prox_block(f, v, i, γ)`. Replace `prox_coordinate!` with a pure
  `prox_block`/`prox_block!` result that you then write through the public
  storage operations. Gradient mappings, coordinate curvatures and
  working-set policies belong in solver code.
- The 0.4 interface, deprecated in 0.5, is removed: `DifferentiableFunction`,
  `ProximableFunction`, `ProxZero`, `ProxL1`, `ProxL2`, `ProxGroupL2`,
  `ProxNuclear`, `ProxL1Fused`, `ProxGaussLikelihood`, `ProxL2Sq`, `L2Loss`,
  `value`, `cdprox!`, `numCoordinates`, `numActive`, `activeCoordinate`,
  `isActive`, `ind2subLowerTriangular`, `sub2indLowerTriangular`,
  `proxL1Fused`, `shrinkL2!`, `A_mul_B_row`, `At_mul_B_row`,
  `At_mul_B_group!`, `A_mul_B_group!`, `A_mul_X_mul_B`, `A_mul_X_mul_B_rc`,
  `A_mul_UUt_mul_B`, `A_mul_UUt_mul_B_rc`. So are the deprecated
  function-first methods `prox!(f, y, x, γ)`, `gradient!(f, g, x)` and
  `value_and_gradient!(f, g, x)`, and the deprecated field name `λ` for the
  weights of `NormL1` and `GroupNormL2` (use `w`). The replacements given by the
  0.5 deprecation warnings still apply.

#### Removed qualified names

v0.5.4 declared no names `public`, but its manual documented these qualified
names. They are no longer defined.

- The scalar-loss interface: `ProximalBase.ScalarLoss`, `ProximalBase.Squared`,
  `ProximalBase.Logistic`, `ProximalBase.Poisson`, `ProximalBase.Huber`,
  `ProximalBase.SquaredHinge`, `ProximalBase.SmoothCheck`,
  `ProximalBase.ConvolutionCheck`, `ProximalBase.Smoothed`,
  `ProximalBase.deriv`, `ProximalBase.deriv2`, `ProximalBase.curvature` and
  `ProximalBase.value_and_deriv`
  ([#916](https://github.com/mlakolar/ProximalBase.jl/issues/916)). Use
  `LeastSquaresLoss` and its predictor and residual operations, or
  `SqrNormL2`, or implement the `AbstractFunction` interface. See
  [Removed scalar-loss interface](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Removed-scalar-loss-interface-(0.6,-breaking)).
- The testing module `ProximalBase.Testing` (`test_prox`, `test_gradient`,
  `test_separable`, `test_conjugate`, `test_kkt`, `test_traits`,
  `allocations`, `brute_force_prox`) and the `Test` extension that provided
  its checks.
- The compatibility alias `ProximalBase.AbstractGroupNorm` and the type
  `ProximalBase.AbstractGroupPenalty`.

#### Removed extensions and weak dependencies

The GPU extension `ProximalBaseGPUArraysCoreExt` and the extension
`ProximalBaseTestExt` are removed, together with the weak dependencies
`Adapt`, `GPUArraysCore` and `Test`. GPU arrays are not supported in 0.6.

#### Iterates

- `SymmetricSparseIterate` is no longer an `AbstractMatrix`, and `x[k]` with
  one index throws an `ArgumentError`. Use `coordinates(x)` for the variables
  and the read-only `matrixview(x)` for matrix operations; `x[i, j]` still
  works.
- `nnz` is still exported from SparseArrays but has no method for
  `SparseIterate` or `SymmetricSparseIterate`. Use `nactive`,
  `activecoordinates` and `activevalues`.
- See [Names, coordinates and writes](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Names,-coordinates-and-writes)
  for broadcasting, `fill!` and copies of iterates.

#### `kkt_violation`

- The four-argument form `kkt_violation(g, v, x, k)` now reads the point. At a
  zero coordinate or group it is the signed screen as before; at a nonzero one
  it is a nonnegative stationarity mismatch. Result types follow
  `float(promote_type(eltype(v), eltype(x)))`.
  - Coordinate methods (`NormL1`, `NormL1Nonneg`, `ElasticNet`,
    `ZeroFunction`, `LinearFunction`, `SqrNormL2` and their `Scaled` forms):
    v0.5.4 returned the screen of the coordinate assumed zero. For that old
    value, call the three-argument screen `kkt_violation(g, v, i)`.
  - Group methods (`GroupNormL2`, `GroupNormLinf`, `SparseGroupNormL2`):
    v0.5.4 already read the point, but at a nonzero group returned `abs(v[i])`
    (`abs(v[i]) - λ1` for `SparseGroupNormL2`) for an array point, and the
    group screen for an `AtomIterate` point; 0.6 returns the block
    subgradient distance. For example,
    `kkt_violation(GroupNormL2(1.0, [1:2]), [2.0, 4.0], [1.0, 0.0], 1)` was
    `2.0` and is about `5.259`. There is no three-argument replacement for
    groups; a caller that needs the old score computes it directly.

  See
  [The four-argument `kkt_violation` reads the point](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#The-four-argument-kkt_violation-reads-the-point-(0.6,-breaking)).
- `kkt_violation` is no longer defined for `SCAD`, `MCP` or `IndBox` (including
  `IndBallLinf`), and `IndNonnegative` keeps only the three-argument screen.
- The three-argument and four-argument forms for `NormL2` and `NormLinf` throw
  an `ArgumentError` that names the new full-point form (they were a
  `MethodError`). The three-argument form for `GroupNormL2`, `GroupNormLinf`
  and `SparseGroupNormL2` throws an `ArgumentError`.

#### `Scaled` built-in indicators

`Scaled(f, α)`, `α * f` and `f * α` return `f` itself for `IndBallL0`,
`IndBallL1`, `IndBallL2`, `IndBox` (including `IndBallLinf`) and
`IndNonnegative`, for every nonnegative `α` including `Inf`
([#1080](https://github.com/mlakolar/ProximalBase.jl/issues/1080)). In v0.5.4 a
positive factor produced a `Scaled` wrapper. Code that tests `isa Scaled` or
reads `.f` or `.α` of the result must change. Negative, `NaN` and `-Inf`
factors throw `ArgumentError`. See
[Scaled built-in indicators are the indicators](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Scaled-built-in-indicators-are-the-indicators-(0.6,-breaking)).

#### Constructors and signatures

- `LogisticLoss` and `PoissonLoss` are standalone types, not `GLMLoss`
  specializations. Neither has `restrict` or `lipschitz` methods.
  - `LogisticLoss(y, X; weights, offset)` takes homogeneous strided `Float32`
    or `Float64` vectors and a strided or CSC design, and requires finite
    responses in `[0, 1]` (v0.5.4 accepted integer and out-of-range
    responses). See [Logistic regression](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Logistic-regression).
  - `PoissonLoss(y, X)` accepts dense `Float64` data only and has no `weights`
    or `offset` keyword. See [Poisson regression](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Poisson-regression).
- `KronQuadratic(A, B, C)` requires `A`, `B` and `C` of one element type,
  `Float32` or `Float64`, and no longer accepts the vector argument `vec(X)`.
- `SparseGroupNormL2` no longer accepts a per-group step array and has no
  `restrict` method. Use `prox_block!(out, f, u, k, γ)` with one scalar step.
  See [Sparse group lasso](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Sparse-group-lasso).
- `restrict` is no longer defined for `GroupNormL2` and `GroupNormLinf`.
- `IndBallL0` on a dense `Symmetric` matrix or a `SymmetricSparseIterate`
  counts an off-diagonal pair as two entries (v0.5.4 counted it once) and, by
  default, counts nonzero diagonal entries. For a limit of `k_edges` off-diagonal pairs with an
  unrestricted diagonal, use `IndBallL0(2*k_edges; diagonal = false)`.
  See [Restored functions](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Restored-functions).

#### Argument checks, traits and proximal domains

- `LinearFunction(c, d)` requires `size(c) == size(x)` and throws
  `DimensionMismatch` otherwise; v0.5.4 accepted a vector `c` with a matrix `x`
  of the same length. Reshape once with `reshape(c, size(x))`. See
  [Changed argument checks](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Changed-argument-checks).
- A negative or `NaN` scalar step to `prox`, `prox!` or `value_and_prox!`
  throws `ArgumentError` before writing for `NormL0`, `NormL1Nonneg`,
  `ElasticNet`, `MCP`, `SCAD`, `NormL2`, `NormLinf`, `GroupNormL2`,
  `GroupNormLinf`, `SparseGroupNormL2` and every built-in indicator; v0.5.4
  applied the arithmetic. `NormL1` does not check the step, and
  `QuadraticFunction` has the separate domain check below.
- `isconvex` of `QuadraticFunction` (and of `Scaled` of it) and of
  `KronQuadratic` is `false`, since positive semidefiniteness is not checked.
- The proximal operator of `QuadraticFunction` throws `DomainError` before
  writing when the smallest cached eigenvalue `λmin` is negative and
  `γ·(-λmin)` is not below 1. See
  [Changed traits and proximal domains](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Changed-traits-and-proximal-domains).

#### Numerical results

- `NormL1(Inf, w)` at step `γ = 0` returns `+0` where `w[i] > 0`; v0.5.4
  returned the input. `ElasticNet` with an infinite `λ1` follows the same rule.
  Two further examples: at a finite level, `γ = 0` and a finite input, an
  infinite weight gives `+0` (v0.5.4 returned the input); at an infinite level,
  a positive step and a positive weight, a `NaN` or `±Inf` input gives `+0`
  (v0.5.4 gave `NaN`).
- `kkt_violation` of an `ElasticNet` with an infinite `λ2` is `-Inf` at a zero
  coordinate for a finite `v` (v0.5.4: the `NormL1` screen). Mixed-type screens are computed in
  the working type, e.g. `kkt_violation(NormL1(0.1), Float32[1], 1)` is
  `0.9f0` (v0.5.4: the `Float64` `0.9`).
- `LinearFunction(c, d)(x)` at a matrix `SparseIterate` does not read `c` at
  zero entries of `x`, so a `NaN` or infinite coefficient there no longer
  makes the value `NaN`.
- The clip level of the `NormLinf` proximal operator is computed with a
  documented error bound; v0.5.4 could be far from the exact level on large
  groups of nearly equal entries
  ([#1003](https://github.com/mlakolar/ProximalBase.jl/issues/1003)).
- Domain tests are exact. `IndNonnegative` and `NormL1Nonneg` are infinite at
  any negative entry and `IndBallL2` at any point with computed norm above the
  radius; v0.5.4 allowed a small tolerance. A `NaN` entry gives the value
  `NaN` for `IndNonnegative` and `IndBox`.
- Mixed-type calls of `SqrNormL2`, `NormL1` and `NormL1Nonneg` convert levels
  and centers to the working type of the call. For example,
  `NormL1Nonneg(2.0^160)(Float32[2f0^-80])` is `Inf32`. See
  [Mixed-type range in squared and absolute norms](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Mixed-type-range-in-squared-and-absolute-norms-(0.6)).
- Other results can differ from v0.5.4 in the last bits. See
  [Changed numerical results](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Changed-numerical-results)
  and [Restored functions](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/migration/#Restored-functions)
  for the per-family differences.

### New functionality

Compared with v0.5.4:

- `BlockIterate` stores grouped coefficients, with `blockview` and
  `blockindices`, and replaces `AtomIterate`.
- `prox_block(f, v, i, γ)` and `prox_block!(out, f, u, k, γ)` compute
  coordinate and block proximal points without writing to the iterate.
- `matrixview` gives a read-only matrix view of a `SymmetricSparseIterate`;
  `activevalues` returns the stored values of a `SparseIterate` or
  `SymmetricSparseIterate`.
- `SqrtLeastSquaresLoss(Y, X)`, the convex, nonsmooth loss `‖Y - Xβ‖₂`.
- `NormL0(λ; diagonal = false)` penalizes only the off-diagonal entries of a
  matrix and keeps the diagonal in its proximal operator.
- A full-point form `kkt_violation(f, v, x)` for `ZeroFunction`,
  `LinearFunction`, `SqrNormL2`, `QuadraticFunction`, `LeastSquaresLoss`,
  `NormL1`, `NormL1Nonneg`, `ElasticNet`, `NormL2`, `NormLinf`, `GroupNormL2`,
  `GroupNormLinf` and `SparseGroupNormL2`.
- `iszeropreserving` is defined for every built-in function.
- Qualified names, declared `public` on Julia 1.11 and later:
  `ProximalBase.check_parameters`, `ProximalBase.entry_parameters`,
  `ProximalBase.check_symmetric_parameters`, `ProximalBase.samegroups`,
  `ProximalBase.value_from_predictor`,
  `ProximalBase.value_and_gradient_from_predictor!`,
  `ProximalBase.value_from_residual`, `ProximalBase.leastsquares_data` and
  `ProximalBase.kronquadratic_data`.

The 0.6 inventory is `SparseIterate`, `SymmetricSparseIterate`, `BlockIterate`;
`LeastSquaresLoss`, `SqrtLeastSquaresLoss`, `LogisticLoss`, `PoissonLoss`,
`LogDetLoss`, `KronQuadratic`, `QuadraticFunction`; `ZeroFunction`,
`LinearFunction`, `SqrNormL2`; `NormL0`, `NormL1`, `NormL1Nonneg`, `NormL2`,
`NormLinf`, `ElasticNet`, `MCP`, `SCAD`, `GroupNormL2`, `GroupNormLinf`,
`SparseGroupNormL2`; `IndNonnegative`, `IndBox`, `IndBallL0`, `IndBallL1`,
`IndBallL2`, `IndBallLinf`; and `Scaled`. Apart from `BlockIterate` and
`SqrtLeastSquaresLoss`, v0.5.4 already had these families, with the changes
listed above. See the
[function library](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/function_library/).

### Compatibility

- Julia: `julia = "1.10"`, unchanged from v0.5.4. Release validation ran on
  Julia 1.10 and 1.13 on Linux, macOS and Windows.
- Dependencies: `LinearAlgebra`, `PrecompileTools` and `SparseArrays`, with
  the same compat bounds as v0.5.4 (`"1"`).
- Weak dependencies and extensions: none. v0.5.4 had `Adapt` (`"4"`),
  `GPUArraysCore` (`"0.1.6, 0.2"`) and `Test`, with the extensions
  `ProximalBaseGPUArraysCoreExt` and `ProximalBaseTestExt`.

### Known limitations

The manual has no single list of known limitations. The
[numerical contracts](https://mlakolar.github.io/ProximalBase.jl/v0.6.0/spec/)
mark known gaps with the status `limitation` and link each one to its issue.

Full diff: https://github.com/mlakolar/ProximalBase.jl/compare/v0.5.4...v0.6.0
