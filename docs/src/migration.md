# Compatibility and migration

For terms used in the current manual, see the [Glossary](glossary.md).

This manual describes the minimal core after merged PR #850, based on
`2b373c54`. The full post-#848 implementation and its documentation are
preserved at [`eff21b6d7d33c622313122f46c6ee71693c101ee`](https://github.com/mlakolar/ProximalBase.jl/tree/eff21b6d7d33c622313122f46c6ee71693c101ee)
and `legacy/full`. Those archives are historical references, not a second live
API. ProximalBase 0.6.0 is the first registered release with this scope; the
[release notes](https://github.com/mlakolar/ProximalBase.jl/blob/release/0.6/NEWS.md) list the changes since 0.5.4, including every removed
name.

Statements on this page about what changed, or about behavior "before 0.6",
compare with the registered 0.5.4 release. Comparisons with the archive are
labeled as such: the restored-function table and the passages that name the
archive describe differences from the post-#848 implementation, not from 0.5.4.

## Retained and removed scope

The [#850 reduction](https://github.com/mlakolar/ProximalBase.jl/pull/850) landed on
November 10, 2026 (Pacific time). It removed the other norms, group and nonconvex
penalties, logistic, Poisson and robust-loss families, constraints and indicators,
spectral and nuclear families, generic composition and sum wrappers, LMO,
second-order frameworks and GPU extensions. Among the norms and related penalties,
it retained `NormL1` and `SqrNormL2`. It also retained grouped storage through
`BlockIterate`.

Later changes restored `NormL2` and `GroupNormL2` ([#901](https://github.com/mlakolar/ProximalBase.jl/pull/901)),
`ElasticNet` ([#909](https://github.com/mlakolar/ProximalBase.jl/pull/909)),
`NormL0` ([#951](https://github.com/mlakolar/ProximalBase.jl/issues/951), [restore commit](https://github.com/mlakolar/ProximalBase.jl/commit/fc13ace163d219da0668b7f18be54ce6043edbf7)),
`NormLinf` ([#957](https://github.com/mlakolar/ProximalBase.jl/pull/957)),
`NormL1Nonneg` ([#998](https://github.com/mlakolar/ProximalBase.jl/pull/998)),
`GroupNormLinf` ([#999](https://github.com/mlakolar/ProximalBase.jl/pull/999)),
`SCAD` ([#1043](https://github.com/mlakolar/ProximalBase.jl/pull/1043)),
`MCP` ([#1046](https://github.com/mlakolar/ProximalBase.jl/pull/1046)),
and `SparseGroupNormL2` ([#1076](https://github.com/mlakolar/ProximalBase.jl/pull/1076)).
The group nonconvex penalties `GroupMCP` and `GroupSCAD` are outside the frozen 0.6
inventory; they are assigned to 0.7 development (see [#1204](https://github.com/mlakolar/ProximalBase.jl/issues/1204)).

The restored indicators are `IndNonnegative` ([#996](https://github.com/mlakolar/ProximalBase.jl/pull/996)),
`IndBox` ([#1020](https://github.com/mlakolar/ProximalBase.jl/pull/1020)),
`IndBallLinf` ([#1024](https://github.com/mlakolar/ProximalBase.jl/pull/1024)),
`IndBallL1` ([#955](https://github.com/mlakolar/ProximalBase.jl/issues/955), [restore commit](https://github.com/mlakolar/ProximalBase.jl/commit/b07983a88bf0d67a5b626721f58f06b057b6f91d)) and
`IndBallL2` ([#1022](https://github.com/mlakolar/ProximalBase.jl/pull/1022)).
With matching `Float32` or `Float64` element types, `IndBallL0(s; diagonal = true)`
([#1062](https://github.com/mlakolar/ProximalBase.jl/pull/1062)) supports dense vectors
and matrices, `SparseIterate`, dense `Symmetric`, and `SymmetricSparseIterate`.

Later PRs also restored `LogDetLoss` ([#1032](https://github.com/mlakolar/ProximalBase.jl/pull/1032)),
`LogisticLoss` ([#1033](https://github.com/mlakolar/ProximalBase.jl/pull/1033)) and
`PoissonLoss` ([#1133](https://github.com/mlakolar/ProximalBase.jl/pull/1133)).
With matching `Float32` or `Float64` element types, the smooth `KronQuadratic`
(#1059, [PR #1132](https://github.com/mlakolar/ProximalBase.jl/pull/1132)) supports
dense matrices and `SymmetricSparseIterate`.

See the [function library](function_library.md) for the current inventory.

Relative to 0.5.4, the release notes list the [removed names](https://github.com/mlakolar/ProximalBase.jl/blob/release/0.6/NEWS.md#removed-exported-names).
Besides the exported names, 0.6 also removes the testing module `ProximalBase.Testing`
(`test_prox`, `test_gradient`, `test_kkt` and the other checks) with the `Test`
extension that provided them, the types `ProximalBase.AbstractGroupNorm` and
`ProximalBase.AbstractGroupPenalty`, and the GPU extension. These qualified names
were documented in 0.5.4 but neither exported nor declared `public`.

Keep two function objects for `f(x)+g(x)`; no generic function-object sum is
retained. Compute mathematical gradient mappings in caller code. Coordinate
curvatures and residual/working-set policies are algorithm responsibilities.
ProximalSolvers migration is separate; this documentation does not change it.

### Sparse group lasso

[SparseGroupNormL2](@ref sparse-group-l2-guide) is available with the 0.6 array
and compact-block interfaces. Both penalty terms still apply to the union of
the groups. Convert a per-group update to
`prox_block!(out, f, u, k, γ)` with an independent compact buffer and one
scalar step. With a matching `BlockIterate`, commit the result separately
using `copyto!(blockview(x, k), out)`. For full-array calls, pass a single
scalar step. The former hierarchy, per-group step arrays,
`prox_coordinate!` and `restrict` are absent.

Call `kkt_violation(f, v, x, k)` with the actual point. It gives a signed
screen at a zero group and measures the block subgradient distance at an
active group. A full-point call reduces these scores together with the
uncovered entries. A stored infinite constraint projects onto its domain
at zero step, and negative or NaN steps fail before writing. See the
[numerical endpoints](@ref sparse-group-l2-endpoints).

### Logistic regression

`LogisticLoss(y, X; weights, offset)` is available as a standalone smooth loss.
It requires finite floating-point responses in `[0, 1]`, including on zero-weight
rows; 0.5.4 also accepted integer and out-of-range responses. The current
constructor uses homogeneous strided `Float32` or `Float64` vectors and
accepts a strided or CSC design. The loss-specific `lipschitz` bound of 0.5.4 is
removed (`lipschitz` throws `ArgumentError`), and `restrict` has no method. See [logistic regression](smooth.md#Logistic-regression-loss).

### Poisson regression

`PoissonLoss(y, X)` is available as a standalone smooth loss for dense `Float64`
data. It takes the sum over observations of `exp(ηᵢ) - yᵢηᵢ` at `η = X*β`, requires
finite nonnegative responses, and has no weight or offset argument. A caller who
forms `η = X*β + offset` evaluates the offset model through the predictor oracles.
It does not restore the archived scalar `ProximalBase.Poisson()` loss or the
archived `GLMLoss` wrapper, and it has no second-order interface. In 0.5.4,
`PoissonLoss` also accepted `weights` and `offset` keywords and `Float32` data, and
had `restrict` and a loss-specific `lipschitz` method; in 0.6 `restrict` has no
method and `lipschitz` throws `ArgumentError`. See
[Poisson regression](smooth.md#Poisson-regression-loss).

### Removed scalar-loss interface (0.6, breaking)

ProximalBase 0.6 removes the scalar-loss types `ProximalBase.ScalarLoss`,
`ProximalBase.Squared`, `ProximalBase.Logistic`, `ProximalBase.Poisson`,
`ProximalBase.Huber`, `ProximalBase.SquaredHinge`, `ProximalBase.SmoothCheck`,
`ProximalBase.ConvolutionCheck` and `ProximalBase.Smoothed` and their scalar
derivative interface (`ProximalBase.deriv`, `ProximalBase.deriv2`,
`ProximalBase.curvature`, `ProximalBase.value_and_deriv`)
([#916](https://github.com/mlakolar/ProximalBase.jl/issues/916)). In 0.5.4 these
names were documented for qualified use but neither exported nor declared
`public`. No loss retained in 0.6 uses them. A qualified reference such as
`ProximalBase.deriv`, a subtype declaration `<: ProximalBase.ScalarLoss`, and a
qualified method definition such as `ProximalBase.deriv(ℓ::MyLoss, η, y) = …` raise
`UndefVarError`. What `import` or `using` of these names reports, and what a later
unqualified method definition does, depends on the Julia version and the form used.
For least squares, use `LeastSquaresLoss` and its predictor/residual operations
(`ProximalBase.value_from_predictor`, `ProximalBase.value_and_gradient_from_predictor!`,
`ProximalBase.value_from_residual`, `ProximalBase.leastsquares_data`; see
[Least squares at a caller-held predictor or residual](smooth.md#Least-squares-at-a-predictor-or-residual-that-the-caller-holds)).
For squared-norm regularization, use `SqrNormL2`. Code that relied on this interface can
implement the operations it needs through the [`AbstractFunction` interface](extending.md),
or keep its own scalar-loss types and functions.

### Mixed-type range in squared and absolute norms (0.6)

`SqrNormL2`, `NormL1`, and `NormL1Nonneg` use the ordinary conversions
described in the [numerical contract](@ref numerics) when the affected
mixed-type calls narrow a center or level. Relative to 0.5.4 this changes
`NormL1Nonneg`: `NormL1Nonneg(2.0^160)(Float32[2f0^-80])` was the finite
`1.2089258f24` and is `Inf32`, because the level rounds to `Inf32`. The
corresponding `NormL1` value and the `SqrNormL2` gradient
(`gradient(SqrNormL2(2.0^160), Float32[2f0^-80])` is `Float32[Inf]`) are the
same in both versions; the archive computed them in the wider type. Use
homogeneous `Float64` inputs if a center or level needs its range.
See [#1010](https://github.com/mlakolar/ProximalBase.jl/issues/1010).

### Scaled built-in indicators are the indicators (0.6, breaking)

For `IndBallL0`, `IndBallL1`, `IndBallL2`, `IndBox` (including `IndBallLinf`) and
`IndNonnegative`, `Scaled(f, α)`, `α * f` and `f * α` return `f` itself for any
nonnegative `α`, including `0`, `-0.0` and `Inf`, and nested scalings of `f` return `f`
([#1080](https://github.com/mlakolar/ProximalBase.jl/issues/1080)). The explicitly parametric
constructor `Scaled{F, T}(f, α)` does the same, with the usual constraints `f isa F` and
`α isa T`. Negative, NaN and `-Inf` factors throw `ArgumentError`. Before 0.6 these calls with a
positive scale went through a `Scaled` wrapper whose step arithmetic, validation and errors could differ from the
indicator's; code that relied on them, or on `isa Scaled`, `.f` or `.α` of the result, must be
updated. A call on the result is a call on the indicator:

* `prox(Inf * IndBallL0(1), [3.0, -1.0], 1.0)` projects to `[3.0, 0.0]`.
* `prox(2 * IndBallL0(1), [3.0, -1.0], typemax(Int))` projects to `[3.0, 0.0]`, and
  `prox(2 * IndBallL0(1), [3.0, -1.0], -typemax(Int))` throws `ArgumentError`.
* A complex step to `prox!` on `2 * IndBallL0(1)` throws `ArgumentError`.
* `value_and_gradient!(x, 2 * IndNonnegative(), x)` with the same array as input and output
  throws `MethodError`, because the orthant has no gradient method.
* `IndBallL0` accepts the step `Inf`; the projection does not depend on the step. A negative
  or NaN step is refused before writing. Calls that reach the step check raise `ArgumentError`
  with a message that begins "the step of `IndBallL0` must be nonnegative"; for an otherwise
  supported input and output pairing, a wrong output extent raises `DimensionMismatch` first.
* A negative or NaN scalar step makes `prox`, `prox!` and `value_and_prox!` of `α * IndBox(...)`,
  `α * IndBallLinf(...)` and `α * IndNonnegative()` throw `ArgumentError` before writing; another
  check (argument axes, shape or type) can raise its error first. `prox_block` of the box and of
  the orthant ignores the step.
* `iszeropreserving(Inf * f)` is that of `f`: `true` for the orthant and for a box whose every
  interval contains zero.
* `0 * (Inf * f)` and `Scaled(Scaled(f, Inf), 0)` return `f`.
* `check_parameters`, `entry_parameters`, `value_entry` and the `SeparableFunction`
  dispatch see the indicator. For example, `check_parameters(2 * IndBox([0.0, 0.0], [1.0, 1.0]), x)`
  throws `DimensionMismatch` for a one-based `x` whose length differs from that of the bound arrays.
* An unsupported `kkt_violation` form raises the `MethodError` of the indicator when the other
  checks of the call pass. Among these indicators only `IndNonnegative` has a three-argument
  screen.
* `typeof`, `.f` and `.α`, `isa Scaled`, `==`, `hash` and `show` of the result are those of
  the indicator.

### The four-argument `kkt_violation` reads the point (0.6, breaking)

Before 0.6, for `NormL1`, `NormL1Nonneg`, `ElasticNet`, `ZeroFunction`, `LinearFunction` and `SqrNormL2`,
`kkt_violation(g,v,x,k)` returned the screen of coordinate `k` assumed zero, also when
`x[k]` was nonzero. In 0.6 it evaluates the actual coordinate or group:
at a zero coordinate it is the signed screen as before, and at a nonzero coordinate it is
a nonnegative stationarity mismatch. The three-argument form
`kkt_violation(g,v,i)` is unchanged, with the exceptions listed below. With `g = NormL1(0.5)`, `x = [0, 0, 2, -1]` and
`v = [0.8, 0.2, 0, 0.5]` (values to rounding):

| `i` | `xᵢ` | `kkt_violation(g,v,i)` | `kkt_violation(g,v,x,i)` before 0.6 | `kkt_violation(g,v,x,i)` in 0.6 |
|--:|--:|--:|--:|--:|
| 1 | 0 | 0.3 | 0.3 | 0.3 |
| 2 | 0 | -0.3 | -0.3 | -0.3 |
| 3 | 2 | -0.5 | -0.5 | **0.5** |
| 4 | -1 | 0 | 0 | 0 |

A new full-point form gives `kkt_violation(g,v,x) = 0.5` here, the nonnegative
``\max(0,\max_k s_k)``. A positive score at a nonzero coordinate is a stationarity
mismatch and not an instruction to set the coordinate to zero.

`GroupNormL2` follows the same rule for a group. With `g = GroupNormL2(1.0, [[1, 2], [3, 4]], [1.0, 1.0])`,
`x = [3, 4, 0, 0]` and `v = [-0.6, -0.8, 0.3, 0.4]`, the vector `v` is stationary on the first group.
In 0.5.4 the call at entry 1 returned a surrogate that is not a score of the group:
`abs(v[1]) = 0.6` on an array point and the group screen (here `0`) on an `AtomIterate`;
the three-argument form was a `MethodError`. In 0.6 it returns
the block mismatch ``\lVert v_G+c\,x_G/\lVert x_G\rVert_2\rVert_2``, which is zero up to rounding
(of the order of `1e-16` in `Float64`), and the zero group scores ``\lVert v_G\rVert_2-c=-0.5``:

| `k` | group of `x` | `kkt_violation(g,v,x,k)` in 0.6 |
|--:|:--|--:|
| 1, 2 | nonzero | about `0` (rounding level) |
| 3, 4 | zero | `-0.5` |

The full-point value is the maximum of `0` and of the positive block scores, here about `0`; it is a
maximum of block 2-norms, not an ``\ell_\infty`` distance. `NormL2` and `NormLinf` have the full-point form and no other.

What did not change is the screening convention, for the unscaled functions and for a single wrapper with a finite
positive factor (nested wrappers with a product of factors that is not a normal number, and infinite factors, have the
changes listed below). The values below agree with 0.5.4 up to rounding for ordinary inputs: finite, of one floating
type, and with no intermediate result outside the floating-point range. Near the range limits the new arithmetic can
differ: `kkt_violation(GroupNormL2(m, [1:4], [2.0]), fill(m, 4), zeros(4), 1)` with `m = floatmax(Float64)` was `NaN`
and is `0.0`.

* Three-argument calls `kkt_violation(g,v,i)` for ordinary inputs, except the screen of a nested wrapper around `LinearFunction` and a centered `SqrNormL2` (corrected below), of
  `NormL2` and `NormLinf` (an `ArgumentError` below) and of an `ElasticNet` with an infinite `λ2`
  (`kkt_violation(ElasticNet(1.0, Inf), [2.0], 1)` was `1.0` and is `-Inf`, also in the four-argument form at a
  zero coordinate). A mixed-type call is computed in the working type of the call:
  `kkt_violation(NormL1(0.1), Float32[1], 1)` was the `Float64` `0.9` and is `0.9f0`.
* Four-argument calls at zero coordinates, when `x`, `v` and the function's parameters
  (levels, weights, centers and coefficients) are `Float32` or `Float64` arrays and values of one type, `v`, the
  levels and the weights are finite, no intermediate result leaves the floating-point range, and
  the function is neither a `SqrNormL2` with an infinite level nor an `ElasticNet` with an infinite `λ2`: they
  return the same values, up to rounding, as
  before. A working-set solver that ranks the inactive coordinates of a `SparseIterate` with
  the four-argument form in that case receives the same values up to rounding, although each call of the four-argument
  form does more work than a call of the screen (see [scoring a coordinate](@ref kkt-screens)). Outside that case the arithmetic is in
  the working type of the call, which can differ: for `f = SqrNormL2(0.1, Float32[1])`,
  `v = Float32[1]` and `x = Float32[0]` the value was the `Float64` `0.9` before 0.6 and is the
  `Float32` `0.9f0` in 0.6.
* The group screen of `GroupNormL2` at a zero group (on an array point, for an entry
  of a zero group), and its value `abs(v[i])` for an entry in no group, for `x`, `v` and the
  parameters of one floating type and a finite `v`. One value of a zero group differs from the screen
  of earlier versions: an infinite entry of `v` with an infinite coefficient is `+Inf`, where the screen
  was `NaN` (`Inf - Inf`).
* `Scaled` over `GroupNormL2`: the screen at a zero group, and the value for an entry in no
  group (`kkt_violation(Scaled(GroupNormL2(1.0, [[1]], [1.0]), 2.0), [0.0, 3.0], [0.0, 1.0], 2)`
  is `3.0`), for a single wrapper with a finite positive factor and under the same conditions.

What changed besides the values of the table:

* `GroupNormL2` at a group with a nonzero entry, on a `BlockIterate` or on an array
  point, has the block mismatch (see above), and so has `Scaled` over `GroupNormL2` and, at a nonzero
  coordinate, `Scaled` over `NormL1`, `ElasticNet`, `ZeroFunction`, `LinearFunction` or `SqrNormL2`
  (the score evaluated on `v/α`, times `α`). A malformed parameter at the selected entry raises its own
  error first.
* The result type of the point-aware forms of the unscaled functions is `W = float(promote_type(eltype(v), eltype(x)))`
  (with the element type of a parameter array for `LinearFunction` and a centered `SqrNormL2`). A single `Scaled`
  wrapper also promotes with the type of the reciprocal factor, and a smooth chain includes the type of its factors:
  `kkt_violation(2 * NormL1(0.5f0), Float32[1], Float32[1], 1)` is a `Float64`. A `Float32` gradient with a `Float64`
  iterate, such as the default `BlockIterate(p, f)`, gives a `Float64` score for `GroupNormL2`. The full-point
  forms of `LeastSquaresLoss` and `QuadraticFunction` also promote with the element type of the model:
  `kkt_violation(QuadraticFunction(reshape([1.0], 1, 1)), Float32[1], Float32[2])` is a `Float64`. The branches of the scaled forms are in the [numerical contract](numerics.md).
* `NormL2` has the full-point form `kkt_violation(f,v,x)`. Its three-argument and four-argument
  forms, which were a `MethodError`, throw an `ArgumentError` that names the full-point form.
* `NormLinf` has the full-point form `kkt_violation(f,v,x)`: the Euclidean distance from `-v` to the
  subdifferential of `λ*maximum(abs, x)` at `x`, with the face of the largest entries decided by
  equality after conversion to the working type (see [the ℓ∞ norm](@ref norm-linf-kkt)). In 0.5.4 the three-argument and four-argument calls were a `MethodError`; a call on a positive `Scaled`
  was forwarded to the inner function, so that the error named `NormLinf`, and there was no full-point form of any function.
  Now the full-point form
  has the value, also under `Scaled` with the limits of the [scaling guide](@ref scaled-kkt), and the three-argument and
  four-argument forms throw an `ArgumentError` that names the full-point form; the full-point form at a
  `SymmetricSparseIterate` throws an `ArgumentError`.
* `LeastSquaresLoss` and `QuadraticFunction` now support
  `kkt_violation(f,v,x)`, the infinity norm of the computed stationarity
  residual. Coordinate, group and symmetric-iterate point forms throw
  `ArgumentError`. The new call uses function-owned scratch and can allocate a
  coefficient buffer on its first use with a loss. See
  [smooth stationarity scores](@ref smooth-kkt) for the ownership rules and
  the caller-supplied gradient recipe.
* Nested `Scaled` wrappers whose product of factors is not a normal number (the "was" values of this item are those
  of the archive; 0.5.4 already gave `0.25` in both examples): around
  `LinearFunction` and a centered `SqrNormL2` the three-argument screen returned the screen of the function
  at the unscaled `v` and omitted the product; it now applies the product to the gradient entry of the
  function (`Scaled(Scaled(LinearFunction([1.0]), 1e-200), 1e-200)` at `v = [0.25]` was `1.25` and is `0.25`). Around
  `NormL1`, `ElasticNet`, `GroupNormL2`, `NormL2` and `NormLinf` whose level folds (to a nonzero finite level that its type accepts: a normal one, or a subnormal one for a `Float32` or `Float64` level), a
  `GroupNormL2`, `NormL2` or `NormLinf` chain now scores with the folded level (for `NormLinf` the full-point form, which is its one form) (a `GroupNormL2` chain at a zero group
  was computed from `v` divided by the product, which overflows for an ordinary `v`). Where the level does not fold, the
  three-argument screen of `NormL1` and `ElasticNet` and the four-argument form of `NormL1`, `ElasticNet` and `GroupNormL2` at a zero
  coordinate or group have the value of the definition at finite entries of `v` (`NaN` and infinite entries as the [scaling guide](@ref scaled-kkt) states), computed from the coefficient `a·λ·w`, with the exponents of the three applied in
  one last step for a positive finite `λ` and `w` (a zero weight gives the coefficient 0, an infinite weight or level gives `Inf`, and an
  `ElasticNet` with an infinite `λ2` gives `-Inf`) (`Scaled(Scaled(NormL1(1.0), 2.0^-600), 2.0^-600)` at `v = [0.25]` was `Inf` and is `0.25`). `NormLinf` has no screen: around a chain whose level does not fold it was a `MethodError` in the three-argument form and at a zero coordinate, and it is now an `ArgumentError` there and in the full-point form. A nonzero coordinate or group and the
  full-point form throw an `ArgumentError`, as does an infinite factor (see the [scaling guide](@ref scaled-kkt)). A stack that
  nests an infinite factor with another `Scaled` wrapper is built by a direct call of the parameterized constructor
  `Scaled{F,T}(f, α)` (`Scaled(f, α)` and `α * f` merge the factors): its three-argument and zero-coordinate values are unspecified and can differ from
  0.5, and the nonzero and full-point forms throw an `ArgumentError`.
* `GroupNormLinf` has the margin `‖v_G‖₁ - λ0 w` of its dual norm at a zero group and, at a nonzero group, the Euclidean distance from `-v_G`
  to the subdifferential of `λ0 w ‖·‖∞` at `x_G`; its full-point form is the maximum of zero, of `abs(v[i])` for the entries in no group and of the
  distance of every group, where a zero group has its distance to the ℓ₁ ball of radius `λ0 w` and not its margin. The three-argument form throws an
  `ArgumentError`. In 0.5.4 it returned the margin for a group of an `AtomIterate`, also where the group was nonzero, and
  `abs(v[i])` at an entry of a nonzero group of an array point, neither of which is a score of the nonzero group
  (the archive did the same with a `BlockIterate` in place of the `AtomIterate`); the Euclidean screen of
  `GroupNormL2` is not used for it ([#634](https://github.com/mlakolar/ProximalBase.jl/issues/634)). `Scaled` over it has the routes of `GroupNormL2`
  (the [scaling guide](@ref scaled-kkt)).
* `SCAD`, `MCP` and `IndBox` (and so `IndBallLinf`) have no `kkt_violation` method in 0.6; 0.5.4 had their
  three-argument and four-argument forms. `IndNonnegative` keeps the three-argument screen and loses the
  four-argument form of 0.5.4. A solver that screens these functions computes the score in its own code.
* `Scaled` over a function of the package without a score (for example `2 * LogisticLoss(y, X)` in the
  four-argument form) throws a `MethodError` for the call on the `Scaled` function. 0.5.4 also threw a
  `MethodError`, but for the inner function and a private array type. For the built-in indicators see the note on scaled built-in
  indicators above ([#1080](https://github.com/mlakolar/ProximalBase.jl/issues/1080)).
* A function defined outside the package gets its three-argument method's value at a zero
  coordinate and an `ArgumentError` at a nonzero one, on arrays, a `BlockIterate` and a
  `SymmetricSparseIterate`, unless it defines the four-argument method; see
  [Writing your own function](extending.md). Under `Scaled`, a function that has a four-argument method of
  its own was scaled through that method at a nonzero coordinate too; it now gives its scaled three-argument
  screen at a zero coordinate and an `ArgumentError` at a nonzero one, unless the methods for
  `Scaled{<:TheirType}` are defined.
* On a `SymmetricSparseIterate` the four-argument form reads the stored value of the
  coordinate, and its score is in matrix-entry units. The full-point form throws an
  `ArgumentError` there.
* For arrays and `BlockIterate`, `length(v)` must equal `length(x)`
  (`DimensionMismatch`).

If code relied on the old value at a nonzero coordinate of `NormL1`, `NormL1Nonneg`, `ElasticNet`,
`ZeroFunction`, `LinearFunction` or `SqrNormL2`, call the three-argument form `kkt_violation(g,v,i)`, which
is the screen of the coordinate assumed zero (the 0.5.4 value up to rounding for the ordinary inputs described
above; outside them, for example with an infinite level or near overflow, the values can differ). The group penalties have no three-argument form (it throws
`ArgumentError`); code that needs their 0.5.4 surrogate computes it directly.

## Restored functions

This table compares each restored function with the archive, not with 0.5.4.
0.5.4 also had these functions, `KronQuadratic` with a different interface; the
differences that matter for an upgrade from 0.5.4 are in the other sections of
this page and in the [release notes](https://github.com/mlakolar/ProximalBase.jl/blob/release/0.6/NEWS.md).

| Function | Restored from the archive | Differences from the archived version |
|:--|:--|:--|
| `ElasticNet(λ1, λ2, w)` ([#908](https://github.com/mlakolar/ProximalBase.jl/issues/908)) | Constructor, fields `λ1`, `λ2`, `w`, value, `prox_block`, `value_entry`, array proximal operators, KKT screen, `restrict`, `Scaled` folds and zero scaling | Built on the retained `NormL1` threshold and `SqrNormL2` ridge kernels, so ordinary results can differ in the last bits (multiplication by the rounded `1/(1 + γλ2)`). An infinite `λ1` follows the current `NormL1` rule (`+0` for positive weights, also at `γ = 0` and for `NaN`/`±Inf` inputs) where the archive returned `NaN`. An infinite `λ2` is the indicator of `{0}`. A negative or `NaN` scalar step throws `ArgumentError` before writes; the archive applied the arithmetic |
| `NormL1Nonneg(λ0, w)` ([#947](https://github.com/mlakolar/ProximalBase.jl/issues/947)) | Constructor, fields `λ0`, `w`, value, `prox_block`, `value_entry`, array proximal operators, KKT screen, `restrict`, `Scaled` zero scaling and level folds | The domain test is exact: `x ≥ 0` with `-0.0` feasible, where the archive accepted entries down to `-sqrt(eps)` and clamped them at zero (the value rules are in the [numerical contract](numerics.md)). An infinite level follows the current `NormL1` rule (`+0` for positive weights at every `γ ≥ 0`, `NaN` and `±Inf` inputs included). With a `Float32` level and an unweighted `Float32` entry, `value_entry` returns `Float32` rather than the archive's `Float64` ([#684](https://github.com/mlakolar/ProximalBase.jl/issues/684)). A negative or `NaN` scalar step throws `ArgumentError` before writes; the archive applied the arithmetic. New: the point-aware `kkt_violation(f,v,x,k)` and `kkt_violation(f,v,x)` |
| `IndNonnegative()` ([#948](https://github.com/mlakolar/ProximalBase.jl/issues/948)) | The type, `isconvex`, `iszeropreserving`, `value_entry`, `prox_block`, the screen `kkt_violation(f,v,i) = -v[i]`, `restrict`, and zero scaling (`Scaled(f, 0)` is `f`) | The value is exact: `0` at a point with no negative entry, `Inf` at a negative entry of any size (the archive accepted `v >= -_tol`), and `NaN` at a `NaN` entry (the archive gave `Inf`). `value_and_prox!` returns the value at the stored output, so `NaN` where an output entry is `NaN` (the archive returned `0`). A negative or `NaN` scalar step throws `ArgumentError` before writes in `prox`, `prox!` and `value_and_prox!`; the archive did not check the step. The point-aware `kkt_violation` forms, conjugates, `Constrained` and the envelope slopes are not restored. 0.6: scaling returns the indicator; see above. |
| `IndBox(l, u)` ([#949](https://github.com/mlakolar/ProximalBase.jl/issues/949)) | Scalar and per-entry bounds, value, coordinatewise projection, and restriction | Array bounds are copied, feasibility uses exact interval comparisons, and a `NaN` entry gives value `NaN` |
| `IndBallLinf(r)` ([#954](https://github.com/mlakolar/ProximalBase.jl/issues/954)) | The required-radius constructor, returning the scalar `IndBox(-r, r)` with its value, projection, restriction and scaling | The restored box uses exact bounds and propagates `NaN` entries. Negative, `NaN` and positive unsigned radii throw `ArgumentError`. Packed symmetric projection takes scalar steps. 0.6: scaling returns the indicator; see above. |
| `IndBallL2(r)` ([#950](https://github.com/mlakolar/ProximalBase.jl/issues/950)) | Constructor, convex indicator, value and scalar-step Euclidean projection | The domain uses the computed norm without the archived feasibility slack. NaNs propagate in the value, and the fused oracle evaluates the stored point. Packed symmetric iterates are outside the restored interface. |
| `IndBallL0(s; diagonal = true)` ([#1084](https://github.com/mlakolar/ProximalBase.jl/issues/1084)) | The indicator and projection with both diagonal modes. The budget counts full entries. Vectors and ordinary matrices select individual entries. Dense `Symmetric` and `SymmetricSparseIterate` select pairs at cost two and counted diagonals at cost one | In the initial #1057 draft a raw matrix selected symmetric pairs. Wrap the chosen triangle with `Symmetric(X, :L)` or `Symmetric(X, :U)` to request that projection. Use `diagonal = false` to keep the diagonal free. For an edge limit `k_edges` with a free diagonal, use `IndBallL0(2*k_edges; diagonal = false)` as in [ProximalSolvers #449](https://github.com/mlakolar/ProximalSolvers.jl/issues/449). 0.5.4 counted a symmetric pair once (`IndBallL0(1)` accepted one off-diagonal pair, which 0.6 rejects), so its budgets require conversion. With counted diagonals, a single rescaling cannot preserve the feasible set. The step is nonnegative. 0.6: accepts `γ = Inf`; scaling returns the indicator, see above. |
| `KronQuadratic(A, B, C)` ([#1059](https://github.com/mlakolar/ProximalBase.jl/issues/1059)) | Constructor, `size`, value, `gradient!`, `value_and_gradient!` and the allocating gradients on `p × q` matrices (gradient `A X B + C`) and on a supported `SymmetricSparseIterate` (`p = q`, `C` exactly symmetric when supplied; gradient `(A X B + B X A)/2 + C`), `lipschitz`, owned scratch | `A`, `B` and `C` must share one element type, `Float32` or `Float64`; the archive promoted mixed types. `isconvex` returns `false` (the archive returned `true` without checking semidefiniteness). The vector argument `vec(X)`, symmetric-iterate gradient outputs and the range recovery of values are not restored: values and gradients use ordinary working-precision arithmetic. At a symmetric iterate a supplied `C` must be exactly symmetric; the archive symmetrized `C` in a dense gradient there. New: `ProximalBase.kronquadratic_data(f)`. |

## Names, coordinates and writes

| Historical code | Retained interface |
|:--|:--|
| `AtomIterate`, `atom` | `BlockIterate`, `blockview`, `blockindices`; no compatibility aliases |
| Scalar `prox_entry` | `prox_block(f,v,i,γ)` |
| `prox_coordinate!`, `cdprox!` storage updates | Compute a pure result, then write through public storage; no retained aliases |
| Function-first mutating calls | Destination-first `prox!(out,f,x,γ)` and `gradient!(out,f,x)` |
| Iterate `nnz`, `nonzeros`, `findnz` assumptions (`nnz` of a `SparseIterate` worked in 0.5.4 and is a `MethodError`) | `nactive`, `activecoordinates`, `activevalues` (latter absent on `BlockIterate`) |
| Treat symmetric iterate as `AbstractMatrix` (`SymmetricSparseIterate <: AbstractMatrix` in 0.5.4, not in 0.6) | `coordinates(x)` for variables, read-only `matrixview(x)` for matrix operations |
| `restrict` of `GroupNormL2`, `GroupNormLinf`, `SparseGroupNormL2`, `LogisticLoss` or `PoissonLoss` | No retained method; restrict the data or the groups in caller code |
| Symmetric-iterate `x[k]` | `coordinates(x)[k]` or `matrixview(x)[k]`, depending on index space |
| Symmetric-iterate broadcast/fill | Write coordinates, or compute a dense symmetric matrix then `copyto!` |
| Symmetric array steps | Symmetric-iterate outputs accept scalar steps only; use dense output for entry-step calculations where supported |
| User separable parameter arrays without metadata | Declare `ProximalBase.entry_parameters`; call `ProximalBase.check_symmetric_parameters` once per model, because the oracles assume symmetric parameters and do not compare them |

The working set survives value writes. `fill!(x,0)` followed by `dropzeros!(x)`
clears array iterates; use `fill!(coordinates(x),0)` for a symmetric iterate.
Same-kind matching state copies replace active state; ordinary broadcasts copy
values and keep previous activity. Read the [storage guide](iterates.md) before
assuming conventional dense-array behavior.

## Changed numerical results

| Call | 0.5.4 | 0.6 |
|:--|:--|:--|
| `NormL1(Inf, w)` at step `γ = 0` ([#665](https://github.com/mlakolar/ProximalBase.jl/issues/665)) | Input returned unchanged (`shrink(x, 0⋅Inf)` read as a zero threshold) | Projection onto the closure of the domain: `+0` where `w[i] > 0`, including `NaN`/`±Inf` inputs; unchanged where `w[i] = 0`. Unweighted `NormL1(Inf)` gives all `+0` |
| `NormL1(λ, w)` at step `γ = 0` with a finite level and an infinite weight `w[i]` ([#853](https://github.com/mlakolar/ProximalBase.jl/issues/853)) | Input returned unchanged: `prox(NormL1(1.0, [Inf]), [2.0], 0.0)` was `[2.0]` | `+0` at that entry for a finite input: `[0.0]` |
| `NormL1(Inf, w)` at a positive step with `NaN` or `±Inf` inputs where `w[i] > 0` | `NaN`: `prox(NormL1(Inf, ones(4)), [NaN, Inf, -Inf, 2.0], 1.0)` was `[NaN, NaN, NaN, 0.0]` | `+0`: all four entries are `0.0` |
| `LinearFunction(c, d)(x)` at a matrix `SparseIterate` `x`, with `NaN` or `±Inf` in `c` at a position that `x` does not store or stores as `+0` or `-0` | `NaN`: the value was `dot(c, x) + d`, which formed the product of the coefficient and the zero at each position it visited (all `mn` positions for a dense `c`, the `p` diagonal positions for a `Diagonal`) | The value of the stored nonzero entries plus `d`, with `c` not read at a zero, in `O(nactive(x))` (`O(p)` for a `Diagonal` `c`, which scans the `p` diagonal positions). A nonzero entry of `x` keeps ordinary arithmetic, a `NaN` coefficient there gives `NaN`. The overflow recovery requires the coefficients at the nonzero entries to be finite, not all of `c`. `f(Matrix(x))` and `dot(c, x)` are unchanged and give `NaN` there |
| `maximum(prox(NormLinf(0.5f0), [fill(0.17933106f0, 100_000); 1f0], 1f0))`, the clip level of `NormLinf` ([#1003](https://github.com/mlakolar/ProximalBase.jl/issues/1003), [#987](https://github.com/mlakolar/ProximalBase.jl/issues/987)) | `0.17933007f0` where the exact level is `0.5` (Julia 1.10.13, default mode, AMD Zen 3; the result depends on the order of the vectorized sums). The level was wrong where a large group of equal or nearly equal entries lay within the rounding of a sum of the entries from the level | `0.5f0`. The level now changes by roundings where the old level was accurate, and by more on inputs of this kind; the bound `2.25 n eps(T) ‖x‖∞ + 2nδ` is in the [numerical contract](numerics.md) |

The rows above are examples, not a complete list: other `NormL1` results can
differ from 0.5.4, for example where a threshold is now computed in a wider
type. The limitation of #866 remains: an infinite input with a threshold that
overflows gives `NaN`, as in 0.5.4. See
[NaN, infinities and zeros](numerics.md#NaN,-infinities-and-zeros).

## Changed argument checks

| Call | 0.5.4 | 0.6 |
|:--|:--|:--|
| `LinearFunction(c, d)` with `c` and `x` of the same length but different shapes, such as a vector `c` and a matrix `x`, or a `2 × 3` `c` and a `3 × 2` `x` | Accepted for dense pairs and, for example, a sparse vector `c` with a sparse matrix `x`: the entries were paired in linear order (in the archive, whether a pair was accepted depended on the `dot` method that the array types reached) | `DimensionMismatch` from every oracle, before any output is written. `c` must satisfy `size(c) == size(x)`; on a `SymmetricSparseIterate` it must be `p × p`, including for `kkt_violation` |
| A negative or `NaN` scalar step to `prox`, `prox!` or `value_and_prox!` of `NormL0`, `NormL1Nonneg`, `ElasticNet`, `MCP`, `SCAD`, `NormL2`, `NormLinf`, `GroupNormL2`, `GroupNormLinf`, `SparseGroupNormL2`, `IndNonnegative`, `IndBox`, `IndBallLinf`, `IndBallL0`, `IndBallL1` or `IndBallL2` | The arithmetic was applied (for example `prox(NormL0(1.0), [0.5, 2.0], -1.0)` returned the input) | `ArgumentError` before any output is written. `NormL1` and `SqrNormL2` do not check the step; for `QuadraticFunction` see the next section |

Pairs of the same size satisfy the new check. Their values can still differ
from 0.5.4 where the numerics changed; see
[Changed numerical results](#Changed-numerical-results) for examples, such as a
non-finite coefficient at a zero of a `SparseIterate`. To keep a model
written with a flattened coefficient vector, reshape it once to the shape of the
argument, as in `LinearFunction(reshape(c, size(x)), d)`.

## Changed traits and proximal domains

| Call | 0.5.4 | 0.6 |
|:--|:--|:--|
| `isconvex` of `QuadraticFunction`, its type or an instance, and of `Scaled` of it ([#919](https://github.com/mlakolar/ProximalBase.jl/issues/919)) | `true` | `false`, which means that convexity is not guaranteed for an arbitrary instance; `f` is convex when the symmetric `A` is positive semidefinite |
| `prox!`, `prox` and `value_and_prox!` of `QuadraticFunction`, directly or through `Scaled`, when the smallest eigenvalue `λmin` of the cached decomposition of `A` is negative and the rounded product `γT·(-λmin)` is not `< 1` (a NaN step included), where `γT` is the step after the factors of any `Scaled` are applied, converted to the element type of the function ([#919](https://github.com/mlakolar/ProximalBase.jl/issues/919)) | Unchecked spectral division by `1 + γλi`, which could return non-finite values or finite values that are not the proximal point | `DomainError` before the output is written |

A symmetric `A` need not be positive semidefinite. The check applies to a
singular positive semidefinite `A` whose computed `λmin` is slightly negative
from rounding, at steps with `γT·(-λmin) ≥ 1` (about `γ ≥ 1/|λmin|`); at those
steps the earlier kernel divided by a computed denominator `1 + γT·λmin ≤ 0`.
A matrix with `λmin ≥ 0`, and a negative step, are not checked and behave as
before. For a nonnegative finite `γT` and finite cached eigenvalues, the check
accepts exactly when every computed denominator `1 + γT·λi` is positive. In
exact arithmetic and for `γ > 0`, the proximal subproblem has a unique minimizer if and only if
`1 + γ λmin(A) > 0` for the true smallest eigenvalue, so near that boundary
the check can accept a step for which the true `I + γA` is not positive
definite, and reject one for which it is.

A caller that knows `A ⪰ 0` and relies on convexity asserts it at its own model
boundary, and does so again after changing `A`. A successful prox does not
establish convexity.

## Historical contracts

Current [developer contracts](developer/index.md) are reconciled against retained
methods and tests. Historical acceptance records remain available at the
immutable archive, including pending requirements and measured experiments.
They are not automatically current guarantees. Numerical endpoints, aliasing
and decomposition caches must follow the [retained numerical contract](numerics.md).
