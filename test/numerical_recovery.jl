module NumericalRecoveryTest

# Audit of the live overflow/underflow/cancellation recovery paths of src/ (docs/audit/numerical-kernels-file/
# recovery-coverage.md has the inventory and the coverage evidence). Every case reaches an exceptional
# branch of the kernel under test: an intermediate product, difference, square or partial sum leaves the
# range of Float32/Float64 (or cancels) while the final value is representable; or an input is a genuine
# NaN/Inf, an exact or signed zero, or a subnormal. The oracle is BigFloat evaluated directly from the
# mathematical formula on the exact (Float32/Float64) data.
#
# Accuracy is stated in units in the last place (ulp) of the correctly rounded reference, with the bound each
# algorithm gives: a recomputation from significands rounds a handful of times (<= 2-4 ulp; the documented
# contract of the three-factor sparse/symmetric terms is one neighbouring float for a normal term and one
# spacing for a subnormal one), a compensated sum is accurate to the unit roundoff of its result, sums of
# terms in storage order carry an error relative to the sum of the magnitudes of the terms (as docs/src/numerics.md
# says). The retained
# frozen ridge references are in ridge_precision.jl, the primitive kernels in numerical_kernels.jl.
#
# Each test function builds its own seeded Xoshiro; the cases that need a long random sample say so.

using Test, ProximalBase, Random, SparseArrays, LinearAlgebra
const PB = ProximalBase

pow2(T, k) = ldexp(one(T), k)
emax(T) = exponent(floatmax(T))
emin(T) = exponent(floatmin(T))
# |a - r| within n units in the last place of the rounded reference (subnormal units included, so a reference that
# rounds to zero allows n subnormal units); a reference that rounds to an infinity must be reproduced exactly
function within(a::T, r::BigFloat, n) where {T}
  t = T(r)
  isfinite(t) || return a == t
  isfinite(a) && abs(big(a) - r) <= n * eps(abs(t))
end
relerr(a::BigFloat, r::BigFloat) = iszero(r) ? abs(a) : abs(a - r) / abs(r)
# a random significand in [1/2, 1) with a random sign, times 2^e
signif(rng, T, e) = (rand(rng, Bool) ? -1 : 1) * ldexp(T(0.5) + T(rand(rng)) / 2, e)
# the value m 2^e of a significand/exponent pair, exactly
bigparts(m, e) = big(m) * big(2.0)^e
# the exact leaf values and the soft threshold, in BigFloat
l1val(λ, w, x) = big(λ) * sum((w === nothing ? ones(BigFloat, length(x)) : big.(w)) .* abs.(big.(x)))
sqval(λ, y, x) = big(λ) / 2 * sum((big.(x) .- (y === nothing ? zeros(BigFloat, size(x)) : big.(y))) .^ 2)
shrinkb(v, t) = sign(v) * max(abs(v) - t, 0)
accbig(a) = bigparts(a.s, a.ex) + bigparts(a.c, a.ex)   # the sum held by an _ExpSum, exactly
# the exact value x'Ax/2 + b'x + c of the data, in BigFloat
qref_simple(A, b, c, x) = (xb = big.(x); xb' * big.(Matrix(A)) * xb / 2 + (b === nothing ? big(0) : sum(big.(b) .* xb)) + big(c))

# a custom separable function without levels to fold: Σ wᵢ xᵢ² / 2 (the example of the SeparableFunction docstring)
struct WeightedSquare{W<:AbstractVector} <: SeparableFunction
  w::W
end
PB.value_entry(f::WeightedSquare, v, i) = f.w[i] * v^2 / 2
PB.prox_block(f::WeightedSquare, v, i, γ) = v / (1 + γ * f.w[i])
PB.iszeropreserving(::WeightedSquare) = true
PB.isconvex(::Type{<:WeightedSquare}) = true
PB.entry_parameters(f::WeightedSquare) = (:w => f.w,)
function PB.check_parameters(f::WeightedSquare, x)
  length(f.w) == prod(size(x)) || throw(DimensionMismatch("a parameter array has length $(length(f.w)) and the argument has $(prod(size(x))) entries"))
  nothing
end

function test_expsum_accumulator(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1000)
  @testset "exponent-sum accumulator (_ExpSum)" begin
    R = Float64
    acc0 = PB._expsum_start(R)
    @test PB._expsum_value(T, acc0) === zero(T)
    # a zero term does not move the accumulator; the first term fixes the frame
    @test PB._expsum_add(acc0, 0.0, 77) === acc0
    a1 = PB._expsum_add(acc0, 0.75, -40)
    @test a1 === PB._ExpSum{R}(0.75, 0.0, -40)
    @test PB._expsum_add(a1, 0.0, 99) === a1
    # a term in a smaller frame is scaled down; one in a larger frame rescales the sum (the frame of the
    # larger exponent), and the value is exact where no bit falls below the frame
    a2 = PB._expsum_add(a1, 0.5, -45)
    @test a2.ex == -40 && bigparts(a2.s, a2.ex) + bigparts(a2.c, a2.ex) == big(0.75) * big(2.0)^-40 + big(0.5) * big(2.0)^-45
    a3 = PB._expsum_add(a2, -0.625, -38)
    @test a3.ex == -38
    @test bigparts(a3.s, a3.ex) + bigparts(a3.c, a3.ex) == big(0.75) * big(2.0)^-40 + big(0.5) * big(2.0)^-45 - big(0.625) * big(2.0)^-38
    # compensation: a small term survives a cancellation of the larger ones that absorbed it
    c = PB._expsum_add(PB._expsum_add(PB._expsum_add(acc0, 0.5, 600), 0.5 * 2.0^-70, 600), -0.5, 600)
    @test iszero(c.s) && c.c == 0.5 * 2.0^-70
    @test PB._expsum_value(Float64, c) == ldexp(0.5 * 2.0^-70, 600)
    @test PB._expsum_value(Float64, c) === ldexp(0.5, 530)
    # the value leaves the range only at the final conversion: Inf, 0, subnormal; exact zero sum is +0
    @test PB._expsum_value(Float32, PB._expsum_add(acc0, 0.5, 300)) === Inf32
    @test PB._expsum_value(Float32, PB._expsum_add(acc0, -0.5, 300)) === -Inf32
    @test PB._expsum_value(Float32, PB._expsum_add(acc0, 0.5, -300)) === 0.0f0
    @test PB._expsum_value(Float32, PB._expsum_add(acc0, 0.75, -148)) === Float32(ldexp(big(0.75), -148))
    @test PB._expsum_value(Float64, PB._expsum_add(PB._expsum_add(acc0, 0.75, 5), -0.75, 5)) === 0.0
    # a scale w applied to the significand before the final conversion (#373): a sum outside the range of T
    # (or of R) that w brings back is not rounded to 0 or Inf first; the default scale is the unscaled value
    for _ in 1:300
      m, e = signif(rng, Float64, 0), rand(rng, -1400:1400)
      w = abs(signif(rng, T, rand(rng, e0:E)))
      acc = PB._expsum_add(acc0, m, e)
      @test within(PB._expsum_value(T, acc, w), big(w) * bigparts(m, e), 1)
      @test PB._expsum_value(T, acc) === PB._expsum_value(T, acc, 1) === PB._expsum_value(T, acc, one(R))
    end
    lo = PB._expsum_add(acc0, 0.75, 2 * e0 + 10)                 # below the range of T (and of R for Float64)
    @test PB._expsum_value(T, lo) === zero(T) && PB._expsum_value(T, lo, pow2(T, -e0)) === T(0.75) * pow2(T, e0 + 10)
    hi = PB._expsum_add(acc0, 0.75, 2 * E - 10)                  # above it
    @test PB._expsum_value(T, hi) === T(Inf) && PB._expsum_value(T, hi, pow2(T, -E)) === T(0.75) * pow2(T, E - 10)
    @test PB._expsum_value(T, PB._expsum_add(acc0, 0.75, 2 * e0), pow2(T, -E)) === zero(T)     # a value below the range is 0
    @test PB._expsum_value(T, acc0, T(Inf)) === zero(T)        # an exactly zero sum is +0 at every scale
    @test PB._expsum_value(T, PB._expsum_add(acc0, 0.5, 3), zero(T)) === zero(T)
    @test PB._expsum_value(T, PB._expsum_add(acc0, 0.5, 3), T(Inf)) === T(Inf)
    # BigFloat frames whose exponents differ by more than typemax(Int) (#373 review): the shift is not wrapped, the
    # negligible term scales to 0 in either order and the sum stays finite
    @test PB._frame_shift(Float64, 5, 12) === -7 && PB._frame_shift(BigFloat, 5, 12) === -7
    # Eb = typemax(Int) ÷ 2 (2^62 - 1 with a 64-bit Int, 2^30 - 1 with a 32-bit Int), independent of the MPFR range:
    # 2 Eb + 100 > typemax(Int) for either Int width
    Eb = typemax(Int) ÷ 2
    @test PB._frame_shift(BigFloat, -Eb - 100, Eb) === typemin(Int) && PB._frame_shift(BigFloat, Eb, -Eb - 100) === typemax(Int)
    @test PB._frame_shift(BigFloat, -Eb + 100, Eb) === -2Eb + 100       # a difference within Int is exact
    accb0 = PB._expsum_start(BigFloat)
    for (e1, e2) in ((Eb, -Eb - 100), (-Eb - 100, Eb))
      accb = PB._expsum_add(PB._expsum_add(accb0, big(0.5), e1), big(0.75), e2)
      @test accb.ex == max(e1, e2) && accb.s == (e1 > e2 ? big(0.5) : big(0.75)) && iszero(accb.c)
    end
    # many terms of widely different exponents: the sum of the terms, with the accuracy of a compensated sum
    for n in (2, 5, 40)
      es = rand(rng, -900:900, n)
      ms = [signif(rng, Float64, 0) for _ in 1:n]
      acc = acc0
      for i in 1:n
        acc = PB._expsum_add(acc, ms[i], es[i])
      end
      r = sum(bigparts(ms[i], es[i]) for i in 1:n)
      @test relerr(accbig(acc), r) <= 4 * eps(Float64)
    end
    # product, term and dot: significands multiplied (a b), exponents added with the power k
    for _ in 1:200
      a, b = signif(rng, T, rand(rng, e0:E)), signif(rng, T, rand(rng, e0:E))
      k = rand(rng, -300:300)
      acc = PB._expsum_product(acc0, a, b, k)
      @test relerr(bigparts(acc.s, acc.ex), big(a) * big(b) * big(2.0)^k) <= 2 * eps(Float64)
    end
    @test PB._expsum_product(acc0, zero(T), T(3)) === acc0
    @test PB._expsum_product(acc0, T(3), -zero(T)) === acc0
    accd = PB._expsum_dot(acc0, T[1, 2, -3], T[4, -5, 6], 3)
    @test PB._expsum_value(Float64, accd) == (4 - 10 - 18) * 8.0
    @test_throws DimensionMismatch PB._expsum_dot(acc0, T[1, 2], T[1, 2, 3], 0)
    # an overflowing dot with cancellation and a small remainder
    big_ = pow2(T, E - 2)
    accd = PB._expsum_dot(acc0, T[big_, big_, 1], T[big_, -big_, T(3)], 0)
    @test PB._expsum_value(Float64, accd) == 3.0
    # the quadratic form of a dense, sparse and diagonal matrix: Σ aᵢⱼ xᵢ xⱼ 2^k, from products that would
    # overflow or underflow in T, with exact zeros skipped
    for (A, x) in (
        (T[1 -1 0; -1 1 2; 0 2 3] .* pow2(T, E ÷ 2), T[pow2(T, E ÷ 2), pow2(T, E ÷ 2), 0]),
        (T[1 2 0; 2 -4 1; 0 1 5] .* pow2(T, e0 ÷ 2), T[pow2(T, e0 ÷ 2 - 3), 0, -pow2(T, e0 ÷ 2 - 2)]),
        (T[3 1; 1 2] .* T(1.1), T[T(0.7), T(-2.3)]))
      r = sum(big(A[i, j]) * big(x[i]) * big(x[j]) for i in 1:3, j in 1:3 if i <= size(A, 1) && j <= size(A, 2) && i <= length(x) && j <= length(x))
      for M in (A, sparse(A), Matrix(A))
        accq = PB._expsum_quadratic(PB._expsum_start(R), M, x, -1)
        @test relerr(accbig(accq), r / 2) <= 8 * eps(Float64)
      end
    end
    d = T[3, 0, -2] .* pow2(T, e0 ÷ 2)
    xd = T[pow2(T, e0 ÷ 2 - 1), 5, pow2(T, e0 ÷ 2 - 2)]
    accq = PB._expsum_quadratic(PB._expsum_start(R), Diagonal(d), xd, 0)
    @test relerr(accbig(accq), sum(big(d[i]) * big(xd[i])^2 for i in 1:3)) <= 4 * eps(Float64)
  end
end

function test_quadratic_value(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1001)
  @testset "quadratic value: overflow, cancellation and underflow recovery" begin
    qref = qref_simple
    s = E ÷ 2 + 4
    # (1) the dot x'(Ax) overflows alone, and b'x cancels it exactly: v = c. Integer entries times powers
    # of two keep every product exact, so the cancellation is exact in the reference too.
    for trial in 1:12
      n = rand(rng, 2:5)
      Ai = rand(rng, -6:6, n, n); Ai = Ai + Ai'
      xe = rand(rng, s:s+2, n)
      xs = [rand(rng, Bool) ? pow2(T, e) : -pow2(T, e) for e in xe]
      A = T.(Ai) .* pow2(T, 4)
      Ax = big.(A) * big.(xs)
      b = T.(-Ax / 2)
      @test big.(b) == -Ax / 2                      # exact: the products are integers times a power of two
      c = signif(rng, T, rand(rng, -5:5))
      f = QuadraticFunction(A, b, c)
      r = qref(A, b, c, xs)
      @test r == big(c)
      @test isfinite(sum(xs' * (A * xs)) / 2) == false       # the ordinary dot is not finite
      v = f(xs)
      @test within(v, r, 1)
      g = zeros(T, n)
      @test value_and_gradient!(g, f, xs) === v          # the fused oracle takes the same recovery
      @test g == gradient!(zeros(T, n), f, xs)
    end
    # (2) A x overflows: a null-space direction of a signed matrix, whose partial sums overflow (Inf - Inf = NaN, or
    # Inf, as the BLAS kernel of the machine orders and fuses them)
    p = pow2(T, E - s + 5)
    Anull = [p -p; -p p]
    xs = T[pow2(T, s), pow2(T, s)]
    @test !isfinite((Anull * xs)[1])
    b2, c2 = T[1, 2], T(3)
    f = QuadraticFunction(Anull, b2, c2)
    @test within(f(xs), qref(Anull, b2, c2, xs), 1)
    @test within(f(xs), big(3) * big(pow2(T, s)) + 3, 1)
    f0 = QuadraticFunction(Anull)                       # no b, no c: the quadratic form alone is exactly zero
    @test f0(xs) === zero(T)
    @test QuadraticFunction(Anull, nothing, T(5))(xs) === T(5)
    # a true overflow stays Inf (the value is out of range), and stays -Inf with the sign of the value
    fo = QuadraticFunction(T[1 0; 0 1] .* pow2(T, 8), nothing, 0)
    @test fo(T[pow2(T, E - 3), 0]) === T(Inf)
    @test QuadraticFunction(T[-1 0; 0 -1] .* pow2(T, 8), nothing, 0)(T[pow2(T, E - 3), 0]) === -T(Inf)
    # (3) underflow: the products x'(Ax) are subnormal while A x is normal; the value is representable (subnormal)
    # and the ordinary dot has lost bits; the recovered value is rounded once
    lost = 0
    rng = Xoshiro(3)
    for trial in 1:40
      n = rand(rng, 3:6)
      a = e0 ÷ 2 - rand(rng, 10:14)                      # |A| ~ 2^a, and the entries of x ~ 2^xe, so that the value is a few subnormal units
      xe = (e0 - precT + 5 - a) ÷ 2
      A = [signif(rng, T, a) for _ in 1:n, _ in 1:n]; A = A + A'
      xs = [signif(rng, T, xe) for _ in 1:n]
      r = qref(A, nothing, 0, xs)
      @test big(2.0)^(e0 - precT - 1) < abs(r) < big(2.0)^(e0 - precT + 12)   # a few to a few thousand subnormal units
      f = QuadraticFunction(A)
      v = f(xs)
      @test abs(big(v) - r) <= 0.51 * eps(abs(T(r)))                # rounded once (half a unit, up to the tie margin)
      lost += abs(big(dot(xs, A * xs) / 2) - r) > 0.51 * eps(abs(T(r)))   # the ordinary evaluation rounded each product
      g = zeros(T, n)
      @test value_and_gradient!(g, f, xs) === v
    end
    @test lost >= 1                                                  # and it is not a rarity of the seed alone: see the cancellation case below
    # with b and c: the subnormal products of b'x do not matter next to a normal c, the value is the ordinary one
    A = T[1 0; 0 1] .* pow2(T, e0 ÷ 2); xs = T[pow2(T, e0 ÷ 4), pow2(T, e0 ÷ 4 - 1)]
    @test within(QuadraticFunction(A, T[1, 1] .* pow2(T, e0 ÷ 2), T(2))(xs), qref(A, T[1, 1] .* pow2(T, e0 ÷ 2), 2, xs), 1)
    # sparse and diagonal matrices take their own product kernels and stored-entry loops, the same recovery
    a = e0 ÷ 2 - 12; xe = (e0 - 8 - a) ÷ 2
    Ad = Diagonal(T[signif(rng, T, a), signif(rng, T, a - 1), signif(rng, T, a + 1)])
    xs = T[signif(rng, T, xe), signif(rng, T, xe + 1), signif(rng, T, xe - 1)]
    Asp = sparse(T[signif(rng, T, a) 0 signif(rng, T, a - 2); 0 0 0; signif(rng, T, a - 2) 0 signif(rng, T, a)])
    for M in (Ad, Asp)
      f = QuadraticFunction(M)
      r = qref(M, nothing, 0, xs)
      @test within(f(xs), r, 1)
      g = zeros(T, 3)
      @test value_and_gradient!(g, f, xs) === f(xs)
      @test g == gradient!(zeros(T, 3), f, xs)
    end
    # a sparse iterate argument: only the stored entries are read, an unstored coordinate is an exact zero
    xsp = SparseIterate(T, 3); xsp[1] = xs[1]; xsp[3] = xs[3]
    f = QuadraticFunction(Matrix(Ad)); xd = T[xs[1], 0, xs[3]]
    @test f(xsp) === f(xd)
    @test within(f(xsp), qref(Ad, nothing, 0, xd), 1)
  end
end

function test_quadratic_guards(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1002)
  @testset "quadratic recovery trigger and guards" begin
    n = 2
    A0 = T[1 -1; -1 1]
    # an exact zero of a null-space argument, with every product normal: the ordinary value 0 is exact and the
    # underflow test fires but the products are normal, so nothing is recomputed (the result is the same zero)
    f = QuadraticFunction(A0)
    x = T[3, 3]
    v = f(x)
    @test v === zero(T)
    @test PB._quadratic_underflow_risk(f, x, v, T, maximum(abs, x))
    @test PB._quadratic_products_normal(f, x, v, T)
    @test PB._quadratic_checked(f, x, v, T, maximum(abs, x)) === v
    # subnormal products (A and x small): the same test does not allow keeping the ordinary value
    fs = QuadraticFunction(A0 .* pow2(T, e0 ÷ 2))
    xs = T[1, 1] .* pow2(T, e0 ÷ 2 - 2)
    vs = fs(xs)
    @test PB._quadratic_underflow_risk(fs, xs, vs, T, maximum(abs, xs))
    @test !PB._quadratic_products_normal(fs, xs, vs, T)
    # no risk at an exact zero of x, or when |v| is large compared with the underflow threshold
    @test !PB._quadratic_underflow_risk(f, zeros(T, 2), zero(T), T, zero(T))
    @test !PB._quadratic_underflow_risk(f, T[1, 2], T(100), T, T(2))
    @test PB._quadratic_underflow_risk(f, T[1, 2], zero(T), T, T(2))
    # the threshold: kappa floatmin max|x| + N floatmin, in Float64, Inf when it overflows
    @test PB._underflow_threshold(T, 3, T(5), 7) == (3.0 * Float64(floatmin(T))) * 5.0 + 7 * Float64(floatmin(T))
    @test PB._underflow_threshold(T, 2^40, T(1), 0) == 2.0^40 * Float64(floatmin(T))
    @test PB._underflow_threshold(T, 1e308, floatmax(T), 0) === Inf
    # the smallest nonzero exponent over the stored entries (the bit-pattern kernel and the generic one)
    @test PB._min_nonzero_exponent(T[0, 3, -0.375, floatmax(T), T(Inf)]) == -2
    @test PB._min_nonzero_exponent(T[0, T(0), -zero(T)]) == emax(T)
    @test PB._min_nonzero_exponent(T[floatmax(T), 0]) == emax(T)
    @test PB._min_nonzero_exponent(T[T(NaN), 4]) == 2
    @test PB._min_nonzero_exponent([δ, 1, 2]) == exponent(δ) == emin(T) - precision(T) + 1
    @test PB._min_nonzero_exponent(Diagonal(T[0, 8, 0.5])) == -1
    @test PB._min_nonzero_exponent(sparse(T[0 0.25; 0 4])) == -2
    @test PB._min_nonzero_exponent(BigFloat[3, 0.1]) == -4                  # the generic method (no bit patterns)
    @test PB._stored_minexp(transpose(sparse(T[0 0.25; 0 4]))) == -2
    # genuine NaN/Inf data keep the ordinary result: no recomputation hides them
    fi = QuadraticFunction(T[2 1; 1 3], T[1, 1], T(1))
    @test fi(T[Inf, 1]) === T(Inf)
    @test isnan(fi(T[NaN, 1]))
    @test isnan(QuadraticFunction(T[Inf 0; 0 1])(T[0, 1])) && QuadraticFunction(T[Inf 0; 0 1])(T[1, 1]) === T(Inf)    # Inf*0 is a genuine NaN
    @test QuadraticFunction(T[2 0; 0 3], nothing, T(Inf))(T[1, 1]) === T(Inf)
    @test isnan(QuadraticFunction(T[2 0; 0 3], T[NaN, 1], T(1))(T[1, 1]))
    @test isnan(QuadraticFunction(T[1 0; 0 1])(T[Inf, -Inf]))                      # 0 * Inf in the product A x
    # the recovery itself leaves the ordinary result where the data are not finite (a direct call)
    @test PB._quadratic_value_recover(fi, T[Inf, 1], T(7)) === T(7)
    @test PB._quadratic_value_recover(QuadraticFunction(T[Inf 0; 0 1], T[1, 1], T(1)), T[1, 1], T(7)) === T(7)
    @test PB._quadratic_value_recover(QuadraticFunction(T[1 0; 0 1], T[Inf, 1], T(1)), T[1, 1], T(7)) === T(7)
    @test PB._quadratic_value_recover(QuadraticFunction(T[1 0; 0 1], T[1, 1], T(Inf)), T[1, 1], T(7)) === T(7)
    # signed zeros: x = ±0 gives +0 or the exact value of b and c; a negative zero constant keeps a zero value
    @test QuadraticFunction(T[1 2; 2 3])(T[0, -0.0]) === zero(T)
    @test QuadraticFunction(T[1 2; 2 3], T[1, 1], T(2))(T[0, -0.0]) === T(2)
    @test QuadraticFunction(T[1 2; 2 3], nothing, -zero(T))(T[0, -0.0]) == 0
  end
end

function test_quadratic_oracles(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1003)
  @testset "quadratic oracles: fused and standalone, eigendecomposition prox" begin
    rng = Xoshiro(5)
    n = 4
    Q = Matrix(qr(randn(rng, n, n)).Q)
    Λ = T[0.5, 1, 1.5, 2]
    A = T.(Q * Diagonal(Λ) * Q'); A = (A + A') / 2
    b = T.(randn(rng, n)); c = T(0.25)
    f = QuadraticFunction(A, b, c)
    x = T.(randn(rng, n))
    g1, g2 = zeros(T, n), zeros(T, n)
    @test value_and_gradient!(g1, f, x) === f(x)
    @test g1 == gradient!(g2, f, x)
    @test within(f(x), qref_simple(A, b, c, x), 8)
    # the gradient Ax + b to the accuracy of a dot product of length n: n eps |A||x|
    gref = big.(A) * big.(x) + big.(b)
    @test all(abs.(big.(g1) .- gref) .<= n * eps(T) .* (abs.(big.(A)) * abs.(big.(x)) .+ abs.(big.(b))))
    # a gradient of another element type: the fused oracle returns the standalone value and the standalone gradient
    gw = zeros(Float64, n)
    T === Float32 && (@test value_and_gradient!(gw, f, x) == f(x); @test gw == gradient!(zeros(Float64, n), f, x))
    # prox: (I + γA) z = x - γb, solved in BigFloat; the eigendecomposition is computed once, on first use
    for γ in (T(1e-3), T(1), T(50))
      reset_cache!(f)
      z = prox!(zeros(T, n), f, x, γ)
      zb = (Matrix{BigFloat}(I, n, n) + big(γ) * big.(A)) \ (big.(x) - big(γ) * big.(b))
      @test all(abs.(big.(z) .- zb) .<= 30 * n * eps(T) * maximum(abs, zb))
      @test prox!(zeros(T, n), f, x, γ) == z                               # the cached factorization
      xa = copy(x)
      @test prox!(xa, f, xa, γ) == z                                       # exact input/output aliasing
      y = zeros(T, n)
      v = value_and_prox!(y, f, x, γ)
      @test y == z && v === f(y)                                           # the value is that at the stored point
      @test prox(f, x, γ) == z
    end
    # the prox without b is the plain resolvent; a zero-matrix function has the identity prox
    f0 = QuadraticFunction(zeros(T, n, n))
    @test prox!(zeros(T, n), f0, x, T(7)) ≈ x rtol = 10 * eps(T)
  end
end

function test_scaled_values(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1004)
  @testset "Scaled values: overflow, underflow and exact zeros through the factor" begin
    p = E ÷ 2 + 20                                   # two factors 2^±p have a product 2^±(E+39) outside the range
    α1 = α2 = pow2(T, -p)
    β1 = β2 = pow2(T, p)
    # single factor, the leaf value overflows and the factor is below one: recovered from the value parts (SqrNormL2)
    f = SqrNormL2(one(T)); x = T[pow2(T, E ÷ 2 + 3), -pow2(T, E ÷ 2 + 2)]
    α = pow2(T, -(E - 3)) * T(1.3)
    @test f(x) === T(Inf)
    @test within(Scaled(f, α)(x), big(α) * sqval(1, nothing, x), 2)
    @test within((α * f)(x), big(α) * sqval(1, nothing, x), 2)          # α*f and f*α construct Scaled
    @test (f * α)(x) === (α * f)(x)
    # the factor above one and the leaf value zero or subnormal: restored from the parts, to the accuracy of the leaf
    for xe in (e0 ÷ 2 - 20, e0 ÷ 2 - 5, e0 ÷ 2 - 1)
      x = T[signif(rng, T, xe)]; α = pow2(T, E - 10) * T(1.7)
      @test abs(f(x)) < floatmin(T)
      r = big(α) * sqval(1, nothing, x)
      @test within(Scaled(f, α)(x), r, 4)
    end
    # an exactly zero value stays exactly zero (+0), however large the factor is; no recomputed rounding noise
    @test Scaled(f, pow2(T, E - 10))(zeros(T, 3)) === zero(T)
    @test Scaled(SqrNormL2(T(3), T[2, 2]), pow2(T, E - 10))(T[2, 2]) === zero(T)
    @test Scaled(SqrNormL2(zero(T)), pow2(T, E - 10))(T[1, 2]) === zero(T)
    # NormL1, single factor: the level absorbs the factor
    f1 = NormL1(pow2(T, E - 20)); x = T[pow2(T, 60), -pow2(T, 59)]
    @test f1(x) === T(Inf)
    α = pow2(T, -(E - 30)) * T(1.1)
    @test within(Scaled(f1, α)(x), big(α) * l1val(pow2(T, E - 20), nothing, x), 2)
    # nested factors whose product is not a normal number: the chain keeps the exponent sum
    s1 = Scaled(Scaled(f1, α1), α2)
    @test s1 isa Scaled{<:Scaled} && PB._chained(s1)
    @test !(floatmin(T) <= α1 * α2 <= floatmax(T))
    @test within(s1(x), big(α1) * big(α2) * l1val(pow2(T, E - 20), nothing, x), 1)           # fold into the level
    # (b) no level can hold the factor: the level is small and the weights are large (partial fold, window shift)
    fw = NormL1(pow2(T, -10), T[pow2(T, E - 5), pow2(T, E - 6)]); xw = T[pow2(T, 30) * T(1.3), -pow2(T, 29) * T(1.7)]
    @test fw(xw) === T(Inf)
    @test within(Scaled(Scaled(fw, α1), α2)(xw), big(α1) * big(α2) * l1val(pow2(T, -10), fw.w, xw), 2)
    # (c) the factor is above one and the leaf value underflows to zero: fold into the level gives the value
    fu = NormL1(pow2(T, -(E ÷ 2)), T[pow2(T, -(E - 5))]); xu = T[pow2(T, -(E ÷ 2)) * T(1.1)]
    @test fu(xu) === zero(T)
    @test within(Scaled(Scaled(fu, β1), β2)(xu), big(β1) * big(β2) * l1val(fu.λ0, fu.w, xu), 1)
    # (c2) the level cannot hold the factor (it overflows) and the leaf value is subnormal: the partial fold
    fv = NormL1(pow2(T, E ÷ 2), T[pow2(T, -(E - 5))]); xv = T[pow2(T, -(E ÷ 2) - 10) * T(1.9)]
    @test 0 < fv(xv) < floatmin(T)
    @test within(Scaled(Scaled(fv, β1), β2)(xv), big(β1) * big(β2) * l1val(fv.λ0, fv.w, xv), 2)
    # a result that is representable only as the product of the exponents: exact zero stays zero
    @test Scaled(Scaled(fv, β1), β2)(T[0]) === zero(T)
    @test Scaled(Scaled(fu, β1), β2)(T[-0.0]) === zero(T)
    # SqrNormL2 under a chain: overflow below one and underflow above one, from the retained exponent
    y = T[1, -2]; x = T[pow2(T, E - 3), pow2(T, E - 4)]
    fq = SqrNormL2(T(1.5), y)
    @test fq(x) === T(Inf)
    @test within(Scaled(Scaled(fq, α1), α2)(x), big(α1) * big(α2) * sqval(T(1.5), y, x), 2)
    xs = T[pow2(T, e0 ÷ 2 - 3), -pow2(T, e0 ÷ 2 - 4)] * T(1.3)
    @test within(Scaled(Scaled(SqrNormL2(T(1.5)), β1), β2)(xs), big(β1) * big(β2) * sqval(T(1.5), nothing, xs), 4)
    @test Scaled(Scaled(SqrNormL2(T(1.5)), β1), β2)(zeros(T, 2)) === zero(T)
    # a wrapper in a wrapper with an ordinary product of its factors (not merged): the parts of the inner one are used
    inner = Scaled(SqrNormL2(one(T)), pow2(T, 5))
    outer = Scaled{typeof(inner), T}(inner, pow2(T, -(E - 10)))
    xo = T[pow2(T, E ÷ 2 + 4)]
    @test inner(xo) === T(Inf) && !PB._chained(outer)
    @test within(outer(xo), big(pow2(T, -(E - 10))) * big(pow2(T, 5)) * sqval(1, nothing, xo), 4)
    # infinite factor: Inf*0 is 0 where the function is certainly zero (a norm at the zero vector), Inf elsewhere
    @test Scaled(NormL1(T(2)), T(Inf))(zeros(T, 2)) === zero(T)
    @test Scaled(NormL1(T(2)), T(Inf))(T[0, 1]) === T(Inf)
    @test Scaled(NormL1(T(2), T[0, 3]), T(Inf))(T[5, 0]) === zero(T)       # the unpenalized entry does not count
    @test Scaled(NormL1(T(2), T[1, 0]), T(Inf))(T[0, 5]) === zero(T)
    @test Scaled(NormL1(T(2), T[1, Inf]), T(Inf))(T[0, 5]) === T(Inf)
    # genuine NaN/Inf data under a factor
    @test isnan(Scaled(NormL1(T(2)), pow2(T, -E))(T[NaN, 1]))
    @test Scaled(NormL1(T(2)), pow2(T, -E))(T[Inf, 1]) === T(Inf)
    @test isnan(Scaled(Scaled(fu, β1), β2)(T[NaN]))
    @test Scaled(Scaled(f1, α1), α2)(T[Inf, 1]) === T(Inf)
    # (d) the partial fold evaluates at the end of its window and recentres a value near the top of the range (precT + 16 binades)
    pα = E - (T === Float64 ? 23 : 7)
    e1 = 2pα - E - 8
    fe = NormL1(pow2(T, -e1) * T(1.1))                                  # α λ0 > floatmax: no level holds the factor, and w = 1 is not scaled
    xe = T[pow2(T, e0 - 3 + e1) * T(1.3)]
    se = Scaled(Scaled(fe, pow2(T, pα)), pow2(T, pα))
    @test PB._chained(se) && !(floatmin(T) <= pow2(T, pα) * pow2(T, pα) <= floatmax(T))
    @test 0 < fe(xe) < floatmin(T)
    @test PB._level_window(fe, T, T) !== nothing
    @test within(se(xe), big(pow2(T, pα))^2 * l1val(fe.λ0, nothing, xe), 3)
    # an infinite level in a chain: no window, the product with the factors stays infinite; a non-IEEE level is read in its own type
    @test Scaled(Scaled(NormL1(T(Inf)), α1), α2)(T[1]) === T(Inf)
    @test PB._level_window(NormL1(T(Inf)), T, T) === nothing
    Wl = T === Float32 ? Float64 : BigFloat
    fbl = NormL1(Wl(2)^(T === Float32 ? 200 : 1500))
    @test within(Scaled(Scaled(fbl, α1), α2)(T[pow2(T, E ÷ 2)]), big(α1) * big(α2) * l1val(fbl.λ0, nothing, T[pow2(T, E ÷ 2)]), 3)
    # a rational factor is not an IEEE float: it folds as it is, below one, into the level
    @test Scaled(NormL1(pow2(T, E - 2)), 1 // 4)(T[8]) === pow2(T, E - 1)
    @test PB._value_fold_scale(1 // 4) === 1 // 4 && PB._partial_scale(1 // 4) === nothing
    @test PB._value_fold_scale(T(Inf)) === T(Inf)
    @test PB._partial_plan(T(0.5), T(Inf))[2] == -1 && PB._partial_plan(T(2), zero(T))[2] == 1 && PB._partial_plan(1 // 2, T(Inf)) == (nothing, 0)
  end
end

function test_scaled_oracles(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1005)
  @testset "Scaled oracles on factor chains: gradient, prox, fused and block forms" begin
    rng = Xoshiro(11)
    p = E ÷ 2 + 20
    α1 = α2 = pow2(T, -p)
    # gradient of a chain: λ(x - y) times the product of the factors, formed with the exponent last
    y = T[1, -2, 0.5]; x = T[pow2(T, E - 5) * T(1.3), -pow2(T, E - 6) * T(1.1), 3]
    λ = T(1.5)
    s = Scaled(Scaled(SqrNormL2(λ, y), α1), α2)
    gref = big(α1) * big(α2) * big(λ) .* (big.(x) .- big.(y))
    g = gradient!(zeros(T, 3), s, x)
    @test all(within(g[i], gref[i], 3) for i in 1:3)
    g2 = zeros(T, 3)
    v = value_and_gradient!(g2, s, x)
    @test g2 == g                                                             # the fused gradient is the standalone one
    @test v === s(x)                                                          # and its value is the standalone value
    @test within(v, big(α1) * big(α2) * sqval(λ, y, x), 2)
    # a symmetric owner: the stored coordinates are scaled once each
    xo = SymmetricSparseIterate(T, 3); xo[2, 1] = x[1]; xo[3, 3] = x[2]
    go = SymmetricSparseIterate(T, 3)
    so = Scaled(Scaled(SqrNormL2(λ), α1), α2)
    gradient!(go, so, xo)
    xm = Matrix(xo)
    @test all(within(go[r, c], big(α1) * big(α2) * big(λ) * big(xm[r, c]), 3) for r in 1:3, c in 1:3)
    @test within(so(xo), big(α1) * big(α2) * sqval(λ, nothing, xm), 2)       # the owner counts the off-diagonal entry twice
    # a single factor, an ordinary Scaled, scales the gradient and the value as plain products
    s1 = Scaled(SqrNormL2(λ, y), T(3))
    @test gradient!(zeros(T, 3), s1, x) == T(3) .* gradient!(zeros(T, 3), SqrNormL2(λ, y), x)
    # the prox of a chain with the SqrNormL2 leaf: the step is the product αγ, formed with the exponent last
    xs = T[3, 5, -2]
    γ = pow2(T, E - 5)
    τ = big(α1) * big(α2) * big(γ) * big(λ)
    zref = (big.(xs) .+ τ .* big.(y)) ./ (1 + τ)
    z = prox!(zeros(T, 3), s, xs, γ)
    @test all(within(z[i], zref[i], 4) for i in 1:3)
    @test z == T[prox_block(s, xs[i], i, γ) for i in 1:3]                      # prox_block takes the same route
    xa = copy(xs)
    @test prox!(xa, s, xa, γ) == z                                              # exact aliasing
    yv = zeros(T, 3)
    vv = value_and_prox!(yv, s, xs, γ)
    @test yv == z && vv === s(yv)                                              # the value is that at the stored point
    @test within(vv, big(α1) * big(α2) * sqval(λ, y, z), 4)
    # the prox of a chain with a NormL1 leaf whose level absorbs the factors
    f1 = NormL1(pow2(T, E - 20)); sl = Scaled(Scaled(f1, α1), α2)
    γ = pow2(T, -30)
    t = big(α1) * big(α2) * big(γ) * big(pow2(T, E - 20))
    xl = T.(big.(T[3, -0.5, 7]) .* t)
    zl = prox!(zeros(T, 3), sl, xl, γ)
    @test all(within(zl[i], shrinkb(big(xl[i]), t), 2) for i in 1:3)
    @test zl == T[prox_block(sl, xl[i], i, γ) for i in 1:3]
    yl = zeros(T, 3)
    @test value_and_prox!(yl, sl, xl, γ) |> v -> within(v, big(α1) * big(α2) * l1val(pow2(T, E - 20), nothing, yl), 2)
    @test yl == zl
    # a single factor and a step whose product leaves the range: the chain route forms the coefficient from both
    for (αf, γf, λf) in ((pow2(T, E - 10), pow2(T, 30), pow2(T, -(E - 20))), (pow2(T, -(E - 10)), pow2(T, -30), pow2(T, E - 20)))
      sf = Scaled(NormL1(λf), αf)
      @test !(floatmin(T) <= αf * γf <= floatmax(T))
      tf = big(αf) * big(γf) * big(λf)
      xf = T.(big.(T[2, -3.5, 0.75]) .* tf)
      zf = prox!(zeros(T, 3), sf, xf, γf)
      @test all(within(zf[i], shrinkb(big(xf[i]), tf), 2) for i in 1:3)
      @test zf == T[prox_block(sf, xf[i], i, γf) for i in 1:3]
      yf = zeros(T, 3)
      @test within(value_and_prox!(yf, sf, xf, γf), big(αf) * l1val(λf, nothing, yf), 2) && yf == zf
    end
    # a function with an infinite level is fixed at zero whatever the factors and the step are
    sh = Scaled(Scaled(NormL1(T(Inf)), α1), α2)
    @test prox!(zeros(T, 2), sh, T[3, -4], T(1)) == T[0, 0]
    @test value_and_prox!(zeros(T, 2), sh, T[3, -4], T(1)) === zero(T)
    @test prox!(zeros(T, 2), Scaled(NormL1(T(Inf), T[1, 0]), T(7)), T[3, -4], T(2)) == T[0, -4]
    # the lipschitz constant and the kkt violation of a chain, with the exponent last
    @test lipschitz(Scaled(Scaled(SqrNormL2(λ), α1), α2)) == PB._apply_scale(PB._scaled_chain(Scaled(Scaled(SqrNormL2(λ), α1), α2))[2], λ)
    @test within(lipschitz(Scaled(Scaled(SqrNormL2(pow2(T, E - 5)), pow2(T, -p)), pow2(T, -p))), big(pow2(T, E - 5)) * big(α1) * big(α2), 2)
    cl = big(α1) * big(α2) * big(pow2(T, E - 20))                   # the folded level of the chain: kkt |g| - level
    gk = T.(big.(T[4, -5, 1.5]) .* cl)
    skk = Scaled(Scaled(f1, α1), α2)
    @test all(within(kkt_violation(skk, gk, i), abs(big(gk[i])) - cl, 2) for i in 1:3)
    # no level folds: the violation of the function at g / (the factors), times the factors
    fk = NormL1(pow2(T, -10), T[pow2(T, E - 5), pow2(T, E - 6), pow2(T, E - 7)])
    ck = big(α1) * big(α2) * big(pow2(T, -10)) .* big.(fk.w)
    gk = T.(big.(T[4, -5, 1.5]) .* ck)
    skk = Scaled(Scaled(fk, α1), α2)
    @test all(within(kkt_violation(skk, gk, i), abs(big(gk[i])) - ck[i], 4) for i in 1:3)
    # the same through the block-coordinate form on an array and on a block iterate
    @test all(within(PB._kkt_violation(skk, gk, zeros(T, 3), i), abs(big(gk[i])) - ck[i], 4) for i in 1:3)
  end
end

function test_scaled_array_steps(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1006)
  @testset "Scaled array steps: folded, shifted and rounded routes" begin
    q = E ÷ 4 + 30                                    # a factor outside the band 2^±(E÷4) takes the array route
    x = T[3, -5, 0.25]; γ = T[1, 2, 4]
    # folded: the level holds the whole factor
    α = pow2(T, q); λ0 = pow2(T, -q) * T(1.3)
    f = NormL1(λ0); s = Scaled(f, α)
    @test PB._array_route(s, x, γ)
    @test PB._array_fold(f, PB._scale_start(α), γ)[3] === :folded
    t = big(α) * big(λ0) .* big.(γ)
    z = prox!(zeros(T, 3), s, x, γ)
    @test all(within(z[i], shrinkb(big(x[i]), t[i]), 2) for i in 1:3)
    y = zeros(T, 3)
    @test within(value_and_prox!(y, s, x, γ), big(α) * l1val(λ0, nothing, y), 2) && y == z
    # a factor inside the band is a plain product with each step (no chain)
    sm = Scaled(NormL1(T(0.5)), T(3))
    @test !PB._array_route(sm, x, γ)
    @test prox!(zeros(T, 3), sm, x, γ) == T[prox_block(sm, x[i], i, γ[i]) for i in 1:3]
    # shifted: the level cannot hold the factor (it overflows), a power of two moves from the steps to the level
    λ0 = pow2(T, E - q + 10) * T(1.3)
    f = NormL1(λ0); s = Scaled(f, α)
    γs = T[pow2(T, -q - 5), pow2(T, -q - 6), pow2(T, -q - 7)] * T(1.1)
    @test PB._array_fold(f, PB._scale_start(α), γs)[3] === :shifted
    t = big(α) * big(λ0) .* big.(γs)
    xs = T.(big.(T[3, -5, 0.25]) .* t)
    z = prox!(zeros(T, 3), s, xs, γs)
    @test all(within(z[i], shrinkb(big(xs[i]), t[i]), 2) for i in 1:3)
    y = zeros(T, 3)
    v = value_and_prox!(y, s, xs, γs)
    @test y == z && within(v, big(α) * l1val(λ0, nothing, y), 2)                 # the value of the chain, not of the shifted function
    # rounded: a function without levels to fold takes each step multiplied by the chain with the exponent last
    pp = E ÷ 2 + 20; a1 = a2 = pow2(T, -pp)
    w = T[1, 2, 3] .* pow2(T, E ÷ 2)
    fr = WeightedSquare(w)
    sr = Scaled(Scaled(fr, a1), a2)
    γr = T[pow2(T, E - 1) * T(1.1), pow2(T, E - 2) * T(1.3), pow2(T, E - 3) * T(1.7)]
    @test PB._array_fold(fr, PB._scaled_chain(sr)[2], γr)[3] === :rounded
    xr = T[3, -5, 0.25]
    τ = big(a1) * big(a2) .* big.(γr)
    zr = prox!(zeros(T, 3), sr, xr, γr)
    @test all(within(zr[i], big(xr[i]) / (1 + τ[i] * big(w[i])), 4) for i in 1:3)
    yr = zeros(T, 3)
    vr = value_and_prox!(yr, sr, xr, γr)
    @test yr == zr
    @test within(vr, big(a1) * big(a2) * sum(big.(w) .* big.(yr) .^ 2) / 2, 4)
    # a stored infinite level fixes every entry, the steps are the caller's array
    @test PB._array_fold(NormL1(T(Inf)), PB._scale_start(α), γ)[3] === :folded
    @test prox!(zeros(T, 3), Scaled(NormL1(T(Inf)), α), x, γ) == zeros(T, 3)
    # an empty step array has nothing to shift; no positive finite step has no shift either
    @test PB._shifted_fold(NormL1(T(2)), PB._scale_start(α), T[]) === nothing
    @test PB._shifted_fold(NormL1(T(2)), PB._scale_start(α), T[0, Inf, -1]) === nothing
    # a chain with an array step
    pp = E ÷ 2 + 20; a1 = a2 = pow2(T, -pp)
    sc = Scaled(Scaled(NormL1(pow2(T, E - 20)), a1), a2)
    tc = big(a1) * big(a2) * big(pow2(T, E - 20)) .* big.(γ)
    xc = T.(big.(T[3, -5, 0.25]) .* tc)
    zc = prox!(zeros(T, 3), sc, xc, γ)
    @test all(within(zc[i], shrinkb(big(xc[i]), tc[i]), 2) for i in 1:3)
    # separable and zero functions under an array step; the steps must match
    @test prox!(zeros(T, 3), ZeroFunction(), x, γ) == x
    @test value_and_prox!(zeros(T, 3), ZeroFunction(), x, γ) === zero(T)
    @test_throws DimensionMismatch prox!(zeros(T, 3), NormL1(T(1)), x, T[1, 2])
  end
end

function test_normL1_values(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1007)
  @testset "NormL1 values: levels and weights outside the range, infinite and zero parameters" begin
    rng = Xoshiro(21)
    # weighted dense values: the level times the weight overflows or underflows, the final value is representable
    for (λ0, w, xe) in ((pow2(T, E - 10), T[pow2(T, 30), pow2(T, 29)], -100), (pow2(T, -(E - 10)), T[pow2(T, -30), pow2(T, -31)], 100))
      x = T[signif(rng, T, xe), signif(rng, T, xe - 1)]
      f = NormL1(λ0 * T(1.3), w)
      @test !(floatmin(T) <= f.λ0 * w[1] <= floatmax(T))
      @test within(f(x), l1val(f.λ0, w, x), 2)
      xsp = SparseIterate(T, 2); xsp[1] = x[1]; xsp[2] = x[2]
      @test f(xsp) === f(x)                                  # the stored entries take the same value entries
    end
    # the value entry and the positive product, where the factors leave the range and the final value is representable
    @test value_entry(NormL1(pow2(T, E - 10), T[pow2(T, 30)]), T(-3), 1) === T(Inf)          # 3 * 2^(E + 20): out of range, Inf
    @test within(value_entry(NormL1(pow2(T, E - 10), T[pow2(T, 30)]), pow2(T, -100) * T(-1.5), 1), big(2.0)^(E - 80) * 1.5, 1)
    @test within(PB._positive_product(pow2(T, E - 10), pow2(T, 30), pow2(T, -100)), big(2.0)^(E - 80), 1)
    # an infinite weight gives Inf away from zero and the zero entry is free; a zero weight is unpenalized at any entry
    fw = NormL1(T(2), T[Inf, 1, 0])
    @test fw(T[0, 3, Inf]) === T(6)
    @test fw(T[1, 3, 5]) === T(Inf)
    @test NormL1(T(0), T[Inf, 1])(T[1, 3]) === T(Inf) && NormL1(T(0), T[Inf, 1])(T[0, 3]) === zero(T)    # an infinite weight beats a zero level
    @test NormL1(T(Inf), T[0, 1])(T[5, 0]) === zero(T)
    # genuine NaN and Inf entries; the unweighted value, the zero level and the infinite level
    @test isnan(NormL1(T(2))(T[NaN, 1])) && NormL1(T(2))(T[Inf, -1]) === T(Inf)
    @test NormL1(zero(T))(T[NaN, Inf]) === zero(T)                       # the documented zero level
    @test NormL1(T(Inf))(zeros(T, 3)) === zero(T) && NormL1(T(Inf))(T[0, 1]) === T(Inf)
    @test isnan(NormL1(T(Inf))(T[NaN, 0]))
    @test isnan(NormL1(T(2), T[1, 1])(T[NaN, 1])) && NormL1(T(2), T[1, 1])(T[Inf, 1]) === T(Inf)
    @test NormL1(T(2))(T[-0.0, 0.0]) === zero(T)                          # signed zeros: |-0| = +0
    # A mixed level is converted before the unweighted dense value is formed.
    W = T === Float32 ? Float64 : BigFloat
    e = T === Float32 ? 200 : 1500
    for F in (NormL1, NormL1Nonneg)
      @test F(W(0.5))(T[1, 2]) === T(1.5)
      @test F(W(2)^e)(T[pow2(T, -(T === Float32 ? 100 : 1000))]) === T(Inf)
      @test F(W(2)^-e)(T[pow2(T, T === Float32 ? 100 : 1000)]) === zero(T)
      @test F(W(2)^e)(T[Inf, 1]) === T(Inf)
      @test isnan(F(W(2)^e)(T[NaN, 1]))
      @test F(W(2)^e)(zeros(T, 2)) === zero(T)
    end
    @test NormL1Nonneg(W(2)^-e)(T[-1, 2]) === T(Inf)
    # the scaled sum with its compensated accumulation
    xs = T[1, -2, 3] .* pow2(T, 40)
    sf = PB._power_factors(T, -40)
    @test PB._scaled_value_sum(xs, sf, abs) == T(6)
    @test PB._scaled_value_sum(T[1, 1e-8, -1], PB._power_factors(T, 0)) ≈ T(1e-8) rtol = 4 * eps(T)         # the small term survives the cancellation
  end
end

# Issue #684: the absent weight of an unweighted NormL1 promoted the entry value to Float64 (Float32 data).
function test_normL1_value_entry_type(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  rng = Xoshiro(684)
  @testset "NormL1 value entries: the unweighted entry type (#684)" begin
    ref(λ, v) = big(λ) * abs(big(v))
    unw(λ, v) = value_entry(NormL1(λ), v, 1)
    wtd(λ, v) = value_entry(NormL1(λ, T[1]), v, 1)
    # the entry value is in T, inferred, weighted or not
    @test (@inferred value_entry(NormL1(T(0.3)), T(-2), 1)) isa T
    @test (@inferred value_entry(NormL1(T(0.3), T[1, 2]), T(-2), 2)) isa T
    # ordinary levels: one rounding of λ0|v|, the same bits as a unit weight, inputs subnormal to huge
    for _ in 1:200
      λ = abs(signif(rng, T, rand(rng, -20:20)))
      v = signif(rng, T, rand(rng, (e0 - precision(T) + 2):(E - 21)))
      @test unw(λ, v) === wtd(λ, v) === T(ref(λ, v))
    end
    # zero, infinite and NaN levels and inputs (the zero factor gives +0 before NaN or Inf)
    for λ in (zero(T), T(2), T(Inf)), v in (zero(T), -zero(T), T(3), T(-Inf), T(NaN))
      r = unw(λ, v)
      @test r isa T && isequal(r, wtd(λ, v))
      expected = (iszero(λ) || iszero(v)) ? zero(T) : isnan(v) ? T(NaN) : isinf(λ) || isinf(v) ? T(Inf) : T(6)
      @test isequal(r, expected)
    end
    @test value_entry(NormL1(T(2), T[Inf, 0]), T(3), 1) === T(Inf)     # weighted: an infinite weight away from zero
    @test value_entry(NormL1(T(2), T[Inf, 0]), zero(T), 1) === zero(T)
    @test value_entry(NormL1(T(2), T[Inf, 0]), T(3), 2) === zero(T)    # and a zero weight
    # subnormal, tiny and huge factors (the exceptional product): one neighbouring float or subnormal spacing
    for (λ, v) in ((δ, T(3)), (3δ, T(0.7)), (floatmin(T) / 3, pow2(T, 30) * T(1.3)), (pow2(T, e0 - 5), T(1.9)),
                   (T(0.75), 5δ), (pow2(T, -40), floatmin(T) * T(1.5)), (floatmax(T) / 2, T(1.5)), (floatmax(T) / 2, T(3)),
                   (floatmax(T), pow2(T, -E) * T(1.7)), (prevfloat(T(Inf)), δ), (pow2(T, E - 10), pow2(T, -E - 3)))
      r = unw(λ, v)
      @test r isa T && r === wtd(λ, v)
      @test within(r, ref(λ, v), 1)
    end
    # dense, sparse-iterate and symmetric sparse-iterate values: in T, against the BigFloat sum of the entries
    λ = T(0.3)
    f, fw = NormL1(λ), NormL1(λ, ones(T, 4))
    x = T[signif(rng, T, 0), 0, signif(rng, T, -3), signif(rng, T, 2)]
    @test (@inferred f(x)) isa T && within(f(x), l1val(λ, nothing, x), 2)
    xsp = SparseIterate(T, 4); xsp[1] = x[1]; xsp[3] = x[3]; xsp[4] = x[4]
    @test (@inferred f(xsp)) isa T && f(xsp) === fw(xsp) && within(f(xsp), l1val(λ, nothing, x), 2)
    xo = SymmetricSparseIterate(T, 2); xo[2, 1] = x[1]; xo[2, 2] = x[3]
    fs = NormL1(λ, ones(T, 2, 2))
    @test (@inferred f(xo)) isa T && f(xo) === fs(xo)
    @test within(f(xo), l1val(λ, nothing, T[x[1], x[1], x[3]]), 2)          # the off-diagonal entry counts twice
    # the dense overflow fallback sums the value entries: Σ|x| overflows, λ0 Σ|x| does not
    xb = T[floatmax(T), floatmax(T) / 2]; fb = NormL1(pow2(T, -10))
    @test !isfinite(sum(abs, xb)) && fb(xb) isa T && within(fb(xb), l1val(fb.λ0, nothing, xb), 2)
    # a wider level keeps its precision: the entry is not narrowed to the argument's type
    W = T === Float32 ? Float64 : BigFloat
    λw = one(W) + eps(T) / 1024
    @test (@inferred value_entry(NormL1(λw), T(3), 1)) isa W
    @test value_entry(NormL1(λw), T(3), 1) == 3 * λw
    @test value_entry(NormL1(T(2)), W(3), 1) isa W                     # and a wider argument
  end
end

# Issue #373: terms λ0 wᵢ |xᵢ| that round into the subnormal range (or to zero) lost up to δ/2 each, also when the
# total is normal. Tolerances: Float32 sums are recomputed from exact significand products in Float64 and rounded
# once to Float32 (1 ulp, the #373 case exactly); Float64 sums round each significand product, the compensated sum,
# the level product and a subnormal result once (3 ulp, one subnormal spacing per rounding below floatmin). A kept
# ordinary sum is the unchanged loop, compared bitwise. Sums in another order (symmetric, sparse) are not compared
# bitwise with the dense value.
function test_normL1_value_underflow(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  p = precision(T)
  tol = T === Float32 ? 1 : 3
  rng = Xoshiro(373)
  # the representations whose values read the same entries (block groups in two halves, the second half active
  # only where it holds a nonzero entry)
  function reps(x)
    n = length(x)
    xs = SparseIterate(T, n)
    for i in 1:n
      iszero(x[i]) || (xs[i] = x[i])
    end
    xb = BlockIterate(copy(x), n == 1 ? [[1]] : [collect(1:2:n), collect(2:2:n)])
    (dense = x, view = view(x, :), sparse = xs, block = xb)
  end
  # the loop of the dense weighted value before #373, as an independent per-term rounding: what was returned
  oldsum(λ, w, x) = (s = zero(T); for i in eachindex(x); s += (λ * w[i]) * abs(x[i]); end; s)
  ldexp_rounds = ldexp(0.75, -1074) === nextfloat(0.0)
  # the ordinary SIMD loop as _value_dense inlines it (a constant `false`: a call with a runtime flag may vectorize,
  # and so sum, in another order)
  l1loop(f, x) = PB._l1_value_sum(f, x, false)
  @testset "NormL1 values: products that round below floatmin (#373)" begin
    # 1. the reproducer of #373 (Float32), and its analogue at the precision of T: every product 2^(e0-9) + δ/2
    # rounds to 2^(e0-9) (a tie, to even); 512 of them lose 2^(e0-p+9), 256 units of the normal total 2^e0
    w = fill(pow2(T, e0), 512)
    x = fill(pow2(T, -9) + pow2(T, -p), 512)
    @test big(x[1]) == big(2.0)^-9 + big(2.0)^-p                       # the stored value, not a decimal approximation
    r = l1val(one(T), w, x)
    @test r == big(2.0)^e0 + big(2.0)^(e0 - p + 9)
    f = NormL1(one(T), w)
    @test oldsum(one(T), w, x) === floatmin(T) && (r - big(floatmin(T))) / eps(floatmin(T)) == 256
    @test f(x) === T(r)                                                 # correctly rounded (exactly representable)
    T === Float32 && @test f(x) === 1.1755302f-38 && T(r) - floatmin(T) == 256 * eps(floatmin(T))
    for (k, y) in pairs(reps(x))
      @test f(y) === T(r)
      @test NormL1(floatmin(T))(y) === T(r)                             # the unweighted level, as a value entry
    end
    # 3. normal coefficients whose products are subnormal, random: n, level and weights vary, every product is below
    # floatmin (λ < 2^(exponent(λ)+1), w < 1, |x| < 2^(e0-exponent(λ)-1)), from just below it to below δ/2
    for _ in 1:150
      n = rand(rng, 1:200)
      λ = abs(signif(rng, T, rand(rng, -30:30)))
      w = [abs(signif(rng, T, rand(rng, -8:0))) for _ in 1:n]
      x = [signif(rng, T, e0 - exponent(λ) - rand(rng, 1:(p + 3))) for _ in 1:n]
      x[rand(rng, 1:n)] = zero(T)
      f = NormL1(λ, w)
      r = l1val(λ, w, x)
      for (k, y) in pairs(reps(x))
        @test within(f(y), r, tol)
      end
    end
    # 4. and 6. products rounded to zero one by one: an aggregate that is subnormal, below δ/2 (+0) and exactly zero
    for (n, q, expected) in ((4096, T(0.375), 1536δ), (4, T(3) / 16, δ), (2, T(1) / 8, zero(T)))
      w = fill(floatmin(T), n)
      x = fill(q * eps(T), n)                                           # each product q δ < δ/2
      @test oldsum(one(T), w, x) === zero(T)
      @test T(l1val(one(T), w, x)) === expected
      for (k, y) in pairs(reps(x))
        v = NormL1(one(T), w)(y)
        # the shared kernel applies the exponent with ldexp, which truncates a subnormal result on Julia 1.10 (a Float64
        # value is then within one subnormal spacing, the documented contract); Float32 rounds through Float64
        @test v === expected || (!ldexp_rounds && T === Float64 && within(v, l1val(one(T), w, x), 1))
      end
    end
    for z in (zeros(T, 5), T[-0.0, 0, -0.0])                           # exact zeros, signed included: +0
      for (k, y) in pairs(reps(z))
        @test NormL1(one(T), fill(floatmin(T), length(z)))(y) === zero(T)
      end
    end
    # the exact-zero scan (_all_zero): zeros of either sign only; NaN, ±Inf and δ are not zero, in any position of a
    # vectorized pass; views, stored values and integers
    @test PB._all_zero(T[]) && PB._all_zero(zeros(T, 37)) && PB._all_zero(T[-0.0, 0, -0.0])
    for v in (δ, -δ, T(NaN), T(Inf), -T(Inf), floatmin(T), one(T)), k in (1, 17, 37)
      z = zeros(T, 37); z[k] = v
      @test !PB._all_zero(z) && !PB._all_zero(view(z, :)) && PB._all_zero(view(z, setdiff(1:37, k)))
    end
    @test PB._all_zero([0, 0]) && !PB._all_zero([0, 1])
    xa = SparseIterate(T, 4); activate!(xa, 1); activate!(xa, 3); xa[3] = -zero(T)     # stored (active) zeros
    @test PB._all_zero(PB._stored_values(xa))
    @test xa.nnz == 2 && NormL1(one(T), fill(floatmin(T), 4))(xa) === zero(T)
    # 5. a coefficient λ0 w below floatmin (the value entries form each product once, then round it)
    λ = pow2(T, e0 ÷ 2); w = fill(pow2(T, e0 - 14 - e0 ÷ 2), 512)
    x = fill(pow2(T, 5) + pow2(T, 5 + 9 - p), 512)
    @test !(floatmin(T) <= λ * w[1]) && big(λ) * big(w[1]) * big(x[1]) == big(2.0)^(e0 - 9) + big(2.0)^(e0 - p)
    r = l1val(λ, w, x)
    @test sum(T(big(λ) * big(w[i]) * big(x[i])) for i in 1:512) === floatmin(T)     # what the entries summed to
    for (k, y) in pairs(reps(x))
      @test NormL1(λ, w)(y) === T(r)
    end
    # 7. sums at or above n floatmin keep the ordinary loop, bitwise, with subnormal products included: a loss of
    # at most n δ/2 ≤ eps/2 of the sum. Below the bound (or at a zero sum) the value is recomputed.
    n = 64
    @test PB._sum_kept(n * floatmin(T), n) && !PB._sum_kept(prevfloat(n * floatmin(T)), n)
    @test PB._sum_kept(T(NaN), n) && PB._sum_kept(T(Inf), n) && !PB._sum_kept(zero(T), 1) && PB._sum_kept(zero(T), 0)
    x = fill(floatmin(T), n)                                            # at the bound: kept, and exact
    @test NormL1(one(T), ones(T, n))(x) === n * floatmin(T)
    # two terms, the second a subnormal product 0.75 (floatmin/2 + δ) rounded up by δ/4: at s ≥ 2 floatmin the loop
    # is kept, within one unit (the loss δ/4 is below eps/2 of s); below, the value is recomputed
    fk = NormL1(one(T), T[1, 0.75])
    for (x1, kept) in ((2floatmin(T), true), (floatmin(T), false))
      x = T[x1, floatmin(T) / 2 + δ]
      s, ordinary = l1loop(fk, x)
      @test ordinary && PB._sum_kept(s, 2) == kept
      @test kept ? fk(x) === s : fk(x) === T(l1val(one(T), fk.w, x))
      @test within(fk(x), l1val(one(T), fk.w, x), 1)
    end
    # ordinary values, small ones included, are the loop itself (dense) or the generic sum of the entries (sparse)
    for e in (0, -20, e0 + 30, e0 + 12)
      n = rand(rng, 1:3000)
      w = [abs(signif(rng, T, rand(rng, -3:3))) for _ in 1:n]
      x = [signif(rng, T, e + rand(rng, -3:3)) for _ in 1:n]
      λ = abs(signif(rng, T, 0))
      f = NormL1(λ, w)
      s, ordinary = l1loop(f, x)
      @test ordinary && PB._sum_kept(s, n) && f(x) === s
      xs = reps(x).sparse
      @test f(xs) === foldl((a, k) -> a + value_entry(f, xs.nzval[k], xs.nzval2ind[k]), 1:xs.nnz; init = zero(T))
    end
    # 8. mixed zero and positive weights (the second SIMD pass), with a NaN and an Inf entry where the weight is zero
    w = [isodd(i) ? floatmin(T) : zero(T) for i in 1:1024]
    x = fill(pow2(T, -9) + pow2(T, -p), 1024)
    r = l1val(one(T), w, x)
    @test r == big(2.0)^e0 + big(2.0)^(e0 - p + 9)
    for (k, y) in pairs(reps(x))
      @test NormL1(one(T), w)(y) === T(r)
    end
    x[2] = T(NaN); x[4] = T(-Inf)
    @test NormL1(one(T), w)(x) === T(r) && NormL1(one(T), w)(view(x, :)) === T(r)
    # 9. infinite weights and levels, NaN and ±Inf entries keep their rules next to underflowing products
    wi = [T(Inf); fill(floatmin(T), 512)]
    xi = [zero(T); fill(pow2(T, -9) + pow2(T, -p), 512)]
    for (k, y) in pairs(reps(xi))
      @test NormL1(one(T), wi)(y) === T(r)                              # an infinite weight at a zero entry is free
    end
    xi[1] = δ
    @test NormL1(one(T), wi)(xi) === T(Inf) && NormL1(one(T), wi)(reps(xi).sparse) === T(Inf)
    @test NormL1(zero(T), wi)(xi) === T(Inf)                            # an infinite weight beats a zero level
    xi[1] = zero(T)
    @test NormL1(zero(T), wi)(xi) === zero(T) && NormL1(zero(T), wi)(reps(xi).sparse) === zero(T)
    @test NormL1(T(Inf), [zero(T), zero(T)])(T[5, δ]) === zero(T) && NormL1(T(Inf), [one(T), zero(T)])(T[0, δ]) === zero(T)
    @test NormL1(T(Inf), [one(T), zero(T)])(T[δ, 0]) === T(Inf)
    xn = copy(xi); xn[2] = T(NaN)
    @test isnan(NormL1(one(T), wi)(xn)) && isnan(NormL1(one(T), wi)(reps(xn).sparse))
    xn[2] = T(Inf)
    @test NormL1(one(T), wi)(xn) === T(Inf)
    # 10. a symmetric iterate: each stored off-diagonal coordinate is read at both positions, with the weight of each
    # (a symmetric weight matrix, and the lower triangle of an asymmetric one through Symmetric(W, :L))
    P = 24
    xv = pow2(T, -9) + pow2(T, -p)
    S = SymmetricSparseIterate(T, P)
    for c in 1:P, rr in c:P
      S[rr, c] = isodd(rr + c) ? xv : -xv
    end
    W = fill(floatmin(T), P, P)
    M = Matrix(matrixview(S))
    r = l1val(one(T), W, M)
    @test sum((one(T) * W[i]) * abs(M[i]) for i in eachindex(M)) < T(r)     # the per-term rounding loses
    @test NormL1(one(T), W)(S) === T(r) && NormL1(floatmin(T))(S) === T(r)
    @test NormL1(one(T), W)(matrixview(S)) === T(r)
    Wa = copy(W); Wa[1, 2:end] .= T(7)                                  # garbage above the diagonal
    @test NormL1(one(T), Symmetric(Wa, :L))(S) === T(r)
    Wd = [i == j ? 2floatmin(T) : floatmin(T) for i in 1:P, j in 1:P]   # a different diagonal weight
    @test within(NormL1(one(T), Wd)(S), l1val(one(T), Wd, M), tol)
    # symmetric weights are a model precondition that check_symmetric_parameters validates (#374); an oracle given
    # asymmetric ones reads each position with its own weight, and the recomputation reads them as the generic loop does
    @test_throws ArgumentError PB.check_symmetric_parameters(NormL1(one(T), Wa), S)
    Wu = copy(W); Wu[1, 2:end] .= 2floatmin(T)
    @test within(NormL1(one(T), Wu)(S), l1val(one(T), Wu, M), tol)
    # 11. value_and_prox! returns the value at the stored output: the identity step and a positive step
    # (the positive step 2^(-10-e0) has the threshold 2^-10: every output is 2^-10 + 2^-p, whose products with floatmin
    # again lose δ/2 each, so the value at the stored output must be recovered, and differs from the value at the input)
    for γ in (zero(T), pow2(T, -10 - e0))
      w = fill(floatmin(T), 512)
      x = fill(pow2(T, -9) + pow2(T, -p), 512)
      y = iszero(γ) ? x : fill(pow2(T, -10) + pow2(T, -p), 512)
      f = NormL1(one(T), w)
      ry = l1val(one(T), w, y)
      for (k, y0) in pairs(reps(x))
        k === :view && continue
        out = copy(y0)
        v = value_and_prox!(out, f, y0, γ)
        @test collect(out) == y
        @test v === f(out) === T(ry)
      end
      out = copy(S)
      v = value_and_prox!(out, NormL1(one(T), W), S, γ)
      My = Matrix(matrixview(out))
      @test iszero(γ) ? My == M : all(abs.(My) .== y[1])
      @test v === NormL1(one(T), W)(out) === T(l1val(one(T), W, My))
    end
    # 12. a wider level (the generic sum of entries rounded to T), a Scaled wrapper and the unchanged wider-level
    # and recovered-coefficient routes
    W2 = T === Float32 ? Float64 : BigFloat
    w = fill(floatmin(T), 512)
    x = fill(pow2(T, -9) + pow2(T, -p), 512)
    r = l1val(one(T), w, x)
    @test NormL1(one(W2), w)(x) === T(r) && NormL1(one(W2), w)(reps(x).sparse) === T(r)
    @test NormL1(1, w)(x) === T(r)                                      # an integer level
    @test Scaled(NormL1(T(4), w), T(0.25))(x) === T(r)
    @test Scaled(NormL1(T(4), w), T(0.25))(reps(x).sparse) === T(r)
    @test Scaled(NormL1(T(0.25), w), T(4))(x) === T(r)                   # a subnormal leaf value: the factor is folded
    @test Scaled(NormL1(T(0.25), w), T(4))(reps(x).sparse) === T(r)
    # weights of an abstract element type: the accumulator takes the type of the entries (a BigFloat weight is not
    # narrowed to Float64, an AbstractFloat array does not leave it abstract)
    @test NormL1(one(T), Real[floatmin(T) for _ in 1:512])(x) === T(r)
    @test NormL1(one(T), AbstractFloat[floatmin(T) for _ in 1:512])(x) === T(r)
    @test NormL1(one(T), Union{Float32, Float64}[floatmin(T) for _ in 1:512])(x) === T(r)
    for wa in (Union{Float32, Float64, BigFloat}[floatmin(T) for _ in 1:512], AbstractFloat[floatmin(T) for _ in 1:512]),
        λa in (one(T), big(1.0)), y in (x, view(x, :), reps(x).sparse, reps(x).block, ones(T, 512))
      # inferred, recomputed or not, where master infers it on every supported Julia (AbstractFloat weights are not
      # inferred by master: on 1.13 at a level of type T, on 1.10 at any level)
      if wa isa Vector{AbstractFloat}
        @test NormL1(λa, wa)(y) isa T
      else
        @test (@inferred NormL1(λa, wa)(y)) isa T
      end
    end
    λb = pow2(T, -e0 - 10); xb = T[pow2(T, -e0 - 10)]
    wb = Real[big(2.0)^(3 * e0 + 16)]                                        # far below the range of T and of Float64
    @test NormL1(λb, wb)(xb) === pow2(T, e0 - 4)                             # a subnormal value: recomputed in BigFloat
    @test NormL1(δ, Real[big(2.0)^(E + 1)])(T[δ]) === zero(T)                # a weight beyond floatmax(T): not Inf
    # BigFloat parameters at the ends of the MPFR exponent range: the terms' exponents differ by more than typemax(Int)
    Em = Base.MPFR.get_emax()
    λm = ldexp(big(0.5), 1 - Em)
    for (wm, xm) in (([ldexp(big(0.5), Em), λm], T[2floatmin(T), δ]), ([λm, ldexp(big(0.5), Em)], T[δ, 2floatmin(T)]))
      fm = NormL1(λm, wm)
      for y in (xm, view(xm, :), reps(xm).sparse, reps(xm).block)
        @test fm(y) === floatmin(T)
      end
      @test Scaled(fm, T(Inf))(xm) === T(Inf)
    end
    # an infinite Scaled factor multiplies the leaf value: a positive leaf value (here one whose products each rounded
    # to zero) gives Inf, as the folded level NormL1(Inf, w) does; an exactly zero leaf value is still 0
    wz = fill(floatmin(T), 2); xz = fill(T(0.375) * eps(T), 2)
    # (where ldexp truncates subnormal results, Julia 1.10 and #896, the Float64 leaf value 0.75δ becomes 0 and the
    # product with Inf stays NaN, as on master)
    vz = NormL1(one(T), wz)(xz)
    @test vz === δ || (!ldexp_rounds && T === Float64 && vz === zero(T))
    @test NormL1(T(Inf), wz)(xz) === T(Inf)
    for y in (xz, view(xz, :), reps(xz).sparse)
      @test isequal(Scaled(NormL1(one(T), wz), T(Inf))(y), iszero(vz) ? T(NaN) : T(Inf))
    end
    @test Scaled(NormL1(one(T), wz), T(Inf))(zeros(T, 2)) === zero(T)
  end
end

# Issue #134: the range test of the dense weighted value loop is an unsigned max reduction of the coefficients'
# high words (LLVM 23 does not vectorize the Bool flag of two comparisons). Its flag must be the chained comparison
# floatmin(T) <= λ0 wᵢ <= floatmax(T) (exempting zero factors in the recovery pass) for every coefficient, in the
# vector body and in the remainder, and the values it selects must agree with the per-entry path of a view.
function test_normL1_value_range_flag(::Type{T}) where {T<:AbstractFloat}
  e0 = emin(T)
  δ = nextfloat(zero(T))
  rng = Xoshiro(134)
  inrange(a) = PB._high_word(a) - PB._high_word(floatmin(T)) <= PB._high_word(floatmax(T)) - PB._high_word(floatmin(T))
  chained(a) = floatmin(T) <= a <= floatmax(T)
  @testset "NormL1 value loop: the range test of the coefficients (#134)" begin
    U = T === Float32 ? UInt32 : UInt64
    edges = T[0, -0.0, δ, -δ, prevfloat(floatmin(T)), floatmin(T), nextfloat(floatmin(T)), -floatmin(T), 1, -1,
              prevfloat(floatmax(T)), floatmax(T), -floatmax(T), Inf, -Inf, NaN, -NaN]
    append!(edges, reinterpret.(T, U[typemax(U), typemax(U) >> 1, reinterpret(U, T(Inf)) + one(U)]))  # NaN payloads
    T === Float64 && append!(edges, reinterpret.(T, UInt64[0x000fffff_ffffffff, 0x00100000_00000001, 0x000fffff_00000000,
                                                          0x7fefffff_00000000, 0x7fefffff_ffffffff, 0x7ff00000_00000001]))
    @test all(a -> inrange(a) == chained(a), edges)
    @test all(a -> inrange(a) == chained(a), reinterpret.(T, rand(rng, U, 100_000)))
    # the flag of both passes against the scalar reference: one special coefficient at the first, a middle or the last
    # entry, at lengths across the vector widths and their remainders; NaN and negative weights are written in place
    reference(λ, w, allow) = all(i -> (allow & (iszero(λ) | iszero(w[i]))) | chained(λ * w[i]), eachindex(w))
    pass1(f, x) = PB._l1_value_sum(f, x, false)
    pass2(f, x) = PB._l1_value_sum(f, x, true)
    levels = T[0.3, 0, -0.0, δ, floatmin(T), pow2(T, -40), 1, floatmax(T), Inf]
    specials = T[0, -0.0, δ, prevfloat(floatmin(T)), floatmin(T), pow2(T, -precision(T)), floatmax(T), Inf, NaN, -1, -δ]
    flagbad = String[]
    valbad = String[]
    for n in vcat(0:19, [31, 32, 33, 63, 64, 65, 129, 257]), λ in levels, sw in specials, pos in unique([1, n ÷ 2 + 1, n])
      n == 0 && (pos = 0)
      w = T(0.5) .+ rand(rng, T, n)
      x = T(2) .* randn(rng, T, n)
      f = NormL1(λ, w)
      n > 0 && (f.w[pos] = sw)                                         # after construction: NaN and negatives too
      for (allow, r) in ((false, pass1(f, x)), (true, pass2(f, x)), (false, PB._l1_value_sum(f, x, false)), (true, PB._l1_value_sum(f, x, true)))
        r[2] == reference(λ, f.w, allow) || push!(flagbad, "n=$n λ=$λ w[$pos]=$sw allow=$allow")
      end
      # the values of valid weights: the SIMD loop and its recovery against the per-entry path of a view
      (n == 0 || !(sw >= 0)) && continue
      for xv in (x, (y = copy(x); y[pos] = 0; y), (y = copy(x); y[mod1(pos + 1, n)] = NaN; y), (y = copy(x); y[mod1(pos + 1, n)] = -Inf; y))
        a = f(xv); b = f(view(xv, :))
        ok = isequal(a, b) || (isfinite(a) && isfinite(b) && abs(a - b) <= 2n * eps(T) * max(a, b) + 2n * δ)
        ok || push!(valbad, "n=$n λ=$λ w[$pos]=$sw x=$xv: $a vs $b")
      end
    end
    @test isempty(flagbad)
    @test isempty(valbad)
    # all coefficients exceptional at once: zero, subnormal, floatmin and infinite weights, and a zero level
    for w in (zeros(T, 37), fill(-zero(T), 37), fill(δ, 37), fill(floatmin(T), 37), fill(T(Inf), 37)), λ in (T(0.3), zero(T), T(Inf))
      f = NormL1(λ, copy(w))
      x = T(2) .* randn(rng, T, 37)
      @test pass1(f, x)[2] == reference(λ, w, false) && pass2(f, x)[2] == reference(λ, w, true)
      a = f(x); b = f(view(x, :))
      @test isequal(a, b) || (isfinite(a) && isfinite(b) && abs(a - b) <= 74 * eps(T) * max(a, b) + 74δ)
    end
    # products that underflow and overflow between ordinary coefficients keep the exceptional paths of #373
    w = T(0.5) .+ rand(rng, T, 64); w[17] = pow2(T, e0 - 3); w[50] = floatmax(T) / 2   # λ0 w: 2^(e0-1) and 2 floatmax
    x = T(2) .* randn(rng, T, 64); x[50] = pow2(T, -10)
    f = NormL1(T(4), w)
    @test !pass1(f, x)[2] && !pass2(f, x)[2]
    @test isfinite(f(x)) && isapprox(f(x), T(l1val(f.λ0, w, x)); rtol = 64 * eps(T))
  end
end

function test_normL1_prox(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1008)
  @testset "NormL1 prox thresholds and the weight kernels" begin
    rng = Xoshiro(23)
    # thresholds γ λ w whose partial products leave the range, formed once from the bounded factors
    for (γ, λ0, w) in ((pow2(T, E - 10), pow2(T, 20), pow2(T, -40)), (pow2(T, -(E - 10)), pow2(T, -20), pow2(T, 40)),
                       (pow2(T, E - 5), pow2(T, E - 5), pow2(T, -(2E - 20))), (pow2(T, 3), pow2(T, -(E - 4)), pow2(T, 0)))
      γ, λ0 = γ * T(1.3), λ0 * T(1.7)
      t = big(γ) * big(λ0) * big(w)
      (isfinite(T(t)) && T(t) >= floatmin(T) || T(t) < floatmin(T)) || continue
      f = NormL1(λ0, T[w, w])
      x = T[T(t) * 4, -T(t) * 2.5]
      z = prox!(zeros(T, 2), f, x, γ)
      @test all(within(z[i], shrinkb(big(x[i]), t), 2) for i in 1:2)
      @test z == T[prox_block(f, x[i], i, γ) for i in 1:2]
      xa = copy(x)
      @test prox!(xa, f, xa, γ) == z
      y = zeros(T, 2)
      v = value_and_prox!(y, f, x, γ)
      @test y == z && v === f(y)
    end
    # the threshold itself, rounded once to the destination type from the unrounded factors
    @test within(PB._weight_product(T, pow2(T, E - 10) * T(1.3), pow2(T, 20) * T(1.7), pow2(T, -40)), big(pow2(T, E - 10) * T(1.3)) * big(pow2(T, 20) * T(1.7)) * big(pow2(T, -40)), 2)
    @test PB._weight_product(T(2), T(3), T(Inf)) === T(Inf)
    @test PB._weight_product(T(0), T(3), T(Inf)) === T(Inf)                    # an infinite weight even at a zero step
    @test PB._weight_product(T(0), T(3), T(2)) === zero(T)
    @test PB._weight_product(T, T(2), T(3), true) === T(6)                        # the weight of an unweighted entry
    @test PB._weight_product(Float32, 2.0, 3.0, 5.0) === 30.0f0
    @test PB._weight_product(Float32, 2.0^100, 2.0^100, 2.0^-190) === Float32(2.0^10)    # formed in Float64, rounded once
    # zero, infinite and NaN steps, levels and weights
    @test prox(NormL1(zero(T), T[Inf]), T[3], T(1)) == T[0]                    # an infinite weight thresholds a finite trial to zero at zero level
    @test prox(NormL1(T(Inf), T[0]), T[3], T(1)) == T[3]                       # a zero weight is unpenalized at every level
    @test prox(NormL1(T(Inf)), T[NaN, Inf, 3], T(1)) == T[0, 0, 0]             # an infinite level at a positive step fixes every entry
    @test isnan(prox(NormL1(T(1), T[Inf]), T[NaN], T(1))[1])
    @test prox(NormL1(T(2), T[Inf]), T[3], zero(T)) == T[0]
    @test prox(NormL1(T(2)), T[3, -4], zero(T)) == T[3, -4]                    # a zero step is the identity
    @test prox(NormL1(zero(T)), T[3, -4], T(5)) == T[3, -4]
    @test isnan(prox(NormL1(T(1)), T[NaN], T(1))[1]) && prox(NormL1(T(1)), T[Inf, -Inf], T(1)) == T[Inf, -Inf]
    # signed zeros: shrink(±0) is a zero of either sign by the sum of the two branches; the value is +0
    zs = prox(NormL1(T(1)), T[0, -0.0], T(1))
    @test iszero(zs[1]) && iszero(zs[2])
    # sparse iterates: the stored entries only, the same thresholds
    f = NormL1(pow2(T, 20) * T(1.7), T[pow2(T, -40), pow2(T, -40), pow2(T, -40)])
    γ = pow2(T, E - 10) * T(1.3)
    t = big(γ) * big(f.λ0) * big(pow2(T, -40))
    xsp = SparseIterate(T, 3); xsp[1] = T(t) * 4; xsp[3] = -T(t) * 2.5
    ysp = SparseIterate(T, 3)
    prox!(ysp, f, xsp, γ)
    @test within(ysp[1], shrinkb(big(xsp[1]), t), 2) && ysp[2] === zero(T) && within(ysp[3], shrinkb(big(xsp[3]), t), 2)
    @test ysp == prox!(zeros(T, 3), f, Vector(xsp), γ)
    # the coefficients of the kkt violations: zero level against an infinite weight, and the plain products
    @test PB._weight_coefficient(zero(T), T(Inf)) === T(Inf) && PB._weight_coefficient(zero(T), T(2)) === zero(T)
    @test PB._weight_coefficient(T(Inf), zero(T)) === zero(T) && isnan(PB._weight_coefficient(T(NaN), zero(T)))
    @test PB._weight_coefficient(-T(1), T(2)) === -T(2) && PB._weight_coefficient(T(2), T(3)) === T(6)
    @test PB._kkt_coefficient(T, 2.0, 3.0) === T(6) && PB._kkt_coefficient(Int, 2, 3) == 6
    @test kkt_violation(NormL1(zero(T), T[Inf]), T[3], 1) === -T(Inf)
    @test kkt_violation(NormL1(T(2), T[3]), T[7], 1) === T(1)
    @test kkt_violation(NormL1(T(2), T[0]), T[-7], 1) === T(7)
    @test within(kkt_violation(NormL1(pow2(T, E - 10) * T(1.3), T[4]), T[-pow2(T, E - 3)], 1), big(pow2(T, E - 3)) - big(pow2(T, E - 10) * T(1.3)) * 4, 1)
    @test kkt_violation(NormL1(pow2(T, E - 3) * T(1.3), T[16]), T[-pow2(T, E - 3)], 1) === -T(Inf)      # the coefficient itself is out of range
    # a zero or NaN value times an infinite or zero coefficient
    @test PB._weighted_value(T(NaN), T(2)) === zero(T) && isnan(PB._weighted_value(T(NaN), T(NaN))) && PB._weighted_value(T(3), T(2)) === T(3)
  end
end

function test_product_sum_shift(::Type{T}) where {T<:AbstractFloat}
  E = emax(T)
  @testset "power-of-two units of a recomputed dot" begin
    @test PB._bound_exponent(T(3)) == 2 && PB._bound_exponent(zero(T)) == 0 && PB._bound_exponent(T(Inf)) == 0 && PB._bound_exponent(T(NaN)) == 0
    @test PB._log2_ceil(1) == 0 && PB._log2_ceil(2) == 1 && PB._log2_ceil(3) == 2 && PB._log2_ceil(1024) == 10 && PB._log2_ceil(1025) == 11
    @test PB._max_exponent(T) == E
    @test PB._product_sum_shift(T, pow2(T, E - 1), pow2(T, E - 1), 4, 2) == (E) + (E) + 2 + 2 - E
    @test PB._product_sum_shift(T, zero(T), pow2(T, E - 1), 4, 2) == max(0, 0 + E + 2 + 2 - E)
  end
end

function test_square_consumers(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1010)
  @testset "squared-residual consumers: the exceptional branches of the value" begin
    rng = Xoshiro(33)
    W = T
    # a level that is infinite keeps the ordinary value; a zero level the zero value, also at non-finite entries
    @test SqrNormL2(T(Inf))(T[1, 2]) === T(Inf)
    @test isnan(SqrNormL2(T(Inf))(T[0, 0]))                                  # Inf * 0 at the exact zero vector
    @test SqrNormL2(zero(T))(T[NaN, Inf]) === zero(T)
    @test isnan(PB._square_value(zero(T), T[NaN, 1], nothing))                 # the primitive keeps the ordinary 0 * NaN; the oracle returns zero above
    @test PB._square_value(zero(T), T[2, 1], nothing) === zero(T)
    # a level below floatmin(T): the scaled recomputation applies it to the squares, with the rounding of one product
    λs = pow2(T, e0 - 10)
    x = T[pow2(T, 40), -pow2(T, 41) * T(1.3)]
    @test within(PB._square_value(λs, x, nothing), big(λs) * sum(abs2, big.(x)) / 2, 2)
    @test within(SqrNormL2(λs)(x), big(λs) * sum(abs2, big.(x)) / 2, 2)
    # an exact zero (x == 0) with a subnormal level, and an exact fit against a center
    @test SqrNormL2(λs)(zeros(T, 3)) === zero(T)
    @test SqrNormL2(λs, T[1, 2])(T[1, 2]) === zero(T)
    @test SqrNormL2(T(3), T[pow2(T, E - 3), 2])(T[pow2(T, E - 3), 2]) === zero(T)
    # integer arguments and centers go through the widened integer difference
    @test within(SqrNormL2(T(2), [typemin(Int)])([typemax(Int)]), big(2) * (big(typemax(Int)) - big(typemin(Int)))^2 / 2, 2)
    @test SqrNormL2(T(2))([3, 4]) == 25
    # block iterates reduce over their storage
    bx = BlockIterate(T[pow2(T, E - 3), 1, pow2(T, E - 4)], [[1, 2], [3]])
    @test SqrNormL2(T(1))(bx) === T(Inf)
    @test within(SqrNormL2(pow2(T, -E + 5))(bx), big(pow2(T, -E + 5)) * sum(abs2, big.(bx.storage)) / 2, 2)
  end
end

function test_sqrnorml2_oracles(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1011)
  @testset "SqrNormL2 oracles: ridge weights and owners" begin
    rng = Xoshiro(41)
    ridge(x, c, t) = (big(x) + t * (c === nothing ? big(0) : big(c))) / (1 + t)
    # the prox weights a = 1/(1+t), b = t/(1+t) for t = γλ below, in and above the ordinary band (the scaled weights
    # carry the smaller one as a significand and an exponent): dense, coordinate, owner and aliased forms
    p = 3
    xo = SymmetricSparseIterate(T, p); xo[2, 1] = pow2(T, E - 3) * T(1.3); xo[3, 3] = -pow2(T, E - 4) * T(1.7); xo[1, 1] = T(3)
    xd = Matrix(xo)
    co = T[1 2 3; 2 -5 7; 3 7 pow2(T, E - 2)]                                    # a symmetric center
    for (γ, λ) in ((pow2(T, E ÷ 2 + 20), pow2(T, E ÷ 2 + 20)), (T(0.5), T(3)), (pow2(T, -E ÷ 2 - 30), pow2(T, -E ÷ 2 - 30)),
                    (pow2(T, E - 1), pow2(T, -E + 3)), (pow2(T, -E + 3), pow2(T, E - 1)))
      t = big(γ) * big(λ)
      for y in (nothing, co)
        f = SqrNormL2(λ, y)
        # the dense output reads the matrix of the owner
        zd = prox!(zeros(T, p, p), f, xo, γ)
        @test all(within(zd[r, c], ridge(xd[r, c], y === nothing ? nothing : y[r, c], t), 4) for r in 1:p, c in 1:p)
        # an owner output holds each coordinate once, the lower triangle
        zo = SymmetricSparseIterate(T, p)
        prox!(zo, f, xo, γ)
        @test Matrix(zo) == zd
        # the in-place forms, with exact aliasing of owner and of dense array
        xa = copy(xo)
        prox!(xa, f, xa, γ)
        @test Matrix(xa) == zd
        xb = copy(xd)
        prox!(xb, f, xb, γ)
        @test xb == zd
        # the coordinate form takes the same route
        xv = vec(xd)
        yv = y === nothing ? nothing : vec(y)
        fv = SqrNormL2(λ, yv)
        @test T[prox_block(fv, xv[i], i, γ) for i in eachindex(xv)] == prox!(zeros(T, p * p), fv, xv, γ)
        # the fused oracle returns the value at the stored point
        zf = zeros(T, p, p)
        @test value_and_prox!(zf, f, xd, γ) === f(zf) && zf == zd
      end
    end
    # gradient on a sparse owner and on a block iterate argument, in place of the dense one
    bx = BlockIterate(T[pow2(T, E - 3), 1, pow2(T, E - 4)], [[1, 2], [3]])
    @test gradient!(zeros(T, 3), SqrNormL2(pow2(T, -E + 6)), bx) == gradient!(zeros(T, 3), SqrNormL2(pow2(T, -E + 6)), bx.storage)
    # the level that is exactly zero and a center equal to the argument
    @test gradient!(zeros(T, 2), SqrNormL2(zero(T)), T[3, 4]) == T[0, 0]
    @test prox!(zeros(T, 2), SqrNormL2(zero(T)), T[3, 4], T(7)) == T[3, 4]
    @test prox!(zeros(T, 2), SqrNormL2(T(2), T[3, 4]), T[3, 4], T(7)) == T[3, 4]
    # infinite level and positive step: the prox is the center (weight 1 on the center); the gradient is IEEE
    @test prox!(zeros(T, 2), SqrNormL2(T(Inf), T[3, 4]), T[1, 2], T(7)) == T[3, 4]
  end
end

function test_leastsquares(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1012)
  @testset "LeastSquaresLoss: SVD prox, multi-response data and iterate arguments" begin
    rng = Xoshiro(51)
    # (X'X + I/γ) β = X'Y + v/γ, solved in BigFloat; the SVD is computed once; square and rectangular V, steps on both sides of 1
    for (n, p) in ((6, 4), (4, 4), (3, 6))
      X = T.(randn(rng, n, p)); Y = T.(randn(rng, n)); v = T.(randn(rng, p))
      Xb = big.(X)
      κ = cond(Float64.(X))
      f = LeastSquaresLoss(Y, X)
      for γ in (T(1e-3), T(1), T(1e3), pow2(T, e0 + 10), T(1e30))
        β = prox!(zeros(T, p), f, v, γ)
        βref = isfinite(1 / big(γ)) ? ((Xb' * Xb + I / big(γ)) \ (Xb' * big.(Y) + big.(v) / big(γ))) : big.(v)
        tol = 400 * eps(T) * max(1, κ^2) * max(1, maximum(abs, βref))
        @test all(abs.(big.(β) .- βref) .<= tol)
        va = copy(v)
        @test prox!(va, f, va, γ) == β                            # exact aliasing
        bf = zeros(T, p)
        @test value_and_prox!(bf, f, v, γ) === f(bf) && bf == β    # the value at the stored point
      end
      # multi-response Y: one column per response, the Frobenius loss
      Y2 = T.(randn(rng, n, 2)); V2 = T.(randn(rng, p, 2))
      f2 = LeastSquaresLoss(Y2, X)
      for γ in (T(0.05), T(40))
        B2 = prox!(zeros(T, p, 2), f2, V2, γ)
        B2ref = (Xb' * Xb + I / big(γ)) \ (Xb' * big.(Y2) + big.(V2) / big(γ))
        @test all(abs.(big.(B2) .- B2ref) .<= 400 * eps(T) * max(1, κ^2) * max(1, maximum(abs, B2ref)))
      end
      # the fused and the standalone value sum the same residual in different orders: both are within a few roundings
      r2 = sum(abs2, big.(Y2) .- Xb * big.(V2)) / 2
      @test relerr(big(value_and_gradient!(zeros(T, p, 2), f2, V2)), r2) <= 2 * (n + p) * eps(T) * (1 + κ^2)
      @test relerr(big(f2(V2)), r2) <= 2 * (n + p) * eps(T) * (1 + κ^2)
    end
    # no observations or no coefficients: the loss is constant and the prox is the identity
    fe = LeastSquaresLoss(T[], zeros(T, 0, 3))
    @test prox!(zeros(T, 3), fe, T[1, 2, 3], T(2)) == T[1, 2, 3]
    @test fe(zeros(T, 3)) === zero(T)
    @test PB._svd_cache!(fe).svd_ready && size(fe.V) == (3, 0)
    # the value on an overflowing multi-response residual: Y - Xβ overflows entrywise, the squares are summed in units of 2^k
    X = T[1 0; 0 1]; Y = T[pow2(T, E - 2) pow2(T, E - 3); -pow2(T, E - 2) 1]
    β = T[-pow2(T, E - 2) 0; pow2(T, E - 2) 0]
    f = LeastSquaresLoss(Y, X)
    r = sum(abs2, big.(Y) .- big.(X) * big.(β)) / 2
    @test within(f(β), r, 3)
    @test within(value_and_gradient!(similar(β), f, β), r, 3)
    # a sparse iterate and a block iterate as the argument: the stored products, the same recovery
    h = E ÷ 2
    Xo = T[pow2(T, h + 4) pow2(T, h + 4); 1 1]; Yo = T[3, -2]
    βo = T[pow2(T, h + 4), -pow2(T, h + 4)]                       # X β = 0 with overflowing partial products
    fo = LeastSquaresLoss(Yo, Xo)
    ro = sum(abs2, big.(Yo) .- big.(Xo) * big.(βo)) / 2
    @test within(fo(βo), ro, 3)
    bs = SparseIterate(T, 2); bs[1] = βo[1]; bs[2] = βo[2]
    @test fo(bs) === fo(βo)
    bb = BlockIterate(copy(βo), [[1], [2]])
    @test within(fo(bb), ro, 3)
    # the gradient has no recovery: a genuine NaN/Inf keeps its IEEE meaning in value and gradient
    fn = LeastSquaresLoss(T[1, 2], T[1 1; 1 1])
    @test isnan(fn(T[NaN, 0])) && fn(T[Inf, 1]) === T(Inf)
    @test isnan(gradient!(zeros(T, 2), fn, T[NaN, 0])[1])
  end
end

function test_linear_function(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1013)
  @testset "LinearFunction: overflowing dots, owners and iterates" begin
    rng = Xoshiro(53)
    h = E ÷ 2
    a = pow2(T, h + 4)
    # a dense dot that overflows in a partial sum, with the constant in its own units
    c = T[a, a, 1]; x = T[a, -a, 1]
    for d in (T(1), pow2(T, e0), T(-0.375))
      f = LinearFunction(c, d)
      r = sum(big.(c) .* big.(x)) + big(d)
      @test within(f(x), r, 1)
      g = zeros(T, 3)
      @test value_and_gradient!(g, f, x) === f(x) && g == c
      @test prox!(zeros(T, 3), f, x, T(2)) == x .- T(2) .* c
    end
    # a view takes the generic recovery; a sparse iterate and a block iterate their stored entries
    f = LinearFunction(c, T(1))
    @test f(view(x, :)) === f(x)
    xsp = SparseIterate(T, 3); xsp[1] = x[1]; xsp[2] = x[2]; xsp[3] = x[3]
    @test f(xsp) === f(x)
    @test f(BlockIterate(copy(x), [[1, 2], [3]])) === f(x)
    # a symmetric owner counts an off-diagonal coordinate at both positions; c is a p × p array indexed by position
    p = 3
    xo = SymmetricSparseIterate(T, p); xo[2, 1] = a; xo[3, 1] = -a; xo[3, 3] = T(2)
    cm = fill(a, p, p); cm[3, 3] = T(5)
    xm = Matrix(xo)
    for d in (T(1), T(0))
      fo = LinearFunction(cm, d)
      @test within(fo(xo), sum(big.(cm) .* big.(xm)) + big(d), 1)
      @test fo(xo) === fo(xm)                                          # the owner and the matrix it represents
    end
    # a function of a vector and a matrix argument of the same length: the shapes differ, so it is refused (linear_shapes.jl)
    fl = LinearFunction(T[1, 2, 3, 4])
    @test_throws DimensionMismatch prox!(zeros(T, 2, 2), fl, T[1 2; 3 4], T(2))
    # an owner output: each coordinate once
    po = SymmetricSparseIterate(T, 2)
    cs = T[1 2; 2 3]
    prox!(po, LinearFunction(cs), SymmetricSparseIterate(T, 2), T(2))
    @test Matrix(po) == -T(2) .* cs
    # genuine Inf and NaN
    @test LinearFunction(T[1, 1], zero(T))(T[Inf, 1]) === T(Inf)
    @test isnan(LinearFunction(T[1, 1], zero(T))(T[Inf, -Inf]))
    @test isnan(LinearFunction(T[NaN, 1], zero(T))(T[1, 1]))
    @test LinearFunction(T[1, 2], T(Inf))(T[1, 1]) === T(Inf)
    @test LinearFunction(T[1, 1], zero(T))(T[0, -0.0]) === zero(T)
    # the fused oracle on an owner reads the stored coordinates through _symmetric_matrix_dot (c need not be checked symmetric there)
    for d in (T(1), T(0))
      fo = LinearFunction(cm, d)
      go = SymmetricSparseIterate(T, p)
      @test within(value_and_gradient!(go, fo, xo), sum(big.(cm) .* big.(xm)) + big(d), 1)
      @test value_and_gradient!(SymmetricSparseIterate(T, p), fo, xo) === fo(xo)
      @test Matrix(go) == cm
    end
  end
end

function test_norms(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1014)
  @testset "norms: the symmetric owner multiplicity and the norm_diff scaled fallback" begin
    rng = Xoshiro(61)
    # the Frobenius norm of the matrix an owner represents: an off-diagonal coordinate counts twice, no square overflows
    for (e1, e2, e3) in ((E - 3, E - 4, E - 4), (e0 + 5, e0 + 3, e0 + 4), (0, 3, -2))
      xo = SymmetricSparseIterate(T, 3)
      xo[1, 1] = signif(rng, T, e1); xo[2, 1] = signif(rng, T, e2); xo[3, 2] = signif(rng, T, e3)
      xm = Matrix(xo)
      r = sqrt(sum(abs2, big.(xm)))
      @test within(norm(xo), r, 6)
      @test within(norm(xo, 2), r, 6)
      @test within(PB._norm2_scaled(xo), r, 6)
      @test norm(xo) ≈ norm(xm) rtol = 8 * eps(T)
      # 1- and Inf-norms: the off-diagonal entries count twice in the 1-norm and once in the Inf-norm
      @test within(norm(xo, 1), sum(abs, big.(xm)), 4)
      @test norm(xo, Inf) == maximum(abs, xm)
      @test within(norm(xo, 3), cbrt(sum(abs.(big.(xm)) .^ 3)), 8)       # another p reads the matrix the owner represents
    end
    # an empty owner and genuine NaN/Inf coordinates
    @test norm(SymmetricSparseIterate(T, 3)) === zero(T)
    xn = SymmetricSparseIterate(T, 2); xn[1, 1] = T(NaN); xn[2, 1] = T(3)
    @test isnan(norm(xn))
    xi = SymmetricSparseIterate(T, 2); xi[2, 1] = T(Inf); xi[2, 2] = T(3)
    @test norm(xi) === T(Inf)
    xi[2, 2] = T(NaN)
    @test isnan(norm(xi))
    # a block iterate takes the norm of its storage
    @test norm(BlockIterate(T[pow2(T, E - 2), pow2(T, E - 2), 3], [[1], [2, 3]])) ≈ sqrt(T(2)) * pow2(T, E - 2) rtol = 4 * eps(T)
    # norm_diff: the sum of squares overflows, underflows, or both arrays are equal; the recomputation scales before squaring
    for (A, B) in ((T[pow2(T, E - 2), 1, 5], T[-pow2(T, E - 2), 0, 5]),
                   (T[pow2(T, e0 ÷ 2 - 3) * T(1.3), 0], T[0, pow2(T, e0 ÷ 2 - 4)]),
                   (T[pow2(T, e0 - 10), -pow2(T, e0 - 12)], zeros(T, 2)))
      r = sqrt(sum(abs2, big.(A) .- big.(B)))
      @test within(norm_diff(A, B), r, 4)
      @test norm_diff(A, B, Inf) == maximum(abs.(big.(A) .- big.(B)))
    end
    @test norm_diff(T[1, 2, 3], T[1, 2, 3]) === zero(T)
    @test norm_diff(T[pow2(T, E - 2), -pow2(T, e0 + 3)], T[pow2(T, E - 2), -pow2(T, e0 + 3)]) === zero(T)
    @test norm_diff(zeros(T, 2, 2), zeros(T, 2, 2)) === zero(T)
    @test isnan(norm_diff(T[1, NaN], T[1, 2])) && isnan(norm_diff(T[Inf, NaN], T[1, 2]))
    @test norm_diff(T[Inf, 1], T[1, 2]) === T(Inf)
    @test norm_diff(T[Inf, 1], T[Inf, 2]) |> isnan                         # Inf - Inf is a genuine NaN
    @test norm_diff(T[3, 4], T[0, 0]) === T(5)
    @test norm_diff(T[1, -2], [3, 5], Inf) === T(7)
    # integers take a widened difference; mixed integer/float arrays take the float type
    @test norm_diff([typemax(Int), 0], [typemin(Int), 0]) ≈ 2.0^64 rtol = eps(Float64)
    @test norm_diff([typemin(Int8), 5], [typemax(Int8), 5], Inf) == 255
    @test norm_diff(T[1.5, 2], [1, 2]) === T(0.5)
    # the owner overloads read the matrices that the owners represent
    xa = SymmetricSparseIterate(T, 3); xa[2, 1] = pow2(T, E - 3); xa[3, 3] = T(2)
    xb = SymmetricSparseIterate(T, 3); xb[2, 1] = -pow2(T, E - 3)
    r = sqrt(sum(abs2, big.(Matrix(xa)) .- big.(Matrix(xb))))
    @test within(norm_diff(xa, xb), r, 6)
    @test norm_diff(xa, Matrix(xb)) == norm_diff(xa, xb) == norm_diff(Matrix(xa), xb)
    # argument errors
    @test_throws ArgumentError norm_diff(T[1], T[2], 3)
    @test_throws DimensionMismatch norm_diff(T[1, 2], T[1])
    @test_throws ArgumentError norm_diff([1 + 1im], [1])
  end
end

function test_sparse_products(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1015)
  @testset "sparse and symmetric matrix products: overflowing terms, cancellation and non-finite factors" begin
    rng = Xoshiro(71)
    a = pow2(T, E ÷ 2 + 2); b = pow2(T, -(E ÷ 2 + 2))
    # each a x overflows and the signed partial sums overflow before the column sums cancel; the terms a x b are representable
    X = SparseIterate(T, 2, 2); X[1, 1] = a; X[2, 1] = -a; X[1, 2] = a * T(1.5); X[2, 2] = a * T(0.625)
    A = Symmetric(fill(a, 2, 2)); B = Symmetric(Matrix(Diagonal(fill(b, 2))))
    C = A * X * B
    Cref = big.(Matrix(A)) * big.(Matrix(X)) * big.(Matrix(B))
    @test all(within(C[i, j], Cref[i, j], 4) for i in 1:2, j in 1:2)
    @test C[1, 1] === zero(T) && C[2, 1] === zero(T)                        # an exactly zero sum is +0.0
    @test all(isnan, Matrix(A) * Matrix(X) * Matrix(B))                     # the ordinary dense product fails
    # terms with random exponents: every term is representable, the sums are not formed in range
    for trial in 1:20
      m, n = 3, 3
      Ad = Matrix(Symmetric(T[signif(rng, T, rand(rng, E ÷ 2 - 3:E ÷ 2 + 2)) for _ in 1:m, _ in 1:m]))
      Bd = Matrix(Symmetric(T[signif(rng, T, rand(rng, -(E ÷ 2 + 2):-(E ÷ 2) + 3)) for _ in 1:n, _ in 1:n]))
      Xr = SparseIterate(T, m, n)
      for k in 1:4
        Xr[rand(rng, 1:m), rand(rng, 1:n)] = signif(rng, T, rand(rng, E ÷ 2 - 3:E ÷ 2 + 2))
      end
      Cr = Symmetric(Ad) * Xr * Symmetric(Bd)
      Cref = big.(Ad) * big.(Matrix(Xr)) * big.(Bd)
      mag = abs.(big.(Ad)) * abs.(big.(Matrix(Xr))) * abs.(big.(Bd))          # the terms are summed in storage order: the error is relative to Σ|terms|
      @test all(abs(big(Cr[i, j]) - Cref[i, j]) <= 12 * eps(T) * mag[i, j] for i in 1:m, j in 1:n)
    end
    # a symmetric owner: an off-diagonal coordinate is the two entries (r, c) and (c, r), each a separate term
    Xs = SymmetricSparseIterate(T, 3); Xs[1, 1] = a; Xs[2, 1] = -a; Xs[3, 3] = a * T(0.75); Xs[3, 2] = a * T(1.25)
    As = Symmetric(T[a a a; a -a a; a a a]); Bs = Symmetric(T[b 0 b; 0 b 0; b 0 -b])
    Cs = As * Xs * Bs
    Csref = big.(Matrix(As)) * big.(Matrix(Xs)) * big.(Matrix(Bs))
    @test all(within(Cs[i, j], Csref[i, j], 6) for i in 1:3, j in 1:3)
    @test Cs isa Matrix{T}
    # an exactly zero owner or iterate gives the zero matrix without reading A or B (not even a NaN there)
    @test A * SparseIterate(T, 2, 2) * B == zeros(T, 2, 2)
    @test Symmetric(fill(T(NaN), 2, 2)) * SparseIterate(T, 2, 2) * Symmetric(fill(T(Inf), 2, 2)) == zeros(T, 2, 2)
    @test Symmetric(fill(T(NaN), 3, 3)) * SymmetricSparseIterate(T, 3) * Symmetric(fill(T(Inf), 3, 3)) == zeros(T, 3, 3)
    # genuine Inf and NaN factors keep the IEEE outcome: no finite value replaces them, and a zero against Inf is NaN
    Xi = SparseIterate(T, 2, 2); Xi[1, 1] = T(Inf); Xi[2, 2] = T(3)
    Ci = Symmetric(T[1 2; 2 3]) * Xi * Symmetric(T[0 1; 1 1])
    @test isnan(Ci[1, 1]) && Ci[1, 2] === T(Inf) && isnan(Ci[2, 1]) && Ci[2, 2] === T(Inf)
    Cz = Symmetric(T[0 0; 0 3]) * Xi * Symmetric(T[1 1; 1 1])
    @test all(isnan, Cz)
    Xnan = SymmetricSparseIterate(T, 2); Xnan[1, 1] = T(NaN)
    @test isnan((Symmetric(T[1 2; 2 3]) * Xnan * Symmetric(T[1 1; 1 1]))[1, 1])
    Xinf = SymmetricSparseIterate(T, 2); Xinf[2, 1] = T(-Inf)
    Cinf = Symmetric(T[1 2; 2 3]) * Xinf * Symmetric(T[1 1; 1 1])
    @test all(!isfinite, Cinf)
    # the rescue of one entry directly: scaled by the largest exponent among its terms; nothing when a factor is not finite
    Cd = fill(T(Inf), 2, 2)
    @test PB._rescue_entry!(Cd, Matrix(A), X, Matrix(B), 1, 2) === nothing
    @test within(Cd[1, 2], Cref[1, 2] * 0 + big.(Matrix(A))[1, :]' * big.(Matrix(X)) * big.(Matrix(B))[:, 2], 4)
    Cd = fill(T(NaN), 2, 2)
    Afin = Matrix(A); Afin[1, 1] = T(Inf)
    @test PB._rescue_entry!(Cd, Afin, X, Matrix(B), 1, 1) === nothing && isnan(Cd[1, 1])
    @test PB._rescue_nonfinite!(copy(C), Matrix(A), X, Matrix(B)) == C
    # the three-factor term: NaN, zero against infinity, signed infinities, and a zero factor
    @test isnan(PB._triple(T(NaN), T(2), T(3))) && isnan(PB._triple(T(0), T(Inf), T(3))) && isnan(PB._triple(T(2), T(3), T(Inf) * 0))
    @test PB._triple(T(Inf), T(-2), T(3)) === -T(Inf) && PB._triple(T(Inf), T(-2), T(-3)) === T(Inf)
    @test PB._triple(T(0), T(2), T(3)) === zero(T) && PB._triple(T(2), -T(0), T(3)) === zero(T)
    for _ in 1:2000
      x1, x2, x3 = signif(rng, T, rand(rng, -E:E)), signif(rng, T, rand(rng, -E:E)), signif(rng, T, rand(rng, -E:E))
      r = big(x1) * big(x2) * big(x3)
      (abs(r) > floatmax(T) || abs(r) < nextfloat(zero(T))) && continue
      @test within(PB._triple(x1, x2, x3), r, 2)                          # within one neighbour of the rounded exact term
    end
    @test within(PB._triple(pow2(T, e0 ÷ 2) * T(1.3), pow2(T, e0 ÷ 2 - 3) * T(1.7), pow2(T, -e0 ÷ 2 + 2) * T(1.1)),
                 big(pow2(T, e0 ÷ 2) * T(1.3)) * big(pow2(T, e0 ÷ 2 - 3) * T(1.7)) * big(pow2(T, -e0 ÷ 2 + 2) * T(1.1)), 1)   # a subnormal term
    # sums of subnormal terms next to a large one, in storage order
    Xt = SparseIterate(T, 1, 1); Xt[1, 1] = pow2(T, e0 ÷ 2 - 3) * T(1.7)
    At = Symmetric(fill(pow2(T, e0 ÷ 2) * T(1.3), 1, 1)); Bt = Symmetric(fill(pow2(T, -e0 ÷ 2 + 2) * T(1.1), 1, 1))
    @test within((At * Xt * Bt)[1, 1], big(At[1, 1]) * big(Xt[1, 1]) * big(Bt[1, 1]), 1)
  end
end

function test_symmetric_part(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1016)
  @testset "symmetric part of an asymmetric argument: the mean and the tiny-α product" begin
    rng = Xoshiro(81)
    # (a + b)/2 correctly rounded where the sum is finite (subnormal digits kept), halves first where it overflows
    @test within(PB._symmetric_mean(floatmax(T), floatmax(T) / 2), big(floatmax(T)) * 3 / 4, 1)             # the sum overflows
    @test PB._symmetric_mean(floatmax(T), -floatmax(T)) === zero(T)
    @test PB._symmetric_mean(3δ, 4δ) === T(big(7) * big(δ) / 2)                  # a tie rounds to even: 4δ
    @test PB._symmetric_mean(δ, zero(T)) === T(big(δ) / 2)                         # half the smallest subnormal ties to even
    @test isnan(PB._symmetric_mean(T(Inf), -T(Inf)))
    @test PB._symmetric_mean(T(Inf), T(3)) === T(Inf)
    @test isnan(PB._symmetric_mean(T(NaN), T(3)))
    for _ in 1:300
      u, v = signif(rng, T, rand(rng, e0:E)), signif(rng, T, rand(rng, e0:E))
      @test within(PB._symmetric_mean(u, v), (big(u) + big(v)) / 2, 1)
      @test PB._symmetric_mean(u, v) === PB._symmetric_mean(v, u)                  # exactly symmetric
    end
    # the lazily read symmetric part: equal pairs (NaN matches NaN, ±0 agree) are returned as they are
    V = T[1 2 NaN; 4 5 6; NaN 8 9]
    S = PB._SymmetricPart(V)
    @test S[1, 2] == 3 && S[2, 1] == 3 && isnan(S[1, 3]) && isnan(S[3, 1]) && S[2, 2] === T(5)
    @test isequal(collect(S), collect(S')) && transpose(S) === S
    @test iszero(PB._SymmetricPart(T[0.0 -0.0; 0.0 1])[1, 2]) && iszero(PB._SymmetricPart(T[0.0 -0.0; 0.0 1])[2, 1])
    # an owner output reads the argument through its symmetric part
    xo = T[pow2(T, E - 2) 5; -pow2(T, E - 2) 7]
    zo = SymmetricSparseIterate(T, 2)
    prox!(zo, ZeroFunction(), xo, T(1))
    @test zo[1, 1] === xo[1, 1] && zo[2, 2] === xo[2, 2]
    @test within(zo[2, 1], (big(xo[2, 1]) + big(xo[1, 2])) / 2, 1)
    xo2 = T[floatmax(T) 1; floatmax(T) / 2 0]
    zo2 = SymmetricSparseIterate(T, 2)
    prox!(zo2, ZeroFunction(), T[1 floatmax(T); floatmax(T) / 2 0], T(1))
    @test within(zo2[2, 1], (big(floatmax(T)) + big(floatmax(T) / 2)) / 2, 1)
    # the product with a tiny α: halving α would lose digits, so each term is formed from significands (rounded once)
    A = T[pow2(T, E ÷ 2) 3; 5 -pow2(T, E ÷ 2 - 3)] .* T(1.1)
    B = T[1 2; 3 4] .* pow2(T, E ÷ 2 - 10)
    for α in (T(1.3) * pow2(T, e0 - precT + 4), pow2(T, e0 - 4), T(0.7))
      for β in (zero(T), T(2))
        C = T[1 2; 3 4] .* pow2(T, -E ÷ 2)
        C0 = copy(C)
        mul!(C, PB._SymmetricPart(A), B, α, β)
        Sm = (big.(A) + big.(A)') / 2
        ref = big(α) * Sm * big.(B) + big(β) * big.(C0)
        mag = abs(big(α)) * abs.(Sm) * abs.(big.(B)) + abs(big(β)) * abs.(big.(C0))
        @test all(abs(big(C[i, j]) - ref[i, j]) <= 4 * eps(T) * mag[i, j] + eps(abs(T(ref[i, j]))) for i in 1:2, j in 1:2)
      end
    end
    # the vector form
    y = zeros(T, 2); bv = T[pow2(T, E ÷ 2 - 10), 1]
    α = T(1.3) * pow2(T, e0 - precT + 4)
    mul!(y, PB._SymmetricPart(A), bv, α, zero(T))
    refv = big(α) * ((big.(A) + big.(A)') / 2) * big.(bv)
    @test all(abs(big(y[i]) - refv[i]) <= 4 * eps(T) * abs(big(α)) * ((abs.((big.(A) + big.(A)') / 2)) * abs.(big.(bv)))[i] + eps(abs(T(refv[i]))) for i in 1:2)
    @test_throws DimensionMismatch PB._scaled_symmetric_mul!(zeros(T, 3, 2), PB._SymmetricPart(A), B, α, zero(T))
    # the terms of the tiny-α product (_scaled_product with k = 0): rounded once for finite factors, ordinary for non-finite, zero for zero
    @test within(PB._scaled_product(pow2(T, E - 2) * T(1.3), pow2(T, E - 2) * T(1.7), pow2(T, -(E - 4)) * T(1.1), 0), big(pow2(T, E - 2) * T(1.3)) * big(pow2(T, E - 2) * T(1.7)) * big(pow2(T, -(E - 4)) * T(1.1)), 1)
    @test PB._scaled_product(zero(T), T(Inf), T(2), 0) === zero(T) && PB._scaled_product(T(Inf), T(2), T(3), 0) === T(Inf) && isnan(PB._scaled_product(T(NaN), T(2), T(3), 0))
  end
end

function test_scaled_single_factors(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  δ = nextfloat(zero(T))
  precT = precision(T)
  rng = Xoshiro(1017)
  @testset "Scaled single factors, zero and infinite scales, aliases and nested wrappers" begin
    rng = Xoshiro(91)
    # a zero scale simplifies only where the data and parameters are finite
    @test Scaled(NormL1(T(2)), 0) isa ZeroFunction && Scaled(NormL1(T(2), T[1, 2]), zero(T)) isa ZeroFunction
    @test Scaled(SqrNormL2(T(2), T[1, 2]), 0) isa ZeroFunction && Scaled(LinearFunction(T[1, 2], T(3)), 0) isa ZeroFunction
    @test Scaled(QuadraticFunction(T[1 0; 0 1]), 0) isa ZeroFunction && Scaled(LeastSquaresLoss(T[1, 2], T[1 0; 0 1]), 0) isa ZeroFunction
    @test Scaled(Scaled(NormL1(T(2)), T(3)), 0) isa ZeroFunction
    @test_throws ArgumentError Scaled(NormL1(T(Inf)), 0)
    @test_throws ArgumentError Scaled(SqrNormL2(T(2), T[Inf, 1]), 0)
    @test_throws ArgumentError Scaled(SqrNormL2(T(Inf)), 0)
    @test_throws ArgumentError Scaled(LinearFunction(T[1, NaN]), 0)
    @test_throws ArgumentError Scaled(QuadraticFunction(T[1 0; 0 NaN]), 0)
    @test_throws ArgumentError Scaled(LeastSquaresLoss(T[Inf, 2], T[1 0; 0 1]), 0)
    @test_throws ArgumentError Scaled(NormL1(T(1)), -1)
    @test Scaled(NormL1(zero(T), T[Inf, 1]), 0) isa NormL1 && Scaled(NormL1(zero(T), T[Inf, 1]), 0)(T[1, 1]) === T(Inf)   # an infinite weight survives the zero scale
    # an ordinary single factor: the value, the gradient and the fused forms are plain products
    f = SqrNormL2(T(1.5), T[1, -2]); s = Scaled(f, T(3))
    x = T[4, 5]
    @test s(x) === T(3) * f(x)
    g = zeros(T, 2)
    @test value_and_gradient!(g, s, x) === s(x) && g == T(3) .* gradient!(zeros(T, 2), f, x)
    yv = zeros(T, 2)
    @test value_and_prox!(yv, s, x, T(0.5)) === s(yv) && yv == prox!(zeros(T, 2), f, x, T(1.5))
    xo = SymmetricSparseIterate(T, 2); xo[2, 1] = T(2); xo[2, 2] = T(3)
    go = SymmetricSparseIterate(T, 2)
    gradient!(go, Scaled(SqrNormL2(T(1.5)), T(3)), xo)
    @test Matrix(go) == T(4.5) .* Matrix(xo)
    @test value_and_gradient!(SymmetricSparseIterate(T, 2), Scaled(SqrNormL2(T(1.5)), T(3)), xo) === Scaled(SqrNormL2(T(1.5)), T(3))(xo)
    # an array step in the band is a plain product; its value at the stored point recovers an overflowing product (α < 1)
    fl = NormL1(pow2(T, E - 1))
    sl = Scaled(fl, pow2(T, -5))
    γz = zeros(T, 3)
    xl = T[pow2(T, 1), -pow2(T, 2), pow2(T, 0)]
    @test !PB._array_route(sl, xl, γz)
    @test fl(xl) === T(Inf)
    yl = zeros(T, 3)
    vl = value_and_prox!(yl, sl, xl, γz)
    @test yl == xl && within(vl, big(pow2(T, -5)) * l1val(pow2(T, E - 1), nothing, xl), 2)
    @test PB._scaled_value_overflow(fl, pow2(T, -5), xl, T(Inf)) |> v -> within(v, big(pow2(T, -5)) * l1val(pow2(T, E - 1), nothing, xl), 2)
    # an infinite factor with an array step: the steps become infinite, the value at the zero output is 0 (Inf * 0 = 0 at a zero function)
    si = Scaled(NormL1(T(2)), T(Inf))
    γp = T[1, 2, 3]
    @test PB._array_route(si, xl, γp) && PB._infinite_alone(si)
    zi = prox!(zeros(T, 3), si, T[3, -4, 0.5], γp)
    @test zi == zeros(T, 3)
    yi = zeros(T, 3)
    @test value_and_prox!(yi, si, T[3, -4, 0.5], γp) === zero(T) && yi == zeros(T, 3)
    # a stored infinite level fixes the nested chain's function at zero whatever the factors
    @test PB._hard_scale(T(3)) && !PB._hard_scale(T(Inf)) && !PB._hard_scale(zero(T))
    @test PB._has_infinite_level(Scaled(NormL1(T(Inf)), T(2))) && !PB._has_infinite_level(NormL1(T(2)))
    # the center of a SqrNormL2 may be the array that receives the gradient: its parts must not be read after the write
    yc = T[1, -2]
    fa = SqrNormL2(T(1), yc)
    @test PB._parameter_alias(fa, yc) && !PB._parameter_alias(fa, copy(yc)) && PB._parameter_alias(Scaled(fa, T(2)), yc)
    @test !PB._parameter_alias(SqrNormL2(T(1)), yc)
    # a nested wrapper with an ordinary product of factors, over a function with parts: the exact zero and the zero exponent
    inner = Scaled(SqrNormL2(one(T)), pow2(T, 5))
    outer = Scaled{typeof(inner), T}(inner, pow2(T, E - 10))
    @test outer(zeros(T, 2)) === zero(T)
    xt = T[signif(rng, T, e0 ÷ 2 - 3), signif(rng, T, e0 ÷ 2 - 4)]
    @test within(outer(xt), big(pow2(T, E - 10)) * big(pow2(T, 5)) * sqval(1, nothing, xt), 4)
    @test PB._zero_value_exponent(inner, xt) isa Int && PB._zero_value_exponent(Scaled(SqrNormL2(zero(T)), T(2)), xt) isa Int
    @test PB._zero_value_exponent(Scaled(ZeroFunction(), T(2)), xt) === nothing
    # the retained exponent of a chain: significand, exponent, and the inverse
    a = PB._scale_start(pow2(T, -(E ÷ 2)) * T(1.5))
    @test a.m * ldexp(one(T), a.e) == pow2(T, -(E ÷ 2)) * T(1.5) && 0.5 <= a.m < 1
    ai = PB._scale_inverse(a)
    @test 0.5 <= ai.m < 1 && relerr(big(ai.m) * big(2.0)^ai.e, 1 / (big(pow2(T, -(E ÷ 2))) * big(T(1.5)))) <= 2 * eps(T)
    @test PB._scale_inverse(T(4)) === T(0.25)
    @test PB._scale_below_one(a) && !PB._scale_above_one(a) && PB._scale_above_one(PB._scale_start(T(3))) && !PB._scale_above_one(PB._scale_start(T(1)))
    @test within(PB._apply_scale(a, T(3)), big(3) * big(pow2(T, -(E ÷ 2))) * big(T(1.5)), 1)
    @test PB._apply_scale(a, zero(T)) === zero(T) && PB._apply_scale(a, T(Inf)) === T(Inf) && isnan(PB._apply_scale(a, T(NaN)))
    @test PB._projection_accumulate(T(1), T(5)) === T(5) && PB._projection_accumulate(T(0.5), zero(T)) === zero(T)
    @test PB._projection_accumulate(pow2(T, -E ÷ 2 - 10), pow2(T, -E ÷ 2 - 10)) isa PB._ProjectionScale
    @test PB._projection_accumulate(T(2), T(3)) === T(6)
    @test PB._projection_accumulate(T(Inf), T(3)) === T(Inf) && PB._projection_accumulate(PB._scale_start(T(2)), zero(T)) === zero(T)
    @test PB._projection_accumulate(PB._scale_start(T(2)), T(Inf)) === T(Inf)
    # a factor that is not an IEEE float is folded as it is (Int, BigFloat): no retained exponent
    @test Scaled(NormL1(T(2)), 3)(T[1, -2]) === T(18)
    @test within(Scaled(NormL1(T(2)), big(3))(T[1, -2]), big(18.0), 1)
    @test Scaled(ZeroFunction(), 0) isa ZeroFunction
  end
end

function test_scaled_fused_small_values(::Type{T}) where {T<:AbstractFloat}
  @testset "Scaled fused value recovers a small norm at the stored output" begin
    a, l, z, t = T === Float32 ? (29, -100, -50, -50) : (200, -1000, -100, -500)
    α, λ = pow2(T, a), pow2(T, l)
    x, γ = T[pow2(T, z)], pow2(T, t)
    f = NormL1(λ)
    @test !PB._array_route(Scaled(f, α), x, [γ])
    for (norm, steps) in ((f, (γ, [γ])), (NormL2(λ), (γ,))), step in steps
      h = Scaled(norm, α)
      y = similar(x)
      v = value_and_prox!(y, h, x, step)
      @test y == prox!(similar(x), h, x, step) == x
      @test norm(y) === zero(T)
      r = big(α) * big(λ) * abs(big(only(y)))  # either norm of a one-entry vector
      @test r == pow2(T, a + l + z)
      @test v === T(r) && h(y) === T(r)

      alias = copy(x)
      @test value_and_prox!(alias, h, alias, step) === T(r)
      @test alias == y
    end

    # The 3δ/2 leaf value rounds to 2δ. Scaling before rounding also
    # recovers δ/2 and agrees across the normal boundary at floatmin(T).
    δ = nextfloat(zero(T))
    α = pow2(T, precision(T) + 2)
    λ = T(0.5)
    h = Scaled(NormL1(λ), α)
    for (entry, inner) in ((δ, zero(T)), (T(3) * δ, T(2) * δ),
                           (T(2) * prevfloat(floatmin(T)), prevfloat(floatmin(T))),
                           (T(2) * floatmin(T), floatmin(T))),
        step in (zero(T), zeros(T, 1))
      x = T[entry]
      y = similar(x)
      v = value_and_prox!(y, h, x, step)
      @test y == prox!(similar(x), h, x, step) == x
      @test h.f(y) === inner
      r = big(α) * l1val(λ, nothing, y)
      @test v === T(r) && h(y) === T(r)
    end
  end

  @testset "Weighted Scaled distinguishes exact zero from rounded zero" begin
    function strided_copy(a)
      x = view(zeros(T, 2length(a)), 1:2:2length(a))
      copyto!(x, a)
    end
    δ = nextfloat(zero(T))
    large_factor = pow2(T, precision(T) + 2)
    for wrap in (copy, strided_copy), (input, weights, α, γ, inner, zero_certified) in (
        (T[-3, 4], T[1, 2], T(2), T(4), zero(T), true),
        (T[3, 1], T[0, 1], T(2), T(2), zero(T), true),
        (T[δ, 3], T[1, 0], large_factor, zero(T), zero(T), false),
        (T[3δ, 3], T[1, 0], large_factor, zero(T), T(2) * δ, false))
      λ = T(0.5)
      f = NormL1(λ, wrap(weights))
      h = Scaled(f, α)
      for step in (γ, wrap(fill(γ, length(input))))
        x = wrap(input)
        y = wrap(zeros(T, length(x)))
        leaf_step = step isa Real ? α * step : PB._ScaledArray(step, α)
        leaf_value, exact_zero = PB._scaled_leaf_value_and_prox!(y, f, x, leaf_step)
        @test leaf_value === inner && exact_zero === zero_certified
        r = T(big(α) * l1val(λ, weights, y))
        @test iszero(r) == zero_certified
        @test value_and_prox!(y, h, x, step) === r && h(y) === r
        @test y == prox!(wrap(zeros(T, length(x))), h, x, step)
        alias = wrap(input)
        @test value_and_prox!(alias, h, alias, step) === r
        @test alias == y
      end
    end
  end

  @testset "Scaled fused norm endpoints and ordinary values" begin
    x = T[3, -4]
    α = T(2)
    for (f, input, γ, expected) in (
        (NormL1(one(T)), x, T(0.5), T(10)),
        (NormL1(one(T)), x, T(4), zero(T)),
        (NormL1(one(T)), zeros(T, 2), T(0.5), zero(T)),
        (NormL1(zero(T)), x, T(0.5), zero(T)),
        (NormL1(one(T), zeros(T, 2)), x, T(0.5), zero(T)),
        (ZeroFunction(), x, T(0.5), zero(T)),
        (NormL1(T(Inf)), T[NaN, Inf], zero(T), zero(T)),
        (NormL1(one(T)), T[NaN, 3], T(0.5), T(NaN)),
        (NormL1(one(T)), T[Inf, 3], T(0.5), T(Inf)))
      h = Scaled(f, α)
      for step in (γ, fill(γ, length(input)))
        y = similar(input)
        @test isequal(value_and_prox!(y, h, input, step), expected)
        @test isequal(y, prox!(similar(y), h, input, step))
        @test isequal(h(y), expected)
      end
    end

    h = Scaled(NormL1(one(T)), T(Inf))
    for step in (one(T), ones(T, 2))
      y = similar(x)
      @test value_and_prox!(y, h, x, step) === h(y) === zero(T)
      @test y == prox!(similar(y), h, x, step) == zeros(T, 2)
    end

    for (λ, γ, expected) in ((one(T), T(0.5), T(8)), (one(T), T(4), zero(T)),
                             (zero(T), one(T), zero(T)), (T(Inf), zero(T), zero(T)))
      h = Scaled(NormL2(λ), α)
      y = similar(x)
      v = value_and_prox!(y, h, x, γ)
      @test y == prox!(similar(y), h, x, γ)
      @test v ≈ expected rtol = 2eps(T)
      @test h(y) ≈ expected rtol = 2eps(T)
      for step in (-one(T), T(NaN))
        out = copy(x)
        @test_throws ArgumentError value_and_prox!(out, h, x, step)
        @test out == x
      end
    end

    h = Scaled(NormL2(one(T)), T(Inf))
    y = similar(x)
    @test isnan(value_and_prox!(y, h, x, one(T))) && isnan(h(y))
    @test y == prox!(similar(y), h, x, one(T)) == zeros(T, 2)
  end
end

@testset "Scaled fused values for tiny Float64 norm levels" begin
  setprecision(BigFloat, 512) do
    for (norm, λ, α, x, γ, magnitude) in (
        (NormL2, 1.8542864676817134e-301, 7.361520265230996e224,
         [-4.300482185090916e-193], 4.7304910869299796e-231, y -> sqrt(sum(abs2, big.(y)))),
        (NormL1, 1e-300, 1e300, [1e-200], 1e-300, y -> sum(abs, big.(y))))
      f = norm(λ)
      h = Scaled(f, α)
      for aliased in (false, true)
        y = aliased ? copy(x) : similar(x)
        input = aliased ? y : x
        v = value_and_prox!(y, h, input, γ)
        @test y == prox!(similar(x), h, x, γ) == x
        @test f(y) === 0.0
        r = big(α) * big(λ) * magnitude(y)
        @test within(v, r, 2)
        @test within(h(y), r, 2)
      end
    end
  end
end

# Scaled(…Scaled(leaf, α1)…, αm) over the leaf NormL1(λ0, w) (NormL1Nonneg(λ0, w) with nonneg), and the exact
# thresholds γ α1⋯αm λ0 wᵢ of its scalar-step proximal operator, in BigFloat from the stored inputs
function weighted_chain(λ0, w, αs, γ; nonneg = false)
  s = nonneg ? NormL1Nonneg(λ0, w) : NormL1(λ0, w)
  for α in αs
    s = Scaled(s, α)
  end
  s, big(γ) * prod(big, αs) * big(λ0) .* big.(w)
end
# the exact product α1⋯αm γ λ0 that the level would have to hold
chain_product(λ0, αs, γ) = big(γ) * prod(big, αs) * big(λ0)
# How the level that holds the factors and the exponent of the step ends, from the exact product P = α1⋯αm γ λ0: the
# level stored by the fold of the whole exponent is P / mγ for the significand mγ in [1/2, 1) of the step. It is zero,
# a subnormal number, an overflow with P beyond floatmax (:overflow) or with P at most floatmax (:level_overflow), or normal.
function fold_kind(::Type{T}, P::BigFloat, γ) where {T}
  c = T(P / big(frexp(γ)[1]))
  iszero(c) ? :zero : isinf(c) ? (isinf(T(P)) ? :overflow : :level_overflow) : abs(c) < floatmin(T) ? :subnormal : :normal
end
# a point near three thresholds where the threshold is a normal number, and a fixed one where it is not
point_for(::Type{T}, t) where {T} = floatmin(T) <= t <= floatmax(T) / 8 ? T(3 * t) : T(3) * pow2(T, -50)
refprox(x, t, nonneg) = nonneg ? max(big(x) - t, 0) : shrinkb(big(x), t)

# The scalar-step entry points at x against the reference of every entry (4 ulps): prox!, prox_block, the point stored
# by value_and_prox!, the call with the same input and output array, and a SparseIterate argument and output. An
# array step of the same value agrees with them, when array_step.
function test_scalar_routes(label, s, x::Vector{T}, γ, ts; nonneg = false, array_step = false) where {T}
  n = length(x)
  r = [refprox(x[i], ts[i], nonneg) for i in 1:n]
  close(y) = all(i -> within(y[i], r[i], 4), 1:n)
  @testset "$label" begin
    @test close(prox!(zeros(T, n), s, x, γ))
    @test all(i -> within(prox_block(s, x[i], i, γ), r[i], 4), 1:n)
    y = zeros(T, n)
    value_and_prox!(y, s, x, γ)
    @test close(y)
    xa = copy(x)
    prox!(xa, s, xa, γ)
    @test close(xa)
    xs = SparseIterate(T, n)
    for i in 1:n
      xs[i] = x[i]
    end
    ys = SparseIterate(T, n)
    prox!(ys, s, xs, γ)
    @test close(ys)
    array_step && @test close(prox!(zeros(T, n), s, x, fill(γ, n)))
  end
end

# Scaled factors, a level and a step whose product leaves the range of the type, over weights that bring the
# threshold γ α1⋯αm λ0 wᵢ back into it: the scalar step takes the same point as the array step and the reference
# (#886). The three ways in which the level that holds the factors and the step is lost, on each side: the product is
# zero or overflows, the level is a subnormal number, and the level overflows while the product does not.
function test_scaled_weighted_threshold(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  smin = e0 - precision(T) + 1          # the exponent of the smallest subnormal number
  p = E ÷ 2 + 20
  @testset "scalar-step threshold of Scaled weighted ℓ1 (#886)" begin
    cases = Pair{String, Any}[]
    # the example of the issue: a level 1.3 2^20, a weight 2^(E-10) and two factors 2^-p, at the step 2^-30
    push!(cases, "two factors below the range" =>
      (T(1.3) * pow2(T, 20), T[pow2(T, E - 10)], (pow2(T, -p), pow2(T, -p)), pow2(T, -30), (:zero, :subnormal)))
    # the factors and the step exceed the range, the weight is a subnormal number
    push!(cases, "two factors above the range" =>
      (T(1.3) * pow2(T, E - 20), T[pow2(T, -(E - 10) - 20)], (pow2(T, p), pow2(T, p)), pow2(T, -30), (:overflow,)))
    # the product of the factors and the step is zero: a level that cannot hold it
    qa = -e0 + precision(T) + 12
    push!(cases, "zero product" =>
      (T(1.7) * pow2(T, 20), T[pow2(T, E - 10)], (T(1.1) * pow2(T, -(qa ÷ 2)), T(1.3) * pow2(T, -(qa - qa ÷ 2))),
       T(1.9) * pow2(T, -30), (:zero,)))
    # the level that holds it is a subnormal number with a few bits
    qb = -smin - 11
    push!(cases, "subnormal level" =>
      (T(1.7) * pow2(T, 20), T[pow2(T, E - 10)], (T(1.1) * pow2(T, -(qb ÷ 2)), T(1.3) * pow2(T, -(qb - qb ÷ 2))),
       T(1.9) * pow2(T, -30), (:subnormal,)))
    # the product of the factors and the step overflows, the weight is a normal number
    qo = E + 36
    push!(cases, "overflowing product" =>
      (T(1.7) * pow2(T, E - 20), T[pow2(T, 4 - E)], (T(1.1) * pow2(T, qo ÷ 2), T(1.3) * pow2(T, qo - qo ÷ 2)),
       T(1.9) * pow2(T, -30), (:overflow,)))
    # the product α γ λ0 is at most floatmax, the level α 2^eγ λ0 (the product divided by the significand of the step)
    # overflows
    push!(cases, "level overflows, product does not (one factor)" =>
      (T(1.5) * pow2(T, -8), T[pow2(T, -4)], (pow2(T, E - 2),), pow2(T, 10), (:level_overflow,)))
    push!(cases, "level overflows, product does not (two factors)" =>
      (T(1.5) * pow2(T, -8), T[pow2(T, -4)], (pow2(T, E ÷ 2 + 30), pow2(T, E - E ÷ 2 - 10)), pow2(T, -12), (:level_overflow,)))
    # one factor whose product with the step leaves the range, on both sides, and a subnormal factor
    push!(cases, "one factor, product with the step below the range" =>
      (T(1.3), T[pow2(T, E - 4)], (T(1.1) * pow2(T, -(E - 5)),), T(1.9) * pow2(T, -70), (:zero,)))
    push!(cases, "one factor, product with the step above the range" =>
      (T(1.3) * pow2(T, E - 20), T[pow2(T, 4 - E)], (pow2(T, E - 5),), pow2(T, 15), (:overflow,)))
    push!(cases, "one subnormal factor" =>
      (T(1.3), T[pow2(T, E - 23)], (pow2(T, smin + 14),), one(T), (:subnormal,)))
    # an Int level is converted by the fold: the level 1 and one factor, at the step 2^-551, with the weight 2^1003
    T === Float64 && push!(cases, "Int level" => (1, [2.0^1003], (2.0^-551,), 2.0^-551, (:zero,)))
    for (label, (λ0, w, αs, γ, kinds)) in cases
      @testset "$label" begin
        @test fold_kind(T, chain_product(λ0, αs, γ), γ) in kinds
        for nonneg in (false, true)
          s, ts = weighted_chain(λ0, w, αs, γ; nonneg)
          @test all(t -> floatmin(T) <= t <= floatmax(T) / 8, ts)
          x = T[point_for(T, t) for t in ts]
          test_scalar_routes("$label, $(nonneg ? "NormL1Nonneg" : "NormL1")", s, x, γ, ts; nonneg, array_step = true)
          nonneg || test_scalar_routes("$label, negative input", s, -x, γ, ts)
        end
      end
    end
    # the input of the issue, 3 2^-50, which is far above the threshold of the first case
    s, ts = weighted_chain(T(1.3) * pow2(T, 20), T[pow2(T, E - 10)], (pow2(T, -p), pow2(T, -p)), pow2(T, -30))
    @test floatmin(T) < T(ts[1]) < 3 * pow2(T, -50)
    test_scalar_routes("input of the issue", s, T[3 * pow2(T, -50)], pow2(T, -30), ts; array_step = true)
    # weights of different sizes in one call: each entry has its own threshold, and an entry whose threshold is below
    # the range (the weight 1) keeps its input
    λu, αu, γu = T(1.3) * pow2(T, 20), (pow2(T, -p), pow2(T, -p)), pow2(T, -30)
    wu = T[pow2(T, E - 10), pow2(T, E - 40), 1, pow2(T, E - 4)]
    for nonneg in (false, true)
      s, ts = weighted_chain(λu, wu, αu, γu; nonneg)
      @test ts[3] < floatmin(T) && all(t -> floatmin(T) <= t <= floatmax(T) / 8, ts[[1, 2, 4]])
      test_scalar_routes("weights of different sizes below the range", s, T[point_for(T, t) for t in ts], γu, ts; nonneg, array_step = true)
    end
    # above the range: the last weight gives a threshold beyond floatmax, which leaves a finite input at zero
    λo, αo = T(1.3) * pow2(T, E - 20), (pow2(T, p), pow2(T, p))
    wo = T[pow2(T, -(E - 10) - 20), pow2(T, 4 - E), 1]
    for nonneg in (false, true)
      s, ts = weighted_chain(λo, wo, αo, γu; nonneg)
      @test ts[3] > floatmax(T) && all(t -> floatmin(T) <= t <= floatmax(T) / 8, ts[1:2])
      test_scalar_routes("weights of different sizes above the range", s, T[point_for(T, t) for t in ts], γu, ts; nonneg, array_step = true)
    end
    # an infinite input has the infinite point where the threshold is a finite number (the endpoint rule of the array
    # step, which the scalar step takes here); NormL1Nonneg maps -Inf to zero
    for ((λ0, w, αs, γ), side) in (((λu, wu[1:1], αu, γu), "below"), ((λo, wo[1:1], αo, γu), "above"))
      s, _ = weighted_chain(λ0, w, αs, γ)
      sn, _ = weighted_chain(λ0, w, αs, γ; nonneg = true)
      @testset "infinite inputs, factors $side the range" begin
        for (g, v, want) in ((s, T(Inf), T(Inf)), (s, T(-Inf), T(-Inf)), (sn, T(Inf), T(Inf)), (sn, T(-Inf), zero(T)))
          @test prox!(zeros(T, 1), g, T[v], γ)[1] === want
          @test prox_block(g, v, 1, γ) === want
          @test prox!(zeros(T, 1), g, T[v], T[γ])[1] === want
        end
      end
    end
  end
end

# A seeded sweep over the exponents of two factors, the step, the level and the weight, with random significands, for
# the chain of two Scaled factors over NormL1(λ0, [w]): every draw whose exact threshold t = α1 α2 γ λ0 w is a normal
# number (at most floatmax / 8) and whose exact product P = α1 α2 γ λ0 lies between 2^(2 emin + 6) and 2^(2 emax - 6)
# is checked at the point near 3t, for prox! and prox_block, against the reference. The filter is computed from the
# exact inputs. The draws may differ between Julia versions, so the number of checked draws is asserted too.
function test_scaled_threshold_sweep(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  smin = e0 - precision(T) + 1
  rng = Xoshiro(886)
  draw() = abs(signif(rng, T, rand(rng, (smin + 1):E)))
  lo, hi = ldexp(big(1.0), 2 * e0 + 6), ldexp(big(1.0), 2 * E - 6)
  @testset "seeded sweep of exponents (#886)" begin
    checked, lost, bad = 0, 0, []
    for _ in 1:6000
      α1, α2, γ, λ0, w = draw(), draw(), draw(), draw(), draw()
      P = chain_product(λ0, (α1, α2), γ)
      t = P * big(w)
      (floatmin(T) <= t <= floatmax(T) / 8 && lo <= P <= hi) || continue
      checked += 1
      lost += fold_kind(T, P, γ) !== :normal
      s, _ = weighted_chain(λ0, [w], (α1, α2), γ)
      x = T(big(2.5 + rand(rng)) * t)
      r = shrinkb(big(x), t)
      within(prox!(zeros(T, 1), s, [x], γ)[1], r, 4) && within(prox_block(s, x, 1, γ), r, 4) ||
        push!(bad, (α1 = α1, α2 = α2, γ = γ, λ0 = λ0, w = w, x = x))
    end
    isempty(bad) || @info "draws beyond 4 ulps" T count = length(bad) first_draws = bad[1:min(end, 5)]
    @test isempty(bad)
    # the draws in which the level that holds the factors and the step is zero, a subnormal number or an overflow
    @test checked >= 1000 && lost >= 150
  end
end

# What holds without the change of the route as well, and must keep holding: the chains whose fold into the level is a
# normal number, an ordinary single factor, the value of the chain and the value that value_and_prox! returns, and the
# endpoint rules of the weights zero, infinite and one.
function test_scaled_threshold_guards(::Type{T}) where {T<:AbstractFloat}
  E, e0 = emax(T), emin(T)
  p = E ÷ 2 + 20
  smin = e0 - precision(T) + 1
  @testset "scalar-step threshold of Scaled weighted ℓ1: unchanged cases (#886)" begin
    # a chain whose level holds the factors and the step as a normal number: below and above the range of the factors
    for (label, (λ0, w, αs, γ)) in (
        "level that holds the product, factors below the range" =>
          (pow2(T, E - 40), T[1, 3], (pow2(T, -p), pow2(T, -p)), pow2(T, 30)),
        "level that holds the product, factors above the range" =>
          (pow2(T, 20 - E), T[1, 3], (pow2(T, p), pow2(T, p)), pow2(T, -30)),
        "one factor in the ordinary range" =>
          (T(1.3) * pow2(T, -10), T[1, 3, 1000], (T(0.75),), T(2.5)))
      @testset "$label" begin
        for nonneg in (false, true)
          s, ts = weighted_chain(λ0, w, αs, γ; nonneg)
          @test fold_kind(T, chain_product(λ0, αs, γ), γ) === :normal
          x = T[point_for(T, t) for t in ts]
          test_scalar_routes("$label, $(nonneg ? "NormL1Nonneg" : "NormL1")", s, x, γ, ts; nonneg, array_step = true)
          n = length(x)
          scalar, array = prox!(zeros(T, n), s, x, γ), prox!(zeros(T, n), s, x, fill(γ, n))
          @test all(i -> within(scalar[i], big(array[i]), 4), 1:n)
          y = zeros(T, n)
          @test value_and_prox!(y, s, x, γ) === s(y)
        end
      end
    end
    # the value of the chain at a point is right in the cases that the fix changes, and the value that value_and_prox!
    # returns is the value of the stored point
    for (λ0, w, αs, γ) in (
        (T(1.3) * pow2(T, 20), T[pow2(T, E - 10)], (pow2(T, -p), pow2(T, -p)), pow2(T, -30)),
        (T(1.3) * pow2(T, E - 20), T[pow2(T, -(E - 10) - 20)], (pow2(T, p), pow2(T, p)), pow2(T, -30)),
        (T(1.5) * pow2(T, -8), T[pow2(T, -4)], (pow2(T, E - 2),), pow2(T, 10)),
        (T(1.3), T[pow2(T, E - 23)], (pow2(T, smin + 14),), one(T)))
      s, ts = weighted_chain(λ0, w, αs, γ)
      @test within(s(T[1]), prod(big, αs) * l1val(λ0, w, T[1]), 2)
      y = zeros(T, 1)
      @test value_and_prox!(y, s, T[point_for(T, ts[1])], γ) === s(y)
    end
    # the first two chains of the cases above with the weights zero, infinite and one: a zero weight leaves the entry,
    # an infinite weight gives zero for a finite input, a weight of one has a threshold below the range (the entry is
    # left) or beyond floatmax (zero for a finite input, NaN for +Inf), a NaN input is NaN, and NormL1Nonneg maps a
    # negative input and -Inf to +0
    for (λ0, αs, side) in ((T(1.3) * pow2(T, 20), (pow2(T, -p), pow2(T, -p)), "below"),
                           (T(1.3) * pow2(T, E - 20), (pow2(T, p), pow2(T, p)), "above"))
      γ = pow2(T, -30)
      w = T[0, Inf, 1]
      v = T[7, 7, 7]
      for nonneg in (false, true)
        s, _ = weighted_chain(λ0, w, αs, γ; nonneg)
        @testset "weights zero, infinite and one, factors $side the range, $(nonneg ? "NormL1Nonneg" : "NormL1")" begin
          y = prox!(zeros(T, 3), s, v, γ)
          @test y[1] === T(7) && y[2] === zero(T)
          @test prox_block(s, T(7), 1, γ) === T(7) && prox_block(s, T(7), 2, γ) === zero(T)
          # a weight of one: the threshold is below the range on one side and beyond floatmax on the other
          if side == "below"
            @test y[3] === T(7)
          else
            @test y[3] === zero(T) && isnan(prox_block(s, T(Inf), 3, γ))
          end
          @test isnan(prox_block(s, T(NaN), 3, γ)) && isnan(prox!(zeros(T, 3), s, T[NaN, NaN, NaN], γ)[3])
        end
      end
      sn, _ = weighted_chain(λ0, T[pow2(T, E - 10)], αs, γ; nonneg = true)
      @testset "NormL1Nonneg at a negative input, factors $side the range" begin
        @test prox!(zeros(T, 1), sn, T[-3], γ)[1] === zero(T) && prox!(zeros(T, 1), sn, T[-Inf], γ)[1] === zero(T)
        @test prox_block(sn, T(-3), 1, γ) === zero(T) && prox_block(sn, T(-Inf), 1, γ) === zero(T)
      end
    end
  end
end

struct FoldWeightReads{T} <: AbstractVector{T}
  w::Vector{T}
  reads::Vector{Int}
end
Base.size(w::FoldWeightReads) = size(w.w)
Base.IndexStyle(::Type{<:FoldWeightReads}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(w::FoldWeightReads, i::Int)
  w.reads[i] += 1
  w.w[i]
end

function test_scaled_fold_weights(::Type{T}) where {T}
  E = emax(T)
  p = E ÷ 2 + 20
  cases = (
    (pow2(T, 20 - E), (pow2(T, p), pow2(T, p)), pow2(T, -30), pow2(T, -32)),
    (T(1.5) * pow2(T, -8), (pow2(T, E - 2),), pow2(T, 10), pow2(T, -2 - E)),
  )
  @testset "scalar proximal folds reuse the leaf weights" begin
    for (λ, factors, γ, wi) in cases, leaf in (NormL1, NormL1Nonneg)
      for n in (10, 1000)
        w = FoldWeightReads(fill(wi, n), zeros(Int, n))
        s, _ = weighted_chain(λ, w, factors, γ; nonneg = leaf === NormL1Nonneg)
        source, _ = PB._scaled_chain(s)
        fill!(w.reads, 0)
        g, step, factor = PB._nested_step(s, γ)
        @test factor === nothing && g.w === source.w === w
        @test all(iszero, w.reads)
        if leaf === NormL1Nonneg
          @test g.l1.w === w && g.l1.λ0 === g.λ0
          @test source.l1.w === w && source.l1.λ0 === λ
        end
        @test source.λ0 === λ
        # Update the original array away from the first index. The folded leaf sees the live weights.
        w.w[n] *= 2
        expected = T(4 - chain_product(λ, factors, γ) * big(w.w[n]))
        @test prox_block(g, T(4), n, step) === expected
        fill!(w.reads, 0)
        @test prox_block(s, T(4), n, γ) === expected
        @test w.reads[n] == 1 && sum(w.reads) == 1
      end

      # A view and a sparse parameter array retain their identities when the level changes.
      data = T[0, wi, 2wi, Inf, 0]
      x = T[4, 5, 6, 7, 8]
      for w in (view(data, :), sparsevec(data))
        s, ts = weighted_chain(λ, w, factors, γ; nonneg = leaf === NormL1Nonneg)
        g, _, factor = PB._nested_step(s, γ)
        @test factor === nothing && g.w === w
        leaf === NormL1Nonneg && @test g.l1.w === w && g.l1.λ0 === g.λ0
        want = T[refprox(x[i], ts[i], leaf === NormL1Nonneg) for i in eachindex(x)]
        @test [prox_block(s, x[i], i, γ) for i in (1, 3, 5)] == want[[1, 3, 5]]
        y = copy(x)
        @test prox!(y, s, y, γ) == want
        copyto!(y, x)
        @test isequal(value_and_prox!(y, s, y, γ), s(want))
        @test y == want
        xs = SparseIterate(x)
        ys = prox!(similar(xs), s, xs, γ)
        @test collect(ys) == want && collect(xs) == x
      end

      # Off-diagonal weights use full-matrix linear indexing even with a symmetric owner.
      w = T[wi 2wi; 2wi 0]
      s, ts = weighted_chain(λ, w, factors, γ; nonneg = leaf === NormL1Nonneg)
      xs = SymmetricSparseIterate(T[4 5; 5 6])
      x0 = Matrix(xs)
      want = T.(refprox.(x0, ts, leaf === NormL1Nonneg))
      ys = similar(xs)
      @test Matrix(prox!(ys, s, xs, γ)) == want
      @test Matrix(xs) == x0
      @test value_and_prox!(xs, s, xs, γ) === s(ys)
      @test Matrix(xs) == want
    end

    for leaf in (NormL1, NormL1Nonneg)
      under = pow2(T, emin(T) + 8)
      s = Scaled(leaf(one(T)), under)
      g, _, factor = PB._nested_step(s, under)
      @test factor === nothing && g.w === nothing
      @test prox_block(s, T(4), 1, under) === T(4)

      # This product is beyond the range of a normal level and step together.
      f = leaf(floatmax(T), T[1])
      large = pow2(T, E)
      s = Scaled(Scaled(f, large), large)
      g, step, factor = PB._nested_step(s, large)
      @test g === f && step === T(Inf) && factor !== nothing
      @test prox_block(s, T(4), 1, large) === zero(T)
      @test prox!(ones(T, 1), s, T[4], large) == T[0]

      @test_throws ArgumentError leaf(T(-1), T[1])
      @test_throws ArgumentError leaf(T(NaN), T[1])
      @test_throws ArgumentError leaf(one(T), T[1, -1])
      @test_throws ArgumentError leaf(one(T), T[1, NaN])
      @test_throws ArgumentError leaf{T, Vector{T}}(one(T), T[1, -1])
    end
  end
end

function test_recorded_defects(::Type{T}) where {T<:AbstractFloat}
  E = emax(T)
  @testset "recorded defect (see the audit document): @test_broken against the independent reference" begin
    # A suspected defect (docs/audit/numerical-kernels-file/recovery-coverage.md, "Defects found"): an infinite entry under a
    # weighted level whose product underflows is NaN, where the unweighted value (and the exact product of the positive finite
    # factors with +Inf) is +Inf
    fu = NormL1(pow2(T, -(E ÷ 2)), T[pow2(T, -(E - 5))])
    @test NormL1(pow2(T, -(E ÷ 2)))(T[Inf]) === T(Inf)
    @test_broken fu(T[Inf]) === T(Inf)
    @test_broken PB._positive_product(pow2(T, -(E ÷ 2)), pow2(T, -(E - 5)), T(Inf)) === T(Inf)
  end
end

setprecision(BigFloat, 2400) do
@testset "numerical recovery $T" for T in (Float64, Float32)
  test_expsum_accumulator(T)   # exponent-sum accumulator (_ExpSum)
  test_quadratic_value(T)   # quadratic value: overflow, cancellation and underflow recovery
  test_quadratic_guards(T)   # quadratic recovery trigger and guards
  test_quadratic_oracles(T)   # quadratic oracles: fused and standalone, eigendecomposition prox
  test_scaled_values(T)   # Scaled values: overflow, underflow and exact zeros through the factor
  test_scaled_oracles(T)   # Scaled oracles on factor chains: gradient, prox, fused and block forms
  test_scaled_array_steps(T)   # Scaled array steps: folded, shifted and rounded routes
  test_normL1_values(T)   # NormL1 values: levels and weights outside the range, infinite and zero parameters
  test_normL1_value_entry_type(T)   # NormL1 value entries: the unweighted entry type (#684)
  test_normL1_value_underflow(T)   # NormL1 values: products that round below floatmin (#373)
  test_normL1_value_range_flag(T)   # NormL1 value loop: the range test of the coefficients (#134)
  test_normL1_prox(T)   # NormL1 prox thresholds and the weight kernels
  test_product_sum_shift(T)
  test_square_consumers(T)   # squared-residual consumers: the exceptional branches of the value
  test_sqrnorml2_oracles(T)   # SqrNormL2 oracles: ridge weights and owners
  test_leastsquares(T)   # LeastSquaresLoss: SVD prox, multi-response data and iterate arguments
  test_linear_function(T)   # LinearFunction: overflowing dots, owners and iterates
  test_norms(T)   # norms: the symmetric owner multiplicity and the norm_diff scaled fallback
  test_sparse_products(T)   # sparse and symmetric matrix products: overflowing terms, cancellation and non-finite factors
  test_symmetric_part(T)   # symmetric part of an asymmetric argument: the mean and the tiny-α product
  test_scaled_single_factors(T)   # Scaled single factors, zero and infinite scales, aliases and nested wrappers
  test_scaled_fused_small_values(T)
  test_scaled_weighted_threshold(T)   # Scaled weighted ℓ1: the scalar-step threshold when the level cannot hold the factors and the step (#886)
  test_scaled_threshold_sweep(T)   # the same, a seeded sweep over the exponents of the factors, the step, the level and the weight
  test_scaled_threshold_guards(T)   # the same, cases that were already right and the endpoint rules
  test_scaled_fold_weights(T)
  test_recorded_defects(T)   # a recorded defect (see the audit document): @test_broken against the independent reference
end
end

@testset "Scaled fused value with a folded level outside Float32 range" begin
  for (λ, α, x, step, expected) in (
      (2.0^20, 2f0^110, Float32[nextfloat(0f0)], 0f0, 2f0^-19),
      (2.0^-160, 2f0, Float32[2f0^33], Float32[0], 2f0^-126))
    h = Scaled(NormL1(λ), α)
    y = similar(x)
    @test value_and_prox!(y, h, x, step) === expected
    @test y == x
    @test h(y) === expected
  end
end

@testset "least-squares recovery at the BigFloat exponent limit" begin
  setprecision(BigFloat, 256) do
    f = LeastSquaresLoss(BigFloat[0], reshape([floatmax(BigFloat)], 1, 1))
    β = BigFloat[4]
    @test f(β) == BigFloat(Inf)
    @test value_and_gradient!(similar(β), f, β) == BigFloat(Inf)
  end
end

end
