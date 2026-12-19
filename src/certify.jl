# Certified verdicts: dominance decided from closed forms. Needs only
# Distributions, so it is core; the estimated orders are in the
# StochasticOrders extension.

"""
	certify(x, y)

Decide dominance from closed forms when possible: `true`/`false` is a *proof*,
`nothing` means undecided. Never estimates — that is what StochasticOrders'
`fosd` is for.

Only pairs where both nodes are `exact` can be decided, and only within a
family. A recursive certifier over the expression DAG would decide far more
(monotone maps preserve dominance, independent sums preserve it, and
`isdisjoint(a.deps, b.deps)` is already the independence test) — but `Node`
stores a materialisation thunk rather than an operation and its children, so
there is no tree to walk. That would need a change to `node.jl`.
"""
function certify(x::Node, y::Node)
	(exact(x) && exact(y)) || return nothing
	_cert(x.dist, y.dist)
end

_cert(a, b) = nothing
_cert(a::Dirac, b::Dirac) = a.value >= b.value

# Location-scale on unbounded support: (t-μ₁)/σ₁ ≤ (t-μ₂)/σ₂ for all t needs
# equal slopes, so unequal scale forces a crossing — and `false` there is a
# genuine proof of *non*-dominance, not an undecided verdict.
#
# `≈` rather than `==` on the scale: it comes out of `(log(hi) - log(lo)) / 2Z`
# for a credible-interval constructor, so `1…10` and `2…20` agree
# mathematically but differ in the last bits.
_scaleeq(x, y) = isapprox(x, y; rtol = 1e-12)
_cert(a::Normal, b::Normal) = _scaleeq(a.σ, b.σ) ? a.μ >= b.μ : false
_cert(a::LogNormal, b::LogNormal) = _scaleeq(a.σ, b.σ) ? a.μ >= b.μ : false
_cert(a::Cauchy, b::Cauchy) = _scaleeq(a.σ, b.σ) ? a.μ >= b.μ : false

# Anchored at zero, pure scale, so the cdfs cannot cross.
_cert(a::Exponential, b::Exponential) = a.θ >= b.θ
_cert(a::Gamma, b::Gamma) = a.α >= b.α && a.θ >= b.θ
_cert(a::Uniform, b::Uniform) = a.a >= b.a && a.b >= b.b
_cert(a::Beta, b::Beta) = a.α >= b.α && a.β <= b.β
_cert(a::Bernoulli, b::Bernoulli) = a.p >= b.p
_cert(a::Poisson, b::Poisson) = a.λ >= b.λ

# `n₁ ≥ n₂ ∧ p₁ ≥ p₂` is sufficient but not necessary — Binomial(100, 0.5)
# dominates Binomial(1, 0.9). The support is finite, so decide it exactly.
function _cert(a::Binomial, b::Binomial)
	for k in 0:max(a.n, b.n)
		cdf(a, k) > cdf(b, k) && return false
	end
	true
end

# Same base distribution: the quantile function is F⁻¹ of an affine
# interpolation between F(lo) and F(hi), so ordering both bounds suffices.
function _cert(a::Truncated, b::Truncated)
	a.untruncated == b.untruncated || return nothing
	minimum(a) >= minimum(b) && maximum(a) >= maximum(b)
end
