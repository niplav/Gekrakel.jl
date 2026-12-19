# Adapter onto StochasticOrders.jl, loaded only when both packages are.
#
# The orders themselves are not about Gekrakel: they need two index-aligned
# sample vectors and nothing else, so they live in their own package and work
# equally well on an MCMC chain or a CSV column. What Gekrakel adds is the two
# things that *do* need a `Node`:
#
#   1. unwrapping — `samples(x)`, so the orders take distributions directly;
#   2. the integrability guard, which needs the closed form to detect;
#
# (`certify`, which decides dominance from parameters instead of estimating,
# needs nothing from StochasticOrders and lives in `src/certify.jl`.)
#
# Splitting it this way forces the honest statement of what depends on
# Gekrakel's provenance machinery and what is plain marginal statistics:
# almost nothing does, hence an extension rather than a dependency.

module GekrakelStochasticOrdersExt

using Gekrakel
using Gekrakel: Node, exact, samples, gek
using Distributions: mean
using Random: shuffle!

# `import`, not `using`, so these definitions add methods to StochasticOrders'
# functions rather than shadowing them.
import StochasticOrders: relate, fosd, sosd, icx, statewise, pgeq, wass,
	margin, lub, glb, envelope, regret, domgraph, hasse, domlevels,
	undominated, dominating, margins, robust, score

# The second-order and convex orders integrate the cdf, and those integrals
# diverge for a non-integrable tail: population SOSD is undefined for a Cauchy,
# while the empirical partial sums are always finite and would return a
# confident verdict about a quantity that does not exist. A category error, not
# noise — and `algebra.jl` keeps Cauchy closed under `+` and scalar `*`, so such
# nodes are easy to build by accident.
#
# Only the closed-form case is detectable. A *sampled* node descended from a
# Cauchy looks like any other vector, and `Node` stores a materialisation thunk
# rather than an operation, so there is no expression tree to walk. Documented
# rather than guessed at.
function _integrable(n::Node)
	exact(n) && !isfinite(mean(n.dist)) && error(
		"$(nameof(typeof(n.dist))) has no finite mean, so ∫F diverges and " *
		"second-order dominance is undefined for it. Use :first, which is " *
		"mean-free.")
	nothing
end

_guard(n::Node, order::Symbol) = (order in (:second, :convex) && _integrable(n); n)
score(n::Node, order::Symbol) = score(samples(_guard(n, order)), order)

relate(x::Node, y::Node; order::Symbol=:first) =
	relate(samples(_guard(x, order)), samples(_guard(y, order)); order)

for f in (:fosd, :sosd, :icx, :statewise)
	ord = f === :fosd ? :(:first) : f === :sosd ? :(:second) :
		f === :icx ? :(:convex) : :(:statewise)
	@eval $f(x::Node, y::Node) = relate(x, y; order=$ord) in (:dominates, :equal)
end

pgeq(x::Node, y::Node) = pgeq(samples(x), samples(y))
wass(x::Node, y::Node) = wass(samples(x), samples(y))
margin(x::Node, y::Node; order::Symbol=:first) =
	margin(samples(_guard(x, order)), samples(_guard(y, order)); order)

# The lattice operations come back as sorted vectors; wrap them into nodes.
# Shuffled, because a sorted particle vector would correlate perversely with
# anything it later met — the same reason `trunc.jl` shuffles. The result is
# nobody's function, so it gets a fresh leaf and no closed form.
_node(v::Vector{Float64}) = gek(shuffle!(v))

lub(x::Node, y::Node) = _node(lub(samples(x), samples(y)))
glb(x::Node, y::Node) = _node(glb(samples(x), samples(y)))
envelope(xs::AbstractVector{Node}) = _node(envelope([samples(x) for x in xs]))
regret(xs::AbstractVector{Node}) = regret([samples(x) for x in xs])

for f in (:domgraph, :hasse, :domlevels, :undominated, :dominating, :margins)
	@eval $f(xs::AbstractVector{Node}; order::Symbol=:first) =
		$f([samples(_guard(x, order)) for x in xs]; order)
end

robust(xs::AbstractVector{Node}; gammas=0:0.5:4) =
	robust([samples(x) for x in xs]; gammas)

end # module
