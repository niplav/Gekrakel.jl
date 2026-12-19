# TODO

## Visualising functions ℝ² → distribution

Motivating case: `value(h, d)` in `~/proj/site/code/meditation/retreat.jl`, net dollars of a practice period of *h* hr/day for *d* days. `sweep` currently draws one heatmap of one summary per cell.

### The object is a random field, not a field of distributions

Every cell is built from the same leaves, so particle *i* of `f(x, y)` and particle *i* of `f(x′, y′)` are the same possible world: what `sweep` holds is a distribution over functions ℝ² → ℝ, not merely ℝ² → Dist. Any per-cell picture (heatmap, density grid, glyphs) shows only the marginals and discards the coupling, and the coupling is what answers "is cell A better than cell B?" — `pgeq`, not a comparison of two marginals. Items 3 and 5 below are the only ones that use it.

### The P(>0) map is a sufficient summary for sign

P(f > 0) ≥ p exactly when the (1−p)-quantile of f is ≥ 0. So the level sets of a P(f > 0) heatmap *are* the zero-crossings of every quantile: the 0.9 contour bounds where even the 10th percentile is positive, the 0.5 contour is where the median crosses zero. For "where is it worth doing" this loses nothing; it loses magnitudes and tails.

### 1. Contours on `sweep`

`levels = [0.1, 0.5, 0.9]` draws iso-lines of the statistic (marching squares on the cell grid), labelled. With `stat = x -> 1 - cdf(x, 0)` these are the zero-lines of the 90th, 50th and 10th percentiles: nested regions reading "possibly / probably / robustly worth it". Probably the single most useful addition.

### 2. A `mid` keyword on `sweep`

The diverging scale is symmetric about zero, so the README's own suggestion `stat = x -> 1 - cdf(x, 0)` paints every cell blue, a 20% option included. `mid = 0.5` should centre the scale there; the workaround in retreat.jl is `stat = x -> 1 - cdf(x, 0) - 0.5` with an apologetic label.

### 3. Pairwise map against a reference

`sweep(f, xr, yr; ref = r)` with cell value `pgeq(f(x, y), r)`: the probability, *under the shared coupling*, that this cell beats the reference option (e.g. "do nothing", or "the retreat I already booked"). Uses the coupling, which no marginal view can. Natural midpoint ½, so it needs item 2.

### 4. Faceted fan charts

`distfns(f, ys, xr)`: one small `distfn` per fixed y, sharing the x-axis and the value axis, stacked as small multiples. Continuous along the axis that varies most, keeps magnitudes and tails. Expressible today by calling `distfn` in a loop; the work is shared axes and compact layout.

### 5. Hypothetical outcome plots

Hullman, Resnick & Adar (2015), "Hypothetical Outcome Plots Outperform Error Bars and Violin Plots for Inferences about Reliability of Variable Ordering", PLOS ONE. Animate particle *i* of the whole surface frame by frame: each frame is one coherent possible world, so the correlation between cells becomes visible, which is exactly what per-cell views drop. SVG `<animate>` or a slider in Pluto; ~20–50 frames is enough.

### 6. Value-suppressing uncertainty palette

Correll, Moritz & Heer (2018), "Value-Suppressing Uncertainty Palettes", CHI. Bivariate colour: hue for the value (median), with the palette tree collapsing toward grey as uncertainty (e.g. IQR) grows, so uncertain cells cannot be read as confidently extreme. A heatmap mode, `stat2 = iqr`.

### 7. Density grids, with a shared or symlog axis

`svgdens` clips each density to its own 0.5–99.5% range, so a table of densities (as in retreat.jl's `p_grid`) has a different x-axis per cell. Fine for shapes, bad for comparison. Wanted: `svgdens(x; lims = (lo, hi))` so a grid can share an axis, and a symlog option for quantities spanning orders of magnitude. Without it, net-value densities in retreat.jl were all spikes at the left edge (right tail ~$9M) and had to be replaced by text.

## Coupling an outside marginal to existing leaves

A distribution from outside (a market via PredictionPlatforms.jl, a paper's fit) arrives independent of every leaf in the model. When it should move with one, say an AI-capabilities date with the TAI date, the marginal has to be kept but the joint changed. `~/proj/shared/world.jl` does this by hand in `enlightener`: a Gaussian copula on the driver's mid-ranks, with Φ and Φ⁻¹ taken from an exact `normal(0, 1)`. That is general and belongs here as `couple(d, driver; ρ)`; Spearman correlations of ρ ∈ {0, 0.5, 1} and an exactly preserved marginal are the obvious tests.

## Small fixes

- With heavy-tailed outputs nearly every cell is FOSD-undominated (232 of 256 in retreat.jl), so the frontier rings mark almost everything. Possibly warn, or report the count and skip the rings, when more than ~half the cells are undominated.
