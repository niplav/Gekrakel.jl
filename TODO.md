# TODO

## Coupling an outside marginal to existing leaves

A distribution from outside (a market via PredictionPlatforms.jl, a paper's fit) arrives independent of every leaf in the model. When it should move with one, say an AI-capabilities date with the TAI date, the marginal has to be kept but the joint changed. `~/proj/shared/world.jl` does this by hand in `enlightener`: a Gaussian copula on the driver's mid-ranks, with Φ and Φ⁻¹ taken from an exact `normal(0, 1)`. That is general and belongs here as `couple(d, driver; ρ)`; Spearman correlations of ρ ∈ {0, 0.5, 1} and an exactly preserved marginal are the obvious tests.
