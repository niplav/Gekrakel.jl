# Functions from a 2-D box to a distribution, in 3-D: quantile surfaces
# stacked over the plane like mountain ranges, as plotly.js widgets.
#
# The zero contour of the p-quantile surface is exactly the P(f > 0) = 1 - p
# contour, so drawing it on each surface puts the iso-probability lines of the
# sign on the mountains themselves; `quantsweep` moves p and the line with it.
#
# No Julia dependency. plotly.js (its gl3d partial bundle, surfaces only, 1.7
# MB rather than 4.6) is inlined from the file `ENV["GEKRAKEL_PLOTLY"]` names
# if there is one, else loaded from the CDN. A file:// `src` would not do:
# notebook pages are served over http and may not load local files.

const PLOTLY_CDN = "https://cdn.plot.ly/plotly-gl3d-2.35.2.min.js"
const _plotly_cache = Ref{Pair{String,String}}("" => "")

function _plotly_tag()
	p = get(ENV, "GEKRAKEL_PLOTLY", "")
	isfile(p) || return "<script src='$PLOTLY_CDN'></script>"
	first(_plotly_cache[]) == p || (_plotly_cache[] = p => read(p, String))
	# guarded, so a page with several widgets evaluates it once
	"<script>if (!window.Plotly) {\n" * last(_plotly_cache[]) * "\n}</script>"
end

# sweep.jl's diverging palette as plotly colourscales, darkest negative first
_scale(neg, mid, pos) = "[" * join(("[$((k - 1) / 8),'$c']" for (k, c) in
	enumerate((reverse(neg)..., mid, pos...))), ",") * "]"
const _DIVL = _scale(NEGL, MIDL, POSL)
const _DIVD = _scale(NEGD, MIDD, POSD)

# Symmetric log: linear within ±s, logarithmic outside, sign kept. A heavy
# right tail otherwise flattens everything near zero into one pale sheet, and
# near zero is where the decision is. `s` is the 10th percentile of |value|.
struct Symlog
	s::Float64
end
(t::Symlog)(v) = sign(v) * log10(1 + abs(v) / t.s)
Symlog(Q::Vector{<:AbstractMatrix}) =
	Symlog(max(quantile(abs.(reduce(vcat, vec.(Q))), 0.1), eps()))

# Ticks at 0, ±10ᵏ (in data units) inside [lo, hi], placed on the symlog scale.
# None inside ±s, where the scale is linear and they would pile up.
function _ticks(t::Symlog, lo, hi)
	vs = filter(v -> lo <= v <= hi && (v == 0 || abs(v) >= t.s),
		[0.0; [sg * 10.0^k for k in -3:12 for sg in (-1, 1)]])
	sort!(vs)
	"tickvals: $(_js(t.(vs))), ticktext: [" *
		join(("'" * _tick(v) * "'" for v in vs), ",") * "]"
end
_tick(v) = v == 0 ? "0" : (v < 0 ? "−" : "") *
	(abs(v) >= 1000 ? string(round(Int, abs(v) / 1000), "k") :
	 abs(v) >= 1 ? string(round(Int, abs(v))) : string(round(abs(v), sigdigits = 1)))

_js(v::Real) = isfinite(v) ? string(round(v, sigdigits = 4)) : "null"
_js(v::AbstractVector) = "[" * join(_js.(v), ",") * "]"
_js(M::AbstractMatrix) = "[" * join((_js(M[:, j]) for j in axes(M, 2)), ",") * "]"  # rows = y

# Q[k][i, j] = ps[k]-quantile of cell (i, j), from its sorted particles.
function _qgrid(ns::AbstractMatrix{Node}, ps)
	S = map(v -> sort(samples(v)), ns)
	N = length(first(S))
	[map(s -> s[clamp(round(Int, p * N), 1, N)], S) for p in ps]
end

"""
A plotly.js widget: shows as HTML in a notebook, as a one-line summary in the
REPL.
"""
struct Plot3D
	html::String
	desc::String
end
Base.show(io::IO, ::MIME"text/html", w::Plot3D) = print(io, w.html)
Base.show(io::IO, w::Plot3D) = print(io, w.desc)

# Everything both widgets share: the container, plotly, dark mode, the layout,
# the grey z = 0 plane, and a `surf(z, raw, name, opacity, showscale, color)`
# trace builder, where `color` is a P(>0) grid or null to colour by value.
function _widget(id, controls, script, xs, ys, xlab, ylab, zlab, t, zrange, lim)
	"""<div style='font-family:monospace;font-size:.85em'>$controls
	<div id='$id' style='width:100%;max-width:820px;height:560px'></div></div>
	$(_plotly_tag())
	<script>
	(function go() {
	if (!window.Plotly) return setTimeout(go, 50);
	const el = document.getElementById('$id');
	if (!el) return;
	const xs = $(_js(xs)), ys = $(_js(ys));
	const dark = matchMedia('(prefers-color-scheme: dark)').matches;
	const fg = dark ? '#ddd' : '#222', grid = dark ? '#555' : '#ccc';
	const scale = dark ? $_DIVD : $_DIVL;
	const ax = t => ({title: t, color: fg, gridcolor: grid, zerolinecolor: grid});
	const layout = {
		scene: {xaxis: ax('$xlab'), yaxis: ax('$ylab'),
			zaxis: Object.assign(ax('$zlab'), {range: $(_js(collect(zrange))),
				$(_ticks(t, -Inf, Inf))}),
			aspectratio: {x: 1.2, y: 1.2, z: 0.8},
			camera: {eye: {x: 1.6, y: -1.6, z: 0.9}}},
		margin: {l: 0, r: 0, t: 10, b: 0}, uirevision: 'keep',
		paper_bgcolor: 'rgba(0,0,0,0)', font: {family: 'monospace', color: fg},
		legend: {x: 0, y: 1}};
	const zero = {type: 'surface', name: 'zero', showlegend: true, showscale: false,
		x: [xs[0], xs[xs.length - 1]], y: [ys[0], ys[ys.length - 1]],
		z: [[0, 0], [0, 0]], hoverinfo: 'skip',
		colorscale: [[0, '#888'], [1, '#888']], opacity: 0.25};
	function surf(z, raw, name, op, show, color) {
		const tr = {type: 'surface', name: name, showlegend: true, x: xs, y: ys,
			z: z, customdata: raw, colorscale: scale, opacity: op, showscale: show,
			cmin: color ? 0 : $(-lim), cmax: color ? 1 : $lim,
			colorbar: color ? {title: 'P(>0)', len: .6} :
				{title: '$zlab', len: .6, $(_ticks(t, -Inf, Inf))},
			hovertemplate: name + ' %{customdata:.3s}<br>$xlab %{x:.3g}, ' +
				'$ylab %{y:.3g}<extra></extra>',
			contours: {z: {show: true, start: 0, end: 0, size: 1, color: fg, width: 4}}};
		if (color) tr.surfacecolor = color;
		return tr;
	}
	$script
	})();
	</script>"""
end

_cells(f, xr, yr, n) = begin
	xr[1] < xr[2] && yr[1] < yr[2] || error("need lo < hi on both axes")
	xs = collect(range(float(xr[1]), float(xr[2]), length = n[1]))
	ys = collect(range(float(yr[1]), float(yr[2]), length = n[2]))
	ns = [gek(f(x, y)) for x in xs, y in ys]
	_coupled(ns)
	ns, xs, ys
end

_wid() = "gk3d" * string(rand(UInt32); base = 36)
_pct(p) = "q" * string(round(Int, 100p))

"""
	mountains(f, (xlo,xhi), (ylo,yhi); n=(40,40), ps=(.05,.25,.5,.75,.95),
		color=:value, xlab, ylab, zlab)
	mountains(g::Sweep; ...)

The `ps`-quantile surfaces of `f(x, y)` stacked over the plane, coloured on
the diverging scale (red below zero, blue above), with z = 0 as a grey plane
and each surface's zero contour drawn on it. The median is opaque, the outer
quantiles fade. `color = :pgt0` colours every surface by P(f > 0) in that
cell instead: height says how much, hue how sure.

z is symlog; hover shows raw values. Drag to rotate, scroll to zoom, click the
legend to hide a surface. A `Sweep` is drawn from its own cells, without
evaluating `f` again.
"""
function mountains(f, xr::Tuple{Real,Real}, yr::Tuple{Real,Real};
		n::Tuple{Int,Int} = (40, 40), xlab::AbstractString = "x",
		ylab::AbstractString = "y", kw...)
	ns, xs, ys = _cells(f, xr, yr, n)
	_mountains(ns, xs, ys; xlab, ylab, kw...)
end
mountains(g::Sweep; kw...) =
	_mountains(g.nodes, g.xs, g.ys; xlab = g.xlab, ylab = g.ylab, kw...)

function _mountains(ns, xs, ys; ps = (0.05, 0.25, 0.5, 0.75, 0.95),
		color::Symbol = :value, xlab = "x", ylab = "y", zlab = "value")
	color in (:value, :pgt0) || error("color must be :value or :pgt0")
	Q = _qgrid(ns, ps)
	t = Symlog(Q)
	Z = [t.(q) for q in Q]
	lim = maximum(maximum(abs, z) for z in Z)
	mid = argmin(abs.(collect(ps) .- 0.5))
	P = color === :pgt0 ? _js(map(v -> 1 - cdf(v, 0), ns)) : "null"
	op(k) = k == mid ? 1 : round(0.25 + 0.3 * (1 - abs(ps[k] - 0.5) / 0.5), digits = 2)
	traces = join(("surf($(_js(Z[k])), $(_js(Q[k])), '$(_pct(ps[k]))', $(op(k)), " *
		"$(k == mid), P)" for k in eachindex(ps)), ",\n")
	script = """
	const P = $P;
	Plotly.newPlot(el, [$traces, zero], layout);"""
	zr = (minimum(minimum, Z), maximum(maximum, Z))
	html = _widget(_wid(), "", script, xs, ys, xlab, ylab, zlab, t, zr, lim)
	Plot3D(html, string("mountains ", length(xs), "×", length(ys), ", ",
		join(_pct.(ps), " "), color === :pgt0 ? ", coloured by P(>0)" : ""))
end

"""
	quantsweep(f, (xlo,xhi), (ylo,yhi); n=(40,40), ps=0.02:0.02:0.98,
		trail=5, xlab, ylab, zlab)
	quantsweep(g::Sweep; ...)

One quantile surface at a time, p on a slider (▶ plays it), the previous
`trail` levels behind it as fading ghosts. The zero contour on the p-quantile
surface is the P(f > 0) = 1 - p line, so moving the slider sweeps that line
across the plane. Same symlog z, colours and interaction as
[`mountains`](@ref).

The widget carries every level, `length(ps) · n₁ · n₂` numbers twice over: the
defaults make ~1 MB of HTML.
"""
function quantsweep(f, xr::Tuple{Real,Real}, yr::Tuple{Real,Real};
		n::Tuple{Int,Int} = (40, 40), xlab::AbstractString = "x",
		ylab::AbstractString = "y", kw...)
	ns, xs, ys = _cells(f, xr, yr, n)
	_quantsweep(ns, xs, ys; xlab, ylab, kw...)
end
quantsweep(g::Sweep; kw...) =
	_quantsweep(g.nodes, g.xs, g.ys; xlab = g.xlab, ylab = g.ylab, kw...)

function _quantsweep(ns, xs, ys; ps = 0.02:0.02:0.98, trail::Int = 5,
		xlab = "x", ylab = "y", zlab = "value")
	Q = _qgrid(ns, ps)
	t = Symlog(Q)
	Z = [t.(q) for q in Q]
	lim = maximum(maximum(abs, z) for z in Z)
	id = _wid()
	controls = """<div style='display:flex;gap:1em;align-items:center'>
	<button id='$(id)b'>▶</button>
	<input id='$(id)s' type='range' min='0' max='$(length(ps) - 1)'
		value='$(length(ps) ÷ 2)' style='flex:1'>
	<span id='$(id)l'></span></div>"""
	script = """
	const ps = $(_js(collect(ps)));
	const Q = [$(join(_js.(Q), ","))], Z = [$(join(_js.(Z), ","))];
	const s = document.getElementById('$(id)s'), l = document.getElementById('$(id)l'),
		b = document.getElementById('$(id)b');
	const q = k => 'q' + Math.round(100 * ps[k]);
	function draw() {
		const k = +s.value, tr = [];
		for (let i = $trail; i >= 1; i--)
			if (k - i >= 0) tr.push(Object.assign(
				surf(Z[k - i], Q[k - i], q(k - i), 0.5 * (1 - i / ($trail + 1)), false, null),
				{showlegend: false}));
		tr.push(surf(Z[k], Q[k], q(k), 1, true, null), zero);
		l.textContent = 'p = ' + ps[k].toFixed(2) + '   zero line: P(>0) = ' +
			(1 - ps[k]).toFixed(2);
		Plotly.react(el, tr, layout);
	}
	let timer = null;
	b.onclick = () => {
		if (timer) { clearInterval(timer); timer = null; b.textContent = '▶'; return; }
		b.textContent = '⏸';
		timer = setInterval(() => { s.value = (+s.value + 1) % ps.length; draw(); }, 180);
	};
	s.oninput = draw;
	draw();"""
	zr = (minimum(minimum, Z), maximum(maximum, Z))
	html = _widget(id, controls, script, xs, ys, xlab, ylab, zlab, t, zr, lim)
	Plot3D(html, string("quantsweep ", length(xs), "×", length(ys), ", ",
		length(ps), " levels ", _pct(first(ps)), "…", _pct(last(ps))))
end
