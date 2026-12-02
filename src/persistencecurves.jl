"""
    PersistenceCurve

Persistence curves offer a general way to transform a persistence diagram into a vector of
numbers.

This is done by first splitting the time domain into buckets. Then the intervals contained
in the bucket are collected and transformed by applying `fun` to each of them. The result is
then summarized with the `stat` function. If an interval is only parially contained in a
bucket, it is counted partially.

Once a `PersistenceCurve` is constructed (see below), it can be called to convert a
persistence diagram to a vector of floats.

# Constructors

* `PersistenceCurve(fun, stat, start, stop; length=10, integrate=true, normalize=false)`:
  `length` buckets with the first strating on `t_start` and the last ending on `t_end`.
* `PersistenceCurve(fun, stat, diagrams; length=10, integreate=true, normalize=false)`:
  learn the `start` and `stop` parameters from a collection of persistence diagrams.

## Arguments

* `length`: the length of the output. Defaults to 10.
* `fun`: the function applied to each interval. Must have the following signature.
  `fun(::AbstractPersistenceInterval, ::PersistenceDiagram, time)::T`
* `stat`: the summary function applied the results of `fun`. Must have the following
  signature. `stat(::Vector{T})::Float64`
* `normalize`: if set to `true`, normalize the result. Does not work for time-dependent
  `fun`s. Defaults to `false`. Normalization is performed by dividing all values by
  `stat(fun.(diag))`.
* `integrate`: if set to `true`, the amount of overlap between an interval and a bucket is
  considered. This prevents missing very small bars, but does not work correctly for curves
  with time-dependent `fun`s where `stat` is a selection function (such as landscapes). If
  set to `false`, the curve is simply sampled at midpoints of buckets. Defaults to `true`.

# Call

    (::PersistenceCurve)(diagram; normalize, integrate)

Transforms a diagram. `normalize` and `integrate` override defaults set in constructor.

# Example

```jldoctest
julia> diagram = PersistenceDiagram([(0, 1), (0.5, 1), (0.5, 0.6), (1, 1.5), (0.5, Inf)]);

julia> curve = BettiCurve(0, 2, length = 4)
PersistenceCurve(always_one, sum, 0.0, 2.0; length=4, normalize=false, integrate=true)

julia> curve(diagram)
4-element Vector{Float64}:
 1.0
 3.2
 2.0
 1.0
```

# See Also

The following are equivalent to `PersistenceCurve` with appropriately selected `fun` and
`stat` arguments.

* [`BettiCurve`](@ref)
* [`Landscape`](@ref)
* [`Silhuette`](@ref)
* [`Life`](@ref)
* [`Midlife`](@ref)
* [`LifeEntropy`](@ref)
* [`MidlifeEntropy`](@ref)
* [`PDThresholding`](@ref)

More options listed in Table 1 on page 9 of reference.

# Reference

Chung, Y. M., & Lawson, A. (2019). Persistence curves: A canonical framework for summarizing
persistence diagrams. [arXiv preprint arXiv:1904.07768](https://arxiv.org/abs/1904.07768).
"""
struct PersistenceCurve{F,S}
    fun::F
    stat::S
    integrate::Bool
    normalize::Bool
    start::Float64
    stop::Float64
    step::Base.TwicePrecision{Float64}
    length::Int

    function PersistenceCurve(
        fun, stat, start, stop; length=10, integrate=true, normalize=false
    )
        step = range(start, stop; length=length + 1).step
        return new{typeof(fun),typeof(stat)}(
            fun, stat, integrate, normalize, start, stop, step, length
        )
    end
end

function PersistenceCurve(fun, stat, diagrams; length=10, integrate=true, normalize=false)
    t_min = minimum(birth(int) for int in Iterators.flatten(diagrams))
    t_max = maximum(death(int) for int in Iterators.flatten(diagrams) if isfinite(int))

    if any(!isfinite, Iterators.flatten(diagrams))
        # Infinite interval could be born after all others die.
        max_birth = maximum(birth(int) for int in Iterators.flatten(diagrams))
        t_max = max(max_birth, t_max)
        # Add additional bucket for infinite intervals.
        t_max += (t_max - t_min) / (length - 1)
    end

    return PersistenceCurve(
        fun, stat, t_min, t_max; length=length, integrate=integrate, normalize=normalize
    )
end

output_size(curve::PersistenceCurve) = curve.length

_nameof(f::Function) = nameof(f)
_nameof(::T) where {T} = nameof(T)

function Base.show(io::IO, curve::PersistenceCurve)
    fname = _nameof(curve.fun)
    sname = _nameof(curve.stat)
    length = curve.length
    normalize = curve.normalize
    integrate = curve.integrate
    return print(
        io,
        "PersistenceCurve(",
        join((fname, sname, string(curve.start), string(curve.stop)), ", "),
        "; length=$length, normalize=$normalize, integrate=$integrate)",
    )
end

"""
    _time_at(curve, i)

Get the time at index `i`.
"""
function _time_at(curve, i)
    0 < i ≤ curve.length || throw(BoundsError(curve, i))
    return Float64(curve.start + i * curve.step - curve.step / 2)
end

"""
    _value_at!(buffer, diagram, fun, stat, time)

Collect contributions to curve from all intervals in `buffer` and `stat` them.
"""
function _value_at!(buffer, diagram, fun, stat, time)
    empty!(buffer)
    for interval in diagram
        if birth(interval) ≤ time < death(interval)
            val = fun(interval, diagram, time)
            if isfinite(val)
                push!(buffer, val)
            else
                _warn_nonfinite_curve_value()
            end
        end
    end
    if isempty(buffer)
        return 0.0
    else
        return stat(buffer)
    end
end

_warn_nonfinite_curve_value() = @warn "Skipping infinite intervals" maxlog = 1

function (curve::PersistenceCurve)(diagram)
    result = curve.integrate ? _integrate(curve, diagram) : _sample(curve, diagram)
    if curve.normalize
        norm = curve.stat([curve.fun(int, diagram, nothing) for int in diagram])
        return result ./ norm
    else
        return result
    end
end

function _sample(curve, diagram)
    buff = Float64[]
    return map(1:(curve.length)) do i
        _value_at!(buff, diagram, curve.fun, curve.stat, _time_at(curve, i))
    end
end

function _integrate(curve, diagram)
    ts = unique!(sort!(collect(Iterators.flatten(diagram)); rev=true))
    buffer = Float64[]
    return _integrate_values(curve, ts) do time
        _value_at!(buffer, diagram, curve.fun, curve.stat, time)
    end
end

function _integrate_values(value_at::F, curve, ts) where {F}
    # Integrate short intervals as well by splitting bins at every event.
    pushfirst!(ts, Inf)
    lo_exact = curve.start
    hi_exact = curve.start + curve.step
    return map(1:(curve.length)) do i
        lo, hi = Float64(lo_exact), Float64(hi_exact)
        t1, t2 = lo, min(hi, last(ts))
        δ = (t2 - t1) / (hi - lo)
        result = value_at((t1 + t2) / 2) * δ
        while !isempty(ts) && last(ts) < Float64(hi)
            t1 = pop!(ts)
            t2 = min(last(ts), Float64(hi))
            δ = (t2 - t1) / (hi - lo)
            result += value_at((t1 + t2) / 2) * δ
        end
        lo_exact += curve.step
        hi_exact += curve.step
        return result
    end
end

"""
    BettiCurve

Betti curves count the Betti numbers at each time step. Unlike most vectorization methods,
they support infinite intervals.

    fun(_, _, _) = 1.0
    stat = sum

# See also

* [`PersistenceCurve`](@ref)

"""
function BettiCurve(args...; kwargs...)
    return PersistenceCurve(always_one, sum, args...; kwargs...)
end
always_one(_...) = 1.0

const _BettiCurve = PersistenceCurve{typeof(always_one),typeof(sum)}

@inline function _curve_grid_index(grid, endpoint, scale)
    endpoint <= first(grid) && return 1
    n = length(grid)
    endpoint > last(grid) && return n + 1
    if isfinite(scale) && scale > 0.0
        # Estimate the bin, then check both real grid boundaries. Rounding
        # can create repeated grid values or move an endpoint into a neighbor.
        i = 1 + trunc(Int, clamp((endpoint - first(grid)) * scale, 0.0, n - 1))
        @inbounds begin
            if grid[i] < endpoint
                i += 1
                grid[i] >= endpoint && return i
            elseif i == 1 || grid[i - 1] < endpoint
                return i
            end
        end
    end
    return searchsortedfirst(grid, endpoint; lt=<)
end

function _sample(curve::_BettiCurve, diagram::PersistenceDiagram)
    if length(diagram) < 64 || curve.length < 32
        return invoke(_sample, Tuple{Any,Any}, curve, diagram)
    end
    grid = [_time_at(curve, i) for i in 1:curve.length]
    if any(isnan, grid) || !issorted(grid; lt=<)
        return invoke(_sample, Tuple{Any,Any}, curve, diagram)
    end

    # An interval contributes to consecutive samples from its first included
    # birth up to its first excluded death. Compare the actual grid values.
    delta = zeros(Float64, curve.length + 1)
    scale = (length(grid) - 1) / (last(grid) - first(grid))
    @inbounds for interval in diagram
        b, d = birth(interval), death(interval)
        b < d || continue
        delta[_curve_grid_index(grid, b, scale)] += 1
        delta[_curve_grid_index(grid, d, scale)] -= 1
    end
    pop!(delta)
    return cumsum!(delta, delta)
end

mutable struct _BettiCounts
    births::Vector{Float64}
    deaths::Vector{Float64}
    started::Int
    ended::Int
    previous::Float64
end

function (counts::_BettiCounts)(time)
    isnan(time) && return 0.0
    starts, stops = counts.births, counts.deaths
    b, d = counts.started, counts.ended
    if time < counts.previous
        # The first integration bin can revisit breakpoints before its start.
        b = searchsortedlast(starts, time; lt=<)
        d = searchsortedlast(stops, time; lt=<)
    else
        @inbounds while b < length(starts) && starts[b + 1] <= time
            b += 1
        end
        @inbounds while d < length(stops) && stops[d + 1] <= time
            d += 1
        end
    end
    counts.started, counts.ended, counts.previous = b, d, time
    return Float64(b - d)
end

function _integrate(curve::_BettiCurve, diagram::PersistenceDiagram)
    n = length(diagram)
    n < 16 && return invoke(_integrate, Tuple{Any,Any}, curve, diagram)
    events = Vector{Float64}(undef, 2n)
    starts, stops = Float64[], Float64[]
    sizehint!(starts, n)
    sizehint!(stops, n)
    @inbounds for (i, interval) in enumerate(diagram)
        b, d = birth(interval), death(interval)
        events[2i - 1], events[2i] = b, d
        if b < d
            push!(starts, b)
            push!(stops, d)
        end
    end
    counts = _BettiCounts(sort!(starts), sort!(stops), 0, 0, -Inf)
    ts = unique!(sort!(events; rev=true))
    return _integrate_values(counts, curve, ts)
end

"""
    Life

The life curve.

    fun((b, d), _, _) = d - b
    stat = sum

# See also

* [`PersistenceCurve`](@ref)

# Reference

Chung, Y. M., & Lawson, A. (2019). Persistence curves: A canonical framework for summarizing
persistence diagrams. [arXiv preprint arXiv:1904.07768](https://arxiv.org/abs/1904.07768).
"""
function Life(args...; kwargs...)
    return PersistenceCurve(life, sum, args...; kwargs...)
end
life((b, d), _, _) = d - b

"""
    Midlife

The midlife curve.

    fun((b, d), _, _) = (b + d) / 2
    stat = sum

# See also

* [`PersistenceCurve`](@ref)

# Reference

Chung, Y. M., & Lawson, A. (2019). Persistence curves: A canonical framework for summarizing
persistence diagrams. [arXiv preprint arXiv:1904.07768](https://arxiv.org/abs/1904.07768).
"""
function Midlife(args...; kwargs...)
    return PersistenceCurve(midlife, sum, args...; kwargs...)
end
midlife((b, d), _, _) = (b + d) / 2

"""
    LifeEntropy

The life entropy curve.

    fun((b, d), diag, _) = begin
        x = (d - b) / sum(d - b for (b, d) in diag)
        -x * log2(x)
    end
    stat = sum

# See also

* [`PersistenceCurve`](@ref)

# Reference

Atienza, N., González-Díaz, R., & Soriano-Trigueros, M. (2018). On the stability of
persistent entropy and new summary functions for TDA. [arXiv preprint
arXiv:1803.08304](https://arxiv.org/abs/1803.08304).
"""
function LifeEntropy(args...; kwargs...)
    return PersistenceCurve(life_entropy, sum, args...; kwargs...)
end
function life_entropy((b, d), diag, _)
    x = (d - b) / sum(d - b for (b, d) in diag)
    return x == 0 ? 0.0 : -x * log2(x)
end

"""
    persistence_entropy(diagram)

Compute the (scalar) persistent entropy of a persistence diagram.

Unlike [`LifeEntropy`](@ref), which produces a *curve* (a vector summarizing the entropy
contribution at each time step), this returns a single number: the Shannon entropy of the
distribution of (normalized) persistences. With persistences ``p_i = d_i - b_i`` over the
finite intervals and ``L = \\sum_i p_i``, it is defined as

```math
E(D) = -\\sum_i \\frac{p_i}{L} \\log\\left(\\frac{p_i}{L}\\right).
```

The natural logarithm is used, so two equal intervals give ``\\log 2``. This is the scalar
feature exposed by GUDHI and giotto-tda.

# Edge cases

* An empty diagram returns `0.0` by convention.
* A single (finite) interval returns `0.0`.
* Infinite intervals are skipped, consistent with the other vectorization methods (see
  [`PersistenceCurve`](@ref)). A diagram containing only infinite intervals therefore returns
  `0.0`.

# Example

```jldoctest
julia> diagram = PersistenceDiagram([(0.0, 1.0), (2.0, 3.0)]);

julia> persistence_entropy(diagram) ≈ log(2)
true

julia> persistence_entropy(PersistenceDiagram([(0.0, 5.0)]))
0.0

julia> persistence_entropy(PersistenceDiagram(PersistenceInterval[]))
0.0
```

# See also

* [`LifeEntropy`](@ref): the curve (vectorized) version of persistent entropy.

# Reference

Atienza, N., González-Díaz, R., & Soriano-Trigueros, M. (2018). On the stability of
persistent entropy and new summary functions for TDA. [arXiv preprint
arXiv:1803.08304](https://arxiv.org/abs/1803.08304).
"""
function persistence_entropy(diagram)
    total = 0.0
    for int in diagram
        isfinite(int) || continue
        total += persistence(int)
    end
    total == 0 && return 0.0

    entropy = 0.0
    for int in diagram
        isfinite(int) || continue
        x = persistence(int) / total
        x == 0 && continue
        entropy -= x * log(x)
    end
    return entropy
end

"""
    MidlifeEntropy

The midlife entropy curve.

    fun((b, d), diag, _) = begin
        x = (b + d) / sum(b + d for (d, b) in diag)
        -x * log2(x)
    end
    stat = sum

# See also

* [`PersistenceCurve`](@ref)

# Reference

Chung, Y. M., & Lawson, A. (2019). Persistence curves: A canonical framework for summarizing
persistence diagrams. [arXiv preprint arXiv:1904.07768](https://arxiv.org/abs/1904.07768).
"""
function MidlifeEntropy(args...; kwargs...)
    return PersistenceCurve(midlife_entropy, sum, args...; kwargs...)
end
function midlife_entropy((b, d), diag, _)
    x = (d + b) / sum((d + b) for (d, b) in diag)
    return x == 0 ? 0.0 : -x * log2(x)
end

"""
    PDThresholding

The persistence diagram thresholding function.

    fun((b, d), _, t) = (d - t) * (t - b)
    stat = mean

# See also

* [`PersistenceCurve`](@ref)

# Reference

Chung, Y. M., & Day, S. (2018). Topological fidelity and image thresholding: A persistent
homology approach. Journal of Mathematical Imaging and Vision, 60(7), 1167-1179.
"""
function PDThresholding(args...; length=10, integrate=true)
    return PersistenceCurve(thresholding, mean, args...; length=length, integrate=integrate)
end
thresholding((b, d), _, t) = (d - t) * (t - b)

"""
    Landscape(k, args...)

The `k`-th persistence landscape.

    fun((b, d), _, t) = max(min(t - b, d - t), 0)
    stat = get(sort(values, rev=true), k, 0.0)

# See also

* [`PersistenceCurve`](@ref)
* [`Landscapes`](@ref)

# Reference

Bubenik, P. (2015). Statistical topological data analysis using persistence landscapes. [The
Journal of Machine Learning Research, 16(1),
77-102](http://www.jmlr.org/papers/volume16/bubenik15a/bubenik15a.pdf).
"""
function Landscape(k, args...; length=10)
    if k < 1
        throw(ArgumentError("`k` must be positive"))
    end
    return PersistenceCurve(
        landscape, k_max(k), args...; length=length, integrate=false, normalize=false
    )
end
landscape((b, d), _, t) = max(min(t - b, d - t), 0)
struct k_max
    k::Int
end
(m::k_max)(values) = get(sort(values; rev=true), m.k, 0.0)

"""
    Landscapes(n, args...)

The first `n` persistence landscapes.

    fun((b, d), _, t) = max(min(t - b, d - t), 0)
    stat = get(sort(values, rev=true), k, 0.0)

Returns a matrix where each column is a landscape. With one landscape, returns a vector.

# See also

* [`PersistenceCurve`](@ref)
* [`Landscape`](@ref)

# Reference

Bubenik, P. (2015). Statistical topological data analysis using persistence landscapes. [The
Journal of Machine Learning Research, 16(1),
77-102](http://www.jmlr.org/papers/volume16/bubenik15a/bubenik15a.pdf).
"""
struct Landscapes
    landscapes::Vector{PersistenceCurve{typeof(landscape),k_max}}

    function Landscapes(n::Int, args...; kwargs...)
        if n < 1
            throw(ArgumentError("`n` must be positive"))
        end
        landscapes = map(1:n) do i
            Landscape(i, args...; kwargs...)
        end
        return new(landscapes)
    end
end

output_size(l::Landscapes) = output_size(l.landscapes[1]) * length(l.landscapes)

function Base.show(io::IO, ls::Landscapes)
    l = first(ls.landscapes)
    return print(
        io,
        "Landscapes(",
        join((length(ls.landscapes), string(l.start), string(l.stop)), ", "),
        "; length=$(l.length))",
    )
end

function (ls::Landscapes)(diagram)
    length(ls.landscapes) == 1 && return only(ls.landscapes)(diagram)
    return mapreduce(l -> l(diagram), hcat, ls.landscapes)
end

function (ls::Landscapes)(diagram::PersistenceDiagram)
    n = length(ls.landscapes)
    if n < 2 || n > 32 || length(diagram) < 64
        return invoke(ls, Tuple{Any}, diagram)
    end
    curve = first(ls.landscapes)
    # The landscapes vector can be edited. Only share a grid and ranking
    # for the same consecutive ranks with the same sampling parameters.
    shared = all(enumerate(ls.landscapes)) do (k, layer)
        return layer.stat.k == k && !layer.integrate && !layer.normalize &&
            layer.length == curve.length && layer.start === curve.start && layer.step === curve.step
    end
    (!shared || curve.length < 1) && return invoke(ls, Tuple{Any}, diagram)
    grid = [_time_at(curve, i) for i in 1:curve.length]
    if any(isnan, grid) || !issorted(grid; lt=<)
        return invoke(ls, Tuple{Any}, diagram)
    end
    scale = (length(grid) - 1) / (last(grid) - first(grid))
    result = zeros(curve.length, n)
    @inbounds for interval in diagram
        b, d = birth(interval), death(interval)
        b < d || continue
        lo = _curve_grid_index(grid, b, scale)
        hi = _curve_grid_index(grid, d, scale)
        # Only the samples inside this interval can have a nonzero height.
        for i in lo:(hi - 1)
            t = grid[i]
            height = max(min(t - b, d - t), 0.0)
            if !isfinite(height)
                _warn_nonfinite_curve_value()
                continue
            end
            height > result[i, n] || continue
            k = n
            while k > 1 && height > result[i, k - 1]
                result[i, k] = result[i, k - 1]
                k -= 1
            end
            result[i, k] = height
        end
    end
    return result
end

"""
    Silhuette

The sum of persistence landscapes for all values of `k`.

    fun((b, d), _, t) = max(min(t - b, d - t), 0)
    stat = sum

# See also

* [`PersistenceCurve`](@ref)
* [`Landscape`](@ref)
* [`Landscapes`](@ref)
"""
function Silhuette(args...; length=10, integrate=true)
    return PersistenceCurve(landscape, sum, args...; length=length, integrate=integrate)
end
