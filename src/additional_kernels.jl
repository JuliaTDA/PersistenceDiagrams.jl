"""
    PersistenceScaleSpaceKernel(; sigma=1.0)

Persistence scale-space kernel of Reininghaus et al. (2015). `sigma` is the
positive heat diffusion time, not a Gaussian standard deviation. For points
`x` and `y` above the diagonal, the summand is
`(exp(-||x-y||²/(8sigma)) - exp(-||x-reflect(y)||²/(8sigma))) / (8π*sigma)`.

This is an unnormalized positive semidefinite kernel. Empty diagrams have zero
embedding; diagonal points contribute zero. Essential intervals are ignored,
as in the other diagram kernels. Evaluation costs O(length(left)*length(right)).

Reference: https://arxiv.org/abs/1412.6821.
"""
struct PersistenceScaleSpaceKernel <: AbstractPersistenceKernel
    sigma::Float64
    function PersistenceScaleSpaceKernel(; sigma=1.0)
        isfinite(sigma) && sigma > 0 || throw(ArgumentError("sigma must be finite and positive"))
        return new(Float64(sigma))
    end
end

(k::PersistenceScaleSpaceKernel)(left, right) = _scale_space_generic(k, left, right)

function _scale_space_generic(k, left, right)
    value = 0.0
    for x in left, y in right
        isfinite(x) && isfinite(y) || continue
        isfinite(birth(x)) && isfinite(birth(y)) && birth(x) <= death(x) && birth(y) <= death(y) ||
            throw(ArgumentError("intervals must have birth <= death"))
        a = ((birth(x) - birth(y))^2 + (death(x) - death(y))^2) / (8k.sigma)
        # The reflected squared distance differs by 2*persistence(x)*persistence(y).
        # expm1 preserves precision for points close to the diagonal.
        delta = persistence(x) * persistence(y) / (4k.sigma)
        value += exp(-a) * (-expm1(-delta))
    end
    return value / (8π * k.sigma)
end

function (k::PersistenceScaleSpaceKernel)(left::PersistenceDiagram, right::PersistenceDiagram)
    denominator = 8 * k.sigma
    normalization = 8π * k.sigma
    if min(length(left), length(right)) < 32 || !(0 < denominator < Inf) ||
            !isfinite(normalization)
        return _scale_space_generic(k, left, right)
    end

    l = _scale_space_points(left)
    r = left === right ? l : _scale_space_points(right)
    # The generic path also preserves validation when the other diagram
    # has no finite bars, and arithmetic for overflowing lifetimes.
    if isnothing(l) || isnothing(r)
        return _scale_space_generic(k, left, right)
    end
    (isempty(l) || isempty(r)) && return 0.0
    if inv(denominator) >= 746.0 && all(_scale_space_integer_point, l) &&
            (l === r || all(_scale_space_integer_point, r))
        return _scale_space_coincidences(l, r) / normalization
    end
    value = _scale_space_sum(l, r, denominator, 4 * k.sigma)
    return value / normalization
end

function _scale_space_points(diagram)
    points = NTuple{3,Float64}[]
    sizehint!(points, length(diagram))
    for bar in diagram
        isfinite(bar) || continue
        b, d = birth(bar), death(bar)
        lifetime = d - b
        isfinite(lifetime) && lifetime >= 0 || return nothing
        lifetime > 0 && push!(points, (b, d, lifetime))
    end
    return points
end

_scale_space_integer_point(p) = isinteger(p[1]) && isinteger(p[2])

function _scale_space_coincidences(left, right)
    # Any distinct integer coordinates differ by at least one. At this
    # scale they contribute zero, and the reflected part of every exact
    # coincidence is rounded away because each persistence is at least one.
    counts = Dict{Tuple{Float64,Float64},Int}()
    for (b, d, _) in right
        key = (b + 0.0, d + 0.0) # Canonicalize signed zeros for dictionary equality.
        counts[key] = get(counts, key, 0) + 1
    end
    matches = Int128(0)
    for (b, d, _) in left
        matches += get(counts, (b + 0.0, d + 0.0), 0)
    end
    # Sequential Float64 additions of one stop increasing at 2^53.
    return Float64(min(matches, Int64(1) << 53))
end

@inline function _scale_space_pair(x, y, denominator, reflection_denominator)
    a = ((x[1] - y[1])^2 + (x[2] - y[2])^2) / denominator
    delta = (x[3] * y[3]) / reflection_denominator
    return exp(-a) * (-expm1(-delta))
end

function _scale_space_sum(left, right, denominator, reflection_denominator)
    # Check the largest span first. If even that cannot skip a pair,
    # avoid sorting the coordinates and screening the row windows.
    bounds = ntuple(Val(2)) do axis
        lmin, lmax = extrema(p -> p[axis], left)
        rmin, rmax = extrema(p -> p[axis], right)
        min(lmin, rmin), max(rmax - lmin, lmax - rmin)
    end
    span = (bounds[1][2], bounds[2][2])
    axis = span[1] >= span[2] ? 1 : 2
    if span[axis]^2 / denominator >= 746.0
        order = sortperm(right; by=p -> p[axis])
        coordinates = [right[j][axis] for j in order]
        outside(a, b) = b > a && (b - a)^2 / denominator >= 746.0
        samples = 1:cld(length(left), 16):length(left)
        candidates = 0
        @inbounds for i in samples
            coordinate = left[i][axis]
            lo = searchsortedfirst(coordinates, coordinate; lt=outside)
            hi = searchsortedlast(coordinates, coordinate; lt=outside)
            candidates += hi - lo + 1
        end
        if 8candidates <= length(samples) * length(right)
            return _scale_space_window_sum(left, right, denominator, reflection_denominator,
                                           axis, order, coordinates, outside)
        end
    end
    if length(left) >= cld(16_384, length(right))
        origin = (bounds[1][1], bounds[2][1])
        grid_value = _scale_space_grid_sum(left, right, origin, span, denominator,
                                          reflection_denominator)
        isnothing(grid_value) || return grid_value
        if length(right) >= 32
            return _scale_space_batched_sum(left, right, denominator, reflection_denominator)
        end
    end
    value = 0.0
    @inbounds for x in left, y in right
        value += _scale_space_pair(x, y, denominator, reflection_denominator)
    end
    return value
end

function _scale_space_batched_sum(left, right, denominator, reflection_denominator)
    # Vectorize the independent arguments. Accumulate exp * expm1 in the
    # original order so the summation has the same rounding as the scalar
    # loop, including for very short bars.
    tile = min(64, length(right))
    distance_arguments = Vector{Float64}(undef, tile)
    reflection_arguments = similar(distance_arguments)
    value = 0.0
    @inbounds for (xb, xd, xp) in left
        for lo in 1:tile:length(right)
            count = min(tile, length(right) - lo + 1)
            @simd for i in 1:count
                yb, yd, yp = right[lo + i - 1]
                distance_arguments[i] = -((xb - yb)^2 + (xd - yd)^2) / denominator
                reflection_arguments[i] = -(xp * yp) / reflection_denominator
            end
            for i in 1:count
                value += exp(distance_arguments[i]) * (-expm1(reflection_arguments[i]))
            end
        end
    end
    return value
end

function _scale_space_grid_sum(left, right, origin, span, denominator, reflection_denominator)
    # Bound each table to roughly 1 MiB. Refine only to a dyadic scale,
    # so the encoded distances, products and their decoded values are exact.
    max_index = 1 << 17
    max_distance = span[1]^2 + span[2]^2
    max_product = maximum(last, left) * maximum(last, right)
    bound = max(max_distance, max_product)
    bound <= max_index || return nothing

    scale = 1
    for points in (left, right), point in points, coordinate in point
        while !isinteger(coordinate * scale)
            scale *= 2
            (scale <= 256 && bound * scale^2 <= max_index) || return nothing
        end
    end
    squared_scale = scale^2
    last_distance = Int(max_distance * squared_scale)
    last_product = Int(max_product * squared_scale)
    entries = last_distance + last_product + 2
    length(left) >= cld(8entries, length(right)) || return nothing

    gaussian = [exp(-(i / squared_scale) / denominator) for i in 0:last_distance]
    reflection = [-expm1(-(i / squared_scale) / reflection_denominator) for i in 0:last_product]
    l = _scale_space_grid_points(left, origin, scale)
    r = left === right ? l : _scale_space_grid_points(right, origin, scale)
    value = 0.0
    @inbounds for (xb, xd, xp) in l, (yb, yd, yp) in r
        squared_distance = (xb - yb)^2 + (xd - yd)^2
        value += gaussian[squared_distance + 1] * reflection[xp * yp + 1]
    end
    return value
end

function _scale_space_grid_points(points, (birth_origin, death_origin), scale)
    encoded = Vector{NTuple{3,Int}}(undef, length(points))
    @inbounds for i in eachindex(points)
        b, d, p = points[i]
        encoded[i] = (Int((b - birth_origin) * scale), Int((d - death_origin) * scale),
                      Int(p * scale))
    end
    return encoded
end

function _scale_space_window_sum(left, right, denominator, reflection_denominator,
                                 axis, order, coordinates, outside)
    indices = Vector{Int}(undef, length(right))
    value = 0.0
    @inbounds for x in left
        coordinate = x[axis]
        lo = searchsortedfirst(coordinates, coordinate; lt=outside)
        hi = searchsortedlast(coordinates, coordinate; lt=outside)
        # The omitted terms are exactly zero. Retain the summation order
        # of the remaining terms even when the diagram arrived shuffled.
        count = hi - lo + 1
        iszero(count) && continue
        copyto!(indices, 1, order, lo, count)
        selected = view(indices, 1:count)
        sort!(selected)
        for j in selected
            value += _scale_space_pair(x, right[j], denominator, reflection_denominator)
        end
    end
    return value
end

"""
    PersistenceWeightedGaussianKernel(; sigma=1.0, C=1.0, power=3.0,
                                       bandwidth=nothing, weight=nothing)

Persistence weighted Gaussian kernel (Kusano, Fukumizu and Hiraoka, 2016).
The default weight is `atan(C*persistence(x)^power)`, and `sigma` is the
Gaussian standard deviation. With `bandwidth=nothing`, return the RKHS inner
product `sum(weight(x)*weight(y)*exp(-||x-y||²/(2sigma²)))`.
With a positive `bandwidth`, return an outer Gaussian kernel of the squared
RKHS embedding distance. Both forms are positive semidefinite.

A custom `weight` must be callable on a `PersistenceInterval`, return a finite
real value and vanish on the diagonal. Stability guarantees from the paper
require its specified persistence-dependent weight and exponent assumptions;
an arbitrary custom weight does not inherit those guarantees. Essential
intervals are ignored. The linear kernel of an empty diagram is zero; the
outer Gaussian self-kernel is one, including for empty diagrams.

Reference: https://arxiv.org/abs/1601.01741.
"""
struct PersistenceWeightedGaussianKernel{W} <: AbstractPersistenceKernel
    sigma::Float64
    C::Float64
    power::Float64
    bandwidth::Union{Nothing,Float64}
    weight::W
    function PersistenceWeightedGaussianKernel(; sigma=1.0, C=1.0, power=3.0,
                                                bandwidth=nothing, weight=nothing)
        for (name, value) in ((:sigma, sigma), (:C, C), (:power, power))
            isfinite(value) && value > 0 ||
                throw(ArgumentError("$name must be finite and positive"))
        end
        isnothing(bandwidth) || (isfinite(bandwidth) && bandwidth > 0) ||
            throw(ArgumentError("bandwidth must be finite and positive"))
        return new{typeof(weight)}(Float64(sigma), Float64(C), Float64(power),
            isnothing(bandwidth) ? nothing : Float64(bandwidth), weight)
    end
end

function _pw_weight(k::PersistenceWeightedGaussianKernel, x)
    isfinite(birth(x)) && persistence(x) >= 0 ||
        throw(ArgumentError("intervals must have finite birth <= death"))
    w = isnothing(k.weight) ? atan(k.C * persistence(x)^k.power) : k.weight(x)
    w isa Real && isfinite(w) || throw(ArgumentError("weight must return a finite real value"))
    iszero(persistence(x)) && !iszero(w) &&
        throw(ArgumentError("weight must vanish on the diagonal"))
    return Float64(w)
end

function _pw_inner(k::PersistenceWeightedGaussianKernel, left, right)
    l = [(x, _pw_weight(k, x)) for x in left if isfinite(x)]
    r = [(y, _pw_weight(k, y)) for y in right if isfinite(y)]
    value = 0.0
    for (x, wx) in l, (y, wy) in r
        value += wx * wy * exp(-((birth(x) - birth(y))^2 +
                                (death(x) - death(y))^2) / (2k.sigma^2))
    end
    return value
end

function (k::PersistenceWeightedGaussianKernel)(left, right)
    cross = _pw_inner(k, left, right)
    isnothing(k.bandwidth) && return cross
    squared = max(0.0, _pw_inner(k, left, left) + _pw_inner(k, right, right) - 2cross)
    return exp(-squared / (2k.bandwidth^2))
end

function _pw_prepared_inner(left, right, denominator)
    value = 0.0
    for (xb, xd, wx) in left, (yb, yd, wy) in right
        value += wx * wy * exp(-((xb - yb)^2 + (xd - yd)^2) / denominator)
    end
    return value
end

function kernel_matrix(k::PersistenceWeightedGaussianKernel{Nothing}, diagrams;
        symmetric=true, threaded::Bool=false)
    diagrams = collect(diagrams)
    if length(diagrams) < 2 || !all(d -> d isa PersistenceDiagram, diagrams)
        return _kernel_matrix(k, diagrams, symmetric, threaded)
    end

    # Cache plain coordinates and weights without retaining interval metadata.
    points = [[(birth(x), death(x), _pw_weight(k, x)) for x in diagram if isfinite(x)]
              for diagram in diagrams]
    denominator = 2 * k.sigma^2
    bandwidth = k.bandwidth
    if isnothing(bandwidth)
        inner(left, right) = _pw_prepared_inner(left, right, denominator)
        return _kernel_matrix(inner, points, symmetric, threaded)
    end

    prepared = [(; points=p, self=_pw_prepared_inner(p, p, denominator)) for p in points]
    outer_denominator = 2 * bandwidth^2
    function outer(left, right)
        cross = left.points === right.points ? left.self :
            _pw_prepared_inner(left.points, right.points, denominator)
        squared = max(0.0, left.self + right.self - 2cross)
        return exp(-squared / outer_denominator)
    end
    return _kernel_matrix(outer, prepared, symmetric, threaded)
end
