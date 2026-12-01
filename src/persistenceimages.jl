struct DefaultWeightingFunction
    b::Float64
end
function (dwf::DefaultWeightingFunction)(_, y)
    if y ≤ 0
        return 0.0
    elseif 0 < y < dwf.b
        return y / dwf.b
    else
        return 1.0
    end
end

const inv2π = 1.0 / (2π)

struct Binormal
    sigma::Float64
end
function (bi::Binormal)(x, y)
    invsigma2 = 1 / abs2(bi.sigma)
    return inv2π * invsigma2 * exp(-(abs2(x) + abs2(y)) * 0.5 * invsigma2)
end

"""
    PersistenceImage

`PersistenceImage` provides a vectorization method for persistence diagrams. Each point in
the diagram is first transformed into `birth`, `persistence` coordinates. Then, it is
weighted by a weighting function and widened by a distribution (default: gaussian with σ=1).
Once all the points are transformed, their distributions are summed together and discretized
into an image.

The weighting ensures points near the diagonal have a small contribution. This ensures this
representation of the diagram is stable.

Once a `PersistenceImage` is constructed (see below), it can called like a function to
transform a diagram to an image.

Infinite intervals in the diagram are ignored.

# Constructors

    PersistenceImage(ylims, xlims; kwargs...)

Create an image ranging from `ylims[1]` to `ylims[2]` in the ``y`` direction and
equivalently for the ``x`` direction.

    PersistenceImage(diagrams; zero_start=true, margin=0.1, kwargs...)

Learn the ``x`` and ``y`` ranges from diagrams, ensuring all diagrams will fully fit in the
image. Limits are increased by the `margin`. If `zero_start` is true, set the minimum `y`
value to 0. If all intervals in diagrams have the same birth (e.g. in the zeroth dimension),
a single column image is produced.

## Keyword Arguments

* `size`: integer or tuple of two integers. Determines the size of the array containing the
  image. Defaults to 5.

* `distribution`: A function or callable object used to smear each interval in diagram.  Has
  to be callable with two `Float64`s as input and should return a `Float64`. Defaults to a
  normal distribution.

* `sigma`: The width of the normal distribution mentioned above. Only applicable when
  `distribution` is unset. Defaults to twice the size of each pixel.

* `weight`: A function or callable object used as the weighting function. Has to be callable
  with two `Float64`s as input and should return a `Float64`. Should equal 0.0 for x=0, but
  this is not enforced. Defaults to function that is zero at ``y=0``, and increases linearly
  to 1 until `slope_end` is reached.

* `slope_end`: the relative ``y`` value at which the default weight function stops
  increasing. Defaults to 1.0.

# Example

```jldoctest
julia> diag_1 = PersistenceDiagram([(0, 1), (0, 1.5), (1, 2)]);

julia> diag_2 = PersistenceDiagram([(1, 2), (1, 1.5)]);

julia> image = PersistenceImage([diag_1, diag_2])
5×5 PersistenceImage(
  distribution = TDAPersistenceDiagrams.Binormal(0.5499999999999999),
  weight = TDAPersistenceDiagrams.DefaultWeightingFunction(1.65),
)

julia> image(diag_1)
5×5 Matrix{Float64}:
 0.156707  0.164263  0.160452  0.149968  0.133353
 0.344223  0.355089  0.338991  0.308795  0.268592
 0.571181  0.577527  0.535069  0.47036   0.396099
 0.723147  0.714873  0.639138  0.536823  0.432264
 0.700791  0.677237  0.582904  0.46433   0.352962

```

# Reference

Adams, H., Emerson, T., Kirby, M., Neville, R., Peterson, C., Shipman, P., ... &
Ziegelmeier, L. (2017). Persistence images: A stable vector representation of persistent
homology. [The Journal of Machine Learning Research, 18(1), 218-252]
(http://www.jmlr.org/papers/volume18/16-337/16-337.pdf).
"""
struct PersistenceImage{X<:AbstractVector{Float64},Y<:AbstractVector{Float64},D,W}
    ys::Y
    xs::X
    distribution::D
    weight::W
end

function PersistenceImage(
    ys::AbstractArray{Float64},
    xs::AbstractArray{Float64};
    sigma=nothing,
    distribution=nothing,
    weight=nothing,
    slope_end=nothing,
)
    if !issorted(xs) || !issorted(ys)
        throw(ArgumentError("`xs` and `ys` must be increasing"))
    end
    if !isnothing(sigma) && !isnothing(distribution)
        throw(ArgumentError("`sigma` and `distribution` can't be set at the same time"))
    elseif !isnothing(sigma)
        if sigma > 0
            distribution = Binormal(sigma)
        else
            throw(ArgumentError("`sigma` must be positive"))
        end
    elseif !isnothing(distribution)
        distribution = distribution
    else
        w = max((last(ys) - first(ys)) / length(ys), (last(xs) - first(xs)) / length(xs))
        distribution = Binormal(2 * w)
    end
    if !isnothing(weight) && !isnothing(slope_end)
        throw(ArgumentError("`weight` and `slope_end` can't be set at the same time"))
    elseif !isnothing(weight)
        weight = weight
    elseif !isnothing(slope_end)
        if 0 < slope_end ≤ 1
            weight = DefaultWeightingFunction(slope_end * last(ys))
        else
            throw(ArgumentError("`0 < slope_end ≤ 1` does not hold"))
        end
    else
        weight = DefaultWeightingFunction(last(ys))
    end

    return PersistenceImage(ys, xs, distribution, weight)
end
function PersistenceImage(ylims::Tuple, xlims::Tuple; size=5, kwargs...)
    s = length(size) == 1 ? (size, size) : size
    ys = range(ylims[1], ylims[2]; length=s[1] + 1)
    xs = range(xlims[1], xlims[2]; length=s[2] + 1)

    return PersistenceImage(ys, xs; kwargs...)
end
function PersistenceImage(
    diagrams;
    zero_start=true,
    margin=0.1,
    size=5,
    sigma=nothing,
    distribution=nothing,
    kwargs...,
)
    if margin < 0
        throw(ArgumentError("`margin` must be non-negative"))
    end
    ysize, xsize = length(size) == 1 ? (size, size) : size

    finite = Iterators.filter(isfinite, Iterators.flatten(diagrams))
    # Generator used for Julia 1.0 compatibility.
    min_persistence, max_persistence = extrema(persistence(int) for int in finite)
    min_birth, max_birth = extrema(birth(int) for int in finite)
    if min_birth == max_birth
        xsize = 1
    end

    if zero_start
        min_persistence = 0.0
    end
    ywidth = max_persistence - min_persistence
    min_persistence = max(0.0, min_persistence - margin * ywidth)
    max_persistence = max_persistence + margin * ywidth

    xwidth = max_birth - min_birth
    min_birth = min_birth - margin * xwidth
    max_birth = max_birth + margin * xwidth

    ylims = (min_persistence, max_persistence)
    xlims = (min_birth, max_birth)

    return PersistenceImage(
        ylims, xlims; size=(ysize, xsize), sigma=sigma, distribution=distribution, kwargs...
    )
end

output_size(pi::PersistenceImage) = (length(pi.ys) - 1) * (length(pi.xs) - 1)

function Base.show(io::IO, pi::PersistenceImage)
    return print(io, "$(length(pi.ys) - 1)×$(length(pi.xs) - 1) PersistenceImage")
end
function Base.show(io::IO, ::MIME"text/plain", pi::PersistenceImage)
    println(io, pi, "(")
    println(io, "  distribution = ", pi.distribution, ",")
    println(io, "  weight = ", pi.weight, ",")
    return print(io, ")")
end

const _GaussianImageAxis = Union{Vector{Float64},Base.StepRangeLen{Float64},LinRange{Float64}}

function (pi::PersistenceImage)(diagram::PersistenceDiagram)
    n = length(pi.ys) - 1
    m = length(pi.xs) - 1
    # User-defined weights or axes can have side effects during evaluation.
    if pi.distribution isa Binormal && pi.weight isa DefaultWeightingFunction &&
            pi.xs isa _GaussianImageAxis && pi.ys isa _GaussianImageAxis
        inverse_variance = 1 / abs2(pi.distribution.sigma)
        if 0 < inverse_variance < Inf
            if n > 0 && m == 1 && isfinite(first(pi.xs)) && first(pi.xs) == last(pi.xs)
                return _binormal_column_image(pi, diagram, n, inverse_variance)
            elseif n >= 4 && m >= 4
                return _binormal_image(pi, diagram, n, m, inverse_variance)
            end
        end
    end
    result = zeros(n, m)
    distribution_buffer = zeros(n + 1, m + 1)

    @inbounds for interval in Iterators.filter(isfinite, diagram)
        b = birth(interval)
        p = persistence(interval)
        w = pi.weight(b, p)

        for j in 1:(m + 1), i in 1:(n + 1)
            x = pi.xs[j]
            y = pi.ys[i]
            distribution_buffer[i, j] = w * pi.distribution(x - b, y - p) * 0.25
        end

        _add_image_vertices!(result, distribution_buffer, 1:n, 1:m)
    end
    return result
end

function _add_image_vertices!(result, vertices, rows, columns)
    @inbounds for j in columns, i in rows
        result[i, j] += vertices[i, j] + vertices[i + 1, j] +
            vertices[i, j + 1] + vertices[i + 1, j + 1]
    end
    return nothing
end

# The pixel depends on both bounding vertices on each axis. A vertex with
# a one-coordinate exponent of at least 746 already rounds to zero.
function _image_pixel_window(squares, inverse_variance)
    possible(square) = square * 0.5 * inverse_variance < 746.0
    lo = findfirst(possible, squares)
    isnothing(lo) && return 1:0
    hi = findlast(possible, squares)
    return max(1, lo - 1):min(length(squares) - 1, hi)
end

# Find the vertices that may have a nonzero contribution on either side of the
# distance minimum. Include the adjacent pixel of each boundary vertex.
@inline function _image_gaussian_column_window(ys, p, inverse_variance)
    possible(y) = abs2(y - p) * 0.5 * inverse_variance < 746.0
    pivot = searchsortedfirst(ys, p)
    lo, hi = 1, pivot
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        if possible(ys[mid])
            hi = mid
        else
            lo = mid + 1
        end
    end
    first_pixel = max(1, lo - 1)
    lo, hi = pivot, length(ys) + 1
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        if possible(ys[mid])
            lo = mid + 1
        else
            hi = mid
        end
    end
    return first_pixel:min(length(ys) - 1, lo - 1)
end

@inline function _image_gaussian_vertex(squared_distance, weight, inverse_variance, normalization)
    exponent = -squared_distance * 0.5 * inverse_variance
    return weight * (normalization * exp(exponent)) * 0.25
end

function _binormal_column_image(pi, diagram, n, inverse_variance)
    result = zeros(n, 1)
    normalization = inv2π * inverse_variance
    x, ys = first(pi.xs), pi.ys
    use_windows = n >= 32 && last(ys) - first(ys) >= 2sqrt(1492 / inverse_variance) &&
        all(isfinite, ys) && issorted(ys)
    @inbounds for interval in Iterators.filter(isfinite, diagram)
        b, p = birth(interval), persistence(interval)
        w = pi.weight(b, p)
        x_squared = abs2(x - b)
        rows = use_windows && isfinite(p) ? _image_gaussian_column_window(ys, p, inverse_variance) : (1:n)
        isempty(rows) && continue
        lower = _image_gaussian_vertex(
            x_squared + abs2(ys[first(rows)] - p), w, inverse_variance, normalization)
        for i in rows
            upper = _image_gaussian_vertex(
                x_squared + abs2(ys[i + 1] - p), w, inverse_variance, normalization)
            # Both x vertices coincide. Retain the original order of the four terms.
            result[i] += lower + upper + lower + upper
            lower = upper
        end
    end
    return result
end

# Integer coordinates give integer squared distances. Each axis saturates at
# the underflow cutoff. The zero tail lets their sum index the table directly.
function _image_gaussian_lookup(pi, diagram, inverse_variance, normalization)
    limit = 1492 / inverse_variance
    n = length(diagram)
    if n < 512 || !(limit <= min(65535, 8n)) ||
            !(all(isinteger, pi.xs) && all(isinteger, pi.ys))
        return nothing
    end
    matches = 0
    @inbounds for i in 1:cld(n, 16):n
        interval = diagram[i]
        matches += isinteger(birth(interval)) && isinteger(persistence(interval))
    end
    matches >= 8 || return nothing
    cutoff = ceil(Int, limit)
    density = zeros(2cutoff + 1)
    @inbounds for i in 0:(cutoff - 1)
        density[i + 1] = normalization * exp(-Float64(i) * 0.5 * inverse_variance)
    end
    return (; density, cutoff=Float64(cutoff), row_offsets=Vector{Int}(undef, length(pi.ys)))
end

function _fill_gaussian_vertices!(vertices, xs, ys, rows, columns, w, inverse_variance,
                                  normalization, ::Nothing)
    @inbounds for j in first(columns):(last(columns) + 1), i in first(rows):(last(rows) + 1)
        exponent = -(xs[j] + ys[i]) * 0.5 * inverse_variance
        vertices[i, j] = w * (normalization * exp(exponent)) * 0.25
    end
    return nothing
end

function _fill_gaussian_vertices!(vertices, xs, ys, rows, columns, w, inverse_variance,
                                  normalization, lookup)
    vertex_rows = first(rows):(last(rows) + 1)
    vertex_columns = first(columns):(last(columns) + 1)
    @inbounds for i in vertex_rows
        lookup.row_offsets[i] = unsafe_trunc(Int, min(ys[i], lookup.cutoff))
    end
    @inbounds for j in vertex_columns
        x = unsafe_trunc(Int, min(xs[j], lookup.cutoff)) + 1
        @simd for i in vertex_rows
            vertices[i, j] = w * lookup.density[x + lookup.row_offsets[i]] * 0.25
        end
    end
    return nothing
end

function _binormal_image(pi, diagram, n, m, inverse_variance,
                         lookup=_image_gaussian_lookup(pi, diagram, inverse_variance, inv2π * inverse_variance))
    rows, columns = 1:n, 1:m
    result = zeros(n, m)
    vertices = Matrix{Float64}(undef, n + 1, m + 1)
    x_squares, y_squares = Vector{Float64}(undef, m + 1), Vector{Float64}(undef, n + 1)
    normalization = inv2π * inverse_variance
    largest_span = max(last(pi.xs) - first(pi.xs), last(pi.ys) - first(pi.ys))
    cutoff = sqrt(1492 / inverse_variance)
    use_windows = largest_span >= 2cutoff && all(isfinite, pi.xs) && all(isfinite, pi.ys)
    @inbounds for interval in Iterators.filter(isfinite, diagram)
        b, p = birth(interval), persistence(interval)
        w = pi.weight(b, p)
        for j in eachindex(x_squares)
            x_squares[j] = abs2(pi.xs[j] - b)
        end
        for i in eachindex(y_squares)
            y_squares[i] = abs2(pi.ys[i] - p)
        end
        r, c = rows, columns
        if use_windows && w isa Float64 && isfinite(w) && isfinite(b) && isfinite(p)
            r = _image_pixel_window(y_squares, inverse_variance)
            c = _image_pixel_window(x_squares, inverse_variance)
            (isempty(r) || isempty(c)) && continue
        end
        cache = lookup !== nothing && isinteger(b) && isinteger(p) ? lookup : nothing
        _fill_gaussian_vertices!(vertices, x_squares, y_squares, r, c, w, inverse_variance,
                                 normalization, cache)
        _add_image_vertices!(result, vertices, r, c)
    end
    return result
end
