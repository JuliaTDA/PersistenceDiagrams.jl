# Positive (semi-)definite kernels on persistence diagrams. These turn diagrams into inputs
# for kernel-based machine learning (SVMs, kernel PCA, Gaussian processes, ...), matching the
# functionality offered by GUDHI's `representations` module.

"""
    AbstractPersistenceKernel

Supertype for kernels between persistence diagrams. A kernel `k` is callable as
`k(left, right)` and returns a `Float64` similarity score between the persistence diagrams
`left` and `right`.

# See also

* [`SlicedWassersteinKernel`](@ref)
* [`PersistenceFisherKernel`](@ref)
* [`kernel_matrix`](@ref)
"""
abstract type AbstractPersistenceKernel end

"""
    SlicedWassersteinKernel(; slices=50, bandwidth=1.0)

The sliced Wasserstein kernel between persistence diagrams. It is defined as

```math
k(X, Y) = \\exp\\left(-\\frac{SW(X, Y)}{2\\,\\sigma^2}\\right),
```

where ``SW`` is the (approximate) sliced Wasserstein distance computed with the given number
of `slices` (see [`SlicedWasserstein`](@ref)) and ``\\sigma`` is the `bandwidth`. The
projection logic is shared with [`SlicedWasserstein`](@ref); this kernel only exponentiates
the resulting distance.

!!! note
    Carrière, Cuturi, & Oudot (2017) prove that this kernel is positive semi-definite, so it
    is a valid kernel for support vector machines and other kernel methods.

The kernel value lies in ``(0, 1]``: it equals `1` exactly when the diagrams coincide (the
distance is zero) and decreases towards `0` as the diagrams grow further apart. A smaller
`bandwidth` makes the kernel decay faster, sharpening the distinction between diagrams.

Infinite intervals are ignored, inheriting the behaviour of [`SlicedWasserstein`](@ref).

# Usage

* `SlicedWassersteinKernel(; slices=50, bandwidth=1.0)(left, right)`: compute the sliced
  Wasserstein kernel value between persistence diagrams `left` and `right`.

# Example

```jldoctest
julia> left = PersistenceDiagram([(1.0, 2.0), (5.0, 8.0)]);

julia> right = PersistenceDiagram([(1.0, 2.0), (3.0, 4.0), (5.0, 10.0)]);

julia> SlicedWassersteinKernel()(left, left)
1.0

julia> round(SlicedWassersteinKernel()(left, right); digits=4)
0.338

```

# See also

* [`SlicedWasserstein`](@ref): the underlying distance.
* [`kernel_matrix`](@ref): build the Gram matrix over a collection of diagrams.

# Reference

Carrière, M., Cuturi, M., & Oudot, S. (2017). Sliced Wasserstein kernel for persistence
diagrams. In *Proceedings of the 34th International Conference on Machine Learning (ICML)*,
PMLR 70:664-673. [arXiv:1706.03358](https://arxiv.org/abs/1706.03358).
"""
struct SlicedWassersteinKernel <: AbstractPersistenceKernel
    distance::SlicedWasserstein
    bandwidth::Float64

    function SlicedWassersteinKernel(; slices=50, bandwidth=1.0)
        if bandwidth ≤ 0
            throw(ArgumentError("`bandwidth` must be positive"))
        end
        # `SlicedWasserstein` validates `slices ≥ 1`.
        return new(SlicedWasserstein(; slices=slices), Float64(bandwidth))
    end
end

function (k::SlicedWassersteinKernel)(left, right)
    sw = k.distance(left, right)
    return exp(-sw / (2 * k.bandwidth^2))
end

# Gaussian density (unnormalised, the normalisation cancels because the smoothed measures are
# rescaled to sum to one over the support set) of `x` centred at `μ` with standard deviation
# `σ`, where `x` and `μ` are `(birth, death)` points.
function _gaussian(bx, dx, bμ, dμ, σ)
    return exp(-((bx - bμ)^2 + (dx - dμ)^2) / (2 * σ^2))
end

# Evaluate the normalised, Gaussian-smoothed measure of the diagram `points` (a vector of
# `(birth, death)` tuples) on the support set `support`, returning a probability vector that
# sums to one. An empty diagram has no mass, which the caller handles separately.
function _smoothed_measure(points, support, σ)
    ρ = Vector{Float64}(undef, length(support))
    for (i, (bx, dx)) in enumerate(support)
        s = 0.0
        for (bμ, dμ) in points
            s += _gaussian(bx, dx, bμ, dμ, σ)
        end
        ρ[i] = s
    end
    return _normalize_measure!(ρ)
end

function _normalize_measure!(measure)
    total = sum(measure)
    if total > 0
        measure ./= total
    end
    return measure
end

@inline function _fisher_gaussian(x, y, denominator)
    return exp(-((x[1] - y[1])^2 + (x[2] - y[2])^2) / denominator)
end

# Evaluate a symmetric Gaussian pair once. In every density sum, earlier
# rows contribute the lower indices before this row adds the upper indices.
function _fisher_triangle(support, split, denominator)
    n = length(support)
    left = zeros(n)
    right = zeros(n)
    @inbounds for i in 1:split
        x = support[i]
        same_side = left[i] + _fisher_gaussian(x, x, denominator)
        for j in (i + 1):split
            value = _fisher_gaussian(x, support[j], denominator)
            same_side += value
            left[j] += value
        end
        left[i] = same_side
        other_side = 0.0
        for j in (split + 1):n
            value = _fisher_gaussian(x, support[j], denominator)
            other_side += value
            left[j] += value
        end
        right[i] = other_side
    end
    @inbounds for i in (split + 1):n
        x = support[i]
        same_side = right[i] + _fisher_gaussian(x, x, denominator)
        for j in (i + 1):n
            value = _fisher_gaussian(x, support[j], denominator)
            same_side += value
            right[j] += value
        end
        right[i] = same_side
    end
    return left, right
end

function _fisher_unique_support(support)
    point_type = eltype(support)
    ids = Vector{Int}(undef, length(support))
    points = point_type[]
    indices = Dict{point_type,Int}()
    @inbounds for i in eachindex(support)
        point = support[i]
        id = get(indices, point, 0)
        if iszero(id)
            push!(points, point)
            id = length(points)
            indices[point] = id
        end
        ids[i] = id
    end
    return points, ids
end

# Reuse Gaussian values at repeated coordinates, then sum and expand the
# densities in the original order. This retains the rounding of each sum.
function _fisher_repeated(points, ids, split, denominator)
    left = Vector{Float64}(undef, length(points))
    right = similar(left)
    gaussians = similar(left)
    @inbounds for i in eachindex(points)
        for j in eachindex(points)
            gaussians[j] = _fisher_gaussian(points[i], points[j], denominator)
        end
        a, b = 0.0, 0.0
        for j in 1:split
            a += gaussians[ids[j]]
        end
        for j in (split + 1):length(ids)
            b += gaussians[ids[j]]
        end
        left[i], right[i] = a, b
    end
    return left[ids], right[ids]
end

function _fisher_sparse_windows(coordinates, outside)
    n = length(coordinates)
    samples = 1:cld(n, 16):n
    neighbors = 0
    @inbounds for i in samples
        coordinate = coordinates[i]
        lo = searchsortedfirst(coordinates, coordinate; lt=outside)
        hi = searchsortedlast(coordinates, coordinate; lt=outside)
        neighbors += hi - lo + 1
    end
    return 3neighbors <= n * length(samples)
end

# A squared distance divided by the denominator of at least 746 evaluates
# to zero in Float64 exp. Use the actual first-coordinate difference as a
# lower bound to narrow the search, then traverse results in original order.
function _fisher_local(support, split, denominator, axis)
    n = length(support)
    order = sortperm(support; by=point -> point[axis])
    coordinates = [support[j][axis] for j in order]
    outside(a, b) = b > a && (b - a)^2 / denominator >= 746.0
    # One far-out point can inflate the span while most pairs remain close.
    # Check sampled window occupancy before choosing the sparse traversal.
    _fisher_sparse_windows(coordinates, outside) ||
        return _fisher_triangle(support, split, denominator)
    values = Vector{Float64}(undef, n)
    active = zeros(UInt64, cld(n, 64))
    left = similar(values)
    right = similar(values)
    @inbounds for i in eachindex(support)
        x = support[i]
        coordinate = x[axis]
        lo = searchsortedfirst(coordinates, coordinate; lt=outside)
        hi = searchsortedlast(coordinates, coordinate; lt=outside)
        fill!(active, 0)
        for j in lo:hi
            original = order[j]
            value = _fisher_gaussian(x, support[original], denominator)
            if !iszero(value)
                values[original] = value
                active[((original - 1) >>> 6) + 1] |= UInt64(1) << ((original - 1) & 63)
            end
        end
        a, b = 0.0, 0.0
        for block in eachindex(active)
            mask = active[block]
            while !iszero(mask)
                original = 64(block - 1) + trailing_zeros(mask) + 1
                if original <= split
                    a += values[original]
                else
                    b += values[original]
                end
                mask &= mask - 1
            end
        end
        left[i], right[i] = a, b
    end
    return left, right
end

function _fisher_measures(aug_l, aug_r, support, sigma)
    denominator = 2 * sigma^2
    if eltype(support) !== NTuple{2,Float64} || length(support) < 256 ||
            !(0 < denominator < Inf) || !all(x -> isfinite(x[1]) && isfinite(x[2]), support)
        return _smoothed_measure(aug_l, support, sigma), _smoothed_measure(aug_r, support, sigma)
    end
    split = length(aug_l)
    points, ids = _fisher_unique_support(support)
    left, right = if length(points) <= 3length(support) ÷ 4
        _fisher_repeated(points, ids, split, denominator)
    else
        lo_b, hi_b = extrema(first, support)
        lo_d, hi_d = extrema(last, support)
        birth_span, death_span = hi_b - lo_b, hi_d - lo_d
        span = max(birth_span, death_span)
        cutoff = sqrt(746.0 * denominator)
        if span >= 8cutoff
            axis = birth_span >= death_span ? 1 : 2
            _fisher_local(support, split, denominator, axis)
        else
            _fisher_triangle(support, split, denominator)
        end
    end
    return _normalize_measure!(left), _normalize_measure!(right)
end

# Diagonal projection of `(b, d)`: the closest point on the diagonal, i.e. the midlife point.
_diagonal_projection((b, d)) = ((b + d) / 2, (b + d) / 2)

"""
    PersistenceFisherKernel(; bandwidth=1.0, sigma=1.0)

The persistence Fisher kernel between persistence diagrams. It is defined as

```math
k(X, Y) = \\exp\\left(-\\frac{d_{FIM}(X, Y)}{t}\\right),
```

where ``t`` is the kernel temperature (the `bandwidth` keyword) and ``d_{FIM}`` is the Fisher
information metric distance between the diagrams.

Each diagram is augmented with the diagonal projections of the *other* diagram's points and
represented as a normalised measure obtained by placing an isotropic Gaussian of standard
deviation ``\\sigma`` (the `sigma` keyword) at every point and rescaling to sum to one over
the shared support set. Writing ``\\rho_X`` and ``\\rho_Y`` for these two probability
vectors, the Fisher information metric distance is

```math
d_{FIM}(X, Y) = \\arccos\\left(\\sum_i \\sqrt{\\rho_{X,i}\\,\\rho_{Y,i}}\\right).
```

The inner product is clamped to ``[0, 1]`` before taking ``\\arccos`` to avoid domain errors
caused by floating-point round-off (the value can otherwise slightly exceed `1` for nearly
identical diagrams).

# Parameters

* `sigma`: the standard deviation ``\\sigma`` of the Gaussians used to smooth the diagrams
  into measures. Larger values blur the diagrams more.
* `bandwidth`: the temperature ``t`` in the exponential. Smaller values make the kernel decay
  faster as the Fisher distance grows.

The kernel value lies in ``(0, 1]`` and equals `1` exactly when the two augmented measures
coincide (in particular, `k(X, X) == 1`).

# Edge cases

* Two empty diagrams have no points to augment, so ``d_{FIM} = 0`` and `k = 1`.
* An empty diagram against a non-empty one is handled by the augmentation: the empty diagram
  contributes only the diagonal projections of the other diagram's points, so both measures
  are well defined and non-empty.

# Usage

* `PersistenceFisherKernel(; bandwidth=1.0, sigma=1.0)(left, right)`: compute the persistence
  Fisher kernel value between persistence diagrams `left` and `right`.

# Example

```jldoctest
julia> left = PersistenceDiagram([(0.0, 1.0)]);

julia> PersistenceFisherKernel()(left, left)
1.0

julia> right = PersistenceDiagram([(0.0, 1.0), (2.0, 5.0)]);

julia> 0 < PersistenceFisherKernel()(left, right) < 1
true

```

# See also

* [`SlicedWassersteinKernel`](@ref): another kernel on persistence diagrams.
* [`kernel_matrix`](@ref): build the Gram matrix over a collection of diagrams.

# Reference

Le, T., & Yamada, M. (2018). Persistence Fisher kernel: A Riemannian manifold kernel for
persistence diagrams. In *Advances in Neural Information Processing Systems (NeurIPS)* 31.
[arXiv:1802.03569](https://arxiv.org/abs/1802.03569).
"""
struct PersistenceFisherKernel <: AbstractPersistenceKernel
    bandwidth::Float64
    sigma::Float64

    function PersistenceFisherKernel(; bandwidth=1.0, sigma=1.0)
        if bandwidth ≤ 0
            throw(ArgumentError("`bandwidth` must be positive"))
        end
        if sigma ≤ 0
            throw(ArgumentError("`sigma` must be positive"))
        end
        return new(Float64(bandwidth), Float64(sigma))
    end
end

function (k::PersistenceFisherKernel)(left, right)
    # Infinite intervals are ignored, consistent with the vectorization methods and the
    # sliced Wasserstein distance.
    pts_l = [(birth(int), death(int)) for int in left if isfinite(int)]
    pts_r = [(birth(int), death(int)) for int in right if isfinite(int)]

    if isempty(pts_l) && isempty(pts_r)
        # Both measures are empty (zero mass everywhere); d_FIM = 0 by convention.
        return 1.0
    end

    # Standard augmentation: each diagram also carries the diagonal projections of the other
    # diagram's points, so both measures are supported on a common, non-empty set.
    diag_l = [_diagonal_projection(p) for p in pts_l]
    diag_r = [_diagonal_projection(p) for p in pts_r]

    aug_l = vcat(pts_l, diag_r)
    aug_r = vcat(pts_r, diag_l)

    support = vcat(aug_l, aug_r)

    ρ_l, ρ_r = _fisher_measures(aug_l, aug_r, support, k.sigma)

    inner = 0.0
    for i in eachindex(ρ_l)
        inner += sqrt(ρ_l[i] * ρ_r[i])
    end
    inner = clamp(inner, 0.0, 1.0)
    d_fim = acos(inner)

    return exp(-d_fim / k.bandwidth)
end

"""
    kernel_matrix(k, diagrams; symmetric=true, threaded=false)

Compute the Gram (kernel) matrix of the kernel `k` over a collection of persistence
`diagrams`. Entry `(i, j)` is `k(diagrams[i], diagrams[j])`.

When `symmetric=true` (the default), the kernel is assumed symmetric -- as both
[`SlicedWassersteinKernel`](@ref) and [`PersistenceFisherKernel`](@ref) are -- so only the
upper triangle is evaluated (halving the work) and the result is returned as a
`LinearAlgebra.Symmetric` matrix, ready to be passed to kernel methods. With
`symmetric=false`, every entry is computed independently and a plain `Matrix{Float64}` is
returned. With `threaded=true`, the kernel must support concurrent calls. Each
entry uses the same arithmetic as a serial call.

For `SlicedWassersteinKernel`, sorted diagram and diagonal projections are
cached when their combined Float64 payload fits `projection_cache_bytes`
(default 32 MiB). Set this limit to zero to use pairwise projection and sorting.

For `PersistenceWeightedGaussianKernel` with the default weight, coordinates
and weights are prepared once per diagram. With a bandwidth, the squared
embedding norms are also computed once per diagram.

# Example

```jldoctest
julia> diagrams = [
           PersistenceDiagram([(1.0, 2.0)]),
           PersistenceDiagram([(1.0, 2.0), (3.0, 4.0)]),
           PersistenceDiagram([(0.0, 5.0)]),
       ];

julia> G = kernel_matrix(SlicedWassersteinKernel(), diagrams; threaded=true);

julia> size(G)
(3, 3)

julia> all(G[i, i] == 1 for i in 1:3)
true

julia> G == G'
true

```

# See also

* [`SlicedWassersteinKernel`](@ref)
* [`PersistenceFisherKernel`](@ref)
"""
function kernel_matrix(k::AbstractPersistenceKernel, diagrams; symmetric=true, threaded::Bool=false)
    return _kernel_matrix(k, collect(diagrams), symmetric, threaded)
end

function kernel_matrix(k::SlicedWassersteinKernel, diagrams; symmetric=true,
        threaded::Bool=false, projection_cache_bytes::Integer=32 * 2^20)
    projection_cache_bytes >= 0 ||
        throw(ArgumentError("projection_cache_bytes must be nonnegative"))
    diagrams = collect(diagrams)
    if length(diagrams) < 2 || iszero(projection_cache_bytes) ||
            !all(d -> d isa PersistenceDiagram, diagrams)
        return _kernel_matrix(k, diagrams, symmetric, threaded)
    end

    slices = k.distance.slices
    capacity = projection_cache_bytes ÷ (2 * sizeof(Float64)) ÷ slices
    remaining = capacity
    for diagram in diagrams
        finite_count = count(isfinite, diagram)
        finite_count > remaining && return _kernel_matrix(k, diagrams, symmetric, threaded)
        remaining -= finite_count
    end
    remaining == capacity && return _kernel_matrix(k, diagrams, symmetric, threaded)
    directions = map(0:(slices - 1)) do i
        angle = _slice_angle(i, slices)
        (cos(angle), sin(angle))
    end
    projections = [_sorted_projections(diagram, directions) for diagram in diagrams]
    return _kernel_matrix(_ProjectedSWKernel(k.bandwidth), projections, symmetric, threaded)
end

function _kernel_matrix(k, diagrams, symmetric, threaded)
    n = length(diagrams)
    G = Matrix{Float64}(undef, n, n)
    if threaded && Threads.nthreads() > 1 && n > 1
        # Arrange short and long triangular columns next to each other so that
        # contiguous batches have similar amounts of work.
        Threads.@threads for job in 1:n
            j = if !symmetric
                job
            elseif isodd(job)
                (job + 1) ÷ 2
            else
                n - job ÷ 2 + 1
            end
            _kernel_column!(G, k, diagrams, j, symmetric)
        end
    else
        for j in 1:n
            _kernel_column!(G, k, diagrams, j, symmetric)
        end
    end
    return symmetric ? Symmetric(G) : G
end

function _kernel_column!(G, k, diagrams, j, symmetric)
    last_row = symmetric ? j : length(diagrams)
    @inbounds for i in 1:last_row
        G[i, j] = k(diagrams[i], diagrams[j])
        if symmetric && i != j
            G[j, i] = G[i, j]
        end
    end
    return nothing
end

struct _SortedSWProjections
    points::Matrix{Float64}
    diagonal::Matrix{Float64}
end

function _sorted_projections(diagram, directions)
    finite = filter(isfinite, diagram)
    points = Matrix{Float64}(undef, length(finite), length(directions))
    diagonal = similar(points)
    for (j, (cosθ, sinθ)) in enumerate(directions)
        for (i, interval) in enumerate(finite)
            points[i, j] = _project_point(interval, cosθ, sinθ)
            diagonal[i, j] = _project_diagonal(interval, cosθ, sinθ)
        end
        sort!(view(points, :, j))
        sort!(view(diagonal, :, j))
    end
    return _SortedSWProjections(points, diagonal)
end

struct _ProjectedSWKernel
    bandwidth::Float64
end

@inline function _next_projection(a, b, i, j, slice)
    @inbounds if j > size(b, 1) || (i <= size(a, 1) && !isless(b[j, slice], a[i, slice]))
        return a[i, slice], i + 1, j
    else
        return b[j, slice], i, j + 1
    end
end

function (k::_ProjectedSWKernel)(left::_SortedSWProjections, right::_SortedSWProjections)
    total = 0.0
    for slice in axes(left.points, 2)
        a = b = c = d = 1
        distance = 0.0
        for _ in 1:(size(left.points, 1) + size(right.points, 1))
            x, a, b = _next_projection(left.points, right.diagonal, a, b, slice)
            y, c, d = _next_projection(right.points, left.diagonal, c, d, slice)
            distance += abs(x - y)
        end
        total += distance
    end
    return exp(-(total / size(left.points, 2)) / (2 * k.bandwidth^2))
end

include("additional_kernels.jl")
