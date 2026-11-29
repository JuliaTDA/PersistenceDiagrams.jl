abstract type MatchingDistance end

"""
    weight(::MatchingDistance, left, right)
    weight(::Matching)

Get the weight of the matching between persistence diagrams `left` and `right`.

# See also

* [`matching`](@ref)
* [`Bottleneck`](@ref)
* [`Wasserstein`](@ref)
"""
weight(dist::MatchingDistance, left, right) = dist(left, right; matching=false)
"""
    matching(::MatchingDistance, left, right)
    matching(::Matching)

Get the matching between persistence diagrams `left` and `right`.

# See also

* [`weight`](@ref)
* [`Bottleneck`](@ref)
* [`Wasserstein`](@ref)
"""
matching(dist::MatchingDistance, left, right) = dist(left, right; matching=true)

"""
    Matching

A matching between two persistence diagrams.

# Methods

* [`weight(::Matching)`](@ref)
* [`matching(::Matching)`](@ref)
"""
struct Matching
    left::PersistenceDiagram
    right::PersistenceDiagram
    weight::Float64
    matching::Vector{Pair{Int,Int}}
    bottleneck::Bool
end

weight(match::Matching) = match.weight

Base.length(match::Matching) = length(match.matching)
Base.isempty(match::Matching) = isempty(match.matching)

function _distance(int1, int2, q=Inf)
    diff_birth = abs(birth(int1) - birth(int2))
    if isfinite(int1) && isfinite(int2)
        diff_death = abs(death(int1) - death(int2))
    elseif !isfinite(int1) && !isfinite(int2)
        diff_death = 0.0
    else
        diff_death = Inf
    end
    if q === Inf
        return max(diff_birth, diff_death)
    else
        return (diff_birth^q + diff_death^q)^(1 / q)
    end
end

function _distances(left, right, q=Inf)
    dists = zeros(length(right), length(left))
    for j in eachindex(left), i in eachindex(right)
        dists[i, j] = _distance(left[j], right[i], q)
    end
    return dists
end

function matching(match::Matching; bottleneck=match.bottleneck)
    result = Pair{PersistenceInterval,PersistenceInterval}[]
    n = length(match.left)
    m = length(match.right)
    for (i, j) in match.matching
        if i ≤ n && j ≤ m
            push!(result, match.left[i] => match.right[j])
        elseif i ≤ n
            # left is matched to diagonal
            l = match.left[i]
            push!(result, l => _diagonal_interval(l))
        elseif j ≤ m
            # right is matched to diagonal
            r = match.right[j]
            push!(result, _diagonal_interval(r) => r)
        end
    end
    sort!(result)

    if !bottleneck
        return result
    else
        return filter!(m -> _distance(m...) == match.weight, result)
    end
end

function Base.summary(io::IO, match::Matching)
    b = match.bottleneck ? "Bottleneck " : ""
    return print(io, "$(b)Matching with weight $(match.weight)")
end
function Base.show(io::IO, match::Matching)
    return Base.summary(io, match)
end
function Base.show(io::IO, ::MIME"text/plain", match::Matching)
    print(io, match)
    if length(match) > 0
        print(io, ":")
        pairs = matching(match)
        for p in pairs
            print(io, "\n ", p)
        end
    end
end

_diagonal_interval((b, d)) = PersistenceInterval((b + d) / 2, (b + d) / 2)

"""
    _adjacency_matrix(left::PersistenceDiagram, right::PersistenceDiagram, power)

Get the adjacency matrix of the matching between `left` and `right`. Edge weights are equal
to distances between intervals raised to the power of `power`. Distances between diagonal
points and values that should not be matched with them are set to `Inf`. The same
holds for distances between finite and infinite intervals.

For `length(left) == n` and `length(right) == m`, it returns a ``(n m) × (m n)`` matrix.

# Example

```jldoctest
julia> left = PersistenceDiagram([(0.0, 1.0), (3.0, 4.5)]);

julia> right = PersistenceDiagram([(0.0, 1.0), (4.0, 5.0), (4.0, 7.0)]);

julia> TDAPersistenceDiagrams._adjacency_matrix(left, right)
5×5 Matrix{Float64}:
  0.0   3.5    0.5  Inf   Inf
  4.0   1.0   Inf    0.5  Inf
  6.0   2.5   Inf   Inf    1.5
  0.5  Inf     0.0   0.0   0.0
 Inf    0.75   0.0   0.0   0.0
```
"""
function _adjacency_matrix(left, right, power=1, q=Inf)
    n = length(left)
    m = length(right)
    adj = fill(Inf, n + m, m + n)

    dists = _distances(left, right, q)
    adj[axes(dists)...] .= dists

    for i in 1:n
        adj[i + m, i] = _distance(left[i], _diagonal_interval(left[i]), q)
    end
    for j in 1:m
        adj[j, j + n] = _distance(right[j], _diagonal_interval(right[j]), q)
    end
    adj[(m + 1):(m + n), (n + 1):(n + m)] .= 0.0

    if power ≠ 1
        adj .^= power
    end
    return adj
end

"""
    BottleneckGraph

Representation of the bipartite graph used for computing bottleneck distance via the
Hopcroft-Karp algorithm. In all the following functions, `left` and `right` refer to the
vertex sets of the graph. The graph has `n + m` vertices in each set corresponding to the
numbers of points in the diagrams plus the diagonals.

# Fields

* `adj::Matrix{Float64}`: the adjacency matrix.
* `match_left::Vector{Int}`: matches of left vertices.
* `match_right::Vector{Int}`: matches of right vertices.
* `edges::Vector{Float64}`: edge lengths, unique and sorted.
* `n::Int`: number of intervals in left diagram.
* `m::Int`: number of intervals in right diagram.
"""
struct BottleneckGraph
    adj::Matrix{Float64}

    match_left::Vector{Int}
    match_right::Vector{Int}

    edges::Vector{Float64}

    n_vertices::Int
end

function BottleneckGraph(left::PersistenceDiagram, right::PersistenceDiagram)
    n = length(left)
    m = length(right)
    adj = _adjacency_matrix(left, right)

    edges = filter!(isfinite, sort!(unique!(copy(vec(adj)))))

    return BottleneckGraph(adj, fill(0, n + m), fill(0, m + n), edges, n + m)
end

function _left_neighbors!(buff, graph::BottleneckGraph, vertices, ε, pred)
    empty!(buff)
    for l in vertices
        for r in axes(graph.adj, 1)
            graph.adj[r, l] ≤ ε && pred(r) && push!(buff, r)
        end
    end
    return unique!(buff)
end

function _right_neighbors!(buff, graph::BottleneckGraph, vertices)
    empty!(buff)
    for r in vertices
        push!(buff, graph.match_right[r])
    end
    return buff
end

_is_exposed_right(graph::BottleneckGraph, r) = graph.match_right[r] == 0
_exposed_left(graph::BottleneckGraph) = findall(iszero, graph.match_left)

"""
    _depth_layers(graph::BottleneckGraph, ε)

Split `graph` into layers by how deep they are from a bfs starting at exposed left
vertices in `graph` only taking into account edges of length smaller than or equal to `ε`.
Return depts of right vertices and maximum depth reached.
"""
function _depth_layers(graph::BottleneckGraph, ε)
    depths = fill(0, graph.n_vertices)
    visited = fill(false, graph.n_vertices)
    lefts = _exposed_left(graph)
    rights = Int[]
    i = 1
    while true
        _left_neighbors!(rights, graph, lefts, ε, r -> !visited[r])
        visited[rights] .= true
        depths[rights] .= i
        if isempty(rights)
            # no augmenting path exists
            return nothing, nothing
        elseif any(r -> _is_exposed_right(graph, r), rights)
            return depths, i
        else
            _right_neighbors!(lefts, graph, rights)
        end
        i += 1
    end
end

"""
    _augmenting_paths(graph::BottleneckGraph, ε)

find a maximal set of augmenting paths in graph, taking only edges with weight less than or
equal to `ε` into account.
"""
function _augmenting_paths(graph::BottleneckGraph, ε)
    depths, max_depth = _depth_layers(graph, ε)
    paths = Vector{Int}[]
    isnothing(depths) && return paths

    prev = fill(0, graph.n_vertices)
    rights = Int[]
    lefts = Int[]
    stack = Tuple{Int,Int}[]

    for l_start in _exposed_left(graph)
        empty!(stack)
        push!(stack, (l_start, 1))
        prev .= 0

        while !isempty(stack)
            l, i = pop!(stack)
            parent = graph.match_left[l]
            _left_neighbors!(rights, graph, l, ε, r -> depths[r] == i)
            if i < max_depth
                prev[rights] .= l
                _right_neighbors!(lefts, graph, rights)
                append!(stack, (l, i + 1) for l in lefts)
            else
                found_path = false
                for r in rights
                    if _is_exposed_right(graph, r)
                        prev[r] = l
                        path = Int[r]
                        depths[r] = 0

                        while (l = prev[r]) ≠ l_start
                            @assert prev[r] ≠ 0
                            r = graph.match_left[l]
                            depths[r] = 0
                            append!(path, (l, r))
                        end
                        push!(path, l_start)
                        reverse!(path)
                        push!(paths, path)
                        found_path = true
                        break
                    end
                end
                found_path && break
            end
        end
    end

    return paths
end

function _unmatch_all!(graph::BottleneckGraph)
    graph.match_left .= 0
    graph.match_right .= 0
    return (0, 0)
end

function _augment!(graph, p)
    for i in 1:2:(length(p) - 1)
        l, r = p[i], p[i + 1]
        graph.match_left[l] = r
        graph.match_right[r] = l
    end
end

function _hopcroft_karp!(graph, ε)
    _unmatch_all!(graph)
    paths = _augmenting_paths(graph, ε)
    while !isempty(paths)
        for p in paths
            _augment!(graph, p)
        end
        paths = _augmenting_paths(graph, ε)
    end
    matching = [
        i => graph.match_left[i] for i in 1:(graph.n_vertices) if graph.match_left[i] ≠ 0
    ]
    is_perfect = length(matching) == graph.n_vertices

    return matching, is_perfect
end

struct _BottleneckSide
    points::Vector{NTuple{3,Float64}}
    ranges::Vector{UnitRange{Int}}
    matches::Vector{Int}
    visited::Vector{Int}
    parents::Vector{Int}
    queue::Vector{Int}
end

function _BottleneckSide(points::Vector{NTuple{3,Float64}})
    n = length(points)
    return _BottleneckSide(points, Vector{UnitRange{Int}}(undef, n),
        zeros(Int, n), zeros(Int, n), Vector{Int}(undef, n), Vector{Int}(undef, n))
end

function _bottleneck_points(diagram, point_ids, essential_ids)
    points = NTuple{3,Float64}[]
    sizehint!(points, length(diagram))
    essential = Float64[]
    for (i, interval) in enumerate(diagram)
        b, d = birth(interval), death(interval)
        isfinite(b) || return nothing
        if d == Inf
            push!(essential, b)
            isnothing(essential_ids) || push!(essential_ids, i)
        elseif isfinite(d)
            center = midlife(interval)
            isfinite(center) || return nothing
            push!(points, (b, d, max(abs(b - center), abs(d - center))))
            isnothing(point_ids) || push!(point_ids, i)
        else
            return nothing
        end
    end
    return points, essential
end

function _bottleneck_sort!(values, ids)
    if isnothing(ids)
        sort!(values)
    else
        order = sortperm(values)
        permute!(values, order)
        permute!(ids, order)
    end
    return nothing
end

# Both lists are sorted by the search coordinate. Compare the actual
# differences so a rounded endpoint cannot exclude a point at the radius.
function _bottleneck_ranges!(source::_BottleneckSide, target::_BottleneckSide, radius)
    points, others = source.points, target.points
    start, stop = 1, 0
    @inbounds for i in eachindex(points)
        coordinate = first(points[i])
        while start <= length(others) && coordinate - first(others[start]) > radius
            start += 1
        end
        stop = max(stop, start - 1)
        while stop < length(others) && first(others[stop + 1]) - coordinate <= radius
            stop += 1
        end
        source.ranges[i] = start:stop
    end
    return nothing
end

# When an augmenting search fails, its unmatched root and all reachable
# source points are required. Their neighbors are matched within this set,
# so there is one more required source point than available neighbors.
# The obstruction persists until one of these points becomes optional or
# gains a new edge. The nearest excluded first coordinates give a safe
# bound for the edges outside the two-pointer ranges.
function _bottleneck_next_radius(source, target, root, count)
    next_radius = Inf
    @inbounds for k in 1:count
        i = source.queue[k]
        x, y, diagonal = source.points[i]
        next_radius = min(next_radius, diagonal)
        neighbors = source.ranges[i]
        if first(neighbors) > 1
            next_radius = min(next_radius, x - first(target.points[first(neighbors) - 1]))
        end
        if last(neighbors) < length(target.points)
            next_radius = min(next_radius, first(target.points[last(neighbors) + 1]) - x)
        end
        for j in neighbors
            target.visited[j] == root && continue
            next_radius = min(next_radius, abs(y - target.points[j][2]))
        end
    end
    return next_radius
end

# Cover the required source points. A path may expose an optional source
# point, while every target it visits remains matched after augmentation.
# Return zero on success or a lower bound for the next feasible radius.
function _bottleneck_cover!(source::_BottleneckSide, target::_BottleneckSide, radius)
    first_root = findfirst(eachindex(source.points)) do i
        @inbounds return iszero(source.matches[i]) && last(source.points[i]) > radius
    end
    isnothing(first_root) && return 0.0
    _bottleneck_ranges!(source, target, radius)
    fill!(target.visited, 0)
    @inbounds for root in first_root:length(source.points)
        (!iszero(source.matches[root]) || last(source.points[root]) <= radius) && continue
        source.queue[1] = root
        head, tail = 1, 1
        endpoint = 0
        while head <= tail && iszero(endpoint)
            i = source.queue[head]
            head += 1
            coordinate = source.points[i][2]
            for j in source.ranges[i]
                target.visited[j] == root && continue
                abs(target.points[j][2] - coordinate) <= radius || continue
                target.visited[j] = root
                target.parents[j] = i
                mate = target.matches[j]
                if iszero(mate) || last(source.points[mate]) <= radius
                    iszero(mate) || (source.matches[mate] = 0)
                    endpoint = j
                    break
                end
                tail += 1
                source.queue[tail] = mate
            end
        end
        iszero(endpoint) && return _bottleneck_next_radius(source, target, root, tail)
        while !iszero(endpoint)
            i = target.parents[endpoint]
            old = source.matches[i]
            source.matches[i] = endpoint
            target.matches[endpoint] = i
            endpoint = old
        end
    end
    return 0.0
end

@inline function _bottleneck_pair_radius(a, b)
    return max(abs(a[1] - b[1]), abs(a[2] - b[2]))
end

function _bottleneck_keep_pairs!(left, right, radius)
    @inbounds for i in eachindex(left.matches)
        j = left.matches[i]
        iszero(j) && continue
        if _bottleneck_pair_radius(left.points[i], right.points[j]) > radius
            left.matches[i] = 0
            right.matches[j] = 0
        end
    end
    return nothing
end

function _bottleneck_probe!(left, right, radius)
    next_radius = _bottleneck_cover!(left, right, radius)
    return iszero(next_radius) ? _bottleneck_cover!(right, left, radius) : next_radius
end

function _bottleneck_matching_radius(left, right, essential)
    radius = essential
    @inbounds for i in eachindex(left.points)
        j = left.matches[i]
        a = left.points[i]
        cost = iszero(j) ? last(a) : _bottleneck_pair_radius(a, right.points[j])
        radius = max(radius, cost)
    end
    @inbounds for j in eachindex(right.points)
        iszero(right.matches[j]) && (radius = max(radius, last(right.points[j])))
    end
    return radius
end

function _bottleneck_geometric!(left, right, essential, upper, with_matching)
    lower = _bottleneck_probe!(left, right, essential)
    iszero(lower) && return essential
    previous = essential
    success = false
    while lower < upper
        # Bisect widely separated exponents and the final few ULPs in bit
        # space. Otherwise bisect the radius itself, where the graph changes.
        lbits, ubits = reinterpret(UInt64, lower), reinterpret(UInt64, upper)
        radius = if ubits - lbits < 16 || upper > 16lower
            reinterpret(Float64, lbits + ((ubits - lbits) >>> 1))
        else
            lower + (upper - lower) / 2
        end
        radius < previous && _bottleneck_keep_pairs!(left, right, radius)
        next_radius = _bottleneck_probe!(left, right, radius)
        success = iszero(next_radius)
        if success
            upper = _bottleneck_matching_radius(left, right, essential)
        else
            lower = next_radius
        end
        previous = radius
    end
    if with_matching && !success
        # The final failed probe leaves a valid partial matching at a smaller
        # radius, so it can be completed directly at the exact upper bound.
        next_radius = _bottleneck_probe!(left, right, upper)
        @assert iszero(next_radius)
    end
    return upper
end

# On a common coordinate line, feasible pairs can be uncrossed. Consume
# the endpoint whose diagonal costs are largest first. If an optional
# point takes a match, every point behind it is optional too.
function _bottleneck_on_line!(left, right, radius, step, partners)
    n, m = length(left), length(right)
    i, j = step == 1 ? (1, 1) : (n, m)
    left_stop, right_stop = step == 1 ? (n + 1, m + 1) : (0, 0)
    @inbounds begin
        while i != left_stop && j != right_stop
            gap = step * (first(left[i]) - first(right[j]))
            if abs(gap) <= radius
                isnothing(partners) || (partners[i] = j)
                i += step
                j += step
            elseif gap < 0
                last(left[i]) <= radius || return false
                i += step
            else
                last(right[j]) <= radius || return false
                j += step
            end
        end
        return (i == left_stop || last(left[i]) <= radius) &&
            (j == right_stop || last(right[j]) <= radius)
    end
end

function _bottleneck_radius(feasible, essential, upper)
    # Nonnegative Float64 bit patterns sort by value. Search that integer
    # space for the smallest feasible radius, including subnormal distances.
    lower_bits = reinterpret(UInt64, essential)
    upper_bits = reinterpret(UInt64, upper)
    while lower_bits < upper_bits
        mid = lower_bits + ((upper_bits - lower_bits) >>> 1)
        if feasible(reinterpret(Float64, mid))
            upper_bits = mid
        else
            lower_bits = mid + 1
        end
    end
    return reinterpret(Float64, lower_bits)
end

function _bottleneck_finite!(left_points, right_points, left_ids, right_ids, essential)
    upper = essential
    for points in (left_points, right_points), point in points
        upper = max(upper, last(point))
    end
    if upper == essential || isempty(left_points) || isempty(right_points)
        return upper, nothing
    end

    all_points = Iterators.flatten((left_points, right_points))
    births = extrema(first, all_points)
    deaths = extrema(p -> p[2], all_points)
    if deaths[2] - deaths[1] > births[2] - births[1]
        for points in (left_points, right_points)
            map!(p -> (p[2], p[1], p[3]), points, points)
        end
    end
    _bottleneck_sort!(left_points, left_ids)
    _bottleneck_sort!(right_points, right_ids)
    if left_points == right_points
        return essential, eachindex(left_points)
    end

    if births[1] == births[2] || deaths[1] == deaths[2]
        step = if issorted(left_points; by=last) && issorted(right_points; by=last)
            -1
        elseif issorted(left_points; by=last, rev=true) &&
                issorted(right_points; by=last, rev=true)
            1
        else
            0
        end
        if !iszero(step)
            distance = _bottleneck_radius(essential, upper) do radius
                _bottleneck_on_line!(left_points, right_points, radius, step, nothing)
            end
            isnothing(left_ids) && return distance, nothing
            partners = zeros(Int, length(left_points))
            feasible = _bottleneck_on_line!(left_points, right_points, distance, step, partners)
            @assert feasible
            return distance, partners
        end
    end

    l, r = _BottleneckSide(left_points), _BottleneckSide(right_points)
    with_matching = !isnothing(left_ids)
    distance = _bottleneck_geometric!(l, r, essential, upper, with_matching)
    return distance, with_matching ? l.matches : nothing
end

@inline function _diagram_pair!(pairs, n, m, i, j)
    @inbounds pairs[i] = i => j
    # Pair the two diagonal copies freed by this off-diagonal match.
    @inbounds pairs[n + j] = (n + j) => (m + i)
    return nothing
end

function _diagonal_assignment(n, m)
    pairs = Vector{Pair{Int,Int}}(undef, n + m)
    @inbounds for i in 1:n
        pairs[i] = i => (m + i)
    end
    @inbounds for j in 1:m
        pairs[n + j] = (n + j) => j
    end
    return pairs
end

function _bottleneck_search(left, right, with_matching=false)
    left_ids, left_essential_ids = with_matching ? (Int[], Int[]) : (nothing, nothing)
    right_ids, right_essential_ids = with_matching ? (Int[], Int[]) : (nothing, nothing)
    left_data = _bottleneck_points(left, left_ids, left_essential_ids)
    right_data = _bottleneck_points(right, right_ids, right_essential_ids)
    (isnothing(left_data) || isnothing(right_data)) && return nothing
    left_points, left_essential = left_data
    right_points, right_essential = right_data
    if length(left_essential) != length(right_essential)
        return with_matching ? Matching(left, right, Inf, Pair{Int,Int}[], true) : Inf
    end
    _bottleneck_sort!(left_essential, left_essential_ids)
    _bottleneck_sort!(right_essential, right_essential_ids)
    essential = 0.0
    for (a, b) in zip(left_essential, right_essential)
        essential = max(essential, abs(a - b))
    end
    isfinite(essential) || return nothing

    distance, partners = _bottleneck_finite!(left_points, right_points, left_ids, right_ids, essential)
    with_matching || return distance

    n, m = length(left), length(right)
    pairs = _diagonal_assignment(n, m)
    if !isnothing(partners)
        @inbounds for (i, j) in zip(left_ids, partners)
            iszero(j) || _diagram_pair!(pairs, n, m, i, right_ids[j])
        end
    end
    for (i, j) in zip(left_essential_ids, right_essential_ids)
        _diagram_pair!(pairs, n, m, i, j)
    end
    return Matching(left, right, distance, pairs, true)
end

"""
    Bottleneck

Use this object to find the bottleneck distance or matching between persistence diagrams.
The distance value is equal to

```math
W_\\infty(X, Y) = \\inf_{\\eta:X\\rightarrow Y} \\sup_{x\\in X} ||x-\\eta(x)||_\\infty,
```

where ``X`` and ``Y`` are the persistence diagrams and ``\\eta`` is a perfect matching
between the intervals. Note the ``X`` and ``Y`` don't need to have the same number of
points, as the diagonal points are considered in the matching as well.

The geometric search for large diagrams uses linear workspace for both the
distance and the matching. If several matchings give the same optimal distance,
the returned pairs may depend on the input order.

# Usage

* `Bottleneck()(left, right[; matching=false])`: find the bottleneck matching (if
  `matching=true`) or distance (if `matching=false`) between persistence diagrams `left` and
  `right`

# Example

```jldoctest
julia> left = PersistenceDiagram([(1.0, 2.0), (5.0, 8.0)]);

julia> right = PersistenceDiagram([(1.0, 2.0), (3.0, 4.0), (5.0, 10.0)]);

julia> Bottleneck()(left, right)
2.0

julia> Bottleneck()(left, right; matching=true)
Bottleneck Matching with weight 2.0:
 [5.0, 8.0) => [5.0, 10.0)

```
"""
struct Bottleneck <: MatchingDistance end

function (::Bottleneck)(left::PersistenceDiagram, right::PersistenceDiagram; matching=false)
    if count(!isfinite, left) ≠ count(!isfinite, right)
        if matching
            return Matching(left, right, Inf, Pair{Int,Int}[], true)
        else
            return Inf
        end
    end

    if isempty(left) && isempty(right)
        if matching
            return Matching(left, right, 0, Pair{Int,Int}[], true)
        else
            return 0.0
        end
    end

    if max(length(left), length(right)) >= 8
        result = _bottleneck_search(left, right, matching)
        isnothing(result) || return result
    end
    graph = BottleneckGraph(left, right)
    edges = graph.edges

    lo = 1
    hi = length(edges)
    while lo < hi - 1
        m = lo + ((hi - lo) >>> 0x01)
        _, succ = _hopcroft_karp!(graph, edges[m])
        if succ
            hi = m
        else
            lo = m
        end
    end
    match, succ = _hopcroft_karp!(graph, edges[lo])
    distance = edges[lo]
    if !succ
        distance = edges[hi]
        match, _ = _hopcroft_karp!(graph, edges[hi])
    end
    @assert length(match) == length(left) + length(right)
    if matching
        return Matching(left, right, distance, match, true)
    else
        return distance
    end
end

function (b::Bottleneck)(left, right; matching=false)
    if length(left) ≠ length(right)
        throw(ArgumentError("`left` and `right` must have the same length"))
    end
    results = (b(l, r; matching=matching) for (l, r) in zip(left, right))
    if matching
        return collect(results)
    else
        return maximum(results)
    end
end

"""
    Wasserstein(p=1, q=Inf)

Use this object to find the Wasserstein distance or matching between persistence diagrams.
The distance value is equal to

```math
W_{p,q}(X,Y)=\\left[\\inf_{\\eta:X\\rightarrow Y}\\sum_{x\\in X}||x-\\eta(x)||_\\q^p\\right]^{1/p},
```

where ``X`` and ``Y`` are the persistence diagrams and ``\\eta`` is a perfect matching
between the intervals. Note the ``X`` and ``Y`` don't need to have the same number of
points, as the diagonal points are considered in the matching as well.

!!! warning
For standard parameters (``1 \\le p < \\infty`` and ``q \\ge 1``), space usage
is linear in the total number of intervals plus one cost per pair of finite
intervals across the diagrams. Runtime can be cubic for large diagrams of
similar size. Several distinct matchings can attain the same distance.

Large diagrams with a common birth or death coordinate can use an ordered
solver for ``p \\in \\{1, 2\\}`` and ``q \\in \\{1, 2, \\infty\\}``. It uses linear
workspace for the distance, plus two bits per finite pair for the matching.
For ``p = 1, q = \\infty``, diagrams on a common zero-anchored coordinate
line can use a convex flow solver when the endpoints share a binary grid
that fits the integer arithmetic. This uses linear workspace for both
the distance and the matching.

For W₁ with the L∞ ground norm and W₂ with the Euclidean ground norm, the
sparse solver stores pairs that cost less than their two diagonal projections.
Dense diagrams can use the compact rectangular assignment. W₁ can pair
identical points first when integer coordinates make the pair and diagonal
costs exactly representable.

# Usage

* `Wasserstein(p=1, q=Inf)(left, right[; matching=false])`: find the Wasserstein matching
  (if `matching=true`) or distance (if `matching=false`) between persistence diagrams `left`
  and `right`.

# Example

```jldoctest
julia> left = PersistenceDiagram([(1.0, 2.0), (5.0, 8.0)]);

julia> right = PersistenceDiagram([(1.0, 2.0), (3.0, 4.0), (5.0, 10.0)]);

julia> Wasserstein()(left, right)
2.5

julia> Wasserstein()(left, right; matching=true)
Matching with weight 2.5:
 [1.0, 2.0) => [1.0, 2.0)
 [3.5, 3.5) => [3.0, 4.0)
 [5.0, 8.0) => [5.0, 10.0)

```
"""
struct Wasserstein <: MatchingDistance
    p::Float64
    q::Float64

    Wasserstein(p=1, q=Inf) = new(Float64(p), Float64(q))
end

function (w::Wasserstein)(
    left::PersistenceDiagram, right::PersistenceDiagram; matching=false
)
    if isempty(left) && isempty(right)
        if matching
            return Matching(left, right, 0, Pair{Int,Int}[], false)
        else
            return 0.0
        end
    end

    if count(!isfinite, left) == count(!isfinite, right)
        if max(length(left), length(right)) >= 8 && 1 <= w.p < Inf && w.q >= 1
            result = _wasserstein_assignment(w, left, right, matching)
            isnothing(result) || return result
        end
        adj = _adjacency_matrix(right, left, w.p, w.q)
        match = collect(i => j for (i, j) in enumerate(hungarian(adj)[1]))

        distance = sum(adj[i, j] for (i, j) in match)^(1 / w.p)

        if matching
            return Matching(left, right, distance, match, false)
        else
            return distance
        end
    else
        if matching
            return Matching(left, right, Inf, Pair{Int,Int}[], false)
        else
            return Inf
        end
    end
end

function (w::Wasserstein)(left, right; matching=false)
    if length(left) ≠ length(right)
        throw(ArgumentError("`left` and `right` must have the same length"))
    end
    results = (w(l, r; matching=matching) for (l, r) in zip(left, right))
    if matching
        return collect(results)
    else
        return sum(results)
    end
end

"""
    SlicedWasserstein(; slices=50)

Use this object to compute the approximate Sliced Wasserstein distance between persistence
diagrams. Unlike [`Bottleneck`](@ref) and [`Wasserstein`](@ref), the sliced Wasserstein
distance is not based on a matching, but on averaging one-dimensional Wasserstein-1 distances
between projections of the diagrams onto a family of lines.

The (true) sliced Wasserstein distance is defined as

```math
SW(X, Y) = \\frac{1}{\\pi} \\int_{-\\pi/2}^{\\pi/2}
    W_1\\bigl(\\mu_X^\\theta + \\Pi_\\Delta(\\mu_Y^\\theta),\\;
             \\mu_Y^\\theta + \\Pi_\\Delta(\\mu_X^\\theta)\\bigr)\\, \\mathrm{d}\\theta,
```

where ``\\mu_X^\\theta`` is the projection of the points of diagram ``X`` onto the line of
angle ``\\theta``, ``\\Pi_\\Delta`` is the orthogonal projection onto the diagonal, and
``W_1`` is the one-dimensional Wasserstein-1 distance. Projecting each diagram's diagonal
projections of the *other* diagram's points augments both diagrams to equal cardinality, so
the one-dimensional optimal transport reduces to sorting.

This implementation approximates the integral with a deterministic Riemann-style average over
`slices` directions ``\\theta_i`` evenly spaced in ``[-\\pi/2, \\pi/2)``. The result is
therefore reproducible: two calls with the same `slices` always return the same value.

!!! note
    The sliced Wasserstein distance is a distance only; it has no associated matching.
    Calling [`matching`](@ref) on it throws an error.

!!! note
    Infinite intervals are not supported and are ignored, consistent with the vectorization
    methods (see [`PersistenceCurve`](@ref)). This differs from [`Bottleneck`](@ref) and
    [`Wasserstein`](@ref), which return `Inf` when the diagrams have a different number of
    infinite intervals.

# Usage

* `SlicedWasserstein(; slices=50)(left, right)`: compute the sliced Wasserstein distance
  between persistence diagrams `left` and `right`.

# Example

```jldoctest
julia> left = PersistenceDiagram([(1.0, 2.0), (5.0, 8.0)]);

julia> right = PersistenceDiagram([(1.0, 2.0), (3.0, 4.0), (5.0, 10.0)]);

julia> round(SlicedWasserstein()(left, right); digits=4)
2.1694

```

# Reference

Carrière, M., Cuturi, M., & Oudot, S. (2017). Sliced Wasserstein kernel for persistence
diagrams. In *Proceedings of the 34th International Conference on Machine Learning (ICML)*,
PMLR 70:664-673. [arXiv:1706.03358](https://arxiv.org/abs/1706.03358).
"""
struct SlicedWasserstein <: MatchingDistance
    slices::Int

    function SlicedWasserstein(; slices=50)
        if slices < 1
            throw(ArgumentError("`slices` must be positive"))
        end
        return new(Int(slices))
    end
end

# Project the (birth, death) point of `int` and the projection of `int` onto the diagonal
# onto the line through the origin with angle θ. `(cosθ, sinθ)` is the unit direction.
_project_point(int, cosθ, sinθ) = birth(int) * cosθ + death(int) * sinθ
function _project_diagonal(int, cosθ, sinθ)
    m = midlife(int)
    return m * cosθ + m * sinθ
end

_slice_angle(i, slices) = -π / 2 + i * (π / slices)

function (sw::SlicedWasserstein)(
    left::PersistenceDiagram, right::PersistenceDiagram; matching=false
)
    if matching
        throw(ArgumentError("the sliced Wasserstein distance has no matching"))
    end

    # Infinite intervals are unsupported; ignore them (see docstring).
    l = filter(isfinite, left)
    r = filter(isfinite, right)

    n = length(l)
    m = length(r)
    if n == 0 && m == 0
        return 0.0
    end

    # For each direction, both diagrams are augmented with the diagonal projections of the
    # other diagram's points, so both sorted sequences have length `n + m`.
    proj1 = Vector{Float64}(undef, n + m)
    proj2 = Vector{Float64}(undef, n + m)

    total = 0.0
    for k in 0:(sw.slices - 1)
        θ = _slice_angle(k, sw.slices)
        cosθ = cos(θ)
        sinθ = sin(θ)

        # `proj1` holds left's projected points (1:n) and right's diagonal projections
        # (n+1:n+m); `proj2` holds right's projected points (1:m) and left's diagonal
        # projections (m+1:m+n). This is the standard augmentation that makes both
        # sequences have length n + m.
        for i in 1:n
            proj1[i] = _project_point(l[i], cosθ, sinθ)
            proj2[m + i] = _project_diagonal(l[i], cosθ, sinθ)
        end
        for j in 1:m
            proj2[j] = _project_point(r[j], cosθ, sinθ)
            proj1[n + j] = _project_diagonal(r[j], cosθ, sinθ)
        end

        sort!(proj1)
        sort!(proj2)

        s = 0.0
        for idx in eachindex(proj1)
            s += abs(proj1[idx] - proj2[idx])
        end
        total += s
    end

    # Riemann sum: (1/π) * (π/slices) * sum of projected L1 distances.
    return total / sw.slices
end

function (sw::SlicedWasserstein)(left, right; matching=false)
    if matching
        throw(ArgumentError("the sliced Wasserstein distance has no matching"))
    end
    if length(left) ≠ length(right)
        throw(ArgumentError("`left` and `right` must have the same length"))
    end
    return sum(sw(l, r) for (l, r) in zip(left, right))
end
