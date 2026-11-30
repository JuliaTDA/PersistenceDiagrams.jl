struct _WassersteinPoints
    births::Vector{Float64}
    deaths::Vector{Float64}
    diagonal::Vector{Float64}
    ids::Vector{Int}
    essential::Vector{Int}
end

function _wasserstein_points(diagram, w::Wasserstein)
    points = _WassersteinPoints(Float64[], Float64[], Float64[], Int[], Int[])
    for field in (points.births, points.deaths, points.diagonal, points.ids)
        sizehint!(field, length(diagram))
    end
    for (i, interval) in enumerate(diagram)
        b, d = birth(interval), death(interval)
        isfinite(b) || return nothing
        if d == Inf
            push!(points.essential, i)
        elseif isfinite(d)
            diagonal = _distance(interval, _diagonal_interval(interval), w.q)^w.p
            isfinite(diagonal) || return nothing
            push!(points.births, b)
            push!(points.deaths, d)
            push!(points.diagonal, diagonal)
            push!(points.ids, i)
        else
            return nothing
        end
    end
    return points
end

# Successive shortest augmenting paths with row and column potentials.
# The first dimension addresses jobs, so the cost scan for a worker is contiguous.
function _shortest_assignment(costs)
    m, n = size(costs)
    row_dual = zeros(Float64, n)
    col_dual = zeros(Float64, m)
    row_match = zeros(Int, n)
    col_match = zeros(Int, m)
    predecessor = Vector{Int}(undef, m)
    distance = Vector{Float64}(undef, m)
    unused = Vector{Int}(undef, m)
    visited = Vector{Int}(undef, n)
    @inbounds for root in 1:n
        for j in 1:m
            unused[j] = j
            distance[j] = Inf
        end
        i = root
        reached = 0
        remaining = m
        current = 0.0
        sink = 0
        while iszero(sink)
            best = Inf
            best_slot = 0
            base = current - row_dual[i]
            for slot in 1:remaining
                j = unused[slot]
                next = base + costs[j, i] - col_dual[j]
                if next < distance[j]
                    distance[j] = next
                    predecessor[j] = i
                end
                value = distance[j]
                # A free column ends the path, including when its cost ties
                # that of an already matched column.
                if value < best || (value == best && iszero(col_match[j]))
                    best = value
                    best_slot = slot
                end
            end
            isfinite(best) || return nothing
            j = unused[best_slot]
            current = best
            i = col_match[j]
            if iszero(i)
                sink = j
            else
                reached += 1
                visited[reached] = j
                unused[best_slot] = unused[remaining]
                remaining -= 1
            end
        end
        row_dual[root] += current
        for k in 1:reached
            j = visited[k]
            delta = current - distance[j]
            row_dual[col_match[j]] += delta
            col_dual[j] -= delta
        end
        j = sink
        while !iszero(j)
            i = predecessor[j]
            old = row_match[i]
            row_match[i] = j
            col_match[j] = i
            j = old
        end
    end
    return row_match
end

@inline function _powered_wasserstein_cost(dx, dy, p, q)
    ground = q === Inf ? max(dx, dy) : (dx^q + dy^q)^(1 / q)
    return ground^p
end

@inline _wasserstein_pair_cost(dx, dy, ::Val{1}) = max(abs(dx), abs(dy))
@inline _wasserstein_pair_cost(dx, dy, ::Val{2}) = abs2(sqrt(abs2(dx) + abs2(dy)))

@inline _assignment_cost(real_cost, row_cost, col_cost, ::Val{true}) =
    min(real_cost - col_cost, row_cost)
@inline _assignment_cost(real_cost, row_cost, col_cost, ::Val{false}) =
    min(real_cost, row_cost + col_cost)

function _wasserstein_costs(rows, cols, w, shifted)
    m, n = length(cols.ids), length(rows.ids)
    costs = Matrix{Float64}(undef, m, n)
    @inbounds for i in 1:n
        b, d, a = rows.births[i], rows.deaths[i], rows.diagonal[i]
        if w.p == 1 && w.q === Inf
            @simd for j in 1:m
                pair = _wasserstein_pair_cost(
                    b - cols.births[j], d - cols.deaths[j], Val(1)
                )
                costs[j, i] = _assignment_cost(pair, a, cols.diagonal[j], shifted)
            end
        elseif w.p == 2 && w.q == 2
            @simd for j in 1:m
                pair = _wasserstein_pair_cost(
                    b - cols.births[j], d - cols.deaths[j], Val(2)
                )
                costs[j, i] = _assignment_cost(pair, a, cols.diagonal[j], shifted)
            end
        else
            for j in 1:m
                pair = _powered_wasserstein_cost(
                    abs(b - cols.births[j]), abs(d - cols.deaths[j]), w.p, w.q
                )
                costs[j, i] = _assignment_cost(pair, a, cols.diagonal[j], shifted)
            end
        end
    end
    return costs
end

# Among a row's n cheapest columns, at least one is unused by the other
# n-1 rows. An optimum can therefore use only the union of those lists.
# Keep the shifted costs and use the existing order for surviving columns.
function _rectangular_wasserstein_columns(rows, cols, limit)
    m, n = length(cols.ids), length(rows.ids)
    chosen = fill(false, m)
    costs, scratch = Vector{Float64}(undef, m), Vector{Float64}(undef, m)
    selected = 0
    # Visit a spread of rows first so that a dispersed union can exit early.
    @inbounds for offset in 1:8, i in offset:8:n
        b, d, diagonal = rows.births[i], rows.deaths[i], rows.diagonal[i]
        @simd for j in 1:m
            pair = _wasserstein_pair_cost(b - cols.births[j], d - cols.deaths[j], Val(2))
            costs[j] = _assignment_cost(pair, diagonal, cols.diagonal[j], Val(true))
        end
        copyto!(scratch, costs)
        threshold = partialsort!(scratch, n)
        covered = 0
        for j in 1:m
            if costs[j] < threshold
                selected += !chosen[j]
                chosen[j] = true
                covered += 1
            elseif costs[j] == threshold && chosen[j]
                covered += 1
            end
        end
        if covered < n
            for j in 1:m
                if !chosen[j] && costs[j] == threshold
                    chosen[j] = true
                    selected += 1
                    covered += 1
                    covered == n && break
                end
            end
        end
        selected > limit && return nothing
    end
    return findall(chosen)
end

function _dense_wasserstein_matches(rows, cols, w)
    # Initially charge all column deletions. Each row can claim a column
    # and take its deletion credit, or pay its own deletion cost. In an
    # injection, there are enough columns even for rows on the diagonal.
    # In a square assignment the total column credit is constant.
    n, m = length(rows.ids), length(cols.ids)
    shifted = n != m || (w.p == 1 && w.q === Inf)
    selected = if w.p == 2 && w.q == 2 && n >= 64 && m >= 4n
        _rectangular_wasserstein_columns(rows, cols, min(m ÷ 2, 4n))
    else
        nothing
    end
    active = if isnothing(selected)
        cols
    else
        _WassersteinPoints(cols.births[selected], cols.deaths[selected],
            cols.diagonal[selected], cols.ids[selected], cols.essential)
    end
    costs = _wasserstein_costs(rows, active, w, Val(shifted))
    assignment = _shortest_assignment(costs)
    isnothing(assignment) && return nothing
    @inbounds for (i, j) in enumerate(assignment)
        diagonal = shifted ? rows.diagonal[i] : rows.diagonal[i] + cols.diagonal[j]
        if costs[j, i] < diagonal
            isnothing(selected) || (assignment[i] = selected[j])
        else
            assignment[i] = 0
        end
    end
    return assignment
end

function _remove_wasserstein_points!(points, removed)
    for field in (points.births, points.deaths, points.diagonal, points.ids)
        deleteat!(field, removed)
    end
    return nothing
end

# For W₁, uncross any pairs through a shared point by the triangle
# inequality. Distance to the diagonal is 1-Lipschitz, so the same
# cancellation holds when one partner used the diagonal. Bound integer
# endpoints so pair costs and diagonal midpoints are exact in Float64.
function _cancel_equal_wasserstein_points!(rows, cols, pairs, n, m, swapped)
    on_grid(x) = isinteger(x) && abs(x) <= 0x1p50
    all(on_grid, rows.births) && all(on_grid, rows.deaths) || return nothing
    all(on_grid, cols.births) && all(on_grid, cols.deaths) || return nothing

    heads = Dict{Tuple{Float64,Float64},Int}()
    sizehint!(heads, length(rows.ids))
    next = Vector{Int}(undef, length(rows.ids))
    @inbounds for i in eachindex(rows.ids)
        point = (rows.births[i], rows.deaths[i])
        next[i] = get(heads, point, 0)
        heads[point] = i
    end
    removed_rows, removed_cols = falses(length(rows.ids)), falses(length(cols.ids))
    @inbounds for j in eachindex(cols.ids)
        point = (cols.births[j], cols.deaths[j])
        i = get(heads, point, 0)
        iszero(i) && continue
        heads[point] = next[i]
        removed_rows[i] = removed_cols[j] = true
        if !isnothing(pairs)
            l, r = swapped ? (cols.ids[j], rows.ids[i]) : (rows.ids[i], cols.ids[j])
            _diagram_pair!(pairs, n, m, l, r)
        end
    end
    if any(removed_rows)
        _remove_wasserstein_points!(rows, removed_rows)
        _remove_wasserstein_points!(cols, removed_cols)
    end
    return nothing
end

function _shared_wasserstein_axis(a, b)
    coordinate = first(a.births)
    if all(==(coordinate), a.births) && all(==(coordinate), b.births)
        return a.deaths, b.deaths
    end
    coordinate = first(a.deaths)
    if all(==(coordinate), a.deaths) && all(==(coordinate), b.deaths)
        return a.births, b.births
    end
    return nothing
end

@inline _axis_cost(x, ::Val{1}) = abs(x)
@inline _axis_cost(x, ::Val{2}) = abs2(x)

# On a shared coordinate line, convex pairing costs allow crossing pairs to
# be uncrossed without increasing cost or changing which points are deleted.
# Each cell considers deleting either endpoint or pairing the two endpoints.
function _ordered_wasserstein!(totals, x, y, dx, dy, power, trace)
    @inbounds for j in eachindex(y)
        totals[j + 1] = totals[j] + dy[j]
    end
    @inbounds for i in eachindex(x)
        corner = totals[1]
        best = corner + dx[i]
        totals[1] = best
        actions = UInt64(0)
        for j in eachindex(y)
            above = totals[j + 1]
            pair = corner + _axis_cost(x[i] - y[j], power)
            drop_row = above + dx[i]
            drop_col = best + dy[j]
            take_col = drop_col < drop_row
            delete = ifelse(take_col, drop_col, drop_row)
            take_pair = pair <= delete
            best = ifelse(take_pair, pair, delete)
            if !isnothing(trace)
                # Three choices fit in two bits. Store one word per 32 cells.
                step = ifelse(take_pair, UInt64(2), UInt64(take_col))
                offset = (j - 1) & 31
                actions |= step << (2 * offset)
                if offset == 31
                    trace[1 + ((j - 1) >>> 5), i] = actions
                    actions = UInt64(0)
                end
            end
            totals[j + 1] = best
            corner = above
        end
        if !isnothing(trace) && !iszero(length(y) & 31)
            trace[end, i] = actions
        end
    end
    return last(totals)
end

function _ordered_wasserstein_cost(a, b, w, pairs, n, m)
    (w.p == 1 || w.p == 2) && (w.q == 1 || w.q == 2 || w.q === Inf) || return nothing
    axis = _shared_wasserstein_axis(a, b)
    isnothing(axis) && return nothing
    x, y = axis
    # Sorting and building the slope tree has a setup cost even when
    # one side has very few intervals.
    if w.p == 1 && w.q === Inf && min(length(x), length(y)) >= 32
        shared_birth = x === a.deaths
        fixed = shared_birth ? first(a.births) : first(a.deaths)
        if iszero(fixed)
            direction = shared_birth ? 1 : -1
            flow = _zero_axis_wasserstein_cost(x, y, direction, a, b, pairs, n, m)
            isnothing(flow) || return flow
        end
    end
    if w.p == 2 || w.q == 2
        # Keep coordinate squares in the normal Float64 range, including
        # differences between adjacent distinct representable coordinates.
        safe(value) = iszero(value) || 0x1p-400 <= abs(value) <= 0x1p400
        all(safe, x) && all(safe, y) || return nothing
    end

    swapped = length(x) < length(y)
    rows, cols = swapped ? (b, a) : (a, b)
    x, y = swapped ? (y, x) : (x, y)
    i_order, j_order = sortperm(x), sortperm(y)
    trace =
        isnothing(pairs) ? nothing : Matrix{UInt64}(undef, cld(length(y), 32), length(x))
    total = _ordered_wasserstein!(
        zeros(length(y) + 1),
        x[i_order],
        y[j_order],
        rows.diagonal[i_order],
        cols.diagonal[j_order],
        Val(Int(w.p)),
        trace,
    )
    if !isnothing(trace)
        i, j = length(x), length(y)
        @inbounds while i > 0 && j > 0
            word = trace[1 + ((j - 1) >>> 5), i]
            step = (word >>> (2 * ((j - 1) & 31))) & 3
            if step == 2
                row_id, col_id = rows.ids[i_order[i]], cols.ids[j_order[j]]
                l, r = swapped ? (col_id, row_id) : (row_id, col_id)
                _diagram_pair!(pairs, n, m, l, r)
            end
            i -= step != 1
            j -= step != 0
        end
    end
    return total
end

function _wasserstein_assignment(w, left, right, with_matching)
    a = _wasserstein_points(left, w)
    b = _wasserstein_points(right, w)
    (isnothing(a) || isnothing(b)) && return nothing
    n, m = length(left), length(right)
    # Leave headroom for the sums and differences of shortest-path potentials.
    max_cost = max(maximum(a.diagonal; init=0.0), maximum(b.diagonal; init=0.0))
    max_cost <= floatmax(Float64) / (8.0 * max(n, m)) || return nothing

    pairs = with_matching ? _diagonal_assignment(n, m) : nothing
    # The essential classes interact only with each other. The powered
    # absolute difference is convex, so sorted births give an optimal pairing.
    sort!(a.essential; by=i -> birth(left[i]))
    sort!(b.essential; by=j -> birth(right[j]))
    essential = 0.0
    for (i, j) in zip(a.essential, b.essential)
        essential += _distance(left[i], right[j], w.q)^w.p
        isnothing(pairs) || _diagram_pair!(pairs, n, m, i, j)
    end
    isfinite(essential) || return nothing

    swapped = length(a.ids) > length(b.ids)
    rows, cols = swapped ? (b, a) : (a, b)
    assignment = if w.p == 2 && w.q == 2 && length(rows.ids) >= 256
        _grouped_wasserstein_matches(rows, cols)
    else
        nothing
    end

    if isnothing(assignment) && length(rows.ids) >= 8
        ordered = _ordered_wasserstein_cost(a, b, w, pairs, n, m)
        if !isnothing(ordered)
            distance = (ordered + essential)^(1 / w.p)
            return if isnothing(pairs)
                distance
            else
                Matching(left, right, distance, pairs, false)
            end
        end
    end

    if w.p == 1 && w.q === Inf && length(rows.ids) >= 128
        _cancel_equal_wasserstein_points!(rows, cols, pairs, n, m, swapped)
    end
    if !isempty(rows.ids)
        if isnothing(assignment)
            assignment = _sparse_wasserstein_matches(rows, cols, w)
        end
        if isnothing(assignment)
            assignment = _dense_wasserstein_matches(rows, cols, w)
        end
        isnothing(assignment) && return nothing
        @inbounds for (i, j) in enumerate(assignment)
            if !iszero(j)
                l, r = swapped ? (cols.ids[j], rows.ids[i]) : (rows.ids[i], cols.ids[j])
                # Sum the original costs to preserve precision when the
                # optimum is small relative to the all-diagonal total.
                rows.diagonal[i] = _distance(left[l], right[r], w.q)^w.p
                cols.diagonal[j] = 0.0
                isnothing(pairs) || _diagram_pair!(pairs, n, m, l, r)
            end
        end
    end

    distance = (sum(rows.diagonal) + sum(cols.diagonal) + essential)^(1 / w.p)
    return isnothing(pairs) ? distance : Matching(left, right, distance, pairs, false)
end
