# For W₁ on a zero-anchored axis, the L∞ deletion cost is half the
# lifetime. Work in half-units of a common binary grid so that pruning
# the convex cost function and recovering the path are exact.
function _axis_integer_coordinates(x, y, direction)
    largest = max(maximum(abs, x), maximum(abs, y))
    iszero(largest) || -400 <= exponent(largest) <= 400 || return nothing
    scale = iszero(largest) ? 1.0 : ldexp(1.0, 59 - exponent(largest))
    a, b = Vector{Int64}(undef, length(x)), Vector{Int64}(undef, length(y))
    for (values, coordinates) in ((x, a), (y, b))
        @inbounds for i in eachindex(values)
            value = direction * values[i]
            scaled = value * scale
            value >= 0 && isinteger(scaled) && scaled / scale == value || return nothing
            coordinates[i] = Int64(scaled)
        end
    end
    return a, b, scale
end

function _axis_level_groups(a, b)
    levels = Int64[]
    ends_a, ends_b = Int[], Int[]
    i, j = 1, 1
    @inbounds while i <= length(a) || j <= length(b)
        ai = i <= length(a) ? a[i] : typemax(Int64)
        bj = j <= length(b) ? b[j] : typemax(Int64)
        level = min(ai, bj)
        while i <= length(a) && a[i] == level
            i += 1
        end
        while j <= length(b) && b[j] == level
            j += 1
        end
        push!(levels, level)
        push!(ends_a, i - 1)
        push!(ends_b, j - 1)
    end
    return levels, ends_a, ends_b
end

# The leaves hold jumps in the slope at each integer state. Internal values
# let the solver locate either extreme nonzero jump in logarithmic time.
@inline function _add_slope_jump!(tree, leaf, delta)
    @inbounds while leaf > 0
        tree[leaf] += delta
        leaf >>>= 1
    end
    return nothing
end

function _clip_axis_slope!(tree, base, excess, high)
    last_cut = high ? typemax(Int) : typemin(Int)
    @inbounds while excess > 0
        leaf = 1
        while leaf < base
            preferred = 2 * leaf + Int(high)
            leaf = iszero(tree[preferred]) ? preferred ⊻ 1 : preferred
        end
        removed = min(excess, tree[leaf])
        _add_slope_jump!(tree, leaf, -removed)
        excess -= removed
        last_cut = leaf - base + 1
    end
    return last_cut
end

# To minimize the cost at the next level, changing the flow by one unit
# costs the diagonal price. This clips the previous convex function's
# slopes to [-price, price]. Crossing the next gap adds gap*abs(flow).
# Subtracting prefix supply from each state keeps old breakpoints fixed.
function _axis_transport_edits(levels, ends_a, ends_b)
    n, m = last(ends_a), last(ends_b)
    center = n + 1
    base = nextpow(2, n + m + 1)
    tree = zeros(Int64, 2 * base - 1)
    lower = Vector{Int}(undef, length(levels))
    upper = similar(lower)
    lower[1] = upper[1] = center
    slope = -first(levels)
    _add_slope_jump!(tree, base + center - 1, 2 * first(levels))
    @inbounds for k in eachindex(levels)
        price = levels[k]
        if k > 1
            lower[k] = _clip_axis_slope!(tree, base, -price - slope, false)
            slope = max(slope, -price)
            upper[k] = _clip_axis_slope!(tree, base, slope + tree[1] - price, true)
        end
        if k < length(levels)
            gap = 2 * (levels[k + 1] - price)
            key = center - ends_a[k] + ends_b[k]
            _add_slope_jump!(tree, base + key - 1, 2 * gap)
            slope -= gap
        end
    end

    # Zero flow after the last level. A preceding optimal state is the
    # current state clamped to the two cut points saved during clipping.
    key = m + 1
    @inbounds for k in reverse(eachindex(levels))
        previous = clamp(key, lower[k], upper[k])
        lower[k] = key - previous
        key = previous
    end
    return lower
end

function _zero_axis_wasserstein_cost(x, y, direction, a, b, pairs, n, m)
    coordinates = _axis_integer_coordinates(x, y, direction)
    isnothing(coordinates) && return nothing
    a_int, b_int, scale = coordinates
    a_order, b_order = sortperm(a_int), sortperm(b_int)
    levels, ends_a, ends_b = _axis_level_groups(a_int[a_order], b_int[b_order])
    edits = _axis_transport_edits(levels, ends_a, ends_b)
    keep_a, keep_b = Int[], Int[]
    sizehint!(keep_a, length(a_order))
    sizehint!(keep_b, length(b_order))
    prev_a, prev_b = 0, 0
    cost = Int128(0)
    @inbounds for k in eachindex(edits)
        edit = edits[k]
        imbalance = (ends_a[k] - prev_a) - (ends_b[k] - prev_b)
        # The deletion price has slope 1/2 along the axis. Sending a unit
        # to a different level for deletion always costs more than deleting it here.
        -max(imbalance, 0) <= edit <= max(-imbalance, 0) || return nothing
        append!(keep_a, @view a_order[(prev_a + 1):(ends_a[k] - max(-edit, 0))])
        append!(keep_b, @view b_order[(prev_b + 1):(ends_b[k] - max(edit, 0))])
        cost += Int128(abs(edit)) * levels[k]
        prev_a, prev_b = ends_a[k], ends_b[k]
    end
    length(keep_a) == length(keep_b) || return nothing
    @inbounds for (i, j) in zip(keep_a, keep_b)
        cost += 2 * abs(a_int[i] - b_int[j])
        isnothing(pairs) || _diagram_pair!(pairs, n, m, a.ids[i], b.ids[j])
    end
    return Float64(cost) / (2 * scale)
end

function _wasserstein_point_groups(points)
    groups = Vector{Int}[]
    indices = Dict{Tuple{Float64,Float64},Int}()
    @inbounds for i in eachindex(points.ids)
        key = (points.births[i], points.deaths[i])
        group = get(indices, key, 0)
        if iszero(group)
            length(groups) == 256 && return nothing
            push!(groups, [i])
            indices[key] = length(groups)
        else
            push!(groups[group], i)
        end
    end
    return groups
end

# The last row supplies diagonal copies of the columns, and the last column
# accepts diagonal copies of the rows. Their mutual edge balances paired mass.
# Send whole units of multiplicity along each shortest residual path.
function _wasserstein_transport(costs, supply, demand)
    m, n = size(costs)
    flow = zeros(Int, m, n)
    potential = zeros(n + m)
    sink_potential = 0.0
    distance = similar(potential)
    predecessor = zeros(Int, n + m)
    settled = Vector{Bool}(undef, n + m)
    remaining = sum(supply)
    @inbounds while remaining > 0
        fill!(distance, Inf)
        fill!(settled, false)
        for i in 1:n
            if supply[i] > 0
                distance[i] = -potential[i]
                predecessor[i] = 0
            end
        end
        terminal, last_col = Inf, 0
        while true
            nearest, node = terminal, 0
            for k in eachindex(distance)
                if !settled[k] && distance[k] < nearest
                    nearest, node = distance[k], k
                end
            end
            iszero(node) && break
            settled[node] = true
            base = nearest + potential[node]
            if node <= n
                row_costs = @view costs[:, node]
                for j in 1:m
                    k = n + j
                    value = base + row_costs[j] - potential[k]
                    if !settled[k] && value < distance[k]
                        distance[k] = value
                        predecessor[k] = node
                    end
                end
            else
                j = node - n
                value = base - sink_potential
                if demand[j] > 0 && value < terminal
                    terminal, last_col = value, j
                end
                for i in 1:n
                    if !settled[i] && flow[j, i] > 0
                        value = base - costs[j, i] - potential[i]
                        if value < distance[i]
                            distance[i] = value
                            predecessor[i] = node
                        end
                    end
                end
            end
        end
        # A diagonal route always exists for the remaining mass. Clipping the
        # labels at the sink distance also updates nodes skipped by the search.
        iszero(last_col) && return nothing
        for k in eachindex(potential)
            potential[k] += min(terminal, distance[k])
        end
        sink_potential += terminal

        amount = demand[last_col]
        j = last_col
        i = predecessor[n + j]
        while !iszero(predecessor[i])
            j = predecessor[i] - n
            amount = min(amount, flow[j, i])
            i = predecessor[n + j]
        end
        amount = min(amount, supply[i])
        supply[i] -= amount
        demand[last_col] -= amount
        remaining -= amount

        j = last_col
        while true
            i = predecessor[n + j]
            flow[j, i] += amount
            iszero(predecessor[i]) && break
            j = predecessor[i] - n
            flow[j, i] -= amount
        end
    end
    return flow
end

function _grouped_wasserstein_matches(rows, cols)
    row_groups = _wasserstein_point_groups(rows)
    isnothing(row_groups) && return nothing
    col_groups = _wasserstein_point_groups(cols)
    isnothing(col_groups) && return nothing
    n, m = length(row_groups), length(col_groups)
    # Leave room for searches through the grouped graph when multiplicities
    # are small relative to its number of vertices.
    compression = (length(rows.ids) ÷ n) * (length(cols.ids) ÷ m)
    compression >= 4 * (n + m) || return nothing

    costs = Matrix{Float64}(undef, m + 1, n + 1)
    @inbounds for i in 1:n
        row = first(row_groups[i])
        diagonal = rows.diagonal[row]
        for j in 1:m
            col = first(col_groups[j])
            pair = _wasserstein_pair_cost(
                rows.births[row] - cols.births[col], rows.deaths[row] - cols.deaths[col], Val(2)
            )
            costs[j, i] = pair < diagonal + cols.diagonal[col] ? pair : Inf
        end
        costs[end, i] = diagonal
    end
    @inbounds for j in 1:m
        costs[j, end] = cols.diagonal[first(col_groups[j])]
    end
    costs[end, end] = 0.0
    supply = [length.(row_groups); length(cols.ids)]
    demand = [length.(col_groups); length(rows.ids)]
    flow = _wasserstein_transport(costs, supply, demand)
    isnothing(flow) && return nothing

    assignment = zeros(Int, length(rows.ids))
    col_end = zeros(Int, m)
    @inbounds for i in 1:n
        k = 0
        for j in 1:m
            for _ in 1:flow[j, i]
                k += 1
                col_end[j] += 1
                assignment[row_groups[i][k]] = col_groups[j][col_end[j]]
            end
        end
    end
    return assignment
end
