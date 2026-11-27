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
