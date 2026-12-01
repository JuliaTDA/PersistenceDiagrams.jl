struct _WassersteinBox
    min_birth::Float64
    max_birth::Float64
    min_death::Float64
    max_death::Float64
    max_diagonal::Float64
end

const _WASSERSTEIN_LEAF_SIZE = 8sizeof(UInt32)

function _wasserstein_boxes(births, deaths, diagonal)
    block = _WASSERSTEIN_LEAF_SIZE
    blocks = cld(length(births), block)
    base = nextpow(2, blocks)
    empty = _WassersteinBox(Inf, -Inf, Inf, -Inf, -Inf)
    boxes = fill(empty, 2base - 1)
    @inbounds for i in 1:blocks
        lo = 1 + (i - 1) * block
        hi = min(i * block, length(births))
        min_death, max_death = extrema(@view deaths[lo:hi])
        boxes[base + i - 1] = _WassersteinBox(
            births[lo], births[hi], min_death, max_death, maximum(@view diagonal[lo:hi])
        )
    end
    @inbounds for i in (base - 1):-1:1
        left, right = boxes[2i], boxes[2i + 1]
        boxes[i] = _WassersteinBox(
            min(left.min_birth, right.min_birth),
            max(left.max_birth, right.max_birth),
            min(left.min_death, right.min_death),
            max(left.max_death, right.max_death),
            max(left.max_diagonal, right.max_diagonal),
        )
    end
    return boxes, base, block
end

@inline _wasserstein_leaf_cost(dx, dy, power) = _wasserstein_pair_cost(dx, dy, power)
# The sum is nonnegative. Keep the rounded square root and square while
# letting LLVM vectorize the leaf without a scalar domain check.
@inline _wasserstein_leaf_cost(dx, dy, ::Val{2}) =
    abs2(Core.Intrinsics.sqrt_llvm(abs2(dx) + abs2(dy)))

# Visit only boxes whose nearest possible pair beats the largest available
# diagonal budget. Both bounds use the same arithmetic as the leaf test.
function _sparse_wasserstein_row!(edges, slot, rows, i, geometry, power)
    @inbounds b, d, a = rows.births[i], rows.deaths[i], rows.diagonal[i]
    coords, boxes, base, block = geometry
    births, deaths, diagonal = coords
    node = 1
    @inbounds while true
        box = boxes[node]
        dx = max(box.min_birth - b, b - box.max_birth, 0.0)
        dy = max(box.min_death - d, d - box.max_death, 0.0)
        if _wasserstein_pair_cost(dx, dy, power) < a + box.max_diagonal
            if node < base
                node *= 2
                continue
            end
            first = 1 + (node - base) * block
            stop = min(first + block - 1, length(births))
            if isnothing(edges)
                @simd for j in first:stop
                    cost = _wasserstein_leaf_cost(b - births[j], d - deaths[j], power)
                    slot += (cost - (a + diagonal[j])) < 0
                end
            else
                targets, weights, scratch = edges
                mask = UInt32(0)
                @simd for j in first:stop
                    cost = _wasserstein_leaf_cost(b - births[j], d - deaths[j], power)
                    weight = cost - (a + diagonal[j])
                    k = j - first
                    scratch[k + 1] = weight
                    mask |= ifelse(weight < 0, UInt32(1) << k, UInt32(0))
                end
                count = stop - first + 1
                if mask == typemax(UInt32) >>> (block - count)
                    @simd for k in 0:(count - 1)
                        targets[slot + k] = first + k
                        weights[slot + k] = scratch[k + 1]
                    end
                    slot += count
                else
                    while !iszero(mask)
                        k = trailing_zeros(mask)
                        mask &= mask - UInt32(1)
                        targets[slot] = first + k
                        weights[slot] = scratch[k + 1]
                        slot += 1
                    end
                end
            end
        end
        # Skip the finished subtree and advance to the next right sibling.
        node = (node >>> trailing_ones(node)) + 1
        node == 1 && return slot
    end
end

function _sparse_wasserstein_graph(rows, cols, power, max_edges)
    index_type = length(cols.ids) <= typemax(UInt16) ? UInt16 : Int32
    return _sparse_wasserstein_graph(rows, cols, power, max_edges, index_type)
end

function _sparse_wasserstein_graph(rows, cols, power, max_edges, ::Type{I}) where {I}
    order = sortperm(cols.births)
    coords = (cols.births[order], cols.deaths[order], cols.diagonal[order])
    boxes, base, block = _wasserstein_boxes(coords...)
    geometry = (coords, boxes, base, block)
    n, m = length(rows.ids), length(cols.ids)
    if n >= 1024 && max_edges <= n * m ÷ 4
        # Detect packed inputs before scanning a quarter of the full matrix.
        saturated = all(1:(n ÷ 8):n) do i
            count = _sparse_wasserstein_row!(nothing, 0, rows, i, geometry, power)
            return count >= 3m ÷ 4
        end
        saturated && return nothing
    end
    offsets = Vector{Int}(undef, n + 1)
    offsets[1] = 1
    @inbounds for i in 1:n
        offsets[i + 1] = _sparse_wasserstein_row!(nothing, offsets[i], rows, i, geometry, power)
        offsets[i + 1] - 1 <= max_edges || return nothing
    end
    count = last(offsets) - 1
    targets = Vector{I}(undef, count)
    weights = Vector{Float64}(undef, count)
    scratch = Vector{Float64}(undef, block)
    @inbounds for i in 1:n
        _sparse_wasserstein_row!(
            (targets, weights, scratch), offsets[i], rows, i, geometry, power
        )
    end
    return offsets, targets, weights, order
end

# The targets are still sorted within each row. Overlapping column ranges
# must stay together, and disjoint ranges can be processed independently.
function _wasserstein_component_order(offsets, targets, m)
    rightmost = zeros(Int32, m)
    n = length(offsets) - 1
    @inbounds for i in 1:n
        first = offsets[i]
        stop = offsets[i + 1] - 1
        if first <= stop
            j = targets[first]
            rightmost[j] = max(rightmost[j], targets[stop])
        end
    end
    group = 0
    stop = Int32(0)
    @inbounds for j in 1:m
        last = rightmost[j]
        if j > stop && last >= j
            group += 1
        end
        stop = max(stop, last)
        rightmost[j] = group
    end
    group <= 1 && return nothing
    row_groups = Vector{Int32}(undef, n)
    @inbounds for i in 1:n
        first = offsets[i]
        row_groups[i] = first == offsets[i + 1] ? 0 : rightmost[targets[first]]
    end
    issorted(row_groups) && return nothing
    return sortperm(row_groups)
end

@inline function _assignment_heap_update!(heap, positions, distance, j, slot)
    @inbounds while slot > 1
        parent = slot >>> 1
        k = heap[parent]
        distance[k] <= distance[j] && break
        heap[slot] = k
        positions[k] = slot
        slot = parent
    end
    @inbounds heap[slot] = j
    @inbounds positions[j] = slot
    return nothing
end

@inline function _assignment_heap_pop!(heap, positions, distance, count)
    @inbounds begin
        first = heap[1]
        j = heap[count]
        count -= 1
        slot = 1
        while 2slot <= count
            child = 2slot
            if child < count && distance[heap[child + 1]] < distance[heap[child]]
                child += 1
            end
            k = heap[child]
            distance[j] <= distance[k] && break
            heap[slot] = k
            positions[k] = slot
            slot = child
        end
        heap[slot] = j
        positions[j] = slot
        positions[first] = 0
    end
    return first
end

const _WASSERSTEIN_WEIGHT_BINS = 16

@inline function _wasserstein_weight_bin(weight, scale)
    isfinite(scale) || return 1
    return max(1, _WASSERSTEIN_WEIGHT_BINS - unsafe_trunc(Int, weight * scale))
end

function _bin_wasserstein_rows!(offsets, targets, weights)
    n = length(offsets) - 1
    bins = _WASSERSTEIN_WEIGHT_BINS
    boundaries = Vector{Int}(undef, n * bins + 1)
    minima = fill(Inf, n * bins)
    cursor = Vector{Int}(undef, bins)
    largest = maximum(i -> offsets[i + 1] - offsets[i], 1:n)
    target_row = similar(targets, largest)
    weight_row = Vector{Float64}(undef, largest)
    @inbounds for i in 1:n
        start = offsets[i]
        stop = offsets[i + 1] - 1
        block = bins * (i - 1)
        floor_weight = minimum(@view(weights[start:stop]); init=0.0)
        scale = isfinite(floor_weight) ? (bins - 1.0) / floor_weight : NaN
        fill!(cursor, 0)
        for edge in start:stop
            weight = weights[edge]
            bin = _wasserstein_weight_bin(weight, scale)
            cursor[bin] += 1
            minima[block + bin] = min(minima[block + bin], weight)
        end
        # Bound every remaining bin, including across empty bins.
        for bin in (block + bins - 1):-1:(block + 1)
            minima[bin] = min(minima[bin], minima[bin + 1])
        end
        pos = 1
        for bin in 1:bins
            count = cursor[bin]
            boundaries[block + bin] = start + pos - 1
            cursor[bin] = pos
            pos += count
        end
        for edge in start:stop
            weight = weights[edge]
            bin = _wasserstein_weight_bin(weight, scale)
            dest = cursor[bin]
            target_row[dest] = targets[edge]
            weight_row[dest] = weight
            cursor[bin] += 1
        end
        len = stop - start + 1
        copyto!(targets, start, target_row, 1, len)
        copyto!(weights, start, weight_row, 1, len)
    end
    boundaries[end] = length(targets) + 1
    return boundaries, minima
end

# All diagonal costs are charged initially. A real edge refunds the sum of
# the two diagonal costs and charges the pair cost. Every row also has a
# private, zero-cost deletion edge. Free columns and deletion edges end an
# augmenting path, so only occupied real columns need heap entries.
function _sparse_shortest_assignment(offsets, targets, weights, m, minima=nothing, roots=nothing)
    bins = isnothing(minima) ? 1 : _WASSERSTEIN_WEIGHT_BINS
    n = (length(offsets) - 1) ÷ bins
    highest_dual = 0.0
    row_dual, col_dual = zeros(n), zeros(m)
    row_match, col_match = zeros(Int, n), zeros(Int, m)
    predecessor = Vector{Int}(undef, m)
    visited = Vector{Int}(undef, min(n, m))
    distance = Vector{Float64}(undef, m)
    heap = Vector{Int}(undef, m)
    positions, seen = Vector{Int}(undef, m), zeros(Int, m)
    @inbounds for root in (isnothing(roots) ? (1:n) : roots)
        i, drop_row, sink = root, root, 0
        pending, reached = 0, 0
        current, terminal = 0.0, 0.0
        while true
            base = current - row_dual[i]
            if base < terminal
                terminal, sink, drop_row = base, 0, i
            end
            first_bin = bins * (i - 1) + 1
            for bin in first_bin:(first_bin + bins - 1)
                # Use the same arithmetic as a relaxation. The bound tracks
                # increases in column potentials, including roundoff changes.
                if !isnothing(minima) && base + minima[bin] - highest_dual >= terminal
                    break
                end
                for edge in offsets[bin]:(offsets[bin + 1] - 1)
                    j = Int(targets[edge])
                    value = base + weights[edge] - col_dual[j]
                    value < terminal || continue
                    if iszero(col_match[j])
                        terminal, sink = value, j
                        predecessor[j] = i
                    elseif seen[j] != root
                        seen[j] = root
                        predecessor[j] = i
                        distance[j] = value
                        pending += 1
                        _assignment_heap_update!(heap, positions, distance, j, pending)
                    elseif positions[j] > 0 && value < distance[j]
                        predecessor[j] = i
                        distance[j] = value
                        _assignment_heap_update!(heap, positions, distance, j, positions[j])
                    end
                end
            end
            (iszero(pending) || terminal <= distance[heap[1]]) && break
            j = _assignment_heap_pop!(heap, positions, distance, pending)
            pending -= 1
            reached += 1
            visited[reached] = j
            current, i = distance[j], col_match[j]
        end
        row_dual[root] += terminal
        for k in 1:reached
            j = visited[k]
            delta = terminal - distance[j]
            row_dual[col_match[j]] += delta
            col_dual[j] -= delta
            if !isnothing(minima)
                highest_dual = max(highest_dual, col_dual[j])
            end
        end
        j = sink
        if iszero(j)
            j = row_match[drop_row]
            row_match[drop_row] = 0
        end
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

function _sparse_wasserstein_matches(rows, cols, w)
    n, m = length(rows.ids), length(cols.ids)
    n >= 128 && m >= 512 && m <= typemax(Int32) || return nothing
    power = if w.p == 1 && w.q === Inf
        Val(1)
    elseif w.p == 2 && w.q == 2
        Val(2)
    else
        return nothing
    end
    graph = _sparse_wasserstein_graph(rows, cols, power, n * m ÷ 4)
    isnothing(graph) && return nothing
    offsets, targets, weights, order = graph
    # The extra pass pays off when augmenting paths have many candidate edges.
    assignment = if n >= 1024 && length(weights) >= 64n
        roots = _wasserstein_component_order(offsets, targets, m)
        bins, minima = _bin_wasserstein_rows!(offsets, targets, weights)
        _sparse_shortest_assignment(bins, targets, weights, m, minima, roots)
    else
        _sparse_shortest_assignment(offsets, targets, weights, m)
    end
    @inbounds for i in eachindex(assignment)
        j = assignment[i]
        iszero(j) || (assignment[i] = order[j])
    end
    return assignment
end
