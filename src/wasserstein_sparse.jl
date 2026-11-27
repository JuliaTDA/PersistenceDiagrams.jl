struct _WassersteinBox
    min_birth::Float64
    max_birth::Float64
    min_death::Float64
    max_death::Float64
    max_diagonal::Float64
end

function _wasserstein_boxes(births, deaths, diagonal)
    block = 32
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
            for j in first:min(first + block - 1, length(births))
                cost = _wasserstein_pair_cost(b - births[j], d - deaths[j], power)
                weight = cost - (a + diagonal[j])
                if weight < 0
                    if !isnothing(edges)
                        edges[1][slot] = Int32(j)
                        edges[2][slot] = weight
                    end
                    slot += 1
                end
            end
        end
        # Skip the finished subtree and advance to the next right sibling.
        node = (node >>> trailing_ones(node)) + 1
        node == 1 && return slot
    end
end

function _sparse_wasserstein_graph(rows, cols, power, max_edges)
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
    targets = Vector{Int32}(undef, count)
    weights = Vector{Float64}(undef, count)
    @inbounds for i in 1:n
        _sparse_wasserstein_row!(
            (targets, weights), offsets[i], rows, i, geometry, power
        )
    end
    return offsets, targets, weights, order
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

# All diagonal costs are charged initially. A real edge refunds the sum of
# the two diagonal costs and charges the pair cost. Every row also has a
# private, zero-cost deletion edge. Free columns and deletion edges end an
# augmenting path, so only occupied real columns need heap entries.
function _sparse_shortest_assignment(offsets, targets, weights, m)
    n = length(offsets) - 1
    row_dual, col_dual = zeros(n), zeros(m)
    row_match, col_match = zeros(Int, n), zeros(Int, m)
    predecessor = Vector{Int}(undef, m)
    visited = Vector{Int}(undef, min(n, m))
    distance = Vector{Float64}(undef, m)
    heap = Vector{Int}(undef, m)
    positions, seen = Vector{Int}(undef, m), zeros(Int, m)
    @inbounds for root in 1:n
        i, drop_row, sink = root, root, 0
        pending, reached = 0, 0
        current, terminal = 0.0, 0.0
        while true
            base = current - row_dual[i]
            if base < terminal
                terminal, sink, drop_row = base, 0, i
            end
            for edge in offsets[i]:(offsets[i + 1] - 1)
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
    assignment = _sparse_shortest_assignment(offsets, targets, weights, m)
    @inbounds for i in eachindex(assignment)
        j = assignment[i]
        iszero(j) || (assignment[i] = order[j])
    end
    return assignment
end
