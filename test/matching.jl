using TDAPersistenceDiagrams
using Test

using TDAPersistenceDiagrams:
    BottleneckGraph,
    _adjacency_matrix,
    _depth_layers,
    _augmenting_paths,
    _augment!,
    _hopcroft_karp!

@testset "_adjacency_matrix" begin
    diag1 = PersistenceDiagram([(1, 2), (1, Inf)])
    diag2 = PersistenceDiagram([(3, 4), (5, 10), (7, Inf)])

    @test _adjacency_matrix(diag1, diag2) == [
        # 1,2 1,∞ 3.5,3.5 7.5,7.5 ∞,∞
        2.0 Inf 0.5 Inf Inf  # 3,4
        8.0 Inf Inf 2.5 Inf  # 5,10
        Inf 6.0 Inf Inf Inf  # 7,∞
        0.5 Inf 0.0 0.0 0.0  # 1.5,1.5
        Inf Inf 0.0 0.0 0.0  # ∞,∞
    ]

    @test _adjacency_matrix(diag1, diag2) == _adjacency_matrix(diag2, diag1)'
end

@testset "Hopcroft-Karp" begin
    adj = [
        1 1 9
        1 9 1
        9 9 2
    ]
    graph = BottleneckGraph(adj, [0, 0, 0], [0, 0, 0], Int[], 3)

    @test _depth_layers(graph, 2) == ([1, 1, 1], 1)
    @test _augmenting_paths(graph, 2) == [[1, 1], [3, 2]]

    graph = BottleneckGraph(adj, [1, 0, 2], [1, 3, 0], Int[], 3)
    @test _depth_layers(graph, 2) == ([1, 2, 3], 3)
    @test _augmenting_paths(graph, 2) == [[2, 1, 1, 2, 3, 3]]
    _augment!(graph, [2, 1, 1, 2, 3, 3])
    @test graph.match_left == [2, 1, 3]
    @test graph.match_right == [2, 1, 3]

    graph = BottleneckGraph(adj, [0, 0, 0], [0, 0, 0], Int[], 3)
    @test _hopcroft_karp!(graph, 2) == ([1 => 2, 2 => 1, 3 => 3], true)
    @test _hopcroft_karp!(graph, 1) == ([1 => 1, 3 => 2], false)
end

@testset "Bottleneck basics" begin
    diag1 = PersistenceDiagram([(1, 2), (5, 8)])
    diag2 = PersistenceDiagram([(1, 2), (3, 4), (5, 10)])

    m = Bottleneck()(diag1, diag2; matching=true)
    @test matching(m) == [(5, 8) => (5, 10)]
    @test matching(m; bottleneck=false) ==
        [(1, 2) => (1, 2), (3.5, 3.5) => (3, 4), (5, 8) => (5, 10)]
    @test weight(m) ≡ 2.0
    @test Bottleneck()(diag1, diag2) ≡ 2.0
    @test Bottleneck()(diag1, diag2) == weight(matching(Bottleneck(), diag2, diag1))

    @test weight(Bottleneck(), diag1, diag1) ≡ 0.0
end

@testset "Geometric bottleneck search" begin
    function check_assignment(left, right, distance)
        result = matching(Bottleneck(), left, right)
        n = length(left) + length(right)
        @test weight(result) === distance
        @test first.(result.matching) == 1:n
        @test sort!(last.(result.matching)) == 1:n
        costs = _adjacency_matrix(left, right)
        @test maximum(costs[j, i] for (i, j) in result.matching) === distance
        @test !isempty(matching(result))
        return result
    end

    # The left bar can initially use the first right bar. Exposing that
    # optional bar allows the second, required right bar to use the match.
    left = PersistenceDiagram(vcat([(0.0, 4.0)], fill((8.0, 8.0), 64)))
    right = PersistenceDiagram([(1.0, 3.0), (1.0, 5.0)])
    @test Bottleneck()(left, right) === 1.0
    @test Bottleneck()(PersistenceDiagram(left[1:8]), right) === 1.0
    check_assignment(left, right, 1.0)
    check_assignment(right, left, 1.0)

    # The diagonal cost uses the floating-point midpoint, including rounding
    # at the smallest positive distance.
    tiny = nextfloat(0.0)
    left = PersistenceDiagram(fill((0.0, tiny), 64))
    right = PersistenceDiagram(Tuple{Float64,Float64}[])
    @test Bottleneck()(left, right) === tiny
    check_assignment(left, right, tiny)
    check_assignment(right, left, tiny)

    # Nonidentical two-dimensional diagrams can also attain a subnormal
    # radius. A tied interval and an extra diagonal must both be covered.
    left_points = [(4i * tiny, (4i + 6) * tiny) for i in 1:12]
    push!(left_points, left_points[3])
    right_points = reverse([(b + tiny, d + tiny) for (b, d) in left_points])
    push!(right_points, (0.0, 0.0))
    left, right = PersistenceDiagram(left_points), PersistenceDiagram(right_points)
    @test Bottleneck()(left, right) === tiny
    check_assignment(left, right, tiny)
    check_assignment(right, left, tiny)

    # A retained pair to an optional point may be reassigned to a required
    # point, even when it is on the first side visited by this probe.
    PD = TDAPersistenceDiagrams
    left_side = PD._BottleneckSide([(0.0, 2.0, 1.0), (0.0, 6.0, 3.0)])
    right_side = PD._BottleneckSide([(0.0, 4.0, 2.0)])
    left_side.matches[1] = right_side.matches[1] = 1
    @test PD._bottleneck_probe!(left_side, right_side, 2.0) === 0.0
    @test left_side.matches == [0, 1]

    # Infinite intervals are matched in sorted birth order.
    left = PersistenceDiagram([(Float64(i), Inf) for i in 64:-1:1])
    right = PersistenceDiagram([(Float64(i) + 0.5, Inf) for i in 1:64])
    @test Bottleneck()(left, right) === 0.5
    @test Bottleneck()(left, PersistenceDiagram(right[1:63])) === Inf
    check_assignment(left, right, 0.5)
    unequal = matching(Bottleneck(), left, PersistenceDiagram(right[1:63]))
    @test weight(unequal) === Inf && isempty(unequal)

    # A permutation changes the original indices, including for equal bars.
    pairs = [(Float64(i), Float64(i + 2)) for i in 1:10]
    push!(pairs, (2.0, 4.0), (1.0, Inf))
    left = PersistenceDiagram(pairs)
    right = PersistenceDiagram(reverse(pairs))
    check_assignment(left, right, 0.0)

    # The essential class determines the radius, so the finite bars can
    # all use the diagonal even when the diagrams have different sizes.
    left = PersistenceDiagram(vcat(fill((0.0, 1.0), 12), [(3.0, Inf)]))
    right = PersistenceDiagram([(13.0, Inf), (1.0, 2.0)])
    check_assignment(left, right, 10.0)

    # Both left intervals can reach the sole right interval, but only the
    # shorter left interval may use the diagonal at the optimum radius.
    for point in (d -> (0.0, d), d -> (-d, 0.0))
        left = PersistenceDiagram(point.(vcat([1.75, 2.5], zeros(6))))
        right = PersistenceDiagram([point(2.25)])
        @test Bottleneck()(left, right) === 0.875
        check_assignment(left, right, 0.875)
        check_assignment(right, left, 0.875)
    end
end

@testset "Wasserstein basics" begin
    diag1 = PersistenceDiagram([(1, 2), (5, 8)])
    diag2 = PersistenceDiagram([(1, 2), (3, 4), (5, 10)])

    m = Wasserstein()(diag1, diag2; matching=true)
    @test matching(m) == [(1, 2) => (1, 2), (3.5, 3.5) => (3, 4), (5, 8) => (5, 10)]
    @test weight(m) ≡ 2.5
    @test Wasserstein()(diag1, diag2) ≡ 2.5
    @test weight(matching(Wasserstein(2), diag1, diag2)) ≡ √(0.25 + 4)
    for i in 1:3
        @test Wasserstein(i)(diag1, diag2) ≡ Wasserstein(i)(diag2, diag1)
    end

    @test weight(Wasserstein(), diag1, diag1) ≡ 0.0
end

@testset "Compact Wasserstein assignment" begin
    left = PersistenceDiagram(
        vcat([(9.0, Inf), (0.0, 4.0), (-2.0, Inf), (20.0, 22.0)], fill((50.0, 50.0), 6))
    )
    right = PersistenceDiagram([(-1.0, Inf), (1.0, 5.0), (7.0, Inf), (-20.0, -18.0)])
    for (p, q) in ((1, Inf), (2, 2), (3, 1.5))
        distance = Wasserstein(p, q)
        # One finite pair, two diagonal projections, and two essential pairs.
        expected = (3 * (2^(1 / q))^p + 1 + 2^p)^(1 / p)
        padded = PersistenceDiagram(vcat(right, fill(PersistenceInterval(50.0, 50.0), 6)))
        for (a, b) in ((left, right), (right, left), (left, padded))
            result = matching(distance, a, b)
            n = length(a) + length(b)
            @test first.(result.matching) == 1:n
            @test sort!(last.(result.matching)) == 1:n
            costs = _adjacency_matrix(a, b, Float64(p), Float64(q))
            @test sum(costs[j, i] for (i, j) in result.matching)^(1 / p) ≈ expected
            @test weight(result) ≈ expected
            @test distance(a, b) === weight(result)
        end
    end
end

@testset "Rectangular Wasserstein column selection" begin
    PD = TDAPersistenceDiagrams
    w = Wasserstein(2, 2)
    left = PersistenceDiagram([(i / 1024, 1.0 + i / 1024 + (i % 3) / 32) for i in 1:64])
    right = PersistenceDiagram([(i / 4096, 1.0 + i / 4096 + (i % 7) / 32) for i in 1:512])
    rows, cols = PD._wasserstein_points(left, w), PD._wasserstein_points(right, w)
    costs = PD._wasserstein_costs(rows, cols, w, Val(true))
    selected = PD._rectangular_wasserstein_columns(rows, cols, length(right))
    for i in eachindex(left)
        threshold = partialsort(costs[:, i], length(left))
        @test count(j -> costs[j, i] <= threshold, selected) >= length(left)
    end
    reference = PD._shortest_assignment(costs)
    result = PD._dense_wasserstein_matches(rows, cols, w)
    objective(pairs) = sum(costs[j, i] for (i, j) in enumerate(pairs))
    @test objective(result) ≈ objective(reference)
    @test length(unique(result)) == length(left)

    duplicate = PersistenceDiagram(fill((0.0, 2.0), 512))
    cols = PD._wasserstein_points(duplicate, w)
    @test length(PD._rectangular_wasserstein_columns(rows, cols, 64)) == 64
    @test isnothing(PD._rectangular_wasserstein_columns(rows, cols, 63))
end

@testset "Wasserstein transport with repeated intervals" begin
    PD = TDAPersistenceDiagrams
    # The second group displaces two units of the first group's flow.
    @test PD._wasserstein_transport([0.0 1.0; 1.0 100.0], [3, 2], [3, 2]) == [1 2; 2 0]

    repeated = PersistenceDiagram(vcat(fill((0.0, 4.0), 128), fill((-8.0, -6.0), 128),
        fill((0.0, 0.0), 8), [(4.0, Inf)]))
    other = PersistenceDiagram(vcat(fill((1.0, 5.0), 96), fill((20.0, 22.0), 256),
        [(5.0, Inf)]))
    axis_left = PersistenceDiagram(vcat(fill((0.0, 100.0), 128), fill((-1.0, 100.0), 128)))
    axis_right = PersistenceDiagram(vcat(fill((0.0, 100.0), 128), fill((1.0, 100.0), 128)))
    w = Wasserstein(2, 2)
    for (a, b, expected) in ((repeated, other, sqrt(1217.0)), (axis_left, axis_right, 16.0))
        rows, cols = PD._wasserstein_points(a, w), PD._wasserstein_points(b, w)
        @test !isnothing(PD._grouped_wasserstein_matches(rows, cols))
        for (left, right) in ((a, b), (b, a))
            result = matching(w, left, right)
            n = length(left) + length(right)
            @test first.(result.matching) == 1:n
            @test sort!(last.(result.matching)) == 1:n
            @test weight(result) ≈ expected
            @test w(left, right) === weight(result)
            costs = _adjacency_matrix(left, right, 2.0, 2.0)
            @test sum(costs[j, i] for (i, j) in result.matching) ≈ expected^2
        end
    end
end

@testset "Ordered Wasserstein matching" begin
    for interval in (x -> (4.0, 4.0 + x), x -> (-x, 0.0))
        a = interval.([mod(17i, 73) / 8 for i in 1:34])
        b = interval.([mod(31i, 67) / 8 for i in 1:65])
        insert!(a, 4, (2.0, Inf))
        insert!(b, 11, (2.25, Inf))
        left, right = PersistenceDiagram(a), PersistenceDiagram(b)
        for (p, q) in ((1, Inf), (1, 2), (2, 1), (2, 2))
            metric = Wasserstein(p, q)
            costs = _adjacency_matrix(left, right, Float64(p), Float64(q))
            reference = TDAPersistenceDiagrams.hungarian(costs)[1]
            expected = sum(costs[i, j] for (i, j) in enumerate(reference))^(1 / p)
            for (x, y) in ((left, right), (right, left))
                result = matching(metric, x, y)
                n = length(x) + length(y)
                @test first.(result.matching) == 1:n
                @test sort!(last.(result.matching)) == 1:n
                @test weight(result) ≈ expected
                @test metric(x, y) === weight(result)
                full = _adjacency_matrix(x, y, Float64(p), Float64(q))
                @test sum(full[j, i] for (i, j) in result.matching)^(1 / p) ≈ expected
            end
        end
    end

    # An endpoint outside the integer grid still contributes its diagonal cost.
    right = PersistenceDiagram(fill((0.0, 0x1p20), 32))
    left = PersistenceDiagram(vcat([(0.0, 0x1p-80)], fill((0.0, 0x1p20), 32)))
    @test Wasserstein()(left, right) === 0x1p-81
    result = matching(Wasserstein(), left, right)
    @test weight(result) === 0x1p-81
    @test first(result.matching) == (1 => length(right) + 1)
end

@testset "Binned sparse Wasserstein assignment" begin
    PD = TDAPersistenceDiagrams
    tiny = nextfloat(0.0)
    for (offsets, targets, weights, expected, columns) in (
        ([1, 4, 6, 6, 8, 9], Int32[1, 2, 3, 1, 2, 2, 3, 1],
            [-5.0, -5.0, -4.0, -8.0, -7.0, -7.0, -9.0, -tiny], [2, 1, 0, 3, 0], 3),
        ([1, 3, 5], Int32[1, 2, 1, 2], [-tiny, -2tiny, -3tiny, -tiny], [2, 1], 2),
    )
        bins, minima = PD._bin_wasserstein_rows!(offsets, targets, weights)
        @test PD._sparse_shortest_assignment(bins, targets, weights, columns, minima) == expected
    end
end

@testset "Independent sparse Wasserstein column ranges" begin
    PD = TDAPersistenceDiagrams
    offsets = [1, 3, 5, 7, 9, 9]
    targets = Int32[6, 7, 1, 2, 6, 7, 1, 2]
    weights = [-1.0, -1.0, -1.0, -1.0, -2.0, -3.0, -2.0, -3.0]
    order = PD._wasserstein_component_order(offsets, targets, 7)
    @test order == [5, 2, 4, 1, 3]
    bins, minima = PD._bin_wasserstein_rows!(offsets, targets, weights)
    expected = [6, 1, 7, 2, 0]
    @test PD._sparse_shortest_assignment(bins, targets, weights, 7, minima) == expected
    @test PD._sparse_shortest_assignment(bins, targets, weights, 7, minima, order) == expected
    @test PD._wasserstein_component_order([1, 3, 5, 7], Int32[1, 5, 4, 8, 2, 3], 8) === nothing
end

@testset "Sparse Wasserstein graph leaves" begin
    PD = TDAPersistenceDiagrams
    a = PersistenceDiagram([(0.0, 4.0), (34.0, 35.0), (100.0, 102.0)])
    b = PersistenceDiagram(vcat(
        [(i / 64, 4 + i / 64) for i in 32:-1:1],
        [(Float64(i), i + 0.25) for i in 64:-1:32],
        [(100.125, 102.125), (100.25, 101.0), (101.75, 102.0)],
    ))
    for (metric, power) in ((Wasserstein(), Val(1)), (Wasserstein(2, 2), Val(2)))
        rows = PD._wasserstein_points(a, metric)
        cols = PD._wasserstein_points(b, metric)
        order = sortperm(cols.births)
        offsets = [1]
        targets = Int32[]
        weights = Float64[]
        for i in eachindex(rows.ids)
            for (j, k) in enumerate(order)
                cost = PD._wasserstein_pair_cost(
                    rows.births[i] - cols.births[k], rows.deaths[i] - cols.deaths[k], power
                )
                weight = cost - (rows.diagonal[i] + cols.diagonal[k])
                if weight < 0
                    push!(targets, j)
                    push!(weights, weight)
                end
            end
            push!(offsets, length(weights) + 1)
        end
        graph = PD._sparse_wasserstein_graph(rows, cols, power, length(weights))
        @test isequal(graph, (offsets, targets, weights, order))
        @test PD._sparse_wasserstein_graph(rows, cols, power, length(weights) - 1) === nothing
    end
end

@testset "Sparse Wasserstein column index width" begin
    PD = TDAPersistenceDiagrams
    metric = Wasserstein()
    for (m, I) in ((Int(typemax(UInt16)), UInt16), (Int(typemax(UInt16)) + 1, Int32))
        a = PersistenceDiagram([(4.0m, 4.0m + 1)])
        b = PersistenceDiagram([(4.0i, 4.0i + 1) for i in 1:m])
        rows = PD._wasserstein_points(a, metric)
        cols = PD._wasserstein_points(b, metric)
        offsets, targets, weights, order = PD._sparse_wasserstein_graph(rows, cols, Val(1), 1)
        @test only(targets) === I(m)
        bins, minima = PD._bin_wasserstein_rows!(offsets, targets, weights)
        @test PD._sparse_shortest_assignment(bins, targets, weights, m, minima) == [m]
    end
end

@testset "Sparse Wasserstein matching" begin
    PD = TDAPersistenceDiagrams
    # A later row can take an occupied column and move its owner to the diagonal.
    @test PD._sparse_shortest_assignment(
        [1, 2, 4, 5], Int32[1, 1, 2, 2], [-2.0, -15.0, -3.0, -8.0], 2
    ) == [0, 1, 2]

    a = [(0.0, 2.0), (4.0, 8.0), (10.0, 10.5), (10.0, 10.5)]
    b = [(0.5, 2.25), (4.0, 8.0), (10.25, 10.75), (19.0, 20.0), (20.0, 20.5)]
    repeats = 128
    l = [(x + 64k, y + 64k) for k in 1:repeats for (x, y) in a]
    r = [(x + 64k, y + 64k) for k in repeats:-1:1 for (x, y) in b]
    insert!(l, 6, (-3.0, Inf))
    insert!(l, 12, (1.0, Inf))
    insert!(r, 15, (3.0, Inf))
    insert!(r, 30, (-4.0, Inf))
    left, right = PersistenceDiagram(l), PersistenceDiagram(r)
    for metric in (Wasserstein(), Wasserstein(2, 2))
        p, q = metric.p, metric.q
        costs = _adjacency_matrix(PersistenceDiagram(a), PersistenceDiagram(b), p, q)
        reference = PD.hungarian(costs)[1]
        local_cost = sum(costs[i, j] for (i, j) in enumerate(reference))
        expected = (repeats * local_cost + 1 + 2^p)^(1 / p)
        for (x, y) in ((left, right), (right, left))
            result = matching(metric, x, y)
            n = length(x) + length(y)
            @test first.(result.matching) == 1:n
            @test sort!(last.(result.matching)) == 1:n
            @test weight(result) ≈ expected
            @test metric(x, y) === weight(result)
            pair_cost = sum(PD._distance(i, j, q)^p for (i, j) in matching(result))
            @test pair_cost^(1 / p) ≈ expected
        end
    end
end

@testset "Empty diagrams" begin
    diag = PersistenceDiagram([])

    @test Wasserstein()(diag,diag; matching = false) ≡ 0.0
    @test Bottleneck()(diag,diag; matching = false) ≡ 0.0

end

@testset "Infinite intervals" begin
    diag1 = PersistenceDiagram([(1, 2), (5, 8), (1, Inf)])
    diag2 = PersistenceDiagram([(1, 2), (3, 4), (5, 10)])
    diag3 = PersistenceDiagram([(1, 2), (3, 4), (5, 10), (1, Inf)])
    diag4 = PersistenceDiagram([(1, Inf)])
    diag5 = PersistenceDiagram([(2, Inf)])

    for Distance in (Bottleneck(), Wasserstein(), Wasserstein(2))
        @test Distance(diag1, diag2) ≡ Inf
        @test Distance(diag2, diag1) ≡ Inf
        @test weight(Distance(diag1, diag2; matching=true)) ≡ Inf
        @test isempty(matching(Distance, diag1, diag2))
        @test Distance(diag1, diag1) == 0
        @test 0 < Distance(diag1, diag3) < Inf
        @test Distance(diag4, diag5) == 1
    end
end

@testset "Different sizes" begin
    diag1 = PersistenceDiagram(vcat((90, 100), [(i, i + 1) for i in 1:100]))
    diag2 = PersistenceDiagram([(100, 110)])

    @test Bottleneck()(diag1, diag2) == 5.0
    @test Bottleneck()(diag2, diag1) == 5.0
    @test Wasserstein()(diag1, diag2) == 60
    @test Wasserstein()(diag2, diag1) == 60
    @test Wasserstein(2)(diag1, diag2) == √75
    @test Wasserstein(2)(diag2, diag1) == √75
end

@testset "Collections" begin
    diags1 = [
        PersistenceDiagram([(1, 2), (5, 8), (1, Inf)]),
        PersistenceDiagram(vcat((90, 100), [(i, i + 1) for i in 1:100])),
    ]
    diags2 = [
        PersistenceDiagram([(1, 2), (3, 4), (5, 10), (1, Inf)]),
        PersistenceDiagram([(100, 110)]),
    ]

    @test Bottleneck()(diags1, diags2) == 5.0
    @test Bottleneck()(diags1, diags2; matching=true)[2] isa TDAPersistenceDiagrams.Matching
    @test Wasserstein()(diags1, diags2) == 62.5
    @test weight(Wasserstein(3)(diags1, diags2; matching=true)[1]) ==
        Wasserstein(3)(diags1[1], diags2[1])

    @test_throws ArgumentError Bottleneck()(diags1[1:1], diags2)
    @test_throws ArgumentError Wasserstein()(diags1, diags2[2:2])
end

@testset "SlicedWasserstein" begin
    diag1 = PersistenceDiagram([(1, 2), (5, 8)])
    diag2 = PersistenceDiagram([(1, 2), (3, 4), (5, 10)])
    empty = PersistenceDiagram(PersistenceInterval[])

    @testset "constructor" begin
        @test SlicedWasserstein() isa TDAPersistenceDiagrams.MatchingDistance
        @test SlicedWasserstein().slices == 50
        @test SlicedWasserstein(; slices=10).slices == 10
        @test_throws ArgumentError SlicedWasserstein(; slices=0)
        @test_throws ArgumentError SlicedWasserstein(; slices=-1)
    end

    @testset "self distance is zero" begin
        @test SlicedWasserstein()(diag1, diag1) == 0.0
        @test SlicedWasserstein()(diag2, diag2) == 0.0
        @test SlicedWasserstein(; slices=13)(diag2, diag2) == 0.0
    end

    @testset "symmetry" begin
        @test SlicedWasserstein()(diag1, diag2) == SlicedWasserstein()(diag2, diag1)
        @test SlicedWasserstein(; slices=7)(diag1, diag2) ==
            SlicedWasserstein(; slices=7)(diag2, diag1)
    end

    @testset "non-negativity and positivity for distinct diagrams" begin
        @test SlicedWasserstein()(diag1, diag2) > 0
    end

    @testset "hand-computable example" begin
        # A single point (0, 2) versus an empty diagram. Its diagonal projection is the
        # midlife point (1, 1). For a direction θ, the point projects to 2sinθ and the
        # diagonal point to cosθ + sinθ, so the per-slice L1 distance is |sinθ - cosθ|.
        # With `slices=2` the directions are θ = -π/2 and θ = 0, giving |−1−0| = 1 and
        # |0−1| = 1. The Riemann step π/slices cancels the integral's 1/π factor.
        point = PersistenceDiagram([(0.0, 2.0)])
        @test SlicedWasserstein(; slices=2)(point, empty) ≈ 1.0

        # Two equal single-point diagrams are at distance zero regardless of slices.
        @test SlicedWasserstein(; slices=2)(point, point) == 0.0
    end

    @testset "qualitatively tracks Wasserstein-1" begin
        # Moving one point further away should only increase the sliced distance.
        near = PersistenceDiagram([(1, 2), (5, 8.1)])
        far = PersistenceDiagram([(1, 2), (5, 20.0)])
        @test SlicedWasserstein()(diag1, near) < SlicedWasserstein()(diag1, far)
        # Closer to itself than to a different diagram.
        @test SlicedWasserstein()(diag1, near) < SlicedWasserstein()(diag1, diag2) ||
            SlicedWasserstein()(diag1, near) < SlicedWasserstein()(near, diag2)
    end

    @testset "empty diagrams" begin
        @test SlicedWasserstein()(empty, empty) == 0.0
        @test SlicedWasserstein()(empty, diag2) > 0
        # Distance between empty and non-empty is symmetric.
        @test SlicedWasserstein()(empty, diag2) == SlicedWasserstein()(diag2, empty)
    end

    @testset "infinite intervals are ignored" begin
        inf1 = PersistenceDiagram([(1, 2), (5, 8), (1, Inf)])
        @test SlicedWasserstein()(inf1, diag2) == SlicedWasserstein()(diag1, diag2)
        only_inf = PersistenceDiagram([(1, Inf)])
        @test SlicedWasserstein()(only_inf, empty) == 0.0
    end

    @testset "determinism and stability with more slices" begin
        # Evenly spaced (non-random) angles make the result reproducible.
        @test SlicedWasserstein(; slices=20)(diag1, diag2) ==
            SlicedWasserstein(; slices=20)(diag1, diag2)
        # The approximation stabilizes as the number of slices grows.
        v50 = SlicedWasserstein(; slices=50)(diag1, diag2)
        v100 = SlicedWasserstein(; slices=100)(diag1, diag2)
        v200 = SlicedWasserstein(; slices=200)(diag1, diag2)
        @test abs(v100 - v200) < abs(v50 - v200)
        @test abs(v100 - v200) < 1e-2
    end

    @testset "no matching" begin
        @test_throws ArgumentError SlicedWasserstein()(diag1, diag2; matching=true)
        @test_throws ArgumentError matching(SlicedWasserstein(), diag1, diag2)
    end

    @testset "collections sum over pairs" begin
        diags1 = [diag1, diag2]
        diags2 = [diag2, diag1]
        @test SlicedWasserstein()(diags1, diags2) ≈
            SlicedWasserstein()(diag1, diag2) + SlicedWasserstein()(diag2, diag1)
        @test_throws ArgumentError SlicedWasserstein()(diags1, diags2[1:1])
    end
end
