using TDAPersistenceDiagrams
using Test
using LinearAlgebra

using TDAPersistenceDiagrams: AbstractPersistenceKernel

@testset "Scale-space and persistence-weighted Gaussian reference formulas" begin
    x = PersistenceDiagram([(0.0, 2.0)])
    y = PersistenceDiagram([(1.0, 4.0)])
    empty = PersistenceDiagram(PersistenceInterval[])
    k = PersistenceScaleSpaceKernel(; sigma=0.7)
    expected = (exp(-5 / (8 * 0.7)) - exp(-17 / (8 * 0.7))) / (8π * 0.7)
    @test k(x, y) ≈ expected
    @test k(x, x) ≈ (1 - exp(-8 / (8 * 0.7))) / (8π * 0.7)
    @test k(x, empty) == 0
    @test k(PersistenceDiagram([(1.0, 1.0)]), y) == 0
    @test k(PersistenceDiagram([(0.0, Inf)]), y) == 0

    p = PersistenceWeightedGaussianKernel(; sigma=2, C=0.5, power=2)
    @test p(x, y) ≈ atan(0.5 * 2^2) * atan(0.5 * 3^2) * exp(-5 / 8)
    @test p(x, x) ≈ atan(2)^2
    @test p(empty, x) == 0
    @test p(PersistenceDiagram([(1.0, 1.0)]), x) == 0
    outer = PersistenceWeightedGaussianKernel(; sigma=2, C=0.5, power=2, bandwidth=0.3)
    @test outer(x, y) ≈ exp(-(p(x, x) + p(y, y) - 2p(x, y)) / (2 * 0.3^2))
    @test outer(empty, empty) == 1
    @test PersistenceWeightedGaussianKernel(; weight=persistence)(x, x) == 4
    @test_throws ArgumentError PersistenceWeightedGaussianKernel(; weight=x -> 1)(PersistenceDiagram([(1, 1)]), x)

    corpus = [empty, x, y, PersistenceDiagram([(0, 3), (4, 8)]),
              PersistenceDiagram([(0.2, 3.1), (4.1, 7.8), (0, Inf)])]
    for kernel in (k, p, outer)
        gram = Matrix(kernel_matrix(kernel, corpus))
        @test gram ≈ gram'
        @test eigmin(gram) >= -1e-10
        @test gram ≈ kernel_matrix(kernel, corpus; symmetric=false)
    end
    for bad in (0, -1, Inf, NaN)
        @test_throws ArgumentError PersistenceScaleSpaceKernel(; sigma=bad)
        @test_throws ArgumentError PersistenceWeightedGaussianKernel(; sigma=bad)
        @test_throws ArgumentError PersistenceWeightedGaussianKernel(; bandwidth=bad)
    end
end

@testset "Exact scale-space windows" begin
    left = PersistenceDiagram([(20.0i, 20.0i + 0.125) for i in 64:-1:1])
    right = PersistenceDiagram([(20.0i + 0.125, 20.0i + 0.25) for i in [1:2:63; 2:2:64]])
    displaced = PersistenceDiagram([(b + 10_000.0, d + 10_000.0) for (b, d) in right])
    dense = PersistenceDiagram([(i / 128, 0.25 + i / 128) for i in 64:-1:1])
    mixed = PersistenceDiagram([left.intervals; PersistenceInterval(0.0, Inf);
                               PersistenceInterval(0.0, 0.0)])
    outlier = PersistenceDiagram([dense.intervals; PersistenceInterval(10_000.0, 10_000.25)])
    for sigma in (0.001, 0.7, nextfloat(0.0), floatmax(Float64))
        kernel = PersistenceScaleSpaceKernel(; sigma)
        for (a, b) in ((left, right), (left, displaced), (mixed, right), (left, left),
                       (dense, dense), (outlier, dense))
            @test isequal(kernel(a, b), kernel(a.intervals, b.intervals))
        end
    end

    invalid = PersistenceDiagram([left.intervals; PersistenceInterval(0.0, -1.0)])
    essential = PersistenceDiagram(fill((0.0, Inf), 40))
    overflow = PersistenceDiagram([left.intervals;
                                  PersistenceInterval(-floatmax(Float64), floatmax(Float64))])
    diagonal = PersistenceDiagram(fill((0.0, 0.0), 40))
    kernel = PersistenceScaleSpaceKernel(; sigma=0.001)
    @test_throws ArgumentError kernel(invalid, diagonal)
    @test kernel(invalid, essential) == 0.0
    @test isequal(kernel(overflow, diagonal), kernel(overflow.intervals, diagonal.intervals))
end

@testset "Scale-space integer coincidences" begin
    left = PersistenceDiagram([fill((-0.0, 2.0), 40); fill((-2.0, -0.0), 16);
                               fill((1.0, 1.0), 8); fill((0.0, Inf), 4)])
    right = PersistenceDiagram([fill((-2.0, 0.0), 11); fill((0.0, 2.0), 17);
                                fill((1.0, 2.0), 13)])
    shifted = PersistenceDiagram([(b + 1 / 32, d + 1 / 32) for (b, d) in right])
    for sigma in (0.000125, prevfloat(1 / (8 * 746)), nextfloat(1 / (8 * 746)))
        kernel = PersistenceScaleSpaceKernel(; sigma)
        @test isequal(kernel(left, right), kernel(left.intervals, right.intervals))
        @test isequal(kernel(left, left), kernel(left.intervals, left.intervals))
        @test isequal(kernel(left, shifted), kernel(left.intervals, shifted.intervals))
    end
    sigma = 0.000125
    @test PersistenceScaleSpaceKernel(; sigma)(left, right) == (40 * 17 + 16 * 11) / (8π * sigma)
end

@testset "Dense scale-space batches and dyadic grids" begin
    left = [(Float64(i % 23), Float64(i % 23 + i % 11 + 1)) for i in 1:139]
    right = [(Float64(i % 17), Float64(i % 17 + i % 9 + 1)) for i in 259:-1:1]
    for (scale, offset) in ((1.0, 0.0), (16.0, -8.0), (256.0, 0.0), (4.0, 2.0^40))
        a = PersistenceDiagram([(b / scale + offset, d / scale + offset) for (b, d) in left])
        b = PersistenceDiagram([(b / scale + offset, d / scale + offset) for (b, d) in right])
        kernel = PersistenceScaleSpaceKernel(; sigma=0.7 / scale^2)
        @test isequal(kernel(a, b), kernel(a.intervals, b.intervals))
        @test isequal(kernel(a, a), kernel(a.intervals, a.intervals))
    end

    # A single off-grid endpoint must not be quantized. Tiny lifetimes
    # also exercise the cancellation-resistant expm1 sum in an odd tile.
    a = PersistenceDiagram([(i / 139, i / 139 + 2.0^-40) for i in 1:139])
    b = PersistenceDiagram([(i / 259, i / 259 + 2.0^-38) for i in 259:-1:1])
    grid = PersistenceDiagram(left)
    off_grid = PersistenceDiagram([right; (nextfloat(1.0), 2.0)])
    kernel = PersistenceScaleSpaceKernel(; sigma=0.7)
    @test isequal(kernel(a, b), kernel(a.intervals, b.intervals))
    @test isequal(kernel(grid, off_grid), kernel(grid.intervals, off_grid.intervals))
end

@testset "Prepared persistence-weighted Gaussian Gram matrices" begin
    diagrams = [PersistenceDiagram([(0.0, Inf)]), PersistenceDiagram(PersistenceInterval[]),
        PersistenceDiagram([(0.0, 0.0), (0.0, 1.0), (0.0, 1.0)]),
        PersistenceDiagram([(-2.0, 1.0), (3.0, 4.0)]),
        PersistenceDiagram([(0.1, 0.9), (2.0, 5.0), (1.0, 1.0)])]
    for bandwidth in (nothing, 2.5), symmetric in (false, true), threaded in (false, true)
        kernel = PersistenceWeightedGaussianKernel(; sigma=0.75, C=2.0, power=2.5, bandwidth)
        result = kernel_matrix(kernel, diagrams; symmetric, threaded)
        @test result isa (symmetric ? Symmetric : Matrix{Float64})
        expected = [symmetric && i > j ? kernel(right, left) : kernel(left, right)
                    for (i, left) in enumerate(diagrams), (j, right) in enumerate(diagrams)]
        @test isequal(Matrix(result), expected)
    end
    underflow_sigma = PersistenceWeightedGaussianKernel(; sigma=floatmin(Float64), bandwidth=1.0)
    @test isequal(kernel_matrix(underflow_sigma, diagrams; symmetric=false),
                  [underflow_sigma(left, right) for left in diagrams, right in diagrams])
    kernel = PersistenceWeightedGaussianKernel()
    invalid = PersistenceDiagram([(1.0, 0.5)])
    @test_throws ArgumentError kernel_matrix(kernel, [first(diagrams), invalid])

    calls = Ref(0)
    custom = PersistenceWeightedGaussianKernel(; weight=x -> (calls[] += 1; persistence(x)))
    point = PersistenceDiagram([(0.0, 2.0)])
    @test kernel_matrix(custom, [point, point]) == fill(4.0, 2, 2)
    @test calls[] == 6
end

@testset "SlicedWassersteinKernel" begin
    diag1 = PersistenceDiagram([(1, 2), (5, 8)])
    diag2 = PersistenceDiagram([(1, 2), (3, 4), (5, 10)])
    empty = PersistenceDiagram(PersistenceInterval[])

    @testset "constructor" begin
        @test SlicedWassersteinKernel() isa AbstractPersistenceKernel
        @test SlicedWassersteinKernel().bandwidth == 1.0
        @test SlicedWassersteinKernel().distance.slices == 50
        @test SlicedWassersteinKernel(; slices=10, bandwidth=2.0).distance.slices == 10
        @test SlicedWassersteinKernel(; slices=10, bandwidth=2.0).bandwidth == 2.0
        @test_throws ArgumentError SlicedWassersteinKernel(; bandwidth=0)
        @test_throws ArgumentError SlicedWassersteinKernel(; bandwidth=-1)
        @test_throws ArgumentError SlicedWassersteinKernel(; slices=0)
    end

    @testset "self kernel is one" begin
        @test SlicedWassersteinKernel()(diag1, diag1) == 1.0
        @test SlicedWassersteinKernel()(diag2, diag2) == 1.0
        @test SlicedWassersteinKernel(; bandwidth=3.0)(diag1, diag1) == 1.0
    end

    @testset "symmetry" begin
        @test SlicedWassersteinKernel()(diag1, diag2) ==
            SlicedWassersteinKernel()(diag2, diag1)
        @test SlicedWassersteinKernel(; slices=7, bandwidth=0.5)(diag1, diag2) ==
            SlicedWassersteinKernel(; slices=7, bandwidth=0.5)(diag2, diag1)
    end

    @testset "bounds" begin
        k = SlicedWassersteinKernel()(diag1, diag2)
        @test 0 < k <= 1
    end

    @testset "monotonicity" begin
        # diag1 is closer (in sliced Wasserstein distance) to `near` than to diag2.
        near = PersistenceDiagram([(1, 2), (5, 8.5)])
        @test SlicedWasserstein()(diag1, near) < SlicedWasserstein()(diag1, diag2)
        @test SlicedWassersteinKernel()(diag1, near) >
            SlicedWassersteinKernel()(diag1, diag2)
    end

    @testset "bandwidth effect" begin
        # For distinct diagrams, shrinking the bandwidth lowers the kernel value.
        small = SlicedWassersteinKernel(; bandwidth=0.3)(diag1, diag2)
        large = SlicedWassersteinKernel(; bandwidth=3.0)(diag1, diag2)
        @test small < large
    end

    @testset "empty diagrams" begin
        @test SlicedWassersteinKernel()(empty, empty) == 1.0
        @test 0 < SlicedWassersteinKernel()(empty, diag2) < 1
        @test SlicedWassersteinKernel()(empty, diag2) ==
            SlicedWassersteinKernel()(diag2, empty)
    end
end

@testset "PersistenceFisherKernel" begin
    diag1 = PersistenceDiagram([(1, 2), (5, 8)])
    diag2 = PersistenceDiagram([(1, 2), (3, 4), (5, 10)])
    empty = PersistenceDiagram(PersistenceInterval[])

    @testset "constructor" begin
        @test PersistenceFisherKernel() isa AbstractPersistenceKernel
        @test PersistenceFisherKernel().bandwidth == 1.0
        @test PersistenceFisherKernel().sigma == 1.0
        @test PersistenceFisherKernel(; bandwidth=2.0, sigma=0.5).bandwidth == 2.0
        @test PersistenceFisherKernel(; bandwidth=2.0, sigma=0.5).sigma == 0.5
        @test_throws ArgumentError PersistenceFisherKernel(; bandwidth=0)
        @test_throws ArgumentError PersistenceFisherKernel(; bandwidth=-1)
        @test_throws ArgumentError PersistenceFisherKernel(; sigma=0)
        @test_throws ArgumentError PersistenceFisherKernel(; sigma=-1)
    end

    @testset "self kernel is one" begin
        @test PersistenceFisherKernel()(diag1, diag1) == 1.0
        @test PersistenceFisherKernel()(diag2, diag2) == 1.0
        @test PersistenceFisherKernel(; sigma=2.0)(diag1, diag1) == 1.0
    end

    @testset "symmetry" begin
        @test PersistenceFisherKernel()(diag1, diag2) ==
            PersistenceFisherKernel()(diag2, diag1)
        @test PersistenceFisherKernel(; bandwidth=0.5, sigma=2.0)(diag1, diag2) ==
            PersistenceFisherKernel(; bandwidth=0.5, sigma=2.0)(diag2, diag1)
    end

    @testset "bounds" begin
        k = PersistenceFisherKernel()(diag1, diag2)
        @test 0 < k <= 1
    end

    @testset "monotonicity" begin
        near = PersistenceDiagram([(1, 2), (5, 8.5)])
        far = PersistenceDiagram([(1, 2), (5, 30.0)])
        @test PersistenceFisherKernel()(diag1, near) >
            PersistenceFisherKernel()(diag1, far)
    end

    @testset "empty diagrams" begin
        # Two empty diagrams: d_FIM = 0 by convention, so k = 1.
        @test PersistenceFisherKernel()(empty, empty) == 1.0
        # Empty vs non-empty: handled via the augmentation (only diagonal projections).
        @test 0 < PersistenceFisherKernel()(empty, diag2) <= 1
        @test PersistenceFisherKernel()(empty, diag2) ==
            PersistenceFisherKernel()(diag2, empty)
    end

    @testset "hand-check: identical one-point diagrams" begin
        # Two identical single-point diagrams must give exactly k = 1 (d_FIM = 0).
        point = PersistenceDiagram([(0.0, 2.0)])
        @test PersistenceFisherKernel()(point, point) == 1.0

        # The clamp prevents `acos` domain errors for near-identical diagrams: the inner
        # product can slightly exceed 1 in floating point.
        almost = PersistenceDiagram([(0.0, 2.0 + 1e-12)])
        v = PersistenceFisherKernel()(point, almost)
        @test 0 < v <= 1
        @test !isnan(v)
        @test v ≈ 1.0 atol = 1e-6
    end

    @testset "infinite intervals are ignored" begin
        inf1 = PersistenceDiagram([(1, 2), (5, 8), (1, Inf)])
        @test PersistenceFisherKernel()(inf1, diag2) ==
            PersistenceFisherKernel()(diag1, diag2)
    end
end

@testset "Fisher density reuse preserves ordered sums" begin
    PD = TDAPersistenceDiagrams
    pairs = [(0.125i, 0.125i + 0.25 + (i % 3) / 9) for i in -80:80]
    dense = vcat(pairs, PD._diagonal_projection.(reverse(pairs)))
    tied = repeat([(-0.0, 1.0), (0.0, 1.0), (1.0, 2.0)], 108)
    nonfinite = copy(dense)
    nonfinite[1] = (NaN, 2.0)
    for (support, sigma) in ((dense, 1.5), (dense, 0.002), (tied, 1.5),
            (dense, floatmin(Float64)), (nonfinite, 1.5))
        split = length(support) ÷ 2
        left, right = support[1:split], support[(split + 1):end]
        measures = PD._fisher_measures(left, right, support, sigma)
        reference = (PD._smoothed_measure(left, support, sigma),
            PD._smoothed_measure(right, support, sigma))
        @test isequal(measures, reference)
    end
    outside(a, b) = b - a > 15.0
    @test PD._fisher_sparse_windows(0.0:10.0:1270.0, outside)
    @test !PD._fisher_sparse_windows(vcat(range(0.0, 1.0; length=128), [1000.0]), outside)
end

@testset "kernel_matrix" begin
    diagrams = [
        PersistenceDiagram([(1.0, 2.0)]),
        PersistenceDiagram([(1.0, 2.0), (3.0, 4.0)]),
        PersistenceDiagram([(0.0, 5.0)]),
    ]

    @testset "SlicedWassersteinKernel" begin
        k = SlicedWassersteinKernel()
        G = kernel_matrix(k, diagrams)
        @test G isa Symmetric
        @test size(G) == (3, 3)
        @test G == G'
        @test all(diag(G) .== 1)         # unit diagonal for the SW kernel
        @test all(0 .< G .<= 1)
        # Entries agree with direct evaluation.
        for i in 1:3, j in 1:3
            @test G[i, j] ≈ k(diagrams[i], diagrams[j])
        end
        # PSD: provably PSD kernel (Carrière et al.); eigenvalues are non-negative.
        @test eigmin(Matrix(G)) >= -1e-10
    end

    @testset "PersistenceFisherKernel" begin
        k = PersistenceFisherKernel()
        G = kernel_matrix(k, diagrams)
        @test G isa Symmetric
        @test size(G) == (3, 3)
        @test G == G'
        @test all(diag(G) .== 1)
        @test all(0 .< G .<= 1)
    end

    @testset "symmetric=false matches symmetric=true" begin
        k = SlicedWassersteinKernel()
        Gs = kernel_matrix(k, diagrams; symmetric=true)
        Gn = kernel_matrix(k, diagrams; symmetric=false)
        @test Gn isa Matrix{Float64}
        @test Matrix(Gs) == Gn
    end
end

@testset "Threaded Gram matrices match serial" begin
    d = PersistenceDiagram([(0.0, 1.0), (2.0, Inf)])
    empty = PersistenceDiagram(PersistenceInterval[])
    k = PersistenceScaleSpaceKernel()
    for n in (0, 1, 7, 8, 49), symmetric in (true, false)
        diagrams = [isodd(i) ? d : empty for i in 1:n]
        serial = kernel_matrix(k, diagrams; symmetric)
        threaded = kernel_matrix(k, diagrams; symmetric, threaded=true)
        @test typeof(threaded) == typeof(serial)
        @test threaded == serial
    end
end
