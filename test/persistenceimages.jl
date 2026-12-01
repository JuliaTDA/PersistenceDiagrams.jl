using TDAPersistenceDiagrams
using Test

@testset "Constructors" begin
    pi_1 = PersistenceImage((0, 2), (0, 3); size=(10, 15))
    @test length(pi_1.ys) == 11
    @test length(pi_1.xs) == 16
    @test first(pi_1.ys) == 0
    @test last(pi_1.ys) == 2
    @test first(pi_1.xs) == 0
    @test last(pi_1.xs) == 3
    @test pi_1.weight == TDAPersistenceDiagrams.DefaultWeightingFunction(2.0)
    @test pi_1.distribution == TDAPersistenceDiagrams.Binormal(0.375)

    pi_2 = PersistenceImage((1, 3), (2, 4); sigma=2.0, slope_end=0.5)
    @test length(pi_2.ys) == 6
    @test length(pi_2.xs) == 6
    @test first(pi_2.ys) == 1
    @test last(pi_2.ys) == 3
    @test first(pi_2.xs) == 2
    @test last(pi_2.xs) == 4
    @test pi_2.weight == TDAPersistenceDiagrams.DefaultWeightingFunction(1.5)
    @test pi_2.distribution == TDAPersistenceDiagrams.Binormal(2.0)

    @test PersistenceImage((0, 8), (0, 7); distribution=*).distribution == (*)
    @test PersistenceImage((0, 8), (0, 7); weight=*).weight == (*)

    @test_throws ArgumentError PersistenceImage((1, 2), (3, 4); sigma=4, distribution=*)
    @test_throws ArgumentError PersistenceImage((1, 2), (3, 4); slope_end=1, weight=*)
    @test_throws ArgumentError PersistenceImage((1, 2), (3, 4); slope_end=5)
    @test_throws ArgumentError PersistenceImage((1, 2), (3, 4); slope_end=0)
    @test_throws ArgumentError PersistenceImage((1, 2), (3, 4); sigma=0)

    diagram_1 = PersistenceDiagram([(1, 2), (1, 7), (3, 4), (2, 3)])
    diagram_2 = PersistenceDiagram([(0, 2), (-1, Inf), (4, 5)])

    pi_3 = PersistenceImage([diagram_1, diagram_2]; margin=0, zero_start=false)
    @test pi_3.ys == range(1, 6; length=6)
    @test pi_3.xs == range(0, 4; length=6)
    @test pi_3.weight == TDAPersistenceDiagrams.DefaultWeightingFunction(6.0)

    pi_4 = PersistenceImage([diagram_1, diagram_2]; margin=0)
    @test pi_4.ys == range(0, 6; length=6)
    @test pi_4.xs == range(0, 4; length=6)
    @test pi_4.weight == TDAPersistenceDiagrams.DefaultWeightingFunction(6.0)

    pi_5 = PersistenceImage([diagram_1, diagram_2]; margin=0.5)
    @test pi_5.ys == range(0, 9; length=6)
    @test pi_5.xs == range(-2, 6; length=6)
    @test pi_5.weight == TDAPersistenceDiagrams.DefaultWeightingFunction(9.0)

    @test_throws ArgumentError PersistenceImage([diagram_1, diagram_2]; margin=-1)

    @test sprint(show, pi_1) == "10×15 PersistenceImage"
    @test sprint(show, pi_2) == "5×5 PersistenceImage"
    @test sprint(show, pi_3) == "5×5 PersistenceImage"

    @test sprint((io, x) -> show(io, MIME"text/plain"(), x), pi_1) ==
        "10×15 PersistenceImage(\n" *
          "  distribution = TDAPersistenceDiagrams.Binormal(0.375),\n" *
          "  weight = TDAPersistenceDiagrams.DefaultWeightingFunction(2.0),\n)"
end

@testset "Transform" begin
    diagram_1 = PersistenceDiagram([(1, 2), (1, 6), (3, 4), (2, 3)])
    diagram_2 = PersistenceDiagram([(0, 2), (0, Inf), (5, 5)])

    image_1 = PersistenceImage((0, 2), (0, 3); size=20, weight=*)
    image_2 = PersistenceImage((0, 2), (0, 3); size=(10, 15), slope_end=0.5)
    image_3 = PersistenceImage([diagram_1, diagram_2])

    @test size(image_1(diagram_1)) == (20, 20)
    @test size(image_2(diagram_1)) == (10, 15)
    @test size(image_3(diagram_1)) == (5, 5)
    @test size(image_1(diagram_2)) == (20, 20)
    @test size(image_2(diagram_2)) == (10, 15)
    @test size(image_3(diagram_2)) == (5, 5)

    diagram_3 = PersistenceDiagram([(1, 1), (2, 2), (3, 3)])
    @test all(iszero, image_1(diagram_3))
    @test all(iszero, image_2(diagram_3))
    @test all(iszero, image_3(diagram_3))
end

@testset "Built-in Gaussian image agrees with the generic distribution" begin
    diagram = PersistenceDiagram([(1.0, 2.0), (1.0, 2.0), (-0.0, 3.0),
        (16.0, 80.0), (63.0, 101.0), (-200.0, -199.0), (12.0, Inf)])
    for sigma in (0.125, 4.0, Inf, floatmin(Float64))
        image = PersistenceImage((0.0, 96.0), (-8.0, 64.0); size=(23, 21), sigma)
        reference = PersistenceImage(image.ys, image.xs;
            distribution=(x, y) -> image.distribution(x, y), weight=image.weight)
        @test isequal(image(diagram), reference(diagram))
    end
    image = PersistenceImage((0.0, 96.0), (-8.0, 64.0); size=(23, 21), sigma=0.125,
        weight=(b, p) -> b < 0.0 ? Inf : -p)
    reference = PersistenceImage(image.ys, image.xs;
        distribution=(x, y) -> image.distribution(x, y), weight=image.weight)
    @test isequal(image(diagram), reference(diagram))
end

@testset "An image weight can update a grid during evaluation" begin
    function mutable_grid_image(distribution)
        ys = collect(0.0:8.0:256.0)
        weight(_, _) = (ys[end] = NaN; 1.0)
        return PersistenceImage(ys, copy(ys); distribution, weight)
    end
    density = TDAPersistenceDiagrams.Binormal(0.125)
    image = mutable_grid_image(density)
    reference = mutable_grid_image((x, y) -> density(x, y))
    diagram = PersistenceDiagram([(16.0, 32.0), (16.0, 32.0)])
    result = image(diagram)
    @test isequal(result, reference(diagram))
    @test count(isnan, result) == 32
end

@testset "One-column Gaussian images retain the four-vertex sum" begin
    h0 = PersistenceDiagram([(0.0, 0.0), (0.0, 0.25), (0.0, 4.0), (0.0, 63.0), (0.0, Inf)])
    mixed = PersistenceDiagram([(-0.25, 0.0), (0.0, 0.0), (0.0, 4.0),
                                (0.25, 47.0), (0.0, 128.0), (-Inf, 1.0), (0.0, Inf)])
    function check_column(image, diagram)
        reference = PersistenceImage(image.ys, image.xs;
            distribution=(x, y) -> image.distribution(x, y), weight=image.weight)
        @test isequal(image(diagram), reference(diagram))
    end
    fitted = PersistenceImage([h0]; size=(96, 20))
    @test TDAPersistenceDiagrams.output_size(fitted) == 96
    check_column(fitted, h0)
    for sigma in (0.125, 4.0), rows in (1, 128)
        check_column(PersistenceImage((0.0, 64.0), (0.0, 0.0); size=(rows, 1), sigma), mixed)
    end

    # Duplicate vertices at the center and on both sides of an active window.
    ys = sort!(vcat(collect(0.0:64.0), [0.0, 4.0, 4.0, 64.0]))
    image = PersistenceImage(ys, [-0.0, 0.0]; sigma=0.125)
    check_column(image, mixed)
    reference = PersistenceImage(ys, image.xs;
        distribution=(x, y) -> image.distribution(x, y), weight=image.weight)
    ys[4], ys[50] = ys[50], ys[4]
    @test isequal(image(mixed), reference(mixed))
end

@testset "Integer Gaussian image lookup preserves the reference arithmetic" begin
    points = [(Float64(i % 103), Float64(i % 103 + i % 83)) for i in 1:1024]
    append!(points, [(-0.0, 1.0), (1.25, 2.5), (2.0, Inf), (-floatmax(Float64), floatmax(Float64))])
    diagram = PersistenceDiagram(points)
    ys = [0.0, 1.0, 17.0, 31.0, 69.0, 81.0, 256.0]
    xs = [0.0, 2.0, 6.0, 21.0, 52.0, 97.0, 1e200]
    for (axis, sigma, cached) in ((xs, 0.125, true), (xs, 2.0, true), (xs, 8.0, false),
                                  ([0.0, 0.5, 1.0, 14.0, 255.0], 2.0, false))
        image = PersistenceImage(ys, axis; sigma)
        variance = 1 / abs2(sigma)
        lookup = TDAPersistenceDiagrams._image_gaussian_lookup(
            image, diagram, variance, TDAPersistenceDiagrams.inv2π * variance)
        @test !isnothing(lookup) == cached
        reference = PersistenceImage(ys, axis;
            distribution=(x, y) -> image.distribution(x, y), weight=image.weight)
        @test isequal(image(diagram), reference(diagram))
    end
end
