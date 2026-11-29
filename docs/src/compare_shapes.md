# Where does a disappearing loop go?

Suppose two H₁ diagrams summarize the same shape before and after a change.
Two features move slightly and one short-lived loop disappears. How much
should the diagrams differ?

The small diagrams below use deliberately simple coordinates so that the
optimal matching can be checked by hand. Each point is one interval with a
birth and a death. The coordinate units depend on the filtration that
produced the diagram.

```@example comparison
using TDAPersistenceDiagrams

before = PersistenceDiagram([(0.5, 3.5), (1.5, 2.75), (2.75, 3.25)]; dim=1)
after = PersistenceDiagram([(0.75, 3.0), (1.625, 2.5)]; dim=1)
solution = matching(Wasserstein(1, Inf), before, after)
matching(solution)
```

## Inspect the matching

The two orange points correspond to surviving features. The dashed segment
shows the third blue point going to its diagonal projection. At the
diagonal, birth equals death and the interval has zero lifetime.

```@example comparison
using Plots # hide

fig = plot([0.25, 3.75], [0.25, 3.75]; # hide
    label="Diagonal", color="#9b8ca9", linewidth=1.6, # hide
    xlims=(0.25, 3.75), ylims=(0.25, 3.75), aspect_ratio=:equal, # hide
    xlabel="Birth", ylabel="Death", legend=:bottomright, size=(660, 545), # hide
    background_color="#231932", foreground_color="#f4eaff", # hide
    background_color_inside="#1a1227", gridalpha=0.17) # hide

for (l, r) in matching(solution) # hide
    diagonal = iszero(persistence(l)) || iszero(persistence(r)) # hide
    color = diagonal ? "#b89ddb" : "#e9d7f5" # hide
    plot!(fig, [birth(l), birth(r)], [death(l), death(r)]; # hide
        color, linewidth=2.4, linestyle=diagonal ? :dash : :solid, label=false) # hide
    if diagonal # hide
        endpoint = iszero(persistence(l)) ? l : r # hide
        scatter!(fig, [birth(endpoint)], [death(endpoint)]; # hide
            color, marker=:diamond, markersize=4, label=false) # hide
    end # hide
end # hide

for (diagram, color, shape, label) in # hide
    ((before, "#a9e6ee", :circle, "Before"), (after, "#f5ac7f", :utriangle, "After")) # hide
    scatter!(fig, birth.(diagram), death.(diagram); # hide
        color, marker=shape, label, markersize=6, markerstrokewidth=1) # hide
end # hide
fig # hide
```

For ground norm L∞, a pair's cost is the larger of its birth and death
displacements. An interval of length 0.5 costs 0.25 to match to its diagonal
projection. Here the three matching costs are 0.50, 0.25, and 0.25.
To draw a matching in your own script, load Plots.jl and call `plot(solution)`.

```@example comparison
largest = Bottleneck()(before, after)
total = weight(solution)
@assert largest ≈ 0.5 && total ≈ 1.0 # hide
(bottleneck=largest, wasserstein=total)
```

**Bottleneck** minimizes the worst pair cost. **Wasserstein** balances
all pair costs. With order `p=1`, it minimizes their sum. The
`Wasserstein(p, q)` constructor uses `p` for aggregation and `q` for
the ground norm in the birth–death plane.

## Check that the diagrams are comparable

- Select the same homology dimension and use the same units for filtration values.
- Choose a consistent treatment for essential intervals. A diagram computed
  with a finite cutoff can also contain intervals whose deaths were beyond the
  observed scale. Decide whether to compare within a common observation window
  or to recompute the diagrams over a larger range.
- For many diagrams, [Kernels](kernels.md) covers pairwise matrices, and
  [Vectorization](vectorization.md) covers fixed-size feature vectors. Fit
  feature grids and bandwidths from training data when evaluating an ML model.

Continue to [Distances and Matchings](distances.md) for Sliced Wasserstein
and the matching API.
