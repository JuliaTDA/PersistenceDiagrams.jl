```@raw html
---
layout: home
title: "TDAPersistenceDiagrams.jl"
description: "Match topological features, measure distances between shapes and turn persistence diagrams into features for learning."
landing: {"heading": "Compare persistence diagrams", "summary": "Match topological features, measure distances between shapes and turn persistence diagrams into features for learning.", "actions": [{"text": "Start the guide", "link": "/basics.html"}, {"text": "Distances", "link": "/distances.html"}], "figure": {"text": "Where does a disappearing loop go?", "link": "/compare_shapes.html", "alt": "Two diagrams are matched, with one unmatched feature sent to the diagonal."}, "guides": [{"text": "Distances and matchings", "link": "/distances.html", "detail": "Understand which pairs contribute to a distance."}, {"text": "Diagram averages", "link": "/means.html", "detail": "Summarize a collection of persistence diagrams."}, {"text": "Vectorization", "link": "/vectorization.html", "detail": "Build landscapes, images and other numerical features."}]}
---
```

Compare, visualize, and vectorize persistence diagrams in Julia.
A diagram records the birth and death of each topological feature.
This package provides the diagram type and tools for working with it.
[TDARipserer.jl](https://github.com/JuliaTDA/Ripserer.jl) computes diagrams
from raw geometric data.


**[Where does a disappearing loop go?](compare_shapes.md)** Follow an
optimal matching from two diagrams to a single distance.

## Compare two diagrams

```@example quickstart
using TDAPersistenceDiagrams

before = PersistenceDiagram([(0.5, 3.5), (1.5, 2.75), (2.75, 3.25)]; dim=1)
after = PersistenceDiagram([(0.75, 3.0), (1.625, 2.5)]; dim=1)
(Bottleneck()(before, after), Wasserstein(1, Inf)(before, after))
```

The bottleneck distance minimizes the largest pair cost. Here the
1-Wasserstein distance minimizes the sum of all pair costs with the
L∞ ground norm. Keep the homology dimension and filtration units
consistent when comparing diagrams.

## Choose an operation

| I want to… | Start here |
|:---|:---|
| Inspect birth, death and lifetime values | [Basics](basics.md) |
| Compare two diagrams and see which features correspond | [Distances and Matchings](distances.md) |
| Compare a collection of diagrams | [Kernels](kernels.md) |
| Turn one diagram into a fixed-size numeric feature vector | [Vectorization](vectorization.md) |
| Summarize a collection with a representative diagram | [Diagram averaging](means.md) |
| Fit, tune and validate a learning pipeline | [MLJ Models](mlj.md) |
| Reproduce comparisons against reference implementations | [Validation and benchmarks](validation.md) |

## Installation

From an active Julia project, develop a local checkout (adjust the path
to your workspace):

```julia
using Pkg
Pkg.develop(path = "../TDAPersistenceDiagrams.jl")
```

TDAPersistenceDiagrams is an independent experimental JuliaTDA fork of
[PersistenceDiagrams.jl](https://github.com/mtsch/PersistenceDiagrams.jl),
originally authored by Matija Čufar and contributors. It has its own UUID
and version series. See the
[fork README](https://github.com/JuliaTDA/PersistenceDiagrams.jl)
for upstream tracking and compatibility.
