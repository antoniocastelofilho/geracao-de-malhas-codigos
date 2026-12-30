# Mesh Generation: codes of the book

Python codes of the book *Mesh Generation*, by Antonio Castelo Filho, in two volumes, the English version of *Geração de Malhas*. They are written to be read: short, with the names used in the book and without optimizations that hide the idea. The codes of the Portuguese edition are in the [main folder](../README.md) of this repository.

## Getting started

You need Python 3 with NumPy, SciPy, and Matplotlib. In a terminal, inside this folder:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
python -m pytest tests
```

On Windows, the second line is `.venv\Scripts\activate`, and `python3` may be called `python` or `py`. The tests take less than a minute.

A first mesh, from inside `python/`:

```python
import numpy as np
from delaunay import delaunay
from structure import triangles
P = np.random.default_rng(1).random((20, 2))
print(triangles(delaunay(P)))
```

## What each folder contains

| Folder | Contents |
|---|---|
| `python/` | the algorithms, one file for each |
| `figures/` | the programs that generate the figures and the numbers in the tables |
| `tests/` | automatic tests |

The `triangle` package, from Shewchuk's program, is used only for comparisons and has its own license.

## Volume 1: foundations and plane meshes

| Chapter | Files in `python/` |
|---|---|
| 0. A Tour of the Two Volumes | [`figures_tour`](figures/figures_tour.py) |
| 1. Meshes and Coordinate Transformation | [`mapping`](python/mapping.py) |
| 2. Data Structures and Quality | [`mate`](python/mate.py), [`mate3`](python/mate3.py), [`shapes`](python/shapes.py) |
| 3. Algebraic Meshes and Blocks | [`algebraic`](python/algebraic.py), [`blocks`](python/blocks.py) |
| 4. Methods Based on Differential Equations | [`elliptic`](python/elliptic.py) |
| 5. Delaunay Triangulations | [`orient`](python/orient.py), [`in_circle`](python/in_circle.py), [`convex_hull`](python/convex_hull.py), [`structure`](python/structure.py), [`lawson`](python/lawson.py), [`delaunay`](python/delaunay.py), [`constrained`](python/constrained.py), [`terrain`](python/terrain.py) |
| 6. Delaunay Refinement | [`circumcenter`](python/circumcenter.py), [`chew`](python/chew.py), [`ruppert`](python/ruppert.py) |
| 7. Advancing Front | [`grid`](python/grid.py), [`front`](python/front.py) |
| 8. Quadtrees | [`quadtree`](python/quadtree.py), [`leaves`](python/leaves.py), [`snapping`](python/snapping.py) |
| 9. Mesh Optimization | [`optimal`](python/optimal.py), [`lloyd`](python/lloyd.py) |
| 10. Moving Meshes | [`springs`](python/springs.py), [`move`](python/move.py), [`interpolate_rbf`](python/interpolate_rbf.py), [`awake`](python/awake.py), [`cycle`](python/cycle.py) |
| 11. Overset Meshes | [`chimera`](python/chimera.py) |
| 12. Adaptation | [`adapt`](python/adapt.py), [`remesh2`](python/remesh2.py) |

## Volume 2: surfaces and volumes

| Chapter | Files in `python/` |
|---|---|
| 13. Surface Meshes | [`bspline`](python/bspline.py), [`nurbs`](python/nurbs.py), [`lattice`](python/lattice.py), [`tutte`](python/tutte.py), [`spherical`](python/spherical.py) |
| 14. Implicit Modeling | [`marching`](python/marching.py), [`cubes`](python/cubes.py), [`j1a`](python/j1a.py), [`kuhn`](python/kuhn.py), [`follow`](python/follow.py) |
| 15. Meshes from Point Clouds | [`crust`](python/crust.py), [`normals`](python/normals.py), [`mls`](python/mls.py), [`rbf`](python/rbf.py), [`poisson`](python/poisson.py), [`cocone`](python/cocone.py), [`signs`](python/signs.py) |
| 16. Operators on Surfaces | [`laplace`](python/laplace.py), [`remesh`](python/remesh.py) |
| 17. Tetrahedral Meshes | [`orient3`](python/orient3.py), [`delaunay3`](python/delaunay3.py), [`refine3`](python/refine3.py), [`front3`](python/front3.py), [`close3`](python/close3.py), [`stuffing`](python/stuffing.py), [`octree`](python/octree.py), [`improve3`](python/improve3.py) |
| 18. Hexahedra and Boundary Layers | [`hexa`](python/hexa.py), [`layer`](python/layer.py) |
| 19. Moving Meshes in Space | [`flips3`](python/flips3.py), [`cycle3`](python/cycle3.py), [`belt`](python/belt.py), [`chimera3`](python/chimera3.py) |
| 20. Applications | [`reservoir`](python/reservoir.py), [`airfoil`](python/airfoil.py), [`fracture`](python/fracture.py), [`drop`](python/drop.py), [`voxels`](python/voxels.py), [`figures_applications`](figures/figures_applications.py) |

## The programs of the figures

```
cd figures
PYTHONPATH=.:../python python figures_delaunay.py
```

The figures go to the folder `output/`, which the programs create, together with the meshes that one program computes and another uses. So run `figures_tetrahedra.py`, `figures_operators.py`, and `figures_moving.py`, in this order, before `figures_hexahedra.py`, `figures_motion.py`, and `figures_tour.py`. The programs accept the names of the functions to run, as in `python figures_delaunay.py c6_flip`. Most take from seconds to a few minutes; those on adaptation, hexahedra, motion, and applications take longer.

Tested with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, and Matplotlib 3.11.2.

## License

The codes are under the MIT license, in the file [LICENSE](../LICENSE): they can be used, modified, and distributed, as long as the copyright notice is kept. The license does not extend to the text of the book. The `triangle` package has its own license.
