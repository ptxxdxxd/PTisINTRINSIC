# Changelog

Versions follow [semantic versioning](https://semver.org). Before 1.0 the functions exported by
`src/core` may change in any minor version.

## 0.1.0 (2026-12-24)

First tagged version. The first six entries were built in November, the rest in December.

- Curvature from angle defects, the cotan Laplacian and intrinsic Delaunay triangulations by edge
  flips, on a halfedge mesh that stores edge lengths and no positions.
- The full spectrum of the Laplacian by a dense eigensolver, with the heat trace and its spectral
  dimension, up to 1,100 vertices.
- Geodesic distance by the heat method, on a sparse Cholesky factorization.
- The app: five surfaces whose exact curvature is known, a three.js viewport, charts, and VTK, OBJ
  and CSV export.
- Differential tests in Python against libigl, potpourri3d, SciPy and mpmath, and a check that
  plants bugs and requires a test to fail for each.
- Accuracy measured by a script that writes the results into the documentation.
- The 64 lowest eigenvalues of meshes up to 20,000 vertices by block Lanczos, with an independent
  count that shows when one is missing. Compared with ARPACK.
- OBJ files open in the app. Spot, a model by Keenan Crane, is included.
- A computation can be stopped, and choosing another surface no longer waits for it.

Defects found on the way and fixed, each with a test:

- The eigensolver produced NaN on matrices with subnormal entries or tiny leading rows.
- Delaunay flips stopped short on steep, narrow bumps.
- Cotangents lost half their digits or more on thin triangles.
- A distance or eigenfunction view stayed empty after the surface changed.
- After a failed build the page went on saying it was computing.
- Opening a mesh with fewer vertices than the mode on screen left the page blank.
