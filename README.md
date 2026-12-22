# FEniCSx-Mixed-Boundary-Conditions
Finite element solution of the 2D Poisson equation with Dirichlet, Neumann, and Robin boundary conditions using FEniCSx, including boundary tagging, analytical solution comparison, and numerical error analysis.
# FEniCSx Mixed Boundary Conditions

## Overview

This project presents a finite element solution of the two-dimensional Poisson equation with mixed Dirichlet, Neumann, and Robin boundary conditions using FEniCSx.

The implementation includes boundary facet tagging, class-based boundary condition management, analytical solution comparison, and numerical error analysis.

## Problem Definition

The governing equation is:

$$
-\nabla\cdot(\kappa\nabla u)=f
$$

The problem is solved on a unit square with the analytical solution:

$$
u(x,y)=1+x^2+2y^2
$$

The model parameters are:

- Diffusion coefficient: kappa = 1
- Source term: f = -6
- Robin coefficient: r = 1000

## Boundary Conditions

| Boundary | Marker | Type |
|----------|--------|------|
| Left (x = 0) | 1 | Dirichlet |
| Right (x = 1) | 2 | Dirichlet |
| Bottom (y = 0) | 3 | Robin |
| Top (y = 1) | 4 | Neumann |

The Robin boundary condition is expressed as:

$$
-\kappa\frac{\partial u}{\partial n}=r(u-s)
$$

where s is obtained from the exact solution.

## Numerical Implementation

- Structured triangular mesh
- 10 × 10 mesh subdivisions
- First-order Lagrange finite elements
- Boundary facet tagging using MeshTags
- Class-based boundary condition management
- UFL variational formulation
- PETSc LU solver
- XDMF export of boundary facet tags
- L2 and maximum nodal error calculations
- Pointwise error analysis

## Simulation Results

### Numerical Solution

![Numerical solution](robin_neumann_dirichlet.png)

### Numerical and Analytical Solution Visualization

![Solution visualization](1Visualization.png)

### Solution Comparison Along y = 0.5

![Solution comparison](2yzero.png)

### Pointwise Absolute Error

![Pointwise error](3error.png)

The provided centerline results demonstrate close agreement between the numerical and analytical solutions.

The maximum absolute error among the plotted centerline points is approximately 4.6e-4.

## Dependencies

- Python
- FEniCSx (DOLFINx)
- UFL
- PETSc
- mpi4py
- NumPy
- PyVista
- Matplotlib

## Running the Code

Run in a configured FEniCSx environment using a single process:

```bash
python fenicsx_mixed_boundary_conditions.py
```

## Reference

Adapted from the FEniCSx tutorial, with theoretical contributions by Hans Petter Langtangen and Anders Logg and FEniCSx implementation by Jørgen S. Dokken.

[Setting multiple Dirichlet, Neumann, and Robin conditions](https://jsdokken.com/dolfinx-tutorial/stable/chapter3/robin_neumann_dirichlet.html)

Original tutorial license:
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

Additional work includes comparative visualization, centerline solution comparison, and pointwise error plots.

## Adapted Implementation By

Mohammad Rezanejadnafouti

Department of Civil Engineering

Case Western Reserve University

Email: mxr861@case.edu
