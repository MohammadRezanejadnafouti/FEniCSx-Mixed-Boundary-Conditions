# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# 2D Poisson equation with Dirichlet, Neumann, and Robin conditions.
# Facet tagging, boundary condition class, and numerical error analysis.
#
# Adapted from The FEniCSx tutorial; theory by Hans Petter Langtangen
# and Anders Logg, FEniCSx implementation by Jorgen S. Dokken:
# https://jsdokken.com/dolfinx-tutorial/stable/chapter3/robin_neumann_dirichlet.html
# Original tutorial license: CC BY 4.0
# https://creativecommons.org/licenses/by/4.0/
# Changes include customized script setup, comparative PyVista
# visualization, and centerline solution and absolute error plots.
#
from dolfinx import default_scalar_type
from dolfinx.fem import (
    Constant,
    Function,
    functionspace,
    assemble_scalar,
    dirichletbc,
    form,
    locate_dofs_topological,
)
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import XDMFFile
from dolfinx.mesh import create_unit_square, locate_entities, meshtags
from dolfinx.plot import vtk_mesh

from mpi4py import MPI
from ufl import (
    FacetNormal,
    Measure,
    SpatialCoordinate,
    TestFunction,
    TrialFunction,
    div,
    dot,
    dx,
    grad,
    inner,
    lhs,
    rhs,
)

import numpy as np
import pyvista
pyvista.OFF_SCREEN=True

mesh = create_unit_square(MPI.COMM_WORLD, 10, 10)

def u_ex(x):
    return 1 + x[0] ** 2 + 2 * x[1] **2
x = SpatialCoordinate(mesh)
s = u_ex(x)
r = Constant(mesh, default_scalar_type(1000))
kappa = Constant(mesh, default_scalar_type(1))
n = FacetNormal(mesh)
g = -inner(grad(u_ex(x)) , n)
f = -div(grad(u_ex(x)))

V = functionspace(mesh, ('Lagrange', 1))
u = TrialFunction(V)
w = TestFunction(V)
F = kappa * inner(grad(w),grad(u)) * dx - inner(w , f ) * dx

boundaries = [
    (1, lambda x: np.isclose(x[0] , 0)),
    (2, lambda x: np.isclose(x[0] , 1)),
    (3, lambda x: np.isclose(x[1] , 0)),
    (4, lambda x: np.isclose(x[1] , 1))
]

facet_indices = []
facet_markers = []
fdim = mesh.topology.dim - 1
for marker , locater in boundaries:
    facets = locate_entities(mesh, fdim, locater)
    facet_indices.append(facets)
    facet_markers.append(np.full_like(facets,marker))
facet_indices = np.hstack(facet_indices).astype(np.int32)
facet_markers = np.hstack(facet_markers).astype(np.int32)
sorted_facets = np.argsort(facet_indices)
facet_tag = meshtags(
    mesh, fdim, facet_indices[sorted_facets], facet_markers[sorted_facets] 
)

mesh.topology.create_connectivity(mesh.topology.dim-1 , mesh.topology.dim)
with XDMFFile(mesh.comm, "facet_tags.xdmf", "w") as xdmf:
    xdmf.write_mesh(mesh)
    xdmf.write_meshtags(facet_tag, mesh.geometry)
    
ds = Measure('ds', domain=mesh, subdomain_data=facet_tag)

class BoundaryConditions:
    def __init__(self, type, marker, value):
        self._type = type
        if type == 'Dirichlet':
            u_D = Function(V)
            u_D.interpolate(value)
            facets = facet_tag.find(marker)
            dofs = locate_dofs_topological(V,fdim,facets)
            self._bc = dirichletbc(u_D, dofs)
        elif type == 'Neumann':
            self._bc = inner(w,value) * ds(marker)
        elif type == 'Robin':
            self._bc = value[0] * inner(w, u - value[1]) * ds(marker)
        else:
            raise TypeError('Unknown boundary condition')
        
    @property
    def bc(self):
        return self._bc
    
    @property
    def type(self):
        return self._type

boundary_conditions = [
    BoundaryConditions ('Dirichlet', 1, u_ex),
    BoundaryConditions ('Dirichlet', 2, u_ex),
    BoundaryConditions ('Robin', 3, (r, s)),
    BoundaryConditions ('Neumann', 4, g)
]

bcs = []
for condition in boundary_conditions:
    if condition.type == 'Dirichlet':
        bcs.append(condition.bc)
    else:
        F += condition.bc
        
a = lhs(F)
L = rhs(F)

problem = LinearProblem(
    a,
    L,
    bcs=bcs,
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="robin_neumann_dirichlet_",
)
uh = problem.solve()

pyvista_cell , cell_type , geometry = vtk_mesh(V)
grid = pyvista.UnstructuredGrid(pyvista_cell , cell_type , geometry)
grid.point_data['u'] = uh.x.array
grid.set_active_scalars('u')

plotter = pyvista.Plotter()
plotter.add_text('uh' , position="upper_edge", font_size=14, color="black")
plotter.add_mesh(grid, show_edges=True)
plotter.view_xy()
if not pyvista.OFF_SCREEN:
    plotter.show()
else:
    figuer = plotter.screenshot('robin_neumann_dirichlet.png')
    
V_ex = functionspace(mesh, ('Lagrange', 2))
u_exact = Function(V_ex)
u_exact.interpolate(u_ex)
L2_error = np.sqrt(
    mesh.comm.allreduce(assemble_scalar(form((uh-u_exact)**2*dx)), op=MPI.SUM)
)

u_vertex_values = uh.x.array
uex_1 = Function(V)
uex_1.interpolate(u_ex)
u_ex_vertex_values = uex_1.x.array
max_error = np.max(np.abs(u_ex_vertex_values - u_vertex_values))
max_error = mesh.comm.allreduce(max_error, op=MPI.MAX)

print(f'error_L2 : {L2_error:.2e}')
print(f'Error_max : {max_error:.2e}')


import matplotlib.pyplot as plt
from dolfinx.fem import Function
import numpy as np
from dolfinx.plot import vtk_mesh

# -------------------------
# 1. Save the mesh visualization using PyVista
# -------------------------
pyvista_cells, cell_types, geometry = vtk_mesh(V)
grid = pyvista.UnstructuredGrid(pyvista_cells, cell_types, geometry)
grid.point_data['u_numeric'] = uh.x.array

u_exact_fun = Function(V)
u_exact_fun.interpolate(u_ex)
grid.point_data['u_exact'] = u_exact_fun.x.array

p1 = pyvista.Plotter(off_screen=True)
p1.add_mesh(grid, scalars="u_numeric", show_edges=True, opacity=0.6, cmap="viridis")
p1.add_mesh(grid, scalars="u_exact", show_edges=False, opacity=0.3, cmap="plasma")
p1.add_text("Numerical (viridis) vs Exact (plasma)", position="upper_edge", font_size=14)

p1.screenshot("1Visualization.png")

# -------------------------
# 2. Plot the 1D solution comparison along y=0.5
# -------------------------
coords = mesh.geometry.x
uh_values = uh.x.array
uex_values = u_exact_fun.x.array

mask = np.isclose(coords[:,1], 0.5)
x_line = coords[mask,0]
uh_line = uh_values[mask]
uex_line = uex_values[mask]

plt.figure(figsize=(6,4))
plt.plot(x_line, uh_line, 'o-', label="Numerical")
plt.plot(x_line, uex_line, 's--', label="Exact")
plt.xlabel("x")
plt.ylabel("u")
plt.title("Comparison along y=0.5")
plt.legend()
plt.grid(True)

plt.savefig("2yzero.png", dpi=300, bbox_inches="tight")
plt.close()

# -------------------------
# 3. Plot the pointwise error along the same line
# -------------------------
plt.figure(figsize=(6,4))
plt.plot(x_line, np.abs(uh_line - uex_line), 'r.-', label="Error")
plt.xlabel("x")
plt.ylabel("|u_numeric - u_exact|")
plt.title("Pointwise Error along y=0.5")
plt.legend()
plt.grid(True)

plt.savefig("3error.png", dpi=300, bbox_inches="tight")
plt.close()
