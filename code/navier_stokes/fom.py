import config
from imex_model import IMEXModel

from mpi4py import MPI
from petsc4py import PETSc

from basix.ufl import element, mixed_element
from dolfinx.fem import Constant, Function, functionspace, dirichletbc, locate_dofs_topological, locate_dofs_geometrical
from dolfinx.io import VTKFile
from dolfinx.io import gmsh as gmshio
from dolfinx.plot import vtk_mesh
from ufl import (FacetNormal, Measure, TestFunctions, TrialFunctions,
                 as_vector, div, dx, inner, grad, sin, pi)

from pymor.bindings.fenicsx import (
    FenicsxMatrixBasedOperator,
    FenicsxLinearSolver,
    FenicsxOperator,
    FenicsxVectorSpace
)
from pymor.core.base import ImmutableObject
from pymor.operators.block import BlockColumnOperator
from pymor.parameters.functionals import ProjectionParameterFunctional
from pymor.vectorarrays.block import BlockVectorSpace
import gmsh
import numpy as np
import pyvista


_fom = None

def get_fom():
    global _fom
    if _fom is None:
        _fom = FenicsxNavierStokesModel(config.T, config.DT, refine=config.REFINE)
    return _fom


class FenicsxNavierStokesModel(IMEXModel):
    # The dolfinx/gmsh code is based on https://jsdokken.com/dolfinx-tutorial/chapter2/ns_code2.html
    # but uses a basic IMEX scheme instead of IPCS.

    INLET_MARKER, OUTLET_MARKER, WALL_MARKER, OBSTACLE_MARKER = 2, 3, 4, 5

    def __init__(self, T=8, dt=0.0005, refine=False, inlet_expression=lambda t: sin(pi*t/8)):
        self.__auto_init(locals())

        mesh, ft = self._create_mesh(refine)

        # spaces
        def spaces(mesh):
            V = functionspace(mesh, mixed_element([element("Lagrange", mesh.topology.cell_name(), 2, shape=(mesh.geometry.dim, )),
                                                   element("Lagrange", mesh.topology.cell_name(), 1)]))
            V0, V1 = V.sub(0), V.sub(1)
            V_u, V_p = V0.collapse()[0], V1.collapse()[1]
            return V, V0, V1, V_u, V_p

        V, V0, V1, V_u, V_p = spaces(mesh)

        # boundary conditions
        def inlet(V, V0, V_u):
            def inlet_velocity(x):
                values = np.zeros((2, x.shape[1]), dtype=PETSc.ScalarType)
                values[0] = 1.5*4*x[1]*(0.41-x[1])/(0.41)**2
                return values

            u_inlet = Function(V_u)
            u_inlet.interpolate(inlet_velocity)
            bcu_inflow = dirichletbc(u_inlet, locate_dofs_geometrical((V0, V_u), lambda X: X[0] < 1e-7), V0)

            U_inlet = Function(V)
            bcu_inflow.set(U_inlet.x.petsc_vec)

            return bcu_inflow, U_inlet

        bcu_inflow, U_inlet = inlet(V, V0, V_u)
        u_nonslip = Function(V_u)
        bcu_walls = dirichletbc(u_nonslip, locate_dofs_topological((V0, V_u), 1, ft.find(self.WALL_MARKER)), V0)
        bcu_obstacle = dirichletbc(u_nonslip, locate_dofs_topological((V0, V_u), 1, ft.find(self.OBSTACLE_MARKER)), V0)
        bcs = [bcu_inflow, bcu_obstacle, bcu_walls]

        # Operators
        u, p = TrialFunctions(V)
        v, q = TestFunctions(V)

        mass = inner(u, v) * dx
        stokes_diff = inner(grad(u), grad(v)) * dx
        stokes_offdiag = (-inner(p, div(v)) - inner(div(u), q)) * dx

        def rhs_form(mesh, V, U_inlet):
            v, q = TestFunctions(V)
            U_ = Function(V)
            mu = Constant(mesh, PETSc.ScalarType(1))
            t = Constant(mesh, PETSc.ScalarType(1))
            U_inlet_t = inlet_expression(t) * U_inlet.sub(0)
            U_inlet_t_p_dt = inlet_expression(t+dt) * U_inlet.sub(0)
            rhs = -(inner(U_inlet_t_p_dt - U_inlet_t, v)/dt + mu * inner(grad(U_inlet_t_p_dt), grad(v)) -
                    inner(div(U_inlet_t_p_dt), q) + inner(grad(U_.sub(0) + U_inlet_t) * (U_.sub(0) + U_inlet_t), v)) * dx
            return rhs, U_, mu, t

        rhs, U_, mu, t = rhs_form(mesh, V, U_inlet)

        n = -FacetNormal(mesh)
        dObs = Measure("ds", domain=mesh, subdomain_data=ft, subdomain_id=self.OBSTACLE_MARKER)
        u_t = inner(as_vector((n[1], -n[0])), v)
        drag0 = 2 / 0.1 * (inner(grad(u_t), n) * n[1]) * dObs  # * mu
        drag1 = 2 / 0.1 * (- q * n[0]) * dObs                  # * 1
        lift0 = -2 / 0.1 * (inner(grad(u_t), n) * n[0]) * dObs # * mu
        lift1 = -2 / 0.1 * (q * n[1]) * dObs                   # * 1

        # pyMOR wrapping
        self.parameters_own = {'mu': 1}

        self.space, self.u_space, self.p_space = FenicsxVectorSpace(V), FenicsxVectorSpace(V_u), FenicsxVectorSpace(V_p)

        E  = FenicsxMatrixBasedOperator(mass, None, bcs).assemble()

        stokes_diff_op = FenicsxMatrixBasedOperator(- stokes_diff, None, bcs).assemble()
        stokes_offdiag_op = FenicsxMatrixBasedOperator(- stokes_offdiag, None, bcs).assemble()
        mu_func = ProjectionParameterFunctional('mu', 1)
        F_i = stokes_diff_op * mu_func + stokes_offdiag_op

        class ExplicitOperator(FenicsxOperator):

            def _restrict_form(self, submesh):
                V, V0, _, V_u, _ = spaces(submesh)
                bcu_inflow, U_inlet = inlet(V, V0, V_u)
                rhs, U_, mu, t = rhs_form(submesh, V, U_inlet)
                return rhs, U_, {'mu': mu, 't': t}

        f_e = ExplicitOperator(rhs, U_, {'mu': mu, 't': t}, bcs=bcs, alpha=0.)

        num_steps = int(T / dt)
        inlet_coeffs = np.array([float(inlet_expression(t)) for t in (np.arange(num_steps) * dt + dt)])
        self.U_inlet, self.U_inlet_coeffs = self.space.make_array([U_inlet.x.petsc_vec.copy()]), inlet_coeffs

        drag_op = (FenicsxMatrixBasedOperator(drag0, functional=True).assemble() * mu_func +
                   FenicsxMatrixBasedOperator(drag1, functional=True).assemble())
        lift_op = (FenicsxMatrixBasedOperator(lift0, functional=True).assemble() * mu_func +
                   FenicsxMatrixBasedOperator(lift1, functional=True).assemble())
        g = BlockColumnOperator([drag_op, lift_op])

        solver = FenicsxLinearSolver(mesh.comm, method='preonly', preconditioner='lu')

        super().__init__(E, F_i, f_e, g, T, dt, solver,
                         visualizer=FenicsxNavierStokesVisualizer(V, dt))

    def apply_inlet_shift(self, U, copy=True):
        if copy:
            U = U.copy()
        U.axpy(self.U_inlet_coeffs, self.U_inlet)
        return U

    @classmethod
    def _create_mesh(cls, refine=False):
        if hasattr(cls, '_mesh'):
            assert refine == cls._mesh_refine
            return cls._mesh, cls._ft

        gmsh.initialize()

        L = 2.2
        H = 0.41
        c_x = c_y = 0.2
        r = 0.05
        gdim = 2
        mesh_comm = MPI.COMM_WORLD
        assert mesh_comm.rank == 0  # no MPI for now
        rectangle = gmsh.model.occ.addRectangle(0, 0, 0, L, H, tag=1)
        obstacle = gmsh.model.occ.addDisk(c_x, c_y, 0, r, r)
        fluid = gmsh.model.occ.cut([(gdim, rectangle)], [(gdim, obstacle)])  # NOQA
        gmsh.model.occ.synchronize()

        fluid_marker = 1
        volumes = gmsh.model.getEntities(dim=gdim)
        assert (len(volumes) == 1)
        gmsh.model.addPhysicalGroup(volumes[0][0], [volumes[0][1]], fluid_marker)
        gmsh.model.setPhysicalName(volumes[0][0], fluid_marker, "Fluid")

        inflow, outflow, walls, obstacle = [], [], [], []
        boundaries = gmsh.model.getBoundary(volumes, oriented=False)
        for boundary in boundaries:
            center_of_mass = gmsh.model.occ.getCenterOfMass(boundary[0], boundary[1])
            if np.allclose(center_of_mass, [0, H / 2, 0]):
                inflow.append(boundary[1])
            elif np.allclose(center_of_mass, [L, H / 2, 0]):
                outflow.append(boundary[1])
            elif np.allclose(center_of_mass, [L / 2, H, 0]) or np.allclose(center_of_mass, [L / 2, 0, 0]):
                walls.append(boundary[1])
            else:
                obstacle.append(boundary[1])
        gmsh.model.addPhysicalGroup(1, walls, cls.WALL_MARKER)
        gmsh.model.setPhysicalName(1, cls.WALL_MARKER, "Walls")
        gmsh.model.addPhysicalGroup(1, inflow, cls.INLET_MARKER)
        gmsh.model.setPhysicalName(1, cls.INLET_MARKER, "Inlet")
        gmsh.model.addPhysicalGroup(1, outflow, cls.OUTLET_MARKER)
        gmsh.model.setPhysicalName(1, cls.OUTLET_MARKER, "Outlet")
        gmsh.model.addPhysicalGroup(1, obstacle, cls.OBSTACLE_MARKER)
        gmsh.model.setPhysicalName(1, cls.OBSTACLE_MARKER, "Obstacle")

        # Create distance field from obstacle.
        # Add threshold of mesh sizes based on the distance field
        # LcMax -                  /--------
        #                      /
        # LcMin -o---------/
        #        |         |       |
        #       Point    DistMin DistMax
        res_min = r / 3
        distance_field = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(distance_field, "EdgesList", obstacle)
        threshold_field = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(threshold_field, "IField", distance_field)
        gmsh.model.mesh.field.setNumber(threshold_field, "LcMin", res_min)
        gmsh.model.mesh.field.setNumber(threshold_field, "LcMax", 0.25 * H)
        gmsh.model.mesh.field.setNumber(threshold_field, "DistMin", r)
        gmsh.model.mesh.field.setNumber(threshold_field, "DistMax", 2 * H)
        min_field = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(min_field, "FieldsList", [threshold_field])
        gmsh.model.mesh.field.setAsBackgroundMesh(min_field)


        gmsh.option.setNumber("Mesh.Algorithm", 8)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 2)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)
        gmsh.model.mesh.generate(gdim)
        if refine:
            gmsh.model.mesh.refine()
        gmsh.model.mesh.setOrder(2)
        gmsh.model.mesh.optimize("Netgen")


        mesh_data = gmshio.model_to_mesh(gmsh.model, mesh_comm, 0, gdim=gdim)
        mesh, ft = mesh_data.mesh, mesh_data.facet_tags
        ft.name = "Facet markers"
        cls._mesh, cls._ft, cls._mesh_refine = mesh, ft, refine

        return mesh, ft

    def to_blocks(self, U):
        dofs_u, dofs_p = self.V0.collapse()[0], self.V0.collapse()[1]
        R_U = self.u_space.zeros(len(U))
        R_P = self.p_space.zeros(len(U))
        for r_u, r_p, u in zip(R_U.vectors, R_P.vectors, U.vectors, strict=True):
            r_u.real_part.impl.array[:] = u.real_part.impl.array[dofs_u]
            r_p.real_part.impl.array[:] = u.real_part.impl.array[dofs_p]
        return BlockVectorSpace([self.u_space, self.p_space]).make_array([R_U, R_P])

    def from_blocks(self, U):
        dofs_u, dofs_p = self.V0.collapse()[0], self.V0.collapse()[1]
        R = self.solution_space.zeros(len(U))
        for r, u, p in zip(R.vectors, U.blocks[0].vectors, U.blocks[1].vectors, strict=True):
            r.real_part.impl.array[dofs_u] = u.real_part.impl.array
            r.real_part.impl.array[dofs_p] = p.real_part.impl.array
        return R


class FenicsxNavierStokesVisualizer(ImmutableObject):
    def __init__(self, V, dt):
        self.__auto_init(locals())

    @staticmethod
    def indices_for_num_values(U, num_values):
        return (np.arange(len(U)) if num_values is None or len(U) < num_values
                else np.linspace(0, len(U), num_values+1, dtype=int)[1:] - 1)

    def get_limits(self, U, num_values):
        out = Function(self.V)
        indices =  self.indices_for_num_values(U, num_values)
        u_min, u_max = np.inf, -np.inf
        p_min, p_max = np.inf, -np.inf
        for i in indices:
            u = U.vectors[i]
            out.x.array[:] = u.real_part.impl.array
            u_abs = np.linalg.norm(out.sub(0).collapse().x.array.real.reshape((-1,2)), axis=1)
            u_min, u_max = min(u_min, np.min(u_abs)), max(u_max, np.max(u_abs))
            p = out.sub(1).collapse().x.array.real
            p_min, p_max = min(p_min, np.min(p)), max(p_max, np.max(p))
        return [u_min, u_max], [p_min, p_max]

    def visualize(self, U, filename='out', num_values=100, vtk=False, u_lim=None, p_lim=None, colormap='viridis'):
        out = Function(self.V)
        indices =  self.indices_for_num_values(U, num_values)

        if vtk:
            vtk_u = VTKFile(self.V.mesh.comm, filename + "-u.vtu", "w")
            vtk_p = VTKFile(self.V.mesh.comm, filename + "-p.vtu", "w")

            for i in indices:
                u = U.vectors[i]
                #assert u.imag_part is None
                out.x.array[:] = u.real_part.impl.array
                vtk_u.write_function(out.sub(0).collapse(), i)
                vtk_p.write_function(out.sub(1).collapse(), i)

            vtk_u.close()
            vtk_p.close()
            return

        if u_lim is None or p_lim is None:
            u_lim, p_lim = self.get_limits(U, num_values)

        mesh_data = vtk_mesh(self.V.sub(0).collapse()[0])
        u_grid = pyvista.UnstructuredGrid(*mesh_data)
        u_grid.point_data['u'] = np.linalg.norm(out.sub(0).collapse().x.array.real.reshape((-1,2)), axis=1)
        pu = pyvista.Plotter(off_screen=True)
        actor = pu.add_mesh(u_grid, show_edges=False, cmap=colormap)
        actor.mapper.scalar_range = u_lim
        pu.view_xy()
        pu.camera.tight()
        pu.remove_scalar_bar()

        mesh_data = vtk_mesh(self.V.sub(1).collapse()[0])
        p_grid = pyvista.UnstructuredGrid(*mesh_data)
        p_grid.point_data['p'] = out.sub(1).collapse().x.array.real
        pp = pyvista.Plotter(off_screen=True)
        actor = pp.add_mesh(p_grid, show_edges=False, cmap=colormap)
        actor.mapper.scalar_range = p_lim
        pp.view_xy()
        pp.camera.tight()
        pp.remove_scalar_bar()

        for i_i, i in enumerate(indices):
            u = U.vectors[i]
            out.x.array[:] = u.real_part.impl.array
            u_grid.point_data['u'] = np.linalg.norm(out.sub(0).collapse().x.array.real.reshape((-1,2)), axis=1)
            p_grid.point_data['p'] = out.sub(1).collapse().x.array.real
            pp.render()
            pp.screenshot(f'{filename}_p_{i_i:05}'.replace('.', '_') + '.png')
            pu.render()
            pu.screenshot(f'{filename}_u_{i_i:05}'.replace('.', '_') + '.png')

        with open(f'{filename}_limits.txt', 'wt') as f:
            print(f'{u_lim[0]: .4e} {u_lim[1]: .4e}', file=f)
            print(f'{p_lim[0]: .4e} {p_lim[1]: .4e}', file=f)

        pu.close()
        pp.close()
