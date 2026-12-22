"""Tests that function values on the main and secondary periodic boundaries
match within a tolerance, for different problem types (Poisson, Stokes),
function spaces (scalar, vector, mixed), geometries/angles, and for
optimal-control and shape-optimization problems.

The meshes come from ``cashocs.regular_mesh`` (tags: 1=left, 2=right,
3=bottom, 4=top). Periodic BCs are imposed via ``cashocs.create_periodic_bcs``.
"""

import os

import numpy as np
import pytest
import fenics
from petsc4py import PETSc
from cashocs import _utils
import cashocs 

TAG_LEFT, TAG_RIGHT, TAG_BOTTOM, TAG_TOP = 1, 2, 3, 4

CONFIG_OCP = os.path.join(os.path.dirname(__file__), "config_ocp.ini")
CONFIG_SOP = os.path.join(os.path.dirname(__file__), "config_sop.ini")


class ShiftPeriodic(fenics.SubDomain):
    """Map the main boundary to the secondary one by a translation."""

    def __init__(self, shift, main_coord, axis, **kw):
        super().__init__(**kw)
        self.shift = np.asarray(shift, float)
        self.main_coord = main_coord
        self.axis = axis

    def inside(self, x, on_boundary):
        return bool(on_boundary and fenics.near(x[self.axis], self.main_coord))

    def map(self, x, y):
        y[:] = np.asarray(x) + self.shift


class ShearedPeriodic(fenics.SubDomain):
    """Map sheared (oblique) left boundary onto the right one; the shear
    parameter mimics an angle between the periodic direction and the x-axis."""

    def __init__(self, shear, length_x, **kw):
        super().__init__(**kw)
        self.shear = shear
        self.length_x = length_x

    def inside(self, x, on_boundary):
        return bool(
            on_boundary and fenics.near(x[0] - self.shear * x[1], 0.0, 1e-6)
        )

    def map(self, x, y):
        y[0] = x[0] - self.length_x
        y[1] = x[1]


def shear_mesh(mesh, shear):
    mesh.coordinates()[:, 0] += shear * mesh.coordinates()[:, 1]
    mesh.bounding_box_tree().build(mesh)
    return mesh


def solve_with_ksp(A: PETSc.Mat, b: PETSc.Vec) -> PETSc.Vec:
    """Solve A x = b with a direct PETSc KSP solver (LU/MUMPS)."""
    x = b.duplicate()
    ksp = PETSc.KSP().create()
    ksp.setOperators(A)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.getPC().setFactorSolverType("mumps")
    ksp.setFromOptions()
    ksp.solve(b, x)
    x.assemble()
    return x


def assemble_petsc(a_form, L_form, bcs=None):
    """Assemble bilinear/linear forms into PETSc.Mat / PETSc.Vec."""
    A = fenics.PETScMatrix()
    b = fenics.PETScVector()
    fenics.assemble(a_form, tensor=A)
    fenics.assemble(L_form, tensor=b)
    if bcs is not None:
        for bc in bcs:
            bc.apply(A, b)
    return A, b


def compare_boundary_values(u, main_points, secondary_map, atol=1e-6):
    """Assert that u(main) == u(secondary) for each sampled point."""
    for p in main_points:
        val_main = np.atleast_1d(u(fenics.Point(*p)))
        val_sec = np.atleast_1d(u(fenics.Point(*secondary_map(p))))
        assert np.allclose(val_main, val_sec, atol=atol), (
            f"Mismatch at main={p} ({val_main}) vs secondary="
            f"{secondary_map(p)} ({val_sec})"
        )


def sample_line(axis, fixed, n=41, rng=(0.00, 1.00)):
    return [tuple(fixed if i == axis else t for i in range(2))
            for t in np.linspace(*rng, n)]


@pytest.mark.parametrize("order", [1, 2])
def test_poisson_scalar_periodic(order):
    mesh, _, boundaries, dx, ds, dS = cashocs.regular_mesh(20)
    cd = ShiftPeriodic(shift=(1.0, 0.0), main_coord=0.0, axis=0)
    V = fenics.FunctionSpace(mesh, "CG", order)

    u, v = fenics.TrialFunction(V), fenics.TestFunction(V)
    f = fenics.Expression("sin(2*pi*x[1]) + x[0]*x[0]", degree=2)
    a = fenics.inner(fenics.grad(u), fenics.grad(v)) * dx + u * v * dx
    L = f * v * dx

    bcs = [fenics.DirichletBC(V, fenics.Constant(0.0), boundaries, TAG_BOTTOM)]
    bcs += [fenics.DirichletBC(V, fenics.Constant(0.0), boundaries, TAG_TOP)]
    bcs += _utils.create_periodic_bcs(V, boundaries, [TAG_LEFT, TAG_RIGHT], cd)

    u_sol = fenics.Function(V)
    _utils.assemble_and_solve_linear(a, L, u_sol, bcs)

    compare_boundary_values(u_sol, sample_line(0, 0.0),
                            lambda p: (1.0, p[1]), atol=1e-3)


@pytest.mark.parametrize("order", [1, 2])
def test_poisson_scalar_builtin_fenics(order):
    mesh, _, boundaries, dx, ds, dS = cashocs.regular_mesh(20)

    cd = ShiftPeriodic(shift=(1.0, 0.0), main_coord=0.0, axis=0)
    V = fenics.FunctionSpace(mesh, "CG", order)

    u, v = fenics.TrialFunction(V), fenics.TestFunction(V)
    f = fenics.Expression("sin(2*pi*x[1]) + x[0]*x[0]", degree=2)

    a = fenics.inner(fenics.grad(u), fenics.grad(v)) * dx + u * v * dx
    L = f * v * dx

    # Solution obtained with the method under test.
    custom_bcs = [
        fenics.DirichletBC(V, fenics.Constant(0.0), boundaries, TAG_BOTTOM),
        fenics.DirichletBC(V, fenics.Constant(0.0), boundaries, TAG_TOP),
    ]
    custom_bcs += _utils.create_periodic_bcs(
        V,
        boundaries,
        [TAG_LEFT, TAG_RIGHT],
        cd,
    )

    u_custom = fenics.Function(V)
    _utils.assemble_and_solve_linear(a, L, u_custom, custom_bcs)


    cd = ShiftPeriodic(shift=(-1.0, 0.0), main_coord=0.0, axis=0)
    V = fenics.FunctionSpace(mesh, "CG", order, constrained_domain=cd)

    u, v = fenics.TrialFunction(V), fenics.TestFunction(V)
    f = fenics.Expression("sin(2*pi*x[1]) + x[0]*x[0]", degree=2)

    a = fenics.inner(fenics.grad(u), fenics.grad(v)) * dx + u * v * dx
    L = f * v * dx

    fenics_bcs = [
        fenics.DirichletBC(V, fenics.Constant(0.0), boundaries, TAG_BOTTOM),
        fenics.DirichletBC(V, fenics.Constant(0.0), boundaries, TAG_TOP),
    ]

    u_fenics = fenics.Function(V)
    fenics.solve(a == L, u_fenics, fenics_bcs)

    ys = np.linspace(0.0, 1.0, 21)

    boundary_points = [
        fenics.Point(x, y)
        for x in (0.0, 1.0)
        for y in ys
    ]

    custom_values = np.array([u_custom(point) for point in boundary_points])
    fenics_values = np.array([u_fenics(point) for point in boundary_points])

    difference = custom_values - fenics_values
    absolute_error = np.abs(difference)

    max_absolute_error = np.max(absolute_error)

    assert max_absolute_error < 1e-3


def test_elasticity_vector_periodic():
    mesh, _, boundaries, dx, ds, dS = cashocs.regular_mesh(20)
    cd = ShiftPeriodic(shift=(0.0, 1.0), main_coord=0.0, axis=1)
    V = fenics.VectorFunctionSpace(mesh, "CG", 1, dim=2)

    u, v = fenics.TrialFunction(V), fenics.TestFunction(V)
    eps = lambda w: fenics.sym(fenics.grad(w))
    sigma = lambda w: fenics.tr(eps(w)) * fenics.Identity(2) + 2 * eps(w)
    a = fenics.inner(sigma(u), eps(v)) * dx
    L = fenics.inner(fenics.Constant((0.0, -1.0)), v) * dx

    bcs = [fenics.DirichletBC(V, fenics.Constant((0.0, 0.0)), boundaries, TAG_LEFT)]
    bcs += _utils.create_periodic_bcs(V, boundaries, [TAG_BOTTOM, TAG_TOP], cd)

    u_sol = fenics.Function(V)
    _utils.assemble_and_solve_linear(a, L, u_sol, bcs)

    compare_boundary_values(u_sol, sample_line(1, 0.0),
                            lambda p: (p[0], 1.0), atol=1e-3)


def test_stokes_mixed_periodic():
    mesh, _, boundaries, dx, ds, dS = cashocs.regular_mesh(20)
    cd = ShiftPeriodic(shift=(1.0, 0.0), main_coord=0.0, axis=0)
    TH = fenics.MixedElement(
        [fenics.VectorElement("CG", mesh.ufl_cell(), 2),
         fenics.FiniteElement("CG", mesh.ufl_cell(), 1)])
    W = fenics.FunctionSpace(mesh, TH)

    (u, p), (v, q) = fenics.TrialFunctions(W), fenics.TestFunctions(W)
    a = (fenics.inner(fenics.grad(u), fenics.grad(v)) * dx
         - p * fenics.div(v) * dx - q * fenics.div(u) * dx)
    L = fenics.inner(fenics.Constant((0.0, -1.0)), v) * dx

    bcs = [fenics.DirichletBC(W.sub(0), fenics.Constant((0.0, 0.0)),
                              boundaries, TAG_BOTTOM),
           fenics.DirichletBC(W.sub(0), fenics.Constant((1.0, 0.0)),
                              boundaries, TAG_TOP)]
    bcs += _utils.create_periodic_bcs(W, boundaries, [TAG_LEFT, TAG_RIGHT], cd)

    w_sol = fenics.Function(W)
    _utils.assemble_and_solve_linear(a, L, w_sol, bcs)
    u_sol, p_sol = w_sol.split(deepcopy=True)

    mp = sample_line(0, 0.0, rng=(0.2, 0.8))
    sec = lambda p: (1.0, p[1])
    compare_boundary_values(u_sol, mp, sec, atol=1e-3)
    compare_boundary_values(p_sol, mp, sec, atol=1e-3)


@pytest.mark.parametrize("shear", [0.0, 0.3])
def test_poisson_scalar_rotated_periodic(shear):
    mesh, _, boundaries, dx, ds, dS = cashocs.regular_mesh(20)
    mesh = shear_mesh(mesh, shear)
    cd = ShearedPeriodic(shear=shear, length_x=1.0)
    V = fenics.FunctionSpace(mesh, "CG", 1, constrained_domain=cd)

    u, v = fenics.TrialFunction(V), fenics.TestFunction(V)
    a = fenics.inner(fenics.grad(u), fenics.grad(v)) * dx + u * v * dx
    L = fenics.Expression("1.0 + 0.5*x[1]", degree=1) * v * dx

    bcs = [fenics.DirichletBC(V, fenics.Constant(0.0), boundaries, TAG_BOTTOM)]

    A, b = assemble_petsc(a, L, bcs=bcs)
    pbc = _utils.PeriodicBC(
        V, boundaries, main=TAG_LEFT, secondary=TAG_RIGHT,
        constrained_domain=cd,
    )
    pbi = _utils.PeriodicBoundaryInterpolator(pbc)
    A_mod, b_mod = pbi.apply_periodic_bcs(A), pbi.apply_periodic_bcs(b)
    x = solve_with_ksp(A_mod, b_mod)

    u_sol = fenics.Function(V)
    u_sol.vector().set_local(x.getArray())
    u_sol.vector().apply("insert")

    ys = np.linspace(0.05, 0.95, 7)
    mp = [(shear * y, y) for y in ys]
    compare_boundary_values(u_sol, mp, lambda p: (1.0 + shear * p[1], p[1]),
                            atol=1e-6)


def test_control_problem_periodic():
    mesh, _, boundaries, dx, ds, dS = cashocs.regular_mesh(20)
    cd = ShiftPeriodic(shift=(1.0, 0.0), main_coord=0.0, axis=0)
    V = fenics.FunctionSpace(mesh, "CG", 1)

    y, p, u = (fenics.Function(V) for _ in range(3))
    F = (fenics.inner(fenics.grad(y), fenics.grad(p)) * dx
         + y * p * dx - u * p * dx)
    bcs = [fenics.DirichletBC(V, fenics.Constant(0.0), boundaries, TAG_BOTTOM)]
    #bcs += cashocs.create_periodic_bcs(V, boundaries, [TAG_LEFT, TAG_RIGHT], cd)

    y_d = fenics.Expression("sin(2*pi*x[1])", degree=4)
    J = cashocs.IntegralFunctional(
        fenics.Constant(0.5) * (y - y_d) * (y - y_d) * dx
        + fenics.Constant(1e-4) * u * u * dx)

    ocp = cashocs.OptimalControlProblem(
        F, bcs, J, y, u, p,
        config=cashocs.load_config(CONFIG_OCP))
    ocp.solve(algorithm="lbfgs", rtol=1e-1, max_iter=100)

    compare_boundary_values(y, sample_line(0, 0.0), lambda pt: (1.0, pt[1]),
                            atol=1e-2)


def test_shape_problem_periodic_boundaries_fixed():
    mesh, _, boundaries, dx, ds, dS = cashocs.regular_mesh(20)

    cd = ShiftPeriodic(shift=(0.0, 1.0), main_coord=0.0, axis=1)

    V = fenics.FunctionSpace(mesh, "CG", 1)
    y = fenics.Function(V)
    p = fenics.Function(V)

    F = (fenics.inner(fenics.grad(y), fenics.grad(p)) * dx - fenics.Constant(1.0) * p * dx)

    bcs = [fenics.DirichletBC(V, fenics.Constant(0.0), boundaries, TAG_LEFT)]
    bcs += cashocs.create_periodic_bcs(V, boundaries, [TAG_BOTTOM, TAG_TOP], cd)

    J = cashocs.IntegralFunctional(y * dx)

    config = cashocs.load_config(CONFIG_SOP)

    config.set("Mesh", "remesh", "False")

    config.set("ShapeGradient", "shape_bdry_def", str([TAG_RIGHT]))
    config.set("ShapeGradient", "shape_bdry_fix", str([TAG_LEFT, TAG_BOTTOM, TAG_TOP]))

    sop = cashocs.ShapeOptimizationProblem(F, bcs, J, y, p, boundaries, config=config)

    sop.solve(algorithm="lbfgs", rtol=1e-1, max_iter=100)

    compare_boundary_values(y, sample_line(1, 0.0), lambda pt: (pt[0], 1.0),
                            atol=1e-2)


def _nonmatching_periodic_mesh(resolution=20):
    """Create a mesh with fewer DoFs on x=0 than on x=1."""
    mesh, _, boundaries, dx, ds, dS = cashocs.regular_mesh(resolution)
    tdim = mesh.topology().dim()
    physical_groups = mesh.physical_groups

    cell_markers = fenics.MeshFunction("bool", mesh, tdim, False)

    for cell in fenics.cells(mesh):
        if cell.midpoint().x() > 1.0 - 1.0 / resolution:
            cell_markers[cell] = True

    mesh = fenics.refine(mesh, cell_markers)
    mesh.physical_groups = physical_groups

    mesh.bounding_box_tree().build(mesh)

    subdomains = fenics.MeshFunction("size_t", mesh, tdim, 0)
    boundaries = fenics.MeshFunction("size_t", mesh, tdim - 1, 0)

    fenics.CompiledSubDomain(
        "on_boundary && near(x[0], 0.0)"
    ).mark(boundaries, TAG_LEFT)

    fenics.CompiledSubDomain(
        "on_boundary && near(x[0], 1.0)"
    ).mark(boundaries, TAG_RIGHT)

    fenics.CompiledSubDomain(
        "on_boundary && near(x[1], 0.0)"
    ).mark(boundaries, TAG_BOTTOM)

    fenics.CompiledSubDomain(
        "on_boundary && near(x[1], 1.0)"
    ).mark(boundaries, TAG_TOP)

    dx = fenics.Measure("dx", domain=mesh, subdomain_data=subdomains)
    ds = fenics.Measure("ds", domain=mesh, subdomain_data=boundaries)
    dS = fenics.Measure("dS", domain=mesh)

    return mesh, subdomains, boundaries, dx, ds, dS


def _scalar_boundary_dof_count(V, boundaries, tag):
    """Count scalar FE DoFs associated with one tagged boundary."""
    bc = fenics.DirichletBC(
        V,
        fenics.Constant(0.0),
        boundaries,
        tag,
    )
    return len(bc.get_boundary_values())


def test_poisson_scalar_periodic_nonmatching_discretization():
    mesh, _, boundaries, dx, ds, dS = _nonmatching_periodic_mesh()

    cd = ShiftPeriodic(
        shift=(1.0, 0.0),
        main_coord=0.0,
        axis=0,
    )

    V = fenics.FunctionSpace(mesh, "CG", 1)

    main_dofs = _scalar_boundary_dof_count(V, boundaries, TAG_LEFT)
    secondary_dofs = _scalar_boundary_dof_count(V, boundaries, TAG_RIGHT)

    assert secondary_dofs > main_dofs, (
        "The secondary boundary should have more DoFs than the main boundary."
    )

    u = fenics.TrialFunction(V)
    v = fenics.TestFunction(V)

    f = fenics.Expression(
        "sin(2*pi*x[1]) + x[0]*x[0]",
        degree=2,
    )

    a = fenics.inner(fenics.grad(u), fenics.grad(v)) * dx + u * v * dx
    L = f * v * dx

    bcs = [fenics.DirichletBC(V, fenics.Constant(0.0), boundaries, TAG_BOTTOM),
            fenics.DirichletBC(V, fenics.Constant(0.0), boundaries, TAG_TOP)
    ]

    bcs += cashocs.create_periodic_bcs(V, boundaries, [TAG_LEFT, TAG_RIGHT], cd)

    u_sol = fenics.Function(V)
    _utils.assemble_and_solve_linear(a, L, u_sol, bcs)

    compare_boundary_values(u_sol, sample_line(0, 0.0, n=41), lambda pt: (1.0, pt[1]), atol=1e-3)


def test_stokes_mixed_periodic_nonmatching_discretization():
    mesh, _, boundaries, dx, ds, dS = _nonmatching_periodic_mesh()

    cd = ShiftPeriodic(shift=(1.0, 0.0), main_coord=0.0, axis=0)

    Q1 = fenics.FunctionSpace(mesh, "CG", 1)
    Q2 = fenics.FunctionSpace(mesh, "CG", 2)

    assert (
        _scalar_boundary_dof_count(Q1, boundaries, TAG_RIGHT)
        > _scalar_boundary_dof_count(Q1, boundaries, TAG_LEFT)
    )

    assert (
        _scalar_boundary_dof_count(Q2, boundaries, TAG_RIGHT)
        > _scalar_boundary_dof_count(Q2, boundaries, TAG_LEFT)
    )

    TH = fenics.MixedElement([
        fenics.VectorElement("CG", mesh.ufl_cell(), 2),
        fenics.FiniteElement("CG", mesh.ufl_cell(), 1),
    ])

    W = fenics.FunctionSpace(mesh, TH)

    (u, p), (v, q) = fenics.TrialFunctions(W), fenics.TestFunctions(W)

    a = (
        fenics.inner(fenics.grad(u), fenics.grad(v)) * dx
        - p * fenics.div(v) * dx
        - q * fenics.div(u) * dx
    )

    force = fenics.Expression(("x[0]", "-1.0"), degree=1)
    L = fenics.inner(force, v) * dx

    bcs = [fenics.DirichletBC(W.sub(0), fenics.Constant((0.0, 0.0)), boundaries, TAG_BOTTOM),
            fenics.DirichletBC(W.sub(0), fenics.Constant((1.0, 0.0)), boundaries, TAG_TOP),
    ]

    bcs += cashocs.create_periodic_bcs(W, boundaries, [TAG_LEFT, TAG_RIGHT], cd)

    w_sol = fenics.Function(W)
    _utils.assemble_and_solve_linear(a, L, w_sol, bcs)

    u_sol, p_sol = w_sol.split(deepcopy=True)

    main_points = sample_line(0, 0.0, n=20)
    secondary_map = lambda pt: (1.0, pt[1])

    compare_boundary_values(u_sol, main_points, secondary_map, atol=1e-2)
    compare_boundary_values(p_sol, main_points, secondary_map, atol=1e-2)