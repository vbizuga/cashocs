# Copyright (C) 2020-2026 Fraunhofer ITWM and Sebastian Blauth
#
# This file is part of cashocs.
#
# cashocs is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# cashocs is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with cashocs.  If not, see <https://www.gnu.org/licenses/>.

"""Linear algebra helper functions."""

from __future__ import annotations

import copy
import warnings
from typing import TYPE_CHECKING

import fenics
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.linalg import spsolve
from math import hypot

try:
    import ufl_legacy as ufl
except ImportError:
    import ufl

from cashocs import _exceptions
from cashocs import log
from cashocs import mpi
from cashocs._utils import forms as forms_module

if TYPE_CHECKING:
    from cashocs import _typing

iterative_ksp_options: _typing.KspOption = {
    "ksp_type": "cg",
    "pc_type": "hypre",
    "pc_hypre_type": "boomeramg",
    "pc_hypre_boomeramg_strong_threshold": 0.7,
    "ksp_rtol": 1e-20,
    "ksp_atol": 1e-50,
    "ksp_max_it": 1000,
}

direct_ksp_options: _typing.KspOption = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "mat_mumps_icntl_24": 1,
}


from scipy.sparse import csr_matrix, coo_matrix


def split_linear_forms(forms: list[ufl.Form]) -> tuple[list[ufl.Form], list[ufl.Form]]:
    """Splits a list of linear forms into left- and right-hand sides.

    Args:
        forms: A list of (linear) ufl forms.

    Returns:
        A tuple (lhs_forms, rhs_forms), where lhs_forms is the list of forms of the
        left-hand sides, and rhs_forms is the list of forms of the right-hand side.

    """
    lhs_list = []
    rhs_list = []
    for i in range(len(forms)):
        try:
            lhs, rhs = ufl.system(forms[i])
        except ufl.log.UFLException as ufl_exception:
            raise _exceptions.CashocsException(
                "The state system could not be transferred to a linear "
                "system.\n"
                "Perhaps you specified that the system is linear, "
                "although it is not.\n"
                "In your config, in the StateSystem section, "
                "try using is_linear = False."
            ) from ufl_exception
        lhs_list.append(lhs)

        if rhs.empty():
            test_function = lhs.arguments()[0]
            mesh = lhs.ufl_domain()
            dx = ufl.Measure("dx", mesh)
            zero_form = (
                ufl.dot(
                    fenics.Constant(np.zeros(test_function.ufl_shape)),
                    test_function,
                )
                * dx
            )
            rhs_list.append(zero_form)
        else:
            rhs_list.append(rhs)

    return lhs_list, rhs_list


@log.profile_execution_time("assembling the linear system")
def assemble_petsc_system(
    lhs_form: ufl.Form,
    rhs_form: ufl.Form,
    bcs: fenics.DirichletBC | forms_module.PerdiodicBC | list[fenics.DirichletBC|forms_module.PerdiodicBC] | None = None,
    A_tensor: fenics.PETScMatrix | None = None,  # pylint: disable=invalid-name
    b_tensor: fenics.PETScVector | None = None,
    preconditioner_form: ufl.Form | None = None,
    comm: MPI.Comm | None = None,
) -> tuple[PETSc.Mat, PETSc.Vec, PETSc.Mat]:
    """Assembles a system symmetrically and converts objects to PETSc format.

    Args:
        lhs_form: The UFL form for the left-hand side of the linear equation.
        rhs_form: The UFL form for the right-hand side of the linear equation.
        bcs: A list of Dirichlet boundary conditions or Periodic boundary conditions.
        A_tensor: A matrix into which the result is assembled. Default is ``None``.
        b_tensor: A vector into which the result is assembled. Default is ``None``.
        preconditioner_form: The UFL form for assembling the preconditioner. Must
            be a bilinear form.
        comm: The MPI communicator for the problem.

    Returns:
        A tuple (A, b), where A is the matrix of the linear system, and b is the vector
        of the linear system.

    Notes:
        This function always uses the ident_zeros method of the matrix in order to add a
        one to the diagonal in case the corresponding row only consists of zeros. This
        allows for well-posed problems on the boundary etc.

    """
    if comm is None:
        comm = mpi.COMM_WORLD

    mod_lhs_form = forms_module.bilinear_boundary_form_modification([lhs_form])[0]
    if A_tensor is None:
        A_tensor = fenics.PETScMatrix(comm)
    if b_tensor is None:
        b_tensor = fenics.PETScVector(comm)

    # Split boundary conditions
    if isinstance(bcs, list):
        dbcs = [bc for bc in bcs if type(bc) != forms_module.PeriodicBC]
        pbcs = [bc for bc in bcs if isinstance(bc, forms_module.PeriodicBC)]
    elif isinstance(bcs, fenics.DirichletBC):
        dbcs = [bcs]
        pbcs = None
    elif isinstance(bcs, forms_module.PeriodicBC):
        dbcs = None
        pbcs = [bcs]
    else:
        dbcs = bcs
        pbcs = None

    if pbcs:
        A_tensor = fenics.PETScMatrix(comm)
        b_tensor = fenics.PETScVector(comm)
    
    try:
        fenics.assemble_system(
            mod_lhs_form,
            rhs_form,
            dbcs,
            keep_diagonal=True,
            A_tensor=A_tensor,
            b_tensor=b_tensor,
        )

    except ValueError as value_exception:
        raise _exceptions.CashocsException(
            "The state system could not be transferred to a linear "
            "system.\n"
            "Perhaps you specified that the system is linear, "
            "although it is not.\n"
            "In your config, in the StateSystem section, "
            "try using is_linear = False."
        ) from value_exception

    if preconditioner_form is not None:
        P_tensor = fenics.PETScMatrix()  # pylint: disable=invalid-name
        c_tensor = fenics.PETScVector()
        fenics.assemble_system(
            preconditioner_form,
            rhs_form,
            dbcs,
            keep_diagonal=True,
            A_tensor=P_tensor,
            b_tensor=c_tensor,
        )

        if pbcs:
            for pbc in pbcs:
                PeriodicBoundaryInterpolator(pbc).apply_periodic_bcs(P_tensor)

        if dbcs:
            for bc in dbcs:
                bc.apply(P_tensor)

        P_tensor.ident_zeros()
        P = P_tensor.mat()  # pylint: disable=invalid-name
    else:
        P = None  # pylint: disable=invalid-name

    if pbcs:
        for pbc in pbcs:
            PBI = PeriodicBoundaryInterpolator(pbc)
            PBI.apply_periodic_bcs(A_tensor)
            PBI.apply_periodic_bcs(b_tensor)

    if dbcs:
        for bc in dbcs:
            if isinstance(bc, fenics.DirichletBC):
                bc.apply(A_tensor, b_tensor)

    A_tensor.ident_zeros()

    A = A_tensor.mat()  # pylint: disable=invalid-name
    b = b_tensor.vec()

    return A, b, P


def setup_petsc_options(
    objs: list[PETSc.KSP | PETSc.SNES], ksp_options: list[_typing.KspOption]
) -> None:
    """Sets up an (iterative) linear solver.

    This is used to pass user defined command line type options for PETSc
    to the PETSc KSP objects. Here, options[i] is applied to ksps[i].

    Args:
        objs: A list of PETSc objects (e.g. linear solvers) to which the (command line)
            options are applied to.
        ksp_options: A list of command line options that specify the solver
            from PETSc.

    """
    fenics.PETScOptions.clear()
    opts = PETSc.Options()

    for i in range(len(objs)):
        opts.clear()

        log.trace(f"Setting PETSc options for {objs[i]}")
        for key, value in ksp_options[i].items():
            log.trace(f"{key}: {value}")
            opts.setValue(key, value)

        objs[i].setFromOptions()


def _set_fieldsplit_index_sets(
    pc: PETSc.PC, function_space: fenics.FunctionSpace
) -> None:
    idx = []
    name = []
    for i in range(function_space.num_sub_spaces()):
        idx_i = PETSc.IS().createGeneral(function_space.sub(i).dofmap().dofs())
        idx.append(idx_i)
        name.append(f"{i:d}")

    idx_tuples = list(zip(name, idx, strict=True))
    try:
        pc.setFieldSplitIS(*idx_tuples)
    finally:
        for idx_i in idx:
            idx_i.destroy()


def setup_fieldsplit_preconditioner(
    fun: fenics.Function | None,
    ksp: PETSc.KSP,
    options: _typing.KspOption,
) -> None:
    """Sets up the preconditioner for the fieldsplit case.

    This defines the index sets which indicate where the splitting should take place.

    Args:
        fun: The function corresponding to the mixed system to be solved.
        ksp: The ksp object.
        options: The options for the ksp.

    """
    if fun is not None:
        if "pc_type" in options.keys() and options["pc_type"] == "fieldsplit":
            function_space = fun.function_space()
            comm = function_space.mesh().mpi_comm()
            if not function_space.num_sub_spaces() > 1:
                raise _exceptions.InputError(
                    "cashocs._utils.solve_linear_problem",
                    "ksp_options",
                    "You have specified a fieldsplit preconditioner, but the "
                    "problem to be solved is not a mixed one.",
                )

            if not any(key.endswith("_fields") for key in options.keys()):
                pc = ksp.getPC()
                pc.setType(PETSc.PC.Type.FIELDSPLIT)
                _set_fieldsplit_index_sets(pc, function_space)
            else:
                dof_total = function_space.dofmap().dofs()
                offset = np.min(dof_total)

                num_sub_spaces = function_space.num_sub_spaces()
                dof_list = [
                    np.array(function_space.sub(i).dofmap().dofs())
                    for i in range(num_sub_spaces)
                ]

                section = PETSc.Section().create(comm)
                section.setNumFields(num_sub_spaces)

                for i in range(num_sub_spaces):
                    section.setFieldName(i, f"{i:d}")
                    section.setFieldComponents(i, 1)
                section.setChart(0, len(dof_total))
                for field_idx, dofs in enumerate(dof_list):
                    for i in dofs:
                        section.setDof(i - offset, 1)
                        section.setFieldDof(i - offset, field_idx, 1)
                section.setUp()

                dm = PETSc.DMShell().create(comm)
                dm.setDefaultSection(section)
                dm.setUp()

                ksp.setDM(dm)
                petsc_version = PETSc.Sys.getVersion()
                if petsc_version[0] == 3 and petsc_version[1] >= 25:
                    ksp.setDMActive(ksp.DMActive.ALL, False)
                else:
                    ksp.setDMActive(False)
                dm.destroy()
                section.destroy()


def define_ksp_options(
    ksp_options: _typing.KspOption | None = None,
) -> _typing.KspOption:
    """Defines the KSP options to be used by PETSc.

    If no options are supplied, the direct solver mumps will be used.

    Args:
        ksp_options: The KSP options for PETSc

    Returns:
        The KSP options that are supplied of the default ones (for mumps).

    """
    if ksp_options is None:
        options = copy.deepcopy(direct_ksp_options)
    else:
        options = ksp_options

    return options


def setup_matrix_and_preconditioner(
    ksp: PETSc.KSP,
    A: PETSc.Mat | None = None,  # pylint: disable=invalid-name
    P: PETSc.Mat | None = None,  # pylint: disable=invalid-name
) -> None:
    """Set up the system matrix and preconditioner for a linear solve.

    Args:
        ksp: The KSP object used to solve the problem.
        A: The system matrix or `None`.
        P: The preconditioner matrix or `None`.

    """
    if A is not None:
        if P is None:
            ksp.setOperators(A)
        else:
            ksp.setOperators(A, P)
    else:
        A = ksp.getOperators()[0]
        if A.size[0] == -1 and A.size[1] == -1:
            raise _exceptions.InputError(
                "cashocs._utils.solve_linear_problem",
                "ksp",
                "The KSP object has to be initialized with some Matrix in case A is "
                "None.",
            )


def solve_linear_problem(
    A: PETSc.Mat | None = None,  # pylint: disable=invalid-name
    b: PETSc.Vec | None = None,
    fun: fenics.Function | None = None,
    ksp_options: _typing.KspOption | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    P: PETSc.Mat | None = None,  # pylint: disable=invalid-name
    linear_solver: LinearSolver | None = None,
) -> PETSc.Vec:
    """Solves a finite dimensional linear problem.

    An overview over possible command line options for the PETSc KSP object can
    be found at `<https://petsc.org/release/manualpages/KSP/>`_ and options for the
    preconditioners can be found at `<https://petsc.org/release/manualpages/PC/>`_.

    Args:
        A: The PETSc matrix corresponding to the left-hand side of the problem. If
            this is None, then the matrix stored in the ksp object is used. Raises
            an error if no matrix is stored. Default is None.
        b: The PETSc vector corresponding to the right-hand side of the problem.
            If this is None, then a zero right-hand side is assumed, and a zero vector
            is returned. Default is None.
        fun: The function which will store the solution of the problem. If this is
            None, then a new vector will be created (and returned).
        ksp_options: The options for the PETSc ksp object. If this is None (the default)
            a direct method is used.
        rtol: The relative tolerance used in case an iterative solver is used for
            solving the linear problem. Overrides the specification in the ksp object
            and ksp_options.
        atol: The absolute tolerance used in case an iterative solver is used for
            solving the linear problem. Overrides the specification in the ksp object
            and ksp_options.
        comm: The MPI communicator for the problem.
        P: The PETSc matrix corresponding to the preconditioner. If this is None, then
            the left-hand-side matrix A is used to build the preconditioner.
        linear_solver: The LinearSolver that should be used to solve the problem.

    Returns:
        The solution vector.

    """
    log.warning(
        "The function cashocs._utils.linalg.solve_linear_problem is "
        "deprecated and will be removed in a future version. Please use"
        "the solve method of cashocs._utils.linalg.LinearSolver instead."
    )

    if linear_solver is None:
        linear_solver = LinearSolver()

    return linear_solver.solve(
        fun, A=A, b=b, ksp_options=ksp_options, rtol=rtol, atol=atol, P=P
    )


def assemble_and_solve_linear(
    lhs_form: ufl.Form,
    rhs_form: ufl.Form,
    function: fenics.Function,
    bcs: fenics.DirichletBC | forms_module.PeriodicBC | list[fenics.DirichletBC | forms_module.PeriodicBC] | None = None,
    A: fenics.PETScMatrix | None = None,  # pylint: disable=invalid-name
    b: fenics.PETScVector | None = None,
    ksp_options: _typing.KspOption | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    preconditioner_form: ufl.Form | None = None,
    linear_solver: LinearSolver | None = None,
) -> None:
    """Assembles and solves a linear system.

    Note that the solution is stored in the fenics.Function `function`, which is
    a required input parameter to this function.

    Args:
        lhs_form: The UFL form for the left-hand side of the linear equation.
        rhs_form: The UFL form for the right-hand side of the linear equation.
        function: The function which will be solution of the problem.
        bcs: A list of Dirichlet boundary conditions.
        A: A matrix into which the lhs is assembled. Default is ``None``.
        b: A vector into which the rhs is assembled. Default is ``None``.
        ksp_options: The options for the PETSc ksp object. If this is None (the default)
            a direct method is used.
        rtol: The relative tolerance used in case an iterative solver is used for
            solving the linear problem. Overrides the specification in the ksp object
            and ksp_options.
        atol: The absolute tolerance used in case an iterative solver is used for
            solving the linear problem. Overrides the specification in the ksp object
            and ksp_options.
        preconditioner_form: The UFL for assembling the preconditioner. Must be a
            bilinear form.
        linear_solver: The LinearSolver used to solve the problem.

    Returns:
        A PETSc vector containing the solution x.

    """
    # pylint: disable=invalid-name
    comm = function.function_space().mesh().mpi_comm()
    A_matrix, b_vector, P_matrix = assemble_petsc_system(
        lhs_form,
        rhs_form,
        bcs,
        A_tensor=A,
        b_tensor=b,
        preconditioner_form=preconditioner_form,
        comm=comm,
    )

    if linear_solver is None:
        linear_solver = LinearSolver()

    linear_solver.solve(
        function,
        A=A_matrix,
        b=b_vector,
        ksp_options=ksp_options,
        rtol=rtol,
        atol=atol,
        P=P_matrix,
    )


class LinearSolver:
    """A solver for linear problems arising from discretized PDEs."""

    @log.profile_execution_time("solving the linear system with PETSc KSP")
    def solve(
        self,
        function: fenics.Function,
        A: PETSc.Mat | None = None,  # pylint: disable=invalid-name
        b: PETSc.Vec | None = None,
        ksp_options: _typing.KspOption | None = None,
        rtol: float | None = None,
        atol: float | None = None,
        P: PETSc.Mat | None = None,  # pylint: disable=invalid-name
    ) -> None:
        """Solves a finite dimensional linear problem arising from a discretized PDE.

        Args:
            function: The function which will store the solution of the problem.
            A: The PETSc matrix corresponding to the left-hand side of the problem. If
                this is None, then the matrix stored in the ksp object is used. Raises
                an error if no matrix is stored. Default is None.
            b: The PETSc vector corresponding to the right-hand side of the problem.
                If this is None, then a zero right-hand side is assumed, and a zero
                vector is returned. Default is None.
            ksp_options: The options for the PETSc ksp object. If this is None (the
                default) a direct method is used.
            rtol: The relative tolerance used in case an iterative solver is used for
                solving the linear problem. Overrides the specification in the ksp
                object and ksp_options.
            atol: The absolute tolerance used in case an iterative solver is used for
                solving the linear problem. Overrides the specification in the ksp
                object and ksp_options.
            P: The PETSc matrix corresponding to the preconditioner.

        Returns:
            The solution vector.

        """
        self.comm = function.function_space().mesh().mpi_comm()
        ksp = PETSc.KSP().create(self.comm)
        setup_matrix_and_preconditioner(ksp, A, P)

        if b is None:
            function.vector().vec().set(0.0)
            function.vector().apply("")

        x = function.vector().vec()

        options = define_ksp_options(ksp_options)

        setup_fieldsplit_preconditioner(function, ksp, options)
        setup_petsc_options([ksp], [options])

        ksp.setTolerances(rtol=rtol, atol=atol)

        try:
            ksp.solve(b, x)
            converged_reason = ksp.getConvergedReason()
        finally:
            ksp.destroy()
            if hasattr(PETSc, "garbage_cleanup"):
                PETSc.garbage_cleanup(comm=self.comm)

        if converged_reason < 0:
            raise _exceptions.PETScKSPError(converged_reason)

        function.vector().apply("")


class EquationResidualComputer:
    """Computes equation-wise residual norms for a fixed function space."""

    def __init__(self, function_space: fenics.FunctionSpace) -> None:
        """Initializes the residual computer.

        Args:
            function_space: The function space defining the equations.

        """
        self.function_space = function_space
        if isinstance(
            function_space.ufl_element(), ufl.VectorElement | ufl.FiniteElement
        ):
            self.is_sets = []
        else:
            self.is_sets = [
                PETSc.IS().createGeneral(function_space.sub(i).dofmap().dofs())
                for i in range(function_space.num_sub_spaces())
            ]

    def compute(self, residual: PETSc.Vec) -> np.ndarray:
        """Computes equation-wise residual norms.

        Args:
            residual: The PETSc vector containing the (nonlinear) residual.

        Returns:
            A list of residual norms for the individual equations.

        """
        equation_residual_vectors = []
        try:
            for iset in self.is_sets:
                equation_residual_vectors.append(residual.getSubVector(iset))

            return np.array(
                [r.norm(PETSc.NormType.NORM_2) for r in equation_residual_vectors]
            )
        finally:
            for iset, vector in zip(
                self.is_sets, equation_residual_vectors, strict=False
            ):
                residual.restoreSubVector(iset, vector)

    def destroy(self) -> None:
        """Destroys the cached PETSc index sets."""
        for iset in self.is_sets:
            iset.destroy()
        self.is_sets = []


def compute_equation_residuals(
    residual: PETSc.Vec, function_space: fenics.FunctionSpace
) -> np.ndarray:
    """Splits the residual to the individual equations and computes the norm.

    Args:
        residual: The PETSc vector containing the (nonlinear) residual.
        function_space: The function space defining the equations.

    Returns:
        A list of residual norms for the individual equations.

    """
    residual_computer = EquationResidualComputer(function_space)
    try:
        equation_residual_norms = residual_computer.compute(residual)
    finally:
        residual_computer.destroy()

    return equation_residual_norms


class Interpolator:
    """Efficient interpolation between two function spaces.

    This is very useful, if multiple interpolations have to be carried out between the
    same spaces, which is made significantly faster by computing the corresponding
    matrix. The function spaces can even be defined on different meshes.

    Notes:
        This class only works properly for continuous Lagrange elements and constant,
        discontinuous Lagrange elements.

    Examples:
        Here, we consider interpolating from CG1 elements to CG2 elements ::

            import fenics
            import cashocs

            mesh, _, _, _, _, _ = cashocs.regular_mesh(25)
            V1 = fenics.FunctionSpace(mesh, 'CG', 1)
            V2 = fenics.FunctionSpace(mesh, 'CG', 2)

            expr = fenics.Expression('sin(2*pi*x[0])', degree=1)
            u = fenics.interpolate(expr, V1)

            interp = cashocs._utils.Interpolator(V1, V2)
            interp.interpolate(u)

    """

    def __init__(
        self, origin_space: fenics.FunctionSpace, target_space: fenics.FunctionSpace
    ) -> None:
        """Initializes self.

        Args:
            origin_space: The function space whose objects shall be interpolated.
            target_space: The space into which they shall be interpolated.

        """
        if not (
            origin_space.ufl_element().family() == "Lagrange"
            or (
                origin_space.ufl_element().family() == "Discontinuous Lagrange"
                and origin_space.ufl_element().degree() == 0
            )
        ):
            raise _exceptions.InputError(
                "cashocs._utils.Interpolator",
                "origin_space",
                "The interpolator only works with CG n or DG 0 elements",
            )
        if not (
            target_space.ufl_element().family() == "Lagrange"
            or (
                target_space.ufl_element().family() == "Discontinuous Lagrange"
                and target_space.ufl_element().degree() == 0
            )
        ):
            raise _exceptions.InputError(
                "cashocs._utils.Interpolator",
                "target_space",
                "The interpolator only works with CG n or DG 0 elements",
            )

        self.origin_space = origin_space
        self.target_space = target_space
        self.transfer_matrix = fenics.PETScDMCollection.create_transfer_matrix(
            self.origin_space, self.target_space
        ).mat()

    def interpolate(self, u: fenics.Function) -> fenics.Function:
        """Interpolates function to target space.

        The function has to belong to the origin space, i.e., the first argument
        of __init__, and it is interpolated to the destination space, i.e., the
        second argument of __init__. There is no need to call set_allow_extrapolation
        on the function (this is done automatically due to the method).

        Args:
            u: The function that shall be interpolated.

        Returns:
            The result of the interpolation.

        """
        v = fenics.Function(self.target_space)
        x = fenics.as_backend_type(u.vector()).vec()
        self.transfer_matrix.mult(x, v.vector().vec())
        v.vector().apply("")

        return v


def sparse2scipy(
    csr: tuple[np.ndarray, np.ndarray, np.ndarray], shape: tuple[int, int] | None = None
) -> sparse.csr_matrix:
    """Converts a sparse matrix representation to a sparse scipy matrix.

    Args:
        csr: The tuple making up the CSR matrix: `rows, cols, vals`.
        shape: The shape of the sparse matrix.

    Returns:
        The corresponding sparse scipy csr matrix.

    """
    rows = csr[0]
    cols = csr[1]
    vals = csr[2]
    matrix = sparse.csr_matrix((vals, (rows, cols)), shape=shape)
    return matrix


def scipy2petsc(
    scipy_matrix: sparse.csr_matrix,
    comm: MPI.Comm,
    local_size: int | None = None,
) -> PETSc.Mat:
    """Converts a sparse scipy matrix to a (sparse) PETSc matrix.

    Args:
        scipy_matrix: The sparse scipy matrix
        comm: The MPI communicator used for distributing the mesh
        local_size: The local size (number of rows) of the matrix, different for
            each process. If this is `None` (the default), then PETSc.DECIDE is used.

    Returns:
        The corresponding sparse PETSc matrix.

    """
    shape = scipy_matrix.shape

    no_rows_total = comm.allreduce(shape[0], op=MPI.SUM)
    if local_size is None:
        local_size = PETSc.DECIDE

    petsc_matrix = PETSc.Mat().createAIJ(
        comm=comm,
        size=((shape[0], no_rows_total), (local_size, shape[1])),
        csr=(scipy_matrix.indptr, scipy_matrix.indices, scipy_matrix.data),
    )

    return petsc_matrix


def l2_projection(
    expr: ufl.core.expr.Expr,
    function_space: fenics.FunctionSpace,
    ksp_options: _typing.KspOption | None = None,
    measure: ufl.Measure | None = None,
) -> fenics.Function:
    """Computes an L2 projection of an expression into the specified function space.

    Args:
        expr (ufl.core.expr.Expr): The expression that shall be projected.
        function_space (fenics.FunctionSpace): The function space into which the
            projection takes place.
        ksp_options (_typing.KspOption | None, optional): The options for the solution
            of the linear problem. If this is None, a CG method with AMG is used.
            Defaults to None.
        measure: The ufl.Measure where the L2 projection should take place.

    Returns:
        The result of the projection.

    """
    if measure is None:
        mesh = function_space.mesh()
        dx = ufl.Measure("dx", domain=mesh)
    else:
        dx = measure

    res = fenics.Function(function_space)
    u = fenics.TrialFunction(function_space)
    v = fenics.TestFunction(function_space)

    lhs = ufl.inner(u, v) * dx
    rhs = ufl.inner(expr, v) * dx

    bcs: list[fenics.DirichletBC] = []

    if ksp_options is None:
        ksp_options = copy.deepcopy(iterative_ksp_options)

    assemble_and_solve_linear(lhs, rhs, res, bcs=bcs, ksp_options=ksp_options)

    return res


class PeriodicBoundaryInterpolator:
    """Interpolation between two boundaries of the function space and assembling
    the corresponding matrix and vector.

    Args:
        pbc: The cashocs PeriodicBC object for the Periodic Boundary Conditions

    Returns:
        A PeriodicBoundaryInterpolator class that is later supposed to be used by
        calling the subfunction apply_periodic_bcs to obtain the assembled 
        matrix and vector.

    Notes:
        This class only works properly for linear and quadratic function spaces and CG elements.
        The supported types of function spaces are:
        FiniteElement,
        VectorElement,
        MixedElement of FiniteElement or VectorElement.

    """
    def __init__(
            self, pbc: forms_module.PeriodicBC
        ) -> None:
        """Initializes self.

        Args:
            pbc: the periodic boundary conditions to be implemented

        """
        self.boundaries = pbc.boundaries
        self.functionspace: fenics.FunctionSpace = pbc.functionspace
        self.constrained_domain: fenics.SubDomain = pbc.constrained_domain
        self.tag_main: int = pbc.main_idc
        self.tag_secondary: int = pbc.secondary_idc
        self._DEGREE = {'linear': 1, 'quadratic': 2, 1: 1, 2: 2}
        self.family = self.functionspace.ufl_element().family()

        self.mesh = self.functionspace.mesh()
        self.dof_coord = self.functionspace.tabulate_dof_coordinates()
        self.main_all: list = []
        self.dof_indices: list = self._locate_dofs()

    def _find_indices_scalar(
            self, functionspace: fenics.FunctionSpace
        ) -> list[list[int]]:
        '''Provides the indices of the dofs on the main and the secondary side.

        Returns: 
            dof_indices: a structured list of the indices of the main and secondary side for scalar values

        '''
        dof_indices = []
        noslip = fenics.Constant(-1.0)
        aux_bcs = []

        aux_bcs += forms_module.create_dirichlet_bcs(functionspace, noslip, self.boundaries, self.tag_main)
        aux_bcs += forms_module.create_dirichlet_bcs(functionspace, noslip, self.boundaries, self.tag_secondary)

        bv_main = aux_bcs[0].get_boundary_values()
        indices_main = np.fromiter((dof for dof, val in bv_main.items() if abs(val + 1.0) < fenics.DOLFIN_EPS_LARGE), dtype=np.int32)
        self.main_all += [indices_main]

        bv_second = aux_bcs[1].get_boundary_values()
        indices_second = np.fromiter((dof for dof, val in bv_second.items() if abs(val + 1.0) < fenics.DOLFIN_EPS_LARGE), dtype=np.int32)

        mapped_coords = np.empty_like(self.dof_coord[indices_main])
        self.constrained_domain.map(self.dof_coord[indices_main], mapped_coords)

        vtx_tree_mapped = cKDTree(mapped_coords)
        _, sec_verts_indices = vtx_tree_mapped.query(self.dof_coord[indices_second], k=len(mapped_coords))

        nearest_dofs_indices = indices_main[sec_verts_indices]

        dof_indices.append(nearest_dofs_indices)
        dof_indices.append(indices_second)

        return dof_indices
    
    def _find_indices_vector(
            self, functionspace: fenics.FunctionSpace
        ) -> list[list[int]]:
        '''Provides the indices of the dofs on the main and the secondary side.

        Returns: 
            dof_indices: a structured list of the indices of the main and secondary side for vector values (coordinate resolved)

        '''
        dof_indices = []
        noslipx = fenics.Constant((-1.0, 0.0))
        noslipy = fenics.Constant((0.0, -1.0))
        aux_bcs = []

        aux_bcs += forms_module.create_dirichlet_bcs(functionspace, noslipx, self.boundaries, self.tag_main)
        aux_bcs += forms_module.create_dirichlet_bcs(functionspace, noslipx, self.boundaries, self.tag_secondary)
        aux_bcs += forms_module.create_dirichlet_bcs(functionspace, noslipy, self.boundaries, self.tag_main)
        aux_bcs += forms_module.create_dirichlet_bcs(functionspace, noslipy, self.boundaries, self.tag_secondary)

        for i in range(2):
            # Main und secondary dofs aus bc extrahieren
            bv_main = aux_bcs[2*i].get_boundary_values()
            indices_main = np.fromiter((dof for dof, val in bv_main.items() if abs(val + 1.0) < fenics.DOLFIN_EPS_LARGE), dtype=np.int32)
            self.main_all += [indices_main]
            self.main_all += [indices_main]

            mapped_coords_test = np.empty_like(self.dof_coord[indices_main])
            self.constrained_domain.map(self.dof_coord[indices_main], mapped_coords_test)

            bv_second_x = aux_bcs[i+1-i%2].get_boundary_values()
            indices_second_x = np.fromiter((dof for dof, val in bv_second_x.items() if abs(val + 1.0) < fenics.DOLFIN_EPS_LARGE), dtype=np.int32)

            bv_second_y = aux_bcs[i+3-i%2].get_boundary_values()
            indices_second_y = np.fromiter((dof for dof, val in bv_second_y.items() if abs(val + 1.0) < fenics.DOLFIN_EPS_LARGE), dtype=np.int32)

            if functionspace.ufl_element().degree() == 2:
                # Betrachte nur Mittelpunkte auf der main Seite
                vertex_coords = self.mesh.coordinates()
                vtx_tree = cKDTree(vertex_coords)
                dists, _ = vtx_tree.query(self.dof_coord[indices_main])
                is_midpoint = dists > 1e-10
                filtered_main = self.dof_coord[indices_main][is_midpoint]

                # Main Dofs mappen
                mapped_coords_filtered = np.empty_like(filtered_main)
                self.constrained_domain.map(filtered_main, mapped_coords_filtered)####

                # Suche nach den Mittelpunkten der Main seite, die den second dofs am nächsten sind
                vtx_tree_filtered = cKDTree(mapped_coords_filtered)
                _, sec_verts_indices_x = vtx_tree_filtered.query(self.dof_coord[indices_second_x], k=1)
                _, sec_verts_indices_y = vtx_tree_filtered.query(self.dof_coord[indices_second_y], k=1)

                # Suche die beiden daneben liegenden Dofs der Main seite
                mapped_coords = np.empty_like(self.dof_coord[indices_main])
                self.constrained_domain.map(self.dof_coord[indices_main], mapped_coords)####
                coords_tree = cKDTree(mapped_coords)
                _, sec_coords_indices_x = coords_tree.query(mapped_coords_filtered[sec_verts_indices_x], k=len(mapped_coords))
                _, sec_coords_indices_y = coords_tree.query(mapped_coords_filtered[sec_verts_indices_y], k=len(mapped_coords))

            else:
                # Main Dofs mappen
                mapped_coords = np.empty_like(self.dof_coord[indices_main])
                self.constrained_domain.map(self.dof_coord[indices_main], mapped_coords)

                # Suche nach den Mittelpunkten der Main seite, die den second dofs am nächsten sind
                vtx_tree = cKDTree(mapped_coords)
                _, sec_coords_indices_x = vtx_tree.query(self.dof_coord[indices_second_x], k=len(mapped_coords))
                _, sec_coords_indices_y = vtx_tree.query(self.dof_coord[indices_second_y], k=len(mapped_coords))

            # Suche die globalen Indizes der entsprechenden Dofs
            nearest_dofs_indices_secx = indices_main[sec_coords_indices_x]
            nearest_dofs_indices_secy = indices_main[sec_coords_indices_y]

            dof_indices.append(nearest_dofs_indices_secx) #main (x, y)
            dof_indices.append(indices_second_x) #second (x, x)
            dof_indices.append(nearest_dofs_indices_secy) #main (x, y)
            dof_indices.append(indices_second_y) #second (y, y)

        return dof_indices

    def _locate_dofs(
            self
        ) -> list[list[int]]:
        '''Provides the indices of the dofs on the main and the secondary side.

        Returns: 
            dof_indices: a structured list of the indices of the main and secondary side for all function spaces

        '''
        def get_indices(fs) -> list[list[int]]:
            if fs.num_sub_spaces() == 0:
                return self._find_indices_scalar(fs)
            elif isinstance(fs.ufl_element(), fenics.VectorElement):
                return self._find_indices_vector(fs)
            elif isinstance(fs.ufl_element(), fenics.MixedElement):
                result = []
                for i in range(fs.num_sub_spaces()):
                    result += get_indices(fs.sub(i))
                return result
            raise RuntimeError("Function spaces not fitting")

        return get_indices(self.functionspace)

    def _calculate_rotation(
            self
        ) -> tuple[float]:
        '''Calculates the sinus and cosinus of the angle between the main and the secondary side
        
        Args:   
            none

        Returns:
            sinus, cosinus: a tuple of the trigonometric functions of the angle

        '''
        x0 = [0.0, 0.0]
        x1 = [1.0, 0.0]

        mapped_x0 = [0.0, 0.0]
        mapped_x1 = [0.0, 0.0]

        self.constrained_domain.map(x0, mapped_x0)
        self.constrained_domain.map(x1, mapped_x1)

        dx = mapped_x1[0] - mapped_x0[0]
        dy = mapped_x1[1] - mapped_x0[1]

        length = hypot(dx, dy)

        cosinus = dx / length
        sinus = dy / length

        return sinus, cosinus

    def _create_transformation_matrix(
            self,
            subspace_counter: int,
            degree: int,
            vec: bool,
            sinus: float, 
            cosinus: float,
            int_type: str
        ) -> PETSc.Mat:
        ''' 
        Returns a matrix that modifies the rows and columns of the matrix it is multiplied with such that periodic boundary conditions can be implemented. Secondary rows and columns are copied onto the corresponding main rows using the given interpolation matrix and are then zeroed out.
        
        Args:
            subspace_counter: The number of the current subspace
            degree: linear or quadratic elements
            vec: Bool if the functionspace is scalar or vectorvalued
            sinus, cosinus: the trigonometric function of the angle between the main and secondary side
        '''
        T = sparse.eye(self.n_dofs, format='lil')

        if vec:
            for idx in np.concatenate([self.dof_indices[subspace_counter+1], self.dof_indices[subspace_counter+3]]).astype(int):
                T[idx, idx] = 0.0

            if int_type == "mortar":
                int_matrix_xx = cosinus * self._create_mortar_interpolation_matrix(self.dof_indices[subspace_counter], self.dof_indices[subspace_counter+1], degree, self.main_all[int(subspace_counter/2)])
                int_matrix_xy = sinus * self._create_mortar_interpolation_matrix(self.dof_indices[subspace_counter+2], self.dof_indices[subspace_counter+3], degree, self.main_all[int(subspace_counter/2)+1])
                int_matrix_yx = - sinus * self._create_mortar_interpolation_matrix(self.dof_indices[subspace_counter+4], self.dof_indices[subspace_counter+5], degree, self.main_all[int(subspace_counter/2)+2])
                int_matrix_yy = cosinus * self._create_mortar_interpolation_matrix(self.dof_indices[subspace_counter+6], self.dof_indices[subspace_counter+7], degree, self.main_all[int(subspace_counter/2)+3])
            elif int_type == "interpolation":
                int_matrix_xx = cosinus * self._create_interpolation_matrix(self.dof_indices[subspace_counter], self.dof_indices[subspace_counter+1], degree)
                int_matrix_xy = sinus * self._create_interpolation_matrix(self.dof_indices[subspace_counter+2], self.dof_indices[subspace_counter+3], degree)
                int_matrix_yx = - sinus * self._create_interpolation_matrix(self.dof_indices[subspace_counter+4], self.dof_indices[subspace_counter+5], degree)
                int_matrix_yy = cosinus * self._create_interpolation_matrix(self.dof_indices[subspace_counter+6], self.dof_indices[subspace_counter+7], degree)
            
            T += int_matrix_xx + int_matrix_xy + int_matrix_yx + int_matrix_yy
        else:
            for idx in self.dof_indices[subspace_counter+1].astype(int):
                T[idx, idx] = 0.0

            if int_type == "mortar":
                int_matrix = self._create_mortar_interpolation_matrix(self.dof_indices[subspace_counter], self.dof_indices[subspace_counter+1], degree, self.main_all[int(subspace_counter/2)])
            elif int_type == "interpolation":
                int_matrix = self._create_interpolation_matrix(self.dof_indices[subspace_counter], self.dof_indices[subspace_counter+1], degree)

            T += int_matrix

        T = T.tocsr()

        T_petsc = PETSc.Mat().createAIJ(size=T.shape, csr=(T.indptr, T.indices, T.data))
        T_petsc.assemble()

        return T_petsc

    def _build_constraint_rows(
            self,
            subspace_counter: int,
            degree: int,
            vec: bool,
            sinus: float, 
            cosinus: float,
            int_type: str
        ) -> PETSc.Mat:
        """
        Returns a Matrix that contains the constraint for mapping the secondary dofs to the main dofs.

        Args:
            subspace_counter: The number of the current subspace
            degree: linear or quadratic elements
            vec: Bool if the functionspace is scalar or vectorvalued
            sinus, cosinus: the trigonometric function of the angle between the main and secondary side

        """
        s = len(self.dof_indices[subspace_counter+1])
        
        rows, cols, data = [], [], []
        rows.append(self.dof_indices[subspace_counter+1])
        cols.append(self.dof_indices[subspace_counter+1])
        data.append(np.ones(s))

        if vec:
            rows.append(self.dof_indices[subspace_counter+3])
            cols.append(self.dof_indices[subspace_counter+3])
            data.append(np.ones(s))

        if int_type == "mortar":
            int_matrix_xx = - cosinus * self._create_mortar_interpolation_matrix(self.dof_indices[subspace_counter], self.dof_indices[subspace_counter+1], degree, self.main_all[int(subspace_counter/2)])
        elif int_type == "interpolation":
            int_matrix_xx = - cosinus * self._create_interpolation_matrix(self.dof_indices[subspace_counter], self.dof_indices[subspace_counter+1], degree)

        if vec:
            if int_type == "mortar":
                int_matrix_xy = - sinus * self._create_mortar_interpolation_matrix(self.dof_indices[subspace_counter+2], self.dof_indices[subspace_counter+3], degree, self.main_all[int(subspace_counter/2)+1])
                int_matrix_yx = sinus * self._create_mortar_interpolation_matrix(self.dof_indices[subspace_counter+4], self.dof_indices[subspace_counter+5], degree, self.main_all[int(subspace_counter/2)+2])
                int_matrix_yy = - cosinus * self._create_mortar_interpolation_matrix(self.dof_indices[subspace_counter+6], self.dof_indices[subspace_counter+7], degree, self.main_all[int(subspace_counter/2)+3])
            elif int_type == "interpolation":
                int_matrix_xy = - sinus * self._create_interpolation_matrix(self.dof_indices[subspace_counter+2], self.dof_indices[subspace_counter+3], degree)
                int_matrix_yx = sinus * self._create_interpolation_matrix(self.dof_indices[subspace_counter+4], self.dof_indices[subspace_counter+5], degree)
                int_matrix_yy = - cosinus * self._create_interpolation_matrix(self.dof_indices[subspace_counter+6], self.dof_indices[subspace_counter+7], degree)

        C = sparse.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(self.n_dofs, self.n_dofs))
        
        C += int_matrix_xx
        
        if vec:
            C += int_matrix_xy + int_matrix_yx + int_matrix_yy

        C.tocsr()
        C_petsc = PETSc.Mat().createAIJ(size=C.shape, csr=(C.indptr, C.indices, C.data))
        C_petsc.assemble()
        return C_petsc

    def _implement_pbc_scalarfield(
            self, 
            subspace_counter: int, 
            degree: int,
            int_type: str
        ) -> None:
        '''Changes the rows and columns of a Matrix or a Vector in the corresponding rows and columms
        for a scalarfunction
        
        Args:
            subspace_counter: The number of the current subspace
            degree: linear or quadratic elements

        '''
        sinus, cosinus = 0, 1
        T = self._create_transformation_matrix(subspace_counter, degree, False, sinus, cosinus, int_type)
        C = self._build_constraint_rows(subspace_counter, degree, False, sinus, cosinus, int_type)

        if self.tensortype == 'mat' or self.tensortype == 'mat_wrapper':
            K = self.matrix
            pattern = PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN

            K_mod = T.transposeMatMult(K).matMult(T)
            K_mod.axpy(1.0, C, structure=pattern)

            K.zeroEntries()
            K.axpy(1.0, K_mod, structure=pattern)

        elif self.tensortype == 'vec' or self.tensortype == 'vec_wrapper':
            b = self.vector

            y = b.duplicate()
            T.multTranspose(b, y)

            y_arr = y.getArray()
            idx = np.asarray(self.dof_indices[subspace_counter + 1], dtype=PETSc.IntType).ravel()
            y_arr[idx] = 0.0
            y.setArray(y_arr)

            y.copy(b)

    def _implement_pbc_vectorfield(
            self, 
            subspace_counter: int, 
            degree: int, 
            int_type: str
        ) -> None:
        '''Changes the rows and columns of a Matrix or a Vector in the corresponding rows and columms
        for a vectorfunction
        
        Args:
            subspace_counter: The number of the current subspace
            degree: linear or quadratic interpolation

        '''
        sinus, cosinus = self._calculate_rotation()
        
        T = self._create_transformation_matrix(subspace_counter, degree, True, sinus, cosinus, int_type)
        C = self._build_constraint_rows(subspace_counter, degree, True, sinus, cosinus, int_type)

        if self.tensortype == 'mat' or self.tensortype == 'mat_wrapper':
            K = self.matrix
            pattern = PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN

            K_mod = T.transposeMatMult(K).matMult(T)
            K_mod.axpy(1.0, C, structure=pattern)

            K.zeroEntries()
            K.axpy(1.0, K_mod, structure=pattern)

        elif self.tensortype == 'vec' or self.tensortype == 'vec_wrapper':
            b = self.vector

            y = b.duplicate()
            T.multTranspose(b, y)

            y_arr = y.getArray()
            idx = np.asarray(self.dof_indices[subspace_counter + 1], dtype=PETSc.IntType).ravel()
            idy = np.asarray(self.dof_indices[subspace_counter + 3], dtype=PETSc.IntType).ravel()

            y_arr[idx] = 0.0
            y_arr[idy] = 0.0
            y.setArray(y_arr)

            y.copy(b)

    def _create_interpolation_matrix(
        self,
        main_nearest: list[int],
        secondary : list[int],
        degree: int | str
        ) -> np.NDArray[float]:
        """Constructs a interpolation matrix between two given 1-D sets of coordinates.

        Args:
            main_nearest: unordered list of tuples or triples of the nearest dofs of the corresponding secondary list
            secondary: unordered list of secondary dof indices
            degree: linear or quadratic interpolation

        Returns:
            The resulting Numpy Interpolation Matrix

        """
        src_coords = np.array(self.dof_coord[main_nearest])
        dst_coords = np.array(self.dof_coord[secondary])

        if degree == 'linear' or degree == 1:
            x  = dst_coords
            x0 = np.empty_like(src_coords[:,1,:])
            x1 = np.empty_like(src_coords[:,0,:])
            self.constrained_domain.map(src_coords[:,1,:], x0)
            self.constrained_domain.map(src_coords[:,0,:], x1)

            ravelled_indices = np.array([main_nearest[:, 1], main_nearest[:, 0]]).T

            v = x1 - x0
            u = x - x0
            t = np.sum(u * v, axis=1, keepdims=True) / np.sum(v * v, axis=1, keepdims=True)

            w0 = 1-t
            w1 = t

            row_indices = np.repeat(secondary, 2)
            col_indices = ravelled_indices.ravel()
            weights     = np.column_stack([w0, w1]).ravel()

            M = csr_matrix((weights, (row_indices, col_indices)), shape=(self.n_dofs, self.n_dofs))
            return M

        elif degree == 'quadratic' or degree == 2 or degree == 'cubic' or degree == 3:
            x  = dst_coords
            x0 = np.empty_like(src_coords[:,1,:])
            x1 = np.empty_like(src_coords[:,0,:])
            x2 = np.empty_like(src_coords[:,2,:])
            self.constrained_domain.map(src_coords[:,1,:], x0)
            self.constrained_domain.map(src_coords[:,0,:], x1)
            self.constrained_domain.map(src_coords[:,2,:], x2)

            ravelled_indices = np.array([main_nearest[:, 1], main_nearest[:, 0], main_nearest[:, 2]]).T

            v = x2 - x0
            u = x - x0
            t = np.sum(u * v, axis=1, keepdims=True) / np.sum(v * v, axis=1, keepdims=True)

            w0 = 2*t*t - 3*t + 1
            w1 = 4*t*(1 - t)
            w2 = t*(2*t - 1)

            row_indices = np.repeat(secondary, 3)
            col_indices = ravelled_indices.ravel()
            weights     = np.column_stack([w0, w1, w2]).ravel()

            M = csr_matrix((weights, (row_indices, col_indices)), shape=(self.n_dofs, self.n_dofs))
            return M

        else:
            raise RuntimeError("No Interpolation possible")

    def _create_mortar_interpolation_matrix(
            self,
            main_nearest: list[int],
            secondary: list[int],
            degree: int | str,
            main_all: list[int] | None = None,
            lumped: bool = True,
            node_tol_rel: float = 1e-6,
            quad_extra: int = 1,
            drop: float = 1e-14,
        ) -> csr_matrix:

        """L2-(Mortar-)Projektionsmatrix zwischen zwei 1-D Interface-DOF-Saetzen. Realisiert u_secondary = M @ u_main im Sinne von min ||u_sec - u_main||_{L2(Gamma)} statt punktweise. Dadurch kann kein Main-DOF ohne Beitrag bleiben, unabhaengig davon, welche Seite lokal feiner ist.

        Args:
            main_nearest: bracketing Main-DOFs pro Secondary-DOF. Wird nur noch zur Pruefung der Komponentenzuordnung benutzt.
            secondary: Secondary-DOF-Indizes.
            degree: 'linear'/1 oder 'quadratic'/2 - Ordnung des Spurraums.
            main_all: ALLE Main-Interface-DOFs. Ohne diese Angabe bleiben blinde Spalten moeglich.
            lumped: Row-Sum-Lumping der Secondary-Massenmatrix (sparse, bei P1 nichtnegativ). False -> exakte, dichte Projektion.
            node_tol_rel: Knoten-Clustertoleranz relativ zur Interface-Laenge.
            quad_extra: zusaetzliche Gausspunkte pro Mortar-Segment.
            drop: Sparsity-Schwelle.

        Returns:
            csr_matrix der Form (n_dofs, n_dofs).
        """
        order = self._DEGREE.get(degree)

        if order is None:
            raise ValueError(f'unsupported degree {degree!r}')
        
        main_nearest = np.asarray(main_nearest, dtype=int)
        secondary = np.asarray(secondary, dtype=int)
        main_all = np.unique(np.asarray(main_all, dtype=int))

        # --- 1. gemeinsame Parametrisierung ------------------------------
        main_raw = np.asarray(self.dof_coord[main_all], dtype=float)
        main_pts = np.empty_like(main_raw)
        self.constrained_domain.map(main_raw, main_pts)

        sec_pts = np.asarray(self.dof_coord[secondary], dtype=float)
        origin, tangent, span = self._fit_line_frame(np.vstack([main_pts, sec_pts]))

        t_main = (main_pts - origin) @ tangent
        t_sec = (sec_pts - origin) @ tangent

        lo = max(t_main.min(), t_sec.min())
        hi = min(t_main.max(), t_sec.max())

        if hi <= lo:
            raise ValueError(
            'mapped main and secondary parameter ranges are disjoint - '
            'constrained_domain.map is most likely applied to the wrong '
            'side or with the wrong sign')
        
        shorter = min(t_main.ptp(), t_sec.ptp())

        if hi - lo < 0.999 * shorter:
            warnings.warn(
            f'interfaces overlap only over {(hi - lo) / shorter:.4f} of '
            f'their extent; rows near the ends will not sum to one',
            RuntimeWarning, stacklevel=2)

        # --- 2. Knoten und Elementtopologie -----------------------------
        tol = node_tol_rel * span
        ts_node, s_node, s_comp, dof_s, nc_s = self._collapse(t_sec, secondary, tol)
        tm_node, m_node, m_comp, dof_m, nc_m = self._collapse(t_main, main_all, tol)

        if nc_s != nc_m:
            raise ValueError(f'component count differs: secondary {nc_s} vs '
            f'main {nc_m}')
        
        comp_of = np.full(self.n_dofs, -1, dtype=int)
        comp_of[main_all] = m_comp

        if np.any(comp_of[main_nearest] != s_comp[:, None]):
            raise ValueError(
            'component slots inferred from the dof ordering disagree with '
            'main_nearest - the dof layout is not node-major/component-'
            'minor, scatter the projection per component manually')
        
        elem_s = self._line_elements(ts_node.size, order)
        elem_m = self._line_elements(tm_node.size, order)

        # --- 3. Mortar-Segmente + Quadratur -----------------------------
        edge_s = np.append(ts_node[elem_s[:, 0]], ts_node[elem_s[-1, -1]])
        edge_m = np.append(tm_node[elem_m[:, 0]], tm_node[elem_m[-1, -1]])

        brk = np.unique(np.concatenate([edge_s, edge_m, [lo, hi]]))
        brk = brk[(brk > lo - tol) & (brk < hi + tol)]
        brk = brk[np.append(True, np.diff(brk) > tol)]

        if brk.size < 2:
            raise ValueError('no overlapping mortar segment found')
        
        gp, gw = np.polynomial.legendre.leggauss(order + 1 + quad_extra)
        a, b = brk[:-1], brk[1:]
        h = b - a

        xq = (0.5 * (a + b)[:, None] + 0.5 * h[:, None] * gp[None, :]).ravel()
        wq = (0.5 * h[:, None] * gw[None, :]).ravel()

        es, Ns = self._eval_basis(ts_node, elem_s, xq)
        em, Nm = self._eval_basis(tm_node, elem_m, xq)
        
        # --- 4. M_ij = int N_i^sec N_j^main ds ---------------------------
        k = order + 1

        rows = np.concatenate([elem_s[es, p] for p in range(k) for _ in range(k)])
        cols = np.concatenate([elem_m[em, q] for _ in range(k) for q in range(k)])
        vals = np.concatenate([wq * Ns[:, p] * Nm[:, q] for p in range(k) for q in range(k)])

        Mn = coo_matrix((vals, (rows, cols)), shape=(ts_node.size, tm_node.size)).tocsr()

        # --- 5. D^-1 M ---------------------------------------------------
        if lumped:
            d = np.asarray(Mn.sum(axis=1)).ravel()
            if d.min() <= -fenics.DOLFIN_EPS_LARGE:
                raise ValueError('non-positive lumped mass - secondary nodes '
                'outside the overlap region')
            
            P = Mn.multiply((1.0 / d)[:, None]).tocsr()

        else:
            dr = np.concatenate([elem_s[es, p] for p in range(k) for _ in range(k)])
            dc = np.concatenate([elem_s[es, q] for _ in range(k) for q in range(k)])
            dv = np.concatenate([wq * Ns[:, p] * Ns[:, q] for p in range(k) for q in range(k)])

            D = coo_matrix((dv, (dr, dc)), shape=(ts_node.size,) * 2).tocsc()
            P = csr_matrix(spsolve(D, Mn.tocsc()))

        P.data[np.abs(P.data) < drop] = 0.0
        P.eliminate_zeros()

        # --- 6. Streuung auf globale DOFs, komponentenweise --------------
        Pc = P.tocoo()
        R = dof_s[Pc.row]
        C = dof_m[Pc.col]
        V = np.repeat(Pc.data[:, None], nc_s, axis=1)

        return coo_matrix((V.ravel(), (R.ravel(), C.ravel())), shape=(self.n_dofs, self.n_dofs)).tocsr()

    @staticmethod
    def _fit_line_frame(
            pts: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, float]:
        """Dominante Tangente der Interface-Punktwolke via SVD."""
        origin = pts.mean(axis=0)
        Q = pts - origin
        _, _, Vt = np.linalg.svd(Q, full_matrices=False)
        e = Vt[0]

        if e[np.argmax(np.abs(e))] < 0.0:
            e = -e

        t = Q @ e
        span = float(t.ptp())

        if span <= 0.0:
            raise ValueError('degenerate interface: zero extent')

        return origin, e, span
    
    @staticmethod
    def _collapse(
            t: np.ndarray, 
            dofs: np.ndarray, 
            tol: float
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """DOFs auf geometrische Knoten clustern.
        Komponentenslot = Rang des globalen DOF-Index innerhalb des Knotens.
        """
        order = np.argsort(t, kind='stable')
        ts = t[order]
        fresh = np.append(True, np.diff(ts) > tol)

        node_sorted = np.cumsum(fresh) - 1
        n_node = int(node_sorted[-1]) + 1
        cnt = np.bincount(node_sorted, minlength=n_node)

        if cnt.min() != cnt.max():
            raise ValueError(
            f'{cnt.min()}..{cnt.max()} dofs per node - adjust '
            f'node_tol_rel or split the dof set per component')
        
        n_comp = int(cnt[0])
        t_node = np.bincount(node_sorted, weights=ts, minlength=n_node) / cnt

        node_of = np.empty(t.size, dtype=int)
        node_of[order] = node_sorted
        lex = np.lexsort((dofs, node_of))

        comp_of = np.empty(t.size, dtype=int)
        comp_of[lex] = np.tile(np.arange(n_comp), n_node)

        dof_at = np.empty((n_node, n_comp), dtype=int)
        dof_at[node_of, comp_of] = dofs

        return t_node, node_of, comp_of, dof_at, n_comp
    
    @staticmethod
    def _line_elements(
            n_node: int, 
            order: int
        ) -> np.ndarray:
        """Elementkonnektivitaet eines zusammenhaengenden 1-D Knotenzugs."""
        if order == 1:
            i = np.arange(n_node - 1)
            return np.column_stack([i, i + 1])
        
        if n_node < 3 or (n_node - 1) % 2:
            raise ValueError(f'{n_node} nodes cannot form P2 line elements '
            f'(need an odd count)')
        
        v = np.arange(0, n_node - 2, 2)

        return np.column_stack([v, v + 1, v + 2])
    
    @staticmethod
    def _eval_basis(
            t_node: np.ndarray, 
            elem: np.ndarray, 
            x: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
        """Element lokalisieren und Lagrange-Basis auswerten."""
        left = t_node[elem[:, 0]]
        e = np.clip(np.searchsorted(left, x, side='right') - 1,0, elem.shape[0] - 1)

        loc = t_node[elem[e]]

        N = np.ones_like(loc)

        for p in range(loc.shape[1]):
            for q in range(loc.shape[1]):
                if p != q:
                    N[:, p] *= (x - loc[:, q]) / (loc[:, p] - loc[:, q])

        return e, N

    def apply_periodic_bcs(
            self, 
            tensor: fenics.PETScMatrix | fenics.PETScVector | fenics.PETSc.Mat | fenics.PETSc.Vec,
            int_type: str = "mortar"
        ) -> fenics.PETSc.Mat | fenics.PETSc.Vec:
        '''Rewrites a Matrix or Vector to implement periodic boundary conditions
        
        Args: 
            A PETScMatrix or a PETScVector

        Returns:
            The corresponding PETScMatrix or PETScVector with the applied Periodic Boundary Conditions
        
        '''
        valid_int_types = ("interpolation", "mortar")
        if int_type not in valid_int_types:
            raise ValueError(f"Invalid int_type '{int_type}'. Must be one of {valid_int_types}.")
        
        if isinstance(tensor, fenics.PETScMatrix):
            self.n_dofs = tensor.size(0)
            self.matrix = tensor.mat()
            self.tensortype = 'mat_wrapper'

        elif isinstance(tensor, PETSc.Mat):
            self.n_dofs = tensor.getSize()[0]
            self.matrix = tensor
            self.tensortype = 'mat'
        
        elif isinstance(tensor, fenics.PETScVector):
            self.n_dofs = tensor.size() 
            self.vector = tensor.vec()
            self.tensortype = 'vec_wrapper'

        elif isinstance(tensor, PETSc.Vec):
            self.n_dofs = tensor.getSize()
            self.vector = tensor
            self.tensortype = 'vec'

        def apply(fs, counter: int = 0) -> int:
            degree = fs.ufl_element().degree()
            self.dim = fs.num_sub_spaces()

            if self.dim == 0:
                self._implement_pbc_scalarfield(counter, degree, int_type)
                return counter + 2
            elif isinstance(fs.ufl_element(), fenics.VectorElement):
                self._implement_pbc_vectorfield(counter, degree, int_type)
                return counter + 8
            elif isinstance(fs.ufl_element(), fenics.MixedElement):
                for i in range(fs.num_sub_spaces()):
                    counter = apply(fs.sub(i), counter)
                return counter
            else:
                raise RuntimeError("Functionspace is not fitting")

        apply(self.functionspace)
        
        if isinstance(tensor, (fenics.PETScMatrix, PETSc.Mat)):
            return self.matrix
        
        elif isinstance(tensor, (fenics.PETScVector, PETSc.Vec)):
            return self.vector