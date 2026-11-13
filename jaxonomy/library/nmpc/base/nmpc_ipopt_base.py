# SPDX-License-Identifier: MIT

"""Base class for nonlinear MPCs utilizing Ipopt"""

import warnings
from abc import abstractmethod
from typing import Tuple
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from jaxonomy.lazy_loader import LazyLoader
from ....backend.typing import Array
from .nmpc_base import NonlinearMPCBase


_load_error_msg = (
    "CyIPOPT is not installed. NMPC and trajectory optimization blocks that rely "
    "on IPOPT will not be available: DirectShootingNMPC, DirectTranscriptionNMPC, "
    "and HermiteSimpsonNMPC. Install 'jaxonomy[nmpc]' for NMPC blocks support."
)

cyipopt = LazyLoader(
    "cyipopt",
    globals(),
    "cyipopt",
    error_message=_load_error_msg,
)


def stacked_guess(block, name, guesses):
    """The flat initial guess of NLP variables laid out as ``guesses``, a
    sequence of ``(label, guess, shape)`` in order. A missing guess is zeros,
    and so is one of the wrong size, with a warning."""
    parts = []
    for label, guess, shape in guesses:
        if guess is not None and np.size(guess) != np.prod(shape):
            warnings.warn(
                f"{block} {name!r}: {label} has shape {np.shape(guess)}, "
                f"expected {shape}; starting from zeros instead.",
                stacklevel=3,
            )
            guess = None
        parts.append(np.zeros(shape) if guess is None else guess)
    return np.hstack([np.ravel(p) for p in parts]).astype(float)


def shifted_guess(optvars, shapes):
    """``optvars``, laid out as blocks of ``shapes``, each advanced one row with
    its last row repeated: a solution as the next step's guess."""
    blocks, start = [], 0
    for rows, cols in shapes:
        b = np.reshape(optvars[start : start + rows * cols], (rows, cols))
        blocks.append(np.vstack([b[1:], b[-1:]]).ravel())
        start += rows * cols
    return np.hstack(blocks)


class NonlinearMPCIpopt(NonlinearMPCBase):
    """
    Base class for nonlinear MPCs that utilise Ipopt (provided by `cyipopt`) for the
    solution of nonlinear programming problems (NLPs).

    Parameters:
        dt: float
            Time step in the prediction and control horizonsself.
        nu: int
            Size of the control input vector.
        num_optvars: int
            Number of optimization variables in the NLP.
        nlp_structure_ipopt: instance of `NMPCProblemStructure`
            NLP structure for the Ipopt solver.

    Notes:
        (i) Initialisation requires an appropriate `nlp_structure_ipopt` representing
            the structure of NLP problem as required by `cyipopt`.
        (ii) Inheriting from `NonlinearMPCBase`, this class provides a concrete
            implementation of the `_solve` method, and requires concrete
            implementations of the following properties by derived classes:
                `num_optvars`,
                `num_constraints`,
                `bounds_optvars`, and
                `bounds_constraints`.
    """

    def __init__(
        self,
        dt,
        nu,
        num_optvars,
        nlp_structure_ipopt,
        name=None,
        warm_start=False,
    ):
        super().__init__(
            dt=dt,
            nu=nu,
            nopt=num_optvars,
            name=name,
        )

        self.nlp_structure_ipopt = nlp_structure_ipopt

        # Warm start reuses the previous IPOPT solution as the next solve's
        # initial guess. The cache lives host-side (``solve`` runs under
        # ``jax.pure_callback``), so it persists across the major steps of a
        # simulation. ``None`` until the first successful solve.
        self.warm_start = warm_start
        self._warm_start_cache = None

    def _solve(self, time, state, *inputs):
        """see documentation for the abstract method in the base class"""
        self._callback = partial(jax.pure_callback, self.solve, self._result_template)
        return self._callback(time, state, *inputs)

    def solve(self, time, state, *inputs):
        """
        see documentation for the `_solve` method above
        """
        t_curr = time
        x_curr, x_ref, u_ref = inputs

        # Update the NLP structure
        self.nlp_structure_ipopt.update_nlp_structure(t_curr, x_curr, x_ref, u_ref)

        # Warm start from the previous solution when enabled and available,
        # otherwise from the block's initial guess.
        if self.warm_start and self._warm_start_cache is not None:
            optvars_guess = self._warm_start_cache
        else:
            optvars_guess = self._initial_guess()

        lb_optvars, ub_optvars = self.bounds_optvars
        lb_constraints, ub_constraints = self.bounds_constraints
        # Create the problem instance

        nlp = cyipopt.Problem(
            n=self.num_optvars,
            m=self.num_constraints,
            problem_obj=self.nlp_structure_ipopt,
            lb=lb_optvars,
            ub=ub_optvars,
            cl=lb_constraints,
            cu=ub_constraints,
        )

        # Set solver options
        nlp.add_option("mu_strategy", "adaptive")
        nlp.add_option("tol", 1e-7)

        nlp.add_option("print_level", 0)  # Silent
        # Ipopt relaxes the bounds slightly while solving; project the answer
        # back so the command meets lb_u/ub_u exactly.
        nlp.add_option("honor_original_bounds", "yes")

        # Solve the problem
        optvars_sol, info = nlp.solve(optvars_guess)

        if info["status"] != 0:
            status_msg = info["status_msg"]
            if isinstance(status_msg, bytes):
                status_msg = status_msg.decode()
            raise ValueError(
                f"{type(self).__name__} {self.name!r}: Ipopt failed at "
                f"t={float(time):g} with status {info['status']}: {status_msg}"
            )

        # Cache the converged solution, advanced one step, to seed the next
        # solve when warm starting.
        if self.warm_start:
            self._warm_start_cache = self._shift_solution(optvars_sol)

        return jnp.array(optvars_sol)

    def _initial_guess(self):
        """Guess for a solve with no previous solution to start from."""
        return jnp.zeros(self.num_optvars)

    def _shift_solution(self, optvars_sol):
        """A solution as the next step's guess; subclasses advance it a step."""
        return optvars_sol

    def solve_trajectory_optimzation(
        self, t_curr, x_curr, x_ref, u_ref, x_optvars_guess, u_optvars_guess
    ):
        """
        Solve the NLP problem structure specified by `nlp_structure_ipopt`.

        This public method can be used to solve Trajectory Opimization problems, where
        the NLP solution needs to be obtained separately from the MPC loop. Once the
        above `solve` method is able to take initial guesses, the two methods can be
        combined into a single core solution method.

        Parameters:
        t_curr: float
            Current time.
        x_curr: Array
            Current state.
        x_ref: Array
            Reference trajectory for the state vector.
        u_ref: Array
            Reference trajectory for the control input vector.
        x_optvars_guess: Array
            Initial guess of the state trajectory.
        u_optvars_guess: Array
            Initial guess of the control input trajectory.

        Returns: Array
            Solution of the NLP problem.
        """
        x_curr = jnp.array(x_curr)

        # Update the NLP structure
        self.nlp_structure_ipopt.update_nlp_structure(t_curr, x_curr, x_ref, u_ref)

        optvars_guess = jnp.hstack([u_optvars_guess.ravel(), x_optvars_guess.ravel()])

        lb_optvars, ub_optvars = self.bounds_optvars
        lb_constraints, ub_constraints = self.bounds_constraints

        # Create the problem instance
        nlp = cyipopt.Problem(
            n=self.num_optvars,
            m=self.num_constraints,
            problem_obj=self.nlp_structure_ipopt,
            lb=lb_optvars,
            ub=ub_optvars,
            cl=lb_constraints,
            cu=ub_constraints,
        )

        # Set solver options
        nlp.add_option("mu_strategy", "adaptive")
        nlp.add_option("tol", 1e-7)

        nlp.add_option("print_level", 0)  # Silent

        # Solve the problem
        optvars_sol, info = nlp.solve(optvars_guess)

        if info["status"] != 0:
            status_msg = info["status_msg"]
            raise ValueError(
                f"Error occurred with the solver from 'CyIPOPT' library at "
                f" time={t_curr}. Status message: {status_msg}"
            )

        return jnp.array(optvars_sol)

    @property
    @abstractmethod
    def num_optvars(self) -> int:
        """
        Number of optimization variables in the NLP.
        """
        pass

    @property
    @abstractmethod
    def num_constraints(self) -> int:
        """
        Number of constraints in the NLP.
        """
        pass

    @property
    @abstractmethod
    def bounds_optvars(self) -> Tuple[Array, Array]:
        """
        Tuple of lower and upper bounds of the optimization variables in the
        NLP: (lower_bounds, upper_bounds)
        """
        pass

    @property
    @abstractmethod
    def bounds_constraints(self) -> Tuple[Array, Array]:
        """
        Tuple of lower and upper bounds of the constraints in the NLP:
        (lower_bounds_constraints, upper_bounds_constraints)
        """
        pass
