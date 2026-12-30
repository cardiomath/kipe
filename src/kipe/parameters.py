r"""Estimated parameters: priors and reparameterization.

kipe estimates the reparameterized parameters :math:`\theta`, the forward solver receives the
physical values :math:`\phi`. :class:`Parameterization` maps between the two.
"""

import math
from collections.abc import Collection
from dataclasses import dataclass
from typing import assert_never

import numpy as np

from kipe._types import NDArray_f64
from kipe.forward_solver import Parameters
from kipe.options import (
    NormalStartOptions,
    ParametersOptions,
    RandomStartOptions,
    Reparameterization,
    StudyFileError,
    UniformStartOptions,
)


@dataclass(frozen=True)
class EstimatedParameter:
    r"""One estimated parameter: its reparameterization, the parameter value at which the
    reparameterization is anchored, and the standard deviation of :math:`\theta`.

    Raises:
        ValueError: if the anchor is not admissible for the reparameterization
    """

    name: str
    """Name of the parameter, as the forward solver knows it."""

    reparameterization: Reparameterization
    """See :attr:`kipe.options.ParametersOptions.reparameterization`."""

    anchor: float
    r"""The physical value :math:`\phi^0` that :math:`\theta` is relative to, e.g.,
    :math:`\phi = \phi^0 \, e^\theta` for ``log``: the prior mean. It stays fixed: outer
    iterations continue in the same :math:`\theta`, and the sensitivity analysis evaluates at
    the nominal values in it (:meth:`to_theta`)."""

    stddev_theta: float
    r"""Initial standard deviation of :math:`\theta`."""

    def __post_init__(self) -> None:
        """Check that the anchor is admissible for the reparameterization."""
        if self.reparameterization == "log" and self.anchor == 0:
            raise ValueError(f"{self.name}: 'log' needs a nonzero mean")

        if self.reparameterization == "multiplicative" and self.anchor == 0:
            raise ValueError(f"{self.name}: 'multiplicative' needs a nonzero mean")

    def anchor_theta(self) -> float:
        r"""Return :math:`\theta` at the anchor, the prior mean, where the first outer
        iteration starts: 0, or 1 for ``multiplicative``.

        Returns:
            :math:`\theta` at the anchor
        """
        match self.reparameterization:
            case "log" | "additive":
                return 0.0
            case "multiplicative":
                return 1.0
            case _:
                assert_never(self.reparameterization)

    def to_physical(self, theta: float) -> float:
        r"""Map :math:`\theta` to the physical value.

        Args:
            theta: reparameterized parameter

        Returns:
            physical value
        """
        phi0 = self.anchor

        match self.reparameterization:
            case "log":
                return phi0 * math.exp(theta)
            case "multiplicative":
                return phi0 * theta
            case "additive":
                return phi0 + theta
            case _:
                assert_never(self.reparameterization)

    def to_theta(self, phi: float) -> float:
        r"""Map the physical value to :math:`\theta`, the inverse of :meth:`to_physical`.

        Args:
            phi: physical value

        Returns:
            reparameterized parameter

        Raises:
            ValueError: for ``log``, if the value does not have the sign of the anchor
        """
        phi0 = self.anchor

        match self.reparameterization:
            case "log":
                return math.log(phi / phi0)
            case "multiplicative":
                return phi / phi0
            case "additive":
                return phi - phi0
            case _:
                assert_never(self.reparameterization)

    def derivative(self, theta: float) -> float:
        r"""Return the derivative of the physical value by :math:`\theta`,
        :math:`\mathrm{d}\phi / \mathrm{d}\theta`.

        It takes a standard deviation of :math:`\theta` to one of the physical value, to first
        order, e.g., to compare the covariances of estimations with different anchors.

        Args:
            theta: reparameterized parameter

        Returns:
            :math:`\phi` for ``log``, the anchor :math:`\phi^0` for ``multiplicative``, 1 for
            ``additive``
        """
        match self.reparameterization:
            case "log":
                return self.to_physical(theta)
            case "multiplicative":
                return self.anchor
            case "additive":
                return 1.0
            case _:
                assert_never(self.reparameterization)

    def theta_step(self, step: float) -> float:
        r"""Return the step in :math:`\theta` corresponding to a step in the parameter.

        With ``log``, ``step`` is a relative change of the parameter, at any value; with
        ``multiplicative``, a change by that fraction of its anchor, the prior mean; with
        ``additive``, a fraction of the parameter's prior standard deviation, which gives the
        step its unit:

        - ``log``: :math:`h_\theta = h`, to first order;
        - ``multiplicative``: :math:`h_\theta = h`;
        - ``additive``: :math:`h_\theta = h \sigma_\theta`.

        Used by the sensitivity analysis (:mod:`kipe.sensitivity`), which takes the steps at the
        nominal values.

        Args:
            step: relative change of the parameter (``log``) or fraction of its prior mean
                (``multiplicative``), or fraction of its prior standard deviation (``additive``)

        Returns:
            step in :math:`\theta`
        """
        match self.reparameterization:
            case "log" | "multiplicative":
                return step
            case "additive":
                return self.stddev_theta * step
            case _:
                assert_never(self.reparameterization)


@dataclass(frozen=True)
class Parameterization:
    r"""The estimated parameters as one vector :math:`\theta`, in the order of the study file.

    Converts :math:`\theta` to the physical values passed to the forward solver
    (:meth:`to_physical`), each entry by its parameter's reparameterization, relative to its
    anchor, the prior mean (:attr:`EstimatedParameter.anchor`), and back (:meth:`to_theta`).
    :math:`\theta` is the same in all outer iterations and in the sensitivity analysis.
    """

    parameters: list[EstimatedParameter]
    r"""The estimated parameters, in the order of the entries of :math:`\theta`."""

    @property
    def names(self) -> list[str]:
        """Names of the estimated parameters."""
        return [parameter.name for parameter in self.parameters]

    def stddev_theta(self) -> NDArray_f64:
        r"""Return the initial standard deviations of :math:`\theta`.

        Returns:
            initial standard deviations of :math:`\theta`
        """
        return np.array([parameter.stddev_theta for parameter in self.parameters])

    def theta_step(self, step: float) -> NDArray_f64:
        r"""Return the steps in :math:`\theta` of a step in the parameters, one per parameter.

        Args:
            step: the step, see :meth:`EstimatedParameter.theta_step`

        Returns:
            the step in :math:`\theta` of each parameter
        """
        return np.array([parameter.theta_step(step) for parameter in self.parameters])

    def derivative(self, theta: NDArray_f64) -> NDArray_f64:
        r"""Return the derivative of each physical value by its :math:`\theta`, see
        :meth:`EstimatedParameter.derivative`.

        Args:
            theta: reparameterized parameters, in the order of :attr:`parameters`

        Returns:
            :math:`\mathrm{d}\phi_i / \mathrm{d}\theta_i` of each parameter, the diagonal of
            the Jacobian
        """
        return np.array([
            parameter.derivative(float(value))
            for parameter, value in zip(self.parameters, theta, strict=True)
        ])

    def anchor_theta(self) -> NDArray_f64:
        r"""Return :math:`\theta` at the anchors, the prior means, where the first outer
        iteration starts.

        Returns:
            :math:`\theta` at the anchors
        """
        return np.array([parameter.anchor_theta() for parameter in self.parameters])

    def draw_start(self, options: RandomStartOptions, realization: int) -> NDArray_f64:
        r"""Return a random start, drawn around the anchors.

        Each parameter is drawn independently, in :math:`\theta`.

        Args:
            options: the distribution, its relative width and the seed
            realization: the noise realization, which selects the draw together with the seed

        Returns:
            :math:`\theta` of the start, in the order of :attr:`parameters`
        """
        width = self._random_start_width(options)
        rng = np.random.default_rng([options.seed, realization])
        p = len(self.parameters)
        match options:
            case UniformStartOptions():
                return self.anchor_theta() + rng.uniform(-1.0, 1.0, p) * width
            case NormalStartOptions():
                return self.anchor_theta() + rng.normal(0.0, 1.0, p) * width
            case _:
                assert_never(options)

    def start_range(self, options: RandomStartOptions) -> list[tuple[float, float]]:
        r"""Return the physical range of the random starts.

        The interval of ``uniform``, the :math:`\pm 1` standard deviation range of ``normal``.

        Args:
            options: the distribution and its relative width

        Returns:
            (lower, upper) physical value per parameter
        """
        width = self._random_start_width(options)
        return self.physical_range(self.anchor_theta(), np.full(len(self.parameters), width))

    def _random_start_width(self, options: RandomStartOptions) -> float:
        r"""Return the relative width of the random starts.

        It is the same in :math:`\theta` of all parameters, which must be relative (``log`` or
        ``multiplicative``).

        Args:
            options: the distribution and its relative width

        Returns:
            the half width of ``uniform``, the standard deviation of ``normal``

        Raises:
            StudyFileError: if a parameter is ``additive``
        """
        additive = [p.name for p in self.parameters if p.reparameterization == "additive"]
        if additive:
            raise StudyFileError(
                "estimation.random_start: random starts support log and multiplicative "
                f"parameters, not yet additive ones ({', '.join(additive)})"
            )
        match options:
            case UniformStartOptions():
                return options.relative_half_width
            case NormalStartOptions():
                return options.relative_stddev
            case _:
                assert_never(options)

    def to_physical(self, theta: NDArray_f64) -> Parameters:
        r"""Map :math:`\theta` to physical values, as passed to the forward solver.

        Args:
            theta: reparameterized parameters, in the order of :attr:`parameters`

        Returns:
            parameter name -> physical value
        """
        return {
            parameter.name: parameter.to_physical(float(value))
            for parameter, value in zip(self.parameters, theta, strict=True)
        }

    def validate_physical(self, theta: NDArray_f64) -> None:
        r"""Validate that physical parameters are admissible for their reparameterizations.

        Args:
            theta: reparameterized parameters, in the order of :attr:`parameters`

        Raises:
            ValueError: if any parameter is nonfinite or violates reparameterization constraints
            OverflowError: if converting a logarithmic parameter overflows
        """
        physical = self.to_physical(theta)
        if not all(np.isfinite(value) for value in physical.values()):
            raise ValueError("nonfinite parameters")
        for parameter in self.parameters:
            value = physical[parameter.name]
            if parameter.reparameterization == "log" and value == 0:
                raise ValueError(f"{parameter.name}: log parameter underflow")

    def to_theta(self, physical: Parameters) -> NDArray_f64:
        r"""Map physical values to :math:`\theta`, the inverse of :meth:`to_physical`.

        Args:
            physical: parameter name -> physical value

        Returns:
            reparameterized parameters, in the order of :attr:`parameters`
        """
        return np.array([
            parameter.to_theta(physical[parameter.name]) for parameter in self.parameters
        ])

    def one_sigma_range(self) -> list[tuple[float, float]]:
        r"""Return the physical values at :math:`\theta` of the anchors
        :math:`\pm \sigma_\theta`.

        Shows what the uncertainty means in physical terms. Asymmetric around the anchor for
        ``log``.

        Returns:
            (lower, upper) physical value per parameter
        """
        return self.physical_range(self.anchor_theta(), self.stddev_theta())

    def physical_range(
        self, theta: NDArray_f64, stddev_theta: NDArray_f64
    ) -> list[tuple[float, float]]:
        r"""Return the physical values at :math:`\theta \pm \sigma_\theta`.

        Args:
            theta: estimated parameters, in the order of :attr:`parameters`
            stddev_theta: their standard deviations

        Returns:
            (lower, upper) physical value per parameter
        """
        ranges = []
        for parameter, value, sigma in zip(self.parameters, theta, stddev_theta, strict=True):
            lower = parameter.to_physical(float(value - sigma))
            upper = parameter.to_physical(float(value + sigma))
            ranges.append((min(lower, upper), max(lower, upper)))

        return ranges


def build_parameterization(
    options: ParametersOptions, available_parameters: Collection[str]
) -> Parameterization:
    """Check the selected parameters against the solver's and build the parameterization.

    Args:
        options: ``parameters`` section of the study file
        available_parameters: the names of the forward solver's parameters
            (:meth:`~kipe.forward_solver.ForwardSolver.nominal_parameters`), to check the
            selection against

    Returns:
        the parameterization, with the parameters in the order of ``options.priors``

    Raises:
        StudyFileError: if a selected parameter is unknown to the solver, or a prior mean is
            not admissible for its reparameterization
    """
    unknown = [name for name in options.priors if name not in available_parameters]
    if unknown:
        raise StudyFileError(
            f"parameters.priors: the forward solver has no parameter {', '.join(unknown)}. "
            f"Available: {', '.join(available_parameters)} "
            "(kipe list-parameters study.yaml shows their nominal values)"
        )

    parameters = []
    for name, prior in options.priors.items():
        reparameterization = prior.reparameterization or options.reparameterization

        # the options check that each reparameterization has its kind of stddev
        match reparameterization:
            case "log" | "multiplicative":
                stddev_theta = prior.relative_stddev
            case "additive":
                stddev_theta = prior.stddev
            case _:
                assert_never(reparameterization)

        assert stddev_theta is not None
        try:
            parameters.append(
                EstimatedParameter(name, reparameterization, prior.mean, float(stddev_theta))
            )
        except ValueError as err:
            raise StudyFileError(f"parameters.priors.{err}") from err

    return Parameterization(parameters)
