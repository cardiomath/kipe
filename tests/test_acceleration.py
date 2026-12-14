"""SciPy Acceleration integration, evaluation budgets and ROUKF restart behavior."""

import sys
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from mpi4py import MPI

import numpy as np
import pytest
from pydantic import ValidationError
from ruamel.yaml import YAML

from kipe import estimation
from kipe._acceleration import InvalidAccelerationPoint, run_acceleration
from kipe.estimation import Estimation, estimate
from kipe.measurements.data import write_numpy
from kipe.options import (
    AccelerationOptions,
    EstimationOptions,
    ForwardSolverOptions,
    MeasurementOptions,
    NoiseOptions,
    NumpyDataOptions,
    OutputOptions,
    ParameterPrior,
    ParametersOptions,
    StudyFileError,
    StudyOptions,
)


def test_scalar_linear_map_and_evaluation_budget():
    """Accelerate a linear map and perform exactly the requested number of evaluations."""
    inputs = []

    def evaluate(x):
        inputs.append(x.copy())
        return 0.9 * x + 0.1

    run_acceleration(
        evaluate, np.array([0.0]), AccelerationOptions(memory=1, regularization=0), 3
    )
    np.testing.assert_allclose(np.asarray(inputs).ravel(), [0, 0.1, 1], atol=1e-13)


@pytest.mark.parametrize("evaluations", [1, 5])
def test_exact_fixed_point_keeps_requested_pass_count(evaluations):
    """Honor the pass count even when SciPy detects an exact fixed point immediately."""
    inputs = []

    def evaluate(x):
        inputs.append(x.copy())
        return x.copy()

    run_acceleration(evaluate, np.array([2.0]), AccelerationOptions(), evaluations)
    np.testing.assert_array_equal(inputs, np.full((evaluations, 1), 2.0))


def test_invalid_extrapolation_restarts_at_last_plain_output():
    """Discard an invalid extrapolation and restart SciPy without evaluating the map there."""
    inputs = []
    rejected = []

    def evaluate(x):
        if x[0] > 0.5:
            rejected.append(x.copy())
            raise InvalidAccelerationPoint
        inputs.append(x.copy())
        return 0.9 * x + 0.1

    run_acceleration(
        evaluate, np.array([0.0]), AccelerationOptions(memory=1, regularization=0), 4
    )
    assert len(rejected) == 1
    np.testing.assert_allclose(np.asarray(inputs).ravel(), [0, 0.1, 0.19, 0.271])


@pytest.mark.parametrize("evaluations", [1, 2, 3, 4, 5, 6])
def test_restarts_respect_remaining_evaluation_budget(evaluations):
    """Keep the exact budget through restarts, including a single remaining evaluation."""
    accepted = []

    def evaluate(x):
        if x[0] > 0.5:
            raise InvalidAccelerationPoint
        accepted.append(x.copy())
        return 0.9 * x + 0.1

    run_acceleration(
        evaluate, np.zeros(1), AccelerationOptions(memory=1, regularization=0), evaluations
    )
    expected = 1 - 0.9 ** np.arange(evaluations)
    np.testing.assert_allclose(np.asarray(accepted).ravel(), expected, atol=1e-13)


def test_invalid_fallback_is_not_retried_indefinitely():
    """Stop if the ordinary map output cannot be used as the restart input either."""
    inputs = []

    def evaluate(x):
        inputs.append(x.copy())
        if x[0] >= 1:
            raise InvalidAccelerationPoint
        return np.ones(1)

    with pytest.raises(InvalidAccelerationPoint):
        run_acceleration(evaluate, np.zeros(1), AccelerationOptions(), 3)
    np.testing.assert_array_equal(np.asarray(inputs).ravel(), [0, 1, 1])


def test_constant_residual_preserves_plain_updates():
    """Handle dependent residual differences without a singular-system failure."""
    inputs = []

    def evaluate(x):
        inputs.append(x.copy())
        return x + 1

    run_acceleration(evaluate, np.zeros(1), AccelerationOptions(regularization=0), 4)
    np.testing.assert_allclose(np.asarray(inputs).ravel(), [0, 1, 2, 3])


@pytest.mark.parametrize("initial,output", [(np.inf, 1.0), (0.0, np.nan)])
def test_nonfinite_vectors_are_rejected(initial, output):
    """Reject invalid initial inputs and nonfinite map outputs explicitly."""
    expected = InvalidAccelerationPoint if np.isinf(initial) else ValueError
    with pytest.raises(expected):
        run_acceleration(
            lambda x: np.array([output]), np.array([initial]), AccelerationOptions(), 2
        )


def test_map_failure_is_not_hidden():
    """Propagate map errors instead of treating them as invalid extrapolations."""

    def evaluate(x):
        raise ValueError("forward solver failed")

    with pytest.raises(ValueError, match="forward solver failed"):
        run_acceleration(evaluate, np.zeros(1), AccelerationOptions(), 2)


@pytest.mark.parametrize("error", [ValueError("underflow"), OverflowError("overflow")])
@pytest.mark.parametrize("accelerated", [False, True])
def test_parameter_validation_errors_are_restartable_only_with_acceleration(
    monkeypatch, error, accelerated
):
    """Translate validation failures only when an acceleration restart can handle them."""
    estimation = object.__new__(Estimation)
    estimation._log_setup = lambda: None
    estimation._history = SimpleNamespace(steps=[])
    estimation._completed_iterations = 0
    estimation._iterations = 2
    estimation._acceleration = AccelerationOptions() if accelerated else None

    def validate_physical(theta):
        raise error

    estimation._parameterization = SimpleNamespace(
        anchor_theta=lambda: np.zeros(1), validate_physical=validate_physical
    )
    monkeypatch.setattr(
        "kipe.estimation.run_acceleration",
        lambda evaluate, *_: evaluate(np.zeros(1)),
    )

    expected = InvalidAccelerationPoint if accelerated else type(error)
    with pytest.raises(expected) as exc_info:
        estimation.run()
    if accelerated:
        assert exc_info.value.__cause__ is error
    else:
        assert exc_info.value is error


@pytest.mark.parametrize("error", [ValueError("solver failed"), OverflowError("solver failed")])
def test_solver_errors_are_not_invalid_acceleration_points(monkeypatch, error):
    """Leave genuine forward-solver failures outside the validation restart handler."""
    estimation = object.__new__(Estimation)
    estimation._log_setup = lambda: None
    estimation._history = SimpleNamespace(steps=[])
    estimation._completed_iterations = 0
    estimation._iterations = 2
    estimation._acceleration = AccelerationOptions()
    estimation._parameterization = SimpleNamespace(
        anchor_theta=lambda: np.zeros(1), validate_physical=lambda theta: None
    )

    def assimilate(theta, iteration):
        raise error

    estimation._assimilate = assimilate
    monkeypatch.setattr(
        "kipe.estimation.run_acceleration", lambda evaluate, *_: evaluate(np.zeros(1))
    )
    with pytest.raises(type(error)) as exc_info:
        estimation.run()
    assert exc_info.value is error


def test_linear_least_squares_matches_scipy():
    """Match SciPy's input sequence and improve the linear least-squares estimate."""
    from scipy.optimize import NoConvergence, anderson

    H = np.vander(np.linspace(0, 1, 80), 3, increasing=True)
    y = H @ np.ones(3) + 0.5 * np.random.default_rng(4).standard_normal(80)
    fim = H.T @ H / 0.5**2
    rhs = H.T @ y / 0.5**2

    def G(x):
        return np.linalg.solve(fim + 10 * np.eye(3), rhs + 10 * x)

    inputs = []
    outputs = []

    def evaluate(x):
        inputs.append(x.copy())
        outputs.append(G(x))
        return outputs[-1]

    run_acceleration(evaluate, np.full(3, 2.0), AccelerationOptions(), 9)
    reference = []
    try:
        anderson(
            lambda x: G(x) - x,
            np.full(3, 2.0),
            alpha=1,
            M=5,
            w0=0.01,
            maxiter=8,
            f_tol=1e-16,
            line_search=None,
            callback=lambda x, f: reference.append(x.copy()),
        )
    except NoConvergence:
        pass
    np.testing.assert_allclose(inputs[1:], reference, atol=1e-8, rtol=1e-8)
    plain = np.full(3, 2.0)
    for _ in range(9):
        plain = G(plain)
    mle = np.linalg.solve(fim, rhs)
    assert np.linalg.norm(outputs[-1] - mle) < np.linalg.norm(plain - mle) * 0.1


@pytest.mark.parametrize(
    "options", [{"memory": 0}, {"regularization": -1}, {"regularization": np.inf}]
)
def test_invalid_options(options):
    """Reject unsupported memory and regularization values."""
    with pytest.raises(ValidationError):
        AccelerationOptions(**options)


class _LinearSolver:
    H = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])

    def __init__(self):
        self.state_spec = {"y": SimpleNamespace(local_size=3, kind="replicated")}

    def nominal_parameters(self):
        return {"a": 0.6, "b": -0.4}

    def initial_state(self):
        return 0.0, {"y": np.zeros(3)}

    def propagate(self, t0, t1, state, parameters):
        return {"y": self.H @ np.array([parameters["a"], parameters["b"]])}

    @property
    def observable_spec(self):
        return self.state_spec

    def observables(self, state):
        return state


@pytest.mark.parametrize("reparameterization", ["additive", "log", "multiplicative"])
@pytest.mark.parametrize(
    "completed,interrupted",
    [(1, False), (2, False), (4, False), (2, True)],
)
def test_roukf_acceleration_and_resume(
    tmp_path, monkeypatch, reparameterization, completed, interrupted
):
    """Resume the same estimates and covariances without rerunning completed filter passes."""
    comm = MPI.COMM_WORLD
    tmp_path = Path(comm.bcast(str(tmp_path), root=0))
    module = types.ModuleType("aa_solver")
    module.Solver = _LinearSolver
    monkeypatch.setitem(sys.modules, "aa_solver", module)
    if comm.rank == 0:
        write_numpy(
            tmp_path / "y.npz", np.array([1.0]), np.array([_LinearSolver.H @ [0.6, -0.4]])
        )
    comm.barrier()
    study = StudyOptions(
        output=OutputOptions(path=str(tmp_path / "accelerated")),
        forward_solver=ForwardSolverOptions(factory="aa_solver:Solver"),
        parameters=ParametersOptions(
            reparameterization=reparameterization,
            priors={
                name: ParameterPrior(
                    mean=-2 if reparameterization == "log" and name == "b" else 2,
                    **(
                        {"stddev": {"a": 0.1, "b": 0.2}[name]}
                        if reparameterization == "additive"
                        else {"relative_stddev": {"a": 0.1, "b": 0.2}[name]}
                    ),
                )
                for name in ["a", "b"]
            },
        ),
        measurements={
            "y": MeasurementOptions(
                fields=["y"],
                times=[1.0],
                data=NumpyDataOptions(type="numpy", path=str(tmp_path / "y.npz")),
                noise=NoiseOptions(stddev=0.5),
            )
        },
        estimation=EstimationOptions(
            iterations=5, acceleration=AccelerationOptions(memory=2, regularization=0)
        ),
    )
    if reparameterization in {"additive", "multiplicative"}:
        # Check the map passed to SciPy in native theta coordinates with unequal spreads.
        jacobian = np.eye(2) if reparameterization == "additive" else 2 * np.eye(2)
        offset = np.full(2, 2.0) if reparameterization == "additive" else np.zeros(2)
        observation = _LinearSolver.H @ jacobian
        information_theta = observation.T @ observation / 0.5**2
        prior_precision_theta = np.diag(1 / np.array([0.1, 0.2]) ** 2)
        rhs_theta = observation.T @ (_LinearSolver.H @ (np.array([0.6, -0.4]) - offset)) / 0.5**2
        initial_theta = np.zeros(2) if reparameterization == "additive" else np.ones(2)

        def check_native_coordinates(evaluate, initial, options, evaluations):
            np.testing.assert_allclose(initial, initial_theta, atol=1e-14)

            def checked_map(theta):
                actual = evaluate(theta)
                expected = np.linalg.solve(
                    information_theta + prior_precision_theta,
                    rhs_theta + prior_precision_theta @ theta,
                )
                np.testing.assert_allclose(actual, expected, atol=1e-10)
                return actual

            run_acceleration(checked_map, initial, options, evaluations)

        monkeypatch.setattr(estimation, "run_acceleration", check_native_coordinates)
    result = estimate(study)
    if reparameterization in {"additive", "multiplicative"}:
        np.testing.assert_allclose(list(result.values()), [0.6, -0.4], atol=1e-8)
    if reparameterization == "log":
        assert result["a"] > 0 and result["b"] < 0
    plain = replace(
        study,
        output=OutputOptions(path=str(tmp_path / "plain")),
        estimation=EstimationOptions(iterations=5),
    )
    plain_result = estimate(plain)
    if reparameterization in {"additive", "multiplicative"}:
        # With fixed anchors, each linear pass has the same prior precision.
        sigma = np.array([0.1, 0.2])
        if reparameterization == "multiplicative":
            sigma *= 2
        precision = np.diag(1 / sigma**2)
        information = _LinearSolver.H.T @ _LinearSolver.H / 0.5**2
        rhs = information @ np.array([0.6, -0.4])
        expected = np.full(2, 2.0)
        for _ in range(5):
            expected = np.linalg.solve(information + precision, rhs + precision @ expected)
        np.testing.assert_allclose(list(plain_result.values()), expected, atol=1e-12)
    assert np.linalg.norm(np.array(list(result.values())) - [0.6, -0.4]) < np.linalg.norm(
        np.array(list(plain_result.values())) - [0.6, -0.4]
    )
    resumed = replace(study, output=OutputOptions(path=str(tmp_path / "resumed")))
    propagate = _LinearSolver.propagate
    if interrupted:
        completed_calls = 0

        def interrupted_propagate(self, *args, **kwargs):
            nonlocal completed_calls
            if completed_calls == 3 * completed:
                raise RuntimeError("interrupted forward solve")
            completed_calls += 1
            return propagate(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(_LinearSolver, "propagate", interrupted_propagate)
            with pytest.raises(RuntimeError, match="interrupted forward solve"):
                estimate(resumed)
    else:
        estimate(replace(resumed, estimation=replace(study.estimation, iterations=completed)))
    comm.barrier()
    calls = []

    def counted_propagate(self, *args, **kwargs):
        calls.append(1)
        return propagate(self, *args, **kwargs)

    monkeypatch.setattr(_LinearSolver, "propagate", counted_propagate)
    continued = estimate(resumed, resume=True)
    # The default simplex stencil has three sigma points for these two parameters.
    assert len(calls) == 3 * (5 - completed)
    np.testing.assert_allclose(list(continued.values()), list(result.values()), atol=1e-12)
    comm.barrier()
    for name in ["theta", "parameters", "P_theta"]:
        with (
            np.load(tmp_path / "accelerated/estimation/history.npz") as full,
            np.load(tmp_path / "resumed/estimation/history.npz") as part,
        ):
            np.testing.assert_allclose(full[name], part[name], atol=1e-12)
            if name == "theta":
                physical = full["parameters"]
                if reparameterization == "additive":
                    expected_theta = physical - 2
                elif reparameterization == "multiplicative":
                    expected_theta = physical / 2
                else:
                    expected_theta = np.log(physical / np.array([2, -2]))
                np.testing.assert_allclose(full["theta"], expected_theta, atol=1e-12)
    with pytest.raises(StudyFileError, match=r"estimation\.acceleration"):
        estimate(
            replace(
                resumed, estimation=replace(study.estimation, iterations=6, acceleration=None)
            ),
            resume=True,
        )
    comm.barrier()

    yaml = YAML()
    path = tmp_path / "resumed/estimation/run.yaml"
    run = yaml.load(path)
    assert run["acceleration"]["coordinates"] == "theta"
    for changed in ["scipy_version", "coordinates", "missing_coordinates", "missing_metadata"]:
        if comm.rank == 0:
            altered = dict(run)
            metadata = dict(run["acceleration"])
            if changed == "missing_metadata":
                del altered["acceleration"]
            else:
                if changed == "missing_coordinates":
                    del metadata["coordinates"]
                else:
                    metadata[changed] = "different-value"
                altered["acceleration"] = metadata
            with path.open("w") as stream:
                yaml.dump(altered, stream)
        comm.barrier()
        with pytest.raises(StudyFileError, match="acceleration configuration differs"):
            estimate(
                replace(resumed, estimation=replace(study.estimation, iterations=6)), resume=True
            )
        comm.barrier()
