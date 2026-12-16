"""Algebraic fields stay outside the propagation state throughout the measurement pipeline."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from mpi4py import MPI

import numpy as np
import pytest

from kipe import sensitivity
from kipe.cli import main
from kipe.estimation import estimate
from kipe.measurements.operator import build_observation_operator
from kipe.options import MeasurementOptions, StudyFileError, StudyOptions, dump_study
from kipe.synthesis import observe_checkpoints, observe_run, synthesize

COMM = MPI.COMM_WORLD


class Solver:
    """One evolving scalar x, and an algebraic field 2*x that is not independently propagated."""

    def __init__(self):
        self.state_spec = {"x": SimpleNamespace(local_size=1, kind="replicated")}
        self.algebraic_spec = {"twice_x": SimpleNamespace(local_size=1, kind="replicated")}
        self._algebraic_fields = {}

    def nominal_parameters(self):
        return {"rate": 1.0}

    def initial_state(self):
        self._algebraic_fields = {"twice_x": np.array([0.0])}
        return 0.0, {"x": np.array([0.0])}

    def propagate(self, t0, t1, state, parameters):
        assert set(state) == {"x"}
        x = state["x"] + parameters.get("rate", 1.0) * (t1 - t0)
        self._algebraic_fields = {"twice_x": 2 * x}
        return {"x": x}

    def algebraic_fields(self):
        return {name: value.copy() for name, value in self._algebraic_fields.items()}

    def read_checkpoint(self, path, t):
        self._algebraic_fields = {} if path == "missing" else {"twice_x": np.array([2 * t])}
        return {"x": np.array([t])}


def _measurement(path="unused.npz"):
    return MeasurementOptions(
        fields=["twice_x"],
        times=[1.0, 2.0],
        data={"type": "numpy", "path": str(path)},
        noise={"stddev": 0.01},
    )


def test_each_state_is_measured_before_the_next_solver_call():
    solver = Solver()
    operator = build_observation_operator("extra", _measurement(), solver)
    t, initial = solver.initial_state()
    a = solver.propagate(t, 1, initial, {"rate": 1.0})
    saved = operator(a).copy()
    b = solver.propagate(t, 1, initial, {"rate": 3.0})
    np.testing.assert_allclose(operator(b), np.array([6.0])[operator.global_indices])
    np.testing.assert_allclose(saved, np.array([2.0])[operator.global_indices])
    assert set(a) == set(b) == set(solver.state_spec) == {"x"}
    solver._algebraic_fields = {}
    with pytest.raises(KeyError, match="twice_x"):
        operator(b)


def test_operator_combines_fields_without_extending_the_propagation_state():
    solver = Solver()
    _, state = solver.initial_state()
    state = solver.propagate(0, 1, state, {"rate": 3.0})
    options = replace(_measurement(), fields=["twice_x", "x"])
    operator = build_observation_operator("both", options, solver)
    expected = np.array([6.0, 3.0])[operator.global_indices]
    np.testing.assert_array_equal(operator(state), expected)
    assert set(state) == set(solver.state_spec) == {"x"}
    np.testing.assert_array_equal(state["x"], [3.0])


def test_run_and_checkpoint_algebraic_fields():
    solver = Solver()
    operators = {"extra": build_observation_operator("extra", _measurement(), solver)}
    times = {"extra": np.array([0.0, 1.0, 2.0])}
    expected = (2 * times["extra"])[:, None] if COMM.rank == 0 else np.empty((3, 0))
    np.testing.assert_allclose(observe_run(solver, times, operators)["extra"], expected)
    np.testing.assert_allclose(
        observe_checkpoints(solver, "present", times, operators)["extra"], expected
    )
    with pytest.raises(StudyFileError, match=r"checkpoint.*has no field twice_x"):
        observe_checkpoints(solver, "missing", times, operators)


def test_synthesis_estimation_sensitivity_and_listing(tmp_path, capsys):
    folder = Path(COMM.bcast(str(tmp_path), root=0))
    study = StudyOptions(
        output={"path": str(folder / "results")},
        forward_solver={"factory": f"{__name__}:Solver"},
        parameters={
            "reparameterization": "additive",
            "priors": {"rate": {"mean": 0.7, "stddev": 0.1}},
        },
        measurements={"extra": _measurement(folder / "extra.npz")},
        synthesis={"noise": {"extra": {"stddev": 0}}},
        estimation={"iterations": 2},
    )
    synthesize(study)
    COMM.barrier()  # rank zero writes the synthesized data before estimation reads it
    result = estimate(study)
    np.testing.assert_allclose(result["rate"], 1.0, atol=1e-6)
    for i in range(sensitivity.run_count(study)):
        sensitivity.run(study, i)
    COMM.barrier()  # finish writing perturbed predictions before assembling them
    bounds = sensitivity.assemble(study)
    np.testing.assert_allclose(bounds.fim, [[200000.0]], rtol=1e-10)
    path = folder / "study.yaml"
    if COMM.rank == 0:
        dump_study(study, path)
    COMM.barrier()
    assert main(["list-fields", str(path)]) == 0
    if COMM.rank == 0:
        output = capsys.readouterr().out
        assert "twice_x" in output
        assert "replicated" in output
