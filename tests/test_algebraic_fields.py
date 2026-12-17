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
from kipe.forward_solver import StateWithAlgebraicFields
from kipe.measurements.operator import build_observation_operator
from kipe.options import MeasurementOptions, StudyFileError, StudyOptions, dump_study
from kipe.sampling import ArraySampler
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
        return 0.0, StateWithAlgebraicFields({"x": np.array([0.0])}, self.algebraic_fields())

    def propagate(self, t0, t1, state, parameters):
        assert set(state) == {"x"}
        x = state["x"] + parameters.get("rate", 1.0) * (t1 - t0)
        self._algebraic_fields = {"twice_x": 2 * x}
        return StateWithAlgebraicFields({"x": x}, self.algebraic_fields())

    def algebraic_fields(self):
        return {name: value.copy() for name, value in self._algebraic_fields.items()}

    def read_checkpoint(self, path, t):
        self._algebraic_fields = {} if path == "missing" else {"twice_x": np.array([2 * t])}
        return StateWithAlgebraicFields({"x": np.array([t])}, self.algebraic_fields())


def _measurement(path="unused.npz"):
    return MeasurementOptions(
        fields=["twice_x"],
        times=[1.0, 2.0],
        data={"type": "numpy", "path": str(path)},
        noise={"stddev": 0.01},
    )


def test_state_snapshot_and_copy_keep_algebraic_fields_separate():
    fields = {"x": np.array([1.0])}
    algebraic = {"twice_x": np.array([2.0])}
    state = StateWithAlgebraicFields(fields, algebraic)
    copied = state.copy()
    fields["x"][:] = -1
    algebraic["twice_x"][:] = -2
    np.testing.assert_array_equal(state["x"], [1.0])
    np.testing.assert_array_equal(state.algebraic_fields["twice_x"], [2.0])
    assert set(state) == set(copied) == {"x"}
    state["x"][:] = 3
    state.algebraic_fields["twice_x"][:] = 6
    np.testing.assert_array_equal(copied["x"], [1.0])
    np.testing.assert_array_equal(copied.algebraic_fields["twice_x"], [2.0])


def test_each_result_keeps_its_algebraic_fields_after_later_calls():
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
    np.testing.assert_array_equal(operator(a), saved)
    np.testing.assert_array_equal(operator(b), np.array([6.0])[operator.global_indices])
    solver.read_checkpoint("present", 10.0)
    np.testing.assert_array_equal(operator(a), saved)
    with pytest.raises(KeyError, match="twice_x"):
        operator(dict(b))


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


@pytest.mark.parametrize(
    ("selected", "expected"),
    [
        (["twice_x", "x"], [6.0, 3.0]),
        (["x", "twice_x"], [3.0, 6.0]),
        (["twice_x"], [6.0]),
        (["x"], [3.0]),
    ],
)
def test_custom_sampler_receives_only_selected_fields_in_measurement_order(selected, expected):
    class MappingOrderSampler(ArraySampler):
        def sample(self, fields):
            assert list(fields) == selected
            if COMM.rank != 0:
                return np.empty(0)
            return np.concatenate(list(fields.values()))

    solver = Solver()
    _, state = solver.initial_state()
    state = solver.propagate(0, 1, state, {"rate": 3.0})
    operator = build_observation_operator(
        "selected", replace(_measurement(), fields=selected), solver
    )
    sampler = MappingOrderSampler(selected, solver.state_spec | solver.algebraic_spec, COMM)
    operator = replace(operator, sampler=sampler)
    np.testing.assert_array_equal(operator(state), np.array(expected)[operator.global_indices])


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
