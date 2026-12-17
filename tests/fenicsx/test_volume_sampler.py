"""Tagged volumes through YAML options and the observation operator, also under MPI."""

import pytest

pytest.importorskip("dolfinx")

from dataclasses import replace
from types import SimpleNamespace

from mpi4py import MPI

import numpy as np
from dolfinx import fem, mesh

from kipe.estimation import estimate
from kipe.forward_solver import StateWithAlgebraicFields
from kipe.measurements.operator import build_observation_operator
from kipe.options import (
    MeasurementOptions,
    StudyFileError,
    StudyOptions,
    dump_study,
    load_study,
)
from kipe.synthesis import synthesize

COMM = MPI.COMM_WORLD


@pytest.fixture
def solver():
    domain = mesh.create_unit_cube(COMM, 4, 4, 4)
    space = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    n = domain.topology.index_map(3).size_local
    cells = np.arange(n, dtype=np.int32)
    centers = mesh.compute_midpoints(domain, 3, cells)
    tags = mesh.meshtags(domain, 3, cells, np.where(centers[:, 0] < 0.5, 1, 2).astype(np.int32))

    class Spec:
        kind = "distributed"
        local_size = space.dofmap.index_map.size_local * space.dofmap.index_map_bs

    class Solver:
        def __init__(self):
            self.state_spec = {"u": Spec()}

        def function_space(self, field):
            assert field == "u"
            return space

        def cell_tags(self, field):
            assert field == "u"
            return tags

        @property
        def algebraic_spec(self):
            return {}

        def algebraic_fields(self):
            return {}

    return Solver()


def _options(tag):
    # Nested mappings follow the same validation path as loaded study YAML.
    return MeasurementOptions(
        fields=["u"],
        data={"type": "numpy", "path": "unused.npz"},
        noise={"stddev": 0.01},
        spatial_sampling={"type": "fenicsx.volume", "tag": tag},
    )


@pytest.mark.parametrize("tag", [1, 2])
@pytest.mark.parametrize("scale,translation", [(1.0, 0.0), (1.0, 2.0), (2.0, 0.0), (0.5, 0.0)])
def test_tagged_deformed_volume(solver, tag, scale, translation):
    operator = build_observation_operator("volume", _options(tag), solver)
    displacement = fem.Function(solver.function_space("u"))
    displacement.interpolate(lambda x: (scale - 1) * x + translation)
    fields = {"u": displacement.x.array[: solver.state_spec["u"].local_size]}
    actual = operator(fields)
    assert actual.shape == ((1,) if COMM.rank == 0 else (0,))
    if COMM.rank == 0:
        np.testing.assert_allclose(actual, [0.5 * scale**3], rtol=1e-12, atol=1e-12)
    # Reuse the compiled form and ensure the result reflects the current state.
    fields["u"] = np.zeros_like(fields["u"])
    reference = operator(fields)
    if COMM.rank == 0:
        np.testing.assert_allclose(reference, [0.5], atol=1e-12)


def test_missing_tag(solver):
    with pytest.raises(StudyFileError, match="tag 99 was not found"):
        build_observation_operator("volume", _options(99), solver)


def test_missing_solver_cell_tags(solver):
    class WithoutCellTags:
        state_spec = solver.state_spec
        function_space = solver.function_space

        @property
        def algebraic_spec(self):
            return {}

        def algebraic_fields(self):
            return {}

    with pytest.raises(StudyFileError, match="needs a cell_tags method"):
        build_observation_operator("volume", _options(1), WithoutCellTags())


class ExpandingCube:
    """Prescribed displacement u = (rate * t * x, 0, 0) on a tagged unit cube."""

    def __init__(self):
        domain = mesh.create_unit_cube(COMM, 2, 2, 2)
        self._space = fem.functionspace(domain, ("Lagrange", 1, (3,)))
        self._u = fem.Function(self._space)
        n = domain.topology.index_map(3).size_local
        cells = np.arange(n, dtype=np.int32)
        centers = mesh.compute_midpoints(domain, 3, cells)
        self._tags = mesh.meshtags(
            domain, 3, cells, np.where(centers[:, 0] < 0.5, 1, 2).astype(np.int32)
        )
        self._owned = self._space.dofmap.index_map.size_local * self._space.dofmap.index_map_bs
        self.state_spec = {"stretch": SimpleNamespace(local_size=1, kind="replicated")}
        self.algebraic_spec = {"u": SimpleNamespace(local_size=self._owned, kind="distributed")}

    def algebraic_fields(self):
        return {"u": self._u.x.array[: self._owned].copy()}

    def function_space(self, field):
        assert field == "u"
        return self._space

    def cell_tags(self, field):
        assert field == "u"
        return self._tags

    def nominal_parameters(self):
        return {"rate": 0.4}

    def initial_state(self):
        self._u.x.array[:] = 0
        return 0.0, StateWithAlgebraicFields(
            {"stretch": np.array([0.0])}, self.algebraic_fields()
        )

    def propagate(self, t0, t1, state, parameters):
        rate = parameters.get("rate", self.nominal_parameters()["rate"])
        stretch = state["stretch"][0] + rate * (t1 - t0)
        self._u.interpolate(
            lambda x: np.vstack((stretch * x[0], np.zeros_like(x[0]), np.zeros_like(x[0])))
        )
        return StateWithAlgebraicFields(
            {"stretch": np.array([stretch])}, self.algebraic_fields()
        )


def test_volume_synthesis_innovation_and_estimation(shared_tmp_path):
    """Recover an expansion rate from scalar volumes, including an outer-pass resume."""
    times = np.array([0.1, 0.2, 0.3])
    truth, prior, prior_stddev, noise = 0.4, 0.2, 0.1, 1e-4
    study = StudyOptions(
        output={"path": str(shared_tmp_path / "results")},
        forward_solver={"factory": f"{__name__}:ExpandingCube"},
        parameters={
            "reparameterization": "additive",
            "priors": {"rate": {"mean": prior, "stddev": prior_stddev}},
        },
        measurements={
            "volume": {
                "fields": ["u"],
                "times": times.tolist(),
                "data": {"type": "numpy", "path": str(shared_tmp_path / "volume.npz")},
                "noise": {"stddev": noise},
                "spatial_sampling": {"type": "fenicsx.volume", "tag": 1},
                "model": {"type": "difference"},
            }
        },
        synthesis={"noise": {"volume": {"stddev": 0}}},
        estimation={"iterations": 1},
    )
    # Exercise the actual study-file options, not only direct sampler construction.
    path = shared_tmp_path / "study.yaml"
    if COMM.rank == 0:
        dump_study(study, path)
    COMM.barrier()
    study = load_study(path)
    synthesize(study)
    COMM.barrier()
    with np.load(shared_tmp_path / "volume.npz") as data:
        np.testing.assert_allclose(data["times"], times)
        measured = data["values"].copy()
    assert measured.shape == (len(times), 1)
    np.testing.assert_allclose(measured[:, 0], 0.5 * (1 + truth * times), atol=1e-12)

    # The existing difference model must compare volumes with measured-minus-predicted sign.
    solver = ExpandingCube()
    operator = build_observation_operator("volume", study.measurements["volume"], solver)
    t0, initial = solver.initial_state()
    for rate in [prior, 0.6]:
        state = solver.propagate(t0, times[-1], initial, {"rate": rate})
        assert "u" not in state
        predicted = operator(state)
        observed = measured[-1, operator.global_indices]
        innovation = operator.model.innovation(predicted, observed)
        expected = np.array([0.5 * times[-1] * (truth - rate)])
        np.testing.assert_allclose(innovation, expected[operator.global_indices], atol=1e-12)

    # For this linear observation, the scalar Gaussian update has a closed-form mean.
    contraction = noise**2 / (noise**2 + prior_stddev**2 * np.sum((0.5 * times) ** 2))
    first = estimate(study)
    np.testing.assert_allclose(first["rate"], truth + (prior - truth) * contraction, atol=1e-10)
    COMM.barrier()  # rank zero must finish writing before the next call reads the history
    continued = replace(study, estimation=replace(study.estimation, iterations=2))
    final = estimate(continued, resume=True)
    np.testing.assert_allclose(
        final["rate"], truth + (prior - truth) * contraction**2, atol=1e-10
    )
    COMM.barrier()
    with np.load(shared_tmp_path / "results" / "estimation" / "history.npz") as history:
        assert len(history["time"]) == 2 * (1 + len(times))
