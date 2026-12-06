"""Tagged volumes through YAML options and the observation operator, also under MPI."""

import pytest

pytest.importorskip("dolfinx")

from mpi4py import MPI

import numpy as np
from dolfinx import fem, mesh

from kipe.measurements.operator import build_observation_operator
from kipe.options import MeasurementOptions, StudyFileError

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

    with pytest.raises(StudyFileError, match="needs a cell_tags method"):
        build_observation_operator("volume", _options(1), WithoutCellTags())
