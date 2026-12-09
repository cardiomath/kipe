"""Volume of a tagged three-dimensional region after displacement."""

from collections.abc import Mapping

from mpi4py import MPI

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.mesh import MeshTags

from kipe._types import NDArray_f64
from kipe.fenicsx.sampling.common import observed_cell_tags, observed_function_space
from kipe.forward_solver import ForwardSolver
from kipe.options import StudyFileError, VolumeSamplingOptions
from kipe.sampling import SpatialSampler


class VolumeSampler(SpatialSampler):
    """Integrate the deformation Jacobian over cells with a given tag.

    The region must be meshed with three-dimensional cells. The displacement is
    relative to the reference mesh, which must remain unchanged. The deformation
    must preserve orientation: inverted cells do not represent a valid volume.
    The result has the cube of the mesh's coordinate units.

    Args:
        field: name of the displacement field
        source: displacement function space on the reference mesh
        cell_tags: cell tags on the same mesh and MPI partition
        tag: tag of the region whose deformed volume is sampled
        comm: communicator of the run, congruent with the mesh communicator

    Raises:
        StudyFileError: if the mesh or displacement is not three-dimensional,
            the tags belong to another mesh or entity dimension, the tag is
            absent, or the communicator does not match the mesh
    """

    def __init__(
        self,
        field: str,
        source: fem.FunctionSpace,
        cell_tags: MeshTags,
        tag: int,
        comm: MPI.Comm = MPI.COMM_WORLD,
    ) -> None:
        mesh = source.mesh
        if MPI.Comm.Compare(comm, mesh.comm) not in (MPI.IDENT, MPI.CONGRUENT):
            raise StudyFileError("fenicsx.volume: communicator must match the mesh")
        if mesh.topology.dim != 3 or mesh.geometry.dim != 3:
            raise StudyFileError("fenicsx.volume needs a three-dimensional volume mesh")
        if source.value_shape != (3,):
            raise StudyFileError("fenicsx.volume needs a displacement vector with 3 components")
        if cell_tags.dim != mesh.topology.dim:
            raise StudyFileError("fenicsx.volume needs cell tags")
        if cell_tags.topology is not mesh.topology._cpp_object:
            raise StudyFileError("fenicsx.volume: cell tags are not on the mesh of the field")

        # Check owned cells globally: a region need not be present on every rank.
        n_owned_cells = mesh.topology.index_map(mesh.topology.dim).size_local
        cells = cell_tags.find(tag)
        count = comm.allreduce(int(np.count_nonzero(cells < n_owned_cells)), op=MPI.SUM)
        if count == 0:
            raise StudyFileError(f"fenicsx.volume: tag {tag} was not found")

        self._field = field
        self._comm = comm
        self._displacement = fem.Function(source)
        self._n_owned = source.dofmap.index_map.size_local * source.dofmap.index_map_bs

        # Assemble on the reference region: det(I + grad(u)) maps its volume
        # element to the deformed configuration. The form is reused at each sample.
        dx = ufl.Measure("dx", domain=mesh, subdomain_data=cell_tags)
        jacobian = ufl.det(ufl.Identity(3) + ufl.grad(self._displacement))
        self._volume_form = fem.form(jacobian * dx(tag))

        # All ranks assemble their contribution; only rank zero owns the scalar.
        self.size = 1
        self.global_indices = np.arange(1 if comm.rank == 0 else 0, dtype=np.int64)

    def sample(self, fields: Mapping[str, NDArray_f64]) -> NDArray_f64:
        """Return the deformed volume on rank zero and an empty array elsewhere.

        Args:
            fields: displacement values in the function space's owned DOF order

        Returns:
            this rank's entries of the sampled volume, as a new array
        """
        self._displacement.x.array[: self._n_owned] = fields[self._field]
        self._displacement.x.scatter_forward()
        local_volume = fem.assemble_scalar(self._volume_form)
        volume = self._comm.reduce(local_volume, op=MPI.SUM, root=0)
        return np.array([volume], dtype=np.float64) if self._comm.rank == 0 else np.empty(0)


def build_volume_sampler(
    options: VolumeSamplingOptions,
    fields: list[str],
    solver: ForwardSolver,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> VolumeSampler:
    """Construct the volume sampler from study options and solver capabilities.

    Args:
        options: spatial sampling options selecting a cell tag
        fields: names of the observed fields; exactly one displacement field
        solver: solver providing ``function_space(field)`` and ``cell_tags(field)``
        comm: communicator of the run

    Returns:
        the volume sampler

    Raises:
        StudyFileError: if the solver lacks the required capabilities or the
            selected field, mesh or cell tags are incompatible
    """
    kind = "fenicsx.volume"
    field, source = observed_function_space(kind, fields, solver)
    cell_tags = observed_cell_tags(kind, field, solver)
    return VolumeSampler(field, source, cell_tags, options.tag, comm)
