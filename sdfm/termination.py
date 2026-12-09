from collections.abc import Callable
from dataclasses import dataclass

import ase
import ase.geometry
import numpy as np

from sdfm.template import AtomsTemplate
from sdfm.utils import BOND_CUTOFF


class Termination:
    """Base class for termination functionality"""

    def __call__(self, bonds: DanglingBonds) -> ase.Atoms:
        raise NotImplementedError


class CompoundTermination(Termination):
    """Combine multiple Termination classes for different atom types"""

    def __init__(self, func: Callable, mode: str = "neighbours", **terminations):
        assert len(terminations)
        assert mode == "neighbours"
        self.mode = mode
        self.func = func
        self.terminations = terminations

    def __call__(self, template: AtomsTemplate, bonds: DanglingBonds) -> ase.Atoms:
        # determine which dangling bonds need which termination
        if self.mode == "neighbours":
            types = self._mark_by_neighbours(template, bonds.labels)
        assert all(t in self.terminations for t in types)

        # apply the different termination schemes
        atoms = ase.Atoms()
        for t in set(types):
            mask = [t2 == t for t2 in types]
            termination = self.terminations[t]
            atoms += termination(bonds.pos[mask], bonds.vecs[mask])

        return atoms

    def _mark_by_neighbours(
        self, template: AtomsTemplate, ids: np.ndarray
    ) -> list[str]:
        """Assign atom-type based on some condition evaluated on its neighbour identities"""
        graph = template.graph
        types = []
        for i in ids:
            label = template.labels[i]
            numbers_neighbour = [
                graph.nodes[nbr]["number"] for nbr in graph.neighbors(label)
            ]
            atom_type = self.func(numbers_neighbour)
            types.append(atom_type)
        return types


class DummyTermination(Termination):
    """Terminate with dummy atoms for testing"""

    def __init__(self, bond_length: float = 1.5):
        self.bond_length = bond_length

    def __call__(self, bonds: DanglingBonds) -> ase.Atoms:
        pos_new = bonds.pos + self.bond_length * bonds.vecs
        return ase.Atoms(numbers=np.zeros(pos_new.shape[0]), positions=pos_new)


class HydrogenTermination(Termination):
    """Saturate dangling bonds with simple hydrogen atoms"""

    def __init__(self, bond_length: float = 1.0, bond_std=5e-3):
        self.bond_length = bond_length
        self.bond_std = bond_std

    def __call__(self, bonds: DanglingBonds) -> ase.Atoms:
        rng = np.random.default_rng()
        lengths = self.bond_length * (
            1 + rng.normal(scale=self.bond_std, size=bonds.vecs.shape[0])
        )
        pos_new = bonds.pos + lengths[:, None] * bonds.vecs
        return ase.Atoms(numbers=np.ones(pos_new.shape[0]), positions=pos_new)


@dataclass(frozen=True)
class DanglingBonds:
    """"""

    labels: np.ndarray
    pos: np.ndarray
    vecs: np.ndarray


def make_termination(
    template: AtomsTemplate,
    termination: Termination,
    dangling_bonds: DanglingBonds,
) -> ase.Atoms:
    """"""
    if isinstance(termination, CompoundTermination):
        return termination(template, dangling_bonds)

    return termination(dangling_bonds)


def compute_vectors(pos: np.ndarray, cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    """Find the outward termination vectors"""
    # TODO: this fails when clusters become large compared to the cell and things connect too much
    bond_vecs, bond_dists = ase.geometry.find_mic(
        pos[:, 1] - pos[:, 0], cell=cell, pbc=pbc
    )
    assert not np.any(
        bond_dists > BOND_CUTOFF
    ), f"Found bond distance larger than {BOND_CUTOFF} angstroms.."

    return bond_vecs / bond_dists[:, None]
