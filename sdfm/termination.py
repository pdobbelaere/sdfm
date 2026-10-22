from collections.abc import Callable

import ase
import ase.geometry
import numpy as np

from sdfm.template import AtomsTemplate

BOND_CUTOFF = 4  # TODO: arbitrary


class Termination:
    """Base class for termination functionality"""

    def __call__(self, pos: np.ndarray, vecs: np.ndarray) -> ase.Atoms:
        raise NotImplementedError


class CompoundTermination(Termination):
    """Combine multiple Termination classes for different atom types"""

    def __init__(self, func: Callable, mode: str = "neighbours", **terminations):
        assert len(terminations)
        assert mode == "neighbours"
        self.mode = mode
        self.func = func
        self.terminations = terminations

    def __call__(self, template: AtomsTemplate, broken_bonds: np.ndarray) -> ase.Atoms:
        # determine which dangling bonds need which termination
        if self.mode == "neighbours":
            types = self._mark_by_neighbours(template, broken_bonds[:, 0])
        assert all(t in self.terminations for t in types)

        pos, vecs = compute_vectors(template.atoms, broken_bonds)

        # apply the different termination schemes
        atoms = ase.Atoms()
        for t in set(types):
            mask = [t2 == t for t2 in types]
            termination = self.terminations[t]
            atoms += termination(pos[mask], vecs[mask])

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

    def __call__(self, pos: np.ndarray, vecs: np.ndarray) -> ase.Atoms:
        pos_new = pos + self.bond_length * vecs
        return ase.Atoms(numbers=np.zeros(pos_new.shape[0]), positions=pos_new)


class HydrogenTermination(Termination):
    """Saturate dangling bonds with simple hydrogen atoms"""

    def __init__(self, bond_length: float = 1.0, bond_std=5e-3):
        self.bond_length = bond_length
        self.bond_std = bond_std

    def __call__(self, pos: np.ndarray, vecs: np.ndarray) -> ase.Atoms:
        rng = np.random.default_rng()
        lengths = self.bond_length * (
            1 + rng.normal(scale=self.bond_std, size=vecs.shape[0])
        )
        pos_new = pos + lengths[:, None] * vecs
        return ase.Atoms(numbers=np.ones(pos_new.shape[0]), positions=pos_new)


def make_termination(
    template: AtomsTemplate, termination: Termination, broken_bonds: np.ndarray
) -> ase.Atoms:
    """"""
    if isinstance(termination, CompoundTermination):
        return termination(template, broken_bonds)

    pos, vecs = compute_vectors(template.atoms, broken_bonds)
    return termination(pos, vecs)


def compute_vectors(
    atoms: ase.Atoms, broken_bonds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find the outward termination vectors"""
    # TODO: this fails when clusters become large compared to the cell and things connect too much
    pos = atoms.positions[broken_bonds]
    bond_vecs, bond_dists = ase.geometry.find_mic(
        pos[:, 1] - pos[:, 0], cell=atoms.cell, pbc=atoms.pbc
    )
    assert not np.any(
        bond_dists > BOND_CUTOFF
    ), f"Found bond distance larger than {BOND_CUTOFF} angstroms.."

    return pos[:, 0], bond_vecs / bond_dists[:, None]
