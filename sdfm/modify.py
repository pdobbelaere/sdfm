import pickle
from dataclasses import dataclass, field
from typing import Iterable, Self, Optional
from collections.abc import Sequence
from enum import StrEnum

import ase
import numpy as np
import networkx as nx

from sdfm.template import AtomsTemplate, BuildingBlock
from sdfm.termination import (
    make_termination,
    Termination,
    DummyTermination,
    DanglingBonds,
    compute_vectors,
)
from sdfm.utils import compute_inertia, match_point_clouds


class Status(StrEnum):
    INTACT = "intact"
    DANGLING = "dangling"
    MISSING = "missing"


@dataclass
class TopologyEdge:
    """An atomic bond between two blocks, fixed in space"""

    blocks: tuple[int, int]
    positions: np.ndarray
    label1: int | None
    label2: int | None

    def wipe(self, block_label: int) -> None:
        if block_label == self.blocks[0]:
            self.label1 = None
        else:
            self.label2 = None

    def get_pos(self, block_label: int) -> np.ndarray:
        p = self.positions
        return p[0] if block_label == self.blocks[0] else p[1]

    def store(self, block_label: int, atom_label: int) -> None:
        if block_label == self.blocks[0]:
            self.label1 = atom_label
        else:
            self.label2 = atom_label

    @property
    def status(self) -> Status:
        vacant = (self.label1 is None) + (self.label2 is None)
        mapping = {2: Status.MISSING, 1: Status.DANGLING, 0: Status.INTACT}
        return mapping[vacant]


class ExtendedAtomsTemplate(AtomsTemplate):
    """Additional functionality for structure manipulation"""

    _label_to_idx_map: dict[int, int]  # converts labels back to indices

    def __init__(self, atoms: ase.Atoms, graph: nx.Graph):
        super().__init__(atoms, graph)
        self._label_to_idx_map = {
            l: idx for idx, l in enumerate(atoms.arrays["labels"])
        }

    def _initialise(self) -> None:
        """Create the static network of topology edges"""
        super()._initialise()
        for u, v, data in self.topology.edges(data=True):
            data["atomic_edges"] = []

        label_to_block = {l: i for i, b in self.blocks.items() for l in b.labels}
        for atom_edge in self.breakable_bonds:
            block_edge = tuple(label_to_block[l] for l in atom_edge)
            atom_pos = self.pos[self.labels_to_ids(atom_edge)]
            edge = TopologyEdge(block_edge, atom_pos, *atom_edge)
            self.topology.edges[block_edge]["atomic_edges"].append(edge)
        return

    def merge_blocks(self, min_size: int) -> None:
        super().merge_blocks(min_size)
        self._initialise()

    def _get_block_edges(self, block_label: int) -> list[TopologyEdge]:
        """"""
        edgeview = self.topology.edges(block_label, data=True)
        return [e for u, v, data in edgeview for e in data["atomic_edges"]]

    def get_atoms(
        self, termination: Termination | None = DummyTermination(), wrap: bool = True
    ) -> ase.Atoms:
        """Return parts of this template, for visualisation purposes and such"""
        atoms = self.atoms.copy()
        if termination is not None:
            atoms += make_termination(self, termination, self._get_dangling_bonds())
        if wrap:
            atoms.wrap()
        return atoms

    def labels_to_ids(self, labels: Iterable[int]) -> list[int]:
        return [self._label_to_idx_map[l] for l in labels]

    def copy(self) -> Self:
        return pickle.loads(pickle.dumps(self))  # much faster than deepcopy

    def remove_blocks(self, *block_labels: int) -> None:
        """"""
        labels = []
        for l in block_labels:
            assert l in self.blocks, f"There is no BuildingBlock with label {l}"
            block = self.blocks.pop(l)
            labels.extend(block.labels)
            for edge in self._get_block_edges(l):
                edge.wipe(l)

        atom_ids = self.labels_to_ids(labels)
        del self.atoms[atom_ids]
        self.graph.remove_nodes_from(labels)
        self._label_to_idx_map = {l: i for i, l in enumerate(self.labels)}
        self._check_sanity()

    def insert_blocks(self, block: "StandaloneBuildingBlock", *block_labels: int):
        """"""
        assert all(l not in self.blocks for l in block_labels)
        for label in block_labels:
            self._insert_block(block, label)
        self._check_sanity()

    def _insert_block(self, block: "StandaloneBuildingBlock", label: int) -> None:
        """"""
        # place new block at node position
        edges = self._get_block_edges(label)
        atoms, edge_map = block.align_atoms(label, edges)

        # give everything unused labels
        labels = self._make_node_labels(
            size=len(atoms), start=self.labels.max() + 1
        ).tolist()
        label_map = {l_old: l_new for l_old, l_new in zip(block.labels, labels)}
        graph = nx.relabel_nodes(block.graph, label_map)
        atoms.set_array("labels", np.array([label_map[l] for l in block.labels]))
        boundary = {label_map[l] for l in block.boundary}
        edge_map = {label_map[l]: edge for l, edge in edge_map.items()}

        # embed into template
        self.graph = nx.compose(self.graph, graph)
        self._label_to_idx_map |= {
            label: idx + len(self) for idx, label in enumerate(atoms.arrays["labels"])
        }
        self.atoms += atoms
        for atom_label, edge in edge_map.items():
            edge.store(label, atom_label)
            if edge.status == Status.INTACT:
                self.graph.add_edge(edge.label1, edge.label2)

        self.blocks[label] = BuildingBlock(self, labels, boundary)

    def rotate_blocks(self, angle: float, *block_labels: int) -> None:
        """"""
        blocks = [self.blocks[l] for l in block_labels]
        assert all(len(b.boundary) == 2 for b in blocks)
        for block in blocks:
            boundary_ids = self.labels_to_ids(block.boundary)
            pos = self.pos[boundary_ids]
            dummy = ase.Atoms(numbers=[0] * len(block), positions=block.positions)
            dummy.rotate(angle, pos[1] - pos[0], center=pos[0])
            block.set_positions(dummy.positions)
        return

    def _get_dangling_bonds(self) -> DanglingBonds:
        dangling = []
        for u, v, data in self.topology.edges(data=True):
            for e in data["atomic_edges"]:
                if e.status == Status.DANGLING:
                    dangling.append(e)

        labels = np.zeros(len(dangling))
        positions = np.zeros(shape=(len(dangling), 2, 3))
        for i, edge in enumerate(dangling):
            if edge.label1 is None:
                l, p = edge.label2, edge.positions[::-1]
            else:
                l, p = edge.label1, edge.positions
            labels[i] = l
            positions[i] = p
        vecs = compute_vectors(positions, self.cell, self.pbc)

        return DanglingBonds(labels, positions[:, 0], vecs)


class StandaloneBuildingBlock:
    """Unbreakable group of atoms"""

    def __init__(self, atoms: ase.Atoms, graph: nx.Graph, boundary: set[int]):
        self.atoms, self.graph = atoms, graph
        self.atoms.cell = None
        self.boundary = boundary
        self.labels = atoms.arrays.pop("labels")

    @classmethod
    def from_block(cls, block: BuildingBlock) -> Self:
        block.mic()  # do not cross periodic boundaries
        graph, atoms = block.graph.copy(), block.get_atoms()
        return StandaloneBuildingBlock(atoms, graph, block.boundary)

    def align_atoms(
        self, label: int, edges: Sequence[TopologyEdge]
    ) -> tuple[ase.Atoms, dict[int, TopologyEdge]]:
        """Return a copy of atoms, aligned with the given node"""
        assert len(edges) == len(self.boundary)
        if len(edges) == 1:
            return self._align_single(label, edges[0])

        # try to line up boundary positions
        ids = list(self.boundary_ids)
        pts = self.positions[ids]
        target_pts = np.array([edge.get_pos(label) for edge in edges])
        scale_factor = compute_inertia(target_pts) / compute_inertia(pts)
        transform, *_ = match_point_clouds(target_pts, pts * scale_factor)

        # match boundary labels to edges
        new_pts = transform(pts * scale_factor)
        vecs = new_pts[:, None] - target_pts[None, :]
        dists = np.linalg.norm(vecs, axis=-1)
        label_to_edge_map = {}
        for i, j in enumerate(dists.argmin(axis=-1)):
            label = self.labels[ids[i]]
            label_to_edge_map[label] = edges[j]

        atoms = self.atoms.copy()
        atoms.positions = transform(atoms.positions * scale_factor)
        return atoms, label_to_edge_map

    def _align_single(
        self, label: int, edge: TopologyEdge
    ) -> tuple[ase.Atoms, dict[int, TopologyEdge]]:
        """"""
        raise NotImplementedError
        atoms = self.atoms.copy()

        # simply align the termination  TODO: this can put atoms on top of each other
        vec = pts[1] - pts[0]
        target_vec = target_pts[1] - target_pts[0]
        atoms.rotate(vec, target_vec, center=pts[1])
        atoms.positions += target_pts[1] - pts[1]

    @property
    def bonds(self) -> list[tuple[int, int]]:
        return list(self.graph.edges)

    @property
    def pos(self) -> np.ndarray:
        return self.positions.mean(axis=0)

    @property
    def positions(self) -> np.ndarray:
        return self.atoms.positions

    @property
    def formula(self) -> dict:
        return self.atoms.symbols.formula

    @property
    def boundary_ids(self) -> set:
        return {i for i, l in enumerate(self.labels) if l in self.boundary}

    def __len__(self) -> int:
        return len(self.atoms)

    def __str__(self):
        return f"BuildingBlock({self.formula}, pos: {[round(_, 2) for _ in self.pos]}, connections: {len(self.boundary)})"
