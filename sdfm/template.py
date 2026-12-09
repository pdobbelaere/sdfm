import warnings
from typing import Iterable, Self
from collections.abc import Callable

import ase
import ase.geometry
import numpy as np
import networkx as nx
from networkx.algorithms.isomorphism import vf2pp_is_isomorphic

from sdfm.utils import sort_objects, BOND_CUTOFF


def find_aromatic_rings(graph: nx.Graph) -> list[nx.Graph]:
    """"""
    # cyclical graphs of 6 carbons
    graph_carbon = graph.subgraph(
        [l for (l, n) in graph.nodes.data("number") if n == 6]
    )
    cycles = list(nx.simple_cycles(graph_carbon, length_bound=6))
    rings = [graph.subgraph(c) for c in cycles if len(c) == 6]

    # isomorphic to aromatic ring       TODO: required?
    ring_template = nx.Graph()
    ring_template.add_nodes_from([(i, {"number": 6}) for i in range(6)])
    ring_template.add_edges_from([(i, (i + 1) % 6) for i in range(6)])
    return [r for r in rings if vf2pp_is_isomorphic(r, ring_template)]


def make_molecular_graph(atoms: ase.Atoms) -> nx.Graph:
    """"""
    from ase.neighborlist import build_neighbor_list, NewPrimitiveNeighborList

    # find bonds -- this is still quite suboptimal -- move to faster neighbourlists if necessary
    nbl = build_neighbor_list(
        atoms, self_interaction=False, primitive=NewPrimitiveNeighborList
    )
    bonds = np.stack(nbl.get_connectivity_matrix().nonzero()).T

    graph = nx.Graph()
    graph.add_nodes_from(
        [(idx, {"number": number}) for idx, number in enumerate(atoms.numbers)]
    )
    graph.add_edges_from(bonds)

    return graph


def default_partitioning(graph: nx.Graph) -> None:
    """The default deconstruction into building blocks for UiO-66"""

    # do not break rings, do break connections to rings
    aromatic_rings = find_aromatic_rings(graph)
    for ring in aromatic_rings:
        [graph.edges[e].update({"breakable": False, "order": 1.5}) for e in ring.edges]
        [graph.nodes[n].update({"aromatic": True}) for n in ring.nodes]
        for e in nx.edge_boundary(graph, ring):
            # TODO: why set defaults?
            graph.edges[e].setdefault("breakable", True)
            graph.edges[e].setdefault("order", 1)

    # hydrogen-carbon bonds are always breakable
    for e1, e2, d in graph.edges.data():
        n1 = graph.nodes[e1]["number"]
        n2 = graph.nodes[e2]["number"]
        if (n1, n2) in [(1, 6), (6, 1)]:
            e = (e1, e2)
            graph.edges[e].setdefault("breakable", True)
            graph.edges[e].setdefault("order", 1)


def components_from_graph(graph: nx.Graph) -> list[set[int]]:
    """"""
    bonds_to_break = [e[:2] for e in graph.edges.data("breakable") if e[-1]]
    (graph := graph.copy()).remove_edges_from(bonds_to_break)
    return [{int(i) for i in labels} for labels in nx.connected_components(graph)]


def coarse_grain_graph(
    graph: nx.Graph, blocks: list["BuildingBlock"]
) -> tuple[nx.Graph, dict[int, "BuildingBlock"]]:
    """Make a coarse-grained representation of a graph using provided blocks as new nodes,
    connecting blocks that share a graph edge."""
    blocks_dict = {i: b for i, b in enumerate(sorted(blocks, key=len, reverse=True))}
    label_to_block_idx = {l: i for i, b in blocks_dict.items() for l in b.labels}
    edges_cg = [
        (i, label_to_block_idx[l])
        for i, b in blocks_dict.items()
        for l in nx.node_boundary(graph, b.labels)
    ]
    graph = nx.Graph(edges_cg)
    graph.add_nodes_from(blocks_dict.keys())  # include unconnected blocks
    return graph, blocks_dict


class AtomsTemplate:
    """Container for a molecular system template"""

    graph: nx.Graph
    labels: np.ndarray
    topology: nx.Graph | None
    blocks: dict[int, "BuildingBlock"] | None

    def __init__(self, atoms: ase.Atoms, graph: nx.Graph):
        """"""
        self.atoms, self.graph = atoms, graph
        self.topology = self.blocks = None

    @classmethod
    def from_atoms(
        cls, atoms: ase.Atoms, partitioning: Callable = default_partitioning
    ) -> Self:
        """"""
        atoms = atoms.copy()
        atoms.arrays["labels"] = np.arange(len(atoms))
        graph = make_molecular_graph(atoms)
        partitioning(graph)
        template = cls(atoms, graph)
        template._initialise()
        return template

    def _initialise(self) -> None:
        """Partition template into blocks"""
        if self.topology is not None:
            return

        block_labels = components_from_graph(self.graph)
        blocks = [BuildingBlock.from_init(self, l) for l in block_labels]
        self.topology, self.blocks = coarse_grain_graph(self.graph, blocks)
        self._check_sanity()

    def merge_blocks(self, min_size: int) -> None:
        """Combine blocks until all have a minimal size"""
        current_size = min(len(b) for b in self.blocks.values())
        eligible = {
            l: b
            for l, b in self.blocks.items()
            if len(b) == current_size and b.connections
        }
        while len(self.blocks) > 1 and current_size < min_size:
            for label, block in eligible.items():

                # skip eligible blocks at this size that have been merged already
                if len(block) != current_size:
                    continue

                # merge block with smallest neighbour
                neighbours = nx.node_boundary(self.topology, [label])
                chosen = sorted(neighbours, key=lambda l: len(self.blocks[l]))[0]
                recombined_edges = self.blocks[chosen].merge(block)

                # merge node 'label' into 'chosen' and update graph
                nx.contracted_nodes(
                    self.topology, chosen, label, self_loops=False, copy=False
                )
                for e in recombined_edges:
                    self.graph.edges[e]["breakable"] = False
                self.blocks.pop(label)

            # find new set of smallest blocks to merge
            current_size = min(len(b) for b in self.blocks.values())
            eligible = {
                l: b
                for l, b in self.blocks.items()
                if len(b) == current_size and b.connections
            }

        for block in self.blocks.values():
            block.mic()  # make sure new blocks do not cross periodic boundaries
        self._check_sanity()

    def make_supercell(self, x: int, y: int, z: int) -> "AtomsTemplate":
        """"""
        # make supercell and map new to old atoms
        atoms_new = self.atoms.repeat((x, y, z))
        multi = int(len(atoms_new) / len(self.atoms))
        labels = atoms_new.arrays.pop("labels")
        atoms_new.arrays["labels"] = labels_new = self._make_node_labels(len(atoms_new))
        map_labels = sort_objects(labels_new, filter_keys=labels)

        nodes_new = []
        for k, v in map_labels.items():
            kwargs = self.graph.nodes[k]
            nodes_new += [(i, kwargs) for i in v]

        edges_new = []
        for e in self.graph.edges:
            kwargs = self.graph.edges[e]
            edge_pos = self.atoms.positions[list(e)]
            edge_across_pbc = (
                np.square(edge_pos[0] - edge_pos[1]).sum() > BOND_CUTOFF**2
            )

            edge_nodes_1, edge_nodes_2 = map_labels[e[0]], map_labels[e[1]]
            if not edge_across_pbc:
                # no reordering, simply keep bond indices for periodic copies
                edges_new += [
                    (edge_nodes_1[_], edge_nodes_2[_], kwargs) for _ in range(multi)
                ]
            else:
                # reordering, find out which atoms are connected
                edge_pos = atoms_new.positions[[edge_nodes_1, edge_nodes_2]]
                edge_vecs = edge_pos[0, :, None] - edge_pos[1, None, :]

                # find non-pbc bonds
                edge_mask = np.linalg.norm(edge_vecs, axis=-1) < BOND_CUTOFF
                edges_new += [
                    (edge_nodes_1[i], edge_nodes_2[j], kwargs)
                    for (i, j) in np.argwhere(edge_mask)
                ]

                # find remaining pbc bonds
                # slow because 'general_find_mic' wants to test all 27 first periodic neighbours
                edge_mask_pbc = (
                    ~edge_mask.any(axis=1)[:, None] * ~edge_mask.any(axis=0)[None]
                )
                edge_vecs_pbc = edge_vecs[edge_mask_pbc]
                edge_ids_pbc = np.argwhere(edge_mask_pbc)
                _, edge_norms_pbc = ase.geometry.find_mic(
                    edge_vecs_pbc, cell=atoms_new.cell, pbc=atoms_new.pbc
                )
                edge_ids = edge_ids_pbc[edge_norms_pbc < BOND_CUTOFF]
                edges_new += [
                    (edge_nodes_1[i], edge_nodes_2[j], kwargs) for (i, j) in edge_ids
                ]

        graph = nx.Graph()
        graph.add_nodes_from(nodes_new)
        graph.add_edges_from(edges_new)

        # verify new bond graph
        pos = atoms_new.positions[graph.edges]
        _, norm = ase.geometry.find_mic(
            pos[:, 0] - pos[:, 1], cell=atoms_new.cell, pbc=atoms_new.pbc
        )
        assert (
            len(self.graph) * multi == len(graph)
            and len(self.graph.edges) * multi == len(graph.edges)
            and np.all(norm < BOND_CUTOFF)
        )

        template = self.__class__(atoms=atoms_new, graph=graph)

        # create new blocks
        blocks = []
        for block in self.blocks.values():
            old_labels = block.labels
            old_boundary = block.boundary
            for i in range(multi):
                new_labels = [map_labels[l][i] for l in old_labels]
                new_boundary = {map_labels[l][i] for l in old_boundary}
                blocks.append(BuildingBlock(template, new_labels, new_boundary))

        template.topology, template.blocks = coarse_grain_graph(self.graph, blocks)
        template._initialise()
        return template

    def labels_to_ids(self, labels: Iterable[int]) -> list[int]:
        return list(labels)

    @staticmethod
    def _make_node_labels(size: int, start: int = 0) -> np.ndarray:
        return np.arange(size) + start

    def _check_sanity(self) -> None:
        """"""
        # TODO: bond length check?
        labels = self.labels
        block_labels = sum([b.labels for b in self.blocks.values()], [])
        assert (
            self.topology is not None
            and self.blocks is not None
            and len(self.graph) == len(self.atoms)
            and len(labels) == len(block_labels)
            and len(labels) == len(set(labels))
            and len(block_labels) == len(set(block_labels))
        ), "What in tarnation"

    def __len__(self) -> int:
        return self.atoms.__len__()

    def __str__(self) -> str:
        return (
            f"AtomsTemplate(atoms: {self.__len__()}, bonds: {self.graph.number_of_edges()}, "
            f"blocks: {len(self.blocks)}, connections: {self.topology.number_of_edges()})"
        )

    @property
    def bonds(self) -> list[tuple[int, int]]:
        """All bonds in graph"""
        return list(self.graph.edges)

    @property
    def breakable_bonds(self) -> list[tuple[int, int]]:
        """All bonds in graph that can be broken"""
        bonds = [b[:2] for b in self.graph.edges(data="breakable") if b[-1]]
        return [(int(b[0]), int(b[1])) for b in bonds]

    @property
    def connections(self) -> list[tuple[int, int]]:
        """All bonds in CG graph, i.e., every connection between building blocks"""
        return list(self.topology.edges)

    @property
    def pos(self) -> np.ndarray:
        return self.atoms.positions

    @property
    def cell(self) -> np.ndarray:
        return self.atoms.cell.array

    @property
    def pbc(self) -> np.ndarray:
        return self.atoms.pbc

    @property
    def labels(self) -> np.ndarray:
        return self.atoms.arrays["labels"]


class BuildingBlock:
    """Unbreakable group of atoms within an AtomsTemplate"""

    # TODO: storing functionality -> reinit with dummy template?
    def __init__(
        self, template: AtomsTemplate, labels: Iterable[int], boundary: set[int]
    ):
        self.template, self.labels = template, sorted(labels)
        self.graph = template.graph.subgraph(labels)
        self.boundary = boundary

    @classmethod
    def from_init(cls, template: AtomsTemplate, labels: Iterable[int]):
        external_boundary = nx.node_boundary(template.graph, labels)
        boundary = nx.node_boundary(template.graph, external_boundary).intersection(
            labels
        )
        block = cls(template, labels, boundary)
        block.mic()
        return block

    def mic(self) -> None:
        """Shift atoms of this building block to eliminate periodic boundary crossings"""
        center = (cell := self.parent.cell).scaled_positions((pos := self.positions)[0])
        self.set_positions(ase.geometry.wrap_positions(pos, cell, center=center))

    def move_to(self, pos: np.ndarray) -> None:
        """"""
        self.set_positions(self.positions + pos - self.pos)

    def merge(self, other: "BuildingBlock") -> list[tuple[int, int]]:
        """Merge blocks and return bonds that were recombined"""
        # TODO: more sanity checks?
        if not isinstance(other, BuildingBlock) or not (
            self.template is other.template
        ):
            msg = "You can only combine blocks within a single template.."
            raise AssertionError(msg)

        labels = sorted(self.labels + other.labels)
        graph = nx.compose(self.graph, other.graph)
        boundary = self.boundary | other.boundary

        # handle bonds between both blocks
        connections = self.connections.union(other.connections)
        new_bonds = [b for b in connections if b[::-1] in connections]
        if not new_bonds:
            msg = "Combining two blocks that do not share any bonds.."
            print(msg)  # TODO: warning?
        graph.add_edges_from(new_bonds)
        for bond in new_bonds:
            boundary.difference_update(bond)

        self.labels, self.graph, self.boundary = labels, graph, boundary
        return new_bonds

    def get_atoms(self) -> ase.Atoms:
        at = self.parent[self.ids]
        at.pbc = False
        return at

    def set_positions(self, pos: np.ndarray) -> None:
        self.parent.positions[self.ids] = pos

    @property
    def ids(self):
        return self.template.labels_to_ids(self.labels)

    @property
    def connections(self) -> set[tuple[int, int]]:
        edges = list(nx.edge_boundary(self.template.graph, self.labels))
        return set((int(i), int(j)) for i, j in edges)

    @property
    def parent(self):
        return self.template.atoms

    @property
    def bonds(self) -> list[tuple[int, int]]:
        return list(self.graph.edges)

    @property
    def pos(self) -> np.ndarray:
        return self.positions.mean(axis=0)

    @property
    def positions(self) -> np.ndarray:
        return self.parent.positions[self.ids]

    @property
    def formula(self) -> dict:
        warnings.warn("Calling `.formula` is quite expensive")
        return self.parent.symbols[self.ids].formula

    @property
    def numbers(self) -> np.ndarray:
        return self.parent.numbers[self.ids]

    @property
    def num_connections(self) -> int:
        return len(self.connections)

    def __len__(self) -> int:
        return len(self.labels)

    def __str__(self):
        return f"BuildingBlock({self.formula}, pos: {[round(_, 2) for _ in self.pos]}, connections: {self.connections})"


# def is_matching_template(template: AtomsTemplate, atoms: ase.Atoms) -> bool:
#     """TODO: not foolproof"""
#     if (
#         len(atoms) != len(template)
#         or not (atoms.numbers == template.atoms.numbers).all()
#         or not (atoms.pbc == template.pbc).all()
#     ):
#         return False
#
#     bond_labels = template.bonds
#     bond_indices = [template.labels_to_ids(bond) for bond in bond_labels]
#     bond_pos = atoms.positions[bond_indices]
#     _, bond_dists = ase.geometry.find_mic(
#         bond_pos[:, 0] - bond_pos[:, 1], atoms.cell, atoms.pbc
#     )
#     return (bond_dists <= BOND_CUTOFF).all()
