import copy
import enum
from typing import Self

import ase.geometry
import ase.symbols
import numpy as np
import networkx as nx

from sdfm.template import AtomsTemplate
from sdfm.utils import compute_distance


class Mode(enum.StrEnum):
    BLOCKS = "blocks"
    ATOMS = "atoms"

    def toggle(self) -> Self:
        return Mode.BLOCKS if self == Mode.ATOMS else Mode.ATOMS


class AtomSelection:
    """"""

    def __init__(self, template: AtomsTemplate, mode: Mode = Mode.BLOCKS):
        self.template = template
        self.blocks = set()
        self.atoms = set()
        self.map_block_to_atoms = {
            l: block.labels for l, block in template.blocks.items()
        }
        self.map_atom_to_block = {
            l: k for k, v in self.map_block_to_atoms.items() for l in v
        }
        self.mode = mode
        self.n_blocks = len(self.template.blocks)
        self.n_atoms = len(self.template)

    def __call__(self, *rules: "SelectionRule", add: bool = True):
        """Add to or remove from selection based on rules. When multiple rules are provided, use their intersection."""
        assert (
            self.is_consistent
        ), "Selection is no longer consistent with template. Reinitialise.."
        assert all(isinstance(rule, SelectionRule) for rule in rules)

        candidates = self.complement if add else self.active
        for rule in rules:
            candidates = rule.select(candidates, self.template, self.mode, self.active)
        if add:
            self.active.update(candidates)
        else:
            self.active.difference_update(candidates)

    def invert(self) -> None:
        """Invert selection."""
        complement = self.complement
        self.reset()
        self.active.update(complement)

    def modify(self, rule: "ModificationRule"):
        """Modify the current selection based on rule."""
        labels = rule.modify(self.template, self.mode, self.active)
        self.active.update(labels)

    def reset(self) -> None:
        self.blocks, self.atoms = set(), set()

    def copy(self) -> Self:
        """"""
        new = copy.copy(self)
        new.reset()
        return new

    def get_atom_labels(self) -> list[int]:
        if self.mode == Mode.ATOMS:
            return list(self.atoms)
        else:
            # atoms follow blocks
            return sum([self.template.blocks[l].labels for l in self.blocks], [])

    def get_atom_mask(self) -> np.ndarray:
        arr = np.zeros(self.n_atoms, dtype=bool)
        ids = self.get_atom_ids()
        arr[ids] = True
        return arr

    def get_atom_ids(self) -> list[int]:
        labels = self.get_atom_labels()
        return self.template.labels_to_ids(labels)

    @property
    def active(self) -> set[int]:
        return self.atoms if self.mode == Mode.ATOMS else self.blocks

    @property
    def complement(self) -> set[int]:
        labels = set(
            self.map_atom_to_block
            if self.mode == Mode.ATOMS
            else self.map_block_to_atoms
        )
        return labels.difference(self.active)

    @property
    def n_selected(self) -> int:
        return len(self.active)

    @property
    def is_consistent(self) -> bool:
        return self.n_atoms == len(self.template) and self.n_blocks == len(
            self.template.blocks
        )

    def toggle_mode(self) -> None:
        """"""
        if self.mode == Mode.ATOMS:
            # select blocks if any atom was in selection
            self.blocks = set(self.map_atom_to_block[i] for i in self.active)
            self.atoms = set()
        else:
            self.atoms = set(self.get_atom_ids())
            self.blocks = set()
        self.mode = self.mode.toggle()

    def __repr__(self):
        n_a, n_b, mode = self.n_atoms, self.n_blocks, self.mode
        return f"Selection(mode={mode}, n_atoms={n_a}, n_blocks={n_b}, selected={self.n_selected})"

    def __str__(self):
        return self.__repr__()


class SelectionRule:
    """Baseclass for rules to select atoms or blocks"""

    def __init__(self, invert: bool = False):
        self.invert = invert

    def select(
        self,
        candidates: set[int],
        template: AtomsTemplate,
        mode: Mode,
        active: set[int],
    ) -> set[int]:
        """Return a set with block or atom indices that fulfill this rule"""
        if mode == Mode.BLOCKS:
            labels = self.select_blocks(candidates, template, active)
        else:
            labels = self.select_atoms(candidates, template, active)
        return (
            candidates.intersection(labels)
            if not self.invert
            else candidates.difference(labels)
        )

    def select_blocks(
        self, candidates: set[int], template: AtomsTemplate, active: set[int]
    ) -> set[int]:
        raise NotImplementedError()

    def select_atoms(
        self, candidates: set[int], template: AtomsTemplate, active: set[int]
    ) -> set[int]:
        raise NotImplementedError()


class SelectByLabel(SelectionRule):
    """Select based on index"""

    def __init__(self, *labels: int, invert: bool = False):
        super().__init__(invert=invert)
        self.labels = set(labels)

    def select_blocks(self, *args) -> set[int]:
        return self.labels

    def select_atoms(self, *args) -> set[int]:
        return self.labels


class SelectByElement(SelectionRule):
    """Select based on a specified element"""

    def __init__(self, element: int | str, invert: bool = False):
        super().__init__(invert=invert)
        self.number = ase.symbols.symbols2numbers([element])[0]

    def select_blocks(
        self, candidates: set[int], template: AtomsTemplate, *args
    ) -> set[int]:
        block_numbers = {l: np.unique(template.blocks[l].numbers) for l in candidates}
        return {l for l, numbers in block_numbers.items() if self.number in numbers}

    def select_atoms(
        self, candidates: set[int], template: AtomsTemplate, *args
    ) -> set[int]:
        ids = template.labels_to_ids(candidates)
        numbers = template.atoms.numbers[ids]
        return {l for l, n in zip(candidates, numbers) if n == self.number}


class SelectBySize(SelectionRule):
    """Select blocks based on size"""

    def __init__(self, size: int, invert: bool = False):
        super().__init__(invert=invert)
        self.n = size

    def select_blocks(
        self, candidates: set[int], template: AtomsTemplate, *args
    ) -> set[int]:
        return {l for l in candidates if len(template.blocks[l]) == self.n}


class SelectByConnectivity(SelectionRule):
    """Select based on the number of graph neighbours"""

    def __init__(self, neighbours: int, invert: bool = False):
        super().__init__(invert=invert)
        self.n = neighbours

    def select_blocks(
        self, candidates: set[int], template: AtomsTemplate, *args
    ) -> set[int]:
        block_connections = {l: template.blocks[l].num_connections for l in candidates}
        return {l for l, n in block_connections.items() if n == self.n}

    def select_atoms(
        self, candidates: set[int], template: AtomsTemplate, *args
    ) -> set[int]:
        return {l for l in candidates if len(template.graph[l]) == self.n}


class SelectByChance(SelectionRule):
    """Select based on random chance"""

    def __init__(self, fraction: float = None, amount: int = None, seed: int = None):
        super().__init__()
        assert (fraction is None) != (amount is None)  # xor
        self.rng, self.p, self.n = np.random.default_rng(seed), fraction, amount

    def select_blocks(self, candidates: set[int], *args) -> set[int]:
        n = self.n or round(self.p * len(candidates))
        return set(self.rng.choice(tuple(candidates), size=n, replace=False))

    def select_atoms(self, candidates: set[int], *args) -> set[int]:
        return self.select_blocks(candidates)


class SelectByAdjacency(SelectionRule):
    """Select neighbours based on graph adjacency"""

    def __init__(self, order: int, invert: bool = False):
        super().__init__(invert=invert)
        self.order = order

    def select_blocks(
        self, candidates: set[int], template: AtomsTemplate, active: set[int]
    ) -> set[int]:
        labels = active.copy()
        for _ in range(self.order):
            labels |= nx.node_boundary(template.topology, labels)
        return candidates.intersection(labels)

    def select_atoms(
        self, candidates: set[int], template: AtomsTemplate, active: set[int]
    ) -> set[int]:
        labels = active.copy()
        for _ in range(self.order):
            labels |= nx.node_boundary(template.graph, labels)
        return candidates.intersection(labels)


# TODO: the rules below feel a bit iffy


class SelectClosest(SelectionRule):
    """Select nodes closest to center of current selection"""

    def __init__(self, amount: int, invert: bool = False):
        super().__init__(invert=invert)
        self.amount = amount

    def select_blocks(
        self, candidates: set[int], template: AtomsTemplate, active: set[int]
    ) -> set[int]:
        # find center
        pos = np.array([template.blocks[l].pos for l in active])
        if pos.shape[0] == 1:
            center = pos
        else:
            pos0 = pos[0]
            vecs, _ = compute_distance(pos0, pos[1:], template.cell)
            center = pos0 - vecs.sum(axis=0) / pos.shape[0]

        labels = list(candidates)
        cpos = np.array([template.blocks[l].pos for l in labels])
        _, dists = compute_distance(center, cpos, template.cell)
        return {labels[i] for i in dists.argsort()[: self.amount]}


class SelectInSphere(SelectionRule):
    """Select nodes based on spatial coordinates"""

    def __init__(
        self, radius: float, center: tuple[float, float, float], invert: bool = False
    ):
        super().__init__(invert=invert)
        self.radius, self.center = radius, center
        assert len(center) == 3

    def select_blocks(
        self, candidates: set[int], template: AtomsTemplate, *args
    ) -> set[int]:
        pos = np.array([b.pos for b in template.blocks.values()])
        return self._select(candidates, pos, template.cell, all(template.pbc))

    def select_atoms(
        self, candidates: set[int], template: AtomsTemplate, *args
    ) -> set[int]:
        pos = template.atoms.positions
        return self._select(candidates, pos, template.cell, all(template.pbc))

    def _select(
        self, candidates: set[int], pos: np.ndarray, cell: np.ndarray, pbc: bool
    ) -> set[int]:
        labels = list(candidates)
        _, dist = ase.geometry.get_distances(pos[labels], self.center, cell, pbc)
        ids = np.flatnonzero(dist.flatten() <= self.radius)
        return {labels[idx] for idx in ids}


class SelectByCycle(SelectionRule):
    """Select a connected cycle of blocks with specified length."""

    def __init__(self, length: int, invert: bool = False):
        super().__init__(invert=invert)
        self.length = length
        assert length > 0

    def select_blocks(
        self, candidates: set[int], template: AtomsTemplate, *args
    ) -> set[int]:
        cycles = nx.simple_cycles(template.topology, length_bound=self.length)
        for cycle in cycles:
            if len(cycle) == self.length:
                return set(cycle)
        return set()


class ModificationRule:
    """Baseclass for rules to modify AtomsSelection"""

    def modify(self, template: AtomsTemplate, mode: Mode, active: set[int]) -> set[int]:
        if mode == Mode.BLOCKS:
            labels = self.modify_blocks(template, active)
        else:
            labels = self.modify_atoms(template, active)
        return labels

    def modify_blocks(self, template: AtomsTemplate, active: set[int]) -> set[int]:
        raise NotImplementedError()

    def modify_atoms(self, template: AtomsTemplate, active: set[int]) -> set[int]:
        raise NotImplementedError()


class ReduceToComponent(ModificationRule):
    """Reduce selection to one connected graph containing 'label', or the largest component"""

    def __init__(self, label: int = None):
        self.label = label

    def modify_blocks(self, template: AtomsTemplate, active: set[int]) -> set[int]:
        subgraph = template.topology.subgraph(active)
        components = list(nx.connected_components(subgraph))
        if self.label is None:
            # find largest component
            sizes = [
                sum(len(b) for b in [template.blocks[l] for l in comp])
                for comp in components
            ]
            component = components[sizes.index(max(sizes))]
        else:
            # find component containing block label
            assert self.label in active
            component = [comp for comp in components if self.label in comp][0]
        return component


class ReduceToClosest(ModificationRule):
    """Reduce selection to the blocks closest to a chosen central block"""

    def __init__(self, label: int, n: int):
        self.label = label
        self.n = n

    def modify_blocks(self, template: AtomsTemplate, active: set[int]) -> set[int]:
        active = list(active)
        block_pos = template.blocks[self.label].pos
        blocks_pos = [template.blocks[i].pos for i in active]
        dists = compute_distance(block_pos, np.array(blocks_pos), cell=template.cell)
        order = np.argsort(dists)
        return {active[i] for i in order[: self.n]}


class ReduceToCycle(ModificationRule):
    """Keep blocks that form a graph cycle"""

    def __init__(self):
        pass

    def modify_blocks(self, template: AtomsTemplate, active: set[int]) -> set[int]:
        subgraph = template.topology.subgraph(active)
        return set().union(*nx.cycle_basis(subgraph))
