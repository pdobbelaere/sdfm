from typing import Iterable, Self
from collections import deque
from dataclasses import dataclass, field
from collections.abc import Sequence, Callable, Collection
from contextlib import contextmanager

import ase
import numpy as np
import networkx as nx

from sdfm.template import (
    AtomsTemplate,
    # is_matching_template,
    BuildingBlock,
)
from sdfm.termination import (
    Termination,
    make_termination,
    DanglingBonds,
    compute_vectors,
)
from sdfm.selection import AtomSelection, Mode, SelectionRule, ModificationRule

# class RecipeBook:
#     """Holds a number of templates and corresponding cluster recipes"""
#
#     def __init__(self):
#         self.templates: dict[str, AtomsTemplate] = {}
#         self.recipes: dict[str, set[ClusterRecipe]] = {}
#
#     def get_template_name(self, atoms: ase.Atoms) -> str | None:
#         """"""
#         for label, template in self.templates.items():
#             if is_matching_template(template, atoms):
#                 return label
#         return None
#
#     def get_template(self, atoms: ase.Atoms) -> AtomsTemplate:
#         """"""
#         label = self.get_template_name(atoms)
#         if label is None:
#             raise KeyError("No template found for atoms")
#         return self.templates[label]
#
#     def add_template(self, template: AtomsTemplate, check: bool = True) -> None:
#         """"""
#         if check:
#             name = self.get_template_name(template.atoms)
#             if name is not None:
#                 print(f'Template already stored under label "{name}"')
#                 return
#
#         label = f"{len(self)}_{template.atoms.get_chemical_formula()}"
#         self.templates[label] = template
#         self.recipes[label] = set()
#
#     def add_recipes(self, template: AtomsTemplate, *recipes: "ClusterRecipe") -> None:
#         """"""
#         name = self.get_template_name(template.atoms)
#         assert name in self, "Template is not stored.."
#         self.recipes[name] |= set(recipes)
#
#     def get_recipes(self, template: AtomsTemplate) -> set["ClusterRecipe"]:
#         name = self.get_template_name(template.atoms)
#         assert name in self, "Template is not stored.."
#         return self.recipes[name]
#
#     def __add__(self, other: "RecipeBook") -> "RecipeBook":
#         """Merge templates and recipes"""
#         assert isinstance(other, RecipeBook), "Dummy"
#         book = RecipeBook()
#         for name, template in self.templates.items():
#             book.add_recipes(template, *self.recipes[name])
#         for name, template in other.templates.items():
#             book.add_recipes(template, *other.recipes[name])
#         return book
#
#     def __contains__(self, name: str) -> bool:
#         return name in self.templates
#
#     def __repr__(self) -> str:
#         recipes = tuple([len(r) for r in self.recipes.values()])
#         return f"RecipeBook(template: {len(self.templates)}, recipes: {recipes})"
#
#     def __len__(self):
#         return len(self.templates)
#
#     @property
#     def names(self):
#         return set(self.templates)
#
#
# def assign_template(book: RecipeBook, atoms: ase.Atoms) -> AtomsTemplate:
#     """Try to fetch from book, otherwise create from scratch"""
#     try:
#         return book.get_template(atoms)
#     except KeyError:
#         pass
#     template = AtomsTemplate.from_atoms(atoms)
#     if book is not None:
#         book.add_template(template, check=False)
#     return template
#
#
# @dataclass
# class ClusterRecipe:
#     """Container with instructions to extract a cluster from an AtomsTemplate"""
#
#     labels: set[int]
#     broken_bonds: np.ndarray[int]
#     core_labels: set[int] | None = None
#
#     def set_core(self, labels: Iterable[int]) -> None:
#
#
#     @classmethod
#     def from_blocks(
#         cls, template: AtomsTemplate, block_ids: list[int], core_block_ids: list[int]
#     ) -> Self:
#         """Construct recipe from template and block indices"""
#         b_ids, b_ids_core = set(block_ids), set(core_block_ids)
#         assert all(_ in b_ids for _ in b_ids_core)
#         ids = set().union(*[template.block_ids[idx] for idx in b_ids])
#         ids_core = set().union(*[template.block_ids[idx] for idx in b_ids_core])
#         broken_bonds = np.array(list(nx.edge_boundary(template.graph, ids)))
#         kwargs = dict(
#             ids=ids, ids_core=ids_core, block_ids=b_ids, block_ids_core=b_ids_core
#         )
#         return cls(
#             **{k: tuple(sorted(set(v))) for k, v in kwargs.items()},
#             broken_bonds=broken_bonds,
#         )
#
#     @classmethod
#     def from_selection(cls, selection: AtomSelection) -> Self:
#         """"""
#         assert selection.mode == Mode.BLOCKS
#         block_ids = selection.active_ids.tolist()
#         return cls.from_blocks(selection.get_template(), block_ids, block_ids)
#
#     def __len__(self):
#         return len(self.ids)
#
#     def __eq__(self, other) -> bool:
#         return self.__hash__() == other.__hash__()
#
#     def __hash__(self) -> int:
#         return hash((self.ids, self.block_ids, self.ids_core, self.block_ids_core))


def extract_cluster(
    selection: AtomSelection,
    termination: Termination,
    atoms: ase.Atoms | None = None,
):
    """Extract a cluster from atoms using template and recipe"""
    assert selection.mode == Mode.BLOCKS
    template = selection.template
    if atoms is None:
        atoms = template.atoms
    labels = selection.active
    atom_labels = selection.get_atom_labels()
    atom_ids = template.labels_to_ids(atom_labels)
    if len(atom_ids) == len(atoms):  # not a cluster
        return atoms

    # TODO: can we store the resulting transformation to reuse cheaply?

    with substitute_template(template, atoms) as t:
        # make a single fragment
        unite_blocks(t, labels)

        # create cluster
        cluster = template.atoms[atom_ids]
        cluster.arrays["labels"] = np.array(atom_labels)

        # create termination
        dangling = np.array(list(nx.edge_boundary(t.graph, atom_labels)))
        ids = np.array(t.labels_to_ids(dangling.flatten())).reshape(-1, 2)
        positions = t.pos[ids]
        vecs = compute_vectors(positions, t.cell, t.pbc)
        bonds = DanglingBonds(dangling, positions[:, 0], vecs)
        termination = make_termination(t, termination, bonds)

    # final tweaks
    termination.arrays |= {"ref_idx": -np.ones(len(termination))}
    cluster += termination
    cluster.center(vacuum=0)  # move to origin
    cluster.cell, cluster.pbc = None, False

    return cluster


@contextmanager
def substitute_template(template: AtomsTemplate, atoms: ase.Atoms):
    """Temporarily substitute the provided atoms"""
    pos_atoms_copy = atoms.get_positions()
    template.atoms, template_atoms = atoms, template.atoms
    try:
        yield template
    finally:
        # restore original template and atoms
        template.atoms, atoms.positions = template_atoms, pos_atoms_copy


def unite_blocks(
    template: AtomsTemplate, labels: Collection[int], initial: int | None = None
) -> None:
    """Shift connected blocks across periodic boundary to create a unified fragment"""
    # TODO: this will not work for disconnected clusters
    subgraph, cell = template.topology.subgraph(labels), template.cell
    if initial is None:
        initial = next(iter(labels))

    # unite atoms per block
    for l in labels:
        template.blocks[l].mic()

    # shift blocks to appropriate periodic copy
    check = deque([initial])
    moved = set(check)
    while len(moved) < len(labels):
        label = check.popleft()
        block = template.blocks[label]
        center = template.atoms.cell.scaled_positions(block.pos)
        neighbours = nx.node_boundary(subgraph, {label})
        for l in {l for l in neighbours if l not in moved}:
            b = template.blocks[l]
            pos = ase.geometry.wrap_positions(b.pos.reshape(1, -1), cell, center=center)
            b.move_to(pos)
            moved.add(l)
            check.append(l)
    return
