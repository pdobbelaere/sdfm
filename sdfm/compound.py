import numpy as np

from sdfm.modify import ExtendedAtomsTemplate
from sdfm.selection import AtomSelection, SelectionRule


def rotate_blocks(
    template: ExtendedAtomsTemplate,
    rules: list[SelectionRule],
    cycles: int,
    degrees: float,
) -> None:
    """Front-load all rotations and only perform once"""
    rotations = np.zeros(len(template.blocks))
    selection = AtomSelection(template)
    for _ in range(cycles):
        selection.select(*rules)
        rotations[selection.active_mask] += degrees
        selection.reset()

    rotations %= 360  # modulo full rotation
    angles, ids = np.unique(rotations, return_inverse=True)
    for idx in range(len(angles)):
        if not (angle := angles[idx]):
            continue
        template.rotate_blocks(np.flatnonzero(ids == idx), angle)
    return
