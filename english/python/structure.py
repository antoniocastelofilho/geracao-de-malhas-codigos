import numpy as np


def opposites(T):
    """Dictionary that takes each oriented edge (a, b) to
    the third vertex of the triangle on its left."""
    op = {}
    for a, b, c in np.asarray(T).tolist():
        op[a, b], op[b, c], op[c, a] = c, a, b
    return op


def triangles(op):
    """List of triangles stored in a dictionary of
    opposites."""
    return np.array(sorted(
        (a, b, c) for (a, b), c in op.items()
        if 0 <= a < b and a < c))


def flip(op, a, b):
    """Flips the diagonal ab of the quadrilateral a, d, b, c
    to cd."""
    c, d = op.pop((a, b)), op.pop((b, a))
    op[c, d], op[d, b], op[b, c] = b, c, d
    op[d, c], op[c, a], op[a, d] = a, d, c
    return c, d
