import numpy as np
from hexa import CUBE


def faces(B):
    """Area of the surface of the filled little cubes, of
    side 1."""
    B = np.pad(B, 1).astype(int)
    return sum(np.abs(np.diff(B, axis=k)).sum()
               for k in range(3))


def little_cubes(B, a, h):
    """Hexahedra of the filled little cubes of the image B."""
    N = np.add(B.shape, 1)
    c = np.argwhere(B)
    H = np.stack([np.ravel_multi_index((c + v).T, N)
                  for v in CUBE], -1)
    u, H = np.unique(H, return_inverse=True)
    P = a + h * np.stack(np.unravel_index(u, N), -1)
    return P, H.reshape(-1, 8)


def shell_quad(H):
    """Quadrilaterals that are a face of only one
    hexahedron."""
    F = []
    for d in range(3):
        for z in (0, 1):
            k = np.flatnonzero(CUBE[:, d] == z)
            q = np.delete(CUBE[k], d, 1)
            k = k[[np.flatnonzero((q == r).all(1))[0] for r in
                   ((0, 0), (1, 0), (1, 1), (0, 1))]]
            F.append(H[:, k])
    F = np.concatenate(F)
    _, i, n = np.unique(np.sort(F, 1), axis=0,
                        return_index=True, return_counts=True)
    return F[i[n == 1]]


def shell_tri(T):
    """Triangles that are a face of only one tetrahedron."""
    F = np.concatenate([np.delete(T, k, 1) for k in range(4)])
    _, i, n = np.unique(np.sort(F, 1), axis=0,
                        return_index=True, return_counts=True)
    return F[i[n == 1]]
