import numpy as np
from hexa import CUBO


def faces(B):
    """Área da superfície dos cubinhos cheios, de lado 1."""
    B = np.pad(B, 1).astype(int)
    return sum(np.abs(np.diff(B, axis=k)).sum()
               for k in range(3))


def cubinhos(B, a, h):
    """Hexaedros dos cubinhos cheios da imagem B."""
    N = np.add(B.shape, 1)
    c = np.argwhere(B)
    H = np.stack([np.ravel_multi_index((c + v).T, N)
                  for v in CUBO], -1)
    u, H = np.unique(H, return_inverse=True)
    P = a + h * np.stack(np.unravel_index(u, N), -1)
    return P, H.reshape(-1, 8)


def casca_quad(H):
    """Quadriláteros que são face de um só hexaedro."""
    F = []
    for d in range(3):
        for z in (0, 1):
            k = np.flatnonzero(CUBO[:, d] == z)
            q = np.delete(CUBO[k], d, 1)
            k = k[[np.flatnonzero((q == r).all(1))[0] for r in
                   ((0, 0), (1, 0), (1, 1), (0, 1))]]
            F.append(H[:, k])
    F = np.concatenate(F)
    _, i, n = np.unique(np.sort(F, 1), axis=0,
                        return_index=True, return_counts=True)
    return F[i[n == 1]]


def casca_tri(T):
    """Triângulos que são face de um só tetraedro."""
    F = np.concatenate([np.delete(T, k, 1) for k in range(4)])
    _, i, n = np.unique(np.sort(F, 1), axis=0,
                        return_index=True, return_counts=True)
    return F[i[n == 1]]
