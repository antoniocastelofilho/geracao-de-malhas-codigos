import numpy as np


def angulos(P, T):
    """Ângulos de cada triângulo, em graus, no plano ou no
    espaço."""
    X, A = np.asarray(P, float)[T], []
    for k in range(3):
        u, v = X[:, k - 2] - X[:, k], X[:, k - 1] - X[:, k]
        c = np.sum(u * v, axis=1)
        s = np.sum(u * u, axis=1) * np.sum(v * v, axis=1)
        A.append(np.arctan2(np.sqrt(np.maximum(
            s - c**2, 0)), c))
    return np.degrees(np.stack(A, axis=1))


def nota(P, T):
    """4 sqrt(3) área / soma dos quadrados dos lados."""
    c = 1 / np.tan(np.radians(angulos(P, T)))
    return np.sqrt(3) / c.sum(axis=1)


def raios(P, T):
    """Dobro do raio de dentro sobre o raio de fora."""
    s = np.sin(np.radians(angulos(P, T)) / 2)
    return 8 * s.prod(axis=1)
