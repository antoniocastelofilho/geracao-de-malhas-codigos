import numpy as np
from tutte import parametriza


def solidos(U, T):
    """Seis vezes o volume, com sinal, dos tetraedros que
    ligam os triângulos à origem."""
    return np.linalg.det(U[T])


def esferica(P, T, passos=200):
    """Leva à esfera uma malha com a topologia dela: tira um
    triângulo, usa o plano, volta pela projeção
    estereográfica e relaxa; os triângulos maiores puxam
    mais."""
    E = P[T[:, 1:]] - P[T[:, :1]]
    k = np.linalg.norm(np.cross(E[:, 0], E[:, 1]),
                       axis=1).argmax()
    X = parametriza(P, np.delete(T, k, 0), "uniforme")
    X /= np.median(np.linalg.norm(X, axis=1))
    s = np.sum(X**2, axis=1)
    U = np.c_[2 * X, 1 - s] / (1 + s)[:, None]
    estrela = [T[(T == i).any(axis=1)]
               for i in range(len(P))]
    for _ in range(passos):
        for i, e in enumerate(estrela):
            x, d = U[i].copy(), solidos(U, e)
            m = np.abs(d) @ U[e].sum(axis=1)
            U[i] = m / np.linalg.norm(m)
            if solidos(U, e).min() <= min(d.min(), 0):
                U[i] = x
    return U


def angulo_solido(U, T):
    """Soma das áreas dos triângulos esféricos, com
    sinal."""
    a, b, c = (U[T[:, k]] for k in range(3))
    ab, bc, ca = (np.sum(x * y, axis=1)
                  for x, y in ((a, b), (b, c), (c, a)))
    return 2 * np.arctan2(solidos(U, T),
                          1 + ab + bc + ca).sum()
