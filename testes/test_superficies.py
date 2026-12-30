import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "python"))
import math
import numpy as np
from bspline import ponto, insere_no, retalho, metrica
from nurbs import (homogeneos, nurbs, derivada, tangentes,
                   circulo, revolucao)
from tutte import pesos, contorno, parametriza, distorcao
from esferica import esferica, solidos, angulo_solido
from remalha2 import remalha2


def test_bezier_e_insercao():
    B = np.array([(0, 0), (1, 3), (3, 3), (4, 0.)])
    U = [0] * 4 + [1] * 4
    for u in (0, .3, 1):
        c = [math.comb(3, i) * u**i * (1 - u)**(3 - i)
             for i in range(4)]
        assert np.allclose(ponto(U, 3, B, u), c @ B)
    V, C = insere_no(U, 3, B, .4)
    V, C = insere_no(V, 3, C, .4)
    V, C = insere_no(V, 3, C, .4)
    for u in np.linspace(0, 1, 21):
        assert np.allclose(ponto(U, 3, B, u), ponto(V, 3, C, u))
    assert np.allclose(C[3], ponto(U, 3, B, .4))


def test_circulo():
    U, B, w = circulo()
    H = homogeneos(B, w)
    for u in np.linspace(0, 4, 50):
        assert abs(np.linalg.norm(nurbs(U, 2, H, u)) - 1) < 1e-14


def test_derivada_e_revolucao():
    U, B = [0, 0, 0, 0, 1, 2, 2, 2, 2], np.array(
        [(0, 0), (1, 2), (2, 2), (3, -1), (4, 0.)])
    V, D = derivada(U, 3, B)
    for u in (.3, .9, 1.4):
        d = (ponto(U, 3, B, u + 1e-6)
             - ponto(U, 3, B, u - 1e-6)) / 2e-6
        assert np.allclose(ponto(V, 2, D, u), d, atol=1e-7)
    # meia circunferência que gira: esfera exata
    c = math.sqrt(.5)
    R = np.array([(0, -1), (1, -1), (1, 0), (1, 1), (0, 1.)])
    H = revolucao(R, [1, c, 1, c, 1])
    U, V = circulo()[0], [0, 0, 0, 1, 1, 2, 2, 2]
    for u in (.2, 1.5, 3.9):
        for v in (.1, .8, 1.6):
            s, a, b = tangentes(U, 2, V, 2, H, u, v)
            assert abs(np.linalg.norm(s) - 1) < 1e-14
            assert max(abs(s @ a), abs(s @ b), abs(a @ b)) < 1e-13
            e = 1e-6
            f = lambda u, v: tangentes(U, 2, V, 2, H, u, v)[0]
            assert np.allclose((f(u + e, v) - f(u - e, v)) / 2 / e,
                               a, atol=1e-7)
            assert np.allclose((f(u, v + e) - f(u, v - e)) / 2 / e,
                               b, atol=1e-7)


def grade(n):
    k = lambda i, j: j * (n + 1) + i
    X = np.array([(i / n, j / n) for j in range(n + 1)
                  for i in range(n + 1)])
    T = [t for j in range(n) for i in range(n) for t in (
        (k(i, j), k(i + 1, j), k(i + 1, j + 1)),
        (k(i, j), k(i + 1, j + 1), k(i, j + 1)))]
    return X, np.array(T)


def test_metrica_e_remalha():
    U, V = [0, 0, 1, 1], [0, 0, 1, 1]
    B = np.array([[(0, 0, 0), (0, 1, 0)], [(3, 0, 0), (3, 1, 0.)]])
    s = lambda u, v: retalho(U, 1, V, 1, B, u, v)
    M = metrica(s, lambda x: .25)
    assert np.allclose(M((.5, .5)), [[144, 0], [0, 16]])
    X, T = remalha2(*grade(4), M)
    E = X[T[:, 1:]] - X[T[:, :1]]
    A = np.linalg.det(E)
    assert A.min() > 0 and abs(A.sum() - 2) < 1e-12
    l = np.linalg.norm((X[T] - X[np.roll(T, 1, 1)]) * (3, 1), axis=2)
    assert l.max() < .45 and l.min() > .1


def test_parametrizacao():
    X, T = grade(6)
    P = np.c_[X, np.sin(3 * X[:, 0]) * X[:, 1]]
    assert len(contorno(T)) == 24
    for k in ("uniforme", "valor medio"):
        Y = parametriza(P, T, k)
        assert np.linalg.det(Y[T[:, 1:]] - Y[T[:, :1]]).min() > 0
    # precisão linear: em malha plana, x é média dos vizinhos
    for k in ("cotangente", "valor medio"):
        W = pesos(X, T, k)
        d = np.asarray(W.sum(axis=1)).ravel()
        m = np.setdiff1d(np.arange(len(X)), contorno(T))
        assert np.allclose((W @ X)[m], d[m, None] * X[m])
    assert np.allclose(distorcao(X, T, X), 1)


def test_esfera():
    P = np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0),
                  (0, 0, 3), (0, 0, -1.)])
    T = np.array([(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4),
                  (1, 0, 5), (2, 1, 5), (3, 2, 5), (0, 3, 5)])
    U = esferica(P, T, 100)
    assert solidos(U, T).min() > 0
    assert abs(angulo_solido(U, T) - 4 * math.pi) < 1e-10
