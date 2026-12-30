"""Testes do capítulo de hexaedros e camada limite: python -m pytest testes"""
import sys, pathlib
AQUI = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(AQUI / "python"), str(AQUI / "figuras")]
import numpy as np
from hexa import *
from camada import *
from mate3 import Mate3


def jac(X, p):
    q = [(1-t, t) for t in p]; w = np.array([q[0][i]*q[1][j]*q[2][k] for i, j, k in CUBO]); s = (-1, 1)
    g = [np.array([(s[c[0]] if d == 0 else q[0][c[0]])*(s[c[1]] if d == 1 else q[1][c[1]])*(s[c[2]] if d == 2 else q[2][c[2]]) for c in CUBO])@X for d in range(3)]
    return np.linalg.det(g)


def test_bernstein():
    g = np.random.default_rng(0)
    from math import comb
    for _ in range(20):
        X = CUBO+g.normal(size=(8, 3))*.4; C = coeficientes(X[None])[0]; p = g.random(3)
        B = [[comb(2, i)*t**i*(1-t)**(2-i) for i in range(3)] for t in p]
        assert abs(np.einsum("ijk,i,j,k", C, *B)-jac(X, p)) < 1e-12


def test_quatro():
    P = np.array([(0, 0, 0), (2, 0, 0), (0, 1, 0), (.3, .2, 1), (1.5, 1.4, 1)]); T = np.array([(0, 1, 2, 3), (1, 4, 2, 3)])
    assert (np.linalg.det(P[T[:, 1:]]-P[T[:, :1]]) > 0).all()
    Q, H = em_quatro(P, T); assert len(H) == 8 and (coeficientes(Q[H]) > 0).all(); assert len(bordo(H)) == 18
    M = Mate3(H); assert sum(m < 0 for m in M.mate) == 18


def test_folhas():
    n = np.arange(60).reshape(3, 4, 5); H = np.stack([n[i:2+i, j:3+j, k:4+k].ravel() for i, j, k in CUBO], -1); U, c = folhas(H); assert len(np.unique(c)) == 2+3+4 and len(bordo(H)) % 2 == 0


def test_direcao():
    g = np.random.default_rng(1)
    for _ in range(30):
        N = g.normal(size=(5, 3))+(0, 0, 1.5); N /= np.linalg.norm(N, axis=1)[:, None]; d, r = direcao(N); m = (N@d).min(); X = g.normal(size=(20000, 3)); X /= np.linalg.norm(X, axis=1)[:, None]
        assert abs(m-r) < 1e-5 or r == 0; assert (N@X.T).min(0).max() <= r+1e-6


def test_alcance():
    P = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0.)]); D = np.array([(.5, .5, 1), (-.5, 0, 1), (0, -.5, 1)]); s = alcance(P, np.array([(0, 1, 2)]), D)[0]
    X = P+s*D; n = np.cross(X[1]-X[0], X[2]-X[0]); assert abs((D@n).min()) < 1e-9 and np.isfinite(s)
