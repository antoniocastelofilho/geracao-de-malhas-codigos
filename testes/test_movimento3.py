"""Testes do capítulo de movimento no espaço: python -m pytest testes"""
import sys, pathlib
AQUI = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(AQUI / "python"), str(AQUI / "figuras")]
import numpy as np
from trocas3 import nota, trocas
from melhora3 import diedros
from delaunay3 import Delaunay3
from chimera3 import *
from hexa import coeficientes


def test_nota():
    g = np.random.default_rng(0)
    for _ in range(50):
        X = g.normal(size=(4, 3)); v = np.linalg.det(X[1:]-X[0])
        if v < 0: X = X[[1, 0, 2, 3]]
        assert abs(nota(X, (0, 1, 2, 3))-np.sin(np.radians(diedros(X, np.array([[0, 1, 2, 3]])))).min()) < 1e-9


def test_trocas():
    g = np.random.default_rng(2); D = Delaunay3(100.); [D.insere(tuple(p)) for p in g.random((60, 3)).tolist()]; P = np.array(D.P) if hasattr(D, "P") else np.array(D.pontos); T = np.array([t for t in D.tetraedros()]); T = T[(T >= 4).all(1)] if len(P) == 64 else T
    vol = lambda T: np.linalg.det(P[T[:, 1:]]-P[T[:, :1]])/6
    T = T[vol(T) > 1e-9]; W, n = trocas(P, T); W = np.array(W); assert n > 0 and abs(vol(W).sum()-vol(T).sum()) < 1e-10 and vol(W).min() > 0
    assert min(nota(P, t) for t in W.tolist()) >= min(nota(P, t) for t in T.tolist())


def test_gcl():
    g = np.random.default_rng(3); X = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1.)]); Y = X+.3*g.normal(size=(4, 3)); F = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)); vol = lambda X: np.linalg.det(X[1:]-X[0])/6; A = lambda X, f: np.cross(X[f[1]]-X[f[0]], X[f[2]]-X[f[0]])/2
    s = sum((Y-X)[list(f)].mean(0)@(A(X, f)+4*A((X+Y)/2, f)+A(Y, f))/6 for f in F); assert abs(s-(vol(Y)-vol(X))) < 1e-13


def test_quimera():
    U, F = esfera_cubica(6); h = .125; D = .24; P1, H1 = casca(U, F, np.linspace(.3, .3+2*D, 6)); assert (coeficientes(P1[H1]) > 0).all(); P0, H0 = grade(np.array((-1., -1, -1)), h, (16,)*3); c = np.array((.05, .02, -.03)); P1 = P1+c
    d = lambda x: np.linalg.norm(x-c, axis=1)-.3; b = np.arange(len(P1)-len(U), len(P1)); C = Chimera3(P0, H0, P1, H1, d, b, D); assert len(C.orfaos) == 0
    f = lambda x: x@np.array((1., 2, -1))+.5; preso = np.r_[np.flatnonzero((abs(P0) > 1-1e-9).any(1)), len(P0)+np.arange(len(U))]; u = C.resolve(preso, f(C.P)); assert abs(u-f(C.P))[C.estado != 0].max() < 1e-9


def test_cinto():
    from cinto import cinto
    g = np.random.default_rng(3)
    u = g.normal(size=(200, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    r = g.uniform(.3, 1, 200)[:, None]
    t = 2.1
    c, s = np.cos(t), np.sin(t)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    assert np.allclose(cinto(.3*u, t, .3, 1), .3*u @ R.T)
    assert np.allclose(cinto(u, t, .3, 1), u)
    assert np.allclose(cinto(r*u, 4*np.pi, .3, 1), r*u)
    x, h = r*u*.98 + .01*u, 1e-5
    J = np.stack([(cinto(x + h*e, t, .3, 1)
                   - cinto(x - h*e, t, .3, 1)) / (2*h)
                  for e in np.eye(3)], -1)
    assert np.allclose(np.linalg.det(J), 1, atol=1e-6)
    v = np.linalg.norm(J, 2, axis=(1, 2))
    assert v.max() < 1 + 2*np.pi / np.log(1/.3)
