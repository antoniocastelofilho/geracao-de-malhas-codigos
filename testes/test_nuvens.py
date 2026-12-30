"""Testes do capítulo de nuvens de pontos: python -m pytest testes"""
import math
from test_implicita import euler, grade, corta, np, pytest
from normais import normais
from rbf import rbf
from mqm import mqm
from poisson import poisson
from crosta import crosta

def esfera(n):                                         # espiral de Fibonacci
    k = np.arange(n) + .5; z = 1 - 2*k/n; t = np.pi*(1 + 5**.5)*k; r = np.sqrt(1 - z*z)
    return np.c_[r*np.cos(t), r*np.sin(t), z]

def test_reconstrucoes():
    X = esfera(400); N = normais(X); assert (np.sum(N*X, 1) > .99).all()
    h = .1; a = (-1.35,)*3; V, S = grade(a, h, (27,)*3)
    for f, tol in ((rbf(X, N, .05), .02), (mqm(X, N, .4), .08), (poisson(X, N, np.array((-2.,)*3), 4., 32), .08)):
        F = f(V)
        if np.isnan(F).any(): F = np.where(np.isnan(F), np.where(np.linalg.norm(V, axis=1) > 1, 1, -1), F)
        P, T = corta(V, S, F); assert euler(P, T) == 2 and np.abs(np.linalg.norm(P, axis=1) - 1).max() < tol

def test_mqm_cota():                                   # teorema: |t| <= 9 h^2/(7 R)
    X = esfera(3000); h = .3; f = mqm(X, X, h); t = 9*h*h/7
    assert (f(X*(1 + t)) > 0).all() and (f(X*(1 - t)) < 0).all()

def test_crosta():
    for n in (40, 90):
        t = 2*np.pi*np.arange(n)/n; r = 1 + .3*np.cos(3*t); P = np.c_[r*np.cos(t), r*np.sin(t)]
        assert crosta(P) == sorted(tuple(sorted((i, (i+1) % n))) for i in range(n))

def test_cocone():                                     # teoremas, na esfera, com lfs = 1
    from cocone import voronoi, polos, candidatos, cocone
    from scipy.spatial import ConvexHull
    X = esfera(6000); H = ConvexHull(X); n = H.equations[:, :3]; eps = np.linalg.norm(X[H.simplices[:, 0]] - n, axis=1).max(); assert eps < .05
    T, viz, c = voronoi(X); v, r = polos(X, T, c); sen = lambda a, b: np.linalg.norm(np.cross(a, b), axis=1)
    assert (r > 1 - 1e-6).all() and sen(v, X).max() <= 5.2*eps
    for k in range(4):                                 # forma das células de Voronoi
        i = np.flatnonzero(T[:, k] < len(X)); p = X[T[i, k]]; d = np.linalg.norm(c[i] - p, axis=1); m = d > 1e-9
        assert (sen((c[i] - p)[m]/d[m, None], p[m]) <= 2.6*eps*(1 + 1/d[m]) + 1e-6).all()
    T, t, k, u, F, bom = candidatos(X); G = X[F[bom]]; A, B = G[:, 1] - G[:, 0], G[:, 2] - G[:, 0]; N = np.cross(A, B); ar = np.linalg.norm(N, axis=1)
    R = np.linalg.norm(A, axis=1)*np.linalg.norm(B, axis=1)*np.linalg.norm(A - B, axis=1)/(2*ar); assert R.max() <= 4*eps
    op = np.stack([np.linalg.norm(G[:, (j+1) % 3] - G[:, (j+2) % 3], axis=1) for j in range(3)], 1).argmax(1); assert sen(N/ar[:, None], G[np.arange(len(G)), op]).max() <= 8*eps
    from sinais import sinais
    Y = np.array([(2 + math.cos(b))*np.array((math.cos(a), math.sin(a), 0)) + (0, 0, math.sin(b)) for a, b in 2*np.pi*np.random.default_rng(2).random((1500, 2))]); assert euler(None, sinais(Y)) == 0
    for S in (cocone(X), sinais(X)): assert euler(None, S) == 2 and len(np.unique(S)) == len(X) and (np.sum(np.cross(X[S[:, 1]] - X[S[:, 0]], X[S[:, 2]] - X[S[:, 0]])*X[S[:, 0]], 1) > 0).all()
