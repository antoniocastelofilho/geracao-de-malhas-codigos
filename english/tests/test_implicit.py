"""Tests for the chapter on implicit modeling: python -m pytest tests"""
import sys, pathlib, math, random, itertools
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "python"), str(HERE / "figures")]
import numpy as np, pytest
from kuhn import simplex, locate, pivot, grid
from marching import cut
from cubes import marching_cubes
from follow import follow
from j1a import J1a, mesh, simplexes

def euler(P, T):
    """Checks that the surface is closed and oriented, and returns the Euler characteristic."""
    E = [(int(t[i]), int(t[i-2])) for t in T for i in range(3)]
    assert len(E) == len(set(E))
    s = set(E); assert all((b, a) in s for a, b in E)
    return len(np.unique(T)) - len(E)//2 + len(T)

def test_k1():
    r = random.Random(0)
    for n in (2, 3, 5):
        for _ in range(100):
            x = np.array([r.uniform(-5, 5) for _ in range(n)]); v, p, l = locate(x)
            assert l.min() >= 0 and np.allclose(l @ np.array(simplex(v, p)), x)
            for i in range(n+1):
                q = pivot(v, p, i); assert len(set(simplex(*q)) & set(simplex(v, p))) == n and q != (v, p)
                assert any(pivot(*q, j) == (v, p) for j in range(n+1))

def test_surfaces():
    sph = lambda x: np.linalg.norm(x, axis=1) - 1
    torus = lambda x: np.hypot(np.hypot(x[:, 0], x[:, 1]) - .8, x[:, 2]) - .35
    for f, chi in ((sph, 2), (torus, 0)):
        a, h, N = (-1.31,)*3, .131, (20,)*3
        V, S = grid(a, h, N); P, T = cut(V, S, f(V)); assert euler(P, T) == chi
        Q, U = marching_cubes(f, a, h, N); assert euler(Q, U) == chi
        for X, Y in ((P, T), (Q, U)):                    # volume oriented outward
            v = np.einsum("ij,ij->i", X[Y[:, 0]], np.cross(X[Y[:, 1]], X[Y[:, 2]])).sum()/6
            assert v == pytest.approx(4*math.pi/3 if chi else 2*math.pi**2*.8*.35**2, rel=.03)

def test_ambiguous_cubes():                              # random values: all the configurations
    g = np.random.default_rng(1)
    for _ in range(20):
        F = -np.ones((8, 8, 8)); F[1:-1, 1:-1, 1:-1] = g.normal(size=(6, 6, 6))
        f = lambda x: F[tuple(np.rint(x).astype(int).T)]
        P, T = marching_cubes(f, (0, 0, 0), 1, (7,)*3); euler(P, T)

def test_follow():
    F = lambda x: x @ x - 1
    P, C, n = follow(F, (-1.31,)*3, .131, (1, 0, 0)); V, S = grid((-1.31,)*3, .131, (20,)*3); Q, _ = cut(V, S, np.sum(V**2, 1) - 1)
    assert len(P) == len(Q) and n < len(V)/2
    G = lambda x: np.array([x[0]**2 + x[1]**2 - 1, x[2]**2 + x[3]**2 - 1])      # torus in R^4
    P, C, n = follow(G, (-1.53,)*4, .51, (1, 0, 1, 0)); assert np.abs(np.array([G(p) for p in P])).max() < .51**2*2

def test_j1a():
    assert len(simplexes(2)) == 8 and len(simplexes(3)) == 48 and len(simplexes(3, {frozenset({1}), *(frozenset({1, s*k}) for s in (1, -1) for k in (2, 3))})) == 80
    r = random.Random(4)
    for m, n in ((2, 3), (3, 2)):
        for _ in range(4):
            J = J1a((n,)*m, (0.,)*m, 1.); J.refine(lambda c, s: r.random() < .35, 3); V, S = mesh(J)
            X = V[S]; v = np.abs(np.linalg.det(X[:, 1:] - X[:, :1]))/math.factorial(m); assert v.min() > 0 and v.sum() == pytest.approx(n**m)
            c = {}
            for t in S.tolist():
                for i in range(m+1): k = tuple(sorted(t[:i]+t[i+1:])); c[k] = c.get(k, 0)+1
            assert max(c.values()) == 2
            assert all(any(len({V[a][k] for a in s}) == 1 and V[s[0]][k] in (0, n) for k in range(m)) for s, q in c.items() if q == 1)
