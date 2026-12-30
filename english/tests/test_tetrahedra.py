"""Tests for the chapter on tetrahedral meshes: python -m pytest tests"""
from test_implicit import euler, np, pytest
import math, random
from delaunay3 import Delaunay3, FACES
from orient3 import orient3, on_sphere
from refine3 import refine3, sphere
from front3 import advance3
from close3 import close3
from lattice import lattice
from stuffing import stuffing
from improve3 import improve3, dihedrals

ball = lambda p: math.hypot(*p) - 1
balls = lambda X: np.linalg.norm(X, axis=1) - 1
def vol(P, T): P, T = np.asarray(P), np.asarray(T); return np.linalg.det(P[T[:, 1:]] - P[T[:, :1]])/6
def boundary(T):
    c = {}
    for t in T:
        for f in FACES: g = tuple(int(t[i]) for i in f); c.setdefault(frozenset(g), []).append(g)
    assert max(map(len, c.values())) <= 2
    return [g[0] for g in c.values() if len(g) == 1]

def test_delaunay3():
    r = random.Random(1); P = [tuple(r.random() for _ in range(3)) for _ in range(120)]; D = Delaunay3(1.)
    for p in P: D.insert(p)
    for t in D.tets():
        q = [D.P[i] for i in t]; assert orient3(*q) > 0
        assert all(on_sphere(*q, p) <= 0 for p in P)
    D = Delaunay3(4.)
    for i in range(64): D.insert((i % 4, i//4 % 4, i//16))
    T = [t for t in D.tets() if min(t) > 3]; assert vol(D.P, T).min() > 0 and vol(D.P, T).sum() == pytest.approx(27)

def ball_mesh(hs=.35, hv=.35):
    X = [(1., 0, 0), (-1., 0, 0), (0, 1., 0), (0, -1., 0), (0, 0, 1.), (0, 0, -1.)]; return refine3(ball, X, 2., hs, hv)

def test_refine3():
    hs = hv = .35; P, T, F = ball_mesh(); S = boundary(T); assert euler(None, S) == 2 and {frozenset(f) for f in S} <= set(F)
    u = sorted({i for t in T for i in t}); lam = min(hs, hv/2); assert min(math.dist(P[i], P[j]) for i in u for j in u if i < j) >= lam - 1e-12
    for t in T:
        q = [P[i] for i in t]; R = sphere(*q)[1]; assert R <= hv + 1e-9 and R <= 2*min(math.dist(a, b) for a in q for b in q if a != b) + 1e-9

def test_front3():
    P, T, F = ball_mesh(); S = boundary(T); u = sorted({i for f in S for i in f}); n = {i: k for k, i in enumerate(u)}; Q = [P[i] for i in u]; S = [(n[a], n[c], n[b]) for a, b, c in S]
    R, W, F = advance3(Q, S, .5); R, W, d = close3(R, W, F); assert vol(R, W).min() > 0 and vol(R, W).sum() == pytest.approx(vol(P, T).sum())
    assert {frozenset(f) for f in boundary(W)} == {frozenset(f) for f in S}

def test_stuffing():
    h = .4; V, W = lattice((-1.41, -1.42, -1.43), h, (8, 8, 8)); assert np.allclose(np.sort(dihedrals(V, np.asarray(W)), 1), [60]*4+[90]*2)
    for al in (0, .15, .28):
        P, T = stuffing(balls, V, W, al); assert vol(P, T).min() > 0 and euler(None, boundary(T)) == 2
    Q = improve3(P, T, lambda y: y/np.linalg.norm(y), 3); s = lambda P: np.sin(np.radians(dihedrals(P, T))).min(); assert s(Q) >= s(P) and vol(Q, T).min() > 0
