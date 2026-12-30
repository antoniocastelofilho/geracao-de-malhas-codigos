"""Testes do capítulo de malhas de tetraedros: python -m pytest testes"""
from test_implicita import euler, np, pytest
import math, random
from delaunay3 import Delaunay3, FACES
from orient3 import orient3, na_esfera
from refina3 import refina3, esfera
from frente3 import avanco3
from fecha3 import fecha3
from rede import rede
from recheio import recheio
from melhora3 import melhora3, diedros

bola = lambda p: math.hypot(*p) - 1
bolas = lambda X: np.linalg.norm(X, axis=1) - 1
def vol(P, T): P, T = np.asarray(P), np.asarray(T); return np.linalg.det(P[T[:, 1:]] - P[T[:, :1]])/6
def bordo(T):
    c = {}
    for t in T:
        for f in FACES: g = tuple(int(t[i]) for i in f); c.setdefault(frozenset(g), []).append(g)
    assert max(map(len, c.values())) <= 2
    return [g[0] for g in c.values() if len(g) == 1]

def test_delaunay3():
    r = random.Random(1); P = [tuple(r.random() for _ in range(3)) for _ in range(120)]; D = Delaunay3(1.)
    for p in P: D.insere(p)
    for t in D.tetraedros():
        q = [D.P[i] for i in t]; assert orient3(*q) > 0
        assert all(na_esfera(*q, p) <= 0 for p in P)
    D = Delaunay3(4.)
    for i in range(64): D.insere((i % 4, i//4 % 4, i//16))
    T = [t for t in D.tetraedros() if min(t) > 3]; assert vol(D.P, T).min() > 0 and vol(D.P, T).sum() == pytest.approx(27)

def malha_bola(hs=.35, hv=.35):
    X = [(1., 0, 0), (-1., 0, 0), (0, 1., 0), (0, -1., 0), (0, 0, 1.), (0, 0, -1.)]; return refina3(bola, X, 2., hs, hv)

def test_refina3():
    hs = hv = .35; P, T, F = malha_bola(); S = bordo(T); assert euler(None, S) == 2 and {frozenset(f) for f in S} <= set(F)
    u = sorted({i for t in T for i in t}); lam = min(hs, hv/2); assert min(math.dist(P[i], P[j]) for i in u for j in u if i < j) >= lam - 1e-12
    for t in T:
        q = [P[i] for i in t]; R = esfera(*q)[1]; assert R <= hv + 1e-9 and R <= 2*min(math.dist(a, b) for a in q for b in q if a != b) + 1e-9

def test_frente3():
    P, T, F = malha_bola(); S = bordo(T); u = sorted({i for f in S for i in f}); n = {i: k for k, i in enumerate(u)}; Q = [P[i] for i in u]; S = [(n[a], n[c], n[b]) for a, b, c in S]
    R, W, F = avanco3(Q, S, .5); R, W, d = fecha3(R, W, F); assert vol(R, W).min() > 0 and vol(R, W).sum() == pytest.approx(vol(P, T).sum())
    assert {frozenset(f) for f in bordo(W)} == {frozenset(f) for f in S}

def test_recheio():
    h = .4; V, W = rede((-1.41, -1.42, -1.43), h, (8, 8, 8)); assert np.allclose(np.sort(diedros(V, np.asarray(W)), 1), [60]*4+[90]*2)
    for al in (0, .15, .28):
        P, T = recheio(bolas, V, W, al); assert vol(P, T).min() > 0 and euler(None, bordo(T)) == 2
    Q = melhora3(P, T, lambda y: y/np.linalg.norm(y), 3); s = lambda P: np.sin(np.radians(diedros(P, T))).min(); assert s(Q) >= s(P) and vol(Q, T).min() > 0
