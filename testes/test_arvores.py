"""Testes do capítulo de quadtrees: python -m pytest testes"""
import sys, pathlib, math, random, itertools
AQUI = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AQUI / "python"))
import numpy as np, pytest
from quadtree import Quadtree, LADOS
from folhas import triangula
from ajuste import ajusta
from octree import Octree, tetraedros

def bordo(T, d):
    c = {}
    for t in T:
        for s in itertools.combinations(sorted(t), d): c[s] = c.get(s, 0) + 1
    assert max(c.values()) <= 2
    return [s for s, n in c.items() if n == 1]

def test_plano():
    r = random.Random(1)
    for _ in range(8):
        Q = Quadtree(); Q.refina(lambda c, s: r.random() < .6, 6); n = len(Q.folhas); Q.balanceia()
        assert len(Q.folhas) <= 9*n
        assert sum(4.0**-l for l, _, _ in Q.folhas) == 1
        for l, i, j in Q.folhas:
            for x, y in LADOS:
                v = Q.acha(l, i+x, j+y); assert v is None or v[0] >= l-1
        P, T = triangula(Q); P = np.array(P); X = P[np.array(T)]
        ar = np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0])/2 if False else ((X[:,1,0]-X[:,0,0])*(X[:,2,1]-X[:,0,1])-(X[:,1,1]-X[:,0,1])*(X[:,2,0]-X[:,0,0]))/2
        assert (ar > 0).all() and ar.sum() == pytest.approx(1)
        for a, b in bordo(T, 2): assert any(P[a][k] == P[b][k] and P[a][k] in (0, 1) for k in (0, 1))

def test_gradacao():                          # g < raiz(2)/3: a árvore já sai balanceada
    r = random.Random(2)
    for _ in range(30):
        F = [(r.random(), r.random()) for _ in range(3)]; g = .47
        h = lambda x: 2**-8 + g*min(math.dist(x, p) for p in F)
        Q = Quadtree(); Q.refina(lambda c, s: s > h(c), 20); n = len(Q.folhas); Q.balanceia()
        assert len(Q.folhas) == n

def test_ajuste():
    f = lambda p: math.dist(p, (.5, .5)) - .37
    for n in (4, 6):
        for al in (0, .2, .35):
            Q = Quadtree(); Q.refina(lambda c, s: s > .3 or abs(f(c)) < 1.1*s, n); Q.balanceia()
            P, T = ajusta(*triangula(Q), f, al); X = np.array(P)[np.array(T)]
            ar = ((X[:,1,0]-X[:,0,0])*(X[:,2,1]-X[:,0,1])-(X[:,1,1]-X[:,0,1])*(X[:,2,0]-X[:,0,0]))/2
            assert (ar > 0).all() and abs(ar.sum() - math.pi*.37**2) < .02
            assert all(abs(f(P[v])) < 4.0**-n for s in bordo(T, 2) for v in s)

def test_espaco():
    r = random.Random(3)
    for _ in range(4):
        O = Octree(); O.refina(lambda c, s: r.random() < .5, 4); O.balanceia()
        P, T = tetraedros(O); P = np.array(P); X = P[np.array(T)]
        v = np.linalg.det(X[:, 1:]-X[:, :1])/6
        assert (v > 0).all() and v.sum() == pytest.approx(1)
        for s in bordo(T, 3): assert any(len({P[a][k] for a in s}) == 1 and P[s[0]][k] in (0, 1) for k in range(3))
        assert 12*len(O.folhas) <= len(T) <= 48*len(O.folhas)
