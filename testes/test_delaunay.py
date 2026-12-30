"""Testes do capítulo de triangulações de Delaunay: python -m pytest testes"""
import sys, pathlib, random, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import numpy as np
from fractions import Fraction
from scipy.spatial import Delaunay as SP
from orient import orient
from no_circulo import no_circulo
from delaunay import delaunay
from estrutura import triangulos, opostos
from restrita import delaunay_restrita, cruza
from relevo import energia

pts = lambda A: [tuple(map(float, p)) for p in A]

def exato(a, b, c, d):
    M = [[Fraction(p[0]) - Fraction(d[0]), Fraction(p[1]) - Fraction(d[1])] for p in (a, b, c)]
    M = [[x, y, x*x + y*y] for x, y in M]
    D = sum(M[0][i] * (M[1][(i+1) % 3]*M[2][(i+2) % 3] - M[1][(i+2) % 3]*M[2][(i+1) % 3]) for i in range(3))
    return (D > 0) - (D < 0)

def test_predicados():
    r = random.Random(0)
    for _ in range(4000):                 # quase cocirculares e quase colineares
        g = lambda: (r.choice([0, 1, .5, 12.]) + r.randint(-3, 3) * 2**-50, r.choice([0, 1, .5, 24.]) + r.randint(-3, 3) * 2**-50)
        a, b, c, d = g(), g(), g(), g()
        assert np.sign(no_circulo(a, b, c, d)) == exato(a, b, c, d)
        F = [[Fraction(t) for t in p] for p in (a, b, c)]
        D = (F[1][0]-F[0][0])*(F[2][1]-F[0][1]) - (F[1][1]-F[0][1])*(F[2][0]-F[0][0])
        assert np.sign(orient(a, b, c)) == (D > 0) - (D < 0)

def test_delaunay():
    for s in range(20):
        P = np.random.default_rng(s).random((150, 2))
        S = {tuple(sorted(t)) for t in SP(P).simplices.tolist()}
        assert {tuple(sorted(t)) for t in triangulos(delaunay(pts(P))).tolist()} == S

def test_grade():
    P = pts([(i, j) for i in range(9) for j in range(9)])
    for s in range(5):
        random.Random(s).shuffle(P); op = delaunay(P)
        assert len(triangulos(op)) == 128
        assert all(no_circulo(P[a], P[b], P[c], P[op[b, a]]) <= 0 for (a, b), c in op.items() if (b, a) in op)

def test_restrita():
    for s in range(60):
        r = np.random.default_rng(s); P = pts(r.random((60, 2))); S = []
        for _ in range(60):
            u, v = map(int, r.choice(60, 2, replace=False))
            if not any(cruza(P, u, v, *e) for e in S) and {u, v} not in map(set, S): S.append((u, v))
        op = delaunay_restrita(P, S); fixas = {frozenset(e) for e in S}; T = triangulos(op)
        A = np.array(P)[T]; area = np.linalg.det(A[:, 1:] - A[:, :1]) / 2
        from scipy.spatial import ConvexHull
        assert area.min() > 0 and abs(area.sum() - ConvexHull(P).volume) < 1e-12
        assert all((u, v) in op or (v, u) in op for u, v in S)
        assert all(frozenset(e) in fixas or no_circulo(P[e[0]], P[e[1]], P[c], P[op[e[::-1]]]) <= 0
                   for e, c in op.items() if e[::-1] in op)

def test_rippa():
    r = np.random.default_rng(5); P = r.random((7, 2)); p = pts(P); D = delaunay(p)
    from estrutura import troca
    vistos, fila = set(), [dict(D)]       # todas as triangulações, por trocas
    chave = lambda op: tuple(map(tuple, triangulos(op).tolist()))
    vistos.add(chave(D)); i = 0
    while i < len(fila):
        op = fila[i]; i += 1
        for a, b in [e for e in op if e[0] < e[1] and e[::-1] in op]:
            if cruza(p, a, b, op[a, b], op[b, a]):
                q = dict(op); troca(q, a, b)
                if chave(q) not in vistos: vistos.add(chave(q)); fila.append(q)
    for _ in range(20):
        z = r.normal(size=7); E = [energia(P, z, np.array(t)) for t in vistos]
        assert energia(P, z, triangulos(D)) <= min(E) + 1e-9
    assert len(vistos) > 20

def test_fecho():
    from fecho_convexo import fecho_convexo
    from scipy.spatial import ConvexHull
    for s in range(10):
        P = np.random.default_rng(s).random((80, 2)); f = fecho_convexo(pts(P)); g = ConvexHull(P).vertices.tolist()
        k = g.index(f[0]); assert f == g[k:] + g[:k]
