"""Testes do capítulo de modelagem implícita: python -m pytest testes"""
import sys, pathlib, math, random, itertools
AQUI = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(AQUI / "python"), str(AQUI / "figuras")]
import numpy as np, pytest
from kuhn import simplexo, localiza, pivota, grade
from marcha import corta
from cubos import cubos_marchantes
from continua import continua
from j1a import J1a, malha, simplexos

def euler(P, T):
    """Confere que a superfície é fechada e orientada, e devolve a característica de Euler."""
    E = [(int(t[i]), int(t[i-2])) for t in T for i in range(3)]
    assert len(E) == len(set(E))
    s = set(E); assert all((b, a) in s for a, b in E)
    return len(np.unique(T)) - len(E)//2 + len(T)

def test_k1():
    r = random.Random(0)
    for n in (2, 3, 5):
        for _ in range(100):
            x = np.array([r.uniform(-5, 5) for _ in range(n)]); v, p, l = localiza(x)
            assert l.min() >= 0 and np.allclose(l @ np.array(simplexo(v, p)), x)
            for i in range(n+1):
                q = pivota(v, p, i); assert len(set(simplexo(*q)) & set(simplexo(v, p))) == n and q != (v, p)
                assert any(pivota(*q, j) == (v, p) for j in range(n+1))

def test_superficies():
    esf = lambda x: np.linalg.norm(x, axis=1) - 1
    toro = lambda x: np.hypot(np.hypot(x[:, 0], x[:, 1]) - .8, x[:, 2]) - .35
    for f, chi in ((esf, 2), (toro, 0)):
        a, h, N = (-1.31,)*3, .131, (20,)*3
        V, S = grade(a, h, N); P, T = corta(V, S, f(V)); assert euler(P, T) == chi
        Q, U = cubos_marchantes(f, a, h, N); assert euler(Q, U) == chi
        for X, Y in ((P, T), (Q, U)):                    # volume orientado para fora
            v = np.einsum("ij,ij->i", X[Y[:, 0]], np.cross(X[Y[:, 1]], X[Y[:, 2]])).sum()/6
            assert v == pytest.approx(4*math.pi/3 if chi else 2*math.pi**2*.8*.35**2, rel=.03)

def test_cubos_ambiguos():                              # valores sorteados: todas as configurações
    g = np.random.default_rng(1)
    for _ in range(20):
        F = -np.ones((8, 8, 8)); F[1:-1, 1:-1, 1:-1] = g.normal(size=(6, 6, 6))
        f = lambda x: F[tuple(np.rint(x).astype(int).T)]
        P, T = cubos_marchantes(f, (0, 0, 0), 1, (7,)*3); euler(P, T)

def test_continua():
    F = lambda x: x @ x - 1
    P, C, n = continua(F, (-1.31,)*3, .131, (1, 0, 0)); V, S = grade((-1.31,)*3, .131, (20,)*3); Q, _ = corta(V, S, np.sum(V**2, 1) - 1)
    assert len(P) == len(Q) and n < len(V)/2
    G = lambda x: np.array([x[0]**2 + x[1]**2 - 1, x[2]**2 + x[3]**2 - 1])      # toro em R^4
    P, C, n = continua(G, (-1.53,)*4, .51, (1, 0, 1, 0)); assert np.abs(np.array([G(p) for p in P])).max() < .51**2*2

def test_j1a():
    assert len(simplexos(2)) == 8 and len(simplexos(3)) == 48 and len(simplexos(3, {frozenset({1}), *(frozenset({1, s*k}) for s in (1, -1) for k in (2, 3))})) == 80
    r = random.Random(4)
    for m, n in ((2, 3), (3, 2)):
        for _ in range(4):
            J = J1a((n,)*m, (0.,)*m, 1.); J.refina(lambda c, s: r.random() < .35, 3); V, S = malha(J)
            X = V[S]; v = np.abs(np.linalg.det(X[:, 1:] - X[:, :1]))/math.factorial(m); assert v.min() > 0 and v.sum() == pytest.approx(n**m)
            c = {}
            for t in S.tolist():
                for i in range(m+1): k = tuple(sorted(t[:i]+t[i+1:])); c[k] = c.get(k, 0)+1
            assert max(c.values()) == 2
            assert all(any(len({V[a][k] for a in s}) == 1 and V[s[0]][k] in (0, n) for k in range(m)) for s, q in c.items() if q == 1)
