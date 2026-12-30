"""Testes do capítulo de malhas dinâmicas: python -m pytest testes"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]/"figuras"))
from test_implicita import np, pytest
import math
from scipy.sparse import vstack
from molas import aresta, vertice, angulo, altura, volume, arestas, gradientes
from move import move, equilibrio, orientados
from interpola import interpola
from acordados import acordados
from ciclo import ciclo, menor

def malha2(n=5, g=.2):
    r = np.random.default_rng(1); P = np.array([(i, j) for j in range(n+1) for i in range(n+1)], float)/n; b = (P == 0).any(1) | (P == 1).any(1); P[~b] += g/n*(r.random(P[~b].shape)-.5); k = lambda i, j: j*(n+1)+i
    return P, np.array([t for j in range(n) for i in range(n) for t in ((k(i, j), k(i+1, j), k(i+1, j+1)), (k(i, j), k(i+1, j+1), k(i, j+1)))]), np.flatnonzero(b)

def malha3():
    from rede import rede
    P, T = rede((0, 0, 0), 1., (3, 3, 3)); T = np.array(T); u, i = np.unique(T, return_inverse=True); return np.array(P)[u], i.reshape(-1, 4)

def medidas(P, T, nome):
    X = P[T]; m = T.shape[1]
    if nome == "aresta": E = arestas(T); return np.linalg.norm(P[E[:, 1]]-P[E[:, 0]], axis=1)
    if nome == "altura": return np.concatenate([1/np.linalg.norm(gradientes(P, T)[:, i], axis=1) for i in range(m)])
    if nome == "volume": return np.linalg.det(X[:, 1:]-X[:, :1])
    o = []
    for i in range(3): u, w = X[:, (i+1) % 3]-X[:, i], X[:, (i+2) % 3]-X[:, i]; o.append(np.arctan2(u[:, 0]*w[:, 1]-u[:, 1]*w[:, 0], (u*w).sum(1)))
    return np.concatenate(o)

@pytest.mark.parametrize("D", (2, 3))
def test_linhas(D):                                    # derivadas por diferenças centradas
    P, T = malha2()[:2] if D == 2 else malha3(); d = np.random.default_rng(0).normal(size=P.shape); e = 1e-6
    for nome, f, peso in (("aresta", aresta, lambda q: q**-.5), ("altura", altura, lambda q: 1/q), ("volume", volume, lambda q: 1/q), ("angulo", angulo, lambda q: 1/np.sin(q))):
        if nome == "angulo" and D == 3: continue
        q = medidas(P, T, nome); v = (medidas(P+e*d, T, nome)-medidas(P-e*d, T, nome))/(2*e); assert np.allclose(f(P, T)@d.ravel(), v*peso(q), atol=1e-5)

def test_rotacao_e_afim():
    P, T, F = malha2(); w = np.c_[-P[:, 1], P[:, 0]]
    for f in (aresta, altura, lambda P, T: vstack([aresta(P, T), angulo(P, T), volume(P, T)])): assert np.allclose(equilibrio(f(P, T), F, w[F], 2), w)
    assert not np.allclose(equilibrio(vertice(P, T), F, w[F], 2), w)
    d = P@np.array([[.3, -.2], [.7, .1]])+(1, 2); assert np.allclose(interpola(P[F], d[F], P), d)

def test_barreira():                                   # vértice empurrado contra o lado oposto: as alturas resistem
    P, T, F = malha2(6); alvo = lambda s: P[F]*(1, 1-.97*s)*(1, 1)+np.c_[np.zeros(len(F)), .45*s*np.sin(3*np.pi*P[F][:, 0])*(P[F][:, 1])*(1-P[F][:, 1])]
    Q, s = move(P, T, F, alvo, altura, .02); assert s == 1 and orientados(Q, T)

def test_acordados():
    P, T, F = malha2(12); viz = [[] for _ in P]
    for i, j in arestas(T).tolist(): k = 1/math.dist(P[i], P[j]); viz[i].append((j, k)); viz[j].append((i, k))
    d = np.zeros((len(F), 2)); m = P[F][:, 1] == 0; d[m] = (.1, .2); x = [(0., 0.)]*len(P)
    for i, q in zip(F.tolist(), d.tolist()): x[i] = tuple(q)
    liv = sorted(set(range(len(P)))-set(F.tolist())); eta = 1e-3; acordados(viz, x, liv, F[m].tolist(), eta); x = np.array(x); W = np.zeros((len(P),)*2)
    for i in liv:
        s = sum(k for _, k in viz[i])
        for j, k in viz[i]: W[i, j] = k/s
        assert np.linalg.norm(x[i]-W[i]@x) < 2*eta
    phi = np.zeros(len(P)); phi[liv] = np.linalg.solve(np.eye(len(liv))-W[np.ix_(liv, liv)], np.ones(len(liv))); ex = equilibrio(vertice(P, T), F, d, 2); assert (np.linalg.norm(x-ex, axis=1) <= 2*eta*phi+1e-12).all()

def test_gcl():
    r = np.random.default_rng(3); t = 2*np.pi*np.arange(7)/7; P = np.c_[np.cos(t), np.sin(t)]; w = r.normal(size=P.shape); tau = .1
    area = lambda P: .5*np.sum(P[:, 0]*np.roll(P[:, 1], -1)-P[:, 1]*np.roll(P[:, 0], -1)); M = P+tau/2*w; e = np.roll(M, -1, 0)-M; n = np.c_[e[:, 1], -e[:, 0]]
    assert area(P+tau*w)-area(P) == pytest.approx(tau*np.sum(n*(w+np.roll(w, -1, 0))/2))

def test_ciclo():                                      # quadrado interno dá uma volta inteira
    from ruppert import ruppert
    P = [(-1, -1), (1, -1), (1, 1), (-1, 1), (-.3, -.3), (-.3, .3), (.3, .3), (.3, -.3)]; P, T, S = ruppert(P, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)], 20., lambda c: .15); P, T, S = map(np.array, (P, T, S)); F = np.unique(S); c = np.abs(P[F]).max(1) < .5
    def alvo(s): a = 2*math.pi*s; Q = P[F].copy(); Q[c] = Q[c]@np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]); return Q
    Q, W = ciclo(P, T, S, alvo, 72); assert orientados(Q, W) and len(W) == len(T) and np.allclose(Q[F], P[F]) and min(menor(*Q[t]) for t in W) > 10
