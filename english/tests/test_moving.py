"""Tests for the chapter on moving meshes: python -m pytest tests"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]/"figures"))
from test_implicit import np, pytest
import math
from scipy.sparse import vstack
from springs import edge, vertex, angle, height, volume, edges, gradients
from move import move, equilibrium, oriented
from interpolate_rbf import interpolate_rbf
from awake import awake
from cycle import cycle, smallest

def mesh2(n=5, g=.2):
    r = np.random.default_rng(1); P = np.array([(i, j) for j in range(n+1) for i in range(n+1)], float)/n; b = (P == 0).any(1) | (P == 1).any(1); P[~b] += g/n*(r.random(P[~b].shape)-.5); k = lambda i, j: j*(n+1)+i
    return P, np.array([t for j in range(n) for i in range(n) for t in ((k(i, j), k(i+1, j), k(i+1, j+1)), (k(i, j), k(i+1, j+1), k(i, j+1)))]), np.flatnonzero(b)

def mesh3():
    from lattice import lattice
    P, T = lattice((0, 0, 0), 1., (3, 3, 3)); T = np.array(T); u, i = np.unique(T, return_inverse=True); return np.array(P)[u], i.reshape(-1, 4)

def measures(P, T, name):
    X = P[T]; m = T.shape[1]
    if name == "edge": E = edges(T); return np.linalg.norm(P[E[:, 1]]-P[E[:, 0]], axis=1)
    if name == "height": return np.concatenate([1/np.linalg.norm(gradients(P, T)[:, i], axis=1) for i in range(m)])
    if name == "volume": return np.linalg.det(X[:, 1:]-X[:, :1])
    o = []
    for i in range(3): u, w = X[:, (i+1) % 3]-X[:, i], X[:, (i+2) % 3]-X[:, i]; o.append(np.arctan2(u[:, 0]*w[:, 1]-u[:, 1]*w[:, 0], (u*w).sum(1)))
    return np.concatenate(o)

@pytest.mark.parametrize("D", (2, 3))
def test_rows(D):                                    # derivatives by centered differences
    P, T = mesh2()[:2] if D == 2 else mesh3(); d = np.random.default_rng(0).normal(size=P.shape); e = 1e-6
    for name, f, weight in (("edge", edge, lambda q: q**-.5), ("height", height, lambda q: 1/q), ("volume", volume, lambda q: 1/q), ("angle", angle, lambda q: 1/np.sin(q))):
        if name == "angle" and D == 3: continue
        q = measures(P, T, name); v = (measures(P+e*d, T, name)-measures(P-e*d, T, name))/(2*e); assert np.allclose(f(P, T)@d.ravel(), v*weight(q), atol=1e-5)

def test_rotation_and_affine():
    P, T, F = mesh2(); w = np.c_[-P[:, 1], P[:, 0]]
    for f in (edge, height, lambda P, T: vstack([edge(P, T), angle(P, T), volume(P, T)])): assert np.allclose(equilibrium(f(P, T), F, w[F], 2), w)
    assert not np.allclose(equilibrium(vertex(P, T), F, w[F], 2), w)
    d = P@np.array([[.3, -.2], [.7, .1]])+(1, 2); assert np.allclose(interpolate_rbf(P[F], d[F], P), d)

def test_barrier():                                   # vertex pushed against the opposite side: the heights resist
    P, T, F = mesh2(6); target = lambda s: P[F]*(1, 1-.97*s)*(1, 1)+np.c_[np.zeros(len(F)), .45*s*np.sin(3*np.pi*P[F][:, 0])*(P[F][:, 1])*(1-P[F][:, 1])]
    Q, s = move(P, T, F, target, height, .02); assert s == 1 and oriented(Q, T)

def test_awake():
    P, T, F = mesh2(12); nbr = [[] for _ in P]
    for i, j in edges(T).tolist(): k = 1/math.dist(P[i], P[j]); nbr[i].append((j, k)); nbr[j].append((i, k))
    d = np.zeros((len(F), 2)); m = P[F][:, 1] == 0; d[m] = (.1, .2); x = [(0., 0.)]*len(P)
    for i, q in zip(F.tolist(), d.tolist()): x[i] = tuple(q)
    fre = sorted(set(range(len(P)))-set(F.tolist())); eta = 1e-3; awake(nbr, x, fre, F[m].tolist(), eta); x = np.array(x); W = np.zeros((len(P),)*2)
    for i in fre:
        s = sum(k for _, k in nbr[i])
        for j, k in nbr[i]: W[i, j] = k/s
        assert np.linalg.norm(x[i]-W[i]@x) < 2*eta
    phi = np.zeros(len(P)); phi[fre] = np.linalg.solve(np.eye(len(fre))-W[np.ix_(fre, fre)], np.ones(len(fre))); ex = equilibrium(vertex(P, T), F, d, 2); assert (np.linalg.norm(x-ex, axis=1) <= 2*eta*phi+1e-12).all()

def test_gcl():
    r = np.random.default_rng(3); t = 2*np.pi*np.arange(7)/7; P = np.c_[np.cos(t), np.sin(t)]; w = r.normal(size=P.shape); tau = .1
    area = lambda P: .5*np.sum(P[:, 0]*np.roll(P[:, 1], -1)-P[:, 1]*np.roll(P[:, 0], -1)); M = P+tau/2*w; e = np.roll(M, -1, 0)-M; n = np.c_[e[:, 1], -e[:, 0]]
    assert area(P+tau*w)-area(P) == pytest.approx(tau*np.sum(n*(w+np.roll(w, -1, 0))/2))

def test_cycle():                                      # inner square makes a full turn
    from ruppert import ruppert
    P = [(-1, -1), (1, -1), (1, 1), (-1, 1), (-.3, -.3), (-.3, .3), (.3, .3), (.3, -.3)]; P, T, S = ruppert(P, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)], 20., lambda c: .15); P, T, S = map(np.array, (P, T, S)); F = np.unique(S); c = np.abs(P[F]).max(1) < .5
    def target(s): a = 2*math.pi*s; Q = P[F].copy(); Q[c] = Q[c]@np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]); return Q
    Q, W = cycle(P, T, S, target, 72); assert oriented(Q, W) and len(W) == len(T) and np.allclose(Q[F], P[F]) and min(smallest(*Q[t]) for t in W) > 10
