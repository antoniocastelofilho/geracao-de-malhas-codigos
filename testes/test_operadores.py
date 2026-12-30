"""Testes do capítulo de operadores em superfícies: python -m pytest testes"""
from test_implicita import euler, np, pytest
from test_nuvens import esfera
from test_dinamicas import malha2, malha3
from scipy.spatial import ConvexHull
from laplace import laplaciano, curvatura, fluxo, taubin, edita
from otimo import qualidades, melhor_ponto, otimiza
from lloyd import lloyd
from remalha import remalha

def bola(n):
    X = esfera(n); T = ConvexHull(X).simplices; m = np.einsum("ij,ij->i", np.cross(X[T[:, 1]]-X[T[:, 0]], X[T[:, 2]]-X[T[:, 0]]), X[T[:, 0]]) < 0; T[m] = T[m][:, ::-1]; return X, T
def area(P, T): return np.linalg.norm(np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]), axis=1).sum()/2

def test_laplaciano():
    X, T = bola(200); P = X*np.random.default_rng(0).uniform(.8, 1.2, (200, 1)); S, m = laplaciano(P, T); assert m.sum() == pytest.approx(area(P, T)) and np.allclose(S@np.ones(200), 0) and np.linalg.eigvalsh(S.toarray())[1] > 1e-3
    d = np.random.default_rng(1).normal(size=P.shape); e = 1e-5; assert (area(P+e*d, T)-area(P-e*d, T))/(2*e) == pytest.approx(np.sum((S@P)*d), rel=1e-6)   # gradiente da área
    for tau in (1e-3, .1, 10.):
        Y = fluxo(P, T, tau); assert area(Y, T) <= area(P, T)-np.sum(m*((Y-P)**2).sum(1))/(2*tau)+1e-9 and np.allclose(m@Y, m@P)
    X, T = bola(2000); assert np.median(np.abs(curvatura(X, T)-1)) < .02
    Q, W, F = malha2(); S, _ = laplaciano(Q, W); assert np.allclose(np.delete(S@Q, F, 0), 0)

def test_taubin_edita():
    X, T = bola(400); P = X*(1+.03*np.random.default_rng(0).normal(size=(400, 1))); Y = taubin(P, T); s = lambda Z: np.linalg.norm(Z, axis=1).std(); assert s(Y) < .5*s(P)
    a = np.arange(10); assert np.allclose(edita(P, T, a, P[a]+(1, 2, 3)), P+(1, 2, 3))

@pytest.mark.parametrize("n", (2, 3))
def test_melhor_ponto(n):
    g = np.random.default_rng(n)
    for _ in range(5):
        if n == 2: t = np.sort(g.random(7))*2*np.pi; V = np.c_[np.cos(t), np.sin(t)]*g.uniform(.6, 1.4, (7, 1)); E = np.stack([V, np.roll(V, -1, 0)], 1)
        else: X, T = bola(12); V = X*g.uniform(.7, 1.3, (12, 1)); E = V[T]
        if qualidades(E, np.zeros(n))[0].min() < 0: E = E[:, ::-1]
        y, q = melhor_ponto(E, np.zeros(n), 150); assert q >= qualidades(E, np.zeros(n))[0].min() and qualidades(E, y)[0].min() == pytest.approx(q)
        Z = y+g.normal(size=(3000, n))*10.**g.uniform(-4, 0, (3000, 1)); assert max(qualidades(E, z)[0].min() for z in Z) <= q+1e-3
        q0, D = qualidades(E, .1*np.ones(n)); i = q0.argmin(); melhores = [z for z in Z if qualidades(E, z)[0].min() > q0[i]]; assert all(D[i]@(z-.1) > 0 for z in melhores)

def test_otimiza():
    for P, T in (malha2(6, .9)[:2], malha3()):
        n = P.shape[1]; c = {}
        for t in T.tolist():
            for i in range(n+1): f = frozenset(t[:i]+t[i+1:]); c[f] = c.get(f, 0)+1
        b = {v for f, k in c.items() if k == 1 for v in f}; L = sorted(set(range(len(P)))-b); V = lambda P: np.linalg.det(P[T[:, 1:]]-P[T[:, :1]]); X = P.copy(); X[L] += np.random.default_rng(1).normal(size=X[L].shape)*.12*(1/6 if n == 2 else 1); Y = otimiza(X, T, L, 4); assert V(Y).min() > 0 and V(Y).min() >= V(X).min()*.2 and np.allclose(np.delete(Y, L, 0), np.delete(P, L, 0))

def test_lloyd():
    m = (np.indices((100, 100)).reshape(2, -1).T+.5)/100; X, e = lloyd(np.random.default_rng(0).random((20, 2)), m, np.ones(len(m)), 400); assert (np.diff(e) <= 1e-15).all() and e[-1] == e[-2]

def test_remalha():
    X, T = bola(300); g = np.random.default_rng(0); P = X+.05*g.normal(size=X.shape); P /= np.linalg.norm(P, axis=1)[:, None]; Q, W = remalha(P, T, .25, lambda x: x/np.linalg.norm(x), 6); assert euler(None, W) == 2 and np.allclose(np.linalg.norm(Q, axis=1), 1)
    A = Q[W]; l = np.stack([np.linalg.norm(A[:, i]-A[:, i-1], axis=1) for i in range(3)]); assert l.min() > .12 and l.max() < .4 and (4*3**.5*np.linalg.norm(np.cross(A[:, 1]-A[:, 0], A[:, 2]-A[:, 0]), axis=1)/2/(l**2).sum(0)).min() > .6
