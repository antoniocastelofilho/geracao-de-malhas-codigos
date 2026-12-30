import numpy as np
from scipy.sparse import coo_matrix, diags, bmat
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from hexa import CUBO

GAUSS = (.5 - 3**-.5 / 2, .5 + 3**-.5 / 2)


def forma(p):
    """As oito funções trilineares em p (m x 3), e as suas
    derivadas."""
    p = np.asarray(p, float)
    q = np.stack([1 - p, p], -1)            # m x 3 x 2
    b = [q[:, k][:, CUBO[:, k]] for k in range(3)]
    s = 2.0 * CUBO - 1
    D = np.stack([s[:, 0] * b[1] * b[2], b[0] * s[:, 1] * b[2],
                  b[0] * b[1] * s[:, 2]], -1)
    return b[0] * b[1] * b[2], D


def rigidez(P, H):
    """Matriz das integrais de grad . grad, com hexaedros
    trilineares."""
    K, X = 0, P[H]
    p = np.array(np.meshgrid(GAUSS, GAUSS, GAUSS))
    _, D = forma(p.reshape(3, -1).T)
    for g in D:
        J = np.einsum("vd,mve->mde", g, X)
        G = np.einsum("mde,ve->mvd", np.linalg.inv(J), g)
        w = np.linalg.det(J) / 8
        K = K + np.einsum("mvd,mud,m->mvu", G, G, w)
    i, j = np.repeat(H, 8, 1), np.tile(H, (1, 8))
    return coo_matrix((K.ravel(), (i.ravel(), j.ravel())),
                      (len(P),) * 2).tocsr()


def grade(a, h, N):
    """Fundo: cubos de lado h a partir de a."""
    I = np.indices(np.add(N, 1)).reshape(3, -1).T
    n = np.arange(len(I)).reshape(np.add(N, 1))
    H = np.stack([n[i:N[0] + i, j:N[1] + j,
                    k:N[2] + k].ravel()
                  for i, j, k in CUBO], -1)
    return a + h * I, H


def esfera_cubica(n):
    """Superfície do cubo, n x n por face, levada à
    esfera: seis blocos sem polos."""
    I = np.indices((n + 1,) * 3).reshape(3, -1).T
    s = (I == 0) | (I == n)
    u = np.flatnonzero(s.any(1))
    num = np.full(len(I), -1)
    num[u] = np.arange(len(u))
    num = num.reshape((n + 1,) * 3)
    F = []
    for d in range(3):
        for z in (0, n):
            f = num.take(z, axis=d)
            q = np.stack([f[:-1, :-1], f[1:, :-1], f[1:, 1:],
                          f[:-1, 1:]], -1).reshape(-1, 4)
            F.append(q if (z > 0) == (d != 1) else q[:, ::-1])
    X = np.tan(np.pi / 4 * (2 * I[u] / n - 1))
    return (X / np.linalg.norm(X, axis=1)[:, None],
            np.concatenate(F))


def casca(U, F, raios):
    """Hexaedros entre esferas de centro na origem."""
    k, m = len(U), len(raios)
    P = np.concatenate([r * U for r in raios])
    H = np.concatenate([np.c_[F + k*i, F + k*(i + 1)]
                        for i in range(m - 1)])
    return P, H


def acha(P, H, x, arvore, em, voltas=30):
    """Célula que contém cada ponto e os oito pesos: Newton
    nas células dos nós mais próximos."""
    perto = arvore.query(x, 4)[1]
    c = np.full(len(x), -1)
    w = np.zeros((len(x), 8))
    for tent in range(4 * em.shape[1]):
        z = np.flatnonzero(c < 0)
        if len(z) == 0:
            break
        q = em[perto[z, tent % 4], tent // 4]
        z, q = z[q >= 0], q[q >= 0]
        p, X = np.full((len(z), 3), .5), P[H[q]]
        for _ in range(voltas):
            N, D = forma(p)
            r = x[z] - np.einsum("mv,mvd->md", N, X)
            J = np.einsum("mvd,mve->med", D, X)
            p = p + np.clip(np.linalg.solve(
                J, r[..., None])[..., 0], -1, 1)
            p = np.clip(p, -1, 2)
        N, _ = forma(p)
        r = x[z] - np.einsum("mv,mvd->md", N, X)
        ok = ((p > -1e-9) & (p < 1 + 1e-9)).all(1)
        ok &= np.abs(r).max(1) < 1e-9
        c[z[ok]], w[z[ok]] = q[ok], N[ok]
    return c, w


class Chimera3:
    """Fundo de cubos (P0, H0) e a casca (P1, H1) de um
    corpo. dist: distância com sinal ao corpo; borda: nós da
    borda externa da casca; D: maior diâmetro das células.
    estado: 1 ativo, -1 receptor, 0 desligado."""

    def __init__(self, P0, H0, P1, H1, dist, borda, D):
        self.n0, self.P = len(P0), np.vstack([P0, P1])
        fora = dist(P0) < D
        e0 = np.where(fora, 0, 1)
        toca = np.unique(H0[(~fora[H0]).any(1)])
        e0[toca[fora[toca]]] = -1
        e1 = np.ones(len(P1), int)
        e1[borda] = -1
        self.estado = np.r_[e0, e1]
        self.rec = np.flatnonzero(self.estado < 0)
        self.doa = np.zeros((len(self.rec), 8), int)
        self.peso = np.zeros((len(self.rec), 8))
        ok = np.zeros(len(self.rec), bool)
        for g, (P, H, i) in enumerate(((P1, H1, len(P0)),
                                       (P0, H0, 0))):
            z = np.flatnonzero((self.rec < self.n0) == (g == 0))
            em = np.full((len(P), 16), -1)
            o = np.argsort(H.ravel(), kind="stable")
            v = H.ravel()[o]
            k = np.arange(len(v)) - np.searchsorted(v, v)
            em[v, k] = o // 8
            em = em[:, :k.max() + 1]
            c, w = acha(P, H, self.P[self.rec[z]],
                        cKDTree(P), em)
            d = H[c] + i
            ok[z] = (c >= 0) & (self.estado[d] > 0).all(1)
            self.doa[z], self.peso[z] = d, w
        self.orfaos = self.rec[~ok]
        self.K = bmat([[rigidez(P0, H0), None],
                       [None, rigidez(P1, H1)]]).tocsr()

    def resolve(self, preso, U, b=0):
        """Integral de grad u . grad v = b em cada nó ativo,
        com u = U nos nós presos."""
        n, e = len(self.P), self.estado.copy()
        e[preso] = 2
        ativo = (e == 1).astype(float)
        I = coo_matrix((self.peso.ravel(), (
            np.repeat(self.rec, 8), self.doa.ravel())), (n, n))
        s = 1 / self.K.diagonal()
        A = diags(ativo * s) @ self.K + diags(1 - ativo)
        A = A - diags((e == -1).astype(float)) @ I.tocsr()
        c = ativo * s * b
        c[e == 2] = U[e == 2]
        return splu(A.tocsc()).solve(c)
