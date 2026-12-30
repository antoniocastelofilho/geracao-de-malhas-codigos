import numpy as np
from scipy.sparse import block_diag, coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from transforma import det, matriz


def casca(C, s):
    """Malha em volta da curva fechada C, em sentido
    anti-horário: a curva levada às distâncias s, na
    direção da normal."""
    t = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    n = np.stack([t[:, 1], -t[:, 0]], -1)
    n = n / np.linalg.norm(n, axis=1)[:, None]
    return C[:, None] + np.asarray(s)[:, None] * n[:, None]


def distancia(C, P):
    """Distância dos pontos P ao polígono C, com sinal
    negativo do lado de dentro."""
    a, v = C, np.roll(C, -1, 0) - C
    w = P[..., None, :] - a
    t = np.clip((w * v).sum(-1) / (v * v).sum(-1), 0, 1)
    d = np.linalg.norm(w - t[..., None] * v, axis=-1)
    z = w[..., 1]
    sobe = (z >= 0) & (z < v[:, 1])
    desce = (z < 0) & (z >= v[:, 1])
    s = det(np.broadcast_to(v, w.shape), w)
    volta = (sobe & (s > 0)).sum(-1) - (
        desce & (s < 0)).sum(-1)
    return np.where(volta != 0, -1, 1) * d.min(-1)


def acha(X, anel, P, voltas=40):
    """Célula da grade X em que está cada ponto de P: os
    índices dos quatro cantos, os pesos e se foi achada."""
    m, n = X.shape[:2]
    k = cKDTree(X.reshape(-1, 2)).query(P)[1]
    s = np.stack([k // n, k % n], -1) + 1e-3
    fim = np.array([m if anel else m - 1, n - 1])
    for _ in range(voltas):
        if anel:
            s[:, 0] %= m
        s = np.clip(s, 0, fim)
        q = np.minimum(s.astype(int), fim - 1)
        a, b = (s - q).T
        i, j = q.T
        k = np.stack([i * n + j, (i + 1) % m * n + j,
                      (i + 1) % m * n + j + 1,
                      i * n + j + 1], -1)
        w = np.stack([(1 - a) * (1 - b), a * (1 - b),
                      a * b, (1 - a) * b], -1)
        c = X.reshape(-1, 2)[k]
        r = P - (w[..., None] * c).sum(1)
        u = c[:, 1] - c[:, 0], c[:, 2] - c[:, 3]
        v = c[:, 3] - c[:, 0], c[:, 2] - c[:, 1]
        u = u[0] * (1 - b)[:, None] + u[1] * b[:, None]
        v = v[0] * (1 - a)[:, None] + v[1] * a[:, None]
        J = det(u, v)
        if np.all(np.abs(r) < 1e-12):
            break
        d = np.stack([det(r, v) / J, det(u, r) / J], -1)
        s = s + np.clip(d, -1, 1)
    return k, w, np.abs(r).max(1) < 1e-9


class Chimera:
    """Um fundo X0, retangular, e uma casca para cada corpo.
    estado: 2 contorno, 1 ativo, -1 receptor, 0 desligado.
    D: diâmetro da maior célula. O fundo é cortado a menos
    de corte dos corpos (de D, se não for dado)."""

    def __init__(self, X0, cascas, D, corte=None):
        self.X = [np.asarray(X0, float), *cascas]
        self.P = np.concatenate(
            [X.reshape(-1, 2) for X in self.X])
        t = [0] + [X[..., 0].size for X in self.X]
        self.ini, E = np.cumsum(t), []
        for g, X in enumerate(self.X):
            d = np.array([distancia(Y[:, 0], X)
                          for Y in cascas])
            if g == 0:
                fora = d.min(0) < (corte or D)
                e = np.full(fora.shape, 2)
                e[1:-1, 1:-1] = 1
            else:
                propria = d[g - 1].copy()
                d[g - 1] = np.inf
                fora = d.min(0) < propria - 2 * D
                e = np.ones(fora.shape, int)
                e[:, 0], e[:, -1] = 2, -1
            e[fora] = 0
            perto = np.pad(e > 0, 1)
            if g:
                perto[0], perto[-1] = perto[-2], perto[1]
            perto = sum(np.roll(perto, (i, j), (0, 1))
                        for i in (-1, 0, 1)
                        for j in (-1, 0, 1))[1:-1, 1:-1]
            e[fora & (perto > 0)] = -1
            E.append(e.ravel())
        self.estado = np.concatenate(E)
        self._doadores()

    def _doadores(self):
        """Para cada receptor, quatro nós ativos de outra
        malha. Os corpos têm preferência sobre o fundo."""
        r = np.flatnonzero(self.estado < 0)
        self.rec = r
        self.doa = np.zeros((len(r), 4), int)
        self.peso = np.zeros((len(r), 4))
        falta = np.ones(len(r), bool)
        dono = np.searchsorted(self.ini, r, "right") - 1
        for g in [*range(1, len(self.X)), 0]:
            z = np.flatnonzero(falta & (dono != g))
            if len(z) == 0:
                continue
            k, w, ok = acha(self.X[g], g > 0, self.P[r[z]])
            k = k + self.ini[g]
            ok &= (self.estado[k] > 0).all(1)
            z, k, w = z[ok], k[ok], w[ok]
            self.doa[z], self.peso[z] = k, w
            falta[z] = False
        self.orfaos = r[falta]

    def sistema(self):
        """Matriz do sistema e área de cada nó ativo."""
        M = [matriz(X, g > 0) for g, X in enumerate(self.X)]
        A = block_diag([B for B, _ in M]).tocsr()
        a = np.concatenate([F for _, F in M])
        a[self.estado != 1] = 0
        n, s = len(a), np.zeros(len(a))
        s[a > 0] = 1 / a[a > 0]
        T = coo_matrix(
            (self.peso.ravel(),
             (np.repeat(self.rec, 4), self.doa.ravel())),
            (n, n))
        return diags(s) @ A + T, a

    def resolve(self, U, f=0):
        """lap u = f nos nós ativos, com os valores do
        contorno em U, com uma ou várias colunas."""
        if len(self.orfaos):
            raise ValueError("há receptores órfãos")
        A, _ = self.sistema()
        e = self.estado
        A = A - diags((e != 1).astype(float))
        b = np.where(e == 1, f, np.where(e == 2, -U.T, 0)).T
        return splu(A.tocsc()).solve(b)


def deriva(X, anel, V):
    """Matriz da derivada na direção V, nos nós internos."""
    m, n = X.shape[:2]
    N = np.arange(m * n).reshape(m, n)
    if anel:
        X, N, V = (np.concatenate([Y[-1:], Y, Y[:1]])
                   for Y in (X, N, V))
    a = (X[2:, 1:-1] - X[:-2, 1:-1]) / 2
    b = (X[1:-1, 2:] - X[1:-1, :-2]) / 2
    v, J = V[1:-1, 1:-1], 2 * det(a, b)
    p, q, c = det(v, b) / J, det(a, v) / J, N[1:-1, 1:-1]
    return coo_matrix(
        (np.concatenate([p, -p, q, -q]).ravel(),
         (np.tile(c, (4, 1)).ravel(), np.concatenate(
             [N[2:, 1:-1], N[:-2, 1:-1],
              N[1:-1, 2:], N[1:-1, :-2]]).ravel())),
        (m * n, m * n)).tocsr()


def passo(A, u, B, tau, f, U):
    """Um passo implícito de u_t = lap u + f, do sistema A
    para o B, em que os corpos se moveram. U: contorno."""
    u = u.copy()
    novo = np.flatnonzero((B.estado == 1) & (A.estado == 0))
    for g in range(1, len(A.X)):
        k, w, ok = acha(A.X[g], True, A.P[novo])
        ok &= (A.estado[k + A.ini[g]] != 0).all(1)
        k, w = k[ok] + A.ini[g], w[ok]
        u[novo[ok]] = (w * u[k]).sum(1)
    M, _ = B.sistema()
    e = B.estado
    G = [deriva(Y, g > 0, (Y - X) / tau)
         for g, (X, Y) in enumerate(zip(A.X, B.X))]
    G = diags((e == 1).astype(float)) @ block_diag(G)
    S = diags((e == 1) / tau + (e != 1)) - M - G
    b = np.where(e == 1, u / tau + f,
                 np.where(e == 2, U, 0))
    return splu(S.tocsc()).solve(b)
