import numpy as np

# cantos na ordem de mate3: base e topo, anti-horários
CUBO = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                 (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
# cada canto e os seus três vizinhos, com volume positivo
QUINAS = np.array([(0, 1, 3, 4), (1, 2, 0, 5), (2, 3, 1, 6),
                   (3, 0, 2, 7), (4, 7, 5, 0), (5, 4, 6, 1),
                   (6, 5, 7, 2), (7, 6, 4, 3)])
LADOS = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def coeficientes(X):
    """Os 27 coeficientes de Bernstein do jacobiano de cada
    hexaedro X[m]. Se são positivos, o jacobiano é positivo
    em toda a célula."""
    Y = np.empty((len(X), 2, 2, 2, 3))
    for v, (i, j, k) in enumerate(CUBO):
        Y[:, i, j, k] = X[:, v]
    a, b, c = (np.diff(Y, axis=d) for d in (1, 2, 3))
    C = np.zeros((len(X), 3, 3, 3))
    peso = np.array([1, 2, 1])           # quantos pares somam
    for j, k, i, l, m, n in np.ndindex(*[2] * 6):
        d = np.einsum("mi,mi->m", a[:, 0, j, k], np.cross(
            b[:, i, 0, l], c[:, m, n, 0]))
        C[:, i + m, j + n, k + l] += d
    return C / (peso[:, None, None] * peso[:, None] * peso)


def quinas(H):
    """Os oito tetraedros dos cantos de cada hexaedro."""
    return np.asarray(H)[:, QUINAS].reshape(-1, 4)


def nota(P, H):
    """Menor jacobiano escalado dos cantos de cada célula:
    1 no cubo, negativo se um canto está do avesso."""
    X = P[quinas(H)]
    E = X[:, 1:] - X[:, :1]
    s = np.linalg.det(E) / np.prod(
        np.linalg.norm(E, axis=2), axis=1)
    return s.reshape(-1, 8).min(1)


def varre(X, Q, C, N1, N2):
    """Leva a malha plana X, Q pela curva de pontos C; N1 e
    N2 são os eixos do plano em cada ponto."""
    n, m = len(X), len(C)
    P = C[:, None] + (X[:, :1] * N1[:, None]
                      + X[:, 1:] * N2[:, None])
    H = np.concatenate([np.c_[Q + n*i, Q + n*(i + 1)]
                        for i in range(m - 1)])
    return P.reshape(-1, 3), H


def em_quatro(P, T):
    """Cada tetraedro dividido em quatro hexaedros."""
    T, partes, n = np.asarray(T), [P], len(P)

    def novos(S):
        nonlocal n
        U, i = np.unique(np.sort(S, 1), axis=0,
                         return_inverse=True)
        partes.append(P[U].mean(1))
        n += len(U)
        return n - len(U) + i.ravel()

    par = [(i, j) for i in range(4) for j in range(i)]
    trio = [tuple({0, 1, 2, 3} - {i}) for i in range(4)]
    k = len(T)
    e = novos(np.vstack([T[:, p] for p in par])).reshape(6, k)
    f = novos(np.vstack([T[:, t] for t in trio])).reshape(4, k)
    o = novos(T)
    e = {frozenset(p): e[i] for i, p in enumerate(par)}
    H = []
    for a, b, c, d in ((0, 1, 2, 3), (1, 0, 3, 2),
                       (2, 3, 0, 1), (3, 2, 1, 0)):
        E = lambda x: e[frozenset((a, x))]
        H.append(np.c_[T[:, a], E(b), f[d], E(c),
                       E(d), f[c], o, f[b]])
    return np.vstack(partes), np.vstack(H)


def bordo(H):
    """Faces que pertencem a uma só célula."""
    F = np.vstack([np.asarray(H)[:, f] for f in LADOS])
    _, i, n = np.unique(np.sort(F, 1), axis=0,
                        return_inverse=True,
                        return_counts=True)
    return F[n[i.ravel()] == 1]


def folhas(H):
    """Classe de cada aresta: a mesma para as quatro
    arestas paralelas de cada célula."""
    H = np.asarray(H)
    par = ((0, 1, 3, 2, 4, 5, 7, 6), (0, 3, 1, 2, 4, 7, 5, 6),
           (0, 4, 1, 5, 2, 6, 3, 7))
    A = np.stack([H[:, p].reshape(-1, 4, 2) for p in par], 1)
    U, i = np.unique(np.sort(A.reshape(-1, 2), 1), axis=0,
                     return_inverse=True)
    pai = np.arange(len(U))

    def raiz(x):
        while pai[x] != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    for g in i.reshape(-1, 4).tolist():
        r = raiz(g[0])
        for x in g[1:]:
            pai[raiz(x)] = r
    return U, np.array([raiz(x) for x in range(len(U))])


def grade(f, a, h, N, margem=0.35):
    """Cubos de lado h bem dentro de f < 0, sem os que só se
    tocam por uma aresta ou um vértice."""
    I = np.indices(np.add(N, 1)).reshape(3, -1).T
    dentro = f(a + h * I) < -margem * h
    D = dentro.reshape(np.add(N, 1))
    c = np.ones(N, bool)
    for i, j, k in CUBO:
        c &= D[i:N[0] + i, j:N[1] + j, k:N[2] + k]
    while True:                    # o bordo é uma superfície?
        B = np.pad(c, 1).astype(int)
        V = np.stack([B[i:i + N[0] + 1, j:j + N[1] + 1,
                        k:k + N[2] + 1]
                      for i, j, k in CUBO], -1)
        ruim = _solta(V)
        tira = np.zeros_like(c)
        for i, j, k in CUBO:
            tira |= ruim[i:N[0] + i, j:N[1] + j, k:N[2] + k]
        if not (tira & c).any():
            break
        c &= ~tira
    n = np.arange(D.size).reshape(D.shape)
    H = np.stack([n[i:N[0] + i, j:N[1] + j, k:N[2] + k][c]
                  for i, j, k in CUBO], -1)
    u, H = np.unique(H, return_inverse=True)
    return a + h * I[u], H.reshape(-1, 8)


def _solta(V):
    """Vértices em que as células presentes, ou as que
    faltam, não estão ligadas por faces."""
    viz = [[w for w in range(8)
            if abs(CUBO[v] - CUBO[w]).sum() == 1]
           for v in range(8)]

    def ligado(s):
        if not s:
            return True
        visto, pilha = {min(s)}, [min(s)]
        while pilha:
            for w in viz[pilha.pop()]:
                if w in s and w not in visto:
                    visto.add(w)
                    pilha.append(w)
        return visto == s

    tab = np.array([not (ligado({v for v in range(8)
                                 if m >> v & 1})
                         and ligado({v for v in range(8)
                                     if not m >> v & 1}))
                    for m in range(256)])
    return tab[(V << np.arange(8)).sum(-1)]


def reveste(P, H, projeta):
    """Uma célula sobre cada face do bordo, até a
    superfície."""
    F = bordo(H)
    u, i = np.unique(F, return_inverse=True)
    G = i.reshape(-1, 4) + len(P)
    return (np.vstack([P, projeta(P[u])]),
            np.vstack([H, np.c_[F, G]]),
            np.arange(len(P), len(P) + len(u)))
