from collections import deque
import math
from delaunay3 import Delaunay3, faces
from orient3 import soma3


def esfera(a, b, c, d):
    """Centro e raio da esfera por quatro pontos."""
    M = [[x - y for x, y in zip(p, a)] for p in (b, c, d)]
    q = [sum(x * x for x in m) / 2 for m in M]
    D = soma3(*M) or 1e-30           # quase coplanares
    v = [soma3(*([*m[:k], q[i], *m[k+1:]]
                 for i, m in enumerate(M))) / D
         for k in range(3)]
    c = tuple(x + y for x, y in zip(a, v))
    return c, math.hypot(*v)


def raiz(f, p, q):
    """Ponto do segmento pq em que f muda de sinal."""
    s = f(p) < 0
    for _ in range(40):
        m = tuple((x + y) / 2 for x, y in zip(p, q))
        p, q = (m, q) if (f(m) < 0) == s else (p, m)
    return m


def refina3(f, X, raio, hs, hv, B=2.0):
    """Malha do sólido f < 0, contido na bola de raio
    dado, a partir de pontos X da superfície. hs: maior
    raio das bolas da superfície; hv: maior circunraio; B:
    maior razão entre circunraio e menor aresta."""
    D = Delaunay3(raio)
    E, S, exame, ruins = {}, {}, deque(), deque()

    def insere(p, cav=None):
        cav = cav or D.cavidade(p)
        for t in cav[0]:
            E.pop(frozenset(t), None)
            for g, _ in faces(t):
                S.pop(frozenset(g), None)
        novos = D.insere(p, cav)
        for t in novos:
            c, R = esfera(*(D.P[i] for i in t))
            E[frozenset(t)] = c, R, f(c) < 0
            l = min(math.dist(D.P[i], D.P[j])
                    for i in t for j in t if i < j)
            if f(c) < 0 and (R > B * l or R > hv):
                ruins.append(t)
        for t in novos:
            for g, _ in faces(t):
                v, k = D.vizinho(g), frozenset(g)
                if v is None:
                    continue
                c, _, a = E[frozenset(t)]
                d, _, b = E[frozenset(v)]
                if a != b:       # o dual cruza a superfície
                    m = raiz(f, c, d)
                    S[k] = m, math.dist(m, D.P[g[0]])
                    if S[k][1] > hs:
                        exame.append((k, m))

    for x in X:
        insere(x)
    while exame or ruins:
        if exame:                        # regra 1
            k, m = exame.popleft()
            if k in S and S[k][0] == m:
                insere(m)
            continue
        t = ruins.popleft()              # regra 2
        if D.op.get(min(t[1:4], t[2:] + t[1:2],
                        t[3:] + t[1:3])) != t[0]:
            continue
        c = E[frozenset(t)][0]
        cav = D.cavidade(c)
        G = {frozenset(g) for u in cav[0]
             for g, _ in faces(u)}
        bola = next((S[g] for g in G if g in S and
                     math.dist(c, S[g][0]) < S[g][1]), None)
        if bola:
            ruins.append(t)
            insere(bola[0])
        else:
            insere(c, cav)
    T = [t for t in D.tetraedros() if E[frozenset(t)][2]]
    return D.P, T, list(S)
