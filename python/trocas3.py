import math
from collections import deque


def nota(P, t):
    """Menor seno dos diedros de um tetraedro, ou menos 1 se
    o volume não é positivo."""
    a, b, c, d = (P[i] for i in t)
    s = lambda p, q: (q[0]-p[0], q[1]-p[1], q[2]-p[2])
    x = lambda u, v: (u[1]*v[2] - u[2]*v[1],
                      u[2]*v[0] - u[0]*v[2],
                      u[0]*v[1] - u[1]*v[0])
    e = lambda u, v: u[0]*v[0] + u[1]*v[1] + u[2]*v[2]
    ab, ac, ad, bc, bd = s(a, b), s(a, c), s(a, d), s(b, c), s(
        b, d)
    v = e(x(ab, ac), ad)
    if v <= 0:
        return -1.0
    cd = s(c, d)
    n = [math.sqrt(e(w, w)) for w in (
        x(bc, bd), x(ac, ad), x(ab, ad), x(ab, ac))]
    r = 1.0          # sen = 6V l / (produto das duas normais)
    for l, i, j in ((cd, 0, 1), (bd, 0, 2), (bc, 0, 3),
                    (ad, 1, 2), (ac, 1, 3), (ab, 2, 3)):
        r = min(r, v * math.sqrt(e(l, l)) / (n[i] * n[j]))
    return r


def trocas(P, T):
    """Troca dois tetraedros por três, ou três por dois,
    enquanto isso aumenta a menor nota do grupo."""
    P = [tuple(map(float, p)) for p in P]
    T = {i: tuple(map(int, t)) for i, t in enumerate(T)}
    Q = {i: nota(P, t) for i, t in T.items()}
    em, novo, feitas = {}, len(T), 0

    def poe(t):
        nonlocal novo
        T[novo], Q[novo] = t, nota(P, t)
        for v in t:
            em.setdefault(v, set()).add(novo)
        novo += 1
        return novo - 1

    def tira(i):
        for v in T.pop(i):
            em[v].discard(i)
        del Q[i]

    for i, t in T.items():
        for v in t:
            em.setdefault(v, set()).add(i)

    def tenta(i):
        t = T[i]
        for k in range(4):                    # dois por três
            f = [v for v in t if v != t[k]]
            g = (em[f[0]] & em[f[1]] & em[f[2]]) - {i}
            if not g:
                continue
            j = g.pop()
            d = t[k]
            e = next(v for v in T[j] if v not in f)
            N = [tuple(e if v == x else v for v in t)
                 for x in f]
            if min(nota(P, n) for n in N) > min(Q[i], Q[j]):
                return (i, j), N
        for x in range(4):                    # três por dois
            for y in range(x):
                a, b = t[x], t[y]
                g = em[a] & em[b]
                anel = {v for q in g for v in T[q]} - {a, b}
                if len(g) != 3 or len(anel) != 3:
                    continue
                c = next(v for v in anel if v not in t)
                N = [tuple(c if v == w else v for v in t)
                     for w in (a, b)]
                if min(nota(P, n) for n in N) > min(
                        Q[q] for q in g):
                    return tuple(g), N
        return None

    fila = deque(sorted(T, key=Q.get))
    while fila:
        i = fila.popleft()
        if i not in T:
            continue
        r = tenta(i)
        if r:
            for q in r[0]:
                tira(q)
            fila.extend(poe(t) for t in r[1])
            feitas += 1
    return list(T.values()), feitas
