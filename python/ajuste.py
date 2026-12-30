import math


def ajusta(P, T, f, alfa=0.25):
    """Malha de {f < 0} a partir da malha de fundo P, T:
    leva à curva os vértices próximos dela e corta o que
    sobra."""
    P, F, S, novo = list(P), [f(p) for p in P], [], {}
    curto, perto = [math.inf] * len(P), {}
    E = {(min(e), max(e)) for a, b, c in T
         for e in ((a, b), (b, c), (c, a))}
    ponto = lambda a, b, t: tuple(
        (1 - t) * x + t * y for x, y in zip(P[a], P[b]))
    for a, b in E:
        for v in (a, b):
            curto[v] = min(curto[v], math.dist(P[a], P[b]))
    for a, b in E:
        if F[a] * F[b] < 0:
            c = ponto(a, b, F[a] / (F[a] - F[b]))
            for v in (a, b):
                d = math.dist(P[v], c)
                if d < min(alfa * curto[v],
                           perto.get(v, (math.inf,))[0]):
                    perto[v] = d, c
    for v, (_, c) in perto.items():              # ajuste
        P[v], F[v] = c, 0.0

    def corte(a, b):
        a, b = min(a, b), max(a, b)
        if (a, b) not in novo:
            novo[a, b] = len(P)
            P.append(ponto(a, b, F[a] / (F[a] - F[b])))
        return novo[a, b]

    for t in T:                                  # recorte
        r = []
        for a, b in zip(t, t[1:] + t[:1]):
            r += [a] * (F[a] <= 0)
            r += [corte(a, b)] if F[a] * F[b] < 0 else []
        if all(F[a] == 0 for a in t):
            m = [sum(P[a][k] for a in t) / 3
                 for k in (0, 1)]
            r = r if f(m) < 0 else []
        if len(r) == 4 and (math.dist(P[r[0]], P[r[2]]) >
                            math.dist(P[r[1]], P[r[3]])):
            r = r[1:] + r[:1]              # diagonal curta
        if len(r) > 2 and any(F[a] <= 0 for a in t):
            S += [(r[0], r[k], r[k + 1])
                  for k in range(1, len(r) - 1)]
    usados = sorted({a for t in S for a in t})
    nome = {a: k for k, a in enumerate(usados)}
    return ([P[a] for a in usados],
            [tuple(nome[a] for a in t) for t in S])
