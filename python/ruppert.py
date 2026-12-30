from collections import deque
import math
from circuncentro import centro, circuncentro, dentro
from delaunay import delaunay, insere


def ruppert(P, S, angulo=20.0, h=None, limite=10**5):
    """Algoritmo de Ruppert no domínio limitado por S,
    cujos segmentos se encontram com ângulos de ao menos
    60 graus. h(x): raio máximo permitido em x. Para se
    passar de limite pontos. Devolve os pontos, os
    triângulos e os subsegmentos."""
    P = [tuple(map(float, p)) for p in P]
    contorno = [(P[a], P[b]) for a, b in S]
    B = 1 / (2 * math.sin(math.radians(angulo)))
    op, segs = delaunay(P, True), {tuple(s) for s in S}
    t0 = next((a, b, c) for (a, b), c in op.items()
              if min(a, b, c) >= 0)
    triang = deque((a, b, c) for (a, b), c in op.items()
                   if a < b and a < c)
    exame = list(segs)       # subsegmentos a examinar

    def invade(p, a, b):
        (x, y), (z, w) = P[a], P[b]
        u, v = p
        return (x-u) * (z-u) + (y-v) * (w-v) <= 0

    def invadido(a, b):
        return any(e not in op or
                   op[e] >= 0 and invade(P[op[e]], a, b)
                   for e in ((a, b), (b, a)))

    def acrescenta(p):
        nonlocal t0
        P.append(p)
        i = len(P) - 1
        t0, _ = insere(P, op, i, t0)
        a = b = t0[0] if t0[2] == i else t0[1]
        while True:          # triângulos em torno de i
            c = op[i, b]
            triang.append((i, b, c))
            for s in ((b, c), (c, b)):
                if s in segs:
                    exame.append(s)
            b = c
            if b == a:
                return i

    def divide(s):
        a, b = s
        segs.remove(s)
        m = len(P)
        segs.update([(a, m), (m, b)])
        (x, y), (z, w) = P[a], P[b]
        acrescenta(((x + z) / 2, (y + w) / 2))
        exame.extend([(a, m), (m, b)])

    while (exame or triang) and len(P) < limite:
        if exame:                            # regra 1
            s = exame.pop()
            if s in segs and invadido(*s):
                divide(s)
            continue
        t = a, b, c = triang.popleft()       # regra 2
        if min(t) < 0 or op.get((a, b)) != c:
            continue
        if not dentro(centro(P, t), contorno):
            continue
        o = circuncentro(P[a], P[b], P[c])
        R = math.dist(o, P[a])
        l = min(math.dist(P[i], P[j])
                for i, j in ((a, b), (b, c), (c, a)))
        if (R <= B * l and
                (h is None or R <= h(centro(P, t)))):
            continue
        alvo = [s for s in segs if invade(o, *s)]
        for s in alvo:
            if s in segs:
                divide(s)
        if alvo:
            triang.append(t)
        else:
            acrescenta(o)
    T = [(a, b, c) for (a, b), c in op.items()
         if 0 <= a < b and a < c
         and dentro(centro(P, (a, b, c)), contorno)]
    return P, T, sorted(segs)
