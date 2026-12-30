import heapq
import math
from grade import Grade
from orient import orient


def cruzam(p, q, u, v):
    """Os segmentos fechados pq e uv têm ponto comum?"""
    s = [orient(p, q, u), orient(p, q, v),
         orient(u, v, p), orient(u, v, q)]
    if s[0] * s[1] < 0 and s[2] * s[3] < 0:
        return True
    casos = zip(s, (p, p, u, u), (q, q, v, v), (u, v, p, q))
    return any(o == 0 and min(a, b) <= c <= max(a, b)
               for o, a, b, c in casos)


def serve(P, F, a, b, p, i):
    """O triângulo de P[a], P[b] e p não encontra as
    arestas F da frente, fora os vértices comuns? i:
    índice de p ou -1."""
    A, B = P[a], P[b]
    if orient(A, B, p) <= 0:
        return False
    lados = (A, B), (B, p), (p, A)
    for u, v in F:
        U, V = P[u], P[v]
        if u not in (a, b, i) and all(
                orient(*l, U) >= 0 for l in lados):
            return False
        for c, C in ((a, A), (b, B)):
            if not {c, i} & {u, v} and cruzam(C, p, U, V):
                return False
    return True


def distancia(p, a, b):
    """Distância do ponto p ao segmento ab."""
    x, y = b[0] - a[0], b[1] - a[1]
    t = ((p[0]-a[0]) * x + (p[1]-a[1]) * y) / (x*x + y*y)
    t = min(1, max(0, t))
    return math.dist(p, (a[0] + t*x, a[1] + t*y))


def qualidade(a, b, c):
    """1 no triângulo equilátero, 0 no degenerado."""
    (x, y), (z, w) = (
        (p[0] - a[0], p[1] - a[1]) for p in (b, c))
    D = x*w - y*z
    s = x*x + y*y + z*z + w*w + (z-x)**2 + (w-y)**2
    return 2 * math.sqrt(3) * D / s


def ideal(a, b, h):
    """Tamanho e ponto ideais para a aresta ab da
    frente."""
    l = math.dist(a, b)
    d = min(max(h, 0.6 * l), 2 * l)
    t = math.sqrt(d*d - l*l / 4) / l
    return d, ((a[0] + b[0]) / 2 - t * (b[1] - a[1]),
               (a[1] + b[1]) / 2 + t * (b[0] - a[0]))


def avanco(P, S, h):
    """Malha da região à esquerda dos segmentos S, que não
    são divididos. h(x): tamanho desejado em x."""
    P, T, fila = [tuple(map(float, p)) for p in P], [], []
    soma = sum(math.dist(P[a], P[b]) for a, b in S)
    F = Grade(soma / len(S))

    def poe(a, b):
        F.poe((a, b), P[a], P[b])
        heapq.heappush(fila, (math.dist(P[a], P[b]), a, b))

    for a, b in S:
        poe(a, b)
    while fila:
        _, a, b = heapq.heappop(fila)
        if (a, b) not in F.itens:
            continue
        A, B = P[a], P[b]
        q = lambda i: -qualidade(A, B, P[i])
        m = (A[0]+B[0]) / 2, (A[1]+B[1]) / 2
        d, c = ideal(A, B, h(m))
        cantos = [(c[0]-d, c[1]-d), (c[0]+d, c[1]+d)]
        viz = F.perto(A, B, *cantos)
        cand = {u for u, _ in viz
                if math.dist(P[u], c) < 0.8 * d}
        k = next((i for i in sorted(cand - {a, b}, key=q)
                  if serve(P, viz, a, b, P[i], i)), None)
        if (k is None and serve(P, viz, a, b, c, -1) and
                all(distancia(c, P[u], P[v]) >= d / 2
                    for u, v in viz)):
            k = len(P)
            P.append(c)
        if k is None:                # regra (A4)
            todos = {u for u, _ in F.itens} - {a, b}
            k = next(i for i in sorted(todos, key=q)
                     if serve(P, F.perto(A, B, P[i]),
                              a, b, P[i], i))
        T.append((a, b, k))
        F.tira((a, b))
        for u, v in ((a, k), (k, b)):
            if (v, u) in F.itens:
                F.tira((v, u))
            else:
                poe(u, v)
    return P, T
