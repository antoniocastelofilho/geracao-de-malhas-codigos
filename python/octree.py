from itertools import product

FACES = [d for d in product((-1, 0, 1), repeat=3)
         if sum(map(abs, d)) == 1]
ARESTAS = [d for d in product((-1, 0, 1), repeat=3)
           if sum(map(abs, d)) == 2]


class Octree:
    """Folhas (l, i, j, k) do cubo unitário."""

    def __init__(self):
        self.folhas = {(0, 0, 0, 0)}

    def divide(self, q):
        self.folhas.remove(q)
        l, i, j, k = q
        filhos = [(l + 1, 2*i + r, 2*j + s, 2*k + t)
                  for r, s, t in product((0, 1), repeat=3)]
        self.folhas.update(filhos)
        return filhos

    def refina(self, grande, nmax):
        pilha = list(self.folhas)
        while pilha:
            q = pilha.pop()
            s = 1 / 2**q[0]
            c = tuple(s * (x + .5) for x in q[1:])
            if q[0] < nmax and grande(c, s):
                pilha += self.divide(q)

    def acha(self, l, *x):
        if not all(0 <= c < 2**l for c in x):
            return None
        while l >= 0:
            if (l, *x) in self.folhas:
                return (l, *x)
            l, x = l - 1, [c // 2 for c in x]

    def balanceia(self):
        """Vizinhas por face ou aresta: no máximo um
        nível."""
        pilha = list(self.folhas)
        while pilha:
            q = pilha.pop()
            for d in (FACES + ARESTAS) * (q in self.folhas):
                v = self.acha(q[0], *(a + b for a, b
                                      in zip(q[1:], d)))
                if v is not None and v[0] < q[0] - 1:
                    pilha += self.divide(v) + [q]


def meio(p, q):
    return tuple((x + y) // 2 for x, y in zip(p, q))


def face(c, cantos):
    """Triângulos do quadrado de cantos c, em ciclo,
    escolhidos só pelos nós que estão nele."""
    m = meio(c[0], c[2])
    e = [meio(c[k], c[(k + 1) % 4]) for k in range(4)]
    if m in cantos:                      # a vizinha é menor
        return [t for k in range(4) for t in
                meia((c[k], e[k], m, e[k - 1]))]
    if not any(p in cantos for p in e):
        return meia(c)
    anel = [p for k in range(4) for p in (c[k], e[k])
            if p in cantos]
    return [(m, anel[k - 1], anel[k])
            for k in range(len(anel))]


def meia(c):
    """Corta o quadrado pela diagonal do seu menor
    canto."""
    k = c.index(min(c))
    a, b, d, e = c[k:] + c[:k]
    return [(a, b, d), (a, d, e)]


def tetraedros(O):
    """Cada folha é um cone do seu centro sobre as
    faces."""
    N = 2 ** (max(q[0] for q in O.folhas) + 1)
    canto = lambda q, b: tuple((N >> q[0]) * (x + r)
                               for x, r in zip(q[1:], b))
    cantos = {canto(q, b) for q in O.folhas
              for b in product((0, 1), repeat=3)}
    ind, T = {}, []
    no = lambda p: ind.setdefault(p, len(ind))
    for q in sorted(O.folhas):
        p, r = canto(q, (0, 0, 0)), canto(q, (1, 1, 1))
        o = no(meio(p, r))
        for d, s in product(range(3), (0, 1)):
            c = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                b = [u, v]
                b.insert(d, s)
                c.append(canto(q, b))
            if (s == 0) != (d == 1):             # para fora
                c.reverse()
            T += [(o, *map(no, t))
                  for t in face(tuple(c), cantos)]
    return [tuple(x / N for x in p) for p in ind], T
