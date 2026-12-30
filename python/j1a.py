from itertools import permutations, product
import numpy as np


class J1a:
    """Blocos (r, g) da triangulação J1a: nível r e
    posição g em uma grade de n[0] x n[1] x ... blocos de
    lado L."""

    def __init__(self, n, a, L):
        self.n, self.a, self.L = n, np.array(a), L
        self.m = m = len(n)
        self.blocos = {(0, g)
                       for g in product(*map(range, n))}
        self.dirs = [d for d in product((-1, 0, 1), repeat=m)
                     if any(d)]

    def divide(self, b):
        self.blocos.remove(b)
        filhos = [(b[0] + 1, tuple(2*x + d for x, d
                                   in zip(b[1], e)))
                  for e in product((0, 1), repeat=self.m)]
        self.blocos.update(filhos)
        return filhos

    def acha(self, r, g):
        """Nível do bloco que cobre a célula (r, g); r + 1
        se ela foi dividida; None se está fora."""
        if any(not 0 <= x < k << r
               for x, k in zip(g, self.n)):
            return None
        for s in range(r, -1, -1):
            v = tuple(x >> (r - s) for x in g)
            if (s, v) in self.blocos:
                return s
        return r + 1

    def refina(self, grande, nmax):
        """Divide b enquanto grande(centro, lado); depois
        impõe que blocos que se tocam difiram em no máximo
        um nível."""
        pilha = list(self.blocos)
        while pilha:
            r, g = b = pilha.pop()
            s = self.L / 2**r
            if r < nmax and grande(
                    self.a + s * (np.array(g) + .5), s):
                pilha += self.divide(b)
        pilha = list(self.blocos)
        while pilha:
            r, g = b = pilha.pop()
            for d in self.dirs * (b in self.blocos):
                v = tuple(x + y for x, y in zip(g, d))
                s = self.acha(r, v)
                if s is not None and s < r - 1:
                    v = tuple(x >> (r - s) for x in v)
                    pilha += self.divide((s, v)) + [b]

    def refinadas(self, r, g):
        """Rótulos das faces do bloco que estão
        refinadas."""
        F = set()
        for d in self.dirs:
            eixos = [i for i in range(self.m) if d[i]]
            for e in product(*({0, x} for x in d)):
                v = tuple(x + y for x, y in zip(g, e))
                if (any(e) and len(eixos) < self.m
                        and self.acha(r, v) == r + 1):
                    F.add(frozenset(
                        d[i] * (i + 1) for i in eixos))
        return F


def simplexos(m, F=()):
    """Simplexos do bloco [-2, 2]^m com faces refinadas
    F."""
    S, e = [], 2 * np.eye(m, dtype=int)
    for p in permutations(range(m)):
        for s in product((1, -1), repeat=m):
            rot = [s[i] * (i + 1) for i in p]
            h = next((k for k in range(1, m) if any(
                f <= set(rot[:k]) for f in F)), m)
            for t in product((1, -1), repeat=m - h):
                v = [np.zeros(m, int)]
                for i in p[:h]:        # até a face refinada
                    v.append(v[-1] + s[i] * e[i])
                for i in p[h:]:        # centro da sua parte
                    v[h] = v[h] + s[i] * e[i] // 2
                for i, x in zip(p[h:], t):
                    v.append(v[-1] + x * e[i] // 2)
                S.append(v)
    return np.array(S)


def malha(J):
    """Vértices e simplexos de todos os blocos."""
    tipos, S = {}, []
    N = 4 << max(r for r, _ in J.blocos)
    for r, g in sorted(J.blocos):
        F = frozenset(J.refinadas(r, g))
        if F not in tipos:
            tipos[F] = simplexos(J.m, F) + 2
        S.append((tipos[F] + 4 * np.array(g))
                 * (N >> r) // 4)
    V, S = np.unique(np.concatenate(S).reshape(-1, J.m),
                     axis=0, return_inverse=True)
    return J.a + J.L * V / N, S.reshape(-1, J.m + 1)
