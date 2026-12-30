LADOS = ((0, -1), (1, 0), (0, 1), (-1, 0))


class Quadtree:
    """Folhas (l, i, j) do quadrado de canto a e lado L:
    nível, coluna e linha."""

    def __init__(self, a=(0.0, 0.0), L=1.0):
        self.a, self.L, self.folhas = a, L, {(0, 0, 0)}

    def caixa(self, q):
        """Centro e lado da célula q."""
        l, i, j = q
        s = self.L / 2**l
        return (self.a[0] + s * (i + .5),
                self.a[1] + s * (j + .5)), s

    def divide(self, q):
        l, i, j = q
        self.folhas.remove(q)
        filhos = [(l + 1, 2*i + r, 2*j + s)
                  for s in (0, 1) for r in (0, 1)]
        self.folhas.update(filhos)
        return filhos

    def refina(self, grande, nmax):
        """Divide q enquanto grande(centro, lado) e l <
        nmax."""
        pilha = list(self.folhas)
        while pilha:
            q = pilha.pop()
            if q[0] < nmax and grande(*self.caixa(q)):
                pilha += self.divide(q)

    def acha(self, l, i, j):
        """Folha que contém a célula, ou None se ela está
        fora do quadrado ou foi dividida."""
        if not (0 <= i < 2**l and 0 <= j < 2**l):
            return None
        while l >= 0:
            if (l, i, j) in self.folhas:
                return l, i, j
            l, i, j = l - 1, i // 2, j // 2

    def balanceia(self):
        """Folhas vizinhas por aresta: no máximo um
        nível."""
        pilha = list(self.folhas)
        while pilha:
            q = pilha.pop()
            for x, y in LADOS * (q in self.folhas):
                v = self.acha(q[0], q[1] + x, q[2] + y)
                if v is not None and v[0] < q[0] - 1:
                    pilha += self.divide(v) + [q]
