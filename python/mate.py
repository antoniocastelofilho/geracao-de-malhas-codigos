import numpy as np


class Mate:
    """Superfície formada por polígonos. A meia-aresta h
    sai do vértice orig[h], na célula cel[h]; mate[h] é a
    que percorre o mesmo lado ao contrário, ou -1."""

    def __init__(self, celulas):
        n = [len(c) for c in celulas]
        self.ini = np.r_[0, np.cumsum(n)]
        self.orig = np.concatenate(celulas).astype(int)
        self.cel = np.repeat(np.arange(len(n)), n)
        self.prox = np.arange(1, len(self.orig) + 1)
        self.prox[self.ini[1:] - 1] = self.ini[:-1]
        self.ant = np.argsort(self.prox)
        a, b = self.orig, self.orig[self.prox]
        N = a.max() + 1
        ida, volta = a * N + b, b * N + a
        ordem = np.argsort(ida)
        if (np.diff(ida[ordem]) == 0).any():
            raise ValueError("lado repetido")
        k = np.searchsorted(ida[ordem], volta)
        k = ordem[np.minimum(k, len(ordem) - 1)]
        self.mate = np.where(ida[k] == volta, k, -1)

    def gira(self, h):
        """Próxima meia-aresta em volta do mesmo vértice, no
        sentido anti-horário, ou -1."""
        return self.mate[self.ant[h]]

    def desgira(self, h):
        """O mesmo, no sentido horário."""
        m = self.mate[h]
        return -1 if m < 0 else self.prox[m]

    def leque(self, h):
        """Meias-arestas do leque de h, em ordem, e se ele
        se fecha."""
        L, k = [h], self.gira(h)
        while k >= 0 and k != h:
            L.append(k)
            k = self.gira(k)
        if k == h:
            return L, True
        antes, k = [], self.desgira(h)
        while k >= 0:
            antes.append(k)
            k = self.desgira(k)
        return antes[::-1] + L, False

    def leques(self):
        """Dicionário {vértice: lista dos seus leques}."""
        visto = np.zeros(len(self.orig), bool)
        D = {}
        for h, v in enumerate(self.orig.tolist()):
            if not visto[h]:
                L, fechado = self.leque(h)
                visto[L] = True
                D.setdefault(v, []).append((L, fechado))
        return D

    def confere(self):
        """V, E, F, característica de Euler, número de
        curvas do contorno e vértices com mais de um
        leque."""
        V = len(np.unique(self.orig))
        livre = np.flatnonzero(self.mate < 0)
        E = (len(self.orig) + len(livre)) // 2
        F = len(self.ini) - 1
        ruins = [v for v, L in self.leques().items()
                 if len(L) > 1]
        falta, curvas = set(livre.tolist()), 0
        while falta and not ruins:
            h, curvas = falta.pop(), curvas + 1
            while True:          # próximo lado do contorno
                h = self.prox[h]
                while self.mate[h] >= 0:
                    h = self.prox[self.mate[h]]
                if h not in falta:
                    break
                falta.remove(h)
        return V, E, F, V - E + F, curvas, ruins
