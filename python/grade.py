from collections import defaultdict
from itertools import product
from math import floor


class Grade:
    """Segmentos guardados pelos quadrados que as suas
    caixas tocam, em uma grade de lado d."""

    def __init__(self, d):
        self.d, self.itens = d, {}
        self.quadros = defaultdict(set)

    def quadrados(self, *pontos):
        """Quadrados tocados pela caixa que contém os
        pontos."""
        x, y = ([floor(p[k] / self.d) for p in pontos]
                for k in (0, 1))
        return product(range(min(x), max(x) + 1),
                       range(min(y), max(y) + 1))

    def poe(self, s, *pontos):
        self.itens[s] = list(self.quadrados(*pontos))
        for q in self.itens[s]:
            self.quadros[q].add(s)

    def tira(self, s):
        for q in self.itens.pop(s):
            self.quadros[q].discard(s)

    def perto(self, *pontos):
        """Segmentos que podem encontrar a caixa dos
        pontos."""
        Q = self.quadrados(*pontos)
        return set().union(
            *(self.quadros.get(q, ()) for q in Q))
