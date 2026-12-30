# faces de cada tipo de célula, vistas de fora em sentido
# anti-horário; numera-se a base, que o topo vê em sentido
# anti-horário, e depois o topo
FACES = {
    4: ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)),
    5: ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4),
        (3, 0, 4)),
    6: ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4),
        (2, 0, 3, 5)),
    8: ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))}


def chave(f):
    """A face, a partir do seu menor vértice."""
    k = f.index(min(f))
    return tuple(f[k:] + f[:k])


class Mate3:
    """Malha de tetraedros, pirâmides, prismas e hexaedros:
    face[h] é a meia-face h, cel[h] a sua célula e mate[h] a
    meia-face que coincide com ela, ou -1."""

    def __init__(self, celulas):
        self.celulas = [list(map(int, c))
                        for c in celulas]
        self.face, self.cel, self.ini = [], [], [0]
        for i, c in enumerate(self.celulas):
            for f in FACES[len(c)]:
                self.face.append([c[k] for k in f])
                self.cel.append(i)
            self.ini.append(len(self.face))
        onde = {chave(f): h
                for h, f in enumerate(self.face)}
        if len(onde) < len(self.face):
            raise ValueError("face repetida")
        self.mate = [onde.get(chave(f[::-1]), -1)
                     for f in self.face]

    def vizinhas(self, i, v):
        """Células que tocam a célula i em uma face que
        contém o vértice v."""
        for h in range(self.ini[i], self.ini[i + 1]):
            if v in self.face[h] and self.mate[h] >= 0:
                yield self.cel[self.mate[h]]

    def estrela(self, v, i):
        """Células em volta do vértice v, a partir de i."""
        visto, pilha = {i}, [i]
        while pilha:
            for j in self.vizinhas(pilha.pop(), v):
                if j not in visto:
                    visto.add(j)
                    pilha.append(j)
        return visto

    def em_volta(self, a, b, i):
        """Células em volta do lado ab, em ordem, a partir
        de i, e se elas dão a volta completa."""
        def passa(j, saida):
            """Face de j com ab, no sentido dado."""
            for h in range(self.ini[j], self.ini[j + 1]):
                f = self.face[h]
                if a in f and b in f:
                    k = f.index(saida[0])
                    if f[(k + 1) % len(f)] == saida[1]:
                        return self.mate[h]

        L = []
        for sentido in ((a, b), (b, a)):
            M, j = [], i
            while True:
                M.append(j)
                h = passa(j, sentido)
                if h < 0:
                    break
                j = self.cel[h]
                if j == i:
                    return M, True
            L.append(M)
        return L[1][:0:-1] + L[0], False
