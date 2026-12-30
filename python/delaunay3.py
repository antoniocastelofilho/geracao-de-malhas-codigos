from orient3 import na_esfera, orient3

FACES = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))


def faces(t):
    """Faces do tetraedro t, com o vértice oposto a cada
    uma."""
    return [(tuple(t[i] for i in f), t[k])
            for k, f in enumerate(FACES)]


def chave(f):
    """Rotação de f que começa pelo menor índice."""
    k = f.index(min(f))
    return f[k:] + f[:k]


class Delaunay3:
    """Delaunay no espaço por inserção. op leva cada face
    orientada ao vértice que completa o seu tetraedro. Os
    vértices 0 a 3 são de um tetraedro enorme, que contém
    tudo."""

    def __init__(self, raio):
        r = 60 * raio
        self.P = [(-r, -r, -r), (3*r, -r, -r),
                  (-r, 3*r, -r), (-r, -r, 3*r)]
        self.op = {}
        self.cria((0, 1, 2, 3))

    def cria(self, t):
        for f, v in faces(t):
            self.op[chave(f)] = v
        self.ultimo = t

    def vizinho(self, f):
        """Tetraedro do outro lado da face f."""
        a, b, c = f
        v = self.op.get(chave((a, c, b)))
        return None if v is None else (v, a, c, b)

    def localiza(self, p):
        t = self.ultimo
        while True:
            for f, _ in faces(t):
                if orient3(*(self.P[i] for i in f), p) > 0:
                    t = self.vizinho(f)
                    break
            else:
                return t

    def cavidade(self, p):
        """Tetraedros cuja esfera contém p e faces da
        borda."""
        t = self.localiza(p)
        C, borda, pilha = {frozenset(t): t}, [], [t]
        while pilha:
            for f, _ in faces(pilha.pop()):
                v = self.vizinho(f)
                if v is None:
                    borda.append(f)
                elif frozenset(v) not in C:
                    q = [self.P[i] for i in v]
                    if na_esfera(*q, p) > 0:
                        C[frozenset(v)] = v
                        pilha.append(v)
                    else:
                        borda.append(f)
        return list(C.values()), borda

    def insere(self, p, cavidade=None):
        """Insere p e devolve os tetraedros novos."""
        C, borda = cavidade or self.cavidade(p)
        self.P.append(tuple(map(float, p)))
        for t in C:
            for f, _ in faces(t):
                del self.op[chave(f)]
        novos = [(len(self.P) - 1, *f) for f in borda]
        for t in novos:
            self.cria(t)
        return novos

    def tetraedros(self):
        return {frozenset((*f, v)): (v, *f)
                for f, v in self.op.items()}.values()
