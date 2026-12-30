import numpy as np
from algebrica import tfi


def lados(B):
    """Os quatro lados do bloco B, com o primeiro oposto ao
    terceiro e o segundo ao quarto, no mesmo sentido."""
    a, b, c, d = B
    return (a, b), (b, c), (d, c), (a, d)


def classes(B):
    """Lados que precisam da mesma divisão: dicionário
    {lado: número da classe}, com lado = (menor, maior)."""
    opostos = {}
    for q in B:
        l = [tuple(sorted(e)) for e in lados(q)]
        for e, f in ((l[0], l[2]), (l[1], l[3])):
            opostos.setdefault(e, []).append(f)
            opostos.setdefault(f, []).append(e)
    classe, k = {}, 0
    for e in opostos:
        if e in classe:
            continue
        pilha = [e]
        while pilha:
            f = pilha.pop()
            if f not in classe:
                classe[f] = k
                pilha += opostos[f]
        k += 1
    return classe


def malha_blocos(V, B, n, curvas={}):
    """Malha conforme de quadriláteros. V: vértices dos
    blocos; B: quádruplas anti-horárias; n[k]: células da
    classe k; curvas[a, b]: função que leva os números de
    0 a 1 na curva de a até b."""
    P, linha = [np.array(v, float) for v in V], {}
    for (a, b), k in classes(B).items():
        s = np.linspace(0, 1, n[k] + 1)
        if (b, a) in curvas:
            X = np.array([curvas[b, a](x) for x in 1 - s])
        elif (a, b) in curvas:
            X = np.array([curvas[a, b](x) for x in s])
        else:
            X = P[a] + s[:, None] * (P[b] - P[a])
        novos = range(len(P), len(P) + n[k] - 1)
        P += list(X[1:-1])
        linha[a, b] = [a, *novos, b]
        linha[b, a] = linha[a, b][::-1]
    Q = []
    for q in B:
        I, D, C, E = (linha[l] for l in lados(q))
        A = np.array(P)
        X = tfi(A[I], A[C], A[E], A[D])
        N = np.zeros(X.shape[:2], int)
        N[:, 0], N[:, -1], N[0], N[-1] = I, C, E, D
        N[1:-1, 1:-1] = len(P) + np.arange(
            N[1:-1, 1:-1].size).reshape(N[1:-1, 1:-1].shape)
        P += list(X[1:-1, 1:-1].reshape(-1, 2))
        Q.append(np.stack([
            N[:-1, :-1], N[1:, :-1], N[1:, 1:], N[:-1, 1:]],
            axis=-1).reshape(-1, 4))
    return np.array(P), np.concatenate(Q)
