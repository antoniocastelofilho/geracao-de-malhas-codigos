import numpy as np
from molas import altura
from move import move
from otimo import otimiza
from trocas3 import trocas


def ciclo3(P, T, F, alvo, passos, voltas=1):
    """Movimento grande no espaço: em cada passo, move a
    malha, troca tetraedros e leva os vértices livres às
    suas melhores posições. F: vértices com lugar dado."""
    livres = np.setdiff1d(np.unique(T), F).tolist()
    for k in range(passos):
        meta = lambda s: alvo((k + s) / passos)
        P, s = move(P, T, F, meta, altura, passo=1.0)
        if s < 1:
            raise ValueError(f"a malha travou no passo {k}")
        T, n = trocas(P, T)
        for _ in range(voltas):
            P = otimiza(P, np.array(T), livres, 1)
            T, m = trocas(P, T)
            n += m
        T = np.array(T)
        yield P, T, n
