from collections import deque
import math


def acordados(viz, x, livres, partida, tol):
    """Equilíbrio das molas nos vértices, visitando só os
    acordados. viz[i]: lista de pares (vizinho, rigidez);
    x[i]: deslocamento, alterado aqui; partida: vértices
    fixos que se moveram. Devolve o número de visitas."""
    fila, dorme = deque(), set(livres)

    def acorda(i):
        for j, _ in viz[i]:
            if j in dorme:
                dorme.remove(j)
                fila.append(j)

    aviso = {i: x[i] for i in livres}   # último anunciado
    for i in partida:
        acorda(i)
    visitas = 0
    while fila:
        i = fila.popleft()
        dorme.add(i)
        soma = sum(k for _, k in viz[i])
        x[i] = tuple(
            sum(k * x[j][c] for j, k in viz[i]) / soma
            for c in range(len(x[i])))
        visitas += 1
        if math.dist(x[i], aviso[i]) >= tol:
            aviso[i] = x[i]
            acorda(i)
    return visitas
