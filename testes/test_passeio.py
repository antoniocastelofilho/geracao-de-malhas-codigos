"""Testes do passeio pelos dois volumes: python -m pytest testes"""
import sys, pathlib
AQUI = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(AQUI / "python"), str(AQUI / "figuras")]
import numpy as np
from figuras_passeio import placa, calor, compacta2, blocos0
from ruppert import ruppert
from algebrica import cantos


def test_chapa():
    P, S = placa(); q = []
    for h in (.08, .04):
        X, T = compacta2(*ruppert(P, S, 25, lambda x: h)[:2]); u, c = calor(X, T); q.append(c)
        E = {tuple(sorted((t[i], t[i-1]))) for t in T.tolist() for i in range(3)}
        assert len(X)-len(E)+len(T) == -1 and u.min() >= -1e-12 and u.max() <= 1+1e-12
    assert .228 < q[1] < q[0] < .235


def test_blocos():
    X, Y, Q, _ = blocos0(); assert len(Q) == 597 and cantos(X, Q).min() > .4 and cantos(Y, Q).min() > .5
