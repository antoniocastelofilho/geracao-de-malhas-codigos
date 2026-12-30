"""Tests for the tour of the two volumes: python -m pytest tests"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "python"), str(HERE / "figures")]
import numpy as np
from figures_tour import plate, heat, compact2, blocks0
from ruppert import ruppert
from algebraic import corners


def test_plate():
    P, S = plate(); q = []
    for h in (.08, .04):
        X, T = compact2(*ruppert(P, S, 25, lambda x: h)[:2]); u, c = heat(X, T); q.append(c)
        E = {tuple(sorted((t[i], t[i-1]))) for t in T.tolist() for i in range(3)}
        assert len(X)-len(E)+len(T) == -1 and u.min() >= -1e-12 and u.max() <= 1+1e-12
    assert .228 < q[1] < q[0] < .235


def test_blocks():
    X, Y, Q, _ = blocks0(); assert len(Q) == 597 and corners(X, Q).min() > .4 and corners(Y, Q).min() > .5
