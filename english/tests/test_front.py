"""Tests for the chapter on the advancing front: python -m pytest tests"""
from test_refinement import L_, S, A, AREA, share, angles
from front import advance
import math, pytest

def test_advance():
    R0 = S[:6] + [(b, a) for a, b in S[6:]]
    for d, h in ((.1, lambda x: .15), (.1, lambda x: .1), (.05, lambda x: .05 + .2*x[0]/4), (.3, lambda x: .3)):
        P, R = share(L_, R0, d) if d < .3 else (L_, R0)
        Q, T = advance(P, R, h)
        assert Q[:len(P)] == [tuple(map(float, p)) for p in P]
        assert all(A(Q, t) > 0 for t in T)
        assert sum(A(Q, t) for t in T) == pytest.approx(AREA)
        assert len(T) == len(R) + 2*1 - 2*1 + 2*(len(Q) - len(P))     # count with one hole
        E = [e for a, b, c in T for e in ((a, b), (b, c), (c, a))]
        assert len(E) == len(set(E)) and {e for e in E if e[::-1] not in set(E)} == set(R)
