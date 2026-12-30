"""Tests for the chapter on Delaunay refinement: python -m pytest tests"""
import sys, pathlib, math
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "python"), str(HERE / "figures")]
import pytest
from chew import chew, share
from ruppert import ruppert
from orient import orient

L_ = [(0., 0.), (4., 0.), (4., 2.), (2., 2.), (2., 4.), (0., 4.),
      (.5, .5), (1., .6), (.9, 1.2), (.5, 1.)]             # an L with a hole
S = [(i, (i+1) % 6) for i in range(6)] + [(6+i, 6 + (i+1) % 4) for i in range(4)]
A = lambda P, t: orient(*(P[i] for i in t)) / 2
def polygon(c): return abs(sum(L_[a][0]*L_[b][1] - L_[b][0]*L_[a][1] for a, b in c)) / 2
AREA = polygon(S[:6]) - polygon(S[6:])

def angles(P, T):
    r = []
    for t in T:
        for k in range(3):
            a, b, c = (P[t[(k+j) % 3]] for j in range(3))
            u, v = (b[0]-a[0], b[1]-a[1]), (c[0]-a[0], c[1]-a[1])
            r.append(math.degrees(math.atan2(abs(u[0]*v[1]-u[1]*v[0]), u[0]*v[0]+u[1]*v[1])))
    return min(r), max(r)

def test_ruppert():
    lam = min(math.dist(p, q) for i, p in enumerate(L_) for q in L_[:i])
    for ang in (10, 20.7, 28):
        P, T, s = ruppert(L_, S, ang)
        assert angles(P, T)[0] >= ang - 1e-9
        assert sum(A(P, t) for t in T) == pytest.approx(AREA)
    P, T, s = ruppert(L_, S, 20, lambda x: .08)
    R = [math.dist(P[a], P[b])*math.dist(P[b], P[c])*math.dist(P[c], P[a]) / (4*A(P, (a, b, c))) for a, b, c in T]
    assert max(R) <= .08 + 1e-9

def test_least_distance():                 # termination theorem, B = square root of 2
    Q = [(0., 0.), (3., 0.), (3., 1.), (0., 1.)]
    P, T, s = ruppert(Q, S[:3] + [(3, 0)], 20.7)
    assert min(math.dist(p, q) for i, p in enumerate(P) for q in P[:i]) >= 1 - 1e-12

def test_chew():
    Q = [(0., 0.), (4., 0.), (4., 2.), (2., 2.), (2., 4.), (0., 4.)]
    for h in (.5, .2, .11):
        P, R = share(Q, S[:6], h)
        P, T = chew(P, R, h)
        lo, hi = angles(P, T)
        assert lo >= 30 - 1e-6 and hi <= 120 + 1e-6
        l = [math.dist(P[t[i]], P[t[i-1]]) for t in T for i in range(3)]
        assert min(l) >= h*(1-1e-9) and max(l) <= 2*h*(1+1e-6)
        assert sum(A(P, t) for t in T) == pytest.approx(12)
