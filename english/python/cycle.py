import math
import numpy as np
from lawson import lawson
from springs import height
from move import move


def smallest(a, b, c):
    """Smallest angle of the triangle, in degrees."""
    def ang(p, q, r):
        u = q[0] - p[0], q[1] - p[1]
        w = r[0] - p[0], r[1] - p[1]
        return math.atan2(u[0] * w[1] - u[1] * w[0],
                          u[0] * w[0] + u[1] * w[1])
    return math.degrees(min(ang(a, b, c), ang(b, c, a),
                            ang(c, a, b)))


def smoothing(P, op, free):
    """Takes each free vertex to the average of its
    neighbors, if that increases the smallest angle
    around it."""
    link = {}
    for (a, b), c in op.items():
        link.setdefault(c, []).append((a, b))
    for i in free:
        grade = lambda p: min(smallest(P[a], P[b], p)
                             for a, b in link[i])
        n = len(link[i])
        m = tuple(sum(P[a][k] for a, _ in link[i]) / n
                  for k in (0, 1))
        if grade(m) > grade(P[i]):
            P[i] = m


def cycle(P, T, S, target, steps, rounds=3):
    """Large motion: in each step, moves the mesh, flips
    diagonals and smooths. S: fixed segments of the
    boundary."""
    F = np.unique(np.asarray(S))
    free = sorted(set(range(len(P))) - set(F.tolist()))
    locked = {frozenset(s) for s in np.asarray(S).tolist()}
    for k in range(steps):
        goal = lambda s: target((k + s) / steps)
        P, s = move(P, T, F, goal, height, step=1.0)
        if s < 1:
            raise ValueError(f"the mesh got stuck at step {k}")
        op = {(t[i], t[i - 2]): t[i - 1]
              for t in T.tolist() for i in range(3)}
        Q = [tuple(p) for p in P.tolist()]
        for _ in range(rounds):
            lawson(Q, op, locked)
            smoothing(Q, op, free)
        P = np.array(Q)
        T = np.array([(a, b, c) for (a, b), c in op.items()
                      if a < b and a < c])
    return P, T
