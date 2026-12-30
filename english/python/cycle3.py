import numpy as np
from springs import height
from move import move
from optimal import optimize_mesh
from flips3 import flips


def cycle3(P, T, F, target, steps, rounds=1):
    """Large motion in space: in each step, moves the mesh,
    flips tetrahedra and takes the free vertices to their
    best positions. F: vertices with a given place."""
    free = np.setdiff1d(np.unique(T), F).tolist()
    for k in range(steps):
        goal = lambda s: target((k + s) / steps)
        P, s = move(P, T, F, goal, height, step=1.0)
        if s < 1:
            raise ValueError(f"the mesh got stuck at step {k}")
        T, n = flips(P, T)
        for _ in range(rounds):
            P = optimize_mesh(P, np.array(T), free, 1)
            T, m = flips(P, T)
            n += m
        T = np.array(T)
        yield P, T, n
