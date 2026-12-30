"""Tests for the chapter on overset meshes: python -m pytest tests"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import numpy as np
import pytest
from chimera import Chimera, find, shell, distance, step


def background(n):
    s = np.linspace(-1, 1, n + 1)
    return np.stack(np.meshgrid(s, s, indexing="ij"), -1)


def disk(c, r, m):
    t = 2 * np.pi * np.arange(m) / m
    return np.array(c) + r * np.stack([np.cos(t), np.sin(t)], -1)


def assemble(n, c=(.1, .05), f=2.2, r=.25):
    h = 2 / n
    D = h * 2**.5
    m = int(np.ceil(2 * np.pi * (r + f * D) / h))
    s = np.linspace(0, f * D, int(np.ceil(f * D / h)) + 1)
    return Chimera(background(n), [shell(disk(c, r, m), s)], D)


def test_distance():
    Q = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    P = np.array([(.5, .5), (.5, .1), (2, .5), (2, 2), (-1, 0)])
    assert np.allclose(distance(Q, P), [-.5, -.1, 1, 2**.5, 1])


def test_find():
    X = shell(disk((0, 0), .3, 40), np.linspace(0, .4, 6))
    g = np.random.default_rng(1)
    r, t = g.uniform(.31, .69, 200), g.uniform(0, 7, 200)
    P = np.stack([r * np.cos(t), r * np.sin(t)], -1)
    k, w, ok = find(X, True, P)
    assert ok.all() and (w >= 0).all() and np.allclose(w.sum(1), 1)
    assert np.allclose((w[..., None] * X.reshape(-1, 2)[k]).sum(1), P)


def test_orphans():
    assert len(assemble(32).orphans) == 0
    bad = assemble(32, f=1.2)
    assert len(bad.orphans) > 0
    with pytest.raises(ValueError):
        bad.solve_system(np.ones(len(bad.P)))


def test_two_bodies():
    h, m = 1 / 32, 90
    D = h * 2**.5
    s = np.linspace(0, 4 * D, 7)
    for gap, good in ((4.1 * D, True), (1.5 * D, False)):
        c = .15 + gap / 2
        C = Chimera(background(64), [shell(disk((x, 0), .15, m), s)
                                for x in (-c, c)], D)
        assert (len(C.orphans) == 0) == good


def test_constant_and_order():
    e = []
    for n in (16, 32, 64):
        C = assemble(n)
        z = C.state != 0
        assert abs(C.solve_system(np.ones(len(C.P))) - 1)[z].max() < 1e-10
        u = np.exp(C.P.sum(1))
        e.append(abs(C.solve_system(u, 2 * u) - u)[z].max())
    assert e[0] / e[2] > 10


def test_constant_step():
    A = assemble(32, (-.1, 0))
    u = np.where(A.state == 0, np.nan, 1.0)
    for k in range(1, 6):
        B = assemble(32, (-.1 + .03 * k, .01 * k))
        u = step(A, u, B, .1, 0, np.ones(len(u)))
        A = B
        assert abs(u - 1)[B.state != 0].max() < 1e-10
