"""Testes do capítulo de aplicações: python -m pytest testes"""
import sys, pathlib
AQUI = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(AQUI / "python"), str(AQUI / "figuras")]
import numpy as np
from reservatorio import Reservatorio, escolhe
from fratura import bloco, rocha, salto
from adapta import marca, bissecta
from gota import Gota, normal
from voxels import faces, cubinhos, casca_quad


def tanque(n=12):
    g = np.linspace(0, 1, n + 1); P = np.array([(x, y) for x in g for y in g]); v = np.arange((n+1)**2).reshape(n+1, n+1)
    a, b, c, d = (q.ravel() for q in (v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:])); T = np.vstack([np.c_[a, b, c], np.c_[a, c, d]])
    e, s = (np.where(P[:, 0] == x, 1.0, 0) for x in (0, 1)); return P, T, 1+P[:, 1], 2*e/e.sum(), 2*s/s.sum()


def test_reservatorio():
    P, T, h, e, s = tanque(); R = Reservatorio(P, T, h, e, s, .02); a = R.idade()
    assert abs(s@a/2-R.V.sum()/2) < 1e-10 and a.min() >= 0
    f = np.random.default_rng(1).random(len(P)); assert abs(s@R.concentra(f)-f.sum()) < 1e-9
    w = s/2; g = R.influencia(w, .7); assert abs(w@R.concentra(f, .7)-g@f) < 1e-10
    assert g.min() >= 0 and g.max() <= .5+1e-12 and np.allclose(R.influencia(w), .5)


def test_escolhe():
    r = np.random.default_rng(2); g, f, m = r.random((3, 30)); x = escolhe(g, f, m, .4*(g@f)); assert abs(x@(g*f)-.4*(g@f)) < 1e-12
    from scipy.optimize import linprog
    o = linprog(m, A_ub=[-(g*f)], b_ub=[-.4*(g@f)], bounds=(0, 1)); assert abs(o.fun-m@x) < 1e-9


def test_aerofolio():
    from figuras_aplicacoes import malha_asa; from aerofolio import Aerofolio
    P, T, c, longe = malha_asa(40, 2.); W = Aerofolio(P, T, c, longe); G, F, M = W.forca(np.radians(4), (.25, 0))
    assert .44 < F[1] < .52 and abs(abs(2*G)-F[1]) < .05 and abs(M) < .02


def test_fratura():
    P, T = bloco(12, (0,)); v = []
    for _ in range(14):
        u, s, E, f = rocha(P, T, (0,)); v.append(4*np.sum(f*u)); P, T = bissecta(P, T, marca(salto(P, T, s, (0,))))
    assert np.all(np.diff(v) > 0) and abs(v[-1]/(2*np.pi)-1) < .03


def test_gota():
    from figuras_aplicacoes import malha_gota, forma_gota
    P, T = malha_gota(40); X = P[:40]; N = normal(X); area = lambda X: np.sum(X[:, 0]*np.roll(X[:, 1], -1)-X[:, 1]*np.roll(X[:, 0], -1))/2
    d = np.random.default_rng(0).normal(size=X.shape); assert abs((area(X+1e-5*d)-area(X-1e-5*d))/2e-5-np.sum(N*d)) < 1e-9
    G = Gota(forma_gota(P, T, 40, .1), T, 40); a = G.medidas()[0]
    for _ in range(20): G.passo(.02)
    assert abs(G.medidas()[0]-a) < 1e-8 and abs(G.fluxo(G.P, G.fi)[0].sum()) < 1e-12


def test_voxels():
    n = 80; g = (np.arange(n)+.5)/n*2.2-1.1; B = sum(x*x for x in np.meshgrid(g, g, g, indexing="ij")) < 1; h = 2.2/n
    assert abs(faces(B)*h*h/(4*np.pi)-1.5) < .02
    P, H = cubinhos(B, np.zeros(3), 1.); assert len(casca_quad(H)) == faces(B)
