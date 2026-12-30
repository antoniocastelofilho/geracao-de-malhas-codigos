"""Makes the figures and the numbers of the chapter on implicit modeling."""
from figures_trees import *
from data_implicit import *
from kuhn import grid, simplex
from marching import cut
from cubes import marching_cubes
from follow import follow
from j1a import J1a, mesh as j1a_mesh, simplexes
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from itertools import permutations

def paint(a, P, T, colr="#9CC7E4", lw=.12, ec="#2B5F80", light=(.3, -.5, .8), limits=None, elev=25, azim=-60, zoom=1.2):
    P = np.asarray(P); X = P[np.asarray(T)]; n = np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]+1e-300; l = np.array(light)/np.linalg.norm(light); s = .45+.55*np.clip(n@l, 0, 1)
    c = np.array(matplotlib.colors.to_rgb(colr)); a.add_collection3d(Poly3DCollection(X, facecolors=np.clip(s[:, None]*c, 0, 1), edgecolors=ec, linewidths=lw))
    lo, hi = (P.min(0), P.max(0)) if limits is None else limits; a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1]); a.set_zlim(lo[2], hi[2]); a.set_box_aspect(np.maximum(np.array(hi)-lo, 1e-9), zoom=zoom); a.axis("off"); a.view_init(elev, azim)
def euler(T): T = np.asarray(T); E = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); return len(np.unique(T)) - len(E) + len(T)
def angmin(P, T):
    X = np.asarray(P)[np.asarray(T)]; o = []
    for i in range(3): u, v = X[:, (i+1) % 3]-X[:, i], X[:, (i+2) % 3]-X[:, i]; o.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u*v).sum(1))))
    return np.min(o, 0)
def box_grid(N):
    """Grid of the box of the rod with N cubes along its length."""
    a, L_ = BOX; h = L_[0]/N; return a, h, tuple(int(np.ceil(l/h)) for l in L_)

def c10_k1():
    fig = plt.figure(figsize=(L, 1.75), layout="constrained"); a, b, c = fig.add_subplot(1, 3, 1), fig.add_subplot(1, 3, 2), fig.add_subplot(1, 3, 3, projection="3d")
    for i, j in product(range(3), repeat=2):
        a.add_collection(PolyCollection([[(i, j), (i+1, j), (i+1, j+1)], [(i, j), (i, j+1), (i+1, j+1)]], fc="none", ec=BLUE, lw=.8))
    x = (1.72, .35); a.fill([1, 2, 2], [0, 0, 1], color="#F6DEC6"); a.plot(*x, "o", ms=3, color=RED); a.text(.93, -.18, "$v_0$", ha="center", fontsize=8); a.text(2.05, -.18, "$v_1$", ha="center", fontsize=8); a.text(2.13, 1.05, "$v_2$", fontsize=8); a.set_xlim(-.1, 3.1); a.set_ylim(-.3, 3.1); clean(a, "$K_1$ in the plane")
    for i, j in product((0, 2), repeat=2):
        for p in permutations(range(2)):
            for s in product((1, -1), repeat=2):
                v = [(i+1, j+1)]
                for k in p: w = list(v[-1]); w[k] += s[k]; v.append(tuple(w))
                b.add_patch(plt.Polygon(v, fc="none", ec=BLUE, lw=.8))
        b.plot(i+1, j+1, "o", ms=2.5, color=WID)
    b.set_xlim(-.1, 4.1); b.set_ylim(-.4, 4.1); clean(b, "$J_1$ in the plane")
    for p in permutations(range(3)):
        X = np.array(simplex((0, 0, 0), p), float); X += .8*(X.mean(0)-.5); c.add_collection3d(Poly3DCollection([X[list(t)] for t in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))], fc="#DCEBF5", ec=BLUE, lw=.6, alpha=.75))
    c.set_xlim(-.15, 1.15); c.set_ylim(-.15, 1.15); c.set_zlim(-.15, 1.15); c.set_box_aspect((1, 1, 1), zoom=1.1); c.axis("off"); c.view_init(18, -50); c.set_title("the six tetrahedra of a cube", pad=4); save(fig, "kuhn")

def c10_level():
    f = lambda x: x[:, 0]**2/1.7 + x[:, 1]**2 - 1 + .35*np.sin(2.2*x[:, 0]+.5); n = 9; h = 3.4/n; I = np.indices((n+1, n+1)).reshape(2, -1).T; V = np.array([-1.7, -1.53]) + h*I; F = f(V); ix = lambda i, j: i*(n+1)+j
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.7), layout="constrained"); T = [t for i, j in product(range(n), repeat=2) for t in ((ix(i, j), ix(i+1, j), ix(i+1, j+1)), (ix(i, j), ix(i+1, j+1), ix(i, j+1)))]
    S = []
    for t in T:
        s = [V[a]+F[a]/(F[a]-F[b])*(V[b]-V[a]) for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if (F[a] >= 0) != (F[b] >= 0)]
        if s: S.append(s)
    g = np.linspace(-1.75, 1.75, 300); X, Y = np.meshgrid(g, g); Z = f(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
    for a, t in zip(ax, ("signs at the vertices", "the zero of the interpolation", "and the exact curve")):
        a.add_collection(PolyCollection(V[np.array(T)], fc="none", ec="#C9C9C9", lw=.4))
        if a is ax[0]: a.scatter(*V[F < 0].T, s=6, color=BLUE, zorder=3); a.scatter(*V[F >= 0].T, s=5, color="white", ec=WID, lw=.7, zorder=3)
        else: a.add_collection(LineCollection(S, color=WID, lw=1.3))
        if a is ax[2]: a.contour(X, Y, Z, [0], colors=[BLUE], linewidths=.8)
        a.set_xlim(-1.78, 1.78); a.set_ylim(-1.6, 1.6); clean(a, t)
    save(fig, "level")

def c10_surfaces():
    fig = plt.figure(figsize=(L, 1.9))
    a, h, N = box_grid(48); V, S = grid(a, h, N); P, T = cut(V, S, rod(V)); print("rod", len(P), len(T), "chi", euler(T), "exact area?")
    paint(fig.add_axes([0, 0, .6, 1], projection="3d"), P, T, lw=.08, elev=55, azim=-80, zoom=1.0)
    V, S = grid((-1.211,)*3, 2.422/30, (30,)*3); Q, U = cut(V, S, quartic(V)); print("quartic", len(U), "chi", euler(U)); paint(fig.add_axes([.6, .05, .4, .95], projection="3d"), Q, U, lw=.08, zoom=1.0); save(fig, "surfaces")

def table10():
    a, side = test_sphere()
    for n in (10, 20, 40, 80):
        h = side/n
        for name in ("tetrahedra", "cubes"):
            if name == "tetrahedra": V, S = grid(a, h, (n,)*3); P, T = cut(V, S, sphere(V))
            else: P, T = marching_cubes(sphere, a, h, (n,)*3)
            X = P[T]; c = np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]); d = np.linalg.norm(c, axis=1); ok = d > 1e-14; n_ = c[ok]/d[ok, None]; g = X[ok].mean(1); g /= np.linalg.norm(g, axis=1)[:, None]
            ang = np.degrees(np.arccos(np.clip((n_*g).sum(1), -1, 1))); print(n, name, len(T), "chi", euler(T), "dist %.2e" % np.abs(np.linalg.norm(X.reshape(-1, 3), axis=1)-1).max(), "dist center %.2e" % np.abs(np.linalg.norm(X.mean(1), axis=1)-1).max(), "normal %.2f" % ang.max(), "area %.2e" % abs(d.sum()/2/(4*np.pi)-1), "<10: %.1f%%" % (100*np.mean(angmin(P, T) < 10)), flush=True)

def c10_ambiguous():
    fig, ax = plt.subplots(1, 3, figsize=(L*.8, 1.4), layout="constrained"); s = [(0, 0), (1, 0), (1, 1), (0, 1)]
    for a, m, t in zip(ax, (0, 1, 2), ("the ambiguous face", "separates the positive ones", "separates the negative ones")):
        a.plot(*zip(*(s+s[:1])), color="k", lw=.9)
        for k, p in enumerate(s): a.plot(*p, "o", ms=6, mec=WID if k % 2 else BLUE, mfc="white" if k % 2 else BLUE)
        q = [(.55, 0), (1, .4), (.45, 1), (0, .6)]; a.plot(*zip(*q), "o", ms=3, color=RED, ls="")
        for i, j in ((), ((0, 1), (2, 3)), ((3, 0), (1, 2)))[m] if m else (): a.plot(*zip(q[i], q[j]), color=RED, lw=1.4)
        a.set_xlim(-.15, 1.15); a.set_ylim(-.12, 1.12); clean(a, t)
    save(fig, "ambiguous")

def c10_j1a():
    fig = plt.figure(figsize=(L, 1.75), layout="constrained"); ax = [fig.add_subplot(1, 4, i) for i in (1, 2, 3)]; a3 = fig.add_subplot(1, 4, 4, projection="3d")
    for a, F, t in ((ax[0], (), "basic block"), (ax[1], {frozenset({1})}, "transition block")):
        a.add_collection(PolyCollection(simplexes(2, F), fc="#DCEBF5" if not F else "#F6DEC6", ec=BLUE if not F else WID, lw=.8)); a.plot(0, 0, "o", ms=2.5, color="k"); a.set_xlim(-2.1, 2.1); a.set_ylim(-2.1, 2.1); clean(a, t)
    J = J1a((4, 4), (0., 0.), .25); J.refine(lambda c, s: abs(math.dist(c, (.5, .5))-.33) < .75*s, 3); V, S = j1a_mesh(J); ax[2].add_collection(PolyCollection(V[S], fc="none", ec=BLUE, lw=.25)); t = np.linspace(0, 6.3, 200); ax[2].plot(.5+.33*np.cos(t), .5+.33*np.sin(t), color=WID, lw=1); ax[2].set_xlim(-.01, 1.01); ax[2].set_ylim(-.01, 1.01); clean(ax[2], "near a curve")
    F = {frozenset({3}), *(frozenset({3, s*k}) for s in (1, -1) for k in (1, 2))}; X = simplexes(3, F); f = X[:, 1:]; a3.add_collection3d(Poly3DCollection(f, fc="#F6DEC6", ec=WID, lw=.4)); a3.set_xlim(-2, 2); a3.set_ylim(-2, 2); a3.set_zlim(-2, 2); a3.set_box_aspect((1, 1, 1), zoom=1.15); a3.axis("off"); a3.view_init(25, -55); a3.set_title("in space", pad=4); save(fig, "j1a")

def numbers_j1a():
    every = set(); g = np.random.default_rng(0)
    print("basic:", np.unique(dihedrals(simplexes(3).reshape(-1, 3), np.arange(192).reshape(-1, 4)).round(1)))
    rot = [frozenset(x) for k in (1, 2) for x in {tuple(sorted(s*i for s, i in zip(sg, ii))) for ii in __import__("itertools").combinations((1, 2, 3), k) for sg in product((1, -1), repeat=k)}]; fct = [r for r in rot if len(r) == 1]; ar = [r for r in rot if len(r) == 2]; lo, hi, seens = 180, 0, 0
    for m in range(2**6):                                   # all the sets of refined faces and edges
        Fs = {fct[i] for i in range(6) if m >> i & 1}; base = Fs | {r for r in ar if any(f < r for f in Fs)}; free = [r for r in ar if r not in base]
        for k in range(2**len(free)):
            F = base | {r for i, r in enumerate(free) if k >> i & 1}; X = simplexes(3, F); d = dihedrals(X.reshape(-1, 3), np.arange(4*len(X)).reshape(-1, 4)); lo, hi, seens = min(lo, d.min()), max(hi, d.max()), seens+1
    print("transition: sets examined", seens, "dihedrals %.1f %.1f" % (lo, hi))
    a, h, N = (-1.62, -.93, -.44), 3.24/8, (8, 5, 2)       # rod: adaptation to detail
    for nm in (2, 3):
        U = 2**nm; J = J1a(N, a, h); J.refine(lambda c, s: abs(rod(c)[0]) < 1.0*s, nm); V, S = j1a_mesh(J); P, T = cut(V, S, rod(V)); J2 = np.prod([k*U for k in N])
        print("J1a level", nm, "blocks", len(J.blocks), "against", J2, "tetrahedra", len(S), "against", 48*J2, "triangles", len(T), "chi", euler(T), flush=True)

def numbers_follow():
    f1 = lambda x: float(np.linalg.norm(x) - 1); a, side = test_sphere()
    for n in (16, 32, 64):
        t = time.time(); P, C, av = follow(f1, a, side/n, (1, 0, 0)); print("continuation n", n, "evaluations", av, "of", (n+1)**3, "cells", len(C), "vertices", len(P), "%.1f s" % (time.time()-t), flush=True)
    G = lambda x: np.array([x[0]**2+x[1]**2-1, x[2]**2+x[3]**2-1])
    for h in (.4, .2):
        P, C, av = follow(G, (-1.53,)*4, h, (1, 0, 1, 0)); print("torus R4 h", h, "vertices", len(P), "cells", len(C), "evaluations", av, "error %.3f" % max(np.abs(G(p)).max() for p in P), "kinds", np.unique([len(c) for c in C], return_counts=True), flush=True)

def c10_curves():
    fig = plt.figure(figsize=(L*.8, 1.75), layout="constrained")
    for k, r in enumerate((.8, 1.0)):
        a = fig.add_subplot(1, 2, k+1, projection="3d"); F = lambda x: np.array([x@x-4, (x[0]-1)**2+x[1]**2-r*r]); seg = []; ps = [(1, r, math.sqrt(4-1-r*r))] + ([(1, r, -math.sqrt(3-r*r))] if r < 1 else [])
        for x0 in ps: P, C, av = follow(F, (-2.23,)*3, .173, x0); seg += [P[c] for c in C if len(c) == 2]; print("curve r", r, "segments", len(C), "evaluations", av)
        u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]; a.plot_wireframe(2*np.cos(u)*np.sin(v), 2*np.sin(u)*np.sin(v), 2*np.cos(v), color="#CFCFCF", lw=.2); a.add_collection3d(Line3DCollection(seg, color=WID, lw=1.5)); a.set_box_aspect((1, 1, 1), zoom=1.35); a.axis("off"); a.view_init(22, 35); a.set_title(f"$r={str(r) if r < 1 else 1}$", pad=0)
    save(fig, "curves")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [c10_k1, c10_level, c10_surfaces, c10_ambiguous, c10_j1a, c10_curves, table10, numbers_j1a, numbers_follow]): f()
