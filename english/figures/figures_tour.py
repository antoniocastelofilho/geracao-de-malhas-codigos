"""Makes the figures and the numbers of the tour of the two volumes: the connecting rod, in the plane and in
space. The part in space uses the meshes that figures_tetrahedra.py (meshes) and figures_operators.py
(surfaces) store in output/."""
from figures_operators import *
from figures_overset import background
from data_moving import traverse, edge, height, smallest2
from chimera import Chimera, shell
from blocks import block_mesh
from elliptic import winslow
from algebraic import corners
from adapt import solve_system, estimate, mark, bisect
from springs import gradients
from structure import triangles
from delaunay import delaunay
from constrained import constrained_delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial import cKDTree

section = lambda x: rod(np.c_[np.atleast_2d(x), np.zeros(len(np.atleast_2d(x)))])
C1, R1, C2, R2 = np.array((-.85, 0)), .28, np.array((.95, 0)), .15           # the two holes

def outer(n=4000):
    """The outer contour of the section, counterclockwise, starting at (largest x, 0), with n + 1 equally
    spaced points."""
    g = np.linspace(-1.6, 1.5, 1241), np.linspace(-.75, .75, 601); G = np.stack(np.meshgrid(*g), -1); c = plt.contour(*g, section(G.reshape(-1, 2)).reshape(601, 1241), [0]); X = max((p for q in c.allsegs for p in q), key=len); plt.close("all")
    for _ in range(4):
        e = 1e-6; d = np.stack([(section(X+e*v)-section(X-e*v))/(2*e) for v in np.eye(2)], 1); X = X-(section(X)/(d*d).sum(1))[:, None]*d
    X = X[:-1]; X = X[::-1] if np.cross(np.c_[X, 0*X[:, :1]], np.c_[np.roll(X, -1, 0), 0*X[:, :1]])[:, 2].sum() < 0 else X; X = np.roll(X, -np.argmax(X[:, 0]), 0); X = np.r_[X, X[:1]]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(X, axis=0).T))]; t = np.linspace(0, s[-1], n+1); return np.stack([np.interp(t, s, X[:, k]) for k in (0, 1)], 1)
EXT = outer()
circle = lambda c, r, m: c+r*np.stack([np.cos(-2*np.pi*np.arange(m)/m), np.sin(-2*np.pi*np.arange(m)/m)], 1)
def ring_s(i, m): return [(i+k, i+(k+1) % m) for k in range(m)]
def plate(n=120, m1=28, m2=18, cutoff=False):
    """Contour of the section: the outer one and the two holes, with the material on the left. With cutoff, a
    narrow crack in the bar."""
    X = EXT[:-1][np.linspace(0, len(EXT)-1, n, endpoint=False).astype(int)]
    if cutoff:
        x0, w, y1 = .16, .006, -.02; k = np.flatnonzero(~((X[:, 1] < 0) & (abs(X[:, 0]-x0) < .02))); X = X[k]; i = next(i for i in range(len(X)) if X[i, 1] < 0 and X[i, 0] < x0 < X[(i+1) % len(X), 0]); y = X[i, 1]; X = np.r_[X[:i+1], [(x0-w, y), (x0-w, y1), (x0+w, y1), (x0+w, y)], X[i+1:]]
    n = len(X); P = np.r_[X, circle(C1, R1, m1), circle(C2, R2, m2)]; return [tuple(p) for p in P.tolist()], ring_s(0, n)+ring_s(n, m1)+ring_s(n+m1, m2)

def heat(P, T):
    """Temperature 1 on the smaller hole and 0 on the larger, without loss through the outer contour; returns
    u and the heat that passes."""
    P = np.asarray(P, float); T = np.asarray(T); S = laplacian(P, T)[0].tocsr(); q = np.zeros(len(P)); us = np.unique(T); fr = lambda c, r: us[np.hypot(*(P[us]-c).T) < r+1e-9]; a, b = fr(C2, R2), fr(C1, R1); u = np.zeros(len(P)); u[a] = 1; l = np.setdiff1d(us, np.r_[a, b]); u[l] = spsolve(S[l][:, l].tocsc(), -(S[l][:, a]@u[a])); return u, u@(S@u)
def compact2(P, T): T = np.asarray(T); u, i = np.unique(T, return_inverse=True); return np.asarray(P, float)[u], i.reshape(-1, 3)
def summary(name, P, T): P, T = compact2(P, T); print("%-14s v %d t %d angles %.1f to %.1f q min %.3f mean %.3f heat %.4f" % (name, len(P), len(T), *extremes(P, T), qual(P, T).min(), qual(P, T).mean(), heat(P, T)[1]), flush=True); return P, T

def flats0():
    D = {}; P, S = plate(); h = .07; T = np.array(triangles(constrained_delaunay(P, S))); X = np.array(P); seg = [(P[a], P[b]) for a, b in S]; T = T[[inside(tuple(g), seg) for g in X[T].mean(1)]]; D["contour"] = summary("contour", X, T)
    D["refinement"] = summary("refinement", *ruppert(P, S, 25, lambda x: h/3**.5)[:2]); V, R = split_contour(P, S, h); D["front"] = summary("front", *advance(V, R, lambda x: h))
    f = lambda x: float(section(np.array(x)[None])[0]); Q = Quadtree((-1.7, -1.6), 3.2); Q.refine(lambda c, s: f(c) < s*.7072 and s > h, 12); Q.balance(); D["quadtree"] = summary("quadtree", *snap(*triangulate_leaves(Q), f, .3))
    for k in ("refinement", "front", "quadtree"): X, T = D[k]; L_ = free_of(T); D[k+"+"] = summary(k+" optimal", optimize_mesh(guarded_average(X, T, L_, 10), T, L_, 5), T)
    P, S = plate(480, 112, 72)
    for hh in (.1, .05, .025, .0125): X, T = compact2(*ruppert(P, S, 25, lambda x: hh)[:2]); print("plate h %.4f t %d heat %.5f" % (hh, len(T), heat(X, T)[1]), flush=True)
    return D

def blocks0(n=8):
    """Nine blocks: four around each hole and the bar."""
    N = len(EXT)-1; who = lambda c, a: int(np.argmin(abs(np.angle(((EXT[:-1]-c)@np.array([1, 1j]))*np.exp(-1j*np.radians(a)))+(np.hypot(*(EXT[:-1]-c).T) > .75)*9)))
    a1, a2 = [-30, 30, 125, 235], [150, 210, 305, 415]; i1, i2 = [who(C1, a) for a in a1], [who(C2, a) for a in a2]; inside_ = lambda c, r, a: c+r*np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
    V = [inside_(C1, R1, a) for a in a1]+[EXT[i] for i in i1]+[inside_(C2, R2, a) for a in a2]+[EXT[i] for i in i2]; B = [(k, k+4, (k+1) % 4+4, (k+1) % 4) for k in range(4)]+[(8+k, 12+k, 12+(k+1) % 4, 8+(k+1) % 4) for k in range(4)]+[(4, 13, 12, 5)]; cur = {}
    arc = lambda i, j: (lambda s: EXT[int(round(i+s*((j-i) % N))) % N]); ang = lambda c, r, a, b: (lambda s: inside_(c, r, a+s*((b-a) % 360)))
    for k in range(4):
        q = (k+1) % 4; cur[k, q] = ang(C1, R1, a1[k], a1[q]); cur[8+k, 8+q] = ang(C2, R2, a2[k], a2[q])
        if k: cur[4+k, 4+q] = arc(i1[k], i1[q])
        if k: cur[12+k, 12+q] = arc(i2[k], i2[q])
    cur[4, 13] = arc(i1[0], i2[1]); cur[12, 5] = arc(i2[0], i1[1]); from blocks import classes; cl = classes(B); num = {}
    for (a, b), k in cl.items():
        d = np.linalg.norm(np.subtract(V[a], V[b])) if (a, b) not in cur and (b, a) not in cur else None; s = np.linspace(0, 1, 60); c = cur.get((a, b)) or cur.get((b, a)); d = d if c is None else np.hypot(*np.diff([c(x) for x in s], axis=0).T).sum(); num.setdefault(k, []).append(d)
    nk = {k: max(3, round(np.mean(v)/.055)) for k, v in num.items()}; X, Q = block_mesh(V, B, nk, cur); Y, rounds = winslow(X, Q); print("blocks: classes", nk, "vertices", len(X), "cells", len(Q), "smallest sine %.3f -> %.3f" % (corners(X, Q).min(), corners(Y, Q).min()), "turns", rounds); E = [[cur[a, b](s) for s in np.linspace(0, 1, 40)] if (a, b) in cur else [cur[b, a](s) for s in np.linspace(0, 1, 40)] if (b, a) in cur else [V[a], V[b]] for a, b in cl]
    return X, Y, Q, E

def crack():
    """Plate with a crack: uniform refinement and adaptive cycle."""
    P, S = plate(cutoff=True); P, T, _ = ruppert(P, S, 25, lambda x: .09); P, T = compact2(P, T); X = P[T]; l = np.stack([np.hypot(*(X[:, i-2]-X[:, i-1]).T) for i in range(3)], 1); k = l.argmax(1); T = np.stack([T[np.arange(len(T)), (k+j) % 3] for j in (1, 2, 0)], 1); o = {}
    for style, N in (("equal", 60000), ("adapted", 40000)):
        A, B = P, T; H = []
        while True:
            u, q = heat(A, B); H.append((len(A), len(B), q))
            if style == "adapted" and "fig" not in o and len(A) > 900: o["fig"] = A, B, u
            if len(A) > N: break
            eta = estimate(A, B, u, lambda x: np.zeros(x.shape[:-1])); A, B = bisect(A, B, range(len(B)) if style == "equal" else mark(eta, .4))
        o[style] = np.array(H); print(style, [(int(a), int(b), round(c, 5)) for a, b, c in H], flush=True)
    return o

def moved():
    """The region around the turning rod, with springs, and the rod's own mesh over a background."""
    X = EXT[:-1][np.linspace(0, len(EXT)-1, 90, endpoint=False).astype(int)]; b = 2.; R = [(-b, -b), (b, -b), (b, b), (-b, b)]; S = ring_s(0, 4)+[(4+(i+1) % 90, 4+i) for i in range(90)]; P, T, S = ruppert(R+[tuple(p) for p in X], S, 25., lambda c: .05+.16*float(np.hypot(*(X-c).T).min())); P, T, S = np.array(P), np.array(T), np.array(S); F = np.unique(S); c = np.abs(P[F]).max(1) < 1.9
    def target(s): a = np.radians(120)*s; Q = P[F].copy(); Q[c] = Q[c]@np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); return Q
    D = {"P": P, "T": T, "S": S}
    for n, m in (("sides", edge), ("heights", height)): Q, a, o = traverse(P, T, F, target, m, np.arange(0, 121, 10.), smallest2, 2.5); D[n] = Q, a, o; print("rotate", n, len(T), "up to", a, [round(x, 1) for x in o], flush=True)
    D["40"] = traverse(P, T, F, lambda s: target(s*40/120), height, np.arange(0, 41, 10.), smallest2, 2.5)[0]
    h = .05; Dd = h*2**.5; dl = 2.2*Dd; m = 140; Y = shell(EXT[:-1][np.linspace(0, len(EXT)-1, m, endpoint=False).astype(int)], np.linspace(0, dl, 5)); D["shell"] = Y; J = np.array([np.cross(np.r_[Y[(i+1) % m, j]-Y[i, j], 0], np.r_[Y[i, j+1]-Y[i, j], 0])[2] for i in range(m) for j in range(4)]); print("shell jacobian", J.min(), J.max()); D["chimera"] = [Chimera(background(b, b, h), [Y@np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])], Dd) for a in np.radians((0, 40, 120))]; print("orphans", [len(q.orphans) for q in D["chimera"]]); return D

def heat3(P, T):
    P = np.asarray(P, float); T = np.asarray(T); G = gradients(P, T); V = abs(np.linalg.det(P[T[:, 1:]]-P[T[:, :1]]))/6; K = np.einsum("tik,tjk,t->tij", G, G, V); n = len(P); S = coo_matrix((K.ravel(), (np.repeat(T, 4, 1).ravel(), np.tile(T, (1, 4)).ravel())), (n, n)).tocsr(); B = np.unique(boundary3(T)); r = lambda c, R, q: B[np.hypot(P[B, 0]-c, P[B, 1]) < R-q*np.cos(np.pi/4)]; a, b = r(.95, .28, .13), r(-.85, .45, .17); u = np.zeros(n); u[a] = 1; l = np.setdiff1d(np.unique(T), np.r_[a, b]); u[l] = splu(S[l][:, l].tocsc()).solve(-(S[l][:, a]@u[a])); return u, u@(S@u), V.sum()
def boundary3(T): from figures_tetrahedra import boundary; return boundary(T)
def solid():
    M = pickle.load(open("../output/c12.pkl", "rb")); D = pickle.load(open("../output/c14.pkl", "rb"))
    for n in ("refinement+", "front+", "lattice+", "octree+", "J1a+"): u, q, v = heat3(*M[n][:2]); print("solid", n, len(M[n][1]), "heat %.5f volume %.4f" % (q, v), flush=True)
    from lattice import lattice; from stuffing import stuffing
    for h in (.115, .0575, .04, .02875): V, W = lattice((-1.62-h/2, -.93, -.44), h, tuple(int(np.ceil(x/h)) for x in (3.335, 1.9, .9))); P, T = stuffing(rod, V, W, .25); u, q, v = heat3(P, T); print("lattice h %.4f t %d heat %.5f volume %.4f" % (h, len(T), q, v), flush=True)

STORE = "../output/c0.pkl"
le = lambda: pickle.load(open(STORE, "rb"))
def frame(a, t=None, x=(-1.52, 1.41), y=(-.68, .68)): a.set_xlim(*x); a.set_ylim(*y); clean(a, t)
def contours(a, **k):
    for X in (EXT, np.r_[circle(C1, R1, 90), circle(C1, R1, 90)[:1]], np.r_[circle(C2, R2, 60), circle(C2, R2, 60)[:1]]): a.plot(*X.T, **{**dict(color="k", lw=.9), **k})
def tour_heat():
    P, T = le()["flats0"]["refinement+"]; u, q = heat(P, T); fig, ax = plt.subplots(1, 3, figsize=(L, 1.02), layout="constrained")
    a = ax[0]; a.fill(*EXT.T, color="#DCEBF5", lw=0); a.add_patch(plt.Circle(C1, R1, color="w")); a.add_patch(plt.Circle(C2, R2, color="w")); contours(a); a.text(*C1, "cold", ha="center", va="center", fontsize=7.5, color=BLUE); a.annotate("hot", C2, (.72, .53), fontsize=7.5, color=RED, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=RED, lw=.6, shrinkB=2)); frame(a, "the part")
    mesh(ax[1], P, T, lw=.25); frame(ax[1], "the mesh"); a = ax[2]; c = a.tricontourf(*P.T, T, u, np.linspace(0, 1, 21), cmap="RdYlBu_r"); c.set_edgecolor("face"); a.tricontour(*P.T, T, u, np.linspace(.1, .9, 9), colors="k", linewidths=.3); contours(a); frame(a, "the temperature"); save(fig, "tour_heat")
def tour_blocks():
    X, Y, Q, E = le()["blocks0"]; fig, a = plt.subplots(figsize=(L*.72, 1.75), layout="constrained"); mesh(a, Y, Q, fc="#EAF3FA", lw=.4)
    for e in E: a.plot(*np.array(e).T, color=WID, lw=1)
    frame(a); save(fig, "tour_blocks")
def tour_flat():
    D = le()["flats0"]; fig, ax = plt.subplots(2, 2, figsize=(L, 2.75), layout="constrained")
    for a, k, t in zip(ax.flat, ("contour", "refinement", "front", "quadtree"), ("Delaunay, boundary only", "Delaunay refinement", "advancing front", "quadtree")): mesh(a, *D[k], lw=.35); contours(a, lw=.7); frame(a, t)
    save(fig, "tour_flat")
def tour_change():
    M = le(); D = M["moved"]; fig, ax = plt.subplots(1, 3, figsize=(L, 1.85), layout="constrained"); lim = dict(x=(-1.45, 1.45), y=(-1.45, 1.45)); a = ax[0]; mesh(a, D["40"], D["T"], lw=.3); lines(a, D["40"], D["S"], lw=.8); frame(a, "stretch the mesh", **lim)
    C = D["chimera"][1]; a = ax[1]; X = C.X[0]; e = C.state[:C.ini[1]].reshape(X.shape[:2]) != 0; s = [X[[i, i+1], [j, j]] for i in range(len(X)-1) for j in range(X.shape[1]) if e[i, j] and e[i+1, j]]+[X[[i, i], [j, j+1]] for i in range(len(X)) for j in range(X.shape[1]-1) if e[i, j] and e[i, j+1]]; a.add_collection(LineCollection(s, colors=GRAY, lw=.3)); Y = C.X[1]; Z = np.r_[Y, Y[:1]]; a.add_collection(LineCollection([*Z.transpose(1, 0, 2), *Y], colors=BLUE, lw=.35)); a.plot(*Z[:, 0].T, color="k", lw=.8); frame(a, "carry the mesh along", **lim)
    P, T, u = M["crack"]["fig"]; a = ax[2]; mesh(a, P, T, lw=.3); frame(a, "refine where needed", (-.02, .34), (-.18, .18)); a.set_clip_on(True); save(fig, "tour_change")
def tour_space():
    from figures_tetrahedra import four, mesh_cut
    D = pickle.load(open("../output/c14.pkl", "rb")); M = pickle.load(open("../output/c12.pkl", "rb")); lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3))); X = cloud(2500, 0, 0); X = X[0] if isinstance(X, tuple) else X
    def points(a): a.scatter(*X.T, s=.5, color=BLUE, lw=0, depthshade=False); a.set_xlim(lim[0][0], lim[1][0]); a.set_ylim(lim[0][1], lim[1][1]); a.set_zlim(lim[0][2], lim[1][2]); a.set_box_aspect(lim[1]-lim[0], zoom=1.12); a.axis("off"); a.view_init(55, -80); a.patch.set_alpha(0)
    def sup(k): return lambda a: (paint(a, *D[k], lw=.2, limits=lim, elev=55, azim=-80, zoom=1.12), a.patch.set_alpha(0))
    four("tour_space", [("the points", points), ("the surface", sup("rod")), ("remeshed", sup(("rod", .08))), ("filled with tetrahedra", lambda a: mesh_cut(a, *M["refinement+"][:2]))])
def tour_map():
    E = ["Coordinate transformation", "Structures and quality", "Algebraic and blocks", "Differential equations", "Delaunay triangulations", "Delaunay refinement ", "Advancing front", "Quadtrees", "Optimization", "Moving meshes", "Overset meshes", "Adaptation"]; W = ["Surfaces", "Implicit modeling", "Point clouds", "Operators on surfaces", "Tetrahedra", "Hexahedra, boundary layer", "Motion in space", "Applications"]
    connect = {13: (1, 4, 12), 14: (8,), 15: (5,), 16: (2, 9, 10), 17: (2, 5, 6, 7, 8, 9), 18: (3, 4, 7), 19: (10, 11), 20: (12,)}; colr = {13: BLUE, 14: WID, 15: GREEN, 16: RED, 17: BLUE, 18: WID, 19: GREEN, 20: GRAY}; fig, a = plt.subplots(figsize=(L, 3.5)); a.set_position([0, 0, 1, 1]); a.set_xlim(0, 1); a.set_ylim(-.3, 12.9); a.axis("off"); ye = lambda k: 12-k; yd = lambda k: 11-(k-13)*11/7; from matplotlib.path import Path as C_; from matplotlib.patches import PathPatch
    for d, L_ in connect.items():
        for n, k in enumerate(L_): y0, y1 = ye(k), yd(d)+.12*((len(L_)-1)/2-n); a.add_patch(PathPatch(C_([(.385, y0), (.5, y0), (.52, y1), (.635, y1)], [1, 4, 4, 4]), fc="none", ec=colr[d], lw=.9))
    for k, s in enumerate(E, 1): a.text(.375, ye(k), f"{s}  {k}", ha="right", va="center", fontsize=9)
    for k, s in enumerate(W, 13): a.text(.645, yd(k), f"{k}  {s}", ha="left", va="center", fontsize=9)
    a.text(.375, 12.25, "Volume 1, in the plane", ha="right", weight="bold", fontsize=9); a.text(.645, 12.25, "Volume 2, in space", weight="bold", fontsize=9); fig.savefig(OUTPUT/"tour_map.pdf", dpi=300, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 3.5]]), pad_inches=0); plt.close(fig)

if __name__ == "__main__":
    import sys
    sums = ["flats0", "blocks0", "crack", "moved", "solid"]; which = sys.argv[1:] or sums+["tour_heat", "tour_blocks", "tour_flat", "tour_change", "tour_space", "tour_map"]
    for f in which:
        v = globals()[f]()
        if f in sums: A = le() if Path(STORE).exists() else {}; pickle.dump({**A, f: v}, open(STORE, "wb"))
