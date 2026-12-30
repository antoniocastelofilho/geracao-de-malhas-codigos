"""Makes the figures and the numbers of the chapter on quadtrees."""
from figures_front import *
from quadtree import Quadtree
from leaves import triangulate_leaves
from snapping import snap
from octree import Octree, tets
from itertools import product

def frames(a, Q, **k): a.add_collection(PolyCollection([[(c[0]-s/2, c[1]-s/2), (c[0]+s/2, c[1]-s/2), (c[0]+s/2, c[1]+s/2), (c[0]-s/2, c[1]+s/2)] for c, s in map(Q.box, Q.leaves)], **{**dict(fc="none", ec=BLUE, lw=.5), **k}))
def sgn(P, S):
    """Signed distance to the contour: negative in the water."""
    A = np.array([P[a] for a, _ in S]); D = np.array([P[b] for _, b in S]) - A; C = [(P[a], P[b]) for a, b in S]; n2 = (D*D).sum(1)
    def f(x):
        r = np.array(x) - A; t = np.clip((r*D).sum(1)/n2, 0, 1); d = float(np.sqrt((((r - t[:, None]*D)**2).sum(1)).min()))
        return -d if inside(x, C) else d
    return f
def area(P, T): return sum(orient(*(P[i] for i in t)) for t in T)/2
ROOT = ((.3, -.6), 3.4)
def lake_tree(f, h, nmax=12):
    """Splits only the cells that touch the water and have side larger than h."""
    Q = Quadtree(*ROOT); Q.refine(lambda c, s: f(c) < s*.7072 and s > h(c), nmax); n = len(Q.leaves); Q.balance(); return Q, n

def c9_tree():
    x = (.31, .37); fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained"); Q = Quadtree(); Q.refine(lambda c, s: max(abs(c[0]-x[0]), abs(c[1]-x[1])) < s/2, 6); n = len(Q.leaves)
    frames(ax[0], Q); ax[0].plot(*x, "o", ms=2, color=RED); Q.balance(); frames(ax[1], Q); P, T = triangulate_leaves(Q); mesh(ax[2], P, T, fc="none"); print("tree:", n, len(Q.leaves), "triangles", len(T))
    for a, t in zip(ax, ("the tree", "balanced", "triangles")): a.set_xlim(-.01, 1.01); a.set_ylim(-.01, 1.01); clean(a, t)
    save(fig, "tree")

def c9_morton():
    fig, ax = plt.subplots(1, 2, figsize=(L*.75, 1.75), layout="constrained")
    def idx(l, i, j): return sum(((i >> k & 1) | (j >> k & 1) << 1) << 2*k for k in range(l))
    for a, m in ((ax[0], 0), (ax[1], 1)):
        Q = Quadtree(); Q.refine(lambda c, s: s > .3 or m and math.dist(c, (.4, .6)) < .9*s, 4 if m else 2); Q.balance(); frames(a, Q)
        F = sorted(Q.leaves, key=lambda q: idx(*q) << 2*(8-q[0])); C = np.array([Q.box(q)[0] for q in F]); a.plot(*C.T, color=WID, lw=.9)
        if not m:
            for k, c in enumerate(C): a.text(c[0]+.03, c[1]+.03, str(idx(*F[k])), fontsize=7, color="k")
        a.set_xlim(-.01, 1.01); a.set_ylim(-.01, 1.01); clean(a)
    save(fig, "morton")

def c9_snapping():
    P, S = lake(); f = sgn(P, S); target = sum(P[a][0]*P[b][1]-P[b][0]*P[a][1] for a, b in S)/2; print("exact area", target)
    for h in (.05, .0125):
        Q, n = lake_tree(f, lambda x: h if h > .02 else max(h, .3*abs(f(x)))); V, T = triangulate_leaves(Q); print("h", h, "leaves", n, len(Q.leaves), "background triangles", len(T))
        for al in (0, .1, .2, .3, .35, .4, .45):
            W, U = snap(V, T, f, al); inv = sum(orient(*(W[i] for i in t)) <= 0 for t in U); print("  alpha", al, len(U), "angles %.1f %.1f" % extremes(W, U), "inverted", inv, "error in the area %.2f%%" % (100*(area(W, U)/target-1)), flush=True)
    Q, n = lake_tree(f, lambda x: .055); V, T = triangulate_leaves(Q); fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained")
    for a, al, t in zip(ax, (None, 0, .3), ("the background mesh", "cutting only", "snapping and cutting")):
        X, Y = (V, T) if al is None else snap(V, T, f, al); mesh(a, X, Y, fc="none", lw=.5); lines(a, P, S, color=WID if al is None else "k", lw=.9); a.set_xlim(1.08, 1.68); a.set_ylim(.6, 1.2); clean(a, t); a.set_clip_on(True)
    save(fig, "snapping")

def table9():
    """The three methods on the same lake, with the same size function."""
    P, S = lake(); f = sgn(P, S); target = sum(P[a][0]*P[b][1]-P[b][0]*P[a][1] for a, b in S)/2; M = {}
    for name, h in (("50 m", lambda x: .05), ("variable", lambda x: min(.1, 3**.5*H(x)))):
        t = time.time(); A = ruppert(P, S, 25, lambda x: h(x)/3**.5)[:2]; ta = time.time()-t
        V, R = [tuple(p) for p in P], []                   # contour split according to h
        for a, b in S:
            m = [(P[a][k]+P[b][k])/2 for k in (0, 1)]; k = max(1, round(math.dist(P[a], P[b])/h(m))); ind = [a, *range(len(V), len(V)+k-1), b]; V += [tuple(P[a][q]+i/k*(P[b][q]-P[a][q]) for q in (0, 1)) for i in range(1, k)]; R += zip(ind, ind[1:])
        t = time.time(); B = advance(V, R, h); tb = time.time()-t
        t = time.time(); Q, n = lake_tree(f, h); C = snap(*triangulate_leaves(Q), f, .3); tc = time.time()-t; print(name, "leaves", n, len(Q.leaves)); M[name] = A, B, C
        for q, (X, T), z in (("refinement", A, ta), ("front", B, tb), ("quadtree", C, tc)): print("  %-12s vertices %d triangles %d angles %.1f %.1f q %.3f area %+.2f%% time %.2f" % (q, len(X), len(T), *extremes(X, T), mean_quality(X, T), 100*(area(X, T)/target-1), z), flush=True)
    fig, ax = plt.subplots(3, 1, figsize=(L*.74, 3.5), layout="constrained")
    for a, (X, T), t in zip(ax, M["variable"], ("Delaunay refinement", "advancing front", "quadtree")): mesh(a, X, T, fc="none", lw=.3); lines(a, P, S, lw=.8); a.autoscale(); clean(a, t)
    save(fig, "three")

def dihedrals(P, T):
    X = np.array(P, float)[np.array(T)]; o = []
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        k, l = [m for m in range(4) if m not in (i, j)]; e = X[:, j]-X[:, i]; e /= np.linalg.norm(e, axis=1)[:, None]; u, v = X[:, k]-X[:, i], X[:, l]-X[:, i]; u = u-(u*e).sum(1)[:, None]*e; v = v-(v*e).sum(1)[:, None]*e
        o.append(np.degrees(np.arccos(np.clip((u*v).sum(1)/np.linalg.norm(u, axis=1)/np.linalg.norm(v, axis=1), -1, 1))))
    return np.array(o).T

def c9_octree():
    f = lambda c: math.dist(c, (.5, .5, .5)) - .33; O = Octree(); O.refine(lambda c, s: s > .3 or abs(f(c)) < .9*s, 5); n = len(O.leaves); O.balance(); P, T = tets(O); d = dihedrals(P, T); print("octree", n, len(O.leaves), "tetrahedra", len(T), "per leaf %.1f" % (len(T)/len(O.leaves)), "dihedrals", np.unique(d.round(1)))
    kinds = {}
    for t, x in zip(T, d): kinds.setdefault(tuple(np.sort(x.round(1))), []).append(t)
    for k, v in kinds.items(): print("  kind", k, len(v))
    O = Octree(); O.refine(lambda c, s: s > .3 or abs(f(c)) < .9*s, 4); O.balance(); P, T = tets(O); P = np.array(P); X = P[np.array(T)]
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(L*.9, 2.1), layout="constrained"); a1, a2 = fig.add_subplot(1, 2, 1, projection="3d"), fig.add_subplot(1, 2, 2, projection="3d")
    def faces(sel):
        c = {}
        for t in sel:
            for i in range(4): s = tuple(sorted(t[:i]+t[i+1:])); c[s] = c.get(s, 0)+1
        return [s for s, m in c.items() if m == 1]
    F = faces([t for t, x in zip(T, X) if x[:, 1].mean() > .5]); a1.add_collection3d(Poly3DCollection(P[np.array(F)], fc="#DCEBF5", ec=BLUE, lw=.25)); a1.set_title("half an octree in tetrahedra", pad=0)
    c = [p for p in product((-1, 1), repeat=3)]; o = np.zeros(3); v = [np.array(p, float) for p in ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))]
    for i, j in product(range(8), repeat=2):
        if i < j and sum(x != y for x, y in zip(c[i], c[j])) == 1: a2.plot(*zip(c[i], c[j]), color=GRAY, lw=.7)
    for t, colr in (((v[0], v[1], v[2]), "#DCEBF5"), ((v[0], v[2], v[3]), "#F6DEC6")): a2.add_collection3d(Poly3DCollection([t, (o, t[0], t[1]), (o, t[1], t[2]), (o, t[2], t[0])], fc=colr, ec=BLUE, lw=.8, alpha=.7))
    a2.set_title("the cones over a face", pad=0)
    for a, l in ((a1, (0, 1)), (a2, (-1, 1))): a.set_xlim(l); a.set_ylim(l); a.set_zlim(l); a.set_box_aspect((1, 1, 1), zoom=1.15); a.axis("off"); a.view_init(20, -60)
    save(fig, "octree")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [c9_tree, c9_morton, c9_snapping, table9, c9_octree]): f()
