"""Makes the figures and the numbers of the chapter on operators on surfaces."""
from figures_clouds import *
from laplace import laplacian, curvature, flux, taubin, edit
from optimal import qualities, best_point, optimize_mesh
from lloyd import lloyd
from remesh import remesh
from improve3 import improve3, dihedrals as dihedrals3
import pickle

torus = lambda x: np.hypot(np.hypot(x[:, 0], x[:, 1])-1, x[:, 2])-.4
def back_to(f): return lambda x: project(f, np.atleast_2d(x), 3)[0]
def angles(P, T):
    X, o = P[T], []
    for i in range(3): u, w = X[:, (i+1) % 3]-X[:, i], X[:, (i+2) % 3]-X[:, i]; o.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, w), axis=1), (u*w).sum(1))))
    return np.array(o)
def surface_volume(P, T): return np.einsum("ij,ij->", P[T[:, 0]], np.cross(P[T[:, 1]], P[T[:, 2]]))/6
def sides(T): return np.unique(np.sort(np.vstack([T[:, :2], T[:, 1:], T[:, ::2]]), 1), axis=0)
def report(name, P, T, f):
    a = angles(P, T); g = np.bincount(sides(T).ravel()); E = np.linalg.norm(P[sides(T)[:, 0]]-P[sides(T)[:, 1]], axis=1); d = surface_distance(f, P); b = surface_distance(f, P[T].mean(1))
    print("%-26s v %d t %d chi %d angles %.1f to %.1f, mean of the smallest %.1f, >30: %.1f%%, <10: %.1f%%, degree 6: %.0f%%, edges %.3f +- %.0f%%, dist vertices %.4f centers rms %.5f max %.4f" % (name, len(P), len(T), euler(T), a.min(), a.max(), a.min(0).mean(), 100*(a.min(0) > 30).mean(), 100*(a.min(0) < 10).mean(), 100*(g == 6).mean(), E.mean(), 100*E.std()/E.mean(), d.max(), np.sqrt((b**2).mean()), b.max()), flush=True)

def surfaces():
    D = {}; a, h, N = box_grid(40); P, T = map(np.array, marching_cubes(rod, a, h, N)); report("rod, cubes", P, T, rod); D["rod"] = P, T
    for hh in (.08, .05): t = time.time(); Q, W = remesh(P, T, hh, back_to(rod)); t = time.time()-t; report("rod, remeshed %.2f" % hh, Q, W, rod); print("   %.1f s" % t); D["rod", hh] = Q, W
    P, T = map(np.array, marching_cubes(torus, (-1.53, -1.52, -.51), .1, (31, 31, 11))); Q, W = remesh(P, T, .1, back_to(torus)); D["torus"] = (P, T), (Q, W)
    for n, (X, Y) in (("torus, cubes", (P, T)), ("torus, remeshed", (Q, W))):
        report(n, X, Y, torus); c = np.hypot(X[:, 0], X[:, 1])-1; R = np.hypot(X[:, 0], X[:, 1]); ex = np.abs(.5*(1/.4+(c/.4)/R)); H = curvature(X, Y); e = np.abs(H-ex)/ex; print("   curvature: median relative error %.3f, 90%% %.3f, maximum %.3g" % (np.median(e), np.quantile(e, .9), e.max()), flush=True)
    pickle.dump(D, open("../output/c14.pkl", "wb"))

def noise():
    D = pickle.load(open("../output/c14.pkl", "rb")); P, T = D["rod", .05]; g = np.random.default_rng(1); X = P+.01*g.normal(size=P.shape); v = surface_volume(P, T); o = {"with noise": X}
    for n in (1, 2, 4, 8): o["flow %d" % n] = flux(X, T, 5e-4, n)
    for n in (5, 10, 20, 40): o["Taubin %d" % n] = taubin(X, T, n)
    for k, Y in o.items(): d = surface_distance(rod, Y); A = angles(Y, T); print("%-10s rms %.4f max %.4f volume %+.1f%% smallest angle %.1f" % (k, np.sqrt((d**2).mean()), d.max(), 100*(surface_volume(Y, T)/v-1), A.min()), flush=True)
    D["noise_"] = o; pickle.dump(D, open("../output/c14.pkl", "wb"))

def three_lakes():
    P, S = lake(); f = sgn(P, S); h = lambda x: .05; A = ruppert(P, S, 25, lambda x: h(x)/3**.5)[:2]; V, R = split_contour(P, S, .05); B = advance(V, R, h); Q, _ = lake_tree(f, h); C = snap(*triangulate_leaves(Q), f, .3); return {"refinement": A, "front": B, "quadtree": C}
def free_of(T):
    c = {}
    for t in np.asarray(T).tolist():
        for i in range(3): e = frozenset((t[i], t[i-1])); c[e] = c.get(e, 0)+1
    b = {v for e, n in c.items() if n == 1 for v in e}; return sorted(set(np.unique(T).tolist())-b)
def guarded_average(P, T, free, rounds):
    P = np.array(P, float); E = [[] for _ in P]
    for a, b, c in np.asarray(T).tolist(): E[a].append((b, c)); E[b].append((c, a)); E[c].append((a, b))
    for _ in range(rounds):
        for i in free:
            L = P[E[i]]; q, m = qualities(L, P[i])[0].min(), L[:, 0].mean(0)
            for s in (1, .5, .25):
                y = P[i]+s*(m-P[i])
                if qualities(L, y)[0].min() > q: P[i] = y; break
    return P
def qual(P, T): P = np.asarray(P); T = np.asarray(T); a, b, c = (P[T[:, i]] for i in range(3)); A = (b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0]; return 2*3**.5*A/(((b-a)**2).sum(1)+((c-b)**2).sum(1)+((a-c)**2).sum(1))
def flats():
    for n, (P, T) in three_lakes().items():
        P, T = np.array(P, float), np.array(T); L = free_of(T); line = lambda k, X, t: print("%-12s %-12s t %d angles %.1f to %.1f, q min %.3f, q mean %.3f, 5%% worst %.3f, %.1f s" % (n, k, len(T), *extremes(X, T), qual(X, T).min(), qual(X, T).mean(), np.sort(qual(X, T))[:len(T)//20].mean(), t), flush=True)
        line("original", P, 0); t = time.time(); line("average", guarded_average(P, T, L, 10), time.time()-t); t = time.time(); line("optimal", optimize_mesh(P, T, L, 5), time.time()-t); X = optimize_mesh(guarded_average(P, T, L, 10), T, L, 5); line("average+optimal", X, 0)

def solids():
    M = pickle.load(open("../output/c12.pkl", "rb"))
    def grade3(n, P, T, t=0): D = dihedrals3(P, T); q = qual3(P, T); print("%-34s t %d dihedrals %.1f to %.1f, <10: %d, q min %.3f mean %.3f, %.1f s" % (n, len(T), D.min(), D.max(), (D.min(1) < 10).sum(), q.min(), q.mean(), t), flush=True)
    for k in ("refinement", "front", "octree"):
        P, T, _ = M[k]; F = np.sort(np.vstack([np.delete(T, i, 1) for i in range(4)]), 1); F, c = np.unique(F, axis=0, return_counts=True); L = sorted(set(np.unique(T).tolist())-set(F[c == 1].ravel().tolist())); print(k, "free", len(L)); grade3(k, P, T); t = time.time(); X = optimize_mesh(P, T, L, 5); grade3("  optimal, interior only", X, T, time.time()-t); grade3("  random, with the surface", M[k+"+"][0], T); grade3("  random and then optimal", optimize_mesh(M[k+"+"][0], T, L, 3), T)
def qual3(P, T): X = P[T]; V = np.linalg.det(X[:, 1:]-X[:, :1])/6; s = sum(((X[:, i]-X[:, j])**2).sum(1) for i in range(4) for j in range(i)); return 12*np.cbrt(3*V)**2*np.sign(V)/s

def central_voronoi():
    g = np.random.default_rng(4); X = g.random((200, 2)); m = (np.indices((400, 400)).reshape(2, -1).T+.5)/400; D = {}; op = lambda X: triangles(delaunay([tuple(p) for p in X]))
    for name, w in (("uniform", np.ones(len(m))), ("variable", np.exp(-6*np.hypot(*(m-(.3, .3)).T)))):
        Y, e = lloyd(X, m, w, 100); D[name] = Y, e; T = op(Y); a = smallest_angle(Y, T); inside = (np.abs(Y[T]-.5).max((1, 2)) < .42); print("Lloyd", name, "energy 0, 10, 99:", e[0], e[10]/e[0], e[99]/e[0], "always goes down", bool((np.diff(e) <= 1e-15).all()), "median of the smallest angle %.1f, worst away from the border %.1f" % (np.median(a), a[inside].min()))
    T = op(X); a = smallest_angle(X, T); inside = (np.abs(X[T]-.5).max((1, 2)) < .42); print("initial median %.1f worst %.1f" % (np.median(a), a[inside].min())); D["initial"] = X, []; return D

def c14_remesh():
    D = pickle.load(open("../output/c14.pkl", "rb")); lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3))); fig = plt.figure(figsize=(L, 1.3)); 
    for j, (k, t) in enumerate((("rod", "marching cubes"), (("rod", .08), "remeshed"))): a = fig.add_axes([.5*j, -.42, .5, 1.75], projection="3d"); paint(a, *D[k], lw=.25, limits=lim, elev=55, azim=-80, zoom=1.12); a.patch.set_alpha(0); fig.text(.5*j+.33, .88, t, ha="center", fontsize=9)
    fig.savefig(OUTPUT/"remesh.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.3]]), pad_inches=0); plt.close(fig)

def c14_noise():
    D = pickle.load(open("../output/c14.pkl", "rb")); T = D["rod", .05][1]; lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3))); fig = plt.figure(figsize=(L, 1.0))
    for j, (k, t) in enumerate((("with noise", "with noise"), ("flow 4", "curvature flow"), ("Taubin 20", "Taubin"))): a = fig.add_axes([j/3, -.42, 1/3, 1.6], projection="3d"); paint(a, D["noise_"][k], T, lw=0, ec="none", limits=lim, elev=55, azim=-80, zoom=1.12); a.patch.set_alpha(0); fig.text(j/3+.2, .87, t, ha="center", fontsize=8.5)
    fig.savefig(OUTPUT/"noise.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.0]]), pad_inches=0); plt.close(fig)

def c14_edit():
    D = pickle.load(open("../output/c14.pkl", "rb")); P, T = D["rod", .05]; pinned, move = np.flatnonzero(P[:, 0] < -.4), np.flatnonzero(P[:, 0] > .65); fig = plt.figure(figsize=(L, 1.45)); lim = (np.array((-1.55, -.75, -.35)), np.array((1.45, 1.1, .35)))
    for j, (g, t) in enumerate(((0, "original"), (35, "ring turned by 35°"), (70, "ring turned by 70°"))):
        r = np.radians(g); o = np.array((.1, 0, 0)); M = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]]); anchor = np.r_[pinned, move]; target = np.vstack([P[pinned], o+(P[move]-o)@M.T]); Q = edit(P, T, anchor, target) if g else P
        a = fig.add_axes([j/3, -.25, 1/3, 1.4], projection="3d"); paint(a, Q, T, lw=0, ec="none", limits=lim, elev=60, azim=-90, zoom=1.15); a.patch.set_alpha(0); fig.text(j/3+1/6, .9, t, ha="center", fontsize=8.5); X = P[np.abs(P[:, 0]-.15) < .1]; Y = Q[np.abs(P[:, 0]-.15) < .1]; s = np.linalg.svd(Y-Y.mean(0))[1]; print("turning", g, "volume %+.1f%%" % (100*(surface_volume(Q, T)/surface_volume(P, T)-1)), "error of the anchors %.4f" % (np.linalg.norm(Q[anchor]-target, axis=1).max() if g else 0))
    fig.savefig(OUTPUT/"edit.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.45]]), pad_inches=0); plt.close(fig)

def c14_star():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained"); V = np.array([(0, 0), (2.2, -.1), (2.5, 1.1), (1.45, .75), (1.2, 2.1), (-.1, 1.7)]); E = np.stack([V, np.roll(V, -1, 0)], 1); m = V.mean(0); y, q = best_point(E, m, 80); print("star: average", m, qualities(E, m)[0].min(), "optimum", y, q)
    for a, p, t in ((ax[0], m, "at the average"), (ax[1], y, "at the optimum")):
        Q = qualities(E, p)[0]
        for e, z in zip(E, Q): a.add_patch(plt.Polygon([*e, p], fc="#F6DAD8" if z <= 0 else "#DCEBF5", ec=BLUE, lw=.8))
        a.plot(*p, "o", color=RED, ms=4, zorder=5); a.set_xlim(-.3, 2.7); a.set_ylim(-.3, 2.3); a.set_aspect("equal"); clean(a, t+", $q=%s$" % ("%.2f" % Q.min()) if Q.min() > 0 else t)
    a = ax[2]; X, Y = np.meshgrid(np.linspace(-.3, 2.7, 160), np.linspace(-.3, 2.3, 140)); Z = np.array([qualities(E, np.array(p))[0].min() for p in np.c_[X.ravel(), Y.ravel()]]).reshape(X.shape); a.contourf(X, Y, Z, levels=[.02, .1, .2, .3, .4, .5, .6, .7, .8], cmap="Blues"); a.contour(X, Y, Z, levels=[.02, .1, .2, .3, .4, .5, .6], colors="w", linewidths=.5); a.add_patch(plt.Polygon(V, fill=False, ec="k", lw=.8)); a.plot(*y, "o", color=RED, ms=4); a.set_xlim(-.3, 2.7); a.set_ylim(-.3, 2.3); a.set_aspect("equal"); clean(a, "regions of quality"); save(fig, "star14")

def c14_lloyd():
    D = central_voronoi(); fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained")
    for a, k, t in zip(ax, ("initial", "uniform", "variable"), ("200 random points", "100 steps", "variable density")): X = D[k][0]; mesh(a, X, triangles(delaunay([tuple(p) for p in X])).tolist(), lw=.45); a.set_xlim(-.02, 1.02); a.set_ylim(-.02, 1.02); a.set_aspect("equal"); clean(a, t)
    save(fig, "lloyd")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [surfaces, noise, flats, solids, c14_remesh, c14_noise, c14_edit, c14_star, c14_lloyd]): f()
