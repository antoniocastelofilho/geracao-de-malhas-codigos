"""Makes the figures and the numbers of the chapter on tetrahedral meshes."""
from figures_clouds import *
from orient3 import orient3
from delaunay3 import Delaunay3, FACES
import refine3 as r3
from refine3 import refine3
from front3 import advance3, volume
from close3 import close3, cavities
from lattice import lattice
from stuffing import stuffing
from improve3 import improve3, dihedrals as died
from octree import Octree, tets as octree_tets
import pickle

def rod1(p):
    """The rod at a single point, without numpy: much faster for the refinement."""
    x, y, z = p; an = lambda c, R, r: math.hypot(math.hypot(x-c, y)-R, z)-r
    def un(f, g, k=.18): t = min(1, max(0, .5+.5*(g-f)/k)); return g*(1-t)+f*t-k*t*(1-t)
    return un(un(an(-.85, .45, .17), an(.95, .28, .13)), math.hypot(x-min(.62, max(-.3, x)), y, z)-.12)
def seeds(d=.18):
    V, S = grid((-1.62, -.93, -.44), .11, (30, 17, 8)); Q, _ = cut(V, S, rod(V)); s = []
    for q in Q.tolist():
        if all(math.dist(q, p) >= d for p in s): s.append(tuple(q))
    return [tuple(p) for p in project(rod, np.array(s), 20).tolist()]
def boundary(T):
    T = np.asarray(T); F = np.vstack([T[:, list(f)] for f in FACES]); _, i, n = np.unique(np.sort(F, 1), axis=0, return_inverse=True, return_counts=True); return F[n[i.ravel()] == 1]
def compact(P, T): u, i = np.unique(np.asarray(T), return_inverse=True); return np.asarray(P)[u], i.reshape(-1, 4)
def ratio(P, T):
    X = P[T]; M = X[:, 1:]-X[:, :1]; R = np.linalg.norm(np.linalg.solve(2*M, (M**2).sum(2)[..., None])[..., 0], axis=1); return R/np.min([np.linalg.norm(X[:, i]-X[:, j], axis=1) for i in range(4) for j in range(i)], 0)
proj1 = lambda y: project(rod, y[None], 3)[0]
VOL = None
def report(name, P, T, t):
    D = died(P, T); v = np.linalg.det(P[T[:, 1:]]-P[T[:, :1]]).sum()/6; B = boundary(T); print("%-24s vertices %d tetrahedra %d dihedrals %.1f %.1f, <10: %d, R/l %.2f, volume %.4f, chi %d, %.1f s" % (name, len(P), len(T), D.min(), D.max(), (D.min(1) < 10).sum(), ratio(P, T).max(), v, euler(B), t), flush=True)

def meshes():
    """The five meshes of the rod, before and after the improvement; stores them in output/c12.pkl."""
    M = {}; g = .004; n = np.ceil(np.array(BOX[1])/g).astype(int); c = 0
    for i in range(0, n[0], 20): I = np.indices((min(20, n[0]-i), n[1], n[2])).reshape(3, -1).T+[i, 0, 0]; c += (rod(np.array(BOX[0])+g*(I+.5)) < 0).sum()
    print("volume of the rod %.5f" % (c*g**3))
    X = seeds(); print("seeds", len(X)); t = time.time(); P, T, F = refine3(rod1, X, 2., .06, .08); t = time.time()-t; M["refinement"] = (*compact(P, T), t)
    P, T, _ = M["refinement"]; S = boundary(T); u, i = np.unique(S, return_inverse=True); Q, S = P[u], i.reshape(-1, 3)[:, ::-1]
    t = time.time(); R, W, leftover = advance3(Q, S.tolist(), .095); v = sum(volume(*(R[i] for i in q)) for q in W); print("front: surface", len(Q), len(S), "tetrahedra", len(W), "left over", len(leftover), "faces in", [len(c) for c in cavities(leftover)], "filled volume %.2f%%" % (100*v/(np.linalg.det(P[T[:, 1:]]-P[T[:, :1]]).sum()/6))); M["_leftover"] = (R, leftover, Q, S)
    R, W, d = close3(R, W, leftover); print("undone", d); M["front"] = (*compact(R, W), time.time()-t)
    h = .115; t = time.time(); V, W = lattice((-1.62-h/2, -.93, -.44), h, (29, 17, 8)); M["lattice"] = (*stuffing(rod, V, W, .25), time.time()-t)
    L0, c0 = 3.3, np.array((-1.7, -1.65, -1.65)); f = lambda x: rod(c0+L0*np.atleast_2d(x))/L0; t = time.time(); O = Octree(); O.refine(lambda c, q: q > .3 or f(c)[0] < .87*q and q > 1/32+1e-9, 5); O.balance(); V, W = octree_tets(O); M["octree"] = (*stuffing(rod, c0+L0*np.array(V), W, .25), time.time()-t)
    t = time.time(); J = J1a((8, 5, 2), (-1.62, -.93, -.44), 3.24/8); J.refine(lambda c, q: abs(rod(c)[0]) < q, 1); V, W = j1a_mesh(J); M["J1a"] = (*stuffing(rod, V, W, .25), time.time()-t)
    for n in ("refinement", "front", "lattice", "octree", "J1a"):
        P, T, t = M[n]; report(n, P, T, t); t = time.time(); Q = improve3(P, T, proj1, 15); report("   improved", Q, T, time.time()-t); M[n+"+"] = (Q, T, 0)
    pickle.dump(M, open("../output/c12.pkl", "wb"))

def table_alpha():
    h = .115; V, W = lattice((-1.62-h/2, -.93, -.44), h, (29, 17, 8))
    for al in (0, .1, .2, .25, .3, .35, .4): P, T = stuffing(rod, V, W, al); report("lattice alpha %.2f" % al, P, T, 0)
    h /= 2; V, W = lattice((-1.62-h/2, -.93, -.44), h, (58, 34, 16))
    for al in (0, .1, .2, .25, .3, .35, .4): P, T = stuffing(rod, V, W, al); report("fine lattice alpha %.2f" % al, P, T, 0)

def c12_sliver():
    fig = plt.figure(figsize=(L, 1.6)); r = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)])/3**.5; e = .12; s = np.array([(1, 0, e), (0, 1, -e), (-1, 0, e), (0, -1, -e)])/math.sqrt(1+e*e); u, v = np.mgrid[0:2*np.pi:30j, 0:np.pi:16j]
    for k, (X, t) in enumerate(((r, "regular tetrahedron"), (s, "sliver"))):
        a = fig.add_axes([k*.33, 0, .33, .9], projection="3d"); a.plot_wireframe(np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v), color="#D5D5D5", lw=.25); a.add_collection3d(Poly3DCollection([X[list(f)] for f in FACES], fc="#9CC7E4", ec=BLUE, lw=1, alpha=.55)); a.scatter(*X.T, s=8, color="k", depthshade=False); a.set_box_aspect((1, 1, 1), zoom=1.45); a.axis("off"); a.view_init(18, 25); fig.text(k*.33+.165, .93, t, ha="center", fontsize=9)
    a = fig.add_axes([.72, .2, .27, .66]); M = pickle.load(open("../output/c12.pkl", "rb"))
    for n, c, l in (("refinement", WID, "before"), ("refinement+", BLUE, "after")): a.hist(died(*M[n][:2]).ravel(), np.arange(0, 181, 5), histtype="step", color=c, lw=1.1); 
    a.set_xticks([0, 60, 120, 180]); a.set_xticklabels(["0°", "60°", "120°", "180°"], fontsize=7); a.set_yticks([]); a.spines["left"].set_visible(False); a.text(.98, .85, "before", color=WID, transform=a.transAxes, ha="right", fontsize=8); a.text(.98, .70, "after", color=BLUE, transform=a.transAxes, ha="right", fontsize=8); fig.text(.855, .93, "dihedrals of the rod", ha="center", fontsize=9); fig.savefig(OUTPUT/"sliver.pdf", dpi=300); plt.close(fig)

def mesh_cut(a, P, T, z=0.):
    """Tetrahedra with center below the plane: outside in blue, faces of the cut in orange."""
    K = P[T].mean(1)[:, 2] < z; U = T[K]; B = boundary(U); whole = {tuple(sorted(f)) for f in boundary(T).tolist()}; ext = np.array([tuple(sorted(f)) in whole for f in B.tolist()]); lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3)))
    X = P[B]; n = np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]; s = .5+.5*np.clip(n@np.array((.3, -.5, .8))/math.sqrt(.98), 0, 1); colr = np.where(ext[:, None], np.array(matplotlib.colors.to_rgb("#9CC7E4")), np.array(matplotlib.colors.to_rgb("#F2C49B"))); a.add_collection3d(Poly3DCollection(X, facecolors=s[:, None]*colr, edgecolors="#444444", linewidths=.12))
    a.set_xlim(lim[0][0], lim[1][0]); a.set_ylim(lim[0][1], lim[1][1]); a.set_zlim(lim[0][2], lim[1][2]); a.set_box_aspect(lim[1]-lim[0], zoom=1.12); a.axis("off"); a.view_init(55, -80); a.patch.set_alpha(0)
def four(name, panels):
    fig = plt.figure(figsize=(L, 2.3))
    for k, (t, des) in enumerate(panels): a = fig.add_axes([.5*(k % 2), .5*(1-k//2)-.28, .5, 1.06], projection="3d"); fig.text(.5*(k % 2)+.36, .90-.5*(k//2), t, ha="center", fontsize=9); des(a)
    fig.savefig(OUTPUT/f"{name}.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, .12], [L, 2.42]]), pad_inches=0); plt.close(fig)
def c12_cuts():
    M = pickle.load(open("../output/c12.pkl", "rb")); four("cuts", [(t, lambda a, n=n: mesh_cut(a, *M[n+"+"][:2])) for t, n in (("Delaunay", "refinement"), ("advancing front", "front"), ("body-centered lattice", "lattice"), ("octree", "octree"))])
def c12_stuck():
    M = pickle.load(open("../output/c12.pkl", "rb")); R, F, Q, S = M["_leftover"]; C = cavities(F); fig = plt.figure(figsize=(L, 1.45)); a = fig.add_axes([0, -.45, .52, 1.9], projection="3d"); lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3)))
    a.add_collection3d(Poly3DCollection(Q[S], fc="#9CC7E4", ec="none", alpha=.07)); a.add_collection3d(Poly3DCollection(R[np.array(F)], fc=WID, ec=WID, lw=.3, alpha=.9)); a.set_xlim(lim[0][0], lim[1][0]); a.set_ylim(lim[0][1], lim[1][1]); a.set_zlim(lim[0][2], lim[1][2]); a.set_box_aspect(lim[1]-lim[0], zoom=1.12); a.axis("off"); a.view_init(55, -80); a.patch.set_alpha(0)
    C.sort(key=len); 
    for k, c in enumerate((C[0], C[-1])):
        a = fig.add_axes([.52+.24*k, -.05, .24, 1.0], projection="3d"); X = R[np.array(c)]; a.add_collection3d(Poly3DCollection(X, fc="#F2C49B", ec=WID, lw=.8, alpha=.55)); lo, hi = X.reshape(-1, 3).min(0), X.reshape(-1, 3).max(0); m, w = (lo+hi)/2, (hi-lo).max()/2; a.set_xlim(m[0]-w, m[0]+w); a.set_ylim(m[1]-w, m[1]+w); a.set_zlim(m[2]-w, m[2]+w); a.set_box_aspect((1, 1, 1), zoom=1.2); a.axis("off"); fig.text(.64+.24*k, .9, f"{len(c)} faces", ha="center", fontsize=9)
    fig.text(.3, .9, "where the front got stuck", ha="center", fontsize=9); fig.savefig(OUTPUT/"stuck.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.45]]), pad_inches=0); plt.close(fig)

def c12_protect():
    fig, ax = plt.subplots(1, 2, figsize=(L*.9, 1.6), layout="constrained"); t = np.linspace(-1.6, 1.6, 200); s = lambda t: -.12*t*t
    for a, m in zip(ax, (0, 1)):
        a.plot(t, s(t), color=BLUE, lw=1.4); p, q = np.array([-.62, s(-.62)]), np.array([.62, s(.62)]); c = np.array([0, 0.]); r = np.linalg.norm(p-c); a.plot(*zip(p, q), color="k", lw=1.1); a.add_patch(plt.Circle(c, r, fill=m == 1, fc="#F6DEC6", ec=WID, lw=.9, zorder=0)); a.plot(*zip(p, q), "o", ms=3.5, color="k", ls=""); a.plot(*c, "o", ms=3.5, color=RED)
        if m == 0: a.plot([0, 0], [-.75, .75], color=GRAY, lw=.8, ls="--"); a.plot([0, 0], [-.75, .75], "s", ms=3, color=GRAY); a.text(.06, .2, "$m$", color=RED); a.text(-.45, .33, "$r$", color=WID); a.text(.08, .7, "$c_1$", va="center"); a.text(.08, -.75, "$c_2$", va="center")
        else: k = np.array([.22, -.36]); a.plot(*k, "s", ms=3.5, color=GRAY); a.text(k[0]+.08, k[1]-.05, "$c$", va="center"); a.text(.06, .1, "$m$", color=RED); a.plot(*zip(k, p), color=GRAY, lw=.8); a.text(-.3, -.42, r"$\geq R$", color=GRAY, fontsize=8)
        a.set_xlim(-1.5, 1.5); a.set_ylim(-.9, .85); clean(a, ("the ball of a face", "a circumcenter that encroaches on it")[m]); a.text(-1.45, -.12, "$S$", color=BLUE)
    save(fig, "protect")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [meshes, table_alpha, c12_sliver, c12_cuts, c12_stuck, c12_protect]): f()
