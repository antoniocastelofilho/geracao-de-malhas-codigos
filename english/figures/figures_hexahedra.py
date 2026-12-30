"""Makes the figures and the numbers of the chapter on hexahedra and boundary layers. Uses the meshes that
figures_tetrahedra.py (meshes) and figures_operators.py (surfaces) store in output/."""
from figures_tour import *
from hexa import *
from hexa import boundary as boundary6, grid as grid6, grade as grade6
from layer import *
from springs import gradients
from stuffing import orient_all
from marching import cut as cut4
from kuhn import grid as grid4
import itertools

tetra4 = lambda P, T: np.linalg.det(P[T[:, 1:]]-P[T[:, :1]])/6
proj = lambda x: project(rod, np.atleast_2d(x), 25)
def report6(name, P, H): s = grade6(P, H); C = coefficients(P[H]); print("%-26s vertices %d cells %d grade min %.3f 5%% worst %.3f mean %.3f; all 27 > 0: %d; bad corners %d" % (name, len(P), len(H), s.min(), np.sort(s)[:max(1, len(s)//20)].mean(), s.mean(), (C.reshape(len(H), -1) > 0).all(1).sum(), (s <= 0).sum()), flush=True)

def counterexample():
    """Hexahedron with the eight corners positive and negative Jacobian inside."""
    g = np.random.default_rng(0); m = (0, 9); t = np.linspace(0, 1, 9); B = np.stack([(1-t)**2, 2*t*(1-t), t*t]); better = None
    for batch in range(200):
        X = CUBE+g.integers(-3, 4, (4000, 8, 3))/4; C = coefficients(X); J = np.einsum("mijk,ia,jb,kc->mabc", C, B, B, B).reshape(len(X), -1); c = C[:, ::2, ::2, ::2].reshape(len(X), -1).min(1); z = np.where(c > .2, (J < 0).mean(1), 0); k = z.argmax()
        if z[k] > 0 and (better is None or z[k] > better[0]): better = z[k], X[k], c[k], J[k].min()
    for a in range(0, 181, 30):         # the turned top
        w = np.radians(a); R = np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]]); X = CUBE-.5; X[4:, :2] = X[4:, :2]@R.T; C = coefficients(X[None])[0]; print("turning", a, "corner %.3f middle %.3f smallest coef %.3f" % (C[::2, ::2, ::2].min(), np.einsum("ijk,ia,jb,kc->abc", C, B, B, B).min(), C.min()))
    print("counterexample", better); return better

def improve6(P, H, sup, project, rounds=3):
    """Optimal position with the corner tetrahedra; the surface vertices go back to it."""
    P = P.copy(); T = creases(H); side = [[] for _ in P]; pair = ((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)); sup = set(sup.tolist())
    for t in T.tolist():
        for i, f in zip(t, pair): side[i].append([t[k] for k in f])
    for _ in range(rounds):
        for i in range(len(P)):
            E = P[side[i]]; y, q = best_point(E, P[i], 50); q0 = qualities(E, P[i])[0].min()
            for s in (1, .5, .25):
                z = P[i]+s*(y-P[i]); z = project(z)[0] if i in sup else z
                if qualities(E, z)[0].min() > q0: P[i] = z; break
    return P

G2 = (.5-3**-.5/2, .5+3**-.5/2)
def heat6(P, H):
    """Temperature in the rod with trilinear hexahedra and eight points per cell."""
    n = len(P); K = np.zeros((len(H), 8, 8)); X = P[H]; s = np.array((-1., 1.)); V = 0
    for p in itertools.product(G2, repeat=3):
        q = np.array([(1-t, t) for t in p]); f = [q[d][CUBE[:, d]] for d in range(3)]; g = np.stack([s[CUBE[:, 0]]*f[1]*f[2], f[0]*s[CUBE[:, 1]]*f[2], f[0]*f[1]*s[CUBE[:, 2]]], 1); J = np.einsum("vd,mve->mde", g, X); D = np.einsum("mde,ve->mvd", np.linalg.inv(J), g); w = np.linalg.det(J)/8; K += np.einsum("mvd,mud,m->mvu", D, D, w); V += w.sum()
    S = coo_matrix((K.ravel(), (np.repeat(H, 8, 1).ravel(), np.tile(H, (1, 8)).ravel())), (n, n)).tocsr(); B = np.unique(boundary6(H)); r = lambda c, R, q: B[np.hypot(P[B, 0]-c, P[B, 1]) < R-q*np.cos(np.pi/4)]; a, b = r(.95, .28, .13), r(-.85, .45, .17); u = np.zeros(n); u[a] = 1; l = np.setdiff1d(np.arange(n), np.r_[a, b]); u[l] = splu(S[l][:, l].tocsc()).solve(-(S[l][:, a]@u[a])); return u, u@(S@u), V

def solids6():
    M = pickle.load(open("../output/c12.pkl", "rb")); P, T = M["refinement+"][:2]; Q, H = in_four(P, T); report6("tetrahedra into four", Q, H); u, q, v = heat6(Q, H); print("   heat %.5f volume %.4f" % (q, v)); D = {"four": (Q, H)}
    R = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1.)]); R = R if np.linalg.det(R[1:]-R[0]) > 0 else R[[0, 2, 1, 3]]; report6("regular tetrahedron", *in_four(R, np.array([(0, 1, 2, 3)])))
    for h in (.06, .04, .03):
        a = np.array((-1.62, -.81, -.36)); N = np.ceil(np.array((3.12, 1.62, .72))/h).astype(int); t = time.time(); P, H = grid6(rod, a, h, N, .4); n0 = len(H); F = boundary6(H); P, H, sup = coat(P, H, proj); report6("grid %.2f, %d cubes" % (h, n0), P, H); t1 = time.time()-t; t = time.time(); P = improve6(P, H, sup, proj, 6 if h > .03 else 4); report6("   improved", P, H); u, q, v = heat6(P, H); U, c = leaves(H); print("   heat %.5f volume %.4f, sheets %d, chi of the boundary %d, faces %d, times %.1f %.1f" % (q, v, len(np.unique(c)), len(np.unique(F))-len(F), len(boundary6(H)), t1, time.time()-t), flush=True); D["grid", h] = P, H, sup
    return D

def wall():
    """How many layers: interpolation error of exp(-y/eps) on [0, 1]."""
    def error(y, e): a, b = y[:-1], y[1:]; h = b-a; c = np.exp(-a/e); d = np.exp(-b/e); m = (c-d)/h; s = np.clip(-e*np.log(np.maximum(m*e, 1e-300)), a, b); return (c-m*(s-a)-np.exp(-s/e)).max()
    for e in (1e-2, 1e-3, 1e-4, 1e-5):
        for r in (1.5, 1.3, 1.2, 1.1):
            n = math.ceil(math.log(1+1/e)/math.log(r)); y = np.r_[0, heights((r-1)*e, r, n)]; y = y/y[-1] if False else np.minimum(y, 1); E = error(y, e); N = math.ceil(1/(e*math.sqrt(8*E))); print("eps %.0e r %.1f layers %d error %.2e bound %.2e; uniform with the same error %d" % (e, r, n, E, (r-1)**2/2/math.e, N))

def reaction(P, T, inside, outside, e):
    """-e^2 lap u + u = 0, u = 1 on the wall and 0 on the outer rim; returns the energy, equal to the flux
    through the wall."""
    G = gradients(P, T); V = abs(tetra4(P, T)); K = e*e*np.einsum("tik,tjk,t->tij", G, G, V)+V[:, None, None]/20*(1+np.eye(4)); n = len(P); S = coo_matrix((K.ravel(), (np.repeat(T, 4, 1).ravel(), np.tile(T, (1, 4)).ravel())), (n, n)).tocsr(); u = np.zeros(n); u[inside] = 1; l = np.setdiff1d(np.unique(T), np.r_[inside, outside]); u[l] = splu(S[l][:, l].tocsc()).solve(-(S[l][:, inside]@u[inside])); return u, u@(S@u)
def grow():
    D = pickle.load(open("../output/c14.pkl", "rb")); P, T = D["rod", .08]; O = {}
    for v in (0, 5): Dn, r = directions(P, T, v); s = reach(P, T, Dn); print("surface", len(P), len(T), "turns", v, "smallest slack %.3f" % r.min(), "smallest reach %.3f median %.3g" % (s.min(), np.median(s)), flush=True); O[v] = Dn, s
    Dn = O[5][0]; ar = np.linalg.norm(np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]), axis=1).sum()/2; e = .001; tot = .1; n = len(P); print("area", ar)
    for name, s in [("uniform %d" % m, tot*np.arange(1, m+1)/m) for m in (1, 4, 16, 64)]+[("geom r %.2f" % r, None) for r in (1.5, 1.3, 1.2, 1.1)]:
        if s is None: r = float(name.split()[-1]); m = math.ceil(math.log(1+tot/e)/math.log(r)); s = heights(1, r, m); s = tot*s/s[-1]
        X, W = prisms(P, T, Dn, s); K = orient_all(X, cut(W)); V = tetra4(X, K); shell_ = surface_volume(X[-n:], T)-surface_volume(P, T); assert abs(V.sum()/shell_-1) < 2e-3, (V.sum(), shell_); u, q = reaction(X, K, np.arange(n), np.arange(len(X)-n, len(X)), e); print("%-14s layers %d first %.2e prisms %d volumes min %.1e flux/(e*area) %.4f" % (name, len(s), s[0], len(W), V.min(), q/(e*ar)), flush=True)
    return O

def hybrid(alt=.06, hs=.07, hv=.19, rounds=4):
    """First the outside, with Delaunay refinement up to the parallel surface rod = alt; then the layers, from
    it to the rod."""
    from figures_tetrahedra import rod1, refine3, compact, boundary as bt; axes__ = np.array((1.95, 1.05, .72)); ctr = np.array((-.07, 0, 0)); g1 = lambda p: (math.sqrt(sum(((x-c)/e)**2 for x, c, e in zip(p, ctr, axes__)))-1)*.72; f = lambda p: max(alt-rod1(p), g1(p)); G = lambda x: (np.linalg.norm((np.atleast_2d(x)-ctr)/axes__, axis=1)-1)*.72; X = []
    for fun, d in ((lambda x: rod(x)-alt, .11), (G, .3)):
        V, S = grid4((-2.2, -1.25, -.9), .1, (44, 25, 18)); Q, _ = cut4(V, S, fun(V)); s = []
        for q in Q.tolist():
            if all(math.dist(q, p) >= d for p in s): s.append(tuple(q))
        X += [tuple(p) for p in project(fun, np.array(s), 20).tolist()]
    t = time.time(); P, T, _ = refine3(f, X, 3., hs, hv); P, T = compact(P, T); D = dihedrals3(P, T); print("before: dihedrals %.1f %.1f, <10: %d" % (D.min(), D.max(), (D.min(1) < 10).sum())); free = sorted(set(range(len(P)))-set(np.unique(bt(T)).tolist())); P = optimize_mesh(P, T, free, rounds) if rounds else P; D = dihedrals3(P, T); print("outside: vertices %d tetrahedra %d dihedrals %.1f %.1f, <10: %d, %.0f s" % (len(P), len(T), D.min(), D.max(), (D.min(1) < 10).sum(), time.time()-t), flush=True)
    F = bt(T); inside_ = abs(rod(P[F].mean(1))-alt) < .5*alt; A = F[inside_]; u, i = np.unique(A, return_inverse=True); A = i.reshape(-1, 3); Y = P[u]; A = A[:, ::-1]; B = project(rod, Y, 25); d = Y-B; s = reach(B, A, d); print("inner surface", len(Y), len(A), "chi", euler(A), "distance %.3f to %.3f" % (np.linalg.norm(d, axis=1).min(), np.linalg.norm(d, axis=1).max()), "volume of the shell", surface_volume(Y, A)-surface_volume(B, A), "smallest reach %.2f, bad %d" % (s.min(), (s < 1).sum()), "slack", min((normals(B, A)*(d/np.linalg.norm(d, axis=1)[:, None])[A[:, k]]).sum(1).min() for k in range(3)))
    r = 1.35; n = 8; a = heights(1, r, n); a = a/a[-1]; X, W = prisms(B, A, d, a); W3 = X[W]; q = np.stack([np.linalg.norm(W3[:, k+3]-W3[:, k], axis=1) for k in range(3)], 1); print("prisms", len(W), "first layer %.5f last %.4f" % (q[:len(A)].mean(), q[-len(A):].mean())); 
    return dict(X=X, W=W, R=P, K=T, n=len(B), box=(ctr-axes__, ctr+axes__))

def le18(): return pickle.load(open("../output/c18.pkl", "rb"))
def faces3(a, P, F, colr="#9CC7E4", lw=.25, ec="#444444", alpha=1):
    X = [P[list(f)] for f in F]; n = np.array([np.cross(x[1]-x[0], x[2]-x[0]) if len(x) == 3 else np.cross(x[2]-x[0], x[3]-x[1]) for x in X]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]; s = .55+.45*np.clip(n@np.array((.3, -.5, .8))/math.sqrt(.98), 0, 1); c = s[:, None]*np.array(matplotlib.colors.to_rgb(colr)); a.add_collection3d(Poly3DCollection(X, facecolors=np.c_[c, np.full(len(c), alpha)], edgecolors=ec, linewidths=lw))
def axis3(fig, r, lim, elev=30, azim=-60, zoom=1.2): a = fig.add_axes(r, projection="3d"); lo, hi = map(np.array, lim); a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1]); a.set_zlim(lo[2], hi[2]); a.set_box_aspect(hi-lo, zoom=zoom); a.axis("off"); a.view_init(elev, azim); a.patch.set_alpha(0); return a
def disk_quads(n=4):
    """Disk of radius 1 with five blocks."""
    c = [np.array((np.cos(x), np.sin(x))) for x in np.radians((45, 135, 225, 315))]; V = [.5*x for x in c]+c; B = [(0, 1, 2, 3)]+[((k+1) % 4, k, 4+k, 4+(k+1) % 4) for k in range(4)]; cur = {(4+k, 4+(k+1) % 4): (lambda s, k=k: np.array((np.cos(np.radians(45+90*(k+s))), np.sin(np.radians(45+90*(k+s)))))) for k in range(4)}; from blocks import classes; X, Q = block_mesh(V, B, {k: n for k in set(classes(B).values())}, cur); return X, Q
def tube(r=.42, m=24):
    s = np.linspace(0, 1, m+1); ang = np.radians(110)*s; C = np.stack([np.sin(ang), 1-np.cos(ang), 0*s], 1); T = np.stack([np.cos(ang), np.sin(ang), 0*s], 1); N1 = np.stack([-np.sin(ang), np.cos(ang), 0*s], 1); N2 = np.cross(T, N1); X, Q = disk_quads(); P, H = sweep(r*X, Q, C, N1, N2); H = H if grade6(P, H).min() > 0 else H[:, [4, 5, 6, 7, 0, 1, 2, 3]]; report6("tube radius %.2f" % r, P, H); return P, H
def hexa_idea():
    fig = plt.figure(figsize=(L, 1.85)); P, H = tube(); a = axis3(fig, [-.03, -.12, .40, 1.12], (P.min(0), P.max(0)), 35, -50, .8); faces3(a, P, boundary6(H)); fig.text(.16, .95, "a section that travels", ha="center", fontsize=9)
    P, H, _ = le18()["solids6"]["grid", .06]; K = P[H].mean(1)[:, 2] < 0; F = boundary6(H[K]); whole = {tuple(sorted(f)) for f in boundary6(H).tolist()}; e = np.array([tuple(sorted(f)) in whole for f in F.tolist()]); a = axis3(fig, [.34, -.32, .68, 1.6], ((-1.55, -.75, -.3), (1.45, .75, .3)), 55, -80, 1.08); faces3(a, P, F[e]); faces3(a, P, F[~e], "#F2C49B"); fig.text(.70, .95, "cubes fitted to the surface", ha="center", fontsize=9); fig.savefig(OUTPUT/"hexa_idea.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.85]]), pad_inches=0); plt.close(fig)
def edges_(a, X, **k):
    for i in range(8):
        for j in range(i):
            if abs(CUBE[i]-CUBE[j]).sum() == 1: a.plot(*X[[i, j]].T, **{**dict(color="k", lw=1), **k})
def hexa_jacobian():
    fig = plt.figure(figsize=(L, 1.75)); w = np.radians(120); X = CUBE-.5; X = X.astype(float); X[4:, :2] = X[4:, :2]@np.array([[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]]); a = axis3(fig, [-.02, -.05, .34, .98], ((-.7,)*3, (.7,)*3), 20, -62, 1.25); t = np.linspace(0, 1, 9); f = lambda X, p: np.prod(np.where(CUBE, p, 1-np.asarray(p)), 1)@X
    lat = [np.array([[f(X, (*q, z)) for q in np.linspace(b0, b1, 7)] for z in t]) for b0, b1 in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0)))]
    for G in lat: a.plot_surface(*G.transpose(2, 0, 1), color="#9CC7E4", alpha=.35, linewidth=.2, edgecolor=BLUE)
    edges_(a, X); fig.text(.15, .93, "twisted by 120°", ha="center", fontsize=9)
    Y = le18()["counterexample"][1]; g = np.linspace(0, 1, 41); B = np.stack([(1-g)**2, 2*g*(1-g), g*g]); J = np.einsum("ijk,ia,jb,kc->abc", coefficients(Y[None])[0], B, B, B); I = np.argwhere(J < 0); print("counterexample: negative fraction %.4f, min %.4f, corners" % ((J < 0).mean(), J.min()), J[::40, ::40, ::40].ravel()); Z = np.array([f(Y, g[i]) for i in I]); c = (Y.min(0)+Y.max(0))/2; r = np.ptp(Y, 0).max()/2; a = axis3(fig, [.32, -.05, .34, .98], (c-r, c+r), 18, -110, 1.25); edges_(a, Y); a.scatter(*Z.T, s=1.5, color=RED, lw=0); fig.text(.49, .93, "good corners, bad middle", ha="center", fontsize=9)
    R = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1.)]); R = R if np.linalg.det(R[1:]-R[0]) > 0 else R[[0, 2, 1, 3]]; P, H = in_four(R, np.array([(0, 1, 2, 3)])); a = axis3(fig, [.66, -.05, .34, .98], ((-1.35,)*3, (1.35,)*3), 18, 20, 1.25)
    for h, colr in zip(H, ("#9CC7E4", "#F2C49B", "#B9DDCB", "#E3B9B7")): V = P[h]+.32*P[h].mean(0); faces3(a, V, SIDES, colr, .7, "#222222")
    fig.text(.83, .93, "one tetrahedron into four", ha="center", fontsize=9); fig.savefig(OUTPUT/"hexa_jacobian.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.75]]), pad_inches=0); plt.close(fig)
def hexa_sheet():
    fig = plt.figure(figsize=(L*.86, 1.8)); a = axis3(fig, [0, -.08, .5, 1.02], ((-1, -1, 0), (1, 1, 1.45)), 24, -62, .98); c = np.array([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], float); z = np.array((0, 0, 1.45)); F = []
    for k in range(4): p, q = c[k], c[(k+1) % 4]; m, u, v, o = (p+q)/2, (q+z)/2, (p+z)/2, (p+q+z)/3; F += [(p, m, o, v), (m, q, u, o), (o, u, z, v)]
    V = np.array(F).reshape(-1, 3); faces3(a, V, np.arange(len(V)).reshape(-1, 4), lw=.9, ec="#222222"); fig.text(.25, .93, "Schneiders's pyramid", ha="center", fontsize=9)
    n = np.arange(5*4*4).reshape(5, 4, 4); H = np.stack([n[i:4+i, j:3+j, k:3+k].ravel() for i, j, k in CUBE], -1); P = np.indices((5, 4, 4)).reshape(3, -1).T.astype(float); P[:, 2] += .35*np.sin(P[:, 0]*.9); a = axis3(fig, [.5, -.08, .5, 1.02], (P.min(0), P.max(0)), 24, -62, .95); faces3(a, P, boundary6(H), "#DCEBF5", .5, "#777777", .25); C = P[H].mean(1); K = np.isclose(np.indices((4, 3, 3)).reshape(3, -1)[0], 1); s = []
    for h in H[K]: x = [(P[h[i]]+P[h[j]])/2 for i, j in ((0, 1), (3, 2), (7, 6), (4, 5))]; s.append(x)
    faces3(a, np.array(s).reshape(-1, 3), np.arange(4*len(s)).reshape(-1, 4), WID, .7, "#5A2C00", .9); fig.text(.75, .93, "one sheet", ha="center", fontsize=9); fig.savefig(OUTPUT/"hexa_sheet.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L*.86, 1.8]]), pad_inches=0); plt.close(fig)
def layer_error():
    fig, a = plt.subplots(figsize=(L*.62, 2.1), layout="constrained")
    def error(y, e): p, q = y[:-1], y[1:]; h = q-p; c, d = np.exp(-p/e), np.exp(-q/e); m = np.maximum((c-d)/h, 1e-300); s = np.clip(-e*np.log(m*e), p, q); return (c-m*(s-p)-np.exp(-s/e)).max()
    for e, colr, mk in ((1e-2, GREEN, "^"), (1e-3, BLUE, "o"), (1e-4, WID, "s")):
        N = np.unique(np.logspace(.5, 3, 40).astype(int)); a.loglog(N, [error(np.linspace(0, 1, n+1), e) for n in N], color=colr, ls="--", lw=.9); R_ = (2, 1.7, 1.5, 1.35, 1.25, 1.18, 1.12, 1.08, 1.05, 1.03); n = [math.ceil(math.log(1+1/e)/math.log(r)) for r in R_]; a.loglog(n, [error(np.minimum(np.r_[0, heights((r-1)*e, r, k)], 1), e) for r, k in zip(R_, n)], color=colr, marker=mk, ms=3, lw=1.1, label=r"$\varepsilon=10^{%d}$" % round(math.log10(e)))
    a.set_xlabel("number of layers"); a.set_ylabel("largest error"); a.spines[["top", "right"]].set_visible(False); a.set_ylim(1e-4, 1.3); a.legend(fontsize=7.5, frameon=False, loc="lower left"); save(fig, "layer_error")
def section3(P, C, z):
    """Polygons in which the plane x3 = z cuts the cells C."""
    k = C.shape[1]; E = list(itertools.combinations(range(4), 2)) if k == 4 else [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]; h = P[C][:, :, 2]-z; o = []
    for c in np.flatnonzero((h.min(1) < 0) & (h.max(1) > 0)):
        q = [P[C[c, a]][:2]+h[c, a]/(h[c, a]-h[c, b])*(P[C[c, b]][:2]-P[C[c, a]][:2]) for a, b in E if h[c, a]*h[c, b] < 0]; q = np.array(q); m = q.mean(0); o.append(q[np.argsort(np.arctan2(*(q-m).T[::-1]))])
    return o
def layer_cut():
    D = le18()["hybrid"]; A = section3(D["R"], D["K"], .003); B = section3(D["X"], D["W"], .003); fig, ax = plt.subplots(1, 2, figsize=(L, 1.8), layout="constrained", width_ratios=[1.72, 1])
    for a, lw in zip(ax, (.25, .45)): a.add_collection(PolyCollection(A, fc="#DCEBF5", ec=BLUE, lw=lw)); a.add_collection(PolyCollection(B, fc="#F6DCC0", ec=WID, lw=lw*.8)); a.set_aspect("equal"); a.axis("off")
    ax[0].set_xlim(-2.02, 1.88); ax[0].set_ylim(-1.07, 1.07); q = (.42, .78, .1, .46); ax[1].set_xlim(*q[:2]); ax[1].set_ylim(*q[2:]); ax[0].add_patch(plt.Rectangle((q[0], q[2]), .36, .36, fill=False, ec="k", lw=.8)); ax[1].add_patch(plt.Rectangle((q[0], q[2]), .36, .36, fill=False, ec="k", lw=1)); save(fig, "layer_cut")

if __name__ == "__main__":
    import sys
    sums = ["counterexample", "solids6", "wall", "grow", "hybrid"]
    for f in sys.argv[1:] or sums+["hexa_idea", "hexa_jacobian", "hexa_sheet", "layer_error", "layer_cut"]:
        v = globals()[f]()
        if f in sums: A = pickle.load(open("../output/c18.pkl", "rb")) if Path("../output/c18.pkl").exists() else {}; pickle.dump({**A, f: v}, open("../output/c18.pkl", "wb"))
