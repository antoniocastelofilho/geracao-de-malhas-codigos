"""Makes the figures and the numbers of the chapter on applications."""
from figures_refinement import *
from data_front import profile
from adapt import mark, bisect, area, sides
from reservoir import Reservoir, choose, volumes
from airfoil import Airfoil
from fracture import block, rock, jump
from drop import Drop
from springs import height
from move import move
import pickle, sys, time

# ---------------------------------------------------------------- reservoir
ISLAND_A = np.pi*.13*.06
def background(X):
    """Depth of the water, of at least half a meter."""
    return np.maximum(LEVEL-elevation(X), .5)
def woods(X):
    """Invented biomass, in thousand tonnes per km2: brush and two patches of tall forest."""
    x, y = X.T; f = lambda a, b, r, s, th: np.hypot(((x-a)*np.cos(th)+(y-b)*np.sin(th))/r, (-(x-a)*np.sin(th)+(y-b)*np.cos(th))/s) < 1
    return 4.+16*(f(.95, 1.28, .42, .16, -.1) | f(2.35, .72, .5, .13, -.35) | f(3.2, 1.0, .16, .2, 0))
def lake_mesh(scl=1.):
    P, S = lake(60, 24); P, T, S = ruppert(P, S, 25., lambda c: scl*(.012+.02*min(1, .4+abs(3.0-c[0])))); return clean_nodes(P, T, S)
def clean_nodes(P, T, S):
    P, T, S = np.array(P), np.array(T), np.array(S); u = np.unique(T); n = np.full(len(P), -1); n[u] = np.arange(len(u)); S = n[S]; return P[u], n[T], S[(S >= 0).all(1)]
def mouths(P, T, Q):
    h = background(P); E, V = sides(T); E = E[V[:, 1] < 0]; r = []
    for x in (.42, 3.55):
        k = np.abs(P[E][:, :, 0]-x).max(1) < 1e-9; w = np.zeros(len(P)); l = np.abs(np.diff(P[E[k]][:, :, 1], axis=1))[:, 0]
        for j in (0, 1): np.add.at(w, E[k][:, j], l*h[E[k][:, j]])
        r.append(Q*w/w.sum())
    return r
def reservoir():
    Q, D, k = 1.728, .00864, 1/20; r = {}                       # hm3/day (20 m3/s), km2/day (0.1 m2/s), 1/day
    for scl in (2., 1., .5):
        t0 = time.time(); P, T, S = lake_mesh(scl); e, s = mouths(P, T, Q); R = Reservoir(P, T, background(P), e, s, D); a = R.age(); V = R.V.sum()
        A = area(P, T); m = np.bincount(T.ravel(), np.repeat(A/3, 3), len(P)); f = woods(P)*m; c = R.concentration(f, k); p = np.array((2.62, 1.0)); i = np.argmin(np.hypot(*(P-p).T)); w = np.zeros(len(P)); near = np.hypot(*(P-P[i]).T) < .05; w[near] = m[near]/m[near].sum(); g = R.influence(w, k)
        x = choose(g, f, m, .5*(w@c)); c2 = R.concentration(f*(1-x), k); o = np.argsort(-woods(P)*1e6-np.random.default_rng(0).random(len(P))); high = woods(P) > 10
        ca = R.concentration(f*~high, k); close = np.argsort(np.hypot(*(P-P[i]).T)); 
        ac = np.cumsum((g*f)[close]); n = np.searchsorted(ac, .5*(w@c)); an = m[close[:n]].sum()
        print("lake scl %.1f: vertices %d triangles %d angle %.1f area %.3f volume %.3f V/Q %.3f mean at outlet %.6f max age %.1f median %.1f min %.2e; intake c %.3f = g.f %.3f; after %.3f; cleared area %.3f (%.1f%%) biomass %.1f of %.1f; clearing the tall forest (%.3f km2) leaves %.3f; by proximity %.3f km2; %.1f s" % (scl, len(P), len(T), extremes(P, T)[0], A.sum(), V, V/Q, (s@a)/Q, a.max(), np.median(a), a.min(), w@c, g@f, w@c2, x@m, 100*(x@m)/m.sum(), x@f, f.sum(), m[high].sum(), w@ca, an, time.time()-t0), flush=True)
        from laplace import laplacian; Z = laplacian(P, T)[0].tocoo(); z = -Z.data[Z.row != Z.col]; print("   negative weights", (z < -1e-9).sum()//2, "smallest", z.min().round(4), "max speed (mm/s)", (np.abs(R.q.data)).max())
        # how much of the area has water older than 60 days
        print("   fraction of the volume with age > V/Q: %.2f, > 2V/Q: %.2f" % (R.V[a > V/Q].sum()/V, R.V[a > 2*V/Q].sum()/V))
        r[scl] = dict(P=P, T=T, S=S, a=a, c=c, g=g, x=x, f=f, m=m, i=i, fi=R.fi, q=R.q, V=V)
    return r

# ---------------------------------------------------------------- wing
def wing_mesh(n=60, fine=1.):
    X = profile(n); m = 48; t = 2*np.pi*np.arange(m)/m; C = np.c_[.5+10*np.cos(t), 10*np.sin(t)]; P = [tuple(p) for p in np.vstack([X, C])]; N = len(X)
    S = [((i+1) % N, i) for i in range(N)]+[(N+i, N+(i+1) % m) for i in range(m)]; h = lambda c: fine*(.02+.22*min(np.hypot(X[::4, 0]-c[0], X[::4, 1]-c[1])))
    P, T, S = ruppert(P, S, 25., h); P, T, S = np.array(P), np.array(T), np.array(S); r = np.hypot(P[:, 0]-.5, P[:, 1])
    b = np.unique(S); far = b[r[b] > 5]; nbr = {}
    for u, v in S.tolist():
        if r[u] < 5: nbr.setdefault(u, []).append(v); nbr.setdefault(v, []).append(u)
    i0 = int(np.argmin(np.hypot(P[:, 0]-1, P[:, 1]))); a = max(nbr[i0], key=lambda v: P[v, 1]); c = [i0, a]
    while True:
        p = [v for v in nbr[c[-1]] if v != c[-2]][0]
        if p == i0: break
        c.append(p)
    return P, T, np.array(c), far
def wing():
    r = {}
    for n, fine in ((40, 2.), (80, 1.), (160, .5)):
        t = time.time(); P, T, c, far = wing_mesh(n, fine); W = Airfoil(P, T, c, far); a = np.radians(4); G, F, M = W.force(a, (.25, 0)); L = F@(-np.sin(a), np.cos(a)); print("wing n %d: vertices %d triangles %d angle %.1f body %d; 4 degrees: Cl from circulation %.4f from pressures %.4f drag %.5f moment 1/4 %.5f; slope %.3f per rad; %.1f s" % (n, len(P), len(T), extremes(P, T)[0], len(c), abs(2*G), L, F@(np.cos(a), np.sin(a)), M, L/np.sin(a), time.time()-t), flush=True); r[n] = P, T, c, far
    P0, T, c, far = r[80]; o = np.array((.4, 0)); a0 = np.radians(2.); W = Airfoil(P0, T, c, far); M1 = (W.force(np.radians(1), o)[2]-W.force(np.radians(-1), o)[2])/np.radians(2); K = 1.; qD = K/M1; print("moment per rad %.4f, qD %.4f" % (M1, qD)); r["qD"] = qD, M1; F = np.r_[c, far]
    for q in (.2, .4, .6, .8, 1.1):
        th, P, H = 0., P0, [0.]
        for k in range(60):
            W.put(P); new = q*qD*W.force(a0, o)[2]/K                # the body is already turned in the mesh
            d = new-th; Rm = lambda g: np.array([[np.cos(g), np.sin(g)], [-np.sin(g), np.cos(g)]])   # nose up
            X = P[c].copy(); target = lambda s: np.vstack([(X-o)@Rm(s*d).T+o, P[far]]); P, s = move(P, T, F, target, height, 1.); th = new; H.append(th)
            if abs(d) < 1e-5 or th > np.radians(20) or s < 1: break
        print("q/qD %.1f: rounds %d twist %.4f degrees, formula %.4f, ratio of corrections %.3f, smallest angle %.1f" % (q, len(H)-1, np.degrees(th), 2*q/(1-q) if q < 1 else np.nan, (H[3]-H[2])/(H[2]-H[1]), extremes(P, T)[0]), flush=True); r[q] = H, P
    return r

# ---------------------------------------------------------------- fracture
def cycle(cracks, nmax, uniform=False, n=24, theta=.5):
    P, T = block(n, cracks); H = []
    while True:
        u, s, E, f = rock(P, T, cracks); v = [2*(f*u)[np.unique(E[(P[E][:, :, 0] == c).all(1)])].sum()*(1 if c else 2) for c in cracks]
        H.append((len(P), sum(v[:1])+0*1., v))
        if len(P) > nmax: return P, T, u, s, E, H
        M = range(len(T)) if uniform else mark(jump(P, T, s, cracks), theta); P, T = bisect(P, T, M)
        if uniform: P, T = bisect(P, T, range(len(T)))
def fracture():
    r = {}; ex = 2*np.pi
    for uni, nm in ((True, 30000), (False, 30000)):
        t = time.time(); R = cycle((0,), nm, uni); H = R[-1]; print("one crack", "uniform" if uni else "adapted", [(a, round(b, 4), round((ex-b)/ex, 5)) for a, b, _ in H[::1 if uni else 4]], "%.0f s" % (time.time()-t), flush=True); r["uni" if uni else "ada"] = R
    for s in (8, 4, 2, 1):
        t = time.time(); R = cycle((0, s), 40000); v = np.array(R[-1][-1][2]); w = np.array(R[-1][-4][2]); print("three cracks, distance", s, "volumes / isolated: middle %.4f side %.4f total %.4f" % (*(v/ex), (v[0]+2*v[1])/ex), "before", (w/ex).round(4), "vertices", len(R[0]), "%.0f s" % (time.time()-t), flush=True); r[s] = R
    r["drawing"] = cycle((0, 2), 1700); return r

# ---------------------------------------------------------------- drop
def drop_mesh(n):
    t = 2*np.pi*np.arange(n)/n; X = np.c_[np.cos(t), np.sin(t)]; h = 2*np.pi/n
    for q in (.62, .7, .8, .9, 1., 1.2, 1.5):
        P, T, S = ruppert([tuple(p) for p in X], [(i, (i+1) % n) for i in range(n)], 25., lambda c: q*h*(1+1.2*max(0, 1-math.hypot(*c))))
        if len(np.unique(S)) == n: P, T, S = clean_nodes(P, T, S); return P, T
    raise ValueError("boundary was split")
def drop_shape(P, T, n, e, m=2):
    t = np.arctan2(P[:n, 1], P[:n, 0]); X = (1+e*np.cos(m*t))[:, None]*P[:n]; X /= np.sqrt(np.sum(X[:, 0]*np.roll(X[:, 1], -1)-X[:, 1]*np.roll(X[:, 0], -1))/2/np.pi); return move(P, T, np.arange(n), lambda s: P[:n]+s*(X-P[:n]), height, .25)[0]
def drop():
    r = {}; T0 = 2*np.pi/6**.5
    for n, e, cons, rounds in ((40, .02, True, 1), (80, .02, True, 1), (120, .02, True, 1), (80, .02, False, 1), (80, .1, True, 1), (80, .2, True, 1), (80, .3, True, 3), (80, .3, False, 3), (120, .3, True, 1)):
        P, T = drop_mesh(n); G = Drop(drop_shape(P, T, n, e), T, n, cons); N = {40: 100, 80: 250, 120: 450}[n]; dt = T0/N; H = [(0, *G.measures())]; F = [G.P]; t = time.time()
        try:
            for k in range(int(rounds*N*1.25)):
                G.step(dt)
                if not .5 < G.measures()[0]/np.pi < 2: raise ValueError("the area blew up")
                H.append(((k+1)*dt, *G.measures())); F.append(G.P) if k % (N//20) == N//20-1 else None
        except Exception as ex: print("stopped", k*dt/T0, ex)
        H = np.array(H)
        # period: twice the time of the first minimum, by a parabola
        j = np.argmin(H[:int(.8*N), 3]); q = np.polyfit(H[j-3:j+4, 0]-H[j, 0], H[j-3:j+4, 3], 2); per = 2*(H[j, 0]-q[1]/2/q[0])/T0
        print("drop n %d e %.2f %s: vertices %d; period/linear %.4f; area %.6f to %.6f (varies %.2e); energy varies %.2e; smallest angle %.1f; %.0f s" % (n, e, "conserves" if cons else "average", len(P), per, H[0, 1], H[-1, 1], (H[-1, 1]-H[0, 1])/H[0, 1], np.ptp(H[:, 2])/(H[0, 2]-2*np.pi*(H[0,1]/np.pi)**.5), min(extremes(p, T)[0] for p in F), time.time()-t), flush=True); r[n, e, cons] = H, F, T, n
    return r

# ---------------------------------------------------------------- scan
BRANCHES = [((.5, .5, -.2), (.5, .5, .38), .1), ((.5, .5, .38), (.25, .42, .66), .072), ((.5, .5, .38), (.76, .56, .62), .072), ((.25, .42, .66), (.12, .3, .9), .05), ((.25, .42, .66), (.33, .56, .92), .05), ((.76, .56, .62), (.66, .72, .9), .05), ((.76, .56, .62), (.9, .42, .88), .05)]
def vessel(X):
    """A piece of an invented vessel with branches: smooth union of tubes."""
    X = np.atleast_2d(X); s = 0
    for a, b, r in BRANCHES:
        a, b = np.array(a), np.array(b); t = np.clip((X-a)@(b-a)/((b-a)@(b-a)), 0, 1); s = s+np.exp(-(np.linalg.norm(X-a-t[:, None]*(b-a), axis=1)-r)/.012)
    return -.012*np.log(np.maximum(s, 1e-300))
def imagem(N, noise=.12, seed=0):
    from scipy.ndimage import gaussian_filter
    h = 1/N; g = (np.arange(N)+.5)*h; X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3); d = 1/(1+np.exp(np.clip(vessel(X)/(.35*h), -50, 50))).reshape(N, N, N); return d+noise*np.random.default_rng(seed).normal(size=d.shape)
def flip(P, K, shell, beta, root):
    """Heat that enters through the root, with u = 1 there and loss beta*u on the rest of the shell; and the
    area of the shell."""
    from scipy.sparse import coo_matrix; from scipy.sparse.linalg import splu, spsolve, cg; F = shell[~root[shell].all(1)]; n = len(P); X = P[F]
    if F.shape[1] == 4: F = np.vstack([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); X = P[F]
    A = np.linalg.norm(np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]), axis=1)/2; m = np.repeat(A/12, 9)*np.tile((np.ones((3, 3))+np.eye(3)).ravel(), len(F)); M = K+beta*coo_matrix((m, (np.repeat(F, 3, 1).ravel(), np.tile(F, (1, 3)).ravel())), (n, n)).tocsr()
    r = ~root; b = -np.asarray(M[r][:, root].sum(1)).ravel(); D = M[r][:, r].tocsr(); from scipy.sparse import diags; u = np.ones(n); u[r], ok = cg(D, b, rtol=1e-9, M=diags(1/D.diagonal()), maxiter=8000); assert ok == 0; return (M@u)[root].sum(), A.sum(), u
def stiffness3(P, T):
    from springs import gradients; from scipy.sparse import coo_matrix; G = gradients(P, T); v = np.abs(np.linalg.det(P[T[:, 1:]]-P[T[:, :1]]))/6; K = np.einsum("tia,tja,t->tij", G, G, v); return coo_matrix((K.ravel(), (np.repeat(T, 4, 1).ravel(), np.tile(T, (1, 4)).ravel())), (len(P),)*2).tocsr(), v.sum()
def scan():
    from kuhn import grid as gradek; from stuffing import stuffing; from chimera3 import stiffness; from voxels import faces, little_cubes, shell_quad, shell_tri; from scipy.ndimage import gaussian_filter, map_coordinates, label; r = {}
    def with_tets(f, N, step=1):
        h = step/N; V, S = gradek((0., 0., 0.), h, (N//step,)*3); P, T = stuffing(f, V, S); K, v = stiffness3(P, T); C = shell_tri(T); return P, T, K, v, C
    for N in (48, 96):
        t = time.time(); P, T, K, v, C = with_tets(vessel, N); z = P[:, 2] < 1e-9; o = [flip(P, K, C, b, z)[:2] for b in (.3, 3., 30.)]; print("exact shape, grid %d: tetrahedra %d volume %.5f area %.4f heat %s; %.0f s" % (N, len(T), v, o[0][1], [round(x[0], 4) for x in o], time.time()-t), flush=True); r["exact", N] = v, o
    for N in (32, 64, 96):
        I = imagem(N); J = gaussian_filter(I, .8); t = time.time()
        for name, Z in (("clean", imagem(N, 0)), ("noise", I), ("filtered", J)):
            B = Z > .5; q, k = label(B); B1 = q == 1+np.argmax(np.bincount(q.ravel())[1:]); print("image %d %s: little cubes %d pieces %d volume %.5f area %.4f" % (N, name, B1.sum(), k, B1.sum()/N**3, faces(B1)/N**2))
        P, H = little_cubes(B1, np.zeros(3), 1/N); z = P[:, 2] < 1e-9; K = stiffness(P, H); o = [flip(P, K, shell_quad(H), b, z)[:2] for b in (.3, 3., 30.)]; print("   little cubes: vertices %d area without the root %.4f heat %s" % (len(P), o[0][1], [round(x[0], 4) for x in o]), flush=True)
        f = lambda X: .5-map_coordinates(J, (np.asarray(X)*N-.5).T, order=1, mode="nearest"); P2, T2, K2, v2, C2 = with_tets(f, N); 
        from scipy.sparse.csgraph import connected_components; k, q = connected_components(K2); q = q == np.argmax(np.bincount(q)); print("   pieces of the mesh", k); T2 = T2[q[T2[:, 0]]]; u, T2 = np.unique(T2, return_inverse=True); P2, T2 = P2[u], T2.reshape(-1, 4); K2, v2 = stiffness3(P2, T2); C2 = shell_tri(T2)
        z2 = P2[:, 2] < 1e-9; o2 = [flip(P2, K2, C2, b, z2)[:2] for b in (.3, 3., 30.)]; print("   mesh: vertices %d tetrahedra %d volume %.5f area %.4f heat %s; %.0f s" % (len(P2), len(T2), v2, o2[0][1], [round(x[0], 4) for x in o2], time.time()-t), flush=True); r[N] = dict(I=I, J=J, P=P, H=H, P2=P2, T2=T2, C2=C2, o=o, o2=o2)
    return r

# ---------------------------------------------------------------- drawings
from matplotlib.collections import PolyCollection, LineCollection
def le20(): return pickle.load(open(OUTPUT/"c20.pkl", "rb"))
WATER = matplotlib.colors.LinearSegmentedColormap.from_list("a", ["#EAF3FA", "#6FA8D0", "#0B4F82"]); FIRE = matplotlib.colors.LinearSegmentedColormap.from_list("f", ["#F7F3EA", "#E8A860", "#8C2D04"])
def tri(a, P, T, lw=.25, colr=BLUE, fc="none"): a.add_collection(PolyCollection(P[T], fc=fc, ec=colr, lw=lw)); a.autoscale_view(); a.set_aspect("equal")
def bar(fig, m, a, t): c = fig.colorbar(m, cax=a.inset_axes([1.05, .12, .025, .76])); c.ax.tick_params(labelsize=7, length=2); c.set_label(t, fontsize=7.5); c.outline.set_visible(False)
def contour(a, P, S, lw=.7): a.add_collection(LineCollection(P[S], colors="k", lw=lw))
def app_lake():
    r = le20()["reservoir"][1.]; P, T = r["P"], r["T"]; fig, ax = plt.subplots(3, 1, figsize=(L*.86, 4.7), layout="constrained")
    for a, v, m, t in ((ax[0], r["a"], WATER, "age of the water (days)"), (ax[1], woods(P[T].mean(1)), matplotlib.colors.ListedColormap(["#EDF2E3", "#5E8C4A"]), None), (ax[2], r["g"]/r["g"].max(), FIRE, "influence at the intake")):
        k = a.tripcolor(*P.T, T, v, cmap=m, shading="gouraud" if len(v) == len(P) else "flat", rasterized=True); contour(a, P, r["S"]); clean(a); a.set_xlim(.38, 3.6)
        if t: bar(fig, k, a, t)
    q = r["fi"]; ax[0].tricontour(*P.T, T, q, 14, colors="w", linewidths=.4); ax[1].add_collection(PolyCollection(P[T][(r["x"][T] > .5).all(1)], fc=WID, ec="none")); y = P[r["i"]]
    for a in ax[1:]: a.plot(*y, "o", color="k", ms=4, mfc="w", mew=1.2)
    letter(ax[1], y, "intake", (22, 9), fontsize=7.5); letter(ax[0], (.42, .95), "river", (-9, 0), fontsize=7.5, rotation=90); letter(ax[0], (3.55, 1.0), "dam", (8, 0), fontsize=7.5, rotation=90); ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#5E8C4A"), plt.Rectangle((0, 0), 1, 1, fc="#EDF2E3", ec="#999999", lw=.4), plt.Rectangle((0, 0), 1, 1, fc=WID)], labels=["tall forest", "brush", "to clear"], loc="center left", bbox_to_anchor=(1., .5), fontsize=7.5); save(fig, "app_lake")
def app_wing():
    r = le20()["wing"]; P0, T, c, far = r[80]; fig, ax = plt.subplots(1, 2, figsize=(L, 2.), layout="constrained", width_ratios=[1.25, 1]); a = ax[0]; H, P = r[.8]; W = Airfoil(P, T, c, far); g = W.force(np.radians(2), (.4, 0)); 
    print("first round/(1-q):", [(q, round(np.degrees(r[q][0][1])/(1-q), 3)) for q in (.2, .4, .6, .8)])
    A_ = np.array([W.dn[0, 2:]+W.dn[-1, 2:], W.R[2:]-(-1, 0)]); al = np.array([np.cos(np.radians(2)), np.sin(np.radians(2))]); k = np.linalg.solve(A_, -np.array([W.dn[0, :2]+W.dn[-1, :2], W.R[:2]])@al); psi = W.Y@np.r_[al, k]; tri(a, P, T, .22, "#9DBBD3"); a.tricontour(*P.T, T, psi, np.arange(-1.2, 1.21, .1)+1e-3, colors=BLUE, linewidths=.7, linestyles="-"); a.fill(*P[c].T, fc="#F3C99B", ec="k", lw=.8); X = P0[c]; a.plot(*np.r_[X, X[:1]].T, color="k", lw=.6, ls=":"); a.plot(*P[c][0:1].T, alpha=0); a.set_xlim(-.75, 1.75); a.set_ylim(-.95, .95); clean(a); a = ax[1]
    for q, colr, ls, m, (x, y) in ((.4, GRAY, ":", "^", (10, 1.05)), (.6, GREEN, "-.", "s", (17, 2.65)), (.8, BLUE, "-", "o", (15, 8.)), (1.1, RED, "--", "v", (5.6, 11.))): h = np.degrees(r[q][0]); a.plot(h, color=colr, ls=ls, marker=m, ms=2.4, lw=1, markevery=2); a.text(x, y, ("%.1f" % q).join(("$", r"\,q_D$")), fontsize=7.5, color=colr)
    a.set_ylim(0, 12); a.set_xlim(0, 26); a.set_xlabel("rounds of the cycle"); a.set_ylabel("twist (degrees)"); save(fig, "app_wing")
def app_fracture():
    r = le20()["fracture"]; fig = plt.figure(figsize=(L, 4.1), layout="constrained"); G = fig.add_gridspec(2, 2, height_ratios=[1.15, 1]); a = fig.add_subplot(G[0, 0]); P, T, u, s, E, H = r["drawing"]; Q = P[T]; c = Q.mean(1); k = (c[:, 0] < 3.6) & (c[:, 1] < 2.1); tri(a, P, T[k], .2); 
    for x in (0, 2): a.plot([x, x], [0, 1], color=RED, lw=1.6)
    a.plot([-.05, 3.6], [0, 0], color="k", lw=1.6); a.set_xlim(-.1, 3.5); a.set_ylim(-.08, 2); clean(a, "the adapted mesh")
    a = fig.add_subplot(G[0, 1])
    for sx in (1, -1):
        for sy in (1, -1):
            X = (P+.22*u)*(sx, sy); a.add_collection(PolyCollection(X[T[k]], facecolors="#DCD6CB", ec="none", antialiased=False)); e = (P[E][:, :, 1].max(1) <= 1); a.add_collection(LineCollection(X[E[e]], colors=RED, lw=.9))
    a.set_xlim(-3.3, 3.3); a.set_ylim(-1.7, 1.7); clean(a, "the opening, exaggerated"); a.plot([-3.3, 3.3], [0, 0], color="k", lw=.8)
    a = fig.add_subplot(G[1, 0]); ref = r["ada"][-1][-1][1]+(r["ada"][-1][-1][1]-r["ada"][-1][-4][1])/7; print("reference", ref, 2*np.pi)
    for uni, colr, m, t in ((True, WID, "s", "everything split"), (False, BLUE, "o", "adapted")): h = r["uni" if uni else "ada"][-1]; n = np.array([q[0] for q in h]); e = 1-np.array([q[1] for q in h])/ref; print(t, [(int(x), round(float(y), 5)) for x, y in zip(n, e)]); z = n < 2e4 if not uni else n > 0; a.loglog(n[z], e[z], color=colr, marker=m, ms=3, lw=1, label=t)
    a.set_xlabel("vertices"); a.set_ylabel("error in the volume"); a.legend(fontsize=7.5); a = fig.add_subplot(G[1, 1]); d = [1, 2, 4, 8]; V = np.array([r[x][-1][-1][2] for x in d])/ref; print("volumes/isolated", V.round(4)); a.plot(d, V[:, 1], color=BLUE, marker="o", ms=3.5, lw=1.1); a.plot(d, V[:, 0], color=RED, marker="s", ms=3.5, lw=1.1, ls="--"); a.set_xscale("log", base=2); a.set_xticks(d, d); a.set_ylim(0, 1.05); a.annotate("outer", (2, V[1, 1]), xytext=(-6, 7), textcoords="offset points", fontsize=7.5, color=BLUE, ha="right"); a.annotate("middle", (2, V[1, 0]), xytext=(6, -9), textcoords="offset points", fontsize=7.5, color=RED); a.set_xlabel("distance between cracks"); a.set_ylabel("volume, relative to an isolated one"); save(fig, "app_fracture")
def app_drop():
    r = le20()["drop"]; H, F, T, n = r[80, .3, True]; H2, F2, _, _ = r[80, .3, False]; fig = plt.figure(figsize=(L, 2.95), layout="constrained"); G = fig.add_gridspec(2, 1, height_ratios=[1, .95]); s = G[0].subgridspec(1, 5); 
    for i, k in enumerate((0, 5, 11, 16, 21)): a = fig.add_subplot(s[i]); tri(a, F[k], T, .25); a.plot(*np.r_[F[k][:n], F[k][:1]].T, color="k", lw=.8); a.set_xlim(-1.45, 1.45); a.set_ylim(-1.4, 1.4); clean(a, "$t=%s$" % ("%.2f" % (k*12/250)))
    T0 = 2*np.pi/6**.5; a = fig.add_subplot(G[1]); a.plot(H[:, 0]/T0, 100*(H[:, 1]/np.pi-1), color=BLUE, lw=1.3); k = H2[:, 1]/np.pi-1 < .1; a.plot(H2[k, 0]/T0, 100*(H2[k, 1]/np.pi-1), color=RED, ls="--", lw=1.1); a.annotate("flux from the residual", (2.6, 0), xytext=(0, 5), textcoords="offset points", color=BLUE, fontsize=7.5, ha="center"); a.annotate("averaged gradient", (H2[k, 0][-1]/T0, 100*(H2[k, 1][-1]/np.pi-1)), xytext=(7, -4), textcoords="offset points", color=RED, fontsize=7.5); a.set_xlabel("time, in periods of the linear theory"); a.set_ylabel("change of the area (%)"); a.set_ylim(-1.6, 1.); a.set_xlim(0, 3.7); print("last change", 100*(H2[k, 1][-1]/np.pi-1), H2[k, 0][-1]/T0); save(fig, "app_drop")
def shade(a, P, F, colr, v=(18, -60), lw=0):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection; X = P[F]; n = np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]+1e-30; c0 = P.mean(0); l = np.array((.35, -.75, .55)); l /= np.linalg.norm(l); b = .42+.58*np.abs(n@l); rgb = np.array(matplotlib.colors.to_rgb(colr)); c = np.clip(b[:, None]*rgb, 0, 1); a.add_collection3d(Poly3DCollection(X, facecolors=c, edgecolors=c, lw=lw or .1)); a.view_init(*v); a.set_axis_off(); a.set_xlim(.12, .88); a.set_ylim(.12, .88); a.set_zlim(.04, .92); a.set_box_aspect((1, 1, 1.16), zoom=1.35)
def app_scan():
    from voxels import shell_quad, shell_tri; r = le20()["scan"][64]; fig = plt.figure(figsize=(L, 1.95)); a = fig.add_axes([0, .04, .31, .84]); a.imshow(r["I"][:, 32, :].T, origin="lower", cmap="gray", vmin=-.3, vmax=1.3, interpolation="nearest", rasterized=True); a.axis("off"); a.set_title("a slice of the image", pad=4)
    for x, (P, F), colr, t in ((.33, (r["P"], shell_quad(r["H"])), "#E0A070", "the little cubes"), (.67, (r["P2"], shell_tri(r["T2"])), "#8FB8D8", "the mesh")): a = fig.add_axes([x, -.06, .33, 1.], projection="3d"); a.set_rasterized(True); shade(a, P, F, colr); fig.text(x+.165, .915, t, ha="center", fontsize=9)
    save(fig, "app_scan")
def app_idea():
    D = le20(); fig, ax = plt.subplots(1, 4, figsize=(L, 1.3), layout="constrained", width_ratios=[1.75, 1.3, 1, 1.05]); r = D["reservoir"][2.]; tri(ax[0], r["P"], r["T"], .25); contour(ax[0], r["P"], r["S"], .7); clean(ax[0], "a lake")
    P, T, c, far = D["wing"][40]; a = ax[1]; tri(a, P, T, .25); a.fill(*P[c].T, fc="#F3C99B", ec="k", lw=.7); a.set_xlim(-.4, 1.4); a.set_ylim(-.62, .62); clean(a, "a wing"); P, T, u, s, E, H = D["fracture"]["drawing"]; a = ax[2]; c = P[T].mean(1); tri(a, P, T[(c[:, 0] < 1.2) & (c[:, 1] < 1.8)], .22); a.plot([0, 0], [0, 1], color=RED, lw=1.6); a.set_xlim(-.04, .8); a.set_ylim(.6, 1.4); clean(a, "one crack"); H, F, T, n = D["drop"][80, .3, True]; a = ax[3]; tri(a, F[0], T, .25); a.plot(*np.r_[F[0][:n], F[0][:1]].T, color="k", lw=.8); clean(a, "a drop"); save(fig, "app_idea")

if __name__ == "__main__":
    sums = ["reservoir", "wing", "fracture", "drop", "scan"]; G20 = OUTPUT/"c20.pkl"
    for f in sys.argv[1:] or sums+["app_idea", "app_lake", "app_wing", "app_fracture", "app_drop", "app_scan"]:
        v = globals()[f]()
        if f in sums: A = pickle.load(open(G20, "rb")) if G20.exists() else {}; pickle.dump({**A, f: v}, open(G20, "wb"))
