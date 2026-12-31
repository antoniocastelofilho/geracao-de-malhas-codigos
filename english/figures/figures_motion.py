"""Makes the figures and the numbers of the chapter on moving meshes in space. Uses the meshes that
figures_moving.py (numbers) stores in output/."""
from figures_hexahedra import *
from data_moving import shell_mesh, traverse, height, edge, join, volume as volume_
from chimera3 import *
from chimera3 import grid as grid0, shell as shell0
from cycle3 import cycle3
from flips3 import flips
from interpolate_rbf import interpolate_rbf
from move import move, oriented

def med3(P, T): D = dihedrals3(P, T); return min(D.min(), 180-D.max())
def run_(a, axis=2): c, s = np.cos(a), np.sin(a); R = np.eye(3); i, j = [k for k in range(3) if k != axis]; R[i, i] = R[j, j] = c; R[i, j], R[j, i] = -s, s; return R

def ball():
    """The ball that walks 0.65 and the one that rotates, with and without flips."""
    P, T = pickle.load(open("../output/c13.pkl", "rb"))["shell"]; r = np.linalg.norm(P, axis=1); F = np.flatnonzero((abs(r-.3) < 1e-6) | (abs(r-1) < 1e-6)); d = r[F] < .65; D = {}; print("shell", len(P), len(T), "free", len(P)-len(F), "smallest dihedral %.1f" % med3(P, T))
    walk = lambda s: P[F]+.65*s*np.outer(d, (1, 0, 0)); rotate_ = lambda g: (lambda s: np.where(d[:, None], P[F]@run_(np.radians(g)*s).T, P[F]))
    for g, step in ((360, 5),): Q, a, o = traverse(P, T, F, rotate_(g), height, np.arange(0, g+1, 10.), med3, step); print("rotates with heights only up to %.0f degrees" % a, [round(x, 1) for x in o], flush=True); D["rotate", "heights"] = a, o
    for name, al, n in (("walk", walk, 13), ("rotate", rotate_(1080), 216)):
        for v in (0, 1, 3):
            o = [med3(P, T)]; tr = 0; t = time.time()
            try:
                for Q, W, k in cycle3(P, T, F, al, n, v): o.append(med3(Q, W)); tr += k
            except ValueError as e: print("  ", e)
            print(name, "smoothings", v, "steps", len(o)-1, "of", n, "smallest %.1f, last %.1f, flips %d, tetrahedra %d to %d, %.0f s" % (min(o), o[-1], tr, len(T), len(W), time.time()-t), [round(x, 1) for x in o[::max(1, len(o)//14)]], flush=True); D[name, v] = Q, W, o
    return D

def ball_layers(n, m, a=.3, b=1.):
    """Tetrahedra in m layers between two spheres: each prism gives three."""
    U, F = cubed_sphere(n); F = np.vstack([F[:, :3], F[:, [0, 2, 3]]]); k = len(U); P = np.vstack([a*(b/a)**(j/m)*U for j in range(m+1)]); A = np.sort(F, 1); W = []
    for j in range(m): x, y, z = A.T+k*j; W += [np.c_[x, y, z, z+k], np.c_[x, y, y+k, z+k], np.c_[x, x+k, y+k, z+k]]
    W = np.vstack(W); s = np.linalg.det(P[W[:, 1:]]-P[W[:, :1]]); W[s < 0] = W[s < 0][:, [1, 0, 2, 3]]; return P, W

def belt_turn():
    """The ball that rotates, with the belt motion and with the simple twist, in layered meshes."""
    from belt import belt, twist; D = {}
    for n, m in ((8, 16), (16, 40), (16, 48)):
        P, T = ball_layers(n, m)
        for name, f in (("belt", belt), ("twist", twist)):
            o = []
            for g in range(0, 1081, 10):
                y = f(P, np.radians(g), .3, 1.); v = np.linalg.det(y[T[:, 1:]]-y[T[:, :1]]); o.append(med3(y, T) if v.min() > 0 else -(v <= 0).sum())
                if name == "twist" and o[-1] < 0: break
                if g == 720 and name == "belt": break
            D[name, n, m] = o; print(n, m, name, len(P), len(T), "up to", 10*(len(o)-1), "minimum %.2f" % min(o), [round(float(x), 1) for x in o[::4]], flush=True)
    return D

def barriers():
    """The sliver that flattens: effort of the semi-torsional springs and of the heights."""
    for e in (.1, .01, .001):
        X = np.array([(1, 0, e), (-1, 0, e), (0, 1, -e), (0, -1, -e)]); X = X if np.linalg.det(X[1:]-X[0]) > 0 else X[[1, 0, 2, 3]]; T = np.array([[0, 1, 2, 3]]); v = np.sign(X[:, 2])[:, None]*np.array((0, 0, 1.)); from data_moving import half_spring; from springs import volume as vol_
        print("eps", e, "energy per (de/ds)^2: semi-torsional %.3f height %.3g volume %.3g" % tuple((m(X, T)@v.ravel()@(m(X, T)@v.ravel()) for m in (half_spring, height, vol_))))

def swing(alt=.06):
    """The rod with its layers, inside an ellipsoid, swinging about the larger ring."""
    from figures_tetrahedra import rod1, refine3, compact, boundary as bt; ex = np.array((2.05, 1.75, .85)); ctr = np.array((-.1, 0, 0)); g1 = lambda p: (math.sqrt(sum(((x-c)/e)**2 for x, c, e in zip(p, ctr, ex)))-1)*.85; f = lambda p: max(alt-rod1(p), g1(p)); G = lambda x: (np.linalg.norm((np.atleast_2d(x)-ctr)/ex, axis=1)-1)*.85; X = []
    for fun, dd in ((lambda x: rod(x)-alt, .11), (G, .35)):
        V, S = grid4((-2.35, -2., -1.05), .1, (46, 40, 21)); Q, _ = cut4(V, S, fun(V)); s = []
        for q in Q.tolist():
            if all(math.dist(q, p) >= dd for p in s): s.append(tuple(q))
        X += [tuple(p) for p in project(fun, np.array(s), 20).tolist()]
    t = time.time(); P, T, _ = refine3(f, X, 3., .075, .24); P, T = compact(P, T); F = np.unique(bt(T)); close = abs(rod(P[F])-alt) < abs(G(P[F])); print("outside", len(P), len(T), "smallest dihedral %.2f" % med3(P, T), "%.0f s" % (time.time()-t), flush=True); free = np.setdiff1d(np.arange(len(P)), F).tolist()
    for _ in range(3): T = np.array(flips(P, T)[0]); P = optimize_mesh(P, T, free, 2); D = dihedrals3(P, T); print("  flips and positions: tetrahedra %d dihedrals %.1f %.1f, <10: %d" % (len(T), D.min(), D.max(), (D.min(1) < 10).sum()), "%.0f s" % (time.time()-t), flush=True)
    A = bt(T); A = A[(abs(rod(P[A].mean(1))-alt) < .5*alt)]; u, i = np.unique(A, return_inverse=True); A = i.reshape(-1, 3)[:, ::-1]; Y = P[u]; B = project(rod, Y, 25); d = Y-B; s = reach(B, A, d); print("layers: ", len(A), "chi", euler(A), "reach %.2f" % s.min()); a = heights(1, 1.35, 8); X, W = prisms(B, A, d, a/a[-1])
    c0 = np.array((-.85, 0, 0)); al = lambda s: np.where(close[:, None], (P[F]-c0)@run_(np.radians(20)*s).T+c0, P[F]); D = {"P": P, "T": T, "X": X, "W": W, "n": len(B)}
    Q, a, o = traverse(P, T, F, al, height, np.arange(0, 21, 2.5), med3, 1.25); print("heights up to", a, [round(x, 2) for x in o], flush=True); D["Q"] = Q; D["Xg"] = (X-c0)@run_(np.radians(20)).T+c0
    cont = [med3(P, T)]; bad = [(dihedrals3(P, T).min(1) < 10).sum()]; Pt, Tt = P, T
    for Pt, Tt, n in cycle3(P, T, F, al, 8, 1): cont.append(med3(Pt, Tt)); bad.append((dihedrals3(Pt, Tt).min(1) < 10).sum())
    print("with flips", [round(x, 2) for x in cont], bad, len(Tt)); D["Pt"], D["Tt"] = Pt, Tt
    K = np.vstack([B, P[F][~close]]); dd = np.vstack([(B-c0)@run_(np.radians(20)).T+c0-B, 0*P[F][~close]]); t = time.time(); Xi = X+interpolate_rbf(K, dd, X); print("interpolation: %d centers, %.1f s" % (len(K), time.time()-t)); al0 = lambda X: np.linalg.norm(X[W[:, 3:]]-X[W[:, :3]], axis=2)
    r = al0(Xi)/al0(X); m = len(A); Hh = [np.sum(normals(Z, A)*(Z[A[:, 0]+len(B)]-Z[A[:, 0]]), 1) for Z in (X, Xi)]; print("first layer: interpolated/original thickness from %.2f to %.2f; last %.2f to %.2f" % (r[:m].min(), r[:m].max(), r[-m:].min(), r[-m:].max()), "normal height %.2f to %.2f" % ((Hh[1]/Hh[0]).min(), (Hh[1]/Hh[0]).max())); return D

def assemble(c, a, h, B0, N, cam=5, n=None, dl=None):
    D = h*3**.5*1.0001; dl = dl or 2*D; n = n or math.ceil(np.pi/2*(a+dl)/h); U, F = cubed_sphere(n); Y, H1 = shell0(U, F, np.linspace(a, a+dl, cam+1)); side = max(np.linalg.norm(Y[H1][:, i]-Y[H1][:, j], axis=1).max() for i, j in ((0, 6), (1, 7), (2, 4), (3, 5))); assert side <= D, (side, D); P0, H0 = grid0(B0, h, N); c = np.asarray(c, float); dist = lambda x: np.linalg.norm(x-c, axis=1)-a; m = len(U); C = Chimera3(P0, H0, Y+c, H1, dist, np.arange(len(Y)-m, len(Y)), D); C.wall = len(P0)+np.arange(m); C.F, C.U = F, U; return C
def order3():
    f = lambda x: np.exp(x[:, 0])*np.cos(x[:, 1]/2**.5)*np.cos(x[:, 2]/2**.5); prv = None
    for n in (10, 16, 24, 32):
        t = time.time(); C = assemble((.05, .02, -.03), .3, 2/n, np.array((-1.,)*3), (n,)*3, dl=max(.0, 2*2/n*3**.5*1.0001)); hold = np.r_[np.flatnonzero((abs(C.P[:C.n0]) > 1-1e-9).any(1)), C.wall]; t1 = time.time()-t; u = C.solve_system(hold, f(C.P)); e = abs(u-f(C.P))[C.state != 0].max(); print("n %d nodes %d receptors %d orphans %d error %.2e order %s assembly %.1f solution %.1f s" % (n, len(C.P), len(C.rec), len(C.orphans), e, "" if prv is None else "%.2f" % (math.log(prv[1]/e)/math.log(n/prv[0])), t1, time.time()-t-t1), flush=True); prv = n, e

def mass(h=.08, a=.4, ds=(1.2, 1., .85, .75, .7), n=None):
    """Mass dragged by a sphere that moves toward a plane wall, relative to that of the water it displaces."""
    o = []
    for d in ds:
        L_ = 1.6; N = (round(2*L_/h), round(2*L_/h), round(2.8/h)); B0 = np.array((-L_, -L_, 0.)); c = np.array((0, 0, d)); C = assemble(c, a, h, B0, N, n=n); V = np.array((0, 0, 1.)); dip = lambda x, c, V: -(a**3/2)*((x-c)@V)/np.maximum(np.linalg.norm(x-c, axis=1), a)**3; U = dip(C.P, c, V)+dip(C.P, -c, -V); x = C.P[:C.n0]; top = x[:, 2].max(); hold = np.flatnonzero((abs(x[:, :2]) > L_-1e-9).any(1) | (x[:, 2] > top-1e-9))
        Y = C.P[C.wall]; b = np.zeros(len(C.P)); vol = 0
        for p in itertools.product(GAUSS, GAUSS):
            q = [(1-p[0])*(1-p[1]), p[0]*(1-p[1]), p[0]*p[1], (1-p[0])*p[1]]; X = Y[C.F]; g1 = (1-p[1])*(X[:, 1]-X[:, 0])+p[1]*(X[:, 2]-X[:, 3]); g2 = (1-p[0])*(X[:, 3]-X[:, 0])+p[0]*(X[:, 2]-X[:, 1]); nn = np.cross(g1, g2)/4; s = np.sign((nn*(X.mean(1)-c)).sum(1)); nn = nn*s[:, None]; vol += (nn*sum(w*X[:, i] for i, w in enumerate(q))).sum()/3
            for i, w in enumerate(q): np.add.at(b, C.wall[C.F[:, i]], -w*(nn@V))
        t = time.time(); u = C.solve_system(hold, U, b); m = (u@b)/vol; theory = .5*(1+3/8*(a/d)**3); o.append((d/a, m, theory, len(C.rec))); print("d/a %.3f mass %.4f theory %.4f nodes %d receptors %d orphans %d volume %.4f (%.4f) %.0f s" % (d/a, m, theory, len(C.P), len(C.rec), len(C.orphans), vol, 4/3*np.pi*a**3, time.time()-t), flush=True)
    return o

def le19(): return pickle.load(open("../output/c19.pkl", "rb"))
def mov_curves():
    A = pickle.load(open("../output/c13.pkl", "rb")); B = le19()["ball"]; fig, ax = plt.subplots(1, 2, figsize=(L, 2.25), layout="constrained"); a = ax[0]; vals = np.arange(0, .651, .05)
    for n, r, c, ls, m in (("edges", "sides", WID, "--", "s"), ("edges and dihedrals", "semi-torsional", GRAY, ":", "^"), ("RBF", "interpolation", RED, "-.", "v"), ("heights", "heights", BLUE, "-", "o")):
        _, f, o = A["3", n]; X = list(vals[:len(o)])+([f] if f < vals[-1]-1e-9 else []); Y = list(o)+([0] if f < vals[-1]-1e-9 else []); a.plot(X, Y, color=c, ls=ls, lw=1.1, marker=m, ms=2.4, markevery=2, label=r)
    a.plot(vals, B["walk", 3][2], color=GREEN, lw=1.4, marker="D", ms=2.4, markevery=2, label="heights and flips"); a.set_xlabel("displacement of the ball"); a.set_ylabel("smallest dihedral (degrees)"); a.set_xlim(0, .65); a.set_ylim(0, 40)
    a = ax[1]; f, o = B["rotate", "heights"]; a.plot([*np.arange(len(o))*10, f], [*o, 0], color=BLUE, lw=1.1, label="heights"); G = le19()["belt_turn"]
    o = B["rotate", 3][2]; a.plot(np.arange(len(o))*5, o, color=GREEN, lw=1.4, label="heights and flips")
    o = G["twist", 16, 48][:-1]; a.plot(np.arange(len(o))*10, o, color=WID, ls="--", lw=1.1, label="simple twist"); o = G["belt", 16, 48]; o = o+o[1:]; a.plot(np.arange(len(o))*10, o, color=RED, ls="-.", lw=1.2, label="belt")
    a.set_xlabel("rotation of the ball (degrees)"); a.set_xticks(range(0, 1441, 360)); a.set_xlim(0, 1440); a.set_ylim(0, 40)
    for a in ax: a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=6.8, frameon=False, loc="upper right")
    save(fig, "mov_curves")
def mov_belt():
    from belt import belt, twist; from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    fig = plt.figure(figsize=(L, 2.05)); r = np.linspace(.3, 1, 90); w = np.linspace(-.07, .07, 3); q = np.linspace(0, 2*np.pi, 90)
    for i, f in enumerate((twist, belt)):
        for k, g in enumerate((0, 180, 360, 540, 720)):
            a = fig.add_axes([k/5-.012, .47-.47*i, .224, .56-.04*(i == 0)], projection="3d"); a.set_axis_off(); V, C = [], []
            for side, colr in ((1, "#C9731A"), (-1, "#1F6FA8")):
                X = np.stack([side*np.repeat(r[:, None], 3, 1), np.tile(w, (90, 1)), 0*np.tile(w, (90, 1))], -1); X *= (r[:, None]/np.linalg.norm(X, axis=-1))[..., None]; Y = f(X.reshape(-1, 3), np.radians(g), .3, 1.).reshape(X.shape); Z = np.stack([Y[:-1, :-1], Y[1:, :-1], Y[1:, 1:], Y[:-1, 1:]], 2).reshape(-1, 4, 3); n = np.cross(Z[:, 1]-Z[:, 0], Z[:, 3]-Z[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]; light = .55+.45*abs(n@np.array((.2, -.5, .84))); rgb = np.array([int(colr[s:s+2], 16)/255 for s in (1, 3, 5)]); V.append(Z); C.append(light[:, None]*rgb+(1-light[:, None])*.15*rgb)
            u, v = np.meshgrid(np.linspace(0, 2*np.pi, 33), np.linspace(0, np.pi, 17)); S = .295*np.stack([np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v)], -1); Z = np.stack([S[:-1, :-1], S[1:, :-1], S[1:, 1:], S[:-1, 1:]], 2).reshape(-1, 4, 3); n = Z.mean(1); n /= np.linalg.norm(n, axis=1)[:, None]; V.append(Z); C.append((.62+.3*np.clip(n@np.array((.2, -.5, .84)), 0, 1))[:, None]*np.ones(3)); c = np.vstack(C); a.add_collection3d(Poly3DCollection(np.vstack(V), facecolors=c, edgecolors=c, lw=.15)); a.add_collection3d(Line3DCollection([np.c_[np.cos(q), np.sin(q), 0*q]], colors="#999999", lw=.6)); a.view_init(38, -78); a.set_xlim(-.7, .7); a.set_ylim(-.7, .7); a.set_zlim(-.57, .57); a.set_box_aspect((1.24, 1.24, 1.))
            if i == 0: fig.text(k/5+.1, .955, "%d°" % g, ha="center", fontsize=8)
    save(fig, "mov_belt")
def mov_rod():
    D = le19()["swing"]; fig, ax = plt.subplots(1, 2, figsize=(L, 2.05), layout="constrained")
    for a, (P, T, X), t in zip(ax, ((D["P"], D["T"], D["X"]), (D["Pt"], D["Tt"], D["Xg"])), ("in the middle of the swing", "at 20°")): a.add_collection(PolyCollection(section3(P, T, .003), fc="#DCEBF5", ec=BLUE, lw=.22)); a.add_collection(PolyCollection(section3(X, D["W"], .003), fc="#F6DCC0", ec=WID, lw=.2)); a.set_xlim(-2.2, 2.); a.set_ylim(-1.78, 1.78); clean(a, t)
    save(fig, "mov_rod")
def mov_chimera():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.55), layout="constrained"); h, a_ = .08, .4
    for a, d in zip(ax, (1.05, .88, .72)):
        c = np.array((.0, .0, d)); C = assemble(c, a_, h, np.array((-.96, -.96, 0.)), (24, 24, 22)); x = C.P[:C.n0].reshape(25, 25, 23, 3)[:, 12]; e = C.state[:C.n0].reshape(25, 25, 23)[:, 12]; s = [(x[i, j][[0, 2]], x[k, l][[0, 2]]) for i in range(25) for j in range(23) for k, l in ((i+1, j), (i, j+1)) if k < 25 and l < 23 and e[i, j] and e[k, l]]; a.add_collection(LineCollection(s, colors=GRAY, lw=.35)); q = np.linspace(0, 2*np.pi, 57); D = h*3**.5
        for r in np.linspace(a_, a_+2*D, 6): a.plot(r*np.cos(q), d+r*np.sin(q), color=BLUE, lw=.4)
        for z in q[:-1]: a.plot([a_*np.cos(z), (a_+2*D)*np.cos(z)], [d+a_*np.sin(z), d+(a_+2*D)*np.sin(z)], color=BLUE, lw=.4)
        a.add_patch(plt.Circle((0, d), a_, fc="#F3C99B", ec="k", lw=.8, zorder=3)); a.plot([-.96, .96], [0, 0], color="k", lw=1.6); a.set_xlim(-.98, .98); a.set_ylim(-.04, 1.78); clean(a)
    save(fig, "mov_chimera")

if __name__ == "__main__":
    import sys
    sums = ["ball", "barriers", "swing", "order3", "mass", "belt_turn"]; G19 = "../output/c19.pkl"
    for f in sys.argv[1:] or sums+["mov_curves", "mov_belt", "mov_rod", "mov_chimera"]:
        v = globals()[f]()
        if f in sums: A = pickle.load(open(G19, "rb")) if Path(G19).exists() else {}; pickle.dump({**A, f: v}, open(G19, "wb"))
