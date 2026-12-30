"""Makes the figures and the numbers of the chapter on surface meshes."""
from figures_clouds import *
from bspline import point, insert_knot, patch, metric
from nurbs import homogeneous, nurbs, derivative, tangents, circle, revolution
from tutte import weights, contour, parametrize_disk, distortion
from spherical import spherical, solids, solid_angle
from remesh2 import remesh2
from remesh import remesh
import pickle

def base(U, p, i, u): B = np.zeros((len(U)-p-1, 1)); B[i] = 1; return point(U, p, B, u)[0]
def wing(m=26, chord=(1., .5), sag=.55, span=1.7):
    """Wing as a B-spline surface of degrees 3 and 1: the cubic interpolates the NACA 0012 profile and the
    sections are joined by straight lines."""
    t = np.linspace(0, 1, m); x = (1-2*t)**2; y = .6*(.2969*np.sqrt(x)-.126*x-.3516*x**2+.2843*x**3-.1036*x**4)*np.where(t < .5, 1, -1); y[[0, -1]] = 0; X = np.c_[x, y]
    U = np.r_[[0]*4, [t[i:i+3].mean() for i in range(1, m-3)], [1]*4]; A = np.array([[base(U, 3, i, s) for i in range(m)] for s in t]); C = np.linalg.solve(A, X)
    B = np.stack([np.c_[c*C[:, 0]+d, np.full(m, e), c*C[:, 1]] for c, d, e in zip(chord, (0, sag), (0, span))], 1); V = np.array([0, 0, 1, 1.]); return lambda u, v: patch(U, 3, V, 1, B, u, v), U, C
def profile_curvature(s, u, v, d=1e-3):
    u = min(max(u, d), 1-d); a, b, c = s(u-d, v), s(u, v), s(u+d, v); s1, s2 = (c-a)/(2*d), (a-2*b+c)/d**2; return np.linalg.norm(np.cross(s1, s2))/np.linalg.norm(s1)**3
def measures(P, T): X = P[T]; l = np.stack([np.linalg.norm(X[:, i]-X[:, i-1], axis=1) for i in range(3)]); A = np.linalg.norm(np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]), axis=1)/2; return 4*3**.5*A/(l**2).sum(0), l

def grade_mesh(s, h, g=.4, n=240):
    """h limited so as not to grow more than g per unit length along the profile; table in u, at two sections,
    with linear interpolation."""
    u = np.linspace(0, 1, n+1); H = []
    for v in (0., 1.):
        P = np.array([s(a, v) for a in u]); c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; H.append((np.array([h((a, v)) for a in u])+g*abs(c[:, None]-c)).min(1))
    return lambda x: (1-x[1])*np.interp(x[0], u, H[0])+x[1]*np.interp(x[0], u, H[1])
def wing_meshes():
    s, U, C = wing(); D = {}; sag, hmax, hmin = .0015, .12, .012; h = grade_mesh(s, lambda x: min(hmax, max(hmin, math.sqrt(8*sag/profile_curvature(s, *x)))))
    n, m = 32, 16; I = [(i/n, j/m) for j in range(m+1) for i in range(n+1)]; k = lambda i, j: j*(n+1)+i; T0 = np.array([t for j in range(m) for i in range(n) for t in ((k(i, j), k(i+1, j), k(i+1, j+1)), (k(i, j), k(i+1, j+1), k(i, j+1)))]); X0 = np.array(I)
    def normal(u, v, d=1e-5): N = np.cross(s(u+d, v)-s(u-d, v), s(u, v+d)-s(u, v-d)); return N/np.linalg.norm(N)
    def deviation(X, T): E = np.unique(np.sort(np.vstack([T[:, :2], T[:, 1:], T[:, ::2]]), 1), axis=0); return np.quantile([abs(normal(*((X[a]+X[b])/2))@(s(*((X[a]+X[b])/2))-(s(*X[a])+s(*X[b]))/2)) for a, b in E], (.95, 1))
    for name, (X, T) in (("uniform", (X0, T0)), ("metric", remesh2(X0, T0, metric(s, h), 14))):
        P = np.array([s(*x) for x in X]); q, l = measures(P, T); e0, e1 = (np.sort(X[np.abs(X[:, 0]-c) < 1e-12, 1]) for c in (0, 1)); print("wing", name, "v", len(P), "t", len(T), "q min %.3f mean %.3f" % (q.min(), q.mean()), "edges %.3f to %.3f" % (l.min(), l.max()), "deviation at the middle of the edges: 95%% %.4f, max %.4f" % tuple(deviation(X, T)), "trailing edge", len(e0), len(e1), len(e0) == len(e1) and np.abs(e0-e1).max(), "smallest angle in the plane %.1f" % smallest_angle(X, T).min(), flush=True); D[name] = X, T, P
        if name == "metric": M = metric(s, h); L = [math.sqrt((X[a]-X[b])@((M(X[a])+M(X[b]))/2)@(X[a]-X[b])) for a, b in np.unique(np.sort(np.vstack([T[:, :2], T[:, 1:], T[:, ::2]]), 1), axis=0)]; print("   edges in the metric: mean %.2f, 5%% %.2f, 95%% %.2f" % (np.mean(L), *np.quantile(L, (.05, .95))))
    pickle.dump(D, open("../output/c5wing.pkl", "wb"))

def hat():
    t = 2*np.pi*(np.arange(40)+.13*np.sin(5.*np.arange(40)))/40; V = [(float(math.cos(a)), float(math.sin(a))) for a in t]; X, T, _ = ruppert(V, [(i, (i+1) % 40) for i in range(40)], 25, lambda x: .035 if x[0] > 0 else .09); T = np.array(T); k, i = np.unique(T, return_inverse=True); X = np.array(X)[k]; T = i.reshape(-1, 3); return X, T, np.c_[X, 1.3*np.exp(-7*(X**2).sum(1))]
def parameters():
    X, T, P = hat(); D = {"P": P, "T": T}; print("hat", len(P), len(T))
    for k in ("uniform", "cotangent", "mean value"):
        Y = parametrize_disk(P, T, k); s = distortion(P, T, Y); A = P[T[:, 1:]]-P[T[:, :1]]; a = np.linalg.norm(np.cross(A[:, 0], A[:, 1]), axis=1); r = s[:, 0]/s[:, 1]; det = np.linalg.det(Y[T[:, 1:]]-Y[T[:, :1]]); W = weights(P, T, k).tocoo(); g = s.prod(1); print("%-12s s1/s2 mean %.2f max %.2f, ratio of areas %.1f, negative weights %d of %d, inverted %d" % (k, np.average(r, weights=a), r.max(), np.quantile(g, .95)/np.quantile(g, .05), (W.data < -1e-12).sum()//2, W.nnz//2, (det <= 0).sum()), flush=True); D[k] = Y
    pickle.dump(D, open("../output/c5par.pkl", "wb"))

def on_sphere():
    def avocado(x): a, b = np.linalg.norm(x-(-.45, 0, 0), axis=1)-.75, np.linalg.norm(x-(.75, 0, 0), axis=1)-.42; k = .5; t = np.clip(.5+.5*(b-a)/k, 0, 1); return b*(1-t)+a*t-k*t*(1-t)
    P, T = map(np.array, marching_cubes(avocado, (-1.33, -.93, -.92), .12, (23, 16, 16))); P, T = remesh(P, T, .16, lambda x: project(avocado, np.atleast_2d(x), 3)[0]); t = time.time(); U = spherical(P, T, 200); d = solids(U, T); print("sphere", len(P), len(T), "chi", euler(T), "smallest determinant %.2g" % d.min(), "solid angle/4pi %.12f" % (solid_angle(U, T)/4/np.pi), "ratio of areas %.1f" % (np.quantile(d, .95)/np.quantile(d, .05)), "%.1f s" % (time.time()-t)); pickle.dump((P, T, U), open("../output/c5sph.pkl", "wb"))

def c5_curves():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.6), layout="constrained"); a = ax[0]; B = np.array([(0, 0), (.25, 1.15), (1.15, 1.25), (1.5, .05)]); t = .6; a.plot(*B.T, color=GRAY, lw=.7, marker="o", ms=3); a.plot(*np.array([point([0]*4+[1]*4, 3, B, u) for u in np.linspace(0, 1, 80)]).T, color=BLUE, lw=1.4); Q = B
    for c in (WID, GREEN): Q = (1-t)*Q[:-1]+t*Q[1:]; a.plot(*Q.T, color=c, lw=.8, marker="o", ms=2.5)
    a.plot(*((1-t)*Q[0]+t*Q[1]), "o", color=RED, ms=4, zorder=5); a.set_aspect("equal"); clean(a, "de Casteljau, $t=0.6$")
    a = ax[1]; U = np.array([0]*4+[1, 2, 3]+[4]*4, float); u = np.linspace(0, 4, 300)
    for i in range(7): a.plot(u, [base(U, 3, i, x) for x in u], lw=1, color=[BLUE, WID, GREEN, RED, BLUE, WID, GREEN][i])
    a.set_xticks(range(5)); a.set_yticks([0, 1]); a.spines[["top", "right"]].set_visible(False); a.set_title("cubic basis", fontsize=9); a.tick_params(labelsize=7)
    a = ax[2]; B = np.array([(0, 0), (.1, 1), (.9, 1.3), (1.4, .2), (2.2, .1), (2.4, 1)]); U = np.array([0]*4+[1, 2]+[3]*4, float); W, C = insert_knot(U, 3, B, 1.5); a.plot(*np.array([point(U, 3, B, x) for x in np.linspace(0, 3, 100)]).T, color=BLUE, lw=1.4); a.plot(*B.T, color=GRAY, lw=.7, marker="o", ms=3); a.plot(*C.T, color=WID, lw=.8, marker="s", ms=2.5, ls="--"); a.set_aspect("equal"); clean(a, "insert a knot"); save(fig, "curves5")

def draw(a, P, T, lw, lim, elev, azim, zoom, colr="#9CC7E4"): paint(a, P, T, lw=lw, limits=lim, elev=elev, azim=azim, zoom=zoom, colr=colr); a.patch.set_alpha(0)
EL, AZ = math.radians(38), math.radians(215)
def c5_wing():
    D = pickle.load(open("../output/c5wing.pkl", "rb")); fig = plt.figure(figsize=(L, 1.95)); P = D["uniform"][2]; lim = (P.min(0), P.max(0))
    for j, (k, t) in enumerate((("uniform", "uniform in the parameters"), ("metric", "with the metric"))): a = fig.add_axes([.335*j-.03, -.12, .40, 1.1], projection="3d"); Q, F = D[k][2], D[k][1]; N = np.cross(Q[F[:, 1]]-Q[F[:, 0]], Q[F[:, 2]]-Q[F[:, 0]]); eye = np.array([math.cos(EL)*math.cos(AZ), math.cos(EL)*math.sin(AZ), math.sin(EL)]); fr = N@eye > 0; draw(a, Q, (F if N[np.argmax(Q[F].mean(1)[:, 2])][2] > 0 else F[:, ::-1])[fr if N[np.argmax(Q[F].mean(1)[:, 2])][2] > 0 else ~fr], .2, lim, 38, 215, 1.22); fig.text(.335*j+.17, .93, t, ha="center", fontsize=9)
    a = fig.add_axes([.74, .08, .25, .78]); X, T, _ = D["metric"]; mesh(a, X, T.tolist(), lw=.25); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([]); a.set_yticks([]); a.set_xlabel("$u$", labelpad=1); a.set_ylabel("$v$", labelpad=1); fig.text(.865, .93, "in the parameters", ha="center", fontsize=9)
    fig.savefig(OUTPUT/"wing5.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.95]]), pad_inches=0); plt.close(fig)

def c5_param():
    D = pickle.load(open("../output/c5par.pkl", "rb")); P, T = D["P"], D["T"]; fig = plt.figure(figsize=(L, 1.45)); a = fig.add_axes([-.03, -.1, .31, 1.15], projection="3d"); draw(a, P, T, .12, (np.array((-1, -1, 0)), np.array((1, 1, 1.3))), 22, -70, 1.3); fig.text(.125, .91, "in space", ha="center", fontsize=9)
    for j, (k, t) in enumerate((("uniform", "uniform weights"), ("cotangent", "cotangents"), ("mean value", "mean value weights"))): a = fig.add_axes([.265+.245*j, .02, .24, .84]); mesh(a, D[k], T.tolist(), lw=.2); a.set_aspect("equal"); a.set_xlim(-1.03, 1.03); a.set_ylim(-1.03, 1.03); a.axis("off"); fig.text(.385+.245*j, .91, t, ha="center", fontsize=9)
    fig.savefig(OUTPUT/"parameters.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.45]]), pad_inches=0); plt.close(fig)

def c5_sphere():
    P, T, U = pickle.load(open("../output/c5sph.pkl", "rb")); fig = plt.figure(figsize=(L*.8, 1.5))
    for j, (Q, t) in enumerate(((P, "the surface"), (U, "on the sphere"))): a = fig.add_axes([.5*j-.02, -.12, .54, 1.12], projection="3d"); m = Q.max(0)-Q.min(0); draw(a, Q, T, .25, (Q.min(0), Q.max(0)), 20, -75, 1.15); fig.text(.5*j+.25, .92, t, ha="center", fontsize=9)
    fig.savefig(OUTPUT/"sphere5.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L*.8, 1.5]]), pad_inches=0); plt.close(fig)

def nozzle():
    """Turned part: tube of radius 0.5, arc of a quarter of a circle and flat flange up to radius 1.5; profile
    of degree 2."""
    c = math.sqrt(.5); R = np.array([(.5, 0), (.5, .5), (.5, 1), (.5, 1.5), (1, 1.5), (1.25, 1.5), (1.5, 1.5)]); return revolution(R, [1, 1, 1, c, 1, 1, 1]), circle()[0], [0, 0, 0, 1, 1, 2, 2, 3, 3, 3]
def nozzle_mesh():
    """The nozzle: center of the arc at (1, 1), radius 0.5."""
    H, U, V = nozzle(); h = .13; f = lambda x: tangents(U, 2, V, 2, H, *x)
    def M(x): _, a, b = f(x); G = np.array([[a@a, a@b], [a@b, b@b]]); return G/h**2
    n, m = 24, 18; k = lambda i, j: j*(n+1)+i; X0 = np.array([(4*i/n, 3*j/m) for j in range(m+1) for i in range(n+1)]); T0 = np.array([t for j in range(m) for i in range(n) for t in ((k(i, j), k(i+1, j), k(i+1, j+1)), (k(i, j), k(i+1, j+1), k(i, j+1)))]); D = {}
    for name, (X, T) in (("grid", (X0, T0)), ("metric", remesh2(X0, T0, M, 14))):
        P = np.array([f(x)[0] for x in X]); q, l = measures(P, T); e0, e1 = (np.sort(X[np.abs(X[:, 0]-c) < 1e-12, 1]) for c in (0, 4)); print("nozzle", name, len(T), "q %.2f %.2f edges %.3f %.3f" % (q.min(), q.mean(), l.min(), l.max()), "seam", len(e0), len(e1), len(e0) == len(e1) and np.abs(e0-e1).max(), flush=True); D[name] = X, T, P
        r = np.hypot(P[:, 0], P[:, 1]); a = (P[:, 2] > 1) & (r < 1); print("   error on the arc %.1e" % np.abs(np.hypot(r[a]-1, P[a, 2]-1)-.5).max())
    pickle.dump(D, open("../output/c5noz.pkl", "wb"))
def c5_nurbs():
    fig = plt.figure(figsize=(L, 1.75)); a = fig.add_axes([.0, .02, .31, .84]); U, B, w = circle(); H = homogeneous(B, w); a.plot(*B.T, color=GRAY, lw=.7); a.plot(*np.array([nurbs(U, 2, H, u) for u in np.linspace(0, 4, 200)]).T, color=BLUE, lw=1.4); a.plot(*B[::2].T, "o", color=BLUE, ms=3.5); a.plot(*B[1::2].T, "s", color=WID, ms=3.5); a.set_aspect("equal"); a.set_xlim(-1.25, 1.25); a.set_ylim(-1.25, 1.25); a.axis("off"); fig.text(.155, .91, "nine points", ha="center", fontsize=9)
    a = fig.add_axes([.34, .02, .31, .84]); B = np.array([(0, 0), (.5, 1), (1, 0.)]); a.plot(*B.T, color=GRAY, lw=.7, marker="o", ms=3)
    for x, c, y in ((.3, GREEN, .165), (1, BLUE, .43), (3, WID, .69)): H = homogeneous(B, [1, x, 1]); C = np.array([nurbs([0]*3+[1]*3, 2, H, u) for u in np.linspace(0, 1, 80)]); a.plot(*C.T, color=c, lw=1.4); a.text(.5, C[40, 1]-.06, "$w=%s$" % str(x), color=c, ha="center", va="top", fontsize=8)
    a.set_aspect("equal"); a.set_xlim(-.05, 1.05); a.set_ylim(-.05, 1.05); a.axis("off"); fig.text(.495, .91, "the weight of the middle", ha="center", fontsize=9)
    X, T, P = pickle.load(open("../output/c5noz.pkl", "rb"))["metric"]; a = fig.add_axes([.65, -.12, .36, 1.05], projection="3d"); el, az = math.radians(-18), math.radians(-60); N = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); Q = P[T].mean(1); s = np.sign((N[:, :2]*Q[:, :2]).sum(1)+1e-12); eye = np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)]); F = T if np.median(s) > 0 else T[:, ::-1]; paint(a, P, F[(N@eye)*np.median(s) > 0], lw=.2, light=(.2, -.6, -.8), limits=(P.min(0), P.max(0)), elev=-18, azim=-60, zoom=1.12); a.patch.set_alpha(0); fig.text(.84, .91, "turned part", ha="center", fontsize=9)
    fig.savefig(OUTPUT/"nurbs.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.75]]), pad_inches=0); plt.close(fig)

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [wing_meshes, parameters, on_sphere, nozzle_mesh, c5_nurbs, c5_curves, c5_wing, c5_param, c5_sphere]): f()
