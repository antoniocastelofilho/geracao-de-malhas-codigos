"""Makes the figures and the numbers of the tables of the chapter on Delaunay triangulations (needs matplotlib
and scipy). With the triangle package installed, also makes the comparison with Triangle."""
from pathlib import Path
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_delaunay import elevation, axis, sections, riverbed, sweep, LEVEL
from delaunay import delaunay, locate, insert
from structure import triangles, opposites, flip
from lawson import lawson
from orient import orient
from in_circle import in_circle
from constrained import constrained_delaunay, crosses
from terrain import interpolate_rbf, energy

logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": .02, "pdf.fonttype": 42})
BLUE, WID, GREEN, GRAY, RED = "#0072B2", "#B85C00", "#007A5A", "#777777", "#A3262A"
OUTPUT = Path(__file__).resolve().parents[1] / "output"; OUTPUT.mkdir(exist_ok=True)
L = 4.95                                            # width of the text block, in inches

def save(fig, name): fig.savefig(OUTPUT / f"{name}.pdf", dpi=300); plt.close(fig)
def clean(a, t=None):
    a.set_aspect("equal"); a.axis("off")
    if t: a.set_title(t, pad=4)
def circ(a, A, B, C, **k):
    bx, by, cx, cy = B[0]-A[0], B[1]-A[1], C[0]-A[0], C[1]-A[1]; d = 2*(bx*cy-by*cx)
    b2, c2 = bx*bx+by*by, cx*cx+cy*cy; o = np.array([A[0]+(cy*b2-by*c2)/d, A[1]+(bx*c2-cx*b2)/d])
    a.add_patch(plt.Circle(o, np.hypot(*(o-A)), fill=False, **k)); return o
def smallest_angle(P, T):
    A = np.array(P)[T]; o = []
    for i in range(3):
        u, v = A[:, (i+1) % 3]-A[:, i], A[:, (i+2) % 3]-A[:, i]
        o.append(np.degrees(np.arctan2(np.abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]), (u*v).sum(1))))
    return np.min(o, axis=0)
def letter(a, p, s, d, **k): a.annotate(s, p, xytext=d, textcoords="offset points", ha="center", va="center", **k)

gx, gy = np.meshgrid((np.arange(401)+.5)/401*4, (np.arange(201)+.5)/201*2); X = np.c_[gx.ravel(), gy.ravel()]
F = elevation(X); dA = 8/len(X); volume = lambda s: np.sum(np.clip(LEVEL-s, 0, None))*dA      # km2 x m = hm3

def meshes(m, n):
    P = sections(m, n); T = sweep(P); op = opposites(T); lawson(P, op)
    r = riverbed(2*m); Q = P + r; S = [(len(P)+i, len(P)+i+1) for i in range(len(r)-1)]
    return P, Q, S, {"sweep": (P, T), "Delaunay": (P, triangles(op)), "constrained": (Q, triangles(constrained_delaunay(Q, S)))}

def table():
    print("exact volume %.1f" % volume(F)); R = np.array(riverbed(2001))
    for m, n in ((7, 9), (13, 15), (25, 29)):
        for name, (P, T) in meshes(m, n)[3].items():
            z = elevation(P); s = interpolate_rbf(P, z, T, X)
            print(m, n, name, "points", len(P), "tri", len(T), "error %.2f vol %.1f energy %.2e median %.1f dam %.1f" % (
                np.sqrt(np.mean((s-F)**2)), volume(s), energy(P, z, T), np.median(smallest_angle(P, T)), np.max(interpolate_rbf(P, z, T, R)-elevation(R))), flush=True)

def c6_valley():
    P, Q, S, M = meshes(13, 15); fig, ax = plt.subplots(2, 2, figsize=(L, 2.95), layout="constrained")
    levels = np.arange(20, 121, 20); cmap = matplotlib.colors.LinearSegmentedColormap.from_list("v", ["#E9F2E4", "#C9B98F", "#8A6B45"])
    def chart(a, s):
        s = s.reshape(gx.shape); a.contourf(gx, gy, s, np.arange(0, 131, 10), cmap=cmap, zorder=0)
        a.contourf(gx, gy, s, [-99, LEVEL], colors=["#8DBFE0"], zorder=1); a.contour(gx, gy, s, [LEVEL], colors=[BLUE], linewidths=1, zorder=2)
    a = ax[0, 0]; chart(a, F); a.plot(*np.array(P).T, ".", ms=2.2, color="k", zorder=4); clean(a, "the valley and the measured elevations")
    for a, name, t in zip(ax.ravel()[1:], M, ("sweep triangulation", "Delaunay", "Delaunay with the riverbed")):
        p, T = M[name]; s = interpolate_rbf(p, elevation(p), T, X); chart(a, s)
        a.triplot(*np.array(p).T, T, color="k", lw=.25, alpha=.75, zorder=3); clean(a, t)
        if name == "constrained": a.plot(*np.array(riverbed(26)).T, color=RED, lw=1.2, zorder=4)
    for a in ax.ravel(): a.set_xlim(-.02, 4.02); a.set_ylim(-.02, 2.02)
    save(fig, "valley")

def c6_idea():
    from scipy.spatial import Voronoi
    P = np.random.default_rng(12).random((22, 2)); T = triangles(delaunay([tuple(p) for p in P.tolist()]))
    E = np.r_[P, [[-9, -9], [-9, 10], [10, -9], [10, 10]]]; V = Voronoi(E); fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained")
    vor = lambda a, c, w: [a.plot(*V.vertices[r].T, color=c, lw=w, zorder=2) for r in V.ridge_vertices if -1 not in r]
    vor(ax[0], WID, 1.1); vor(ax[1], "#DDB48C", .8)
    ax[1].triplot(*P.T, T, color=BLUE, lw=.9, zorder=3); ax[2].triplot(*P.T, T, color=BLUE, lw=.7)
    for t in [t for t in T if np.abs(P[t].mean(0)-.5).max() < .24][:3]: circ(ax[2], *P[t], ec=RED, lw=.9)
    for a, n in zip(ax, ("Voronoi cells", "the dual graph", "empty circles")):
        a.plot(*P.T, "o", color="k", ms=2.4, zorder=5); a.set_xlim(-.06, 1.06); a.set_ylim(-.06, 1.06); clean(a, n)
    save(fig, "idea")

def c6_paraboloid():
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    r = np.random.default_rng(8); P = r.uniform(-1, 1, (13, 2)); T = triangles(delaunay([tuple(p) for p in P.tolist()])); f = lambda p: (np.asarray(p)**2).sum(-1)
    fig = plt.figure(figsize=(L, 2.35)); a = fig.add_axes([-.03, -.1, .6, 1.2], projection="3d")
    u, t = np.meshgrid(np.linspace(0, 1.25, 12), np.linspace(0, 2*np.pi, 40)); a.plot_wireframe(u*np.cos(t), u*np.sin(t), u*u, color="#BBBBBB", lw=.35, rstride=4, cstride=2)
    H = np.c_[P, f(P)]; b = -.9
    a.add_collection3d(Poly3DCollection(H[T], facecolor="#CFE3F1", edgecolor=BLUE, lw=.7, alpha=.75))
    for x in T: a.plot(*np.c_[P[x[[0, 1, 2, 0]]], np.full(4, b)].T, color=GRAY, lw=.6)
    for h in H: a.plot([h[0]]*2, [h[1]]*2, [b, h[2]], ":", color=GRAY, lw=.5)
    a.scatter(*H.T, s=7, color="k", depthshade=False); a.scatter(*P.T, b, s=4, color=GRAY, depthshade=False)
    a.set_axis_off(); a.view_init(16, -62); a.set_box_aspect((1, 1, 1.05)); a.set_zlim(b, 1.5)
    c = fig.add_axes([.6, .08, .4, .84]); x = np.linspace(-1.3, 1.5, 200); c.plot(x, x*x, color=GRAY, lw=1)
    p, q = -.7, 1.1; g = lambda s: (p+q)*s - p*q; c.plot(x, g(x), color=BLUE, lw=1.2)
    for s, k, d in ((.3, GREEN, (9, -6)), (-1.15, WID, (11, 2))):
        c.plot([s, s], [0, s*s], ":", color=k, lw=.9); c.plot(s, s*s, "o", ms=4, color=k); c.plot(s, 0, "o", ms=3, color=k)
    c.plot([p, q], [p*p, q*q], "o", color=BLUE, ms=4); c.plot([p, q], [0, 0], color=BLUE, lw=3, alpha=.35, solid_capstyle="butt"); c.axhline(0, color="k", lw=.6)
    letter(c, (.3, .09), r"$\hat d$", (10, -4)); letter(c, (.3, 0), "$d$", (0, -8)); letter(c, (p, p*p), r"$\hat a$", (-9, -3)); letter(c, (q, q*q), r"$\hat b$", (9, -5)); letter(c, (p, 0), "$a$", (0, -8)); letter(c, (q, 0), "$b$", (0, -8))
    c.set_xlim(-1.35, 1.55); c.set_ylim(-.35, 2.1); c.axis("off"); save(fig, "paraboloide")

def c6_signs():
    n = 128; h = 2.0**-53; q, r = (12., 12.), (24., 24.); fig, ax = plt.subplots(1, 2, figsize=(L*.86, 1.95), layout="constrained")
    ing = lambda a, b, c: (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    M = np.array([[[np.sign(float(f((.5+i*h, .5+j*h), q, r))) for i in range(n)] for j in range(n)] for f in (ing, orient)])
    cm = matplotlib.colors.ListedColormap([WID, "#F2E6A0", BLUE])
    for a, m, t in zip(ax, M, ("floating point", "exact sign")):
        a.imshow(m, origin="lower", cmap=cm, vmin=-1, vmax=1, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title(t, pad=4)
    print("wrong signs: %.1f%% of %d" % (100*np.mean(M[0] != M[1]), n*n)); save(fig, "signs")

def c6_flip():
    P = np.array([[0, .3], [1., -.05], [1.5, .55], [.45, .8]]); fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained")
    for a, T, t in zip(ax, ([[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]), ("before", "after")):
        T = np.array(T); a.triplot(*P.T, T, color=BLUE, lw=1.3); print(t, "smallest angle %.1f" % smallest_angle(P, T).min())
        circ(a, *P[T[0]], ec=RED if t == "before" else GRAY, lw=.9)
        for i, d in enumerate(((-7, 2), (4, -8), (7, 2), (-3, 7))): a.plot(*P[i], "ko", ms=3); letter(a, P[i], "$%s$" % "abcd"[i], d)
        a.set_xlim(-.3, 1.75); a.set_ylim(-.62, 1.62); clean(a, t)
    a = ax[2]; th = np.radians(68); u, v = np.array([1, 0]), np.array([np.cos(th), np.sin(th)]); A, C, B, D = -.75*u, .95*u, -.6*v, .72*v
    a.plot(*np.array([A, B, C, D, A]).T, color=BLUE, lw=1.3); a.plot(*np.array([A, C]).T, color=BLUE, lw=.9); a.plot(*np.array([B, D]).T, "--", color=WID, lw=.9)
    for p, s, d in ((A, "$a$", (-7, 0)), (B, "$b$", (0, -8)), (C, "$c$", (7, 0)), (D, "$d$", (0, 8)), (0*A, "$m$", (9, -6))): a.plot(*p, "ko", ms=3); letter(a, p, s, d)
    for p, s, d in ((A/2, r"$\alpha$", (0, 6)), (C/2, r"$\gamma$", (6, 6)), (B/2, r"$\beta$", (-7, 0)), (D/2, r"$\delta$", (-7, 2))): letter(a, p, s, d, color=GRAY)
    a.set_xlim(-1.02, 1.2); a.set_ylim(-1.05, 1.12); clean(a, "the four measures"); save(fig, "flip")

def c6_insertion():
    r = np.random.default_rng(3); P = [tuple(p) for p in r.random((26, 2)).tolist()]; op = delaunay(P); T = triangles(op); p = (.50, .47)
    C = [t for t in T if in_circle(*(P[i] for i in t), p) > 0]; O = [t for t in T if in_circle(*(P[i] for i in t), p) <= 0]
    T2 = triangles(delaunay(P+[p])); news = [t for t in T2 if 26 in t]; print("cavity", len(C), "new", len(news)); A = np.array(P+[p]); fig, ax = plt.subplots(1, 3, figsize=(L, 1.8), layout="constrained")
    for a, t in zip(ax, ("conflicting triangles", "the cavity", "after the insertion")): a.set_title(t, pad=4)
    ax[0].triplot(*A.T, T, color=BLUE, lw=.7)
    for t in C: circ(ax[0], *A[t], ec=RED, lw=.6, alpha=.8)
    for a in ax[:2]:
        for t in C: a.fill(*A[t].T, color="#F6D9C4", lw=0, zorder=0)
    ax[1].triplot(*A.T, O, color=BLUE, lw=.7); ax[2].triplot(*A.T, T2, color=BLUE, lw=.7)
    for t in news: ax[2].fill(*A[t].T, color="#CFE3F1", lw=0, zorder=0)
    for a in ax: a.plot(*A[:-1].T, "k.", ms=3.5); a.plot(*p, "o", color=RED, ms=4, zorder=5); a.set_xlim(-.03, 1.03); a.set_ylim(-.03, 1.03); a.set_aspect("equal"); a.axis("off")
    save(fig, "insertion")

def c6_recover():
    P = [(0., 0.), (6., 0.), (1.4, 1.5), (3.6, 2.2), (2.0, -1.6), (4.4, -1.5)]; op = delaunay(P); u, v = 0, 1; q = [dict(op)]
    alt = lambda p: (orient(P[u], P[v], P[p]), P[p])
    while True:
        K = [(a, b) for a, b in op if alt(a)[0] > 0 and crosses(P, u, v, a, b)]
        if not K: break
        a = max((a for a, _ in K), key=alt); b = next(b for c, b in K if c == a and crosses(P, a, b, op[a, b], op[b, a])); flip(op, a, b); q.append(dict(op))
    print("flips to recover the segment:", len(q)-1); k = len(q); fig, ax = plt.subplots(1, k, figsize=(L, 1.1), layout="constrained")
    for i, (a, o) in enumerate(zip(ax, q)):
        for e in [e for e in o if e[0] < e[1] or e[::-1] not in o]:
            c = WID if crosses(P, u, v, *e) else BLUE; a.plot(*zip(P[e[0]], P[e[1]]), color=c, lw=1.1 if c == WID else .8)
        a.plot([0, 6], [0, 0], "-" if i == k-1 else ":", color=RED, lw=1.5); a.plot(*zip(*P), "k.", ms=4); clean(a)
        letter(a, P[0], "$u$", (-5, 0)); letter(a, P[1], "$v$", (5, 0))
    save(fig, "recover")

def hilbert(P, k=10):
    r = []
    for x, y in (np.array(P)*2**k).astype(int).tolist():
        d, s = 0, 2**(k-1)
        while s:
            rx, ry = int((x & s) > 0), int((y & s) > 0); d += s*s*((3*rx) ^ ry)
            if not ry:
                if rx: x, y = 2**k-1-x, 2**k-1-y
                x, y = y, x
            s //= 2
        r.append(d)
    return np.argsort(r)

def cost():
    """Triangles created (with the ones at infinity) and steps of the walk, per inserted point."""
    import delaunay as D
    steps = [0]
    def count(P, op, t, p):
        while True:
            for a, b in (t[:2], t[1:], (t[2], t[0])):
                if orient(P[a], P[b], p) < 0: t = (b, a, op[b, a]); steps[0] += 1; break
            else: return t
            if t[2] < 0: return t
    old, D.locate = D.locate, count
    for n, rep in ((1000, 10), (4000, 5), (16000, 2)):
        for name in ("random", "x", "hilbert"):
            R = []
            for s in range(rep):
                P = np.random.default_rng(s).random((n, 2)); o = {"random": np.arange(n), "x": np.argsort(P[:, 0]), "hilbert": hilbert(P)}[name]
                P = [tuple(p) for p in P[o].tolist()]; a, b, c = t = (0, 1, 2) if orient(*P[:3]) > 0 else (1, 0, 2); op = {(a, b): c, (b, c): a, (c, a): b}
                for u, v in ((b, a), (c, b), (a, c)): op[u, v], op[v, -1], op[-1, u] = -1, u, v
                steps[0] = tot = 0
                for i in range(3, n): t, m = insert(P, op, i, t); tot += m
                R.append((tot/(n-3), steps[0]/(n-3)))
            print(n, name, "created %.2f steps %.1f" % tuple(np.mean(R, axis=0)), flush=True)
    D.locate = old

def flips():
    for n in (100, 200, 400, 800):
        k = [lawson(P, opposites(sweep(P))) for P in ([tuple(p) for p in np.random.default_rng(s).random((n, 2)).tolist()] for s in range(5))]; print("flips from the sweep", n, np.mean(k))

def shewchuk():
    try: import triangle
    except ImportError: return print("triangle package missing")
    N = lambda T: {tuple(sorted(map(int, t))) for t in T}; P, Q, S, M = meshes(13, 15); f = lambda V, o, **k: triangle.triangulate(dict(vertices=V, **k), o)
    print("same meshes:", N(f(P, "")["triangles"]) == N(M["Delaunay"][1]), N(f(Q, "pc", segments=S)["triangles"]) == N(M["constrained"][1]))
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.15), layout="constrained")
    for a, o in zip(ax, ("pc", "pcq20", "pcq30a.01")):
        R = f(Q, o, segments=S); V, T = R["vertices"], R["triangles"]; print(o, len(V), len(T), "smallest angle %.1f" % smallest_angle(V, T).min())
        a.triplot(*V.T, T, color=BLUE, lw=.35)
        for s in R["segments"]:
            if np.all(np.abs(V[s][:, 1]-axis(V[s][:, 0])) < .02): a.plot(*V[s].T, color=RED, lw=1)
        a.set_xlim(-.02, 4.02); a.set_ylim(-.02, 2.02); clean(a); a.set_title(o, family="monospace", fontsize=8, pad=3)
    save(fig, "shewchuk")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [table, c6_valley, c6_idea, c6_paraboloid, c6_signs, c6_flip, c6_insertion, c6_recover, shewchuk, flips, cost]): f()
