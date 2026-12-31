"""Makes the figures and the numbers of the tables of the chapter on Delaunay refinement."""
from figures_delaunay import *
from data_refinement import lake, ISLAND
from ruppert import ruppert
from chew import chew, share
from circumcenter import circumcenter, inside, center
import math

def extremes(P, T):
    A = np.array(P)[np.array(T)]; o = []
    for i in range(3):
        u, v = A[:, (i+1) % 3]-A[:, i], A[:, (i+2) % 3]-A[:, i]
        o.append(np.degrees(np.arctan2(np.abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]), (u*v).sum(1))))
    return np.min(o), np.max(o)
def draw(a, P, T, S, lw=.4):
    A = np.array(P); a.triplot(*A.T, np.array(T), color=BLUE, lw=lw)
    for s in S: a.plot(*A[list(s)].T, color="k", lw=.9)
H = lambda x: .012 + .12*(3.55 - x[0])                          # largest radius: fine near the dam

def c7_lake():
    P, S = lake(); fig, ax = plt.subplots(2, 2, figsize=(L, 2.35), layout="constrained")
    V, R = share(P, S, .025); M = [("boundary only", *ruppert(P, S, .01)), ("Chew, $h=25$ m", *chew(V, R, .025), R), ("Ruppert, $30^\\circ$", *ruppert(P, S, 30)), ("Ruppert, with a size function", *ruppert(P, S, 30, H))]
    for a, (t, Q, T, s) in zip(ax.ravel(), M):
        print(t, "points", len(Q), "triangles", len(T), "angles %.1f %.1f" % extremes(Q, T)); draw(a, Q, T, s, .25 if len(T) > 1000 else .45); clean(a, t)
    save(fig, "lake")

def table7():
    P, S = lake(); print("contour:", len(P))
    try: import triangle
    except ImportError: triangle = None
    for g in (10, 15, 20.7, 25, 28, 30, 33, 34, 35):
        Q, T, s = ruppert(P, S, g, limit=20000); print(g, len(Q), len(T), "contour", len(s), "%.1f %.1f" % extremes(Q, T), end=" ")
        if triangle:
            for o in ("pDq", "pq"):
                M = triangle.triangulate(dict(vertices=P, segments=S, holes=[ISLAND[:2]]), o+str(g)+"S20000"); print("|", o, len(M["triangles"]), "%.1f %.1f" % extremes(M["vertices"], M["triangles"]), end=" ")
        print(flush=True)

def c7_idea():
    P = [(0., 0.), (3., 0.), (3., 1.7), (0., 1.7), (.8, .55), (1.05, .62), (2.3, .5)]; op = delaunay(P); T = triangles(op); fig, ax = plt.subplots(1, 3, figsize=(L, 1.25), layout="constrained"); B = 1/(2*math.sin(math.radians(25)))
    def ratio(t):
        A = np.array(P)[t]; o = circumcenter(*A); return math.dist(o, A[0])/min(math.dist(A[i], A[i-1]) for i in range(3))
    k = max((t for t in T if .1 < circumcenter(*(P[i] for i in t))[0] < 2.9 and .1 < circumcenter(*(P[i] for i in t))[1] < 1.6), key=ratio); o = circumcenter(*(P[i] for i in k)); print("ratio", ratio(k)); A = np.array(P)
    for a, n in zip(ax, ("a bad triangle", "its circumcenter", "the new mesh")): a.set_title(n, pad=4); a.set_xlim(-.05, 3.05); a.set_ylim(-.05, 1.75); a.set_aspect("equal"); a.axis("off"); a.plot(*A.T, "k.", ms=4, zorder=5)
    ax[0].triplot(*A.T, T, color=BLUE, lw=.7); ax[0].fill(*A[k].T, color="#F6D9C4"); ax[1].triplot(*A.T, T, color=BLUE, lw=.5, alpha=.5); ax[1].fill(*A[k].T, color="#F6D9C4", zorder=0)
    circ(ax[1], *A[k], ec=RED, lw=.9); ax[1].plot(*o, "o", color=RED, ms=4); ax[1].plot([A[k[0]][0], o[0]], [A[k[0]][1], o[1]], color=RED, lw=.8)
    P2 = P+[o]; T2 = triangles(delaunay(P2)); ax[2].triplot(*np.array(P2).T, T2, color=BLUE, lw=.7); ax[2].plot(*o, "o", color=RED, ms=4); save(fig, "circumcenter")

def c7_proofs():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.6), layout="constrained"); arc = lambda c, r, a, b: np.c_[c[0]+r*np.cos(np.linspace(a, b, 80)), c[1]+r*np.sin(np.linspace(a, b, 80))].T
    a = ax[0]; a.plot([-1.15, 1.15], [0, 0], color="k", lw=1.6); a.plot(*arc((0, -.5), 1.1, 0, 2*np.pi), color=RED, lw=.9); a.plot(0, -.5, "o", color=RED, ms=3.5); K = np.array([(-.86, .186), (.1, .5955), (.72, .3316)])
    a.fill(*K.T, color="#F6D9C4", ec=BLUE, lw=.9); a.plot(*K.T, "k.", ms=4); a.plot([-.12, 0], [.38, -.5], ":", color=GRAY, lw=.9); a.plot([-1.15, 1.15], [0, 0], "k.", ms=5); a.plot(*arc((0, 0), 1.15, 0, np.pi), "--", color=GRAY, lw=.7)
    letter(a, (0, -.5), "$c$", (0, -8)); letter(a, (-.1, .4), "$K$", (4, 0)); letter(a, (1.15, 0), "$s$", (5, -7)); a.set_xlim(-1.35, 1.35); a.set_ylim(-1.75, 1.3); clean(a, "$c$ behind a segment")
    a = ax[1]; a.plot([-1, 1], [0, 0], "k.-", lw=1.6, ms=5); a.plot(*arc((0, 0), 1, 0, 2*np.pi), "--", color=GRAY, lw=.8); a.plot(0, 0, "o", color=RED, ms=3.5); a.plot(.12, .9, "o", color=WID, ms=3.5); a.plot([.12, 1], [.9, 0], color=WID, lw=.9)
    letter(a, (0, 0), "$v$", (0, -8)); letter(a, (.12, .9), "$p$", (-8, 0)); letter(a, (.56, .45), r"$\leq\sqrt{2}\,\rho$", (20, 8), fontsize=8); letter(a, (-.5, 0), r"$\rho$", (0, 6)); a.set_xlim(-1.2, 1.65); a.set_ylim(-1.5, 1.55); clean(a, "$p$ encroaches the segment")
    a = ax[2]; al = np.radians(62); a.plot([0, 2.3], [0, 0], color="k", lw=1.6); a.plot([0, 2*np.cos(al)], [0, 2*np.sin(al)], color="k", lw=1.6); v = (1.15, 0); q = (.98*np.cos(al), .98*np.sin(al)); a.plot(*arc(v, 1., 0, 2*np.pi), "--", color=GRAY, lw=.8)
    a.plot([v[0], q[0]], [0, q[1]], color=WID, lw=.9); a.plot(*v, "o", color=RED, ms=3.5); a.plot(*q, "o", color=WID, ms=3.5); a.plot([0, .15, 2.15], [0, 0, 0], "k.", ms=5); letter(a, (0, 0), "$z$", (-7, 0)); letter(a, v, "$v$", (0, -8)); letter(a, q, "$p$", (-8, 2)); letter(a, (.3, .17), r"$\phi$", (0, 0), color=GRAY)
    a.set_xlim(-.3, 2.45); a.set_ylim(-1.15, 1.85); clean(a, "neighboring segments"); save(fig, "proofs")

def c7_acute():
    f = math.radians(12); P = [(0., 0.), (1., 0.), (.93*math.cos(f), .93*math.sin(f))]; S = [(0, 1), (1, 2), (2, 0)]; fig, ax = plt.subplots(2, 1, figsize=(L*.92, 1.75), layout="constrained")
    Q, T, s = ruppert(P, S, 20, limit=60); draw(ax[0], Q, T, s); clean(ax[0], "midpoints: 60 points, and the process goes on"); print("smallest edge with 60 points: %.1e" % min(math.dist(Q[a], Q[b]) for a, b in s))
    Q, T, s = ruppert(P, S, 20, limit=3000); print("with 3000 points: %.1e" % min(math.dist(Q[a], Q[b]) for a, b in s))
    V = list(P); C = []                                         # shells: cuts at powers of 2
    for k, r in ((1, 1.), (2, .93)):
        ind = [0]
        for j in range(5, 0, -1):
            if 2.0**-j < r*.75: V.append((P[k][0]/r*2.0**-j, P[k][1]/r*2.0**-j)); ind.append(len(V)-1)
        ind.append(k); C += list(zip(ind, ind[1:]))
    C.append((1, 2)); D = [tuple(t) for t in triangles(constrained_delaunay(V, C)).tolist()]; c0 = [(V[a], V[b]) for a, b in C]; D = [t for t in D if inside(center(V, t), c0)]; draw(ax[1], V, D, C)
    for j in range(5, 0, -1): t = np.linspace(-.07, f+.07, 20); ax[1].plot(2.0**-j*np.cos(t), 2.0**-j*np.sin(t), ":", color=RED, lw=.8)
    clean(ax[1], "concentric shells: cuts at distances $2^{-k}$ from the apex"); save(fig, "acute")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [c7_lake, table7, c7_idea, c7_proofs, c7_acute]): f()
