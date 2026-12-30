"""Makes the figures and the numbers of the chapter on the advancing front."""
from figures_refinement import *
from data_front import profile, layers
from front import advance, quality, ideal
import time
from matplotlib.collections import LineCollection, PolyCollection

def split_contour(P, S, h):
    V, R = [tuple(p) for p in P], []
    for a, b in S:
        k = max(1, round(math.dist(P[a], P[b])/h)); ind = [a, *range(len(V), len(V)+k-1), b]
        V += [tuple(P[a][m]+i/k*(P[b][m]-P[a][m]) for m in (0, 1)) for i in range(1, k)]; R += zip(ind, ind[1:])
    return V, R
mean_quality = lambda P, T: np.mean([quality(*(P[i] for i in t)) for t in T])
def front_of(T, S):
    F = set(S)
    for a, b, k in T:
        F.discard((a, b))
        for u, v in ((a, k), (k, b)):
            if (v, u) in F: F.discard((v, u))
            else: F.add((u, v))
    return F
def mesh(a, P, T, **k): a.add_collection(PolyCollection([[P[i] for i in t] for t in T], **{**dict(fc="#DCEBF5", ec=BLUE, lw=.4), **k}))
def lines(a, P, S, **k): a.add_collection(LineCollection([[P[i], P[j]] for i, j in S], **{**dict(color="k", lw=1), **k}))

def c8_steps():
    t = np.linspace(0, 2*np.pi, 14, endpoint=False); P = [(float(1.45*np.cos(s)), float(np.sin(s))) for s in t]; S = [(i, (i+1) % 14) for i in range(14)]; h = lambda x: .62
    Q, T = advance(P, S, h); print("steps:", len(Q)-14, "new points,", len(T), "triangles")
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.45), layout="constrained")
    seen = lambda i: set(range(14)) | {v for z in T[:i] for v in z}
    new = next(i for i, x in enumerate(T) if i > 1 and x[2] not in seen(i)); old = next(i for i, x in enumerate(T) if i > new and x[2] >= 14 and x[2] in seen(i))
    for a, i, title in zip(ax, (new, old, len(T)), ("the ideal point fits", "a nearby vertex is better", "the front is empty")):
        mesh(a, Q, T[:i]); lines(a, Q, front_of(T[:i], S) if i < len(T) else S, lw=1.3)
        if i < len(T):
            x = T[i]; d, c = ideal(Q[x[0]], Q[x[1]], h(0)); mesh(a, Q, [x], fc="#F6DEC6", ec=WID, lw=.8); a.plot(*zip(Q[x[0]], Q[x[1]]), color=WID, lw=2.2)
            a.add_patch(plt.Circle(c, .8*d, fill=False, ls=":", lw=.8, color=GRAY)); a.plot(*c, "o", ms=3.5, color=RED, mfc=RED if i == new else "white")
        a.set_xlim(-1.6, 1.6); a.set_ylim(-1.15, 1.15); clean(a, title)
    save(fig, "front_steps")

def c8_quality():
    fig, a = plt.subplots(figsize=(L*.55, 1.9), layout="constrained"); s3 = math.sqrt(3)
    for q, c in ((.5, GRAY), (.7, GREEN), (.9, BLUE), (.97, WID)):
        r = s3/2*math.sqrt(1/q**2-1); y = s3/(2*q); th = np.linspace(0, 2*np.pi, 200); X, Y = r*np.cos(th), y + r*np.sin(th); a.plot(X, Y, color=c, lw=1); a.annotate(f"${str(q)}$", (r*.7, y+r*.72), xytext=(1.5, 0), textcoords="offset points", ha="left", va="bottom", color=c, fontsize=8)
    a.plot([-.5, .5], [0, 0], "k-", lw=1.8); a.plot(0, s3/2, "o", ms=3.5, color=RED); a.text(-.56, 0, "$a$", ha="right", va="center"); a.text(.56, 0, "$b$", ha="left", va="center"); a.margins(.06); clean(a); save(fig, "quality_levels")

def c8_lake():
    P, S = lake(); h = .05; V, R = split_contour(P, S, h)
    Q, T = advance(V, R, lambda x: h); print("front: contour", len(R), "points", len(Q), "triangles", len(T), "angles %.1f %.1f q %.3f" % (*extremes(Q, T), mean_quality(Q, T)), "count", len(R)+2*(len(Q)-len(V)))
    outside = [t for t in T if t[2] < 0]
    op = opposites(T); n = lawson(Q, op, {frozenset(s) for s in R}); T1 = triangles(op).tolist(); print("with Lawson: flips", n, "angles %.1f %.1f q %.3f" % (*extremes(Q, T1), mean_quality(Q, T1)))
    Q2, T2, s2 = ruppert(V, R, 25, lambda x: h/3**.5); print("ruppert", len(Q2), len(T2), "angles %.1f %.1f q %.3f" % (*extremes(Q2, T2), mean_quality(Q2, T2)), "contour", len(s2))
    A = lambda P, T: np.degrees([math.acos(max(-1, min(1, ((P[t[1]][0]-P[t[0]][0])*(P[t[2]][0]-P[t[0]][0])+(P[t[1]][1]-P[t[0]][1])*(P[t[2]][1]-P[t[0]][1]))/math.dist(P[t[0]], P[t[1]])/math.dist(P[t[0]], P[t[2]])))) for a, b, c in T for t in ((a, b, c), (b, c, a), (c, a, b))])
    for n_, X in (("front", A(Q, T)), ("ruppert", A(Q2, T2))): print(n_, "between 50 and 70 degrees: %.0f%%" % (100*np.mean((X > 50) & (X < 70))))
    fig, ax = plt.subplots(3, 1, figsize=(L*.62, 2.9), layout="constrained")
    for a, k, t in zip(ax, (.18, .55, 1), ("at the start", "in the middle", "at the end")): draw(a, Q, T[:int(k*len(T))], R); clean(a, t)
    save(fig, "front")

def times():
    P, S = lake()
    from front import fits, distance
    import front
    for h in (.05, .025, .0125, .00625):
        V, R = split_contour(P, S, h); t = time.time(); Q, T = advance(V, R, lambda x: h); t1 = time.time()-t; t2 = float("nan")
        if h > .01:
            G = front.Grid
            class All(G):
                def close(self, *p): return set(self.entries)
            front.Grid = All; t = time.time(); Q2, T2 = advance(V, R, lambda x: h); t2 = time.time()-t; front.Grid = G; assert len(T2) == len(T)
        print(h, "contour", len(R), "triangles", len(T), "with grid %.2f s, without %.2f s" % (t1, t2), "angles %.1f %.1f" % extremes(Q, T), flush=True)

def c8_wing():
    X = profile(); C = layers(X); m = len(X); E = C[-1]; thick = np.linalg.norm(E-X, axis=1); print("layers", len(C)-1, "quadrilaterals", m*(len(C)-1), "thickness %.4f" % thick.max(), "1ª %.4f" % .0015)
    B = [(-1.5, -1.2), (2.5, -1.2), (2.5, 1.2), (-1.5, 1.2)]; V, R = split_contour(B, [(0, 1), (1, 2), (2, 3), (3, 0)], .3); k = len(V)
    P = V + [tuple(map(float, p)) for p in E]; R = R + [(k+(i+1) % m, k+i) for i in range(m)]
    h = lambda x: .03 + .25*min(math.dist(x, e) for e in E); Q, T = advance(P, R, h); print("wing: contour", len(R), "triangles", len(T), "angles %.1f %.1f q %.3f" % (*extremes(Q, T), mean_quality(Q, T)))
    fig, ax = plt.subplots(1, 2, figsize=(L, 1.75), layout="constrained")
    for a in ax:
        mesh(a, Q, T, fc="none"); a.add_collection(PolyCollection([[C[j][i], C[j][(i+1) % m], C[j+1][(i+1) % m], C[j+1][i]] for j in range(len(C)-1) for i in range(m)], fc="#F6DEC6", ec=WID, lw=.3)); a.fill(*X.T, color="k", lw=0); a.set_aspect("equal"); a.axis("off")
    ax[0].set_xlim(-1.52, 2.52); ax[0].set_ylim(-1.22, 1.22); ax[1].set_xlim(-.1, .36); ax[1].set_ylim(-.139, .139); save(fig, "wing")

def c8_schonhardt():
    from scipy.spatial import ConvexHull
    th = np.radians(30); A = np.array([[np.cos(2*np.pi*k/3), np.sin(2*np.pi*k/3), 0] for k in range(3)]); B = np.array([[np.cos(2*np.pi*k/3+th), np.sin(2*np.pi*k/3+th), 1.3] for k in range(3)]); P = np.r_[A, B]
    H = ConvexHull(P).simplices.tolist(); E = {tuple(sorted(e)) for t in H for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}; every = {(i, j) for i in range(6) for j in range(i+1, 6)}; inside_ = sorted(every-E); print("diagonals inside the hull:", inside_)
    ret = [(k, 3+(k+2) % 3) for k in range(3)] if (0, 5) in E else [(k, 3+(k+1) % 3) for k in range(3)]; print("edges removed", ret)
    fig, ax = plt.subplots(1, 2, figsize=(L*.8, 1.8), subplot_kw=dict(projection="3d"), layout="constrained")
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    faces = [(0, 1, 2), (3, 4, 5)]
    for (i, j) in ret:                                     # reentrant lateral face: uses the other diagonal
        others = [t for t in H if i in t and j in t]; u, v = [next(x for x in t if x not in (i, j)) for t in others]; faces += [(i, u, v), (j, u, v)]
    for a, F, t in ((ax[0], H, "the convex hull"), (ax[1], faces, "without the three tetrahedra")):
        a.add_collection3d(Poly3DCollection(P[np.array(F)], fc=BLUE, alpha=.15, ec=BLUE, lw=.9)); a.set_xlim(-.8, .8); a.set_ylim(-.8, .8); a.set_zlim(.05, 1.25); a.set_box_aspect((1, 1, .85), zoom=.95); a.axis("off"); a.view_init(18, 25); a.set_title(t, pad=2)
        for i, j in ret: a.plot(*P[[i, j]].T, color=RED, lw=1.3, ls="-" if F is H else ":")
    save(fig, "schonhardt")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [c8_steps, c8_quality, c8_lake, times, c8_wing, c8_schonhardt]): f()
