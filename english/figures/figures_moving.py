"""Makes the figures and the numbers of the chapter on moving meshes."""
from figures_front import *
from data_moving import *
from figures_front import lines, mesh
from interpolate_rbf import interpolate_rbf
from awake import awake
from cycle import cycle
from improve3 import dihedrals
import pickle

def measure3(P, T): D = dihedrals(P, T); return float(min(D.min(), 180-D.max()))
def by_rbf(P, T, F, target, values, measure, n):
    o, Q = [measure(P, T)], P; fim = values[-1]
    for a, b in zip(values, values[1:]):
        for k in range(1, n+1): Q = Q+interpolate_rbf(Q[F], target((a+k/n*(b-a))/fim)-Q[F], Q)
        if not oriented(Q, T): return Q, a, o
        o.append(measure(Q, T))
    return Q, fim, o

def numbers():
    D = {}; P, T, S = profile_mesh(); F, _ = body(P, S); print("profile", len(P), len(T), "smallest angle %.1f" % smallest2(P, T), "free", len(P)-len(F))
    for name, make, vals, step in (("rotate", rotate, np.arange(0, 121, 5.), 2.5), ("climb", climb, np.arange(0, 1.41, .1), .05)):
        for k, m in SPRINGS2.items(): t = time.time(); D[name, k] = traverse(P, T, F, make(P, S, vals[-1]), m, vals, smallest2, step); print(name, k, "up to %.3g" % D[name, k][1], [round(x, 1) for x in D[name, k][2]], "%.1f s" % (time.time()-t), flush=True)
        D[name, "RBF"] = by_rbf(P, T, F, make(P, S, vals[-1]), vals, smallest2, 2); print(name, "RBF up to", D[name, "RBF"][1], [round(x, 1) for x in D[name, "RBF"][2]])
    P3, T3, F3, denom = shell_mesh(); print("shell", len(P3), len(T3), dihedrals(P3, T3).min(), dihedrals(P3, T3).max(), flush=True); vals = np.arange(0, .651, .05); al = lambda s: P3[F3]+.65*s*np.outer(denom, (1, 0, 0))
    for k, m in SPRINGS3.items(): t = time.time(); D["3", k] = traverse(P3, T3, F3, al, m, vals, measure3, .025); print("shell", k, "up to %.3g" % D["3", k][1], [round(x, 1) for x in D["3", k][2]], "%.1f s" % (time.time()-t), flush=True)
    D["3", "RBF"] = by_rbf(P3, T3, F3, al, vals, measure3, 2); print("shell RBF up to", D["3", "RBF"][1], [round(x, 1) for x in D["3", "RBF"][2]])
    D["profile"] = P, T, S; D["shell"] = P3, T3; pickle.dump(D, open("../output/c13.pkl", "wb"))

def lazy():
    P, T, S = pickle.load(open("../output/c13.pkl", "rb"))["profile"]; F, _ = body(P, S); from springs import edges
    nbr = [[] for _ in P]
    for i, j in edges(T).tolist(): k = 1/math.dist(P[i], P[j]); nbr[i].append((j, k)); nbr[j].append((i, k))
    fix = set(F.tolist()); free = [i for i in range(len(P)) if i not in fix]; d = rotate(P, S, 2.)(1)-P[F]; ex = equilibrium(vertex(P, T), F, d, 2); M = np.abs(d).max()
    def begin():
        x = [(0., 0.)]*len(P)
        for i, q in zip(F.tolist(), d.tolist()): x[i] = tuple(q)
        return x
    for tol in (3e-2, 1e-2, 1e-3, 1e-4):
        x = begin(); n = awake(nbr, x, free, [i for i, q in zip(F.tolist(), d.tolist()) if any(q)], tol*M); e = np.linalg.norm(np.array(x)-ex, axis=1).max()/M; y, g = begin(), 0
        while np.linalg.norm(np.array(y)-ex, axis=1).max()/M > e:
            for i in free: s = sum(k for _, k in nbr[i]); y[i] = tuple(sum(k*y[j][c] for j, k in nbr[i])/s for c in (0, 1))
            g += len(free)
        print("awake tol", tol, "visits", n, "error %.2g" % e, "Gauss-Seidel", g, "free", len(free), flush=True)

def turn():
    P, T, S = pickle.load(open("../output/c13.pkl", "rb"))["profile"]; D = {}
    for v in (0, 1, 3):
        Q, W, o = P, T, [smallest2(P, T)]; t = time.time()
        for k in range(3*72):
            try: Q, W = cycle(Q, W, S, lambda s: rotate(P, S, 360.)((k+s)/72), 1, v)
            except ValueError: break
            o.append(smallest2(Q, W))
        D[v] = Q, W, o; print("turn, smoothings", v, "stopped at", k+1, "smallest %.1f" % min(o), "end of each turn", [round(o[i], 1) for i in (72, 144, 216) if i < len(o)], len(W), "%.1f s" % (time.time()-t), flush=True)
    pickle.dump(D, open("../output/c13v.pkl", "wb"))

def mov2_profile():
    D = pickle.load(open("../output/c13.pkl", "rb")); P, T, S = D["profile"]; fig, ax = plt.subplots(1, 4, figsize=(L, 1.45), layout="constrained"); F, _ = body(P, S)
    A = traverse(P, T, F, rotate(P, S, 30.), edge, np.arange(0, 31, 5.), smallest2, 2.5)[0]; H = traverse(P, T, F, rotate(P, S, 60.), height, np.arange(0, 61, 5.), smallest2, 2.5)[0]
    for a, Q, t in zip(ax, (P, A, A, H), ("the initial mesh", "on the edges, 30°", "detail", "on the heights, 60°")): mesh(a, Q, T, lw=.3); bad = np.array([smallest2(Q, T[i:i+1]) for i in range(len(T))]) < 10; mesh(a, Q, T[bad], fc=RED, ec=RED, lw=.3); lines(a, Q, S, lw=.8); a.set_xlim(*((.72, 1.02) if t == "detail" else (-.6, 1.4))); a.set_ylim(*((-.53, -.23) if t == "detail" else (-1., 1.))); a.set_aspect("equal"); clean(a, t); print(t, smallest2(Q, T), bad.sum())
    save(fig, "rotate")

def mov2_curves():
    D = pickle.load(open("../output/c13.pkl", "rb")); fig, ax = plt.subplots(figsize=(L*.62, 2.25), layout="constrained"); ax = [ax]; est = {"vertices": (GRAY, ":", "o"), "edges": (WID, "--", "s"), "edges and angles": (GREEN, "-", "^"), "heights": (BLUE, "-", "o"), "RBF": (RED, "-.", "v"), "edges and dihedrals": (GREEN, "-", "^")}
    for a, k, vals, x in ((ax[0], "rotate", np.arange(0, 121, 5.), "rotation (degrees)"),):
        for n, (c, ls, m) in est.items():
            if (k, n) not in D: continue
            _, f, o = D[k, n]; X = list(vals[:len(o)])+([f] if f < vals[-1]-1e-9 else []); Y = list(o)+([0] if f < vals[-1]-1e-9 else []); a.plot(X, Y, color=c, ls=ls, lw=1.1, marker=m, ms=2.4, markevery=2, label=n.replace("edges", "sides").replace("RBF", "interpolation"))
        a.set_xlabel(x); a.set_ylim(0, None); a.set_xlim(0, vals[-1]); a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=7, frameon=False, loc="upper right")
    ax[0].set_ylabel("smallest angle (degrees)"); save(fig, "curves13")

def mov2_barrier():
    fig, ax = plt.subplots(1, 3, figsize=(L*.9, 1.35), layout="constrained")
    def spring(a, p, q, colr, n=5, w=.045):
        p, q = np.array(p, float), np.array(q, float); u = (q-p)/np.linalg.norm(q-p); v = np.array([-u[1], u[0]]); t = np.linspace(.15, .85, 2*n+1); X = [p]+[p+s*(q-p)+(w*(-1)**i if 0 < i < 2*n else 0)*v for i, s in enumerate(t)]+[q]; a.plot(*np.array(X).T, color=colr, lw=.9)
    for a, y, t in zip(ax, (.75, .3, -.3), ("before", "almost flat", "inside out")):
        A, B, C = (-1, 0), (1, 0), (.25, y); a.add_patch(plt.Polygon([A, B, C], fc="#F6DAD8" if y < 0 else "#DCEBF5", ec="none")); spring(a, A, B, WID); spring(a, A, C, WID); spring(a, C, B, WID); a.plot(*zip(A, B, C), "o", color="k", ms=3.5)
        if y > 0: spring(a, C, (.25, 0), BLUE, n=3 if y > .5 else 2, w=.05)
        a.set_xlim(-1.15, 1.15); a.set_ylim(-.5, .9); a.set_aspect("equal"); clean(a, t)
    save(fig, "barrier")

def mov2_turn():
    D = pickle.load(open("../output/c13v.pkl", "rb")); P, T, S = pickle.load(open("../output/c13.pkl", "rb"))["profile"]; fig, ax = plt.subplots(1, 2, figsize=(L, 1.95), layout="constrained", width_ratios=[1, 1.35]); Q, W, _ = D[3]; mesh(ax[0], Q, W, lw=.3); lines(ax[0], Q, S, lw=.8); ax[0].set_xlim(-.75, 1.55); ax[0].set_ylim(-1.05, 1.05); ax[0].set_aspect("equal"); clean(ax[0], "after three turns"); a = ax[1]
    for v, c, ls, t in ((0, WID, "--", "flips only"), (1, GREEN, "-.", "flips and 1 smoothing"), (3, BLUE, "-", "flips and 3 smoothings")): o = D[v][2]; a.plot(np.arange(len(o))/72, o, color=c, ls=ls, lw=1, label=t)
    a.set_xlabel("turns"); a.set_ylabel("smallest angle (degrees)"); a.set_ylim(0, 40); a.set_xlim(0, 3); a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=7, frameon=False, loc="upper right"); save(fig, "turn")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [numbers, lazy, turn, mov2_profile, mov2_curves, mov2_barrier, mov2_turn]): f()
