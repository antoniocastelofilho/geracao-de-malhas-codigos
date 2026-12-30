"""Makes the figures and the numbers of the chapter on adaptation."""
import sys, time
from figures_mapping import *
from adapt import *
from remesh2 import remesh2
from scipy.interpolate import LinearNDInterpolator

def mesh_L(n=2):
    """The L-shaped domain, with the edge to split of each triangle on the hypotenuse."""
    P = {}; T = []; v = lambda i, j: P.setdefault((i, j), len(P))
    for i in range(-n, n):
        for j in range(-n, n):
            if i < 0 or j >= 0: a, b, c, d = v(i, j), v(i+1, j), v(i+1, j+1), v(i, j+1); T += [(c, a, b), (a, c, d)] if (i+j) % 2 == 0 else [(b, d, a), (d, b, c)]
    return np.array(list(P), float)/n, np.array(T)
def grid(n): s = np.linspace(0, 1, n+1); P = np.stack(np.meshgrid(s, s, indexing="ij"), -1).reshape(-1, 2); i = np.arange((n+1)**2).reshape(n+1, n+1); a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:])); return P, np.r_[np.c_[c, a, b], np.c_[a, c, d]]
def polar(X): return np.hypot(X[..., 0], X[..., 1]), np.arctan2(X[..., 1], X[..., 0]) % (2*np.pi)
def s_(X): r, t = polar(X); return r**(2/3)*np.sin(2*t/3)
def gs(X): r, t = polar(X); q = 2/3*np.maximum(r, 1e-300)**(-1/3); return np.stack([-q*np.sin(t/3), q*np.cos(t/3)], -1)
w_ = lambda X: (1-X[..., 0]**2)*(1-X[..., 1]**2)
gw = lambda X: np.stack([-2*X[..., 0]*(1-X[..., 1]**2), -2*X[..., 1]*(1-X[..., 0]**2)], -1)
uL = lambda X: w_(X)*s_(X)
fL = lambda X: 2*(2-X[..., 0]**2-X[..., 1]**2)*s_(X)-2*(gw(X)*gs(X)).sum(-1)
def integrate(P, T, F): X = np.einsum("qk,tkd->qtd", POINTS, P[T]); return np.einsum("q,qt,t->", WEIGHTS, F(X), area(P, T))
def energy():
    Q = mesh_L()
    for _ in range(16): Q = bisect(*Q, range(len(Q[1])))
    return integrate(*Q, lambda X: fL(X)*uL(X))
def smallest_angle(P, T):
    m = []
    for i in range(3): a, b = P[T[:, i-1]]-P[T[:, i]], P[T[:, i-2]]-P[T[:, i]]; m.append(np.degrees(np.arctan2(abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]), (a*b).sum(1))))
    return np.min(m), np.max(m)
def cycle(E, theta, N=30000, speak=True):
    P, T = mesh_L(); H = []; extra = marc = 0
    while True:
        U, b = solve_system(P, T, fL); eta = estimate(P, T, U, fL); H.append((len(P), math.sqrt(E-b@U), math.sqrt(eta.sum())))
        if len(P) >= N: break
        M = np.arange(len(T)) if theta is None else mark(eta, theta); n = len(T); P, T = bisect(P, T, M); extra += len(T)-n; marc += len(M)
    H = np.array(H)
    if speak: q = H[len(H)//2:]; print("L theta", theta, "cycles", len(H), "last N %d error %.2e, slope %.2f, last two %.2f, eta/error %.2f to %.2f, splits per marked %.2f, smallest angle %.1f" % (*H[-1, :2], np.polyfit(np.log(q[:, 0]), np.log(q[:, 1]), 1)[0], np.log(H[-1, 1]/H[-3, 1])/np.log(H[-1, 0]/H[-3, 0]), (H[:, 2]/H[:, 1]).min(), (H[:, 2]/H[:, 1]).max(), extra/marc, smallest_angle(P, T)[0]))
    return H
def corners():
    E = energy(); print("energy %.10f" % E)
    for t in (None, .2, .5, .8):
        H = cycle(E, t)
        for target in (.1, .05, .03):
            k = np.flatnonzero(H[:, 1] <= target)
            if len(k): print("   error <= %.2f with %d vertices, cycle %d, total solved %d" % (target, H[k[0], 0], k[0]+1, H[:k[0]+1, 0].sum()))

K = 20.; z_ = lambda X: K*(X[..., 0]+.3*X[..., 1]-.65)
uT = lambda X: np.tanh(z_(X)); fT = lambda X: 2*K*K*1.09*np.tanh(z_(X))/np.cosh(z_(X))**2
def gT(X): q = K/np.cosh(z_(X))**2; return np.stack([q, .3*q], -1)
def errors(P, T, U):
    X = np.einsum("qk,tkd->qtd", POINTS, P[T]); G = gradient(P, T, U); e = math.sqrt(np.einsum("q,qtd,t->", WEIGHTS, (gT(X)-G)**2, area(P, T))); B = np.array([(i/6, j/6, 1-i/6-j/6) for i in range(7) for j in range(7-i)]); return e, abs(uT(np.einsum("qk,tkd->qtd", B, P[T]))-np.einsum("qk,tk->qt", B, U[T])).max()
def anisotropic(eps, iso=False, cycles=7):
    P, T = grid(10)
    for _ in range(cycles):
        U, _ = solve_system(P, T, fT, uT); H = hessian(P, T, U)
        if iso: H = abs(np.linalg.eigvalsh(H)).max(1)[:, None, None]*np.eye(2)
        I = LinearNDInterpolator(P, metric(H, eps, .002, .5).reshape(-1, 4)); P, T = remesh2(P, T, lambda x: I(np.clip(x, 1e-12, 1-1e-12)).reshape(2, 2), 6)
    return P, T, solve_system(P, T, fT, uT)[0]
def layers():
    for eps in (.02, .01, .005, .0025):
        for iso in (True, False): t = time.perf_counter(); P, T, U = anisotropic(eps, iso); print("layer", eps, "iso" if iso else "aniso", "vertices %d triangles %d max error %.4f grad %.3f angles %.1f to %.1f, %.1f s" % (len(P), len(T), *errors(P, T, U)[::-1], *smallest_angle(P, T), time.perf_counter()-t), flush=True)
    P, T = grid(4)
    while len(P) < 6000:
        U, _ = solve_system(P, T, fT, uT); print("layer estimator", len(P), len(T), "max %.4f grad %.3f" % errors(P, T, U)[::-1]); P, T = bisect(P, T, mark(estimate(P, T, U, fT)))

def c15_idea():
    """Line: the same function with twelve intervals, equal and chosen by the error."""
    u = lambda x: x**.25*(1.25-x)*1.2; x = np.linspace(0, 1, 2001); fig, ax = plt.subplots(1, 2, figsize=(L, 1.6), layout="constrained"); n = 7; uni = np.linspace(0, 1, n+1); V = [0, .5, 1]
    e = lambda a, b: np.abs(u(t := np.linspace(a, b, 200))-(u(a)+(u(b)-u(a))*(t-a)/(b-a))).max()
    while len(V) < n+1: k = np.argmax([e(a, b) for a, b in zip(V, V[1:])]); V.insert(k+1, (V[k]+V[k+1])/2)
    for a, X, t in zip(ax, (uni, np.array(V)), ("seven equal intervals", "seven chosen ones")): a.fill_between(x, u(x), np.interp(x, X, u(X)), color="#F3C99B", lw=0); a.plot(x, u(x), color=GRAY, lw=.9); a.plot(X, u(X), "o-", color=BLUE, ms=3, lw=1.1); a.vlines(X, 0, .05, color=BLUE, lw=.8); a.set_title(t, pad=4); a.set_yticks([]); a.set_xticks([0, 1]); a.set_ylim(0, 1.05); a.spines[["top", "right", "left"]].set_visible(False); print("idea: largest error %.3f" % max(e(*q) for q in zip(X, X[1:])))
    save(fig, "idea15")
def tri(a, P, T, **k): a.add_collection(PolyCollection(P[T], **{**dict(fc="none", ec=BLUE, lw=.6), **k})); a.set_aspect("equal"); a.autoscale_view()
def chain(T, k):
    """Triangles through which the request to split k passes, down to a pair that splits the same edge."""
    de = {(t[i-1], t[i]): n for n, t in enumerate(T.tolist()) for i in range(3)}; g = [k]
    while True:
        a, b, _ = T[g[-1]]; j = de.get((b, a))
        if j is None: return g, None
        if tuple(T[j][:2]) == (b, a): return g, j
        g.append(j)
def c15_bisection():
    """A split request that is passed on, and the four shapes."""
    P, T = grid(1); target = np.array([.62, .3])
    for _ in range(4): k = int(np.argmin(np.hypot(*(P[T].mean(1)-target).T))); P, T = bisect(P, T, [k])
    k = max(range(len(T)), key=lambda k: len(chain(T, k)[0])); g, pair = chain(T, k); print("chain", g, pair, "triangles", len(T)); fig, ax = plt.subplots(1, 4, figsize=(L, 1.45), layout="constrained")
    def marked_side(a, P, T):
        for t in T: p, q, c = P[t]; o = .05*((c-(p+q)/2)/np.linalg.norm(c-(p+q)/2)); a.plot(*zip(p*.85+q*.15+o*.5, q*.85+p*.15+o*.5), color="#9BB9D0", lw=1)
    a = ax[0]; tri(a, P, T); a.add_collection(PolyCollection(P[T[g]], fc=["#F3C99B"]+["#FBE8D3"]*(len(g)-1), ec=BLUE, lw=.6)); marked_side(a, P, T); c = P[T[g+([pair] if pair is not None else [])]].mean(1)
    for p, q in zip(c, c[1:]): a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=RED, lw=1, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=5)
    clean(a, "the request"); n = len(P); Q = P, T
    Q1 = bisect(P, T, [g[-1]]); Q2 = bisect(P, T, [k])
    for a, (X, Y), s in ((ax[1], Q1, "the last one first"), (ax[2], Q2, "granted")): tri(a, X, Y); a.plot(*X[n:].T, "o", color=RED, ms=3, zorder=5); clean(a, s)
    P, T = np.array([(0, 0), (1, 0), (.68, .62)]), np.array([[0, 1, 2]])
    for _ in range(4): P, T = bisect(P, T, range(len(T)))
    def shapes(t): X = P[t]; l = sorted(np.hypot(*(X-np.roll(X, 1, 0)).T)); return tuple(np.round(np.array(l)/l[2], 6))
    F = [shapes(t) for t in T]; X3 = bisect(np.array([(0, 0), (1, 0), (.68, .62)]), np.array([[0, 1, 2]]), [0]); forms = set()
    P, T = np.array([(0, 0), (1, 0), (.68, .62)]), np.array([[0, 1, 2]])
    for _ in range(9): forms |= {shapes(t) for t in T}; P, T = bisect(P, T, range(len(T)))
    print("shapes in 9 generations:", len(forms)); P, T = np.array([(0, 0), (1, 0), (.68, .62)]), np.array([[0, 1, 2]])
    for v in range(4): M = range(len(T)) if v < 2 else [k for k in range(len(T)) if P[T[k]].mean(0)[0] > (.4, .62)[v-2]]; P, T = bisect(P, T, M)
    colrs = dict(zip(sorted({shapes(t) for t in T}), ("#CFE0EC", "#F3C99B", "#CFE6DB", "#E8C7C7"))); print("shapes in the figure", len(colrs)); ax[3].add_collection(PolyCollection(P[T], fc=[colrs[shapes(t)] for t in T], ec=BLUE, lw=.6)); ax[3].autoscale_view(); clean(ax[3], "four shapes"); save(fig, "bisec15")
def c15_corner():
    E = energy(); fig, ax = plt.subplots(1, 3, figsize=(L, 1.9), layout="constrained", width_ratios=(1, 1, 1.25)); P, T = mesh_L()
    while len(P) < 1000: U, b = solve_system(P, T, fL); P, T = bisect(P, T, mark(estimate(P, T, U, fL)))
    print("corner figure: %d vertices, smallest edge %.1e" % (len(P), min(np.hypot(*(P[T[:, 0]]-P[T[:, 1]]).T)))); tri(ax[0], P, T, lw=.35); clean(ax[0], "%d vertices" % len(P)); tri(ax[1], P, T, lw=.45); ax[1].set_xlim(-.1, .1); ax[1].set_ylim(-.1, .1); ax[1].set_xticks([]); ax[1].set_yticks([]); ax[1].set_title("the corner, 10 times larger", pad=4); ax[1].spines[["top", "right"]].set_visible(True)
    a = ax[2]
    for t, colr, m, n in ((None, GRAY, "s", "uniform"), (.5, WID, "o", "adapted")): H = cycle(E, t, speak=False); a.loglog(H[:, 0], H[:, 1], m+"-", color=colr, ms=2.6, lw=1, label=n)
    x = np.array([600, 2.4e4]); a.loglog(x, .075*(x/600)**-.5, ":", color="k", lw=.8); a.text(2.6e3, .024, r"$N^{-1/2}$", fontsize=8, ha="right"); a.set_xlabel("vertices", fontsize=8); a.set_title("gradient error", pad=4); a.legend(fontsize=7.5, frameon=False, loc="upper right"); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=7.5); a.minorticks_off(); save(fig, "corner15")
def c15_layer():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.85), layout="constrained")
    for a, iso, t in ((ax[1], True, "same size in every direction"), (ax[2], False, "with direction")): P, T, U = anisotropic(.01, iso); tri(a, P, T, lw=.35 if iso else .6); clean(a, "%d vertices" % len(P))
    x = np.linspace(0, 1, 300); X = np.stack(np.meshgrid(x, x, indexing="ij"), -1); a = ax[0]; a.pcolormesh(x, x, uT(X).T, cmap="Blues_r", shading="gouraud", rasterized=True); a.add_patch(plt.Rectangle((0, 0), 1, 1, fc="none", ec=GRAY, lw=.6)); clean(a, "the solution"); save(fig, "layer15")

if __name__ == "__main__":
    for f in ([globals()[n] for n in sys.argv[1:]] if len(sys.argv) > 1 else [corners, layers, c15_idea, c15_bisection, c15_corner, c15_layer]): f()
