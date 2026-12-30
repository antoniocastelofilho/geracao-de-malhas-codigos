"""Makes the figures and the numbers of the chapter on coordinate transformation."""
from figures_front import *
import sys
from quadtree import Quadtree
from mapping import metrics, solve_system, joukowski, stream

def profile_grid(m, n, R=6., beta=3., slack=1.03):
    """O-grid with m x (n + 1) points: segments from the profile to the circle of radius R, with the part near
    the profile finer."""
    t = -2*np.pi*np.arange(m)/m; z = np.exp(1j*t); A = joukowski(z, slack=slack); C = R*z; s = np.expm1(beta*np.arange(n+1)/n)/np.expm1(beta); W = A[:, None]*(1-s)+C[:, None]*s; return np.stack([W.real, W.imag], -1)
def cplx(X): return X[..., 0]+1j*X[..., 1]
def trace(a, X, close=False, **k):
    Y = np.concatenate([X, X[:1]]) if close else X; k = {**dict(color=BLUE, lw=.4), **k}; a.add_collection(LineCollection(list(Y.swapaxes(0, 1)), **k)); a.add_collection(LineCollection(list(X), **k))

def flow():
    for slack in (1.03, 1.2):
        prv = None
        for m, n in ((32, 16), (64, 32), (128, 64), (256, 128)):
            X = profile_grid(m, n, slack=slack); w = stream(cplx(X), slack=slack); U = w.copy(); U[:, 1:-1] = 0; J, a, b, c = metrics(np.concatenate([X[-1:], X, X[:1]])); u = solve_system(X, U, 0, True); D = abs(u-w); e = D.max(); an = np.degrees(np.arccos(b/np.sqrt(a*c))); print("slack %.2f, %d x %d: max error %.2e ratio %s, at %s, J min %.1e, angles %.0f to %.0f, psi from %.1f to %.1f" % (slack, m, n, e, "" if prv is None else "%.2f" % (prv/e), np.unravel_index(D.argmax(), D.shape), J.min(), an.min(), an.max(), w.min(), w.max())); prv = e
def one_dimension():
    u = lambda x: np.exp(2*x); u2 = lambda x: 4*np.exp(2*x)
    def errors(x):
        h = np.diff(x); a, b = h[:-1], h[1:]; t = 2/(a+b)*((u(x[2:])-u(x[1:-1]))/b-(u(x[1:-1])-u(x[:-2]))/a)-u2(x[1:-1]); n = len(a); A = np.diag(-2/(a*b))+np.diag((2/(a+b)/b)[:-1], 1)+np.diag((2/(a+b)/a)[1:], -1); return abs(t).max(), abs(np.linalg.solve(A, -t)).max()
    for n in (20, 40, 80, 160, 320):
        s = np.linspace(0, 1, n+1); smooth = np.expm1(1.5*s)/np.expm1(1.5); g = np.random.default_rng(n); al = np.median([errors(np.r_[0, np.cumsum(w)/w.sum()]) for w in g.uniform(.5, 1.5, (41, n))], axis=0); print(n, "smooth trunc %.2e error %.2e | random trunc %.2e error %.2e" % (*errors(smooth), *al))

def c1_profile():
    X = profile_grid(64, 20); fig, ax = plt.subplots(1, 2, figsize=(L, 1.95), layout="constrained", width_ratios=(1, 1.25)); i, j = np.meshgrid(np.arange(65)/64, np.arange(21)/20, indexing="ij"); G = np.stack([i, j], -1); trace(ax[0], G); ax[0].plot([0, 1], [0, 0], color=WID, lw=2); ax[0].plot([54/64]*2, [0, 1], color=RED, lw=1.3); ax[0].plot([0, 1], [.5, .5], color=GREEN, lw=1.3); ax[0].set_xlim(-.02, 1.02); ax[0].set_ylim(-.02, 1.02); clean(ax[0], r"in the square, $(\xi,\eta)$")
    trace(ax[1], X, True); Y = np.concatenate([X, X[:1]]); ax[1].plot(*Y[:, 0].T, color=WID, lw=1.8); ax[1].plot(*X[54].T, color=RED, lw=1.3); ax[1].plot(*Y[:, 10].T, color=GREEN, lw=1.3); ax[1].set_aspect("equal"); ax[1].set_xlim(-3.1, 3.1); ax[1].set_ylim(-2.1, 2.3); clean(ax[1], "around the profile, $(x,y)$"); save(fig, "profile1")

def c1_kinds():
    fig, ax = plt.subplots(1, 4, figsize=(L, 1.4), layout="constrained"); r = lambda a, b: np.stack([a*np.cos(b), a*np.sin(b)], -1); q = np.pi/2; I, K = np.meshgrid(np.linspace(1, 2, 8), np.linspace(0, q, 13), indexing="ij"); trace(ax[0], r(I, K))
    def ring(a, h): t0 = np.linspace(0, q, max(2, round(a*q/h))+1); t1 = np.linspace(q, 0, max(2, round(2*q/h))+1); V = [tuple(map(float, x)) for x in np.r_[r(a, t0)[::-1], r(2, t1)[::-1]]]; return V, [(k, (k+1) % len(V)) for k in range(len(V))]
    V, S = ring(1, .16); P, T, _ = ruppert(V, S, 25, lambda x: .19); mesh(ax[1], P, T)
    Q = Quadtree((0, 0), 2.); rim = lambda c, s: any(abs(math.hypot(*c)-R) < .75*s for R in (1, 2)); Q.refine(rim, 5); Q.balance()
    for f in Q.leaves:
        c, s = Q.box(f)
        if 1 < math.hypot(*c) < 2: ax[2].add_patch(plt.Rectangle((c[0]-s/2, c[1]-s/2), s, s, fc="#DCEBF5", ec=BLUE, lw=.35))
    I, K = np.meshgrid(1+np.array([0, .03, .07, .13, .2]), np.linspace(0, q, 13), indexing="ij"); V, S = ring(1.2, 1.2*q/12); P, T, _ = ruppert(V, S, 25, lambda x: .24); mesh(ax[3], P, T); trace(ax[3], r(I, K), color=WID, lw=.6)
    for a, t in zip(ax, ("structured", "unstructured", "hierarchical", "hybrid mesh")): a.set_aspect("equal"); a.set_xlim(-.04, 2.04); a.set_ylim(-.04, 2.04); clean(a, t)
    save(fig, "kinds1")

def c1_base():
    fig, ax = plt.subplots(1, 2, figsize=(L*.8, 1.75), layout="constrained"); s = np.linspace(0, 1, 9); I, K = np.meshgrid(s, s, indexing="ij"); trace(ax[0], np.stack([I, K], -1), color="#9BB9D0"); R = lambda a, b: np.stack([(1+a)*np.cos(np.pi/2*b), (1+a)*np.sin(np.pi/2*b)], -1); trace(ax[1], R(I, K), color="#9BB9D0")
    kw = dict(arrowstyle="-|>", lw=1.5, mutation_scale=9, shrinkA=0, shrinkB=0); e = 1/2**.5; c = R(.5, .5); d = 1/8
    ax[0].fill(*np.array([(.5, .5), (.625, .5), (.625, .625), (.5, .625)]).T, color="#F3C99B"); z = np.linspace(0, d, 9); B = np.r_[R(.5+z, .5+0*z), R(.5+d+0*z, .5+z), R(.5+d-z, .5+d+0*z), R(.5+0*z, .5+d-z)]; ax[1].fill(*B.T, color="#F3C99B")
    for a, o, v, colr, t, w in ((ax[0], np.array([.5, .5]), np.array([.26, 0]), WID, r"$(1,0)$", (0, -.09)), (ax[0], np.array([.5, .5]), np.array([0, .26]), GREEN, r"$(0,1)$", (-.15, 0)), (ax[1], c, .36*np.array([e, e]), WID, r"$r_\xi$", (.08, .03)), (ax[1], c, .3*np.pi*.75*np.array([-e, e]), GREEN, r"$r_\eta$", (-.09, .03))): a.annotate("", o+v, o, arrowprops=dict(color=colr, **kw)); a.text(*(o+v+w), t, color=colr, ha="center", va="center", fontsize=8.5)
    for a, t in zip(ax, (r"$(\xi,\eta)$", "$(x,y)$")): a.set_aspect("equal"); a.autoscale_view(); clean(a, t)
    save(fig, "base1")

def c1_air():
    X = profile_grid(128, 64); w = stream(cplx(X)); U = w.copy(); U[:, 1:-1] = 0; u = solve_system(X, U, 0, True); Y, u = np.concatenate([X, X[:1]]), np.concatenate([u, u[:1]]); k = u[0, 0]; fig, a = plt.subplots(figsize=(L*.62, 1.75), layout="constrained"); a.contour(Y[..., 0], Y[..., 1], u, levels=k+np.arange(-12, 13)*.22, colors=BLUE, linewidths=.7, linestyles="-"); a.fill(*Y[:, 0].T, color="#F3C99B", ec=WID, lw=1.2, zorder=3); a.set_aspect("equal"); a.set_xlim(-3.6, 3.6); a.set_ylim(-1.5, 1.8); clean(a); save(fig, "air1")

def conformal_grid(m, n, slack=1.03, rho=6.2):
    z = np.exp(-2j*np.pi*np.arange(m)/m)[:, None]*np.exp(math.log(rho)*np.arange(n+1)/n); W = joukowski(z, slack=slack); return np.stack([W.real, W.imag], -1)
def conformal():
    print("ratio m/n for square cells: %.3f" % (2*np.pi/math.log(6.2)))
    for slack in (1.03, 1.2):
        prv = None
        for m, n in ((32, 9), (64, 18), (128, 37), (256, 74)):
            X = conformal_grid(m, n, slack); w = stream(cplx(X), slack=slack); U = w.copy(); U[:, 1:-1] = 0; e = abs(solve_system(X, U, 0, True)-w).max(); J, a, b, c = metrics(np.concatenate([X[-1:], X, X[:1]])); an = np.degrees(np.arccos(b/np.sqrt(a*c))); q = np.sqrt(J); print("conformal slack %.2f %dx%d error %.2e ratio %s angles %.1f to %.1f, side of the cells %.4f to %.2f, outer radius %.1f" % (slack, m, n, e, "" if prv is None else "%.2f" % (prv/e), an.min(), an.max(), q.min(), q.max(), abs(cplx(X)[:, -1]).max())); prv = e
def c1_conformal():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.6), layout="constrained", width_ratios=(1, 1, 1.35)); s = lambda a, b, n: np.linspace(a, b, n+1); g = lambda x, y, f: (lambda W: np.stack([W.real, W.imag], -1))(f(x[:, None]+1j*y[None]))
    trace(ax[0], g(s(0, .9, 9), s(0, np.pi/2, 16), np.exp)); trace(ax[1], g(s(0, 1, 12), s(0, 1, 12), lambda z: z**2)); X = conformal_grid(56, 14, 1.03, 5.); trace(ax[2], X, True); ax[2].plot(*np.concatenate([X, X[:1]])[:, 0].T, color=WID, lw=1.6)
    for a, t in zip(ax, ("$e^z$", "$z^2$", "Joukowski")): a.set_aspect("equal"); a.autoscale_view(); clean(a, t)
    ax[2].set_xlim(-3.1, 3.1); ax[2].set_ylim(-2, 2.1); save(fig, "conformal1")

if __name__ == "__main__":
    for f in ([globals()[n] for n in sys.argv[1:]] if len(sys.argv) > 1 else [flow, one_dimension, c1_profile, c1_kinds, conformal, c1_conformal, c1_base, c1_air]): f()
