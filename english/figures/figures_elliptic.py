"""Makes the figures and the numbers of the chapter on differential equations."""
import sys
from figures_algebraic import *
from elliptic import rings, winslow

def axes(Q, p, q):
    """Controls given in the direction of i (p) and of j (q), as functions of the vertex, put in the order of
    the rings of a grid with n + 1 consecutive columns."""
    A, _ = rings(Q); a, b = A[:, 1]-A[:, 0], A[:, 3]-A[:, 0]; c = A[:, 0]; f = lambda d: np.where(abs(d) == 1, np.sign(d)*q(c), np.sign(d)*p(c)); return f(a), f(b)
def energy(X, Q):
    """Integrals of |grad xi|^2 and |grad eta|^2 on a grid (m x n) of cells, by cell, at the center."""
    Z = X[Q]; a = (Z[:, 1]+Z[:, 2]-Z[:, 0]-Z[:, 3])/2; b = (Z[:, 2]+Z[:, 3]-Z[:, 0]-Z[:, 1])/2; J = det(a, b); return ((b*b).sum(1)/J).sum(), ((a*a).sum(1)/J).sum()
def jacobi(X, Q, tol=1e-8):
    X = X.copy(); A, _ = rings(Q); from elliptic import system; k = 0; e = np.ptp(X, axis=0).max()
    while True:
        W = system(X, A, 0, 0); new = -(W[:, 1:, None]*X[A[:, 1:]]).sum(1)/W[:, :1]; d = abs(new-X[A[:, 0]]).max(); X[A[:, 0]] = new; k += 1
        if d < tol*e or k > 30000: return X, k
def length(X, Q):
    """Solves r_xixi + r_etaeta = 0, each vertex at the average of its four neighbors."""
    from scipy.sparse import coo_matrix; A, _ = rings(Q); X = X.copy(); v = A[:, 0]; W = coo_matrix((np.ones(4*len(v)), (np.repeat(np.arange(len(v)), 4), A[:, [1, 3, 5, 7]].ravel())), (len(v), len(X))).tocsr(); from scipy.sparse import identity; b = np.setdiff1d(np.arange(len(X)), v); X[v] = spsolve((4*identity(len(v))-W[:, v]).tocsc(), W[:, b]@X[b]); return X
def compare():
    G = {}
    for n in (10, 20, 40, 80):
        X, Q = quads(tfi(*fold_curves(n))); Y, k = winslow(X, Q); C = length(X, Q); kj = jacobi(X, Q)[1] if n <= 40 else 0
        for name, Z in (("transfinite", X), ("length", C), ("Winslow", Y)): s = corners(Z, Q).min(1); print(n, name, "inverted", (s <= 0).sum(), "of", len(s), "smallest sine %.3f" % s.min(), "" if (s <= 0).any() else "energies n/m adjusted %.3f %.3f root %.3f" % (*energy(Z, Q), math.sqrt(np.prod(energy(Z, Q)))))
        print("   rounds: system %d, point by point %d" % (k, kj)); G[n] = X, C, Y, Q
    return G
def region(m=160): b, t, e, d = fold_curves(m); return b, t, e, d
def conformal4(h=.03, m=160):
    """Solves the two mixed problems in the region, by finite elements."""
    b, t, e, d = region(m); C = np.concatenate([b[:-1], d[:-1], t[::-1][:-1], e[::-1][:-1]]); side = np.repeat(np.arange(4), m); V = [tuple(map(float, x)) for x in C]; P, T, _ = ruppert(V, [(i, (i+1) % len(V)) for i in range(len(V))], 25, lambda x: h); T = np.array(T); u, i = np.unique(T, return_inverse=True); P = np.array(P)[u]; T = i.reshape(-1, 3); S = laplacian(P, T)[0].tocsr()
    from collections import Counter; L_ = Counter(frozenset(x) for z in T.tolist() for x in ((z[0], z[1]), (z[1], z[2]), (z[2], z[0]))); bd = np.array(sorted({v for x, c in L_.items() if c == 1 for v in x})); from scipy.spatial import cKDTree
    thin = [np.stack([np.interp(np.linspace(0, m, 40*m+1), np.arange(m+1), c[:, k]) for k in (0, 1)], 1) for c in (b, d, t, e)]; dist = [cKDTree(c).query(P[bd])[0] < 1e-9 for c in thin]; R = []
    for zero, um in ((3, 1), (0, 2)):
        x = np.zeros(len(P)); z, w = bd[dist[zero]], bd[dist[um]]; x[w] = 1; f = np.union1d(z, w); l = np.setdiff1d(np.arange(len(P)), f); x[l] = spsolve(S[l][:, l].tocsc(), -S[l][:, f]@x[f]); R.append((x, x@(S@x)))
    return P, T, *R
def modulus():
    for h in (.06, .03, .015): P, T, (x, A), (y, B) = conformal4(h); print("h %.3f, %d triangles: |grad xi|^2 %.5f, |grad eta|^2 %.5f, modulus between %.4f and %.4f" % (h, len(T), A, B, 1/B, A), flush=True)

def c4_compare():
    G = compare()[20]; fig, ax = plt.subplots(1, 3, figsize=(L, 1.65), layout="constrained")
    for a, Z, n in zip(ax, G[:3], ("transfinite", r"$\Delta x=\Delta y=0$ in the square", "Winslow")):
        m = corners(Z, G[3]).min(1) <= 0; a.add_collection(PolyCollection(Z[G[3][m]], fc="#E8604C", ec=RED, lw=1.1, zorder=3)); trace(a, Z.reshape(21, 21, 2)); a.set_aspect("equal"); a.autoscale_view(); clean(a, n)
    save(fig, "compare4")
def c4_temperature():
    P, T, (x, A), (y, B) = conformal4(.03); fig, ax = plt.subplots(1, 3, figsize=(L, 1.65), layout="constrained"); b, t, e, d = region(); m = 1/A; nx = 28; ny = max(2, round(nx*A)); print("modulus %.3f, lines %d x %d" % (A, nx, ny))
    for a, (u, colr, k, n) in zip(ax[:2], ((x, WID, nx, r"$\xi$: from left to right"), (y, BLUE, ny, r"$\eta$: from bottom to top"))): a.tricontour(P[:, 0], P[:, 1], T, u, levels=np.arange(1, k)/k, colors=colr, linewidths=.6); clean(a, n)
    ax[2].tricontour(P[:, 0], P[:, 1], T, x, levels=np.arange(1, nx)/nx, colors=WID, linewidths=.6); ax[2].tricontour(P[:, 0], P[:, 1], T, y, levels=np.arange(1, ny)/ny, colors=BLUE, linewidths=.6); clean(ax[2], "the two: conformal")
    for a in ax:
        for c in (b, t, e, d): a.plot(*c.T, color="k", lw=.9)
        a.set_aspect("equal")
    save(fig, "heat4")
def c4_control():
    n = 20; X, Q = quads(tfi(*fold_curves(n))); fig, ax = plt.subplots(1, 3, figsize=(L, 1.65), layout="constrained")
    for a, c, t in zip(ax, (0, -2.5, 2.5), ("without control", "near the bottom", "near the top")):
        p, q = axes(Q, lambda v: 0*v, lambda v: 0*v+c/n); Y, k = winslow(X, Q, p, q); s = corners(Y, Q).min(); Z = Y.reshape(n+1, n+1, 2); g = np.linalg.norm(Z[n//2, 1]-Z[n//2, 0]), np.linalg.norm(Z[n//2, -1]-Z[n//2, -2]); print("control", c, "turns", k, "smallest sine %.3f, step in the middle: bottom %.4f top %.4f" % (s, *g)); trace(a, Z); a.set_aspect("equal"); a.autoscale_view(); clean(a, t)
    save(fig, "control4")
def c4_blocks():
    V, B, A, c, P, Q = channel(); Y, k = winslow(P, Q); s = lambda Z: corners(Z, Q).min(); print("channel: rounds", k, "smallest sine before %.3f after %.3f" % (s(P), s(Y)))
    fig, ax = plt.subplots(1, 2, figsize=(L, 1.65), layout="constrained")
    for a, Z, t in zip(ax, (P, Y), ("algebraic blocks", "after the elliptic method")): mesh(a, Z, Q.tolist(), lw=.35); a.set_aspect("equal"); a.autoscale_view(); clean(a, t)
    save(fig, "blocks4")
def profile4():
    """Very cambered profile, with concave lower side, and O-grid."""
    m, n = 96, 24; z = np.exp(-2j*np.pi*np.arange(m)/m); ctr = -.08+.45j; W = joukowski(z, ctr, 1.04); C = .15j+5*z
    I = np.arange(m*(n+1)).reshape(m, n+1); I2 = np.concatenate([I, I[:1]]); Q = np.stack([I2[:-1, :-1], I2[1:, :-1], I2[1:, 1:], I2[:-1, 1:]], -1).reshape(-1, 4); s = np.linspace(0, 1, n+1); R = {}
    for name, f in (("segments", s), ("closer together", np.expm1(3*s)/np.expm1(3))): G = W[:, None]*(1-f)+C[:, None]*f; X = np.stack([G.real, G.imag], -1).reshape(-1, 2); c = corners(X, Q).min(1); print("profile", name, "inverted", (c <= 0).sum(), "of", len(c), "smallest sine %.3f" % c.min()); R[name] = X
    for c in (0, -2, -3.5):
        A, E = rings(Q); d1, d3 = A[:, 1]-A[:, 0], A[:, 3]-A[:, 0]; g = lambda d: np.where(abs(d) == 1, np.sign(d)*c/n, 0); Y, k = winslow(R["closer together"], Q, g(d1), g(d3)); t = corners(Y, Q).min(1); H = Y.reshape(m, n+1, 2); print("   Winslow, control", c, "turns", k, "inverted", (t <= 0).sum(), "smallest sine %.3f" % t.min(), "first step %.4f to %.4f" % (np.linalg.norm(H[:, 1]-H[:, 0], axis=1).min(), np.linalg.norm(H[:, 1]-H[:, 0], axis=1).max())); R[c] = Y
    return R, Q, m, n
def c4_profile():
    R, Q, m, n = profile4(); fig, ax = plt.subplots(1, 3, figsize=(L, 1.6), layout="constrained")
    for a, k, t in zip(ax, ("closer together", 0, -3.5), ("segments", "Winslow", "with control")):
        X = R[k]; w = corners(X, Q).min(1) <= 0; a.add_collection(PolyCollection(X[Q[w]], fc="#E8604C", ec=RED, lw=.9, zorder=3)); H = X.reshape(m, n+1, 2); trace(a, H, True, lw=.35); a.plot(*np.concatenate([H, H[:1]])[:, 0].T, color=WID, lw=1.3, zorder=4); a.set_aspect("equal"); a.set_xlim(-2.8, 2.8); a.set_ylim(-1.7, 2.7); clean(a, t)
    save(fig, "profile4")

if __name__ == "__main__":
    for f in ([globals()[n] for n in sys.argv[1:]] if len(sys.argv) > 1 else [c4_compare, modulus, c4_temperature, c4_control, c4_blocks, c4_profile]): f()
