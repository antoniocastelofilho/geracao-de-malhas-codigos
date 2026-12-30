"""Makes the figures and the numbers of the chapter on algebraic meshes."""
import sys
from figures_mapping import *
from algebraic import tfi, tfi3, stretch, find_beta, corners
from blocks import sides, classes, block_mesh
from laplace import laplacian
from mapping import det
from scipy.sparse.linalg import spsolve
COLORS = [BLUE, WID, GREEN, RED, "#7B4EA3", "#8A6D00", "#444444", "#56B4E9", "#CC79A7"]

def quads(X):
    m, n = X.shape[:2]; I = np.arange(m*n).reshape(m, n); return X.reshape(-1, 2), np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4)
def fold_curves(n):
    s = np.linspace(0, 1, n+1); k = np.sin(np.pi*s)**2; return np.c_[s, 1.1*k], np.c_[s, 1+.5*k], np.c_[-.4*k, s], np.c_[1+.4*k, s]
def fold():
    X = tfi(*fold_curves(20)); c = corners(*quads(X)).min(1); print("fold: one block", (c <= 0).sum(), "of", len(c), "smallest sine %.2f" % c.min())
    b, t, e, d = fold_curves(20); Y = []; s = np.linspace(0, 1, 21)[:, None]
    for k in range(3, 10):
        r = lambda p, q: p+s*(q-p); f, g = r(b[k], t[k]), r(b[20-k], t[20-k]); Z = np.concatenate([tfi(b[:k+1], t[:k+1], e, f), tfi(b[k:21-k], t[k:21-k], f, g)[1:], tfi(b[20-k:], t[20-k:], g, d)[1:]]); c = corners(*quads(Z)).min(1); print("  cut at %d: %d inside out, smallest sine %.2f" % (k, (c <= 0).sum(), c.min())); Y.append((c.min(), k, Z))
    return X, max(Y, key=lambda v: v[:2])
def disk_block(k=.45):
    c = 2**-.5; s = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]); V = np.r_[k*s, c*s]; B = [(0, 1, 2, 3)]+[(4+i, 4+(i+1) % 4, (i+1) % 4, i) for i in range(4)]; A = {(4+i, 4+(i+1) % 4): (lambda t, a=np.pi*(1.25+i/2): (math.cos(a+t*np.pi/2), math.sin(a+t*np.pi/2))) for i in range(4)}; return V, B, A
def disk1(n):
    f = lambda i: np.array([(math.cos(a), math.sin(a)) for a in np.pi*(1.25+i/2)+np.linspace(0, np.pi/2, n+1)]); return quads(tfi(f(0), f(2)[::-1], f(3)[::-1], f(1)))
def disk5(n, k=.45): V, B, A = disk_block(k); c = classes(B); m = [0]*3; m[c[0, 1]] = m[c[1, 2]] = n; m[c[0, 4]] = max(2, round(.6*n)); return block_mesh(V, B, m, A)
def poisson(P, Q):
    T = np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]; S = laplacian(P, T)[0].tocsr(); u = np.exp(2*P[:, 0])*np.sin(2*P[:, 1]); b = np.abs(np.hypot(*P.T)-1) < 1e-12; v = u.copy(); v[~b] = spsolve(S[~b][:, ~b].tocsc(), -S[~b][:, b] @ u[b]); g = lambda w: np.linalg.solve(P[T[:, 1:]]-P[T[:, :1]], (w[T[:, 1:]]-w[T[:, :1]])[..., None])[..., 0]; c = P[T].mean(1); G = 2*np.exp(2*c[:, 0])[:, None]*np.c_[np.sin(2*c[:, 1]), np.cos(2*c[:, 1])]; return abs(v-u).max(), np.linalg.norm(g(v)-G, axis=1).max()
def disks():
    for name, f, N in (("one block", disk1, (18, 36, 72)), ("five blocks", disk5, (10, 20, 40))):
        for n in N: P, Q = f(n); s = corners(P, Q); X = P[Q]; an = [np.degrees(np.arctan2(det(X[:, (k+1) % 4]-X[:, k], X[:, k-1]-X[:, k]), ((X[:, (k+1) % 4]-X[:, k])*(X[:, k-1]-X[:, k])).sum(1))) for k in range(4)]; print("disk,", name, len(Q), "cells, smallest sine %.3f, angles %.0f to %.0f, error %.2e, in the gradient %.2f" % (s.min(), np.min(an), np.max(an), *poisson(P, Q)))
    for k in (.35, .4, .45, .5, .55): P, Q = disk5(20, k); print("   k", k, "smallest sine %.3f" % corners(P, Q).min())

def channel_block(R=.5, k=1.):
    """Cylinder of radius R in a channel: four blocks around it and eight rectangles."""
    x, y = (-2.2, -k, k, 3.4), (-1.7, -k, k, 1.7); V = [(a, b) for b in y for a in x]; g = lambda i, j: 4*j+i; B = [(g(i, j), g(i+1, j), g(i+1, j+1), g(i, j+1)) for j in range(3) for i in range(3) if (i, j) != (1, 1)]; c = R*2**-.5; V += [(-c, -c), (c, -c), (c, c), (-c, c)]; q = [g(1, 1), g(2, 1), g(2, 2), g(1, 2)]; A = {}
    for i in range(4): B.append((q[i], q[(i+1) % 4], 16+(i+1) % 4, 16+i)); A[16+i, 16+(i+1) % 4] = (lambda t, a=np.pi*(1.25+i/2): (R*math.cos(a+t*np.pi/2), R*math.sin(a+t*np.pi/2)))
    return np.array(V, float), B, A
def channel():
    V, B, A = channel_block(); c = classes(B); K = len(set(c.values())); n = [0]*K
    for (a, b), k in c.items(): l = np.linalg.norm(V[a]-V[b]); n[k] = max(n[k], round(l/.2)) if max(a, b) < 16 else (12 if abs(a-b) > 3 and min(a, b) < 16 else n[k])
    P, Q = block_mesh(V, B, n, A); s = corners(P, Q); from collections import Counter; L_ = Counter(frozenset((q[k-1], q[k])) for q in Q.tolist() for k in range(4)); g = Counter(v for e in L_ for v in e); bd = {v for e, m in L_.items() if m == 1 for v in e}; print("channel:", len(B), "blocks,", K, "classes, divisions", n, len(P), "nodes", len(Q), "cells, smallest sine %.3f, extraordinary" % s.min(), Counter(d for v, d in g.items() if v not in bd), "boundary", Counter(d for v, d in g.items() if v in bd)); return V, B, A, c, P, Q

def c3_tfi():
    f = lambda t: t; s = np.linspace(0, 1, 13); z = np.linspace(0, 1, 11); b = np.c_[s, .22*np.sin(np.pi*s)]; t = np.c_[s*1.1-.05, 1+.18*np.sin(2*np.pi*s)]; e = np.c_[-.05*z-.16*np.sin(np.pi*z), z]; d = np.c_[1+.05*z+.12*np.sin(np.pi*z), z]; X = tfi(b, t, e, d); x, y = s[:, None, None], z[None, :, None]; Px = (1-x)*e+x*d; Py = (1-y)*b[:, None]+y*t[:, None]; C = Px+Py-X
    fig, ax = plt.subplots(1, 4, figsize=(L, 1.45), layout="constrained")
    for a, Y, n in zip(ax, (Px, Py, C, X), (r"$P_\xi$", r"$P_\eta$", r"$P_\xi P_\eta$", "the sum, minus the product")):
        trace(a, Y)
        for q in (b, t, e, d): a.plot(*q.T, color=WID, lw=1.3)
        a.set_aspect("equal"); clean(a, n)
    save(fig, "tfi3")
def c3_fold():
    X, (_, k, Y) = fold(); fig, ax = plt.subplots(1, 2, figsize=(L*.82, 1.75), layout="constrained")
    for a, Z, n in ((ax[0], X, "one block"), (ax[1], Y, "three blocks")):
        P, Q = quads(Z); m = corners(P, Q).min(1) <= 0; a.add_collection(PolyCollection(P[Q[m]], fc="#E8604C", ec=RED, lw=1.1, zorder=3)); trace(a, Z)
        if n[0] == "t": a.plot(*Z[k].T, color=WID, lw=1.4); a.plot(*Z[20-k].T, color=WID, lw=1.4)
        a.set_aspect("equal"); a.autoscale_view(); clean(a, n)
    save(fig, "fold3")
def c3_disk():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.65), layout="constrained")
    for a, (P, Q), n in ((ax[0], disk1(14), "one block"), (ax[1], disk5(8), "five blocks")):
        mesh(a, P, Q.tolist()); a.set_aspect("equal"); a.autoscale_view(); clean(a, n)
    V, B, A = disk_block(); draw_blocks(ax[2], V, B, A); clean(ax[2], "the three classes"); save(fig, "disk3")
def draw_blocks(a, V, B, A):
    c = classes(B)
    for (p, q), k in c.items(): t = np.linspace(0, 1, 30); X = np.array([A[p, q](x) if (p, q) in A else A[q, p](1-x) if (q, p) in A else V[p]+x*(V[q]-V[p]) for x in t]); a.plot(*X.T, color=COLORS[k % len(COLORS)], lw=1.8)
    a.plot(*V.T, "o", color="k", ms=2.6, zorder=4); a.set_aspect("equal"); a.autoscale_view()
def c3_channel():
    V, B, A, c, P, Q = channel(); fig, ax = plt.subplots(1, 2, figsize=(L, 1.6), layout="constrained"); draw_blocks(ax[0], V, B, A); clean(ax[0], "twelve blocks"); mesh(ax[1], P, Q.tolist(), lw=.3); ax[1].set_aspect("equal"); ax[1].autoscale_view(); clean(ax[1], "the mesh"); save(fig, "channel3")
def stretching(): b = find_beta(24, .003); s = stretch(24, b); r = np.diff(s); print("beta %.4f" % b, "steps", r[:3], "last %.4f" % r[-1], "largest ratio %.3f" % (r[1:]/r[:-1]).max())

if __name__ == "__main__":
    for f in ([globals()[n] for n in sys.argv[1:]] if len(sys.argv) > 1 else [stretching, disks, c3_tfi, c3_fold, c3_disk, c3_channel]): f()
