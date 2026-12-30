"""Makes the figures and the numbers of the chapter on overset meshes."""
import sys, time
from figures_mapping import *
from chimera import *

def background(a, b, h): x = np.linspace(-a, a, round(2*a/h)+1); y = np.linspace(-b, b, round(2*b/h)+1); return np.stack(np.meshgrid(x, y, indexing="ij"), -1)
def disk(c, r0, m): t = 2*np.pi*np.arange(m)/m; return np.array(c)+r0*np.stack([np.cos(t), np.sin(t)], -1)
def boat(a, b, dl, h):
    """Ellipse with the points closer together at the tips, so that the outer rim of the shell has edges of
    length h."""
    t = np.linspace(0, 2*np.pi, 20001); v = np.sqrt((a*np.sin(t))**2+(b*np.cos(t))**2); w = v+dl*a*b/v**2; s = np.r_[0, np.cumsum((w[1:]+w[:-1])/2*np.diff(t))]; m = 4*math.ceil(s[-1]/h/4); z = np.interp(s[-1]*np.arange(m)/m, s, t); return np.stack([a*np.cos(z), b*np.sin(z)], -1)
def rotate(X, ang, c): R = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]]); return X@R+np.array(c)

def case(n, style, r0=.3, c=(.1, .05)):
    h = 2/n; D = h*2**.5; dl = 2*D if style == "thin" else .5; cutoff = dl-1.05*D if style == "rim" else None; k = math.ceil(dl/h); m = math.ceil(2*np.pi*(r0+dl)/h); return Chimera(background(1, 1, h), [shell(disk(c, r0, m), np.linspace(0, dl, k+1))], D, cutoff), (r0, dl, dl/k, D if cutoff is None else cutoff)
def order():
    ex = lambda P: np.exp(P.sum(-1))
    for style in ("wide", "thin", "rim"):
        prv = None
        for n in (16, 32, 64, 128, 256):
            t = time.perf_counter(); C, _ = case(n, style); t1 = time.perf_counter()-t; t = time.perf_counter(); U = C.solve_system(ex(C.P), 2*ex(C.P)); t2 = time.perf_counter()-t; e = abs(U-ex(C.P))[C.state != 0].max(); s = C.state; print(style, n, "active %d receptors %d off %d error %.2e ratio %s assembly %.2f solution %.2f" % ((s == 1).sum(), (s < 0).sum(), (s == 0).sum(), e, "" if prv is None else "%.1f" % (prv/e), t1, t2)); prv = e
def schwarz():
    """Reduction factor per cycle, solving one mesh at a time, and the bound of the theorem."""
    for style in ("wide", "thin", "rim"):
        for n in (32, 64, 128):
            C, (r0, dl, dr, b) = case(n, style); A, _ = C.system(); e = C.state; A = (A-diags((e != 1).astype(float))).tocsr(); N = C.ini[1]; AF, AG = splu(A[:N, :N].tocsc()), splu(A[N:, N:].tocsc()); u = np.ones(N); v = [1]
            for _ in range(8): g = AG.solve(-(A[N:, :N]@u)); u = AF.solve(-(A[:N, N:]@g)); v.append(abs(u).max())
            r1 = r0+dl; print("schwarz", style, n, "factor %.3f bound %.3f" % (v[-1]/v[-2], 1-r0/r1*(dl-b-dr)/dl))
def balance_sheet():
    """A disk at 1 and the contour at 0: what leaves the disk and what reaches the contour."""
    for style in ("wide", "rim"):
        for n in (16, 32, 64, 128, 256):
            C, _ = case(n, style); N = C.ini[1]; U = (np.arange(len(C.P)) >= N)*1.; u = C.solve_system(U); q = []
            for g, X in enumerate(C.X):
                M, a = matrix(X, g > 0); s = C.state[C.ini[g]:C.ini[g+1]]; w = u[C.ini[g]:C.ini[g+1]].copy(); I, J = M.nonzero(); V = np.asarray(M[I, J]).ravel(); z = (s[I] == 1) & (s[J] == 2); q.append((V[z]*(w[J[z]]-w[I[z]])).sum())
            print("balance_sheet", style, n, "out %.4f in %.4f difference %.2e" % (q[1], -q[0], abs(q[1]+q[0])))
def moving():
    """Heat with a disk that moves and turns; known solution."""
    ex = lambda P, t: np.sin(1.3*P[:, 0]+t)*np.exp(.5*P[:, 1]); fo = lambda P, t: np.cos(1.3*P[:, 0]+t)*np.exp(.5*P[:, 1])+1.44*ex(P, t); prv = None
    for n, K in ((16, 5), (32, 20), (64, 80), (128, 320)):
        h = 2/n; D = h*2**.5; dl = 2.2*D; m = math.ceil(2*np.pi*(.2+dl)/h); Y = shell(disk((0, 0), .2, m), np.linspace(0, dl, math.ceil(dl/h)+1)); tau = .5/K; S = lambda t: Chimera(background(1, 1, h), [rotate(Y, 2*t, (-.3+1.2*t, .1*np.sin(3*t)))], D); A = S(0); u = ex(A.P, 0); o = np.ones(len(u)); u[A.state == 0] = o[A.state == 0] = np.nan; mu = 0; ta = tb = 0
        for q in range(1, K+1): t = q*tau; w = time.perf_counter(); B = S(t); ta += time.perf_counter()-w; mu += (A.state != B.state).sum(); w = time.perf_counter(); u = step(A, u, B, tau, fo(B.P, t), ex(B.P, t)); tb += time.perf_counter()-w; o = step(A, o, B, tau, 0, np.ones(len(o))); A = B
        z = B.state != 0; e = abs(u-ex(B.P, .5))[z].max(); print("moving", n, K, "nodes %d error %.2e ratio %s constant %.0e change %.1f per step; assembly %.4f, solution %.4f s" % (len(u), e, "" if prv is None else "%.1f" % (prv/e), abs(o-1)[z].max(), mu/K, ta/K, tb/K)); prv = e

A0, B0, H = .42, .12, .05
def two(s, h=H):
    """Two boats that cross: s from -1 to 1."""
    D = h*2**.5; dl = 4.2*D; Y = shell(boat(A0, B0, dl, h), np.linspace(0, dl, math.ceil(dl/h)+1)); return Chimera(background(1.6, 1, h), [rotate(Y, 0, (.75*s, .28)), rotate(Y, np.pi, (-.75*s, -.28))], D)
def water(C, V):
    """Stream function of inviscid water, still far away, with bodies that move with velocities V and zero
    circulation."""
    n = len(C.P); U = np.zeros((n, 1+len(V)))
    for g, v in enumerate(V): z = np.arange(C.ini[g+1], C.ini[g+2]); U[z, 0] = v[0]*C.P[z, 1]-v[1]*C.P[z, 0]; U[z, g+1] = 1
    u = C.solve_system(U); q = np.zeros((len(V), u.shape[1]))
    for g in range(1, len(C.X)):
        M, _ = matrix(C.X[g], True); z = slice(C.ini[g], C.ini[g+1]); s = C.state[z]; I, J = M.nonzero(); W = np.asarray(M[I, J]).ravel(); k = (s[I] == 1) & (s[J] == 2); q[g-1] = (W[k, None]*(u[z][J[k]]-u[z][I[k]])).sum(0)
    return u@np.r_[1, np.linalg.solve(q[:, 1:], -q[:, 0])]
def boats():
    prv = None
    for s in np.linspace(-1, 1, 81):
        C = two(s); assert len(C.orphans) == 0
        if prv is not None: mu.append((C.state != prv).sum())
        else: mu = []
        prv = C.state
    x = C.state; P = two(0); print("boats: nodes %d, at s=0 active %d receptors %d off %d; change per step from %d to %d" % (len(x), (P.state == 1).sum(), (P.state < 0).sum(), (P.state == 0).sum(), min(mu), max(mu)))
    # where the cover starts to fail when the slack decreases
    D = H*2**.5; dl = 4.2*D; Y = shell(boat(A0, B0, dl, H), np.linspace(0, dl, math.ceil(dl/H)+1))
    for slack in (6, 5, 4, 3.5, 3, 2.5, 2, 1.5, 1, .5): print("slack %.1f D: in the worst of 21 cases, orphans %d" % (slack, max(len(Chimera(background(1.6, 1, H), [rotate(Y, 0, (d, B0+slack*D/2)), rotate(Y, np.pi, (-d, -B0-slack*D/2))], D).orphans) for d in np.linspace(-.2, .2, 21))))
    for f in (1, 1.5, 1.8, 2, 2.2): dl = f*D; Y = shell(boat(A0, B0, dl, H), np.linspace(0, dl, max(2, math.ceil(dl/H)+1))); print("one body, thickness %.1f D: orphans %d" % (f, max(len(Chimera(background(1.6, 1, H), [rotate(Y, a, (.01*a, .02*a))], D).orphans) for a in np.linspace(0, 1.5, 21))))

def cells(C, g):
    """Cells of the mesh g with the four corners in use."""
    X = C.X[g]; m, n = X.shape[:2]; i, j = np.meshgrid(np.arange(m if g else m-1), np.arange(n-1), indexing="ij"); I = (i+1) % m; k = np.stack([i*n+j, I*n+j, I*n+j+1, i*n+j+1], -1).reshape(-1, 4)+C.ini[g]; return k[(C.state[k] != 0).all(1)]
def draw(a, C, lw=.35, colrs=(BLUE, WID, GREEN), body="#F3C99B"):
    for g in range(len(C.X)): a.add_collection(PolyCollection(C.P[cells(C, g)], fc="none", ec=colrs[g], lw=lw))
    for g in range(1, len(C.X)): a.fill(*C.X[g][:, 0].T, fc=body if g == 1 else "#CFE6DB", ec=colrs[g], lw=.9, zorder=3)
    a.set_aspect("equal")
def c17_idea():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.55), layout="constrained"); h = .1; D = h*2**.5; dl = 2.2*D; Y = rotate(shell(boat(.5, .15, dl, h), np.linspace(0, dl, 5)), .35, (.03, .02)); X0 = background(1.2, .9, h); C = Chimera(X0, [Y], D); assert len(C.orphans) == 0; trace(ax[0], X0); trace(ax[1], Y, True, color=WID); ax[1].fill(*Y[:, 0].T, fc="#F3C99B", ec=WID, lw=.9); draw(ax[2], C); r = C.P[C.rec]; k = C.rec < C.ini[1]; ax[2].plot(*r[k].T, "s", color=BLUE, ms=2, zorder=4); ax[2].plot(*r[~k].T, "o", color=RED, ms=1.8, zorder=4)
    for a, t in zip(ax, ("the background", "the shell", "the two, assembled")): a.set_aspect("equal"); a.set_xlim(-1.23, 1.23); a.set_ylim(-.93, .93); clean(a, t)
    save(fig, "idea17")
def c17_states():
    fig, a = plt.subplots(figsize=(L*.62, 2.3), layout="constrained"); h = .1; D = h*2**.5; dl = .4; m = 40; C = Chimera(background(1, 1, h), [shell(disk((0, 0), .35, m), np.linspace(0, dl, 5))], D); draw(a, C, .4); e = C.state; N = C.ini[1]; f = np.arange(len(e)) < N
    a.plot(*C.P[f & (e == 1)].T, "o", color=BLUE, ms=2, zorder=4); a.plot(*C.P[f & (e < 0)].T, "s", color=BLUE, mfc="w", ms=4.2, mew=1, zorder=5); a.plot(*C.P[~f & (e < 0)].T, "o", color=WID, mfc="w", ms=4.2, mew=1, zorder=5); a.plot(*C.P[f & (e == 0)].T, "x", color=GRAY, ms=3, mew=.7, zorder=4)
    for i in (np.argmin(np.hypot(*(C.P[C.rec]-(.4, .2)).T)+9*(C.rec >= N)), np.argmin(np.hypot(*(C.P[C.rec]-(.62, .45)).T)+9*(C.rec < N))):
        p = C.P[C.rec[i]]
        for q in C.P[C.donate[i]]: a.plot(*zip(p, q), color=RED, lw=1.1, zorder=6); a.plot(*q, "o", color=RED, ms=3, zorder=7)
    a.set_xlim(.05, 1.02); a.set_ylim(-.02, .82); clean(a); save(fig, "states17")
def c17_line():
    """Alternating method on the line: u'' = 0, u(0) = 0, u(1) = 1."""
    fig, ax = plt.subplots(1, 2, figsize=(L, 1.7), layout="constrained")
    for a, (p, q), t in zip(ax, ((.35, .65), (.47, .53)), ("wide overlap", "narrow overlap")):
        a.axvspan(p, q, color="#EEF1F4"); v = 0
        for k in range(4): a.plot([0, q], [0, v], color=WID, lw=1.1, alpha=1-.2*(3-k)); w = v*p/q; a.plot([p, 1], [w, 1], color=BLUE, lw=1.1, alpha=1-.2*(3-k)); v = w+(1-w)*(q-p)/(1-p)
        a.plot([0, 1], [0, 1], color="k", lw=.7, ls=":"); a.set_xticks([0, p, q, 1], ["0", "$a$", "$b$", "1"]); a.set_yticks([0, 1]); a.set_title(t, pad=4); a.spines[["top", "right"]].set_visible(False); a.set_xlim(0, 1); a.set_ylim(-.03, 1.03)
    save(fig, "line17")
def c17_boats():
    fig, ax = plt.subplots(3, 2, figsize=(L, 4.9), layout="constrained")
    for r, s in zip(ax, (-.9, 0, .9)):
        C = two(s); assert len(C.orphans) == 0; draw(r[0], C, .3); C = two(s, .025); u = water(C, [(1, 0), (-1, 0)]); niv = np.linspace(-.2, .2, 25)+.004
        for g in range(3):
            X = C.X[g]; w = u[C.ini[g]:C.ini[g+1]].reshape(X.shape[:2]).copy(); d = np.stack([np.linalg.norm(X-c.mean(0), axis=-1) for c in (C.X[1][:, 0], C.X[2][:, 0])]); w[C.state[C.ini[g]:C.ini[g+1]].reshape(w.shape) == 0] = np.nan
            if g: X, w = np.concatenate([X, X[:1]]), np.concatenate([w, w[:1]])
            r[1].contour(X[..., 0], X[..., 1], np.ma.masked_invalid(w), levels=niv, colors=BLUE, linewidths=.55, linestyles="-")
        for g, (fc, ec, v) in enumerate((("#F3C99B", WID, 1), ("#CFE6DB", GREEN, -1)), 1): Y = C.X[g][:, 0]; r[1].fill(*Y.T, fc=fc, ec=ec, lw=.9, zorder=3); c = Y.mean(0); r[1].annotate("", c+(.22*v, 0), c-(.22*v, 0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1, mutation_scale=8), zorder=4)
        for a in r: a.set_aspect("equal"); a.set_xlim(-1.62, 1.62); a.set_ylim(-1.02, 1.02); clean(a); a.add_patch(plt.Rectangle((-1.6, -1), 3.2, 2, fc="none", ec=GRAY, lw=.6))
    save(fig, "boats17")

if __name__ == "__main__":
    for f in ([globals()[n] for n in sys.argv[1:]] if len(sys.argv) > 1 else [order, schwarz, balance_sheet, moving, boats, c17_idea, c17_states, c17_line, c17_boats]): f()
