"""Gera as figuras e os números do capítulo de nuvens de pontos."""
from figuras_implicita import *
from normais import normais
from rbf import rbf
from mqm import mqm
from poisson import poisson
from crosta import crosta
from cocone import voronoi, polos, candidatos, cocone
from sinais import sinais
from scipy.spatial import cKDTree

def grad(f, x, d=1e-5): return np.stack([(f(x+e)-f(x-e))/(2*d) for e in d*np.eye(3)], 1)
def projeta(f, x, k=12):
    for _ in range(k): g = grad(f, x); x = x-(f(x)/np.maximum((g*g).sum(1), 1e-9))[:, None]*g
    return x
def distancia_sup(f, x): return np.linalg.norm(projeta(f, x)-x, axis=1)
def nuvem(n, ruido=0, semente=0):
    """n pontos sobre a biela, com densidade quase uniforme, normais exatas e ruído."""
    g = np.random.default_rng(semente); a, h, N = grade_caixa(60); V, S = grade(a, h, N); P, T = corta(V, S, biela(V)); X = P[T]; ar = np.linalg.norm(np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]), axis=1); c = g.choice(len(T), 12*n, p=ar/ar.sum()); u = np.sort(g.random((12*n, 2)), 1); w = np.c_[u[:, 0], u[:, 1]-u[:, 0], 1-u[:, 1]]; Y = projeta(biela, np.einsum("ij,ijk->ik", w, X[c]))
    ok, r = [], .72*math.sqrt(ar.sum()/2/n); arv = cKDTree(Y); vivo = np.ones(len(Y), bool)
    for i in range(len(Y)):                                # descarta pontos próximos demais
        if vivo[i]: ok.append(i); vivo[arv.query_ball_point(Y[i], r)] = False
    X = Y[ok[:n]]; Nx = grad(biela, X); Nx /= np.linalg.norm(Nx, axis=1)[:, None]; return X+ruido*g.normal(size=X.shape), Nx
def superficie(f, N=60, fora=None):
    a, h, M = grade_caixa(N); V, S = grade(a, h, M); F = f(V); F = np.where(np.isnan(F), np.sign(biela(V))*1. if fora is None else fora, F); return corta(V, S, F)

def compara():
    for ruido, k, rho, hm in ((0, 12, 0, .12), (.01, 24, .05, .16)):
        X, Nx = nuvem(2500, ruido); d = cKDTree(X).query(X, 2)[0][:, 1]; t = time.time(); N = normais(X, k); c = (N*Nx).sum(1); print("pontos", len(X), "ruído", ruido, "espaçamento %.3f" % d.mean(), "normais certas %.2f%%" % (100*np.mean(c > 0)), "erro angular médio %.1f máx %.1f" % (np.degrees(np.arccos(np.clip(c, -1, 1))).mean(), np.degrees(np.arccos(np.clip(c, -1, 1))).max()), "%.1f s" % (time.time()-t), flush=True)
        for nome, g in (("RBF", lambda: rbf(X, N, .02, rho)), ("MQM", lambda: mqm(X, N, hm)), ("Poisson", lambda: poisson(X, N, np.array((-1.85, -1.75, -1.75)), 3.5, 128))):
            t = time.time(); f = g(); t1 = time.time()-t; t = time.time(); P, T = superficie(f); e = distancia_sup(biela, P); print("  %-8s triângulos %d chi %d eqm %.4f máx %.4f ajuste %.1f s avaliação %.1f s" % (nome, len(T), euler(T), np.sqrt((e**2).mean()), e.max(), t1, time.time()-t), flush=True); np.savez(f"../saida/c11_{nome}_{ruido}.npz", P=P, T=T, X=X)

def erro_h():
    for ruido, k in ((0, 12), (.01, 24)):
        X, Nx = nuvem(2500, ruido); N = normais(X, k)
        for h in (.08, .1, .12, .16, .2, .24, .3):
            P, T = superficie(mqm(X, N, h), 48); e = distancia_sup(biela, P); print("h", h, "ruído", ruido, "eqm %.4f máx %.4f chi %d" % (np.sqrt((e**2).mean()), e.max(), euler(T)), flush=True)

def c11_nuvem():
    fig = plt.figure(figsize=(L, 2.3)); dados = {n: np.load(f"../saida/c11_{n}_0.01.npz") for n in ("RBF", "MQM", "Poisson")}; X = dados["RBF"]["X"]; lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3)))
    for k, t in enumerate(("2500 pontos com ruído", "RBF", "mínimos quadrados móveis", "Poisson")):
        a = fig.add_axes([.5*(k % 2), .5*(1-k//2)-.28, .5, 1.06], projection="3d")
        if k == 0:
            v = X[X[:, 2] > -.02]; a.scatter(*v.T, s=.5, color=AZUL, lw=0, depthshade=False); a.set_xlim(lim[0][0], lim[1][0]); a.set_ylim(lim[0][1], lim[1][1]); a.set_zlim(lim[0][2], lim[1][2]); a.set_box_aspect(lim[1]-lim[0], zoom=1.12); a.axis("off"); a.view_init(55, -80)
        else: D = dados[("RBF", "MQM", "Poisson")[k-1]]; pinta(a, D["P"], D["T"], lw=0, ec="none", limites=lim, elev=55, azim=-80, zoom=1.12)
        fig.text(.5*(k % 2)+.36, .90-.5*(k//2), t, ha="center", fontsize=9); a.patch.set_alpha(0)
    fig.savefig(SAIDA/"reconstrucoes.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, .12], [L, 2.42]]), pad_inches=0); plt.close(fig)

def c11_shepard():
    x = np.array([0, 1, 2.2, 3, 4.1, 5]); y = np.array([.3, 1, .5, 1.4, 1.1, .2]); t = np.linspace(-.3, 5.3, 1401)[:, None]; r = np.abs(t-x)+1e-9; s = (y/r**2).sum(1)/(1/r**2).sum(1); f = lambda r: r**3
    A = np.block([[f(np.abs(x[:, None]-x)), np.c_[np.ones(6), x]], [np.c_[np.ones(6), x].T, np.zeros((2, 2))]]); c = np.linalg.solve(A, np.r_[y, 0, 0]); q = f(np.abs(t-x))@c[:6]+c[6]+t[:, 0]*c[7]
    fig, a = plt.subplots(figsize=(L*.62, 1.5), layout="constrained"); a.plot(t, s, color=LAR, lw=1.2, ls="--"); a.plot(t, q, color=AZUL, lw=1.3); a.plot(x, y, "o", ms=4, color="k"); a.text(5.35, s[-1], "Shepard", color=LAR, va="center"); a.text(5.35, q[-1], "RBF", color=AZUL, va="center"); a.set_xlim(-.4, 6.6); a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False); salva(fig, "shepard")

def c11_bolas():
    fig, ax = plt.subplots(1, 2, figsize=(L*.92, 1.75), layout="constrained"); a = ax[0]; t = np.linspace(-1.5, 1.5, 200); g = lambda t: .16*np.sin(2*t)-.10*t**2*.6; a.plot(t, g(t), color=AZUL, lw=1.3); x, y = -.55, .55; d = lambda t: (g(t+1e-5)-g(t-1e-5))/2e-5; R = .8
    for u, s, n in ((x, 1, "x"), (y, -1, "y")):
        nn = np.array([-d(u), 1])/math.hypot(d(u), 1); p = np.array([u, g(u)]); c = p+s*R*nn; a.add_patch(plt.Circle(c, R, fill=False, color=LAR, lw=.8)); a.plot(*p, "o", ms=3.5, color="k", zorder=4); a.text(p[0]+(-.2 if s > 0 else .08), p[1]+(-.2 if s > 0 else .1), f"${n}$"); a.plot(*zip(p, c), color=CINZA, lw=.7); a.text(*(c+(.06, 0)), "$R$", color=CINZA, fontsize=8)
    a.set_xlim(-1.6, 1.6); a.set_ylim(-1.05, 1.05); limpa(a, "duas bolas tangentes")
    a = ax[1]; th = np.linspace(.18*np.pi, .82*np.pi, 200); a.plot(np.cos(th), np.sin(th), color=AZUL, lw=1.4)
    for u in np.linspace(.36, .64, 5)*np.pi: p, n = np.array([np.cos(u), np.sin(u)]), np.array([np.cos(u), np.sin(u)]); v = np.array([-n[1], n[0]]); a.plot(*zip(p-.33*v, p+.33*v), color=LAR, lw=.7); a.plot(*p, "o", ms=3, color="k", zorder=4)
    xs = np.linspace(-.42, .42, 41); N = np.array([(np.cos(u), np.sin(u)) for u in np.linspace(.3, .7, 9)*np.pi]); ys = []
    for x0 in xs:
        lo, hi = .7, 1.3
        for _ in range(50):
            m = (lo+hi)/2; q = np.array([x0, m]); r = np.linalg.norm(q-N, axis=1)/.55; w = np.where(r < 1, (1-np.minimum(r, 1))**4*(4*r+1), 0); v = (w*((q-N)*N).sum(1)).sum(); lo, hi = (m, hi) if v < 0 else (lo, m)
        ys.append(lo)
    a.plot(xs, ys, color=VERM, lw=1.2, ls="--"); a.set_xlim(-.75, .75); a.set_ylim(.62, 1.16); limpa(a, "a média infla a superfície"); salva(fig, "bolas")

def cocones():
    """Cocone e árvore de sinais na biela: quantas de dez nuvens dão a superfície certa, por densidade e ruído."""
    for n, ruido in ((600, 0), (1200, 0), (2500, 0), (5000, 0), (2500, .002), (2500, .005), (2500, .01), (2500, .02)):
        c, d, m = {}, [], []
        for s in range(10):
            X, Nx = nuvem(n, ruido, s); d.append(cKDTree(X).query(X, 2)[0][:, 1].mean()); T, _, q = voronoi(X); a = np.degrees(np.arccos(np.clip(np.abs((polos(X, T, q)[0]*Nx).sum(1)), 0, 1))); m.append((np.median(a), np.mean(a > 22.5)))
            for nome, g in (("cocone", cocone), ("sinais", sinais)):
                t = time.time(); F = g(X); r = c.setdefault(nome, [0, [], [], []]); r[1].append(time.time()-t); ar = np.sort(np.vstack([F[:, :2], F[:, 1:], F[:, ::2]]), 1); mult = np.unique(ar, axis=0, return_counts=True)[1]
                if len(np.unique(F)) > .9*n and euler(F) == -2 and (mult == 2).all(): r[0] += 1; r[2].append(distancia_sup(biela, X[F].mean(1))); r[3].append(len(np.unique(F))/n)
        print("n", n, "ruído", ruido, "espaçamento %.3f" % np.mean(d), "polo: mediana %.1f, além de 22,5 graus %.1f%%" % (np.mean(m, 0)[0], 100*np.mean(m, 0)[1]), {k: (r[0], "%.2f s" % np.mean(r[1]), "baricentros eqm %.4f máx %.4f, usa %.1f%% dos pontos" % (np.sqrt((np.concatenate(r[2])**2).mean()), np.concatenate(r[2]).max(), 100*np.mean(r[3])) if r[2] else "") for k, r in c.items()}, flush=True)

def c11_cocone():
    from scipy.spatial import Voronoi
    fig = plt.figure(figsize=(L, 2.45)); a = fig.add_axes([.08, .5, .34, .42]); r = lambda t: 1+.38*np.cos(3*t); q = lambda t: np.c_[r(t)*np.cos(t), r(t)*np.sin(t)]
    P = q(2*np.pi*np.arange(48)/48); a.plot(*q(np.linspace(0, 2*np.pi, 400)).T, color=AZUL, lw=.9); a.plot(*P.T, "o", ms=2, color="k", zorder=5); V = Voronoi(np.vstack([P, 6*np.array([(np.cos(t), np.sin(t)) for t in 2*np.pi*(np.arange(5)+.27)/5])])); i = 4; C = V.vertices[V.regions[V.point_region[i]]]; o = C[np.argsort(np.arctan2(*(C-C.mean(0)).T))]; p = P[i]
    a.add_patch(plt.Polygon(o, fc="#DCEAF4", ec=CINZA, lw=.7, zorder=0)); z = o[np.argmax(np.linalg.norm(o-p, axis=1))]; v = (z-p)/np.linalg.norm(z-p); w = np.array([-v[1], v[0]]); s = np.radians(22.5)
    for sg in (1, -1): a.add_patch(plt.Polygon([p, p+.55*(sg*np.cos(s)*w+np.sin(s)*v), p+.55*(sg*np.cos(s)*w-np.sin(s)*v)], fc=LAR, alpha=.45, lw=0, zorder=2))
    a.plot(*p, "o", ms=4, color=VERM, zorder=6); a.plot(*z, "s", ms=3.5, color=LAR, zorder=6); a.text(z[0]+.3, z[1], "polo", va="center", fontsize=8); a.set_aspect("equal"); a.set_xlim(-1.3, max(z[0], 1.4)+.9); a.set_ylim(-1.35, max(z[1], 1.3)+.15); a.axis("off")
    lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3))); X, _ = nuvem(2500); Y, _ = nuvem(2500, .01); _, t, k, u, F, bom = candidatos(Y); C = F[bom & (t < u)]; n = np.cross(Y[C[:, 1]]-Y[C[:, 0]], Y[C[:, 2]]-Y[C[:, 0]]); g = grad(biela, Y[C].mean(1)); C[(n*g).sum(1) < 0] = C[(n*g).sum(1) < 0][:, ::-1]
    for j, (Z, G) in enumerate(((X, cocone(X)), (Y, C), (Y, sinais(Y)))): j += 1; b = fig.add_axes([.5*(j % 2), .5*(1-j//2)-.28, .5, 1.06], projection="3d"); pinta(b, Z, G, lw=.08, ec="#33333388", limites=lim, elev=55, azim=-80, zoom=1.12); b.patch.set_alpha(0)
    for j, x in enumerate(("uma célula de Voronoi, no plano", "cocone, pontos exatos", "candidatos, com ruído", "árvore de sinais, com ruído")): fig.text(.5*(j % 2)+(.25 if j == 0 else .36 if j < 3 else .36), .95-.5*(j//2), x, ha="center", fontsize=9)
    fig.savefig(SAIDA/"cocone.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, .1], [L, 2.45]]), pad_inches=0); plt.close(fig)

def c11_crosta():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.7), layout="constrained")
    def flor(n): t = 2*np.pi*np.arange(n)/n; r = 1+.38*np.cos(3*t); return np.c_[r*np.cos(t), r*np.sin(t)]
    P = flor(48); op = delaunay([tuple(p) for p in P]); V = np.array([circuncentro(P[a], P[b], P[c]) for (a, b), c in op.items() if a < min(b, c)]); malha(ax[0], P, triangulos(op).tolist(), fc="none", ec="#BBBBBB"); ax[0].plot(*V.T, "x", ms=2.5, color=LAR, mew=.6); ax[0].plot(*P.T, "o", ms=2, color="k")
    for a, r in ((ax[1], 0), (ax[2], .035)): n = 48; P = flor(n) + r*np.random.default_rng(3).normal(size=(n, 2)); E = crosta(P); a.add_collection(LineCollection([[P[i], P[j]] for i, j in E], color=AZUL, lw=1.3)); a.plot(*P.T, "o", ms=2, color="k"); print("crosta", n, len(E))
    for a, t in zip(ax, ("pontos e vértices de Voronoi", "a crosta", "com ruído nos pontos")): a.set_xlim(-1.45, 1.5); a.set_ylim(-1.35, 1.35); limpa(a, t)
    salva(fig, "crosta")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [c11_shepard, c11_bolas, c11_crosta, cocones, c11_cocone, compara, erro_h, c11_nuvem]): f()
