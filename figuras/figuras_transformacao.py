"""Gera as figuras e os números do capítulo de transformação de coordenadas."""
from figuras_frente import *
import sys
from quadtree import Quadtree
from transforma import metricas, resolve, joukowski, corrente

def grade_perfil(m, n, R=6., beta=3., folga=1.03):
    """Grade em O com m x (n + 1) pontos: segmentos do perfil ao círculo de raio R, com a parte junto ao perfil mais fina."""
    t = -2*np.pi*np.arange(m)/m; z = np.exp(1j*t); A = joukowski(z, folga=folga); C = R*z; s = np.expm1(beta*np.arange(n+1)/n)/np.expm1(beta); W = A[:, None]*(1-s)+C[:, None]*s; return np.stack([W.real, W.imag], -1)
def cplx(X): return X[..., 0]+1j*X[..., 1]
def traca(a, X, fecha=False, **k):
    Y = np.concatenate([X, X[:1]]) if fecha else X; k = {**dict(color=AZUL, lw=.4), **k}; a.add_collection(LineCollection(list(Y.swapaxes(0, 1)), **k)); a.add_collection(LineCollection(list(X), **k))

def escoamento():
    for folga in (1.03, 1.2):
        ant = None
        for m, n in ((32, 16), (64, 32), (128, 64), (256, 128)):
            X = grade_perfil(m, n, folga=folga); w = corrente(cplx(X), folga=folga); U = w.copy(); U[:, 1:-1] = 0; J, a, b, c = metricas(np.concatenate([X[-1:], X, X[:1]])); u = resolve(X, U, 0, True); D = abs(u-w); e = D.max(); an = np.degrees(np.arccos(b/np.sqrt(a*c))); print("folga %.2f, %d x %d: erro máx %.2e razão %s, em %s, J mín %.1e, ângulos %.0f a %.0f, psi de %.1f a %.1f" % (folga, m, n, e, "" if ant is None else "%.2f" % (ant/e), np.unravel_index(D.argmax(), D.shape), J.min(), an.min(), an.max(), w.min(), w.max())); ant = e
def uma_dimensao():
    u = lambda x: np.exp(2*x); u2 = lambda x: 4*np.exp(2*x)
    def erros(x):
        h = np.diff(x); a, b = h[:-1], h[1:]; t = 2/(a+b)*((u(x[2:])-u(x[1:-1]))/b-(u(x[1:-1])-u(x[:-2]))/a)-u2(x[1:-1]); n = len(a); A = np.diag(-2/(a*b))+np.diag((2/(a+b)/b)[:-1], 1)+np.diag((2/(a+b)/a)[1:], -1); return abs(t).max(), abs(np.linalg.solve(A, -t)).max()
    for n in (20, 40, 80, 160, 320):
        s = np.linspace(0, 1, n+1); suave = np.expm1(1.5*s)/np.expm1(1.5); g = np.random.default_rng(n); al = np.median([erros(np.r_[0, np.cumsum(w)/w.sum()]) for w in g.uniform(.5, 1.5, (41, n))], axis=0); print(n, "suave trunc %.2e erro %.2e | sorteada trunc %.2e erro %.2e" % (*erros(suave), *al))

def c1_perfil():
    X = grade_perfil(64, 20); fig, ax = plt.subplots(1, 2, figsize=(L, 1.95), layout="constrained", width_ratios=(1, 1.25)); i, j = np.meshgrid(np.arange(65)/64, np.arange(21)/20, indexing="ij"); G = np.stack([i, j], -1); traca(ax[0], G); ax[0].plot([0, 1], [0, 0], color=LAR, lw=2); ax[0].plot([54/64]*2, [0, 1], color=VERM, lw=1.3); ax[0].plot([0, 1], [.5, .5], color=VERDE, lw=1.3); ax[0].set_xlim(-.02, 1.02); ax[0].set_ylim(-.02, 1.02); limpa(ax[0], r"no quadrado, $(\xi,\eta)$")
    traca(ax[1], X, True); Y = np.concatenate([X, X[:1]]); ax[1].plot(*Y[:, 0].T, color=LAR, lw=1.8); ax[1].plot(*X[54].T, color=VERM, lw=1.3); ax[1].plot(*Y[:, 10].T, color=VERDE, lw=1.3); ax[1].set_aspect("equal"); ax[1].set_xlim(-3.1, 3.1); ax[1].set_ylim(-2.1, 2.3); limpa(ax[1], "em volta do perfil, $(x,y)$"); salva(fig, "perfil1")

def c1_tipos():
    fig, ax = plt.subplots(1, 4, figsize=(L, 1.4), layout="constrained"); r = lambda a, b: np.stack([a*np.cos(b), a*np.sin(b)], -1); q = np.pi/2; I, K = np.meshgrid(np.linspace(1, 2, 8), np.linspace(0, q, 13), indexing="ij"); traca(ax[0], r(I, K))
    def anel(a, h): t0 = np.linspace(0, q, max(2, round(a*q/h))+1); t1 = np.linspace(q, 0, max(2, round(2*q/h))+1); V = [tuple(map(float, x)) for x in np.r_[r(a, t0)[::-1], r(2, t1)[::-1]]]; return V, [(k, (k+1) % len(V)) for k in range(len(V))]
    V, S = anel(1, .16); P, T, _ = ruppert(V, S, 25, lambda x: .19); malha(ax[1], P, T)
    Q = Quadtree((0, 0), 2.); borda = lambda c, s: any(abs(math.hypot(*c)-R) < .75*s for R in (1, 2)); Q.refina(borda, 5); Q.balanceia()
    for f in Q.folhas:
        c, s = Q.caixa(f)
        if 1 < math.hypot(*c) < 2: ax[2].add_patch(plt.Rectangle((c[0]-s/2, c[1]-s/2), s, s, fc="#DCEBF5", ec=AZUL, lw=.35))
    I, K = np.meshgrid(1+np.array([0, .03, .07, .13, .2]), np.linspace(0, q, 13), indexing="ij"); V, S = anel(1.2, 1.2*q/12); P, T, _ = ruppert(V, S, 25, lambda x: .24); malha(ax[3], P, T); traca(ax[3], r(I, K), color=LAR, lw=.6)
    for a, t in zip(ax, ("estruturada", "não estruturada", "hierárquica", "híbrida")): a.set_aspect("equal"); a.set_xlim(-.04, 2.04); a.set_ylim(-.04, 2.04); limpa(a, t)
    salva(fig, "tipos1")

def c1_base():
    fig, ax = plt.subplots(1, 2, figsize=(L*.8, 1.75), layout="constrained"); s = np.linspace(0, 1, 9); I, K = np.meshgrid(s, s, indexing="ij"); traca(ax[0], np.stack([I, K], -1), color="#9BB9D0"); R = lambda a, b: np.stack([(1+a)*np.cos(np.pi/2*b), (1+a)*np.sin(np.pi/2*b)], -1); traca(ax[1], R(I, K), color="#9BB9D0")
    kw = dict(arrowstyle="-|>", lw=1.5, mutation_scale=9, shrinkA=0, shrinkB=0); e = 1/2**.5; c = R(.5, .5); d = 1/8
    ax[0].fill(*np.array([(.5, .5), (.625, .5), (.625, .625), (.5, .625)]).T, color="#F3C99B"); z = np.linspace(0, d, 9); B = np.r_[R(.5+z, .5+0*z), R(.5+d+0*z, .5+z), R(.5+d-z, .5+d+0*z), R(.5+0*z, .5+d-z)]; ax[1].fill(*B.T, color="#F3C99B")
    for a, o, v, cor, t, w in ((ax[0], np.array([.5, .5]), np.array([.26, 0]), LAR, r"$(1,0)$", (0, -.09)), (ax[0], np.array([.5, .5]), np.array([0, .26]), VERDE, r"$(0,1)$", (-.15, 0)), (ax[1], c, .36*np.array([e, e]), LAR, r"$r_\xi$", (.08, .03)), (ax[1], c, .3*np.pi*.75*np.array([-e, e]), VERDE, r"$r_\eta$", (-.09, .03))): a.annotate("", o+v, o, arrowprops=dict(color=cor, **kw)); a.text(*(o+v+w), t, color=cor, ha="center", va="center", fontsize=8.5)
    for a, t in zip(ax, (r"$(\xi,\eta)$", "$(x,y)$")): a.set_aspect("equal"); a.autoscale_view(); limpa(a, t)
    salva(fig, "base1")

def c1_ar():
    X = grade_perfil(128, 64); w = corrente(cplx(X)); U = w.copy(); U[:, 1:-1] = 0; u = resolve(X, U, 0, True); Y, u = np.concatenate([X, X[:1]]), np.concatenate([u, u[:1]]); k = u[0, 0]; fig, a = plt.subplots(figsize=(L*.62, 1.75), layout="constrained"); a.contour(Y[..., 0], Y[..., 1], u, levels=k+np.arange(-12, 13)*.22, colors=AZUL, linewidths=.7, linestyles="-"); a.fill(*Y[:, 0].T, color="#F3C99B", ec=LAR, lw=1.2, zorder=3); a.set_aspect("equal"); a.set_xlim(-3.6, 3.6); a.set_ylim(-1.5, 1.8); limpa(a); salva(fig, "ar1")

def grade_conforme(m, n, folga=1.03, rho=6.2):
    z = np.exp(-2j*np.pi*np.arange(m)/m)[:, None]*np.exp(math.log(rho)*np.arange(n+1)/n); W = joukowski(z, folga=folga); return np.stack([W.real, W.imag], -1)
def conforme():
    print("razão m/n para células quadradas: %.3f" % (2*np.pi/math.log(6.2)))
    for folga in (1.03, 1.2):
        ant = None
        for m, n in ((32, 9), (64, 18), (128, 37), (256, 74)):
            X = grade_conforme(m, n, folga); w = corrente(cplx(X), folga=folga); U = w.copy(); U[:, 1:-1] = 0; e = abs(resolve(X, U, 0, True)-w).max(); J, a, b, c = metricas(np.concatenate([X[-1:], X, X[:1]])); an = np.degrees(np.arccos(b/np.sqrt(a*c))); q = np.sqrt(J); print("conforme folga %.2f %dx%d erro %.2e razão %s ângulos %.1f a %.1f, lado das células %.4f a %.2f, raio externo %.1f" % (folga, m, n, e, "" if ant is None else "%.2f" % (ant/e), an.min(), an.max(), q.min(), q.max(), abs(cplx(X)[:, -1]).max())); ant = e
def c1_conforme():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.6), layout="constrained", width_ratios=(1, 1, 1.35)); s = lambda a, b, n: np.linspace(a, b, n+1); g = lambda x, y, f: (lambda W: np.stack([W.real, W.imag], -1))(f(x[:, None]+1j*y[None]))
    traca(ax[0], g(s(0, .9, 9), s(0, np.pi/2, 16), np.exp)); traca(ax[1], g(s(0, 1, 12), s(0, 1, 12), lambda z: z**2)); X = grade_conforme(56, 14, 1.03, 5.); traca(ax[2], X, True); ax[2].plot(*np.concatenate([X, X[:1]])[:, 0].T, color=LAR, lw=1.6)
    for a, t in zip(ax, ("$e^z$", "$z^2$", "Joukowski")): a.set_aspect("equal"); a.autoscale_view(); limpa(a, t)
    ax[2].set_xlim(-3.1, 3.1); ax[2].set_ylim(-2, 2.1); salva(fig, "conforme1")

if __name__ == "__main__":
    for f in ([globals()[n] for n in sys.argv[1:]] if len(sys.argv) > 1 else [escoamento, uma_dimensao, c1_perfil, c1_tipos, conforme, c1_conforme, c1_base, c1_ar]): f()
