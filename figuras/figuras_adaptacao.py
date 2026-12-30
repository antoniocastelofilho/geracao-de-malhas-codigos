"""Gera as figuras e os números do capítulo de adaptação."""
import sys, time
from figuras_transformacao import *
from adapta import *
from remalha2 import remalha2
from scipy.interpolate import LinearNDInterpolator

def malha_L(n=2):
    """O domínio em L, com o lado a dividir de cada triângulo na hipotenusa."""
    P = {}; T = []; v = lambda i, j: P.setdefault((i, j), len(P))
    for i in range(-n, n):
        for j in range(-n, n):
            if i < 0 or j >= 0: a, b, c, d = v(i, j), v(i+1, j), v(i+1, j+1), v(i, j+1); T += [(c, a, b), (a, c, d)] if (i+j) % 2 == 0 else [(b, d, a), (d, b, c)]
    return np.array(list(P), float)/n, np.array(T)
def grade(n): s = np.linspace(0, 1, n+1); P = np.stack(np.meshgrid(s, s, indexing="ij"), -1).reshape(-1, 2); i = np.arange((n+1)**2).reshape(n+1, n+1); a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:])); return P, np.r_[np.c_[c, a, b], np.c_[a, c, d]]
def polar(X): return np.hypot(X[..., 0], X[..., 1]), np.arctan2(X[..., 1], X[..., 0]) % (2*np.pi)
def s_(X): r, t = polar(X); return r**(2/3)*np.sin(2*t/3)
def gs(X): r, t = polar(X); q = 2/3*np.maximum(r, 1e-300)**(-1/3); return np.stack([-q*np.sin(t/3), q*np.cos(t/3)], -1)
w_ = lambda X: (1-X[..., 0]**2)*(1-X[..., 1]**2)
gw = lambda X: np.stack([-2*X[..., 0]*(1-X[..., 1]**2), -2*X[..., 1]*(1-X[..., 0]**2)], -1)
uL = lambda X: w_(X)*s_(X)
fL = lambda X: 2*(2-X[..., 0]**2-X[..., 1]**2)*s_(X)-2*(gw(X)*gs(X)).sum(-1)
def integra(P, T, F): X = np.einsum("qk,tkd->qtd", PONTOS, P[T]); return np.einsum("q,qt,t->", PESOS, F(X), area(P, T))
def energia():
    Q = malha_L()
    for _ in range(16): Q = bissecta(*Q, range(len(Q[1])))
    return integra(*Q, lambda X: fL(X)*uL(X))
def menor_angulo(P, T):
    m = []
    for i in range(3): a, b = P[T[:, i-1]]-P[T[:, i]], P[T[:, i-2]]-P[T[:, i]]; m.append(np.degrees(np.arctan2(abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]), (a*b).sum(1))))
    return np.min(m), np.max(m)
def ciclo(E, teta, N=30000, fala=True):
    P, T = malha_L(); H = []; extra = marc = 0
    while True:
        U, b = resolve(P, T, fL); eta = estima(P, T, U, fL); H.append((len(P), math.sqrt(E-b@U), math.sqrt(eta.sum())))
        if len(P) >= N: break
        M = np.arange(len(T)) if teta is None else marca(eta, teta); n = len(T); P, T = bissecta(P, T, M); extra += len(T)-n; marc += len(M)
    H = np.array(H)
    if fala: q = H[len(H)//2:]; print("L teta", teta, "ciclos", len(H), "último N %d erro %.2e, inclinação %.2f, últimos dois %.2f, eta/erro %.2f a %.2f, divisões por marcado %.2f, menor ângulo %.1f" % (*H[-1, :2], np.polyfit(np.log(q[:, 0]), np.log(q[:, 1]), 1)[0], np.log(H[-1, 1]/H[-3, 1])/np.log(H[-1, 0]/H[-3, 0]), (H[:, 2]/H[:, 1]).min(), (H[:, 2]/H[:, 1]).max(), extra/marc, menor_angulo(P, T)[0]))
    return H
def cantos():
    E = energia(); print("energia %.10f" % E)
    for t in (None, .2, .5, .8):
        H = ciclo(E, t)
        for alvo in (.1, .05, .03):
            k = np.flatnonzero(H[:, 1] <= alvo)
            if len(k): print("   erro <= %.2f com %d vértices, ciclo %d, total resolvido %d" % (alvo, H[k[0], 0], k[0]+1, H[:k[0]+1, 0].sum()))

K = 20.; z_ = lambda X: K*(X[..., 0]+.3*X[..., 1]-.65)
uT = lambda X: np.tanh(z_(X)); fT = lambda X: 2*K*K*1.09*np.tanh(z_(X))/np.cosh(z_(X))**2
def gT(X): q = K/np.cosh(z_(X))**2; return np.stack([q, .3*q], -1)
def erros(P, T, U):
    X = np.einsum("qk,tkd->qtd", PONTOS, P[T]); G = gradiente(P, T, U); e = math.sqrt(np.einsum("q,qtd,t->", PESOS, (gT(X)-G)**2, area(P, T))); B = np.array([(i/6, j/6, 1-i/6-j/6) for i in range(7) for j in range(7-i)]); return e, abs(uT(np.einsum("qk,tkd->qtd", B, P[T]))-np.einsum("qk,tk->qt", B, U[T])).max()
def anisotropo(eps, iso=False, ciclos=7):
    P, T = grade(10)
    for _ in range(ciclos):
        U, _ = resolve(P, T, fT, uT); H = hessiana(P, T, U)
        if iso: H = abs(np.linalg.eigvalsh(H)).max(1)[:, None, None]*np.eye(2)
        I = LinearNDInterpolator(P, metrica(H, eps, .002, .5).reshape(-1, 4)); P, T = remalha2(P, T, lambda x: I(np.clip(x, 1e-12, 1-1e-12)).reshape(2, 2), 6)
    return P, T, resolve(P, T, fT, uT)[0]
def camadas():
    for eps in (.02, .01, .005, .0025):
        for iso in (True, False): t = time.perf_counter(); P, T, U = anisotropo(eps, iso); print("camada", eps, "iso" if iso else "aniso", "vértices %d triângulos %d erro máx %.4f grad %.3f ângulos %.1f a %.1f, %.1f s" % (len(P), len(T), *erros(P, T, U)[::-1], *menor_angulo(P, T), time.perf_counter()-t), flush=True)
    P, T = grade(4)
    while len(P) < 6000:
        U, _ = resolve(P, T, fT, uT); print("camada estimador", len(P), len(T), "máx %.4f grad %.3f" % erros(P, T, U)[::-1]); P, T = bissecta(P, T, marca(estima(P, T, U, fT)))

def c15_ideia():
    """Reta: a mesma função com doze intervalos, iguais e escolhidos pelo erro."""
    u = lambda x: x**.25*(1.25-x)*1.2; x = np.linspace(0, 1, 2001); fig, ax = plt.subplots(1, 2, figsize=(L, 1.6), layout="constrained"); n = 7; uni = np.linspace(0, 1, n+1); V = [0, .5, 1]
    e = lambda a, b: np.abs(u(t := np.linspace(a, b, 200))-(u(a)+(u(b)-u(a))*(t-a)/(b-a))).max()
    while len(V) < n+1: k = np.argmax([e(a, b) for a, b in zip(V, V[1:])]); V.insert(k+1, (V[k]+V[k+1])/2)
    for a, X, t in zip(ax, (uni, np.array(V)), ("sete intervalos iguais", "sete escolhidos")): a.fill_between(x, u(x), np.interp(x, X, u(X)), color="#F3C99B", lw=0); a.plot(x, u(x), color=CINZA, lw=.9); a.plot(X, u(X), "o-", color=AZUL, ms=3, lw=1.1); a.vlines(X, 0, .05, color=AZUL, lw=.8); a.set_title(t, pad=4); a.set_yticks([]); a.set_xticks([0, 1]); a.set_ylim(0, 1.05); a.spines[["top", "right", "left"]].set_visible(False); print("ideia: maior erro %.3f" % max(e(*q) for q in zip(X, X[1:])))
    salva(fig, "ideia15")
def tri(a, P, T, **k): a.add_collection(PolyCollection(P[T], **{**dict(fc="none", ec=AZUL, lw=.6), **k})); a.set_aspect("equal"); a.autoscale_view()
def cadeia(T, k):
    """Triângulos por onde o pedido de dividir k passa, até um par que divide o mesmo lado."""
    de = {(t[i-1], t[i]): n for n, t in enumerate(T.tolist()) for i in range(3)}; g = [k]
    while True:
        a, b, _ = T[g[-1]]; j = de.get((b, a))
        if j is None: return g, None
        if tuple(T[j][:2]) == (b, a): return g, j
        g.append(j)
def c15_bisseccao():
    """Um pedido de divisão que passa adiante, e as quatro formas."""
    P, T = grade(1); alvo = np.array([.62, .3])
    for _ in range(4): k = int(np.argmin(np.hypot(*(P[T].mean(1)-alvo).T))); P, T = bissecta(P, T, [k])
    k = max(range(len(T)), key=lambda k: len(cadeia(T, k)[0])); g, par = cadeia(T, k); print("cadeia", g, par, "triângulos", len(T)); fig, ax = plt.subplots(1, 4, figsize=(L, 1.45), layout="constrained")
    def lado_marcado(a, P, T):
        for t in T: p, q, c = P[t]; o = .05*((c-(p+q)/2)/np.linalg.norm(c-(p+q)/2)); a.plot(*zip(p*.85+q*.15+o*.5, q*.85+p*.15+o*.5), color="#9BB9D0", lw=1)
    a = ax[0]; tri(a, P, T); a.add_collection(PolyCollection(P[T[g]], fc=["#F3C99B"]+["#FBE8D3"]*(len(g)-1), ec=AZUL, lw=.6)); lado_marcado(a, P, T); c = P[T[g+([par] if par is not None else [])]].mean(1)
    for p, q in zip(c, c[1:]): a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=VERM, lw=1, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=5)
    limpa(a, "o pedido"); n = len(P); Q = P, T
    Q1 = bissecta(P, T, [g[-1]]); Q2 = bissecta(P, T, [k])
    for a, (X, Y), s in ((ax[1], Q1, "o último primeiro"), (ax[2], Q2, "atendido")): tri(a, X, Y); a.plot(*X[n:].T, "o", color=VERM, ms=3, zorder=5); limpa(a, s)
    P, T = np.array([(0, 0), (1, 0), (.68, .62)]), np.array([[0, 1, 2]])
    for _ in range(4): P, T = bissecta(P, T, range(len(T)))
    def forma(t): X = P[t]; l = sorted(np.hypot(*(X-np.roll(X, 1, 0)).T)); return tuple(np.round(np.array(l)/l[2], 6))
    F = [forma(t) for t in T]; X3 = bissecta(np.array([(0, 0), (1, 0), (.68, .62)]), np.array([[0, 1, 2]]), [0]); formas = set()
    P, T = np.array([(0, 0), (1, 0), (.68, .62)]), np.array([[0, 1, 2]])
    for _ in range(9): formas |= {forma(t) for t in T}; P, T = bissecta(P, T, range(len(T)))
    print("formas em 9 gerações:", len(formas)); P, T = np.array([(0, 0), (1, 0), (.68, .62)]), np.array([[0, 1, 2]])
    for v in range(4): M = range(len(T)) if v < 2 else [k for k in range(len(T)) if P[T[k]].mean(0)[0] > (.4, .62)[v-2]]; P, T = bissecta(P, T, M)
    cores = dict(zip(sorted({forma(t) for t in T}), ("#CFE0EC", "#F3C99B", "#CFE6DB", "#E8C7C7"))); print("formas na figura", len(cores)); ax[3].add_collection(PolyCollection(P[T], fc=[cores[forma(t)] for t in T], ec=AZUL, lw=.6)); ax[3].autoscale_view(); limpa(ax[3], "quatro formas"); salva(fig, "bissec15")
def c15_canto():
    E = energia(); fig, ax = plt.subplots(1, 3, figsize=(L, 1.9), layout="constrained", width_ratios=(1, 1, 1.25)); P, T = malha_L()
    while len(P) < 1000: U, b = resolve(P, T, fL); P, T = bissecta(P, T, marca(estima(P, T, U, fL)))
    print("figura do canto: %d vértices, menor lado %.1e" % (len(P), min(np.hypot(*(P[T[:, 0]]-P[T[:, 1]]).T)))); tri(ax[0], P, T, lw=.35); limpa(ax[0], "%d vértices" % len(P)); tri(ax[1], P, T, lw=.45); ax[1].set_xlim(-.1, .1); ax[1].set_ylim(-.1, .1); ax[1].set_xticks([]); ax[1].set_yticks([]); ax[1].set_title("o canto, 10 vezes maior", pad=4); ax[1].spines[["top", "right"]].set_visible(True)
    a = ax[2]
    for t, cor, m, n in ((None, CINZA, "s", "uniforme"), (.5, LAR, "o", "adaptada")): H = ciclo(E, t, fala=False); a.loglog(H[:, 0], H[:, 1], m+"-", color=cor, ms=2.6, lw=1, label=n)
    x = np.array([600, 2.4e4]); a.loglog(x, .075*(x/600)**-.5, ":", color="k", lw=.8); a.text(2.6e3, .024, r"$N^{-1/2}$", fontsize=8, ha="right"); a.set_xlabel("vértices", fontsize=8); a.set_title("erro do gradiente", pad=4); a.legend(fontsize=7.5, frameon=False, loc="upper right"); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=7.5); a.minorticks_off(); salva(fig, "canto15")
def c15_camada():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.85), layout="constrained")
    for a, iso, t in ((ax[1], True, "do mesmo tamanho em toda direção"), (ax[2], False, "com direção")): P, T, U = anisotropo(.01, iso); tri(a, P, T, lw=.35 if iso else .6); limpa(a, "%d vértices" % len(P))
    x = np.linspace(0, 1, 300); X = np.stack(np.meshgrid(x, x, indexing="ij"), -1); a = ax[0]; a.pcolormesh(x, x, uT(X).T, cmap="Blues_r", shading="gouraud", rasterized=True); a.add_patch(plt.Rectangle((0, 0), 1, 1, fc="none", ec=CINZA, lw=.6)); limpa(a, "a solução"); salva(fig, "camada15")

if __name__ == "__main__":
    for f in ([globals()[n] for n in sys.argv[1:]] if len(sys.argv) > 1 else [cantos, camadas, c15_ideia, c15_bisseccao, c15_canto, c15_camada]): f()
