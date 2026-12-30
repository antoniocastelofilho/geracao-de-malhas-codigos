"""Gera as figuras e os números do capítulo de malhas de superfícies."""
from figuras_nuvens import *
from bspline import ponto, insere_no, retalho, metrica
from nurbs import homogeneos, nurbs, derivada, tangentes, circulo, revolucao
from tutte import pesos, contorno, parametriza, distorcao
from esferica import esferica, solidos, angulo_solido
from remalha2 import remalha2
from remalha import remalha
import pickle

def base(U, p, i, u): B = np.zeros((len(U)-p-1, 1)); B[i] = 1; return ponto(U, p, B, u)[0]
def asa(m=26, corda=(1., .5), flecha=.55, envergadura=1.7):
    """Asa como superfície B-spline de graus 3 e 1: a cúbica interpola o perfil NACA 0012 e as seções são ligadas por retas."""
    t = np.linspace(0, 1, m); x = (1-2*t)**2; y = .6*(.2969*np.sqrt(x)-.126*x-.3516*x**2+.2843*x**3-.1036*x**4)*np.where(t < .5, 1, -1); y[[0, -1]] = 0; X = np.c_[x, y]
    U = np.r_[[0]*4, [t[i:i+3].mean() for i in range(1, m-3)], [1]*4]; A = np.array([[base(U, 3, i, s) for i in range(m)] for s in t]); C = np.linalg.solve(A, X)
    B = np.stack([np.c_[c*C[:, 0]+d, np.full(m, e), c*C[:, 1]] for c, d, e in zip(corda, (0, flecha), (0, envergadura))], 1); V = np.array([0, 0, 1, 1.]); return lambda u, v: retalho(U, 3, V, 1, B, u, v), U, C
def curvatura_perfil(s, u, v, d=1e-3):
    u = min(max(u, d), 1-d); a, b, c = s(u-d, v), s(u, v), s(u+d, v); s1, s2 = (c-a)/(2*d), (a-2*b+c)/d**2; return np.linalg.norm(np.cross(s1, s2))/np.linalg.norm(s1)**3
def medidas(P, T): X = P[T]; l = np.stack([np.linalg.norm(X[:, i]-X[:, i-1], axis=1) for i in range(3)]); A = np.linalg.norm(np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]), axis=1)/2; return 4*3**.5*A/(l**2).sum(0), l

def gradua(s, h, g=.4, n=240):
    """h limitado para não crescer mais do que g por unidade de comprimento ao longo do perfil; tabela em u, em duas seções, com interpolação linear."""
    u = np.linspace(0, 1, n+1); H = []
    for v in (0., 1.):
        P = np.array([s(a, v) for a in u]); c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; H.append((np.array([h((a, v)) for a in u])+g*abs(c[:, None]-c)).min(1))
    return lambda x: (1-x[1])*np.interp(x[0], u, H[0])+x[1]*np.interp(x[0], u, H[1])
def malhas_asa():
    s, U, C = asa(); D = {}; flecha, hmax, hmin = .0015, .12, .012; h = gradua(s, lambda x: min(hmax, max(hmin, math.sqrt(8*flecha/curvatura_perfil(s, *x)))))
    n, m = 32, 16; I = [(i/n, j/m) for j in range(m+1) for i in range(n+1)]; k = lambda i, j: j*(n+1)+i; T0 = np.array([t for j in range(m) for i in range(n) for t in ((k(i, j), k(i+1, j), k(i+1, j+1)), (k(i, j), k(i+1, j+1), k(i, j+1)))]); X0 = np.array(I)
    def normal(u, v, d=1e-5): N = np.cross(s(u+d, v)-s(u-d, v), s(u, v+d)-s(u, v-d)); return N/np.linalg.norm(N)
    def desvio(X, T): E = np.unique(np.sort(np.vstack([T[:, :2], T[:, 1:], T[:, ::2]]), 1), axis=0); return np.quantile([abs(normal(*((X[a]+X[b])/2))@(s(*((X[a]+X[b])/2))-(s(*X[a])+s(*X[b]))/2)) for a, b in E], (.95, 1))
    for nome, (X, T) in (("uniforme", (X0, T0)), ("metrica", remalha2(X0, T0, metrica(s, h), 14))):
        P = np.array([s(*x) for x in X]); q, l = medidas(P, T); e0, e1 = (np.sort(X[np.abs(X[:, 0]-c) < 1e-12, 1]) for c in (0, 1)); print("asa", nome, "v", len(P), "t", len(T), "q min %.3f med %.3f" % (q.min(), q.mean()), "lados %.3f a %.3f" % (l.min(), l.max()), "desvio no meio dos lados: 95%% %.4f, máx %.4f" % tuple(desvio(X, T)), "fuga", len(e0), len(e1), len(e0) == len(e1) and np.abs(e0-e1).max(), "ângulo mínimo no plano %.1f" % menor_angulo(X, T).min(), flush=True); D[nome] = X, T, P
        if nome == "metrica": M = metrica(s, h); L = [math.sqrt((X[a]-X[b])@((M(X[a])+M(X[b]))/2)@(X[a]-X[b])) for a, b in np.unique(np.sort(np.vstack([T[:, :2], T[:, 1:], T[:, ::2]]), 1), axis=0)]; print("   lados na métrica: média %.2f, 5%% %.2f, 95%% %.2f" % (np.mean(L), *np.quantile(L, (.05, .95))))
    pickle.dump(D, open("../saida/c5asa.pkl", "wb"))

def chapeu():
    t = 2*np.pi*(np.arange(40)+.13*np.sin(5.*np.arange(40)))/40; V = [(float(math.cos(a)), float(math.sin(a))) for a in t]; X, T, _ = ruppert(V, [(i, (i+1) % 40) for i in range(40)], 25, lambda x: .035 if x[0] > 0 else .09); T = np.array(T); k, i = np.unique(T, return_inverse=True); X = np.array(X)[k]; T = i.reshape(-1, 3); return X, T, np.c_[X, 1.3*np.exp(-7*(X**2).sum(1))]
def parametros():
    X, T, P = chapeu(); D = {"P": P, "T": T}; print("chapéu", len(P), len(T))
    for k in ("uniforme", "cotangente", "valor medio"):
        Y = parametriza(P, T, k); s = distorcao(P, T, Y); A = P[T[:, 1:]]-P[T[:, :1]]; a = np.linalg.norm(np.cross(A[:, 0], A[:, 1]), axis=1); r = s[:, 0]/s[:, 1]; det = np.linalg.det(Y[T[:, 1:]]-Y[T[:, :1]]); W = pesos(P, T, k).tocoo(); g = s.prod(1); print("%-12s s1/s2 média %.2f máx %.2f, razão de áreas %.1f, pesos negativos %d de %d, invertidos %d" % (k, np.average(r, weights=a), r.max(), np.quantile(g, .95)/np.quantile(g, .05), (W.data < -1e-12).sum()//2, W.nnz//2, (det <= 0).sum()), flush=True); D[k] = Y
    pickle.dump(D, open("../saida/c5par.pkl", "wb"))

def na_esfera():
    def abacate(x): a, b = np.linalg.norm(x-(-.45, 0, 0), axis=1)-.75, np.linalg.norm(x-(.75, 0, 0), axis=1)-.42; k = .5; t = np.clip(.5+.5*(b-a)/k, 0, 1); return b*(1-t)+a*t-k*t*(1-t)
    P, T = map(np.array, cubos_marchantes(abacate, (-1.33, -.93, -.92), .12, (23, 16, 16))); P, T = remalha(P, T, .16, lambda x: projeta(abacate, np.atleast_2d(x), 3)[0]); t = time.time(); U = esferica(P, T, 200); d = solidos(U, T); print("esfera", len(P), len(T), "chi", euler(T), "menor determinante %.2g" % d.min(), "ângulo sólido/4pi %.12f" % (angulo_solido(U, T)/4/np.pi), "razão de áreas %.1f" % (np.quantile(d, .95)/np.quantile(d, .05)), "%.1f s" % (time.time()-t)); pickle.dump((P, T, U), open("../saida/c5esf.pkl", "wb"))

def c5_curvas():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.6), layout="constrained"); a = ax[0]; B = np.array([(0, 0), (.25, 1.15), (1.15, 1.25), (1.5, .05)]); t = .6; a.plot(*B.T, color=CINZA, lw=.7, marker="o", ms=3); a.plot(*np.array([ponto([0]*4+[1]*4, 3, B, u) for u in np.linspace(0, 1, 80)]).T, color=AZUL, lw=1.4); Q = B
    for c in (LAR, VERDE): Q = (1-t)*Q[:-1]+t*Q[1:]; a.plot(*Q.T, color=c, lw=.8, marker="o", ms=2.5)
    a.plot(*((1-t)*Q[0]+t*Q[1]), "o", color=VERM, ms=4, zorder=5); a.set_aspect("equal"); limpa(a, "de Casteljau, $t=0{,}6$")
    a = ax[1]; U = np.array([0]*4+[1, 2, 3]+[4]*4, float); u = np.linspace(0, 4, 300)
    for i in range(7): a.plot(u, [base(U, 3, i, x) for x in u], lw=1, color=[AZUL, LAR, VERDE, VERM, AZUL, LAR, VERDE][i])
    a.set_xticks(range(5)); a.set_yticks([0, 1]); a.spines[["top", "right"]].set_visible(False); a.set_title("base cúbica", fontsize=9); a.tick_params(labelsize=7)
    a = ax[2]; B = np.array([(0, 0), (.1, 1), (.9, 1.3), (1.4, .2), (2.2, .1), (2.4, 1)]); U = np.array([0]*4+[1, 2]+[3]*4, float); W, C = insere_no(U, 3, B, 1.5); a.plot(*np.array([ponto(U, 3, B, x) for x in np.linspace(0, 3, 100)]).T, color=AZUL, lw=1.4); a.plot(*B.T, color=CINZA, lw=.7, marker="o", ms=3); a.plot(*C.T, color=LAR, lw=.8, marker="s", ms=2.5, ls="--"); a.set_aspect("equal"); limpa(a, "inserir um nó"); salva(fig, "curvas5")

def desenha(a, P, T, lw, lim, elev, azim, zoom, cor="#9CC7E4"): pinta(a, P, T, lw=lw, limites=lim, elev=elev, azim=azim, zoom=zoom, cor=cor); a.patch.set_alpha(0)
EL, AZ = math.radians(38), math.radians(215)
def c5_asa():
    D = pickle.load(open("../saida/c5asa.pkl", "rb")); fig = plt.figure(figsize=(L, 1.95)); P = D["uniforme"][2]; lim = (P.min(0), P.max(0))
    for j, (k, t) in enumerate((("uniforme", "uniforme nos parâmetros"), ("metrica", "com a métrica"))): a = fig.add_axes([.335*j-.03, -.12, .40, 1.1], projection="3d"); Q, F = D[k][2], D[k][1]; N = np.cross(Q[F[:, 1]]-Q[F[:, 0]], Q[F[:, 2]]-Q[F[:, 0]]); olho = np.array([math.cos(EL)*math.cos(AZ), math.cos(EL)*math.sin(AZ), math.sin(EL)]); fr = N@olho > 0; desenha(a, Q, (F if N[np.argmax(Q[F].mean(1)[:, 2])][2] > 0 else F[:, ::-1])[fr if N[np.argmax(Q[F].mean(1)[:, 2])][2] > 0 else ~fr], .2, lim, 38, 215, 1.22); fig.text(.335*j+.17, .93, t, ha="center", fontsize=9)
    a = fig.add_axes([.74, .08, .25, .78]); X, T, _ = D["metrica"]; malha(a, X, T.tolist(), lw=.25); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([]); a.set_yticks([]); a.set_xlabel("$u$", labelpad=1); a.set_ylabel("$v$", labelpad=1); fig.text(.865, .93, "nos parâmetros", ha="center", fontsize=9)
    fig.savefig(SAIDA/"asa5.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.95]]), pad_inches=0); plt.close(fig)

def c5_param():
    D = pickle.load(open("../saida/c5par.pkl", "rb")); P, T = D["P"], D["T"]; fig = plt.figure(figsize=(L, 1.45)); a = fig.add_axes([-.03, -.1, .31, 1.15], projection="3d"); desenha(a, P, T, .12, (np.array((-1, -1, 0)), np.array((1, 1, 1.3))), 22, -70, 1.3); fig.text(.125, .91, "no espaço", ha="center", fontsize=9)
    for j, (k, t) in enumerate((("uniforme", "uniformes"), ("cotangente", "cotangentes"), ("valor medio", "valor médio"))): a = fig.add_axes([.265+.245*j, .02, .24, .84]); malha(a, D[k], T.tolist(), lw=.2); a.set_aspect("equal"); a.set_xlim(-1.03, 1.03); a.set_ylim(-1.03, 1.03); a.axis("off"); fig.text(.385+.245*j, .91, t, ha="center", fontsize=9)
    fig.savefig(SAIDA/"parametros.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.45]]), pad_inches=0); plt.close(fig)

def c5_esfera():
    P, T, U = pickle.load(open("../saida/c5esf.pkl", "rb")); fig = plt.figure(figsize=(L*.8, 1.5))
    for j, (Q, t) in enumerate(((P, "a superfície"), (U, "na esfera"))): a = fig.add_axes([.5*j-.02, -.12, .54, 1.12], projection="3d"); m = Q.max(0)-Q.min(0); desenha(a, Q, T, .25, (Q.min(0), Q.max(0)), 20, -75, 1.15); fig.text(.5*j+.25, .92, t, ha="center", fontsize=9)
    fig.savefig(SAIDA/"esfera5.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L*.8, 1.5]]), pad_inches=0); plt.close(fig)

def bocal():
    """Peça torneada: tubo de raio 0,5, arco de um quarto de círculo e aba plana até o raio 1,5; perfil de grau 2."""
    c = math.sqrt(.5); R = np.array([(.5, 0), (.5, .5), (.5, 1), (.5, 1.5), (1, 1.5), (1.25, 1.5), (1.5, 1.5)]); return revolucao(R, [1, 1, 1, c, 1, 1, 1]), circulo()[0], [0, 0, 0, 1, 1, 2, 2, 3, 3, 3]
def malha_bocal():
    """O bocal: centro do arco em (1, 1), raio 0,5."""
    H, U, V = bocal(); h = .13; f = lambda x: tangentes(U, 2, V, 2, H, *x)
    def M(x): _, a, b = f(x); G = np.array([[a@a, a@b], [a@b, b@b]]); return G/h**2
    n, m = 24, 18; k = lambda i, j: j*(n+1)+i; X0 = np.array([(4*i/n, 3*j/m) for j in range(m+1) for i in range(n+1)]); T0 = np.array([t for j in range(m) for i in range(n) for t in ((k(i, j), k(i+1, j), k(i+1, j+1)), (k(i, j), k(i+1, j+1), k(i, j+1)))]); D = {}
    for nome, (X, T) in (("grade", (X0, T0)), ("metrica", remalha2(X0, T0, M, 14))):
        P = np.array([f(x)[0] for x in X]); q, l = medidas(P, T); e0, e1 = (np.sort(X[np.abs(X[:, 0]-c) < 1e-12, 1]) for c in (0, 4)); print("bocal", nome, len(T), "q %.2f %.2f lados %.3f %.3f" % (q.min(), q.mean(), l.min(), l.max()), "costura", len(e0), len(e1), len(e0) == len(e1) and np.abs(e0-e1).max(), flush=True); D[nome] = X, T, P
        r = np.hypot(P[:, 0], P[:, 1]); a = (P[:, 2] > 1) & (r < 1); print("   erro no arco %.1e" % np.abs(np.hypot(r[a]-1, P[a, 2]-1)-.5).max())
    pickle.dump(D, open("../saida/c5boc.pkl", "wb"))
def c5_nurbs():
    fig = plt.figure(figsize=(L, 1.75)); a = fig.add_axes([.0, .02, .31, .84]); U, B, w = circulo(); H = homogeneos(B, w); a.plot(*B.T, color=CINZA, lw=.7); a.plot(*np.array([nurbs(U, 2, H, u) for u in np.linspace(0, 4, 200)]).T, color=AZUL, lw=1.4); a.plot(*B[::2].T, "o", color=AZUL, ms=3.5); a.plot(*B[1::2].T, "s", color=LAR, ms=3.5); a.set_aspect("equal"); a.set_xlim(-1.25, 1.25); a.set_ylim(-1.25, 1.25); a.axis("off"); fig.text(.155, .91, "nove pontos", ha="center", fontsize=9)
    a = fig.add_axes([.34, .02, .31, .84]); B = np.array([(0, 0), (.5, 1), (1, 0.)]); a.plot(*B.T, color=CINZA, lw=.7, marker="o", ms=3)
    for x, c, y in ((.3, VERDE, .165), (1, AZUL, .43), (3, LAR, .69)): H = homogeneos(B, [1, x, 1]); C = np.array([nurbs([0]*3+[1]*3, 2, H, u) for u in np.linspace(0, 1, 80)]); a.plot(*C.T, color=c, lw=1.4); a.text(.5, C[40, 1]-.06, "$w=%s$" % str(x).replace(".", "{,}"), color=c, ha="center", va="top", fontsize=8)
    a.set_aspect("equal"); a.set_xlim(-.05, 1.05); a.set_ylim(-.05, 1.05); a.axis("off"); fig.text(.495, .91, "o peso do meio", ha="center", fontsize=9)
    X, T, P = pickle.load(open("../saida/c5boc.pkl", "rb"))["metrica"]; a = fig.add_axes([.65, -.12, .36, 1.05], projection="3d"); el, az = math.radians(-18), math.radians(-60); N = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); Q = P[T].mean(1); s = np.sign((N[:, :2]*Q[:, :2]).sum(1)+1e-12); olho = np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)]); F = T if np.median(s) > 0 else T[:, ::-1]; pinta(a, P, F[(N@olho)*np.median(s) > 0], lw=.2, luz=(.2, -.6, -.8), limites=(P.min(0), P.max(0)), elev=-18, azim=-60, zoom=1.12); a.patch.set_alpha(0); fig.text(.84, .91, "peça torneada", ha="center", fontsize=9)
    fig.savefig(SAIDA/"nurbs.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.75]]), pad_inches=0); plt.close(fig)

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [malhas_asa, parametros, na_esfera, malha_bocal, c5_nurbs, c5_curvas, c5_asa, c5_param, c5_esfera]): f()
