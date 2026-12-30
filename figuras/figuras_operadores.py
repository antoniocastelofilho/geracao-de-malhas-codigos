"""Gera as figuras e os números do capítulo de operadores em superfícies."""
from figuras_nuvens import *
from laplace import laplaciano, curvatura, fluxo, taubin, edita
from otimo import qualidades, melhor_ponto, otimiza
from lloyd import lloyd
from remalha import remalha
from melhora3 import melhora3, diedros as diedros3
import pickle

toro = lambda x: np.hypot(np.hypot(x[:, 0], x[:, 1])-1, x[:, 2])-.4
def volta_a(f): return lambda x: projeta(f, np.atleast_2d(x), 3)[0]
def angulos(P, T):
    X, o = P[T], []
    for i in range(3): u, w = X[:, (i+1) % 3]-X[:, i], X[:, (i+2) % 3]-X[:, i]; o.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, w), axis=1), (u*w).sum(1))))
    return np.array(o)
def volume_sup(P, T): return np.einsum("ij,ij->", P[T[:, 0]], np.cross(P[T[:, 1]], P[T[:, 2]]))/6
def lados(T): return np.unique(np.sort(np.vstack([T[:, :2], T[:, 1:], T[:, ::2]]), 1), axis=0)
def relata(nome, P, T, f):
    a = angulos(P, T); g = np.bincount(lados(T).ravel()); E = np.linalg.norm(P[lados(T)[:, 0]]-P[lados(T)[:, 1]], axis=1); d = distancia_sup(f, P); b = distancia_sup(f, P[T].mean(1))
    print("%-26s v %d t %d chi %d ângulos %.1f a %.1f, média do menor %.1f, >30: %.1f%%, <10: %.1f%%, grau 6: %.0f%%, lados %.3f +- %.0f%%, dist vértices %.4f centros eqm %.5f máx %.4f" % (nome, len(P), len(T), euler(T), a.min(), a.max(), a.min(0).mean(), 100*(a.min(0) > 30).mean(), 100*(a.min(0) < 10).mean(), 100*(g == 6).mean(), E.mean(), 100*E.std()/E.mean(), d.max(), np.sqrt((b**2).mean()), b.max()), flush=True)

def superficies():
    D = {}; a, h, N = grade_caixa(40); P, T = map(np.array, cubos_marchantes(biela, a, h, N)); relata("biela, cubos", P, T, biela); D["biela"] = P, T
    for hh in (.08, .05): t = time.time(); Q, W = remalha(P, T, hh, volta_a(biela)); t = time.time()-t; relata("biela, remalhada %.2f" % hh, Q, W, biela); print("   %.1f s" % t); D["biela", hh] = Q, W
    P, T = map(np.array, cubos_marchantes(toro, (-1.53, -1.52, -.51), .1, (31, 31, 11))); Q, W = remalha(P, T, .1, volta_a(toro)); D["toro"] = (P, T), (Q, W)
    for n, (X, Y) in (("toro, cubos", (P, T)), ("toro, remalhado", (Q, W))):
        relata(n, X, Y, toro); c = np.hypot(X[:, 0], X[:, 1])-1; R = np.hypot(X[:, 0], X[:, 1]); ex = np.abs(.5*(1/.4+(c/.4)/R)); H = curvatura(X, Y); e = np.abs(H-ex)/ex; print("   curvatura: erro relativo mediano %.3f, 90%% %.3f, máximo %.3g" % (np.median(e), np.quantile(e, .9), e.max()), flush=True)
    pickle.dump(D, open("../saida/c14.pkl", "wb"))

def ruido():
    D = pickle.load(open("../saida/c14.pkl", "rb")); P, T = D["biela", .05]; g = np.random.default_rng(1); X = P+.01*g.normal(size=P.shape); v = volume_sup(P, T); o = {"com ruído": X}
    for n in (1, 2, 4, 8): o["fluxo %d" % n] = fluxo(X, T, 5e-4, n)
    for n in (5, 10, 20, 40): o["Taubin %d" % n] = taubin(X, T, n)
    for k, Y in o.items(): d = distancia_sup(biela, Y); A = angulos(Y, T); print("%-10s eqm %.4f máx %.4f volume %+.1f%% menor ângulo %.1f" % (k, np.sqrt((d**2).mean()), d.max(), 100*(volume_sup(Y, T)/v-1), A.min()), flush=True)
    D["ruido"] = o; pickle.dump(D, open("../saida/c14.pkl", "wb"))

def tres_lagos():
    P, S = lago(); f = sinal(P, S); h = lambda x: .05; A = ruppert(P, S, 25, lambda x: h(x)/3**.5)[:2]; V, R = divide_contorno(P, S, .05); B = avanco(V, R, h); Q, _ = arvore_lago(f, h); C = ajusta(*triangula(Q), f, .3); return {"refinamento": A, "frente": B, "quadtree": C}
def livres_de(T):
    c = {}
    for t in np.asarray(T).tolist():
        for i in range(3): e = frozenset((t[i], t[i-1])); c[e] = c.get(e, 0)+1
    b = {v for e, n in c.items() if n == 1 for v in e}; return sorted(set(np.unique(T).tolist())-b)
def media_controlada(P, T, livres, voltas):
    P = np.array(P, float); E = [[] for _ in P]
    for a, b, c in np.asarray(T).tolist(): E[a].append((b, c)); E[b].append((c, a)); E[c].append((a, b))
    for _ in range(voltas):
        for i in livres:
            L = P[E[i]]; q, m = qualidades(L, P[i])[0].min(), L[:, 0].mean(0)
            for s in (1, .5, .25):
                y = P[i]+s*(m-P[i])
                if qualidades(L, y)[0].min() > q: P[i] = y; break
    return P
def quali(P, T): P = np.asarray(P); T = np.asarray(T); a, b, c = (P[T[:, i]] for i in range(3)); A = (b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0]; return 2*3**.5*A/(((b-a)**2).sum(1)+((c-b)**2).sum(1)+((a-c)**2).sum(1))
def planas():
    for n, (P, T) in tres_lagos().items():
        P, T = np.array(P, float), np.array(T); L = livres_de(T); linha = lambda k, X, t: print("%-12s %-12s t %d ângulos %.1f a %.1f, q mín %.3f, q médio %.3f, 5%% piores %.3f, %.1f s" % (n, k, len(T), *extremos(X, T), quali(X, T).min(), quali(X, T).mean(), np.sort(quali(X, T))[:len(T)//20].mean(), t), flush=True)
        linha("original", P, 0); t = time.time(); linha("média", media_controlada(P, T, L, 10), time.time()-t); t = time.time(); linha("ótima", otimiza(P, T, L, 5), time.time()-t); X = otimiza(media_controlada(P, T, L, 10), T, L, 5); linha("média+ótima", X, 0)

def solidos():
    M = pickle.load(open("../saida/c12.pkl", "rb"))
    def nota3(n, P, T, t=0): D = diedros3(P, T); q = qual3(P, T); print("%-34s t %d diedros %.1f a %.1f, <10: %d, q mín %.3f médio %.3f, %.1f s" % (n, len(T), D.min(), D.max(), (D.min(1) < 10).sum(), q.min(), q.mean(), t), flush=True)
    for k in ("refinamento", "frente", "octree"):
        P, T, _ = M[k]; F = np.sort(np.vstack([np.delete(T, i, 1) for i in range(4)]), 1); F, c = np.unique(F, axis=0, return_counts=True); L = sorted(set(np.unique(T).tolist())-set(F[c == 1].ravel().tolist())); print(k, "livres", len(L)); nota3(k, P, T); t = time.time(); X = otimiza(P, T, L, 5); nota3("  ótima, só o interior", X, T, time.time()-t); nota3("  sorteio, com a superfície", M[k+"+"][0], T); nota3("  sorteio e depois ótima", otimiza(M[k+"+"][0], T, L, 3), T)
def qual3(P, T): X = P[T]; V = np.linalg.det(X[:, 1:]-X[:, :1])/6; s = sum(((X[:, i]-X[:, j])**2).sum(1) for i in range(4) for j in range(i)); return 12*np.cbrt(3*V)**2*np.sign(V)/s

def voronoi_central():
    g = np.random.default_rng(4); X = g.random((200, 2)); m = (np.indices((400, 400)).reshape(2, -1).T+.5)/400; D = {}; op = lambda X: triangulos(delaunay([tuple(p) for p in X]))
    for nome, w in (("uniforme", np.ones(len(m))), ("variável", np.exp(-6*np.hypot(*(m-(.3, .3)).T)))):
        Y, e = lloyd(X, m, w, 100); D[nome] = Y, e; T = op(Y); a = menor_angulo(Y, T); dentro = (np.abs(Y[T]-.5).max((1, 2)) < .42); print("Lloyd", nome, "energia 0, 10, 99:", e[0], e[10]/e[0], e[99]/e[0], "sempre desce", bool((np.diff(e) <= 1e-15).all()), "mediana do menor ângulo %.1f, pior longe da borda %.1f" % (np.median(a), a[dentro].min()))
    T = op(X); a = menor_angulo(X, T); dentro = (np.abs(X[T]-.5).max((1, 2)) < .42); print("inicial mediana %.1f pior %.1f" % (np.median(a), a[dentro].min())); D["inicial"] = X, []; return D

def c14_remalha():
    D = pickle.load(open("../saida/c14.pkl", "rb")); lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3))); fig = plt.figure(figsize=(L, 1.3)); 
    for j, (k, t) in enumerate((("biela", "cubos marchantes"), (("biela", .08), "refeita"))): a = fig.add_axes([.5*j, -.42, .5, 1.75], projection="3d"); pinta(a, *D[k], lw=.25, limites=lim, elev=55, azim=-80, zoom=1.12); a.patch.set_alpha(0); fig.text(.5*j+.33, .88, t, ha="center", fontsize=9)
    fig.savefig(SAIDA/"remalha.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.3]]), pad_inches=0); plt.close(fig)

def c14_ruido():
    D = pickle.load(open("../saida/c14.pkl", "rb")); T = D["biela", .05][1]; lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3))); fig = plt.figure(figsize=(L, 1.0))
    for j, (k, t) in enumerate((("com ruído", "com ruído"), ("fluxo 4", "fluxo de curvatura"), ("Taubin 20", "Taubin"))): a = fig.add_axes([j/3, -.42, 1/3, 1.6], projection="3d"); pinta(a, D["ruido"][k], T, lw=0, ec="none", limites=lim, elev=55, azim=-80, zoom=1.12); a.patch.set_alpha(0); fig.text(j/3+.2, .87, t, ha="center", fontsize=8.5)
    fig.savefig(SAIDA/"ruido.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.0]]), pad_inches=0); plt.close(fig)

def c14_edita():
    D = pickle.load(open("../saida/c14.pkl", "rb")); P, T = D["biela", .05]; fixa, move = np.flatnonzero(P[:, 0] < -.4), np.flatnonzero(P[:, 0] > .65); fig = plt.figure(figsize=(L, 1.45)); lim = (np.array((-1.55, -.75, -.35)), np.array((1.45, 1.1, .35)))
    for j, (g, t) in enumerate(((0, "original"), (35, "anel girado de 35°"), (70, "anel girado de 70°"))):
        r = np.radians(g); o = np.array((.1, 0, 0)); M = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]]); anc = np.r_[fixa, move]; alvo = np.vstack([P[fixa], o+(P[move]-o)@M.T]); Q = edita(P, T, anc, alvo) if g else P
        a = fig.add_axes([j/3, -.25, 1/3, 1.4], projection="3d"); pinta(a, Q, T, lw=0, ec="none", limites=lim, elev=60, azim=-90, zoom=1.15); a.patch.set_alpha(0); fig.text(j/3+1/6, .9, t, ha="center", fontsize=8.5); X = P[np.abs(P[:, 0]-.15) < .1]; Y = Q[np.abs(P[:, 0]-.15) < .1]; s = np.linalg.svd(Y-Y.mean(0))[1]; print("giro", g, "volume %+.1f%%" % (100*(volume_sup(Q, T)/volume_sup(P, T)-1)), "erro das âncoras %.4f" % (np.linalg.norm(Q[anc]-alvo, axis=1).max() if g else 0))
    fig.savefig(SAIDA/"edita.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.45]]), pad_inches=0); plt.close(fig)

def c14_estrela():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained"); V = np.array([(0, 0), (2.2, -.1), (2.5, 1.1), (1.45, .75), (1.2, 2.1), (-.1, 1.7)]); E = np.stack([V, np.roll(V, -1, 0)], 1); m = V.mean(0); y, q = melhor_ponto(E, m, 80); print("estrela: média", m, qualidades(E, m)[0].min(), "ótimo", y, q)
    for a, p, t in ((ax[0], m, "na média"), (ax[1], y, "no ótimo")):
        Q = qualidades(E, p)[0]
        for e, z in zip(E, Q): a.add_patch(plt.Polygon([*e, p], fc="#F6DAD8" if z <= 0 else "#DCEBF5", ec=AZUL, lw=.8))
        a.plot(*p, "o", color=VERM, ms=4, zorder=5); a.set_xlim(-.3, 2.7); a.set_ylim(-.3, 2.3); a.set_aspect("equal"); limpa(a, t+", $q=%s$" % ("%.2f" % Q.min()).replace(".", "{,}") if Q.min() > 0 else t)
    a = ax[2]; X, Y = np.meshgrid(np.linspace(-.3, 2.7, 160), np.linspace(-.3, 2.3, 140)); Z = np.array([qualidades(E, np.array(p))[0].min() for p in np.c_[X.ravel(), Y.ravel()]]).reshape(X.shape); a.contourf(X, Y, Z, levels=[.02, .1, .2, .3, .4, .5, .6, .7, .8], cmap="Blues"); a.contour(X, Y, Z, levels=[.02, .1, .2, .3, .4, .5, .6], colors="w", linewidths=.5); a.add_patch(plt.Polygon(V, fill=False, ec="k", lw=.8)); a.plot(*y, "o", color=VERM, ms=4); a.set_xlim(-.3, 2.7); a.set_ylim(-.3, 2.3); a.set_aspect("equal"); limpa(a, "regiões de qualidade"); salva(fig, "estrela14")

def c14_lloyd():
    D = voronoi_central(); fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained")
    for a, k, t in zip(ax, ("inicial", "uniforme", "variável"), ("200 pontos ao acaso", "100 passos", "densidade variável")): X = D[k][0]; malha(a, X, triangulos(delaunay([tuple(p) for p in X])).tolist(), lw=.45); a.set_xlim(-.02, 1.02); a.set_ylim(-.02, 1.02); a.set_aspect("equal"); limpa(a, t)
    salva(fig, "lloyd")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [superficies, ruido, planas, solidos, c14_remalha, c14_ruido, c14_edita, c14_estrela, c14_lloyd]): f()
