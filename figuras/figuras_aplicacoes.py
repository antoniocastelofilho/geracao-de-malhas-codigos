"""Gera as figuras e os números do capítulo de aplicações."""
from figuras_refinamento import *
from dados_frente import perfil
from adapta import marca, bissecta, area, lados
from reservatorio import Reservatorio, escolhe, volumes
from aerofolio import Aerofolio
from fratura import bloco, rocha, salto
from gota import Gota
from molas import altura
from move import move
import pickle, sys, time

# ---------------------------------------------------------------- reservatório
ILHA_A = np.pi*.13*.06
def fundo(X):
    """Profundidade da água, de pelo menos meio metro."""
    return np.maximum(NIVEL-cota(X), .5)
def mata(X):
    """Biomassa inventada, em mil toneladas por km2: capoeira e duas manchas de mata alta."""
    x, y = X.T; f = lambda a, b, r, s, th: np.hypot(((x-a)*np.cos(th)+(y-b)*np.sin(th))/r, (-(x-a)*np.sin(th)+(y-b)*np.cos(th))/s) < 1
    return 4.+16*(f(.95, 1.28, .42, .16, -.1) | f(2.35, .72, .5, .13, -.35) | f(3.2, 1.0, .16, .2, 0))
def malha_lago(esc=1.):
    P, S = lago(60, 24); P, T, S = ruppert(P, S, 25., lambda c: esc*(.012+.02*min(1, .4+abs(3.0-c[0])))); return limpa_nos(P, T, S)
def limpa_nos(P, T, S):
    P, T, S = np.array(P), np.array(T), np.array(S); u = np.unique(T); n = np.full(len(P), -1); n[u] = np.arange(len(u)); S = n[S]; return P[u], n[T], S[(S >= 0).all(1)]
def bocas(P, T, Q):
    h = fundo(P); E, V = lados(T); E = E[V[:, 1] < 0]; r = []
    for x in (.42, 3.55):
        k = np.abs(P[E][:, :, 0]-x).max(1) < 1e-9; w = np.zeros(len(P)); l = np.abs(np.diff(P[E[k]][:, :, 1], axis=1))[:, 0]
        for j in (0, 1): np.add.at(w, E[k][:, j], l*h[E[k][:, j]])
        r.append(Q*w/w.sum())
    return r
def reservatorio():
    Q, D, k = 1.728, .00864, 1/20; r = {}                       # hm3/dia (20 m3/s), km2/dia (0,1 m2/s), 1/dia
    for esc in (2., 1., .5):
        t0 = time.time(); P, T, S = malha_lago(esc); e, s = bocas(P, T, Q); R = Reservatorio(P, T, fundo(P), e, s, D); a = R.idade(); V = R.V.sum()
        A = area(P, T); m = np.bincount(T.ravel(), np.repeat(A/3, 3), len(P)); f = mata(P)*m; c = R.concentra(f, k); p = np.array((2.62, 1.0)); i = np.argmin(np.hypot(*(P-p).T)); w = np.zeros(len(P)); near = np.hypot(*(P-P[i]).T) < .05; w[near] = m[near]/m[near].sum(); g = R.influencia(w, k)
        x = escolhe(g, f, m, .5*(w@c)); c2 = R.concentra(f*(1-x), k); o = np.argsort(-mata(P)*1e6-np.random.default_rng(0).random(len(P))); alta = mata(P) > 10
        ca = R.concentra(f*~alta, k); perto = np.argsort(np.hypot(*(P-P[i]).T)); 
        ac = np.cumsum((g*f)[perto]); n = np.searchsorted(ac, .5*(w@c)); an = m[perto[:n]].sum()
        print("lago esc %.1f: vértices %d triângulos %d ângulo %.1f área %.3f volume %.3f V/Q %.3f saída média %.6f idade máx %.1f mediana %.1f min %.2e; toma c %.3f = g.f %.3f; depois %.3f; área limpa %.3f (%.1f%%) biomassa %.1f de %.1f; limpar a mata alta (%.3f km2) deixa %.3f; por proximidade %.3f km2; %.1f s" % (esc, len(P), len(T), extremos(P, T)[0], A.sum(), V, V/Q, (s@a)/Q, a.max(), np.median(a), a.min(), w@c, g@f, w@c2, x@m, 100*(x@m)/m.sum(), x@f, f.sum(), m[alta].sum(), w@ca, an, time.time()-t0), flush=True)
        from laplace import laplaciano; Z = laplaciano(P, T)[0].tocoo(); z = -Z.data[Z.row != Z.col]; print("   pesos negativos", (z < -1e-9).sum()//2, "menor", z.min().round(4), "vel máx (mm/s)", (np.abs(R.q.data)).max())
        # quanto da área tem água com mais de 60 dias
        print("   fração do volume com idade > V/Q: %.2f, > 2V/Q: %.2f" % (R.V[a > V/Q].sum()/V, R.V[a > 2*V/Q].sum()/V))
        r[esc] = dict(P=P, T=T, S=S, a=a, c=c, g=g, x=x, f=f, m=m, i=i, fi=R.fi, q=R.q, V=V)
    return r

# ---------------------------------------------------------------- asa
def malha_asa(n=60, fino=1.):
    X = perfil(n); m = 48; t = 2*np.pi*np.arange(m)/m; C = np.c_[.5+10*np.cos(t), 10*np.sin(t)]; P = [tuple(p) for p in np.vstack([X, C])]; N = len(X)
    S = [((i+1) % N, i) for i in range(N)]+[(N+i, N+(i+1) % m) for i in range(m)]; h = lambda c: fino*(.02+.22*min(np.hypot(X[::4, 0]-c[0], X[::4, 1]-c[1])))
    P, T, S = ruppert(P, S, 25., h); P, T, S = np.array(P), np.array(T), np.array(S); r = np.hypot(P[:, 0]-.5, P[:, 1])
    b = np.unique(S); longe = b[r[b] > 5]; viz = {}
    for u, v in S.tolist():
        if r[u] < 5: viz.setdefault(u, []).append(v); viz.setdefault(v, []).append(u)
    i0 = int(np.argmin(np.hypot(P[:, 0]-1, P[:, 1]))); a = max(viz[i0], key=lambda v: P[v, 1]); c = [i0, a]
    while True:
        p = [v for v in viz[c[-1]] if v != c[-2]][0]
        if p == i0: break
        c.append(p)
    return P, T, np.array(c), longe
def asa():
    r = {}
    for n, fino in ((40, 2.), (80, 1.), (160, .5)):
        t = time.time(); P, T, c, longe = malha_asa(n, fino); W = Aerofolio(P, T, c, longe); a = np.radians(4); G, F, M = W.forca(a, (.25, 0)); L = F@(-np.sin(a), np.cos(a)); print("asa n %d: vértices %d triângulos %d ângulo %.1f corpo %d; 4 graus: Cl por circulação %.4f por pressões %.4f arrasto %.5f momento 1/4 %.5f; inclinação %.3f por rad; %.1f s" % (n, len(P), len(T), extremos(P, T)[0], len(c), abs(2*G), L, F@(np.cos(a), np.sin(a)), M, L/np.sin(a), time.time()-t), flush=True); r[n] = P, T, c, longe
    P0, T, c, longe = r[80]; o = np.array((.4, 0)); a0 = np.radians(2.); W = Aerofolio(P0, T, c, longe); M1 = (W.forca(np.radians(1), o)[2]-W.forca(np.radians(-1), o)[2])/np.radians(2); K = 1.; qD = K/M1; print("momento por rad %.4f, qD %.4f" % (M1, qD)); r["qD"] = qD, M1; F = np.r_[c, longe]
    for q in (.2, .4, .6, .8, 1.1):
        th, P, H = 0., P0, [0.]
        for k in range(60):
            W.poe(P); novo = q*qD*W.forca(a0, o)[2]/K                # o corpo já está girado na malha
            d = novo-th; Rm = lambda g: np.array([[np.cos(g), np.sin(g)], [-np.sin(g), np.cos(g)]])   # nariz para cima
            X = P[c].copy(); alvo = lambda s: np.vstack([(X-o)@Rm(s*d).T+o, P[longe]]); P, s = move(P, T, F, alvo, altura, 1.); th = novo; H.append(th)
            if abs(d) < 1e-5 or th > np.radians(20) or s < 1: break
        print("q/qD %.1f: voltas %d torção %.4f graus, fórmula %.4f, razão das correções %.3f, menor ângulo %.1f" % (q, len(H)-1, np.degrees(th), 2*q/(1-q) if q < 1 else np.nan, (H[3]-H[2])/(H[2]-H[1]), extremos(P, T)[0]), flush=True); r[q] = H, P
    return r

# ---------------------------------------------------------------- fratura
def ciclo(fendas, nmax, uniforme=False, n=24, teta=.5):
    P, T = bloco(n, fendas); H = []
    while True:
        u, s, E, f = rocha(P, T, fendas); v = [2*(f*u)[np.unique(E[(P[E][:, :, 0] == c).all(1)])].sum()*(1 if c else 2) for c in fendas]
        H.append((len(P), sum(v[:1])+0*1., v))
        if len(P) > nmax: return P, T, u, s, E, H
        M = range(len(T)) if uniforme else marca(salto(P, T, s, fendas), teta); P, T = bissecta(P, T, M)
        if uniforme: P, T = bissecta(P, T, range(len(T)))
def fratura():
    r = {}; ex = 2*np.pi
    for uni, nm in ((True, 30000), (False, 30000)):
        t = time.time(); R = ciclo((0,), nm, uni); H = R[-1]; print("uma fenda", "uniforme" if uni else "adaptada", [(a, round(b, 4), round((ex-b)/ex, 5)) for a, b, _ in H[::1 if uni else 4]], "%.0f s" % (time.time()-t), flush=True); r["uni" if uni else "ada"] = R
    for s in (8, 4, 2, 1):
        t = time.time(); R = ciclo((0, s), 40000); v = np.array(R[-1][-1][2]); w = np.array(R[-1][-4][2]); print("três fendas, distância", s, "volumes / isolada: meio %.4f lado %.4f total %.4f" % (*(v/ex), (v[0]+2*v[1])/ex), "antes", (w/ex).round(4), "vértices", len(R[0]), "%.0f s" % (time.time()-t), flush=True); r[s] = R
    r["desenho"] = ciclo((0, 2), 1700); return r

# ---------------------------------------------------------------- gota
def malha_gota(n):
    t = 2*np.pi*np.arange(n)/n; X = np.c_[np.cos(t), np.sin(t)]; h = 2*np.pi/n
    for q in (.62, .7, .8, .9, 1., 1.2, 1.5):
        P, T, S = ruppert([tuple(p) for p in X], [(i, (i+1) % n) for i in range(n)], 25., lambda c: q*h*(1+1.2*max(0, 1-math.hypot(*c))))
        if len(np.unique(S)) == n: P, T, S = limpa_nos(P, T, S); return P, T
    raise ValueError("contorno dividido")
def forma_gota(P, T, n, e, m=2):
    t = np.arctan2(P[:n, 1], P[:n, 0]); X = (1+e*np.cos(m*t))[:, None]*P[:n]; X /= np.sqrt(np.sum(X[:, 0]*np.roll(X[:, 1], -1)-X[:, 1]*np.roll(X[:, 0], -1))/2/np.pi); return move(P, T, np.arange(n), lambda s: P[:n]+s*(X-P[:n]), altura, .25)[0]
def gota():
    r = {}; T0 = 2*np.pi/6**.5
    for n, e, cons, voltas in ((40, .02, True, 1), (80, .02, True, 1), (120, .02, True, 1), (80, .02, False, 1), (80, .1, True, 1), (80, .2, True, 1), (80, .3, True, 3), (80, .3, False, 3), (120, .3, True, 1)):
        P, T = malha_gota(n); G = Gota(forma_gota(P, T, n, e), T, n, cons); N = {40: 100, 80: 250, 120: 450}[n]; dt = T0/N; H = [(0, *G.medidas())]; F = [G.P]; t = time.time()
        try:
            for k in range(int(voltas*N*1.25)):
                G.passo(dt)
                if not .5 < G.medidas()[0]/np.pi < 2: raise ValueError("a área explodiu")
                H.append(((k+1)*dt, *G.medidas())); F.append(G.P) if k % (N//20) == N//20-1 else None
        except Exception as ex: print("parou", k*dt/T0, ex)
        H = np.array(H)
        # período: do primeiro mínimo ao dobro, por parábola
        j = np.argmin(H[:int(.8*N), 3]); q = np.polyfit(H[j-3:j+4, 0]-H[j, 0], H[j-3:j+4, 3], 2); per = 2*(H[j, 0]-q[1]/2/q[0])/T0
        print("gota n %d e %.2f %s: vértices %d; período/linear %.4f; área %.6f a %.6f (varia %.2e); energia varia %.2e; menor ângulo %.1f; %.0f s" % (n, e, "conserva" if cons else "média", len(P), per, H[0, 1], H[-1, 1], (H[-1, 1]-H[0, 1])/H[0, 1], np.ptp(H[:, 2])/(H[0, 2]-2*np.pi*(H[0,1]/np.pi)**.5), min(extremos(p, T)[0] for p in F), time.time()-t), flush=True); r[n, e, cons] = H, F, T, n
    return r

# ---------------------------------------------------------------- exame
RAMOS = [((.5, .5, -.2), (.5, .5, .38), .1), ((.5, .5, .38), (.25, .42, .66), .072), ((.5, .5, .38), (.76, .56, .62), .072), ((.25, .42, .66), (.12, .3, .9), .05), ((.25, .42, .66), (.33, .56, .92), .05), ((.76, .56, .62), (.66, .72, .9), .05), ((.76, .56, .62), (.9, .42, .88), .05)]
def vaso(X):
    """Um pedaço de vaso com ramos, inventado: união suave de tubos."""
    X = np.atleast_2d(X); s = 0
    for a, b, r in RAMOS:
        a, b = np.array(a), np.array(b); t = np.clip((X-a)@(b-a)/((b-a)@(b-a)), 0, 1); s = s+np.exp(-(np.linalg.norm(X-a-t[:, None]*(b-a), axis=1)-r)/.012)
    return -.012*np.log(np.maximum(s, 1e-300))
def imagem(N, ruido=.12, semente=0):
    from scipy.ndimage import gaussian_filter
    h = 1/N; g = (np.arange(N)+.5)*h; X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3); d = 1/(1+np.exp(np.clip(vaso(X)/(.35*h), -50, 50))).reshape(N, N, N); return d+ruido*np.random.default_rng(semente).normal(size=d.shape)
def troca(P, K, casca, beta, raiz):
    """Calor que entra pela raiz, com u = 1 nela e perda beta*u no resto da casca; e a área da casca."""
    from scipy.sparse import coo_matrix; from scipy.sparse.linalg import splu, spsolve, cg; F = casca[~raiz[casca].all(1)]; n = len(P); X = P[F]
    if F.shape[1] == 4: F = np.vstack([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); X = P[F]
    A = np.linalg.norm(np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]), axis=1)/2; m = np.repeat(A/12, 9)*np.tile((np.ones((3, 3))+np.eye(3)).ravel(), len(F)); M = K+beta*coo_matrix((m, (np.repeat(F, 3, 1).ravel(), np.tile(F, (1, 3)).ravel())), (n, n)).tocsr()
    r = ~raiz; b = -np.asarray(M[r][:, raiz].sum(1)).ravel(); D = M[r][:, r].tocsr(); from scipy.sparse import diags; u = np.ones(n); u[r], ok = cg(D, b, rtol=1e-9, M=diags(1/D.diagonal()), maxiter=8000); assert ok == 0; return (M@u)[raiz].sum(), A.sum(), u
def rigidez3(P, T):
    from molas import gradientes; from scipy.sparse import coo_matrix; G = gradientes(P, T); v = np.abs(np.linalg.det(P[T[:, 1:]]-P[T[:, :1]]))/6; K = np.einsum("tia,tja,t->tij", G, G, v); return coo_matrix((K.ravel(), (np.repeat(T, 4, 1).ravel(), np.tile(T, (1, 4)).ravel())), (len(P),)*2).tocsr(), v.sum()
def exame():
    from kuhn import grade as gradek; from recheio import recheio; from chimera3 import rigidez; from voxels import faces, cubinhos, casca_quad, casca_tri; from scipy.ndimage import gaussian_filter, map_coordinates, label; r = {}
    def com_tetras(f, N, passo=1):
        h = passo/N; V, S = gradek((0., 0., 0.), h, (N//passo,)*3); P, T = recheio(f, V, S); K, v = rigidez3(P, T); C = casca_tri(T); return P, T, K, v, C
    for N in (48, 96):
        t = time.time(); P, T, K, v, C = com_tetras(vaso, N); z = P[:, 2] < 1e-9; o = [troca(P, K, C, b, z)[:2] for b in (.3, 3., 30.)]; print("forma exata, grade %d: tetraedros %d volume %.5f área %.4f calor %s; %.0f s" % (N, len(T), v, o[0][1], [round(x[0], 4) for x in o], time.time()-t), flush=True); r["exata", N] = v, o
    for N in (32, 64, 96):
        I = imagem(N); J = gaussian_filter(I, .8); t = time.time()
        for nome, Z in (("limpa", imagem(N, 0)), ("ruído", I), ("filtrada", J)):
            B = Z > .5; q, k = label(B); B1 = q == 1+np.argmax(np.bincount(q.ravel())[1:]); print("imagem %d %s: cubinhos %d pedaços %d volume %.5f área %.4f" % (N, nome, B1.sum(), k, B1.sum()/N**3, faces(B1)/N**2))
        P, H = cubinhos(B1, np.zeros(3), 1/N); z = P[:, 2] < 1e-9; K = rigidez(P, H); o = [troca(P, K, casca_quad(H), b, z)[:2] for b in (.3, 3., 30.)]; print("   cubinhos: vértices %d área sem a raiz %.4f calor %s" % (len(P), o[0][1], [round(x[0], 4) for x in o]), flush=True)
        f = lambda X: .5-map_coordinates(J, (np.asarray(X)*N-.5).T, order=1, mode="nearest"); P2, T2, K2, v2, C2 = com_tetras(f, N); 
        from scipy.sparse.csgraph import connected_components; k, q = connected_components(K2); q = q == np.argmax(np.bincount(q)); print("   pedaços da malha", k); T2 = T2[q[T2[:, 0]]]; u, T2 = np.unique(T2, return_inverse=True); P2, T2 = P2[u], T2.reshape(-1, 4); K2, v2 = rigidez3(P2, T2); C2 = casca_tri(T2)
        z2 = P2[:, 2] < 1e-9; o2 = [troca(P2, K2, C2, b, z2)[:2] for b in (.3, 3., 30.)]; print("   malha: vértices %d tetraedros %d volume %.5f área %.4f calor %s; %.0f s" % (len(P2), len(T2), v2, o2[0][1], [round(x[0], 4) for x in o2], time.time()-t), flush=True); r[N] = dict(I=I, J=J, P=P, H=H, P2=P2, T2=T2, C2=C2, o=o, o2=o2)
    return r

# ---------------------------------------------------------------- desenhos
from matplotlib.collections import PolyCollection, LineCollection
def le20(): return pickle.load(open(SAIDA/"c20.pkl", "rb"))
AGUA = matplotlib.colors.LinearSegmentedColormap.from_list("a", ["#EAF3FA", "#6FA8D0", "#0B4F82"]); FOGO = matplotlib.colors.LinearSegmentedColormap.from_list("f", ["#F7F3EA", "#E8A860", "#8C2D04"])
def tri(a, P, T, lw=.25, cor=AZUL, fc="none"): a.add_collection(PolyCollection(P[T], fc=fc, ec=cor, lw=lw)); a.autoscale_view(); a.set_aspect("equal")
def barra(fig, m, a, t): c = fig.colorbar(m, cax=a.inset_axes([1.05, .12, .025, .76])); c.ax.tick_params(labelsize=7, length=2); c.set_label(t, fontsize=7.5); c.outline.set_visible(False)
def contorno(a, P, S, lw=.7): a.add_collection(LineCollection(P[S], colors="k", lw=lw))
def apl_lago():
    r = le20()["reservatorio"][1.]; P, T = r["P"], r["T"]; fig, ax = plt.subplots(3, 1, figsize=(L*.86, 4.7), layout="constrained")
    for a, v, m, t in ((ax[0], r["a"], AGUA, "idade da água (dias)"), (ax[1], mata(P[T].mean(1)), matplotlib.colors.ListedColormap(["#EDF2E3", "#5E8C4A"]), None), (ax[2], r["g"]/r["g"].max(), FOGO, "influência na tomada")):
        k = a.tripcolor(*P.T, T, v, cmap=m, shading="gouraud" if len(v) == len(P) else "flat", rasterized=True); contorno(a, P, r["S"]); limpa(a); a.set_xlim(.38, 3.6)
        if t: barra(fig, k, a, t)
    q = r["fi"]; ax[0].tricontour(*P.T, T, q, 14, colors="w", linewidths=.4); ax[1].add_collection(PolyCollection(P[T][(r["x"][T] > .5).all(1)], fc=LAR, ec="none")); y = P[r["i"]]
    for a in ax[1:]: a.plot(*y, "o", color="k", ms=4, mfc="w", mew=1.2)
    letra(ax[1], y, "tomada", (22, 9), fontsize=7.5); letra(ax[0], (.42, .95), "rio", (-9, 0), fontsize=7.5, rotation=90); letra(ax[0], (3.55, 1.0), "barragem", (8, 0), fontsize=7.5, rotation=90); ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#5E8C4A"), plt.Rectangle((0, 0), 1, 1, fc="#EDF2E3", ec="#999999", lw=.4), plt.Rectangle((0, 0), 1, 1, fc=LAR)], labels=["mata alta", "capoeira", "retirar"], loc="center left", bbox_to_anchor=(1., .5), fontsize=7.5); salva(fig, "apl_lago")
def apl_asa():
    r = le20()["asa"]; P0, T, c, longe = r[80]; fig, ax = plt.subplots(1, 2, figsize=(L, 2.), layout="constrained", width_ratios=[1.25, 1]); a = ax[0]; H, P = r[.8]; W = Aerofolio(P, T, c, longe); g = W.forca(np.radians(2), (.4, 0)); 
    print("primeira volta/(1-q):", [(q, round(np.degrees(r[q][0][1])/(1-q), 3)) for q in (.2, .4, .6, .8)])
    A_ = np.array([W.dn[0, 2:]+W.dn[-1, 2:], W.R[2:]-(-1, 0)]); al = np.array([np.cos(np.radians(2)), np.sin(np.radians(2))]); k = np.linalg.solve(A_, -np.array([W.dn[0, :2]+W.dn[-1, :2], W.R[:2]])@al); psi = W.Y@np.r_[al, k]; tri(a, P, T, .22, "#9DBBD3"); a.tricontour(*P.T, T, psi, np.arange(-1.2, 1.21, .1)+1e-3, colors=AZUL, linewidths=.7, linestyles="-"); a.fill(*P[c].T, fc="#F3C99B", ec="k", lw=.8); X = P0[c]; a.plot(*np.r_[X, X[:1]].T, color="k", lw=.6, ls=":"); a.plot(*P[c][0:1].T, alpha=0); a.set_xlim(-.75, 1.75); a.set_ylim(-.95, .95); limpa(a); a = ax[1]
    for q, cor, ls, m, (x, y) in ((.4, CINZA, ":", "^", (10, 1.05)), (.6, VERDE, "-.", "s", (17, 2.65)), (.8, AZUL, "-", "o", (15, 8.)), (1.1, VERM, "--", "v", (5.6, 11.))): h = np.degrees(r[q][0]); a.plot(h, color=cor, ls=ls, marker=m, ms=2.4, lw=1, markevery=2); a.text(x, y, ("%.1f" % q).replace(".", "{,}").join(("$", r"\,q_D$")), fontsize=7.5, color=cor)
    a.set_ylim(0, 12); a.set_xlim(0, 26); a.set_xlabel("voltas do ciclo"); a.set_ylabel("torção (graus)"); salva(fig, "apl_asa")
def apl_fratura():
    r = le20()["fratura"]; fig = plt.figure(figsize=(L, 4.1), layout="constrained"); G = fig.add_gridspec(2, 2, height_ratios=[1.15, 1]); a = fig.add_subplot(G[0, 0]); P, T, u, s, E, H = r["desenho"]; Q = P[T]; c = Q.mean(1); k = (c[:, 0] < 3.6) & (c[:, 1] < 2.1); tri(a, P, T[k], .2); 
    for x in (0, 2): a.plot([x, x], [0, 1], color=VERM, lw=1.6)
    a.plot([-.05, 3.6], [0, 0], color="k", lw=1.6); a.set_xlim(-.1, 3.5); a.set_ylim(-.08, 2); limpa(a, "a malha adaptada")
    a = fig.add_subplot(G[0, 1])
    for sx in (1, -1):
        for sy in (1, -1):
            X = (P+.22*u)*(sx, sy); a.add_collection(PolyCollection(X[T[k]], facecolors="#DCD6CB", ec="none", antialiased=False)); e = (P[E][:, :, 1].max(1) <= 1); a.add_collection(LineCollection(X[E[e]], colors=VERM, lw=.9))
    a.set_xlim(-3.3, 3.3); a.set_ylim(-1.7, 1.7); limpa(a, "a abertura, exagerada"); a.plot([-3.3, 3.3], [0, 0], color="k", lw=.8)
    a = fig.add_subplot(G[1, 0]); ref = r["ada"][-1][-1][1]+(r["ada"][-1][-1][1]-r["ada"][-1][-4][1])/7; print("referência", ref, 2*np.pi)
    for uni, cor, m, t in ((True, LAR, "s", "tudo dividido"), (False, AZUL, "o", "adaptada")): h = r["uni" if uni else "ada"][-1]; n = np.array([q[0] for q in h]); e = 1-np.array([q[1] for q in h])/ref; print(t, [(int(x), round(float(y), 5)) for x, y in zip(n, e)]); z = n < 2e4 if not uni else n > 0; a.loglog(n[z], e[z], color=cor, marker=m, ms=3, lw=1, label=t)
    a.set_xlabel("vértices"); a.set_ylabel("erro do volume"); a.legend(fontsize=7.5); a = fig.add_subplot(G[1, 1]); d = [1, 2, 4, 8]; V = np.array([r[x][-1][-1][2] for x in d])/ref; print("volumes/isolada", V.round(4)); a.plot(d, V[:, 1], color=AZUL, marker="o", ms=3.5, lw=1.1); a.plot(d, V[:, 0], color=VERM, marker="s", ms=3.5, lw=1.1, ls="--"); a.set_xscale("log", base=2); a.set_xticks(d, d); a.set_ylim(0, 1.05); a.annotate("de fora", (2, V[1, 1]), xytext=(-6, 7), textcoords="offset points", fontsize=7.5, color=AZUL, ha="right"); a.annotate("do meio", (2, V[1, 0]), xytext=(6, -9), textcoords="offset points", fontsize=7.5, color=VERM); a.set_xlabel("distância entre fendas"); a.set_ylabel("volume, em relação ao isolado"); salva(fig, "apl_fratura")
def apl_gota():
    r = le20()["gota"]; H, F, T, n = r[80, .3, True]; H2, F2, _, _ = r[80, .3, False]; fig = plt.figure(figsize=(L, 2.95), layout="constrained"); G = fig.add_gridspec(2, 1, height_ratios=[1, .95]); s = G[0].subgridspec(1, 5); 
    for i, k in enumerate((0, 5, 11, 16, 21)): a = fig.add_subplot(s[i]); tri(a, F[k], T, .25); a.plot(*np.r_[F[k][:n], F[k][:1]].T, color="k", lw=.8); a.set_xlim(-1.45, 1.45); a.set_ylim(-1.4, 1.4); limpa(a, "$t=%s$" % ("%.2f" % (k*12/250)).replace(".", "{,}"))
    T0 = 2*np.pi/6**.5; a = fig.add_subplot(G[1]); a.plot(H[:, 0]/T0, 100*(H[:, 1]/np.pi-1), color=AZUL, lw=1.3); k = H2[:, 1]/np.pi-1 < .1; a.plot(H2[k, 0]/T0, 100*(H2[k, 1]/np.pi-1), color=VERM, ls="--", lw=1.1); a.annotate("fluxo do resíduo", (2.6, 0), xytext=(0, 5), textcoords="offset points", color=AZUL, fontsize=7.5, ha="center"); a.annotate("gradiente médio", (H2[k, 0][-1]/T0, 100*(H2[k, 1][-1]/np.pi-1)), xytext=(7, -4), textcoords="offset points", color=VERM, fontsize=7.5); a.set_xlabel("tempo, em períodos da teoria linear"); a.set_ylabel("variação da área (%)"); a.set_ylim(-1.6, 1.); a.set_xlim(0, 3.7); print("última variação", 100*(H2[k, 1][-1]/np.pi-1), H2[k, 0][-1]/T0); salva(fig, "apl_gota")
def sombra(a, P, F, cor, v=(18, -60), lw=0):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection; X = P[F]; n = np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]+1e-30; c0 = P.mean(0); l = np.array((.35, -.75, .55)); l /= np.linalg.norm(l); b = .42+.58*np.abs(n@l); rgb = np.array(matplotlib.colors.to_rgb(cor)); c = np.clip(b[:, None]*rgb, 0, 1); a.add_collection3d(Poly3DCollection(X, facecolors=c, edgecolors=c, lw=lw or .1)); a.view_init(*v); a.set_axis_off(); a.set_xlim(.12, .88); a.set_ylim(.12, .88); a.set_zlim(.04, .92); a.set_box_aspect((1, 1, 1.16), zoom=1.35)
def apl_exame():
    from voxels import casca_quad, casca_tri; r = le20()["exame"][64]; fig = plt.figure(figsize=(L, 1.95)); a = fig.add_axes([0, .04, .31, .84]); a.imshow(r["I"][:, 32, :].T, origin="lower", cmap="gray", vmin=-.3, vmax=1.3, interpolation="nearest", rasterized=True); a.axis("off"); a.set_title("um corte da imagem", pad=4)
    for x, (P, F), cor, t in ((.33, (r["P"], casca_quad(r["H"])), "#E0A070", "os cubinhos"), (.67, (r["P2"], casca_tri(r["T2"])), "#8FB8D8", "a malha")): a = fig.add_axes([x, -.06, .33, 1.], projection="3d"); a.set_rasterized(True); sombra(a, P, F, cor); fig.text(x+.165, .915, t, ha="center", fontsize=9)
    salva(fig, "apl_exame")
def apl_ideia():
    D = le20(); fig, ax = plt.subplots(1, 4, figsize=(L, 1.3), layout="constrained", width_ratios=[1.75, 1.3, 1, 1.05]); r = D["reservatorio"][2.]; tri(ax[0], r["P"], r["T"], .25); contorno(ax[0], r["P"], r["S"], .7); limpa(ax[0], "um lago")
    P, T, c, longe = D["asa"][40]; a = ax[1]; tri(a, P, T, .25); a.fill(*P[c].T, fc="#F3C99B", ec="k", lw=.7); a.set_xlim(-.4, 1.4); a.set_ylim(-.62, .62); limpa(a, "uma asa"); P, T, u, s, E, H = D["fratura"]["desenho"]; a = ax[2]; c = P[T].mean(1); tri(a, P, T[(c[:, 0] < 1.2) & (c[:, 1] < 1.8)], .22); a.plot([0, 0], [0, 1], color=VERM, lw=1.6); a.set_xlim(-.04, .8); a.set_ylim(.6, 1.4); limpa(a, "uma fenda"); H, F, T, n = D["gota"][80, .3, True]; a = ax[3]; tri(a, F[0], T, .25); a.plot(*np.r_[F[0][:n], F[0][:1]].T, color="k", lw=.8); limpa(a, "uma gota"); salva(fig, "apl_ideia")

if __name__ == "__main__":
    contas = ["reservatorio", "asa", "fratura", "gota", "exame"]; G20 = SAIDA/"c20.pkl"
    for f in sys.argv[1:] or contas+["apl_ideia", "apl_lago", "apl_asa", "apl_fratura", "apl_gota", "apl_exame"]:
        v = globals()[f]()
        if f in contas: A = pickle.load(open(G20, "rb")) if G20.exists() else {}; pickle.dump({**A, f: v}, open(G20, "wb"))
