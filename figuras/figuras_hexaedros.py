"""Gera as figuras e os números do capítulo de hexaedros e camada limite.
Usa as malhas que figuras_tetraedros.py (malhas) e figuras_operadores.py (superficies) guardam em saida/."""
from figuras_passeio import *
from hexa import *
from hexa import bordo as bordo6, grade as grade6, nota as nota6
from camada import *
from molas import gradientes
from recheio import orienta
from marcha import corta as corta4
from kuhn import grade as grade4
import itertools

tetra4 = lambda P, T: np.linalg.det(P[T[:, 1:]]-P[T[:, :1]])/6
proj = lambda x: projeta(biela, np.atleast_2d(x), 25)
def relata6(nome, P, H): s = nota6(P, H); C = coeficientes(P[H]); print("%-26s vértices %d células %d nota mín %.3f 5%% piores %.3f média %.3f; todos os 27 > 0: %d; cantos ruins %d" % (nome, len(P), len(H), s.min(), np.sort(s)[:max(1, len(s)//20)].mean(), s.mean(), (C.reshape(len(H), -1) > 0).all(1).sum(), (s <= 0).sum()), flush=True)

def contraexemplo():
    """Hexaedro com os oito cantos positivos e jacobiano negativo por dentro."""
    g = np.random.default_rng(0); m = (0, 9); t = np.linspace(0, 1, 9); B = np.stack([(1-t)**2, 2*t*(1-t), t*t]); melhor = None
    for lote in range(200):
        X = CUBO+g.integers(-3, 4, (4000, 8, 3))/4; C = coeficientes(X); J = np.einsum("mijk,ia,jb,kc->mabc", C, B, B, B).reshape(len(X), -1); c = C[:, ::2, ::2, ::2].reshape(len(X), -1).min(1); z = np.where(c > .2, (J < 0).mean(1), 0); k = z.argmax()
        if z[k] > 0 and (melhor is None or z[k] > melhor[0]): melhor = z[k], X[k], c[k], J[k].min()
    for a in range(0, 181, 30):         # o topo girado
        w = np.radians(a); R = np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]]); X = CUBO-.5; X[4:, :2] = X[4:, :2]@R.T; C = coeficientes(X[None])[0]; print("giro", a, "canto %.3f meio %.3f menor coef %.3f" % (C[::2, ::2, ::2].min(), np.einsum("ijk,ia,jb,kc->abc", C, B, B, B).min(), C.min()))
    print("contraexemplo", melhor); return melhor

def melhora6(P, H, sup, projeta, voltas=3):
    """Posição ótima com os tetraedros dos cantos; os vértices da superfície voltam a ela."""
    P = P.copy(); T = quinas(H); lado = [[] for _ in P]; par = ((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)); sup = set(sup.tolist())
    for t in T.tolist():
        for i, f in zip(t, par): lado[i].append([t[k] for k in f])
    for _ in range(voltas):
        for i in range(len(P)):
            E = P[lado[i]]; y, q = melhor_ponto(E, P[i], 50); q0 = qualidades(E, P[i])[0].min()
            for s in (1, .5, .25):
                z = P[i]+s*(y-P[i]); z = projeta(z)[0] if i in sup else z
                if qualidades(E, z)[0].min() > q0: P[i] = z; break
    return P

G2 = (.5-3**-.5/2, .5+3**-.5/2)
def calor6(P, H):
    """Temperatura na biela com hexaedros trilineares e oito pontos por célula."""
    n = len(P); K = np.zeros((len(H), 8, 8)); X = P[H]; s = np.array((-1., 1.)); V = 0
    for p in itertools.product(G2, repeat=3):
        q = np.array([(1-t, t) for t in p]); f = [q[d][CUBO[:, d]] for d in range(3)]; g = np.stack([s[CUBO[:, 0]]*f[1]*f[2], f[0]*s[CUBO[:, 1]]*f[2], f[0]*f[1]*s[CUBO[:, 2]]], 1); J = np.einsum("vd,mve->mde", g, X); D = np.einsum("mde,ve->mvd", np.linalg.inv(J), g); w = np.linalg.det(J)/8; K += np.einsum("mvd,mud,m->mvu", D, D, w); V += w.sum()
    S = coo_matrix((K.ravel(), (np.repeat(H, 8, 1).ravel(), np.tile(H, (1, 8)).ravel())), (n, n)).tocsr(); B = np.unique(bordo6(H)); r = lambda c, R, q: B[np.hypot(P[B, 0]-c, P[B, 1]) < R-q*np.cos(np.pi/4)]; a, b = r(.95, .28, .13), r(-.85, .45, .17); u = np.zeros(n); u[a] = 1; l = np.setdiff1d(np.arange(n), np.r_[a, b]); u[l] = splu(S[l][:, l].tocsc()).solve(-(S[l][:, a]@u[a])); return u, u@(S@u), V

def solidos6():
    M = pickle.load(open("../saida/c12.pkl", "rb")); P, T = M["refinamento+"][:2]; Q, H = em_quatro(P, T); relata6("tetraedros em quatro", Q, H); u, q, v = calor6(Q, H); print("   calor %.5f volume %.4f" % (q, v)); D = {"quatro": (Q, H)}
    R = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1.)]); R = R if np.linalg.det(R[1:]-R[0]) > 0 else R[[0, 2, 1, 3]]; relata6("tetraedro regular", *em_quatro(R, np.array([(0, 1, 2, 3)])))
    for h in (.06, .04, .03):
        a = np.array((-1.62, -.81, -.36)); N = np.ceil(np.array((3.12, 1.62, .72))/h).astype(int); t = time.time(); P, H = grade6(biela, a, h, N, .4); n0 = len(H); F = bordo6(H); P, H, sup = reveste(P, H, proj); relata6("grade %.2f, %d cubos" % (h, n0), P, H); t1 = time.time()-t; t = time.time(); P = melhora6(P, H, sup, proj, 6 if h > .03 else 4); relata6("   melhorada", P, H); u, q, v = calor6(P, H); U, c = folhas(H); print("   calor %.5f volume %.4f, folhas %d, chi do bordo %d, faces %d, tempos %.1f %.1f" % (q, v, len(np.unique(c)), len(np.unique(F))-len(F), len(bordo6(H)), t1, time.time()-t), flush=True); D["grade", h] = P, H, sup
    return D

def parede():
    """Quantas camadas: erro da interpolação de exp(-y/eps) em [0, 1]."""
    def erro(y, e): a, b = y[:-1], y[1:]; h = b-a; c = np.exp(-a/e); d = np.exp(-b/e); m = (c-d)/h; s = np.clip(-e*np.log(np.maximum(m*e, 1e-300)), a, b); return (c-m*(s-a)-np.exp(-s/e)).max()
    for e in (1e-2, 1e-3, 1e-4, 1e-5):
        for r in (1.5, 1.3, 1.2, 1.1):
            n = math.ceil(math.log(1+1/e)/math.log(r)); y = np.r_[0, alturas((r-1)*e, r, n)]; y = y/y[-1] if False else np.minimum(y, 1); E = erro(y, e); N = math.ceil(1/(e*math.sqrt(8*E))); print("eps %.0e r %.1f camadas %d erro %.2e cota %.2e; uniforme com o mesmo erro %d" % (e, r, n, E, (r-1)**2/2/math.e, N))

def reacao(P, T, dentro, fora, e):
    """-e^2 lap u + u = 0, u = 1 na parede e 0 na borda de fora; devolve a energia, igual ao fluxo pela parede."""
    G = gradientes(P, T); V = abs(tetra4(P, T)); K = e*e*np.einsum("tik,tjk,t->tij", G, G, V)+V[:, None, None]/20*(1+np.eye(4)); n = len(P); S = coo_matrix((K.ravel(), (np.repeat(T, 4, 1).ravel(), np.tile(T, (1, 4)).ravel())), (n, n)).tocsr(); u = np.zeros(n); u[dentro] = 1; l = np.setdiff1d(np.unique(T), np.r_[dentro, fora]); u[l] = splu(S[l][:, l].tocsc()).solve(-(S[l][:, dentro]@u[dentro])); return u, u@(S@u)
def crescer():
    D = pickle.load(open("../saida/c14.pkl", "rb")); P, T = D["biela", .08]; O = {}
    for v in (0, 5): Dn, r = direcoes(P, T, v); s = alcance(P, T, Dn); print("superfície", len(P), len(T), "voltas", v, "folga mínima %.3f" % r.min(), "alcance mínimo %.3f mediana %.3g" % (s.min(), np.median(s)), flush=True); O[v] = Dn, s
    Dn = O[5][0]; ar = np.linalg.norm(np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]), axis=1).sum()/2; e = .001; tot = .1; n = len(P); print("área", ar)
    for nome, s in [("uniforme %d" % m, tot*np.arange(1, m+1)/m) for m in (1, 4, 16, 64)]+[("geom r %.2f" % r, None) for r in (1.5, 1.3, 1.2, 1.1)]:
        if s is None: r = float(nome.split()[-1]); m = math.ceil(math.log(1+tot/e)/math.log(r)); s = alturas(1, r, m); s = tot*s/s[-1]
        X, W = prismas(P, T, Dn, s); K = orienta(X, corta(W)); V = tetra4(X, K); casca_ = volume_sup(X[-n:], T)-volume_sup(P, T); assert abs(V.sum()/casca_-1) < 2e-3, (V.sum(), casca_); u, q = reacao(X, K, np.arange(n), np.arange(len(X)-n, len(X)), e); print("%-14s camadas %d primeira %.2e prismas %d volumes min %.1e fluxo/(e*área) %.4f" % (nome, len(s), s[0], len(W), V.min(), q/(e*ar)), flush=True)
    return O

def hibrida(alt=.06, hs=.07, hv=.19, voltas=4):
    """Primeiro o lado de fora, com refinamento de Delaunay até a superfície paralela biela = alt; depois as camadas, dela até a biela."""
    from figuras_tetraedros import biela1, refina3, compacta, bordo as bt; eixos_ = np.array((1.95, 1.05, .72)); cen = np.array((-.07, 0, 0)); g1 = lambda p: (math.sqrt(sum(((x-c)/e)**2 for x, c, e in zip(p, cen, eixos_)))-1)*.72; f = lambda p: max(alt-biela1(p), g1(p)); G = lambda x: (np.linalg.norm((np.atleast_2d(x)-cen)/eixos_, axis=1)-1)*.72; X = []
    for fun, d in ((lambda x: biela(x)-alt, .11), (G, .3)):
        V, S = grade4((-2.2, -1.25, -.9), .1, (44, 25, 18)); Q, _ = corta4(V, S, fun(V)); s = []
        for q in Q.tolist():
            if all(math.dist(q, p) >= d for p in s): s.append(tuple(q))
        X += [tuple(p) for p in projeta(fun, np.array(s), 20).tolist()]
    t = time.time(); P, T, _ = refina3(f, X, 3., hs, hv); P, T = compacta(P, T); D = diedros3(P, T); print("antes: diedros %.1f %.1f, <10: %d" % (D.min(), D.max(), (D.min(1) < 10).sum())); livre = sorted(set(range(len(P)))-set(np.unique(bt(T)).tolist())); P = otimiza(P, T, livre, voltas) if voltas else P; D = diedros3(P, T); print("fora: vértices %d tetraedros %d diedros %.1f %.1f, <10: %d, %.0f s" % (len(P), len(T), D.min(), D.max(), (D.min(1) < 10).sum(), time.time()-t), flush=True)
    F = bt(T); dentro_ = abs(biela(P[F].mean(1))-alt) < .5*alt; A = F[dentro_]; u, i = np.unique(A, return_inverse=True); A = i.reshape(-1, 3); Y = P[u]; A = A[:, ::-1]; B = projeta(biela, Y, 25); d = Y-B; s = alcance(B, A, d); print("superfície interna", len(Y), len(A), "chi", euler(A), "distância %.3f a %.3f" % (np.linalg.norm(d, axis=1).min(), np.linalg.norm(d, axis=1).max()), "volume da casca", volume_sup(Y, A)-volume_sup(B, A), "alcance mínimo %.2f, ruins %d" % (s.min(), (s < 1).sum()), "folga", min((normais(B, A)*(d/np.linalg.norm(d, axis=1)[:, None])[A[:, k]]).sum(1).min() for k in range(3)))
    r = 1.35; n = 8; a = alturas(1, r, n); a = a/a[-1]; X, W = prismas(B, A, d, a); W3 = X[W]; q = np.stack([np.linalg.norm(W3[:, k+3]-W3[:, k], axis=1) for k in range(3)], 1); print("prismas", len(W), "primeira camada %.5f última %.4f" % (q[:len(A)].mean(), q[-len(A):].mean())); 
    return dict(X=X, W=W, R=P, K=T, n=len(B), caixa=(cen-eixos_, cen+eixos_))

def le18(): return pickle.load(open("../saida/c18.pkl", "rb"))
def faces3(a, P, F, cor="#9CC7E4", lw=.25, ec="#444444", alfa=1):
    X = [P[list(f)] for f in F]; n = np.array([np.cross(x[1]-x[0], x[2]-x[0]) if len(x) == 3 else np.cross(x[2]-x[0], x[3]-x[1]) for x in X]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]; s = .55+.45*np.clip(n@np.array((.3, -.5, .8))/math.sqrt(.98), 0, 1); c = s[:, None]*np.array(matplotlib.colors.to_rgb(cor)); a.add_collection3d(Poly3DCollection(X, facecolors=np.c_[c, np.full(len(c), alfa)], edgecolors=ec, linewidths=lw))
def eixo3(fig, r, lim, elev=30, azim=-60, zoom=1.2): a = fig.add_axes(r, projection="3d"); lo, hi = map(np.array, lim); a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1]); a.set_zlim(lo[2], hi[2]); a.set_box_aspect(hi-lo, zoom=zoom); a.axis("off"); a.view_init(elev, azim); a.patch.set_alpha(0); return a
def disco_quads(n=4):
    """Disco de raio 1 com cinco blocos."""
    c = [np.array((np.cos(x), np.sin(x))) for x in np.radians((45, 135, 225, 315))]; V = [.5*x for x in c]+c; B = [(0, 1, 2, 3)]+[((k+1) % 4, k, 4+k, 4+(k+1) % 4) for k in range(4)]; cur = {(4+k, 4+(k+1) % 4): (lambda s, k=k: np.array((np.cos(np.radians(45+90*(k+s))), np.sin(np.radians(45+90*(k+s)))))) for k in range(4)}; from blocos import classes; X, Q = malha_blocos(V, B, {k: n for k in set(classes(B).values())}, cur); return X, Q
def tubo(r=.42, m=24):
    s = np.linspace(0, 1, m+1); ang = np.radians(110)*s; C = np.stack([np.sin(ang), 1-np.cos(ang), 0*s], 1); T = np.stack([np.cos(ang), np.sin(ang), 0*s], 1); N1 = np.stack([-np.sin(ang), np.cos(ang), 0*s], 1); N2 = np.cross(T, N1); X, Q = disco_quads(); P, H = varre(r*X, Q, C, N1, N2); H = H if nota6(P, H).min() > 0 else H[:, [4, 5, 6, 7, 0, 1, 2, 3]]; relata6("tubo raio %.2f" % r, P, H); return P, H
def hexa_ideia():
    fig = plt.figure(figsize=(L, 1.85)); P, H = tubo(); a = eixo3(fig, [-.03, -.12, .40, 1.12], (P.min(0), P.max(0)), 35, -50, .8); faces3(a, P, bordo6(H)); fig.text(.16, .95, "uma seção que caminha", ha="center", fontsize=9)
    P, H, _ = le18()["solidos6"]["grade", .06]; K = P[H].mean(1)[:, 2] < 0; F = bordo6(H[K]); todo = {tuple(sorted(f)) for f in bordo6(H).tolist()}; e = np.array([tuple(sorted(f)) in todo for f in F.tolist()]); a = eixo3(fig, [.34, -.32, .68, 1.6], ((-1.55, -.75, -.3), (1.45, .75, .3)), 55, -80, 1.08); faces3(a, P, F[e]); faces3(a, P, F[~e], "#F2C49B"); fig.text(.70, .95, "cubos ajustados à superfície", ha="center", fontsize=9); fig.savefig(SAIDA/"hexa_ideia.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.85]]), pad_inches=0); plt.close(fig)
def arestas_(a, X, **k):
    for i in range(8):
        for j in range(i):
            if abs(CUBO[i]-CUBO[j]).sum() == 1: a.plot(*X[[i, j]].T, **{**dict(color="k", lw=1), **k})
def hexa_jacobiano():
    fig = plt.figure(figsize=(L, 1.75)); w = np.radians(120); X = CUBO-.5; X = X.astype(float); X[4:, :2] = X[4:, :2]@np.array([[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]]); a = eixo3(fig, [-.02, -.05, .34, .98], ((-.7,)*3, (.7,)*3), 20, -62, 1.25); t = np.linspace(0, 1, 9); f = lambda X, p: np.prod(np.where(CUBO, p, 1-np.asarray(p)), 1)@X
    lat = [np.array([[f(X, (*q, z)) for q in np.linspace(b0, b1, 7)] for z in t]) for b0, b1 in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0)))]
    for G in lat: a.plot_surface(*G.transpose(2, 0, 1), color="#9CC7E4", alpha=.35, linewidth=.2, edgecolor=AZUL)
    arestas_(a, X); fig.text(.15, .93, "torcido de 120°", ha="center", fontsize=9)
    Y = le18()["contraexemplo"][1]; g = np.linspace(0, 1, 41); B = np.stack([(1-g)**2, 2*g*(1-g), g*g]); J = np.einsum("ijk,ia,jb,kc->abc", coeficientes(Y[None])[0], B, B, B); I = np.argwhere(J < 0); print("contraexemplo: fração negativa %.4f, mín %.4f, cantos" % ((J < 0).mean(), J.min()), J[::40, ::40, ::40].ravel()); Z = np.array([f(Y, g[i]) for i in I]); c = (Y.min(0)+Y.max(0))/2; r = np.ptp(Y, 0).max()/2; a = eixo3(fig, [.32, -.05, .34, .98], (c-r, c+r), 18, -110, 1.25); arestas_(a, Y); a.scatter(*Z.T, s=1.5, color=VERM, lw=0); fig.text(.49, .93, "cantos bons, meio ruim", ha="center", fontsize=9)
    R = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1.)]); R = R if np.linalg.det(R[1:]-R[0]) > 0 else R[[0, 2, 1, 3]]; P, H = em_quatro(R, np.array([(0, 1, 2, 3)])); a = eixo3(fig, [.66, -.05, .34, .98], ((-1.35,)*3, (1.35,)*3), 18, 20, 1.25)
    for h, cor in zip(H, ("#9CC7E4", "#F2C49B", "#B9DDCB", "#E3B9B7")): V = P[h]+.32*P[h].mean(0); faces3(a, V, LADOS, cor, .7, "#222222")
    fig.text(.83, .93, "um tetraedro em quatro", ha="center", fontsize=9); fig.savefig(SAIDA/"hexa_jacobiano.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.75]]), pad_inches=0); plt.close(fig)
def hexa_folha():
    fig = plt.figure(figsize=(L*.86, 1.8)); a = eixo3(fig, [0, -.08, .5, 1.02], ((-1, -1, 0), (1, 1, 1.45)), 24, -62, .98); c = np.array([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], float); z = np.array((0, 0, 1.45)); F = []
    for k in range(4): p, q = c[k], c[(k+1) % 4]; m, u, v, o = (p+q)/2, (q+z)/2, (p+z)/2, (p+q+z)/3; F += [(p, m, o, v), (m, q, u, o), (o, u, z, v)]
    V = np.array(F).reshape(-1, 3); faces3(a, V, np.arange(len(V)).reshape(-1, 4), lw=.9, ec="#222222"); fig.text(.25, .93, "a pirâmide de Schneiders", ha="center", fontsize=9)
    n = np.arange(5*4*4).reshape(5, 4, 4); H = np.stack([n[i:4+i, j:3+j, k:3+k].ravel() for i, j, k in CUBO], -1); P = np.indices((5, 4, 4)).reshape(3, -1).T.astype(float); P[:, 2] += .35*np.sin(P[:, 0]*.9); a = eixo3(fig, [.5, -.08, .5, 1.02], (P.min(0), P.max(0)), 24, -62, .95); faces3(a, P, bordo6(H), "#DCEBF5", .5, "#777777", .25); C = P[H].mean(1); K = np.isclose(np.indices((4, 3, 3)).reshape(3, -1)[0], 1); s = []
    for h in H[K]: x = [(P[h[i]]+P[h[j]])/2 for i, j in ((0, 1), (3, 2), (7, 6), (4, 5))]; s.append(x)
    faces3(a, np.array(s).reshape(-1, 3), np.arange(4*len(s)).reshape(-1, 4), LAR, .7, "#5A2C00", .9); fig.text(.75, .93, "uma folha", ha="center", fontsize=9); fig.savefig(SAIDA/"hexa_folha.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L*.86, 1.8]]), pad_inches=0); plt.close(fig)
def camada_erro():
    fig, a = plt.subplots(figsize=(L*.62, 2.1), layout="constrained")
    def erro(y, e): p, q = y[:-1], y[1:]; h = q-p; c, d = np.exp(-p/e), np.exp(-q/e); m = np.maximum((c-d)/h, 1e-300); s = np.clip(-e*np.log(m*e), p, q); return (c-m*(s-p)-np.exp(-s/e)).max()
    for e, cor, mk in ((1e-2, VERDE, "^"), (1e-3, AZUL, "o"), (1e-4, LAR, "s")):
        N = np.unique(np.logspace(.5, 3, 40).astype(int)); a.loglog(N, [erro(np.linspace(0, 1, n+1), e) for n in N], color=cor, ls="--", lw=.9); R_ = (2, 1.7, 1.5, 1.35, 1.25, 1.18, 1.12, 1.08, 1.05, 1.03); n = [math.ceil(math.log(1+1/e)/math.log(r)) for r in R_]; a.loglog(n, [erro(np.minimum(np.r_[0, alturas((r-1)*e, r, k)], 1), e) for r, k in zip(R_, n)], color=cor, marker=mk, ms=3, lw=1.1, label=r"$\varepsilon=10^{%d}$" % round(math.log10(e)))
    a.set_xlabel("número de camadas"); a.set_ylabel("maior erro"); a.spines[["top", "right"]].set_visible(False); a.set_ylim(1e-4, 1.3); a.legend(fontsize=7.5, frameon=False, loc="lower left"); salva(fig, "camada_erro")
def secao3(P, C, z):
    """Polígonos em que o plano x3 = z corta as células C."""
    k = C.shape[1]; E = list(itertools.combinations(range(4), 2)) if k == 4 else [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]; h = P[C][:, :, 2]-z; o = []
    for c in np.flatnonzero((h.min(1) < 0) & (h.max(1) > 0)):
        q = [P[C[c, a]][:2]+h[c, a]/(h[c, a]-h[c, b])*(P[C[c, b]][:2]-P[C[c, a]][:2]) for a, b in E if h[c, a]*h[c, b] < 0]; q = np.array(q); m = q.mean(0); o.append(q[np.argsort(np.arctan2(*(q-m).T[::-1]))])
    return o
def camada_corte():
    D = le18()["hibrida"]; A = secao3(D["R"], D["K"], .003); B = secao3(D["X"], D["W"], .003); fig, ax = plt.subplots(1, 2, figsize=(L, 1.8), layout="constrained", width_ratios=[1.72, 1])
    for a, lw in zip(ax, (.25, .45)): a.add_collection(PolyCollection(A, fc="#DCEBF5", ec=AZUL, lw=lw)); a.add_collection(PolyCollection(B, fc="#F6DCC0", ec=LAR, lw=lw*.8)); a.set_aspect("equal"); a.axis("off")
    ax[0].set_xlim(-2.02, 1.88); ax[0].set_ylim(-1.07, 1.07); q = (.42, .78, .1, .46); ax[1].set_xlim(*q[:2]); ax[1].set_ylim(*q[2:]); ax[0].add_patch(plt.Rectangle((q[0], q[2]), .36, .36, fill=False, ec="k", lw=.8)); ax[1].add_patch(plt.Rectangle((q[0], q[2]), .36, .36, fill=False, ec="k", lw=1)); salva(fig, "camada_corte")

if __name__ == "__main__":
    import sys
    contas = ["contraexemplo", "solidos6", "parede", "crescer", "hibrida"]
    for f in sys.argv[1:] or contas+["hexa_ideia", "hexa_jacobiano", "hexa_folha", "camada_erro", "camada_corte"]:
        v = globals()[f]()
        if f in contas: A = pickle.load(open("../saida/c18.pkl", "rb")) if Path("../saida/c18.pkl").exists() else {}; pickle.dump({**A, f: v}, open("../saida/c18.pkl", "wb"))
