"""Gera as figuras e os números do capítulo de malhas em movimento no espaço.
Usa as malhas que figuras_dinamicas.py (numeros) guarda em saida/."""
from figuras_hexaedros import *
from dados_dinamicas import malha_casca, percorre, altura, aresta, junta, volume as volume_
from chimera3 import *
from chimera3 import grade as grade0, casca as casca0
from ciclo3 import ciclo3
from trocas3 import trocas
from interpola import interpola
from move import move, orientados

def med3(P, T): D = diedros3(P, T); return min(D.min(), 180-D.max())
def roda_(a, eixo=2): c, s = np.cos(a), np.sin(a); R = np.eye(3); i, j = [k for k in range(3) if k != eixo]; R[i, i] = R[j, j] = c; R[i, j], R[j, i] = -s, s; return R

def bola():
    """A bola que anda 0,65 e a que gira, com e sem trocas."""
    P, T = pickle.load(open("../saida/c13.pkl", "rb"))["casca"]; r = np.linalg.norm(P, axis=1); F = np.flatnonzero((abs(r-.3) < 1e-6) | (abs(r-1) < 1e-6)); d = r[F] < .65; D = {}; print("casca", len(P), len(T), "livres", len(P)-len(F), "menor diedro %.1f" % med3(P, T))
    anda = lambda s: P[F]+.65*s*np.outer(d, (1, 0, 0)); gira_ = lambda g: (lambda s: np.where(d[:, None], P[F]@roda_(np.radians(g)*s).T, P[F]))
    for g, passo in ((360, 5),): Q, a, o = percorre(P, T, F, gira_(g), altura, np.arange(0, g+1, 10.), med3, passo); print("gira só com alturas até %.0f graus" % a, [round(x, 1) for x in o], flush=True); D["gira", "alturas"] = a, o
    for nome, al, n in (("anda", anda, 13), ("gira", gira_(1080), 216)):
        for v in (0, 1, 3):
            o = [med3(P, T)]; tr = 0; t = time.time()
            try:
                for Q, W, k in ciclo3(P, T, F, al, n, v): o.append(med3(Q, W)); tr += k
            except ValueError as e: print("  ", e)
            print(nome, "suavizações", v, "passos", len(o)-1, "de", n, "menor %.1f, último %.1f, trocas %d, tetraedros %d a %d, %.0f s" % (min(o), o[-1], tr, len(T), len(W), time.time()-t), [round(x, 1) for x in o[::max(1, len(o)//14)]], flush=True); D[nome, v] = Q, W, o
    return D

def camadas_bola(n, m, a=.3, b=1.):
    """Tetraedros em m camadas entre duas esferas: cada prisma dá três."""
    U, F = esfera_cubica(n); F = np.vstack([F[:, :3], F[:, [0, 2, 3]]]); k = len(U); P = np.vstack([a*(b/a)**(j/m)*U for j in range(m+1)]); A = np.sort(F, 1); W = []
    for j in range(m): x, y, z = A.T+k*j; W += [np.c_[x, y, z, z+k], np.c_[x, y, y+k, z+k], np.c_[x, x+k, y+k, z+k]]
    W = np.vstack(W); s = np.linalg.det(P[W[:, 1:]]-P[W[:, :1]]); W[s < 0] = W[s < 0][:, [1, 0, 2, 3]]; return P, W

def giro_cinto():
    """A bola que gira, com o movimento do cinto e com a torção simples, em malhas de camadas."""
    from cinto import cinto, torce; D = {}
    for n, m in ((8, 16), (16, 40), (16, 48)):
        P, T = camadas_bola(n, m)
        for nome, f in (("cinto", cinto), ("torce", torce)):
            o = []
            for g in range(0, 1081, 10):
                y = f(P, np.radians(g), .3, 1.); v = np.linalg.det(y[T[:, 1:]]-y[T[:, :1]]); o.append(med3(y, T) if v.min() > 0 else -(v <= 0).sum())
                if nome == "torce" and o[-1] < 0: break
                if g == 720 and nome == "cinto": break
            D[nome, n, m] = o; print(n, m, nome, len(P), len(T), "até", 10*(len(o)-1), "mínimo %.2f" % min(o), [round(float(x), 1) for x in o[::4]], flush=True)
    return D

def barreiras():
    """A lasca que se achata: esforço das molas semitorcionais e das alturas."""
    for e in (.1, .01, .001):
        X = np.array([(1, 0, e), (-1, 0, e), (0, 1, -e), (0, -1, -e)]); X = X if np.linalg.det(X[1:]-X[0]) > 0 else X[[1, 0, 2, 3]]; T = np.array([[0, 1, 2, 3]]); v = np.sign(X[:, 2])[:, None]*np.array((0, 0, 1.)); from dados_dinamicas import semi; from molas import volume as vol_
        print("eps", e, "energia por (de/ds)^2: semitorcional %.3f altura %.3g volume %.3g" % tuple((m(X, T)@v.ravel()@(m(X, T)@v.ravel()) for m in (semi, altura, vol_))))

def balanco(alt=.06):
    """A biela com as suas camadas, dentro de um elipsoide, balançando em torno do anel maior."""
    from figuras_tetraedros import biela1, refina3, compacta, bordo as bt; ex = np.array((2.05, 1.75, .85)); cen = np.array((-.1, 0, 0)); g1 = lambda p: (math.sqrt(sum(((x-c)/e)**2 for x, c, e in zip(p, cen, ex)))-1)*.85; f = lambda p: max(alt-biela1(p), g1(p)); G = lambda x: (np.linalg.norm((np.atleast_2d(x)-cen)/ex, axis=1)-1)*.85; X = []
    for fun, dd in ((lambda x: biela(x)-alt, .11), (G, .35)):
        V, S = grade4((-2.35, -2., -1.05), .1, (46, 40, 21)); Q, _ = corta4(V, S, fun(V)); s = []
        for q in Q.tolist():
            if all(math.dist(q, p) >= dd for p in s): s.append(tuple(q))
        X += [tuple(p) for p in projeta(fun, np.array(s), 20).tolist()]
    t = time.time(); P, T, _ = refina3(f, X, 3., .075, .24); P, T = compacta(P, T); F = np.unique(bt(T)); perto = abs(biela(P[F])-alt) < abs(G(P[F])); print("fora", len(P), len(T), "menor diedro %.2f" % med3(P, T), "%.0f s" % (time.time()-t), flush=True); livres = np.setdiff1d(np.arange(len(P)), F).tolist()
    for _ in range(3): T = np.array(trocas(P, T)[0]); P = otimiza(P, T, livres, 2); D = diedros3(P, T); print("  trocas e posições: tetraedros %d diedros %.1f %.1f, <10: %d" % (len(T), D.min(), D.max(), (D.min(1) < 10).sum()), "%.0f s" % (time.time()-t), flush=True)
    A = bt(T); A = A[(abs(biela(P[A].mean(1))-alt) < .5*alt)]; u, i = np.unique(A, return_inverse=True); A = i.reshape(-1, 3)[:, ::-1]; Y = P[u]; B = projeta(biela, Y, 25); d = Y-B; s = alcance(B, A, d); print("camadas: ", len(A), "chi", euler(A), "alcance %.2f" % s.min()); a = alturas(1, 1.35, 8); X, W = prismas(B, A, d, a/a[-1])
    c0 = np.array((-.85, 0, 0)); al = lambda s: np.where(perto[:, None], (P[F]-c0)@roda_(np.radians(20)*s).T+c0, P[F]); D = {"P": P, "T": T, "X": X, "W": W, "n": len(B)}
    Q, a, o = percorre(P, T, F, al, altura, np.arange(0, 21, 2.5), med3, 1.25); print("alturas até", a, [round(x, 2) for x in o], flush=True); D["Q"] = Q; D["Xg"] = (X-c0)@roda_(np.radians(20)).T+c0
    cont = [med3(P, T)]; ruim = [(diedros3(P, T).min(1) < 10).sum()]; Pt, Tt = P, T
    for Pt, Tt, n in ciclo3(P, T, F, al, 8, 1): cont.append(med3(Pt, Tt)); ruim.append((diedros3(Pt, Tt).min(1) < 10).sum())
    print("com trocas", [round(x, 2) for x in cont], ruim, len(Tt)); D["Pt"], D["Tt"] = Pt, Tt
    K = np.vstack([B, P[F][~perto]]); dd = np.vstack([(B-c0)@roda_(np.radians(20)).T+c0-B, 0*P[F][~perto]]); t = time.time(); Xi = X+interpola(K, dd, X); print("interpolação: %d centros, %.1f s" % (len(K), time.time()-t)); al0 = lambda X: np.linalg.norm(X[W[:, 3:]]-X[W[:, :3]], axis=2)
    r = al0(Xi)/al0(X); m = len(A); Hh = [np.sum(normais(Z, A)*(Z[A[:, 0]+len(B)]-Z[A[:, 0]]), 1) for Z in (X, Xi)]; print("primeira camada: espessura interpolada/original de %.2f a %.2f; última %.2f a %.2f" % (r[:m].min(), r[:m].max(), r[-m:].min(), r[-m:].max()), "altura normal %.2f a %.2f" % ((Hh[1]/Hh[0]).min(), (Hh[1]/Hh[0]).max())); return D

def monta(c, a, h, B0, N, cam=5, n=None, dl=None):
    D = h*3**.5*1.0001; dl = dl or 2*D; n = n or math.ceil(np.pi/2*(a+dl)/h); U, F = esfera_cubica(n); Y, H1 = casca0(U, F, np.linspace(a, a+dl, cam+1)); lado = max(np.linalg.norm(Y[H1][:, i]-Y[H1][:, j], axis=1).max() for i, j in ((0, 6), (1, 7), (2, 4), (3, 5))); assert lado <= D, (lado, D); P0, H0 = grade0(B0, h, N); c = np.asarray(c, float); dist = lambda x: np.linalg.norm(x-c, axis=1)-a; m = len(U); C = Chimera3(P0, H0, Y+c, H1, dist, np.arange(len(Y)-m, len(Y)), D); C.parede = len(P0)+np.arange(m); C.F, C.U = F, U; return C
def ordem3():
    f = lambda x: np.exp(x[:, 0])*np.cos(x[:, 1]/2**.5)*np.cos(x[:, 2]/2**.5); ant = None
    for n in (10, 16, 24, 32):
        t = time.time(); C = monta((.05, .02, -.03), .3, 2/n, np.array((-1.,)*3), (n,)*3, dl=max(.0, 2*2/n*3**.5*1.0001)); preso = np.r_[np.flatnonzero((abs(C.P[:C.n0]) > 1-1e-9).any(1)), C.parede]; t1 = time.time()-t; u = C.resolve(preso, f(C.P)); e = abs(u-f(C.P))[C.estado != 0].max(); print("n %d nós %d receptores %d órfãos %d erro %.2e ordem %s montar %.1f resolver %.1f s" % (n, len(C.P), len(C.rec), len(C.orfaos), e, "" if ant is None else "%.2f" % (math.log(ant[1]/e)/math.log(n/ant[0])), t1, time.time()-t-t1), flush=True); ant = n, e

def massa(h=.08, a=.4, ds=(1.2, 1., .85, .75, .7), n=None):
    """Massa que uma esfera arrasta ao andar em direção a uma parede plana, em relação à da água que ela desloca."""
    o = []
    for d in ds:
        L_ = 1.6; N = (round(2*L_/h), round(2*L_/h), round(2.8/h)); B0 = np.array((-L_, -L_, 0.)); c = np.array((0, 0, d)); C = monta(c, a, h, B0, N, n=n); V = np.array((0, 0, 1.)); dip = lambda x, c, V: -(a**3/2)*((x-c)@V)/np.maximum(np.linalg.norm(x-c, axis=1), a)**3; U = dip(C.P, c, V)+dip(C.P, -c, -V); x = C.P[:C.n0]; topo = x[:, 2].max(); preso = np.flatnonzero((abs(x[:, :2]) > L_-1e-9).any(1) | (x[:, 2] > topo-1e-9))
        Y = C.P[C.parede]; b = np.zeros(len(C.P)); vol = 0
        for p in itertools.product(GAUSS, GAUSS):
            q = [(1-p[0])*(1-p[1]), p[0]*(1-p[1]), p[0]*p[1], (1-p[0])*p[1]]; X = Y[C.F]; g1 = (1-p[1])*(X[:, 1]-X[:, 0])+p[1]*(X[:, 2]-X[:, 3]); g2 = (1-p[0])*(X[:, 3]-X[:, 0])+p[0]*(X[:, 2]-X[:, 1]); nn = np.cross(g1, g2)/4; s = np.sign((nn*(X.mean(1)-c)).sum(1)); nn = nn*s[:, None]; vol += (nn*sum(w*X[:, i] for i, w in enumerate(q))).sum()/3
            for i, w in enumerate(q): np.add.at(b, C.parede[C.F[:, i]], -w*(nn@V))
        t = time.time(); u = C.resolve(preso, U, b); m = (u@b)/vol; teo = .5*(1+3/8*(a/d)**3); o.append((d/a, m, teo, len(C.rec))); print("d/a %.3f massa %.4f teoria %.4f nós %d receptores %d órfãos %d volume %.4f (%.4f) %.0f s" % (d/a, m, teo, len(C.P), len(C.rec), len(C.orfaos), vol, 4/3*np.pi*a**3, time.time()-t), flush=True)
    return o

def le19(): return pickle.load(open("../saida/c19.pkl", "rb"))
def mov_curvas():
    A = pickle.load(open("../saida/c13.pkl", "rb")); B = le19()["bola"]; fig, ax = plt.subplots(1, 2, figsize=(L, 2.25), layout="constrained"); a = ax[0]; vals = np.arange(0, .651, .05)
    for n, r, c, ls, m in (("arestas", "lados", LAR, "--", "s"), ("arestas e diedros", "semitorcionais", CINZA, ":", "^"), ("RBF", "interpolação", VERM, "-.", "v"), ("alturas", "alturas", AZUL, "-", "o")):
        _, f, o = A["3", n]; X = list(vals[:len(o)])+([f] if f < vals[-1]-1e-9 else []); Y = list(o)+([0] if f < vals[-1]-1e-9 else []); a.plot(X, Y, color=c, ls=ls, lw=1.1, marker=m, ms=2.4, markevery=2, label=r)
    a.plot(vals, B["anda", 3][2], color=VERDE, lw=1.4, marker="D", ms=2.4, markevery=2, label="alturas e trocas"); a.set_xlabel("deslocamento da bola"); a.set_ylabel("menor diedro (graus)"); a.set_xlim(0, .65); a.set_ylim(0, 40)
    a = ax[1]; f, o = B["gira", "alturas"]; a.plot([*np.arange(len(o))*10, f], [*o, 0], color=AZUL, lw=1.1, label="alturas"); G = le19()["giro_cinto"]
    o = B["gira", 3][2]; a.plot(np.arange(len(o))*5, o, color=VERDE, lw=1.4, label="alturas e trocas")
    o = G["torce", 16, 48][:-1]; a.plot(np.arange(len(o))*10, o, color=LAR, ls="--", lw=1.1, label="torção simples"); o = G["cinto", 16, 48]; o = o+o[1:]; a.plot(np.arange(len(o))*10, o, color=VERM, ls="-.", lw=1.2, label="cinto")
    a.set_xlabel("rotação da bola (graus)"); a.set_xticks(range(0, 1441, 360)); a.set_xlim(0, 1440); a.set_ylim(0, 40)
    for a in ax: a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=6.8, frameon=False, loc="upper right")
    salva(fig, "mov_curvas")
def mov_cinto():
    from cinto import cinto, torce; from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    fig = plt.figure(figsize=(L, 2.05)); r = np.linspace(.3, 1, 90); w = np.linspace(-.07, .07, 3); q = np.linspace(0, 2*np.pi, 90)
    for i, f in enumerate((torce, cinto)):
        for k, g in enumerate((0, 180, 360, 540, 720)):
            a = fig.add_axes([k/5-.012, .47-.47*i, .224, .56-.04*(i == 0)], projection="3d"); a.set_axis_off(); V, C = [], []
            for lado, cor in ((1, "#C9731A"), (-1, "#1F6FA8")):
                X = np.stack([lado*np.repeat(r[:, None], 3, 1), np.tile(w, (90, 1)), 0*np.tile(w, (90, 1))], -1); X *= (r[:, None]/np.linalg.norm(X, axis=-1))[..., None]; Y = f(X.reshape(-1, 3), np.radians(g), .3, 1.).reshape(X.shape); Z = np.stack([Y[:-1, :-1], Y[1:, :-1], Y[1:, 1:], Y[:-1, 1:]], 2).reshape(-1, 4, 3); n = np.cross(Z[:, 1]-Z[:, 0], Z[:, 3]-Z[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]; luz = .55+.45*abs(n@np.array((.2, -.5, .84))); rgb = np.array([int(cor[s:s+2], 16)/255 for s in (1, 3, 5)]); V.append(Z); C.append(luz[:, None]*rgb+(1-luz[:, None])*.15*rgb)
            u, v = np.meshgrid(np.linspace(0, 2*np.pi, 33), np.linspace(0, np.pi, 17)); S = .295*np.stack([np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v)], -1); Z = np.stack([S[:-1, :-1], S[1:, :-1], S[1:, 1:], S[:-1, 1:]], 2).reshape(-1, 4, 3); n = Z.mean(1); n /= np.linalg.norm(n, axis=1)[:, None]; V.append(Z); C.append((.62+.3*np.clip(n@np.array((.2, -.5, .84)), 0, 1))[:, None]*np.ones(3)); c = np.vstack(C); a.add_collection3d(Poly3DCollection(np.vstack(V), facecolors=c, edgecolors=c, lw=.15)); a.add_collection3d(Line3DCollection([np.c_[np.cos(q), np.sin(q), 0*q]], colors="#999999", lw=.6)); a.view_init(38, -78); a.set_xlim(-.7, .7); a.set_ylim(-.7, .7); a.set_zlim(-.57, .57); a.set_box_aspect((1.24, 1.24, 1.))
            if i == 0: fig.text(k/5+.1, .955, "%d°" % g, ha="center", fontsize=8)
    salva(fig, "mov_cinto")
def mov_biela():
    D = le19()["balanco"]; fig, ax = plt.subplots(1, 2, figsize=(L, 2.05), layout="constrained")
    for a, (P, T, X), t in zip(ax, ((D["P"], D["T"], D["X"]), (D["Pt"], D["Tt"], D["Xg"])), ("no meio do balanço", "a 20°")): a.add_collection(PolyCollection(secao3(P, T, .003), fc="#DCEBF5", ec=AZUL, lw=.22)); a.add_collection(PolyCollection(secao3(X, D["W"], .003), fc="#F6DCC0", ec=LAR, lw=.2)); a.set_xlim(-2.2, 2.); a.set_ylim(-1.78, 1.78); limpa(a, t)
    salva(fig, "mov_biela")
def mov_quimera():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.55), layout="constrained"); h, a_ = .08, .4
    for a, d in zip(ax, (1.05, .88, .72)):
        c = np.array((.0, .0, d)); C = monta(c, a_, h, np.array((-.96, -.96, 0.)), (24, 24, 22)); x = C.P[:C.n0].reshape(25, 25, 23, 3)[:, 12]; e = C.estado[:C.n0].reshape(25, 25, 23)[:, 12]; s = [(x[i, j][[0, 2]], x[k, l][[0, 2]]) for i in range(25) for j in range(23) for k, l in ((i+1, j), (i, j+1)) if k < 25 and l < 23 and e[i, j] and e[k, l]]; a.add_collection(LineCollection(s, colors=CINZA, lw=.35)); q = np.linspace(0, 2*np.pi, 57); D = h*3**.5
        for r in np.linspace(a_, a_+2*D, 6): a.plot(r*np.cos(q), d+r*np.sin(q), color=AZUL, lw=.4)
        for z in q[:-1]: a.plot([a_*np.cos(z), (a_+2*D)*np.cos(z)], [d+a_*np.sin(z), d+(a_+2*D)*np.sin(z)], color=AZUL, lw=.4)
        a.add_patch(plt.Circle((0, d), a_, fc="#F3C99B", ec="k", lw=.8, zorder=3)); a.plot([-.96, .96], [0, 0], color="k", lw=1.6); a.set_xlim(-.98, .98); a.set_ylim(-.04, 1.78); limpa(a)
    salva(fig, "mov_quimera")

if __name__ == "__main__":
    import sys
    contas = ["bola", "barreiras", "balanco", "ordem3", "massa", "giro_cinto"]; G19 = "../saida/c19.pkl"
    for f in sys.argv[1:] or contas+["mov_curvas", "mov_cinto", "mov_biela", "mov_quimera"]:
        v = globals()[f]()
        if f in contas: A = pickle.load(open(G19, "rb")) if Path(G19).exists() else {}; pickle.dump({**A, f: v}, open(G19, "wb"))
