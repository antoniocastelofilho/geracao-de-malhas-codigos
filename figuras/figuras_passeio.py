"""Gera as figuras e os números do passeio pelos dois volumes: a biela, no plano e no espaço.
A parte do espaço usa as malhas que figuras_tetraedros.py (malhas) e figuras_operadores.py (superficies) guardam em saida/."""
from figuras_operadores import *
from figuras_sobrepostas import fundo
from dados_dinamicas import percorre, aresta, altura, menor2
from chimera import Chimera, casca
from blocos import malha_blocos
from eliptica import winslow
from algebrica import cantos
from adapta import resolve, estima, marca, bissecta
from molas import gradientes
from estrutura import triangulos
from delaunay import delaunay
from restrita import delaunay_restrita
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial import cKDTree

secao = lambda x: biela(np.c_[np.atleast_2d(x), np.zeros(len(np.atleast_2d(x)))])
C1, R1, C2, R2 = np.array((-.85, 0)), .28, np.array((.95, 0)), .15           # os dois furos

def externo(n=4000):
    """O contorno de fora da seção, anti-horário, a partir de (x máximo, 0), com n + 1 pontos igualmente espaçados."""
    g = np.linspace(-1.6, 1.5, 1241), np.linspace(-.75, .75, 601); G = np.stack(np.meshgrid(*g), -1); c = plt.contour(*g, secao(G.reshape(-1, 2)).reshape(601, 1241), [0]); X = max((p for q in c.allsegs for p in q), key=len); plt.close("all")
    for _ in range(4):
        e = 1e-6; d = np.stack([(secao(X+e*v)-secao(X-e*v))/(2*e) for v in np.eye(2)], 1); X = X-(secao(X)/(d*d).sum(1))[:, None]*d
    X = X[:-1]; X = X[::-1] if np.cross(np.c_[X, 0*X[:, :1]], np.c_[np.roll(X, -1, 0), 0*X[:, :1]])[:, 2].sum() < 0 else X; X = np.roll(X, -np.argmax(X[:, 0]), 0); X = np.r_[X, X[:1]]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(X, axis=0).T))]; t = np.linspace(0, s[-1], n+1); return np.stack([np.interp(t, s, X[:, k]) for k in (0, 1)], 1)
EXT = externo()
circulo = lambda c, r, m: c+r*np.stack([np.cos(-2*np.pi*np.arange(m)/m), np.sin(-2*np.pi*np.arange(m)/m)], 1)
def anel_s(i, m): return [(i+k, i+(k+1) % m) for k in range(m)]
def placa(n=120, m1=28, m2=18, corte=False):
    """Contorno da seção: o de fora e os dois furos, com o material à esquerda. Com corte, uma fenda estreita na barra."""
    X = EXT[:-1][np.linspace(0, len(EXT)-1, n, endpoint=False).astype(int)]
    if corte:
        x0, w, y1 = .16, .006, -.02; k = np.flatnonzero(~((X[:, 1] < 0) & (abs(X[:, 0]-x0) < .02))); X = X[k]; i = next(i for i in range(len(X)) if X[i, 1] < 0 and X[i, 0] < x0 < X[(i+1) % len(X), 0]); y = X[i, 1]; X = np.r_[X[:i+1], [(x0-w, y), (x0-w, y1), (x0+w, y1), (x0+w, y)], X[i+1:]]
    n = len(X); P = np.r_[X, circulo(C1, R1, m1), circulo(C2, R2, m2)]; return [tuple(p) for p in P.tolist()], anel_s(0, n)+anel_s(n, m1)+anel_s(n+m1, m2)

def calor(P, T):
    """Temperatura 1 no furo menor e 0 no maior, sem perda pelo contorno de fora; devolve u e o calor que passa."""
    P = np.asarray(P, float); T = np.asarray(T); S = laplaciano(P, T)[0].tocsr(); q = np.zeros(len(P)); us = np.unique(T); fr = lambda c, r: us[np.hypot(*(P[us]-c).T) < r+1e-9]; a, b = fr(C2, R2), fr(C1, R1); u = np.zeros(len(P)); u[a] = 1; l = np.setdiff1d(us, np.r_[a, b]); u[l] = spsolve(S[l][:, l].tocsc(), -(S[l][:, a]@u[a])); return u, u@(S@u)
def compacta2(P, T): T = np.asarray(T); u, i = np.unique(T, return_inverse=True); return np.asarray(P, float)[u], i.reshape(-1, 3)
def resumo(nome, P, T): P, T = compacta2(P, T); print("%-14s v %d t %d ângulos %.1f a %.1f q mín %.3f méd %.3f calor %.4f" % (nome, len(P), len(T), *extremos(P, T), quali(P, T).min(), quali(P, T).mean(), calor(P, T)[1]), flush=True); return P, T

def planas0():
    D = {}; P, S = placa(); h = .07; T = np.array(triangulos(delaunay_restrita(P, S))); X = np.array(P); seg = [(P[a], P[b]) for a, b in S]; T = T[[dentro(tuple(g), seg) for g in X[T].mean(1)]]; D["contorno"] = resumo("contorno", X, T)
    D["refinamento"] = resumo("refinamento", *ruppert(P, S, 25, lambda x: h/3**.5)[:2]); V, R = divide_contorno(P, S, h); D["frente"] = resumo("frente", *avanco(V, R, lambda x: h))
    f = lambda x: float(secao(np.array(x)[None])[0]); Q = Quadtree((-1.7, -1.6), 3.2); Q.refina(lambda c, s: f(c) < s*.7072 and s > h, 12); Q.balanceia(); D["quadtree"] = resumo("quadtree", *ajusta(*triangula(Q), f, .3))
    for k in ("refinamento", "frente", "quadtree"): X, T = D[k]; L_ = livres_de(T); D[k+"+"] = resumo(k+" ótima", otimiza(media_controlada(X, T, L_, 10), T, L_, 5), T)
    P, S = placa(480, 112, 72)
    for hh in (.1, .05, .025, .0125): X, T = compacta2(*ruppert(P, S, 25, lambda x: hh)[:2]); print("placa h %.4f t %d calor %.5f" % (hh, len(T), calor(X, T)[1]), flush=True)
    return D

def blocos0(n=8):
    """Nove blocos: quatro em volta de cada furo e a barra."""
    N = len(EXT)-1; quem = lambda c, a: int(np.argmin(abs(np.angle(((EXT[:-1]-c)@np.array([1, 1j]))*np.exp(-1j*np.radians(a)))+(np.hypot(*(EXT[:-1]-c).T) > .75)*9)))
    a1, a2 = [-30, 30, 125, 235], [150, 210, 305, 415]; i1, i2 = [quem(C1, a) for a in a1], [quem(C2, a) for a in a2]; dentro_ = lambda c, r, a: c+r*np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
    V = [dentro_(C1, R1, a) for a in a1]+[EXT[i] for i in i1]+[dentro_(C2, R2, a) for a in a2]+[EXT[i] for i in i2]; B = [(k, k+4, (k+1) % 4+4, (k+1) % 4) for k in range(4)]+[(8+k, 12+k, 12+(k+1) % 4, 8+(k+1) % 4) for k in range(4)]+[(4, 13, 12, 5)]; cur = {}
    arco = lambda i, j: (lambda s: EXT[int(round(i+s*((j-i) % N))) % N]); ang = lambda c, r, a, b: (lambda s: dentro_(c, r, a+s*((b-a) % 360)))
    for k in range(4):
        q = (k+1) % 4; cur[k, q] = ang(C1, R1, a1[k], a1[q]); cur[8+k, 8+q] = ang(C2, R2, a2[k], a2[q])
        if k: cur[4+k, 4+q] = arco(i1[k], i1[q])
        if k: cur[12+k, 12+q] = arco(i2[k], i2[q])
    cur[4, 13] = arco(i1[0], i2[1]); cur[12, 5] = arco(i2[0], i1[1]); from blocos import classes; cl = classes(B); num = {}
    for (a, b), k in cl.items():
        d = np.linalg.norm(np.subtract(V[a], V[b])) if (a, b) not in cur and (b, a) not in cur else None; s = np.linspace(0, 1, 60); c = cur.get((a, b)) or cur.get((b, a)); d = d if c is None else np.hypot(*np.diff([c(x) for x in s], axis=0).T).sum(); num.setdefault(k, []).append(d)
    nk = {k: max(3, round(np.mean(v)/.055)) for k, v in num.items()}; X, Q = malha_blocos(V, B, nk, cur); Y, voltas = winslow(X, Q); print("blocos: classes", nk, "vértices", len(X), "células", len(Q), "menor seno %.3f -> %.3f" % (cantos(X, Q).min(), cantos(Y, Q).min()), "voltas", voltas); E = [[cur[a, b](s) for s in np.linspace(0, 1, 40)] if (a, b) in cur else [cur[b, a](s) for s in np.linspace(0, 1, 40)] if (b, a) in cur else [V[a], V[b]] for a, b in cl]
    return X, Y, Q, E

def fenda():
    """Placa com fenda: refinamento por igual e ciclo adaptativo."""
    P, S = placa(corte=True); P, T, _ = ruppert(P, S, 25, lambda x: .09); P, T = compacta2(P, T); X = P[T]; l = np.stack([np.hypot(*(X[:, i-2]-X[:, i-1]).T) for i in range(3)], 1); k = l.argmax(1); T = np.stack([T[np.arange(len(T)), (k+j) % 3] for j in (1, 2, 0)], 1); o = {}
    for modo, N in (("igual", 60000), ("adaptada", 40000)):
        A, B = P, T; H = []
        while True:
            u, q = calor(A, B); H.append((len(A), len(B), q))
            if modo == "adaptada" and "fig" not in o and len(A) > 900: o["fig"] = A, B, u
            if len(A) > N: break
            eta = estima(A, B, u, lambda x: np.zeros(x.shape[:-1])); A, B = bissecta(A, B, range(len(B)) if modo == "igual" else marca(eta, .4))
        o[modo] = np.array(H); print(modo, [(int(a), int(b), round(c, 5)) for a, b, c in H], flush=True)
    return o

def movida():
    """A região em volta da biela que gira, com molas, e a malha própria da biela sobre um fundo."""
    X = EXT[:-1][np.linspace(0, len(EXT)-1, 90, endpoint=False).astype(int)]; b = 2.; R = [(-b, -b), (b, -b), (b, b), (-b, b)]; S = anel_s(0, 4)+[(4+(i+1) % 90, 4+i) for i in range(90)]; P, T, S = ruppert(R+[tuple(p) for p in X], S, 25., lambda c: .05+.16*float(np.hypot(*(X-c).T).min())); P, T, S = np.array(P), np.array(T), np.array(S); F = np.unique(S); c = np.abs(P[F]).max(1) < 1.9
    def alvo(s): a = np.radians(120)*s; Q = P[F].copy(); Q[c] = Q[c]@np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); return Q
    D = {"P": P, "T": T, "S": S}
    for n, m in (("lados", aresta), ("alturas", altura)): Q, a, o = percorre(P, T, F, alvo, m, np.arange(0, 121, 10.), menor2, 2.5); D[n] = Q, a, o; print("gira", n, len(T), "até", a, [round(x, 1) for x in o], flush=True)
    D["40"] = percorre(P, T, F, lambda s: alvo(s*40/120), altura, np.arange(0, 41, 10.), menor2, 2.5)[0]
    h = .05; Dd = h*2**.5; dl = 2.2*Dd; m = 140; Y = casca(EXT[:-1][np.linspace(0, len(EXT)-1, m, endpoint=False).astype(int)], np.linspace(0, dl, 5)); D["casca"] = Y; J = np.array([np.cross(np.r_[Y[(i+1) % m, j]-Y[i, j], 0], np.r_[Y[i, j+1]-Y[i, j], 0])[2] for i in range(m) for j in range(4)]); print("casca jacobiano", J.min(), J.max()); D["quimera"] = [Chimera(fundo(b, b, h), [Y@np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])], Dd) for a in np.radians((0, 40, 120))]; print("órfãos", [len(q.orfaos) for q in D["quimera"]]); return D

def calor3(P, T):
    P = np.asarray(P, float); T = np.asarray(T); G = gradientes(P, T); V = abs(np.linalg.det(P[T[:, 1:]]-P[T[:, :1]]))/6; K = np.einsum("tik,tjk,t->tij", G, G, V); n = len(P); S = coo_matrix((K.ravel(), (np.repeat(T, 4, 1).ravel(), np.tile(T, (1, 4)).ravel())), (n, n)).tocsr(); B = np.unique(bordo3(T)); r = lambda c, R, q: B[np.hypot(P[B, 0]-c, P[B, 1]) < R-q*np.cos(np.pi/4)]; a, b = r(.95, .28, .13), r(-.85, .45, .17); u = np.zeros(n); u[a] = 1; l = np.setdiff1d(np.unique(T), np.r_[a, b]); u[l] = splu(S[l][:, l].tocsc()).solve(-(S[l][:, a]@u[a])); return u, u@(S@u), V.sum()
def bordo3(T): from figuras_tetraedros import bordo; return bordo(T)
def solido():
    M = pickle.load(open("../saida/c12.pkl", "rb")); D = pickle.load(open("../saida/c14.pkl", "rb"))
    for n in ("refinamento+", "frente+", "rede+", "octree+", "J1a+"): u, q, v = calor3(*M[n][:2]); print("sólido", n, len(M[n][1]), "calor %.5f volume %.4f" % (q, v), flush=True)
    from rede import rede; from recheio import recheio
    for h in (.115, .0575, .04, .02875): V, W = rede((-1.62-h/2, -.93, -.44), h, tuple(int(np.ceil(x/h)) for x in (3.335, 1.9, .9))); P, T = recheio(biela, V, W, .25); u, q, v = calor3(P, T); print("rede h %.4f t %d calor %.5f volume %.4f" % (h, len(T), q, v), flush=True)

GUARDA = "../saida/c0.pkl"
le = lambda: pickle.load(open(GUARDA, "rb"))
def quadro(a, t=None, x=(-1.52, 1.41), y=(-.68, .68)): a.set_xlim(*x); a.set_ylim(*y); limpa(a, t)
def contornos(a, **k):
    for X in (EXT, np.r_[circulo(C1, R1, 90), circulo(C1, R1, 90)[:1]], np.r_[circulo(C2, R2, 60), circulo(C2, R2, 60)[:1]]): a.plot(*X.T, **{**dict(color="k", lw=.9), **k})
def passeio_calor():
    P, T = le()["planas0"]["refinamento+"]; u, q = calor(P, T); fig, ax = plt.subplots(1, 3, figsize=(L, 1.02), layout="constrained")
    a = ax[0]; a.fill(*EXT.T, color="#DCEBF5", lw=0); a.add_patch(plt.Circle(C1, R1, color="w")); a.add_patch(plt.Circle(C2, R2, color="w")); contornos(a); a.text(*C1, "frio", ha="center", va="center", fontsize=7.5, color=AZUL); a.annotate("quente", C2, (.72, .53), fontsize=7.5, color=VERM, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=VERM, lw=.6, shrinkB=2)); quadro(a, "a peça")
    malha(ax[1], P, T, lw=.25); quadro(ax[1], "a malha"); a = ax[2]; c = a.tricontourf(*P.T, T, u, np.linspace(0, 1, 21), cmap="RdYlBu_r"); c.set_edgecolor("face"); a.tricontour(*P.T, T, u, np.linspace(.1, .9, 9), colors="k", linewidths=.3); contornos(a); quadro(a, "a temperatura"); salva(fig, "passeio_calor")
def passeio_blocos():
    X, Y, Q, E = le()["blocos0"]; fig, a = plt.subplots(figsize=(L*.72, 1.75), layout="constrained"); malha(a, Y, Q, fc="#EAF3FA", lw=.4)
    for e in E: a.plot(*np.array(e).T, color=LAR, lw=1)
    quadro(a); salva(fig, "passeio_blocos")
def passeio_planas():
    D = le()["planas0"]; fig, ax = plt.subplots(2, 2, figsize=(L, 2.75), layout="constrained")
    for a, k, t in zip(ax.flat, ("contorno", "refinamento", "frente", "quadtree"), ("Delaunay, só com o contorno", "refinamento de Delaunay", "avanço de fronteira", "quadtree")): malha(a, *D[k], lw=.35); contornos(a, lw=.7); quadro(a, t)
    salva(fig, "passeio_planas")
def passeio_muda():
    M = le(); D = M["movida"]; fig, ax = plt.subplots(1, 3, figsize=(L, 1.85), layout="constrained"); lim = dict(x=(-1.45, 1.45), y=(-1.45, 1.45)); a = ax[0]; malha(a, D["40"], D["T"], lw=.3); linhas(a, D["40"], D["S"], lw=.8); quadro(a, "esticar a malha", **lim)
    C = D["quimera"][1]; a = ax[1]; X = C.X[0]; e = C.estado[:C.ini[1]].reshape(X.shape[:2]) != 0; s = [X[[i, i+1], [j, j]] for i in range(len(X)-1) for j in range(X.shape[1]) if e[i, j] and e[i+1, j]]+[X[[i, i], [j, j+1]] for i in range(len(X)) for j in range(X.shape[1]-1) if e[i, j] and e[i, j+1]]; a.add_collection(LineCollection(s, colors=CINZA, lw=.3)); Y = C.X[1]; Z = np.r_[Y, Y[:1]]; a.add_collection(LineCollection([*Z.transpose(1, 0, 2), *Y], colors=AZUL, lw=.35)); a.plot(*Z[:, 0].T, color="k", lw=.8); quadro(a, "levar a malha junto", **lim)
    P, T, u = M["fenda"]["fig"]; a = ax[2]; malha(a, P, T, lw=.3); quadro(a, "refinar onde é preciso", (-.02, .34), (-.18, .18)); a.set_clip_on(True); salva(fig, "passeio_muda")
def passeio_espaco():
    from figuras_tetraedros import quatro, corte_malha
    D = pickle.load(open("../saida/c14.pkl", "rb")); M = pickle.load(open("../saida/c12.pkl", "rb")); lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3))); X = nuvem(2500, 0, 0); X = X[0] if isinstance(X, tuple) else X
    def pontos(a): a.scatter(*X.T, s=.5, color=AZUL, lw=0, depthshade=False); a.set_xlim(lim[0][0], lim[1][0]); a.set_ylim(lim[0][1], lim[1][1]); a.set_zlim(lim[0][2], lim[1][2]); a.set_box_aspect(lim[1]-lim[0], zoom=1.12); a.axis("off"); a.view_init(55, -80); a.patch.set_alpha(0)
    def sup(k): return lambda a: (pinta(a, *D[k], lw=.2, limites=lim, elev=55, azim=-80, zoom=1.12), a.patch.set_alpha(0))
    quatro("passeio_espaco", [("os pontos", pontos), ("a superfície", sup("biela")), ("refeita", sup(("biela", .08))), ("cheia de tetraedros", lambda a: corte_malha(a, *M["refinamento+"][:2]))])
def passeio_mapa():
    E = ["Transformação de coordenadas", "Estruturas e qualidade", "Algébricas e blocos", "Equações diferenciais", "Triangulações de Delaunay", "Refinamento de Delaunay", "Avanço de fronteira", "Quadtrees", "Otimização", "Malhas dinâmicas", "Malhas sobrepostas", "Adaptação"]; W = ["Superfícies", "Modelagem implícita", "Nuvens de pontos", "Operadores em superfícies", "Tetraedros", "Hexaedros, camada limite", "Movimento no espaço", "Aplicações"]
    liga = {13: (1, 4, 12), 14: (8,), 15: (5,), 16: (2, 9, 10), 17: (2, 5, 6, 7, 8, 9), 18: (3, 4, 7), 19: (10, 11), 20: (12,)}; cor = {13: AZUL, 14: LAR, 15: VERDE, 16: VERM, 17: AZUL, 18: LAR, 19: VERDE, 20: CINZA}; fig, a = plt.subplots(figsize=(L, 3.5)); a.set_position([0, 0, 1, 1]); a.set_xlim(0, 1); a.set_ylim(-.3, 12.9); a.axis("off"); ye = lambda k: 12-k; yd = lambda k: 11-(k-13)*11/7; from matplotlib.path import Path as C_; from matplotlib.patches import PathPatch
    for d, L_ in liga.items():
        for n, k in enumerate(L_): y0, y1 = ye(k), yd(d)+.12*((len(L_)-1)/2-n); a.add_patch(PathPatch(C_([(.385, y0), (.5, y0), (.52, y1), (.635, y1)], [1, 4, 4, 4]), fc="none", ec=cor[d], lw=.9))
    for k, s in enumerate(E, 1): a.text(.375, ye(k), f"{s}  {k}", ha="right", va="center", fontsize=9)
    for k, s in enumerate(W, 13): a.text(.645, yd(k), f"{k}  {s}", ha="left", va="center", fontsize=9)
    a.text(.375, 12.25, "Volume 1, no plano", ha="right", weight="bold", fontsize=9); a.text(.645, 12.25, "Volume 2, no espaço", weight="bold", fontsize=9); fig.savefig(SAIDA/"passeio_mapa.pdf", dpi=300, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 3.5]]), pad_inches=0); plt.close(fig)

if __name__ == "__main__":
    import sys
    contas = ["planas0", "blocos0", "fenda", "movida", "solido"]; quais = sys.argv[1:] or contas+["passeio_calor", "passeio_blocos", "passeio_planas", "passeio_muda", "passeio_espaco", "passeio_mapa"]
    for f in quais:
        v = globals()[f]()
        if f in contas: A = le() if Path(GUARDA).exists() else {}; pickle.dump({**A, f: v}, open(GUARDA, "wb"))
