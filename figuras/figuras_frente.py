"""Gera as figuras e os números do capítulo de avanço de fronteira."""
from figuras_refinamento import *
from dados_frente import perfil, camadas
from frente import avanco, qualidade, ideal
import time
from matplotlib.collections import LineCollection, PolyCollection

def divide_contorno(P, S, h):
    V, R = [tuple(p) for p in P], []
    for a, b in S:
        k = max(1, round(math.dist(P[a], P[b])/h)); ind = [a, *range(len(V), len(V)+k-1), b]
        V += [tuple(P[a][m]+i/k*(P[b][m]-P[a][m]) for m in (0, 1)) for i in range(1, k)]; R += zip(ind, ind[1:])
    return V, R
qmed = lambda P, T: np.mean([qualidade(*(P[i] for i in t)) for t in T])
def frente_de(T, S):
    F = set(S)
    for a, b, k in T:
        F.discard((a, b))
        for u, v in ((a, k), (k, b)):
            if (v, u) in F: F.discard((v, u))
            else: F.add((u, v))
    return F
def malha(a, P, T, **k): a.add_collection(PolyCollection([[P[i] for i in t] for t in T], **{**dict(fc="#DCEBF5", ec=AZUL, lw=.4), **k}))
def linhas(a, P, S, **k): a.add_collection(LineCollection([[P[i], P[j]] for i, j in S], **{**dict(color="k", lw=1), **k}))

def c8_passos():
    t = np.linspace(0, 2*np.pi, 14, endpoint=False); P = [(float(1.45*np.cos(s)), float(np.sin(s))) for s in t]; S = [(i, (i+1) % 14) for i in range(14)]; h = lambda x: .62
    Q, T = avanco(P, S, h); print("passos:", len(Q)-14, "pontos novos,", len(T), "triângulos")
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.45), layout="constrained")
    visto = lambda i: set(range(14)) | {v for z in T[:i] for v in z}
    novo = next(i for i, x in enumerate(T) if i > 1 and x[2] not in visto(i)); velho = next(i for i, x in enumerate(T) if i > novo and x[2] >= 14 and x[2] in visto(i))
    for a, i, tit in zip(ax, (novo, velho, len(T)), ("o ponto ideal serve", "um vértice próximo é melhor", "a frente acabou")):
        malha(a, Q, T[:i]); linhas(a, Q, frente_de(T[:i], S) if i < len(T) else S, lw=1.3)
        if i < len(T):
            x = T[i]; d, c = ideal(Q[x[0]], Q[x[1]], h(0)); malha(a, Q, [x], fc="#F6DEC6", ec=LAR, lw=.8); a.plot(*zip(Q[x[0]], Q[x[1]]), color=LAR, lw=2.2)
            a.add_patch(plt.Circle(c, .8*d, fill=False, ls=":", lw=.8, color=CINZA)); a.plot(*c, "o", ms=3.5, color=VERM, mfc=VERM if i == novo else "white")
        a.set_xlim(-1.6, 1.6); a.set_ylim(-1.15, 1.15); limpa(a, tit)
    salva(fig, "frente_passos")

def c8_qualidade():
    fig, a = plt.subplots(figsize=(L*.55, 1.9), layout="constrained"); s3 = math.sqrt(3)
    for q, c in ((.5, CINZA), (.7, VERDE), (.9, AZUL), (.97, LAR)):
        r = s3/2*math.sqrt(1/q**2-1); y = s3/(2*q); th = np.linspace(0, 2*np.pi, 200); X, Y = r*np.cos(th), y + r*np.sin(th); a.plot(X, Y, color=c, lw=1); a.annotate(f"${str(q).replace('.', '{,}')}$", (r*.7, y+r*.72), xytext=(1.5, 0), textcoords="offset points", ha="left", va="bottom", color=c, fontsize=8)
    a.plot([-.5, .5], [0, 0], "k-", lw=1.8); a.plot(0, s3/2, "o", ms=3.5, color=VERM); a.text(-.56, 0, "$a$", ha="right", va="center"); a.text(.56, 0, "$b$", ha="left", va="center"); a.margins(.06); limpa(a); salva(fig, "nivel_qualidade")

def c8_lago():
    P, S = lago(); h = .05; V, R = divide_contorno(P, S, h)
    Q, T = avanco(V, R, lambda x: h); print("frente: contorno", len(R), "pontos", len(Q), "triângulos", len(T), "ângulos %.1f %.1f q %.3f" % (*extremos(Q, T), qmed(Q, T)), "conta", len(R)+2*(len(Q)-len(V)))
    fora = [t for t in T if t[2] < 0]
    op = opostos(T); n = lawson(Q, op, {frozenset(s) for s in R}); T1 = triangulos(op).tolist(); print("com Lawson: trocas", n, "ângulos %.1f %.1f q %.3f" % (*extremos(Q, T1), qmed(Q, T1)))
    Q2, T2, s2 = ruppert(V, R, 25, lambda x: h/3**.5); print("ruppert", len(Q2), len(T2), "ângulos %.1f %.1f q %.3f" % (*extremos(Q2, T2), qmed(Q2, T2)), "contorno", len(s2))
    A = lambda P, T: np.degrees([math.acos(max(-1, min(1, ((P[t[1]][0]-P[t[0]][0])*(P[t[2]][0]-P[t[0]][0])+(P[t[1]][1]-P[t[0]][1])*(P[t[2]][1]-P[t[0]][1]))/math.dist(P[t[0]], P[t[1]])/math.dist(P[t[0]], P[t[2]])))) for a, b, c in T for t in ((a, b, c), (b, c, a), (c, a, b))])
    for n_, X in (("frente", A(Q, T)), ("ruppert", A(Q2, T2))): print(n_, "entre 50 e 70 graus: %.0f%%" % (100*np.mean((X > 50) & (X < 70))))
    fig, ax = plt.subplots(3, 1, figsize=(L*.62, 2.9), layout="constrained")
    for a, k, t in zip(ax, (.18, .55, 1), ("no começo", "no meio", "no fim")): desenha(a, Q, T[:int(k*len(T))], R); limpa(a, t)
    salva(fig, "frente")

def tempos():
    P, S = lago()
    from frente import serve, distancia
    import frente
    for h in (.05, .025, .0125, .00625):
        V, R = divide_contorno(P, S, h); t = time.time(); Q, T = avanco(V, R, lambda x: h); t1 = time.time()-t; t2 = float("nan")
        if h > .01:
            G = frente.Grade
            class Tudo(G):
                def perto(self, *p): return set(self.itens)
            frente.Grade = Tudo; t = time.time(); Q2, T2 = avanco(V, R, lambda x: h); t2 = time.time()-t; frente.Grade = G; assert len(T2) == len(T)
        print(h, "contorno", len(R), "triângulos", len(T), "com grade %.2f s, sem %.2f s" % (t1, t2), "ângulos %.1f %.1f" % extremos(Q, T), flush=True)

def c8_asa():
    X = perfil(); C = camadas(X); m = len(X); E = C[-1]; esp = np.linalg.norm(E-X, axis=1); print("camadas", len(C)-1, "quadriláteros", m*(len(C)-1), "espessura %.4f" % esp.max(), "1ª %.4f" % .0015)
    B = [(-1.5, -1.2), (2.5, -1.2), (2.5, 1.2), (-1.5, 1.2)]; V, R = divide_contorno(B, [(0, 1), (1, 2), (2, 3), (3, 0)], .3); k = len(V)
    P = V + [tuple(map(float, p)) for p in E]; R = R + [(k+(i+1) % m, k+i) for i in range(m)]
    h = lambda x: .03 + .25*min(math.dist(x, e) for e in E); Q, T = avanco(P, R, h); print("asa: contorno", len(R), "triângulos", len(T), "ângulos %.1f %.1f q %.3f" % (*extremos(Q, T), qmed(Q, T)))
    fig, ax = plt.subplots(1, 2, figsize=(L, 1.75), layout="constrained")
    for a in ax:
        malha(a, Q, T, fc="none"); a.add_collection(PolyCollection([[C[j][i], C[j][(i+1) % m], C[j+1][(i+1) % m], C[j+1][i]] for j in range(len(C)-1) for i in range(m)], fc="#F6DEC6", ec=LAR, lw=.3)); a.fill(*X.T, color="k", lw=0); a.set_aspect("equal"); a.axis("off")
    ax[0].set_xlim(-1.52, 2.52); ax[0].set_ylim(-1.22, 1.22); ax[1].set_xlim(-.1, .36); ax[1].set_ylim(-.139, .139); salva(fig, "asa")

def c8_schonhardt():
    from scipy.spatial import ConvexHull
    th = np.radians(30); A = np.array([[np.cos(2*np.pi*k/3), np.sin(2*np.pi*k/3), 0] for k in range(3)]); B = np.array([[np.cos(2*np.pi*k/3+th), np.sin(2*np.pi*k/3+th), 1.3] for k in range(3)]); P = np.r_[A, B]
    H = ConvexHull(P).simplices.tolist(); E = {tuple(sorted(e)) for t in H for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}; todos = {(i, j) for i in range(6) for j in range(i+1, 6)}; dentro_ = sorted(todos-E); print("diagonais internas ao fecho:", dentro_)
    ret = [(k, 3+(k+2) % 3) for k in range(3)] if (0, 5) in E else [(k, 3+(k+1) % 3) for k in range(3)]; print("arestas retiradas", ret)
    fig, ax = plt.subplots(1, 2, figsize=(L*.8, 1.8), subplot_kw=dict(projection="3d"), layout="constrained")
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    faces = [(0, 1, 2), (3, 4, 5)]
    for (i, j) in ret:                                     # face lateral reentrante: usa a outra diagonal
        outros = [t for t in H if i in t and j in t]; u, v = [next(x for x in t if x not in (i, j)) for t in outros]; faces += [(i, u, v), (j, u, v)]
    for a, F, t in ((ax[0], H, "o fecho convexo"), (ax[1], faces, "sem os três tetraedros")):
        a.add_collection3d(Poly3DCollection(P[np.array(F)], fc=AZUL, alpha=.15, ec=AZUL, lw=.9)); a.set_xlim(-.8, .8); a.set_ylim(-.8, .8); a.set_zlim(.05, 1.25); a.set_box_aspect((1, 1, .85), zoom=.95); a.axis("off"); a.view_init(18, 25); a.set_title(t, pad=2)
        for i, j in ret: a.plot(*P[[i, j]].T, color=VERM, lw=1.3, ls="-" if F is H else ":")
    salva(fig, "schonhardt")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [c8_passos, c8_qualidade, c8_lago, tempos, c8_asa, c8_schonhardt]): f()
