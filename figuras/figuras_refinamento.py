"""Gera as figuras e os números das tabelas do capítulo de refinamento de Delaunay."""
from figuras_delaunay import *
from dados_refinamento import lago, ILHA
from ruppert import ruppert
from chew import chew, reparte
from circuncentro import circuncentro, dentro, centro
import math

def extremos(P, T):
    A = np.array(P)[np.array(T)]; o = []
    for i in range(3):
        u, v = A[:, (i+1) % 3]-A[:, i], A[:, (i+2) % 3]-A[:, i]
        o.append(np.degrees(np.arctan2(np.abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]), (u*v).sum(1))))
    return np.min(o), np.max(o)
def desenha(a, P, T, S, lw=.4):
    A = np.array(P); a.triplot(*A.T, np.array(T), color=AZUL, lw=lw)
    for s in S: a.plot(*A[list(s)].T, color="k", lw=.9)
H = lambda x: .012 + .12*(3.55 - x[0])                          # raio máximo: fino junto à barragem

def c7_lago():
    P, S = lago(); fig, ax = plt.subplots(2, 2, figsize=(L, 2.35), layout="constrained")
    V, R = reparte(P, S, .025); M = [("só o contorno", *ruppert(P, S, .01)), ("Chew, $h=25$ m", *chew(V, R, .025), R), ("Ruppert, $30^\\circ$", *ruppert(P, S, 30)), ("Ruppert, com função de tamanho", *ruppert(P, S, 30, H))]
    for a, (t, Q, T, s) in zip(ax.ravel(), M):
        print(t, "pontos", len(Q), "triângulos", len(T), "ângulos %.1f %.1f" % extremos(Q, T)); desenha(a, Q, T, s, .25 if len(T) > 1000 else .45); limpa(a, t)
    salva(fig, "lago")

def tabela7():
    P, S = lago(); print("contorno:", len(P))
    try: import triangle
    except ImportError: triangle = None
    for g in (10, 15, 20.7, 25, 28, 30, 33, 34, 35):
        Q, T, s = ruppert(P, S, g, limite=20000); print(g, len(Q), len(T), "contorno", len(s), "%.1f %.1f" % extremos(Q, T), end=" ")
        if triangle:
            for o in ("pDq", "pq"):
                M = triangle.triangulate(dict(vertices=P, segments=S, holes=[ILHA[:2]]), o+str(g)+"S20000"); print("|", o, len(M["triangles"]), "%.1f %.1f" % extremos(M["vertices"], M["triangles"]), end=" ")
        print(flush=True)

def c7_ideia():
    P = [(0., 0.), (3., 0.), (3., 1.7), (0., 1.7), (.8, .55), (1.05, .62), (2.3, .5)]; op = delaunay(P); T = triangulos(op); fig, ax = plt.subplots(1, 3, figsize=(L, 1.25), layout="constrained"); B = 1/(2*math.sin(math.radians(25)))
    def razao(t):
        A = np.array(P)[t]; o = circuncentro(*A); return math.dist(o, A[0])/min(math.dist(A[i], A[i-1]) for i in range(3))
    k = max((t for t in T if .1 < circuncentro(*(P[i] for i in t))[0] < 2.9 and .1 < circuncentro(*(P[i] for i in t))[1] < 1.6), key=razao); o = circuncentro(*(P[i] for i in k)); print("razão", razao(k)); A = np.array(P)
    for a, n in zip(ax, ("um triângulo ruim", "o seu circuncentro", "a malha nova")): a.set_title(n, pad=4); a.set_xlim(-.05, 3.05); a.set_ylim(-.05, 1.75); a.set_aspect("equal"); a.axis("off"); a.plot(*A.T, "k.", ms=4, zorder=5)
    ax[0].triplot(*A.T, T, color=AZUL, lw=.7); ax[0].fill(*A[k].T, color="#F6D9C4"); ax[1].triplot(*A.T, T, color=AZUL, lw=.5, alpha=.5); ax[1].fill(*A[k].T, color="#F6D9C4", zorder=0)
    circ(ax[1], *A[k], ec=VERM, lw=.9); ax[1].plot(*o, "o", color=VERM, ms=4); ax[1].plot([A[k[0]][0], o[0]], [A[k[0]][1], o[1]], color=VERM, lw=.8)
    P2 = P+[o]; T2 = triangulos(delaunay(P2)); ax[2].triplot(*np.array(P2).T, T2, color=AZUL, lw=.7); ax[2].plot(*o, "o", color=VERM, ms=4); salva(fig, "circuncentro")

def c7_provas():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.6), layout="constrained"); arco = lambda c, r, a, b: np.c_[c[0]+r*np.cos(np.linspace(a, b, 80)), c[1]+r*np.sin(np.linspace(a, b, 80))].T
    a = ax[0]; a.plot([-1.15, 1.15], [0, 0], color="k", lw=1.6); a.plot(*arco((0, -.5), 1.1, 0, 2*np.pi), color=VERM, lw=.9); a.plot(0, -.5, "o", color=VERM, ms=3.5); K = np.array([(-.86, .186), (.1, .5955), (.72, .3316)])
    a.fill(*K.T, color="#F6D9C4", ec=AZUL, lw=.9); a.plot(*K.T, "k.", ms=4); a.plot([-.12, 0], [.38, -.5], ":", color=CINZA, lw=.9); a.plot([-1.15, 1.15], [0, 0], "k.", ms=5); a.plot(*arco((0, 0), 1.15, 0, np.pi), "--", color=CINZA, lw=.7)
    letra(a, (0, -.5), "$c$", (0, -8)); letra(a, (-.1, .4), "$K$", (4, 0)); letra(a, (1.15, 0), "$s$", (5, -7)); a.set_xlim(-1.35, 1.35); a.set_ylim(-1.75, 1.3); limpa(a, "$c$ atrás de um segmento")
    a = ax[1]; a.plot([-1, 1], [0, 0], "k.-", lw=1.6, ms=5); a.plot(*arco((0, 0), 1, 0, 2*np.pi), "--", color=CINZA, lw=.8); a.plot(0, 0, "o", color=VERM, ms=3.5); a.plot(.12, .9, "o", color=LAR, ms=3.5); a.plot([.12, 1], [.9, 0], color=LAR, lw=.9)
    letra(a, (0, 0), "$v$", (0, -8)); letra(a, (.12, .9), "$p$", (-8, 0)); letra(a, (.56, .45), r"$\leq\sqrt{2}\,\rho$", (20, 8), fontsize=8); letra(a, (-.5, 0), r"$\rho$", (0, 6)); a.set_xlim(-1.2, 1.65); a.set_ylim(-1.5, 1.55); limpa(a, "$p$ invade o segmento")
    a = ax[2]; al = np.radians(62); a.plot([0, 2.3], [0, 0], color="k", lw=1.6); a.plot([0, 2*np.cos(al)], [0, 2*np.sin(al)], color="k", lw=1.6); v = (1.15, 0); q = (.98*np.cos(al), .98*np.sin(al)); a.plot(*arco(v, 1., 0, 2*np.pi), "--", color=CINZA, lw=.8)
    a.plot([v[0], q[0]], [0, q[1]], color=LAR, lw=.9); a.plot(*v, "o", color=VERM, ms=3.5); a.plot(*q, "o", color=LAR, ms=3.5); a.plot([0, .15, 2.15], [0, 0, 0], "k.", ms=5); letra(a, (0, 0), "$z$", (-7, 0)); letra(a, v, "$v$", (0, -8)); letra(a, q, "$p$", (-8, 2)); letra(a, (.3, .17), r"$\phi$", (0, 0), color=CINZA)
    a.set_xlim(-.3, 2.45); a.set_ylim(-1.15, 1.85); limpa(a, "segmentos vizinhos"); salva(fig, "provas")

def c7_agudo():
    f = math.radians(12); P = [(0., 0.), (1., 0.), (.93*math.cos(f), .93*math.sin(f))]; S = [(0, 1), (1, 2), (2, 0)]; fig, ax = plt.subplots(2, 1, figsize=(L*.92, 1.75), layout="constrained")
    Q, T, s = ruppert(P, S, 20, limite=60); desenha(ax[0], Q, T, s); limpa(ax[0], "pontos médios: 60 pontos, e o processo continua"); print("menor lado com 60 pontos: %.1e" % min(math.dist(Q[a], Q[b]) for a, b in s))
    Q, T, s = ruppert(P, S, 20, limite=3000); print("com 3000 pontos: %.1e" % min(math.dist(Q[a], Q[b]) for a, b in s))
    V = list(P); C = []                                         # cascas: cortes em potências de 2
    for k, r in ((1, 1.), (2, .93)):
        ind = [0]
        for j in range(5, 0, -1):
            if 2.0**-j < r*.75: V.append((P[k][0]/r*2.0**-j, P[k][1]/r*2.0**-j)); ind.append(len(V)-1)
        ind.append(k); C += list(zip(ind, ind[1:]))
    C.append((1, 2)); D = [tuple(t) for t in triangulos(delaunay_restrita(V, C)).tolist()]; c0 = [(V[a], V[b]) for a, b in C]; D = [t for t in D if dentro(centro(V, t), c0)]; desenha(ax[1], V, D, C)
    for j in range(5, 0, -1): t = np.linspace(-.07, f+.07, 20); ax[1].plot(2.0**-j*np.cos(t), 2.0**-j*np.sin(t), ":", color=VERM, lw=.8)
    limpa(ax[1], "cascas concêntricas: cortes a distâncias $2^{-k}$ do ápice"); salva(fig, "agudo")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [c7_lago, tabela7, c7_ideia, c7_provas, c7_agudo]): f()
