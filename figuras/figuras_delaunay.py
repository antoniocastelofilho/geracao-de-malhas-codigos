"""Gera as figuras e os números das tabelas do capítulo de triangulações de Delaunay (precisa de matplotlib e scipy).
Com o pacote triangle instalado, faz também a comparação com o Triangle."""
from pathlib import Path
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dados_delaunay import cota, eixo, secoes, leito, varredura, NIVEL
from delaunay import delaunay, localiza, insere
from estrutura import triangulos, opostos, troca
from lawson import lawson
from orient import orient
from no_circulo import no_circulo
from restrita import delaunay_restrita, cruza
from relevo import interpola, energia

logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": .02, "pdf.fonttype": 42})
AZUL, LAR, VERDE, CINZA, VERM = "#0072B2", "#B85C00", "#007A5A", "#777777", "#A3262A"
SAIDA = Path(__file__).resolve().parents[1] / "saida"; SAIDA.mkdir(exist_ok=True)
L = 4.95                                            # largura da mancha, em polegadas

def salva(fig, nome): fig.savefig(SAIDA / f"{nome}.pdf", dpi=300); plt.close(fig)
def limpa(a, t=None):
    a.set_aspect("equal"); a.axis("off")
    if t: a.set_title(t, pad=4)
def circ(a, A, B, C, **k):
    bx, by, cx, cy = B[0]-A[0], B[1]-A[1], C[0]-A[0], C[1]-A[1]; d = 2*(bx*cy-by*cx)
    b2, c2 = bx*bx+by*by, cx*cx+cy*cy; o = np.array([A[0]+(cy*b2-by*c2)/d, A[1]+(bx*c2-cx*b2)/d])
    a.add_patch(plt.Circle(o, np.hypot(*(o-A)), fill=False, **k)); return o
def menor_angulo(P, T):
    A = np.array(P)[T]; o = []
    for i in range(3):
        u, v = A[:, (i+1) % 3]-A[:, i], A[:, (i+2) % 3]-A[:, i]
        o.append(np.degrees(np.arctan2(np.abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]), (u*v).sum(1))))
    return np.min(o, axis=0)
def letra(a, p, s, d, **k): a.annotate(s, p, xytext=d, textcoords="offset points", ha="center", va="center", **k)

gx, gy = np.meshgrid((np.arange(401)+.5)/401*4, (np.arange(201)+.5)/201*2); X = np.c_[gx.ravel(), gy.ravel()]
F = cota(X); dA = 8/len(X); volume = lambda s: np.sum(np.clip(NIVEL-s, 0, None))*dA      # km2 x m = hm3

def malhas(m, n):
    P = secoes(m, n); T = varredura(P); op = opostos(T); lawson(P, op)
    r = leito(2*m); Q = P + r; S = [(len(P)+i, len(P)+i+1) for i in range(len(r)-1)]
    return P, Q, S, {"varredura": (P, T), "Delaunay": (P, triangulos(op)), "restrita": (Q, triangulos(delaunay_restrita(Q, S)))}

def tabela():
    print("volume exato %.1f" % volume(F)); R = np.array(leito(2001))
    for m, n in ((7, 9), (13, 15), (25, 29)):
        for nome, (P, T) in malhas(m, n)[3].items():
            z = cota(P); s = interpola(P, z, T, X)
            print(m, n, nome, "pontos", len(P), "tri", len(T), "erro %.2f vol %.1f energia %.2e mediana %.1f barragem %.1f" % (
                np.sqrt(np.mean((s-F)**2)), volume(s), energia(P, z, T), np.median(menor_angulo(P, T)), np.max(interpola(P, z, T, R)-cota(R))), flush=True)

def c6_vale():
    P, Q, S, M = malhas(13, 15); fig, ax = plt.subplots(2, 2, figsize=(L, 2.95), layout="constrained")
    niveis = np.arange(20, 121, 20); cmap = matplotlib.colors.LinearSegmentedColormap.from_list("v", ["#E9F2E4", "#C9B98F", "#8A6B45"])
    def mapa(a, s):
        s = s.reshape(gx.shape); a.contourf(gx, gy, s, np.arange(0, 131, 10), cmap=cmap, zorder=0)
        a.contourf(gx, gy, s, [-99, NIVEL], colors=["#8DBFE0"], zorder=1); a.contour(gx, gy, s, [NIVEL], colors=[AZUL], linewidths=1, zorder=2)
    a = ax[0, 0]; mapa(a, F); a.plot(*np.array(P).T, ".", ms=2.2, color="k", zorder=4); limpa(a, "o vale e as cotas medidas")
    for a, nome, t in zip(ax.ravel()[1:], M, ("triangulação por varredura", "Delaunay", "Delaunay com o leito do rio")):
        p, T = M[nome]; s = interpola(p, cota(p), T, X); mapa(a, s)
        a.triplot(*np.array(p).T, T, color="k", lw=.25, alpha=.75, zorder=3); limpa(a, t)
        if nome == "restrita": a.plot(*np.array(leito(26)).T, color=VERM, lw=1.2, zorder=4)
    for a in ax.ravel(): a.set_xlim(-.02, 4.02); a.set_ylim(-.02, 2.02)
    salva(fig, "vale")

def c6_ideia():
    from scipy.spatial import Voronoi
    P = np.random.default_rng(12).random((22, 2)); T = triangulos(delaunay([tuple(p) for p in P.tolist()]))
    E = np.r_[P, [[-9, -9], [-9, 10], [10, -9], [10, 10]]]; V = Voronoi(E); fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained")
    vor = lambda a, c, w: [a.plot(*V.vertices[r].T, color=c, lw=w, zorder=2) for r in V.ridge_vertices if -1 not in r]
    vor(ax[0], LAR, 1.1); vor(ax[1], "#DDB48C", .8)
    ax[1].triplot(*P.T, T, color=AZUL, lw=.9, zorder=3); ax[2].triplot(*P.T, T, color=AZUL, lw=.7)
    for t in [t for t in T if np.abs(P[t].mean(0)-.5).max() < .24][:3]: circ(ax[2], *P[t], ec=VERM, lw=.9)
    for a, n in zip(ax, ("células de Voronoi", "o grafo dual", "círculos vazios")):
        a.plot(*P.T, "o", color="k", ms=2.4, zorder=5); a.set_xlim(-.06, 1.06); a.set_ylim(-.06, 1.06); limpa(a, n)
    salva(fig, "ideia")

def c6_paraboloide():
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    r = np.random.default_rng(8); P = r.uniform(-1, 1, (13, 2)); T = triangulos(delaunay([tuple(p) for p in P.tolist()])); f = lambda p: (np.asarray(p)**2).sum(-1)
    fig = plt.figure(figsize=(L, 2.35)); a = fig.add_axes([-.03, -.1, .6, 1.2], projection="3d")
    u, t = np.meshgrid(np.linspace(0, 1.25, 12), np.linspace(0, 2*np.pi, 40)); a.plot_wireframe(u*np.cos(t), u*np.sin(t), u*u, color="#BBBBBB", lw=.35, rstride=4, cstride=2)
    H = np.c_[P, f(P)]; b = -.9
    a.add_collection3d(Poly3DCollection(H[T], facecolor="#CFE3F1", edgecolor=AZUL, lw=.7, alpha=.75))
    for x in T: a.plot(*np.c_[P[x[[0, 1, 2, 0]]], np.full(4, b)].T, color=CINZA, lw=.6)
    for h in H: a.plot([h[0]]*2, [h[1]]*2, [b, h[2]], ":", color=CINZA, lw=.5)
    a.scatter(*H.T, s=7, color="k", depthshade=False); a.scatter(*P.T, b, s=4, color=CINZA, depthshade=False)
    a.set_axis_off(); a.view_init(16, -62); a.set_box_aspect((1, 1, 1.05)); a.set_zlim(b, 1.5)
    c = fig.add_axes([.6, .08, .4, .84]); x = np.linspace(-1.3, 1.5, 200); c.plot(x, x*x, color=CINZA, lw=1)
    p, q = -.7, 1.1; g = lambda s: (p+q)*s - p*q; c.plot(x, g(x), color=AZUL, lw=1.2)
    for s, k, d in ((.3, VERDE, (9, -6)), (-1.15, LAR, (11, 2))):
        c.plot([s, s], [0, s*s], ":", color=k, lw=.9); c.plot(s, s*s, "o", ms=4, color=k); c.plot(s, 0, "o", ms=3, color=k)
    c.plot([p, q], [p*p, q*q], "o", color=AZUL, ms=4); c.plot([p, q], [0, 0], color=AZUL, lw=3, alpha=.35, solid_capstyle="butt"); c.axhline(0, color="k", lw=.6)
    letra(c, (.3, .09), r"$\hat d$", (10, -4)); letra(c, (.3, 0), "$d$", (0, -8)); letra(c, (p, p*p), r"$\hat a$", (-9, -3)); letra(c, (q, q*q), r"$\hat b$", (9, -5)); letra(c, (p, 0), "$a$", (0, -8)); letra(c, (q, 0), "$b$", (0, -8))
    c.set_xlim(-1.35, 1.55); c.set_ylim(-.35, 2.1); c.axis("off"); salva(fig, "paraboloide")

def c6_sinais():
    n = 128; h = 2.0**-53; q, r = (12., 12.), (24., 24.); fig, ax = plt.subplots(1, 2, figsize=(L*.86, 1.95), layout="constrained")
    ing = lambda a, b, c: (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    M = np.array([[[np.sign(float(f((.5+i*h, .5+j*h), q, r))) for i in range(n)] for j in range(n)] for f in (ing, orient)])
    cm = matplotlib.colors.ListedColormap([LAR, "#F2E6A0", AZUL])
    for a, m, t in zip(ax, M, ("ponto flutuante", "sinal exato")):
        a.imshow(m, origin="lower", cmap=cm, vmin=-1, vmax=1, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title(t, pad=4)
    print("sinais errados: %.1f%% de %d" % (100*np.mean(M[0] != M[1]), n*n)); salva(fig, "sinais")

def c6_troca():
    P = np.array([[0, .3], [1., -.05], [1.5, .55], [.45, .8]]); fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained")
    for a, T, t in zip(ax, ([[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]), ("antes", "depois")):
        T = np.array(T); a.triplot(*P.T, T, color=AZUL, lw=1.3); print(t, "menor ângulo %.1f" % menor_angulo(P, T).min())
        circ(a, *P[T[0]], ec=VERM if t == "antes" else CINZA, lw=.9)
        for i, d in enumerate(((-7, 2), (4, -8), (7, 2), (-3, 7))): a.plot(*P[i], "ko", ms=3); letra(a, P[i], "$%s$" % "abcd"[i], d)
        a.set_xlim(-.3, 1.75); a.set_ylim(-.62, 1.62); limpa(a, t)
    a = ax[2]; th = np.radians(68); u, v = np.array([1, 0]), np.array([np.cos(th), np.sin(th)]); A, C, B, D = -.75*u, .95*u, -.6*v, .72*v
    a.plot(*np.array([A, B, C, D, A]).T, color=AZUL, lw=1.3); a.plot(*np.array([A, C]).T, color=AZUL, lw=.9); a.plot(*np.array([B, D]).T, "--", color=LAR, lw=.9)
    for p, s, d in ((A, "$a$", (-7, 0)), (B, "$b$", (0, -8)), (C, "$c$", (7, 0)), (D, "$d$", (0, 8)), (0*A, "$m$", (9, -6))): a.plot(*p, "ko", ms=3); letra(a, p, s, d)
    for p, s, d in ((A/2, r"$\alpha$", (0, 6)), (C/2, r"$\gamma$", (6, 6)), (B/2, r"$\beta$", (-7, 0)), (D/2, r"$\delta$", (-7, 2))): letra(a, p, s, d, color=CINZA)
    a.set_xlim(-1.02, 1.2); a.set_ylim(-1.05, 1.12); limpa(a, "as quatro medidas"); salva(fig, "troca")

def c6_insercao():
    r = np.random.default_rng(3); P = [tuple(p) for p in r.random((26, 2)).tolist()]; op = delaunay(P); T = triangulos(op); p = (.50, .47)
    C = [t for t in T if no_circulo(*(P[i] for i in t), p) > 0]; O = [t for t in T if no_circulo(*(P[i] for i in t), p) <= 0]
    T2 = triangulos(delaunay(P+[p])); novos = [t for t in T2 if 26 in t]; print("cavidade", len(C), "novos", len(novos)); A = np.array(P+[p]); fig, ax = plt.subplots(1, 3, figsize=(L, 1.8), layout="constrained")
    for a, t in zip(ax, ("triângulos em conflito", "a cavidade", "depois da inserção")): a.set_title(t, pad=4)
    ax[0].triplot(*A.T, T, color=AZUL, lw=.7)
    for t in C: circ(ax[0], *A[t], ec=VERM, lw=.6, alpha=.8)
    for a in ax[:2]:
        for t in C: a.fill(*A[t].T, color="#F6D9C4", lw=0, zorder=0)
    ax[1].triplot(*A.T, O, color=AZUL, lw=.7); ax[2].triplot(*A.T, T2, color=AZUL, lw=.7)
    for t in novos: ax[2].fill(*A[t].T, color="#CFE3F1", lw=0, zorder=0)
    for a in ax: a.plot(*A[:-1].T, "k.", ms=3.5); a.plot(*p, "o", color=VERM, ms=4, zorder=5); a.set_xlim(-.03, 1.03); a.set_ylim(-.03, 1.03); a.set_aspect("equal"); a.axis("off")
    salva(fig, "insercao")

def c6_recupera():
    P = [(0., 0.), (6., 0.), (1.4, 1.5), (3.6, 2.2), (2.0, -1.6), (4.4, -1.5)]; op = delaunay(P); u, v = 0, 1; q = [dict(op)]
    alt = lambda p: (orient(P[u], P[v], P[p]), P[p])
    while True:
        K = [(a, b) for a, b in op if alt(a)[0] > 0 and cruza(P, u, v, a, b)]
        if not K: break
        a = max((a for a, _ in K), key=alt); b = next(b for c, b in K if c == a and cruza(P, a, b, op[a, b], op[b, a])); troca(op, a, b); q.append(dict(op))
    print("trocas para recuperar o segmento:", len(q)-1); k = len(q); fig, ax = plt.subplots(1, k, figsize=(L, 1.1), layout="constrained")
    for i, (a, o) in enumerate(zip(ax, q)):
        for e in [e for e in o if e[0] < e[1] or e[::-1] not in o]:
            c = LAR if cruza(P, u, v, *e) else AZUL; a.plot(*zip(P[e[0]], P[e[1]]), color=c, lw=1.1 if c == LAR else .8)
        a.plot([0, 6], [0, 0], "-" if i == k-1 else ":", color=VERM, lw=1.5); a.plot(*zip(*P), "k.", ms=4); limpa(a)
        letra(a, P[0], "$u$", (-5, 0)); letra(a, P[1], "$v$", (5, 0))
    salva(fig, "recupera")

def hilbert(P, k=10):
    r = []
    for x, y in (np.array(P)*2**k).astype(int).tolist():
        d, s = 0, 2**(k-1)
        while s:
            rx, ry = int((x & s) > 0), int((y & s) > 0); d += s*s*((3*rx) ^ ry)
            if not ry:
                if rx: x, y = 2**k-1-x, 2**k-1-y
                x, y = y, x
            s //= 2
        r.append(d)
    return np.argsort(r)

def custo():
    """Triângulos criados (com os do infinito) e passos da caminhada, por ponto inserido."""
    import delaunay as D
    passos = [0]
    def conta(P, op, t, p):
        while True:
            for a, b in (t[:2], t[1:], (t[2], t[0])):
                if orient(P[a], P[b], p) < 0: t = (b, a, op[b, a]); passos[0] += 1; break
            else: return t
            if t[2] < 0: return t
    velho, D.localiza = D.localiza, conta
    for n, rep in ((1000, 10), (4000, 5), (16000, 2)):
        for nome in ("acaso", "x", "hilbert"):
            R = []
            for s in range(rep):
                P = np.random.default_rng(s).random((n, 2)); o = {"acaso": np.arange(n), "x": np.argsort(P[:, 0]), "hilbert": hilbert(P)}[nome]
                P = [tuple(p) for p in P[o].tolist()]; a, b, c = t = (0, 1, 2) if orient(*P[:3]) > 0 else (1, 0, 2); op = {(a, b): c, (b, c): a, (c, a): b}
                for u, v in ((b, a), (c, b), (a, c)): op[u, v], op[v, -1], op[-1, u] = -1, u, v
                passos[0] = tot = 0
                for i in range(3, n): t, m = insere(P, op, i, t); tot += m
                R.append((tot/(n-3), passos[0]/(n-3)))
            print(n, nome, "criados %.2f passos %.1f" % tuple(np.mean(R, axis=0)), flush=True)
    D.localiza = velho

def trocas():
    for n in (100, 200, 400, 800):
        k = [lawson(P, opostos(varredura(P))) for P in ([tuple(p) for p in np.random.default_rng(s).random((n, 2)).tolist()] for s in range(5))]; print("trocas a partir da varredura", n, np.mean(k))

def shewchuk():
    try: import triangle
    except ImportError: return print("pacote triangle ausente")
    N = lambda T: {tuple(sorted(map(int, t))) for t in T}; P, Q, S, M = malhas(13, 15); f = lambda V, o, **k: triangle.triangulate(dict(vertices=V, **k), o)
    print("mesmas malhas:", N(f(P, "")["triangles"]) == N(M["Delaunay"][1]), N(f(Q, "pc", segments=S)["triangles"]) == N(M["restrita"][1]))
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.15), layout="constrained")
    for a, o in zip(ax, ("pc", "pcq20", "pcq30a.01")):
        R = f(Q, o, segments=S); V, T = R["vertices"], R["triangles"]; print(o, len(V), len(T), "menor ângulo %.1f" % menor_angulo(V, T).min())
        a.triplot(*V.T, T, color=AZUL, lw=.35)
        for s in R["segments"]:
            if np.all(np.abs(V[s][:, 1]-eixo(V[s][:, 0])) < .02): a.plot(*V[s].T, color=VERM, lw=1)
        a.set_xlim(-.02, 4.02); a.set_ylim(-.02, 2.02); limpa(a); a.set_title(o, family="monospace", fontsize=8, pad=3)
    salva(fig, "shewchuk")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [tabela, c6_vale, c6_ideia, c6_paraboloide, c6_sinais, c6_troca, c6_insercao, c6_recupera, shewchuk, trocas, custo]): f()
