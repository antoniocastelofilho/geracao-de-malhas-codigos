"""Gera as figuras e os números do capítulo de quadtrees."""
from figuras_frente import *
from quadtree import Quadtree
from folhas import triangula
from ajuste import ajusta
from octree import Octree, tetraedros
from itertools import product

def quadros(a, Q, **k): a.add_collection(PolyCollection([[(c[0]-s/2, c[1]-s/2), (c[0]+s/2, c[1]-s/2), (c[0]+s/2, c[1]+s/2), (c[0]-s/2, c[1]+s/2)] for c, s in map(Q.caixa, Q.folhas)], **{**dict(fc="none", ec=AZUL, lw=.5), **k}))
def sinal(P, S):
    """Distância com sinal ao contorno: negativa na água."""
    A = np.array([P[a] for a, _ in S]); D = np.array([P[b] for _, b in S]) - A; C = [(P[a], P[b]) for a, b in S]; n2 = (D*D).sum(1)
    def f(x):
        r = np.array(x) - A; t = np.clip((r*D).sum(1)/n2, 0, 1); d = float(np.sqrt((((r - t[:, None]*D)**2).sum(1)).min()))
        return -d if dentro(x, C) else d
    return f
def area(P, T): return sum(orient(*(P[i] for i in t)) for t in T)/2
RAIZ = ((.3, -.6), 3.4)
def arvore_lago(f, h, nmax=12):
    """Divide só as células que tocam a água e têm lado maior que h."""
    Q = Quadtree(*RAIZ); Q.refina(lambda c, s: f(c) < s*.7072 and s > h(c), nmax); n = len(Q.folhas); Q.balanceia(); return Q, n

def c9_arvore():
    x = (.31, .37); fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained"); Q = Quadtree(); Q.refina(lambda c, s: max(abs(c[0]-x[0]), abs(c[1]-x[1])) < s/2, 6); n = len(Q.folhas)
    quadros(ax[0], Q); ax[0].plot(*x, "o", ms=2, color=VERM); Q.balanceia(); quadros(ax[1], Q); P, T = triangula(Q); malha(ax[2], P, T, fc="none"); print("arvore:", n, len(Q.folhas), "triângulos", len(T))
    for a, t in zip(ax, ("a árvore", "balanceada", "triângulos")): a.set_xlim(-.01, 1.01); a.set_ylim(-.01, 1.01); limpa(a, t)
    salva(fig, "arvore")

def c9_morton():
    fig, ax = plt.subplots(1, 2, figsize=(L*.75, 1.75), layout="constrained")
    def idx(l, i, j): return sum(((i >> k & 1) | (j >> k & 1) << 1) << 2*k for k in range(l))
    for a, m in ((ax[0], 0), (ax[1], 1)):
        Q = Quadtree(); Q.refina(lambda c, s: s > .3 or m and math.dist(c, (.4, .6)) < .9*s, 4 if m else 2); Q.balanceia(); quadros(a, Q)
        F = sorted(Q.folhas, key=lambda q: idx(*q) << 2*(8-q[0])); C = np.array([Q.caixa(q)[0] for q in F]); a.plot(*C.T, color=LAR, lw=.9)
        if not m:
            for k, c in enumerate(C): a.text(c[0]+.03, c[1]+.03, str(idx(*F[k])), fontsize=7, color="k")
        a.set_xlim(-.01, 1.01); a.set_ylim(-.01, 1.01); limpa(a)
    salva(fig, "morton")

def c9_ajuste():
    P, S = lago(); f = sinal(P, S); alvo = sum(P[a][0]*P[b][1]-P[b][0]*P[a][1] for a, b in S)/2; print("área exata", alvo)
    for h in (.05, .0125):
        Q, n = arvore_lago(f, lambda x: h if h > .02 else max(h, .3*abs(f(x)))); V, T = triangula(Q); print("h", h, "folhas", n, len(Q.folhas), "triângulos de fundo", len(T))
        for al in (0, .1, .2, .3, .35, .4, .45):
            W, U = ajusta(V, T, f, al); inv = sum(orient(*(W[i] for i in t)) <= 0 for t in U); print("  alfa", al, len(U), "ângulos %.1f %.1f" % extremos(W, U), "invertidos", inv, "erro da área %.2f%%" % (100*(area(W, U)/alvo-1)), flush=True)
    Q, n = arvore_lago(f, lambda x: .055); V, T = triangula(Q); fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained")
    for a, al, t in zip(ax, (None, 0, .3), ("a malha de fundo", "só recorte", "ajuste e recorte")):
        X, Y = (V, T) if al is None else ajusta(V, T, f, al); malha(a, X, Y, fc="none", lw=.5); linhas(a, P, S, color=LAR if al is None else "k", lw=.9); a.set_xlim(1.08, 1.68); a.set_ylim(.6, 1.2); limpa(a, t); a.set_clip_on(True)
    salva(fig, "ajuste")

def tabela9():
    """Os três métodos no mesmo lago, com a mesma função de tamanho."""
    P, S = lago(); f = sinal(P, S); alvo = sum(P[a][0]*P[b][1]-P[b][0]*P[a][1] for a, b in S)/2; M = {}
    for nome, h in (("50 m", lambda x: .05), ("variável", lambda x: min(.1, 3**.5*H(x)))):
        t = time.time(); A = ruppert(P, S, 25, lambda x: h(x)/3**.5)[:2]; ta = time.time()-t
        V, R = [tuple(p) for p in P], []                   # contorno dividido conforme h
        for a, b in S:
            m = [(P[a][k]+P[b][k])/2 for k in (0, 1)]; k = max(1, round(math.dist(P[a], P[b])/h(m))); ind = [a, *range(len(V), len(V)+k-1), b]; V += [tuple(P[a][q]+i/k*(P[b][q]-P[a][q]) for q in (0, 1)) for i in range(1, k)]; R += zip(ind, ind[1:])
        t = time.time(); B = avanco(V, R, h); tb = time.time()-t
        t = time.time(); Q, n = arvore_lago(f, h); C = ajusta(*triangula(Q), f, .3); tc = time.time()-t; print(nome, "folhas", n, len(Q.folhas)); M[nome] = A, B, C
        for q, (X, T), z in (("refinamento", A, ta), ("frente", B, tb), ("quadtree", C, tc)): print("  %-12s vértices %d triângulos %d ângulos %.1f %.1f q %.3f área %+.2f%% tempo %.2f" % (q, len(X), len(T), *extremos(X, T), qmed(X, T), 100*(area(X, T)/alvo-1), z), flush=True)
    fig, ax = plt.subplots(3, 1, figsize=(L*.74, 3.5), layout="constrained")
    for a, (X, T), t in zip(ax, M["variável"], ("refinamento de Delaunay", "avanço de fronteira", "quadtree")): malha(a, X, T, fc="none", lw=.3); linhas(a, P, S, lw=.8); a.autoscale(); limpa(a, t)
    salva(fig, "tres")

def diedros(P, T):
    X = np.array(P, float)[np.array(T)]; o = []
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        k, l = [m for m in range(4) if m not in (i, j)]; e = X[:, j]-X[:, i]; e /= np.linalg.norm(e, axis=1)[:, None]; u, v = X[:, k]-X[:, i], X[:, l]-X[:, i]; u = u-(u*e).sum(1)[:, None]*e; v = v-(v*e).sum(1)[:, None]*e
        o.append(np.degrees(np.arccos(np.clip((u*v).sum(1)/np.linalg.norm(u, axis=1)/np.linalg.norm(v, axis=1), -1, 1))))
    return np.array(o).T

def c9_octree():
    f = lambda c: math.dist(c, (.5, .5, .5)) - .33; O = Octree(); O.refina(lambda c, s: s > .3 or abs(f(c)) < .9*s, 5); n = len(O.folhas); O.balanceia(); P, T = tetraedros(O); d = diedros(P, T); print("octree", n, len(O.folhas), "tetraedros", len(T), "por folha %.1f" % (len(T)/len(O.folhas)), "diedros", np.unique(d.round(1)))
    tipos = {}
    for t, x in zip(T, d): tipos.setdefault(tuple(np.sort(x.round(1))), []).append(t)
    for k, v in tipos.items(): print("  tipo", k, len(v))
    O = Octree(); O.refina(lambda c, s: s > .3 or abs(f(c)) < .9*s, 4); O.balanceia(); P, T = tetraedros(O); P = np.array(P); X = P[np.array(T)]
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(L*.9, 2.1), layout="constrained"); a1, a2 = fig.add_subplot(1, 2, 1, projection="3d"), fig.add_subplot(1, 2, 2, projection="3d")
    def faces(sel):
        c = {}
        for t in sel:
            for i in range(4): s = tuple(sorted(t[:i]+t[i+1:])); c[s] = c.get(s, 0)+1
        return [s for s, m in c.items() if m == 1]
    F = faces([t for t, x in zip(T, X) if x[:, 1].mean() > .5]); a1.add_collection3d(Poly3DCollection(P[np.array(F)], fc="#DCEBF5", ec=AZUL, lw=.25)); a1.set_title("meia octree em tetraedros", pad=0)
    c = [p for p in product((-1, 1), repeat=3)]; o = np.zeros(3); v = [np.array(p, float) for p in ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))]
    for i, j in product(range(8), repeat=2):
        if i < j and sum(x != y for x, y in zip(c[i], c[j])) == 1: a2.plot(*zip(c[i], c[j]), color=CINZA, lw=.7)
    for t, cor in (((v[0], v[1], v[2]), "#DCEBF5"), ((v[0], v[2], v[3]), "#F6DEC6")): a2.add_collection3d(Poly3DCollection([t, (o, t[0], t[1]), (o, t[1], t[2]), (o, t[2], t[0])], fc=cor, ec=AZUL, lw=.8, alpha=.7))
    a2.set_title("os cones sobre uma face", pad=0)
    for a, l in ((a1, (0, 1)), (a2, (-1, 1))): a.set_xlim(l); a.set_ylim(l); a.set_zlim(l); a.set_box_aspect((1, 1, 1), zoom=1.15); a.axis("off"); a.view_init(20, -60)
    salva(fig, "octree")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [c9_arvore, c9_morton, c9_ajuste, tabela9, c9_octree]): f()
