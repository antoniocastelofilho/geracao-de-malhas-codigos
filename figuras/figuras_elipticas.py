"""Gera as figuras e os números do capítulo de equações diferenciais."""
import sys
from figuras_algebricas import *
from eliptica import aneis, winslow

def eixos(Q, p, q):
    """Controles dados na direção de i (p) e de j (q), em funções do vértice, postos na ordem dos anéis de uma grade com n + 1 colunas consecutivas."""
    A, _ = aneis(Q); a, b = A[:, 1]-A[:, 0], A[:, 3]-A[:, 0]; c = A[:, 0]; f = lambda d: np.where(abs(d) == 1, np.sign(d)*q(c), np.sign(d)*p(c)); return f(a), f(b)
def energia(X, Q):
    """Integrais de |grad xi|^2 e |grad eta|^2 em uma grade (m x n) de células, por célula, no centro."""
    Z = X[Q]; a = (Z[:, 1]+Z[:, 2]-Z[:, 0]-Z[:, 3])/2; b = (Z[:, 2]+Z[:, 3]-Z[:, 0]-Z[:, 1])/2; J = det(a, b); return ((b*b).sum(1)/J).sum(), ((a*a).sum(1)/J).sum()
def jacobi(X, Q, tol=1e-8):
    X = X.copy(); A, _ = aneis(Q); from eliptica import sistema; k = 0; e = np.ptp(X, axis=0).max()
    while True:
        W = sistema(X, A, 0, 0); novo = -(W[:, 1:, None]*X[A[:, 1:]]).sum(1)/W[:, :1]; d = abs(novo-X[A[:, 0]]).max(); X[A[:, 0]] = novo; k += 1
        if d < tol*e or k > 30000: return X, k
def comprimento(X, Q):
    """Resolve r_xixi + r_etaeta = 0, cada vértice na média dos quatro vizinhos."""
    from scipy.sparse import coo_matrix; A, _ = aneis(Q); X = X.copy(); v = A[:, 0]; W = coo_matrix((np.ones(4*len(v)), (np.repeat(np.arange(len(v)), 4), A[:, [1, 3, 5, 7]].ravel())), (len(v), len(X))).tocsr(); from scipy.sparse import identity; b = np.setdiff1d(np.arange(len(X)), v); X[v] = spsolve((4*identity(len(v))-W[:, v]).tocsc(), W[:, b]@X[b]); return X
def compara():
    G = {}
    for n in (10, 20, 40, 80):
        X, Q = quads(tfi(*curvas_dobra(n))); Y, k = winslow(X, Q); C = comprimento(X, Q); kj = jacobi(X, Q)[1] if n <= 40 else 0
        for nome, Z in (("transfinita", X), ("comprimento", C), ("Winslow", Y)): s = cantos(Z, Q).min(1); print(n, nome, "avesso", (s <= 0).sum(), "de", len(s), "menor seno %.3f" % s.min(), "" if (s <= 0).any() else "energias n/m ajustadas %.3f %.3f raiz %.3f" % (*energia(Z, Q), math.sqrt(np.prod(energia(Z, Q)))))
        print("   voltas: sistema %d, ponto a ponto %d" % (k, kj)); G[n] = X, C, Y, Q
    return G
def regiao(m=160): b, t, e, d = curvas_dobra(m); return b, t, e, d
def conforme4(h=.03, m=160):
    """Resolve os dois problemas mistos na região, por elementos finitos."""
    b, t, e, d = regiao(m); C = np.concatenate([b[:-1], d[:-1], t[::-1][:-1], e[::-1][:-1]]); lado = np.repeat(np.arange(4), m); V = [tuple(map(float, x)) for x in C]; P, T, _ = ruppert(V, [(i, (i+1) % len(V)) for i in range(len(V))], 25, lambda x: h); T = np.array(T); u, i = np.unique(T, return_inverse=True); P = np.array(P)[u]; T = i.reshape(-1, 3); S = laplaciano(P, T)[0].tocsr()
    from collections import Counter; L_ = Counter(frozenset(x) for z in T.tolist() for x in ((z[0], z[1]), (z[1], z[2]), (z[2], z[0]))); bd = np.array(sorted({v for x, c in L_.items() if c == 1 for v in x})); from scipy.spatial import cKDTree
    fina = [np.stack([np.interp(np.linspace(0, m, 40*m+1), np.arange(m+1), c[:, k]) for k in (0, 1)], 1) for c in (b, d, t, e)]; dist = [cKDTree(c).query(P[bd])[0] < 1e-9 for c in fina]; R = []
    for zero, um in ((3, 1), (0, 2)):
        x = np.zeros(len(P)); z, w = bd[dist[zero]], bd[dist[um]]; x[w] = 1; f = np.union1d(z, w); l = np.setdiff1d(np.arange(len(P)), f); x[l] = spsolve(S[l][:, l].tocsc(), -S[l][:, f]@x[f]); R.append((x, x@(S@x)))
    return P, T, *R
def modulo():
    for h in (.06, .03, .015): P, T, (x, A), (y, B) = conforme4(h); print("h %.3f, %d triângulos: |grad xi|^2 %.5f, |grad eta|^2 %.5f, módulo entre %.4f e %.4f" % (h, len(T), A, B, 1/B, A), flush=True)

def c4_compara():
    G = compara()[20]; fig, ax = plt.subplots(1, 3, figsize=(L, 1.65), layout="constrained")
    for a, Z, n in zip(ax, G[:3], ("transfinita", r"$\Delta x=\Delta y=0$ no quadrado", "Winslow")):
        m = cantos(Z, G[3]).min(1) <= 0; a.add_collection(PolyCollection(Z[G[3][m]], fc="#E8604C", ec=VERM, lw=1.1, zorder=3)); traca(a, Z.reshape(21, 21, 2)); a.set_aspect("equal"); a.autoscale_view(); limpa(a, n)
    salva(fig, "compara4")
def c4_temperatura():
    P, T, (x, A), (y, B) = conforme4(.03); fig, ax = plt.subplots(1, 3, figsize=(L, 1.65), layout="constrained"); b, t, e, d = regiao(); m = 1/A; nx = 28; ny = max(2, round(nx*A)); print("módulo %.3f, linhas %d x %d" % (A, nx, ny))
    for a, (u, cor, k, n) in zip(ax[:2], ((x, LAR, nx, r"$\xi$: da esquerda à direita"), (y, AZUL, ny, r"$\eta$: de baixo para cima"))): a.tricontour(P[:, 0], P[:, 1], T, u, levels=np.arange(1, k)/k, colors=cor, linewidths=.6); limpa(a, n)
    ax[2].tricontour(P[:, 0], P[:, 1], T, x, levels=np.arange(1, nx)/nx, colors=LAR, linewidths=.6); ax[2].tricontour(P[:, 0], P[:, 1], T, y, levels=np.arange(1, ny)/ny, colors=AZUL, linewidths=.6); limpa(ax[2], "as duas: conforme")
    for a in ax:
        for c in (b, t, e, d): a.plot(*c.T, color="k", lw=.9)
        a.set_aspect("equal")
    salva(fig, "calor4")
def c4_controle():
    n = 20; X, Q = quads(tfi(*curvas_dobra(n))); fig, ax = plt.subplots(1, 3, figsize=(L, 1.65), layout="constrained")
    for a, c, t in zip(ax, (0, -2.5, 2.5), ("sem controle", "junto à base", "junto ao topo")):
        p, q = eixos(Q, lambda v: 0*v, lambda v: 0*v+c/n); Y, k = winslow(X, Q, p, q); s = cantos(Y, Q).min(); Z = Y.reshape(n+1, n+1, 2); g = np.linalg.norm(Z[n//2, 1]-Z[n//2, 0]), np.linalg.norm(Z[n//2, -1]-Z[n//2, -2]); print("controle", c, "voltas", k, "menor seno %.3f, passo no meio: base %.4f topo %.4f" % (s, *g)); traca(a, Z); a.set_aspect("equal"); a.autoscale_view(); limpa(a, t)
    salva(fig, "controle4")
def c4_blocos():
    V, B, A, c, P, Q = canal(); Y, k = winslow(P, Q); s = lambda Z: cantos(Z, Q).min(); print("canal: voltas", k, "menor seno antes %.3f depois %.3f" % (s(P), s(Y)))
    fig, ax = plt.subplots(1, 2, figsize=(L, 1.65), layout="constrained")
    for a, Z, t in zip(ax, (P, Y), ("blocos algébricos", "depois do método elíptico")): malha(a, Z, Q.tolist(), lw=.35); a.set_aspect("equal"); a.autoscale_view(); limpa(a, t)
    salva(fig, "blocos4")
def perfil4():
    """Perfil muito arqueado, com o lado de baixo côncavo, e grade em O."""
    m, n = 96, 24; z = np.exp(-2j*np.pi*np.arange(m)/m); cen = -.08+.45j; W = joukowski(z, cen, 1.04); C = .15j+5*z
    I = np.arange(m*(n+1)).reshape(m, n+1); I2 = np.concatenate([I, I[:1]]); Q = np.stack([I2[:-1, :-1], I2[1:, :-1], I2[1:, 1:], I2[:-1, 1:]], -1).reshape(-1, 4); s = np.linspace(0, 1, n+1); R = {}
    for nome, f in (("segmentos", s), ("mais juntos", np.expm1(3*s)/np.expm1(3))): G = W[:, None]*(1-f)+C[:, None]*f; X = np.stack([G.real, G.imag], -1).reshape(-1, 2); c = cantos(X, Q).min(1); print("perfil", nome, "avesso", (c <= 0).sum(), "de", len(c), "menor seno %.3f" % c.min()); R[nome] = X
    for c in (0, -2, -3.5):
        A, E = aneis(Q); d1, d3 = A[:, 1]-A[:, 0], A[:, 3]-A[:, 0]; g = lambda d: np.where(abs(d) == 1, np.sign(d)*c/n, 0); Y, k = winslow(R["mais juntos"], Q, g(d1), g(d3)); t = cantos(Y, Q).min(1); H = Y.reshape(m, n+1, 2); print("   Winslow, controle", c, "voltas", k, "avesso", (t <= 0).sum(), "menor seno %.3f" % t.min(), "primeiro passo %.4f a %.4f" % (np.linalg.norm(H[:, 1]-H[:, 0], axis=1).min(), np.linalg.norm(H[:, 1]-H[:, 0], axis=1).max())); R[c] = Y
    return R, Q, m, n
def c4_perfil():
    R, Q, m, n = perfil4(); fig, ax = plt.subplots(1, 3, figsize=(L, 1.6), layout="constrained")
    for a, k, t in zip(ax, ("mais juntos", 0, -3.5), ("segmentos", "Winslow", "com controle")):
        X = R[k]; w = cantos(X, Q).min(1) <= 0; a.add_collection(PolyCollection(X[Q[w]], fc="#E8604C", ec=VERM, lw=.9, zorder=3)); H = X.reshape(m, n+1, 2); traca(a, H, True, lw=.35); a.plot(*np.concatenate([H, H[:1]])[:, 0].T, color=LAR, lw=1.3, zorder=4); a.set_aspect("equal"); a.set_xlim(-2.8, 2.8); a.set_ylim(-1.7, 2.7); limpa(a, t)
    salva(fig, "perfil4")

if __name__ == "__main__":
    for f in ([globals()[n] for n in sys.argv[1:]] if len(sys.argv) > 1 else [c4_compara, modulo, c4_temperatura, c4_controle, c4_blocos, c4_perfil]): f()
