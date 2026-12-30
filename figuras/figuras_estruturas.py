"""Gera as figuras e os números do capítulo de estruturas de dados e qualidade."""
import sys, time
from figuras_implicita import *
from mate import Mate
from forma import angulos, nota, raios
from laplace import laplaciano

def lanterna(m, n):
    """Lanterna de Schwarz em um cilindro de raio 1 e altura 1: m pontos em cada um de n + 1 círculos."""
    a = 2*np.pi*(np.arange(m)[None]+.5*(np.arange(n+1)[:, None] % 2))/m; P = np.stack([np.cos(a), np.sin(a), np.repeat(np.arange(n+1)[:, None]/n, m, 1)], -1).reshape(-1, 3); v = lambda i, j: i*m+j % m; T = []
    for i in range(n):
        for j in range(m): T += [(v(i, j), v(i, j+1), v(i+1, j+(i % 2))), (v(i+1, j+(i % 2)), v(i, j+1), v(i+1, j+1+(i % 2)))] if i % 2 == 0 else [(v(i+1, j), v(i, j), v(i+1, j+1)), (v(i, j), v(i, j+1), v(i+1, j+1))]
    return P, np.array(T)
def area(P, T): X = P[T]; return np.linalg.norm(np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]), axis=1).sum()/2
def lanternas():
    f = lambda m, n: 2*m*math.sin(np.pi/m)*math.sqrt(1+n*n*(1-math.cos(np.pi/m))**2)
    for m in (8, 16, 32):
        o = []
        for n in (m, m*m, m**3):
            if n <= 1100: P, T = lanterna(m, n); A = angulos(P, T); X = P[T]; N = np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]); c = X.mean(1)*[1, 1, 0]; an = np.degrees(np.arccos(np.clip((N*c).sum(1)/np.linalg.norm(N, axis=1)/np.linalg.norm(c, axis=1), -1, 1))); o.append("%.3f (fórmula %.3f), maior ângulo %.1f, normal %.1f" % (area(P, T), f(m, n), A.max(), max(an.max(), 0)))
            else: o.append("fórmula %.1f" % f(m, n))
        print("lanterna", m, " | ".join(o))
    print("limite n = m^2: %.3f; conferência" % (2*np.pi*math.sqrt(1+np.pi**4/4)), Mate(lanterna(8, 6)[1]).confere())
def tempos():
    """Todas as estrelas: varrendo a lista de triângulos e girando."""
    for n in (20, 40, 80, 160):
        I = np.arange((n+1)**2).reshape(n+1, n+1); a, b, c, d = (x.ravel() for x in (I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:])); T = np.r_[np.c_[a, b, c], np.c_[a, c, d]]; t = time.perf_counter(); S = [np.flatnonzero((T == v).any(1)) for v in range((n+1)**2)]; t1 = time.perf_counter()-t; t = time.perf_counter(); M = Mate(T); t2 = time.perf_counter()-t; t = time.perf_counter(); D = M.leques(); t3 = time.perf_counter()-t; assert all(set(M.cel[D[v][0][0]]) == set(S[v]) for v in range(0, len(S), 7)); print(len(T), "triângulos: varrendo %.3f s, montar %.4f s, girar %.4f s" % (t1, t2, t3), flush=True)
def cg(S, b, tol=1e-8):
    x = np.zeros(len(b)); r = b.copy(); p = r.copy(); g = r@r; g0 = g; k = 0
    while g > tol**2*g0: q = S@p; a = g/(p@q); x += a*p; r -= a*q; h = r@r; p = r+h/g*p; g = h; k += 1
    return k
def rigidez():
    """Um só vértice é levado para junto de um lado oposto: autovalores e gradientes conjugados."""
    from scipy.sparse.linalg import eigsh; P, T, _ = ruppert([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 1), (1, 2), (2, 3), (3, 0)], 28, lambda x: .05); P, T = np.array(P), np.array(T); b = (P[:, 0]*(1-P[:, 0])*P[:, 1]*(1-P[:, 1]) < 1e-12); v = np.argmin(np.hypot(*(P-.5).T)); est = T[(T == v).any(1)]; t = est[0]; i = t.tolist().index(v); u, w = P[t[i-2]], P[t[i-1]]; e = (w-u)/np.linalg.norm(w-u); pe = u+((P[v]-u)@e)*e; alt = P[v]-pe
    for f in (1, .3, .1, .03, .01):
        X = P.copy(); X[v] = pe+f*alt; q = nota(X, T); S, m = laplaciano(X, T); S = S.tocsr()[~b][:, ~b]; lam = eigsh(S, 1, return_eigenvectors=False)[0]; g = np.bincount(T.ravel()).max(); mi = eigsh(S, 1, sigma=0, return_eigenvectors=False)[0]; A = angulos(X, T); print("altura x %.2f: %d triângulos, menor nota %.4f, média %.3f, ângulos %.1f a %.1f, maior autovalor %.2f, limites %.2f a %.2f, menor %.4f, condição %.0f, voltas %d" % (f, len(T), q.min(), q.mean(), A.min(), A.max(), lam, 3**.5/2/q.min(), g*3**.5/q.min(), mi, lam/mi, cg(S, m[~b])))
def formas():
    for n, V in (("equilátero", [(0, 0), (1, 0), (.5, 3**.5/2)]), ("retângulo", [(0, 0), (1, 0), (0, 1)]), ("agulha", [(0, 0), (.1, 0), (.05, 1)]), ("achatado", [(0, 0), (1, 0), (.5, .1)])): P = np.array(V, float); T = np.array([[0, 1, 2]]); print(n, np.round(angulos(P, T)[0], 1), "nota %.3f raios %.3f" % (nota(P, T)[0], raios(P, T)[0]), "maior autovalor %.2f" % np.linalg.eigvalsh(laplaciano(P, T)[0].toarray()).max(), "2/sen %.2f" % (2/np.sin(np.radians(angulos(P, T).max()))))

def c2_giro():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.7), layout="constrained"); P = np.array([(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2)], float); P[4] = 1.05, .95; C = [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8), (4, 8, 7)]; M = Mate(C); D = M.leques()
    def desenha(a, P, C, L, v, seta=True):
        a.add_collection(PolyCollection([P[list(c)] for c in C], fc="#EEF4F8", ec=AZUL, lw=.8)); cel = [M.cel[h] for h in L] if seta else L; ce = [P[list(C[c])].mean(0) for c in cel]
        for k, c in enumerate(cel): a.add_patch(plt.Polygon(P[list(C[c])], fc="#F9D9B8", ec=AZUL, lw=.8)); a.text(*ce[k], str(k+1), ha="center", va="center", fontsize=8.5)
        a.plot(*P[v], "o", color=VERM, ms=5, zorder=5); a.set_aspect("equal"); a.autoscale_view(); return ce
    ce = desenha(ax[0], P, C, D[4][0][0], 4); limpa(ax[0], "vértice de dentro")
    raio = .33; an = lambda c: math.degrees(math.atan2(*(np.array(c)-P[4])[::-1])); 
    from matplotlib.patches import Arc
    desenha(ax[1], P, C, D[1][0][0], 1); limpa(ax[1], "no contorno")
    Q = np.array([(0, 0), (1.05, -.2), (.95, .65), (.15, 1), (-1, .55), (-1.05, -.3), (-.25, -.9)], float); E = [(0, 1, 2), (0, 2, 3), (0, 4, 5), (0, 5, 6)]; ax[2].add_collection(PolyCollection([Q[list(c)] for c in E[:2]], fc="#F9D9B8", ec=AZUL, lw=.8)); ax[2].add_collection(PolyCollection([Q[list(c)] for c in E[2:]], fc="#CFE6DB", ec=AZUL, lw=.8)); ax[2].plot(0, 0, "o", color=VERM, ms=5, zorder=5); ax[2].set_aspect("equal"); ax[2].autoscale_view(); limpa(ax[2], "dois leques")
    salva(fig, "giro2")
def c2_mate():
    """Meias-arestas de duas células vizinhas."""
    fig, a = plt.subplots(figsize=(L*.6, 1.5), layout="constrained"); P = np.array([(0, 0), (1.5, -.1), (1.6, 1.1), (.1, 1.05), (2.75, .45)], float); C = [(0, 1, 2, 3), (1, 4, 2)]; nomes = {}
    for k, c in enumerate(C):
        X = P[list(c)]; m = X.mean(0); a.fill(*X.T, fc="#EEF4F8", ec=CINZA, lw=.7); n = len(c)
        for i in range(n):
            p, q = X[i], X[(i+1) % n]; d = (q-p)/np.linalg.norm(q-p); nn = np.array([-d[1], d[0]]); s, e = p+.13*d+.075*nn, q-.13*d+.075*nn; cor = LAR if (c[i], c[(i+1) % n]) in ((1, 2), (2, 1)) else AZUL; a.annotate("", e, s, arrowprops=dict(arrowstyle="-|>", color=cor, lw=1.3, mutation_scale=8, shrinkA=0, shrinkB=0)); a.text(*((s+e)/2+.11*nn), str(i+(0 if k == 0 else 4)), ha="center", va="center", fontsize=8, color=cor)
    a.plot(*P.T, "o", color="k", ms=3); a.set_aspect("equal"); a.autoscale_view(); limpa(a); salva(fig, "mate2")
def c2_lanterna():
    fig = plt.figure(figsize=(L, 1.7))
    for k, (m, n) in enumerate(((12, 5), (12, 20), (12, 70))): P, T = lanterna(m, n); a = fig.add_axes([k/3-.02, -.1, .37, 1.08], projection="3d"); X = P[T]; c = X.mean(1); N = np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]); olho = np.array([.5, -3**.5/2, 0]); A0 = area(P, T); pinta(a, P, T[c@olho > -.02], lw=.15, elev=0, azim=-60, zoom=1.15, luz=(.2, -.8, .35)); fig.text(k/3+.165, .91, "%d x %d: área %s" % (m, n, ("%.2f" % A0).replace(".", ",")), ha="center", fontsize=9)
    fig.savefig(SAIDA/"lanterna2.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.7]]), pad_inches=0); plt.close(fig)
def c2_vizinhos():
    """O canto oposto em triângulos, a dúvida no quadrilátero e a vizinhança pelo lado."""
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), layout="constrained")
    def cel(a, V, fc="#EEF4F8"): a.add_patch(plt.Polygon(V, fc=fc, ec=AZUL, lw=.9))
    def seg(a, p, q): a.plot(*zip(p, q), color=LAR, lw=2.4, solid_capstyle="round", zorder=4)
    def liga(a, p, q): a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=CINZA, lw=1, mutation_scale=8, shrinkA=5, shrinkB=1), zorder=5)
    a = ax[0]; A, B, C, D = (0, 0), (.95, -.65), (.95, .65), (1.9, .1); cel(a, [A, B, C], "#F9D9B8"); cel(a, [B, D, C]); seg(a, B, C); a.plot(*A, "o", color=VERM, ms=4.5, zorder=6); a.text(-.12, 0, "$c$", ha="right", va="center"); liga(a, A, (.9, 0)); limpa(a, "triângulos: um lado")
    a = ax[1]; Q = [(0, 0), (1, 0), (1.05, 1), (0, 1)]; cel(a, Q, "#F9D9B8"); cel(a, [Q[1], (1.8, .1), (1.75, 1.05), Q[2]]); cel(a, [Q[3], Q[2], (.5, 1.75)]); seg(a, Q[1], Q[2]); seg(a, Q[2], Q[3]); a.plot(0, 0, "o", color=VERM, ms=4.5, zorder=6); a.text(-.1, -.02, "$c$", ha="right", va="center"); liga(a, (0, 0), (.99, .55)); liga(a, (0, 0), (.5, .97)); limpa(a, "quadrilátero: dois")
    a = ax[2]; s = .11; cel(a, [(0, 0), (1, 0), (1, 1), (0, 1)], "#F9D9B8"); cel(a, [(1+2*s, 0), (1.95+s, .5), (1+2*s, 1)]); cel(a, [(0, 1+2*s), (1, 1+2*s), (.5, 1.75+s)])
    for p, q in (((1, 0), (1, 1)), ((1+2*s, 0), (1+2*s, 1)), ((0, 1), (1, 1)), ((0, 1+2*s), (1, 1+2*s))): seg(a, p, q)
    for p, q in (((.8, .5), (1.45, .5)), ((.5, .8), (.5, 1.42))): a.annotate("", q, p, arrowprops=dict(arrowstyle="<|-|>", color=CINZA, lw=1, mutation_scale=8, shrinkA=0, shrinkB=0), zorder=5)
    limpa(a, "lado com lado")
    for a in ax: a.margins(.06); a.autoscale_view()
    salva(fig, "vizinhos2")

if __name__ == "__main__":
    for f in ([globals()[n] for n in sys.argv[1:]] if len(sys.argv) > 1 else [lanternas, tempos, rigidez, formas, c2_giro, c2_mate, c2_vizinhos, c2_lanterna]): f()
