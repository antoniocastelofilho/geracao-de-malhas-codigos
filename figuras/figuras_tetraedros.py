"""Gera as figuras e os números do capítulo de malhas de tetraedros."""
from figuras_nuvens import *
from orient3 import orient3
from delaunay3 import Delaunay3, FACES
import refina3 as r3
from refina3 import refina3
from frente3 import avanco3, volume
from fecha3 import fecha3, cavidades
from rede import rede
from recheio import recheio
from melhora3 import melhora3, diedros as died
from octree import Octree, tetraedros as tetra_octree
import pickle

def biela1(p):
    """A biela em um só ponto, sem numpy: bem mais rápida para o refinamento."""
    x, y, z = p; an = lambda c, R, r: math.hypot(math.hypot(x-c, y)-R, z)-r
    def un(f, g, k=.18): t = min(1, max(0, .5+.5*(g-f)/k)); return g*(1-t)+f*t-k*t*(1-t)
    return un(un(an(-.85, .45, .17), an(.95, .28, .13)), math.hypot(x-min(.62, max(-.3, x)), y, z)-.12)
def sementes(d=.18):
    V, S = grade((-1.62, -.93, -.44), .11, (30, 17, 8)); Q, _ = corta(V, S, biela(V)); s = []
    for q in Q.tolist():
        if all(math.dist(q, p) >= d for p in s): s.append(tuple(q))
    return [tuple(p) for p in projeta(biela, np.array(s), 20).tolist()]
def bordo(T):
    T = np.asarray(T); F = np.vstack([T[:, list(f)] for f in FACES]); _, i, n = np.unique(np.sort(F, 1), axis=0, return_inverse=True, return_counts=True); return F[n[i.ravel()] == 1]
def compacta(P, T): u, i = np.unique(np.asarray(T), return_inverse=True); return np.asarray(P)[u], i.reshape(-1, 4)
def razao(P, T):
    X = P[T]; M = X[:, 1:]-X[:, :1]; R = np.linalg.norm(np.linalg.solve(2*M, (M**2).sum(2)[..., None])[..., 0], axis=1); return R/np.min([np.linalg.norm(X[:, i]-X[:, j], axis=1) for i in range(4) for j in range(i)], 0)
proj1 = lambda y: projeta(biela, y[None], 3)[0]
VOL = None
def relata(nome, P, T, t):
    D = died(P, T); v = np.linalg.det(P[T[:, 1:]]-P[T[:, :1]]).sum()/6; B = bordo(T); print("%-24s vértices %d tetraedros %d diedros %.1f %.1f, <10: %d, R/l %.2f, volume %.4f, chi %d, %.1f s" % (nome, len(P), len(T), D.min(), D.max(), (D.min(1) < 10).sum(), razao(P, T).max(), v, euler(B), t), flush=True)

def malhas():
    """As cinco malhas da biela, antes e depois da melhoria; guarda em saida//c12.pkl."""
    M = {}; g = .004; n = np.ceil(np.array(CAIXA[1])/g).astype(int); c = 0
    for i in range(0, n[0], 20): I = np.indices((min(20, n[0]-i), n[1], n[2])).reshape(3, -1).T+[i, 0, 0]; c += (biela(np.array(CAIXA[0])+g*(I+.5)) < 0).sum()
    print("volume da biela %.5f" % (c*g**3))
    X = sementes(); print("sementes", len(X)); t = time.time(); P, T, F = refina3(biela1, X, 2., .06, .08); t = time.time()-t; M["refinamento"] = (*compacta(P, T), t)
    P, T, _ = M["refinamento"]; S = bordo(T); u, i = np.unique(S, return_inverse=True); Q, S = P[u], i.reshape(-1, 3)[:, ::-1]
    t = time.time(); R, W, sobra = avanco3(Q, S.tolist(), .095); v = sum(volume(*(R[i] for i in q)) for q in W); print("frente: superfície", len(Q), len(S), "tetraedros", len(W), "sobraram", len(sobra), "faces em", [len(c) for c in cavidades(sobra)], "volume preenchido %.2f%%" % (100*v/(np.linalg.det(P[T[:, 1:]]-P[T[:, :1]]).sum()/6))); M["_sobra"] = (R, sobra, Q, S)
    R, W, d = fecha3(R, W, sobra); print("desfeitos", d); M["frente"] = (*compacta(R, W), time.time()-t)
    h = .115; t = time.time(); V, W = rede((-1.62-h/2, -.93, -.44), h, (29, 17, 8)); M["rede"] = (*recheio(biela, V, W, .25), time.time()-t)
    L0, c0 = 3.3, np.array((-1.7, -1.65, -1.65)); f = lambda x: biela(c0+L0*np.atleast_2d(x))/L0; t = time.time(); O = Octree(); O.refina(lambda c, q: q > .3 or f(c)[0] < .87*q and q > 1/32+1e-9, 5); O.balanceia(); V, W = tetra_octree(O); M["octree"] = (*recheio(biela, c0+L0*np.array(V), W, .25), time.time()-t)
    t = time.time(); J = J1a((8, 5, 2), (-1.62, -.93, -.44), 3.24/8); J.refina(lambda c, q: abs(biela(c)[0]) < q, 1); V, W = malha_j1a(J); M["J1a"] = (*recheio(biela, V, W, .25), time.time()-t)
    for n in ("refinamento", "frente", "rede", "octree", "J1a"):
        P, T, t = M[n]; relata(n, P, T, t); t = time.time(); Q = melhora3(P, T, proj1, 15); relata("   melhorada", Q, T, time.time()-t); M[n+"+"] = (Q, T, 0)
    pickle.dump(M, open("../saida/c12.pkl", "wb"))

def tabela_alfa():
    h = .115; V, W = rede((-1.62-h/2, -.93, -.44), h, (29, 17, 8))
    for al in (0, .1, .2, .25, .3, .35, .4): P, T = recheio(biela, V, W, al); relata("rede alfa %.2f" % al, P, T, 0)
    h /= 2; V, W = rede((-1.62-h/2, -.93, -.44), h, (58, 34, 16))
    for al in (0, .1, .2, .25, .3, .35, .4): P, T = recheio(biela, V, W, al); relata("rede fina alfa %.2f" % al, P, T, 0)

def c12_sliver():
    fig = plt.figure(figsize=(L, 1.6)); r = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)])/3**.5; e = .12; s = np.array([(1, 0, e), (0, 1, -e), (-1, 0, e), (0, -1, -e)])/math.sqrt(1+e*e); u, v = np.mgrid[0:2*np.pi:30j, 0:np.pi:16j]
    for k, (X, t) in enumerate(((r, "tetraedro regular"), (s, "lasca"))):
        a = fig.add_axes([k*.33, 0, .33, .9], projection="3d"); a.plot_wireframe(np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v), color="#D5D5D5", lw=.25); a.add_collection3d(Poly3DCollection([X[list(f)] for f in FACES], fc="#9CC7E4", ec=AZUL, lw=1, alpha=.55)); a.scatter(*X.T, s=8, color="k", depthshade=False); a.set_box_aspect((1, 1, 1), zoom=1.45); a.axis("off"); a.view_init(18, 25); fig.text(k*.33+.165, .93, t, ha="center", fontsize=9)
    a = fig.add_axes([.72, .2, .27, .66]); M = pickle.load(open("../saida/c12.pkl", "rb"))
    for n, c, l in (("refinamento", LAR, "antes"), ("refinamento+", AZUL, "depois")): a.hist(died(*M[n][:2]).ravel(), np.arange(0, 181, 5), histtype="step", color=c, lw=1.1); 
    a.set_xticks([0, 60, 120, 180]); a.set_xticklabels(["0°", "60°", "120°", "180°"], fontsize=7); a.set_yticks([]); a.spines["left"].set_visible(False); a.text(.98, .85, "antes", color=LAR, transform=a.transAxes, ha="right", fontsize=8); a.text(.98, .70, "depois", color=AZUL, transform=a.transAxes, ha="right", fontsize=8); fig.text(.855, .93, "diedros da biela", ha="center", fontsize=9); fig.savefig(SAIDA/"lasca.pdf", dpi=300); plt.close(fig)

def corte_malha(a, P, T, z=0.):
    """Tetraedros com centro abaixo do plano: exterior em azul, faces do corte em laranja."""
    K = P[T].mean(1)[:, 2] < z; U = T[K]; B = bordo(U); todo = {tuple(sorted(f)) for f in bordo(T).tolist()}; ext = np.array([tuple(sorted(f)) in todo for f in B.tolist()]); lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3)))
    X = P[B]; n = np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]; s = .5+.5*np.clip(n@np.array((.3, -.5, .8))/math.sqrt(.98), 0, 1); cor = np.where(ext[:, None], np.array(matplotlib.colors.to_rgb("#9CC7E4")), np.array(matplotlib.colors.to_rgb("#F2C49B"))); a.add_collection3d(Poly3DCollection(X, facecolors=s[:, None]*cor, edgecolors="#444444", linewidths=.12))
    a.set_xlim(lim[0][0], lim[1][0]); a.set_ylim(lim[0][1], lim[1][1]); a.set_zlim(lim[0][2], lim[1][2]); a.set_box_aspect(lim[1]-lim[0], zoom=1.12); a.axis("off"); a.view_init(55, -80); a.patch.set_alpha(0)
def quatro(nome, paineis):
    fig = plt.figure(figsize=(L, 2.3))
    for k, (t, des) in enumerate(paineis): a = fig.add_axes([.5*(k % 2), .5*(1-k//2)-.28, .5, 1.06], projection="3d"); fig.text(.5*(k % 2)+.36, .90-.5*(k//2), t, ha="center", fontsize=9); des(a)
    fig.savefig(SAIDA/f"{nome}.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, .12], [L, 2.42]]), pad_inches=0); plt.close(fig)
def c12_cortes():
    M = pickle.load(open("../saida/c12.pkl", "rb")); quatro("cortes", [(t, lambda a, n=n: corte_malha(a, *M[n+"+"][:2])) for t, n in (("Delaunay", "refinamento"), ("avanço de fronteira", "frente"), ("rede cúbica", "rede"), ("octree", "octree"))])
def c12_trava():
    M = pickle.load(open("../saida/c12.pkl", "rb")); R, F, Q, S = M["_sobra"]; C = cavidades(F); fig = plt.figure(figsize=(L, 1.45)); a = fig.add_axes([0, -.45, .52, 1.9], projection="3d"); lim = (np.array((-1.55, -.75, -.3)), np.array((1.45, .75, .3)))
    a.add_collection3d(Poly3DCollection(Q[S], fc="#9CC7E4", ec="none", alpha=.07)); a.add_collection3d(Poly3DCollection(R[np.array(F)], fc=LAR, ec=LAR, lw=.3, alpha=.9)); a.set_xlim(lim[0][0], lim[1][0]); a.set_ylim(lim[0][1], lim[1][1]); a.set_zlim(lim[0][2], lim[1][2]); a.set_box_aspect(lim[1]-lim[0], zoom=1.12); a.axis("off"); a.view_init(55, -80); a.patch.set_alpha(0)
    C.sort(key=len); 
    for k, c in enumerate((C[0], C[-1])):
        a = fig.add_axes([.52+.24*k, -.05, .24, 1.0], projection="3d"); X = R[np.array(c)]; a.add_collection3d(Poly3DCollection(X, fc="#F2C49B", ec=LAR, lw=.8, alpha=.55)); lo, hi = X.reshape(-1, 3).min(0), X.reshape(-1, 3).max(0); m, w = (lo+hi)/2, (hi-lo).max()/2; a.set_xlim(m[0]-w, m[0]+w); a.set_ylim(m[1]-w, m[1]+w); a.set_zlim(m[2]-w, m[2]+w); a.set_box_aspect((1, 1, 1), zoom=1.2); a.axis("off"); fig.text(.64+.24*k, .9, f"{len(c)} faces", ha="center", fontsize=9)
    fig.text(.3, .9, "onde a frente travou", ha="center", fontsize=9); fig.savefig(SAIDA/"trava.pdf", dpi=400, bbox_inches=matplotlib.transforms.Bbox([[0, 0], [L, 1.45]]), pad_inches=0); plt.close(fig)

def c12_protege():
    fig, ax = plt.subplots(1, 2, figsize=(L*.9, 1.6), layout="constrained"); t = np.linspace(-1.6, 1.6, 200); s = lambda t: -.12*t*t
    for a, m in zip(ax, (0, 1)):
        a.plot(t, s(t), color=AZUL, lw=1.4); p, q = np.array([-.62, s(-.62)]), np.array([.62, s(.62)]); c = np.array([0, 0.]); r = np.linalg.norm(p-c); a.plot(*zip(p, q), color="k", lw=1.1); a.add_patch(plt.Circle(c, r, fill=m == 1, fc="#F6DEC6", ec=LAR, lw=.9, zorder=0)); a.plot(*zip(p, q), "o", ms=3.5, color="k", ls=""); a.plot(*c, "o", ms=3.5, color=VERM)
        if m == 0: a.plot([0, 0], [-.75, .75], color=CINZA, lw=.8, ls="--"); a.plot([0, 0], [-.75, .75], "s", ms=3, color=CINZA); a.text(.06, .2, "$m$", color=VERM); a.text(-.45, .33, "$r$", color=LAR); a.text(.08, .7, "$c_1$", va="center"); a.text(.08, -.75, "$c_2$", va="center")
        else: k = np.array([.22, -.36]); a.plot(*k, "s", ms=3.5, color=CINZA); a.text(k[0]+.08, k[1]-.05, "$c$", va="center"); a.text(.06, .1, "$m$", color=VERM); a.plot(*zip(k, p), color=CINZA, lw=.8); a.text(-.3, -.42, r"$\geq R$", color=CINZA, fontsize=8)
        a.set_xlim(-1.5, 1.5); a.set_ylim(-.9, .85); limpa(a, ("a bola de uma face", "um circuncentro que a invade")[m]); a.text(-1.45, -.12, "$S$", color=AZUL)
    salva(fig, "protege")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [malhas, tabela_alfa, c12_sliver, c12_cortes, c12_trava, c12_protege]): f()
