"""Gera as figuras e os números do capítulo de malhas dinâmicas."""
from figuras_frente import *
from dados_dinamicas import *
from figuras_frente import linhas, malha
from interpola import interpola
from acordados import acordados
from ciclo import ciclo
from melhora3 import diedros
import pickle

def mede3(P, T): D = diedros(P, T); return float(min(D.min(), 180-D.max()))
def por_rbf(P, T, F, alvo, valores, mede, n):
    o, Q = [mede(P, T)], P; fim = valores[-1]
    for a, b in zip(valores, valores[1:]):
        for k in range(1, n+1): Q = Q+interpola(Q[F], alvo((a+k/n*(b-a))/fim)-Q[F], Q)
        if not orientados(Q, T): return Q, a, o
        o.append(mede(Q, T))
    return Q, fim, o

def numeros():
    D = {}; P, T, S = malha_perfil(); F, _ = corpo(P, S); print("perfil", len(P), len(T), "menor ângulo %.1f" % menor2(P, T), "livres", len(P)-len(F))
    for nome, faz, vals, passo in (("gira", gira, np.arange(0, 121, 5.), 2.5), ("sobe", sobe, np.arange(0, 1.41, .1), .05)):
        for k, m in MOLAS2.items(): t = time.time(); D[nome, k] = percorre(P, T, F, faz(P, S, vals[-1]), m, vals, menor2, passo); print(nome, k, "até %.3g" % D[nome, k][1], [round(x, 1) for x in D[nome, k][2]], "%.1f s" % (time.time()-t), flush=True)
        D[nome, "RBF"] = por_rbf(P, T, F, faz(P, S, vals[-1]), vals, menor2, 2); print(nome, "RBF até", D[nome, "RBF"][1], [round(x, 1) for x in D[nome, "RBF"][2]])
    P3, T3, F3, den = malha_casca(); print("casca", len(P3), len(T3), diedros(P3, T3).min(), diedros(P3, T3).max(), flush=True); vals = np.arange(0, .651, .05); al = lambda s: P3[F3]+.65*s*np.outer(den, (1, 0, 0))
    for k, m in MOLAS3.items(): t = time.time(); D["3", k] = percorre(P3, T3, F3, al, m, vals, mede3, .025); print("casca", k, "até %.3g" % D["3", k][1], [round(x, 1) for x in D["3", k][2]], "%.1f s" % (time.time()-t), flush=True)
    D["3", "RBF"] = por_rbf(P3, T3, F3, al, vals, mede3, 2); print("casca RBF até", D["3", "RBF"][1], [round(x, 1) for x in D["3", "RBF"][2]])
    D["perfil"] = P, T, S; D["casca"] = P3, T3; pickle.dump(D, open("../saida/c13.pkl", "wb"))

def preguica():
    P, T, S = pickle.load(open("../saida/c13.pkl", "rb"))["perfil"]; F, _ = corpo(P, S); from molas import arestas
    viz = [[] for _ in P]
    for i, j in arestas(T).tolist(): k = 1/math.dist(P[i], P[j]); viz[i].append((j, k)); viz[j].append((i, k))
    fix = set(F.tolist()); livres = [i for i in range(len(P)) if i not in fix]; d = gira(P, S, 2.)(1)-P[F]; ex = equilibrio(vertice(P, T), F, d, 2); M = np.abs(d).max()
    def comeca():
        x = [(0., 0.)]*len(P)
        for i, q in zip(F.tolist(), d.tolist()): x[i] = tuple(q)
        return x
    for tol in (3e-2, 1e-2, 1e-3, 1e-4):
        x = comeca(); n = acordados(viz, x, livres, [i for i, q in zip(F.tolist(), d.tolist()) if any(q)], tol*M); e = np.linalg.norm(np.array(x)-ex, axis=1).max()/M; y, g = comeca(), 0
        while np.linalg.norm(np.array(y)-ex, axis=1).max()/M > e:
            for i in livres: s = sum(k for _, k in viz[i]); y[i] = tuple(sum(k*y[j][c] for j, k in viz[i])/s for c in (0, 1))
            g += len(livres)
        print("acordados tol", tol, "visitas", n, "erro %.2g" % e, "Gauss-Seidel", g, "livres", len(livres), flush=True)

def volta():
    P, T, S = pickle.load(open("../saida/c13.pkl", "rb"))["perfil"]; D = {}
    for v in (0, 1, 3):
        Q, W, o = P, T, [menor2(P, T)]; t = time.time()
        for k in range(3*72):
            try: Q, W = ciclo(Q, W, S, lambda s: gira(P, S, 360.)((k+s)/72), 1, v)
            except ValueError: break
            o.append(menor2(Q, W))
        D[v] = Q, W, o; print("volta, suavizações", v, "parou em", k+1, "menor %.1f" % min(o), "fim de cada volta", [round(o[i], 1) for i in (72, 144, 216) if i < len(o)], len(W), "%.1f s" % (time.time()-t), flush=True)
    pickle.dump(D, open("../saida/c13v.pkl", "wb"))

def din_perfil():
    D = pickle.load(open("../saida/c13.pkl", "rb")); P, T, S = D["perfil"]; fig, ax = plt.subplots(1, 4, figsize=(L, 1.45), layout="constrained"); F, _ = corpo(P, S)
    A = percorre(P, T, F, gira(P, S, 30.), aresta, np.arange(0, 31, 5.), menor2, 2.5)[0]; H = percorre(P, T, F, gira(P, S, 60.), altura, np.arange(0, 61, 5.), menor2, 2.5)[0]
    for a, Q, t in zip(ax, (P, A, A, H), ("a malha inicial", "nos lados, 30°", "detalhe", "nas alturas, 60°")): malha(a, Q, T, lw=.3); ruim = np.array([menor2(Q, T[i:i+1]) for i in range(len(T))]) < 10; malha(a, Q, T[ruim], fc=VERM, ec=VERM, lw=.3); linhas(a, Q, S, lw=.8); a.set_xlim(*((.72, 1.02) if t == "detalhe" else (-.6, 1.4))); a.set_ylim(*((-.53, -.23) if t == "detalhe" else (-1., 1.))); a.set_aspect("equal"); limpa(a, t); print(t, menor2(Q, T), ruim.sum())
    salva(fig, "gira")

def din_curvas():
    D = pickle.load(open("../saida/c13.pkl", "rb")); fig, ax = plt.subplots(figsize=(L*.62, 2.25), layout="constrained"); ax = [ax]; est = {"vértices": (CINZA, ":", "o"), "arestas": (LAR, "--", "s"), "arestas e ângulos": (VERDE, "-", "^"), "alturas": (AZUL, "-", "o"), "RBF": (VERM, "-.", "v"), "arestas e diedros": (VERDE, "-", "^")}
    for a, k, vals, x in ((ax[0], "gira", np.arange(0, 121, 5.), "rotação (graus)"),):
        for n, (c, ls, m) in est.items():
            if (k, n) not in D: continue
            _, f, o = D[k, n]; X = list(vals[:len(o)])+([f] if f < vals[-1]-1e-9 else []); Y = list(o)+([0] if f < vals[-1]-1e-9 else []); a.plot(X, Y, color=c, ls=ls, lw=1.1, marker=m, ms=2.4, markevery=2, label=n.replace("arestas", "lados").replace("RBF", "interpolação"))
        a.set_xlabel(x); a.set_ylim(0, None); a.set_xlim(0, vals[-1]); a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=7, frameon=False, loc="upper right")
    ax[0].set_ylabel("menor ângulo (graus)"); salva(fig, "curvas13")

def din_barreira():
    fig, ax = plt.subplots(1, 3, figsize=(L*.9, 1.35), layout="constrained")
    def mola(a, p, q, cor, n=5, w=.045):
        p, q = np.array(p, float), np.array(q, float); u = (q-p)/np.linalg.norm(q-p); v = np.array([-u[1], u[0]]); t = np.linspace(.15, .85, 2*n+1); X = [p]+[p+s*(q-p)+(w*(-1)**i if 0 < i < 2*n else 0)*v for i, s in enumerate(t)]+[q]; a.plot(*np.array(X).T, color=cor, lw=.9)
    for a, y, t in zip(ax, (.75, .3, -.3), ("antes", "quase chato", "do avesso")):
        A, B, C = (-1, 0), (1, 0), (.25, y); a.add_patch(plt.Polygon([A, B, C], fc="#F6DAD8" if y < 0 else "#DCEBF5", ec="none")); mola(a, A, B, LAR); mola(a, A, C, LAR); mola(a, C, B, LAR); a.plot(*zip(A, B, C), "o", color="k", ms=3.5)
        if y > 0: mola(a, C, (.25, 0), AZUL, n=3 if y > .5 else 2, w=.05)
        a.set_xlim(-1.15, 1.15); a.set_ylim(-.5, .9); a.set_aspect("equal"); limpa(a, t)
    salva(fig, "barreira")

def din_volta():
    D = pickle.load(open("../saida/c13v.pkl", "rb")); P, T, S = pickle.load(open("../saida/c13.pkl", "rb"))["perfil"]; fig, ax = plt.subplots(1, 2, figsize=(L, 1.95), layout="constrained", width_ratios=[1, 1.35]); Q, W, _ = D[3]; malha(ax[0], Q, W, lw=.3); linhas(ax[0], Q, S, lw=.8); ax[0].set_xlim(-.75, 1.55); ax[0].set_ylim(-1.05, 1.05); ax[0].set_aspect("equal"); limpa(ax[0], "depois de três voltas"); a = ax[1]
    for v, c, ls, t in ((0, LAR, "--", "só trocas"), (1, VERDE, "-.", "trocas e 1 suavização"), (3, AZUL, "-", "trocas e 3 suavizações")): o = D[v][2]; a.plot(np.arange(len(o))/72, o, color=c, ls=ls, lw=1, label=t)
    a.set_xlabel("voltas"); a.set_ylabel("menor ângulo (graus)"); a.set_ylim(0, 40); a.set_xlim(0, 3); a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=7, frameon=False, loc="upper right"); salva(fig, "volta")

if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or [numeros, preguica, volta, din_perfil, din_curvas, din_barreira, din_volta]): f()
