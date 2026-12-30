"""Gera as figuras e os números do capítulo de malhas sobrepostas."""
import sys, time
from figuras_transformacao import *
from chimera import *

def fundo(a, b, h): x = np.linspace(-a, a, round(2*a/h)+1); y = np.linspace(-b, b, round(2*b/h)+1); return np.stack(np.meshgrid(x, y, indexing="ij"), -1)
def disco(c, r0, m): t = 2*np.pi*np.arange(m)/m; return np.array(c)+r0*np.stack([np.cos(t), np.sin(t)], -1)
def barco(a, b, dl, h):
    """Elipse com os pontos mais juntos nas pontas, para que a borda externa da casca tenha lados de comprimento h."""
    t = np.linspace(0, 2*np.pi, 20001); v = np.sqrt((a*np.sin(t))**2+(b*np.cos(t))**2); w = v+dl*a*b/v**2; s = np.r_[0, np.cumsum((w[1:]+w[:-1])/2*np.diff(t))]; m = 4*math.ceil(s[-1]/h/4); z = np.interp(s[-1]*np.arange(m)/m, s, t); return np.stack([a*np.cos(z), b*np.sin(z)], -1)
def gira(X, ang, c): R = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]]); return X@R+np.array(c)

def caso(n, modo, r0=.3, c=(.1, .05)):
    h = 2/n; D = h*2**.5; dl = 2*D if modo == "fina" else .5; corte = dl-1.05*D if modo == "borda" else None; k = math.ceil(dl/h); m = math.ceil(2*np.pi*(r0+dl)/h); return Chimera(fundo(1, 1, h), [casca(disco(c, r0, m), np.linspace(0, dl, k+1))], D, corte), (r0, dl, dl/k, D if corte is None else corte)
def ordem():
    ex = lambda P: np.exp(P.sum(-1))
    for modo in ("larga", "fina", "borda"):
        ant = None
        for n in (16, 32, 64, 128, 256):
            t = time.perf_counter(); C, _ = caso(n, modo); t1 = time.perf_counter()-t; t = time.perf_counter(); U = C.resolve(ex(C.P), 2*ex(C.P)); t2 = time.perf_counter()-t; e = abs(U-ex(C.P))[C.estado != 0].max(); s = C.estado; print(modo, n, "ativos %d receptores %d desligados %d erro %.2e razão %s montar %.2f resolver %.2f" % ((s == 1).sum(), (s < 0).sum(), (s == 0).sum(), e, "" if ant is None else "%.1f" % (ant/e), t1, t2)); ant = e
def schwarz():
    """Fator de redução por ciclo, resolvendo uma malha de cada vez, e o limite do teorema."""
    for modo in ("larga", "fina", "borda"):
        for n in (32, 64, 128):
            C, (r0, dl, dr, b) = caso(n, modo); A, _ = C.sistema(); e = C.estado; A = (A-diags((e != 1).astype(float))).tocsr(); N = C.ini[1]; AF, AG = splu(A[:N, :N].tocsc()), splu(A[N:, N:].tocsc()); u = np.ones(N); v = [1]
            for _ in range(8): g = AG.solve(-(A[N:, :N]@u)); u = AF.solve(-(A[:N, N:]@g)); v.append(abs(u).max())
            r1 = r0+dl; print("schwarz", modo, n, "fator %.3f limite %.3f" % (v[-1]/v[-2], 1-r0/r1*(dl-b-dr)/dl))
def saldo():
    """Um disco a 1 e o contorno a 0: o que sai do disco e o que chega ao contorno."""
    for modo in ("larga", "borda"):
        for n in (16, 32, 64, 128, 256):
            C, _ = caso(n, modo); N = C.ini[1]; U = (np.arange(len(C.P)) >= N)*1.; u = C.resolve(U); q = []
            for g, X in enumerate(C.X):
                M, a = matriz(X, g > 0); s = C.estado[C.ini[g]:C.ini[g+1]]; w = u[C.ini[g]:C.ini[g+1]].copy(); I, J = M.nonzero(); V = np.asarray(M[I, J]).ravel(); z = (s[I] == 1) & (s[J] == 2); q.append((V[z]*(w[J[z]]-w[I[z]])).sum())
            print("saldo", modo, n, "sai %.4f chega %.4f diferença %.2e" % (q[1], -q[0], abs(q[1]+q[0])))
def movel():
    """Calor com um disco que anda e gira; solução conhecida."""
    ex = lambda P, t: np.sin(1.3*P[:, 0]+t)*np.exp(.5*P[:, 1]); fo = lambda P, t: np.cos(1.3*P[:, 0]+t)*np.exp(.5*P[:, 1])+1.44*ex(P, t); ant = None
    for n, K in ((16, 5), (32, 20), (64, 80), (128, 320)):
        h = 2/n; D = h*2**.5; dl = 2.2*D; m = math.ceil(2*np.pi*(.2+dl)/h); Y = casca(disco((0, 0), .2, m), np.linspace(0, dl, math.ceil(dl/h)+1)); tau = .5/K; S = lambda t: Chimera(fundo(1, 1, h), [gira(Y, 2*t, (-.3+1.2*t, .1*np.sin(3*t)))], D); A = S(0); u = ex(A.P, 0); o = np.ones(len(u)); u[A.estado == 0] = o[A.estado == 0] = np.nan; mu = 0; ta = tb = 0
        for q in range(1, K+1): t = q*tau; w = time.perf_counter(); B = S(t); ta += time.perf_counter()-w; mu += (A.estado != B.estado).sum(); w = time.perf_counter(); u = passo(A, u, B, tau, fo(B.P, t), ex(B.P, t)); tb += time.perf_counter()-w; o = passo(A, o, B, tau, 0, np.ones(len(o))); A = B
        z = B.estado != 0; e = abs(u-ex(B.P, .5))[z].max(); print("móvel", n, K, "nós %d erro %.2e razão %s constante %.0e mudam %.1f por passo; montar %.4f, resolver %.4f s" % (len(u), e, "" if ant is None else "%.1f" % (ant/e), abs(o-1)[z].max(), mu/K, ta/K, tb/K)); ant = e

A0, B0, H = .42, .12, .05
def dois(s, h=H):
    """Dois barcos que se cruzam: s de -1 a 1."""
    D = h*2**.5; dl = 4.2*D; Y = casca(barco(A0, B0, dl, h), np.linspace(0, dl, math.ceil(dl/h)+1)); return Chimera(fundo(1.6, 1, h), [gira(Y, 0, (.75*s, .28)), gira(Y, np.pi, (-.75*s, -.28))], D)
def agua(C, V):
    """Função de corrente da água sem viscosidade, parada longe, com corpos que andam com velocidades V e circulação nula."""
    n = len(C.P); U = np.zeros((n, 1+len(V)))
    for g, v in enumerate(V): z = np.arange(C.ini[g+1], C.ini[g+2]); U[z, 0] = v[0]*C.P[z, 1]-v[1]*C.P[z, 0]; U[z, g+1] = 1
    u = C.resolve(U); q = np.zeros((len(V), u.shape[1]))
    for g in range(1, len(C.X)):
        M, _ = matriz(C.X[g], True); z = slice(C.ini[g], C.ini[g+1]); s = C.estado[z]; I, J = M.nonzero(); W = np.asarray(M[I, J]).ravel(); k = (s[I] == 1) & (s[J] == 2); q[g-1] = (W[k, None]*(u[z][J[k]]-u[z][I[k]])).sum(0)
    return u@np.r_[1, np.linalg.solve(q[:, 1:], -q[:, 0])]
def barcos():
    ant = None
    for s in np.linspace(-1, 1, 81):
        C = dois(s); assert len(C.orfaos) == 0
        if ant is not None: mu.append((C.estado != ant).sum())
        else: mu = []
        ant = C.estado
    x = C.estado; P = dois(0); print("barcos: nós %d, em s=0 ativos %d receptores %d desligados %d; mudam por passo de %d a %d" % (len(x), (P.estado == 1).sum(), (P.estado < 0).sum(), (P.estado == 0).sum(), min(mu), max(mu)))
    # onde a cobertura começa a falhar quando a folga diminui
    D = H*2**.5; dl = 4.2*D; Y = casca(barco(A0, B0, dl, H), np.linspace(0, dl, math.ceil(dl/H)+1))
    for folga in (6, 5, 4, 3.5, 3, 2.5, 2, 1.5, 1, .5): print("folga %.1f D: no pior de 21 casos, órfãos %d" % (folga, max(len(Chimera(fundo(1.6, 1, H), [gira(Y, 0, (d, B0+folga*D/2)), gira(Y, np.pi, (-d, -B0-folga*D/2))], D).orfaos) for d in np.linspace(-.2, .2, 21))))
    for f in (1, 1.5, 1.8, 2, 2.2): dl = f*D; Y = casca(barco(A0, B0, dl, H), np.linspace(0, dl, max(2, math.ceil(dl/H)+1))); print("um corpo, espessura %.1f D: órfãos %d" % (f, max(len(Chimera(fundo(1.6, 1, H), [gira(Y, a, (.01*a, .02*a))], D).orfaos) for a in np.linspace(0, 1.5, 21))))

def celulas(C, g):
    """Células da malha g com os quatro cantos em uso."""
    X = C.X[g]; m, n = X.shape[:2]; i, j = np.meshgrid(np.arange(m if g else m-1), np.arange(n-1), indexing="ij"); I = (i+1) % m; k = np.stack([i*n+j, I*n+j, I*n+j+1, i*n+j+1], -1).reshape(-1, 4)+C.ini[g]; return k[(C.estado[k] != 0).all(1)]
def desenha(a, C, lw=.35, cores=(AZUL, LAR, VERDE), corpo="#F3C99B"):
    for g in range(len(C.X)): a.add_collection(PolyCollection(C.P[celulas(C, g)], fc="none", ec=cores[g], lw=lw))
    for g in range(1, len(C.X)): a.fill(*C.X[g][:, 0].T, fc=corpo if g == 1 else "#CFE6DB", ec=cores[g], lw=.9, zorder=3)
    a.set_aspect("equal")
def c17_ideia():
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.55), layout="constrained"); h = .1; D = h*2**.5; dl = 2.2*D; Y = gira(casca(barco(.5, .15, dl, h), np.linspace(0, dl, 5)), .35, (.03, .02)); X0 = fundo(1.2, .9, h); C = Chimera(X0, [Y], D); assert len(C.orfaos) == 0; traca(ax[0], X0); traca(ax[1], Y, True, color=LAR); ax[1].fill(*Y[:, 0].T, fc="#F3C99B", ec=LAR, lw=.9); desenha(ax[2], C); r = C.P[C.rec]; k = C.rec < C.ini[1]; ax[2].plot(*r[k].T, "s", color=AZUL, ms=2, zorder=4); ax[2].plot(*r[~k].T, "o", color=VERM, ms=1.8, zorder=4)
    for a, t in zip(ax, ("o fundo", "a casca", "as duas, montadas")): a.set_aspect("equal"); a.set_xlim(-1.23, 1.23); a.set_ylim(-.93, .93); limpa(a, t)
    salva(fig, "ideia17")
def c17_estados():
    fig, a = plt.subplots(figsize=(L*.62, 2.3), layout="constrained"); h = .1; D = h*2**.5; dl = .4; m = 40; C = Chimera(fundo(1, 1, h), [casca(disco((0, 0), .35, m), np.linspace(0, dl, 5))], D); desenha(a, C, .4); e = C.estado; N = C.ini[1]; f = np.arange(len(e)) < N
    a.plot(*C.P[f & (e == 1)].T, "o", color=AZUL, ms=2, zorder=4); a.plot(*C.P[f & (e < 0)].T, "s", color=AZUL, mfc="w", ms=4.2, mew=1, zorder=5); a.plot(*C.P[~f & (e < 0)].T, "o", color=LAR, mfc="w", ms=4.2, mew=1, zorder=5); a.plot(*C.P[f & (e == 0)].T, "x", color=CINZA, ms=3, mew=.7, zorder=4)
    for i in (np.argmin(np.hypot(*(C.P[C.rec]-(.4, .2)).T)+9*(C.rec >= N)), np.argmin(np.hypot(*(C.P[C.rec]-(.62, .45)).T)+9*(C.rec < N))):
        p = C.P[C.rec[i]]
        for q in C.P[C.doa[i]]: a.plot(*zip(p, q), color=VERM, lw=1.1, zorder=6); a.plot(*q, "o", color=VERM, ms=3, zorder=7)
    a.set_xlim(.05, 1.02); a.set_ylim(-.02, .82); limpa(a); salva(fig, "estados17")
def c17_reta():
    """Método alternado na reta: u'' = 0, u(0) = 0, u(1) = 1."""
    fig, ax = plt.subplots(1, 2, figsize=(L, 1.7), layout="constrained")
    for a, (p, q), t in zip(ax, ((.35, .65), (.47, .53)), ("sobreposição larga", "sobreposição estreita")):
        a.axvspan(p, q, color="#EEF1F4"); v = 0
        for k in range(4): a.plot([0, q], [0, v], color=LAR, lw=1.1, alpha=1-.2*(3-k)); w = v*p/q; a.plot([p, 1], [w, 1], color=AZUL, lw=1.1, alpha=1-.2*(3-k)); v = w+(1-w)*(q-p)/(1-p)
        a.plot([0, 1], [0, 1], color="k", lw=.7, ls=":"); a.set_xticks([0, p, q, 1], ["0", "$a$", "$b$", "1"]); a.set_yticks([0, 1]); a.set_title(t, pad=4); a.spines[["top", "right"]].set_visible(False); a.set_xlim(0, 1); a.set_ylim(-.03, 1.03)
    salva(fig, "reta17")
def c17_barcos():
    fig, ax = plt.subplots(3, 2, figsize=(L, 4.9), layout="constrained")
    for r, s in zip(ax, (-.9, 0, .9)):
        C = dois(s); assert len(C.orfaos) == 0; desenha(r[0], C, .3); C = dois(s, .025); u = agua(C, [(1, 0), (-1, 0)]); niv = np.linspace(-.2, .2, 25)+.004
        for g in range(3):
            X = C.X[g]; w = u[C.ini[g]:C.ini[g+1]].reshape(X.shape[:2]).copy(); d = np.stack([np.linalg.norm(X-c.mean(0), axis=-1) for c in (C.X[1][:, 0], C.X[2][:, 0])]); w[C.estado[C.ini[g]:C.ini[g+1]].reshape(w.shape) == 0] = np.nan
            if g: X, w = np.concatenate([X, X[:1]]), np.concatenate([w, w[:1]])
            r[1].contour(X[..., 0], X[..., 1], np.ma.masked_invalid(w), levels=niv, colors=AZUL, linewidths=.55, linestyles="-")
        for g, (fc, ec, v) in enumerate((("#F3C99B", LAR, 1), ("#CFE6DB", VERDE, -1)), 1): Y = C.X[g][:, 0]; r[1].fill(*Y.T, fc=fc, ec=ec, lw=.9, zorder=3); c = Y.mean(0); r[1].annotate("", c+(.22*v, 0), c-(.22*v, 0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1, mutation_scale=8), zorder=4)
        for a in r: a.set_aspect("equal"); a.set_xlim(-1.62, 1.62); a.set_ylim(-1.02, 1.02); limpa(a); a.add_patch(plt.Rectangle((-1.6, -1), 3.2, 2, fc="none", ec=CINZA, lw=.6))
    salva(fig, "barcos17")

if __name__ == "__main__":
    for f in ([globals()[n] for n in sys.argv[1:]] if len(sys.argv) > 1 else [ordem, schwarz, saldo, movel, barcos, c17_ideia, c17_estados, c17_reta, c17_barcos]): f()
