"""Malhas e movimentos do capítulo de malhas dinâmicas: o perfil que gira ou sobe em um retângulo e a casca com a bola que anda."""
import math
import numpy as np
from scipy.sparse import vstack
from dados_frente import perfil
from molas import aresta, vertice, angulo, altura, volume, gradientes, linhas
from move import move, equilibrio, orientados

def altura_tese(P, T):
    """mola altura de Soares: vetor inteiro, pé restrito ao lado (só para comparação)."""
    G, A = gradientes(P, T), []; D=P.shape[1]
    for i in range(T.shape[1]):
        g=G[:, i]; h=1/np.linalg.norm(g,axis=1); lam=-np.einsum("mjk,mk->mj",G,g)*(h**2)[:,None]; lam[:,i]=0
        lam=np.clip(lam,0,1); lam/=lam.sum(1)[:,None]; c=-lam; c[:,i]=1
        for u in np.eye(D): A.append(linhas(T,c[:,:,None]*u/np.sqrt(h)[:,None,None],len(P)))
    return vstack(A)

def semi(P,T):
    from itertools import combinations
    G=gradientes(P,T); A=[]
    m=T.shape[1]
    for i,j in combinations(range(m),2):
        # diedro que encara ij: entre as faces opostas a i e j
        cs=-np.sum(G[:,i]*G[:,j],1)/np.linalg.norm(G[:,i],axis=1)/np.linalg.norm(G[:,j],axis=1); s=np.sqrt(1-cs**2)
        e=P[T[:,j]]-P[T[:,i]]; e/=np.linalg.norm(e,axis=1)[:,None]; e/=s[:,None]
        A.append(linhas(T[:,[i,j]],np.stack([-e,e],1),len(P)))
    return vstack(A)

def malha_perfil():
    from ruppert import ruppert
    X = perfil(24); n = len(X); R = [(-1.5, -1.6), (2.5, -1.6), (2.5, 1.6), (-1.5, 1.6)]
    S = [(0, 1), (1, 2), (2, 3), (3, 0)] + [(4+(i+1) % n, 4+i) for i in range(n)]
    P, T, S = ruppert(R + [tuple(p) for p in X], S, 25., lambda c: .03+.16*min(math.dist(c, x) for x in X)); return np.array(P), np.array(T), np.array(S)

def corpo(P, S):
    F = np.unique(S); return F, (np.abs(P[F][:, 0]-.5) < .9) & (np.abs(P[F][:, 1]) < .5)

def gira(P, S, graus):
    F, c = corpo(P, S); o = np.array([.25, 0])
    def alvo(s):
        a = -math.radians(graus)*s; Q = P[F].copy(); M = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); Q[c] = o+(Q[c]-o)@M.T; return Q
    return alvo

def sobe(P, S, dy):
    F, c = corpo(P, S)
    def alvo(s): Q = P[F].copy(); Q[c] += (0, s*dy); return Q
    return alvo

def malha_casca(rb=.3):
    from refina3 import refina3; from melhora3 import melhora3
    f = lambda p: max(rb-math.hypot(*p), math.hypot(*p)-1); D = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] + [(x/3**.5, y/3**.5, z/3**.5) for x in (1, -1) for y in (1, -1) for z in (1, -1)]
    P, T, _ = refina3(f, [tuple(r*q for q in d) for r in (rb, 1) for d in D], 3., .16, .17); T = np.array(T); u, i = np.unique(T, return_inverse=True); P = np.array(P)[u]; T = i.reshape(-1, 4)
    P = melhora3(P, T, lambda y: y/np.linalg.norm(y)*(rb if np.linalg.norm(y) < .65 else 1), 12); r = np.linalg.norm(P, axis=1); F = np.flatnonzero((np.abs(r-rb) < 1e-6) | (np.abs(r-1) < 1e-6)); return P, T, F, r[F] < .65

def menor2(P, T):
    X, m = P[T], 180
    for i in range(3): u, w = X[:, (i+1) % 3]-X[:, i], X[:, (i+2) % 3]-X[:, i]; m = min(m, np.degrees(np.arctan2(u[:, 0]*w[:, 1]-u[:, 1]*w[:, 0], (u*w).sum(1))).min())
    return float(m)

junta = lambda *fs: (lambda P, T: vstack([f(P, T) for f in fs]))
MOLAS2 = {"vértices": vertice, "arestas": aresta, "arestas e ângulos": junta(aresta, angulo), "altura da tese": altura_tese, "alturas": altura, "arestas e áreas": junta(aresta, volume)}
MOLAS3 = {"vértices": vertice, "arestas": aresta, "arestas e diedros": junta(aresta, semi), "altura da tese": altura_tese, "alturas": altura, "arestas e volumes": junta(aresta, volume)}

def percorre(P, T, F, alvo, molas, valores, mede, passo):
    """Aplica o movimento por trechos e mede a malha em cada valor; para onde trava."""
    o, a, Q, fim = [mede(P, T)], 0., P, valores[-1]
    for v in valores[1:]:
        Q, s = move(Q, T, F, lambda s: alvo((a+s*(v-a))/fim), molas, passo=min(1, passo/(v-a)), menor=.004); a += s*(v-a)
        if s < 1: break
        o.append(mede(Q, T))
    return Q, a, o
