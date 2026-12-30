"""Meshes and motions of the chapter on moving meshes: the profile that turns or climbs in a rectangle and the
shell with the ball that walks."""
import math
import numpy as np
from scipy.sparse import vstack
from data_front import profile
from springs import edge, vertex, angle, height, volume, gradients, lines
from move import move, equilibrium, oriented

def height_thesis(P, T):
    """Soares's height spring: whole vector, foot restricted to the side (for comparison only)."""
    G, A = gradients(P, T), []; D=P.shape[1]
    for i in range(T.shape[1]):
        g=G[:, i]; h=1/np.linalg.norm(g,axis=1); lam=-np.einsum("mjk,mk->mj",G,g)*(h**2)[:,None]; lam[:,i]=0
        lam=np.clip(lam,0,1); lam/=lam.sum(1)[:,None]; c=-lam; c[:,i]=1
        for u in np.eye(D): A.append(lines(T,c[:,:,None]*u/np.sqrt(h)[:,None,None],len(P)))
    return vstack(A)

def half_spring(P,T):
    from itertools import combinations
    G=gradients(P,T); A=[]
    m=T.shape[1]
    for i,j in combinations(range(m),2):
        # dihedral that faces ij: between the faces opposite to i and j
        cs=-np.sum(G[:,i]*G[:,j],1)/np.linalg.norm(G[:,i],axis=1)/np.linalg.norm(G[:,j],axis=1); s=np.sqrt(1-cs**2)
        e=P[T[:,j]]-P[T[:,i]]; e/=np.linalg.norm(e,axis=1)[:,None]; e/=s[:,None]
        A.append(lines(T[:,[i,j]],np.stack([-e,e],1),len(P)))
    return vstack(A)

def profile_mesh():
    from ruppert import ruppert
    X = profile(24); n = len(X); R = [(-1.5, -1.6), (2.5, -1.6), (2.5, 1.6), (-1.5, 1.6)]
    S = [(0, 1), (1, 2), (2, 3), (3, 0)] + [(4+(i+1) % n, 4+i) for i in range(n)]
    P, T, S = ruppert(R + [tuple(p) for p in X], S, 25., lambda c: .03+.16*min(math.dist(c, x) for x in X)); return np.array(P), np.array(T), np.array(S)

def body(P, S):
    F = np.unique(S); return F, (np.abs(P[F][:, 0]-.5) < .9) & (np.abs(P[F][:, 1]) < .5)

def rotate(P, S, degs):
    F, c = body(P, S); o = np.array([.25, 0])
    def target(s):
        a = -math.radians(degs)*s; Q = P[F].copy(); M = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); Q[c] = o+(Q[c]-o)@M.T; return Q
    return target

def climb(P, S, dy):
    F, c = body(P, S)
    def target(s): Q = P[F].copy(); Q[c] += (0, s*dy); return Q
    return target

def shell_mesh(rb=.3):
    from refine3 import refine3; from improve3 import improve3
    f = lambda p: max(rb-math.hypot(*p), math.hypot(*p)-1); D = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] + [(x/3**.5, y/3**.5, z/3**.5) for x in (1, -1) for y in (1, -1) for z in (1, -1)]
    P, T, _ = refine3(f, [tuple(r*q for q in d) for r in (rb, 1) for d in D], 3., .16, .17); T = np.array(T); u, i = np.unique(T, return_inverse=True); P = np.array(P)[u]; T = i.reshape(-1, 4)
    P = improve3(P, T, lambda y: y/np.linalg.norm(y)*(rb if np.linalg.norm(y) < .65 else 1), 12); r = np.linalg.norm(P, axis=1); F = np.flatnonzero((np.abs(r-rb) < 1e-6) | (np.abs(r-1) < 1e-6)); return P, T, F, r[F] < .65

def smallest2(P, T):
    X, m = P[T], 180
    for i in range(3): u, w = X[:, (i+1) % 3]-X[:, i], X[:, (i+2) % 3]-X[:, i]; m = min(m, np.degrees(np.arctan2(u[:, 0]*w[:, 1]-u[:, 1]*w[:, 0], (u*w).sum(1))).min())
    return float(m)

join = lambda *fs: (lambda P, T: vstack([f(P, T) for f in fs]))
SPRINGS2 = {"vertices": vertex, "edges": edge, "edges and angles": join(edge, angle), "thesis height": height_thesis, "heights": height, "edges and areas": join(edge, volume)}
SPRINGS3 = {"vertices": vertex, "edges": edge, "edges and dihedrals": join(edge, half_spring), "thesis height": height_thesis, "heights": height, "edges and volumes": join(edge, volume)}

def traverse(P, T, F, target, springs, values, measure, step):
    """Applies the motion by pieces and measures the mesh at each value; stops where it gets stuck."""
    o, a, Q, fim = [measure(P, T)], 0., P, values[-1]
    for v in values[1:]:
        Q, s = move(Q, T, F, lambda s: target((a+s*(v-a))/fim), springs, step=min(1, step/(v-a)), smallest=.004); a += s*(v-a)
        if s < 1: break
        o.append(measure(Q, T))
    return Q, a, o
