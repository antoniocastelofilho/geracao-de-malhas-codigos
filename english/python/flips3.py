import math
from collections import deque


def grade(P, t):
    """Smallest sine of the dihedral angles of a
    tetrahedron, or minus 1 if the volume is not
    positive."""
    a, b, c, d = (P[i] for i in t)
    s = lambda p, q: (q[0]-p[0], q[1]-p[1], q[2]-p[2])
    x = lambda u, v: (u[1]*v[2] - u[2]*v[1],
                      u[2]*v[0] - u[0]*v[2],
                      u[0]*v[1] - u[1]*v[0])
    e = lambda u, v: u[0]*v[0] + u[1]*v[1] + u[2]*v[2]
    ab, ac, ad, bc, bd = s(a, b), s(a, c), s(a, d), s(b, c), s(
        b, d)
    v = e(x(ab, ac), ad)
    if v <= 0:
        return -1.0
    cd = s(c, d)
    n = [math.sqrt(e(w, w)) for w in (
        x(bc, bd), x(ac, ad), x(ab, ad), x(ab, ac))]
    r = 1.0          # sin = 6V l / (product of the two normals)
    for l, i, j in ((cd, 0, 1), (bd, 0, 2), (bc, 0, 3),
                    (ad, 1, 2), (ac, 1, 3), (ab, 2, 3)):
        r = min(r, v * math.sqrt(e(l, l)) / (n[i] * n[j]))
    return r


def flips(P, T):
    """Flips two tetrahedra into three, or three into two,
    while that raises the smallest grade of the group."""
    P = [tuple(map(float, p)) for p in P]
    T = {i: tuple(map(int, t)) for i, t in enumerate(T)}
    Q = {i: grade(P, t) for i, t in T.items()}
    em, new, done = {}, len(T), 0

    def put(t):
        nonlocal new
        T[new], Q[new] = t, grade(P, t)
        for v in t:
            em.setdefault(v, set()).add(new)
        new += 1
        return new - 1

    def remove(i):
        for v in T.pop(i):
            em[v].discard(i)
        del Q[i]

    for i, t in T.items():
        for v in t:
            em.setdefault(v, set()).add(i)

    def attempt(i):
        t = T[i]
        for k in range(4):                    # two into three
            f = [v for v in t if v != t[k]]
            g = (em[f[0]] & em[f[1]] & em[f[2]]) - {i}
            if not g:
                continue
            j = g.pop()
            d = t[k]
            e = next(v for v in T[j] if v not in f)
            N = [tuple(e if v == x else v for v in t)
                 for x in f]
            if min(grade(P, n) for n in N) > min(Q[i], Q[j]):
                return (i, j), N
        for x in range(4):                    # three into two
            for y in range(x):
                a, b = t[x], t[y]
                g = em[a] & em[b]
                ring = {v for q in g for v in T[q]} - {a, b}
                if len(g) != 3 or len(ring) != 3:
                    continue
                c = next(v for v in ring if v not in t)
                N = [tuple(c if v == w else v for v in t)
                     for w in (a, b)]
                if min(grade(P, n) for n in N) > min(
                        Q[q] for q in g):
                    return tuple(g), N
        return None

    queue = deque(sorted(T, key=Q.get))
    while queue:
        i = queue.popleft()
        if i not in T:
            continue
        r = attempt(i)
        if r:
            for q in r[0]:
                remove(q)
            queue.extend(put(t) for t in r[1])
            done += 1
    return list(T.values()), done
