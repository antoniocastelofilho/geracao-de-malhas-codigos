from quadtree import SIDES


def triangulate_leaves(Q):
    """Conforming mesh of the leaves of a balanced quadtree."""
    N = 2 ** (max(l for l, _, _ in Q.leaves) + 1)
    ind, T = {}, []
    no = lambda x, y: ind.setdefault((x, y), len(ind))
    for l, i, j in sorted(Q.leaves):
        h = N >> l
        x, y = i * h, j * h
        c = [(x, y), (x + h, y), (x + h, y + h), (x, y + h)]
        ring = []
        for k, (r, s) in enumerate(SIDES):
            (a, b), (d, e) = c[k], c[(k + 1) % 4]
            ring.append(no(a, b))
            if (0 <= i + r < 2**l and 0 <= j + s < 2**l
                    and Q.find(l, i + r, j + s) is None):
                ring.append(no((a + d) // 2, (b + e) // 2))
        if len(ring) == 4:                # no hanging node
            a, b, d, e = ring
            T += [(a, b, d), (a, d, e)]
        else:                             # fan from the center
            m = no(x + h // 2, y + h // 2)
            T += [(m, ring[k - 1], ring[k])
                  for k in range(len(ring))]
    P = [(Q.a[0] + Q.L * x / N, Q.a[1] + Q.L * y / N)
         for x, y in ind]
    return P, T
