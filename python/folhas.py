from quadtree import LADOS


def triangula(Q):
    """Malha conforme das folhas de uma quadtree
    balanceada."""
    N = 2 ** (max(l for l, _, _ in Q.folhas) + 1)
    ind, T = {}, []
    no = lambda x, y: ind.setdefault((x, y), len(ind))
    for l, i, j in sorted(Q.folhas):
        h = N >> l
        x, y = i * h, j * h
        c = [(x, y), (x + h, y), (x + h, y + h), (x, y + h)]
        anel = []
        for k, (r, s) in enumerate(LADOS):
            (a, b), (d, e) = c[k], c[(k + 1) % 4]
            anel.append(no(a, b))
            if (0 <= i + r < 2**l and 0 <= j + s < 2**l
                    and Q.acha(l, i + r, j + s) is None):
                anel.append(no((a + d) // 2, (b + e) // 2))
        if len(anel) == 4:                # sem nó pendente
            a, b, d, e = anel
            T += [(a, b, d), (a, d, e)]
        else:                             # leque do centro
            m = no(x + h // 2, y + h // 2)
            T += [(m, anel[k - 1], anel[k])
                  for k in range(len(anel))]
    P = [(Q.a[0] + Q.L * x / N, Q.a[1] + Q.L * y / N)
         for x, y in ind]
    return P, T
