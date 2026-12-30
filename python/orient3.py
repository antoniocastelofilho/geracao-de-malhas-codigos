from fractions import Fraction


def soma3(a, b, c, sinal=True):
    """Determinante de linhas a, b, c, ou a soma dos
    valores absolutos dos seus termos."""
    if not sinal:
        a, b, c = ([abs(x) for x in v] for v in (a, b, c))
    g = -1 if sinal else 1
    return (a[0] * (b[1] * c[2] + g * b[2] * c[1])
            + a[1] * (b[2] * c[0] + g * b[0] * c[2])
            + a[2] * (b[0] * c[1] + g * b[1] * c[0]))


def orient3(a, b, c, d):
    """Determinante de b - a, c - a, d - a: seis vezes o
    volume, com sinal exato."""
    M = [[x - y for x, y in zip(p, a)] for p in (b, c, d)]
    v = soma3(*M)
    if abs(v) > 2e-15 * soma3(*M, False):
        return v
    a, b, c, d = ([Fraction(t) for t in p]
                  for p in (a, b, c, d))
    v = soma3(*([x - y for x, y in zip(p, a)]
                for p in (b, c, d)))
    return (v > 0) - (v < 0)


def na_esfera(a, b, c, d, e):
    """Positivo se e está dentro da esfera por a, b, c, d,
    com orient3(a, b, c, d) > 0. O sinal é exato."""
    def soma(P, e, sinal=True):
        M = [[x - y for x, y in zip(p, e)] for p in P]
        s = 0
        for k, m in enumerate(M):
            t = soma3(*(M[:k] + M[k+1:]), sinal)
            g = -1 if sinal and k % 2 else 1
            s += g * sum(x * x for x in m) * t
        return s
    P = (a, b, c, d)
    D = soma(P, e)
    if abs(D) > 1e-14 * soma(P, e, False):
        return D
    P = [[Fraction(t) for t in p] for p in P]
    D = soma(P, [Fraction(t) for t in e])
    return (D > 0) - (D < 0)
