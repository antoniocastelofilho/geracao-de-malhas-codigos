from fractions import Fraction


def no_circulo(a, b, c, d):
    """Positivo se d está dentro do círculo por a, b, c,
    em sentido anti-horário, nulo se está nele. Sinal
    exato."""
    def soma(p, q, r, s, sinal):
        (x, y), (u, v), (z, w) = ((t[0]-s[0], t[1]-s[1])
                                  for t in (p, q, r))
        m = abs if sinal else (lambda t: t)
        g = 1 if sinal else -1
        return ((x*x + y*y) * (m(u*w) + g * m(v*z))
                + (u*u + v*v) * (m(z*y) + g * m(w*x))
                + (z*z + w*w) * (m(x*v) + g * m(y*u)))
    D = soma(a, b, c, d, False)
    if abs(D) > 2e-15 * soma(a, b, c, d, True):
        return D
    F = [[Fraction(t) for t in p] for p in (a, b, c, d)]
    D = soma(*F, False)
    return (D > 0) - (D < 0)
