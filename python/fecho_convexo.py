from orient import orient


def cadeia(P, ordem):
    """Parte do fecho convexo que se percorre com P na
    ordem dada."""
    s = []
    for i in ordem:
        while (len(s) > 1 and
               orient(P[s[-2]], P[s[-1]], P[i]) <= 0):
            s.pop()
        s.append(i)
    return s[:-1]


def fecho_convexo(P):
    """Vértices do fecho convexo de P, em ordem anti-
    horária."""
    ordem = sorted(range(len(P)), key=lambda i: P[i])
    return cadeia(P, ordem) + cadeia(P, ordem[::-1])
