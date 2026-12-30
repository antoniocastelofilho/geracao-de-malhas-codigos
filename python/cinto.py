import numpy as np


def cinto(x, t, a, b):
    """Leva os pontos x da região a <= |x| <= b. A esfera
    de dentro gira de um ângulo t em torno do eixo z, e a
    de fora fica parada. Tem período de duas voltas."""
    r = np.linalg.norm(x, axis=1)
    beta = np.pi / 2 * np.log(r / a) / np.log(b / a)
    s, c = np.sin(beta), np.cos(beta)
    C, S = np.cos(t / 2), np.sin(t / 2)
    w = s*s + c*c*C                    # quatérnio unitário
    v = np.stack([s*c*(1 - C), 0*r, c*S], 1)
    y = np.cross(v, x)
    return x + 2*(w[:, None]*y + np.cross(v, y))


def torce(x, t, a, b):
    """O modo ingênuo: cada esfera gira em torno de z, de
    um ângulo que vai de t, por dentro, a zero."""
    r = np.linalg.norm(x, axis=1)
    g = t * np.log(b / r) / np.log(b / a)
    c, s = np.cos(g), np.sin(g)
    return np.c_[c*x[:, 0] - s*x[:, 1],
                 s*x[:, 0] + c*x[:, 1], x[:, 2]]
