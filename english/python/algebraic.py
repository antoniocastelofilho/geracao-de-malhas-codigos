import math
import numpy as np


def tfi(b, t, e, d):
    """Transfinite interpolation: bottom and top curves (m x
    2), left and right curves (n x 2)."""
    b, t, e, d = (np.asarray(c, float)
                  for c in (b, t, e, d))
    x = np.linspace(0, 1, len(b))[:, None, None]
    y = np.linspace(0, 1, len(e))[None, :, None]
    corners = ((1 - y) * ((1 - x) * b[0] + x * b[-1])
              + y * ((1 - x) * t[0] + x * t[-1]))
    return ((1 - x) * e + x * d + (1 - y) * b[:, None]
            + y * t[:, None] - corners)


def tfi3(X):
    """Fills the interior of X[i, j, k], whose six faces are
    given."""
    X = X.copy()
    X[1:-1, 1:-1, 1:-1] = 0
    E = X
    for k in range(3):               # E <- (I - P_k) E
        t = np.linspace(0, 1, X.shape[k])
        t = t.reshape([-1 if i == k else 1
                       for i in range(4)])
        E = (E - (1 - t) * E.take([0], axis=k)
             - t * E.take([-1], axis=k))
    return X - E


def stretch(n, beta):
    """n + 1 points of [0, 1], closer together near 0."""
    s = np.linspace(0, 1, n + 1)
    return 1 - np.tanh(beta * (1 - s)) / math.tanh(beta)


def find_beta(n, delta):
    """The beta with which the first step measures delta < 1
    / n."""
    a, b = 1e-6, 1.0
    while stretch(n, b)[1] > delta:
        b *= 2
    while b - a > 1e-12 * b:
        m = (a + b) / 2
        a, b = (m, b) if stretch(n, m)[1] > delta else (a, m)
    return b


def corners(P, Q):
    """Signed sines of the four angles of each
    quadrilateral."""
    P, s = np.asarray(P), []
    for k in range(4):
        u = P[Q[:, (k + 1) % 4]] - P[Q[:, k]]
        v = P[Q[:, k - 1]] - P[Q[:, k]]
        s.append((u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
                 / np.hypot(*u.T) / np.hypot(*v.T))
    return np.stack(s, axis=1)
