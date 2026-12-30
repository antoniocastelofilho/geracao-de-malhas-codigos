import numpy as np


def belt(x, t, a, b):
    """Moves the points x of the region a <= |x| <= b. The
    inner sphere turns by an angle t about the z axis,
    and the outer one stays still. The period is two full
    turns."""
    r = np.linalg.norm(x, axis=1)
    beta = np.pi / 2 * np.log(r / a) / np.log(b / a)
    s, c = np.sin(beta), np.cos(beta)
    C, S = np.cos(t / 2), np.sin(t / 2)
    w = s*s + c*c*C                    # unit quaternion
    v = np.stack([s*c*(1 - C), 0*r, c*S], 1)
    y = np.cross(v, x)
    return x + 2*(w[:, None]*y + np.cross(v, y))


def twist(x, t, a, b):
    """The naive way: each sphere turns about z, by an angle
    that goes from t, inside, to zero."""
    r = np.linalg.norm(x, axis=1)
    g = t * np.log(b / r) / np.log(b / a)
    c, s = np.cos(g), np.sin(g)
    return np.c_[c*x[:, 0] - s*x[:, 1],
                 s*x[:, 0] + c*x[:, 1], x[:, 2]]
