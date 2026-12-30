from collections import deque
import math


def awake(nbr, x, free, start, tol):
    """Balance of the springs at the vertices, visiting only
    the ones that are awake. nbr[i]: list of pairs
    (neighbor, stiffness); x[i]: displacement, changed
    here; start: fixed vertices that have moved. Returns
    the number of visits."""
    queue, asleep = deque(), set(free)

    def wake(i):
        for j, _ in nbr[i]:
            if j in asleep:
                asleep.remove(j)
                queue.append(j)

    notice = {i: x[i] for i in free}   # last one announced
    for i in start:
        wake(i)
    visits = 0
    while queue:
        i = queue.popleft()
        asleep.add(i)
        total = sum(k for _, k in nbr[i])
        x[i] = tuple(
            sum(k * x[j][c] for j, k in nbr[i]) / total
            for c in range(len(x[i])))
        visits += 1
        if math.dist(x[i], notice[i]) >= tol:
            notice[i] = x[i]
            wake(i)
    return visits
