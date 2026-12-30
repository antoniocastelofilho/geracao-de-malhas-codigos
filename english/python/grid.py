from collections import defaultdict
from itertools import product
from math import floor


class Grid:
    """Segments stored by the squares that their boxes
    touch, in a grid of side d."""

    def __init__(self, d):
        self.d, self.entries = d, {}
        self.frames = defaultdict(set)

    def squares(self, *points):
        """Squares touched by the box that contains the
        points."""
        x, y = ([floor(p[k] / self.d) for p in points]
                for k in (0, 1))
        return product(range(min(x), max(x) + 1),
                       range(min(y), max(y) + 1))

    def put(self, s, *points):
        self.entries[s] = list(self.squares(*points))
        for q in self.entries[s]:
            self.frames[q].add(s)

    def remove(self, s):
        for q in self.entries.pop(s):
            self.frames[q].discard(s)

    def close(self, *points):
        """Segments that may meet the box of the points."""
        Q = self.squares(*points)
        return set().union(
            *(self.frames.get(q, ()) for q in Q))
