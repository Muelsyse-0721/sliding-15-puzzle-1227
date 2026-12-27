"""Build tables.txt for main.py (run once, offline; needs numpy).

For each group of five tiles, the exact disjoint pattern database is
computed by 0-1 BFS over abstract states (blank position + the five
tile positions): sliding a group tile costs 1, sliding any other tile
costs 0, and the goal is the group tiles home with the blank anywhere.
The table is then encoded as main.py describes: t0delta (the minimum
over blank positions, minus the group's Manhattan sum) plus a bit
plane marking (configuration, blank) pairs whose exact value exceeds
that minimum by at least 2.  All six groups are concatenated,
compressed with lzma and written base64 to tables.txt.
"""

import base64
import lzma

import numpy as np

PARTITIONS = (
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
    ((1, 2, 3, 5, 6), (9, 10, 13, 14, 15), (4, 7, 8, 11, 12)),
)


def build_pdb(tiles):
    """Exact disjoint PDB; index = blank | tile positions at 4,8,..."""
    k = len(tiles)
    dist = np.full(16 ** (k + 1), 255, dtype=np.uint8)
    goal_tiles = sum((t - 1) << (4 * (i + 1)) for i, t in enumerate(tiles))
    occupied = {t - 1 for t in tiles}
    goals = np.array(
        [goal_tiles | b for b in range(16) if b not in occupied],
        dtype=np.int64,
    )
    dist[goals] = 0
    buckets = [goals]
    d = 0
    while d < len(buckets):
        frontier = buckets[d]
        while len(frontier):
            s = frontier
            b = (s & 15).astype(np.int64)
            pos = [((s >> (4 * (i + 1))) & 15).astype(np.int64)
                   for i in range(k)]
            succ0, succ1 = [], []
            for delta in (-4, 4, -1, 1):
                if delta == -4:
                    valid = b >= 4
                elif delta == 4:
                    valid = b < 12
                elif delta == -1:
                    valid = (b % 4) > 0
                else:
                    valid = (b % 4) < 3
                sv, bv = s[valid], b[valid]
                p = bv + delta
                ns = sv + delta
                is_pattern = np.zeros(len(sv), dtype=bool)
                for i in range(k):
                    m = p == pos[i][valid]
                    if m.any():
                        ns = np.where(m, ns + ((bv - p) << (4 * (i + 1))), ns)
                        is_pattern |= m
                succ0.append(ns[~is_pattern])
                succ1.append(ns[is_pattern])
            frontier = np.empty(0, dtype=np.int64)
            if succ0:
                cand = np.unique(np.concatenate(succ0))
                cand = cand[dist[cand] == 255]
                if len(cand):
                    dist[cand] = d
                    frontier = cand
            if succ1:
                cand = np.unique(np.concatenate(succ1))
                cand = cand[dist[cand] == 255]
                if len(cand):
                    dist[cand] = d + 1
                    while len(buckets) <= d + 1:
                        buckets.append(np.empty(0, dtype=np.int64))
                    buckets[d + 1] = (
                        np.concatenate([buckets[d + 1], cand])
                        if len(buckets[d + 1]) else cand
                    )
        d += 1
    return dist


def encode(tiles):
    dist = build_pdb(tiles)
    # Axes: tile4, tile3, tile2, tile1, tile0, blank, so flattening
    # gives index = (packed tile positions << 4) | blank.
    arr = dist.reshape([16] * 6)
    big = np.where(arr != 255, arr, 255)
    t0 = big.min(axis=-1)                       # min over blank
    manh = np.zeros([16] * 5, dtype=int)
    for ax, t in enumerate(reversed(tiles)):
        shape = [1] * 5
        shape[ax] = 16
        p = np.arange(16).reshape(shape)
        g = t - 1
        manh = manh + np.abs(p % 4 - g % 4) + np.abs(p // 4 - g // 4)
    t0delta = np.clip(
        np.where(t0 == 255, manh, t0).astype(int) - manh, 0, 15
    ).astype(np.uint8)
    excess = np.where(arr != 255, arr.astype(int) - t0[..., None].astype(int), 0)
    bits = (excess >= 2).ravel().reshape(-1, 8)
    plane = bits.dot(np.array([1, 2, 4, 8, 16, 32, 64, 128])).astype(np.uint8)
    print(tiles, "t0delta max", int(t0delta.max()),
          "plane bits set", int(bits.sum()))
    return t0delta.tobytes() + plane.tobytes()


def main():
    blob = b"".join(
        encode(tiles) for part in PARTITIONS for tiles in part
    )
    packed = lzma.compress(blob, preset=9 | lzma.PRESET_EXTREME)
    text = base64.b64encode(packed)
    with open("tables.txt", "wb") as fh:
        for i in range(0, len(text), 100):
            fh.write(text[i:i + 100] + b"\n")
    print("raw", len(blob), "lzma", len(packed), "base64", len(text))


if __name__ == "__main__":
    main()
