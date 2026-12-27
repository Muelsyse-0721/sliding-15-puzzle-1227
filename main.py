"""Optimal 15-puzzle solver: A* guided by two additive pattern-database
partitions (block and transposed block, five tiles per group).

Each group table is stored in tables.txt as two pieces, for every
configuration of the group's five tiles (packed into 20 bits):
  * t0delta: (min over blank positions of the exact disjoint-PDB value)
    minus the group's Manhattan sum, one byte per configuration;
  * plane: one bit per (configuration, blank) saying whether the exact
    PDB value for that blank position exceeds that minimum by at
    least 2 (the excess is then counted as exactly 2, which keeps the
    bound admissible; the true excess is 0, 2, 4 or 6).
The heuristic for a partition is Manhattan + sum of t0delta + 2 * bits
over its three groups; the search uses the max of the two partitions.
That bound never overshoots the true number of moves: each move is
charged to the group of the tile moved, and a group's table value is
the fewest moves of its own tiles needed to bring them home.
"""

import base64
import heapq
import lzma
import os
import sys

# Two partitions of the 15 tiles into three groups of five.
PARTITIONS = (
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
    ((1, 2, 3, 5, 6), (9, 10, 13, 14, 15), (4, 7, 8, 11, 12)),
)

# Neighbours of each cell: (cell, 4 * cell, 16 * cell).
NB = tuple(
    tuple(
        (n, 4 * n, 16 * n)
        for n in (p - 4, p + 4, p - 1, p + 1)
        if 0 <= n < 16 and abs(n % 4 - p % 4) + abs(n // 4 - p // 4) == 1
    )
    for p in range(16)
)

# BITVALUE[(byte << 3) | bit] is 2 if that bit of byte is set, else 0:
# the blank-excess contribution read straight from a plane byte.
BITVALUE = bytes(
    2 if (byte >> bit) & 1 else 0 for byte in range(256) for bit in range(8)
)

# Manhattan distance of tile t sitting on cell p.
MDIST = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    _g = _t - 1
    for _p in range(16):
        MDIST[_t][_p] = abs(_p % 4 - _g % 4) + abs(_p // 4 - _g // 4)
# Change in Manhattan sum when tile t slides from cell p into cell b.
DMANH = [
    [MDIST[t][b] - MDIST[t][p] for p in range(16) for b in range(16)]
    for t in range(16)
]

# Per tile: (group in partition 0, slot shift, packed shift,
#            group in partition 1, slot shift, packed shift).
# A group's five tile positions are packed 4 bits each into a 20-bit
# index; the three groups of a partition are packed into one integer
# at 20-bit strides.
TG = [(0, 0, 0, 0, 0, 0)] * 16
for _pi, _part in enumerate(PARTITIONS):
    for _gl, _tiles in enumerate(_part):
        for _slot, _t in enumerate(_tiles):
            _e = list(TG[_t])
            if _pi == 0:
                _e[0] = _gl
                _e[1] = 4 * _slot
                _e[2] = 20 * _gl + 4 * _slot
            else:
                _e[3] = _gl + 3
                _e[4] = 4 * _slot
                _e[5] = 20 * _gl + 4 * _slot
            TG[_t] = tuple(_e)

T0SIZE = 1 << 20          # bytes of t0delta per group
PLANESIZE = 1 << 21       # bytes of bit plane per group
CHUNK = T0SIZE + PLANESIZE


def load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(path, "rb") as fh:
        blob = lzma.decompress(base64.b64decode(fh.read()))
    view = memoryview(blob)
    t0d = []
    plane = []
    for gi in range(6):
        base = gi * CHUNK
        t0d.append(view[base:base + T0SIZE])
        plane.append(view[base + T0SIZE:base + CHUNK])
    return t0d, plane


T0D, PLANE = load_tables()


def solve(board):
    """Fewest moves to solve one board (list of 16 ints, 0 = blank).

    Returns -1 for an unsolvable board (the tests hold none, but the
    parity check is cheaper than exhausting the search).
    """
    inversions = 0
    tiles = [t for t in board if t]
    for i, t in enumerate(tiles):
        for u in tiles[i + 1:]:
            if u < t:
                inversions += 1
    blank_row_from_bottom = 4 - board.index(0) // 4
    if (inversions + blank_row_from_bottom) % 2 == 0:
        return -1
    pos = [0] * 16
    state = 0
    manh = 0
    for p, t in enumerate(board):
        pos[t] = p
        state |= t << (4 * p)
        manh += MDIST[t][p]
    blank = pos[0]
    packed = [0, 0]
    sums = [manh, manh]
    for pi, part in enumerate(PARTITIONS):
        pk = 0
        s = manh
        for gl, tiles in enumerate(part):
            gi = pi * 3 + gl
            idx = 0
            for slot, t in enumerate(tiles):
                idx |= pos[t] << (4 * slot)
            pk |= idx << (20 * gl)
            full = (idx << 4) | blank
            s += T0D[gi][idx] + BITVALUE[(PLANE[gi][full >> 3] << 3) | (full & 7)]
        packed[pi] = pk
        sums[pi] = s
    h = sums[0] if sums[0] >= sums[1] else sums[1]
    heap = [(h, h, state, blank, packed[0], packed[1], sums[0], sums[1])]
    best = {state: 0}
    push = heapq.heappush
    pop = heapq.heappop
    t0d = T0D
    plane = PLANE
    tg = TG
    dmanh = DMANH
    nb = NB
    bitvalue = BITVALUE
    while heap:
        f, hh, state, blank, pk0, pk1, s0, s1 = pop(heap)
        g = f - hh
        if g != best.get(state):
            continue
        if hh == 0:
            return g
        ng = g + 1
        sb = 4 * blank
        for p, sp, p16 in nb[blank]:
            t = (state >> sp) & 15
            ns = state ^ (t << sb) ^ (t << sp)
            if best.get(ns, 999) <= ng:
                continue
            best[ns] = ng
            d = blank - p
            dm = dmanh[t][p16 + blank]
            g0, sh0, psh0, g1, sh1, psh1 = tg[t]
            old0 = (pk0 >> (20 * g0)) & 1048575
            new0 = old0 + (d << sh0)
            fo0 = (old0 << 4) | blank
            fn0 = (new0 << 4) | p
            ns0 = (
                s0 + dm + t0d[g0][new0] - t0d[g0][old0]
                + bitvalue[(plane[g0][fn0 >> 3] << 3) | (fn0 & 7)]
                - bitvalue[(plane[g0][fo0 >> 3] << 3) | (fo0 & 7)]
            )
            old1 = (pk1 >> (20 * (g1 - 3))) & 1048575
            new1 = old1 + (d << sh1)
            fo1 = (old1 << 4) | blank
            fn1 = (new1 << 4) | p
            ns1 = (
                s1 + dm + t0d[g1][new1] - t0d[g1][old1]
                + bitvalue[(plane[g1][fn1 >> 3] << 3) | (fn1 & 7)]
                - bitvalue[(plane[g1][fo1 >> 3] << 3) | (fo1 & 7)]
            )
            nh = ns0 if ns0 >= ns1 else ns1
            push(heap, (ng + nh, nh, ns, p,
                        pk0 + (d << psh0), pk1 + (d << psh1), ns0, ns1))
    return -1


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        names = sorted(os.listdir("/input"))
        in_path = os.path.join("/input", names[0])
        stem = names[0][:-3] if names[0].endswith(".in") else names[0]
        out_path = os.path.join("/output", stem + ".out")
    with open(in_path, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    answers = []
    for i in range(0, len(nums), 16):
        answers.append(str(solve(nums[i:i + 16])))
    with open(out_path, "wb") as fh:
        fh.write(("\n".join(answers) + "\n").encode())


if __name__ == "__main__":
    main(sys.argv)
