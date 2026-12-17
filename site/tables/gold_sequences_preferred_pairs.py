import komm

from . import markdown

degrees = [3, 5, 6, 7, 9, 10, 11]


def data():
    rows = []
    for n in degrees:
        p1 = int(komm.FiniteBifield(n).modulus)
        lfsr1 = komm.LFSRSequence(p1)
        p2 = [
            p
            for p in range(2**n + 1, 2 ** (n + 1), 2)
            if komm.LFSRSequence.is_preferred_pair(lfsr1, komm.LFSRSequence(p))
        ]
        rows.append({"n": n, "p1": p1, "p2": p2})
    return rows


def table(rows):
    cells = []
    for row in rows:
        polys = ", ".join(f"`{bin(p)}`" for p in row["p2"])
        cells.append([f"${row['n']}$", f"`{bin(row['p1'])}`", polys])
    header = ["Degree $n$", "$p_1(X)$", "$p_2(X)$"]
    return markdown(header, cells, center=[True, False, False])
