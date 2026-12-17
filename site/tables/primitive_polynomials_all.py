import komm

from . import markdown

max_degree = 10


def data():
    rows = []
    for k in range(1, max_degree + 1):
        polys = [komm.BinaryPolynomial(p) for p in range(2**k, 2 ** (k + 1))]
        rows.append({"k": k, "p": [int(p) for p in polys if p.is_primitive()]})
    return rows


def table(rows):
    cells = []
    for row in rows:
        polys = ", ".join(f"`{bin(p)}`" for p in row["p"])
        cells.append([f"${row['k']}$", polys])
    header = ["Degree $k$", "Primitive polynomials $p(X)$"]
    return markdown(header, cells, center=[True, False])
