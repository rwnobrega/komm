from . import markdown

# [GPS22, Table 3-Ia, pp. 6–7]
# fmt: off
shifts = [
    5, 6, 7, 8, 17, 18, 139, 140,
    141, 251, 252, 254, 255, 256, 257, 258,
    469, 470, 471, 472, 473, 474, 509, 512,
    513, 514, 515, 516, 859, 860, 861, 862,
]
# fmt: on


def data():
    return [{"prn": i, "k": k} for i, k in enumerate(shifts, start=1)]


def table(rows):
    cells = [[f"${row['prn']}$", f"${row['k']}$"] for row in rows]
    columns = zip(cells[:8], cells[8:16], cells[16:24], cells[24:])
    cells = [a + b + c + d for a, b, c, d in columns]
    header = ["PRN", "Shift $k$"] * 4
    return markdown(header, cells, center=[True] * 8)
