import komm

from . import markdown

# [ETSI18, Sec. 5.1, p. 9]
# fmt: off
crcs = [
    ["CRC6", "Uplink control information, 12 to 19 bits", [6, 5, 0]],
    ["CRC11", "Uplink control information, 20 bits or more", [11, 10, 9, 5, 0]],
    ["CRC16", "Transport blocks, up to 3824 bits", [16, 12, 5, 0]],
    ["CRC24A", "Transport blocks, more than 3824 bits", [24, 23, 18, 17, 14, 11, 10, 7, 6, 5, 4, 3, 1, 0]],
    ["CRC24B", "Code blocks", [24, 23, 6, 5, 1, 0]],
    ["CRC24C", "Broadcast channel, downlink control information", [24, 23, 21, 20, 17, 15, 13, 12, 8, 4, 2, 1, 0]],
]
# fmt: on


def data():
    rows = []
    for name, used_in, exponents in crcs:
        g = komm.BinaryPolynomial.from_exponents(exponents)
        rows.append({"name": name, "used_in": used_in, "g": int(g)})
    return rows


def table(rows):
    cells = [[row["name"], row["used_in"], f"`0x{row['g']:X}`"] for row in rows]
    return markdown(["CRC", "Used in", "$g(X)$"], cells, center=[False] * 3)
