import komm

from . import markdown

keys = ["name", "used_in", "g", "I", "F", "bit_order", "check"]

# [https://reveng.sourceforge.io/crc-catalogue/all.htm]
# fmt: off
crcs = [
    ["CRC-5/USB", "USB tokens", 0x25, 0x1F, 0x1F, "LSB-first", 0x19],
    ["CRC-8/DVB-S2", "DVB-S2", 0x1D5, 0x00, 0x00, "MSB-first", 0xBC],
    ["CRC-8/I-432-1", "ATM header", 0x107, 0x00, 0x55, "MSB-first", 0xA1],
    ["CRC-8/LTE", "LTE", 0x19B, 0x00, 0x00, "MSB-first", 0xEA],
    ["CRC-8/SMBUS", "SMBus", 0x107, 0x00, 0x00, "MSB-first", 0xF4],
    ["CRC-10/ATM", "ATM OAM", 0x633, 0x000, 0x000, "MSB-first", 0x199],
    ["CRC-15/CAN", "CAN", 0xC599, 0x0000, 0x0000, "MSB-first", 0x059E],
    ["CRC-16/ARC", "ARC, LHA", 0x18005, 0x0000, 0x0000, "LSB-first", 0xBB3D],
    ["CRC-16/IBM-3740", "Floppy disks", 0x11021, 0xFFFF, 0x0000, "MSB-first", 0x29B1],
    ["CRC-16/IBM-SDLC", "HDLC, PPP, X.25", 0x11021, 0xFFFF, 0xFFFF, "LSB-first", 0x906E],
    ["CRC-16/KERMIT", "802.15.4, Kermit", 0x11021, 0x0000, 0x0000, "LSB-first", 0x2189],
    ["CRC-16/MODBUS", "Modbus", 0x18005, 0xFFFF, 0x0000, "LSB-first", 0x4B37],
    ["CRC-16/USB", "USB data", 0x18005, 0xFFFF, 0xFFFF, "LSB-first", 0xB4C8],
    ["CRC-16/XMODEM", "LTE, XMODEM", 0x11021, 0x0000, 0x0000, "MSB-first", 0x31C3],
    ["CRC-24/BLE", "Bluetooth LE advertising", 0x100065B, 0x555555, 0x000000, "LSB-first", 0xC25A56],
    ["CRC-24/LTE-A", "LTE", 0x1864CFB, 0x000000, 0x000000, "MSB-first", 0xCDE703],
    ["CRC-24/LTE-B", "LTE", 0x1800063, 0x000000, 0x000000, "MSB-first", 0x23EF52],
    ["CRC-24/OPENPGP", "OpenPGP", 0x1864CFB, 0xB704CE, 0x000000, "MSB-first", 0x21CF02],
    ["CRC-32/BZIP2", "ATM AAL5, bzip2", 0x104C11DB7, 0xFFFFFFFF, 0xFFFFFFFF, "MSB-first", 0xFC891918],
    ["CRC-32/ISCSI", "iSCSI, SCTP", 0x11EDC6F41, 0xFFFFFFFF, 0xFFFFFFFF, "LSB-first", 0xE3069283],
    ["CRC-32/ISO-HDLC", "Ethernet, PPP, zip", 0x104C11DB7, 0xFFFFFFFF, 0xFFFFFFFF, "LSB-first", 0xCBF43926],
    ["CRC-32/MPEG-2", "MPEG-2", 0x104C11DB7, 0xFFFFFFFF, 0x00000000, "MSB-first", 0x0376E6E7],
]
# fmt: on


def data():
    rows = [dict(zip(keys, crc)) for crc in crcs]
    for row in rows:
        crc = komm.CyclicRedundancyCheck(row["g"], row["I"], row["F"])
        u = komm.int_to_bits(list(b"123456789"), 8, row["bit_order"])
        b = crc.encode(u)[-crc.redundancy :]
        assert komm.from_binary(b, row["bit_order"]) == row["check"]
    return rows


def table(rows):
    cells = []
    for row in rows:
        digits = (row["g"].bit_length() + 2) // 4
        cells.append([
            row["name"],
            row["used_in"],
            f"`0x{row['g']:X}`",
            f"`0x{row['I']:0{digits}X}`",
            f"`0x{row['F']:0{digits}X}`",
            f"`{row['bit_order']}`",
            f"`0x{row['check']:0{digits}X}`",
        ])
    header = ["CRC", "Used in", "$g(X)$", "$I(X)$", "$F(X)$", "Bit order", "Check"]
    return markdown(header, cells, center=[False] * 7)
