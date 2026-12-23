---
title: Cyclic redundancy checks
---

<h2 markdown id="standard">Standard CRCs</h2>

The table below lists the generator polynomial $g(X)$, the initial state $I(X)$, and the final XOR $F(X)$ of some standard [CRCs](/ref/CyclicRedundancyCheck). The bit order tells how to convert the bytes of the message to bits, and the parity bits to an integer. CRCs with LSB-first order are also called _reflected_. The check value is the integer obtained for the message `b"123456789"`.

**Source:** [CRC RevEng: Catalogue of parametrised CRC algorithms](https://reveng.sourceforge.io/crc-catalogue/all.htm).

<div class="compact" markdown>

<!-- table: cyclic_redundancy_checks_standard -->

| CRC             | Used in                  | $g(X)$        | $I(X)$       | $F(X)$       | Bit order   | Check        |
| --------------- | ------------------------ | ------------- | ------------ | ------------ | ----------- | ------------ |
| CRC-5/USB       | USB tokens               | `0x25`        | `0x1F`       | `0x1F`       | `LSB-first` | `0x19`       |
| CRC-8/DVB-S2    | DVB-S2                   | `0x1D5`       | `0x00`       | `0x00`       | `MSB-first` | `0xBC`       |
| CRC-8/I-432-1   | ATM header               | `0x107`       | `0x00`       | `0x55`       | `MSB-first` | `0xA1`       |
| CRC-8/LTE       | LTE                      | `0x19B`       | `0x00`       | `0x00`       | `MSB-first` | `0xEA`       |
| CRC-8/SMBUS     | SMBus                    | `0x107`       | `0x00`       | `0x00`       | `MSB-first` | `0xF4`       |
| CRC-10/ATM      | ATM OAM                  | `0x633`       | `0x000`      | `0x000`      | `MSB-first` | `0x199`      |
| CRC-15/CAN      | CAN                      | `0xC599`      | `0x0000`     | `0x0000`     | `MSB-first` | `0x059E`     |
| CRC-16/ARC      | ARC, LHA                 | `0x18005`     | `0x0000`     | `0x0000`     | `LSB-first` | `0xBB3D`     |
| CRC-16/IBM-3740 | Floppy disks             | `0x11021`     | `0xFFFF`     | `0x0000`     | `MSB-first` | `0x29B1`     |
| CRC-16/IBM-SDLC | HDLC, PPP, X.25          | `0x11021`     | `0xFFFF`     | `0xFFFF`     | `LSB-first` | `0x906E`     |
| CRC-16/KERMIT   | 802.15.4, Kermit         | `0x11021`     | `0x0000`     | `0x0000`     | `LSB-first` | `0x2189`     |
| CRC-16/MODBUS   | Modbus                   | `0x18005`     | `0xFFFF`     | `0x0000`     | `LSB-first` | `0x4B37`     |
| CRC-16/USB      | USB data                 | `0x18005`     | `0xFFFF`     | `0xFFFF`     | `LSB-first` | `0xB4C8`     |
| CRC-16/XMODEM   | LTE, XMODEM              | `0x11021`     | `0x0000`     | `0x0000`     | `MSB-first` | `0x31C3`     |
| CRC-24/BLE      | Bluetooth LE advertising | `0x100065B`   | `0x555555`   | `0x000000`   | `LSB-first` | `0xC25A56`   |
| CRC-24/LTE-A    | LTE                      | `0x1864CFB`   | `0x000000`   | `0x000000`   | `MSB-first` | `0xCDE703`   |
| CRC-24/LTE-B    | LTE                      | `0x1800063`   | `0x000000`   | `0x000000`   | `MSB-first` | `0x23EF52`   |
| CRC-24/OPENPGP  | OpenPGP                  | `0x1864CFB`   | `0xB704CE`   | `0x000000`   | `MSB-first` | `0x21CF02`   |
| CRC-32/BZIP2    | ATM AAL5, bzip2          | `0x104C11DB7` | `0xFFFFFFFF` | `0xFFFFFFFF` | `MSB-first` | `0xFC891918` |
| CRC-32/ISCSI    | iSCSI, SCTP              | `0x11EDC6F41` | `0xFFFFFFFF` | `0xFFFFFFFF` | `LSB-first` | `0xE3069283` |
| CRC-32/ISO-HDLC | Ethernet, PPP, zip       | `0x104C11DB7` | `0xFFFFFFFF` | `0xFFFFFFFF` | `LSB-first` | `0xCBF43926` |
| CRC-32/MPEG-2   | MPEG-2                   | `0x104C11DB7` | `0xFFFFFFFF` | `0x00000000` | `MSB-first` | `0x0376E6E7` |

<!-- end table -->

</div>

[Download JSON](cyclic-redundancy-checks-standard.json){ download="" }

<h2 markdown id="5g">CRCs for 5G</h2>

The table below lists the generator polynomials of the CRCs used in 5G. CRC6, CRC11, and CRC24C are used with [polar codes](polar-codes.md#5g-reliability), and the others with LDPC codes.

In the downlink control information, the standard computes the parity bits with $24$ ones before the message, and then XORs the last $16$ parity bits with the RNTI <cite>ETSI18, Sec. 7.3.2, p. 97</cite>. This is the same as taking $I(X)$ as `0x32E241` and $F(X)$ as the RNTI. In all other cases, $I(X) = F(X) = 0$.

**Source:** <cite>ETSI18, Sec. 5.1, p. 9</cite>.

<!-- table: cyclic_redundancy_checks_5g -->

| CRC    | Used in                                         | $g(X)$      |
| ------ | ----------------------------------------------- | ----------- |
| CRC6   | Uplink control information, 12 to 19 bits       | `0x61`      |
| CRC11  | Uplink control information, 20 bits or more     | `0xE21`     |
| CRC16  | Transport blocks, up to 3824 bits               | `0x11021`   |
| CRC24A | Transport blocks, more than 3824 bits           | `0x1864CFB` |
| CRC24B | Code blocks                                     | `0x1800063` |
| CRC24C | Broadcast channel, downlink control information | `0x1B2B117` |

<!-- end table -->

[Download JSON](cyclic-redundancy-checks-5g.json){ download="" }
