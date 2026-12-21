"""A small reader for old Excel files (.xls, BIFF8), so one public data file needs no extra package. Numbers and formula results only."""
from __future__ import annotations

import struct

END = 0xFFFFFFFE


def stream(blob: bytes, names: tuple[str, ...] = ("Workbook", "Book")) -> bytes:
    """The workbook stream inside an OLE2 container."""
    if blob[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise ValueError("not an .xls file")
    size, small = 1 << struct.unpack_from("<H", blob, 30)[0], 1 << struct.unpack_from("<H", blob, 32)[0]
    first_dir, cutoff, mini, _, difat, n_difat = (struct.unpack_from("<I", blob, k)[0] for k in (48, 56, 60, 64, 68, 72))
    sec = lambda i: blob[(i + 1) * size:(i + 2) * size]  # noqa: E731
    fat_ids = list(struct.unpack_from("<109I", blob, 76))
    for _ in range(n_difat):
        x = struct.unpack(f"<{size // 4}I", sec(difat))
        fat_ids, difat = fat_ids + list(x[:-1]), x[-1]
    fat = [v for i in fat_ids if i < END - 2 for v in struct.unpack(f"<{size // 4}I", sec(i))]

    def chain(i: int, table: list[int]) -> list[int]:
        out = []
        while i < END - 2 and len(out) <= len(table):
            out.append(i)
            i = table[i]
        return out
    read = lambda i: b"".join(sec(k) for k in chain(i, fat))  # noqa: E731
    d = read(first_dir)
    entries = {}
    for k in range(0, len(d), 128):
        e = d[k:k + 128]
        n = struct.unpack_from("<H", e, 64)[0]
        if n:
            entries[e[:n - 2].decode("utf-16-le")] = struct.unpack_from("<II", e, 116)
    start, length = next(entries[n] for n in names if n in entries)
    if length >= cutoff:
        return read(start)[:length]
    root, table = read(entries["Root Entry"][0]), list(struct.unpack(f"<{len(read(mini)) // 4}I", read(mini)))
    return b"".join(root[k * small:(k + 1) * small] for k in chain(start, table))[:length]


def rk(v: int) -> float:
    x = float(struct.unpack("<i", struct.pack("<I", v))[0] >> 2) if v & 2 else struct.unpack("<d", struct.pack("<Q", (v & 0xFFFFFFFC) << 32))[0]
    return x / 100 if v & 1 else x


def numbers(blob: bytes, sheet: str) -> dict[int, dict[int, float]]:
    """{row: {column: number}} of one sheet. Rows and columns start at 0."""
    s, at, sheets = stream(blob), 0, {}
    while at + 4 <= len(s):
        op, n = struct.unpack_from("<HH", s, at)
        if op == 0x85:                                     # sheet name and position
            k, wide = s[at + 10], s[at + 11] & 1
            raw = s[at + 12:at + 12 + k * (1 + wide)]
            sheets[raw.decode("utf-16-le" if wide else "latin-1")] = struct.unpack_from("<I", s, at + 4)[0]
        if op == 0x0A:
            break
        at += 4 + n
    at, out = sheets[sheet], {}
    put = lambda r, c, v: out.setdefault(r, {}).__setitem__(c, v)  # noqa: E731
    while at + 4 <= len(s):
        op, n = struct.unpack_from("<HH", s, at)
        b = s[at + 4:at + 4 + n]
        if op == 0x0A:
            break
        if op == 0x203:
            put(*struct.unpack_from("<HH", b), struct.unpack_from("<d", b, 6)[0])
        elif op == 0x27E:
            put(*struct.unpack_from("<HH", b), rk(struct.unpack_from("<I", b, 6)[0]))
        elif op == 0xBD:
            r, c = struct.unpack_from("<HH", b)
            for i in range((n - 6) // 6):
                put(r, c + i, rk(struct.unpack_from("<I", b, 6 + 6 * i)[0]))
        elif op == 0x06 and b[12:14] != b"\xff\xff":         # formula with a numeric result
            put(*struct.unpack_from("<HH", b), struct.unpack_from("<d", b, 6)[0])
        at += 4 + n
    return out
