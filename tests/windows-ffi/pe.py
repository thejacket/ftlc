"""Inspect the PE the loader sees, independently of FTLC's internal global ordering."""
import struct
from pathlib import Path


def imports(path):
    data = Path(path).read_bytes()

    def read(fmt, pos):
        return struct.unpack_from("<" + fmt, data, pos)

    pe, = read("I", 60)
    assert data[pe:pe + 4] == b"PE\0\0"
    machine, count, size = read("HH12xH", pe + 4)
    optional = pe + 24
    assert machine == 0x8664 and read("H", optional) == (0x20B,)
    sections = [read("8s4xIII12xI", optional + size + 40*i) for i in range(count)]

    def offset(rva, length=1, writable=None):
        for name, addr, raw_size, file_pos, flags in sections:
            if addr <= rva and rva + length <= addr + raw_size:
                if writable is not None:
                    assert bool(flags & 0x80000000) == writable, name
                return file_pos + rva - addr
        raise AssertionError(f"unmapped RVA {rva:#x} + {length}")

    def string(rva):
        start = offset(rva)
        return data[start:data.index(b"\0", start)].decode("ascii")

    desc, length = read("II", optional + 112 + 8)
    iat, span = read("II", optional + 112 + 8*12)
    start = offset(desc, length, False)
    offset(iat, span, True)
    assert length % 20 == 0 and not any(data[start + length - 20:start + length])
    result, ranges = {}, []
    for pos in range(start, start + length - 20, 20):
        ilt, _, _, name, first = read("IIIII", pos)
        dll = string(name)
        assert dll not in result and ilt % 8 == first % 8 == 0
        names = result[dll] = []
        while True:
            delta = 8 * len(names)
            entry, = read("Q", offset(ilt + delta, 8, False))
            assert read("Q", offset(first + delta, 8, True)) == (entry,)
            if not entry:
                break
            symbol = string(entry + 2)
            assert symbol and symbol not in names, (dll, symbol)
            names.append(symbol)
        ranges.append((first, first + delta + 8))
    cursor = iat
    for first, end in sorted(ranges):
        assert first == cursor
        cursor = end
    assert cursor == iat + span
    return result
