"""Little-endian byte primitives (port of the piOStream/piIStream subset used
by the IMM container): fixed-width ints, floats, strings, blobs and the
forward/back-patch pattern used by the writer.
"""

from __future__ import annotations

import struct
from typing import List, Optional


class ByteWriter:
    def __init__(self) -> None:
        self._buf = bytearray()
        self._patches: List[tuple[int, int, int, int]] = []  # (offset, size, value, tag)

    def tell(self) -> int:
        return len(self._buf)

    def getvalue(self) -> bytes:
        return bytes(self._buf)

    def _write(self, data: bytes) -> None:
        self._buf += data

    # --- scalars ---
    def write_uint8(self, v: int) -> None:
        self._buf.append(int(v) & 0xFF)

    def write_uint16(self, v: int) -> None:
        self._buf += struct.pack("<H", int(v) & 0xFFFF)

    def write_uint32(self, v: int) -> None:
        self._buf += struct.pack("<I", int(v) & 0xFFFFFFFF)

    def write_uint64(self, v: int) -> None:
        self._buf += struct.pack("<Q", int(v) & 0xFFFFFFFFFFFFFFFF)

    def write_int32(self, v: int) -> None:
        self._buf += struct.pack("<i", int(v))

    def write_float(self, v: float) -> None:
        self._buf += struct.pack("<f", float(v))

    def write_double(self, v: float) -> None:
        self._buf += struct.pack("<d", float(v))

    # --- arrays ---
    def write_float_array(self, values) -> None:
        self._buf += struct.pack(f"<{len(values)}f", *[float(v) for v in values])

    def write_double_array(self, values) -> None:
        self._buf += struct.pack(f"<{len(values)}d", *[float(v) for v in values])

    def write_uint32_array(self, values) -> None:
        self._buf += struct.pack(f"<{len(values)}I", *[int(v) & 0xFFFFFFFF for v in values])

    def write_bytes(self, data: bytes) -> None:
        self._write(bytes(data))

    # --- strings / blobs ---
    def write_string(self, s: str) -> None:
        """u32 byte length + UTF-8 bytes (no NUL)."""
        data = s.encode("utf-8")
        self.write_uint32(len(data))
        self._write(data)

    def write_blob(self, data: bytes) -> None:
        """u64 length + raw bytes."""
        self.write_uint64(len(data))
        self._write(bytes(data))

    # --- forward / backpatch ---
    def write_forward32(self, default_value: int = 0) -> int:
        off = self.tell()
        self.write_uint32(default_value)
        return off

    def write_forward64(self) -> int:
        off = self.tell()
        self.write_uint64(0)
        return off

    def patch32(self, offset: int, value: int, tag: Optional[int] = None) -> None:
        struct.pack_into("<I", self._buf, offset, int(value) & 0xFFFFFFFF)

    def patch64(self, offset: int, value: int, tag: Optional[int] = None) -> None:
        struct.pack_into("<Q", self._buf, offset, int(value) & 0xFFFFFFFFFFFFFFFF)


class ByteReader:
    def __init__(self, data: bytes, pos: int = 0, end: Optional[int] = None):
        self._data = data
        self._pos = pos
        self._end = len(data) if end is None else end

    @property
    def data(self) -> bytes:
        return self._data

    def tell(self) -> int:
        return self._pos

    def seek(self, pos: int) -> None:
        self._pos = int(pos)

    def remaining(self) -> int:
        return self._end - self._pos

    def _need(self, n: int) -> None:
        if self._pos + n > self._end:
            raise EOFError(f"unexpected end of data (need {n} bytes at {self._pos}, "
                           f"have {self._end - self._pos})")

    def read_bytes(self, n: int) -> bytes:
        self._need(n)
        d = self._data[self._pos:self._pos + n]
        self._pos += n
        return bytes(d)

    def read_uint8(self) -> int:
        self._need(1)
        v = self._data[self._pos]
        self._pos += 1
        return v

    def read_uint16(self) -> int:
        self._need(2)
        v = struct.unpack_from("<H", self._data, self._pos)[0]
        self._pos += 2
        return v

    def read_uint32(self) -> int:
        self._need(4)
        v = struct.unpack_from("<I", self._data, self._pos)[0]
        self._pos += 4
        return v

    def read_uint64(self) -> int:
        self._need(8)
        v = struct.unpack_from("<Q", self._data, self._pos)[0]
        self._pos += 8
        return v

    def read_float(self) -> float:
        self._need(4)
        v = struct.unpack_from("<f", self._data, self._pos)[0]
        self._pos += 4
        return v

    def read_double(self) -> float:
        self._need(8)
        v = struct.unpack_from("<d", self._data, self._pos)[0]
        self._pos += 8
        return v

    def read_float_array(self, n: int):
        self._need(4 * n)
        v = struct.unpack_from(f"<{n}f", self._data, self._pos)
        self._pos += 4 * n
        return v

    def read_double_array(self, n: int):
        self._need(8 * n)
        v = struct.unpack_from(f"<{n}d", self._data, self._pos)
        self._pos += 8 * n
        return v

    def read_uint32_array(self, n: int):
        self._need(4 * n)
        v = struct.unpack_from(f"<{n}I", self._data, self._pos)
        self._pos += 4 * n
        return v

    def read_string(self) -> str:
        """u32 byte length + UTF-8 bytes."""
        num = self.read_uint32()
        raw = self.read_bytes(num)
        return raw.decode("utf-8")

    def read_blob(self) -> bytes:
        n = self.read_uint64()
        return self.read_bytes(n)
