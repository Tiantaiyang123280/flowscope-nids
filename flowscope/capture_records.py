"""Classic PCAP and Wireshark PCAPNG record readers for short classroom traces."""
import struct
from dataclasses import dataclass


@dataclass(frozen=True)
class Frame:
    number: int
    time: float
    link: int
    original_size: int
    data: bytes
    ns: int
    ticks_per_second: int


MAGIC = {
    b"\xd4\xc3\xb2\xa1": ("<", 1_000_000),
    b"\xa1\xb2\xc3\xd4": (">", 1_000_000),
    b"\x4d\x3c\xb2\xa1": ("<", 1_000_000_000),
    b"\xa1\xb2\x3c\x4d": (">", 1_000_000_000),
}
SECTION = b"\x0a\x0d\x0d\x0a"


def read_frames(raw: bytes):
    if raw[:4] == SECTION:
        yield from _pcapng(raw)
        return
    if raw[:4] not in MAGIC or len(raw) < 24:
        raise ValueError("无法识别抓包文件，请选择 PCAP 或 PCAPNG。")
    order, scale = MAGIC[raw[:4]]
    link = struct.unpack_from(order + "I", raw, 20)[0] & 0xFFFF
    offset, number = 24, 0
    while offset < len(raw):
        if len(raw) - offset < 16:
            raise ValueError("PCAP 报文头被截断。")
        seconds, fraction, size, original = struct.unpack_from(order + "IIII", raw, offset)
        offset += 16
        if size > original or offset + size > len(raw) or fraction >= scale:
            raise ValueError("PCAP 报文长度或时间戳无效。")
        number += 1
        yield Frame(number, seconds + fraction / scale, link, original, raw[offset:offset + size],
                    seconds*10**9 + fraction*10**9//scale, scale)
        offset += size


def _interface(data, order):
    if len(data) < 8:
        raise ValueError("缺少 PCAPNG 接口信息。")
    link = struct.unpack_from(order + "H", data)[0]
    scale, shift, pos = 1_000_000, 0, 8
    while pos + 4 <= len(data):
        code, length = struct.unpack_from(order + "HH", data, pos)
        pos += 4
        if code == 0:
            break
        if pos + length > len(data):
            raise ValueError("PCAPNG 接口选项被截断。")
        if code == 9 and length == 1:
            value = data[pos]
            scale = (2 if value & 128 else 10) ** (value & 127)
        if code == 14 and length == 8:
            shift = struct.unpack_from(order + "q", data, pos)[0]
        pos += (length + 3) & ~3
    return link, scale, shift


def _pcapng(raw):
    pos, number = 0, 0
    interfaces = []
    order = "<"
    while pos < len(raw):
        if len(raw) - pos < 12:
            raise ValueError("PCAPNG 文件尾部被截断。")
        if raw[pos:pos + 4] == SECTION:
            order = {b"\x4d\x3c\x2b\x1a": "<", b"\x1a\x2b\x3c\x4d": ">"}.get(raw[pos + 8:pos + 12])
            if not order:
                raise ValueError("PCAPNG 字节序无效。")
            interfaces.clear()
        kind, length = struct.unpack_from(order + "II", raw, pos)
        end = pos + length
        if length < 12 or length % 4 or end > len(raw) or struct.unpack_from(order + "I", raw, end - 4)[0] != length:
            raise ValueError("PCAPNG 数据块长度无效。")
        body = raw[pos + 8:end - 4]
        pos = end
        if kind == 0x0A0D0D0A and len(body) < 16:
            raise ValueError("PCAPNG 节头不完整。")
        if kind == 1:
            interfaces.append(_interface(body, order))
        elif kind in (2, 3):
            raise ValueError("请使用 Wireshark 另存为带时间戳的增强型 PCAPNG 或 PCAP。")
        elif kind == 6:
            if len(body) < 20:
                raise ValueError("PCAPNG 报文头被截断。")
            iface, high, low, size, original = struct.unpack_from(order + "IIIII", body)
            if iface >= len(interfaces) or size > original or 20 + size > len(body):
                raise ValueError("PCAPNG 报文长度或接口编号无效。")
            link, scale, shift = interfaces[iface]
            number += 1
            yield Frame(number, shift + ((high << 32) | low) / scale, link, original, body[20:20 + size],
                        shift*10**9 + ((high << 32) | low)*10**9//scale, scale)
