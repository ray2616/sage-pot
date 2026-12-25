"""Minimal, dependency-free Modbus/TCP codec (MBAP + PDU).

Implements the subset of the Modbus Application Protocol v1.1b3 needed by the
honeypot and the attacker emulator:

    0x01 Read Coils                0x02 Read Discrete Inputs
    0x03 Read Holding Registers    0x04 Read Input Registers
    0x05 Write Single Coil         0x06 Write Single Register
    0x08 Diagnostics               0x0F Write Multiple Coils
    0x10 Write Multiple Registers  0x11 Report Server ID
    0x17 Read/Write Multiple Regs  0x2B/0x0E Read Device Identification
    0x5A Vendor-specific program-management function (UMAS-like)

The same byte-level code path is used by the live TCP server and by the
in-process simulator, so every simulated interaction is a real, well-formed
Modbus frame.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
FC_READ_COILS = 0x01
FC_READ_DISCRETE = 0x02
FC_READ_HOLDING = 0x03
FC_READ_INPUT = 0x04
FC_WRITE_COIL = 0x05
FC_WRITE_REG = 0x06
FC_DIAGNOSTICS = 0x08
FC_WRITE_COILS = 0x0F
FC_WRITE_REGS = 0x10
FC_REPORT_ID = 0x11
FC_RW_REGS = 0x17
FC_MEI = 0x2B
FC_PROGRAM = 0x5A  # vendor specific (UMAS-like) program management

MEI_READ_DEVICE_ID = 0x0E

EXC_ILLEGAL_FUNCTION = 0x01
EXC_ILLEGAL_ADDRESS = 0x02
EXC_ILLEGAL_VALUE = 0x03
EXC_DEVICE_FAILURE = 0x04
EXC_DEVICE_BUSY = 0x06

READ_FCS = {FC_READ_COILS, FC_READ_DISCRETE, FC_READ_HOLDING, FC_READ_INPUT}
WRITE_FCS = {FC_WRITE_COIL, FC_WRITE_REG, FC_WRITE_COILS, FC_WRITE_REGS, FC_RW_REGS}

# Program-management sub-functions (FC 0x5A)
PRG_READ_INFO = 0x01
PRG_START_DOWNLOAD = 0x10
PRG_DOWNLOAD_BLOCK = 0x11
PRG_END_DOWNLOAD = 0x12
PRG_START_PLC = 0x40
PRG_STOP_PLC = 0x41

FC_NAMES = {
    FC_READ_COILS: "read_coils", FC_READ_DISCRETE: "read_discrete",
    FC_READ_HOLDING: "read_holding", FC_READ_INPUT: "read_input",
    FC_WRITE_COIL: "write_coil", FC_WRITE_REG: "write_register",
    FC_DIAGNOSTICS: "diagnostics", FC_WRITE_COILS: "write_coils",
    FC_WRITE_REGS: "write_registers", FC_REPORT_ID: "report_server_id",
    FC_RW_REGS: "rw_registers", FC_MEI: "read_device_id", FC_PROGRAM: "program_mgmt",
}


class ModbusError(Exception):
    """Raised for malformed frames."""


# --------------------------------------------------------------------------- #
# MBAP framing
# --------------------------------------------------------------------------- #
def build_adu(tid: int, unit: int, pdu: bytes) -> bytes:
    return struct.pack(">HHHB", tid & 0xFFFF, 0, len(pdu) + 1, unit & 0xFF) + pdu


def parse_adu(adu: bytes) -> Tuple[int, int, bytes]:
    if len(adu) < 8:
        raise ModbusError("ADU too short")
    tid, pid, length, unit = struct.unpack(">HHHB", adu[:7])
    if pid != 0:
        raise ModbusError("protocol id must be 0")
    pdu = adu[7:7 + length - 1]
    if len(pdu) != length - 1:
        raise ModbusError("truncated PDU")
    return tid, unit, pdu


def split_frames(buf: bytearray) -> List[bytes]:
    """Extract complete ADUs from a stream buffer (in place)."""
    frames = []
    while len(buf) >= 7:
        length = struct.unpack(">H", buf[4:6])[0]
        total = 6 + length
        if length < 2 or length > 260:
            raise ModbusError("invalid MBAP length")
        if len(buf) < total:
            break
        frames.append(bytes(buf[:total]))
        del buf[:total]
    return frames


# --------------------------------------------------------------------------- #
# Bit helpers
# --------------------------------------------------------------------------- #
def pack_bits(bits: List[bool]) -> bytes:
    out = bytearray((len(bits) + 7) // 8)
    for i, b in enumerate(bits):
        if b:
            out[i // 8] |= 1 << (i % 8)
    return bytes(out)


def unpack_bits(data: bytes, count: int) -> List[bool]:
    return [bool(data[i // 8] >> (i % 8) & 1) for i in range(count)]


# --------------------------------------------------------------------------- #
# Request model
# --------------------------------------------------------------------------- #
@dataclass
class Request:
    fc: int
    address: int = 0
    count: int = 0
    values: List[int] = field(default_factory=list)   # registers or bits (0/1)
    sub: int = 0                                      # diag / MEI / program sub-function
    payload: bytes = b""
    write_address: int = 0                            # FC 0x17 write part
    unit: int = 1
    tid: int = 0

    @property
    def name(self) -> str:
        return FC_NAMES.get(self.fc, f"fc_{self.fc:#04x}")


# ---- request builders (client side) -------------------------------------- #
def req_read(fc: int, address: int, count: int) -> bytes:
    return struct.pack(">BHH", fc, address, count)


def req_write_coil(address: int, value: bool) -> bytes:
    return struct.pack(">BHH", FC_WRITE_COIL, address, 0xFF00 if value else 0x0000)


def req_write_reg(address: int, value: int) -> bytes:
    return struct.pack(">BHH", FC_WRITE_REG, address, value & 0xFFFF)


def req_write_coils(address: int, bits: List[bool]) -> bytes:
    data = pack_bits(bits)
    return struct.pack(">BHHB", FC_WRITE_COILS, address, len(bits), len(data)) + data


def req_write_regs(address: int, values: List[int]) -> bytes:
    return struct.pack(">BHHB", FC_WRITE_REGS, address, len(values), 2 * len(values)) + \
        b"".join(struct.pack(">H", v & 0xFFFF) for v in values)


def req_rw_regs(raddr: int, rcount: int, waddr: int, values: List[int]) -> bytes:
    return struct.pack(">BHHHHB", FC_RW_REGS, raddr, rcount, waddr, len(values), 2 * len(values)) + \
        b"".join(struct.pack(">H", v & 0xFFFF) for v in values)


def req_diag(sub: int, data: int = 0) -> bytes:
    return struct.pack(">BHH", FC_DIAGNOSTICS, sub, data)


def req_report_id() -> bytes:
    return bytes([FC_REPORT_ID])


def req_device_id(code: int = 1, obj: int = 0) -> bytes:
    return bytes([FC_MEI, MEI_READ_DEVICE_ID, code, obj])


def req_program(sub: int, payload: bytes = b"") -> bytes:
    return bytes([FC_PROGRAM, sub]) + payload


# ---- request parser (server side) ---------------------------------------- #
def parse_request(pdu: bytes) -> Request:
    if not pdu:
        raise ModbusError("empty PDU")
    fc = pdu[0]
    try:
        if fc in READ_FCS:
            addr, cnt = struct.unpack(">HH", pdu[1:5])
            return Request(fc, addr, cnt)
        if fc == FC_WRITE_COIL:
            addr, val = struct.unpack(">HH", pdu[1:5])
            if val not in (0x0000, 0xFF00):
                return Request(fc, addr, 1, [val], payload=b"bad")
            return Request(fc, addr, 1, [1 if val == 0xFF00 else 0])
        if fc == FC_WRITE_REG:
            addr, val = struct.unpack(">HH", pdu[1:5])
            return Request(fc, addr, 1, [val])
        if fc == FC_WRITE_COILS:
            addr, cnt, bc = struct.unpack(">HHB", pdu[1:6])
            bits = unpack_bits(pdu[6:6 + bc], cnt)
            return Request(fc, addr, cnt, [int(b) for b in bits])
        if fc == FC_WRITE_REGS:
            addr, cnt, bc = struct.unpack(">HHB", pdu[1:6])
            vals = list(struct.unpack(f">{cnt}H", pdu[6:6 + 2 * cnt]))
            return Request(fc, addr, cnt, vals)
        if fc == FC_RW_REGS:
            raddr, rcnt, waddr, wcnt, bc = struct.unpack(">HHHHB", pdu[1:10])
            vals = list(struct.unpack(f">{wcnt}H", pdu[10:10 + 2 * wcnt]))
            return Request(fc, raddr, rcnt, vals, write_address=waddr)
        if fc == FC_DIAGNOSTICS:
            sub, data = struct.unpack(">HH", pdu[1:5])
            return Request(fc, sub=sub, values=[data])
        if fc == FC_REPORT_ID:
            return Request(fc)
        if fc == FC_MEI:
            return Request(fc, sub=pdu[1], values=[pdu[2], pdu[3] if len(pdu) > 3 else 0])
        if fc == FC_PROGRAM:
            return Request(fc, sub=pdu[1] if len(pdu) > 1 else 0, payload=pdu[2:])
    except (struct.error, IndexError) as exc:
        raise ModbusError(f"malformed fc {fc:#x}: {exc}") from exc
    return Request(fc, payload=pdu[1:])


# --------------------------------------------------------------------------- #
# Response builders (server side)
# --------------------------------------------------------------------------- #
def resp_exception(fc: int, code: int) -> bytes:
    return bytes([fc | 0x80, code])


def resp_bits(fc: int, bits: List[bool]) -> bytes:
    data = pack_bits(bits)
    return bytes([fc, len(data)]) + data


def resp_regs(fc: int, regs: List[int]) -> bytes:
    return bytes([fc, 2 * len(regs)]) + b"".join(struct.pack(">H", int(v) & 0xFFFF) for v in regs)


def resp_echo_single(fc: int, address: int, raw_value: int) -> bytes:
    return struct.pack(">BHH", fc, address, raw_value & 0xFFFF)


def resp_write_multi(fc: int, address: int, count: int) -> bytes:
    return struct.pack(">BHH", fc, address, count)


def resp_diag(sub: int, data: int) -> bytes:
    return struct.pack(">BHH", FC_DIAGNOSTICS, sub, data)


def resp_report_id(server_id: int, running: bool, extra: bytes) -> bytes:
    body = bytes([server_id, 0xFF if running else 0x00]) + extra
    return bytes([FC_REPORT_ID, len(body)]) + body


def resp_device_id(objects: List[Tuple[int, bytes]], code: int = 1) -> bytes:
    body = bytes([MEI_READ_DEVICE_ID, code, 0x01, 0x00, 0x00, len(objects)])
    for oid, val in objects:
        body += bytes([oid, len(val)]) + val
    return bytes([FC_MEI]) + body


def resp_program(sub: int, status: int, data: bytes = b"") -> bytes:
    return bytes([FC_PROGRAM, sub, status]) + data


# --------------------------------------------------------------------------- #
# Response parser (client side)
# --------------------------------------------------------------------------- #
@dataclass
class Response:
    fc: int
    exception: Optional[int] = None
    values: List[int] = field(default_factory=list)
    text: str = ""
    status: int = 0
    raw: bytes = b""

    @property
    def ok(self) -> bool:
        return self.exception is None


def parse_response(pdu: bytes, req: Request) -> Response:
    if not pdu:
        raise ModbusError("empty response")
    fc = pdu[0]
    if fc & 0x80:
        return Response(fc & 0x7F, exception=pdu[1] if len(pdu) > 1 else 0, raw=pdu)
    if fc in (FC_READ_COILS, FC_READ_DISCRETE):
        return Response(fc, values=[int(b) for b in unpack_bits(pdu[2:2 + pdu[1]], req.count)], raw=pdu)
    if fc in (FC_READ_HOLDING, FC_READ_INPUT, FC_RW_REGS):
        n = pdu[1] // 2
        return Response(fc, values=list(struct.unpack(f">{n}H", pdu[2:2 + 2 * n])), raw=pdu)
    if fc in (FC_WRITE_COIL, FC_WRITE_REG, FC_WRITE_COILS, FC_WRITE_REGS, FC_DIAGNOSTICS):
        a, v = struct.unpack(">HH", pdu[1:5])
        return Response(fc, values=[a, v], raw=pdu)
    if fc == FC_REPORT_ID:
        body = pdu[2:2 + pdu[1]]
        return Response(fc, values=[body[0], body[1]], text=body[2:].decode("latin-1"), raw=pdu)
    if fc == FC_MEI:
        n = pdu[6]
        i, parts = 7, []
        for _ in range(n):
            ln = pdu[i + 1]
            parts.append(pdu[i + 2:i + 2 + ln].decode("latin-1"))
            i += 2 + ln
        return Response(fc, text="|".join(parts), raw=pdu)
    if fc == FC_PROGRAM:
        return Response(fc, status=pdu[2] if len(pdu) > 2 else 0xFF,
                        text=pdu[3:].decode("latin-1", "replace"), raw=pdu)
    return Response(fc, raw=pdu)
