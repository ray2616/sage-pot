"""Proxy: parses Modbus frames and extracts the interaction feature vector F_i."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from . import modbus as mb

# Function-code classes used in the RL state
FCC_READ, FCC_WRITE, FCC_INFO, FCC_PROGRAM, FCC_OTHER = range(5)
N_FC_CLASSES = 5
FC_CLASS_NAMES = ["read", "write", "diag/ident", "program", "other"]


def fc_class(fc: int) -> int:
    if fc in mb.READ_FCS:
        return FCC_READ
    if fc in mb.WRITE_FCS:
        return FCC_WRITE
    if fc in (mb.FC_DIAGNOSTICS, mb.FC_MEI, mb.FC_REPORT_ID):
        return FCC_INFO
    if fc == mb.FC_PROGRAM:
        return FCC_PROGRAM
    return FCC_OTHER


@dataclass
class Features:
    protocol: str
    unit: int
    fc: int
    fc_class: int
    sub: int
    address: int
    count: int
    values: List[int]
    write_address: int
    payload: bytes
    index: int                # position in session (0-based)
    dt: float                 # attacker think time: previous response -> this request (s)
    retry: bool               # same (unit, fc, address) seen before in session
    pace: float = 0.0         # EWMA of inter-request time (s) -- attacker tempo
    key: tuple = ()
    request: mb.Request = field(repr=False, default=None)


@dataclass
class SessionContext:
    """Defender-side per-session memory shared by proxy, mapper and engine."""
    start: float = 0.0
    last: float = 0.0
    n: int = 0
    primary_unit: Optional[int] = None
    seen: Set[Tuple[int, int, int]] = field(default_factory=set)
    last_write_idx: int = -10
    last_write_tactic: int = 0
    last_write_tech: str = ""
    written_coils: Dict[int, int] = field(default_factory=dict)
    irf_seen: bool = False
    prev_tactic: int = 0
    max_tactic: int = 0
    techniques: Set[str] = field(default_factory=set)
    labels: Dict[Tuple[int, int, int], Tuple[int, str]] = field(default_factory=dict)
    pace: float = 0.0


def extract(pdu: bytes, unit: int, now: float, ctx: SessionContext) -> Features:
    req = mb.parse_request(pdu)
    req.unit = unit
    key = (unit, req.fc, req.address if req.fc != mb.FC_PROGRAM else req.sub)
    retry = key in ctx.seen
    ctx.seen.add(key)
    f = Features(
        protocol="modbus", unit=unit, fc=req.fc, fc_class=fc_class(req.fc), sub=req.sub,
        address=req.address, count=req.count, values=list(req.values),
        write_address=req.write_address, payload=req.payload, index=ctx.n,
        dt=(now - ctx.last) if ctx.n else 0.0, retry=retry, request=req,
    )
    if ctx.primary_unit is None:
        ctx.primary_unit = unit
    if ctx.n == 1:
        ctx.pace = f.dt
    elif ctx.n > 1:
        ctx.pace = 0.7 * ctx.pace + 0.3 * f.dt
    f.pace, f.key = ctx.pace, key
    ctx.n += 1
    ctx.last = now
    return f
