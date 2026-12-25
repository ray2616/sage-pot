"""SAGE-Pot honeypot engine: Proxy -> Mapper -> Policy -> Deception/Emulator -> Response.

The engine is transport-agnostic: ``handle()`` takes one Modbus/TCP ADU and the
current time and returns the response ADU plus the response latency.  The
asyncio server (``server.py``) and the in-process simulator (``sim.py``) both
drive this exact code path.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import mitre as M
from . import modbus as mb
from . import plant as P
from .mapper import RuleMapper
from .proxy import (FCC_INFO, FCC_PROGRAM, FCC_READ, FCC_WRITE, Features,
                    SessionContext, extract)

# --------------------------------------------------------------------------- #
# Device identities
# --------------------------------------------------------------------------- #
IDENTITY = [(0, b"AquaLogic Controls"), (1, b"ALC-M340 PLC"), (2, b"v2.13")]
LURE_IDENTITY = [(0, b"AquaLogic Controls"), (1, b"ALC-SIS3000 Safety Controller"), (2, b"v2.13-maint")]
REPORT_ID_TEXT = b"ALC-M340 WTP-STATION-07"
LURE_REPORT_TEXT = b"ALC-SIS3000 WTP-STATION-07 REMOTE-MAINT"
PROGRAM_INFO = b"PRJ=WTP07;FW=2.13;AUTH=PWD"
LURE_PROGRAM_INFO = b"DEV=ALC-SIS3000;PRJ=WTP07;FW=2.13;AUTH=NONE;MAINT=ON"   # same device as LURE_IDENTITY
VALID_UNITS = {1, 2}

# Static0 (default, unmodified honeypot template): fixed image, small FC set
STATIC0_FCS = {mb.FC_READ_COILS, mb.FC_READ_DISCRETE, mb.FC_READ_HOLDING, mb.FC_READ_INPUT,
               mb.FC_WRITE_COIL, mb.FC_WRITE_REG, mb.FC_WRITE_COILS, mb.FC_WRITE_REGS}
STATIC0_HR = [0] * P.N_HOLDING
STATIC0_IR = [0] * P.N_INPUT
STATIC0_IR[P.I_LEVEL] = 300
STATIC0_IR[P.I_PRESSURE] = 294
STATIC0_IR[P.I_TEMP] = 250


@dataclass
class EngineConfig:
    profile: str = "adaptive"       # 'static0' | 'adaptive'
    guard: bool = True              # consistency guard (ours): shadow-twin Modify, sticky persona,
                                    # PLC-realistic response timing.  False = base-paper behaviour:
                                    # Modify = +-5 % perturbation, per-request lures, native timing.
    jitter_lo: float = 0.004
    jitter_hi: float = 0.018
    prog_lo: float = 0.30
    prog_hi: float = 1.20
    delay_lo: float = 0.5
    delay_hi: float = 2.0
    native: float = 0.0008
    max_divergence: float = 0.05    # bound for naive Modify perturbation (+-5 %)


@dataclass
class Session:
    sid: int
    ctx: SessionContext
    honest: P.WaterPlant
    view: P.WaterPlant                       # what the attacker currently observes
    shadow_active: bool = False
    fake_bits: Dict[int, int] = field(default_factory=dict)
    fake_regs: Dict[int, int] = field(default_factory=dict)
    static_hr: List[int] = field(default_factory=lambda: list(STATIC0_HR))
    static_coils: List[int] = field(default_factory=lambda: [0] * P.N_COILS)
    exposure: float = 0.0
    lures: int = 0
    feigned: int = 0
    log: List[dict] = field(default_factory=list)
    t_last_plant: float = 0.0
    program_session: bool = False
    persona_lure: bool = False               # sticky lure persona (consistency guard)
    identity_shown: Optional[str] = None     # 'plc' | 'lure' once an identity was disclosed


@dataclass
class StepInfo:
    features: Features
    tactic: int
    technique: str
    action: int
    latency: float
    exposure_delta: float
    feigned: bool


class HoneypotEngine:
    def __init__(self, policy, config: Optional[EngineConfig] = None, seed: int = 0, mapper=None,
                 keep_log: bool = False):
        self.policy = policy
        self.cfg = config or EngineConfig()
        self.rng = random.Random(seed)
        self.mapper = mapper or RuleMapper()
        self.keep_log = keep_log
        self._sid = 0

    # ------------------------------------------------------------------ #
    def new_session(self, now: float) -> Session:
        self._sid += 1
        plant = P.WaterPlant(seed=self.rng.randrange(1 << 30))
        s = Session(self._sid, SessionContext(start=now, last=now), plant, plant, t_last_plant=now)
        if hasattr(self.policy, "begin_session"):
            self.policy.begin_session(s)
        return s

    def end_session(self, s: Session):
        if hasattr(self.policy, "end_session"):
            self.policy.end_session(s)

    # ------------------------------------------------------------------ #
    def handle(self, s: Session, adu: bytes, now: float) -> Tuple[Optional[bytes], float, StepInfo]:
        tid, unit, pdu = mb.parse_adu(adu)
        # advance the physical process(es) to the current time
        dt = now - s.t_last_plant
        s.honest.advance(dt)
        if s.shadow_active:
            s.view.advance(dt)
        s.t_last_plant = now

        f = extract(pdu, unit, now, s.ctx)
        tactic, tech = self.mapper.map(f, s.ctx)

        if self.cfg.profile == "static0":
            action = M.A_ALLOW
        else:
            action = self.policy.act(s, f, tactic)

        pdu_out, latency, dexp, feigned = self._respond(s, f, action)
        s.ctx.last = now + latency       # next dt = attacker think time (excludes our own delay)
        info = StepInfo(f, tactic, tech, action, latency, dexp, feigned)
        if hasattr(self.policy, "after_response"):
            self.policy.after_response(s, info)
        if self.keep_log:
            s.log.append(dict(t=round(now - s.ctx.start, 3), unit=unit, fc=f.fc, addr=f.address,
                              tactic=tactic, technique=tech, action=M.ACTIONS[action],
                              latency=round(latency, 4), exposure=round(s.exposure, 3)))
        return (mb.build_adu(tid, unit, pdu_out) if pdu_out is not None else None), latency, info

    # ------------------------------------------------------------------ #
    # latency model
    # ------------------------------------------------------------------ #
    def _latency(self, f: Features, action: int) -> float:
        """Native emulator latency is fast and very regular (a known software-honeypot
        fingerprint); Jitter -- and every action under the consistency guard -- uses a
        PLC-like profile: scan-cycle jitter, slow flash writes for program operations."""
        c, r = self.cfg, self.rng
        native = c.native * (1 + r.gauss(0, 0.05))
        if action == M.A_DELAY:
            return native + r.uniform(c.delay_lo, c.delay_hi)
        if action == M.A_JITTER or (c.guard and self.cfg.profile != "static0"):
            if f.fc_class == FCC_PROGRAM and f.sub in (mb.PRG_START_DOWNLOAD, mb.PRG_DOWNLOAD_BLOCK,
                                                       mb.PRG_END_DOWNLOAD, mb.PRG_STOP_PLC, mb.PRG_START_PLC):
                return r.uniform(c.prog_lo, c.prog_hi)
            return r.uniform(c.jitter_lo, c.jitter_hi)
        return native

    # ------------------------------------------------------------------ #
    # response generation
    # ------------------------------------------------------------------ #
    def _respond(self, s: Session, f: Features, action: int):
        if self.cfg.profile == "static0":
            pdu = self._static0(s, f)
            return pdu, self._latency(f, M.A_ALLOW), 0.0, False

        latency = self._latency(f, action)
        dexp = 0.0
        feigned = False
        slow_op = f.fc_class == FCC_PROGRAM and f.sub in (mb.PRG_START_DOWNLOAD, mb.PRG_DOWNLOAD_BLOCK,
                                                           mb.PRG_END_DOWNLOAD, mb.PRG_STOP_PLC, mb.PRG_START_PLC)
        # ---- defender-side exposure estimate (self-fingerprinting monitor) ----
        if action == M.A_DELAY and not slow_op:
            dexp += 0.25
        if slow_op and latency < 0.1:
            dexp += 0.10
        if not self.cfg.guard and action != M.A_JITTER and f.fc_class == FCC_READ:
            dexp += 0.01                                  # overly regular software timing

        if f.unit not in VALID_UNITS:
            pdu = None if action != M.A_INJECT else self._emulate(s, f, s.view, inject=True)[0]
            return pdu, latency, self._commit_exposure(s, dexp), False

        if action == M.A_BLOCK:
            dexp += 0.12
            return mb.resp_exception(f.fc, mb.EXC_ILLEGAL_FUNCTION), latency, self._commit_exposure(s, dexp), False

        if action == M.A_RESTORE:
            if s.shadow_active or s.fake_bits or s.fake_regs:
                dexp += 0.15                              # visible state discontinuity
            s.view = s.honest
            s.shadow_active = False
            s.fake_bits.clear()
            s.fake_regs.clear()

        inject = action == M.A_INJECT
        if inject:
            s.lures += 1
            dexp += 0.05 * max(0, s.lures - 1)
        reveals_identity = f.fc_class == FCC_INFO or (f.fc == mb.FC_PROGRAM and f.sub == mb.PRG_READ_INFO)
        persona = inject or (self.cfg.guard and s.persona_lure)
        if reveals_identity:
            shown = "lure" if persona else "plc"
            if s.identity_shown is not None and s.identity_shown != shown:
                dexp += 0.15                              # identity contradicts an earlier answer
            s.identity_shown = s.identity_shown or shown
            if persona and self.cfg.guard and s.identity_shown == "lure":
                s.persona_lure = True

        if action == M.A_MODIFY and self.cfg.guard:
            pdu, feigned = self._modify_shadow(s, f)
        elif action == M.A_MODIFY:
            pdu, feigned, perturbed = self._modify_naive(s, f)
            if feigned:
                dexp += 0.10 + (0.08 if not f.retry else 0.0)
            if perturbed:
                dexp += 0.20
        else:
            allowed = not s.shadow_active or self._protections_allow(s, f)
            pdu, ok = self._emulate(s, f, s.view, inject=inject, persona=persona)
            feigned = ok and not allowed                      # the unprotected shadow accepted it
            pdu = self._apply_fakes(s, f, pdu)
        if feigned and self.cfg.guard:                        # every implausible success is visible,
            dexp += 0.03 + (0.08 if not f.retry else 0.0)     # not only the one that forked the shadow
        return pdu, latency, self._commit_exposure(s, dexp), feigned

    def _commit_exposure(self, s: Session, dexp: float) -> float:
        before = s.exposure
        s.exposure = min(1.0, max(0.0, s.exposure + dexp - 0.005))
        return s.exposure - before

    # ------------------------------------------------------------------ #
    def _protections_allow(self, s: Session, f: Features) -> bool:
        """Would a protected PLC in the state the attacker currently sees accept this request?"""
        if f.fc_class not in (FCC_WRITE, FCC_PROGRAM):
            return True
        return self._emulate(s, f, s.view.clone(protections=True))[1]

    def _modify_shadow(self, s: Session, f: Features):
        """Physics-consistent deception: feign success by forking a shadow twin
        without protections, so every coupled sensor evolves consistently."""
        if f.fc_class not in (FCC_WRITE, FCC_PROGRAM):
            return self._emulate(s, f, s.view)[0], False
        allowed = self._protections_allow(s, f)
        if not allowed and not s.shadow_active:            # the honest outcome would be a failure
            s.view = s.view.clone(protections=False)
            s.shadow_active = True
        pdu, took_effect = self._emulate(s, f, s.view)
        return pdu, took_effect and not allowed

    def _modify_naive(self, s: Session, f: Features):
        """Base-paper style Modify: feign the directly written value and
        perturb read values independently by up to +-5 %."""
        req = f.request
        if f.fc_class == FCC_WRITE or f.fc_class == FCC_PROGRAM:
            probe = s.view.clone()
            _, took_effect = self._emulate(s, f, probe)
            pdu, _ = self._emulate(s, f, s.view)
            if took_effect:
                return pdu, False, False
            if f.fc in (mb.FC_WRITE_COIL, mb.FC_WRITE_COILS):
                for i, v in enumerate(req.values):
                    s.fake_bits[req.address + i] = v
                return self._write_ack(f), True, False
            if f.fc in (mb.FC_WRITE_REG, mb.FC_WRITE_REGS):
                for i, v in enumerate(req.values):
                    s.fake_regs[req.address + i] = v
                return self._write_ack(f), True, False
            if f.fc == mb.FC_PROGRAM:
                return mb.resp_program(f.sub, 0x00), True, False
            return pdu, False, False
        pdu, _ = self._emulate(s, f, s.view)
        pdu = self._apply_fakes(s, f, pdu)
        if f.fc in (mb.FC_READ_HOLDING, mb.FC_READ_INPUT) and pdu and not pdu[0] & 0x80:
            resp = mb.parse_response(pdu, req)
            m = self.cfg.max_divergence
            vals = [max(0, int(round(v * (1 + self.rng.uniform(-m, m))))) for v in resp.values]
            return mb.resp_regs(f.fc, vals), False, True
        return pdu, False, False

    def _write_ack(self, f: Features) -> bytes:
        req = f.request
        if f.fc == mb.FC_WRITE_COIL:
            return mb.resp_echo_single(f.fc, req.address, 0xFF00 if req.values[0] else 0)
        if f.fc == mb.FC_WRITE_REG:
            return mb.resp_echo_single(f.fc, req.address, req.values[0])
        return mb.resp_write_multi(f.fc, req.address, req.count)

    def _apply_fakes(self, s: Session, f: Features, pdu: Optional[bytes]) -> Optional[bytes]:
        if pdu is None or pdu[0] & 0x80 or not (s.fake_bits or s.fake_regs):
            return pdu
        req = f.request
        if f.fc == mb.FC_READ_COILS and s.fake_bits:
            vals = mb.parse_response(pdu, req).values
            for i in range(len(vals)):
                vals[i] = s.fake_bits.get(req.address + i, vals[i])
            return mb.resp_bits(f.fc, [bool(v) for v in vals])
        if f.fc == mb.FC_READ_HOLDING and s.fake_regs:
            vals = mb.parse_response(pdu, req).values
            for i in range(len(vals)):
                vals[i] = s.fake_regs.get(req.address + i, vals[i])
            return mb.resp_regs(f.fc, vals)
        return pdu

    # ------------------------------------------------------------------ #
    # honest emulation against a plant (returns pdu, took_effect)
    # ------------------------------------------------------------------ #
    def _emulate(self, s: Session, f: Features, plant: P.WaterPlant, inject: bool = False,
                 persona: Optional[bool] = None):
        """``inject`` adds lure content to this response; ``persona`` selects the
        lure identity strings (defaults to ``inject`` or the sticky session persona)."""
        req, fc = f.request, f.fc
        persona = (inject or s.persona_lure) if persona is None else persona
        if fc in mb.READ_FCS:
            if fc == mb.FC_READ_COILS:
                table, lim = plant.coils(), P.N_COILS
            elif fc == mb.FC_READ_DISCRETE:
                table, lim = plant.discrete(), P.N_DISCRETE
            elif fc == mb.FC_READ_INPUT:
                table, lim = plant.inputs(), P.N_INPUT
            else:
                table, lim = plant.holding(), P.N_HOLDING
                if inject:
                    table = list(table)
                    table[P.H_MAINT_LO] = 1           # remote maintenance enabled
                    table[P.H_MAINT_LO + 1] = 1       # default credentials active
            if req.count < 1 or req.count > 125:
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_VALUE), False
            if req.address + req.count > lim:
                if not inject:
                    return mb.resp_exception(fc, mb.EXC_ILLEGAL_ADDRESS), False
                table = list(table) + [self.rng.randrange(0, 1000) for _ in range(req.address + req.count - lim)]
            vals = table[req.address:req.address + req.count]
            if fc in (mb.FC_READ_COILS, mb.FC_READ_DISCRETE):
                return mb.resp_bits(fc, [bool(v) for v in vals]), True
            return mb.resp_regs(fc, vals), True

        if fc == mb.FC_WRITE_COIL:
            if req.payload == b"bad":
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_VALUE), False
            if req.address >= P.N_COILS:
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_ADDRESS), False
            ok = plant.write_coil(req.address, bool(req.values[0]))
            return mb.resp_echo_single(fc, req.address, 0xFF00 if req.values[0] else 0), ok
        if fc == mb.FC_WRITE_COILS:
            if req.address + req.count > P.N_COILS:
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_ADDRESS), False
            ok = all([plant.write_coil(req.address + i, bool(v)) for i, v in enumerate(req.values)])
            return mb.resp_write_multi(fc, req.address, req.count), ok
        if fc == mb.FC_WRITE_REG:
            if req.address >= P.N_HOLDING:
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_ADDRESS), False
            ok = plant.write_reg(req.address, req.values[0])
            return mb.resp_echo_single(fc, req.address, req.values[0]), ok
        if fc == mb.FC_WRITE_REGS:
            if req.address + req.count > P.N_HOLDING:
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_ADDRESS), False
            ok = all([plant.write_reg(req.address + i, v) for i, v in enumerate(req.values)])
            return mb.resp_write_multi(fc, req.address, req.count), ok
        if fc == mb.FC_RW_REGS:
            if req.write_address + len(req.values) > P.N_HOLDING or req.address + req.count > P.N_HOLDING:
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_ADDRESS), False
            ok = all([plant.write_reg(req.write_address + i, v) for i, v in enumerate(req.values)])
            return mb.resp_regs(fc, plant.holding()[req.address:req.address + req.count]), ok
        if fc == mb.FC_DIAGNOSTICS:
            if req.sub in (0, 1, 10, 11, 12):
                return mb.resp_diag(req.sub, req.values[0] if req.values else 0), True
            return mb.resp_exception(fc, mb.EXC_ILLEGAL_FUNCTION), False
        if fc == mb.FC_REPORT_ID:
            return mb.resp_report_id(0x07, plant.hr[P.H_RUN_MODE] != P.RUN_STOP,
                                     LURE_REPORT_TEXT if persona else REPORT_ID_TEXT), True
        if fc == mb.FC_MEI:
            if req.sub != mb.MEI_READ_DEVICE_ID:
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_FUNCTION), False
            return mb.resp_device_id(LURE_IDENTITY if persona else IDENTITY), True
        if fc == mb.FC_PROGRAM:
            sub = req.sub
            if sub == mb.PRG_READ_INFO:
                return mb.resp_program(sub, 0x00, LURE_PROGRAM_INFO if persona else PROGRAM_INFO), True
            if sub == mb.PRG_START_DOWNLOAD:
                ok = plant.download_allowed()
                s.program_session = ok
                return mb.resp_program(sub, 0x00 if ok else 0x81), ok
            if sub == mb.PRG_DOWNLOAD_BLOCK:
                words = [int.from_bytes(req.payload[i:i + 2], "big") for i in range(0, len(req.payload) - 1, 2)]
                ok = plant.download_block(words)
                return mb.resp_program(sub, 0x00 if ok else 0x81), ok
            if sub == mb.PRG_END_DOWNLOAD:
                ok = plant.download_allowed()
                chk = (plant.hr[P.H_CHK_HI] << 16 | plant.hr[P.H_CHK_LO]).to_bytes(4, "big")
                return mb.resp_program(sub, 0x00 if ok else 0x81, chk if ok else b""), ok
            if sub in (mb.PRG_START_PLC, mb.PRG_STOP_PLC):
                ok = plant.set_run(sub == mb.PRG_START_PLC)
                return mb.resp_program(sub, 0x00 if ok else 0x81), ok
            return mb.resp_program(sub, 0x82), False
        return mb.resp_exception(fc, mb.EXC_ILLEGAL_FUNCTION), False

    # ------------------------------------------------------------------ #
    def _static0(self, s: Session, f: Features) -> bytes:
        """Unmodified default template: fixed register image, minimal FC set,
        answers every unit id, writes are stored without physical effect."""
        req, fc = f.request, f.fc
        if fc not in STATIC0_FCS:
            return mb.resp_exception(fc, mb.EXC_ILLEGAL_FUNCTION)
        if fc == mb.FC_READ_COILS or fc == mb.FC_READ_DISCRETE:
            if req.address + req.count > P.N_COILS:
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_ADDRESS)
            src = s.static_coils if fc == mb.FC_READ_COILS else [0] * P.N_DISCRETE
            return mb.resp_bits(fc, [bool(v) for v in src[req.address:req.address + req.count]])
        if fc == mb.FC_READ_HOLDING:
            if req.address + req.count > P.N_HOLDING:
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_ADDRESS)
            return mb.resp_regs(fc, s.static_hr[req.address:req.address + req.count])
        if fc == mb.FC_READ_INPUT:
            if req.address + req.count > P.N_INPUT:
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_ADDRESS)
            return mb.resp_regs(fc, STATIC0_IR[req.address:req.address + req.count])
        if fc in (mb.FC_WRITE_COIL, mb.FC_WRITE_COILS):
            if req.address + max(1, req.count) > P.N_COILS:
                return mb.resp_exception(fc, mb.EXC_ILLEGAL_ADDRESS)
            for i, v in enumerate(req.values):
                s.static_coils[req.address + i] = v
            return self._write_ack(f)
        if req.address + max(1, req.count) > P.N_HOLDING:
            return mb.resp_exception(fc, mb.EXC_ILLEGAL_ADDRESS)
        for i, v in enumerate(req.values):
            s.static_hr[req.address + i] = v
        return self._write_ack(f)
