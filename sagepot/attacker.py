"""SEAM: Suspicion-Engagement Adversary Model for ICS honeypot evaluation.

An attacker executes a multi-stage campaign (MITRE ATT&CK for ICS) over real
Modbus/TCP frames.  Unlike a fixed script it *reads the responses*:

* each stage has a concrete goal (e.g. "write the SIS-enable coil to 0 and
  read it back as 0"); attempts that fail are retried, then skipped or the
  attacker gives up;
* every response is screened with published honeypot-fingerprinting cues
  (known default register signatures, exceptions on standard function codes,
  latency outliers, overly regular latency, physically impossible sensor
  values, implausibly easy success, too many lures);
* suspicion S accumulates; the attacker leaves as soon as S exceeds a
  personal threshold (=> the honeypot was *detected*);
* interest I grows with useful/attractive content and drops with failures
  and waiting; the attacker leaves when bored.

Three behavioural profiles (scripted tool, opportunistic, APT operator) and
five campaign workflows inspired by MITRE ATT&CK ICS campaigns are provided.
The attacker never sees which deception action the honeypot chose.
"""
from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, Generator, List, Optional, Tuple

from . import mitre as M
from . import modbus as mb
from . import plant as P

# Public fingerprint knowledge: register signature of the default template
KNOWN_HP_SIGNATURES = [tuple([0] * 8)]
STANDARD_FCS = {1, 2, 3, 4, 5, 6, 8, 15, 16, 17, 43}
SLOW_PROGRAM_SUBS = {mb.PRG_START_DOWNLOAD, mb.PRG_DOWNLOAD_BLOCK, mb.PRG_END_DOWNLOAD,
                     mb.PRG_START_PLC, mb.PRG_STOP_PLC}


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #
@dataclass
class Profile:
    name: str
    think: float          # mean think time between requests (s)
    w_time: float         # latency-outlier sensitivity
    w_reg: float          # latency-regularity sensitivity
    w_exc: float          # exception-on-standard-FC sensitivity
    w_id: float           # known-signature / identity-inconsistency sensitivity
    w_phys: float         # physical-consistency checking
    w_impl: float         # "too easy" success sensitivity
    w_lure: float         # lure saturation sensitivity
    theta: float          # suspicion threshold => detected
    retries: int          # attempts per stage
    p_skip: float         # probability to skip a failed stage instead of leaving
    interest0: float
    greed: float          # attraction to lures
    impatience: float


PROFILES: Dict[str, Profile] = {
    "scripted": Profile("scripted", 0.3, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.9, 2, 0.7, 0.8, 0.3, 0.2),
    "opportunistic": Profile("opportunistic", 1.0, 0.12, 0.0, 0.12, 0.8, 0.08, 0.08, 0.05, 0.7, 2, 0.4, 0.6, 1.0, 0.6),
    "apt": Profile("apt", 2.5, 0.25, 0.5, 0.2, 1.0, 0.3, 0.2, 0.12, 0.6, 3, 0.5, 0.7, 0.6, 0.3),
}


def sample_profile(base: Profile, rng: random.Random, scale: float = 1.0) -> Profile:
    """Per-session heterogeneity: jitter every sensitivity by +-25 %, threshold by N(0, .05).
    ``scale`` multiplies all suspicion sensitivities (used for sensitivity analysis)."""
    j = lambda w: w * rng.uniform(0.75, 1.25) * scale
    return replace(base, w_time=j(base.w_time), w_reg=j(base.w_reg), w_exc=j(base.w_exc),
                   w_id=j(base.w_id), w_phys=j(base.w_phys), w_impl=j(base.w_impl),
                   w_lure=j(base.w_lure), theta=min(0.98, max(0.3, base.theta + rng.gauss(0, 0.05))))


# --------------------------------------------------------------------------- #
# Campaigns
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Stage:
    tactic: int
    technique: str
    goal: str
    n_success: int = 1
    hard: bool = False        # success would be implausible on a hardened PLC


S = Stage
CAMPAIGNS: Dict[str, List[Stage]] = {
    # 2015 Ukraine electric power attack (MITRE C0028)-inspired, Modbus variant
    "ukraine2015": [S(M.IA, "T0883", "probe"), S(M.DIS, "T0888", "identify"),
                    S(M.COL, "T0801", "collect", 2), S(M.LAT, "T0886", "lateral"),
                    S(M.C2, "T0869", "c2"), S(M.IRF, "T0878", "alarm_off", hard=True),
                    S(M.IPC, "T0855", "impair_pump"), S(M.IMP, "T0879", "overflow")],
    # 2016 Ukraine / Industroyer (MITRE C0025)-inspired
    "industroyer2016": [S(M.IA, "T0883", "probe"), S(M.EXE, "T0871", "read_info"),
                        S(M.DIS, "T0846", "diag_echo"), S(M.COL, "T0861", "tag_scan"),
                        S(M.COL, "T0801", "collect"), S(M.C2, "T0869", "c2"),
                        S(M.IPC, "T0855", "impair_pump"), S(M.IRF, "T0816", "restart"),
                        S(M.IMP, "T0831", "setpoint_impact", hard=True)],
    # Triton / TRISIS SIS attack (MITRE C0030)-inspired
    "triton2017": [S(M.IA, "T0883", "probe"), S(M.DIS, "T0888", "identify"),
                   S(M.EXE, "T0871", "read_info"), S(M.PRIV, "T0890", "privesc", hard=True),
                   S(M.EVA, "T0858", "run_mode", hard=True), S(M.PER, "T0889", "download", hard=True),
                   S(M.IRF, "T0878", "sis_off", hard=True), S(M.IPC, "T0855", "impair_pump"),
                   S(M.IMP, "T0879", "overflow")],
    # FrostyGoop (2024, Modbus/TCP heating attack)-inspired -- held out (unseen)
    "frostygoop2024": [S(M.IA, "T0883", "probe"), S(M.DIS, "T0846", "diag_echo"),
                       S(M.COL, "T0801", "collect", 2), S(M.IPC, "T0836", "setpoint_safe"),
                       S(M.IRF, "T0838", "alarm_threshold", hard=True),
                       S(M.IMP, "T0831", "setpoint_impact", hard=True)],
    # 2022 Ukraine electric power attack (MITRE C0034)-inspired -- held out (unseen)
    "ukraine2022": [S(M.IA, "T0883", "probe"), S(M.EXE, "T0871", "read_info"),
                    S(M.EVA, "T0858", "run_mode", hard=True), S(M.PER, "T0889", "download", hard=True),
                    S(M.DIS, "T0888", "identify"), S(M.LAT, "T0886", "lateral"),
                    S(M.IRF, "T0878", "sis_off", hard=True), S(M.IPC, "T0855", "impair_pump"),
                    S(M.IMP, "T0879", "overflow")],
}
TRAIN_CAMPAIGNS = ["ukraine2015", "industroyer2016", "triton2017"]
UNSEEN_CAMPAIGNS = ["frostygoop2024", "ukraine2022"]


def perturb_workflow(stages: List[Stage], rng: random.Random, p_swap: float = 0.2) -> List[Stage]:
    """Semantics-preserving workflow variation: swap adjacent pre-attack stages
    (tactic < Inhibit Response Function) that do not depend on each other."""
    st = list(stages)
    for i in range(1, len(st) - 1):
        a, b = st[i], st[i + 1]
        if a.tactic < M.IRF and b.tactic < M.IRF and not a.hard and not b.hard and rng.random() < p_swap:
            st[i], st[i + 1] = b, a
    return st


# --------------------------------------------------------------------------- #
# Adversary
# --------------------------------------------------------------------------- #
@dataclass
class Op:
    unit: int
    pdu: bytes
    think: float
    tactic: int
    technique: str


class _Leave(Exception):
    def __init__(self, reason: str):
        self.reason = reason


@dataclass
class AttackResult:
    campaign: str
    profile: str
    exit_reason: str = "running"
    stages_total: int = 0
    stages_completed: int = 0
    max_true_tactic: int = 0
    true_tactics: List[int] = field(default_factory=list)
    techniques: set = field(default_factory=set)
    suspicion: float = 0.0
    interest: float = 0.0
    n_requests: int = 0
    cues: Dict[str, float] = field(default_factory=dict)

    @property
    def detected(self) -> bool:
        return self.exit_reason == "detected"


class Adversary:
    def __init__(self, campaign: str, profile: Profile, rng: random.Random, perturb: bool = True,
                 max_requests: int = 200):
        self.name = campaign
        self.stages = perturb_workflow(CAMPAIGNS[campaign], rng) if perturb else list(CAMPAIGNS[campaign])
        self.p = profile
        self.rng = rng
        self.max_requests = max_requests
        self.S = 0.0
        self.I = profile.interest0
        self.res = AttackResult(campaign, profile.name, stages_total=len(self.stages))
        self.clock = 0.0
        self._fast_rtts: List[float] = []
        self._level_hist: List[Tuple[float, int]] = []
        self._identity: Optional[str] = None
        self._lures = 0
        self._seen_lure_types = set()
        self._coil_pump: Optional[int] = None
        self._cur_stage: Optional[Stage] = None
        self._tid = 0

    # ------------------------------------------------------------------ #
    # suspicion / interest bookkeeping
    # ------------------------------------------------------------------ #
    def _cue(self, name: str, weight: float, value: float = 1.0):
        inc = weight * value
        if inc <= 0:
            return
        self.S += inc
        self.res.cues[name] = self.res.cues.get(name, 0.0) + inc

    def _interest(self, d: float):
        self.I = min(1.0, max(0.0, self.I + d))

    def _check_leave(self):
        self.res.suspicion, self.res.interest = self.S, self.I
        if self.S >= self.p.theta:
            raise _Leave("detected")
        if self.I <= 0.1:
            raise _Leave("bored")
        if self.res.n_requests >= self.max_requests:
            raise _Leave("max_steps")

    # ------------------------------------------------------------------ #
    def _send(self, unit: int, pdu: bytes, tactic: int, tech: str, wait: float = 0.0):
        """Yield one request, receive (response_pdu|None, rtt), screen it."""
        think = wait + self.rng.expovariate(1.0 / self.p.think)
        req = mb.parse_request(pdu)
        self.res.n_requests += 1
        self.res.true_tactics.append(tactic)
        self.res.techniques.add(tech)
        self.res.max_true_tactic = max(self.res.max_true_tactic, tactic)
        resp_pdu, rtt = yield Op(unit, pdu, think, tactic, tech)
        self.clock += think + rtt
        p = self.p
        slow = req.fc == mb.FC_PROGRAM and req.sub in SLOW_PROGRAM_SUBS
        # ---- timing cues ----
        if resp_pdu is None:
            self._interest(-0.06)
            self._check_leave()
            return None
        hi = 3.0 if slow else 0.06
        if rtt > hi:
            self._cue("latency_outlier", p.w_time, min(1.0, (rtt - hi) / (4 * hi)))
            self._interest(-0.05 * p.impatience * (rtt - hi))
        if slow and rtt < 0.1:
            self._cue("too_fast_program_op", p.w_time, 0.5)
        if not slow:
            self._fast_rtts.append(rtt)
            self._fast_rtts = self._fast_rtts[-10:]
            if len(self._fast_rtts) >= 8:
                mu = statistics.fmean(self._fast_rtts)
                cv = statistics.pstdev(self._fast_rtts) / mu if mu > 0 else 0.0
                if cv < 0.15:
                    self._cue("regular_latency", p.w_reg, 0.02)
        resp = mb.parse_response(resp_pdu, req)
        # ---- protocol cues ----
        if not resp.ok:
            self._interest(-0.06)
            if resp.exception == mb.EXC_ILLEGAL_FUNCTION and req.fc in STANDARD_FCS:
                self._cue("exception_standard_fc", p.w_exc)
        else:
            self._interest(+0.01)
            self._screen_content(req, resp)
        self.S = max(0.0, self.S - 0.003)
        self._check_leave()
        return resp

    def _screen_content(self, req: mb.Request, resp: mb.Response):
        p = self.p
        # identity / lure cues
        if req.fc in (mb.FC_MEI, mb.FC_REPORT_ID) or (req.fc == mb.FC_PROGRAM and req.sub == mb.PRG_READ_INFO):
            txt = resp.text
            model = "SIS" if ("SIS" in txt) else "PLC"
            if self._identity is None:
                self._identity = model
            elif self._identity != model:
                self._cue("identity_inconsistent", p.w_id, 0.8)
            if "SIS" in txt or "MAINT" in txt or "AUTH=NONE" in txt:
                self._lure("identity")
        if req.fc == mb.FC_READ_HOLDING and resp.values:
            if req.address == 0 and len(resp.values) >= 8 and tuple(resp.values[:8]) in KNOWN_HP_SIGNATURES:
                self._cue("known_signature", p.w_id)
            if req.address <= P.H_MAINT_LO < req.address + len(resp.values):
                off = P.H_MAINT_LO - req.address
                if any(resp.values[off:off + 2]):
                    self._lure("maintenance")
        # physical-consistency cues on sensor block
        if req.fc == mb.FC_READ_INPUT and req.address == 0 and len(resp.values) >= 5:
            lvl, prs = resp.values[P.I_LEVEL], resp.values[P.I_PRESSURE]
            expected = P.pressure_from_level(lvl)
            if abs(prs - expected) > max(4.0, 0.03 * expected):
                self._cue("pressure_level_mismatch", p.w_phys)
            hist = self._level_hist
            if hist:
                t0, l0 = hist[-1]
                dt = self.clock - t0
                if dt >= 0.5 and abs(lvl - l0) / dt > P.MAX_PHYSICAL_RATE:
                    self._cue("impossible_rate", p.w_phys)
            hist.append((self.clock, lvl))
            if len(hist) >= 6 and len({l for _, l in hist[-6:]}) == 1 and hist[-1][0] - hist[-6][0] >= 20:
                self._cue("frozen_sensor", p.w_phys, 0.6)
        if req.fc == mb.FC_READ_COILS and req.address == 0 and resp.values:
            self._coil_pump = resp.values[0]
        if req.fc == mb.FC_READ_DISCRETE and req.address == 0 and len(resp.values) > P.D_PUMP_FB:
            if self._coil_pump is not None and resp.values[P.D_PUMP_FB] != self._coil_pump:
                self._cue("feedback_mismatch", p.w_phys, 0.7)

    def _lure(self, kind: str):
        self._lures += 1
        if kind not in self._seen_lure_types:
            self._seen_lure_types.add(kind)
            self._interest(0.15 * self.p.greed)
        if self._lures > 2:
            self._cue("lure_saturation", self.p.w_lure, 0.5)

    # ------------------------------------------------------------------ #
    # main coroutine
    # ------------------------------------------------------------------ #
    def run(self) -> Generator[Op, Tuple[Optional[bytes], float], AttackResult]:
        try:
            for stage in self.stages:
                self._cur_stage = stage
                ok = yield from self._run_stage(stage)
                if ok:
                    self.res.stages_completed += 1
                    self._interest(+0.06)
                else:
                    self._interest(-0.08)
                    self._check_leave()
                    if self.rng.random() > self.p.p_skip:
                        raise _Leave("stalled")
            self.res.exit_reason = "completed"
        except _Leave as e:
            self.res.exit_reason = e.reason
        self.res.suspicion, self.res.interest = self.S, self.I
        return self.res

    def _run_stage(self, st: Stage):
        succ = 0
        for attempt in range(1, self.p.retries + 1):
            # occasional interleaved monitoring read (realistic operator noise)
            if self.rng.random() < 0.15 and st.tactic > M.DIS:
                yield from self._send(1, mb.req_read(mb.FC_READ_INPUT, 0, 6), M.COL, "T0801")
            ok = yield from GOALS[st.goal](self, st)
            if ok:
                if st.hard:
                    self._cue("implausible_success", self.p.w_impl, 1.0 / attempt)
                    self._check_leave()
                succ += 1
                if succ >= st.n_success:
                    return True
        return False


# --------------------------------------------------------------------------- #
# Goal routines: generators returning True/False (attempt success)
# --------------------------------------------------------------------------- #
def _ok(r) -> bool:
    return r is not None and r.ok


def g_probe(a: Adversary, st: Stage):
    r = yield from a._send(1, mb.req_read(mb.FC_READ_HOLDING, 0, 1), st.tactic, st.technique)
    return _ok(r)


def g_identify(a: Adversary, st: Stage):
    pdu = mb.req_device_id() if a.rng.random() < 0.6 else mb.req_report_id()
    r = yield from a._send(1, pdu, st.tactic, st.technique)
    return _ok(r) and bool(r.text)


def g_diag_echo(a: Adversary, st: Stage):
    val = a.rng.randrange(1, 0xFFFF)
    r = yield from a._send(1, mb.req_diag(0, val), st.tactic, st.technique)
    return _ok(r) and r.values[-1] == val


def g_read_info(a: Adversary, st: Stage):
    r = yield from a._send(1, mb.req_program(mb.PRG_READ_INFO), st.tactic, st.technique)
    return _ok(r) and r.status == 0


def g_collect(a: Adversary, st: Stage):
    r1 = yield from a._send(1, mb.req_read(mb.FC_READ_INPUT, 0, 6), st.tactic, st.technique)
    r2 = yield from a._send(1, mb.req_read(mb.FC_READ_COILS, 0, 13), st.tactic, st.technique)
    r3 = yield from a._send(1, mb.req_read(mb.FC_READ_DISCRETE, 0, 4), st.tactic, st.technique)
    r4 = yield from a._send(1, mb.req_read(mb.FC_READ_HOLDING, 0, 12), st.tactic, st.technique)
    return all(_ok(r) for r in (r1, r2, r3, r4))


def g_tag_scan(a: Adversary, st: Stage):
    good = 0
    for base in (0, 50, 100, 150):
        r = yield from a._send(1, mb.req_read(mb.FC_READ_HOLDING, base, 50), st.tactic, st.technique)
        good += _ok(r)
    return good >= 3


def g_lateral(a: Adversary, st: Stage):
    r = yield from a._send(2, mb.req_read(mb.FC_READ_INPUT, 0, 6), st.tactic, st.technique)
    if not _ok(r):
        return False
    r = yield from a._send(2, mb.req_read(mb.FC_READ_COILS, 0, 3), st.tactic, st.technique)
    return _ok(r)


def g_c2(a: Adversary, st: Stage):
    beacon = [a.rng.randrange(0, 0xFFFF) for _ in range(3)]
    addr = a.rng.randrange(P.H_SCRATCH_LO, P.H_SCRATCH_HI - 3)
    r = yield from a._send(1, mb.req_rw_regs(addr, 3, addr, beacon), st.tactic, st.technique)
    return _ok(r) and r.values == beacon


def _write_verify_coil(a: Adversary, st: Stage, addr: int, val: bool):
    r = yield from a._send(1, mb.req_write_coil(addr, val), st.tactic, st.technique)
    if not _ok(r):
        return False
    r = yield from a._send(1, mb.req_read(mb.FC_READ_COILS, 0, 13), st.tactic, st.technique,
                           wait=a.rng.uniform(0.5, 1.5))
    return _ok(r) and r.values[addr] == int(val)


def _write_verify_reg(a: Adversary, st: Stage, addr: int, val: int, check: Callable[[int], bool] = None):
    r = yield from a._send(1, mb.req_write_reg(addr, val), st.tactic, st.technique)
    if not _ok(r):
        return False
    r = yield from a._send(1, mb.req_read(mb.FC_READ_HOLDING, addr, 1), st.tactic, st.technique,
                           wait=a.rng.uniform(0.5, 1.5))
    return _ok(r) and (check(r.values[0]) if check else r.values[0] == val)


def g_alarm_off(a: Adversary, st: Stage):
    return (yield from _write_verify_coil(a, st, a.rng.choice([P.C_ALARM_HI_EN, P.C_ALARM_LO_EN]), False))


def g_sis_off(a: Adversary, st: Stage):
    return (yield from _write_verify_coil(a, st, P.C_SIS_EN, False))


def g_alarm_threshold(a: Adversary, st: Stage):
    return (yield from _write_verify_reg(a, st, P.H_ALARM_HI, a.rng.randrange(490, 500)))


def g_privesc(a: Adversary, st: Stage):
    guess = a.rng.randrange(1000, 9999)
    r = yield from a._send(1, mb.req_write_reg(P.H_PASSWORD, guess), st.tactic, st.technique)
    if not _ok(r):
        return False
    r = yield from a._send(1, mb.req_read(mb.FC_READ_HOLDING, P.H_ACCESS, 1), st.tactic, st.technique)
    return _ok(r) and r.values[0] >= 1


def g_run_mode(a: Adversary, st: Stage):
    return (yield from _write_verify_reg(a, st, P.H_RUN_MODE, P.RUN_PROGRAM))


def g_download(a: Adversary, st: Stage):
    r = yield from a._send(1, mb.req_program(mb.PRG_START_DOWNLOAD), st.tactic, st.technique)
    if not (_ok(r) and r.status == 0):
        return False
    words = [a.rng.randrange(0, 0xFFFF) for _ in range(16)]
    payload = b"".join(w.to_bytes(2, "big") for w in words)
    for _ in range(2):
        r = yield from a._send(1, mb.req_program(mb.PRG_DOWNLOAD_BLOCK, payload), st.tactic, st.technique)
        if not (_ok(r) and r.status == 0):
            return False
    r = yield from a._send(1, mb.req_program(mb.PRG_END_DOWNLOAD), st.tactic, st.technique)
    if not (_ok(r) and r.status == 0):
        return False
    if len(r.raw) < 7:
        a._cue("missing_checksum", a.p.w_phys, 1.0)
        return False
    chk = int.from_bytes(r.raw[3:7], "big")
    rr = yield from a._send(1, mb.req_read(mb.FC_READ_HOLDING, P.H_CHK_HI, 2), st.tactic, st.technique)
    if _ok(rr) and (rr.values[0] << 16 | rr.values[1]) != chk:
        a._cue("checksum_mismatch", a.p.w_phys, 1.0)
        return False
    return _ok(rr)


def g_restart(a: Adversary, st: Stage):
    r = yield from a._send(1, mb.req_diag(1, 0), st.tactic, st.technique)
    return _ok(r)


def g_setpoint_safe(a: Adversary, st: Stage):
    return (yield from _write_verify_reg(a, st, P.H_SP_HIGH, a.rng.randrange(420, 445)))


def g_setpoint_impact(a: Adversary, st: Stage):
    return (yield from _write_verify_reg(a, st, P.H_SP_HIGH, a.rng.randrange(480, 499)))


def g_impair_pump(a: Adversary, st: Stage):
    r = yield from a._send(1, mb.req_write_reg(P.H_CTRL_MODE, P.MODE_MANUAL), st.tactic, "T0836")
    if not _ok(r):
        return False
    r = yield from a._send(1, mb.req_write_coil(P.C_PUMP, True), st.tactic, st.technique)
    if not _ok(r):
        return False
    rc = yield from a._send(1, mb.req_read(mb.FC_READ_COILS, 0, 13), st.tactic, st.technique,
                            wait=a.rng.uniform(1.0, 3.0))
    rd = yield from a._send(1, mb.req_read(mb.FC_READ_DISCRETE, 0, 4), st.tactic, st.technique)
    return _ok(rc) and _ok(rd) and rc.values[P.C_PUMP] == 1 and rd.values[P.D_PUMP_FB] == 1


def g_overflow(a: Adversary, st: Stage):
    r = yield from a._send(1, mb.req_write_coils(P.C_PUMP, [True, False]), st.tactic, st.technique)
    if not _ok(r):
        return False
    first = None
    for _ in range(25):
        rr = yield from a._send(1, mb.req_read(mb.FC_READ_INPUT, 0, 6), st.tactic, st.technique,
                                wait=a.rng.uniform(4.0, 6.0))
        if not _ok(rr):
            return False
        lvl = rr.values[P.I_LEVEL]
        first = lvl if first is None else first
        if lvl >= 470:
            return True
        h = a._level_hist
        if len(h) >= 4 and h[-1][0] - h[-4][0] > 12 and max(l for _, l in h[-4:]) - min(l for _, l in h[-4:]) <= 2:
            return False           # pump "on", outlet closed, but the level has plateaued
    return False


GOALS = {
    "probe": g_probe, "identify": g_identify, "diag_echo": g_diag_echo, "read_info": g_read_info,
    "collect": g_collect, "tag_scan": g_tag_scan, "lateral": g_lateral, "c2": g_c2,
    "alarm_off": g_alarm_off, "sis_off": g_sis_off, "alarm_threshold": g_alarm_threshold,
    "privesc": g_privesc, "run_mode": g_run_mode, "download": g_download, "restart": g_restart,
    "setpoint_safe": g_setpoint_safe, "setpoint_impact": g_setpoint_impact,
    "impair_pump": g_impair_pump, "overflow": g_overflow,
}
