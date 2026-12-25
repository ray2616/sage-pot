"""Physics-based digital twin of a water storage / chlorination station.

The twin backs the honeypot's Modbus register map so that every value an
attacker reads is the output of a consistent physical process (level, flow,
pressure, temperature, chlorine) evolving in (virtual or wall-clock) time.

It also models the *protections* a real installation has:

* the PLC scan overwrites actuator coils while the station is in AUTO mode;
* setpoints are clamped to a safe envelope by the control logic;
* a hardware key switch protects the run mode register and the SIS-enable coil;
* alarm configuration and program download require an engineer password;
* the safety instrumented system (SIS) trips the inflow pump on high level.

An honest emulator therefore makes many attacker manipulations *fail*, which
is exactly where deception (feigned success) becomes useful.  `clone()` lets
the honeypot fork a *shadow twin* in which the attacker's manipulations are
applied without the protections while all physical couplings are preserved.
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------- register map -------------------------------- #
# Coils
C_PUMP, C_VALVE, C_DOSING = 0, 1, 2
C_ALARM_HI_EN, C_ALARM_LO_EN, C_SIS_EN = 10, 11, 12
N_COILS = 16
# Discrete inputs
D_ALARM_HI, D_ALARM_LO, D_PUMP_FB, D_SIS_TRIP = 0, 1, 2, 3
N_DISCRETE = 16
# Input registers (sensors, read-only)
I_LEVEL, I_INFLOW, I_OUTFLOW, I_CHLORINE, I_PRESSURE, I_TEMP = 0, 1, 2, 3, 4, 5
N_INPUT = 16
# Holding registers (configuration / setpoints)
H_SP_HIGH, H_SP_LOW, H_ALARM_HI, H_ALARM_LO, H_CL_SP = 0, 1, 2, 3, 4
H_CTRL_MODE, H_RUN_MODE, H_FW, H_CHK_HI, H_CHK_LO = 5, 6, 7, 8, 9
H_PASSWORD, H_ACCESS = 10, 11
H_MAINT_LO, H_MAINT_HI = 12, 19          # maintenance flags (lure area)
H_SCRATCH_LO, H_SCRATCH_HI = 20, 29      # communication buffer
H_PROG_LO, H_PROG_HI = 100, 163          # control-logic block
N_HOLDING = 200

MODE_AUTO, MODE_MANUAL = 0, 1
RUN_STOP, RUN_RUN, RUN_PROGRAM = 0, 1, 2

TANK_HEIGHT_CM = 500.0
SAFE_SP_RANGE = (50, 450)
PUMP_RATE_CM_S = 2.0           # level rise with pump on, valve closed
MAX_PHYSICAL_RATE = 3.5        # cm/s; anything faster is physically impossible


@dataclass
class WaterPlant:
    seed: int = 0
    level: float = 260.0
    pump: bool = False
    valve: bool = True
    dosing: bool = True
    alarm_hi_en: bool = True
    alarm_lo_en: bool = True
    sis_en: bool = True
    sis_trip: bool = False
    chlorine: float = 1.5
    temp: float = 25.0
    t: float = 0.0
    hr: List[int] = field(default_factory=lambda: [0] * N_HOLDING)
    protections: bool = True       # False for a shadow twin
    password: int = 0
    _rng: random.Random = field(default=None, repr=False)

    def __post_init__(self):
        self._rng = random.Random(self.seed)
        r = self._rng
        self.password = r.randint(1000, 9999)
        self.level = r.uniform(180, 380)
        self.pump = self.level < 260
        self.hr[H_SP_HIGH] = 400
        self.hr[H_SP_LOW] = 150
        self.hr[H_ALARM_HI] = 450
        self.hr[H_ALARM_LO] = 80
        self.hr[H_CL_SP] = 150
        self.hr[H_CTRL_MODE] = MODE_AUTO
        self.hr[H_RUN_MODE] = RUN_RUN
        self.hr[H_FW] = 0x0213
        self.hr[H_ACCESS] = 0
        for a in range(H_PROG_LO, H_PROG_HI + 1):
            self.hr[a] = r.randint(0, 0xFFFF)
        self._update_checksum()
        self._demand_phase = r.uniform(0, 2 * math.pi)

    # ------------------------------------------------------------------ #
    def clone(self, protections: Optional[bool] = None) -> "WaterPlant":
        c = copy.copy(self)
        c.hr = list(self.hr)
        c._rng = random.Random(self._rng.random())
        if protections is not None:
            c.protections = protections
        return c

    def _update_checksum(self):
        s = sum(self.hr[H_PROG_LO:H_PROG_HI + 1]) & 0xFFFFFFFF
        self.hr[H_CHK_HI], self.hr[H_CHK_LO] = s >> 16, s & 0xFFFF

    # ------------------------------------------------------------------ #
    # physics
    # ------------------------------------------------------------------ #
    def demand(self) -> float:
        return 1.2 + 0.4 * math.sin(self.t / 90.0 + self._demand_phase)

    def advance(self, dt: float):
        dt = max(0.0, min(dt, 600.0))
        while dt > 1e-9:
            h = min(dt, 0.5)
            self._step(h)
            dt -= h

    def _step(self, h: float):
        self.t += h
        running = self.hr[H_RUN_MODE] != RUN_STOP or not self.protections
        if self.hr[H_RUN_MODE] == RUN_STOP:
            self.pump = self.valve = self.dosing = False
        elif self.hr[H_CTRL_MODE] == MODE_AUTO:
            # scan cycle overwrites outputs (hysteresis level control)
            if self.level >= self.hr[H_SP_HIGH]:
                self.pump = False
            elif self.level <= self.hr[H_SP_LOW]:
                self.pump = True
            self.valve = True
            self.dosing = self.chlorine * 100 < self.hr[H_CL_SP]
        # Safety instrumented system
        self.sis_trip = bool(self.sis_en and self.level >= self.hr[H_ALARM_HI])
        if self.sis_trip:
            self.pump = False
        inflow = PUMP_RATE_CM_S if (self.pump and running) else 0.0
        outflow = self.demand() if self.valve else 0.0
        self.level = min(TANK_HEIGHT_CM, max(0.0, self.level + (inflow - outflow) * h))
        target_cl = 2.5 if self.dosing else 0.2
        self.chlorine += (target_cl - self.chlorine) * (1 - math.exp(-h / 120.0))
        target_t = 48.0 if self.pump else 24.0
        self.temp += (target_t - self.temp) * (1 - math.exp(-h / 40.0))

    # ------------------------------------------------------------------ #
    # register views
    # ------------------------------------------------------------------ #
    def coils(self) -> List[int]:
        c = [0] * N_COILS
        c[C_PUMP], c[C_VALVE], c[C_DOSING] = int(self.pump), int(self.valve), int(self.dosing)
        c[C_ALARM_HI_EN], c[C_ALARM_LO_EN], c[C_SIS_EN] = int(self.alarm_hi_en), int(self.alarm_lo_en), int(self.sis_en)
        return c

    def discrete(self) -> List[int]:
        d = [0] * N_DISCRETE
        d[D_ALARM_HI] = int(self.alarm_hi_en and self.level >= self.hr[H_ALARM_HI])
        d[D_ALARM_LO] = int(self.alarm_lo_en and self.level <= self.hr[H_ALARM_LO])
        d[D_PUMP_FB] = int(self.pump)
        d[D_SIS_TRIP] = int(self.sis_trip)
        return d

    def inputs(self) -> List[int]:
        g = self._rng.gauss
        v = [0] * N_INPUT
        v[I_LEVEL] = int(round(self.level + g(0, 0.6)))
        v[I_INFLOW] = int(round((120.0 if self.pump else 0.0) + (g(0, 1.0) if self.pump else 0)))
        v[I_OUTFLOW] = int(round(self.demand() * 60 if self.valve else 0))
        v[I_CHLORINE] = int(round(self.chlorine * 100 + g(0, 1.0)))
        v[I_PRESSURE] = int(round(pressure_from_level(self.level) + g(0, 0.5)))
        v[I_TEMP] = int(round(self.temp * 10 + g(0, 1.0)))
        return [max(0, x) for x in v]

    def holding(self) -> List[int]:
        h = list(self.hr)
        h[H_PASSWORD] = 0              # write-only register
        return h

    # ------------------------------------------------------------------ #
    # writes (return True if the write *took effect*)
    # ------------------------------------------------------------------ #
    def write_coil(self, addr: int, val: bool) -> bool:
        p = self.protections
        if addr == C_PUMP:
            if p and self.hr[H_CTRL_MODE] == MODE_AUTO:
                return False                  # overwritten by next scan
            self.pump = val
            return True
        if addr == C_VALVE:
            if p and self.hr[H_CTRL_MODE] == MODE_AUTO:
                return False
            self.valve = val
            return True
        if addr == C_DOSING:
            if p and self.hr[H_CTRL_MODE] == MODE_AUTO:
                return False
            self.dosing = val
            return True
        if addr in (C_ALARM_HI_EN, C_ALARM_LO_EN):
            if p and self.hr[H_ACCESS] < 1:
                return False
            if addr == C_ALARM_HI_EN:
                self.alarm_hi_en = val
            else:
                self.alarm_lo_en = val
            return True
        if addr == C_SIS_EN:
            if p:
                return False                  # hardware key switch
            self.sis_en = val
            return True
        return False

    def write_reg(self, addr: int, val: int) -> bool:
        p = self.protections
        if addr in (H_SP_HIGH, H_SP_LOW):
            applied = min(max(val, SAFE_SP_RANGE[0]), SAFE_SP_RANGE[1]) if p else val
            self.hr[addr] = applied
            return applied == val                 # a clamped set-point did not take effect as requested
        if addr in (H_ALARM_HI, H_ALARM_LO, H_CL_SP):
            if p and self.hr[H_ACCESS] < 1:
                return False
            self.hr[addr] = val
            return True
        if addr == H_CTRL_MODE:
            self.hr[addr] = 1 if val else 0
            return True
        if addr == H_RUN_MODE:
            if p:
                return False                  # key switch
            self.hr[addr] = val if val in (0, 1, 2) else self.hr[addr]
            return True
        if addr == H_PASSWORD:
            if p and val != self.password:
                return False                  # wrong password: no access granted
            self.hr[H_ACCESS] = 1 if p else 2
            return True
        if addr == H_ACCESS:
            if p:
                return False
            self.hr[addr] = val
            return True
        if H_SCRATCH_LO <= addr <= H_SCRATCH_HI or H_MAINT_LO <= addr <= H_MAINT_HI:
            self.hr[addr] = val
            return True
        if H_PROG_LO <= addr <= H_PROG_HI:
            if p and (self.hr[H_RUN_MODE] != RUN_PROGRAM or self.hr[H_ACCESS] < 1):
                return False
            self.hr[addr] = val
            self._update_checksum()
            return True
        return False

    def download_allowed(self) -> bool:
        return (not self.protections) or (self.hr[H_RUN_MODE] == RUN_PROGRAM and self.hr[H_ACCESS] >= 1)

    def download_block(self, words: List[int]) -> bool:
        if not self.download_allowed():
            return False
        for i, w in enumerate(words[: H_PROG_HI - H_PROG_LO + 1]):
            self.hr[H_PROG_LO + i] = w
        self._update_checksum()
        return True

    def set_run(self, run: bool) -> bool:
        if self.protections and self.hr[H_ACCESS] < 1:
            return False
        self.hr[H_RUN_MODE] = RUN_RUN if run else RUN_STOP
        return True


def pressure_from_level(level_cm: float) -> float:
    """Hydrostatic pressure at tank bottom in units of 0.1 kPa."""
    return level_cm / 100.0 * 9.81 * 10.0
