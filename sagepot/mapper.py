"""Mapper: assigns a MITRE ATT&CK for ICS tactic (and technique) to each interaction.

A deterministic, context-aware rule base keyed on Modbus function codes, the
semantics of the addressed register (taken from the PLC register map) and the
session history.  Following the base paper, if several tactics are plausible
the session context disambiguates; remaining ties resolve to the lowest index.

The interface (``map(features, ctx) -> (tactic, technique)``) is intentionally
the same one an LLM-backed mapper would expose, so a language-model mapper can
be dropped in; the rule base is used for reproducibility and zero latency.
"""
from __future__ import annotations

from typing import Tuple

from . import mitre as M
from . import modbus as mb
from . import plant as P
from .proxy import Features, SessionContext

ALARM_COILS = {P.C_ALARM_HI_EN, P.C_ALARM_LO_EN, P.C_SIS_EN}
ACTUATOR_COILS = {P.C_PUMP, P.C_VALVE, P.C_DOSING}
VERIFY_WINDOW = 4


class RuleMapper:
    name = "rule"

    def __init__(self, inherit_retry: bool = True):
        self.inherit_retry = inherit_retry      # False reproduces a context-free mapper

    def map(self, f: Features, ctx: SessionContext) -> Tuple[int, str]:
        prev = ctx.labels.get("__prev__")
        if self.inherit_retry and prev is not None and prev[0] == f.key:
            t, tech = prev[1]                       # immediate repetition => same label
        else:
            t, tech = self._classify(f, ctx)
        ctx.labels["__prev__"] = (f.key, (t, tech))
        if f.fc_class == 1 or f.fc == mb.FC_PROGRAM:          # write-like: remember for read-backs
            ctx.last_write_idx, ctx.last_write_tactic, ctx.last_write_tech = f.index, t, tech
        elif f.fc in mb.READ_FCS and (t, tech) == (ctx.last_write_tactic, ctx.last_write_tech):
            ctx.last_write_idx = f.index                      # post-manipulation monitoring chain
        if t == M.IRF:
            ctx.irf_seen = True
        ctx.prev_tactic = t
        ctx.max_tactic = max(ctx.max_tactic, t)
        ctx.techniques.add(tech)
        return t, tech

    # ------------------------------------------------------------------ #
    def _classify(self, f: Features, ctx: SessionContext) -> Tuple[int, str]:
        if f.index == 0:
            return M.IA, "T0883"
        if ctx.primary_unit is not None and f.unit != ctx.primary_unit:
            return M.LAT, "T0886"
        fc = f.fc
        if fc in (mb.FC_MEI, mb.FC_REPORT_ID):
            return M.DIS, "T0888"
        if fc == mb.FC_DIAGNOSTICS:
            return (M.IRF, "T0816") if f.sub in (1, 4) else (M.DIS, "T0846")
        if fc == mb.FC_PROGRAM:
            if f.sub in (mb.PRG_START_DOWNLOAD, mb.PRG_DOWNLOAD_BLOCK, mb.PRG_END_DOWNLOAD):
                return M.PER, "T0889"
            if f.sub == mb.PRG_STOP_PLC:
                return M.IRF, "T0816"
            return M.EXE, "T0871"
        if fc == mb.FC_RW_REGS:
            return M.C2, "T0869"
        if fc in mb.READ_FCS:
            # read-back verifying a recent manipulation inherits its tactic
            if ctx.last_write_tactic >= M.PER and f.index - ctx.last_write_idx <= VERIFY_WINDOW:
                return ctx.last_write_tactic, ctx.last_write_tech
            if f.count >= 50 or (fc == mb.FC_READ_HOLDING and f.address >= P.H_MAINT_LO):
                return M.COL, "T0861"
            return M.COL, "T0801"
        if fc in (mb.FC_WRITE_COIL, mb.FC_WRITE_COILS):
            addrs = range(f.address, f.address + max(1, f.count))
            if any(a in ALARM_COILS for a in addrs):
                return M.IRF, "T0878"
            if fc == mb.FC_WRITE_COILS and ctx.irf_seen and f.address == P.C_PUMP and \
                    len(f.values) >= 2 and f.values[0] == 1 and f.values[1] == 0:
                return M.IMP, "T0879"
            return M.IPC, "T0855"
        if fc in (mb.FC_WRITE_REG, mb.FC_WRITE_REGS):
            a = f.address
            v0 = f.values[0] if f.values else 0
            if a in (P.H_PASSWORD, P.H_ACCESS):
                return M.PRIV, "T0890"
            if a == P.H_RUN_MODE:
                return M.EVA, "T0858"
            if a in (P.H_ALARM_HI, P.H_ALARM_LO):
                return M.IRF, "T0838"
            if P.H_PROG_LO <= a <= P.H_PROG_HI:
                return M.PER, "T0889"
            if P.H_SCRATCH_LO <= a <= P.H_SCRATCH_HI:
                return M.C2, "T0869"
            if a in (P.H_SP_HIGH, P.H_SP_LOW) and not (P.SAFE_SP_RANGE[0] <= v0 <= P.SAFE_SP_RANGE[1]):
                return M.IMP, "T0831"
            return M.IPC, "T0836"
        return M.DIS, "T0846"
