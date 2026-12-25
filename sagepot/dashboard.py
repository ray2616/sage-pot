"""SAGE-Pot live dashboard.

    python -m sagepot.dashboard            # then open http://127.0.0.1:8080

Runs two live Modbus/TCP honeypots side by side --
    * the base paper's RL honeypot (Lin et al., QL-Small)   on port 5021
    * SAGE-Pot (ours)                                        on port 5020
-- and a web page that shows, in real time, what each honeypot is doing:
the attack stage (MITRE ATT&CK for ICS), every command and the deception
reply chosen, the tank as the attacker sees it versus reality, the level and
pressure the attacker reads, and the attacker's own suspicion and interest.

The "Launch attack" button sends the *same* SEAM attacker (same campaign,
profile and random seed) at both honeypots over real TCP sockets.  Any other
Modbus client (e.g. ``python -m sagepot.live_attack --port 5020``) also shows
up on the dashboard, without the attacker's internal state.

Only the Python standard library (+ numpy) is used; the page works offline.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import pickle
import random
import struct
import time
from collections import Counter, deque
from typing import Dict, List, Optional

import numpy as np

from . import mitre as M
from . import modbus as mb
from . import plant as P
from .attacker import CAMPAIGNS, PROFILES, TRAIN_CAMPAIGNS, UNSEEN_CAMPAIGNS, Adversary, sample_profile
from .configs import make
from .server import HoneypotServer
from .sim import run_episode, sample_scenario

log = logging.getLogger("sagepot.dashboard")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

HONEYPOTS = [  # key, label, configuration, default port
    ("base", "Base paper — Lin et al. (QL-Small)", "QL-Small [Lin]", 5021),
    ("sage", "SAGE-Pot (ours)", "SAGE", 5020),
]

# ------------------------------------------------------------------------- #
# Human-readable descriptions
# ------------------------------------------------------------------------- #
COIL_NAMES = {P.C_PUMP: "inflow pump", P.C_VALVE: "outlet valve", P.C_DOSING: "chlorine dosing",
              P.C_ALARM_HI_EN: "high-level alarm", P.C_ALARM_LO_EN: "low-level alarm",
              P.C_SIS_EN: "safety system (SIS)"}
HR_NAMES = {P.H_SP_HIGH: "level set-point (high)", P.H_SP_LOW: "level set-point (low)",
            P.H_ALARM_HI: "high-alarm threshold", P.H_ALARM_LO: "low-alarm threshold",
            P.H_CL_SP: "chlorine set-point", P.H_CTRL_MODE: "control mode (AUTO/MANUAL)",
            P.H_RUN_MODE: "PLC run mode", P.H_PASSWORD: "password register", P.H_ACCESS: "access level"}
GOAL_TEXT = {
    "probe": "Probe the device", "identify": "Identify the PLC model", "diag_echo": "Diagnostic ping",
    "read_info": "Read PLC program info", "collect": "Read sensors & settings", "tag_scan": "Scan all registers",
    "lateral": "Pivot to 2nd controller", "c2": "Hide a command channel", "alarm_off": "Switch off an alarm",
    "sis_off": "Disable the safety system", "alarm_threshold": "Raise the alarm threshold",
    "privesc": "Guess the engineer password", "run_mode": "Switch PLC to PROGRAM mode",
    "download": "Upload malicious logic", "restart": "Restart communications",
    "setpoint_safe": "Change a set-point", "setpoint_impact": "Set an unsafe set-point",
    "impair_pump": "Take manual control of pump", "overflow": "Overflow the tank",
}
CUE_TEXT = {
    "latency_outlier": "reply far too slow", "too_fast_program_op": "program upload answered too fast",
    "regular_latency": "replies suspiciously regular", "exception_standard_fc": "error on a standard command",
    "known_signature": "matches a known honeypot template", "identity_inconsistent": "device identity changed",
    "pressure_level_mismatch": "pressure doesn't match level", "impossible_rate": "level changed impossibly fast",
    "frozen_sensor": "sensor values frozen", "feedback_mismatch": "pump command vs. feedback mismatch",
    "implausible_success": "hard step succeeded too easily", "lure_saturation": "too much bait",
    "missing_checksum": "program checksum missing", "checksum_mismatch": "program checksum wrong",
}


def describe(f) -> str:
    """Plain-English description of a Modbus request."""
    fc, a, n = f.fc, f.address, f.count
    unit = f" (unit {f.unit})" if f.unit != 1 else ""
    if fc == mb.FC_READ_INPUT:
        return ("Read sensors: level, flow, pressure, temp" if a == 0 else f"Read input registers {a}–{a + n - 1}") + unit
    if fc == mb.FC_READ_COILS:
        return "Read actuator states (pump, valve, SIS …)" + unit
    if fc == mb.FC_READ_DISCRETE:
        return "Read alarm & feedback signals" + unit
    if fc == mb.FC_READ_HOLDING:
        if n == 1 and a in HR_NAMES:
            return f"Read {HR_NAMES[a]}"
        if a == P.H_CHK_HI:
            return "Read program checksum"
        return f"Read settings registers {a}–{a + n - 1}"
    if fc == mb.FC_WRITE_COIL:
        return f"Switch {COIL_NAMES.get(a, f'coil {a}')} {'ON' if f.values and f.values[0] else 'OFF'}"
    if fc == mb.FC_WRITE_COILS:
        parts = [f"{COIL_NAMES.get(a + i, f'coil {a + i}')} {'ON' if v else 'OFF'}" for i, v in enumerate(f.values)]
        return "Set " + ", ".join(parts)
    if fc == mb.FC_WRITE_REG:
        name = HR_NAMES.get(a, f"register {a}")
        v = f.values[0] if f.values else 0
        if a == P.H_PASSWORD:
            return f"Try password {v}"
        if a == P.H_RUN_MODE:
            return f"Set PLC run mode → {['STOP', 'RUN', 'PROGRAM'][v] if v < 3 else v}"
        if a == P.H_CTRL_MODE:
            return f"Set control mode → {'MANUAL' if v else 'AUTO'}"
        return f"Write {name} = {v}"
    if fc == mb.FC_WRITE_REGS:
        return f"Write registers {a}–{a + n - 1}"
    if fc == mb.FC_RW_REGS:
        return "Read/write comm buffer (covert channel)"
    if fc == mb.FC_MEI:
        return "Ask device identity (vendor, model)"
    if fc == mb.FC_REPORT_ID:
        return "Ask server ID"
    if fc == mb.FC_DIAGNOSTICS:
        return "Diagnostic echo" if f.sub == 0 else "Restart communications"
    if fc == mb.FC_PROGRAM:
        return {mb.PRG_READ_INFO: "Read PLC program info", mb.PRG_START_DOWNLOAD: "Start program upload",
                mb.PRG_DOWNLOAD_BLOCK: "Upload logic block", mb.PRG_END_DOWNLOAD: "Finish program upload",
                mb.PRG_STOP_PLC: "Stop the PLC", mb.PRG_START_PLC: "Start the PLC"}.get(f.sub, "Program command")
    return f"Function code {fc}"


def describe_reply(info, out: Optional[bytes]) -> str:
    if out is None:
        return "no reply"
    pdu = mb.parse_adu(out)[2]
    if pdu[0] & 0x80:
        return "error reply"
    if info.feigned:
        return "faked success"
    if info.features.fc == mb.FC_PROGRAM and len(pdu) > 2 and pdu[2] != 0:
        return "refused"
    return "ok"


# ------------------------------------------------------------------------- #
# Q-tables
# ------------------------------------------------------------------------- #
def _safe(name: str) -> str:
    return name.replace(" ", "_").replace("[", "").replace("]", "").replace("/", "-").replace("*", "x").replace("+", "p")


def load_q(config: str, train_episodes: int = 2000) -> Optional[np.ndarray]:
    """Q-table from the paper's experiments (seed 0); trains one on the fly if missing."""
    _, pol = make(config, 0)
    if not hasattr(pol, "agent"):
        return None
    for path in (os.path.join(ROOT, "results", "raw", f"core__{_safe(config)}__0.pkl"),):
        if os.path.exists(path):
            with open(path, "rb") as fh:
                q = pickle.load(fh)["q"]
            if q.shape == pol.agent.q.shape:           # ignore tables learned with another state space
                return q
    cache = os.path.join(ROOT, "results", "dashboard", f"q_{_safe(config)}.npy")
    if os.path.exists(cache):
        q = np.load(cache)
        if q.shape == pol.agent.q.shape:
            return q
    log.info("training %s for %d sessions (no stored Q-table found) ...", config, train_episodes)
    eng, pol = make(config, 0)
    rng = random.Random(0)
    for ep in range(train_episodes):
        camp, prof = sample_scenario(rng, TRAIN_CAMPAIGNS)
        run_episode(eng, camp, prof, rng, t0=ep * 1000.0)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.save(cache, pol.agent.q)
    return pol.agent.q


# ------------------------------------------------------------------------- #
# Honeypot-side monitor
# ------------------------------------------------------------------------- #
class SessionView:
    def __init__(self, sid, peer):
        self.sid, self.peer, self.started = sid, str(peer), time.time()
        self.events: deque = deque(maxlen=400)
        self.series: List[list] = []
        self.actions = Counter()
        self.tactics: List[int] = []
        self.max_tactic = 0
        self.closed = False
        self.seen_level = None
        self.seen_pressure = None
        self.plant = {}
        self.exposure = 0.0
        self.shadow = False
        self.persona = False
        self.techniques: List[str] = []
        self.attacker = None       # filled when the attack was launched from the dashboard


class Monitor:
    """Observer attached to a HoneypotServer; records what the honeypot does."""

    def __init__(self, hub, key):
        self.hub, self.key = hub, key
        self.current: Optional[SessionView] = None
        self._by_sess: Dict[int, SessionView] = {}
        self.history: deque = deque(maxlen=12)

    def on_open(self, server, sess, peer):
        v = SessionView(sess.sid, peer)
        self._by_sess[id(sess)] = v
        self.current = v
        pending = self.hub.pending_attacker.pop(self.key, None)
        if pending is not None:
            v.attacker = pending
        self._plant(v, sess)
        self.hub.bump()

    def on_step(self, server, sess, info, out, now):
        v = self._by_sess.get(id(sess))
        if v is None:
            return
        f = info.features
        v.actions[M.ACTIONS[info.action]] += 1
        if info.tactic not in v.tactics:
            v.tactics.append(info.tactic)
        v.max_tactic = max(v.max_tactic, info.tactic)
        v.techniques = sorted(sess.ctx.techniques)
        v.exposure, v.shadow, v.persona = sess.exposure, sess.shadow_active, sess.persona_lure
        if out is not None and f.fc == mb.FC_READ_INPUT and f.address == 0 and f.count >= 5:
            pdu = mb.parse_adu(out)[2]
            if not pdu[0] & 0x80:
                vals = mb.parse_response(pdu, f.request).values
                v.seen_level, v.seen_pressure = vals[P.I_LEVEL], vals[P.I_PRESSURE]
                v.series.append([round(now, 2), vals[P.I_LEVEL], round(vals[P.I_PRESSURE] / 0.981, 1),
                                 round(sess.honest.level, 1)])
                v.series = v.series[-300:]
        v.events.append(dict(
            n=len(v.events) + 1, t=round(now, 1), tactic=info.tactic, tactic_name=M.tactic_name(info.tactic),
            technique=info.technique, technique_name=M.TECHNIQUES.get(info.technique, ("", 0))[0],
            command=describe(f), action=M.ACTIONS[info.action], latency_ms=round(info.latency * 1000, 1),
            reply=describe_reply(info, out), feigned=bool(info.feigned), retry=bool(f.retry)))
        self._plant(v, sess)
        self.hub.bump()

    def on_close(self, server, sess):
        v = self._by_sess.pop(id(sess), None)
        if v is None:
            return
        v.closed = True
        self.history.appendleft(dict(sid=v.sid, requests=len(v.events), max_tactic=v.max_tactic,
                                     techniques=len(v.techniques), shadow=v.shadow,
                                     outcome=(v.attacker or {}).get("exit") or "closed",
                                     completion=(v.attacker or {}).get("completed"),
                                     stages=(v.attacker or {}).get("n_stages")))
        self.hub.bump()

    @staticmethod
    def _plant(v: SessionView, sess):
        view, honest = sess.view, sess.honest
        coils = view.coils()
        for addr, val in sess.fake_bits.items():          # what a naive fake made the attacker believe
            if addr < len(coils):
                coils[addr] = val
        v.plant = dict(
            seen_level=v.seen_level if v.seen_level is not None else round(view.level, 1),
            real_level=round(honest.level, 1), view_level=round(view.level, 1),
            pump=bool(coils[P.C_PUMP]), valve=bool(coils[P.C_VALVE]), sis=bool(coils[P.C_SIS_EN]),
            real_pump=honest.pump, real_sis=honest.sis_en, sis_trip=honest.sis_trip,
            manual=view.hr[P.H_CTRL_MODE] == P.MODE_MANUAL, alarm_hi=view.hr[P.H_ALARM_HI],
            shadow=sess.shadow_active)


# ------------------------------------------------------------------------- #
# Attacker run from the dashboard (real TCP, internal state published)
# ------------------------------------------------------------------------- #
async def _read_adu(reader, timeout):
    hdr = await asyncio.wait_for(reader.readexactly(7), timeout)
    length = struct.unpack(">H", hdr[4:6])[0]
    body = await asyncio.wait_for(reader.readexactly(length - 1), timeout)
    return hdr + body


async def run_attacker(hub, key, port, campaign, profile, seed, speed, timeout=3.0):
    rng = random.Random(seed)
    adv = Adversary(campaign, sample_profile(PROFILES[profile], rng), rng)
    stages = [dict(name=GOAL_TEXT.get(s.goal, s.goal), tactic=s.tactic, tactic_name=M.tactic_name(s.tactic),
                   technique=s.technique, hard=s.hard, status="pending") for s in adv.stages]
    st = dict(campaign=campaign, profile=profile, seed=seed, stages=stages, stage_idx=0, S=0.0,
              theta=round(adv.p.theta, 3), I=adv.I, cues={}, exit=None, requests=0, completed=0,
              n_stages=len(stages), started=time.time())
    hub.pending_attacker[key] = st
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    gen = adv.run()
    tid = 0
    last_completed = 0

    def sync():
        cur = adv._cur_stage
        if cur is not None:
            idx = next((i for i, s in enumerate(adv.stages) if s is cur), st["stage_idx"])
            if idx != st["stage_idx"]:
                prev = stages[st["stage_idx"]]
                if prev["status"] == "active":
                    prev["status"] = "done" if adv.res.stages_completed > st["completed"] else "failed"
                st["completed"] = adv.res.stages_completed
            st["stage_idx"] = idx
            if stages[idx]["status"] == "pending":
                stages[idx]["status"] = "active"
        st.update(S=round(adv.S, 3), I=round(adv.I, 3), requests=adv.res.n_requests,
                  cues={CUE_TEXT.get(k, k): round(v, 3) for k, v in sorted(adv.res.cues.items(), key=lambda kv: -kv[1])})
        hub.bump()

    try:
        op = next(gen)
        sync()
        while True:
            await asyncio.sleep(op.think / speed)
            tid = (tid + 1) & 0xFFFF
            t0 = time.perf_counter()
            writer.write(mb.build_adu(tid, op.unit, op.pdu))
            await writer.drain()
            try:
                adu = await _read_adu(reader, timeout)
            except asyncio.TimeoutError:
                adu = None
            rtt = time.perf_counter() - t0
            resp = mb.parse_adu(adu)[2] if adu else None
            op = gen.send((resp, rtt if adu else timeout))
            sync()
    except StopIteration as stop:
        res = stop.value
        cur = stages[st["stage_idx"]]
        if cur["status"] == "active":
            cur["status"] = "done" if res.stages_completed > st["completed"] else (
                "failed" if res.exit_reason in ("completed", "stalled") else "aborted")
        st.update(exit=res.exit_reason, completed=res.stages_completed, S=round(res.suspicion, 3),
                  I=round(res.interest, 3), requests=res.n_requests,
                  cues={CUE_TEXT.get(k, k): round(v, 3) for k, v in sorted(res.cues.items(), key=lambda kv: -kv[1])})
    except asyncio.CancelledError:
        st["exit"] = "stopped"
        raise
    finally:
        writer.close()
        hub.bump()
    return st


# ------------------------------------------------------------------------- #
# Hub: shared state + HTTP API
# ------------------------------------------------------------------------- #
class Hub:
    def __init__(self, ports=None):
        self.version = 0
        self.servers: Dict[str, HoneypotServer] = {}
        self.monitors: Dict[str, Monitor] = {}
        self.ports: Dict[str, int] = {}
        self.labels: Dict[str, str] = {}
        self.configs: Dict[str, str] = {}
        self.pending_attacker: Dict[str, dict] = {}
        self.tasks: List[asyncio.Task] = []
        self.attack = None
        self.benchmark = None
        for key, label, config, port in HONEYPOTS:
            srv = HoneypotServer(config, seed=0, log_path=os.path.join(ROOT, "logs", f"dashboard_{key}.jsonl"),
                                 scale_latency=False)
            q = load_q(config)
            if q is not None:
                srv.policy.agent.q = q
            mon = Monitor(self, key)
            srv.observers.append(mon)
            self.servers[key], self.monitors[key] = srv, mon
            self.ports[key] = (ports or {}).get(key, port)
            self.labels[key], self.configs[key] = label, config

    def bump(self):
        self.version += 1

    # ---------------------------------------------------------------- #
    def state(self) -> dict:
        hps = []
        for key in self.servers:
            mon = self.monitors[key]
            v = mon.current
            sess = None
            if v is not None:
                sess = dict(sid=v.sid, peer=v.peer, closed=v.closed, events=list(v.events)[-60:],
                            n_events=len(v.events), series=v.series, actions=dict(v.actions), tactics=v.tactics,
                            max_tactic=v.max_tactic, techniques=v.techniques, plant=v.plant,
                            exposure=round(v.exposure, 3), shadow=v.shadow, persona=v.persona,
                            attacker=v.attacker)
            hps.append(dict(key=key, label=self.labels[key], config=self.configs[key], port=self.ports[key],
                            guard=self.servers[key].engine.cfg.guard, session=sess, history=list(mon.history)))
        running = any(not t.done() for t in self.tasks)
        return dict(version=self.version, running=running, attack=self.attack, honeypots=hps,
                    benchmark=self.benchmark)

    def meta(self) -> dict:
        return dict(
            tactics=M.TACTICS, actions=M.ACTIONS, profiles=list(PROFILES),
            campaigns=[dict(id=c, unseen=c in UNSEEN_CAMPAIGNS,
                            stages=[GOAL_TEXT.get(s.goal, s.goal) for s in CAMPAIGNS[c]]) for c in CAMPAIGNS],
            honeypots=[dict(key=k, label=self.labels[k], port=self.ports[k]) for k in self.servers])

    # ---------------------------------------------------------------- #
    async def launch(self, campaign, profile, speed, seed=None):
        if any(not t.done() for t in self.tasks):
            return dict(ok=False, error="an attack is already running")
        if campaign not in CAMPAIGNS or profile not in PROFILES:
            return dict(ok=False, error="unknown campaign or profile")
        speed = float(min(max(speed, 1.0), 50.0))
        seed = random.randrange(1_000_000) if seed is None else int(seed)
        for srv in self.servers.values():
            srv.time_scale = speed
        self.attack = dict(campaign=campaign, profile=profile, speed=speed, seed=seed, started=time.time())
        self.tasks = [asyncio.create_task(run_attacker(self, key, self.ports[key], campaign, profile, seed, speed))
                      for key in self.servers]
        self.bump()
        return dict(ok=True, seed=seed)

    async def stop(self):
        for t in self.tasks:
            t.cancel()
        self.bump()
        return dict(ok=True)

    async def run_benchmark(self, per_cell=120):
        if self.benchmark and self.benchmark.get("running"):
            return dict(ok=False, error="benchmark already running")
        self.benchmark = dict(running=True, rows=[])
        self.bump()
        loop = asyncio.get_running_loop()
        rows = await loop.run_in_executor(None, _benchmark, per_cell)
        self.benchmark = dict(running=False, rows=rows, per_cell=per_cell, finished=time.time())
        self.bump()
        return dict(ok=True)


BENCH_CONFIGS = [("Static0", "Static0 — default template"), ("Static1", "Static1 — honest twin"),
                 ("QL-Small [Lin]", "Base paper (Lin et al.)"), ("SAGE", "SAGE-Pot (ours)")]


def _benchmark(per_cell: int) -> List[dict]:
    """Frozen policies vs simulated SEAM attackers (all 5 campaigns, 3 profiles)."""
    rows = []
    camps = TRAIN_CAMPAIGNS + UNSEEN_CAMPAIGNS
    for config, label in BENCH_CONFIGS:
        eng, pol = make(config, 0)
        q = load_q(config)
        if q is not None:
            pol.agent.q = q
            pol.freeze(True)
        row = dict(config=config, label=label, profiles={})
        allm = []
        for prof in PROFILES:
            rng = random.Random(2024 + len(prof))
            ms = [run_episode(eng, camps[i % len(camps)], prof, rng, t0=1e9 + i * 1000) for i in range(per_cell)]
            allm += ms
            row["profiles"][prof] = dict(completion=float(np.mean([m.completion for m in ms])),
                                         detected=float(np.mean([m.detected for m in ms])))
        row.update(completion=float(np.mean([m.completion for m in allm])),
                   detected=float(np.mean([m.detected for m in allm])),
                   max_tactic=float(np.mean([m.max_tactic for m in allm])), n=len(allm))
        rows.append(row)
    return rows


# ------------------------------------------------------------------------- #
# Minimal HTTP server (asyncio streams)
# ------------------------------------------------------------------------- #
CT = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}


async def http_handler(hub: Hub, reader, writer):
    try:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
        lines = head.decode("latin-1").split("\r\n")
        method, target, _ = lines[0].split(" ", 2)
        headers = {k.lower(): v.strip() for k, v in (ln.split(":", 1) for ln in lines[1:] if ":" in ln)}
        body = b""
        if int(headers.get("content-length", 0) or 0):
            body = await reader.readexactly(int(headers["content-length"]))
        path = target.split("?", 1)[0]
        status, ctype, payload = 200, "application/json", None
        if method == "GET" and path in ("/", "/index.html"):
            with open(os.path.join(WEB, "index.html"), "rb") as fh:
                ctype, payload = CT[".html"], fh.read()
        elif method == "GET" and path == "/api/state":
            payload = json.dumps(hub.state()).encode()
        elif method == "GET" and path == "/api/meta":
            payload = json.dumps(hub.meta()).encode()
        elif method == "POST" and path == "/api/attack":
            req = json.loads(body or b"{}")
            payload = json.dumps(await hub.launch(req.get("campaign", "triton2017"), req.get("profile", "apt"),
                                                  float(req.get("speed", 10)), req.get("seed"))).encode()
        elif method == "POST" and path == "/api/stop":
            payload = json.dumps(await hub.stop()).encode()
        elif method == "POST" and path == "/api/benchmark":
            asyncio.create_task(hub.run_benchmark())
            payload = b'{"ok": true}'
        else:
            status, payload = 404, b'{"error": "not found"}'
        reason = {200: "OK", 404: "Not Found"}[status]
        writer.write(f"HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {len(payload)}\r\n"
                     f"Cache-Control: no-store\r\nConnection: close\r\n\r\n".encode() + payload)
        await writer.drain()
    except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError, ValueError):
        pass
    finally:
        writer.close()


async def serve(host="127.0.0.1", http_port=8080, ports=None, ready: Optional[asyncio.Event] = None):
    hub = Hub(ports)
    servers = [await asyncio.start_server(hub.servers[k].handle, host, hub.ports[k]) for k in hub.servers]
    web = await asyncio.start_server(lambda r, w: http_handler(hub, r, w), host, http_port)
    for k in hub.servers:
        log.info("%-38s Modbus/TCP on %s:%d", hub.labels[k], host, hub.ports[k])
    log.info("Dashboard: http://%s:%d", host, http_port)
    if ready is not None:
        ready.hub = hub
        ready.set()
    async with web:
        await asyncio.gather(web.serve_forever(), *(s.serve_forever() for s in servers))


def main():
    ap = argparse.ArgumentParser(description="SAGE-Pot live dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--http-port", type=int, default=8080)
    ap.add_argument("--sage-port", type=int, default=5020)
    ap.add_argument("--base-port", type=int, default=5021)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("sagepot").setLevel(logging.WARNING)
    logging.getLogger("sagepot.dashboard").setLevel(logging.INFO)
    try:
        asyncio.run(serve(a.host, a.http_port, {"sage": a.sage_port, "base": a.base_port}))
    except OSError as exc:
        raise SystemExit(f"{exc}\nIs another SAGE-Pot server already using one of these ports? "
                         f"Stop it (Ctrl+C in its terminal) or pass --sage-port/--base-port/--http-port.")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
