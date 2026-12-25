"""Live Modbus/TCP honeypot server (asyncio).

    python -m sagepot.server --config SAGE --port 5020 --qtable results/sage_q.npy

Every TCP connection is one attacker session.  Requests go through the same
Proxy -> Mapper -> Policy -> Deception/Emulator pipeline as in simulation; the
digital twin advances in wall-clock time and Delay/Jitter actions really sleep.
Each interaction is appended as one JSON line to the session log.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from typing import Optional

import numpy as np

from . import mitre as M
from . import modbus as mb
from .configs import make

log = logging.getLogger("sagepot")


class HoneypotServer:
    def __init__(self, config: str = "SAGE", seed: int = 0, qtable: Optional[str] = None,
                 log_path: Optional[str] = "logs/sessions.jsonl", learn: bool = False,
                 time_scale: float = 1.0, scale_latency: bool = True):
        self.time_scale = time_scale              # model seconds per wall-clock second (demo speed-up)
        # True: response latency is compressed by time_scale too (attacker must rescale RTTs).
        # False: latency stays real wall-clock time, only think time and physics are sped up
        #        (used by the dashboard so timing checks stay meaningful at demo speed).
        self.scale_latency = scale_latency
        self.observers = []                       # objects with on_open / on_step / on_close
        self.engine, self.policy = make(config, seed)
        self.engine.keep_log = True
        if qtable and hasattr(self.policy, "agent"):
            q = np.load(qtable)
            if q.shape != self.policy.agent.q.shape:
                raise ValueError(f"{qtable} has shape {q.shape}, but {config} needs {self.policy.agent.q.shape}")
            self.policy.agent.q = q
        if hasattr(self.policy, "freeze"):
            self.policy.freeze(not learn)          # deployment: greedy, no online updates
        self.log_path = log_path
        if log_path:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self.stats = dict(sessions=0, requests=0, proc_us=[])

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        peer = writer.get_extra_info("peername")
        t0 = time.monotonic()
        sess = self.engine.new_session(0.0)
        self.stats["sessions"] += 1
        buf = bytearray()
        log.info("session %d opened from %s", sess.sid, peer)
        self._notify("on_open", sess, peer)
        try:
            while True:
                chunk = await reader.read(1024)
                if not chunk:
                    break
                buf.extend(chunk)
                for adu in mb.split_frames(buf):
                    now = (time.monotonic() - t0) * self.time_scale
                    c0 = time.perf_counter()
                    out, latency, info = self.engine.handle(sess, adu, now)
                    proc = time.perf_counter() - c0
                    self.stats["requests"] += 1
                    self.stats["proc_us"].append(proc * 1e6)
                    wait = max(0.0, (latency / self.time_scale if self.scale_latency else latency) - proc)
                    if wait > 0:
                        await asyncio.sleep(wait)
                    if out is not None:
                        writer.write(out)
                        await writer.drain()
                    self._notify("on_step", sess, info, out, now)
                    log.debug("sid=%d fc=%#04x tactic=%s action=%s", sess.sid, info.features.fc,
                              M.tactic_name(info.tactic), M.ACTIONS[info.action])
        except (mb.ModbusError, ConnectionError) as exc:
            log.info("session %d closed: %s", sess.sid, exc)
        finally:
            self.engine.end_session(sess)
            self._persist(sess, peer, time.monotonic() - t0)
            self._notify("on_close", sess)
            writer.close()

    def _notify(self, hook, *args):
        for ob in self.observers:
            fn = getattr(ob, hook, None)
            if fn:
                try:
                    fn(self, *args)
                except Exception:                 # an observer must never break the honeypot
                    log.exception("observer %s failed", hook)

    def _persist(self, sess, peer, duration):
        if not self.log_path:
            return
        rec = dict(session=sess.sid, peer=str(peer), duration=round(duration, 3),
                   max_tactic=sess.ctx.max_tactic, techniques=sorted(sess.ctx.techniques),
                   exposure=round(sess.exposure, 3), interactions=sess.log)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")


async def serve(host: str, port: int, server: HoneypotServer):
    srv = await asyncio.start_server(server.handle, host, port)
    log.info("SAGE-Pot listening on %s:%d", host, port)
    async with srv:
        await srv.serve_forever()


def main():
    ap = argparse.ArgumentParser(description="SAGE-Pot live Modbus/TCP honeypot")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5020)
    ap.add_argument("--config", default="SAGE")
    ap.add_argument("--qtable", default=None, help="learned Q-table (.npy) to deploy")
    ap.add_argument("--learn", action="store_true", help="keep learning online")
    ap.add_argument("--log", default="logs/sessions.jsonl")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="model seconds per wall second (use the same value on the attacker)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(serve(a.host, a.port, HoneypotServer(a.config, qtable=a.qtable, log_path=a.log, learn=a.learn,
                                                          time_scale=a.time_scale)))


if __name__ == "__main__":
    main()
