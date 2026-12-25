"""Run a SEAM adversary campaign against a live Modbus/TCP endpoint.

    python -m sagepot.live_attack --host 127.0.0.1 --port 5020 --campaign triton2017 --profile apt

``--time-scale`` (model seconds per wall second, must match the server) speeds
up a campaign for demonstrations; RTTs are measured on the wire and converted
to model time.  Use only against systems you own.
"""
from __future__ import annotations

import argparse
import random
import socket
import struct
import time
from typing import Optional

from . import modbus as mb
from .attacker import CAMPAIGNS, PROFILES, Adversary, sample_profile


def _recv_adu(sock: socket.socket) -> Optional[bytes]:
    hdr = b""
    while len(hdr) < 7:
        chunk = sock.recv(7 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    length = struct.unpack(">H", hdr[4:6])[0]
    body = b""
    while len(body) < length - 1:
        chunk = sock.recv(length - 1 - len(body))
        if not chunk:
            return None
        body += chunk
    return hdr + body


def run_live(host: str, port: int, campaign: str, profile: str, seed: int = 0, time_scale: float = 1.0,
             timeout: float = 3.0, verbose: bool = False):
    rng = random.Random(seed)
    adv = Adversary(campaign, sample_profile(PROFILES[profile], rng), rng)
    gen = adv.run()
    rtts = []
    with socket.create_connection((host, port), timeout=timeout) as sock:
        tid = 0
        try:
            op = next(gen)
            while True:
                time.sleep(op.think / time_scale)
                tid = (tid + 1) & 0xFFFF
                t0 = time.perf_counter()
                sock.sendall(mb.build_adu(tid, op.unit, op.pdu))
                try:
                    adu = _recv_adu(sock)
                except socket.timeout:
                    adu = None
                rtt = time.perf_counter() - t0
                rtts.append(rtt)
                rtt_model = (rtt if adu else timeout) * time_scale
                resp = mb.parse_adu(adu)[2] if adu else None
                if verbose:
                    print(f"  tactic={op.tactic:2d} {op.technique} fc={op.pdu[0]:#04x} rtt={rtt * 1e3:8.2f} ms "
                          f"{'EXC' if resp and resp[0] & 0x80 else 'ok' if resp else 'timeout'}")
                op = gen.send((resp, rtt_model))
        except StopIteration as stop:
            res = stop.value
    return res, rtts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5020)
    ap.add_argument("--campaign", default="ukraine2015", choices=sorted(CAMPAIGNS))
    ap.add_argument("--profile", default="apt", choices=sorted(PROFILES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    res, rtts = run_live(a.host, a.port, a.campaign, a.profile, a.seed, a.time_scale, verbose=a.verbose)
    print(f"campaign={res.campaign} profile={res.profile} exit={res.exit_reason} "
          f"stages={res.stages_completed}/{res.stages_total} max_tactic={res.max_true_tactic} "
          f"requests={res.n_requests} suspicion={res.suspicion:.2f} cues={ {k: round(v, 2) for k, v in res.cues.items()} }")


if __name__ == "__main__":
    main()
