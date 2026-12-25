"""E9 -- live validation over real Modbus/TCP sockets.

1. Starts the SAGE-Pot asyncio server (deploying the Q-table learned in E1, seed 0).
2. Runs SEAM campaigns against it through real TCP connections.
3. Checks interoperability with an independent Modbus stack (pymodbus client).
4. Reports per-request processing overhead and wire RTTs.

    python experiments/live_validation.py
"""
from __future__ import annotations

import asyncio
import json
import os
import pickle
import statistics
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from sagepot.live_attack import run_live  # noqa: E402
from sagepot.server import HoneypotServer  # noqa: E402

PORT = 5020
TIME_SCALE = 1.0      # real time: wire RTTs are not inflated by a demo speed-up


def start_server(server: HoneypotServer):
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    async def main():
        srv = await asyncio.start_server(server.handle, "127.0.0.1", PORT)
        ready.set()
        async with srv:
            await srv.serve_forever()

    th = threading.Thread(target=lambda: loop.run_until_complete(main()), daemon=True)
    th.start()
    ready.wait(5)
    return loop


def pymodbus_interop():
    try:
        from pymodbus.client import ModbusTcpClient
    except ImportError:
        return {"available": False}
    c = ModbusTcpClient("127.0.0.1", port=PORT, timeout=3)
    assert c.connect()
    out = {"available": True}
    import pymodbus
    out["pymodbus_version"] = pymodbus.__version__
    kw = {}
    import inspect
    sig = inspect.signature(c.read_holding_registers).parameters
    unit_kw = "device_id" if "device_id" in sig else ("slave" if "slave" in sig else "unit")
    kw[unit_kw] = 1
    r = c.read_holding_registers(0, count=8, **kw)
    out["read_holding_ok"] = not r.isError()
    out["holding_0_7"] = list(r.registers) if not r.isError() else None
    r = c.read_input_registers(0, count=6, **kw)
    out["read_input_ok"] = not r.isError()
    out["sensors"] = list(r.registers) if not r.isError() else None
    r = c.read_coils(0, count=13, **kw)
    out["read_coils_ok"] = not r.isError()
    r = c.write_register(4, 160, **kw)
    out["write_register_ok"] = not r.isError()
    r = c.write_coil(0, True, **kw)
    out["write_coil_ok"] = not r.isError()
    try:
        r = c.read_device_information(**kw)
        out["device_id_ok"] = not r.isError()
        out["device_id"] = {k: v.decode() for k, v in r.information.items()} if not r.isError() else None
    except Exception as exc:  # pragma: no cover - API differences across versions
        out["device_id_ok"] = f"skipped: {exc}"
    c.close()
    return out


def main():
    qpath = os.path.join(ROOT, "results", "raw", "core__SAGE__0.pkl")
    qfile = None
    if os.path.exists(qpath):
        with open(qpath, "rb") as fh:
            q = pickle.load(fh)["q"]
        qfile = os.path.join(ROOT, "results", "sage_q.npy")
        np.save(qfile, q)
    server = HoneypotServer("SAGE", seed=0, qtable=qfile,
                            log_path=os.path.join(ROOT, "logs", "live_sessions.jsonl"), time_scale=TIME_SCALE)
    start_server(server)
    report = {"time_scale": TIME_SCALE, "qtable": bool(qfile)}
    report["interop"] = pymodbus_interop()

    sessions = []
    all_rtts = []
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    combos = [(c, p, sd) for c in ("ukraine2015", "industroyer2016", "triton2017", "frostygoop2024", "ukraine2022")
              for p in ("scripted", "opportunistic", "apt") for sd in range(2)]
    with ThreadPoolExecutor(len(combos)) as ex:      # all sessions concurrently
        futs = [ex.submit(run_live, "127.0.0.1", PORT, c, p, sd, TIME_SCALE) for c, p, sd in combos]
        results = [f.result() for f in futs]
    for (camp, prof, seed), (res, rtts) in zip(combos, results):
                all_rtts += rtts
                sessions.append(dict(campaign=camp, profile=prof, seed=seed, exit=res.exit_reason,
                                     stages=f"{res.stages_completed}/{res.stages_total}",
                                     completion=res.stages_completed / res.stages_total,
                                     max_tactic=res.max_true_tactic, requests=res.n_requests,
                                     suspicion=round(res.suspicion, 3)))
    report["wall_time_s"] = round(time.time() - t0, 1)
    report["concurrent_sessions"] = len(combos)
    report["sessions"] = sessions
    proc = np.array(server.stats["proc_us"])
    rt = np.array(all_rtts) * 1e3
    report["processing_us"] = dict(n=int(proc.size), mean=float(proc.mean()), median=float(np.median(proc)),
                                   p95=float(np.percentile(proc, 95)), p99=float(np.percentile(proc, 99)),
                                   max=float(proc.max()))
    report["wire_rtt_ms"] = dict(mean=float(rt.mean()), median=float(np.median(rt)),
                                 p95=float(np.percentile(rt, 95)))
    report["summary"] = dict(
        n_sessions=len(sessions),
        detected=sum(s["exit"] == "detected" for s in sessions),
        mean_completion=statistics.fmean(s["completion"] for s in sessions),
        mean_max_tactic=statistics.fmean(s["max_tactic"] for s in sessions),
        total_requests=int(proc.size))
    out = os.path.join(ROOT, "results", "live_validation.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "sessions"}, indent=2))


if __name__ == "__main__":
    main()
