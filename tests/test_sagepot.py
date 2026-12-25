"""Unit and integration tests for SAGE-Pot.   Run:  python -m unittest discover -s tests -v"""
import asyncio
import os
import random
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sagepot import mitre as M  # noqa: E402
from sagepot import modbus as mb  # noqa: E402
from sagepot import plant as P  # noqa: E402
from sagepot.agent import QAgent, QConfig, base_reward, make_encoder  # noqa: E402
from sagepot.attacker import CAMPAIGNS, PROFILES, Adversary, sample_profile  # noqa: E402
from sagepot.configs import make  # noqa: E402
from sagepot.honeypot import EngineConfig, HoneypotEngine  # noqa: E402
from sagepot.policies import FixedPolicy, RLPolicy  # noqa: E402
from sagepot.sim import run_episode  # noqa: E402


def call(engine, sess, pdu, now, unit=1):
    out, lat, info = engine.handle(sess, mb.build_adu(1, unit, pdu), now)
    return (mb.parse_adu(out)[2] if out else None), lat, info


class TestModbusCodec(unittest.TestCase):
    def test_adu_roundtrip(self):
        pdu = mb.req_read(mb.FC_READ_HOLDING, 10, 5)
        tid, unit, back = mb.parse_adu(mb.build_adu(42, 3, pdu))
        self.assertEqual((tid, unit, back), (42, 3, pdu))

    def test_split_frames_stream(self):
        a = mb.build_adu(1, 1, mb.req_read(3, 0, 2))
        b = mb.build_adu(2, 1, mb.req_write_coil(0, True))
        buf = bytearray(a + b[:5])
        self.assertEqual(mb.split_frames(buf), [a])
        buf.extend(b[5:])
        self.assertEqual(mb.split_frames(buf), [b])

    def test_parse_requests(self):
        r = mb.parse_request(mb.req_write_regs(100, [1, 2, 3]))
        self.assertEqual((r.fc, r.address, r.count, r.values), (0x10, 100, 3, [1, 2, 3]))
        r = mb.parse_request(mb.req_write_coils(0, [True, False, True]))
        self.assertEqual(r.values, [1, 0, 1])
        r = mb.parse_request(mb.req_rw_regs(20, 2, 21, [7]))
        self.assertEqual((r.address, r.count, r.write_address, r.values), (20, 2, 21, [7]))

    def test_bits(self):
        bits = [True, False, True, True, False, False, False, False, True]
        self.assertEqual(mb.unpack_bits(mb.pack_bits(bits), len(bits)), bits)


class TestPlant(unittest.TestCase):
    def test_physics_pump_raises_level(self):
        p = P.WaterPlant(seed=1)
        p.write_reg(P.H_CTRL_MODE, P.MODE_MANUAL)
        p.write_coil(P.C_VALVE, False)
        p.write_coil(P.C_PUMP, True)
        p.level = 200
        p.advance(10)
        self.assertAlmostEqual(p.level, 200 + 10 * P.PUMP_RATE_CM_S, delta=1.0)

    def test_pressure_consistent_with_level(self):
        p = P.WaterPlant(seed=2)
        v = p.inputs()
        self.assertLess(abs(v[P.I_PRESSURE] - P.pressure_from_level(v[P.I_LEVEL])), 4)

    def test_protections(self):
        p = P.WaterPlant(seed=3)
        self.assertFalse(p.write_coil(P.C_SIS_EN, False))       # key switch
        self.assertFalse(p.write_reg(P.H_RUN_MODE, P.RUN_PROGRAM))
        p.write_reg(P.H_SP_HIGH, 495)
        self.assertEqual(p.hr[P.H_SP_HIGH], P.SAFE_SP_RANGE[1])   # clamped
        self.assertFalse(p.download_allowed())

    def test_write_reports_whether_it_took_effect(self):
        p = P.WaterPlant(seed=3)
        self.assertTrue(p.write_reg(P.H_SP_HIGH, 430))
        self.assertFalse(p.write_reg(P.H_SP_HIGH, 495))          # clamped
        self.assertFalse(p.write_reg(P.H_PASSWORD, 1))           # wrong password
        self.assertEqual(p.hr[P.H_ACCESS], 0)
        self.assertTrue(p.write_reg(P.H_PASSWORD, p.password))
        self.assertEqual(p.hr[P.H_ACCESS], 1)

    def test_sis_trips_pump(self):
        p = P.WaterPlant(seed=4)
        p.write_reg(P.H_CTRL_MODE, P.MODE_MANUAL)
        p.write_coil(P.C_VALVE, False)
        p.write_coil(P.C_PUMP, True)
        p.advance(400)
        self.assertLessEqual(p.level, p.hr[P.H_ALARM_HI] + 1)

    def test_shadow_twin_is_unprotected_but_physical(self):
        p = P.WaterPlant(seed=5)
        s = p.clone(protections=False)
        self.assertTrue(s.write_coil(P.C_SIS_EN, False))
        s.write_reg(P.H_CTRL_MODE, P.MODE_MANUAL)
        s.write_coil(P.C_VALVE, False)
        s.write_coil(P.C_PUMP, True)
        s.advance(400)
        self.assertGreater(s.level, 470)                         # overflows without SIS
        self.assertTrue(p.sis_en)                                # honest twin untouched


class TestMapper(unittest.TestCase):
    def test_tactics(self):
        eng = HoneypotEngine(FixedPolicy(M.A_ALLOW))
        s = eng.new_session(0)
        seq = [(mb.req_read(3, 0, 1), M.IA), (mb.req_device_id(), M.DIS), (mb.req_read(4, 0, 6), M.COL),
               (mb.req_write_reg(P.H_PASSWORD, 1234), M.PRIV), (mb.req_write_reg(P.H_RUN_MODE, 2), M.EVA),
               (mb.req_program(mb.PRG_START_DOWNLOAD), M.PER), (mb.req_write_coil(P.C_SIS_EN, False), M.IRF),
               (mb.req_write_coil(P.C_PUMP, True), M.IPC), (mb.req_write_reg(P.H_SP_HIGH, 495), M.IMP),
               (mb.req_rw_regs(20, 1, 20, [5]), M.C2)]
        for i, (pdu, want) in enumerate(seq):
            _, _, info = call(eng, s, pdu, i)
            self.assertEqual(info.tactic, want, f"step {i}")
        _, _, info = call(eng, s, mb.req_read(1, 0, 3), 20, unit=2)
        self.assertEqual(info.tactic, M.LAT)


class TestDeception(unittest.TestCase):
    def _feign_sis(self, guard):
        eng = HoneypotEngine(FixedPolicy(M.A_MODIFY), EngineConfig(guard=guard), seed=1)
        s = eng.new_session(0)
        call(eng, s, mb.req_read(3, 0, 1), 0)
        call(eng, s, mb.req_write_coil(P.C_SIS_EN, False), 1)
        resp, _, _ = call(eng, s, mb.req_read(mb.FC_READ_COILS, 0, 13), 2)
        return eng, s, mb.parse_response(resp, mb.Request(1, 0, 13))

    def test_modify_feigns_success_both_modes(self):
        for guard in (True, False):
            _, _, r = self._feign_sis(guard)
            self.assertEqual(r.values[P.C_SIS_EN], 0, f"guard={guard}")

    def test_shadow_twin_keeps_physics_consistent(self):
        eng, s, _ = self._feign_sis(True)
        call(eng, s, mb.req_write_reg(P.H_CTRL_MODE, 1), 3)
        call(eng, s, mb.req_write_coils(P.C_PUMP, [True, False]), 4)
        resp, _, _ = call(eng, s, mb.req_read(4, 0, 6), 200)
        v = mb.parse_response(resp, mb.Request(4, 0, 6)).values
        self.assertGreater(v[P.I_LEVEL], 470)
        self.assertLess(abs(v[P.I_PRESSURE] - P.pressure_from_level(v[P.I_LEVEL])), 4)

    def test_guarded_modify_feigns_password_and_setpoint(self):
        for write, addr, want in (((P.H_PASSWORD, 1), P.H_ACCESS, 2), ((P.H_SP_HIGH, 495), P.H_SP_HIGH, 495)):
            eng = HoneypotEngine(FixedPolicy(M.A_MODIFY), seed=1)
            s = eng.new_session(0)
            _, _, info = call(eng, s, mb.req_write_reg(*write), 0)
            self.assertTrue(info.feigned)
            resp, _, _ = call(eng, s, mb.req_read(3, addr, 1), 1)
            self.assertEqual(mb.parse_response(resp, mb.Request(3, addr, 1)).values, [want])
            self.assertEqual(s.honest.hr[P.H_ACCESS], 0)

    def test_every_implausible_success_is_charged(self):
        pol = FixedPolicy(M.A_MODIFY)
        eng = HoneypotEngine(pol, seed=1)
        s = eng.new_session(0)
        _, _, first = call(eng, s, mb.req_write_coil(P.C_SIS_EN, False), 0)
        _, _, second = call(eng, s, mb.req_write_reg(P.H_RUN_MODE, P.RUN_PROGRAM), 1)
        _, _, fine = call(eng, s, mb.req_write_reg(P.H_CTRL_MODE, 1), 2)      # a real PLC accepts this
        pol.action = M.A_JITTER                                               # shadow still answers
        _, _, passed = call(eng, s, mb.req_write_coil(P.C_SIS_EN, True), 3)
        for info in (first, second, passed):
            self.assertTrue(info.feigned)
            self.assertGreater(info.exposure_delta, 0.02)
        self.assertFalse(fine.feigned)
        self.assertLessEqual(fine.exposure_delta, 0)

    def test_lure_persona_names_one_device(self):
        eng = HoneypotEngine(FixedPolicy(M.A_INJECT), seed=1)
        s = eng.new_session(0)
        for pdu in (mb.req_device_id(), mb.req_report_id(), mb.req_program(mb.PRG_READ_INFO)):
            resp, _, _ = call(eng, s, pdu, 0)
            self.assertIn(b"ALC-SIS3000", resp)

    def test_block_returns_exception(self):
        eng = HoneypotEngine(FixedPolicy(M.A_BLOCK))
        s = eng.new_session(0)
        resp, _, _ = call(eng, s, mb.req_read(3, 0, 2), 0)
        self.assertTrue(resp[0] & 0x80)

    def test_delay_latency_bounded(self):
        eng = HoneypotEngine(FixedPolicy(M.A_DELAY))
        s = eng.new_session(0)
        _, lat, _ = call(eng, s, mb.req_read(3, 0, 2), 0)
        self.assertTrue(0.5 <= lat <= 2.1)

    def test_static0_limited_fc(self):
        eng = HoneypotEngine(FixedPolicy(), EngineConfig(profile="static0"))
        s = eng.new_session(0)
        resp, _, _ = call(eng, s, mb.req_device_id(), 0)
        self.assertEqual(resp, mb.resp_exception(mb.FC_MEI, mb.EXC_ILLEGAL_FUNCTION))


class TestAgentAndAttacker(unittest.TestCase):
    def test_base_reward(self):
        self.assertEqual(base_reward(5, 12), 13)
        self.assertEqual(base_reward(5, 8), 8)
        self.assertEqual(base_reward(8, 6), 1)

    def test_encoder_parent(self):
        enc = make_encoder("rich")
        s = enc.encode(7, 3, 0, 1, 1)
        self.assertEqual(enc.parent(s), 6)

    def test_state_sees_the_shadow_twin(self):
        pol = RLPolicy("shadow", seed=0)
        eng = HoneypotEngine(pol, seed=1)
        pol.freeze(True)
        pol.agent.q[:, M.A_MODIFY] = 1.0
        s = eng.new_session(0)
        call(eng, s, mb.req_write_coil(P.C_SIS_EN, False), 0)                # first request: Initial Access
        self.assertTrue(s.shadow_active)
        self.assertEqual(pol._pending[0], pol.enc.encode(M.IA, shadow=0))    # state seen before the fork
        call(eng, s, mb.req_write_reg(P.H_RUN_MODE, P.RUN_PROGRAM), 1)
        self.assertEqual(pol._pending[0], pol.enc.encode(M.EVA, shadow=1))

    def test_q_update(self):
        ag = QAgent(2, QConfig(visit_decay=0.0, alpha=0.5))
        ag.update(0, 1, 10.0, None, True)
        self.assertAlmostEqual(ag.q[0, 1], 5.0)

    def test_lambda_returns_credit_earlier_actions(self):
        for trace, first in ((0.0, 0.0), (1.0, 9.0)):
            ag = QAgent(3, QConfig(visit_decay=0.0, alpha=1.0, trace=trace))
            ag.update(0, 1, 0.0, 1, False)
            ag.update(1, 2, 10.0, None, True)
            self.assertAlmostEqual(ag.q[0, 1], first)
            self.assertAlmostEqual(ag.q[1, 2], 10.0)

    def test_freeze_fills_unvisited_states(self):
        pol = RLPolicy("shadow", seed=0)
        a, b, c = (pol.enc.encode(M.DIS, shadow=0), pol.enc.encode(M.DIS, shadow=1), pol.enc.encode(M.COL, shadow=1))
        pol.agent.update(a, M.A_JITTER, 5.0, None, True)
        pol.freeze(True)
        self.assertEqual(pol.agent.act(b), M.A_JITTER)                       # borrowed from the same tactic
        self.assertFalse(pol.agent.q[c].any())                               # nothing to borrow from

    def test_static0_detected_by_signature(self):
        rng = random.Random(0)
        eng = HoneypotEngine(FixedPolicy(), EngineConfig(profile="static0"))
        det = [run_episode(eng, "ukraine2015", "apt", rng).detected for _ in range(30)]
        self.assertGreater(sum(det), 5)

    def test_all_campaigns_run(self):
        rng = random.Random(1)
        eng, _ = make("SAGE", 0)
        for camp in CAMPAIGNS:
            for prof in PROFILES:
                m = run_episode(eng, camp, prof, rng)
                self.assertIn(m.exit_reason, {"completed", "detected", "bored", "stalled", "max_steps"})
                self.assertGreaterEqual(m.max_tactic, 1)


class TestLiveServer(unittest.TestCase):
    PORT = 5029

    @classmethod
    def setUpClass(cls):
        from sagepot.server import HoneypotServer
        cls.server = HoneypotServer("Static1", log_path=None, time_scale=20.0)
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        async def main():
            srv = await asyncio.start_server(cls.server.handle, "127.0.0.1", cls.PORT)
            ready.set()
            async with srv:
                await srv.serve_forever()

        threading.Thread(target=lambda: loop.run_until_complete(main()), daemon=True).start()
        ready.wait(5)

    def test_live_campaign(self):
        from sagepot.live_attack import run_live
        res, rtts = run_live("127.0.0.1", self.PORT, "industroyer2016", "scripted", time_scale=20.0)
        self.assertGreater(res.n_requests, 5)
        self.assertEqual(len(rtts), res.n_requests)

    def test_pymodbus_interop(self):
        try:
            from pymodbus.client import ModbusTcpClient
        except ImportError:
            self.skipTest("pymodbus not installed")
        import inspect
        c = ModbusTcpClient("127.0.0.1", port=self.PORT, timeout=3)
        self.assertTrue(c.connect())
        sig = inspect.signature(c.read_holding_registers).parameters
        kw = {"device_id" if "device_id" in sig else ("slave" if "slave" in sig else "unit"): 1}
        r = c.read_input_registers(0, count=6, **kw)
        self.assertFalse(r.isError())
        self.assertEqual(len(r.registers), 6)
        self.assertFalse(c.write_register(4, 160, **kw).isError())
        c.close()


if __name__ == "__main__":
    unittest.main()


class TestDashboard(unittest.TestCase):
    """Starts the dashboard (two honeypots + web API) on spare ports and runs one attack through it."""
    HTTP, SAGE, BASE = 8099, 5038, 5039

    @classmethod
    def setUpClass(cls):
        from sagepot import dashboard
        loop = asyncio.new_event_loop()
        cls.ready = asyncio.Event()

        def run():
            asyncio.set_event_loop(loop)
            cls.ready = asyncio.Event()
            loop.run_until_complete(dashboard.serve("127.0.0.1", cls.HTTP, {"sage": cls.SAGE, "base": cls.BASE},
                                                    ready=cls.ready))

        threading.Thread(target=run, daemon=True).start()
        for _ in range(200):
            if getattr(cls.ready, "is_set", lambda: False)():
                break
            time.sleep(0.05)

    def _get(self, path):
        import json
        import urllib.request
        with urllib.request.urlopen(f"http://127.0.0.1:{self.HTTP}{path}", timeout=5) as r:
            return json.loads(r.read())

    def _post(self, path, body):
        import json
        import urllib.request
        req = urllib.request.Request(f"http://127.0.0.1:{self.HTTP}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    def test_page_meta_and_attack(self):
        import urllib.request
        with urllib.request.urlopen(f"http://127.0.0.1:{self.HTTP}/", timeout=5) as r:
            self.assertIn(b"SAGE-Pot", r.read())
        meta = self._get("/api/meta")
        self.assertEqual(len(meta["tactics"]), 12)
        self.assertEqual(len(meta["campaigns"]), 5)
        self.assertTrue(self._post("/api/attack", {"campaign": "industroyer2016", "profile": "scripted",
                                                   "speed": 50, "seed": 7})["ok"])
        for _ in range(300):
            st = self._get("/api/state")
            if not st["running"]:
                break
            time.sleep(0.2)
        self.assertFalse(st["running"])
        for hp in st["honeypots"]:
            s = hp["session"]
            self.assertIsNotNone(s)
            self.assertGreater(s["n_events"], 5)
            self.assertIn(s["attacker"]["exit"], {"completed", "detected", "bored", "stalled", "max_steps"})
            self.assertTrue(all("command" in e and "action" in e for e in s["events"]))
