# SAGE-Pot

A reinforcement-learning honeypot for industrial control systems. It speaks Modbus/TCP and imitates the controller
(PLC) of a small water station, so attackers reveal how they work without touching real equipment.

When an attacker sends a command that a real controller would refuse, SAGE-Pot can fork its plant simulation, apply the
command to the copy, and show the attacker that copy from then on. Later sensor readings come from the same physics, so
they agree with the faked success. A Q-learning agent decides how to answer each request.

This is a research prototype built as a four-person academic project. All attackers in the results below are simulated.

## How it works

```
Attacker -> Proxy -> Tactic mapper -> Q-learning agent -> Deception engine -> reply
            features  MITRE ATT&CK     picks 1 of 7        honest plant or
                      for ICS          actions             shadow copy
```

The project builds on Lin et al. [1] and adds three things:

- **Consistency guard:** a shadow copy of the plant, one stable device identity, and PLC-like response times.
- **SAIR reward:** pays for new attack stages, new techniques and captured payloads, and subtracts a penalty for looking
  suspicious.
- **SEAM attacker model:** simulated attackers who check whether their commands worked, look for signs of a honeypot, and
  leave when suspicious or bored.

## Results

Averages over five simulated campaigns, three attacker profiles and 10 random seeds.

| Honeypot | Attack stages completed | Sessions detected |
|---|---|---|
| **SAGE-Pot** | **91.8%** | **3.9%** |
| Lin et al., small agent (our re-implementation) | 67.4% | 8.0% |
| Lin et al., large agent (our re-implementation) | 70.4% | 2.8% |
| Hand-written rules on our simulated plant | 95.3% | 4.5% |

*Completed* is the share of planned stages the attacker believes succeeded; higher means more of the attack is observed.
*Detected* is the share of sessions in which the attacker recognises the honeypot.

- The gain in completion over both Lin et al. agents is statistically significant. The difference in detection is not.
- Hand-written rules complete slightly more stages than the learned agent. Most of the gain comes from the shadow plant.
- On 20 campaigns generated after the design was frozen, SAGE-Pot reached 93.8% completion and 8.6% detection.
- In a live local TCP test, 2 of 30 simulated sessions detected it. Median processing time was 0.21 ms per request, not
  counting the deliberate PLC-like delay.

## Getting started

Requires Python 3.10 or later. No GPU is needed.

```bash
git clone https://github.com/ray2616/sage-pot.git
cd sage-pot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover -s tests
```

### Live dashboard

```bash
python -m sagepot.dashboard
```

Open <http://127.0.0.1:8080>. The dashboard sends the same simulated attacker to SAGE-Pot and to the Lin et al. small
agent, side by side. The first start trains both agents, which took about 20 seconds on our machine. If port 8080 is busy, add
`--http-port 8090`.

### Server and attacker in separate terminals

Start the dashboard once first, because it saves the trained agent used here. Then stop it and run:

```bash
python -m sagepot.server --qtable results/dashboard/q_SAGE.npy --time-scale 2
python -m sagepot.live_attack --campaign ukraine2022 --profile apt --time-scale 2
```

An attack takes about a minute. Use the same `--time-scale` for both, and keep it low: at high values, small timing delays are
magnified and the attacker treats them as suspicious.

### Reproducing the experiments

```bash
python experiments/run_all.py            # about 20 minutes on a 12-core CPU
python experiments/fresh_campaigns.py
python experiments/live_validation.py
python experiments/analyze.py            # statistics, tables and figures
```

Output goes to `results/` and `paper/`, which are not included in this repository.

## Repository layout

| Path | Contents |
|---|---|
| `sagepot/` | Honeypot engine, plant simulation, Modbus codec, agent, attacker model, live server and dashboard |
| `experiments/` | Scripts for the full study and its analysis |
| `tests/` | 30 automated tests |

## Limitations

- The attackers are a model we wrote ourselves. The system has not been tested against real intruders.
- The plant is a simplified simulation and is not calibrated to a real station.
- Every new connection gets a new plant, which a reconnecting attacker could notice.
- The server has no connection limit or idle timeout, so it is not ready for exposure to the internet.

## Responsible use

SAGE-Pot never connects to real equipment. Use the attacker scripts only against systems you own or have permission to
test.

## Reference

[1] Y.-D. Lin, R. Mankaev, D. Sudyana, Y.-C. Lai and R.-H. Hwang, "Reinforcement Learning-Driven Honeypots: Tactic-Based
Defense for Industrial Control Systems," *IEEE Transactions on Machine Learning in Communications and Networking*, vol. 4,
pp. 760–779, 2026. [doi:10.1109/TMLCN.2026.3684465](https://doi.org/10.1109/TMLCN.2026.3684465)
