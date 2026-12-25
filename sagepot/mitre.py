"""MITRE ATT&CK for ICS tactics, techniques and MITRE Engage activities used by SAGE-Pot."""

TACTICS = [
    "Initial Access",              # 1
    "Execution",                   # 2
    "Persistence",                 # 3
    "Privilege Escalation",        # 4
    "Evasion",                     # 5
    "Discovery",                   # 6
    "Lateral Movement",            # 7
    "Collection",                  # 8
    "Command and Control",         # 9
    "Inhibit Response Function",   # 10
    "Impair Process Control",      # 11
    "Impact",                      # 12
]
N_TACTICS = len(TACTICS)
IMPACT = 12

IA, EXE, PER, PRIV, EVA, DIS, LAT, COL, C2, IRF, IPC, IMP = range(1, 13)


def tactic_name(idx: int) -> str:
    return TACTICS[idx - 1]


# Technique id -> (name, tactic index) -- subset observable over Modbus/TCP
TECHNIQUES = {
    "T0883": ("Internet Accessible Device", IA),
    "T0871": ("Execution through API", EXE),
    "T0889": ("Modify Program", PER),
    "T0890": ("Exploitation for Privilege Escalation", PRIV),
    "T0858": ("Change Operating Mode", EVA),
    "T0846": ("Remote System Discovery", DIS),
    "T0888": ("Remote System Information Discovery", DIS),
    "T0886": ("Remote Services", LAT),
    "T0801": ("Monitor Process State", COL),
    "T0861": ("Point & Tag Identification", COL),
    "T0869": ("Standard Application Layer Protocol", C2),
    "T0878": ("Alarm Suppression", IRF),
    "T0838": ("Modify Alarm Settings", IRF),
    "T0816": ("Device Restart/Shutdown", IRF),
    "T0836": ("Modify Parameter", IPC),
    "T0855": ("Unauthorized Command Message", IPC),
    "T0831": ("Manipulation of Control", IMP),
    "T0879": ("Damage to Property", IMP),
}

# Deception actions (aligned with MITRE Engage activities)
ACTIONS = ["Allow", "Block", "Delay", "Jitter", "Modify", "Inject", "Restore"]
A_ALLOW, A_BLOCK, A_DELAY, A_JITTER, A_MODIFY, A_INJECT, A_RESTORE = range(7)
N_ACTIONS = len(ACTIONS)

ENGAGE_MAP = {  # MITRE Engage activity each action instantiates
    "Allow": "Network Manipulation (pass-through)",
    "Block": "Network Manipulation (deny)",
    "Delay": "Network Manipulation (latency)",
    "Jitter": "Network Manipulation (timing realism)",
    "Modify": "Information Manipulation",
    "Inject": "Lures",
    "Restore": "Artifact Diversity (state reset)",
}
