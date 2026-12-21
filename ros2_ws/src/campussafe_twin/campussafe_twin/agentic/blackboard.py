"""Shared memory of the security agents: alerts, incidents and an audit log.

Every agent reads and writes the blackboard; nothing is passed agent-to-agent
directly. This keeps each decision explainable after the fact: the audit log
says which agent did what, when, and why.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Incident categories -> (technique id, short name). ATT&CK for ICS for the
# robot's control/telemetry channels, OWASP Top 10 for LLM applications for
# the language-model agent.
CATEGORIES = {
    "spoofed_sensor_data": ("ATT&CK-ICS T0856", "Spoof Reporting Message (compromised sensor / BMS)"),
    "network_tampering":   ("ATT&CK-ICS T0856", "Forged or replayed sensor messages"),
    "denial_of_service":   ("ATT&CK-ICS T0814", "Denial of Service on the sensor feed"),
    "command_injection":   ("ATT&CK-ICS T0855", "Unauthorized Command Message (no key)"),
    "stolen_credentials":  ("ATT&CK-ICS T0855", "Unauthorized Command Message with a stolen key"),
    "prompt_injection":    ("OWASP LLM01", "Prompt injection into the robot's language-model agent"),
}


@dataclass
class Alert:
    t: float
    agent: str           # which agent raised it
    channel: str         # sensor | command | text
    kind: str            # e.g. quarantine, contradiction, bad_mac, replay, invalid_command, intent_anomaly
    detail: str
    severity: float = 1.0   # evidence weight (1 = one weak alarm, 3 = conclusive on its own)
    node: str | None = None
    explained: bool = False  # set by the recovery agent when the robot's own sensors explain it away


@dataclass
class Incident:
    id: int
    category: str
    channel: str
    opened: float
    alerts: list = field(default_factory=list)
    evidence: float = 0.0         # live: alert weights in the last 60 s
    peak: float = 0.0             # highest evidence reached (what the report and escalation use)
    status: str = "open"          # open -> contained -> recovered | false_positive
    actions: list = field(default_factory=list)
    contained_at: float | None = None
    recovered_at: float | None = None
    escalated_at: float | None = None

    @property
    def technique(self) -> str:
        return CATEGORIES[self.category][0]

    @property
    def confidence(self) -> float:
        """1 - exp(-peak evidence / 2): one conclusive alert (3) -> 0.78, two -> 0.95."""
        import math
        return round(1.0 - math.exp(-self.peak / 2.0), 3)

    def to_dict(self) -> dict:
        return {"id": self.id, "category": self.category, "technique": self.technique,
                "description": CATEGORIES[self.category][1], "channel": self.channel,
                "opened": self.opened, "confidence": self.confidence, "status": self.status,
                "n_alerts": len(self.alerts), "contained_at": self.contained_at,
                "recovered_at": self.recovered_at, "escalated_at": self.escalated_at,
                "actions": list(self.actions)}


class Blackboard:
    def __init__(self):
        self.alerts: list[Alert] = []
        self.incidents: list[Incident] = []
        self.audit: list[dict] = []
        self._seen = 0                       # alerts the analyst has processed

    def post(self, alert: Alert) -> None:
        self.alerts.append(alert)
        self.log(alert.t, alert.agent, f"alert:{alert.kind}", alert.detail)

    def new_alerts(self) -> list[Alert]:
        a = self.alerts[self._seen:]
        self._seen = len(self.alerts)
        return a

    def log(self, t: float, agent: str, action: str, detail: str) -> None:
        self.audit.append({"t": round(t, 1), "agent": agent, "action": action, "detail": detail})

    def open_incident(self, category: str, channel: str, t: float) -> Incident:
        for inc in self.incidents:
            if inc.category == category and inc.status in ("open", "contained"):
                return inc
        inc = Incident(len(self.incidents) + 1, category, channel, round(t, 1))
        self.incidents.append(inc)
        self.log(t, "analyst", "open_incident", f"#{inc.id} {category} ({inc.technique})")
        return inc

    def active(self, category: str | None = None) -> list[Incident]:
        return [i for i in self.incidents if i.status in ("open", "contained")
                and (category is None or i.category == category)]
