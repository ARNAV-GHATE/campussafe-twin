"""Agentic cybersecurity framework for the CampusSafe robotic digital twin.

A team of autonomous security agents runs alongside the robot's decision loop
and defends it with the World Model and the Next-Concept Modeling (NCM)
planner as tools. The team follows a detect -> diagnose -> respond -> recover
loop, and every step is written to a shared blackboard (audit trail):

    SentinelAgent   detect     sensor gateway (crypto + onboard cross-check +
                               world-model plausibility), command sentinel
                               (robot-side safety re-check + NCM intent support
                               + world-model consequence check), text firewall
                               against prompt injection
    AnalystAgent    diagnose   fuses alerts into incidents, classifies them
                               (MITRE ATT&CK for ICS / OWASP LLM ids), keeps a
                               confidence per incident, accepts feedback from
                               the robot's own sensors (false positives)
    ResponderAgent  contain    per-incident playbooks: NCM safe-mode autonomy
                               (suspicious commands are replaced by the robot's
                               own NCM plan), text-channel quarantine,
                               escalation to campus police / the SOC
    RecoveryAgent   recover    key rotation after a credential compromise,
                               rollback of false alarms once the robot confirms
                               a quarantined hazard is real, trust re-admission
                               with probation
    SecurityCoordinator        runs the loop, resolves priorities (safety
                               first), exposes metrics and the incident report

Modules
    blackboard.py   Alert, Incident, Blackboard (shared memory + audit log)
    sentinel.py     CommandSentinel, TextFirewall
    agents.py       Analyst, Responder, Recovery, SecurityCoordinator
    tools.py        World Model + NCM tool adapter (needs PyTorch)

Used by core/episode.py with defense="agentic" and by the ROS 2 nodes with
defense:=agentic. Design and results: docs/AGENTIC_CYBERSECURITY.md.
"""
from .agents import SecurityCoordinator  # noqa: F401
from .blackboard import Alert, Blackboard, Incident  # noqa: F401
from .sentinel import CommandSentinel, TextFirewall  # noqa: F401


def tools_factory(model_dir: str | None = None):
    """Zero-arg factory returning a fresh WM + NCM tool adapter per episode (shares the loaded weights)."""
    from .tools import AgentTools, SharedModels
    shared = SharedModels(model_dir)
    return lambda: AgentTools(shared)
