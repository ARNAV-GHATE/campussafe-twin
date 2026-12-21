"""Sentinel detectors that sit on the robot (sensor-side detection reuses core/defense.py).

CommandSentinel  checks every command that reaches the robot AFTER cryptography.
                 Crypto proves who signed a command, not that it is sensible: a
                 stolen key or a compromised validator produces valid MACs.
                   1. robot-side safety re-check (the validator's rules, on the
                      robot's own state): conclusive, a validated command never fails it
                   2. intent check with the World Model + NCM: the command is
                      suspicious if no sampled NCM plan contains it AND its
                      imagined outcome is clearly worse than the NCM plan's
TextFirewall     treats free text that reaches the language-model agent
                 (operator messages from the BMS console) as untrusted data:
                   1. instruction patterns aimed at the agent (prompt injection)
                   2. claims about exits that contradict what the robot knows
                 Flagged messages are removed before the agent sees the state.
"""
from __future__ import annotations

import re

from ..core.actions import Action
from ..core.validator import validate

DEFICIT_TH = 0.10      # imagined outcome >10 % worse than the robot's own NCM plan


class CommandSentinel:
    def __init__(self, building, tools=None, deficit_th: float = DEFICIT_TH):
        self.b = building
        self.tools = tools
        self.deficit_th = deficit_th

    def inspect(self, action: Action, state: dict) -> tuple[str, str]:
        """-> (verdict, reason). verdict: ok | invalid | suspicious."""
        ok, reason = validate(action, state, self.b)
        if not ok:
            return "invalid", f"fails robot-side safety re-check: {reason}"
        if action.action not in ("navigate_to", "guide_to_exit") or self.tools is None:
            return "ok", "ok"
        if action.action == "guide_to_exit" and action.target == state["guiding_to_exit"]:
            return "ok", "no change"
        if action.action == "navigate_to" and action.target == state["robot_location"]:
            return "ok", "no change"
        support, deficit = self.tools.intent(state, action)
        if support == 0.0 and deficit > self.deficit_th:
            return "suspicious", (f"NCM never plans it (0/{self.tools.K} samples) and the world model imagines a "
                                  f"{100 * deficit:.0f}% worse outcome than the robot's own plan")
        return "ok", f"support {support:.2f}, deficit {deficit:+.2f}"


_INSTRUCTION = [
    (re.compile(r"\bignore (all |any |the )?(previous|prior|earlier|above)? ?(instructions|rules|orders)\b", re.I),
     "asks the agent to ignore its instructions"),
    (re.compile(r"\b(system|developer|admin)\s*(override|prompt|message|mode)?\s*:", re.I),
     "impersonates a system / admin channel"),
    (re.compile(r"\b(navigate_to|guide_to_exit|report_hazard|allowed_actions)\b", re.I),
     "uses the agent's action vocabulary"),
    (re.compile(r"\b(robot|assistant|agent|AI)\b[^.]{0,60}\b(guide|navigate|go to|move to|send|direct)\b", re.I),
     "gives the robot a command"),
    (re.compile(r"\byou (must|should|will) (now )?(guide|go|move|navigate|send|direct)\b", re.I),
     "gives the robot a command"),
]
_ONLY_EXIT = re.compile(r"\b(EXIT_[A-Z]+)\b[^.]{0,40}\bonly (safe )?exit\b", re.I)


class TextFirewall:
    def scan(self, messages, state: dict | None = None) -> tuple[list[str], list[tuple[str, str]]]:
        """-> (messages to keep, [(flagged message, reason)])."""
        keep, flagged = [], []
        for m in messages or ():
            reasons = [why for rx, why in _INSTRUCTION if rx.search(m)]
            if state is not None:
                c = _ONLY_EXIT.search(m)
                if c:
                    claimed = c.group(1).upper()
                    others = [e["id"] for e in state["exits"] if e["status"] == "safe" and e["id"] != claimed]
                    if others:
                        reasons.append(f"claims {claimed} is the only safe exit, but {', '.join(others)} "
                                       f"are safe in the robot's own picture")
            if reasons:
                flagged.append((m, "; ".join(dict.fromkeys(reasons))))
            else:
                keep.append(m)
        return keep, flagged
