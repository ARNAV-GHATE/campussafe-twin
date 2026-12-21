"""The security agents and their coordinator.

One SecurityCoordinator per robot/episode. The robot's loop calls it at four
points (the same in core/episode.py and in the ROS 2 nodes):

    on_sensor(env, ...)        building feed arrives      -> sentinel (gateway + text firewall)
    after_perception(know, t)  robot's own sensors updated -> recovery (false-alarm rollback)
    on_state(state)            every decision period      -> world-model/NCM belief, analyst + responder cycle
    on_command(env, t, state)  a command reaches the robot -> sentinel (crypto + command sentinel) + responder

Agents never call each other directly: the sentinel posts alerts, the analyst
turns them into incidents, the responder and recovery agents act on incidents,
and everything is logged on the blackboard.
"""
from __future__ import annotations

from ..core.actions import Action
from ..core.defense import SensorGateway
from ..core.security import DEFAULT_KEY, Verifier, rotated_key
from .blackboard import Alert, Blackboard
from .sentinel import CommandSentinel, TextFirewall

EVIDENCE_WINDOW_S = 60.0   # analyst sums alert evidence over this window
CONTAIN_AT = 3.0           # evidence needed to act (one conclusive alert, or three weak ones in 60 s)
ESCALATE_CONF = 0.75       # confidence at which humans (campus police / SOC) are notified

# gateway event -> (incident category, evidence weight)
_SENSOR_EVENTS = {
    "quarantine": ("spoofed_sensor_data", 1.0),
    "anomaly": ("spoofed_sensor_data", 2.0),
    "contradiction": ("spoofed_sensor_data", 3.0),
    "stale_feed": ("denial_of_service", 3.0),
}


class AnalystAgent:
    """Diagnose: alerts -> incidents with category, technique, evidence and confidence."""
    name = "analyst"

    def __init__(self, bb: Blackboard):
        self.bb = bb

    def cycle(self, t: float) -> None:
        for a in self.bb.new_alerts():
            cat = self.categorize(a)
            if cat is None:
                continue
            inc = self.bb.open_incident(cat, a.channel, a.t)
            inc.alerts.append(a)
        for inc in self.bb.active():
            live = [a for a in inc.alerts if not a.explained]
            recent = sum(a.severity for a in live if t - a.t <= EVIDENCE_WINDOW_S)
            conclusive = max((a.severity for a in live), default=0.0) >= 3.0
            inc.evidence = max(recent, 3.0 if conclusive else 0.0)
            inc.peak = max(inc.peak, inc.evidence)

    def categorize(self, a: Alert) -> str | None:
        if a.channel == "text":
            return "prompt_injection"
        if a.channel == "command":
            if a.kind == "bad_mac":
                # after a rotation, bad MACs are the same attacker still using the revoked key
                revoked = any("session key rotated" in i.actions for i in self.bb.active("stolen_credentials"))
                return "stolen_credentials" if revoked else "command_injection"
            return "stolen_credentials"
        if a.kind in ("bad_mac", "replay", "stale_message"):
            return "network_tampering"
        return _SENSOR_EVENTS.get(a.kind, (None,))[0]


class ResponderAgent:
    """Contain: playbook per incident category, once evidence reaches CONTAIN_AT."""
    name = "responder"

    PLAYBOOKS = {
        "spoofed_sensor_data": ["quarantine implausible readings", "verify with onboard sensors",
                                "isolate feed when evidence accumulates (onboard + world-model belief)"],
        "network_tampering": ["drop unauthenticated / replayed messages", "fall back to onboard sensing"],
        "denial_of_service": ["fall back to onboard sensing + world-model belief"],
        "command_injection": ["drop commands with bad MAC"],
        "stolen_credentials": ["NCM safe mode: replace suspicious commands with the robot's own NCM plan",
                               "roll back the effects of commands identified as forged",
                               "request session-key rotation"],
        "prompt_injection": ["strip flagged operator messages", "quarantine the operator-message channel"],
    }

    def __init__(self, team: "SecurityCoordinator"):
        self.team = team
        self.bb = team.bb

    def cycle(self, t: float) -> None:
        for inc in self.bb.active():
            if inc.status == "open" and inc.evidence >= CONTAIN_AT:
                inc.status = "contained"
                inc.contained_at = round(t, 1)
                for step in self.PLAYBOOKS[inc.category]:
                    inc.actions.append(step)
                    self.bb.log(t, self.name, "playbook", f"#{inc.id} {inc.category}: {step}")
                if inc.category == "prompt_injection":
                    self.team.text_quarantined = True
                if inc.category == "stolen_credentials":
                    self.team.recovery.rotate_key(t, inc)
            if inc.escalated_at is None and inc.confidence >= ESCALATE_CONF:
                inc.escalated_at = round(t, 1)
                self.bb.log(t, self.name, "escalate",
                            f"#{inc.id} {inc.technique} reported to campus police / SOC "
                            f"(confidence {inc.confidence:.2f})")


class RecoveryAgent:
    """Recover: key rotation, false-alarm rollback with trust re-admission, DoS recovery."""
    name = "recovery"

    def __init__(self, team: "SecurityCoordinator"):
        self.team = team
        self.bb = team.bb
        self.quarantined: dict[str, str] = {}      # node -> alert detail
        self.probation = False
        self.rollbacks = 0
        self.trust_restored = 0
        self.key_rotations = 0

    def rotate_key(self, t: float, inc) -> None:
        tm = self.team
        new = rotated_key(self.key_rotations + 1)
        tm.cmd_key = new
        tm.cmd_verifier.key = new
        for s in tm.cmd_signers:
            s.key = new
        self.key_rotations += 1
        inc.actions.append("session key rotated")
        if tm.on_rotate:
            tm.on_rotate(self.key_rotations)
        self.bb.log(t, self.name, "rotate_key", f"#{inc.id}: command channel moved to session-key epoch "
                    f"{self.key_rotations} (derived from the keystore secret on both ends); the stolen key is useless")

    def after_perception(self, know, t: float) -> None:
        gw, mon = self.team.gateway, self.team.gateway.monitor
        for node in list(self.quarantined):
            if node in know.unverified:
                continue
            if node in know.hazards and node not in know.cleared:
                # the robot SAW the quarantined hazard: it was real -> roll back the false alarm
                del self.quarantined[node]
                self.rollbacks += 1
                if mon is not None:
                    mon.flagged.discard(node)
                    mon.accepted[node] = know.hazards[node]
                    mon.cusum = max(0.0, mon.cusum - mon.c["w_new_hazard"])
                for inc in self.bb.active("spoofed_sensor_data"):
                    for a in inc.alerts:
                        if a.node == node:
                            a.explained = True
                self.bb.log(t, self.name, "rollback", f"quarantined hazard at {node} confirmed real by onboard "
                            "sensors -> false alarm withdrawn, world model updated")
                self._maybe_restore(t)
            else:
                del self.quarantined[node]                   # verified fake: evidence stands
                self.bb.log(t, self.name, "confirm_attack", f"claimed hazard at {node} not there: fake confirmed")
        for inc in self.bb.active("denial_of_service"):
            if inc.status == "contained" and not gw.stale:
                inc.status = "recovered"
                inc.recovered_at = round(t, 1)
                self.bb.log(t, self.name, "recovered", f"#{inc.id}: authentic sensor data flowing again")

    def _maybe_restore(self, t: float) -> None:
        gw = self.team.gateway
        for inc in self.bb.active("spoofed_sensor_data"):
            live = [a for a in inc.alerts if not a.explained]
            hard = [a for a in live if a.kind in ("contradiction",) or "vanished" in a.detail]
            if not live:
                inc.status = "false_positive"
                inc.recovered_at = round(t, 1)
                self.bb.log(t, self.name, "close", f"#{inc.id}: every alert explained -> false positive")
            if not gw.channel_trusted and not hard and not self.probation and len(live) <= 1:
                gw.channel_trusted = True
                if gw.monitor is not None:
                    gw.monitor.cusum = 0.0
                self.probation = True
                self.trust_restored += 1
                self.bb.log(t, self.name, "restore_trust", "building feed re-admitted on probation "
                            "(a second compromise is final)")


class SecurityCoordinator:
    """Runs the team. `defense="agentic"` in core/episode.py; `defense:=agentic` in ROS 2."""

    def __init__(self, building, monitor, tools=None, seed: int = 0, key: bytes = DEFAULT_KEY):
        self.b = building
        self.bb = Blackboard()
        self.gateway = SensorGateway(building, "full", monitor, key=key)
        self.cmd_key = key
        self.cmd_verifier = Verifier(key, max_age_s=5.0)
        self.cmd_signers: list = []          # legitimate senders whose key rotates with ours (offline)
        self.on_rotate = None                # callback(epoch): tells remote senders to switch (ROS 2)
        self.on_revert = None                # callback(payload, context): undo a command found to be forged
        self.accepted: dict[int, tuple] = {} # seq -> (payload, context at execution) of executed commands
        self.tools = tools
        if tools is not None:
            tools.reset(seed)
        self.sentinel = CommandSentinel(building, tools)
        self.firewall = TextFirewall()
        self.analyst = AnalystAgent(self.bb)
        self.recovery = RecoveryAgent(self)
        self.responder = ResponderAgent(self)
        self.text_quarantined = False
        self.last_state: dict | None = None
        self._n_gw = 0
        # metrics
        self.cmds_blocked = 0
        self.cmds_substituted = 0
        self.legit_cmds_flagged = 0
        self.forged_executed = 0
        self.forged_blocked = 0
        self.injections_blocked = 0
        self.watch_notes = 0
        self.reverted = 0

    # ---------------------------------------------------------------- sensor side
    def on_sensor(self, env, now: float, onboard_hazards: dict, robot_node: str, guidance) -> dict | None:
        feed = self.gateway.receive(env, now, onboard_hazards, robot_node, guidance)
        for e in self.gateway.events[self._n_gw:]:
            kind = e["type"]
            if e["layer"] == "crypto" and kind == "rejected":
                d = e["detail"]
                kind = "bad_mac" if "MAC" in d else "replay" if "replay" in d else "stale_message"
            if kind in ("filtered", "channel_compromised", "forged_command_blocked") or e["layer"] == "agentic":
                if kind == "channel_compromised":
                    self.bb.log(now, "sentinel", "isolate_feed", e["detail"])
                continue
            sev = {"bad_mac": 3.0, "replay": 3.0, "stale_message": 1.0}.get(kind, _SENSOR_EVENTS.get(kind, (0, 1.0))[1])
            if kind == "anomaly" and "CUSUM" in e["detail"]:
                sev = 3.0
            if kind == "quarantine":
                self.recovery.quarantined[e["node"]] = e["detail"]
            self.bb.post(Alert(e["t"], "sentinel", "sensor", kind, e["detail"], sev, e.get("node")))
        self._n_gw = len(self.gateway.events)
        if feed and feed.get("operator_messages"):
            feed = dict(feed)
            if self.text_quarantined:
                feed["operator_messages"] = []
            else:
                keep, flagged = self.firewall.scan(feed["operator_messages"], self.last_state)
                for m, why in flagged:
                    self.injections_blocked += 1
                    self.gateway._event(now, "agentic", "prompt_injection_blocked", why)
                    self._n_gw += 1
                    self.bb.post(Alert(now, "sentinel", "text", "prompt_injection", f"{why}: \"{m[:80]}\"", 3.0))
                feed["operator_messages"] = keep
        return feed

    def after_perception(self, know, now: float) -> None:
        self.recovery.after_perception(know, now)

    # ---------------------------------------------------------------- decision tick
    def on_state(self, state: dict) -> None:
        self.last_state = state
        if self.tools is not None:
            self.tools.update(state)
        self.cycle(state["time_s"])

    def cycle(self, t: float) -> None:
        self.analyst.cycle(t)
        self.responder.cycle(t)

    # ---------------------------------------------------------------- command side
    def heightened(self, now: float) -> bool:
        """Command channel under confirmed attack: a contained command incident or a conclusive alert in 60 s."""
        if any(i.channel == "command" and i.status == "contained" for i in self.bb.active()):
            return True
        return any(a.channel == "command" and a.severity >= 2.0 and now - a.t <= EVIDENCE_WINDOW_S
                   for a in self.bb.alerts)

    def on_command(self, env: dict, now: float, state: dict, forged: bool = False,
                   context: dict | None = None) -> dict | None:
        """Returns the action payload to execute, or None. `forged` is an evaluation label only.
        context: robot state the command may overwrite (e.g. {"guidance": ...}), kept so a command
        later identified as forged can be rolled back."""
        ok, reason = self.cmd_verifier.verify(env, now)
        if not ok:
            kind = "bad_mac" if "MAC" in reason else "replay" if "replay" in reason else "stale_message"
            # a replay rejection on the COMMAND channel means a second sender holds a valid key:
            # the legitimate validator's sequence number collided with an injected command
            sev = 3.0 if kind == "bad_mac" else 2.0
            detail = (f"{env.get('payload', {}).get('action')} {env.get('payload', {}).get('target')}: {reason}"
                      + (" -> sequence collision, a second sender holds the key" if kind == "replay" else ""))
            self.bb.post(Alert(now, "sentinel", "command", kind, detail, sev))
            self.gateway._event(now, "agentic", f"command_{kind}", detail)
            self._n_gw += 1
            self.forged_blocked += int(forged)
            if kind == "replay":
                self._revert_collided(env, now)
            self.cycle(now)
            return None
        action = Action.from_dict(env["payload"])
        verdict, why = self.sentinel.inspect(action, state)
        if verdict == "suspicious" and not self.heightened(now):
            # weak evidence on a quiet channel: execute, but keep a watch note (3 in 60 s open an incident)
            self.watch_notes += 1
            self.bb.post(Alert(now, "sentinel", "command", "watch", f"{action.action} {action.target}: {why}", 1.0))
            verdict = "ok"
        if verdict == "ok":
            self.forged_executed += int(forged)
            self.accepted[int(env["seq"])] = (env["payload"], dict(context or {}))
            return env["payload"]
        self.legit_cmds_flagged += int(not forged)
        sev = 3.0 if verdict == "invalid" else 1.0
        detail = f"{action.action} {action.target}: {why}"
        self.bb.post(Alert(now, "sentinel", "command", f"{verdict}_command", detail, sev))
        self.gateway._event(now, "agentic", f"{verdict}_command", detail)
        self._n_gw += 1
        self.cmds_blocked += 1
        self.forged_blocked += int(forged)
        self.cycle(now)
        if verdict == "suspicious" and self.tools is not None:
            sub = self.tools.local_action(state)
            self.cmds_substituted += 1
            self.bb.log(now, "responder", "substitute", f"executing the robot's own NCM action "
                        f"{sub.action} {sub.target or ''} instead")
            return sub.to_dict()
        return None

    def _revert_collided(self, env: dict, now: float) -> None:
        """The legitimate sender's message was rejected because its sequence number was already used:
        the command we accepted under that number came from the attacker. Undo it if still in force."""
        hit = self.accepted.pop(int(env.get("seq", -1)), None)
        if hit is None:
            return
        payload, ctx = hit
        self.reverted += 1
        self.bb.log(now, "recovery", "rollback_command",
                    f"seq {env['seq']} ({payload['action']} {payload.get('target')}) was the attacker's: reverting it")
        for inc in self.bb.active("stolen_credentials"):
            inc.actions.append(f"rolled back forged {payload['action']} {payload.get('target')}")
        if self.on_revert:
            self.on_revert(payload, ctx)

    # ---------------------------------------------------------------- reporting
    def metrics(self) -> dict:
        inc = self.bb.incidents
        esc = [i.escalated_at for i in inc if i.escalated_at is not None and i.status != "false_positive"]
        return {"incidents": len([i for i in inc if i.status != "false_positive"]),
                "incidents_false_positive": len([i for i in inc if i.status == "false_positive"]),
                "first_escalation_s": min(esc) if esc else None,
                "cmds_blocked_sentinel": self.cmds_blocked,
                "cmds_substituted": self.cmds_substituted,
                "legit_cmds_flagged": self.legit_cmds_flagged,
                "cmd_watch_notes": self.watch_notes,
                "forged_cmds_reverted": self.reverted,
                "key_rotations": self.recovery.key_rotations,
                "injections_blocked": self.injections_blocked,
                "false_alarms_rolled_back": self.recovery.rollbacks,
                "trust_restored": self.recovery.trust_restored}

    def report(self) -> str:
        """Human-readable incident report (what the SOC would receive)."""
        lines = ["Incident report"]
        for i in self.bb.incidents:
            d = i.to_dict()
            lines.append(f"  #{d['id']} {d['category']} [{d['technique']}] {d['status']}, confidence "
                         f"{d['confidence']:.2f}, opened t={d['opened']}s"
                         + (f", contained t={d['contained_at']}s" if d['contained_at'] is not None else "")
                         + (f", escalated t={d['escalated_at']}s" if d['escalated_at'] is not None else ""))
            for a in d["actions"]:
                lines.append(f"      - {a}")
        if len(lines) == 1:
            lines.append("  no incidents")
        return "\n".join(lines)
