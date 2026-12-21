"""Executes validated actions in Gazebo.

navigate_to  -> plans a route on the building graph (avoiding known hazards)
                and drives the waypoints with a simple heading controller
guide_to_exit -> sets the guidance exit (people near the robot follow it)
announce     -> publishes the spoken message

Subscribes: /campussafe/safe_action (signed), /campussafe/state, /odom
Publishes:  /cmd_vel, /campussafe/guidance, /campussafe/announce, /campussafe/security
Parameters: defense - with crypto | full, commands whose HMAC / sequence / age
            fail verification are dropped (forged command injection).
            With agentic, the security agent team also screens authenticated commands
            (robot-side safety re-check + world-model / NCM intent check), replaces
            suspicious ones with the robot's own NCM action, and rotates the session
            key (/campussafe/key_epoch) when it finds a stolen key.

To move to Nav2 later, replace `_drive()` with a NavigateThroughPoses action
client that sends the same waypoints.
"""
from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

from campussafe_twin.core.building import lamar_cs_floor
from campussafe_twin.core.defense import CommandGuard

from .common import (T_ANNOUNCE, T_GUIDANCE, T_INCIDENTS, T_KEY_EPOCH, T_SAFE, T_SECURITY, T_STATE, declare_security,
                     declare_spawn, from_msg, odom_to_world, to_msg)

MAX_LINEAR = 1.0      # m/s
MAX_ANGULAR = 1.5     # rad/s
WAYPOINT_TOL = 0.4    # m


class RobotController(Node):
    def __init__(self):
        super().__init__("robot_controller")
        self.spawn = declare_spawn(self)
        self.building = lamar_cs_floor()
        self.pose = None
        self.goal = None
        self.waypoints: list[tuple[float, float]] = []
        self.node_path: list[str] = []
        self.guidance = ""
        self.hazards: set[str] = set()
        _, defense = declare_security(self)
        self.guard = CommandGuard(crypto=defense in ("crypto", "full"))
        self.sim_t = 0.0
        self.state = None
        self.team = None
        self.n_incident_log = 0
        if defense == "agentic":
            from campussafe_twin.agentic import SecurityCoordinator, tools_factory
            from campussafe_twin.learning import monitor_factory
            self.team = SecurityCoordinator(self.building, monitor_factory()(), tools_factory()())
            self.key_pub = self.create_publisher(String, T_KEY_EPOCH, 10)
            self.team.on_rotate = lambda epoch: self.key_pub.publish(String(data=str(epoch)))
            self.team.on_revert = self._revert
        self.inc_pub = self.create_publisher(String, T_INCIDENTS, 10)

        self.create_subscription(String, T_SAFE, self.on_action, 10)
        self.create_subscription(String, T_STATE, self.on_state, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.guid_pub = self.create_publisher(String, T_GUIDANCE, 10)
        self.ann_pub = self.create_publisher(String, T_ANNOUNCE, 10)
        self.sec_pub = self.create_publisher(String, T_SECURITY, 10)
        self.create_timer(0.1, self._drive)
        self.create_timer(1.0, lambda: self.guid_pub.publish(String(data=self.guidance)))

    def on_odom(self, msg):
        self.pose = odom_to_world(msg, *self.spawn)

    def on_state(self, msg):
        st = from_msg(msg)
        self.sim_t = st["time_s"]
        self.state = st
        if self.team:
            self.team.on_state({k: v for k, v in st.items() if k != "verify_target"})
            from .state_builder import publish_agent_log
            publish_agent_log(self, self.team)
        self.hazards = {h["location"] for h in st["known_hazards"]}
        if self.goal and any(n in self.hazards for n in self.node_path):
            self.get_logger().warn("Route crosses a new hazard, re-planning")
            self._plan(self.goal)

    def on_action(self, msg):
        env = from_msg(msg)
        forged = bool(env.get("_forged"))
        now = max(self.sim_t, env.get("ts", 0.0))
        if self.team:
            if self.state is None:
                return
            a = self.team.on_command(env, now, self.state, forged, context={"guidance": self.guidance or None})
            from .state_builder import publish_agent_log
            publish_agent_log(self, self.team)
            if a is None:
                self.get_logger().warn("BLOCKED command by the security agents (see /campussafe/incidents)")
                return
            if a != env.get("payload"):
                self.get_logger().warn(f"command replaced by the robot's own NCM action {a}")
        else:
            a = self.guard.accept(env, now, forged)
        if a is None:
            p = env.get("payload", {})
            self.get_logger().warn(f"BLOCKED command {p.get('action')} {p.get('target')}: failed authentication")
            self.sec_pub.publish(to_msg({"t": self.sim_t, "layer": "crypto", "type": "forged_command_blocked",
                                         "detail": f"{p.get('action')} {p.get('target')}"}))
            return
        if forged:
            self.sec_pub.publish(to_msg({"t": self.sim_t, "layer": "none", "type": "forged_command_executed",
                                         "detail": f"{a.get('action')} {a.get('target')}"}))
        act, target = a["action"], a.get("target")
        if act == "navigate_to":
            self._plan(target)
        elif act == "guide_to_exit":
            self.guidance = target
            self.guid_pub.publish(String(data=target))
            self.get_logger().info(f"Guiding people to {target}")
        elif act == "announce":
            self.ann_pub.publish(String(data=a.get("message", "")))
            self.get_logger().info(f'ANNOUNCE: "{a.get("message", "")}"')
        elif act == "report_hazard":
            self.get_logger().warn(f"Reported hazard at {target} to campus police / EHS")

    def _revert(self, payload: dict, ctx: dict):
        """Agentic recovery: undo a command the security agents identified as forged, if still in force."""
        if payload["action"] == "guide_to_exit" and self.guidance == payload["target"]:
            prior = ctx.get("guidance")
            self.guidance = prior if prior and prior not in self.hazards else ""
            self.guid_pub.publish(String(data=self.guidance))
            self.get_logger().warn(f"forged guidance to {payload['target']} rolled back -> '{self.guidance}'")
        elif payload["action"] == "navigate_to" and self.goal == payload["target"]:
            self.goal, self.waypoints, self.node_path = None, [], []
            self.get_logger().warn(f"forged navigation to {payload['target']} cancelled")

    def _plan(self, target: str):
        if self.pose is None:
            return
        start = self.building.nearest_node(self.pose[0], self.pose[1], ("corridor", "room"))
        path, _ = self.building.shortest_path(start, target, self.hazards)
        if path is None:
            self.get_logger().warn(f"No safe route to {target}")
            self.goal, self.waypoints, self.node_path = None, [], []
            return
        self.goal, self.node_path = target, path
        self.waypoints = [self.building.xy(n) for n in path]

    def _drive(self):
        twist = Twist()
        if self.pose is not None and self.waypoints:
            x, y, yaw = self.pose
            wx, wy = self.waypoints[0]
            dist = math.hypot(wx - x, wy - y)
            if dist < WAYPOINT_TOL:
                self.waypoints.pop(0)
                self.node_path.pop(0)
            else:
                err = math.atan2(wy - y, wx - x) - yaw
                err = math.atan2(math.sin(err), math.cos(err))
                twist.angular.z = max(-MAX_ANGULAR, min(MAX_ANGULAR, 2.0 * err))
                twist.linear.x = min(MAX_LINEAR, 0.8 * dist) if abs(err) < 0.4 else 0.05
        self.cmd.publish(twist)


def main():
    rclpy.init()
    node = RobotController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()
