"""
Scenario runner for grSim.

grSim can teleport the ball and any robot to an exact pose, which means a
situation can be set up, run, and set up again identically. That turns the
simulator from something you watch into something you can test against.

A scenario says where everything starts; the runner places it, records what
the world model sees for a fixed window, and hands back a ScenarioResult you
can assert on.

    from TeamControl.SSL.grSim.scenario import Scenario, BallState, ScenarioRunner

    shot = Scenario(
        name="straight shot at goal",
        ball=BallState(x=0, y=0, vx=-3000, vy=0),
        duration_s=2.0,
    )
    result = ScenarioRunner(world_model).run(shot)
    print(result.summary())

UNITS
    Scenarios are written in the same units the rest of this codebase uses:
    millimetres, millimetres per second, and radians. grSim's replacement API
    works in metres, and its heading field in degrees - both
    conversions happen at the boundary in this module and nowhere else, so no
    caller has to remember them.

    The heading convention was measured against a real grSim build: sending
    dir = 0/45/90/135 produced exactly those headings back through vision, so
    the field is degrees. `--verify-units` re-checks it on your own build.
"""

from dataclasses import dataclass, field
from typing import Optional
import math
import time

from TeamControl.network.grSimPacketFactory import grSimPacketFactory
from TeamControl.network.ssl_sockets import grSimSender


# grSim replacement coordinates are metres; vision and the world model are mm.
MM_PER_M = 1000.0

# grSim's robot replacement "dir" field is degrees - confirmed empirically
# against grSim built from RoboCup-SSL/grSim: a sweep of 0/45/90/135 came back
# through vision as 0/45/90/135. Re-check with --verify-units if your build
# differs, and flip this to False if it disagrees.
GRSIM_DIR_IN_DEGREES = True

# Somewhere off-pitch to stow robots a scenario does not use. grSim always has
# its full complement on the field, and any of them left near the action will
# collide with the ball or shove a placed robot out of position.
PARK_X_M = 6.0
PARK_SPACING_M = 0.4
ROBOTS_PER_TEAM = 11

# Placement is a UDP fire-and-forget, so a dropped packet just means a robot
# that did not move. Send each one a few times.
PLACEMENT_REPEATS = 3
PLACEMENT_GAP_S = 0.02


# ============================ scenario description ============================

@dataclass
class BallState:
    """Where the ball starts and how fast it is already moving. mm and mm/s."""
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass
class RobotPlacement:
    """Where one robot starts. mm and radians, matching vision's Robot.x/.y/.o."""
    robot_id: int
    x: float
    y: float
    orientation: float = 0.0
    is_yellow: bool = True


@dataclass
class Scenario:
    """
    One repeatable situation.

    Attributes:
        name: short label, used in reports.
        ball: starting ball state, or None to leave the ball alone.
        robots: robots to place before the run.
        duration_s: how long to record for after the ball is released.
        settle_s: pause after placing robots, before placing the ball. Gives
            the physics a moment to stop bouncing so the shot starts clean.
        description: optional note about what the scenario is meant to prove.
    """
    name: str
    ball: Optional[BallState] = None
    robots: list[RobotPlacement] = field(default_factory=list)
    duration_s: float = 2.0
    settle_s: float = 0.4
    description: str = ""


# ================================= results =================================

@dataclass
class Sample:
    """One observation of the field, timestamped from the start of the run."""
    t: float
    ball: Optional[tuple[float, float]]
    robots: dict[tuple[bool, int], tuple[float, float, float]]


class ScenarioResult:
    """
    What the world model saw while a scenario ran.

    Holds the raw samples and offers the questions you actually want to ask:
    where the ball ended up, whether it crossed a line, how close a robot got.
    """

    def __init__(self, scenario: Scenario, samples: list[Sample]):
        self.scenario = scenario
        self.samples = samples

    def __repr__(self):
        return f"<ScenarioResult {self.scenario.name!r} samples={len(self.samples)}>"

    @property
    def ball_track(self) -> list[tuple[float, float, float]]:
        """[(t, x, y)] for every sample where the ball was visible."""
        return [(s.t, s.ball[0], s.ball[1]) for s in self.samples if s.ball is not None]

    @property
    def saw_ball(self) -> bool:
        return len(self.ball_track) > 0

    def robot_track(self, robot_id: int, is_yellow: bool = True) -> list[tuple[float, float, float, float]]:
        """[(t, x, y, orientation)] for one robot."""
        key = (is_yellow, robot_id)
        return [(s.t, *s.robots[key]) for s in self.samples if key in s.robots]

    def ball_at(self, t: float) -> Optional[tuple[float, float]]:
        """Ball position at the sample nearest to time t."""
        track = self.ball_track
        if not track:
            return None
        nearest = min(track, key=lambda row: abs(row[0] - t))
        return nearest[1], nearest[2]

    def crosses_x(self, x_line: float) -> Optional[tuple[float, float]]:
        """
        Where and when the ball crossed a vertical line, by linear interpolation
        between the two straddling samples.

        Returns:
            (t, y) at the crossing, or None if it never crossed.
        """
        track = self.ball_track
        for (t0, x0, y0), (t1, x1, y1) in zip(track, track[1:]):
            if (x0 - x_line) * (x1 - x_line) <= 0 and x0 != x1:
                f = (x_line - x0) / (x1 - x0)
                return t0 + f * (t1 - t0), y0 + f * (y1 - y0)
        return None

    def closest_approach(self, robot_id: int, is_yellow: bool = True) -> Optional[float]:
        """Smallest ball-to-robot distance seen during the run, in mm."""
        key = (is_yellow, robot_id)
        distances = [
            math.hypot(s.ball[0] - s.robots[key][0], s.ball[1] - s.robots[key][1])
            for s in self.samples
            if s.ball is not None and key in s.robots
        ]
        return min(distances) if distances else None

    def measured_speed(self, over_first_s: float = 0.3) -> Optional[float]:
        """
        Ball speed in mm/s, measured from the track rather than assumed.

        Useful for checking what grSim actually did with the velocity you asked
        for, which is not always what you requested.
        """
        track = [row for row in self.ball_track if row[0] <= over_first_s]
        if len(track) < 2:
            return None
        (t0, x0, y0), (t1, x1, y1) = track[0], track[-1]
        if t1 <= t0:
            return None
        return math.hypot(x1 - x0, y1 - y0) / (t1 - t0)

    def summary(self) -> str:
        """One-paragraph plain-text report, for printing after a run."""
        lines = [f"{self.scenario.name}"]
        if self.scenario.description:
            lines.append(f"  {self.scenario.description}")
        lines.append(f"  samples          : {len(self.samples)} over {self.scenario.duration_s:.1f}s")

        if not self.saw_ball:
            lines.append("  ball             : never seen")
            return "\n".join(lines)

        track = self.ball_track
        t0, x0, y0 = track[0]
        t1, x1, y1 = track[-1]
        lines.append(f"  ball start       : ({x0:8.1f}, {y0:8.1f}) mm  at t={t0:.2f}s")
        lines.append(f"  ball end         : ({x1:8.1f}, {y1:8.1f}) mm  at t={t1:.2f}s")

        speed = self.measured_speed()
        if speed is not None:
            lines.append(f"  measured speed   : {speed:8.1f} mm/s ({speed / 1000:.2f} m/s)")
            if self.scenario.ball is not None and self.scenario.ball.speed > 0:
                asked = self.scenario.ball.speed
                lines.append(f"  requested speed  : {asked:8.1f} mm/s  ({speed / asked * 100:.0f}% delivered)")
        return "\n".join(lines)


# ================================== runner ==================================

class ScenarioRunner:
    """
    Places scenarios into grSim and records what comes back through vision.

    The runner does not start vision or the world model - hand it a world model
    that is already being fed, exactly as any other consumer process would be.

    Args:
        world_model: a running WorldModel (usually the manager proxy).
        sender: grSimSender to place through. Built from ipconfig.yaml if omitted.
        sample_hz: how often to sample the world model while recording.
    """

    def __init__(self, world_model, sender: grSimSender = None, sample_hz: float = 60.0):
        self.wm = world_model
        self.sender = sender if sender is not None else self._sender_from_config()
        self.sample_interval = 1.0 / sample_hz

    @staticmethod
    def _sender_from_config() -> grSimSender:
        from TeamControl.utils.yaml_config import Config
        return grSimSender(*Config().grSim_addr)

    # ------------------------------ placement ------------------------------

    @staticmethod
    def _to_grsim_dir(orientation_rad: float) -> float:
        """Radians as the rest of the codebase uses them -> grSim's dir field."""
        return math.degrees(orientation_rad) if GRSIM_DIR_IN_DEGREES else orientation_rad

    def place_robot(self, placement: RobotPlacement):
        """Teleport one robot. Takes mm and radians; converts at the boundary."""
        packet = grSimPacketFactory.robot_replacement_command(
            x=placement.x / MM_PER_M,
            y=placement.y / MM_PER_M,
            orientation=self._to_grsim_dir(placement.orientation),
            robot_id=placement.robot_id,
            isYellow=placement.is_yellow,
        )
        self._send_repeatedly(packet)

    def park_unused(self, scenario: "Scenario"):
        """
        Move every robot the scenario does not place to a parking row off-pitch.

        Without this, grSim's default full field of robots sits in the middle of
        whatever you are testing: the ball ricochets off them, and a robot placed
        into an occupied spot is immediately shoved somewhere else by the physics.
        """
        used = {(p.is_yellow, p.robot_id) for p in scenario.robots}
        for is_yellow in (True, False):
            side = 1.0 if is_yellow else -1.0
            for rid in range(ROBOTS_PER_TEAM):
                if (is_yellow, rid) in used:
                    continue
                packet = grSimPacketFactory.robot_replacement_command(
                    x=side * PARK_X_M,
                    y=(rid - ROBOTS_PER_TEAM / 2) * PARK_SPACING_M,
                    orientation=0.0,
                    robot_id=rid,
                    isYellow=is_yellow,
                )
                self.sender.send_packet(packet)
                time.sleep(0.005)

    def place_ball(self, ball: BallState):
        """Teleport the ball, with velocity. Takes mm and mm/s."""
        packet = grSimPacketFactory.ball_replacement_command(
            x=ball.x / MM_PER_M,
            y=ball.y / MM_PER_M,
            vx=ball.vx / MM_PER_M,
            vy=ball.vy / MM_PER_M,
        )
        self._send_repeatedly(packet)

    def _send_repeatedly(self, packet):
        for _ in range(PLACEMENT_REPEATS):
            self.sender.send_packet(packet)
            time.sleep(PLACEMENT_GAP_S)

    # ------------------------------ recording ------------------------------

    def _sample(self, t: float) -> Optional[Sample]:
        frame = self.wm.get_latest_frame()
        if frame is None:
            return None

        ball = (frame.ball.x, frame.ball.y) if frame.ball else None
        robots = {}
        for is_yellow, team in ((True, frame.robots_yellow), (False, frame.robots_blue)):
            if not team:
                continue
            for r in team:
                robots[(is_yellow, r.id)] = (r.x, r.y, r.o)
        return Sample(t=t, ball=ball, robots=robots)

    def record(self, duration_s: float) -> list[Sample]:
        """Sample the world model for duration_s, starting now."""
        samples = []
        start = time.time()
        while True:
            t = time.time() - start
            if t >= duration_s:
                break
            sample = self._sample(t)
            if sample is not None:
                samples.append(sample)
            time.sleep(self.sample_interval)
        return samples

    # -------------------------------- run --------------------------------

    def run(self, scenario: Scenario, clear_field: bool = True) -> ScenarioResult:
        """
        Place the scenario, record it, and return the result.

        Unused robots are parked off-pitch first, then the scenario's own robots
        go down and are given settle_s to stop moving, so the ball is released
        into a field that is both clear and already still.
        """
        if clear_field:
            self.park_unused(scenario)

        for placement in scenario.robots:
            self.place_robot(placement)

        if scenario.settle_s > 0:
            time.sleep(scenario.settle_s)

        if scenario.ball is not None:
            self.place_ball(scenario.ball)

        return ScenarioResult(scenario, self.record(scenario.duration_s))

    def run_all(self, scenarios: list[Scenario]) -> list[ScenarioResult]:
        return [self.run(s) for s in scenarios]
