"""
A minimal stand-in for grSim, for testing the plumbing without the simulator.

THIS IS NOT A SIMULATOR. It has no collisions, no kicker, no dribbler and no
robot dynamics worth the name. What it does have is grSim's *interface*: it
listens for replacement and command packets on the grSim command port, and it
publishes SSL vision packets, split across cameras, on the vision multicast
group.

That is enough to exercise everything between the socket and the world model -
frame assembly, multi-camera merging, the version counter, scenario placement
and recording - on a machine with no display and no grSim installed. Use it in
CI, and use the real grSim for anything about physics.

Run standalone:
    python -m TeamControl.SSL.grSim.mock_grsim
"""

import math
import socket
import struct
import time
from multiprocessing import Event, Process

from TeamControl.network.proto2 import grSim_Packet_pb2, ssl_vision_wrapper_pb2


VISION_GROUP = "224.5.23.2"
VISION_PORT = 10006
COMMAND_PORT = 20010

CAMERAS = 4
FPS = 60.0

# Metres, matching grSim's own units.
FIELD_HALF_LENGTH = 4.5
FIELD_HALF_WIDTH = 3.0

# Rolling deceleration of an SSL ball on carpet, m/s^2. Approximate, and the
# only piece of "physics" here.
BALL_DECEL = 0.4

ROBOT_RADIUS = 0.0885


class _Robot:
    __slots__ = ("x", "y", "o", "vx", "vy", "w")

    def __init__(self, x=0.0, y=0.0, o=0.0):
        self.x, self.y, self.o = x, y, o
        self.vx = self.vy = self.w = 0.0

    def step(self, dt):
        # Velocities arrive in the robot's own frame; rotate into the world.
        c, s = math.cos(self.o), math.sin(self.o)
        self.x += (c * self.vx - s * self.vy) * dt
        self.y += (s * self.vx + c * self.vy) * dt
        self.o = (self.o + self.w * dt + math.pi) % (2 * math.pi) - math.pi
        self.x = max(-FIELD_HALF_LENGTH, min(FIELD_HALF_LENGTH, self.x))
        self.y = max(-FIELD_HALF_WIDTH, min(FIELD_HALF_WIDTH, self.y))


class _Ball:
    __slots__ = ("x", "y", "vx", "vy")

    def __init__(self):
        self.x = self.y = self.vx = self.vy = 0.0

    def step(self, dt):
        speed = math.hypot(self.vx, self.vy)
        if speed > 1e-6:
            drop = BALL_DECEL * dt
            scale = max(0.0, speed - drop) / speed
            self.vx *= scale
            self.vy *= scale
        self.x += self.vx * dt
        self.y += self.vy * dt


class MockGrSim:
    """
    grSim's network interface with a toy world behind it.

    Args:
        vision_port: where to publish vision. Match ipconfig.yaml's grsim-port.
        command_port: where to listen for commands and replacements.
        cameras: how many cameras to split detections across. Frame assembly
            in VisionProcess only completes once it has seen all of them.
    """

    def __init__(self, vision_port=VISION_PORT, command_port=COMMAND_PORT, cameras=CAMERAS):
        self.vision_port = vision_port
        self.command_port = command_port
        self.cameras = cameras

        self.ball = _Ball()
        self.robots: dict[tuple[bool, int], _Robot] = {}
        self.frame_number = 0

        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.tx.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        self.tx.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)

        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.rx.bind(("", self.command_port))
        self.rx.setblocking(False)

    # ------------------------------- inbound -------------------------------

    def _drain_commands(self):
        """Apply every packet waiting on the command socket."""
        while True:
            try:
                data, _ = self.rx.recvfrom(4096)
            except BlockingIOError:
                return
            except OSError:
                return
            try:
                packet = grSim_Packet_pb2.grSim_Packet.FromString(data)
            except Exception:
                continue
            if packet.HasField("replacement"):
                self._apply_replacement(packet.replacement)
            if packet.HasField("commands"):
                self._apply_commands(packet.commands)

    def _apply_replacement(self, replacement):
        if replacement.HasField("ball"):
            b = replacement.ball
            if b.HasField("x"):
                self.ball.x = b.x
            if b.HasField("y"):
                self.ball.y = b.y
            self.ball.vx = b.vx if b.HasField("vx") else 0.0
            self.ball.vy = b.vy if b.HasField("vy") else 0.0

        for r in replacement.robots:
            key = (bool(r.yellowteam), int(r.id))
            robot = self.robots.setdefault(key, _Robot())
            robot.x, robot.y = r.x, r.y
            # Mirrors scenario.GRSIM_DIR_IN_DEGREES; real grSim takes degrees here.
            robot.o = math.radians(r.dir)
            robot.vx = robot.vy = robot.w = 0.0

    def _apply_commands(self, commands):
        is_yellow = bool(commands.isteamyellow)
        for c in commands.robot_commands:
            robot = self.robots.setdefault((is_yellow, int(c.id)), _Robot())
            robot.vx, robot.vy, robot.w = c.veltangent, c.velnormal, c.velangular
            if c.kickspeedx > 0:
                self._kick(robot, c.kickspeedx)

    def _kick(self, robot, speed):
        """If the ball is in front of the kicker, send it on its way."""
        dx, dy = self.ball.x - robot.x, self.ball.y - robot.y
        if math.hypot(dx, dy) > ROBOT_RADIUS + 0.05:
            return
        self.ball.vx = math.cos(robot.o) * speed
        self.ball.vy = math.sin(robot.o) * speed

    # ------------------------------- outbound -------------------------------

    def _camera_for(self, x, y) -> int:
        """Tile the field into quadrants, one camera each, as a real rig does."""
        if self.cameras <= 1:
            return 0
        return (0 if x < 0 else 1) + (0 if y < 0 else 2)

    def _publish(self):
        """One vision packet per camera, all sharing this frame number."""
        self.frame_number += 1
        now = time.time()
        ball_cam = self._camera_for(self.ball.x, self.ball.y)

        for cam in range(self.cameras):
            wrapper = ssl_vision_wrapper_pb2.SSL_WrapperPacket()
            d = wrapper.detection
            d.frame_number = self.frame_number
            d.camera_id = cam
            d.t_capture = d.t_sent = now

            if cam == ball_cam:
                b = d.balls.add()
                b.confidence = 0.95
                b.x, b.y = self.ball.x * 1000.0, self.ball.y * 1000.0
                b.pixel_x, b.pixel_y = 1.0, 1.0

            for (is_yellow, rid), robot in self.robots.items():
                if self._camera_for(robot.x, robot.y) != cam:
                    continue
                target = d.robots_yellow if is_yellow else d.robots_blue
                r = target.add()
                r.confidence = 0.9
                r.robot_id = rid
                r.x, r.y = robot.x * 1000.0, robot.y * 1000.0
                r.orientation = robot.o
                r.pixel_x, r.pixel_y = 1.0, 1.0
                r.height = 0.144

            self.tx.sendto(wrapper.SerializeToString(), (VISION_GROUP, self.vision_port))

    # -------------------------------- loop --------------------------------

    def run(self, is_running: Event):
        dt = 1.0 / FPS
        print(
            f"[mock grSim] vision -> {VISION_GROUP}:{self.vision_port} "
            f"({self.cameras} cameras) | commands <- :{self.command_port}"
        )
        while is_running.is_set():
            frame_start = time.time()
            self._drain_commands()
            self.ball.step(dt)
            for robot in self.robots.values():
                robot.step(dt)
            self._publish()
            slack = dt - (time.time() - frame_start)
            if slack > 0:
                time.sleep(slack)
        self.tx.close()
        self.rx.close()
        print("[mock grSim] stopped")


def run_mock_grsim(is_running: Event, vision_port=VISION_PORT,
                   command_port=COMMAND_PORT, cameras=CAMERAS):
    """Process entry point."""
    MockGrSim(vision_port, command_port, cameras).run(is_running)


if __name__ == "__main__":
    ev = Event()
    ev.set()
    try:
        run_mock_grsim(ev)
    except KeyboardInterrupt:
        ev.clear()
