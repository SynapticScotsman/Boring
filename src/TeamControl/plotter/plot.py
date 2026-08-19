from TeamControl.SSL.vision.field import FieldLines, FieldSize, Vector2f
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
import numpy as np
import math
import time

# typing :
from multiprocessing.synchronize import Event


# ================= FALLBACK FIELD CONSTANTS (mm) =================
# Only used until SSL-Vision sends us a geometry packet. Division B sizes.
line_thickness = 1.0

length = 4500.0          # half field length
width = 3000.0           # half field width
margin = 300.0

penalty_width = 1000.0
center_circle = 500.0

outer_length = length + margin
outer_width = width + margin
arrow_len = 300.0

# SSL reports line thickness in mm; matplotlib wants points.
MIN_LINEWIDTH = 0.8
MAX_LINEWIDTH = 2.0
MM_PER_POINT = 10.0

def line(x1, y1, x2, y2):
    """Create a field line using SSL FieldLines"""
    return FieldLines("", Vector2f(x1, y1), Vector2f(x2, y2), line_thickness)


def _default_field_lines():
    """The hardcoded Division B markings, used until real geometry arrives."""
    return [
        # main field
        line(-length,  width,  length,  width),   # top
        line(-length, -width,  length, -width),   # bottom
        line(-length, -width, -length,  width),   # left
        line( length, -width,  length,  width),   # right

        # center
        line(0.0, -width, 0.0, width),
        line(-length, 0.0, length, 0.0),

        # left penalty box
        line(-length,  penalty_width, -length + penalty_width,  penalty_width),
        line(-length, -penalty_width, -length + penalty_width, -penalty_width),
        line(-length + penalty_width, -penalty_width,
             -length + penalty_width,  penalty_width),

        # right penalty box
        line(length,  penalty_width, length - penalty_width,  penalty_width),
        line(length, -penalty_width, length - penalty_width, -penalty_width),
        line(length - penalty_width, -penalty_width,
             length - penalty_width,  penalty_width),
    ]


def _goal_lines(half_length, goal_depth, goal_half_width):
    """Goal boxes, which SSL geometry gives as dimensions rather than line segments."""
    goals = []
    for side in (-1.0, 1.0):
        goal_line = side * half_length
        back = side * (half_length + goal_depth)
        goals.extend([
            line(goal_line,  goal_half_width, back,  goal_half_width),
            line(goal_line, -goal_half_width, back, -goal_half_width),
            line(back,       goal_half_width, back, -goal_half_width),
        ])
    return goals


# ================= PLOTTER =================
class Plotter:
    def __init__(self, enable=True, field: FieldSize = None):
        self.enable = enable
        if not self.enable:
            return

        plt.ion() # interactive mode on

        self.fig, self.ax = plt.subplots(figsize=(10, 7))

        # objects that change every frame
        self.dynamic = []

        # persistent objects
        self.targets = []
        self.lines = []

        # geometry currently drawn; None means we are on the fallback constants
        self.field = field
        self._field_drawn = False

        # draw the field once (real geometry if we already have it, defaults if not)
        self._draw_field()

    # ================= GEOMETRY =================
    def set_field(self, field: FieldSize):
        """
        Swap in the field geometry reported by SSL-Vision.

        Cheap to call every frame - it only redraws when the geometry actually
        changes, which in practice is once, shortly after startup.
        """
        if not self.enable or field is None:
            return
        if self._field_signature(field) == self._field_signature(self.field):
            return

        self.field = field
        self._draw_field()

    @staticmethod
    def _field_signature(field: FieldSize):
        """Small comparable summary, so we do not redraw on every identical packet."""
        if field is None:
            return None
        return (field.field_length, field.field_width, field.goal_width,
                field.goal_depth, field.boundary_width,
                len(field.field_lines or []), len(field.field_arcs or []))

    def _linewidth(self, thickness_mm):
        if not thickness_mm:
            return line_thickness
        return min(MAX_LINEWIDTH, max(MIN_LINEWIDTH, thickness_mm / MM_PER_POINT))

    # ================= FIELD =================
    def _draw_field(self):
        ax = self.ax

        # a redraw invalidates every artist we were holding on to
        if self._field_drawn:
            ax.clear()
            self.dynamic.clear()
            self.targets.clear()
            self.lines.clear()

        if self.field is not None:
            # real geometry: SSL gives full field dimensions and the markings themselves
            half_l = self.field.field_length / 2.0
            half_w = self.field.field_width / 2.0
            boundary = self.field.boundary_width or margin
            field_lines = list(self.field.field_lines or [])
            field_arcs = list(self.field.field_arcs or [])
            goal_depth = self.field.goal_depth
            goal_half_width = self.field.goal_width / 2.0
        else:
            half_l, half_w = length, width
            boundary = margin
            field_lines = _default_field_lines()
            field_arcs = []
            goal_depth = 200.0
            goal_half_width = 500.0

        out_l = half_l + boundary
        out_w = half_w + boundary

        # ---- green background (field + margin) ----
        ax.add_patch(
            plt.Rectangle(
                (-out_l, -out_w),
                2 * out_l,
                2 * out_w,
                color="green",
                zorder=0
            )
        )

        # ---- field lines ----
        for l in field_lines + _goal_lines(half_l, goal_depth, goal_half_width):
            ax.plot(
                [l.p1.x, l.p2.x],
                [l.p1.y, l.p2.y],
                linewidth=self._linewidth(l.thickness),
                color="white",
                zorder=1
            )

        # ---- field arcs (centre circle, and anything else vision reports) ----
        if field_arcs:
            for a in field_arcs:
                ax.add_patch(
                    Arc(
                        (a.center.x, a.center.y),
                        2 * a.radius,
                        2 * a.radius,
                        theta1=math.degrees(a.a1),
                        theta2=math.degrees(a.a2),
                        linewidth=self._linewidth(a.thickness),
                        color="white",
                        zorder=1
                    )
                )
        else:
            ax.add_patch(
                plt.Circle(
                    (0, 0),
                    center_circle,
                    fill=False,
                    linewidth=line_thickness,
                    color="white",
                    zorder=1
                )
            )

        # keep the view fixed so it does not rescale when a robot leaves the field
        ax.set_xlim(-out_l - goal_depth, out_l + goal_depth)
        ax.set_ylim(-out_w, out_w)
        ax.set_aspect("equal")
        ax.axis("off")

        self._field_drawn = True

    # ================= UPDATE =================
    def update(self, robots_yellow=None, robots_blue=None, ball=None):
        if not self.enable:
            return

        self._clear_dynamic()

        if robots_yellow:
            self._draw_robots(robots_yellow)

        if robots_blue:
            self._draw_robots(robots_blue, team_color="blue")

        if ball:
            self.dynamic.append(
                self.ax.scatter(
                    ball[0],
                    ball[1],
                    s=70,
                    c="orange",
                    label="Ball",
                    zorder=5 # make it appear above the field
                )
            )

        plt.pause(0.001)


    # ================= ROBOTS =================
    def _draw_robots(self, robots, team_color="yellow"):
        if team_color == "yellow":
            base_color="yellow"
        elif team_color == "blue":
            base_color="blue"

        for r in robots:
            """
            r = (x, y, theta, id)
            """
            x, y, theta, rid = r

            body = self.ax.scatter(
                x,
                y,
                s=70,
                c=base_color,
                edgecolors="black",
                zorder=4
            )

            arrow = self.ax.arrow(
                x,
                y,
                math.cos(theta) * 300.0,
                math.sin(theta) * 300.0,
                head_width=80,
                length_includes_head=True,
                color=base_color,
                zorder=5
            )

            # draw robot ID so it does not overlap with arrow
            offset_x = -math.sin(theta) * 200.0
            offset_y =  math.cos(theta) * 200.0

            label = self.ax.text(

                x + offset_x,
                y + offset_y,
                str(rid),        # text is the robot ID
                color="black",   # text color
                fontsize=12,
                fontweight="bold",
                ha="center",     # horizontally centered
                va="center",     # vertically centered
                zorder=6
            )

            self.dynamic.extend([body, arrow, label])

    # ================= TARGETS =================
    def set_target(self, *points):
        if not self.enable:
            return

        for p in points:
            t = self.ax.scatter(
                p[0],
                p[1],
                marker="x",
                c="red",
                label="Target",
                zorder=6
            )
            self.targets.append(t)

    # ================= LINES =================
    def add_line(self, A, B):
        if not self.enable:
            return

        line_obj, = self.ax.plot(
            [A[0], B[0]],
            [A[1], B[1]],
           "r--",
            zorder=3
        )
        self.lines.append(line_obj)

    # ================= BEST FIT =================
    def do_line_of_best_fit(self, points):
        if not self.enable or len(points) < 2:
            return

        x = np.array([p[0] for p in points])
        y = np.array([p[1] for p in points])

        m, c = np.polyfit(x, y, 1)
        y_fit = m * x + c

        line_obj, = self.ax.plot(
            x,
            y_fit,
            "y--",
            linewidth=2,
            zorder=3
        )

        self.lines.append(line_obj)

    # ================= UTILS =================
    def _clear_dynamic(self):
        for obj in self.dynamic:
            obj.remove()
        self.dynamic.clear()

    def clear_all(self):
        for obj in self.dynamic + self.targets + self.lines:
            obj.remove()
        self.dynamic.clear()
        self.targets.clear()
        self.lines.clear()

    def set_enable(self, enable: bool):
        """Start / stop ongoing graphing"""
        self.enable = enable


def run_plotter(is_running:Event, world_model):
    """
    This will run inside its own process.
    Continuously fetch data from the world model and update the plot.

    The window opens straight away on the fallback field, then swaps to the real
    SSL-Vision geometry as soon as the first geometry packet reaches the world model.
    """
    w = world_model
    plotter = Plotter(enable=True, field=w.get_field())

    plt.show(block=False)

    while is_running.is_set():
        try:
            # picks up the real field dimensions once vision has sent geometry
            plotter.set_field(w.get_field())

            frame = w.get_latest_frame()  # fetch live data

            if frame is None:
                # nothing from vision yet - idle instead of spinning a core
                time.sleep(0.05)
                continue

            # prepare robot lists
            robots_yellow = [(r.x, r.y, r.o, r.id) for r in frame.robots_yellow] if frame.robots_yellow else []
            robots_blue   = [(r.x, r.y, r.o, r.id) for r in frame.robots_blue] if frame.robots_blue else []

            # ball
            ball = (frame.ball.x, frame.ball.y) if frame.ball else None

            # update the plot
            plotter.update(robots_yellow, robots_blue, ball)

            plt.pause(0.01)  # small delay to reduce CPU usage
        except KeyboardInterrupt:
            break
    print("Plotter exited")
