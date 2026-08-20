"""
Run scenarios against grSim (or the mock) and report what happened.

    # against a running grSim
    python -m TeamControl.SSL.grSim.run_scenarios

    # no grSim installed - spin up the mock as well
    python -m TeamControl.SSL.grSim.run_scenarios --mock

    # find out whether grSim's replacement heading is degrees or radians
    python -m TeamControl.SSL.grSim.run_scenarios --verify-units

    # one scenario by name
    python -m TeamControl.SSL.grSim.run_scenarios --only "straight shot"

This starts its own vision worker and world model, so it does not need main.py
running - and should not be run alongside it, or both will be listening.
"""

import argparse
import math
import sys
import time
from multiprocessing import Event, Process, Queue

from TeamControl.process_workers.vision_runner import VisionProcess
from TeamControl.process_workers.wm_runner import WMWorker
from TeamControl.world.model_manager import WorldModelManager
from TeamControl.utils.yaml_config import Config

from TeamControl.SSL.grSim.scenario import (
    BallState, RobotPlacement, Scenario, ScenarioRunner,
    GRSIM_DIR_IN_DEGREES,
)

GOAL_LINE_X = -4500.0   # mm, defending goal
GOAL_HALF_WIDTH = 500.0

# Distinct colours for overlaid scenario tracks.
TRACK_COLOURS = ["#ff4d4d", "#4da6ff", "#ffd24d", "#8cff4d", "#ff4dd2"]


def plot_results(results, out_path):
    """
    Draw every scenario's ball track onto one field, using the team plotter.

    Reuses Plotter so the pitch is drawn by the same code the live view uses -
    if the field looks right here, it looks right there.
    """
    import matplotlib
    matplotlib.use("Agg")          # render to file, no window needed
    import matplotlib.pyplot as plt
    from TeamControl.plotter.plot import Plotter

    plotter = Plotter(enable=True)
    ax = plotter.ax

    for i, result in enumerate(results):
        track = result.ball_track
        if not track:
            continue
        colour = TRACK_COLOURS[i % len(TRACK_COLOURS)]
        xs = [row[1] for row in track]
        ys = [row[2] for row in track]
        ax.plot(xs, ys, "-", color=colour, linewidth=2, zorder=6,
                label=result.scenario.name)
        ax.scatter(xs[0], ys[0], s=55, c=colour, edgecolors="black",
                   zorder=7, marker="o")
        ax.scatter(xs[-1], ys[-1], s=70, c=colour, edgecolors="black",
                   zorder=7, marker="X")

        crossing = result.crosses_x(GOAL_LINE_X)
        if crossing is not None:
            ax.scatter(GOAL_LINE_X, crossing[1], s=90, facecolors="none",
                       edgecolors=colour, linewidths=2, zorder=8)

    # Robots differ per scenario, so only one set can be shown. Draw the last
    # scenario that placed any, and say so in the subtitle rather than letting
    # the reader assume those robots were there for every track.
    from_scenario = next((r.scenario for r in reversed(results) if r.scenario.robots), None)
    if from_scenario is not None:
        placed = from_scenario.robots
        plotter._draw_robots(
            [(p.x, p.y, p.orientation, p.robot_id) for p in placed if p.is_yellow])
        plotter._draw_robots(
            [(p.x, p.y, p.orientation, p.robot_id) for p in placed if not p.is_yellow],
            team_color="blue")

    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    subtitle = f"robots shown: {from_scenario.name}" if from_scenario else "no robots placed"
    ax.set_title(
        "grSim scenario ball tracks   o start   x end   ring = goal-line crossing\n"
        f"{subtitle}",
        fontsize=10)
    plotter.fig.savefig(out_path, dpi=110, bbox_inches="tight")
    print(f"\nplot written to {out_path}")


# ============================= scenario library =============================

def shot_scenarios() -> list[Scenario]:
    """
    Shots at the defending goal, for checking interception maths.

    Each one is a known trajectory, so goal_trajectory.py and
    time_to_intercept.py can be checked against what actually happened
    rather than against a hand-written guess.
    """
    return [
        Scenario(
            name="straight shot",
            description="dead centre, should cross the goal line at y=0",
            ball=BallState(x=0, y=0, vx=-3000, vy=0),
            robots=[RobotPlacement(robot_id=0, x=-4200, y=0, orientation=0)],
            duration_s=2.0,
        ),
        Scenario(
            name="angled shot",
            description="from the right wing, curving back toward the goal mouth",
            ball=BallState(x=0, y=-1500, vx=-3000, vy=900),
            robots=[RobotPlacement(robot_id=0, x=-4200, y=0, orientation=0)],
            duration_s=2.0,
        ),
        Scenario(
            name="shot going wide",
            description="steep enough to miss the goal mouth entirely",
            ball=BallState(x=0, y=0, vx=-2500, vy=2500),
            robots=[RobotPlacement(robot_id=0, x=-4200, y=0, orientation=0)],
            duration_s=2.0,
        ),
        Scenario(
            name="slow roller",
            description="should decelerate and may stop short of the line",
            ball=BallState(x=-1500, y=200, vx=-800, vy=0),
            robots=[RobotPlacement(robot_id=0, x=-4200, y=0, orientation=0)],
            duration_s=2.5,
        ),
    ]


def crowd_scenario() -> Scenario:
    """A congested midfield, for exercising the path planner's obstacle handling."""
    return Scenario(
        name="crowded midfield",
        description="six robots boxing in the ball, no shot involved",
        ball=BallState(x=0, y=0),
        robots=[
            RobotPlacement(robot_id=0, x=-600, y=0, orientation=0.0, is_yellow=True),
            RobotPlacement(robot_id=1, x=600, y=0, orientation=math.pi, is_yellow=True),
            RobotPlacement(robot_id=2, x=0, y=700, orientation=-math.pi / 2, is_yellow=True),
            RobotPlacement(robot_id=0, x=0, y=-700, orientation=math.pi / 2, is_yellow=False),
            RobotPlacement(robot_id=1, x=-900, y=900, orientation=0.0, is_yellow=False),
            RobotPlacement(robot_id=2, x=900, y=-900, orientation=math.pi, is_yellow=False),
        ],
        duration_s=1.0,
    )


# ============================== units calibration ==============================

def verify_units(runner: ScenarioRunner) -> int:
    """
    Teleport a robot to a known heading and see what vision reports back.

    grSim's replacement 'dir' field is believed to be degrees, but that has not
    been confirmed against every build. Asking for a quarter turn and measuring
    the answer settles it.
    """
    print("\n=== heading convention check ===")
    print(f"scenario.GRSIM_DIR_IN_DEGREES is currently {GRSIM_DIR_IN_DEGREES}")

    target_rad = math.pi / 2   # a quarter turn
    runner.place_robot(RobotPlacement(robot_id=0, x=0, y=0, orientation=target_rad))
    time.sleep(0.6)

    samples = runner.record(0.4)
    observed = [s.robots[(True, 0)][2] for s in samples if (True, 0) in s.robots]
    if not observed:
        print("robot 0 was never seen - is the simulator running and publishing?")
        return 1

    got = observed[-1]
    error = abs((got - target_rad + math.pi) % (2 * math.pi) - math.pi)
    print(f"asked for : {target_rad:+.3f} rad ({math.degrees(target_rad):+.1f} deg)")
    print(f"observed  : {got:+.3f} rad ({math.degrees(got):+.1f} deg)")

    if error < 0.1:
        print(f"\nMATCH - GRSIM_DIR_IN_DEGREES={GRSIM_DIR_IN_DEGREES} is correct. Nothing to change.")
        return 0
    print(f"\nMISMATCH - off by {math.degrees(error):.1f} deg.")
    print(f"Set GRSIM_DIR_IN_DEGREES = {not GRSIM_DIR_IN_DEGREES} in scenario.py and re-run.")
    return 1


# ================================= reporting =================================

def report(result) -> None:
    print("\n" + "-" * 68)
    print(result.summary())

    crossing = result.crosses_x(GOAL_LINE_X)
    if crossing is not None:
        t, y = crossing
        verdict = "ON TARGET" if abs(y) <= GOAL_HALF_WIDTH else "wide"
        print(f"  goal line        : crossed at y={y:+8.1f} mm, t={t:.2f}s  [{verdict}]")
    else:
        print(f"  goal line        : never reached x={GOAL_LINE_X:.0f}")

    keeper = result.closest_approach(robot_id=0, is_yellow=True)
    if keeper is not None:
        print(f"  closest to Y0    : {keeper:8.1f} mm")


def run_suite(runner: ScenarioRunner, only: str = None, plot_path: str = None) -> int:
    scenarios = shot_scenarios() + [crowd_scenario()]
    if only:
        scenarios = [s for s in scenarios if only.lower() in s.name.lower()]
        if not scenarios:
            print(f"no scenario matching {only!r}")
            return 1

    print(f"\nrunning {len(scenarios)} scenario(s)")
    results = [runner.run(s) for s in scenarios]
    for result in results:
        report(result)

    if plot_path:
        plot_results(results, plot_path)

    print("\n" + "=" * 68)
    seen = sum(1 for r in results if r.saw_ball)
    print(f"{seen}/{len(results)} scenarios saw the ball")
    return 0 if seen == len(results) else 1


# =================================== main ===================================

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mock", action="store_true",
                        help="run the built-in mock instead of needing real grSim")
    parser.add_argument("--verify-units", action="store_true",
                        help="check whether grSim's replacement heading is degrees or radians")
    parser.add_argument("--only", metavar="NAME", help="run only scenarios matching NAME")
    parser.add_argument("--plot", metavar="PATH", nargs="?", const="scenario_tracks.png",
                        help="draw the ball tracks onto a field image (default scenario_tracks.png)")
    parser.add_argument("--warmup", type=float, default=2.0,
                        help="seconds to wait for the first vision frame (default 2)")
    args = parser.parse_args(argv)

    config = Config()
    is_running = Event()
    is_running.set()
    processes = []

    if args.mock:
        from TeamControl.SSL.grSim.mock_grsim import run_mock_grsim
        processes.append(Process(
            target=run_mock_grsim,
            args=(is_running, config.vision_port, config.grSim_addr[1], 4),
            daemon=True,
        ))

    vision_q, gc_q = Queue(), Queue()
    processes.append(Process(
        target=VisionProcess.run_worker,
        args=(is_running, None, vision_q, config.use_grSim_vision, config.vision_port),
        daemon=True,
    ))

    manager = WorldModelManager()
    manager.start()
    wm = manager.WorldModel()

    processes.append(Process(
        target=WMWorker.run_worker,
        args=(is_running, None, wm, vision_q, gc_q),
        daemon=True,
    ))

    for p in processes:
        p.start()

    try:
        print(f"waiting up to {args.warmup:.0f}s for vision on port {config.vision_port} "
              f"({config.vision_source})...")
        deadline = time.time() + args.warmup
        while time.time() < deadline and wm.get_latest_frame() is None:
            time.sleep(0.05)

        if wm.get_latest_frame() is None:
            print(f"\nno vision frames arrived on port {config.vision_port}.")
            print("Is the simulator running, and is its vision port the same?")
            print("Try --mock to run without it.")
            return 1
        print("vision is live.\n")

        sender_addr = ("127.0.0.1", config.grSim_addr[1]) if args.mock else config.grSim_addr
        from TeamControl.network.ssl_sockets import grSimSender
        runner = ScenarioRunner(wm, sender=grSimSender(*sender_addr))

        if args.verify_units:
            return verify_units(runner)
        return run_suite(runner, args.only, args.plot)

    finally:
        is_running.clear()
        for p in processes:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
        manager.shutdown()


if __name__ == "__main__":
    sys.exit(main())
