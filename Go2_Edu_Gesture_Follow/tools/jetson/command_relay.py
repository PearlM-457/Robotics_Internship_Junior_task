#!/usr/bin/env python3
"""Command relay for the Go2's Jetson: lets the laptop move the robot over Wi-Fi.

The laptop can't reach the robot's DDS over Wi-Fi, but the Jetson is wired to it inside.
This program receives high-level commands from the laptop (Move, StopMove, Sit, StandUp ...)
and passes them to Unitree's SportClient, i.e. Unitree's own walking controller.

Runs ON THE JETSON (Python 3.8, unitree_sdk2py + cyclonedds 0.10.2 in ~/companion/venv).

SAFETY (on top of the laptop's safe_move and triple lock):
  * without --arm it only prints what it would do (dry run), nothing reaches the robot;
  * only a short list of high-level commands is accepted (no low-level / joint control);
  * Move speeds are clipped to --max-v / --max-yaw here too;
  * the laptop sends a heartbeat 10x per second; if the robot is walking and nothing
    arrives for --watchdog seconds (Wi-Fi drop, laptop crash), it sends StopMove itself;
  * when the laptop disconnects, or on Ctrl+C here: StopMove.
The remote control (L2+B) always works and overrides all of this.

LOG: every command, and (when armed) the robot's own measured speed 20x per second, go to
~/companion/logs/relay_<date_time>.csv. Copy it to the laptop and run
apps/relay_report.py on it: commanded speed vs real speed.

    source ~/companion/venv/bin/activate
    python3 command_relay.py                 # dry run: prints only
    python3 command_relay.py --arm           # real: asks you to type ARM first
"""

import argparse
import csv
import json
import os
import socket
import threading
import time

ALLOWED = {"Move", "StopMove", "Sit", "RiseSit", "StandUp", "StandDown", "BalanceStand",
           "Heart", "Hello", "Dance1"}


class Relay:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.moving = False
        self.last_msg = time.monotonic()
        self.client = None
        log_dir = os.path.expanduser(args.log_dir)
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, time.strftime("relay_%Y-%m-%d_%H%M%S.csv"))
        self._log_file = open(self.log_path, "w", newline="")
        self._log = csv.writer(self._log_file)
        self._log.writerow(["t", "kind", "name", "vx", "vy", "vyaw", "body_height", "mode"])
        self._last_state_t = 0.0
        if args.arm:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize
            from unitree_sdk2py.go2.sport.sport_client import SportClient

            ChannelFactoryInitialize(0, args.interface)
            self.client = SportClient()
            self.client.SetTimeout(10.0)
            self.client.Init()
            from unitree_sdk2py.core.channel import ChannelSubscriber
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

            self._state_sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
            self._state_sub.Init(self.on_state, 10)

    def write(self, row):
        self._log.writerow(row)
        self._log_file.flush()  # ~25 small lines per second: cheap, and nothing is lost on a crash

    def on_state(self, msg):
        """The robot's own measured motion (read-only), 20x per second into the log."""
        t = time.monotonic()
        if t - self._last_state_t < 0.05:
            return
        self._last_state_t = t
        with self.lock:
            self.write(["%.3f" % t, "state", "", "%.3f" % msg.velocity[0], "%.3f" % msg.velocity[1],
                        "%.3f" % msg.yaw_speed, "%.3f" % msg.body_height, msg.mode])

    def call(self, name, a=()):
        if name not in ALLOWED:
            print("REFUSED (not allowed): %s" % name)
            return
        if name == "Move":
            vx, vy, vyaw = (float(x) for x in (list(a) + [0, 0, 0])[:3])
            lim, ylim = self.args.max_v, self.args.max_yaw
            vx = max(-lim, min(lim, vx))
            vy = max(-lim, min(lim, vy))
            vyaw = max(-ylim, min(ylim, vyaw))
            a = (vx, vy, vyaw)
            self.moving = bool(vx or vy or vyaw)
        else:
            self.moving = False
        print("%s %s%s" % (name, tuple(round(x, 3) for x in a) if a else "",
                           "" if self.client else "   [dry run]"))
        v = (list(a) + [0, 0, 0])[:3] if name == "Move" else [0, 0, 0]
        self.write(["%.3f" % time.monotonic(), "cmd", name] + ["%.3f" % x for x in v] + ["", ""])
        if self.client is not None:
            getattr(self.client, name)(*a)

    def stop(self, why):
        with self.lock:
            print("STOP: %s" % why)
            self.call("StopMove")

    def watchdog(self):
        while True:
            time.sleep(0.05)
            with self.lock:
                quiet = time.monotonic() - self.last_msg
                if self.moving and quiet > self.args.watchdog:
                    print("WATCHDOG: nothing from the laptop for %.2f s" % quiet)
                    self.call("StopMove")

    def serve(self, conn):
        buf = b""
        conn.settimeout(1.0)
        while True:
            try:
                data = conn.recv(4096)
            except socket.timeout:
                continue
            if not data:
                return
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                with self.lock:
                    self.last_msg = time.monotonic()
                    if msg.get("m") != "ping":
                        self.call(msg.get("m"), msg.get("a") or ())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--arm", action="store_true", help="really send to the robot (asks for ARM)")
    ap.add_argument("--interface", default="eth0", help="the Jetson's wire to the robot")
    ap.add_argument("--port", type=int, default=5006)
    ap.add_argument("--max-v", type=float, default=0.3, help="hard speed cap here [m/s]")
    ap.add_argument("--max-yaw", type=float, default=0.6, help="hard turn cap here [rad/s]")
    ap.add_argument("--watchdog", type=float, default=0.5, help="[s]")
    ap.add_argument("--log-dir", default="~/companion/logs")
    args = ap.parse_args()
    if args.arm:
        print("=== RELAY LIMITS: speed <= %.2f m/s, turn <= %.2f rad/s, watchdog %.2f s ==="
              % (args.max_v, args.max_yaw, args.watchdog))
        print("Remote in hand (L2+B)? Area clear?")
        if input("Type ARM to let the laptop move the robot: ").strip() != "ARM":
            print("not armed: dry run only")
            args.arm = False
    relay = Relay(args)
    threading.Thread(target=relay.watchdog, daemon=True).start()
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", args.port))
    server.listen(1)
    server.settimeout(0.5)
    print("relay %s, waiting for the laptop on port %d ..."
          % ("ARMED" if relay.client else "DRY RUN", args.port))
    try:
        while True:
            try:
                conn, addr = server.accept()
            except socket.timeout:
                continue
            print("laptop %s connected" % addr[0])
            with relay.lock:
                relay.last_msg = time.monotonic()
            try:
                relay.serve(conn)
            except OSError:
                pass
            finally:
                conn.close()
                relay.stop("laptop disconnected")
    except KeyboardInterrupt:
        relay.stop("Ctrl+C on the Jetson")
    finally:
        server.close()
        relay._log_file.close()
        print("log: %s" % relay.log_path)
        print("copy to the laptop: scp unitree@<jetson-ip>:%s data/" % relay.log_path)


if __name__ == "__main__":
    main()
