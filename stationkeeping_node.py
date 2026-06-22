#!/usr/bin/env python3
import math
import os
from collections import deque
from datetime import datetime

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Imu, NavSatFix
from std_msgs.msg import Float64


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def angle_lerp(a: float, b: float, weight: float) -> float:
    weight = clamp(weight, 0.0, 1.0)
    return normalize_angle(a + normalize_angle(b - a) * weight)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-6:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class SimplePid:
    def __init__(self, kp: float, ki: float, kd: float, i_limit: float):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.i_limit = abs(i_limit)
        self.integral = 0.0
        self.last_error = None

    def reset(self) -> None:
        self.integral = 0.0
        self.last_error = None

    def update(self, error: float, dt: float, integrate: bool = True) -> float:
        if dt <= 1e-6:
            derivative = 0.0
        else:
            derivative = 0.0 if self.last_error is None else (error - self.last_error) / dt
        self.last_error = error

        if integrate and dt > 1e-6:
            self.integral += error * dt
            self.integral = clamp(self.integral, -self.i_limit, self.i_limit)

        return self.kp * error + self.ki * self.integral + self.kd * derivative


class StationkeepingPlotter:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.ready = False
        self.last_draw_time = 0.0
        self.draw_interval = 0.5

        if not enabled:
            return

        try:
            import matplotlib.pyplot as plt

            self.plt = plt
            self.plt.ion()
            self.fig, self.ax = self.plt.subplots(figsize=(7, 7))
            self.ready = True
        except Exception:
            self.enabled = False
            self.ready = False

    def update(
        self,
        now_sec: float,
        path_points,
        goal_x: float,
        goal_y: float,
        x: float,
        y: float,
        yaw: float,
        goal_yaw: float,
        state: str,
        distance: float,
        speed: float,
    ) -> None:
        if not self.ready:
            return
        if now_sec - self.last_draw_time < self.draw_interval:
            return
        self.last_draw_time = now_sec

        xs = [p[0] for p in path_points]
        ys = [p[1] for p in path_points]

        self.ax.clear()
        if xs and ys:
            self.ax.plot(xs, ys, color="tab:blue", linewidth=1.5, label="trajectory")

        self.ax.scatter([goal_x], [goal_y], color="red", marker="x", s=100, label="goal")
        self.ax.scatter([x], [y], color="green", s=50, label="boat")

        arrow_len = 0.9
        self.ax.arrow(
            x,
            y,
            arrow_len * math.cos(yaw),
            arrow_len * math.sin(yaw),
            width=0.03,
            head_width=0.18,
            color="green",
            length_includes_head=True,
        )
        self.ax.arrow(
            goal_x,
            goal_y,
            arrow_len * math.cos(goal_yaw),
            arrow_len * math.sin(goal_yaw),
            width=0.02,
            head_width=0.16,
            color="red",
            length_includes_head=True,
        )

        self.ax.set_title(
            f"state={state}  dist={distance:.2f}m  speed={speed:.2f}m/s"
        )
        self.ax.set_xlabel("East [m]")
        self.ax.set_ylabel("North [m]")
        self.ax.grid(True, alpha=0.3)
        self.ax.axis("equal")
        self.ax.legend(loc="upper right")

        span = 8.0
        self.ax.set_xlim(min(goal_x, x) - span, max(goal_x, x) + span)
        self.ax.set_ylim(min(goal_y, y) - span, max(goal_y, y) + span)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


class StationkeepingNode(Node):
    EARTH_RADIUS = 6378137.0

    CONTROL_DT = 0.10
    INFO_LOG_INTERVAL = 1.0
    ENABLE_PLOT = False

    MAX_THRUST = 220.0
    MAX_TURN_THRUST = 82.0
    MAX_REVERSE_THRUST = 120.0

    ACTIVE_SPEED_MAX = 0.90
    REVERSE_SPEED_MAX = 0.16
    BRAKE_ACCEL = 0.10

    FIELD_YAW_BLEND_START = 4.80
    FIELD_YAW_BLEND_END = 0.90
    FIELD_SLOW_START = 4.20
    LATERAL_GATE_WIDTH = 0.85
    YAW_TARGET_FILTER_TAU = 0.60

    LOCK_DIST = 0.75
    LOCK_YAW = math.radians(12.0)
    LOCK_SPEED = 0.12
    SETTLE_DIST = 0.90
    SETTLE_YAW = math.radians(12.0)
    SETTLE_SPEED = 0.12
    SETTLE_HOLD_TIME = 0.8
    UNLOCK_DIST = 1.50
    UNLOCK_YAW = math.radians(40.0)

    def __init__(self) -> None:
        super().__init__("stationkeeping_node")

        self.left_thrust_pub = self.create_publisher(Float64, "/wamv/thrusters/left/thrust", 10)
        self.right_thrust_pub = self.create_publisher(Float64, "/wamv/thrusters/right/thrust", 10)
        self.left_pos_pub = self.create_publisher(Float64, "/wamv/thrusters/left/pos", 10)
        self.right_pos_pub = self.create_publisher(Float64, "/wamv/thrusters/right/pos", 10)

        self.create_subscription(NavSatFix, "/wamv/sensors/gps/gps/fix", self.gps_callback, 10)
        self.create_subscription(Imu, "/wamv/sensors/imu/imu/data", self.imu_callback, 10)
        self.create_subscription(PoseStamped, "/vrx/stationkeeping/goal", self.goal_callback, 10)

        self.timer = self.create_timer(self.CONTROL_DT, self.control_loop)

        self.origin_lat = None
        self.origin_lon = None

        self.x = None
        self.y = None
        self.yaw = None
        self.goal_x = None
        self.goal_y = None
        self.goal_yaw = None
        self.pending_pose_goal = None

        self.last_gps_time = None
        self.last_x = None
        self.last_y = None
        self.vx = 0.0
        self.vy = 0.0
        self.heading_rate = 0.0
        self.goal_yaw_rate = 0.0
        self.last_heading_error = None
        self.last_goal_yaw_error = None
        self.filtered_yaw_target = None

        self.state = "WAITING"
        self.state_since = self.now_sec()
        self.last_control_time = self.now_sec()

        self.path_points = deque(maxlen=6000)
        self.plotter = StationkeepingPlotter(self.ENABLE_PLOT)

        source_dir = os.path.dirname(os.path.abspath(__file__))
        log_name = f"stationkeeping_info_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        self.log_path = os.path.join(source_dir, log_name)
        self.last_info_log_time = 0.0

        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(
                "time,state,distance,body_x,body_y,heading_error,goal_yaw_error,"
                "speed,surge_speed,desired_speed,yaw_target,yaw_error,left,right\n"
            )

        self.yaw_pid = SimplePid(kp=72.0, ki=0.0, kd=18.0, i_limit=0.0)
        self.hold_yaw_pid = SimplePid(kp=68.0, ki=0.0, kd=22.0, i_limit=0.0)
        self.surge_pid = SimplePid(kp=110.0, ki=5.0, kd=0.0, i_limit=0.8)

        self.settle_start = None

        self.get_logger().info(f"Logging stationkeeping info to: {self.log_path}")

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def ll_to_xy(self, lat: float, lon: float):
        d_lat = math.radians(lat - self.origin_lat)
        d_lon = math.radians(lon - self.origin_lon)
        x = self.EARTH_RADIUS * d_lon * math.cos(math.radians(self.origin_lat))
        y = self.EARTH_RADIUS * d_lat
        return x, y

    def gps_callback(self, msg: NavSatFix) -> None:
        if self.origin_lat is None:
            self.origin_lat = msg.latitude
            self.origin_lon = msg.longitude
            self.get_logger().info(
                f"Local origin set: lat={self.origin_lat:.8f}, lon={self.origin_lon:.8f}"
            )
            if self.pending_pose_goal is not None:
                self.apply_pose_goal(self.pending_pose_goal)
                self.pending_pose_goal = None

        x, y = self.ll_to_xy(msg.latitude, msg.longitude)
        now = self.now_sec()

        if self.last_gps_time is not None and self.last_x is not None and self.last_y is not None:
            dt = now - self.last_gps_time
            if dt > 1e-3:
                raw_vx = (x - self.last_x) / dt
                raw_vy = (y - self.last_y) / dt
                alpha = clamp(dt / (0.7 + dt), 0.0, 1.0)
                self.vx = (1.0 - alpha) * self.vx + alpha * raw_vx
                self.vy = (1.0 - alpha) * self.vy + alpha * raw_vy

        self.x = x
        self.y = y
        self.last_x = x
        self.last_y = y
        self.last_gps_time = now
        self.path_points.append((x, y))

    def imu_callback(self, msg: Imu) -> None:
        q = msg.orientation
        self.yaw = quat_to_yaw(q.x, q.y, q.z, q.w)

    def goal_callback(self, msg: PoseStamped) -> None:
        if self.origin_lat is None:
            self.pending_pose_goal = msg
            self.get_logger().warn("Pose goal received before GPS origin is ready, caching it.")
            return

        self.apply_pose_goal(msg)

    def apply_pose_goal(self, msg: PoseStamped) -> None:
        raw_x = msg.pose.position.x
        raw_y = msg.pose.position.y
        if -90.0 <= raw_x <= 90.0 and -180.0 <= raw_y <= 180.0:
            self.goal_x, self.goal_y = self.ll_to_xy(raw_x, raw_y)
            goal_kind = "lat/lon pose"
        else:
            self.goal_x = raw_x
            self.goal_y = raw_y
            goal_kind = "local pose"

        q = msg.pose.orientation
        self.goal_yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        self.filtered_yaw_target = None
        self.get_logger().info(
            f"Pose goal updated ({goal_kind}): x={self.goal_x:.2f}, y={self.goal_y:.2f}, yaw={self.goal_yaw:.2f}"
        )

    def publish_cmd(self, left: float, right: float, left_pos: float = 0.0, right_pos: float = 0.0):
        if not rclpy.ok():
            return

        left = clamp(left, -self.MAX_REVERSE_THRUST, self.MAX_THRUST)
        right = clamp(right, -self.MAX_REVERSE_THRUST, self.MAX_THRUST)

        self.left_thrust_pub.publish(Float64(data=left))
        self.right_thrust_pub.publish(Float64(data=right))
        self.left_pos_pub.publish(Float64(data=left_pos))
        self.right_pos_pub.publish(Float64(data=right_pos))

    def set_state(self, new_state: str) -> None:
        if new_state == self.state:
            return
        self.state = new_state
        self.state_since = self.now_sec()
        self.get_logger().info(f"State -> {self.state}")

        if new_state == "ACTIVE":
            self.surge_pid.reset()
            self.filtered_yaw_target = None
        if new_state == "LOCKED":
            self.yaw_pid.reset()
            self.hold_yaw_pid.reset()
            self.surge_pid.reset()

    def log_info(
        self,
        now: float,
        distance: float,
        body_x: float,
        body_y: float,
        heading_error: float,
        goal_yaw_error: float,
        speed: float,
        surge_speed: float,
        desired_speed: float,
        yaw_target: float,
        yaw_error: float,
        left_cmd: float,
        right_cmd: float,
    ) -> None:
        if now - self.last_info_log_time < self.INFO_LOG_INTERVAL:
            return

        self.last_info_log_time = now
        line = (
            f"{now:.2f},{self.state},{distance:.3f},{body_x:.3f},{body_y:.3f},"
            f"{heading_error:.3f},{goal_yaw_error:.3f},{speed:.3f},{surge_speed:.3f},"
            f"{desired_speed:.3f},{yaw_target:.3f},{yaw_error:.3f},{left_cmd:.1f},{right_cmd:.1f}\n"
        )
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line)

        self.get_logger().info(
            f"distance={distance:.2f}, body_x={body_x:.2f}, body_y={body_y:.2f}, "
            f"heading_error={heading_error:.2f}, goal_yaw_error={goal_yaw_error:.2f}, "
            f"speed={speed:.2f}, desired_speed={desired_speed:.2f}, "
            f"left={left_cmd:.1f}, right={right_cmd:.1f}, state={self.state}"
        )

    def control_loop(self) -> None:
        now = self.now_sec()
        dt = now - self.last_control_time
        self.last_control_time = now
        dt = max(dt, 1e-3)

        if None in (self.x, self.y, self.yaw, self.goal_x, self.goal_y, self.goal_yaw):
            self.publish_cmd(0.0, 0.0, 0.0, 0.0)
            return

        east_error = self.goal_x - self.x
        north_error = self.goal_y - self.y
        distance = math.hypot(east_error, north_error)

        heading_to_goal = math.atan2(north_error, east_error)
        heading_error = normalize_angle(heading_to_goal - self.yaw)
        goal_yaw_error = normalize_angle(self.goal_yaw - self.yaw)

        self.heading_rate = 0.0 if self.last_heading_error is None else (heading_error - self.last_heading_error) / dt
        self.goal_yaw_rate = (
            0.0 if self.last_goal_yaw_error is None else (goal_yaw_error - self.last_goal_yaw_error) / dt
        )
        self.last_heading_error = heading_error
        self.last_goal_yaw_error = goal_yaw_error

        c = math.cos(self.yaw)
        s = math.sin(self.yaw)
        body_x = c * east_error + s * north_error
        body_y = -s * east_error + c * north_error

        speed = math.hypot(self.vx, self.vy)
        surge_speed = c * self.vx + s * self.vy

        if self.state == "WAITING":
            self.set_state("ACTIVE")

        is_settled = (
            distance < self.SETTLE_DIST
            and abs(goal_yaw_error) < self.SETTLE_YAW
            and speed < self.SETTLE_SPEED
        )
        if self.state == "ACTIVE":
            if is_settled:
                if self.settle_start is None:
                    self.settle_start = now
                if now - self.settle_start > self.SETTLE_HOLD_TIME:
                    self.set_state("LOCKED")
            else:
                self.settle_start = None

        if self.state == "LOCKED":
            if distance > self.UNLOCK_DIST or abs(goal_yaw_error) > self.UNLOCK_YAW:
                self.set_state("ACTIVE")
            else:
                yaw_target = self.goal_yaw
                yaw_error = goal_yaw_error
                desired_speed = 0.0
                self.publish_cmd(0.0, 0.0, 0.0, 0.0)
                self.log_info(
                    now,
                    distance,
                    body_x,
                    body_y,
                    heading_error,
                    goal_yaw_error,
                    speed,
                    surge_speed,
                    desired_speed,
                    yaw_target,
                    yaw_error,
                    0.0,
                    0.0,
                )
                self.plotter.update(
                    now,
                    self.path_points,
                    self.goal_x,
                    self.goal_y,
                    self.x,
                    self.y,
                    self.yaw,
                    self.goal_yaw,
                    self.state,
                    distance,
                    speed,
                )
                return

        reversing = abs(heading_error) > math.radians(115.0)
        if reversing:
            yaw_target = normalize_angle(heading_to_goal + math.pi)
            stop_distance = max(0.0, distance - self.SETTLE_DIST)
            desired_speed = -min(
                self.REVERSE_SPEED_MAX,
                math.sqrt(max(0.0, 2.0 * self.BRAKE_ACCEL * stop_distance)),
            )
        else:
            distance_weight = 1.0 - smoothstep(
                self.FIELD_YAW_BLEND_END,
                self.FIELD_YAW_BLEND_START,
                distance,
            )
            lateral_gate = clamp(1.0 - abs(body_y) / self.LATERAL_GATE_WIDTH, 0.0, 1.0)
            heading_gate = clamp(1.0 - abs(heading_error) / math.radians(75.0), 0.0, 1.0)
            yaw_need = clamp(
                (abs(goal_yaw_error) - math.radians(12.0)) / math.radians(55.0),
                0.0,
                1.0,
            )
            goal_weight = distance_weight * lateral_gate * lateral_gate * (0.45 + 0.55 * heading_gate)
            if distance < 1.15 and abs(body_y) < 0.55:
                goal_weight = max(goal_weight, 0.55 * yaw_need)
            if distance < 0.65 and abs(body_y) < 0.55:
                goal_weight = max(goal_weight, 0.85)
            if distance < 0.55 and abs(body_y) < 0.45:
                goal_weight = 1.0

            yaw_target = angle_lerp(heading_to_goal, self.goal_yaw, goal_weight)
            yaw_error_preview = normalize_angle(yaw_target - self.yaw)
            stop_distance = max(0.0, distance - self.LOCK_DIST)
            desired_speed = min(
                self.ACTIVE_SPEED_MAX,
                math.sqrt(max(0.0, 2.0 * self.BRAKE_ACCEL * stop_distance)),
            )
            desired_speed *= clamp(math.cos(yaw_error_preview), 0.0, 1.0)

            yaw_slow = 1.0 - smoothstep(
                self.FIELD_YAW_BLEND_END,
                self.FIELD_SLOW_START,
                distance,
            )
            yaw_slow *= clamp(
                (abs(goal_yaw_error) - math.radians(15.0)) / math.radians(55.0),
                0.0,
                1.0,
            )
            desired_speed *= 1.0 - 0.65 * yaw_slow
            if distance > self.SETTLE_DIST and abs(body_y) > 0.65:
                desired_speed = max(
                    desired_speed,
                    min(0.18, 0.18 * clamp((distance - self.SETTLE_DIST) / 1.2, 0.0, 1.0)),
                )
            if distance < 1.00 and abs(goal_yaw_error) > math.radians(25.0):
                desired_speed = min(desired_speed, 0.05)
            if distance < 0.60:
                desired_speed = min(desired_speed, 0.04)

        if self.filtered_yaw_target is None:
            self.filtered_yaw_target = yaw_target
        else:
            yaw_alpha = clamp(dt / (self.YAW_TARGET_FILTER_TAU + dt), 0.0, 1.0)
            self.filtered_yaw_target = angle_lerp(self.filtered_yaw_target, yaw_target, yaw_alpha)
        yaw_target = self.filtered_yaw_target
        yaw_error = normalize_angle(yaw_target - self.yaw)

        turn_cmd = self.hold_yaw_pid.update(yaw_error, dt, integrate=False)
        if distance < 0.80:
            turn_cmd *= 1.18
        surge_cmd = self.surge_pid.update(desired_speed - surge_speed, dt, integrate=True)
        surge_cmd -= 14.0 * clamp(body_y / 1.2, -1.0, 1.0) * clamp(
            abs(yaw_error) / math.radians(70.0),
            0.0,
            1.0,
        )

        if desired_speed <= 0.05 and surge_speed > 0.12:
            surge_cmd -= 65.0 * clamp((surge_speed - 0.12) / 0.35, 0.0, 1.0)

        turn_cmd = clamp(turn_cmd, -self.MAX_TURN_THRUST, self.MAX_TURN_THRUST)
        surge_cmd = clamp(surge_cmd, -70.0, 140.0)

        left_cmd = surge_cmd - turn_cmd
        right_cmd = surge_cmd + turn_cmd

        if (
            distance < self.LOCK_DIST
            and abs(goal_yaw_error) < self.LOCK_YAW
            and speed < self.LOCK_SPEED
        ):
            self.settle_start = now if self.settle_start is None else self.settle_start
            left_cmd = 0.0
            right_cmd = 0.0
            desired_speed = 0.0

        self.publish_cmd(left_cmd, right_cmd, 0.0, 0.0)

        self.log_info(
            now,
            distance,
            body_x,
            body_y,
            heading_error,
            goal_yaw_error,
            speed,
            surge_speed,
            desired_speed,
            yaw_target,
            yaw_error,
            left_cmd,
            right_cmd,
        )

        self.plotter.update(
            now,
            self.path_points,
            self.goal_x,
            self.goal_y,
            self.x,
            self.y,
            self.yaw,
            self.goal_yaw,
            self.state,
            distance,
            speed,
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StationkeepingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.publish_cmd(0.0, 0.0, 0.0, 0.0)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
