#!/usr/bin/env python3
import math
import os
from collections import deque
from datetime import datetime

import rclpy
from geometry_msgs.msg import Pose, PoseArray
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


class WayfindingPlotter:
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
            self.fig, self.ax = self.plt.subplots(figsize=(8, 7))
            self.ready = True
        except Exception:
            self.enabled = False
            self.ready = False

    def update(
        self,
        now_sec: float,
        path_points,
        waypoints,
        current_index: int,
        x: float,
        y: float,
        yaw: float,
        state: str,
        distance: float,
        speed: float,
    ) -> None:
        if not self.ready:
            return
        if now_sec - self.last_draw_time < self.draw_interval:
            return
        self.last_draw_time = now_sec

        self.ax.clear()

        xs = [p[0] for p in path_points]
        ys = [p[1] for p in path_points]
        if xs and ys:
            self.ax.plot(xs, ys, color="tab:blue", linewidth=1.5, label="trajectory")

        if waypoints:
            wx = [p[0] for p in waypoints]
            wy = [p[1] for p in waypoints]
            self.ax.plot(wx, wy, "--", color="0.55", linewidth=1.0, label="waypoint order")
            self.ax.scatter(wx, wy, color="tab:red", s=45, label="waypoints")
            for i, (px, py, pyaw) in enumerate(waypoints):
                color = "tab:orange" if i == current_index else "tab:red"
                self.ax.text(px, py, str(i + 1), color=color, fontsize=10)
                self.ax.arrow(
                    px,
                    py,
                    1.2 * math.cos(pyaw),
                    1.2 * math.sin(pyaw),
                    width=0.025,
                    head_width=0.18,
                    color=color,
                    length_includes_head=True,
                )

        self.ax.scatter([x], [y], color="tab:green", s=55, label="boat")
        self.ax.arrow(
            x,
            y,
            1.4 * math.cos(yaw),
            1.4 * math.sin(yaw),
            width=0.035,
            head_width=0.22,
            color="tab:green",
            length_includes_head=True,
        )

        self.ax.set_title(
            f"state={state}  wp={current_index + 1 if waypoints else 0}/{len(waypoints)}  "
            f"dist={distance:.2f}m  speed={speed:.2f}m/s"
        )
        self.ax.set_xlabel("East [m]")
        self.ax.set_ylabel("North [m]")
        self.ax.grid(True, alpha=0.3)
        self.ax.axis("equal")
        self.ax.legend(loc="upper right")

        all_x = xs + [p[0] for p in waypoints] + [x]
        all_y = ys + [p[1] for p in waypoints] + [y]
        if all_x and all_y:
            span = 12.0
            self.ax.set_xlim(min(all_x) - span, max(all_x) + span)
            self.ax.set_ylim(min(all_y) - span, max(all_y) + span)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


class WayfindingNode(Node):
    EARTH_RADIUS = 6378137.0

    CONTROL_DT = 0.10
    INFO_LOG_INTERVALS = (0.5, 1.0, 2.0)
    ENABLE_PLOT = False

    MAX_THRUST = 220.0
    MAX_REVERSE_THRUST = 90.0
    MAX_TURN_THRUST = 105.0

    CRUISE_SPEED_MAX = 1.35
    APPROACH_SPEED_MAX = 0.55
    FINAL_SPEED_MAX = 0.38
    REVERSE_SPEED_MAX = 0.13
    BRAKE_ACCEL = 0.20

    ACCEPT_RADIUS = 1.8
    FINAL_ACCEPT_RADIUS = 1.15
    YAW_ACCEPT = math.radians(38.0)
    FINAL_YAW_ACCEPT = math.radians(35.0)
    FINAL_TIGHT_ACCEPT_RADIUS = 0.85
    SWITCH_HOLD_TIME = 0.25

    YAW_BLEND_START = 3.8
    YAW_BLEND_END = 1.0
    YAW_TARGET_FILTER_TAU = 0.55

    def __init__(self) -> None:
        super().__init__("wayfinding_node")

        self.left_thrust_pub = self.create_publisher(Float64, "/wamv/thrusters/left/thrust", 10)
        self.right_thrust_pub = self.create_publisher(Float64, "/wamv/thrusters/right/thrust", 10)
        self.left_pos_pub = self.create_publisher(Float64, "/wamv/thrusters/left/pos", 10)
        self.right_pos_pub = self.create_publisher(Float64, "/wamv/thrusters/right/pos", 10)

        self.create_subscription(NavSatFix, "/wamv/sensors/gps/gps/fix", self.gps_callback, 10)
        self.create_subscription(Imu, "/wamv/sensors/imu/imu/data", self.imu_callback, 10)
        self.create_subscription(PoseArray, "/vrx/wayfinding/waypoints", self.waypoints_callback, 10)

        self.timer = self.create_timer(self.CONTROL_DT, self.control_loop)

        self.origin_lat = None
        self.origin_lon = None

        self.x = None
        self.y = None
        self.yaw = None

        self.raw_waypoints = []
        self.waypoints = []
        self.current_index = 0

        self.last_gps_time = None
        self.last_x = None
        self.last_y = None
        self.vx = 0.0
        self.vy = 0.0

        self.state = "WAITING"
        self.state_since = self.now_sec()
        self.last_control_time = self.now_sec()
        self.last_info_log_time = 0.0
        self.arrival_since = None
        self.filtered_yaw_target = None

        self.path_points = deque(maxlen=9000)
        self.plotter = WayfindingPlotter(self.ENABLE_PLOT)

        source_dir = os.path.dirname(os.path.abspath(__file__))
        log_name = f"wayfinding_info_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        self.log_path = os.path.join(source_dir, log_name)

        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(
                "time,state,wp_index,wp_count,distance,body_x,body_y,"
                "heading_error,wp_yaw_error,speed,surge_speed,desired_speed,"
                "yaw_target,yaw_error,left,right,x,y,target_x,target_y\n"
            )

        self.yaw_pid = SimplePid(kp=74.0, ki=0.0, kd=20.0, i_limit=0.0)
        self.surge_pid = SimplePid(kp=105.0, ki=4.0, kd=0.0, i_limit=0.9)

        self.get_logger().info(f"Logging wayfinding info to: {self.log_path}")
        self.get_logger().info(
            "Waiting for GPS, IMU, and /vrx/wayfinding/waypoints (geometry_msgs/PoseArray)."
        )

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def set_state(self, new_state: str) -> None:
        if new_state == self.state:
            return
        self.state = new_state
        self.state_since = self.now_sec()
        self.get_logger().info(f"State -> {self.state}")

    def ll_to_xy(self, lat: float, lon: float):
        d_lat = math.radians(lat - self.origin_lat)
        d_lon = math.radians(lon - self.origin_lon)
        x = self.EARTH_RADIUS * d_lon * math.cos(math.radians(self.origin_lat))
        y = self.EARTH_RADIUS * d_lat
        return x, y

    def pose_to_local_waypoint(self, pose: Pose):
        raw_x = pose.position.x
        raw_y = pose.position.y
        if -90.0 <= raw_x <= 90.0 and -180.0 <= raw_y <= 180.0:
            x, y = self.ll_to_xy(raw_x, raw_y)
        else:
            x, y = raw_x, raw_y

        q = pose.orientation
        yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        return x, y, yaw

    def rebuild_waypoints_if_ready(self) -> None:
        if self.origin_lat is None or not self.raw_waypoints:
            return

        self.waypoints = [self.pose_to_local_waypoint(pose) for pose in self.raw_waypoints]
        self.current_index = min(self.current_index, max(0, len(self.waypoints) - 1))
        self.filtered_yaw_target = None
        self.yaw_pid.reset()
        self.surge_pid.reset()

        text = "; ".join(
            f"{i + 1}: x={x:.1f}, y={y:.1f}, yaw={yaw:.2f}"
            for i, (x, y, yaw) in enumerate(self.waypoints)
        )
        self.get_logger().info(f"Loaded {len(self.waypoints)} waypoints: {text}")

    def gps_callback(self, msg: NavSatFix) -> None:
        if self.origin_lat is None:
            self.origin_lat = msg.latitude
            self.origin_lon = msg.longitude
            self.get_logger().info(
                f"Local origin set: lat={self.origin_lat:.8f}, lon={self.origin_lon:.8f}"
            )
            self.rebuild_waypoints_if_ready()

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

    def waypoints_callback(self, msg: PoseArray) -> None:
        if not msg.poses:
            self.get_logger().warn("Received empty waypoints message.")
            return

        changed = len(msg.poses) != len(self.raw_waypoints)
        if not changed:
            for new_pose, old_pose in zip(msg.poses, self.raw_waypoints):
                if (
                    abs(new_pose.position.x - old_pose.position.x) > 1e-9
                    or abs(new_pose.position.y - old_pose.position.y) > 1e-9
                ):
                    changed = True
                    break

        self.raw_waypoints = list(msg.poses)
        if changed:
            self.current_index = 0
            self.arrival_since = None
            self.set_state("ACTIVE")
            self.rebuild_waypoints_if_ready()

    def publish_cmd(self, left: float, right: float, left_pos: float = 0.0, right_pos: float = 0.0):
        if not rclpy.ok():
            return

        left = clamp(left, -self.MAX_REVERSE_THRUST, self.MAX_THRUST)
        right = clamp(right, -self.MAX_REVERSE_THRUST, self.MAX_THRUST)

        self.left_thrust_pub.publish(Float64(data=left))
        self.right_thrust_pub.publish(Float64(data=right))
        self.left_pos_pub.publish(Float64(data=left_pos))
        self.right_pos_pub.publish(Float64(data=right_pos))

    def log_info(
        self,
        now: float,
        distance: float,
        body_x: float,
        body_y: float,
        heading_error: float,
        wp_yaw_error: float,
        speed: float,
        surge_speed: float,
        desired_speed: float,
        yaw_target: float,
        yaw_error: float,
        left_cmd: float,
        right_cmd: float,
        target_x: float,
        target_y: float,
    ) -> None:
        interval_index = min(self.current_index, len(self.INFO_LOG_INTERVALS) - 1)
        info_log_interval = self.INFO_LOG_INTERVALS[interval_index]
        if now - self.last_info_log_time < info_log_interval:
            return

        self.last_info_log_time = now
        line = (
            f"{now:.2f},{self.state},{self.current_index},{len(self.waypoints)},"
            f"{distance:.3f},{body_x:.3f},{body_y:.3f},{heading_error:.3f},"
            f"{wp_yaw_error:.3f},{speed:.3f},{surge_speed:.3f},{desired_speed:.3f},"
            f"{yaw_target:.3f},{yaw_error:.3f},{left_cmd:.1f},{right_cmd:.1f},"
            f"{self.x:.3f},{self.y:.3f},{target_x:.3f},{target_y:.3f}\n"
        )
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line)

        self.get_logger().info(
            f"wp={self.current_index + 1}/{len(self.waypoints)}, "
            f"dist={distance:.2f}, body_x={body_x:.2f}, body_y={body_y:.2f}, "
            f"heading_error={heading_error:.2f}, wp_yaw_error={wp_yaw_error:.2f}, "
            f"speed={speed:.2f}, desired_speed={desired_speed:.2f}, "
            f"left={left_cmd:.1f}, right={right_cmd:.1f}, state={self.state}"
        )

    def should_advance_waypoint(self, now: float, distance: float, yaw_error: float, speed: float) -> bool:
        is_final = self.current_index >= len(self.waypoints) - 1
        radius = self.FINAL_ACCEPT_RADIUS if is_final else self.ACCEPT_RADIUS
        yaw_limit = self.FINAL_YAW_ACCEPT if is_final else self.YAW_ACCEPT

        if is_final:
            close_enough = (
                distance < radius
                and (
                    abs(yaw_error) < yaw_limit
                    or distance < self.FINAL_TIGHT_ACCEPT_RADIUS
                )
            )
        else:
            close_enough = distance < radius and abs(yaw_error) < yaw_limit
        if not close_enough:
            self.arrival_since = None
            return False

        if self.arrival_since is None:
            self.arrival_since = now
            return False

        hold_time = self.SWITCH_HOLD_TIME if not is_final else 0.9
        speed_ok = True if not is_final else speed < 0.25
        return now - self.arrival_since >= hold_time and speed_ok

    def control_loop(self) -> None:
        now = self.now_sec()
        dt = now - self.last_control_time
        self.last_control_time = now
        dt = max(dt, 1e-3)

        if self.x is None or self.y is None or self.yaw is None or not self.waypoints:
            self.publish_cmd(0.0, 0.0, 0.0, 0.0)
            return

        if self.current_index >= len(self.waypoints):
            self.set_state("FINISHED")
            self.publish_cmd(0.0, 0.0, 0.0, 0.0)
            return

        target_x, target_y, target_yaw = self.waypoints[self.current_index]
        east_error = target_x - self.x
        north_error = target_y - self.y
        distance = math.hypot(east_error, north_error)

        heading_to_goal = math.atan2(north_error, east_error)
        heading_error = normalize_angle(heading_to_goal - self.yaw)
        wp_yaw_error = normalize_angle(target_yaw - self.yaw)

        c = math.cos(self.yaw)
        s = math.sin(self.yaw)
        body_x = c * east_error + s * north_error
        body_y = -s * east_error + c * north_error

        speed = math.hypot(self.vx, self.vy)
        surge_speed = c * self.vx + s * self.vy

        if self.should_advance_waypoint(now, distance, wp_yaw_error, speed):
            if self.current_index < len(self.waypoints) - 1:
                self.current_index += 1
                self.arrival_since = None
                self.filtered_yaw_target = None
                self.yaw_pid.reset()
                self.surge_pid.reset()
                self.get_logger().info(f"Advance to waypoint {self.current_index + 1}/{len(self.waypoints)}")
            else:
                self.current_index += 1
                self.set_state("FINISHED")
                self.publish_cmd(0.0, 0.0, 0.0, 0.0)
                self.get_logger().info("All waypoints reached. Holding zero thrust.")
            return

        is_final = self.current_index >= len(self.waypoints) - 1

        # Far away: point straight at the waypoint. Only blend target yaw very
        # close to the waypoint; early yaw blending can make the boat drift away.
        yaw_weight = 1.0 - smoothstep(self.YAW_BLEND_END, self.YAW_BLEND_START, distance)
        if distance > self.YAW_BLEND_START:
            yaw_weight = 0.0
        yaw_target = angle_lerp(heading_to_goal, target_yaw, yaw_weight)

        if self.filtered_yaw_target is None:
            self.filtered_yaw_target = yaw_target
        else:
            yaw_alpha = clamp(dt / (self.YAW_TARGET_FILTER_TAU + dt), 0.0, 1.0)
            self.filtered_yaw_target = angle_lerp(self.filtered_yaw_target, yaw_target, yaw_alpha)

        yaw_target = self.filtered_yaw_target
        yaw_error = normalize_angle(yaw_target - self.yaw)

        reversing = abs(heading_error) > math.radians(125.0) and distance < 12.0
        if reversing:
            desired_speed = -min(self.REVERSE_SPEED_MAX, 0.08 + 0.01 * distance)
            yaw_target = normalize_angle(heading_to_goal + math.pi)
            yaw_error = normalize_angle(yaw_target - self.yaw)
        else:
            stop_radius = self.FINAL_ACCEPT_RADIUS if is_final else self.ACCEPT_RADIUS
            stop_distance = max(0.0, distance - stop_radius)
            speed_limit = self.CRUISE_SPEED_MAX
            approach_limit = self.FINAL_SPEED_MAX if is_final else self.APPROACH_SPEED_MAX
            desired_speed = min(
                speed_limit,
                math.sqrt(max(0.0, 2.0 * self.BRAKE_ACCEL * stop_distance)),
            )
            if distance < 7.0:
                desired_speed = min(desired_speed, approach_limit)

            yaw_gate = clamp(math.cos(yaw_error), 0.0, 1.0)
            desired_speed *= yaw_gate * yaw_gate
            if distance > 20.0 and abs(yaw_error) < math.radians(70.0):
                desired_speed = max(desired_speed, 0.55)
            if distance > 6.0 and abs(yaw_error) < math.radians(55.0):
                desired_speed = max(desired_speed, 0.35)
            if distance < 4.0 and abs(wp_yaw_error) > math.radians(30.0):
                desired_speed = min(desired_speed, 0.18)
            if body_x < -0.5:
                desired_speed = min(desired_speed, 0.08)

        turn_cmd = self.yaw_pid.update(yaw_error, dt, integrate=False)
        surge_cmd = self.surge_pid.update(desired_speed - surge_speed, dt, integrate=True)

        if desired_speed <= 0.05 and surge_speed > 0.18:
            surge_cmd -= 70.0 * clamp((surge_speed - 0.18) / 0.45, 0.0, 1.0)

        # Small cross-track damping near the target; it discourages orbiting.
        surge_cmd -= 9.0 * clamp(body_y / 2.2, -1.0, 1.0) * clamp(
            abs(yaw_error) / math.radians(65.0),
            0.0,
            1.0,
        )

        turn_cmd = clamp(turn_cmd, -self.MAX_TURN_THRUST, self.MAX_TURN_THRUST)
        surge_cmd = clamp(surge_cmd, -70.0, 155.0)

        left_cmd = surge_cmd - turn_cmd
        right_cmd = surge_cmd + turn_cmd

        self.publish_cmd(left_cmd, right_cmd, 0.0, 0.0)

        self.log_info(
            now,
            distance,
            body_x,
            body_y,
            heading_error,
            wp_yaw_error,
            speed,
            surge_speed,
            desired_speed,
            yaw_target,
            yaw_error,
            left_cmd,
            right_cmd,
            target_x,
            target_y,
        )

        self.plotter.update(
            now,
            self.path_points,
            self.waypoints,
            self.current_index,
            self.x,
            self.y,
            self.yaw,
            self.state,
            distance,
            speed,
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WayfindingNode()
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
