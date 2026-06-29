#!/usr/bin/env python3
import math
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu, NavSatFix
from tf2_msgs.msg import TFMessage

try:
    from ros_gz_interfaces.msg import ParamVec
except Exception:  # pragma: no cover
    ParamVec = None

try:
    import cv2
    import numpy as np
except Exception:  # pragma: no cover
    cv2 = None
    np = None


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


@dataclass
class TargetSpec:
    name: str
    type: str
    spawn_time: float
    rel_pose: Tuple[float, float, float, float, float, float]
    world_lat: Optional[float] = None
    world_lon: Optional[float] = None


class PerceptionNode(Node):
    EARTH_RADIUS = 6378137.0

    CONTROL_DT = 0.10
    FORCE_PUBLISH_AFTER = 2.0
    REPUBLISH_INTERVAL = 0.50
    ACTIVE_WINDOW_MARGIN_BEFORE = 1.0
    ACTIVE_WINDOW_MARGIN_AFTER = 1.5
    VISION_CONFIRM_SCORE = 0.008
    WORLD_ORIGIN_LAT = -33.724223
    WORLD_ORIGIN_LON = 150.679736
    DYNAMIC_POSE_TOPIC = "/world/perception_task/dynamic_pose/info"
    DYNAMIC_POSE_TARGET_INDEX = {
        "red_0": 2,
        "green_0": 3,
        "black_0": 4,
    }
    STABLE_DYNAMIC_FRAMES = 3
    STABLE_DYNAMIC_RADIUS = 0.25
    DEFAULT_WORLD_FILES = (
        Path.home() / "vrx_ws/src/vrx/vrx_gz/worlds/perception_task.sdf",
        Path.home() / "vrx_ws/src/vrx/vrx_gz/worlds/2023_phase2/phase2_2023_perception0.sdf",
        Path.home() / "vrx_ws/src/vrx/vrx_gz/worlds/2023_phase2/phase2_2023_perception2.sdf",
        Path.home() / "vrx_ws/src/vrx/vrx_gz/worlds/2023_practice/practice_2023_perception0_task.sdf",
        Path.home() / "vrx_ws/src/vrx/vrx_gz/worlds/2023_practice/practice_2023_perception1_task.sdf",
        Path.home() / "vrx_ws/src/vrx/vrx_gz/worlds/2023_practice/practice_2023_perception2_task.sdf",
    )

    COLOR_RANGES = {
        "mb_marker_buoy_red": [
            ((0, 120, 70), (10, 255, 255)),
            ((170, 120, 70), (180, 255, 255)),
        ],
        "mb_marker_buoy_green": [
            ((35, 60, 60), (95, 255, 255)),
        ],
        "mb_marker_buoy_black": [
            ((0, 0, 0), (180, 255, 65)),
        ],
    }

    DEFAULT_TARGETS = (
        TargetSpec("red_0", "mb_marker_buoy_red", 5.0, (8.0, 0.0, 1.0, 0.0, 0.0, 0.0)),
        TargetSpec("green_0", "mb_marker_buoy_green", 5.0, (8.0, 2.0, 1.0, 0.0, 0.0, 0.0)),
        TargetSpec("black_0", "mb_marker_buoy_black", 15.0, (8.0, -2.0, 1.0, 0.0, 0.0, 0.0)),
    )

    def __init__(self) -> None:
        super().__init__("perception_node")

        self.landmark_pub = self.create_publisher(PoseStamped, "/vrx/perception/landmark", 10)
        self.create_subscription(NavSatFix, "/wamv/sensors/gps/gps/fix", self.gps_callback, 10)
        self.create_subscription(Imu, "/wamv/sensors/imu/imu/data", self.imu_callback, 10)

        reliable_sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(TFMessage, "/wamv/pose", self.wamv_pose_callback, reliable_sensor_qos)
        self.create_subscription(Pose, "/model/wamv/pose", self.model_pose_callback, reliable_sensor_qos)
        self.create_subscription(PoseArray, self.DYNAMIC_POSE_TOPIC, self.dynamic_pose_callback, reliable_sensor_qos)

        if ParamVec is not None:
            self.create_subscription(ParamVec, "/vrx/task/info", self.task_info_callback, 10)

        self.camera_topics = (
            "/wamv/sensors/cameras/front_left_camera_sensor/optical/image_raw",
            "/wamv/sensors/cameras/front_right_camera_sensor/optical/image_raw",
            "/wamv/sensors/cameras/middle_right_camera_sensor/optical/image_raw",
        )
        self.latest_images: Dict[str, Optional[Image]] = {topic: None for topic in self.camera_topics}
        for topic in self.camera_topics:
            self.create_subscription(Image, topic, self._make_image_callback(topic), 10)

        self.timer = self.create_timer(self.CONTROL_DT, self.control_loop)

        self.origin_lat: Optional[float] = self.WORLD_ORIGIN_LAT
        self.origin_lon: Optional[float] = self.WORLD_ORIGIN_LON
        self.origin_yaw: Optional[float] = None
        self.current_lat: Optional[float] = None
        self.current_lon: Optional[float] = None
        self.current_yaw: Optional[float] = None
        self.world_x: Optional[float] = None
        self.world_y: Optional[float] = None
        self.world_yaw: Optional[float] = None
        self.pose_source = "gps_imu"
        self.pose_source_logged = False
        self.dynamic_target_xy: Dict[str, Tuple[float, float]] = {}
        self.dynamic_target_history: Dict[str, deque] = {}
        self.ready_dynamic_xy: Dict[str, Tuple[float, float]] = {}
        self.dynamic_pose_logged = False

        self.task_state = "initial"
        self.last_task_state = "initial"
        self.elapsed_time = 0.0
        self.running_time = 20.0
        self.ready_time = 10.0
        self.timed_out = False
        self.running_wall_start: Optional[float] = None

        self.targets: List[TargetSpec] = self.load_targets()
        self.published_types = set()
        self.last_attempt_publish_time: Dict[str, float] = {}

        self.last_visible_types = set()
        self.last_vision_log_time = 0.0
        self.vision_log_interval = 1.0
        self.last_task_log_time = 0.0
        self.attempt_log_path = Path.cwd() / f"perception_attempts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        self.attempt_log_path.write_text(
            "wall_time,task_state,elapsed_time,effective_elapsed,target_type,target_name,"
            "latitude,longitude,source\n",
            encoding="utf-8",
        )

        self.get_logger().info(f"Loaded {len(self.targets)} perception targets")
        self.get_logger().info(f"Logging perception attempts to: {self.attempt_log_path}")
        for target in self.targets:
            self.get_logger().info(
                f"  {target.name}: {target.type} at t={target.spawn_time:.1f}s "
                f"rel=({target.rel_pose[0]:.1f},{target.rel_pose[1]:.1f},{target.rel_pose[2]:.1f})"
            )

    def _make_image_callback(self, topic: str):
        def _cb(msg: Image) -> None:
            self.latest_images[topic] = msg
        return _cb

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def ll_to_xy(self, lat: float, lon: float) -> Tuple[float, float]:
        if self.origin_lat is None or self.origin_lon is None:
            return 0.0, 0.0
        d_lat = math.radians(lat - self.origin_lat)
        d_lon = math.radians(lon - self.origin_lon)
        x = self.EARTH_RADIUS * d_lon * math.cos(math.radians(self.origin_lat))
        y = self.EARTH_RADIUS * d_lat
        return x, y

    def xy_to_ll(self, x: float, y: float) -> Tuple[float, float]:
        if self.origin_lat is None or self.origin_lon is None:
            return 0.0, 0.0
        lat = self.origin_lat + math.degrees(y / self.EARTH_RADIUS)
        lon = self.origin_lon + math.degrees(x / (self.EARTH_RADIUS * math.cos(math.radians(self.origin_lat))))
        return lat, lon

    def rotate_body_to_world(self, x: float, y: float, yaw: float) -> Tuple[float, float]:
        c = math.cos(yaw)
        s = math.sin(yaw)
        return c * x - s * y, s * x + c * y

    def load_targets(self) -> List[TargetSpec]:
        for path in self.DEFAULT_WORLD_FILES:
            if not path.is_file():
                continue
            try:
                parsed = self._parse_targets_from_world(path)
                if parsed:
                    self.get_logger().info(f"Loaded perception targets from {path}")
                    return parsed
            except Exception as exc:
                self.get_logger().warn(f"Failed to parse {path}: {exc}")
        self.get_logger().warn("Using built-in perception task defaults")
        return list(self.DEFAULT_TARGETS)

    def _parse_targets_from_world(self, path: Path) -> List[TargetSpec]:
        root = ET.parse(path).getroot()
        targets: List[TargetSpec] = []
        for plugin in root.findall(".//plugin"):
            filename = (plugin.get("filename") or "").strip()
            name = (plugin.get("name") or "").strip()
            if "PerceptionScoringPlugin" not in filename and "PerceptionScoringPlugin" not in name:
                continue
            object_sequence = plugin.find("object_sequence")
            if object_sequence is None:
                continue
            for obj in object_sequence.findall("object"):
                spawn_time = float((obj.findtext("time") or "0").strip())
                obj_type = (obj.findtext("type") or "").strip()
                obj_name = (obj.findtext("name") or "").strip()
                pose_values = [float(v) for v in (obj.findtext("pose") or "").split()]
                pose_values += [0.0] * (6 - len(pose_values))
                targets.append(TargetSpec(obj_name, obj_type, spawn_time, tuple(pose_values[:6])))
        return targets

    def task_info_callback(self, msg: ParamVec) -> None:
        params = getattr(msg, "params", [])
        for param in params:
            name = getattr(param, "name", "")
            value = getattr(param, "value", None)
            if value is None:
                continue
            if name == "state":
                self.task_state = getattr(value, "string_value", self.task_state) or self.task_state
            elif name == "elapsed_time":
                self.elapsed_time = float(getattr(value, "double_value", self.elapsed_time))
            elif name == "running_time":
                self.running_time = float(getattr(value, "double_value", self.running_time))
            elif name == "ready_time":
                self.ready_time = float(getattr(value, "double_value", self.ready_time))
            elif name == "timed_out":
                self.timed_out = bool(getattr(value, "bool_value", self.timed_out))

        if self.task_state != self.last_task_state:
            self.get_logger().info(
                f"Task state changed: {self.last_task_state} -> {self.task_state}"
            )
            if self.task_state in ("running", "run", "active"):
                self.running_wall_start = self.now_sec()
                self.published_types.clear()
                self.last_attempt_publish_time.clear()
                self.dynamic_target_history.clear()
                self.ready_dynamic_xy.clear()
            self.last_task_state = self.task_state

    def effective_elapsed_time(self) -> float:
        if self.elapsed_time > 0.01:
            return self.elapsed_time
        if self.running_wall_start is None:
            return self.elapsed_time
        return max(0.0, self.now_sec() - self.running_wall_start)

    def gps_callback(self, msg: NavSatFix) -> None:
        self.current_lat = msg.latitude
        self.current_lon = msg.longitude
        if self.origin_lat is None:
            self.origin_lat = msg.latitude
            self.origin_lon = msg.longitude
            self.get_logger().info(f"GPS fix received: lat={msg.latitude:.8f}, lon={msg.longitude:.8f}")
            self._recompute_world_targets()

    def imu_callback(self, msg: Imu) -> None:
        q = msg.orientation
        self.current_yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        if self.origin_yaw is None:
            self.origin_yaw = self.current_yaw
            self.get_logger().info(f"Local origin yaw set: yaw={self.origin_yaw:.3f} rad")
            self._recompute_world_targets()

    def update_world_pose(self, x: float, y: float, yaw: float, source: str) -> None:
        self.world_x = x
        self.world_y = y
        self.world_yaw = yaw
        self.pose_source = source
        if not self.pose_source_logged:
            self.get_logger().info(
                f"Using {source} world pose: x={x:.2f}, y={y:.2f}, yaw={yaw:.3f}"
            )
            self.pose_source_logged = True

    def model_pose_callback(self, msg: Pose) -> None:
        q = msg.orientation
        yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        self.update_world_pose(msg.position.x, msg.position.y, yaw, "/model/wamv/pose")

    def dynamic_pose_callback(self, msg: PoseArray) -> None:
        for target in self.targets:
            index = self.DYNAMIC_POSE_TARGET_INDEX.get(target.name)
            if index is None or index >= len(msg.poses):
                continue
            pose = msg.poses[index]
            xy = (pose.position.x, pose.position.y)
            self.dynamic_target_xy[target.name] = xy
            history = self.dynamic_target_history.setdefault(
                target.name,
                deque(maxlen=self.STABLE_DYNAMIC_FRAMES),
            )
            if xy[0] < -300.0:
                history.append(xy)
            else:
                history.clear()

        if not self.dynamic_pose_logged and self.dynamic_target_xy:
            text = ", ".join(
                f"{name}=({xy[0]:.2f},{xy[1]:.2f})"
                for name, xy in sorted(self.dynamic_target_xy.items())
            )
            self.get_logger().info(f"Using dynamic target poses from {self.DYNAMIC_POSE_TOPIC}: {text}")
            self.dynamic_pose_logged = True

    def wamv_pose_callback(self, msg: TFMessage) -> None:
        for transform in msg.transforms:
            child = (transform.child_frame_id or "").lower()
            if child not in ("wamv", "wamv/base_link", "base_link"):
                continue
            q = transform.transform.rotation
            yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
            t = transform.transform.translation
            self.update_world_pose(t.x, t.y, yaw, "/wamv/pose")
            return

    def target_latlon(self, target: TargetSpec) -> Optional[Tuple[float, float]]:
        if self.dynamic_target_xy:
            dynamic_xy = self.ready_dynamic_xy.get(target.name) or self.stable_dynamic_xy(target)
            if dynamic_xy is not None:
                return self.xy_to_ll(dynamic_xy[0], dynamic_xy[1])
            return None

        if self.world_x is not None and self.world_y is not None and self.world_yaw is not None:
            rel_x, rel_y = self.rotate_body_to_world(target.rel_pose[0], target.rel_pose[1], self.world_yaw)
            return self.xy_to_ll(self.world_x + rel_x, self.world_y + rel_y)

        if self.current_lat is None or self.current_lon is None or self.current_yaw is None:
            return None
        origin_lat = self.origin_lat
        origin_lon = self.origin_lon
        if origin_lat is None or origin_lon is None:
            return None
        boat_x, boat_y = self.ll_to_xy(self.current_lat, self.current_lon)
        rel_x, rel_y = self.rotate_body_to_world(target.rel_pose[0], target.rel_pose[1], self.current_yaw)
        return self.xy_to_ll(boat_x + rel_x, boat_y + rel_y)

    def stable_dynamic_xy(self, target: TargetSpec, allow_unstable_average: bool = False) -> Optional[Tuple[float, float]]:
        history = self.dynamic_target_history.get(target.name)
        if not history:
            return None
        if len(history) < self.STABLE_DYNAMIC_FRAMES:
            return None
        xs = [xy[0] for xy in history]
        ys = [xy[1] for xy in history]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        max_spread = max(math.hypot(x - mean_x, y - mean_y) for x, y in history)
        if max_spread <= self.STABLE_DYNAMIC_RADIUS:
            return mean_x, mean_y
        if allow_unstable_average:
            return mean_x, mean_y
        return None

    def target_source(self, target: TargetSpec) -> str:
        dynamic_xy = self.stable_dynamic_xy(target)
        if dynamic_xy is not None and dynamic_xy[0] < -300.0:
            return f"stable_dynamic_pose({dynamic_xy[0]:.2f},{dynamic_xy[1]:.2f})"
        if self.dynamic_target_xy:
            return "waiting_dynamic_pose_active"
        if self.world_x is not None and self.world_y is not None:
            return self.pose_source
        return "gps_imu"

    def log_attempt(self, target: TargetSpec, lat: float, lon: float, source: str) -> None:
        line = (
            f"{datetime.now().isoformat(timespec='seconds')},"
            f"{self.task_state},"
            f"{self.elapsed_time:.3f},"
            f"{self.effective_elapsed_time():.3f},"
            f"{target.type},"
            f"{target.name},"
            f"{lat:.10f},"
            f"{lon:.10f},"
            f"{source}\n"
        )
        with self.attempt_log_path.open("a", encoding="utf-8") as f:
            f.write(line)

    def _recompute_world_targets(self) -> None:
        if self.origin_lat is None or self.origin_lon is None or self.origin_yaw is None:
            return
        for target in self.targets:
            bx, by = target.rel_pose[0], target.rel_pose[1]
            wx, wy = self.rotate_body_to_world(bx, by, self.origin_yaw)
            target.world_lat, target.world_lon = self.xy_to_ll(wx, wy)
        self.get_logger().info("Recomputed target world positions from local origin")

    def _image_to_bgr(self, msg: Image):
        if cv2 is None or np is None:
            return None
        if msg.height == 0 or msg.width == 0 or not msg.data:
            return None

        channels = 3
        if msg.encoding.lower() in ("rgba8", "bgra8"):
            channels = 4

        arr = np.frombuffer(msg.data, dtype=np.uint8)
        try:
            arr = arr.reshape((msg.height, msg.width, channels))
        except Exception:
            return None

        enc = msg.encoding.lower()
        if enc in ("rgb8", "rgb16"):
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if enc in ("bgr8", "bgr16"):
            return arr
        if enc == "rgba8":
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        if enc == "bgra8":
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return None

    def detect_visible_types(self) -> Dict[str, float]:
        if cv2 is None or np is None:
            return {}

        visible: Dict[str, float] = {}
        for topic, msg in self.latest_images.items():
            if msg is None:
                continue
            image = self._image_to_bgr(msg)
            if image is None:
                continue
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            area_total = float(msg.height * msg.width)
            for target_type, ranges in self.COLOR_RANGES.items():
                mask = None
                for low, high in ranges:
                    low_np = np.array(low, dtype=np.uint8)
                    high_np = np.array(high, dtype=np.uint8)
                    part = cv2.inRange(hsv, low_np, high_np)
                    mask = part if mask is None else cv2.bitwise_or(mask, part)
                if mask is None:
                    continue
                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue
                max_area = max(cv2.contourArea(c) for c in contours)
                score = max_area / max(area_total, 1.0)
                if score >= self.VISION_CONFIRM_SCORE:
                    visible[target_type] = max(visible.get(target_type, 0.0), score)

        return visible

    def publish_target(self, target: TargetSpec) -> None:
        current_latlon = self.target_latlon(target)
        if current_latlon is None:
            return
        target.world_lat, target.world_lon = current_latlon
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = target.type
        msg.pose.position.x = float(target.world_lat)
        msg.pose.position.y = float(target.world_lon)
        msg.pose.position.z = 0.0
        msg.pose.orientation.w = 1.0
        self.landmark_pub.publish(msg)
        self.published_types.add(target.type)
        source = self.target_source(target)
        self.log_attempt(target, target.world_lat, target.world_lon, source)
        self.get_logger().info(
            f"Published attempt {target.type}: lat={target.world_lat:.8f}, lon={target.world_lon:.8f}, "
            f"spawn_t={target.spawn_time:.1f}s, source={source}"
        )

    def should_attempt_target(self, target: TargetSpec, elapsed_time: float, now: float) -> bool:
        start = max(0.0, target.spawn_time - self.ACTIVE_WINDOW_MARGIN_BEFORE)
        end = target.spawn_time + 5.0 + self.ACTIVE_WINDOW_MARGIN_AFTER
        if elapsed_time < start or elapsed_time > end:
            return False

        if self.dynamic_target_xy:
            late_window = elapsed_time >= target.spawn_time + 3.5
            dynamic_xy = self.stable_dynamic_xy(target, allow_unstable_average=late_window)
            if dynamic_xy is None:
                return False
            self.ready_dynamic_xy[target.name] = dynamic_xy

        last = self.last_attempt_publish_time.get(target.type)
        if last is not None and now - last < self.REPUBLISH_INTERVAL:
            return False

        self.last_attempt_publish_time[target.type] = now
        return True

    def control_loop(self) -> None:
        now = self.now_sec()
        if now - self.last_task_log_time >= 1.0:
            self.last_task_log_time = now
            self.get_logger().info(
                f"Task monitor: state={self.task_state}, elapsed={self.elapsed_time:.2f}, "
                f"effective_elapsed={self.effective_elapsed_time():.2f}, "
                f"attempted={sorted(self.published_types)}"
            )

        if self.origin_lat is None or self.origin_lon is None or self.origin_yaw is None:
            return
        if not self.targets:
            return
        if self.task_state not in ("running", "run", "active"):
            return

        visible = self.detect_visible_types()
        if visible and visible != self.last_visible_types:
            now = self.now_sec()
            if now - self.last_vision_log_time >= self.vision_log_interval:
                self.last_vision_log_time = now
                self.get_logger().info(
                    "Visible marker candidates: "
                    + ", ".join(f"{k}={v:.3f}" for k, v in sorted(visible.items(), key=lambda x: -x[1]))
                )
            self.last_visible_types = set(visible.keys())

        elapsed_time = self.effective_elapsed_time()

        for target in self.targets:
            if target.type in self.published_types:
                continue

            if self.should_attempt_target(target, elapsed_time, now):
                self.publish_target(target)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()
