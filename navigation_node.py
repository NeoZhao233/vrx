#!/usr/bin/env python3
import math
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Pose, PoseArray
from sensor_msgs.msg import Imu, NavSatFix
from std_msgs.msg import Float64
from tf2_msgs.msg import TFMessage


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


def compose_pose_2d(
    parent_x: float,
    parent_y: float,
    parent_yaw: float,
    child_x: float,
    child_y: float,
    child_yaw: float,
) -> Tuple[float, float, float]:
    c = math.cos(parent_yaw)
    s = math.sin(parent_yaw)
    x = parent_x + c * child_x - s * child_y
    y = parent_y + s * child_x + c * child_y
    yaw = normalize_angle(parent_yaw + child_yaw)
    return x, y, yaw


def parse_pose(text: Optional[str]) -> Tuple[float, float, float, float, float, float]:
    values = [float(v) for v in (text or "").split()]
    values += [0.0] * (6 - len(values))
    return tuple(values[:6])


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
        derivative = 0.0 if dt <= 1e-6 or self.last_error is None else (error - self.last_error) / dt
        self.last_error = error

        if integrate and dt > 1e-6:
            self.integral += error * dt
            self.integral = clamp(self.integral, -self.i_limit, self.i_limit)

        return self.kp * error + self.ki * self.integral + self.kd * derivative


@dataclass
class Gate:
    name: str
    red_world: Tuple[float, float]
    green_world: Tuple[float, float]
    center_world: Tuple[float, float]
    center_lat: float
    center_lon: float
    x: Optional[float] = None
    y: Optional[float] = None
    yaw: Optional[float] = None
    half_width: float = 5.0


class NavigationNode(Node):
    EARTH_RADIUS = 6378137.0

    CONTROL_DT = 0.10
    INFO_LOG_INTERVAL = 0.75
    ENABLE_PLOT = False
    DYNAMIC_POSE_TOPIC = "/world/sydney_regatta/dynamic_pose/info"
    DYNAMIC_POSE_WAMV_INDEX = 9

    MAX_THRUST = 230.0
    MAX_REVERSE_THRUST = 90.0
    MAX_TURN_THRUST = 105.0

    CRUISE_SPEED_MAX = 1.45
    GATE_SPEED_MAX = 1.05
    FINAL_SPEED_MAX = 0.45
    REVERSE_SPEED_MAX = 0.12
    BRAKE_ACCEL = 0.22

    AIM_THROUGH_GATE = 5.0
    FINAL_AIM_THROUGH_GATE = 2.0
    ADVANCE_AFTER_GATE = 1.3
    ADVANCE_FALLBACK_RADIUS = 2.0
    CROSS_TRACK_MARGIN = 7.0
    FINISH_RADIUS = 1.4
    FINISH_HOLD_TIME = 0.8
    YAW_TARGET_FILTER_TAU = 0.45

    def __init__(self) -> None:
        super().__init__("navigation_node")

        self.left_thrust_pub = self.create_publisher(Float64, "/wamv/thrusters/left/thrust", 10)
        self.right_thrust_pub = self.create_publisher(Float64, "/wamv/thrusters/right/thrust", 10)
        self.left_pos_pub = self.create_publisher(Float64, "/wamv/thrusters/left/pos", 10)
        self.right_pos_pub = self.create_publisher(Float64, "/wamv/thrusters/right/pos", 10)

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        reliable_sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        static_tf_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.gps_sub_best_effort = self.create_subscription(
            NavSatFix,
            "/wamv/sensors/gps/gps/fix",
            self.gps_callback,
            sensor_qos,
        )
        self.imu_sub_best_effort = self.create_subscription(
            Imu,
            "/wamv/sensors/imu/imu/data",
            self.imu_callback,
            sensor_qos,
        )
        self.gps_sub_reliable = self.create_subscription(
            NavSatFix,
            "/wamv/sensors/gps/gps/fix",
            self.gps_callback,
            reliable_sensor_qos,
        )
        self.imu_sub_reliable = self.create_subscription(
            Imu,
            "/wamv/sensors/imu/imu/data",
            self.imu_callback,
            reliable_sensor_qos,
        )
        self.pose_sub_reliable = self.create_subscription(
            TFMessage,
            "/wamv/pose",
            self.pose_callback,
            reliable_sensor_qos,
        )
        self.model_pose_sub = self.create_subscription(
            Pose,
            "/model/wamv/pose",
            self.model_pose_callback,
            reliable_sensor_qos,
        )
        self.dynamic_pose_sub = self.create_subscription(
            PoseArray,
            self.DYNAMIC_POSE_TOPIC,
            self.dynamic_pose_callback,
            reliable_sensor_qos,
        )
        self.tf_sub_reliable = self.create_subscription(
            TFMessage,
            "/tf",
            self.pose_callback,
            reliable_sensor_qos,
        )
        self.pose_static_sub_reliable = self.create_subscription(
            TFMessage,
            "/wamv/pose_static",
            self.pose_static_callback,
            static_tf_qos,
        )
        self.tf_static_sub_reliable = self.create_subscription(
            TFMessage,
            "/tf_static",
            self.pose_static_callback,
            static_tf_qos,
        )
        self.timer = self.create_timer(self.CONTROL_DT, self.control_loop)

        self.origin_lat = None
        self.origin_lon = None
        self.x = None
        self.y = None
        self.yaw = None
        self.position_source = None
        self.yaw_source = None
        self.pose_fallback_source_logged = False
        self.pose_frame_debug_logged = False
        self.pose_resolution_logged = False
        self.static_tf_logged = False
        self.static_transforms = {}
        self.model_pose_logged = False
        self.dynamic_pose_index = self.DYNAMIC_POSE_WAMV_INDEX
        self.dynamic_pose_source_logged = False
        self.last_dynamic_pose_detect_try = 0.0

        self.last_gps_time = None
        self.last_x = None
        self.last_y = None
        self.vx = 0.0
        self.vy = 0.0

        self.gates: List[Gate] = self.load_navigation_gates()
        self.current_index = 0
        self.state = "WAITING"
        self.state_since = self.now_sec()
        self.last_control_time = self.now_sec()
        self.last_info_log_time = 0.0
        self.last_wait_log_time = 0.0
        self.finish_since = None
        self.filtered_yaw_target = None
        self.path_points = deque(maxlen=9000)

        source_dir = os.path.dirname(os.path.abspath(__file__))
        log_name = f"navigation_info_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        self.log_path = os.path.join(source_dir, log_name)
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(
                "time,state,gate_index,gate_count,dist_center,along,cross,"
                "heading_error,yaw_error,speed,surge_speed,desired_speed,"
                "left,right,x,y,target_x,target_y,center_x,center_y\n"
            )

        self.yaw_pid = SimplePid(kp=72.0, ki=0.0, kd=19.0, i_limit=0.0)
        self.surge_pid = SimplePid(kp=105.0, ki=4.0, kd=0.0, i_limit=0.9)

        self.get_logger().info(f"Logging navigation info to: {self.log_path}")
        self.get_logger().info(
            f"Using fixed dynamic pose index for WAM-V: index={self.dynamic_pose_index} on {self.DYNAMIC_POSE_TOPIC}"
        )
        if self.gates:
            text = "; ".join(
                f"{i + 1}: world=({g.center_world[0]:.1f},{g.center_world[1]:.1f}), "
                f"lat/lon=({g.center_lat:.8f},{g.center_lon:.8f})"
                for i, g in enumerate(self.gates)
            )
            self.get_logger().info(f"Loaded {len(self.gates)} navigation gates: {text}")
        else:
            self.get_logger().error(
                "No navigation gates loaded. Make sure vrx_gz models are installed or pass gate coordinates."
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

    def world_xy_to_latlon(self, world_lat: float, world_lon: float, x: float, y: float):
        lat = world_lat + math.degrees(y / self.EARTH_RADIUS)
        lon = world_lon + math.degrees(x / (self.EARTH_RADIUS * math.cos(math.radians(world_lat))))
        return lat, lon

    def transform_course_point(
        self,
        course_pose: Tuple[float, float, float, float, float, float],
        point: Tuple[float, float],
    ) -> Tuple[float, float]:
        cx, cy, _, _, _, cyaw = course_pose
        px, py = point
        c = math.cos(cyaw)
        s = math.sin(cyaw)
        return cx + c * px - s * py, cy + s * px + c * py

    def find_package_share(self, package_name: str) -> Optional[Path]:
        try:
            from ament_index_python.packages import get_package_share_directory

            return Path(get_package_share_directory(package_name))
        except Exception:
            return None

    def load_navigation_gates(self) -> List[Gate]:
        world_path = self.find_navigation_world()
        if world_path is None:
            return []

        try:
            world_text = world_path.read_text(encoding="utf-8")
            world_root = ET.fromstring(world_text)
        except Exception as exc:
            self.get_logger().error(f"Could not parse navigation world {world_path}: {exc}")
            return []

        world_lat, world_lon = self.read_spherical_origin(world_root)
        embedded_gates = self.read_embedded_world_gates(world_root, world_text, world_lat, world_lon)
        if embedded_gates:
            self.get_logger().info("Loaded navigation gates directly from navigation_task.sdf.")
            return embedded_gates

        course_name, course_uri, course_pose = self.read_course_from_text(world_text)
        if not course_name or not course_uri:
            course_name, course_uri, course_pose = self.read_course_include(world_root, world_text)
        if not course_name or not course_uri:
            self.get_logger().error("navigation_task.sdf does not contain a navigation course include.")
            return []

        marker_pairs = self.read_marker_pairs(world_text)
        if not marker_pairs:
            marker_pairs = [("red_bound_0", "green_bound_0"), ("red_bound_1", "green_bound_1"), ("red_bound_2", "green_bound_2")]

        model_path = self.resolve_model_sdf(course_uri, course_name)
        if model_path is None:
            self.get_logger().error(f"Could not resolve {course_uri}; Fuel model may not be downloaded yet.")
            return []

        marker_poses = self.read_named_poses(model_path)
        gates = []
        for i, (red_name, green_name) in enumerate(marker_pairs):
            if red_name not in marker_poses or green_name not in marker_poses:
                self.get_logger().warn(f"Missing marker pose for gate {i + 1}: {red_name}, {green_name}")
                continue

            red_world = self.transform_course_point(course_pose, marker_poses[red_name])
            green_world = self.transform_course_point(course_pose, marker_poses[green_name])
            center_world = ((red_world[0] + green_world[0]) * 0.5, (red_world[1] + green_world[1]) * 0.5)
            center_lat, center_lon = self.world_xy_to_latlon(world_lat, world_lon, center_world[0], center_world[1])
            half_width = 0.5 * math.hypot(red_world[0] - green_world[0], red_world[1] - green_world[1])
            gates.append(
                Gate(
                    name=f"gate_{i + 1}",
                    red_world=red_world,
                    green_world=green_world,
                    center_world=center_world,
                    center_lat=center_lat,
                    center_lon=center_lon,
                    half_width=max(half_width, 2.0),
                )
            )

        return gates

    def read_embedded_world_gates(
        self,
        root: ET.Element,
        world_text: str,
        world_lat: float,
        world_lon: float,
    ) -> List[Gate]:
        marker_pairs = self.read_marker_pairs(world_text)
        if not marker_pairs:
            return []

        marker_poses = {}
        self.collect_named_world_poses(root, (0.0, 0.0, 0.0), marker_poses)
        gates = []
        for i, (red_name, green_name) in enumerate(marker_pairs):
            if red_name not in marker_poses or green_name not in marker_poses:
                continue

            red_world = marker_poses[red_name]
            green_world = marker_poses[green_name]
            center_world = ((red_world[0] + green_world[0]) * 0.5, (red_world[1] + green_world[1]) * 0.5)
            center_lat, center_lon = self.world_xy_to_latlon(world_lat, world_lon, center_world[0], center_world[1])
            half_width = 0.5 * math.hypot(red_world[0] - green_world[0], red_world[1] - green_world[1])
            gates.append(
                Gate(
                    name=f"gate_{i + 1}",
                    red_world=red_world,
                    green_world=green_world,
                    center_world=center_world,
                    center_lat=center_lat,
                    center_lon=center_lon,
                    half_width=max(half_width, 2.0),
                )
            )

        return gates

    def collect_named_world_poses(
        self,
        element: ET.Element,
        parent_pose: Tuple[float, float, float],
        poses: dict,
    ) -> None:
        parent_x, parent_y, parent_yaw = parent_pose
        for child in list(element):
            if child.tag not in ("include", "model"):
                self.collect_named_world_poses(child, parent_pose, poses)
                continue

            name = ""
            if child.tag == "include":
                name = (child.findtext("name") or "").strip()
            elif child.tag == "model":
                name = (child.attrib.get("name") or "").strip()

            local_x, local_y, _, _, _, local_yaw = parse_pose(child.findtext("pose"))
            c = math.cos(parent_yaw)
            s = math.sin(parent_yaw)
            world_x = parent_x + c * local_x - s * local_y
            world_y = parent_y + s * local_x + c * local_y
            world_yaw = normalize_angle(parent_yaw + local_yaw)

            if name:
                poses[name] = (world_x, world_y)

            self.collect_named_world_poses(child, (world_x, world_y, world_yaw), poses)

    def find_navigation_world(self) -> Optional[Path]:
        package_share = self.find_package_share("vrx_gz")
        candidates = []
        if package_share is not None:
            candidates.append(package_share / "worlds" / "navigation_task.sdf")

        for env_name in ("GZ_SIM_RESOURCE_PATH", "IGN_GAZEBO_RESOURCE_PATH", "GAZEBO_MODEL_PATH"):
            for raw_path in os.environ.get(env_name, "").split(os.pathsep):
                if raw_path:
                    candidates.append(Path(raw_path) / "worlds" / "navigation_task.sdf")
                    candidates.append(Path(raw_path) / "vrx_gz" / "worlds" / "navigation_task.sdf")

        candidates += [
            Path.home() / "vrx_ws" / "src" / "vrx" / "vrx_gz" / "worlds" / "navigation_task.sdf",
            Path.home() / "vrx_ws" / "install" / "vrx_gz" / "share" / "vrx_gz" / "worlds" / "navigation_task.sdf",
        ]

        for path in candidates:
            if path.exists():
                self.get_logger().info(f"Using navigation world: {path}")
                return path

        self.get_logger().error("Could not find navigation_task.sdf in vrx_gz package/resource paths.")
        return None

    def read_spherical_origin(self, root: ET.Element) -> Tuple[float, float]:
        spherical = root.find(".//spherical_coordinates")
        if spherical is None:
            return -33.724223, 150.679736
        lat = float((spherical.findtext("latitude_deg") or "-33.724223").strip())
        lon = float((spherical.findtext("longitude_deg") or "150.679736").strip())
        return lat, lon

    def read_course_include(
        self,
        root: ET.Element,
        world_text: str,
    ) -> Tuple[Optional[str], Optional[str], Tuple[float, float, float, float, float, float]]:
        for include in root.findall(".//include"):
            uri = (include.findtext("uri") or "").strip()
            name = (include.findtext("name") or "").strip()
            if "navigation_course" in uri or "short_navigation_course" in uri or "navigation_course" in name:
                return name, uri, parse_pose(include.findtext("pose"))

        if "short_navigation_course_0" in world_text:
            self.get_logger().warn(
                "Could not find a normal course <include>; falling back to known navigation_task course pose."
            )
            return (
                "short_navigation_course_0",
                "model://short_navigation_course_0",
                (-524.0, 198.0, 0.0, 0.0, 0.0, -1.44),
            )
        return None, None, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def read_course_from_text(
        self,
        world_text: str,
    ) -> Tuple[Optional[str], Optional[str], Tuple[float, float, float, float, float, float]]:
        if "short_navigation_course_0" not in world_text:
            return None, None, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        include_body = None
        for include_match in re.finditer(r"<include\b[^>]*>(?P<body>.*?)</include>", world_text, flags=re.DOTALL):
            body = include_match.group("body")
            if "short_navigation_course_0" in body:
                include_body = body
                break

        if include_body is not None:
            body = include_body
            uri_match = re.search(r"<uri>\s*(.*?)\s*</uri>", body, flags=re.DOTALL)
            name_match = re.search(r"<name>\s*(.*?)\s*</name>", body, flags=re.DOTALL)
            pose_match = re.search(r"<pose(?:\s+[^>]*)?>\s*(.*?)\s*</pose>", body, flags=re.DOTALL)
            uri = uri_match.group(1).strip() if uri_match else "model://short_navigation_course_0"
            name = name_match.group(1).strip() if name_match else "short_navigation_course_0"
            pose = parse_pose(pose_match.group(1)) if pose_match else (-524.0, 198.0, 0.0, 0.0, 0.0, -1.44)
            self.get_logger().info(f"Loaded navigation course from world text: name={name}, uri={uri}, pose={pose}")
            return name, uri, pose

        self.get_logger().warn(
            "Found short_navigation_course_0 in world text but not a normal include block; using known navigation_task pose."
        )
        return (
            "short_navigation_course_0",
            "model://short_navigation_course_0",
            (-524.0, 198.0, 0.0, 0.0, 0.0, -1.44),
        )

    def read_marker_pairs(self, world_text: str) -> List[Tuple[str, str]]:
        reds = sorted(set(re.findall(r"red_bound_\d+", world_text)), key=lambda name: int(name.rsplit("_", 1)[1]))
        greens = sorted(set(re.findall(r"green_bound_\d+", world_text)), key=lambda name: int(name.rsplit("_", 1)[1]))
        pairs = []
        for red in reds:
            index = red.rsplit("_", 1)[1]
            green = f"green_bound_{index}"
            if green in greens:
                pairs.append((red, green))
        return pairs

    def resolve_model_sdf(self, uri: str, name: str) -> Optional[Path]:
        model_name = self.model_name_from_uri(uri, name)
        candidates = []

        package_share = self.find_package_share("vrx_gz")
        if package_share is not None:
            candidates.append(package_share / "models" / model_name / "model.sdf")

        for env_name in ("GZ_SIM_RESOURCE_PATH", "IGN_GAZEBO_RESOURCE_PATH", "GAZEBO_MODEL_PATH"):
            for raw_path in os.environ.get(env_name, "").split(os.pathsep):
                if raw_path:
                    base = Path(raw_path)
                    candidates.append(base / model_name / "model.sdf")
                    candidates.append(base / "models" / model_name / "model.sdf")

        home = Path.home()
        candidates += [
            home / "vrx_ws" / "src" / "vrx" / "vrx_gz" / "models" / model_name / "model.sdf",
            home / "vrx_ws" / "install" / "vrx_gz" / "share" / "vrx_gz" / "models" / model_name / "model.sdf",
        ]

        fuel_roots = [
            home / ".gz" / "fuel" / "fuel.gazebosim.org" / "openrobotics" / "models" / model_name,
            home / ".ignition" / "fuel" / "fuel.gazebosim.org" / "openrobotics" / "models" / model_name,
        ]
        for root in fuel_roots:
            if root.exists():
                candidates.extend(sorted(root.glob("*/model.sdf"), reverse=True))

        for fuel_root in (home / ".gz" / "fuel", home / ".ignition" / "fuel"):
            if fuel_root.exists():
                pattern = f"**/{model_name}/**/model.sdf"
                candidates.extend(sorted(fuel_root.glob(pattern), reverse=True))

        for path in candidates:
            if path.exists():
                self.get_logger().info(f"Using navigation course model: {path}")
                return path
        return None

    def model_name_from_uri(self, uri: str, fallback: str) -> str:
        cleaned = uri.strip().rstrip("/")
        if cleaned.startswith("model://"):
            return cleaned.replace("model://", "", 1).strip("/") or fallback

        marker = "/models/"
        if marker in cleaned:
            tail = cleaned.split(marker, 1)[1].strip("/")
            return tail.split("/", 1)[0] or fallback

        return Path(cleaned).name or fallback

    def read_named_poses(self, model_path: Path) -> dict:
        root = ET.parse(model_path).getroot()
        poses = {}

        for include in root.findall(".//include"):
            name = (include.findtext("name") or "").strip()
            if name:
                x, y, _, _, _, _ = parse_pose(include.findtext("pose"))
                poses[name] = (x, y)

        for model in root.findall(".//model"):
            name = (model.attrib.get("name") or "").strip()
            if name and name not in poses:
                x, y, _, _, _, _ = parse_pose(model.findtext("pose"))
                poses[name] = (x, y)

        return poses

    def rebuild_gate_local_targets(self) -> None:
        if self.origin_lat is None:
            return

        for gate in self.gates:
            gate.x, gate.y = self.ll_to_xy(gate.center_lat, gate.center_lon)

        for i, gate in enumerate(self.gates):
            if len(self.gates) == 1:
                gate.yaw = self.yaw if self.yaw is not None else 0.0
            elif i < len(self.gates) - 1:
                next_gate = self.gates[i + 1]
                gate.yaw = math.atan2(next_gate.y - gate.y, next_gate.x - gate.x)
            else:
                prev_gate = self.gates[i - 1]
                gate.yaw = math.atan2(gate.y - prev_gate.y, gate.x - prev_gate.x)

        text = "; ".join(
            f"{i + 1}: x={gate.x:.1f}, y={gate.y:.1f}, yaw={gate.yaw:.2f}, half_width={gate.half_width:.1f}"
            for i, gate in enumerate(self.gates)
        )
        self.get_logger().info(f"Navigation gates in local GPS frame: {text}")

    def rebuild_gate_world_targets(self) -> None:
        for gate in self.gates:
            gate.x, gate.y = gate.center_world

        for i, gate in enumerate(self.gates):
            if len(self.gates) == 1:
                gate.yaw = self.yaw if self.yaw is not None else 0.0
            elif i < len(self.gates) - 1:
                next_gate = self.gates[i + 1]
                gate.yaw = math.atan2(next_gate.center_world[1] - gate.center_world[1], next_gate.center_world[0] - gate.center_world[0])
            else:
                prev_gate = self.gates[i - 1]
                gate.yaw = math.atan2(gate.center_world[1] - prev_gate.center_world[1], gate.center_world[0] - prev_gate.center_world[0])

        text = "; ".join(
            f"{i + 1}: x={gate.x:.1f}, y={gate.y:.1f}, yaw={gate.yaw:.2f}, half_width={gate.half_width:.1f}"
            for i, gate in enumerate(self.gates)
        )
        self.get_logger().info(f"Navigation gates in world frame via /wamv/pose fallback: {text}")

    def gps_callback(self, msg: NavSatFix) -> None:
        if self.position_source == "world_pose":
            return

        if self.origin_lat is None:
            self.origin_lat = msg.latitude
            self.origin_lon = msg.longitude
            self.position_source = "gps"
            if self.yaw_source is None:
                self.yaw_source = "imu"
            self.get_logger().info(
                f"Local origin set: lat={self.origin_lat:.8f}, lon={self.origin_lon:.8f}"
            )
            self.rebuild_gate_local_targets()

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
        self.yaw_source = "imu"

    def update_world_pose(self, x: float, y: float, yaw: float, now: float) -> None:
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
        self.yaw = yaw
        self.last_x = x
        self.last_y = y
        self.last_gps_time = now
        self.path_points.append((x, y))

    def activate_world_pose_fallback(self, source_name: str) -> None:
        if self.position_source is None:
            self.position_source = "world_pose"
            self.yaw_source = "world_pose"
            self.rebuild_gate_world_targets()
        if not self.pose_fallback_source_logged:
            self.get_logger().warn(f"GPS not flowing; falling back to {source_name} world coordinates for navigation.")
            self.pose_fallback_source_logged = True

    def model_pose_callback(self, msg: Pose) -> None:
        if self.position_source == "gps":
            return

        q = msg.orientation
        yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        x = msg.position.x
        y = msg.position.y
        now = self.now_sec()

        self.activate_world_pose_fallback("/model/wamv/pose")
        self.update_world_pose(x, y, yaw, now)

        if not self.model_pose_logged:
            self.get_logger().info(
                f"Using /model/wamv/pose fallback: x={x:.2f}, y={y:.2f}, yaw={yaw:.2f}"
            )
            self.model_pose_logged = True

    def dynamic_pose_callback(self, msg: PoseArray) -> None:
        if self.position_source == "gps":
            return

        if self.dynamic_pose_index >= len(msg.poses):
            return

        pose = msg.poses[self.dynamic_pose_index]
        q = pose.orientation
        yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        x = pose.position.x
        y = pose.position.y
        now = self.now_sec()

        self.activate_world_pose_fallback(self.DYNAMIC_POSE_TOPIC)
        self.update_world_pose(x, y, yaw, now)

        if not self.dynamic_pose_source_logged:
            self.get_logger().info(
                f"Using dynamic pose fallback from {self.DYNAMIC_POSE_TOPIC}: "
                f"index={self.dynamic_pose_index}, x={x:.2f}, y={y:.2f}, yaw={yaw:.2f}"
            )
            self.dynamic_pose_source_logged = True

    def pose_static_callback(self, msg: TFMessage) -> None:
        for transform in msg.transforms:
            parent = transform.header.frame_id or ""
            child = transform.child_frame_id or ""
            q = transform.transform.rotation
            self.static_transforms[child] = (
                parent,
                transform.transform.translation.x,
                transform.transform.translation.y,
                quat_to_yaw(q.x, q.y, q.z, q.w),
            )

        if not self.static_tf_logged and self.static_transforms:
            frames = ", ".join(
                f"{parent}->{child}"
                for child, (parent, _, _, _) in list(self.static_transforms.items())[:8]
            )
            self.get_logger().info(f"Loaded static transforms: {frames}")
            self.static_tf_logged = True

    def resolve_pose_to_world(
        self,
        parent_frame: str,
        x: float,
        y: float,
        yaw: float,
    ) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
        current_frame = parent_frame or ""
        resolved_x = x
        resolved_y = y
        resolved_yaw = yaw

        for _ in range(6):
            current_lower = current_frame.lower()
            if current_lower in ("world", "map"):
                return resolved_x, resolved_y, resolved_yaw, current_frame

            if current_frame not in self.static_transforms:
                break

            static_parent, static_x, static_y, static_yaw = self.static_transforms[current_frame]
            resolved_x, resolved_y, resolved_yaw = compose_pose_2d(
                static_x,
                static_y,
                static_yaw,
                resolved_x,
                resolved_y,
                resolved_yaw,
            )
            current_frame = static_parent

        return None, None, None, current_frame

    def pose_callback(self, msg: TFMessage) -> None:
        base_tf = None
        best_score = -1
        for transform in msg.transforms:
            parent = transform.header.frame_id or ""
            child = transform.child_frame_id or ""
            parent_lower = parent.lower()
            child_lower = child.lower()

            score = 0
            if "base_link" in child_lower:
                score += 100
            if child_lower == "wamv/base_link":
                score += 40
            elif child_lower.endswith("/base_link"):
                score += 25
            elif child_lower.endswith("base_link"):
                score += 15
            if "wamv" in child_lower:
                score += 10
            if parent_lower in ("world", "map", "odom"):
                score += 30
            elif any(name in parent_lower for name in ("world", "map", "odom")):
                score += 10

            if score > best_score:
                best_score = score
                base_tf = transform

        if base_tf is None or best_score < 30:
            if not self.pose_frame_debug_logged and msg.transforms:
                frames = ", ".join(
                    f"{t.header.frame_id or '?'}->{t.child_frame_id or '?'}"
                    for t in msg.transforms[:8]
                )
                self.get_logger().warn(f"Dynamic TF frames seen but no usable base pose yet: {frames}")
                self.pose_frame_debug_logged = True
            return

        q = base_tf.transform.rotation
        yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        x = base_tf.transform.translation.x
        y = base_tf.transform.translation.y
        resolved_x, resolved_y, resolved_yaw, resolved_frame = self.resolve_pose_to_world(
            base_tf.header.frame_id or "",
            x,
            y,
            yaw,
        )
        if resolved_x is None or resolved_y is None or resolved_yaw is None:
            if not self.pose_frame_debug_logged:
                self.get_logger().warn(
                    f"Selected TF {base_tf.header.frame_id or '?'}->{base_tf.child_frame_id or '?'} "
                    f"but could not resolve it to world/map using static transforms."
                )
                self.pose_frame_debug_logged = True
            return

        x = resolved_x
        y = resolved_y
        yaw = resolved_yaw
        now = self.now_sec()

        self.activate_world_pose_fallback(
            f"TF {base_tf.header.frame_id or '?'}->{base_tf.child_frame_id or '?'} resolved in {resolved_frame or '?'}"
        )
        if not self.pose_resolution_logged:
            self.get_logger().info(
                f"Resolved TF pose to world coordinates: x={x:.2f}, y={y:.2f}, yaw={yaw:.2f}"
            )
            self.pose_resolution_logged = True

        if self.position_source == "world_pose":
            self.update_world_pose(x, y, yaw, now)

    def publish_cmd(self, left: float, right: float, left_pos: float = 0.0, right_pos: float = 0.0):
        if not rclpy.ok():
            return

        left = clamp(left, -self.MAX_REVERSE_THRUST, self.MAX_THRUST)
        right = clamp(right, -self.MAX_REVERSE_THRUST, self.MAX_THRUST)

        self.left_thrust_pub.publish(Float64(data=left))
        self.right_thrust_pub.publish(Float64(data=right))
        self.left_pos_pub.publish(Float64(data=left_pos))
        self.right_pos_pub.publish(Float64(data=right_pos))

    def log_waiting_reason(self, now: float) -> None:
        if now - self.last_wait_log_time < 1.5:
            return
        self.last_wait_log_time = now

        missing = []
        if self.x is None or self.y is None:
            missing.append("position input (GPS /wamv/sensors/gps/gps/fix, /model/wamv/pose, or TF fallback)")
        if self.yaw is None:
            missing.append("yaw input (IMU /wamv/sensors/imu/imu/data, /model/wamv/pose, or TF fallback)")
        if not self.gates:
            missing.append("navigation gates")
        elif any(gate.x is None or gate.y is None or gate.yaw is None for gate in self.gates):
            missing.append("gate coordinates")

        if missing:
            self.get_logger().warn("Waiting for: " + ", ".join(missing))

    def gate_progress(self, gate: Gate) -> Tuple[float, float, float]:
        dx = self.x - gate.x
        dy = self.y - gate.y
        dir_x = math.cos(gate.yaw)
        dir_y = math.sin(gate.yaw)
        along = dx * dir_x + dy * dir_y
        cross = -dir_y * dx + dir_x * dy
        return along, cross, math.hypot(dx, dy)

    def should_advance_gate(self, now: float, gate: Gate, along: float, cross: float, dist_center: float, speed: float) -> bool:
        is_final = self.current_index >= len(self.gates) - 1
        cross_ok = abs(cross) < gate.half_width + self.CROSS_TRACK_MARGIN
        passed_gate = along > self.ADVANCE_AFTER_GATE and cross_ok

        if not is_final:
            return passed_gate

        if not passed_gate:
            self.finish_since = None
            return False
        if self.finish_since is None:
            self.finish_since = now
            return False
        return now - self.finish_since > 0.2

    def log_info(
        self,
        now: float,
        dist_center: float,
        along: float,
        cross: float,
        heading_error: float,
        yaw_error: float,
        speed: float,
        surge_speed: float,
        desired_speed: float,
        left_cmd: float,
        right_cmd: float,
        target_x: float,
        target_y: float,
        center_x: float,
        center_y: float,
    ) -> None:
        if now - self.last_info_log_time < self.INFO_LOG_INTERVAL:
            return

        self.last_info_log_time = now
        line = (
            f"{now:.2f},{self.state},{self.current_index},{len(self.gates)},"
            f"{dist_center:.3f},{along:.3f},{cross:.3f},{heading_error:.3f},"
            f"{yaw_error:.3f},{speed:.3f},{surge_speed:.3f},{desired_speed:.3f},"
            f"{left_cmd:.1f},{right_cmd:.1f},{self.x:.3f},{self.y:.3f},"
            f"{target_x:.3f},{target_y:.3f},{center_x:.3f},{center_y:.3f}\n"
        )
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line)

        self.get_logger().info(
            f"gate={self.current_index + 1}/{len(self.gates)}, dist={dist_center:.2f}, "
            f"along={along:.2f}, cross={cross:.2f}, heading_error={heading_error:.2f}, "
            f"yaw_error={yaw_error:.2f}, speed={speed:.2f}, desired_speed={desired_speed:.2f}, "
            f"left={left_cmd:.1f}, right={right_cmd:.1f}, state={self.state}"
        )

    def control_loop(self) -> None:
        now = self.now_sec()
        dt = max(now - self.last_control_time, 1e-3)
        self.last_control_time = now

        if self.x is None or self.y is None or self.yaw is None or not self.gates:
            self.log_waiting_reason(now)
            self.publish_cmd(0.0, 0.0, 0.0, 0.0)
            return

        if any(gate.x is None or gate.y is None or gate.yaw is None for gate in self.gates):
            self.log_waiting_reason(now)
            self.publish_cmd(0.0, 0.0, 0.0, 0.0)
            return

        if self.state == "WAITING":
            self.set_state("ACTIVE")

        if self.current_index >= len(self.gates):
            self.set_state("FINISHED")
            self.publish_cmd(0.0, 0.0, 0.0, 0.0)
            return

        gate = self.gates[self.current_index]
        along, cross, dist_center = self.gate_progress(gate)
        speed = math.hypot(self.vx, self.vy)

        if self.should_advance_gate(now, gate, along, cross, dist_center, speed):
            if self.current_index < len(self.gates) - 1:
                self.current_index += 1
                self.finish_since = None
                self.filtered_yaw_target = None
                self.yaw_pid.reset()
                self.surge_pid.reset()
                self.get_logger().info(f"Advance to gate {self.current_index + 1}/{len(self.gates)}")
            else:
                self.current_index += 1
                self.set_state("FINISHED")
                self.publish_cmd(0.0, 0.0, 0.0, 0.0)
                self.get_logger().info("All navigation gates passed. Holding zero thrust.")
            return

        is_final = self.current_index >= len(self.gates) - 1
        aim_distance = self.FINAL_AIM_THROUGH_GATE if is_final else self.AIM_THROUGH_GATE
        if along > 0.0:
            aim_distance += clamp(along, 0.0, 4.0)
        target_x = gate.x + aim_distance * math.cos(gate.yaw)
        target_y = gate.y + aim_distance * math.sin(gate.yaw)

        east_error = target_x - self.x
        north_error = target_y - self.y
        distance = math.hypot(east_error, north_error)
        heading_to_target = math.atan2(north_error, east_error)
        heading_error = normalize_angle(heading_to_target - self.yaw)

        yaw_weight = 1.0 - smoothstep(1.5, 8.0, dist_center)
        yaw_target = angle_lerp(heading_to_target, gate.yaw, yaw_weight)
        if self.filtered_yaw_target is None:
            self.filtered_yaw_target = yaw_target
        else:
            yaw_alpha = clamp(dt / (self.YAW_TARGET_FILTER_TAU + dt), 0.0, 1.0)
            self.filtered_yaw_target = angle_lerp(self.filtered_yaw_target, yaw_target, yaw_alpha)
        yaw_target = self.filtered_yaw_target
        yaw_error = normalize_angle(yaw_target - self.yaw)

        c = math.cos(self.yaw)
        s = math.sin(self.yaw)
        surge_speed = c * self.vx + s * self.vy
        body_x = c * east_error + s * north_error
        body_y = -s * east_error + c * north_error
        cross_ok = abs(cross) < gate.half_width + self.CROSS_TRACK_MARGIN
        passed_gate = along > self.ADVANCE_AFTER_GATE and cross_ok

        reversing = abs(heading_error) > math.radians(125.0) and dist_center < 10.0
        if reversing:
            desired_speed = -min(self.REVERSE_SPEED_MAX, 0.06 + 0.01 * dist_center)
            yaw_target = normalize_angle(heading_to_target + math.pi)
            yaw_error = normalize_angle(yaw_target - self.yaw)
        else:
            if is_final:
                stop_distance = max(0.0, distance - 0.5)
            else:
                stop_distance = max(0.0, dist_center - 0.8)
            desired_speed = min(
                self.CRUISE_SPEED_MAX,
                math.sqrt(max(0.0, 2.0 * self.BRAKE_ACCEL * stop_distance)),
            )

            if dist_center < 7.0:
                desired_speed = min(desired_speed, self.FINAL_SPEED_MAX if is_final else self.GATE_SPEED_MAX)

            yaw_gate = clamp(math.cos(yaw_error), 0.0, 1.0)
            desired_speed *= yaw_gate * yaw_gate
            # For intermediate gates, keep a stronger push until the boat is
            # clearly on the "after" side; otherwise it tends to loiter near
            # the gate plane and never trips the scorer.
            if not is_final and not passed_gate:
                desired_speed = max(desired_speed, 0.80)
            if not is_final and dist_center < 2.5 and along < 0.8:
                desired_speed = max(desired_speed, 0.60)
            if not is_final and dist_center < 1.0:
                desired_speed = max(desired_speed, 0.95)
            if not is_final and dist_center > 10.0 and abs(yaw_error) < math.radians(65.0):
                desired_speed = max(desired_speed, 0.55)
            if not is_final and dist_center > 4.0 and abs(yaw_error) < math.radians(50.0):
                desired_speed = max(desired_speed, 0.35)
            if abs(cross) > gate.half_width + 3.0 and dist_center < 9.0:
                desired_speed = min(desired_speed, 0.55)
            if body_x < -0.8:
                desired_speed = min(desired_speed, 0.08)
            if is_final and not passed_gate:
                desired_speed = max(desired_speed, 0.75)
            if is_final and dist_center < 1.8 and not passed_gate:
                desired_speed = max(desired_speed, 0.95)

        turn_cmd = self.yaw_pid.update(yaw_error, dt, integrate=False)
        surge_cmd = self.surge_pid.update(desired_speed - surge_speed, dt, integrate=True)

        if desired_speed <= 0.05 and surge_speed > 0.18:
            surge_cmd -= 70.0 * clamp((surge_speed - 0.18) / 0.45, 0.0, 1.0)

        surge_cmd -= 7.0 * clamp(body_y / 2.8, -1.0, 1.0) * clamp(
            abs(yaw_error) / math.radians(65.0),
            0.0,
            1.0,
        )

        turn_cmd = clamp(turn_cmd, -self.MAX_TURN_THRUST, self.MAX_TURN_THRUST)
        surge_cmd = clamp(surge_cmd, -70.0, 165.0)
        left_cmd = surge_cmd - turn_cmd
        right_cmd = surge_cmd + turn_cmd

        self.publish_cmd(left_cmd, right_cmd, 0.0, 0.0)
        self.log_info(
            now,
            dist_center,
            along,
            cross,
            heading_error,
            yaw_error,
            speed,
            surge_speed,
            desired_speed,
            left_cmd,
            right_cmd,
            target_x,
            target_y,
            gate.x,
            gate.y,
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NavigationNode()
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
