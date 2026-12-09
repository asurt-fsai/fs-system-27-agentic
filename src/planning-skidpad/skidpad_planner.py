"""Dummy Formula Student skidpad planner.

Subscribes:
    /slam/pose               (geometry_msgs/PoseStamped)
    /slam/map/cones          (geometry_msgs/PoseArray)
    /system/mission          (std_msgs/String, transient-local)
Publishes:
    /planning/skidpad/path   (nav_msgs/Path, map)  only while mission is in `active_missions`

Publishes a rolling window of the figure-eight reference: right circle x2, then
left circle x2 (FS rules), starting from the car pose at the first plan cycle.
The window starts at the reference point closest to the car (searching forward only,
so the crossing point in the middle of the eight is never ambiguous).
"""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import String

MISSION_QOS = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
)


def _yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class SkidpadPlannerNode(Node):
    def __init__(self) -> None:
        super().__init__('planning_skidpad_node')
        self.declare_parameter('active_missions', ['skidpad'])
        self.declare_parameter('circle_radius_m', 9.125)
        self.declare_parameter('laps_per_side', 2)
        self.declare_parameter('points_per_circle', 72)
        self.declare_parameter('window_points', 15)
        self.declare_parameter('search_window_points', 20)
        self.declare_parameter('rate_hz', 10.0)

        self._latest_pose: PoseStamped | None = None
        self._cone_count = 0
        self._mission: str | None = None
        self._reference: list[tuple[float, float, float]] = []   # (x, y, heading) in map
        self._progress = 0
        self._plan_count = 0

        self._pose_sub = self.create_subscription(
            PoseStamped, '/slam/pose', self._pose_callback, 10)
        self._cones_sub = self.create_subscription(
            PoseArray, '/slam/map/cones', self._cones_callback, 10)
        self._mission_sub = self.create_subscription(
            String, '/system/mission', self._mission_callback, MISSION_QOS)

        self._path_pub = self.create_publisher(Path, '/planning/skidpad/path', 10)

        rate = max(float(self.get_parameter('rate_hz').value), 0.1)
        self.create_timer(1.0 / rate, self._plan)
        self.get_logger().info(
            f'planning_skidpad_node started '
            f'(radius={float(self.get_parameter("circle_radius_m").value):.3f} m)')

    def _mission_callback(self, msg: String) -> None:
        self._mission = msg.data.strip().lower()
        self.get_logger().info(f'Mission: {self._mission} '
                               f'({"active" if self._is_active() else "idle"})')

    def _cones_callback(self, msg: PoseArray) -> None:
        self._cone_count = len(msg.poses)

    def _pose_callback(self, msg: PoseStamped) -> None:
        self._latest_pose = msg

    def _is_active(self) -> bool:
        return self._mission in list(self.get_parameter('active_missions').value)

    def _build_reference(self, x0: float, y0: float, yaw0: float) -> None:
        """Figure-eight anchored at the car's start pose (TODO: fit to skidpad cones)."""
        r = float(self.get_parameter('circle_radius_m').value)
        laps = int(self.get_parameter('laps_per_side').value)
        n = int(self.get_parameter('points_per_circle').value)
        c, s = math.cos(yaw0), math.sin(yaw0)

        local: list[tuple[float, float, float]] = []
        # direction -1: clockwise around (0, -r); +1: counter-clockwise around (0, +r)
        for direction in (-1.0, 1.0):
            for k in range(laps * n):
                a = 2.0 * math.pi * k / n
                lx = r * math.sin(a)
                ly = direction * (r - r * math.cos(a))
                local.append((lx, ly, direction * a))
        # Exit straight after the last left lap.
        for d in range(1, 16):
            local.append((float(d), 0.0, 0.0))

        self._reference = [
            (x0 + c * lx - s * ly, y0 + s * lx + c * ly, yaw0 + h) for lx, ly, h in local
        ]
        self._progress = 0

    def _plan(self) -> None:
        if not self._is_active() or self._latest_pose is None:
            return
        p = self._latest_pose.pose
        vx, vy = p.position.x, p.position.y
        if not self._reference:
            self._build_reference(vx, vy, _yaw_from_quaternion(p.orientation))
            self.get_logger().info(f'Skidpad reference built ({len(self._reference)} points)')

        search = int(self.get_parameter('search_window_points').value)
        window = int(self.get_parameter('window_points').value)
        end = min(self._progress + search, len(self._reference))
        self._progress = min(
            range(self._progress, end),
            key=lambda i: math.hypot(self._reference[i][0] - vx, self._reference[i][1] - vy))

        path = Path()
        path.header.stamp = self._latest_pose.header.stamp
        path.header.frame_id = 'map'
        for x, y, h in self._reference[self._progress:self._progress + window]:
            wp = PoseStamped()
            wp.header = path.header
            wp.pose.position.x = x
            wp.pose.position.y = y
            wp.pose.orientation.z = math.sin(h / 2.0)
            wp.pose.orientation.w = math.cos(h / 2.0)
            path.poses.append(wp)
        self._path_pub.publish(path)

        self._plan_count += 1
        if self._plan_count % 50 == 0:
            self.get_logger().info(
                f'Skidpad plan #{self._plan_count}: progress '
                f'{self._progress}/{len(self._reference)} (cones={self._cone_count})')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SkidpadPlannerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
