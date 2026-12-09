"""Dummy classical (cone-midline) path planner.

Subscribes:
    /slam/pose                (geometry_msgs/PoseStamped)
    /slam/map/cones           (geometry_msgs/PoseArray)
    /system/mission           (std_msgs/String, transient-local)
Publishes:
    /planning/classical/path  (nav_msgs/Path, map)  10 Hz, only while mission is in `active_missions`

Builds a centreline from the SLAM cone map: cones ahead of the car are split into
left/right by their lateral offset, binned along the driving direction, and the
mid-points of each left/right pair form the path. Falls back to a straight line
when not enough cones are visible.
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


class ClassicalPlannerNode(Node):
    def __init__(self) -> None:
        super().__init__('planning_classical_node')
        self.declare_parameter('active_missions', ['trackdrive'])
        self.declare_parameter('horizon_m', 20.0)
        self.declare_parameter('bin_m', 2.0)
        self.declare_parameter('max_lateral_m', 4.0)
        self.declare_parameter('rate_hz', 10.0)

        self._latest_pose: PoseStamped | None = None
        self._cones: PoseArray | None = None
        self._mission: str | None = None
        self._plan_count = 0

        self._pose_sub = self.create_subscription(
            PoseStamped, '/slam/pose', self._pose_callback, 10)
        self._cones_sub = self.create_subscription(
            PoseArray, '/slam/map/cones', self._cones_callback, 10)
        self._mission_sub = self.create_subscription(
            String, '/system/mission', self._mission_callback, MISSION_QOS)

        self._path_pub = self.create_publisher(Path, '/planning/classical/path', 10)

        rate = max(float(self.get_parameter('rate_hz').value), 0.1)
        self.create_timer(1.0 / rate, self._plan)
        self.get_logger().info('planning_classical_node started')

    def _mission_callback(self, msg: String) -> None:
        self._mission = msg.data.strip().lower()
        self.get_logger().info(f'Mission: {self._mission} '
                               f'({"active" if self._is_active() else "idle"})')

    def _cones_callback(self, msg: PoseArray) -> None:
        self._cones = msg

    def _pose_callback(self, msg: PoseStamped) -> None:
        self._latest_pose = msg

    def _is_active(self) -> bool:
        return self._mission in list(self.get_parameter('active_missions').value)

    def _plan(self) -> None:
        if not self._is_active() or self._latest_pose is None:
            return

        horizon = float(self.get_parameter('horizon_m').value)
        bin_m = float(self.get_parameter('bin_m').value)
        max_lat = float(self.get_parameter('max_lateral_m').value)

        p = self._latest_pose.pose
        vx, vy = p.position.x, p.position.y
        yaw = _yaw_from_quaternion(p.orientation)
        c, s = math.cos(yaw), math.sin(yaw)

        # Bin cones ahead of the car into (longitudinal bin) -> left / right lists, vehicle frame.
        left: dict[int, list[tuple[float, float]]] = {}
        right: dict[int, list[tuple[float, float]]] = {}
        for cone in (self._cones.poses if self._cones else []):
            dx, dy = cone.position.x - vx, cone.position.y - vy
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            if 0.0 < lx <= horizon and abs(ly) <= max_lat:
                (left if ly > 0.0 else right).setdefault(int(lx // bin_m), []).append((lx, ly))

        local_pts: list[tuple[float, float]] = []
        for b in sorted(set(left) & set(right)):
            lx_l, ly_l = min(left[b], key=lambda q: q[1])     # innermost left cone
            lx_r, ly_r = max(right[b], key=lambda q: q[1])    # innermost right cone
            local_pts.append(((lx_l + lx_r) / 2.0, (ly_l + ly_r) / 2.0))

        source = 'cones'
        if len(local_pts) < 2:
            source = 'fallback'
            local_pts = [(d, 0.0) for d in range(1, int(horizon) + 1)]

        path = Path()
        path.header.stamp = self._latest_pose.header.stamp
        path.header.frame_id = 'map'
        prev = (0.0, 0.0)
        for lx, ly in local_pts:
            heading = math.atan2(ly - prev[1], lx - prev[0]) + yaw
            prev = (lx, ly)
            wp = PoseStamped()
            wp.header = path.header
            wp.pose.position.x = vx + c * lx - s * ly
            wp.pose.position.y = vy + s * lx + c * ly
            wp.pose.orientation.z = math.sin(heading / 2.0)
            wp.pose.orientation.w = math.cos(heading / 2.0)
            path.poses.append(wp)

        self._path_pub.publish(path)
        self._plan_count += 1
        if self._plan_count % 50 == 0:
            self.get_logger().info(
                f'Classical plan #{self._plan_count} ({source}) -> {len(path.poses)} waypoints')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ClassicalPlannerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
