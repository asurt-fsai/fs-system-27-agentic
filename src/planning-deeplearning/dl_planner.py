"""Dummy deep-learning trajectory planner.

Subscribes:
    /slam/pose                    (geometry_msgs/PoseStamped)
    /slam/map/cones               (geometry_msgs/PoseArray)
    /sensors/camera/image_raw     (sensor_msgs/Image)   - network input
    /system/mission               (std_msgs/String, transient-local)
Publishes:
    /planning/deeplearning/path   (nav_msgs/Path, map)  10 Hz, only while mission is in `active_missions`
"""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import Path
from sensor_msgs.msg import Image
from std_msgs.msg import String

MISSION_QOS = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
)


def _yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class DeepLearningPlannerNode(Node):
    def __init__(self) -> None:
        super().__init__('planning_deeplearning_node')
        self.declare_parameter('active_missions', ['autocross'])
        self.declare_parameter('model_path', '')
        self.declare_parameter('num_waypoints', 15)
        self.declare_parameter('waypoint_spacing_m', 1.4)
        self.declare_parameter('rate_hz', 10.0)

        self._latest_pose: PoseStamped | None = None
        self._cones: PoseArray | None = None
        self._latest_image: Image | None = None
        self._mission: str | None = None
        self._plan_count = 0

        self._pose_sub = self.create_subscription(
            PoseStamped, '/slam/pose', self._pose_callback, 10)
        self._cones_sub = self.create_subscription(
            PoseArray, '/slam/map/cones', self._cones_callback, 10)
        self._image_sub = self.create_subscription(
            Image, '/sensors/camera/image_raw', self._image_callback, 10)
        self._mission_sub = self.create_subscription(
            String, '/system/mission', self._mission_callback, MISSION_QOS)

        self._path_pub = self.create_publisher(Path, '/planning/deeplearning/path', 10)

        # TODO: load the network from self.get_parameter('model_path').value
        rate = max(float(self.get_parameter('rate_hz').value), 0.1)
        self.create_timer(1.0 / rate, self._plan)
        self.get_logger().info('planning_deeplearning_node started')

    def _mission_callback(self, msg: String) -> None:
        self._mission = msg.data.strip().lower()
        self.get_logger().info(f'Mission: {self._mission} '
                               f'({"active" if self._is_active() else "idle"})')

    def _cones_callback(self, msg: PoseArray) -> None:
        self._cones = msg

    def _image_callback(self, msg: Image) -> None:
        self._latest_image = msg

    def _pose_callback(self, msg: PoseStamped) -> None:
        self._latest_pose = msg

    def _is_active(self) -> bool:
        return self._mission in list(self.get_parameter('active_missions').value)

    def _infer(self) -> list[tuple[float, float]]:
        """Placeholder for network inference. Returns waypoints in the vehicle frame."""
        n = int(self.get_parameter('num_waypoints').value)
        ds = float(self.get_parameter('waypoint_spacing_m').value)
        return [(i * ds, 0.25 * math.sin(i * 0.5)) for i in range(1, n + 1)]

    def _plan(self) -> None:
        if not self._is_active() or self._latest_pose is None:
            return

        p = self._latest_pose.pose
        vx, vy = p.position.x, p.position.y
        yaw = _yaw_from_quaternion(p.orientation)
        c, s = math.cos(yaw), math.sin(yaw)

        path = Path()
        path.header.stamp = self._latest_pose.header.stamp
        path.header.frame_id = 'map'
        prev = (0.0, 0.0)
        for lx, ly in self._infer():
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
            n_cones = len(self._cones.poses) if self._cones else 0
            self.get_logger().info(
                f'DL plan #{self._plan_count} (cones={n_cones}, '
                f'image={"yes" if self._latest_image else "no"}) -> {len(path.poses)} waypoints')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DeepLearningPlannerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
