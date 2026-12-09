"""PSI - dummy vehicle / sensor interface.

Boundary between the autonomous stack and the car (or a simulator). Simulates a
straight track of cones and a kinematic vehicle driven by the controller output.

Publishes:
    /sensors/camera/image_raw  (sensor_msgs/Image)        10 Hz
    /sensors/lidar/points      (sensor_msgs/PointCloud2)  10 Hz, cone points in 'lidar' (= base_link) frame
    /vehicle/odom              (nav_msgs/Odometry)        50 Hz
    /system/mission            (std_msgs/String)          transient-local (latched)

Subscribes:
    /control/cmd_vel           (geometry_msgs/Twist)
    /control/status            (std_msgs/String)
"""
import math
import struct

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import String

MISSION_QOS = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
)
VALID_MISSIONS = ('trackdrive', 'autocross', 'skidpad')


class PsiNode(Node):
    def __init__(self) -> None:
        super().__init__('psi_node')
        self.declare_parameter('mission', 'trackdrive')
        self.declare_parameter('lidar_range_m', 20.0)
        self.declare_parameter('cmd_timeout_s', 0.5)

        mission = str(self.get_parameter('mission').value).strip().lower()
        if mission not in VALID_MISSIONS:
            self.get_logger().warn(f'Unknown mission "{mission}", falling back to trackdrive')
            mission = 'trackdrive'
        self._mission = mission

        self._image_pub = self.create_publisher(Image, '/sensors/camera/image_raw', 10)
        self._lidar_pub = self.create_publisher(PointCloud2, '/sensors/lidar/points', 10)
        self._odom_pub = self.create_publisher(Odometry, '/vehicle/odom', 10)
        self._mission_pub = self.create_publisher(String, '/system/mission', MISSION_QOS)

        self._cmd_sub = self.create_subscription(Twist, '/control/cmd_vel', self._cmd_callback, 10)
        self._status_sub = self.create_subscription(String, '/control/status', self._status_callback, 10)

        # Simulated world: straight track, cones every 4 m on both sides (y = +/-2 m).
        self._world_cones = [(float(x), side) for x in range(0, 400, 4) for side in (2.0, -2.0)]

        # Kinematic vehicle state.
        self._x = self._y = self._yaw = 0.0
        self._v = self._yaw_rate = 0.0
        self._last_cmd_time = None
        self._dt = 0.02
        self._status = ''
        self._tick = 0

        self.create_timer(0.1, self._publish_sensors)
        self.create_timer(self._dt, self._step_vehicle)

        msg = String()
        msg.data = self._mission
        self._mission_pub.publish(msg)
        self.get_logger().info(f'psi_node started (mission={self._mission})')

    def _cmd_callback(self, msg: Twist) -> None:
        self._v = msg.linear.x
        self._yaw_rate = msg.angular.z
        self._last_cmd_time = self.get_clock().now()

    def _status_callback(self, msg: String) -> None:
        if msg.data != self._status:
            self.get_logger().info(f'Control status: {msg.data}')
        self._status = msg.data

    def _publish_sensors(self) -> None:
        stamp = self.get_clock().now().to_msg()

        img = Image()
        img.header.stamp = stamp
        img.header.frame_id = 'camera'
        img.height, img.width = 4, 4
        img.encoding = 'rgb8'
        img.step = img.width * 3
        img.data = bytes(img.height * img.step)
        self._image_pub.publish(img)

        # Cone points within range, expressed in the vehicle frame (4 points per cone).
        rng = float(self.get_parameter('lidar_range_m').value)
        c, s = math.cos(self._yaw), math.sin(self._yaw)
        pts = []
        for wx, wy in self._world_cones:
            dx, dy = wx - self._x, wy - self._y
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            if 0.0 < lx < rng and abs(ly) < rng:
                for ox, oy, oz in ((0.05, 0.0, 0.1), (-0.05, 0.0, 0.1), (0.0, 0.05, 0.2), (0.0, -0.05, 0.2)):
                    pts.append((lx + ox, ly + oy, oz))

        pc = PointCloud2()
        pc.header.stamp = stamp
        pc.header.frame_id = 'lidar'
        pc.height = 1
        pc.width = len(pts)
        pc.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        pc.is_bigendian = False
        pc.point_step = 12
        pc.row_step = pc.point_step * pc.width
        pc.is_dense = True
        pc.data = b''.join(struct.pack('<fff', *p) for p in pts)
        self._lidar_pub.publish(pc)

    def _step_vehicle(self) -> None:
        # Safety: stop if the controller goes silent.
        timeout = float(self.get_parameter('cmd_timeout_s').value)
        if self._last_cmd_time is None or \
                (self.get_clock().now() - self._last_cmd_time).nanoseconds * 1e-9 > timeout:
            self._v = self._yaw_rate = 0.0

        self._yaw = math.atan2(math.sin(self._yaw + self._yaw_rate * self._dt),
                               math.cos(self._yaw + self._yaw_rate * self._dt))
        self._x += self._v * math.cos(self._yaw) * self._dt
        self._y += self._v * math.sin(self._yaw) * self._dt

        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = self._x
        odom.pose.pose.position.y = self._y
        odom.pose.pose.orientation.z = math.sin(self._yaw / 2.0)
        odom.pose.pose.orientation.w = math.cos(self._yaw / 2.0)
        odom.twist.twist.linear.x = self._v
        odom.twist.twist.angular.z = self._yaw_rate
        self._odom_pub.publish(odom)

        self._tick += 1
        if self._tick % 250 == 0:
            self.get_logger().info(
                f'Vehicle pose=({self._x:.2f}, {self._y:.2f}, {self._yaw:.2f}) v={self._v:.2f}')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PsiNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
