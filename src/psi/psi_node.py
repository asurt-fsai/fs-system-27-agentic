import math
import struct

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import String


class PsiNode(Node):
    """Dummy Vehicle/Platform Software Interface (PSI) node.

    Publishes simulated camera images, LiDAR point clouds, vehicle odometry,
    and mission selection while subscribing to control commands and status.
    """

    def __init__(self) -> None:
        super().__init__('psi_node')

        self.declare_parameter('mission', 'trackdrive')
        self.declare_parameter('publish_rate_hz', 10.0)

        self._mission = str(self.get_parameter('mission').value)
        rate_hz = float(self.get_parameter('publish_rate_hz').value)
        self._dt = 1.0 / max(rate_hz, 0.1)

        # Simulated vehicle kinematic state in odom frame
        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0
        self._linear_vel = 2.0
        self._angular_vel = 0.0
        self._tick_count = 0
        self._last_control_status = 'waiting'

        # Publishers
        self._camera_pub = self.create_publisher(Image, '/sensors/camera/image_raw', 10)
        self._lidar_pub = self.create_publisher(PointCloud2, '/sensors/lidar/points', 10)
        self._odom_pub = self.create_publisher(Odometry, '/vehicle/odom', 10)
        self._mission_pub = self.create_publisher(String, '/system/mission', 10)

        # Subscribers
        self._cmd_sub = self.create_subscription(
            Twist,
            '/control/cmd_vel',
            self._cmd_vel_callback,
            10,
        )
        self._status_sub = self.create_subscription(
            String,
            '/control/status',
            self._control_status_callback,
            10,
        )

        self._timer = self.create_timer(self._dt, self._on_timer)
        self.get_logger().info(
            f'psi_node started (mission={self._mission}, rate={rate_hz:.1f} Hz)'
        )

    def _cmd_vel_callback(self, msg: Twist) -> None:
        self._linear_vel = float(msg.linear.x)
        self._angular_vel = float(msg.angular.z)

    def _control_status_callback(self, msg: String) -> None:
        self._last_control_status = msg.data

    def _on_timer(self) -> None:
        self._tick_count += 1
        self._mission = str(self.get_parameter('mission').value)
        now = self.get_clock().now().to_msg()

        # Simple unicycle step so closed-loop control commands move the dummy car
        self._yaw += self._angular_vel * self._dt
        self._x += self._linear_vel * math.cos(self._yaw) * self._dt
        self._y += self._linear_vel * math.sin(self._yaw) * self._dt

        self._publish_odom(now)
        self._publish_camera(now)
        self._publish_lidar(now)
        self._publish_mission()

        if self._tick_count % 20 == 0:
            self.get_logger().info(
                f'PSI state: x={self._x:.2f}, y={self._y:.2f}, yaw={self._yaw:.2f}, '
                f'v={self._linear_vel:.2f}, w={self._angular_vel:.2f}, '
                f'ctrl="{self._last_control_status}"'
            )

    def _publish_odom(self, stamp) -> None:
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = 'odom'
        msg.child_frame_id = 'base_link'

        msg.pose.pose.position.x = self._x
        msg.pose.pose.position.y = self._y
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = math.sin(self._yaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(self._yaw / 2.0)

        msg.twist.twist.linear.x = self._linear_vel
        msg.twist.twist.angular.z = self._angular_vel

        self._odom_pub.publish(msg)

    def _publish_camera(self, stamp) -> None:
        width, height = 32, 24
        msg = Image()
        msg.header.stamp = stamp
        msg.header.frame_id = 'camera_link'
        msg.height = height
        msg.width = width
        msg.encoding = 'rgb8'
        msg.is_bigendian = 0
        msg.step = width * 3
        intensity = (self._tick_count * 7) % 256
        msg.data = bytes([intensity] * (width * height * 3))
        self._camera_pub.publish(msg)

    def _publish_lidar(self, stamp) -> None:
        # 6 synthetic cone cluster points in vehicle base/lidar frame (x forward, y left)
        dummy_points = [
            (4.0, 2.0, 0.2),
            (4.0, -2.0, 0.2),
            (8.0, 2.2, 0.2),
            (8.0, -1.8, 0.2),
            (12.0, 2.5, 0.2),
            (12.0, -1.5, 0.2),
        ]
        point_step = 12  # 3 x float32
        buffer = bytearray()
        for px, py, pz in dummy_points:
            buffer.extend(struct.pack('<fff', px, py, pz))

        msg = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = 'lidar_link'
        msg.height = 1
        msg.width = len(dummy_points)
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = point_step
        msg.row_step = point_step * len(dummy_points)
        msg.data = bytes(buffer)
        msg.is_dense = True
        self._lidar_pub.publish(msg)

    def _publish_mission(self) -> None:
        msg = String()
        msg.data = self._mission
        self._mission_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PsiNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
