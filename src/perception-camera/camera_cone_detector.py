"""Dummy camera perception node.

Subscribes:
    /sensors/camera/image_raw   (sensor_msgs/Image)
Publishes:
    /perception/camera/cones    (geometry_msgs/PoseArray)  cones in base_link frame (x fwd, y left)
"""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from geometry_msgs.msg import Pose, PoseArray
from sensor_msgs.msg import Image


class PerceptionCameraNode(Node):
    def __init__(self) -> None:
        super().__init__('perception_camera_node')
        self._frame_count = 0

        self._image_sub = self.create_subscription(
            Image, '/sensors/camera/image_raw', self._image_callback, 10)
        self._cones_pub = self.create_publisher(PoseArray, '/perception/camera/cones', 10)
        self.get_logger().info('perception_camera_node started')

    def _image_callback(self, msg: Image) -> None:
        self._frame_count += 1

        cones = PoseArray()
        cones.header.stamp = msg.header.stamp
        cones.header.frame_id = 'base_link'

        # TODO: replace with real detector (e.g. YOLO + depth / LiDAR projection).
        dummy_coords = [
            (4.1, 2.0, 0.0),
            (4.1, -2.0, 0.0),
            (8.1, 2.2, 0.0),
            (8.1, -1.8, 0.0),
        ]
        for cx, cy, cz in dummy_coords:
            pose = Pose()
            pose.position.x = cx
            pose.position.y = cy
            pose.position.z = cz
            pose.orientation.w = 1.0
            cones.poses.append(pose)

        self._cones_pub.publish(cones)

        if self._frame_count % 50 == 0:
            self.get_logger().info(
                f'Camera frame #{self._frame_count} ({msg.width}x{msg.height}) -> '
                f'published {len(cones.poses)} cones')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionCameraNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
