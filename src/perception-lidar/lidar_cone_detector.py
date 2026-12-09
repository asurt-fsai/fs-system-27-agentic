"""Dummy LiDAR perception node.

Subscribes:
    /sensors/lidar/points     (sensor_msgs/PointCloud2)
Publishes:
    /perception/lidar/cones   (geometry_msgs/PoseArray)  cone centroids in base_link frame

Reads XYZ using the cloud's own field layout, crops by range/height, and clusters
points on a coarse grid; each cluster centroid is published as one cone.
"""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from geometry_msgs.msg import Pose, PoseArray
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2


class PerceptionLidarNode(Node):
    def __init__(self) -> None:
        super().__init__('perception_lidar_node')
        self.declare_parameter('max_range_m', 25.0)
        self.declare_parameter('min_z_m', -0.5)
        self.declare_parameter('max_z_m', 0.6)
        self.declare_parameter('cluster_cell_m', 0.5)
        self.declare_parameter('min_points_per_cone', 2)
        self._scan_count = 0

        self._cloud_sub = self.create_subscription(
            PointCloud2, '/sensors/lidar/points', self._cloud_callback, 10)
        self._cones_pub = self.create_publisher(PoseArray, '/perception/lidar/cones', 10)
        self.get_logger().info('perception_lidar_node started')

    def _cloud_callback(self, msg: PointCloud2) -> None:
        self._scan_count += 1
        max_r = float(self.get_parameter('max_range_m').value)
        min_z = float(self.get_parameter('min_z_m').value)
        max_z = float(self.get_parameter('max_z_m').value)
        cell = float(self.get_parameter('cluster_cell_m').value)
        min_pts = int(self.get_parameter('min_points_per_cone').value)

        # TODO: replace with ground removal + Euclidean clustering + cone classifier.
        clusters: dict[tuple[int, int], list[float]] = {}
        for px, py, pz in point_cloud2.read_points(
                msg, field_names=('x', 'y', 'z'), skip_nans=True):
            if not (min_z <= pz <= max_z) or math.hypot(px, py) > max_r:
                continue
            key = (math.floor(px / cell), math.floor(py / cell))
            acc = clusters.setdefault(key, [0.0, 0.0, 0.0, 0])
            acc[0] += px
            acc[1] += py
            acc[2] += pz
            acc[3] += 1

        cones = PoseArray()
        cones.header.stamp = msg.header.stamp
        cones.header.frame_id = 'base_link'
        for sx, sy, sz, n in clusters.values():
            if n < min_pts:
                continue
            pose = Pose()
            pose.position.x = sx / n
            pose.position.y = sy / n
            pose.position.z = sz / n
            pose.orientation.w = 1.0
            cones.poses.append(pose)

        self._cones_pub.publish(cones)

        if self._scan_count % 50 == 0:
            self.get_logger().info(
                f'LiDAR scan #{self._scan_count}: {msg.width * msg.height} pts -> '
                f'{len(cones.poses)} cones')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionLidarNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
