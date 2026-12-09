"""Dummy SLAM node.

Subscribes:
    /perception/camera/cones   (geometry_msgs/PoseArray, base_link)
    /perception/lidar/cones    (geometry_msgs/PoseArray, base_link)
    /vehicle/odom              (nav_msgs/Odometry)
Publishes:
    /slam/pose                 (geometry_msgs/PoseStamped, map)   at odom rate
    /slam/odom                 (nav_msgs/Odometry, map)           at odom rate
    /slam/map/cones            (geometry_msgs/PoseArray, map)     accumulated cone map, 10 Hz

Cone observations are transformed into the map frame and merged into a persistent
landmark map (nearest-neighbour association, running-average position).
"""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from nav_msgs.msg import Odometry


def _yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class SlamNode(Node):
    def __init__(self) -> None:
        super().__init__('slam_node')
        self.declare_parameter('association_distance_m', 1.0)
        self.declare_parameter('max_landmarks', 2000)
        self.declare_parameter('map_rate_hz', 10.0)

        self._latest_odom: Odometry | None = None
        # Each landmark: [x, y, z, observation_count]
        self._landmarks: list[list[float]] = []
        self._update_count = 0

        self._cam_sub = self.create_subscription(
            PoseArray, '/perception/camera/cones', self._cones_callback, 10)
        self._lidar_sub = self.create_subscription(
            PoseArray, '/perception/lidar/cones', self._cones_callback, 10)
        self._odom_sub = self.create_subscription(
            Odometry, '/vehicle/odom', self._odom_callback, 10)

        self._pose_pub = self.create_publisher(PoseStamped, '/slam/pose', 10)
        self._slam_odom_pub = self.create_publisher(Odometry, '/slam/odom', 10)
        self._map_cones_pub = self.create_publisher(PoseArray, '/slam/map/cones', 10)

        rate = max(float(self.get_parameter('map_rate_hz').value), 0.1)
        self.create_timer(1.0 / rate, self._publish_map)
        self.get_logger().info('slam_node started')

    def _odom_callback(self, msg: Odometry) -> None:
        # TODO: replace dead-reckoning pass-through with EKF / graph-SLAM estimate.
        self._latest_odom = msg
        self._update_count += 1

        pose_msg = PoseStamped()
        pose_msg.header.stamp = msg.header.stamp
        pose_msg.header.frame_id = 'map'
        pose_msg.pose = msg.pose.pose
        self._pose_pub.publish(pose_msg)

        slam_odom = Odometry()
        slam_odom.header = pose_msg.header
        slam_odom.child_frame_id = 'base_link'
        slam_odom.pose = msg.pose
        slam_odom.twist = msg.twist
        self._slam_odom_pub.publish(slam_odom)

    def _cones_callback(self, msg: PoseArray) -> None:
        if self._latest_odom is None:
            return
        p = self._latest_odom.pose.pose
        vx, vy = p.position.x, p.position.y
        yaw = _yaw_from_quaternion(p.orientation)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        thr = float(self.get_parameter('association_distance_m').value)
        max_lm = int(self.get_parameter('max_landmarks').value)

        for cone in msg.poses:
            lx, ly = cone.position.x, cone.position.y
            gx = vx + lx * cos_y - ly * sin_y
            gy = vy + lx * sin_y + ly * cos_y

            best, best_d = None, thr
            for lm in self._landmarks:
                d = math.hypot(gx - lm[0], gy - lm[1])
                if d < best_d:
                    best, best_d = lm, d
            if best is not None:
                n = best[3]
                best[0] = (best[0] * n + gx) / (n + 1)
                best[1] = (best[1] * n + gy) / (n + 1)
                best[2] = (best[2] * n + cone.position.z) / (n + 1)
                best[3] = n + 1
            elif len(self._landmarks) < max_lm:
                self._landmarks.append([gx, gy, cone.position.z, 1])

    def _publish_map(self) -> None:
        map_cones = PoseArray()
        map_cones.header.stamp = self.get_clock().now().to_msg()
        map_cones.header.frame_id = 'map'
        for x, y, z, _ in self._landmarks:
            pose = Pose()
            pose.position.x = x
            pose.position.y = y
            pose.position.z = z
            pose.orientation.w = 1.0
            map_cones.poses.append(pose)
        self._map_cones_pub.publish(map_cones)

        if self._update_count and self._update_count % 50 == 0:
            self.get_logger().info(f'SLAM map: {len(self._landmarks)} cones')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SlamNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
