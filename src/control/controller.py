"""Dummy pure-pursuit controller with planner selection.

Subscribes:
    /slam/odom                    (nav_msgs/Odometry)
    /system/mission               (std_msgs/String, transient-local)
    /planning/classical/path      (nav_msgs/Path)
    /planning/deeplearning/path   (nav_msgs/Path)
    /planning/skidpad/path        (nav_msgs/Path)
Publishes:
    /control/cmd_vel              (geometry_msgs/Twist)  linear.x = speed, angular.z = yaw rate
    /control/status               (std_msgs/String)

The active planner is chosen from the mission (overridable via parameters). The car is
commanded to stop if odometry or the active path is missing or older than its timeout.
"""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import String

MISSION_QOS = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
)
PLANNERS = ('classical', 'deeplearning', 'skidpad')


def _yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class ControlNode(Node):
    def __init__(self) -> None:
        super().__init__('control_node')
        self.declare_parameter('target_speed_mps', 5.0)
        self.declare_parameter('skidpad_speed_mps', 4.0)
        self.declare_parameter('lookahead_distance_m', 3.0)
        self.declare_parameter('max_yaw_rate_rps', 1.0)
        self.declare_parameter('control_rate_hz', 20.0)
        self.declare_parameter('path_timeout_s', 0.5)
        self.declare_parameter('odom_timeout_s', 0.2)
        # Mission -> planner mapping
        self.declare_parameter('trackdrive_planner', 'classical')
        self.declare_parameter('autocross_planner', 'deeplearning')
        self.declare_parameter('skidpad_planner', 'skidpad')

        self._mission: str | None = None
        self._latest_odom: Odometry | None = None
        self._odom_time: Time | None = None
        self._paths: dict[str, tuple[Path, Time] | None] = {p: None for p in PLANNERS}
        self._last_status = ''
        self._step_count = 0

        self._odom_sub = self.create_subscription(
            Odometry, '/slam/odom', self._odom_callback, 10)
        self._mission_sub = self.create_subscription(
            String, '/system/mission', self._mission_callback, MISSION_QOS)
        self._path_subs = [
            self.create_subscription(
                Path, f'/planning/{name}/path', self._make_path_cb(name), 10)
            for name in PLANNERS
        ]

        self._cmd_pub = self.create_publisher(Twist, '/control/cmd_vel', 10)
        self._status_pub = self.create_publisher(String, '/control/status', 10)

        rate_hz = max(float(self.get_parameter('control_rate_hz').value), 0.1)
        self.create_timer(1.0 / rate_hz, self._control_loop)
        self.get_logger().info(f'control_node started (rate={rate_hz:.1f} Hz)')

    def _odom_callback(self, msg: Odometry) -> None:
        self._latest_odom = msg
        self._odom_time = self.get_clock().now()

    def _mission_callback(self, msg: String) -> None:
        self._mission = msg.data.strip().lower()
        self.get_logger().info(f'Mission: {self._mission} -> planner {self._active_planner()}')

    def _make_path_cb(self, source: str):
        def _callback(msg: Path) -> None:
            self._paths[source] = (msg, self.get_clock().now())
        return _callback

    def _active_planner(self) -> str | None:
        if self._mission is None:
            return None
        try:
            name = str(self.get_parameter(f'{self._mission}_planner').value)
        except rclpy.exceptions.ParameterNotDeclaredException:
            return None
        return name if name in PLANNERS else None

    def _age(self, t: Time | None) -> float:
        return math.inf if t is None else (self.get_clock().now() - t).nanoseconds * 1e-9

    def _control_loop(self) -> None:
        self._step_count += 1
        cmd = Twist()
        planner = self._active_planner()
        entry = self._paths.get(planner) if planner else None

        if self._mission is None:
            status = 'idle:waiting_for_mission'
        elif planner is None:
            status = f'error:no_planner_for_mission_{self._mission}'
        elif self._age(self._odom_time) > float(self.get_parameter('odom_timeout_s').value):
            status = 'stop:odom_stale'
        elif entry is None or not entry[0].poses:
            status = f'idle:waiting_for_{planner}_path'
        elif self._age(entry[1]) > float(self.get_parameter('path_timeout_s').value):
            status = f'stop:{planner}_path_stale'
        else:
            path = entry[0]
            p = self._latest_odom.pose.pose
            vx, vy = p.position.x, p.position.y
            yaw = _yaw_from_quaternion(p.orientation)
            ld = float(self.get_parameter('lookahead_distance_m').value)

            target = path.poses[-1].pose.position
            for ps in path.poses:
                if math.hypot(ps.pose.position.x - vx, ps.pose.position.y - vy) >= ld:
                    target = ps.pose.position
                    break

            alpha = math.atan2(target.y - vy, target.x - vx) - yaw
            alpha = math.atan2(math.sin(alpha), math.cos(alpha))
            dist = max(math.hypot(target.x - vx, target.y - vy), 1e-3)
            curvature = 2.0 * math.sin(alpha) / dist       # pure pursuit

            speed_param = 'skidpad_speed_mps' if planner == 'skidpad' else 'target_speed_mps'
            v = float(self.get_parameter(speed_param).value)
            max_w = float(self.get_parameter('max_yaw_rate_rps').value)
            w = v * curvature
            if abs(w) > max_w:                              # slow down instead of saturating
                v *= max_w / abs(w)
                w = math.copysign(max_w, w)

            cmd.linear.x = v
            cmd.angular.z = w
            status = f'active:mission={self._mission},planner={planner},waypoints={len(path.poses)}'

        self._cmd_pub.publish(cmd)
        self._status_pub.publish(String(data=status))

        if status != self._last_status or self._step_count % 100 == 0:
            self.get_logger().info(
                f'Control [{status}] -> cmd_vel=(v={cmd.linear.x:.2f}, w={cmd.angular.z:.2f})')
            self._last_status = status


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ControlNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
