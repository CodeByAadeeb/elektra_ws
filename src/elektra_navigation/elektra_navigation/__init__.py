import math

from geometry_msgs.msg import Quaternion, TransformStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster
from sensor_msgs.msg import JointState, LaserScan

WHEEL_RADIUS = 0.034      # 68.0 mm diameter -> 0.034 m radius
WHEEL_SEPARATION = 0.317  # 317 mm track width -> 0.317 m


def yaw_to_quaternion(yaw: float) -> Quaternion:
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw * 0.5)
    q.w = math.cos(yaw * 0.5)
    return q


class CmdVelPublisher(Node):

    def __init__(self):
        super().__init__('laptop_listener')

        self.servo_sub = self.create_subscription(
            JointState, '/servo_angle', self.servo_callback, 10
        )
        self.encoder_sub = self.create_subscription(
            JointState, '/encoders', self.encoder_callback, 10
        )

        self.joint_state_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan_synced', 10)

        # slam_toolbox silently drops its 2nd-4th scans ("initial stabilization", scan_ctr < 5).
        # Burn those 3 counter values with copies of scan #1, spaced out because slam_toolbox's
        # scan_queue_size is 1 (a burst would be dropped before it is ever counted).
        self.scans_seen = 0
        self.burn_left = 0
        self.burn_msg = None
        self.burn_timer = self.create_timer(0.3, self.burn_callback)

        # Cached joint names and latest positions
        self.servo_name = 'vl53l0x_joint'
        self.left_name = 'left_wheel_joint'
        self.right_name = 'right_wheel_joint'

        self.servo_pos = 0.0
        self.left_pos = 0.0
        self.right_pos = 0.0

        # Odometry state
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.last_vx = 0.0
        self.last_vyaw = 0.0

        self.prev_left_pos = None
        self.prev_right_pos = None
        self.prev_time = None

        # Publish initial odom -> base_link transform and odometry at (0.0, 0.0, 0.0)
        now = self.get_clock().now()
        self._publish_joint_states(now.to_msg())
        self._publish_odom_and_tf(now, vx=0.0, vyaw=0.0)

        # 30 Hz heartbeat so tf2 always has fresh transforms during stationary scans
        self.tf_timer = self.create_timer(0.033, self.tf_timer_callback)

    def _publish_joint_states(self, stamp_msg):
        joint_msg = JointState()
        joint_msg.header.stamp = stamp_msg
        joint_msg.name = [self.servo_name, self.left_name, self.right_name]
        joint_msg.position = [
            float(self.servo_pos),
            float(self.left_pos),
            float(self.right_pos),
        ]
        self.joint_state_pub.publish(joint_msg)

    def scan_callback(self, msg: LaserScan):
        msg.header.stamp = self.get_clock().now().to_msg()
        self.scan_pub.publish(msg)
        self.scans_seen += 1
        if self.scans_seen == 1:
            self.burn_msg = msg
            self.burn_left = 3

    def burn_callback(self):
        if self.burn_left <= 0 or self.burn_msg is None:
            return
        self.burn_msg.header.stamp = self.get_clock().now().to_msg()
        self.scan_pub.publish(self.burn_msg)
        self.burn_left -= 1

    def _publish_odom_and_tf(self, now, vx: float, vyaw: float):
        stamp_msg = now.to_msg()
        quat = yaw_to_quaternion(self.yaw)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp_msg
        tf_msg.header.frame_id = 'odom'
        tf_msg.child_frame_id = 'base_link'
        tf_msg.transform.translation.x = self.x
        tf_msg.transform.translation.y = self.y
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation = quat
        self.tf_broadcaster.sendTransform(tf_msg)

        odom_msg = Odometry()
        odom_msg.header.stamp = stamp_msg
        odom_msg.header.frame_id = 'odom'
        odom_msg.child_frame_id = 'base_link'
        odom_msg.pose.pose.position.x = self.x
        odom_msg.pose.pose.position.y = self.y
        odom_msg.pose.pose.position.z = 0.0
        odom_msg.pose.pose.orientation = quat
        odom_msg.twist.twist.linear.x = vx
        odom_msg.twist.twist.angular.z = vyaw
        self.odom_pub.publish(odom_msg)

    def tf_timer_callback(self):
        now = self.get_clock().now()
        self._publish_joint_states(now.to_msg())
        self._publish_odom_and_tf(now, vx=self.last_vx, vyaw=self.last_vyaw)

    def servo_callback(self, msg: JointState):
        if len(msg.name) < 1 or len(msg.position) < 1:
            return

        self.servo_name = msg.name[0]
        self.servo_pos = float(msg.position[0])

        now = self.get_clock().now()
        self._publish_joint_states(now.to_msg())

    def encoder_callback(self, msg: JointState):
        if len(msg.position) < 2:
            return

        self.left_name = msg.name[0] if len(msg.name) > 0 else 'left_wheel_joint'
        self.right_name = msg.name[1] if len(msg.name) > 1 else 'right_wheel_joint'
        left_pos = float(msg.position[0])
        right_pos = float(msg.position[1])

        now = self.get_clock().now()
        stamp_msg = now.to_msg()

        if self.prev_left_pos is None or self.prev_right_pos is None or self.prev_time is None:
            self.left_pos = left_pos
            self.right_pos = right_pos
            self.prev_left_pos = left_pos
            self.prev_right_pos = right_pos
            self.prev_time = now
            self._publish_joint_states(stamp_msg)
            self._publish_odom_and_tf(now, vx=0.0, vyaw=0.0)
            return

        dt = (now - self.prev_time).nanoseconds * 1e-9
        if dt <= 0.0:
            self.left_pos = left_pos
            self.right_pos = right_pos
            self._publish_joint_states(stamp_msg)
            self._publish_odom_and_tf(now, vx=0.0, vyaw=0.0)
            return

        d_left_rad = left_pos - self.prev_left_pos
        d_right_rad = right_pos - self.prev_right_pos

        self.left_pos = left_pos
        self.right_pos = right_pos
        self.prev_left_pos = left_pos
        self.prev_right_pos = right_pos
        self.prev_time = now

        # Differential-drive kinematics from wheel rotation deltas (radians)
        d_left = WHEEL_RADIUS * d_left_rad
        d_right = WHEEL_RADIUS * d_right_rad
        d_center = 0.5 * (d_left + d_right)
        d_yaw = (d_right - d_left) / WHEEL_SEPARATION

        yaw_mid = self.yaw + 0.5 * d_yaw
        self.x += d_center * math.cos(yaw_mid)
        self.y += d_center * math.sin(yaw_mid)
        self.yaw += d_yaw

        vx = d_center / dt
        vyaw = d_yaw / dt
        self.last_vx = vx
        self.last_vyaw = vyaw

        # Publish /joint_states, /odom, and odom -> base_link TF with the exact same stamp
        self._publish_joint_states(stamp_msg)
        self._publish_odom_and_tf(now, vx=vx, vyaw=vyaw)


def main(args=None):
    rclpy.init(args=args)
    node = CmdVelPublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()