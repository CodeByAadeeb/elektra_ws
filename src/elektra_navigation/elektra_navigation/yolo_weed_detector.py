import math
import os
import socket
import threading
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from ultralytics import YOLO
from visualization_msgs.msg import Marker, MarkerArray
from sensor_msgs.msg import Image, JointState
from datetime import datetime
import json


def _nmea_latlon_to_deg(raw_val: str, hemisphere: str):
    """Convert NMEA ddmm.mmmm (lat) or dddmm.mmmm (lon) to signed decimal degrees."""
    if not raw_val or hemisphere not in ('N', 'S', 'E', 'W'):
        return None
    try:
        deg_len = 2 if hemisphere in ('N', 'S') else 3
        degrees = float(raw_val[:deg_len])
        minutes = float(raw_val[deg_len:])
        decimal = degrees + (minutes / 60.0)
        return -decimal if hemisphere in ('S', 'W') else decimal
    except ValueError:
        return None


class WeedDetectorNode(Node):

    def __init__(self):
        super().__init__('weed_detector_node')

        # --- Parameters (tune these to your setup) ---
        self.declare_parameter('ip_webcam_base_url', 'http://10.64.86.172:8080')
        self.declare_parameter('model_path', '/home/codebyaadeeb/weed_models/best_openvino_model')
        self.declare_parameter('device', 'cpu')
        self.declare_parameter('conf_threshold', 0.45)
        self.declare_parameter('target_class_name', '')  # Leave empty to accept all classes in model
        self.declare_parameter('camera_frame', 'camera_link')
        self.declare_parameter('world_frame', 'odom')
        self.declare_parameter('robot_base_frame', 'base_link')
        self.declare_parameter('marker_z_offset_m', 0.25)
        self.declare_parameter('encoder_topic', '/encoders')
        self.declare_parameter('stationary_hold_sec', 0.8)
        self.declare_parameter('wheel_vel_threshold', 0.08)
        self.declare_parameter('encoder_epsilon', 1e-3)
        # /encoders silent for longer than this => treat robot as MOVING/unknown
        self.declare_parameter('encoder_timeout_sec', 0.5)
        # Phone->Wi-Fi->laptop delay. A frame only counts if it was captured after the stop began.
        self.declare_parameter('camera_latency_sec', 0.4)

        # Share GPS (NMEA over TCP from phone hotspot)
        self.declare_parameter('gps_host', '10.64.86.172')
        self.declare_parameter('gps_port', 10110)
        self.declare_parameter('gps_reconnect_sec', 1.5)

        # Evidence snapshots per added marker
        self.declare_parameter('save_snapshots', True)
        self.declare_parameter('snapshot_dir', '/tmp/weed_snapshots')
        

        # Camera intrinsics (replace with your phone's calibrated values)
        self.declare_parameter('fx', 3297.0)
        self.declare_parameter('fy', 3297.0)
        self.declare_parameter('cx', 2040.0)
        self.declare_parameter('cy', 1536.0)

        # Assumed vertical height of camera above ground plane (meters) for ground projection
        self.declare_parameter('camera_height_m', 0.14)
        self.declare_parameter('process_fps', 5.0)
        self.declare_parameter('min_marker_separation_m', 0.35)

        base_url = str(self.get_parameter('ip_webcam_base_url').value).rstrip('/')
        self.video_url = f'{base_url}/video'
        model_path = str(self.get_parameter('model_path').value)
        self.device = str(self.get_parameter('device').value)
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.target_class = str(self.get_parameter('target_class_name').value).strip().lower()
        self.camera_frame = str(self.get_parameter('camera_frame').value)
        self.world_frame = str(self.get_parameter('world_frame').value)

        self.gps_host = str(self.get_parameter('gps_host').value).strip()
        self.gps_port = int(self.get_parameter('gps_port').value)
        self.gps_reconnect_sec = max(0.5, float(self.get_parameter('gps_reconnect_sec').value))

        self.save_snapshots = bool(self.get_parameter('save_snapshots').value)
        base_snapshot_dir = str(self.get_parameter('snapshot_dir').value)
        run_stamp = datetime.now().strftime('run_%Y%m%d_%H%M%S')
        self.snapshot_dir = os.path.join(base_snapshot_dir, run_stamp)
        if self.save_snapshots:
            os.makedirs(self.snapshot_dir, exist_ok=True)
            self.get_logger().info(f'Saving marker frames to: {self.snapshot_dir}')

        self.fx = float(self.get_parameter('fx').value)
        self.fy = float(self.get_parameter('fy').value)
        self.cx = float(self.get_parameter('cx').value)
        self.cy = float(self.get_parameter('cy').value)
        self.camera_height = float(self.get_parameter('camera_height_m').value)
        self.min_sep = float(self.get_parameter('min_marker_separation_m').value)
        self.robot_base_frame = str(self.get_parameter('robot_base_frame').value)
        self.marker_z_offset = float(self.get_parameter('marker_z_offset_m').value)
        self.encoder_topic = str(self.get_parameter('encoder_topic').value)
        self.stationary_hold_sec = float(self.get_parameter('stationary_hold_sec').value)
        self.encoder_epsilon = float(self.get_parameter('encoder_epsilon').value)
        self.wheel_vel_threshold = float(self.get_parameter('wheel_vel_threshold').value)
        self.encoder_timeout_sec = float(self.get_parameter('encoder_timeout_sec').value)
        self.camera_latency_sec = float(self.get_parameter('camera_latency_sec').value)

        # --- Publishers & TF2 ---
        self.raw_pub = self.create_publisher(Image, '/camera/image_raw', 5)
        self.annot_pub = self.create_publisher(Image, '/weed/image_annotated', 5)
        self.marker_pub = self.create_publisher(MarkerArray, '/weed/markers', 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.bridge = CvBridge()

        # --- Model & State ---
        self.get_logger().info(f'Loading YOLO model from {model_path}...')
        self.model = YOLO(model_path)

        # Latest camera frame, filled by a background thread (see _capture_loop)
        self.frame_lock = threading.Lock()
        self._latest_frame = None
        self._latest_frame_t = 0.0      # time.monotonic() when the frame reached this node
        self._last_infer_frame_t = None

        self.gps_lock = threading.Lock()
        self.latest_gps = None  # Tuple of (lat, lon) or None
        self._stop_event = threading.Event()

        self.marker_array = MarkerArray()
        self.next_marker_id = 1
        self.next_weed_num = 1
        self.placed_points_xy = []  # Avoid spamming duplicate markers on the same weed

        # --- Motion state (all guarded by encoder_lock) ---
        self.encoder_lock = threading.Lock()
        self.anchor_pos = None          # wheel positions when the current rest period began
        self.stationary_since = None    # monotonic time the current rest period began
        self.last_encoder_time = None   # monotonic time of last /encoders message
        self.motion_epoch = 0           # +1 on EVERY detected movement / encoder dropout

        # Separate callback groups so /encoders is processed while YOLO is running
        # (requires MultiThreadedExecutor in main()).
        self.enc_cb_group = MutuallyExclusiveCallbackGroup()
        self.vision_cb_group = MutuallyExclusiveCallbackGroup()

        self.encoder_sub = self.create_subscription(
            JointState,
            self.encoder_topic,
            self._encoder_callback,
            10,
            callback_group=self.enc_cb_group,
        )

        period = 1.0 / max(1.0, float(self.get_parameter('process_fps').value))
        self.vision_timer = self.create_timer(
            period, self.vision_callback, callback_group=self.vision_cb_group)

        self.gps_thread = threading.Thread(target=self._gps_tcp_loop, daemon=True)
        self.gps_thread.start()

        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()

    def _parse_nmea_sentence(self, line: str):
        line = line.strip()
        if not line.startswith('$'):
            return

        body = line.split('*', 1)[0]
        parts = body.split(',')
        talker_msg = parts[0]

        lat = None
        lon = None

        # $GPGGA or $GNGGA: [2]=lat, [3]=N/S, [4]=lon, [5]=E/W, [6]=fix_quality (0=invalid)
        if talker_msg.endswith('GGA') and len(parts) > 6:
            if parts[6].strip() and parts[6].strip() != '0':
                lat = _nmea_latlon_to_deg(parts[2].strip(), parts[3].strip())
                lon = _nmea_latlon_to_deg(parts[4].strip(), parts[5].strip())

        # $GPRMC or $GNRMC: [2]=status ('A'=active, 'V'=void), [3]=lat, [4]=N/S, [5]=lon, [6]=E/W
        elif talker_msg.endswith('RMC') and len(parts) > 6:
            if parts[2].strip() == 'A':
                lat = _nmea_latlon_to_deg(parts[3].strip(), parts[4].strip())
                lon = _nmea_latlon_to_deg(parts[5].strip(), parts[6].strip())

        if lat is not None and lon is not None:
            if not (math.isnan(lat) or math.isnan(lon)):
                with self.gps_lock:
                    self.latest_gps = (lat, lon)

    def _gps_tcp_loop(self):
        while rclpy.ok() and not self._stop_event.is_set():
            if not self.gps_host or self.gps_port <= 0:
                time.sleep(self.gps_reconnect_sec)
                continue
            try:
                with socket.create_connection((self.gps_host, self.gps_port), timeout=3.0) as sock:
                    sock.settimeout(2.5)
                    self.get_logger().info(f'Connected to Share GPS TCP at {self.gps_host}:{self.gps_port}')
                    buf = b''
                    while rclpy.ok() and not self._stop_event.is_set():
                        chunk = sock.recv(1024)
                        if not chunk:
                            self.get_logger().warn('Share GPS TCP stream closed; reconnecting...')
                            break
                        buf += chunk
                        while b'\n' in buf:
                            raw_line, buf = buf.split(b'\n', 1)
                            self._parse_nmea_sentence(raw_line.decode('ascii', errors='ignore'))
            except OSError as exc:
                self.get_logger().debug(f'Share GPS TCP ({self.gps_host}:{self.gps_port}) retry: {exc}')
                time.sleep(self.gps_reconnect_sec)

    def _pixel_to_ground_camera_point(self, u: float, v: float):
        """
        Projects pixel (u, v) onto a rough ground plane below the camera.
        Assumes standard optical frame: +X right, +Y down, +Z forward.
        """
        if self.fy <= 1e-6:
            return None
        x_dir = (u - self.cx) / self.fx
        y_dir = (v - self.cy) / self.fy
        z_dir = 1.0

        if y_dir > 0.05:
            z_dist = self.camera_height / y_dir
        else:
            z_dist = max(0.3, self.camera_height * 1.5)

        z_dist = min(max(z_dist, 0.25), 2.5)
        scale = z_dist / z_dir
        return (x_dir * scale, y_dir * scale, z_dist)

    def _transform_to_world(self, local_xyz, stamp):
        pt = PointStamped()
        pt.header.stamp = stamp
        pt.header.frame_id = self.robot_base_frame
        pt.point.x = float(local_xyz[0])
        pt.point.y = float(local_xyz[1])
        pt.point.z = float(local_xyz[2])

        try:
            transform = self.tf_buffer.lookup_transform(
                self.world_frame,
                self.robot_base_frame,
                Time(),
                timeout=Duration(seconds=0.15),
            )
            world_pt = do_transform_point(pt, transform)
            return (world_pt.point.x, world_pt.point.y, world_pt.point.z)
        except TransformException as ex:
            self.get_logger().debug(f'TF lookup skipped ({self.robot_base_frame} -> {self.world_frame}): {ex}')
            return None

    def _is_too_close_to_existing(self, x: float, y: float) -> bool:
        for px, py in self.placed_points_xy:
            if math.hypot(x - px, y - py) < self.min_sep:
                return True
        return False

    def _capture_loop(self):
        """Continuously drain the MJPEG stream so we always hold the NEWEST frame.
        (cap.read() inside a timer returns old buffered frames and can block the executor.)"""
        cap = None
        while rclpy.ok() and not self._stop_event.is_set():
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(self.video_url)
                if not cap.isOpened():
                    self.get_logger().warn(f'Could not open stream: {self.video_url}')
                    time.sleep(1.0)
                    continue
            ret, frame = cap.read()
            if not ret or frame is None:
                self.get_logger().warn('Failed to read frame from IP Webcam stream; reconnecting...')
                cap.release()
                cap = None
                time.sleep(0.5)
                continue
            with self.frame_lock:
                self._latest_frame = frame
                self._latest_frame_t = time.monotonic()
        if cap is not None:
            cap.release()

    def _encoder_callback(self, msg: JointState):
        target_joints = ('left_wheel_joint', 'right_wheel_joint')
        indices = []
        for jname in target_joints:
            if jname in msg.name:
                indices.append(msg.name.index(jname))

        if not indices and len(msg.position) >= 2:
            indices = [0, 1]
        if not indices:
            return

        pos_vals = tuple(float(msg.position[i]) for i in indices if i < len(msg.position))
        vel_vals = tuple(abs(float(msg.velocity[i])) for i in indices if i < len(msg.velocity))

        if len(pos_vals) != len(indices):
            return

        now = time.monotonic()
        with self.encoder_lock:
            moving = any(v > self.wheel_vel_threshold for v in vel_vals)

            # Encoder silent for too long => we cannot know what the wheels did: count as movement.
            if (self.last_encoder_time is not None
                    and (now - self.last_encoder_time) > self.encoder_timeout_sec):
                moving = True

            # Compare against the position where the rest period STARTED (not the previous
            # message), so slow creep below epsilon-per-message is still detected.
            if self.anchor_pos is None or len(self.anchor_pos) != len(pos_vals):
                moving = True
            elif any(abs(a - b) > self.encoder_epsilon for a, b in zip(pos_vals, self.anchor_pos)):
                moving = True

            self.last_encoder_time = now

            if moving:
                self.anchor_pos = pos_vals
                self.stationary_since = None   # timer restarts from zero
                self.motion_epoch += 1         # invalidates any in-flight inference
            elif self.stationary_since is None:
                self.stationary_since = now

    def _settle_state(self):
        """Return (settled, epoch, stationary_since) as one atomic snapshot."""
        now = time.monotonic()
        with self.encoder_lock:
            epoch = self.motion_epoch
            fresh = (self.last_encoder_time is not None
                     and (now - self.last_encoder_time) <= self.encoder_timeout_sec)
            if not fresh or self.stationary_since is None:
                return False, epoch, None
            settled = (now - self.stationary_since) >= self.stationary_hold_sec
            return settled, epoch, self.stationary_since

    def _still_settled(self, epoch: int) -> bool:
        """True only if the robot has been still for the full hold AND has not moved
        at all since `epoch` was captured."""
        settled, cur_epoch, _ = self._settle_state()
        return settled and cur_epoch == epoch

    def _save_marker_snapshot(
            self,
            annotated_frame,
            weed_num: int,
            label: str,
            geo_str: str,
            gps_tuple=None,
            world_xyz=None,
        ):
            if not self.save_snapshots or annotated_frame is None:
                return
            snap = annotated_frame.copy()
            header_text = f'ID #{weed_num} | {label} | {geo_str}'
            cv2.putText(
                snap,
                header_text,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            filename = f'weed_{weed_num}.jpg'
            out_path = os.path.join(self.snapshot_dir, filename)
            cv2.imwrite(out_path, snap)

            record = {
                'id': weed_num,
                'image': filename,
                'label': label,
                'lat': gps_tuple[0] if gps_tuple is not None else None,
                'lon': gps_tuple[1] if gps_tuple is not None else None,
                'odom_x': world_xyz[0] if world_xyz is not None else None,
                'odom_y': world_xyz[1] if world_xyz is not None else None,
                'odom_z': world_xyz[2] if world_xyz is not None else None,
            }
            log_path = os.path.join(self.snapshot_dir, 'detections.jsonl')
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record) + '\n')

    def _append_weed_markers(self, wx: float, wy: float, wz: float, label: str, gps_tuple, annotated_frame):
        if self._is_too_close_to_existing(wx, wy):
            return False

        self.placed_points_xy.append((wx, wy))
        if gps_tuple is not None:
            geo_str = f'{gps_tuple[0]:.6f},{gps_tuple[1]:.6f}'
        else:
            geo_str = 'GPS: N/A'

        marker_id = self.next_marker_id
        self.next_marker_id += 2
        weed_num = self.next_weed_num
        self.next_weed_num += 1
        zero_stamp = rclpy.time.Time().to_msg()

        # 1. Marker at detected position
        sphere = Marker()
        sphere.header.frame_id = self.world_frame
        sphere.header.stamp = zero_stamp
        sphere.ns = 'weed_points'
        sphere.id = marker_id
        sphere.type = Marker.CUBE
        sphere.action = Marker.ADD
        sphere.pose.position.x = float(wx)
        sphere.pose.position.y = float(wy)
        sphere.pose.position.z = float(wz)
        sphere.pose.orientation.w = 1.0
        sphere.scale.x = 0.08
        sphere.scale.y = 0.08
        sphere.scale.z = 0.08
        sphere.color.r = 1.0
        sphere.color.g = 0.0
        sphere.color.b = 0.0
        sphere.color.a = 0.95

        # 2. Text marker showing ID + class + geotag above the marker
        text_marker = Marker()
        text_marker.header.frame_id = self.world_frame
        text_marker.header.stamp = zero_stamp
        text_marker.ns = 'weed_geotags'
        text_marker.id = marker_id + 1
        text_marker.type = Marker.TEXT_VIEW_FACING
        text_marker.action = Marker.ADD
        text_marker.pose.position.x = float(wx)
        text_marker.pose.position.y = float(wy)
        text_marker.pose.position.z = float(wz) + 0.10
        text_marker.pose.orientation.w = 1.0
        text_marker.scale.z = 0.08
        text_marker.color.r = 1.0
        text_marker.color.g = 1.0
        text_marker.color.b = 1.0
        text_marker.color.a = 1.0
        text_marker.text = f'#{weed_num}:{label}\n{geo_str}'

        self.marker_array.markers.append(sphere)
        self.marker_array.markers.append(text_marker)
        self._save_marker_snapshot(annotated_frame, weed_num, label, geo_str, gps_tuple=gps_tuple, world_xyz=(wx, wy, wz),)
        return True

    def _publish_passthrough(self, frame, stamp):
        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = stamp
        msg.header.frame_id = self.camera_frame
        self.annot_pub.publish(msg)

    def vision_callback(self):
        with self.frame_lock:
            frame = self._latest_frame
            frame_t = self._latest_frame_t
        if frame is None:
            return

        stamp = self.get_clock().now().to_msg()

        # Publish raw camera frame
        raw_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        raw_msg.header.stamp = stamp
        raw_msg.header.frame_id = self.camera_frame
        self.raw_pub.publish(raw_msg)

        # ---- GATE 1: full hold time elapsed, and frame captured AFTER the stop began ----
        settled, epoch, since = self._settle_state()
        frame_after_stop = (since is not None
                            and (frame_t - self.camera_latency_sec) >= since)
        if not (settled and frame_after_stop):
            self._publish_passthrough(frame, stamp)   # driving: clean frame, no model, no markers
            return

        if frame_t == self._last_infer_frame_t:       # don't re-run on the same frame
            return
        self._last_infer_frame_t = frame_t

        with self.gps_lock:
            gps_snapshot = self.latest_gps

        # Run YOLO inference (slow on CPU; /encoders keeps being processed in another thread)
        results = self.model(frame, conf=self.conf_threshold, device=self.device, verbose=False)

        # ---- GATE 2: did the wheels move at all while the model was running? ----
        if not self._still_settled(epoch):
            self._publish_passthrough(frame, stamp)
            return

        detections = []
        for r in results:
            if r.boxes is None:
                continue
            names = r.names or {}
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                cls_name = str(names.get(cls_id, cls_id))
                if self.target_class and self.target_class not in cls_name.lower():
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append((x1, y1, x2, y2, cls_name, float(box.conf[0].item())))

        annotated = frame.copy()
        marker_added = False
        aborted = False

        for x1, y1, x2, y2, cls_name, conf in detections:
            # ---- GATE 3: re-check before drawing / each marker ----
            if not self._still_settled(epoch):
                aborted = True
                break

            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            gps_txt = (
                f'{gps_snapshot[0]:.5f},{gps_snapshot[1]:.5f}'
                if gps_snapshot is not None else 'NO GPS'
            )
            cv2.putText(
                annotated,
                f'{cls_name} {conf:.2f} | {gps_txt}',
                (int(x1), max(20, int(y1) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

            robot_xyz = self._transform_to_world((0.0, 0.0, 0.0), stamp)  # may block up to 0.15 s

            # ---- GATE 4: re-check right before committing the marker ----
            if not self._still_settled(epoch):
                aborted = True
                break

            if robot_xyz is not None:
                marker_z = robot_xyz[2] + self.marker_z_offset
                if self._append_weed_markers(
                    robot_xyz[0], robot_xyz[1], marker_z,
                    cls_name, gps_snapshot, annotated,
                ):
                    marker_added = True

        if marker_added:
            self.marker_pub.publish(self.marker_array)

        if aborted:
            self._publish_passthrough(frame, stamp)   # robot moved: show clean frame
        else:
            self._publish_passthrough(annotated, stamp)

    def destroy_node(self):
        self._stop_event.set()
        if self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = WeedDetectorNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()