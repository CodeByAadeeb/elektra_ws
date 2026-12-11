import math
import threading
import time
import urllib.request
import json

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from ultralytics import YOLO
from visualization_msgs.msg import Marker, MarkerArray


class WeedDetectorNode(Node):

    def __init__(self):
        super().__init__('weed_detector_node')

        # --- Parameters (tune these to your setup) ---
        self.declare_parameter('ip_webcam_base_url', 'http://10.64.86.172:8080')
        self.declare_parameter('model_path', '/home/codebyaadeeb/weed_models/best_openvino_model')
        self.declare_parameter('device', 'GPU')
        self.declare_parameter('conf_threshold', 0.45)
        self.declare_parameter('target_class_name', '')  # Leave empty to accept all classes in model
        self.declare_parameter('camera_frame', 'camera_link')
        self.declare_parameter('world_frame', 'odom')

        # Camera intrinsics (replace with your phone's calibrated values)
        self.declare_parameter('fx', 3297.0)
        self.declare_parameter('fy', 3297.0)
        self.declare_parameter('cx', 2040.0)
        self.declare_parameter('cy', 1536.0)

        # Assumed vertical height of camera above ground plane (meters) for ground projection
        self.declare_parameter('camera_height_m', 0.14)
        self.declare_parameter('process_fps', 5.0)
        self.declare_parameter('gps_poll_sec', 1.0)
        self.declare_parameter('min_marker_separation_m', 0.35)

        base_url = self.get_parameter('ip_webcam_base_url').value.rstrip('/')
        self.video_url = f'{base_url}/video'
        self.sensors_url = f'{base_url}/sensors.json?sense=gps'
        model_path = self.get_parameter('model_path').value
        self.device = str(self.get_parameter('device').value)
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.target_class = self.get_parameter('target_class_name').value.strip().lower()
        self.camera_frame = self.get_parameter('camera_frame').value
        self.world_frame = self.get_parameter('world_frame').value

        self.fx = float(self.get_parameter('fx').value)
        self.fy = float(self.get_parameter('fy').value)
        self.cx = float(self.get_parameter('cx').value)
        self.cy = float(self.get_parameter('cy').value)
        self.camera_height = float(self.get_parameter('camera_height_m').value)
        self.min_sep = float(self.get_parameter('min_marker_separation_m').value)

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

        self.cap = cv2.VideoCapture(self.video_url)
        if not self.cap.isOpened():
            self.get_logger().warn(f'Could not initially open stream: {self.video_url}')

        self.gps_lock = threading.Lock()
        self.latest_gps = None  # Tuple of (lat, lon) or None

        self.marker_array = MarkerArray()
        self.next_marker_id = 1
        self.placed_points_xy = []  # Avoid spamming duplicate markers on the same weed

        period = 1.0 / max(1.0, float(self.get_parameter('process_fps').value))
        self.vision_timer = self.create_timer(period, self.vision_callback)

        gps_period = max(0.2, float(self.get_parameter('gps_poll_sec').value))
        self.gps_timer = self.create_timer(gps_period, self.trigger_gps_poll)

    def trigger_gps_poll(self):
        threading.Thread(target=self._poll_ip_webcam_gps, daemon=True).start()

    def _poll_ip_webcam_gps(self):
        try:
            with urllib.request.urlopen(self.sensors_url, timeout=0.6) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            gps_entry = data.get('gps')
            if isinstance(gps_entry, dict):
                samples = gps_entry.get('data', [])
                if samples:
                    latest_vals = samples[-1][1]
                    if isinstance(latest_vals, list) and len(latest_vals) >= 2:
                        lat = float(latest_vals[0])
                        lon = float(latest_vals[1])
                        if not (math.isnan(lat) or math.isnan(lon)):
                            with self.gps_lock:
                                self.latest_gps = (lat, lon)
        except Exception:
            # Keep previous valid GPS fix or None if GPS is unavailable indoors
            pass

    def _pixel_to_ground_camera_point(self, u: float, v: float):
        """
        Projects pixel (u, v) onto a rough ground plane below the camera.
        Assumes standard optical frame: +X right, +Y down, +Z forward.
        """
        if self.fy <= 1e-6:
            return None
        # Ray direction in camera optical coordinates
        x_dir = (u - self.cx) / self.fx
        y_dir = (v - self.cy) / self.fy
        z_dir = 1.0

        # For a downward-tilted or level camera at height H above ground,
        # approximate forward distance Z from vertical ray offset if y_dir > 0.05
        if y_dir > 0.05:
            z_dist = self.camera_height / y_dir
        else:
            z_dist = max(0.3, self.camera_height * 1.5)

        # Clamp to sensible range for hackathon demo
        z_dist = min(max(z_dist, 0.25), 2.5)
        scale = z_dist / z_dir
        return (x_dir * scale, y_dir * scale, z_dist)

    def _transform_to_world(self, cam_xyz, stamp):
        pt = PointStamped()
        pt.header.stamp = stamp
        pt.header.frame_id = self.camera_frame
        pt.point.x = float(cam_xyz[0])
        pt.point.y = float(cam_xyz[1])
        pt.point.z = float(cam_xyz[2])

        try:
            transform = self.tf_buffer.lookup_transform(
                self.world_frame,
                self.camera_frame,
                Time(),
                timeout=Duration(seconds=0.15),
            )
            world_pt = do_transform_point(pt, transform)
            return (world_pt.point.x, world_pt.point.y, world_pt.point.z)
        except TransformException as ex:
            self.get_logger().debug(f'TF lookup skipped ({self.camera_frame} -> {self.world_frame}): {ex}')
            return None

    def _is_too_close_to_existing(self, x: float, y: float) -> bool:
        for px, py in self.placed_points_xy:
            if math.hypot(x - px, y - py) < self.min_sep:
                return True
        return False

    def _append_weed_markers(self, wx: float, wy: float, wz: float, label: str, gps_tuple, stamp):
        if self._is_too_close_to_existing(wx, wy):
            return

        self.placed_points_xy.append((wx, wy))
        if gps_tuple is not None:
            geo_str = f'{gps_tuple[0]:.6f}, {gps_tuple[1]:.6f}'
        else:
            geo_str = 'GPS: N/A'

        zero_stamp = rclpy.time.Time().to_msg()

        # 1. Red sphere marker at detected position
        sphere = Marker()
        sphere.header.frame_id = self.world_frame
        sphere.header.stamp = zero_stamp
        sphere.ns = 'weed_points'
        sphere.id = self.next_marker_id
        self.next_marker_id += 1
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

        # 2. Text marker showing class + geotag above the red sphere
        text_marker = Marker()
        text_marker.header.frame_id = self.world_frame
        text_marker.header.stamp = zero_stamp
        text_marker.ns = 'weed_geotags'
        text_marker.id = self.next_marker_id
        self.next_marker_id += 1
        text_marker.type = Marker.TEXT_VIEW_FACING
        text_marker.action = Marker.ADD
        text_marker.pose.position.x = float(wx)
        text_marker.pose.position.y = float(wy)
        text_marker.pose.position.z = float(wz) + 0.14
        text_marker.pose.orientation.w = 1.0
        text_marker.scale.z = 0.03
        text_marker.color.r = 1.0
        text_marker.color.g = 1.0
        text_marker.color.b = 1.0
        text_marker.color.a = 1.0
        text_marker.text = f'{label} [{geo_str}]'

        self.marker_array.markers.append(sphere)
        self.marker_array.markers.append(text_marker)
        self.marker_pub.publish(self.marker_array)

    def vision_callback(self):
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.video_url)
            if not self.cap.isOpened():
                return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.get_logger().warn('Failed to read frame from IP Webcam stream.')
            return

        stamp = self.get_clock().now().to_msg()

        # Publish raw camera frame
        raw_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        raw_msg.header.stamp = stamp
        raw_msg.header.frame_id = self.camera_frame
        self.raw_pub.publish(raw_msg)

        with self.gps_lock:
            gps_snapshot = self.latest_gps

        # Run YOLO inference
        # Run YOLO inference
        t0 = time.perf_counter()
        results = self.model(frame, conf=self.conf_threshold, device=self.device, verbose=False)
        #self.get_logger().info(f'Infer ({self.device}): {(time.perf_counter() - t0)*1000:.1f} ms')
        annotated = frame.copy()
        marker_added = False

        for r in results:
            if r.boxes is None:
                continue
            names = r.names or {}
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                cls_name = str(names.get(cls_id, cls_id))
                conf = float(box.conf[0].item())

                if self.target_class and self.target_class not in cls_name.lower():
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                u_center = 0.5 * (x1 + x2)
                v_bottom = y2  # Bottom of bounding box sits closer to ground contact

                # Draw red box and geotag text on annotated frame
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

                cam_xyz = self._pixel_to_ground_camera_point(u_center, v_bottom)
                if cam_xyz is not None:
                    world_xyz = self._transform_to_world(cam_xyz, stamp)
                    if world_xyz is not None:
                        before_count = len(self.marker_array.markers)
                        self._append_weed_markers(
                            world_xyz[0], world_xyz[1], world_xyz[2],
                            cls_name, gps_snapshot, stamp,
                        )
                        if len(self.marker_array.markers) > before_count:
                            marker_added = True

        if marker_added:
            self.marker_pub.publish(self.marker_array)

        annot_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        annot_msg.header.stamp = stamp
        annot_msg.header.frame_id = self.camera_frame
        self.annot_pub.publish(annot_msg)

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = WeedDetectorNode()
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