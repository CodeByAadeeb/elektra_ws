#!/usr/bin/env python3
"""
Tells you, in plain words, what slam_toolbox's pose graph is doing.

Why this works: when a normal scan is added, only the NEW node is placed; every older
node stays exactly where it was. Old nodes only move when the optimizer runs, and in
Karto the optimizer (CorrectPoses) is called from one place: after a loop is closed.
So "old nodes moved" == "a correction was applied".

Run (ROS sourced, slam_toolbox running):  python3 loop_closure_watcher.py
"""
import math

MOVE_TOL_M = 0.005   # < 5 mm is float noise, not a correction


def diff_graph(prev, curr, tol=MOVE_TOL_M):
    """prev/curr: {node_key: (x, y)}. Returns (new_nodes, moved_nodes, max_shift_m)."""
    new_nodes = [k for k in curr if k not in prev]
    shifts = {k: math.hypot(curr[k][0] - prev[k][0], curr[k][1] - prev[k][1])
              for k in curr if k in prev}
    moved = [k for k, d in shifts.items() if d > tol]
    return new_nodes, moved, (max(shifts.values()) if shifts else 0.0)


def describe(new_nodes, moved, max_shift, n_total, d_edges):
    if moved:
        return (f"*** CORRECTION APPLIED: {len(moved)} of {n_total} existing nodes moved "
                f"(max {max_shift * 100:.1f} cm). A loop was closed and the graph was optimized.")
    if new_nodes:
        return (f"scan added (+{len(new_nodes)} node, +{d_edges} edges) - no correction. "
                f"nodes={n_total}")
    return None


def main():
    import rclpy
    from rclpy.node import Node
    from visualization_msgs.msg import Marker, MarkerArray

    class Watcher(Node):
        def __init__(self):
            super().__init__('loop_closure_watcher')
            self.prev = {}
            self.prev_edges = 0
            self.seen_msgs = 0
            self.create_subscription(MarkerArray, '/slam_toolbox/graph_visualization', self.cb, 10)
            self.get_logger().info('Watching /slam_toolbox/graph_visualization ...')

        def cb(self, msg):
            self.seen_msgs += 1
            curr, edges = {}, 0
            for m in msg.markers:
                if m.type == Marker.SPHERE:                      # graph nodes
                    curr[(m.ns, m.id)] = (m.pose.position.x, m.pose.position.y)
                elif m.type == Marker.LINE_LIST:                 # all edges, one marker
                    edges = len(m.points) // 2
            if not curr:
                if self.seen_msgs % 10 == 1:
                    self.get_logger().warn('MarkerArray has no SPHERE nodes yet')
                return
            new_nodes, moved, max_shift = diff_graph(self.prev, curr)
            text = describe(new_nodes, moved, max_shift, len(curr), edges - self.prev_edges)
            if text:
                self.get_logger().info(text)
            self.prev, self.prev_edges = curr, edges

    rclpy.init()
    node = Watcher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()