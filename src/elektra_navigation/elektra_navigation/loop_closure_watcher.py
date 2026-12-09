#!/usr/bin/env python3
"""
Shows, in plain words, what slam_toolbox's pose graph is doing.

1) CORRECTION detector. Adding a scan only places the NEW node; old nodes stay put.
   Old nodes only move when the optimizer runs, and in Karto the optimizer is called from
   one place: after a loop is closed. So "old nodes moved" == "a correction was applied".

2) LOOP-CANDIDATE check. Before slam_toolbox can even try to close a loop it must find a
   "candidate chain": >= loop_match_minimum_chain_size consecutive older scans that are
   within loop_search_maximum_distance of the newest scan but NOT already graph-connected to
   it inside that radius. This mirrors Karto's FindPossibleLoopClosure/FindNearLinkedScans so
   you can see WHY no loop is attempted. Set the two parameters below to your yaml values.
   (Set use_scan_barycenter: false in the yaml so Karto measures from the robot position,
    which is what the markers show; otherwise this check is approximate.)

Run:  ros2 run <pkg> loop_closure_watcher --ros-args -p loop_radius:=1.0 -p min_chain:=3
"""
import math
from collections import defaultdict, deque

MOVE_TOL_M = 0.005   # < 5 mm is float noise, not a correction


def diff_graph(prev, curr, tol=MOVE_TOL_M):
    """prev/curr: {node_key: (x, y)}. Returns (new_nodes, moved_nodes, max_shift_m)."""
    new_nodes = [k for k in curr if k not in prev]
    shifts = {k: math.hypot(curr[k][0] - prev[k][0], curr[k][1] - prev[k][1])
              for k in curr if k in prev}
    moved = [k for k, d in shifts.items() if d > tol]
    return new_nodes, moved, (max(shifts.values()) if shifts else 0.0)


def loop_candidates(positions, edges, current_id, radius, min_chain):
    """positions {id: (x, y)}; edges iterable of (id_a, id_b).
    Returns (chains, n_within_radius, n_graph_connected_within_radius)."""
    cx, cy = positions[current_id]
    r2 = radius * radius + 1e-9

    def d2(i):
        x, y = positions[i]
        return (x - cx) ** 2 + (y - cy) ** 2

    adj = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)

    near = {current_id}                       # BFS that only expands through scans inside the radius
    queue = deque([current_id])
    while queue:
        v = queue.popleft()
        for w in adj[v]:
            if w not in near and w in positions and d2(w) <= r2:
                near.add(w)
                queue.append(w)

    chains, chain = [], []
    for i in sorted(positions):
        if d2(i) <= r2:
            if i in near:
                chain.clear()
            else:
                chain.append(i)
        else:                                  # a scan beyond the radius ends the current chain
            if len(chain) >= min_chain:
                chains.append(list(chain))
            chain.clear()
    n_within = sum(1 for i in positions if i != current_id and d2(i) <= r2)
    return chains, n_within, len(near) - 1


def describe(new_nodes, moved, max_shift, n_total, d_edges, loop_info=None):
    if moved:
        return (f"*** CORRECTION APPLIED: {len(moved)} of {n_total} existing nodes moved "
                f"(max {max_shift * 100:.1f} cm). A loop was closed and the graph was optimized.")
    if not new_nodes:
        return None
    text = f"scan added (+{len(new_nodes)} node, +{d_edges} edges) - no correction. nodes={n_total}"
    if loop_info is not None:
        chains, n_within, n_linked, radius, min_chain = loop_info
        if chains:
            best = max(chains, key=len)
            text += (f"\n    LOOP CHECK (R={radius:g} m): CANDIDATE chain of {len(best)} scans "
                     f"(ids {best[0]}..{best[-1]}) -> slam_toolbox WILL try to match it. "
                     f"If no correction follows, its match scores are being rejected.")
        else:
            text += (f"\n    LOOP CHECK (R={radius:g} m): no candidate. {n_within} older scans are within "
                     f"R, {n_linked} of them already graph-connected to the newest scan "
                     f"(need a chain of >= {min_chain} that is NOT connected inside R).")
    return text


def main():
    import rclpy
    from rclpy.node import Node
    from visualization_msgs.msg import Marker, MarkerArray

    class Watcher(Node):
        def __init__(self):
            super().__init__('loop_closure_watcher')
            self.declare_parameter('loop_radius', 1.0)   # = loop_search_maximum_distance in your yaml
            self.declare_parameter('min_chain', 3)       # = loop_match_minimum_chain_size
            self.prev = {}
            self.prev_edges = 0
            self.seen_msgs = 0
            self.create_subscription(MarkerArray, '/slam_toolbox/graph_visualization', self.cb, 10)
            self.get_logger().info('Watching /slam_toolbox/graph_visualization ...')

        def cb(self, msg):
            self.seen_msgs += 1
            curr, ids, edge_pts, n_edges = {}, {}, [], 0
            for m in msg.markers:
                if m.type == Marker.SPHERE:                       # graph nodes
                    curr[(m.ns, m.id)] = (m.pose.position.x, m.pose.position.y)
                    ids[int(m.id)] = (m.pose.position.x, m.pose.position.y)
                elif m.type == Marker.LINE_LIST:                  # edges (there are TWO such markers: sum them)
                    n_edges += len(m.points) // 2
                    edge_pts.extend(m.points)
            if not curr:
                if self.seen_msgs % 10 == 1:
                    self.get_logger().warn('MarkerArray has no SPHERE nodes yet')
                return

            new_nodes, moved, max_shift = diff_graph(self.prev, curr)

            loop_info = None
            if new_nodes and len(ids) > 1:
                key = lambda p: (round(p[0], 4), round(p[1], 4))
                pos2id = {key(p): i for i, p in ids.items()}
                edges = []
                for k in range(0, len(edge_pts) - 1, 2):
                    a = pos2id.get(key((edge_pts[k].x, edge_pts[k].y)))
                    b = pos2id.get(key((edge_pts[k + 1].x, edge_pts[k + 1].y)))
                    if a is not None and b is not None and a != b:
                        edges.append((a, b))
                R = float(self.get_parameter('loop_radius').value)
                mc = int(self.get_parameter('min_chain').value)
                chains, n_within, n_linked = loop_candidates(ids, edges, max(ids), R, mc)
                loop_info = (chains, n_within, n_linked, R, mc)

            text = describe(new_nodes, moved, max_shift, len(curr), n_edges - self.prev_edges, loop_info)
            if text:
                self.get_logger().info(text)
            self.prev, self.prev_edges = curr, n_edges

    rclpy.init()
    node = Watcher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():            # launch's Ctrl-C may already have shut rclpy down
            rclpy.shutdown()


if __name__ == '__main__':
    main()