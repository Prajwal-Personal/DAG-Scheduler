import logging
from typing import Dict, List, Optional, Set
from ..models.node import Node
from ..models.enums import TaskStatus, ResourceType
from .cycle_detector import CycleDetector

logger = logging.getLogger(__name__)

class DAG:
    """
    Directed Acyclic Graph of tasks.

    Responsibilities:
      - Store nodes and edges (adjacency lists)
      - Maintain in_degree for each node
      - Provide add_node / add_edge / remove_node / remove_edge APIs
      - Compute critical path distances (used by Scheduler heuristic)
      - Propagate in_degree decrements when a task completes

    Does NOT schedule, execute, or cache — that is the Scheduler's job.
    """

    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self._detector = CycleDetector(self)

    # ── Graph Construction ─────────────────────────────────────

    def add_node(self, node: Node) -> None:
        if node.id in self.nodes:
            raise ValueError(f"Node '{node.id}' already exists")
        self.nodes[node.id] = node
        logger.debug("Added node %s", node.id)

    def add_edge(self, parent_id: str, child_id: str) -> None:
        """
        Add dependency: child_id depends on parent_id.
        ALWAYS call add_node for both first.
        Raises ValueError if adding this edge would create a cycle.
        """
        self._require(parent_id)
        self._require(child_id)
        if child_id in self.nodes[parent_id].downstream:
            return  # idempotent

        # Cycle check BEFORE mutating state
        if self._detector.would_create_cycle(parent_id, child_id):
            raise ValueError(
                f"Adding edge {parent_id}→{child_id} would create a cycle"
            )

        self.nodes[parent_id].downstream.add(child_id)
        self.nodes[child_id].upstream.add(parent_id)
        self.nodes[child_id].in_degree += 1
        logger.debug("Added edge %s → %s", parent_id, child_id)

    def remove_node(self, node_id: str) -> None:
        """Remove node and all its edges. Safe to call mid-run on PENDING nodes only."""
        node = self._require(node_id)
        if node.status not in (TaskStatus.PENDING, TaskStatus.READY):
            raise RuntimeError(f"Cannot remove node '{node_id}' with status {node.status}")

        for parent_id in list(node.upstream):
            self.nodes[parent_id].downstream.discard(node_id)
        for child_id in list(node.downstream):
            self.nodes[child_id].upstream.discard(node_id)
            self.nodes[child_id].in_degree -= 1

        del self.nodes[node_id]

    def remove_edge(self, parent_id: str, child_id: str) -> None:
        self._require(parent_id)
        self._require(child_id)
        self.nodes[parent_id].downstream.discard(child_id)
        self.nodes[child_id].upstream.discard(parent_id)
        self.nodes[child_id].in_degree = max(0, self.nodes[child_id].in_degree - 1)

    # ── In-degree propagation ─────────────────────────────────

    def on_task_complete(self, node_id: str) -> List[str]:
        """
        Called by Scheduler after a task finishes (DONE or SKIPPED).
        Decrements in_degree of all children.
        Returns list of child IDs that are now READY (in_degree == 0).
        """
        node = self._require(node_id)
        newly_ready: List[str] = []

        for child_id in node.downstream:
            child = self.nodes[child_id]
            child.in_degree -= 1
            if child.in_degree == 0 and child.status == TaskStatus.PENDING:
                child.status = TaskStatus.READY
                newly_ready.append(child_id)

        return newly_ready

    # ── Initialisation ────────────────────────────────────────

    def initialise(self) -> List[str]:
        """
        Call once before scheduling begins.
        - Validates no cycles exist
        - Marks nodes with in_degree == 0 as READY
        - Computes critical path distances
        Returns list of initially READY node IDs.
        """
        if self._detector.has_cycle():
            raise ValueError("DAG contains a cycle — fix dependencies before running")

        self.compute_critical_path()

        ready = []
        for node in self.nodes.values():
            if node.in_degree == 0:
                node.status = TaskStatus.READY
                ready.append(node.id)
        return ready

    # ── Critical Path ─────────────────────────────────────────

    def compute_critical_path(self) -> None:
        """
        Longest-path algorithm (dynamic programming on topological order).
        Sets node.critical_path_distance for every node.
        Nodes on the critical path get the highest distance value.
        This is used by the heuristic to prefer critical-path tasks.

        Algorithm:
          1. Topological sort (Kahn's BFS)
          2. For each node in topo order:
               dist[node] = max(dist[parent] + parent.cost_estimate) for all parents
          3. Assign back to node.critical_path_distance
        """
        topo_order = self._topological_sort()
        dist: Dict[str, float] = {nid: 0.0 for nid in self.nodes}

        for node_id in topo_order:
            node = self.nodes[node_id]
            for parent_id in node.upstream:
                candidate = dist[parent_id] + self.nodes[parent_id].cost_estimate
                if candidate > dist[node_id]:
                    dist[node_id] = candidate
            node.critical_path_distance = dist[node_id]

    def _topological_sort(self) -> List[str]:
        """Kahn's algorithm — O(V + E)."""
        from collections import deque
        in_deg = {nid: node.in_degree for nid, node in self.nodes.items()}
        queue = deque(nid for nid, d in in_deg.items() if d == 0)
        order = []
        while queue:
            nid = queue.popleft()
            order.append(nid)
            for child_id in self.nodes[nid].downstream:
                in_deg[child_id] -= 1
                if in_deg[child_id] == 0:
                    queue.append(child_id)
        return order

    # ── Helpers ───────────────────────────────────────────────

    def _require(self, node_id: str) -> Node:
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found in DAG")
        return self.nodes[node_id]

    def get_ready_nodes(self) -> List[str]:
        return [nid for nid, n in self.nodes.items() if n.status == TaskStatus.READY]

    def is_complete(self) -> bool:
        return all(
            n.status in (TaskStatus.DONE, TaskStatus.SKIPPED, TaskStatus.FAILED)
            for n in self.nodes.values()
        )

    def summary(self) -> dict:
        counts = {}
        for n in self.nodes.values():
            counts[n.status.value] = counts.get(n.status.value, 0) + 1
        return counts
