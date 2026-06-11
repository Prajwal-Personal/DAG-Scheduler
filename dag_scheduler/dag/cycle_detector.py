from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .dag import DAG

class CycleDetector:
    """
    DFS-based cycle detection.
    Two uses:
      1. has_cycle()            — full check on entire graph (call at initialise)
      2. would_create_cycle()   — incremental check before adding a new edge
    """

    def __init__(self, dag: "DAG"):
        self._dag = dag

    def has_cycle(self) -> bool:
        visited = set()
        rec_stack = set()

        def dfs(node_id: str) -> bool:
            visited.add(node_id)
            rec_stack.add(node_id)
            for child in self._dag.nodes[node_id].downstream:
                if child not in visited:
                    if dfs(child):
                        return True
                elif child in rec_stack:
                    return True
            rec_stack.discard(node_id)
            return False

        return any(
            dfs(nid) for nid in self._dag.nodes if nid not in visited
        )

    def would_create_cycle(self, parent_id: str, child_id: str) -> bool:
        """
        Check if adding edge parent→child creates a cycle.
        Equivalent to: is parent reachable from child?
        If yes, adding the edge would close a loop.
        O(V + E) worst case.
        """
        # BFS/DFS from child_id — can we reach parent_id?
        visited = set()
        stack = [child_id]
        while stack:
            current = stack.pop()
            if current == parent_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            stack.extend(self._dag.nodes[current].downstream)
        return False
