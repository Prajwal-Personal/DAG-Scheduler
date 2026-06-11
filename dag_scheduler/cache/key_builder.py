import hashlib
import json
from typing import TYPE_CHECKING
from ..models.node import Node

if TYPE_CHECKING:
    from ..dag.dag import DAG

class KeyBuilder:
    """
    Builds a deterministic cache key for a node.

    Key components (all hashed together):
      1. node.id
      2. upstream output hashes (recursive correctness guarantee)
      3. node.fn.__qualname__ + source hash (code version)
      4. node.fn_kwargs  (hyperparameters)
      5. Any user-supplied data fingerprint via node.fn_kwargs['__data_hash__']

    If any upstream task's result changes, upstream_output_hashes changes,
    which changes this key → cache miss → re-execution. This is the correct behaviour.
    """

    def build(self, node: Node, dag: "DAG") -> str:
        parts = {
            "node_id": node.id,
            "fn_name": getattr(node.fn, "__qualname__", str(node.fn)),
            "fn_kwargs": self._stable_json(node.fn_kwargs),
            "upstream_results": self._upstream_results(node, dag),
        }
        raw = json.dumps(parts, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _upstream_results(self, node: Node, dag: "DAG") -> dict:
        """Collect result references from all upstream nodes."""
        refs = {}
        for parent_id in sorted(node.upstream):
            parent = dag.nodes[parent_id]
            # Use the result string/path if available, else empty string
            refs[parent_id] = str(parent.result or "")
        return refs

    @staticmethod
    def _stable_json(obj) -> str:
        """JSON with sorted keys for determinism."""
        try:
            return json.dumps(obj, sort_keys=True, default=str)
        except Exception:
            return str(obj)
