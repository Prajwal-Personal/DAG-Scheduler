import json
import logging
import os
from ..dag.dag import DAG
from ..models.enums import TaskStatus

logger = logging.getLogger(__name__)

class Checkpoint:
    """
    Serialises and restores DAG node states to/from a JSON file.

    What is saved:
      - node.id, node.status, node.retry_count, node.error,
        node.started_at, node.finished_at

    What is NOT saved (recomputed on restore):
      - Graph structure (assumed static; rebuilt from pipeline definition)
      - in_degree (recomputed by DAG.initialise())
      - critical_path_distance (recomputed)

    Recovery behaviour:
      - DONE / SKIPPED nodes: in_degree is propagated as if they just completed
        so their children can proceed. Their fn is NOT re-executed.
      - RUNNING / RETRYING nodes: reset to PENDING (re-execute on next run)
      - FAILED nodes: kept as FAILED (user must fix and re-run or reset manually)
      - PENDING / READY nodes: unchanged

    Connections:
      - PipelineRunner creates Checkpoint and calls restore() before initialise()
      - Scheduler calls save() after each handle_event() (optional, configurable)
    """

    def __init__(self, dag: DAG, path: str):
        self.dag  = dag
        self.path = path

    def save(self) -> None:
        state = {node_id: node.to_dict() for node_id, node in self.dag.nodes.items()}
        try:
            with open(self.path, "w") as f:
                json.dump(state, f, indent=2)
            logger.debug("Checkpoint saved to %s", self.path)
        except OSError as e:
            logger.error("Failed to save checkpoint: %s", e)

    def restore(self) -> None:
        if not os.path.exists(self.path):
            logger.info("No checkpoint found at %s — starting fresh", self.path)
            return
        with open(self.path) as f:
            state = json.load(f)

        for node_id, data in state.items():
            if node_id not in self.dag.nodes:
                continue
            node = self.dag.nodes[node_id]
            status = TaskStatus(data["status"])

            # Nodes that were mid-flight: reset to PENDING so they re-run
            if status in (TaskStatus.RUNNING, TaskStatus.RETRYING):
                node.status = TaskStatus.PENDING
            else:
                node.status      = status
                node.retry_count = data.get("retry_count", 0)
                node.error       = data.get("error")
                node.started_at  = data.get("started_at")
                node.finished_at = data.get("finished_at")

        logger.info("Checkpoint restored from %s", self.path)

    def clear(self) -> None:
        if os.path.exists(self.path):
            os.remove(self.path)
            logger.info("Checkpoint cleared")
