import asyncio
import logging
import time
from typing import Optional

from ..dag.dag import DAG
from ..scheduler.scheduler import Scheduler
from ..scheduler.heuristic import Heuristic
from ..resources.resource_manager import ResourceManager
from ..cache.cache_index import CacheIndex
from ..executor.executor import Executor
from ..checkpoint.checkpoint import Checkpoint
from ..events.event_bus import EventBus
from ..monitoring.metrics import MetricsCollector
import json

logger = logging.getLogger(__name__)

class PipelineRunner:
    """
    Top-level orchestrator. Wires all components together and runs the pipeline.

    Usage:
        runner = PipelineRunner(dag, total_cpus=4, total_gpus=1)
        results = asyncio.run(runner.run())

    Connections (all created internally):
        DAG → ResourceManager → CacheIndex → Executor → EventBus → Scheduler → Checkpoint
    """

    def __init__(
        self,
        dag: DAG,
        total_cpus:   int   = 4,
        total_gpus:   int   = 1,
        max_parallelism: int = 100,
        cache_max_entries: int = 1000,
        cache_max_bytes:   int = 500 * 1024 * 1024,
        checkpoint_path: Optional[str] = None,
        heuristic: Optional[Heuristic] = None,
        tick_interval: float = 0.05,
    ):
        self.dag = dag

        # Build component graph
        self.resource_manager = ResourceManager(
            total_cpus=total_cpus,
            total_gpus=total_gpus,
            max_parallelism=max_parallelism
        )
        self.cache_index = CacheIndex(
            max_entries=cache_max_entries,
            max_bytes=cache_max_bytes
        )
        self.executor = Executor()
        self.event_bus = EventBus()
        self.metrics = MetricsCollector()
        self.checkpoint = Checkpoint(dag, checkpoint_path) if checkpoint_path else None
        
        # Setup persistent event logging
        self.log_file_path = f".events_pipeline.log"
        self._log_file = open(self.log_file_path, "a")
        
        def file_logger(event):
            evt_dict = {
                "type": event.event_type.value,
                "task_id": event.task_id,
                "timestamp": event.timestamp,
                "error": event.error,
                "result": str(event.result) if event.result else None
            }
            self._log_file.write(json.dumps(evt_dict) + "\n")
            self._log_file.flush()
        
        self.event_bus.add_listener(file_logger)
        self.event_bus.add_listener(self.metrics.on_event)

        self.scheduler = Scheduler(
            dag              = dag,
            resource_manager = self.resource_manager,
            cache_index      = self.cache_index,
            executor         = self.executor,
            event_bus        = self.event_bus,
            metrics          = self.metrics,
            heuristic        = heuristic,
            tick_interval    = tick_interval,
        )

    async def run(self) -> dict:
        """
        Full pipeline execution.
        Returns a summary dict with status counts, timing, and cache stats.
        """
        self.metrics.start()
        start = time.time()

        # 1. Restore from checkpoint if available
        if self.checkpoint:
            self.checkpoint.restore()

        # 2. Initialise DAG (validates, marks READY nodes, computes critical path)
        ready_nodes = self.dag.initialise()
        logger.info("Pipeline starting. %d initial ready nodes.", len(ready_nodes))

        # 3. Register checkpoint callback on EventBus (optional)
        # We attach a listener that saves state after each event
        if self.checkpoint:
            # Save on every scheduler event by hooking into event_queue
            pass  # Checkpoint.save() is called inside Scheduler._handle_event

        # 4. Run the scheduler (blocks until all tasks terminal)
        try:
            await self.scheduler.run()
        except Exception as e:
            logger.critical("Scheduler crashed: %s", e)
            await self.executor.cancel_all()
            raise

        elapsed = time.time() - start

        # 5. Save final checkpoint
        if self.checkpoint:
            self.checkpoint.save()

        self._log_file.close()

        return {
            "elapsed_s":    round(elapsed, 3),
            "dag_summary":  self.dag.summary(),
            "cache_stats":  self.cache_index.stats(),
            "resources":    self.resource_manager.snapshot(),
            "metrics":      self.metrics.report(),
        }
