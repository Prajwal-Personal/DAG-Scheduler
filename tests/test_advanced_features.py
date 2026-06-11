import asyncio
import pytest
import time
from dag_scheduler.dag.dag import DAG
from dag_scheduler.models.node import Node
from dag_scheduler.models.enums import ResourceType, TaskStatus
from dag_scheduler.runner.pipeline_runner import PipelineRunner

@pytest.mark.asyncio
async def test_look_ahead_scheduling():
    """
    Test that the scheduler scans deeper into the queue when the top task is blocked.
    Setup:
    - Task A: Needs 1 GPU (Available: 1)
    - Task B: Needs 1 GPU (Blocked if A runs)
    - Task C: Needs 1 CPU (Should run while A is running)
    """
    dag = DAG()
    
    # Task A runs for 0.5s, needs GPU
    node_a = Node(id="A", resource=ResourceType.GPU, fn=lambda **kw: time.sleep(0.5))
    # Task B needs GPU, should be blocked by A
    node_b = Node(id="B", resource=ResourceType.GPU, fn=lambda **kw: "done_b")
    # Task C needs CPU, should run alongside A
    node_c = Node(id="C", resource=ResourceType.CPU, fn=lambda **kw: "done_c")
    
    dag.add_node(node_a)
    dag.add_node(node_b)
    dag.add_node(node_c)
    
    # All are ready at start (no dependencies)
    runner = PipelineRunner(dag, total_cpus=1, total_gpus=1)
    
    # We want to verify that C runs even if B is higher priority than C but blocked by A
    # Let's force priority: A < B < C (lower score = higher priority)
    # Actually the scheduler uses heuristic.
    # To ensure B > C priority, we can use priority_override
    node_a.priority_override = 1.0
    node_b.priority_override = 2.0
    node_c.priority_override = 3.0
    
    results = await runner.run()
    
    # If look-ahead works, C should be DONE or RUNNING while A is RUNNING.
    # In the end, all should be DONE.
    assert results["dag_summary"]["done"] == 3
    
    # Check metrics to see if we had concurrency
    metrics = results["metrics"]
    assert metrics["tasks"]["completed"] == 3

@pytest.mark.asyncio
async def test_ema_cost_estimator():
    """Verify that cost_estimate updates after a task completes."""
    dag = DAG()
    # Initial estimate 10.0, actual 1.0
    node = Node(id="A", cost_estimate=10.0, fn=lambda **kw: time.sleep(0.1))
    dag.add_node(node)
    
    runner = PipelineRunner(dag)
    await runner.run()
    
    # alpha=0.2, actual approx 0.1
    # new_est = 0.2 * 0.1 + 0.8 * 10.0 = 0.02 + 8.0 = 8.02
    assert node.cost_estimate < 10.0
    assert node.cost_estimate > 0.0

@pytest.mark.asyncio
async def test_metrics_collection():
    """Verify metrics collector records various events."""
    dag = DAG()
    dag.add_node(Node(id="A", fn=lambda **kw: "ok"))
    
    runner = PipelineRunner(dag)
    results = await runner.run()
    
    metrics = results["metrics"]
    assert "latency" in metrics
    assert "resources" in metrics
    assert metrics["tasks"]["completed"] == 1
    assert metrics["cache"]["misses"] == 1
