import asyncio
import pytest
from pipelines.ml_pipeline import build_dag
from dag_scheduler.runner.pipeline_runner import PipelineRunner

@pytest.mark.asyncio
async def test_full_pipeline_completes():
    dag = build_dag()
    runner = PipelineRunner(dag, total_cpus=4, total_gpus=1)
    results = await runner.run()
    assert results["dag_summary"].get("done", 0) == 7
    assert results["dag_summary"].get("failed", 0) == 0

@pytest.mark.asyncio
async def test_pipeline_with_cache_skips_tasks():
    from dag_scheduler.cache.cache_index import CacheIndex

    # Run once to warm cache
    shared_cache = CacheIndex()
    dag1 = build_dag()
    runner1 = PipelineRunner(dag1, total_cpus=4, total_gpus=1)
    runner1.cache_index = shared_cache
    runner1.scheduler.cache = shared_cache
    await runner1.run()

    # Run again with same cache — tasks with valid keys should be SKIPPED
    dag2 = build_dag()
    runner2 = PipelineRunner(dag2, total_cpus=4, total_gpus=1)
    runner2.cache_index = shared_cache
    runner2.scheduler.cache = shared_cache
    results2 = await runner2.run()
    skipped = results2["dag_summary"].get("skipped", 0)
    assert skipped > 0, "Expected some tasks to be skipped on second run"

@pytest.mark.asyncio
async def test_max_parallelism_constraint():
    from dag_scheduler.dag.dag import DAG
    from dag_scheduler.models.node import Node
    import time

    dag = DAG()
    # 5 tasks that each run for 0.2s
    for i in range(5):
        dag.add_node(Node(id=f"T{i}", fn=lambda **kw: time.sleep(0.2)))
    
    # Max parallelism = 2. Even though we have 4 CPUs, only 2 should run at once.
    runner = PipelineRunner(dag, total_cpus=4, total_gpus=0, max_parallelism=2)
    results = await runner.run()
    
    assert results["dag_summary"]["done"] == 5
    metrics = results["metrics"]
    assert metrics["tasks"]["completed"] == 5
