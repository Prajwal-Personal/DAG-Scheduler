import asyncio
import pytest
from dag_scheduler.models.node import Node
from dag_scheduler.models.enums import ResourceType, EventType
from dag_scheduler.executor.worker import run_task
from dag_scheduler.events.event_bus import EventBus

@pytest.mark.asyncio
async def test_worker_success():
    def my_fn(**kw):
        return "done"

    node = Node(id="test", fn=my_fn, timeout_s=5.0)
    bus = EventBus()
    await run_task(node, bus)
    event = await bus.get_event()
    assert event.event_type == EventType.TASK_DONE
    assert event.result == "done"

@pytest.mark.asyncio
async def test_worker_failure():
    def my_fn(**kw):
        raise ValueError("oops")

    node = Node(id="test", fn=my_fn, timeout_s=5.0)
    bus = EventBus()
    await run_task(node, bus)
    event = await bus.get_event()
    assert event.event_type == EventType.TASK_FAILED
    assert "oops" in event.error

@pytest.mark.asyncio
async def test_worker_timeout():
    import time
    def slow_fn(**kw):
        time.sleep(5)

    node = Node(id="test", fn=slow_fn, timeout_s=0.1)
    bus = EventBus()
    await run_task(node, bus)
    event = await bus.get_event()
    assert event.event_type == EventType.TASK_TIMEOUT
