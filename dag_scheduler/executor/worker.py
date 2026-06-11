import asyncio
import time
import traceback
from ..models.node import Node
from ..models.events import TaskEvent
from ..models.enums import EventType
from ..events.event_bus import EventBus

async def run_task(node: Node, event_bus: EventBus) -> None:
    """
    Coroutine that runs one task's function and puts the result event on the event_bus.
    Runs in asyncio — for true CPU/GPU parallelism, wrap node.fn in
    asyncio.get_event_loop().run_in_executor(thread_pool_or_process_pool).

    Timeout is enforced with asyncio.wait_for.
    """
    event = TaskEvent(
        event_type = EventType.TASK_DONE,
        task_id    = node.id,
        timestamp  = time.time(),
    )
    try:
        result = await asyncio.wait_for(
            _call_fn(node),
            timeout=node.timeout_s
        )
        event.result = result
        event.event_type = EventType.TASK_DONE
    except asyncio.TimeoutError:
        event.event_type = EventType.TASK_TIMEOUT
        event.error = f"Timed out after {node.timeout_s}s"
    except Exception as exc:
        event.event_type = EventType.TASK_FAILED
        event.error = traceback.format_exc()

    event.timestamp = time.time()
    await event_bus.put_event(event)


async def _call_fn(node: Node):
    """
    Call node.fn(**node.fn_kwargs).
    If fn is a coroutine function, await it.
    If fn is a regular function, run it in a thread executor to avoid blocking.
    """
    loop = asyncio.get_running_loop()
    if asyncio.iscoroutinefunction(node.fn):
        return await node.fn(**node.fn_kwargs)
    else:
        import functools
        return await loop.run_in_executor(
            None,   # default ThreadPoolExecutor
            functools.partial(node.fn, **node.fn_kwargs)
        )
