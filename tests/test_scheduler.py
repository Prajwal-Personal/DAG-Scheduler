from dag_scheduler.scheduler.priority_queue import ThreadSafePriorityQueue

def test_push_pop_order():
    pq = ThreadSafePriorityQueue()
    pq.push("task_a", 3.0)
    pq.push("task_b", 1.0)
    pq.push("task_c", 2.0)
    # Should pop in ascending score order
    assert pq.pop() == (1.0, "task_b")
    assert pq.pop() == (2.0, "task_c")
    assert pq.pop() == (3.0, "task_a")

def test_pop_empty():
    pq = ThreadSafePriorityQueue()
    assert pq.pop() is None

def test_remove():
    pq = ThreadSafePriorityQueue()
    pq.push("a", 1.0)
    pq.push("b", 2.0)
    pq.remove("a")
    assert pq.pop() == (2.0, "b")
    assert pq.pop() is None

def test_update_score():
    pq = ThreadSafePriorityQueue()
    pq.push("a", 5.0)
    pq.push("a", 1.0)  # re-push updates score
    assert pq.pop() == (1.0, "a")
    assert pq.pop() is None

def test_peek():
    pq = ThreadSafePriorityQueue()
    pq.push("a", 2.0)
    pq.push("b", 1.0)
    assert pq.peek() == (1.0, "b")
    assert len(pq) == 2  # peek shouldn't remove

def test_len_and_is_empty():
    pq = ThreadSafePriorityQueue()
    assert pq.is_empty()
    pq.push("a", 1.0)
    assert len(pq) == 1
    assert not pq.is_empty()
