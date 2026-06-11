import pytest
from dag_scheduler.dag.dag import DAG
from dag_scheduler.models.node import Node
from dag_scheduler.models.enums import ResourceType, TaskStatus

def make_node(nid, resource=ResourceType.CPU, cost=1.0):
    return Node(id=nid, resource=resource, cost_estimate=cost)

def test_add_node():
    dag = DAG()
    dag.add_node(make_node("A"))
    assert "A" in dag.nodes

def test_duplicate_node_raises():
    dag = DAG()
    dag.add_node(make_node("A"))
    with pytest.raises(ValueError):
        dag.add_node(make_node("A"))

def test_add_edge_updates_indegree():
    dag = DAG()
    dag.add_node(make_node("A"))
    dag.add_node(make_node("B"))
    dag.add_edge("A", "B")
    assert dag.nodes["B"].in_degree == 1
    assert "B" in dag.nodes["A"].downstream

def test_cycle_detection_raises():
    dag = DAG()
    for nid in ["A", "B", "C"]:
        dag.add_node(make_node(nid))
    dag.add_edge("A", "B")
    dag.add_edge("B", "C")
    with pytest.raises(ValueError, match="cycle"):
        dag.add_edge("C", "A")

def test_initialise_marks_ready():
    dag = DAG()
    dag.add_node(make_node("A"))
    dag.add_node(make_node("B"))
    dag.add_edge("A", "B")
    ready = dag.initialise()
    assert ready == ["A"]
    assert dag.nodes["A"].status == TaskStatus.READY
    assert dag.nodes["B"].status == TaskStatus.PENDING

def test_on_task_complete_propagates():
    dag = DAG()
    dag.add_node(make_node("A"))
    dag.add_node(make_node("B"))
    dag.add_edge("A", "B")
    dag.initialise()
    dag.nodes["A"].status = TaskStatus.DONE
    newly_ready = dag.on_task_complete("A")
    assert "B" in newly_ready
    assert dag.nodes["B"].status == TaskStatus.READY

def test_critical_path():
    dag = DAG()
    dag.add_node(make_node("A", cost=2.0))
    dag.add_node(make_node("B", cost=3.0))
    dag.add_node(make_node("C", cost=5.0))
    dag.add_edge("A", "B")
    dag.add_edge("B", "C")
    dag.initialise()
    # C's distance = 0 + 2 + 3 = 5.0
    assert dag.nodes["C"].critical_path_distance == pytest.approx(5.0)

def test_remove_node():
    dag = DAG()
    dag.add_node(make_node("A"))
    dag.add_node(make_node("B"))
    dag.add_node(make_node("C"))
    dag.add_edge("A", "B")
    dag.add_edge("B", "C")
    dag.remove_node("B")
    assert "B" not in dag.nodes
    assert "B" not in dag.nodes["A"].downstream
    assert dag.nodes["C"].in_degree == 0

def test_remove_edge():
    dag = DAG()
    dag.add_node(make_node("A"))
    dag.add_node(make_node("B"))
    dag.add_edge("A", "B")
    dag.remove_edge("A", "B")
    assert dag.nodes["B"].in_degree == 0
    assert "B" not in dag.nodes["A"].downstream

def test_is_complete():
    dag = DAG()
    dag.add_node(make_node("A"))
    dag.nodes["A"].status = TaskStatus.DONE
    assert dag.is_complete()

def test_idempotent_edge():
    dag = DAG()
    dag.add_node(make_node("A"))
    dag.add_node(make_node("B"))
    dag.add_edge("A", "B")
    dag.add_edge("A", "B")  # should not raise or double in_degree
    assert dag.nodes["B"].in_degree == 1
