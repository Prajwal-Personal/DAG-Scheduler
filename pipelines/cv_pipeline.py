import time
from dag_scheduler.dag.dag import DAG
from dag_scheduler.models.node import Node
from dag_scheduler.models.enums import ResourceType

def make_task_fn(name, sleep_time):
    def task_fn(**kw):
        print(f"Executing Computer Vision task: {name} (sleeping {sleep_time}s)")
        time.sleep(sleep_time)
        return f"/cv/images/{name.lower().replace(' ', '_')}.tar"
    return task_fn

def build_dag() -> DAG:
    dag = DAG()
    
    # Nodes matching frontend 'cv_pipeline'
    nodes = [
        Node(id="A", resource=ResourceType.CPU, cost_estimate=3.0, max_retries=2,
             fn=make_task_fn("Ingest Images", 0.3)),
        Node(id="B", resource=ResourceType.CPU, cost_estimate=6.0, max_retries=1,
             fn=make_task_fn("Augmentation", 0.6)),
        Node(id="C", resource=ResourceType.CPU, cost_estimate=1.0, max_retries=1,
             fn=make_task_fn("Val Split", 0.1)),
        Node(id="D", resource=ResourceType.GPU, cost_estimate=45.0, max_retries=1,
             fn=make_task_fn("Backbone", 2.2)),
        Node(id="E", resource=ResourceType.GPU, cost_estimate=80.0, max_retries=0,
             fn=make_task_fn("Det Head", 3.0)),
        Node(id="F", resource=ResourceType.CPU, cost_estimate=3.0, max_retries=1,
             fn=make_task_fn("NMS", 0.3)),
        Node(id="G", resource=ResourceType.CPU, cost_estimate=8.0, max_retries=1,
             fn=make_task_fn("COCO Eval", 0.8)),
        Node(id="H", resource=ResourceType.GPU, cost_estimate=15.0, max_retries=2,
             fn=make_task_fn("TensorRT", 1.2)),
    ]
    
    for n in nodes:
        dag.add_node(n)
        
    dag.add_edge("A", "B")
    dag.add_edge("A", "C")
    dag.add_edge("B", "D")
    dag.add_edge("C", "E")
    dag.add_edge("D", "F")
    dag.add_edge("E", "F")
    dag.add_edge("F", "G")
    dag.add_edge("F", "H")
    
    return dag
