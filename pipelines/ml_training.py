import time
from dag_scheduler.dag.dag import DAG
from dag_scheduler.models.node import Node
from dag_scheduler.models.enums import ResourceType

def make_task_fn(name, sleep_time):
    def task_fn(**kw):
        print(f"Executing ML Training task: {name} (sleeping {sleep_time}s)")
        time.sleep(sleep_time)
        return f"/data/ml/{name.lower().replace(' ', '_')}.parquet"
    return task_fn

def build_dag() -> DAG:
    dag = DAG()
    
    # Nodes matching frontend 'ml_training'
    nodes = [
        Node(id="A", resource=ResourceType.CPU, cost_estimate=2.0, max_retries=2,
             fn=make_task_fn("Extract Raw", 0.2)),
        Node(id="B", resource=ResourceType.CPU, cost_estimate=3.0, max_retries=2,
             fn=make_task_fn("Clean Data", 0.3)),
        Node(id="C", resource=ResourceType.CPU, cost_estimate=5.0, max_retries=1,
             fn=make_task_fn("Features CPU", 0.5)),
        Node(id="D", resource=ResourceType.GPU, cost_estimate=30.0, max_retries=1,
             fn=make_task_fn("Features GPU", 2.0)),
        Node(id="E", resource=ResourceType.GPU, cost_estimate=120.0, max_retries=0,
             fn=make_task_fn("Train Model", 3.0)),
        Node(id="F", resource=ResourceType.CPU, cost_estimate=4.0, max_retries=1,
             fn=make_task_fn("Evaluate", 0.4)),
        Node(id="G", resource=ResourceType.CPU, cost_estimate=1.0, max_retries=3,
             fn=make_task_fn("Register", 0.1)),
    ]
    
    for n in nodes:
        dag.add_node(n)
        
    dag.add_edge("A", "B")
    dag.add_edge("B", "C")
    dag.add_edge("B", "D")
    dag.add_edge("C", "E")
    dag.add_edge("D", "E")
    dag.add_edge("E", "F")
    dag.add_edge("F", "G")
    
    return dag
