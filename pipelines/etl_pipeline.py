import time
from dag_scheduler.dag.dag import DAG
from dag_scheduler.models.node import Node
from dag_scheduler.models.enums import ResourceType

def make_task_fn(name, sleep_time):
    def task_fn(**kw):
        print(f"Executing ETL task: {name} (sleeping {sleep_time}s)")
        time.sleep(sleep_time)
        return f"s3://bucket/etl/{name.lower().replace(' ', '_')}.parquet"
    return task_fn

def build_dag() -> DAG:
    dag = DAG()
    
    # Nodes matching frontend 'etl_pipeline'
    nodes = [
        Node(id="A", resource=ResourceType.CPU, cost_estimate=2.0, max_retries=3,
             fn=make_task_fn("S3 Ingest", 0.2)),
        Node(id="B", resource=ResourceType.CPU, cost_estimate=1.5, max_retries=2,
             fn=make_task_fn("Validate", 0.15)),
        Node(id="C", resource=ResourceType.CPU, cost_estimate=4.0, max_retries=1,
             fn=make_task_fn("Transform A", 0.4)),
        Node(id="D", resource=ResourceType.CPU, cost_estimate=5.0, max_retries=1,
             fn=make_task_fn("Transform B", 0.5)),
        Node(id="E", resource=ResourceType.CPU, cost_estimate=3.5, max_retries=1,
             fn=make_task_fn("Transform C", 0.35)),
        Node(id="F", resource=ResourceType.CPU, cost_estimate=3.0, max_retries=1,
             fn=make_task_fn("Merge Streams", 0.3)),
        Node(id="G", resource=ResourceType.CPU, cost_estimate=2.0, max_retries=2,
             fn=make_task_fn("Quality Check", 0.2)),
        Node(id="H", resource=ResourceType.CPU, cost_estimate=4.0, max_retries=3,
             fn=make_task_fn("Load Warehouse", 0.4)),
    ]
    
    for n in nodes:
        dag.add_node(n)
        
    dag.add_edge("A", "B")
    dag.add_edge("B", "C")
    dag.add_edge("B", "D")
    dag.add_edge("B", "E")
    dag.add_edge("C", "F")
    dag.add_edge("D", "F")
    dag.add_edge("E", "F")
    dag.add_edge("F", "G")
    dag.add_edge("G", "H")
    
    return dag
