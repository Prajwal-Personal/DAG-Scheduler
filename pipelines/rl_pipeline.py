import time
from dag_scheduler.dag.dag import DAG
from dag_scheduler.models.node import Node
from dag_scheduler.models.enums import ResourceType

def make_task_fn(name, sleep_time):
    def task_fn(**kw):
        print(f"Executing RL task: {name} (sleeping {sleep_time}s)")
        time.sleep(sleep_time)
        return f"rl://env/{name.lower().replace(' ', '_')}.pkl"
    return task_fn

def build_dag() -> DAG:
    dag = DAG()
    
    # Nodes matching frontend 'rl_pipeline'
    nodes = [
        Node(id="A", resource=ResourceType.CPU, cost_estimate=1.0, max_retries=1,
             fn=make_task_fn("Build Env", 0.1)),
        Node(id="B", resource=ResourceType.CPU, cost_estimate=8.0, max_retries=1,
             fn=make_task_fn("Rollout W1", 0.8)),
        Node(id="C", resource=ResourceType.CPU, cost_estimate=8.0, max_retries=1,
             fn=make_task_fn("Rollout W2", 0.8)),
        Node(id="D", resource=ResourceType.CPU, cost_estimate=8.0, max_retries=1,
             fn=make_task_fn("Rollout W3", 0.8)),
        Node(id="E", resource=ResourceType.CPU, cost_estimate=3.0, max_retries=1,
             fn=make_task_fn("Advantage Est", 0.3)),
        Node(id="F", resource=ResourceType.GPU, cost_estimate=40.0, max_retries=0,
             fn=make_task_fn("PPO Update", 2.0)),
        Node(id="G", resource=ResourceType.CPU, cost_estimate=5.0, max_retries=1,
             fn=make_task_fn("Eval Episode", 0.5)),
        Node(id="H", resource=ResourceType.CPU, cost_estimate=1.0, max_retries=3,
             fn=make_task_fn("Checkpoint", 0.1)),
    ]
    
    for n in nodes:
        dag.add_node(n)
        
    dag.add_edge("A", "B")
    dag.add_edge("A", "C")
    dag.add_edge("A", "D")
    dag.add_edge("B", "E")
    dag.add_edge("C", "E")
    dag.add_edge("D", "E")
    dag.add_edge("E", "F")
    dag.add_edge("F", "G")
    dag.add_edge("F", "H")
    
    return dag
