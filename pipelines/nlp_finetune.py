import time
from dag_scheduler.dag.dag import DAG
from dag_scheduler.models.node import Node
from dag_scheduler.models.enums import ResourceType

def make_task_fn(name, sleep_time):
    def task_fn(**kw):
        print(f"Executing NLP Fine-tuning task: {name} (sleeping {sleep_time}s)")
        time.sleep(sleep_time)
        return f"/corpus/nlp/{name.lower().replace(' ', '_')}.bin"
    return task_fn

def build_dag() -> DAG:
    dag = DAG()
    
    # Nodes matching frontend 'nlp_finetune'
    nodes = [
        Node(id="A", resource=ResourceType.CPU, cost_estimate=1.5, max_retries=2,
             fn=make_task_fn("Load Corpus", 0.15)),
        Node(id="B", resource=ResourceType.CPU, cost_estimate=4.0, max_retries=1,
             fn=make_task_fn("Tokenise", 0.4)),
        Node(id="C", resource=ResourceType.CPU, cost_estimate=2.0, max_retries=1,
             fn=make_task_fn("Build Vocab", 0.2)),
        Node(id="D", resource=ResourceType.GPU, cost_estimate=20.0, max_retries=1,
             fn=make_task_fn("Encode Dataset", 1.5)),
        Node(id="E", resource=ResourceType.GPU, cost_estimate=200.0, max_retries=0,
             fn=make_task_fn("Fine-tune Model", 4.0)),
        Node(id="F", resource=ResourceType.GPU, cost_estimate=60.0, max_retries=1,
             fn=make_task_fn("Feedback Reward", 2.0)),
        Node(id="G", resource=ResourceType.CPU, cost_estimate=5.0, max_retries=1,
             fn=make_task_fn("Eval BLEU", 0.5)),
        Node(id="H", resource=ResourceType.CPU, cost_estimate=2.0, max_retries=2,
             fn=make_task_fn("Export ONNX", 0.2)),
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
    dag.add_edge("F", "H")
    
    return dag
