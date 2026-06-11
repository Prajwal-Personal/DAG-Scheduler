import importlib
import logging
import time
from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional

from dag_scheduler.runner.pipeline_runner import PipelineRunner
from dag_scheduler.models.enums import TaskStatus

app = FastAPI(title="DAG Scheduler API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global state
runner: Optional[PipelineRunner] = None
logs: List[dict] = []
is_running: bool = False
active_pipeline: Optional[str] = None

class RunConfig(BaseModel):
    pipeline: str
    cpus: int = 4
    gpus: int = 1
    parallelism: int = 100
    custom_dag: Optional[dict] = None

# Custom Logging Handler to forward python logs to UI logs
class ListHandler(logging.Handler):
    def __init__(self, log_list: List[dict]):
        super().__init__()
        self.log_list = log_list

    def emit(self, record):
        level = record.levelname
        msg = record.getMessage()
        ui_level = "INFO"
        
        # Classify the message level for UI styling
        if "CACHE HIT" in msg:
            ui_level = "CACHE"
        elif level in ("WARNING", "ERROR", "CRITICAL"):
            ui_level = "WARN"
        elif any(k in msg for k in ("DISPATCH", "READY", "Scheduler", "RE-ENQUEUED")):
            ui_level = "SCHED"
        elif "DONE" in msg:
            ui_level = "DONE"
            
        self.log_list.append({
            "time": time.time(),
            "level": ui_level,
            "msg": msg
        })
        if len(self.log_list) > 200:
            self.log_list.pop(0)

# Attach ListHandler to dag_scheduler logger
dag_logger = logging.getLogger("dag_scheduler")
dag_logger.setLevel(logging.INFO)
# Clear old handlers if any, to avoid duplicate logging on server reload
for h in list(dag_logger.handlers):
    dag_logger.removeHandler(h)
dag_logger.addHandler(ListHandler(logs))

def event_logger(event):
    global logs
    name = event.event_type.name
    level = "INFO" if "DONE" in name else ("WARN" if any(k in name for k in ("FAILED", "TIMEOUT")) else "SCHED")
    # Only append if not already logged to avoid double entries
    msg = f"Task {event.task_id}: {name} {'(' + event.error + ')' if event.error else ''}"
    if not any(log["msg"] == msg for log in logs[-5:]):
        logs.append({
            "time": event.timestamp,
            "level": level,
            "msg": msg
        })
        if len(logs) > 200:
            logs.pop(0)

@app.post("/api/run")
async def run_pipeline(config: RunConfig, background_tasks: BackgroundTasks):
    global runner, is_running, logs, active_pipeline
    
    if is_running:
        return {"error": "Pipeline already running"}
    
    # Load pipeline
    try:
        if config.custom_dag:
            from dag_scheduler.dag.dag import DAG
            from dag_scheduler.models.node import Node
            from dag_scheduler.models.enums import ResourceType
            import time

            dag = DAG()
            
            def make_worker_fn(node_id: str, cost: float):
                def dynamic_worker(**kw):
                    # sleep for scaled duration, min 0.1s
                    sleep_time = max(0.1, cost * 0.05)
                    time.sleep(sleep_time)
                    return f"/custom/outputs/{node_id.lower()}_result.out"
                return dynamic_worker
                
            for node_data in config.custom_dag.get("nodes", []):
                nid = node_data["id"]
                res_str = node_data.get("resource", "CPU").upper()
                res_type = ResourceType.GPU if res_str == "GPU" else (ResourceType.MIXED if res_str == "MIXED" else ResourceType.CPU)
                cost = float(node_data.get("cost", 1.0))
                max_retries = int(node_data.get("maxRetries", 0))
                
                node = Node(
                    id=nid,
                    resource=res_type,
                    cost_estimate=cost,
                    fn=make_worker_fn(nid, cost),
                    max_retries=max_retries,
                    timeout_s=300.0
                )
                dag.add_node(node)
                
            for edge_data in config.custom_dag.get("edges", []):
                dag.add_edge(edge_data["from"], edge_data["to"])
        else:
            module = importlib.import_module(f"pipelines.{config.pipeline}")
            dag = module.build_dag()
    except Exception as e:
        return {"error": f"Failed to load pipeline: {e}"}
    
    runner = PipelineRunner(
        dag,
        total_cpus=config.cpus,
        total_gpus=config.gpus,
        max_parallelism=config.parallelism
    )
    active_pipeline = config.pipeline
    
    # Hook into event bus for real-time logs
    runner.event_bus.add_listener(event_logger)
    
    is_running = True
    background_tasks.add_task(execute_pipeline)
    
    return {"message": "Pipeline started"}

async def execute_pipeline():
    global is_running, runner
    try:
        await runner.run()
    finally:
        is_running = False

@app.get("/api/dag")
async def get_dag(pipeline: str = "ml_pipeline"):
    global runner, active_pipeline

    dag = None
    if runner and active_pipeline == pipeline:
        dag = runner.dag
    else:
        try:
            if pipeline.startswith("custom"):
                return {"nodes": [], "edges": [], "error": "Custom pipeline is not currently running"}
            module = importlib.import_module(f"pipelines.{pipeline}")
            dag = module.build_dag()
        except Exception as e:
            return {"nodes": [], "edges": [], "error": f"Failed to load DAG: {e}"}
    
    # Calculate simple layout
    nodes_dict = dag.nodes
    # BFS to find layers
    layers = {}
    visited = set()
    queue = []
    
    for nid, node in nodes_dict.items():
        if not node.upstream:
            queue.append((nid, 0))
            visited.add(nid)
    
    while queue:
        nid, depth = queue.pop(0)
        layers[nid] = depth
        for child_id in nodes_dict[nid].downstream:
            if child_id not in visited:
                visited.add(child_id)
                queue.append((child_id, depth + 1))

    # Convert to frontend format
    frontend_nodes = []
    # Count nodes per layer for X positioning
    layer_counts = {}
    for nid, depth in layers.items():
        layer_counts[depth] = layer_counts.get(depth, 0) + 1
    
    layer_current_index = {d: 0 for d in layer_counts}
    
    SVG_W = 700
    SVG_H = 690
    
    for nid, node in nodes_dict.items():
        depth = layers.get(nid, 0)
        num_in_layer = layer_counts.get(depth, 1)
        idx = layer_current_index[depth]
        layer_current_index[depth] += 1
        
        # Calculate X, Y
        x = (SVG_W / (num_in_layer + 1)) * (idx + 1)
        y = 100 + (depth * 150)
        
        frontend_nodes.append({
            "id": nid,
            "label": nid.replace("_", " ").title(),
            "resource": node.resource.value,
            "status": node.status.value,
            "cost": node.cost_estimate,
            "maxRetries": node.max_retries,
            "x": x,
            "y": y
        })
        
    frontend_edges = []
    for nid, node in nodes_dict.items():
        for child_id in node.downstream:
            frontend_edges.append({"from": nid, "to": child_id})
            
    return {
        "nodes": frontend_nodes,
        "edges": frontend_edges,
        "critical_path": list(dag._topological_sort()) # Rough approximation for UI
    }

@app.get("/api/status")
async def get_status():
    global runner, logs, is_running, active_pipeline
    if not runner:
        return {"isRunning": False, "nodes": {}, "metrics": {}, "logs": [], "start_time": None, "active_pipeline": None}
    
    node_states = {}
    for nid, node in runner.dag.nodes.items():
        node_states[nid] = node.to_dict()
        # Add some fields for the UI
        node_states[nid]["progress"] = 100 if node.status in (TaskStatus.DONE, TaskStatus.SKIPPED) else (50 if node.status == TaskStatus.RUNNING else 0)
        
    return {
        "isRunning": is_running,
        "nodes": node_states,
        "metrics": runner.metrics.report() if runner.metrics else {},
        "logs": logs,
        "summary": runner.dag.summary(),
        "start_time": runner.metrics._start_time if (runner.metrics and runner.metrics._start_time) else None,
        "active_pipeline": active_pipeline
    }


@app.post("/api/reset")
async def reset_pipeline():
    global runner, logs, is_running, active_pipeline
    runner = None
    logs = []
    is_running = False
    active_pipeline = None
    return {"message": "Reset complete"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

