"""
7-task daily ML training pipeline.

Graph:
    A_extract_raw
        └─► B_clean_data
                ├─► C_compute_features_cpu ─┐
                └─► D_compute_features_gpu ─┴─► E_train_model
                                                    └─► F_evaluate_model
                                                            └─► G_register_model
"""
import time
from dag_scheduler.dag.dag import DAG
from dag_scheduler.models.node import Node
from dag_scheduler.models.enums import ResourceType

# ── Task functions (replace with real logic) ─────────────────────────────────

def extract_raw(**kw):
    print("  [A] Extracting raw data...")
    time.sleep(0.2)
    return "/data/raw/partition_2024_01.parquet"

def clean_data(**kw):
    print("  [B] Cleaning data...")
    time.sleep(0.3)
    return "/data/clean/partition_2024_01.parquet"

def compute_features_cpu(**kw):
    print("  [C] CPU feature engineering...")
    time.sleep(0.5)
    return "/data/features/cpu/partition_2024_01.npz"

def compute_features_gpu(**kw):
    print("  [D] GPU deep embeddings...")
    time.sleep(2.0)
    return "/data/features/gpu/partition_2024_01.npz"

def train_model(**kw):
    print("  [E] Training model...")
    time.sleep(3.0)
    return "/models/run_2024_01/model.pt"

def evaluate_model(**kw):
    print("  [F] Evaluating model...")
    time.sleep(0.4)
    return {"accuracy": 0.923, "f1": 0.911}

def register_model(**kw):
    print("  [G] Registering model...")
    time.sleep(0.1)
    return "model_registry://v42"

# ── DAG builder ───────────────────────────────────────────────────────────────

def build_dag() -> DAG:
    dag = DAG()

    nodes = [
        Node(id="A_extract_raw",
             resource=ResourceType.CPU, cost_estimate=2.0,
             fn=extract_raw, max_retries=2, timeout_s=60),

        Node(id="B_clean_data",
             resource=ResourceType.CPU, cost_estimate=3.0,
             fn=clean_data, max_retries=2, timeout_s=120),

        Node(id="C_compute_features_cpu",
             resource=ResourceType.CPU, cost_estimate=5.0,
             fn=compute_features_cpu, max_retries=1, timeout_s=180),

        Node(id="D_compute_features_gpu",
             resource=ResourceType.GPU, cost_estimate=30.0,
             fn=compute_features_gpu, max_retries=1, timeout_s=600),

        Node(id="E_train_model",
             resource=ResourceType.GPU, cost_estimate=120.0,
             fn=train_model, max_retries=0, timeout_s=3600),

        Node(id="F_evaluate_model",
             resource=ResourceType.CPU, cost_estimate=4.0,
             fn=evaluate_model, max_retries=1, timeout_s=120),

        Node(id="G_register_model",
             resource=ResourceType.CPU, cost_estimate=1.0,
             fn=register_model, max_retries=3, timeout_s=30),
    ]

    for node in nodes:
        dag.add_node(node)

    # Add edges (parent → child = parent must finish first)
    dag.add_edge("A_extract_raw",          "B_clean_data")
    dag.add_edge("B_clean_data",           "C_compute_features_cpu")
    dag.add_edge("B_clean_data",           "D_compute_features_gpu")
    dag.add_edge("C_compute_features_cpu", "E_train_model")
    dag.add_edge("D_compute_features_gpu", "E_train_model")
    dag.add_edge("E_train_model",          "F_evaluate_model")
    dag.add_edge("F_evaluate_model",       "G_register_model")

    return dag
