"""
Command-line entry point.

Usage:
    python cli.py run --pipeline ml_pipeline --cpus 4 --gpus 1
    python cli.py visualise --pipeline ml_pipeline
    python cli.py reset-checkpoint --pipeline ml_pipeline
"""
import argparse
import asyncio
import importlib
import json
import logging
import sys

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt= "%H:%M:%S",
)

def get_dag(pipeline_name: str):
    """Import pipelines/<pipeline_name>.py and call build_dag()."""
    module = importlib.import_module(f"pipelines.{pipeline_name}")
    return module.build_dag()

def cmd_run(args):
    from dag_scheduler.runner.pipeline_runner import PipelineRunner
    dag = get_dag(args.pipeline)
    runner = PipelineRunner(
        dag,
        total_cpus      = args.cpus,
        total_gpus      = args.gpus,
        max_parallelism = args.parallelism,
        checkpoint_path = f".checkpoint_{args.pipeline}.json" if args.checkpoint else None,
    )
    results = asyncio.run(runner.run())
    print("\n-- Pipeline Complete ------------------")
    
    if args.metrics:
        print("\n-- Metrics Report ---------------------")
        print(json.dumps(results["metrics"], indent=2))
    else:
        for k, v in results.items():
            if k != "metrics":
                print(f"  {k}: {v}")

def cmd_visualise(args):
    """Draw the DAG using networkx + matplotlib."""
    try:
        import networkx as nx
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install networkx and matplotlib: pip install networkx matplotlib")
        sys.exit(1)

    dag = get_dag(args.pipeline)
    dag.initialise()

    G = nx.DiGraph()
    for nid, node in dag.nodes.items():
        G.add_node(nid, resource=node.resource.value, cost=node.cost_estimate)
    for nid, node in dag.nodes.items():
        for child in node.downstream:
            G.add_edge(nid, child)

    pos    = nx.spring_layout(G, seed=42)
    colors = {"cpu": "#5DCAA5", "gpu": "#7F77DD", "mixed": "#F0997B"}
    node_colors = [colors.get(G.nodes[n]["resource"], "#888") for n in G.nodes]

    nx.draw(G, pos, node_color=node_colors, with_labels=True,
            node_size=1800, font_size=9, arrows=True, arrowsize=20)
    plt.title(f"Pipeline: {args.pipeline}")
    if getattr(args, 'output', None):
        plt.savefig(args.output)
        print(f"Saved DAG visualisation to {args.output}")
    else:
        plt.show()

def cmd_reset_checkpoint(args):
    import os
    chk = f".checkpoint_{args.pipeline}.json"
    if os.path.exists(chk):
        os.remove(chk)
        print(f"Removed checkpoint: {chk}")
    else:
        print(f"No checkpoint found at: {chk}")

def cmd_status(args):
    import os
    import json
    chk = f".checkpoint_{args.pipeline}.json"
    if not os.path.exists(chk):
        print(f"No active state/checkpoint for pipeline: {args.pipeline}")
        return
    try:
        with open(chk, 'r') as f:
            data = json.load(f)
        print(f"Pipeline: {args.pipeline} Status")
        status_counts = {}
        for k, v in data.items():
            st = v.get('status', 'UNKNOWN')
            status_counts[st] = status_counts.get(st, 0) + 1
            print(f"  Task {k}: {st}")
        print("\nSummary:")
        for st, count in status_counts.items():
            print(f"  {st}: {count}")
    except Exception as e:
        print(f"Failed to read status: {e}")

def main():
    parser = argparse.ArgumentParser(description="DAG ML Scheduler")
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run")
    p_run.add_argument("--pipeline",   required=True)
    p_run.add_argument("--cpus",       type=int, default=4)
    p_run.add_argument("--gpus",       type=int, default=1)
    p_run.add_argument("--parallelism", type=int, default=100, help="Max total concurrent tasks")
    p_run.add_argument("--checkpoint", action="store_true")
    p_run.add_argument("--metrics",    action="store_true", help="Show detailed metrics after run")

    p_vis = sub.add_parser("visualise")
    p_vis.add_argument("--pipeline", required=True)
    p_vis.add_argument("--output", help="Save plot to file instead of showing")

    p_reset = sub.add_parser("reset-checkpoint")
    p_reset.add_argument("--pipeline", required=True)

    p_status = sub.add_parser("status")
    p_status.add_argument("--pipeline", required=True)

    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args)
    elif args.command == "visualise":
        cmd_visualise(args)
    elif args.command == "reset-checkpoint":
        cmd_reset_checkpoint(args)
    elif args.command == "status":
        cmd_status(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
