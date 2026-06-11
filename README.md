# DAG ML Scheduler

A high-performance, resource-aware DAG (Directed Acyclic Graph) scheduler built from scratch in Python for orchestrating complex ML workflows.

## Features

- **Resource-Aware Scheduling**: Prioritizes tasks based on CPU and GPU availability using a custom heuristic engine.
- **Look-Ahead Scheduling**: Efficiently scans the ready queue to find tasks that can run even if the top-priority task is resource-blocked.
- **Intelligent Caching**: Built-in result caching with LRU eviction and TTL support to skip redundant computations.
- **EMA Cost Estimator**: Uses Exponential Moving Average (EMA) to adaptively estimate task runtimes for better scheduling decisions.
- **Reliability & Resilience**: Automatic retries with exponential backoff and jitter, cascading failure propagation, and state checkpointing for recovery.
- **Observability**: Comprehensive metrics collection (latencies, queue depth, cache hit rates, resource utilization) and persistent event logging with replay capability.
- **CLI Tool**: Easy-to-use command-line interface for running pipelines, visualizing DAGs, checking status, and managing checkpoints.

## Architecture

The system is composed of several decoupled components:

- **DAG Engine**: Manages task dependencies, cycle detection, and critical path computation.
- **Scheduler**: The core loop that manages the priority-based ready queue and dispatches tasks.
- **Resource Manager**: Tracks and allocates hardware resources (CPUs/GPUs) and enforces parallelism constraints.
- **Executor & Workers**: Handles asynchronous task execution with support for both I/O and CPU-bound functions.
- **Cache Layer**: Implements an LRU cache with key-based result lookups.
- **Event Bus**: An internal pub/sub system for monitoring and logging execution events.
- **Checkpointing**: Persists pipeline state to JSON for crash recovery.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Define a Pipeline

Create a Python file in the `pipelines/` directory that builds a `DAG` and adds `Node` objects. See `pipelines/ml_pipeline.py` for an example.

### Run a Pipeline

```bash
python cli.py run --pipeline ml_pipeline --cpus 4 --gpus 1 --parallelism 10 --metrics
```

### Options:
- `--pipeline`: Name of the pipeline module in `pipelines/`.
- `--cpus`: Total CPU slots available.
- `--gpus`: Total GPU slots available.
- `--parallelism`: Max total concurrent tasks (default 100).
- `--checkpoint`: Enable checkpointing for resume-from-failure.
- `--metrics`: Show detailed performance metrics after completion.

### Visualize a DAG

```bash
python cli.py visualise --pipeline ml_pipeline --output dag.png
```

### Check Pipeline Status

```bash
python cli.py status --pipeline ml_pipeline
```

### Reset Checkpoint

```bash
python cli.py reset-checkpoint --pipeline ml_pipeline
```

## Advanced Features

### Look-Ahead Scheduling
When the top task in the priority queue is blocked due to resource constraints, the scheduler doesn't stall. It scans deeper into the queue to find other ready tasks that can fit into the available resources.

### Adaptive Cost Estimation
Task costs are initially estimated but are updated after each successful run using:
`cost_estimate = α * actual_duration + (1 - α) * old_estimate`
where `α = 0.2`.

### Event Replay
Execution events are logged to `.events_pipeline.log`. These can be replayed for debugging using `EventBus.replay_from_log()`.

## Testing

Run the test suite using `pytest`:

```bash
pytest tests/
```

## Extensibility & Future Work

### Distributed Execution
To support multi-node execution, the `Executor` class can be replaced with a `DistributedExecutor` that submits tasks to a message broker (like RabbitMQ or Redis) or a cluster manager (like Ray or Kubernetes). The `Worker` nodes would then pull tasks from the queue, execute them, and send completion events back to the central `EventBus`.

### Conditional Dependencies
The `on_task_complete` logic in the `DAG` class can be extended to support "failure edges". This would allow defining tasks that only run if their upstream dependency fails (e.g., error handling or cleanup tasks).

### Real-time Dashboard
While the current CLI provides live status updates, a web-based dashboard could be built by subscribing to the `EventBus` and visualizing the pipeline state using a library like D3.js or React Flow.

---

## 🖥️ Live Dashboard & Visualization

A premium React-based dashboard is provided for real-time monitoring and control.

### Features
- **Dynamic DAG Rendering**: Visualizes any pipeline architecture with auto-layout.
- **Real-time Status**: Polls the backend for live task progress and status updates.
- **Resource Monitoring**: Live gauges for CPU and GPU slot utilization.
- **Event Logs**: Streaming logs from the scheduler event bus.
- **Interactive Inspection**: Click nodes to view detailed metadata, retries, and errors.

### Running the Dashboard

1. **Start the Backend API**:
   ```bash
   python server.py
   ```
   The API will be available at `http://localhost:8000`.

2. **Start the Frontend**:
   ```bash
   cd frontend
   npm run dev
   ```
   Open `http://localhost:5173` in your browser.
