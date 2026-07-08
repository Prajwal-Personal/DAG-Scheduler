# DAG Scheduler Technical Architecture and Algorithms Summary

This document provides a comprehensive, technically rigorous breakdown of the data structures, algorithms, and architectural patterns employed within the DAG Scheduler project.

## 1. Graph Representation and Management

### Data Structures
*   **Adjacency List Representation**: The Directed Acyclic Graph (DAG) is represented using adjacency lists. Each `Node` maintains two Hash Sets (`upstream` and `downstream`) storing strings (Node IDs). This allows for $O(1)$ amortized lookup, addition, and removal of edges.
*   **Node Abstraction**: Nodes encapsulate execution metadata (e.g., `resource` type, `cost_estimate`), graph metadata (`in_degree`, `critical_path_distance`), and runtime state transitions (`status`).

### Algorithms
*   **Incremental and Full Cycle Detection**: 
    *   *Full Check (DFS)*: Executed during initialization. Utilizes a recursive **Depth-First Search (DFS)** with a visited set and a recursion stack (`rec_stack` set) to detect back-edges. Time Complexity: $O(V + E)$.
    *   *Incremental Check (Iterative DFS/BFS)*: Executed before adding an edge $A \rightarrow B$. It traverses from $B$ to check if $A$ is reachable. If true, adding the edge would close a cycle. Time Complexity: $O(V + E)$ worst-case.
*   **Topological Sorting (Kahn's Algorithm)**: 
    *   Employs a Double-Ended Queue (`collections.deque`) to track nodes with an `in_degree` of $0$.
    *   Iteratively pops nodes, decrements the `in_degree` of their neighbors, and enqueues newly freed nodes. Time Complexity: $O(V + E)$.
*   **Critical Path Computation (Longest Path)**: 
    *   Since finding the longest path in a general graph is NP-Hard, the scheduler leverages the DAG property to solve it in polynomial time using **Dynamic Programming over Topological Order**.
    *   *Recurrence Relation*: $dist[v] = \max_{u \in upstream(v)} (dist[u] + cost[u])$.
    *   This pre-computes the critical path distance for every node, allowing the scheduler heuristic to prioritize tasks that reside on the critical path.

## 2. Priority Scheduling and Execution

### Data Structures
*   **Min-Heap (Thread-Safe Priority Queue)**: The primary `ready_queue` is implemented using Python's `heapq` module (a binary min-heap array representation). 
*   **Lazy Deletion Map**: A Hash Map (`_entry`) tracks node references within the heap. Instead of an expensive $O(N)$ removal operation from the heap array, nodes are tombstoned using a sentinel value (`__REMOVED__`). They are subsequently skipped and cleaned up during standard $O(\log N)$ `pop()` operations.
*   **Retry Min-Heap**: A secondary heap (`_retry_heap`) stores tuples of `(retry_after_time, task_id)`, allowing the scheduler loop to efficiently requeue tasks whose back-off timers have elapsed.

### Algorithms
*   **Dynamic Multi-variate Heuristic Scoring Algorithm**: 
    *   Computes a scalar float score for each READY node (lower is better).
    *   *Function*: $Score = w_1(R_p) - w_2(CP_{norm}) - w_3(C_{gain}) + w_4(Cost_{norm})$
    *   *Resource Penalty ($R_p$)*: Dynamically adjusts based on real-time CPU/GPU utilization telemetry. If a node requires a GPU and GPU utilization is high, its penalty increases.
    *   *Critical Path Contribution ($CP_{norm}$)*: Negated to heavily prioritize nodes furthest from the DAG sink.
*   **Exponential Back-off with Jitter**: 
    *   Upon task failure, the retry delay is computed as $Delay = Base^{retry\_count} + U(0, 1)$.
    *   The uniform random jitter prevents thundering herd problems when multiple dependent tasks fail simultaneously.
*   **Exponential Moving Average (EMA) Cost Estimation**: 
    *   Cost estimates adapt to actual runtime telemetry using an EMA filter: $Estimate_{new} = \alpha(Runtime_{actual}) + (1 - \alpha)Estimate_{old}$. 
    *   This provides a responsive yet smoothed moving average that prevents outlier spikes from destabilizing the heuristic.

## 3. Caching Subsystem

### Data Structures
*   **Ordered Dictionary (Hash Map + Doubly-Linked List)**: The `CacheIndex` uses `collections.OrderedDict` to achieve an **LRU (Least Recently Used)** cache.
*   **Cache Entries**: Encapsulate the serialized cache key, result payload/location, memory footprint (`size_bytes`), TTL (Time-To-Live), and hit telemetry.

### Algorithms
*   **LRU Eviction Algorithm**: 
    *   `get()` operations update the doubly-linked list pointers to move the key to the tail (most recently used) in $O(1)$ time.
    *   `put()` operations check invariants (e.g., `max_entries` and `max_bytes`). If violated, the head of the list (least recently used) is popped and the payload is evicted until thresholds are restored.
*   **Expected Cache Gain Prediction**: 
    *   Computes a normalized probability ($0.0 \dots 1.0$) of a cache hit based on historical `hit_count` data, capping at an upper bound asymptote. This feeds directly into the scheduler heuristic to prioritize tasks that produce highly reused outputs.

## 4. Concurrency and Event Architecture

### Data Structures
*   **Asynchronous Event Bus**: Facilitates decoupled communication between worker threads/processes and the main async scheduler loop via an `asyncio.Queue`.
*   **Event Messages**: Strongly typed dataclasses representing discrete state transitions (e.g., `TASK_DONE`, `TASK_FAILED`).

### Algorithms
*   **Non-Blocking Event Loop**: The main `Scheduler` runs within an `asyncio` loop, draining the Event Bus periodically.
*   **Look-ahead Resource Dispatching**: When peeking the priority queue, if the top task is blocked by resource constraints (e.g., waiting for GPU), the scheduler executes a look-ahead scan deeper into the min-heap to find and dispatch lower-priority tasks that are eligible for currently free resources (e.g., CPU tasks). This maximizes overall hardware utilization and reduces pipeline idle time.
