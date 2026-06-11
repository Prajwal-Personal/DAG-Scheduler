from ..models.node import Node
from ..models.enums import ResourceType

class Heuristic:
    """
    Computes a priority score for a READY node.
    Lower score = higher priority (min-heap).

    Formula:
        score = w1 * resource_penalty
              + w2 * (-critical_path_distance)   # negate: longer path = higher priority
              - w3 * cache_gain
              + w4 * cost_estimate_normalised

    Weights are recalculated each call based on live resource utilisation,
    so the scheduler adapts to changing conditions.
    """

    def __init__(
        self,
        w1: float = 2.0,   # resource scarcity weight
        w2: float = 3.0,   # critical path weight
        w3: float = 1.5,   # cache reuse bonus weight
        w4: float = 1.0,   # cost estimate weight
    ):
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.w4 = w4

    def score(
        self,
        node: Node,
        gpu_utilisation: float,   # 0.0 (all free) – 1.0 (all busy)
        cpu_utilisation: float,
        max_cost: float,          # max cost_estimate in the ready queue (for normalisation)
        cache_gain: float = 0.0,  # 0.0–1.0, passed by CacheIndex
    ) -> float:
        """
        Returns a float score. Lower = scheduled sooner.
        Pass current utilisation values from ResourceManager on every call.
        """

        # --- Resource penalty -------------------------------------------------
        # High penalty when the required resource is scarce.
        # If GPU is busy but task needs GPU: deprioritise (high score).
        # If GPU is free and task needs GPU: prioritise (low score).
        if node.resource == ResourceType.GPU:
            resource_penalty = gpu_utilisation
        elif node.resource == ResourceType.CPU:
            resource_penalty = cpu_utilisation
        else:  # MIXED
            resource_penalty = max(gpu_utilisation, cpu_utilisation)

        # --- Critical path contribution ---------------------------------------
        # Negate so that nodes further along the critical path score lower
        # (higher priority). Normalise by a large constant to keep scale.
        cp_term = -node.critical_path_distance / max(max_cost, 1.0)

        # --- Cache gain -------------------------------------------------------
        # cache_gain is provided by the caller (0 if no cache key).
        # Subtract it so higher expected cache reuse → lower score → earlier run.
        cache_term = -cache_gain

        # --- Cost normalisation -----------------------------------------------
        cost_norm = node.cost_estimate / max(max_cost, 1.0)

        # --- User override ----------------------------------------------------
        # priority_override replaces the whole computation.
        if node.priority_override is not None:
            return float(node.priority_override)

        score = (
            self.w1 * resource_penalty
            + self.w2 * cp_term
            + self.w3 * cache_term
            + self.w4 * cost_norm
        )
        return score
