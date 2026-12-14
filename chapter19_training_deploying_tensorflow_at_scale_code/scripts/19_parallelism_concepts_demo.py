"""Lab 19 — small NumPy demonstrations of data-parallel gradient averaging and pipeline stages.

This is a conceptual simulator, not a distributed TensorFlow/PipeDream implementation.
"""
import numpy as np


def data_parallel_demo(seed=42):
    rng = np.random.default_rng(seed)
    replica_gradients = [rng.normal(size=(4,)) for _ in range(3)]
    averaged = np.mean(replica_gradients, axis=0)
    print("Replica gradients:")
    for i, grad in enumerate(replica_gradients):
        print(f"  replica {i}: {np.round(grad, 3)}")
    print("AllReduce-style mean:", np.round(averaged, 3))


def pipeline_timing_demo(stage_times=(3.0, 2.0, 4.0), batches=6):
    # Deterministic event-time simulation for a simple fill-and-drain pipeline.
    free_at = [0.0] * len(stage_times)
    completion_times = []
    for batch in range(batches):
        ready = 0.0
        for stage, duration in enumerate(stage_times):
            start = max(ready, free_at[stage])
            finish = start + duration
            free_at[stage] = finish
            ready = finish
        completion_times.append(ready)
    print("Pipeline stage durations:", stage_times)
    print("Batch completion times:", [round(t, 2) for t in completion_times])
    print("Total makespan:", round(completion_times[-1], 2))
    print("Steady-state throughput is constrained by the slowest stage.")


if __name__ == "__main__":
    data_parallel_demo()
    print()
    pipeline_timing_demo()
