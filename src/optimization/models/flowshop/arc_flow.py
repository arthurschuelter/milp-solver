"""Capacity graph shared by the batch scheduling formulations."""


def build_graph(sizes: list[int], B: int) -> tuple[list[tuple[int, int]], list[int]]:
    """Job arcs and origins of loss arcs, restricted to reachable nodes."""
    reached = [False] * (B + 1)
    reached[0] = True
    job_arcs = []
    for occupied in range(B):
        if not reached[occupied]:
            continue
        for size in sizes:
            next_node = occupied + size
            if next_node <= B:
                job_arcs.append((occupied, next_node))
                reached[next_node] = True
    loss_origins = [node for node in range(1, B) if reached[node]]
    return job_arcs, loss_origins
