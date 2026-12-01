"""Assign a finite court roster to ongoing cases using their duration estimates."""

from collections import defaultdict
from heapq import heapify, heappop, heappush
from itertools import zip_longest


def allocate_resources(durations, resources):
    """Spread one resource per case first, then allocate extras by duration priority.

    A duration of None gets the lowest known weight, or equal weight if none
    are known. Each additional assignment decreases that case's priority.
    """
    ordered = sorted(durations, key=lambda cid: (
        durations[cid] is None, -(durations[cid] or 0), cid
    ))
    assignments = {cid: [] for cid in ordered}
    if not ordered:
        return assignments

    by_kind = defaultdict(list)
    for resource in resources:
        by_kind[resource["resource_type"]].append(resource)
    roster = (resource for batch in zip_longest(*by_kind.values())
              for resource in batch if resource is not None)
    floor = min((max(1, months) for months in durations.values() if months is not None), default=1)
    weights = {cid: max(1, durations[cid]) if durations[cid] is not None else floor for cid in ordered}
    for cid in ordered:
        resource = next(roster, None)
        if resource is None:
            return assignments
        assignments[cid].append(resource)

    priority = [(-weights[cid] / 2, rank, cid) for rank, cid in enumerate(ordered)]
    heapify(priority)
    for resource in roster:
        _, rank, cid = heappop(priority)
        assignments[cid].append(resource)
        heappush(priority, (-weights[cid] / (len(assignments[cid]) + 1), rank, cid))
    return assignments
