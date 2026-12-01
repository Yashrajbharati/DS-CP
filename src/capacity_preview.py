"""Compare court capacity scenarios using the same queue, bookings and clock."""
from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from src.case_planner import plan_queue
from src.case_store import DEFAULT_DB, list_cases
from src.resource_store import list_resources, RESOURCE_LABELS, set_resource_counts


def compare_capacity(court, counts, *, db_path=DEFAULT_DB, now=None):
    now = now or datetime.now()
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / "scenario.sqlite"
        with closing(sqlite3.connect(db_path)) as source, closing(sqlite3.connect(snapshot)) as target:
            source.backup(target)
        roster = list_resources(*court, db_path=snapshot)
        original = {kind: sum(r["resource_type"] == kind for r in roster) for kind in RESOURCE_LABELS}
        refs = {c["id"]: c["filing_reference"] for c in list_cases(*court, db_path=snapshot)}
        before = plan_queue(*court, now=now, db_path=snapshot)
        set_resource_counts(*court, counts, db_path=snapshot)
        proposed_roster = list_resources(*court, db_path=snapshot)
        after = plan_queue(*court, now=now, db_path=snapshot)
    rows, gains, old_starts, new_starts = [], [], [], []
    for cid, old in before.items():
        new = after[cid]
        delta = None
        if old.proposed_date and new.proposed_date:
            a = datetime.fromisoformat(f"{old.proposed_date}T{old.proposed_start}")
            b = datetime.fromisoformat(f"{new.proposed_date}T{new.proposed_start}")
            delta = int((a-b).total_seconds()/60)
            gains.append(delta)
            old_starts.append(a)
            new_starts.append(b)
        def describe(p):
            return p.bottleneck or f"{p.proposed_date} {p.proposed_start}–{p.proposed_end} · {p.resource_name}"
        if delta is None:
            effect = "Newly schedulable" if new.proposed_date else ("Loses slot" if old.proposed_date else "Waiting")
        elif delta:
            effect = f"{abs(delta)} min {'earlier' if delta > 0 else 'later'}"
        else:
            effect = "Same start"
        rows.append({"case_id": cid, "filing": refs[cid], "task": old.task_name,
                     "task_type": old.task_type, "current": describe(old), "preview": describe(new),
                     "before": slot(old), "after": slot(new), "gain": delta, "effect": effect})
    return {"original": original, "target": counts, "rows": rows, "earlier": sum(g > 0 for g in gains),
            "resources": {r["id"]: r["resource_name"] for r in roster + proposed_roster},
            "net": sum(gains), "matched": len(gains),
            "longest_gain": int((max(old_starts)-max(new_starts)).total_seconds()/60) if gains else None}


def slot(proposal):
    if proposal.bottleneck or not proposal.proposed_date:
        return None
    return {"date": proposal.proposed_date, "start": proposal.proposed_start,
            "end": proposal.proposed_end, "resources": list(proposal.resource_ids or (proposal.resource_id,))}
