"""
JUSTICE-RX: Case-Level Planner
================================
Two-task planner: registry scrutiny → hearing session.
Proposes specific resource allocations from configured availability,
respects existing bookings, and supports atomic approval with
concurrency checks.
"""

from collections import defaultdict
from itertools import product
from dataclasses import dataclass, asdict
from datetime import date, datetime, timedelta
from typing import Optional

from src.resource_store import (
    list_resources, get_court_availability, get_booked_slots,
    approve_case_booking, list_blocked_periods, list_bookings,
)
from src.case_store import get_case, list_cases


# ── Task definitions ───────────────────────────────────────

TASK_DEFINITIONS = {
    "scrutiny": {
        "name": "Registry Scrutiny",
        "description": "Initial review of filed documents by registry staff.",
        "required_resources": ["staff"],
        "default_duration_minutes": 30,
        "prerequisites": [],
        "next_stage": "scrutinized",
    },
    "hearing": {
        "name": "Hearing Session",
        "description": "Court hearing before the judicial officer.",
        "required_resources": ["courtroom", "session"],
        "default_duration_minutes": 60,
        "prerequisites": ["scrutiny"],
        "next_stage": "heard",
    },
}


@dataclass
class Proposal:
    """A proposed allocation for a case task."""
    case_id: int
    task_type: str
    task_name: str
    proposed_date: str
    proposed_start: str
    proposed_end: str
    resource_id: int
    resource_name: str
    resource_type: str
    reason: str
    alternative: Optional[dict] = None
    bottleneck: Optional[str] = None
    days_to_action: int = 0
    resource_ids: tuple[int, ...] = ()

    def to_dict(self):
        return asdict(self)


def _is_blocked(resource_id, check_date, blocked_periods):
    """Check if a resource or the whole court is blocked on a date."""
    for bp in blocked_periods:
        if bp["resource_id"] is None or bp["resource_id"] == resource_id:
            if bp["start_date"] <= check_date <= bp["end_date"]:
                return True
    return False


def _available_slots(groups, availability, blocked, duration_minutes, db_path, occupied=None, now=None):
    """Yield feasible slots in time order, with resources in required-type order."""
    kwargs = {"db_path": db_path} if db_path else {}
    now = now or datetime.now()
    earliest = now.replace(second=0, microsecond=0) + timedelta(minutes=1)
    duration = timedelta(minutes=duration_minutes)

    for offset in range(30):
        day = now.date() + timedelta(days=offset)
        day_text = day.isoformat()
        free = {}
        for group in groups:
            for resource in group:
                rid = resource["id"]
                if _is_blocked(rid, day_text, blocked):
                    continue
                bookings = (occupied.get((rid, day_text), ()) if occupied is not None
                            else get_booked_slots(rid, day_text, **kwargs))
                starts = set()
                for window in availability:
                    if window["resource_id"] != rid or window["day_of_week"] != day.weekday():
                        continue
                    start = max(earliest, datetime.fromisoformat(f'{day_text}T{window["start_time"]}'))
                    end = datetime.fromisoformat(f'{day_text}T{window["end_time"]}')
                    while start + duration <= end:
                        start_time = start.strftime("%H:%M")
                        end_time = (start + duration).strftime("%H:%M")
                        if not any(b["start_time"] < end_time and b["end_time"] > start_time for b in bookings):
                            starts.add(start)
                        start += timedelta(minutes=1)
                free[rid] = starts

        options = []
        for resources in product(*groups):
            common = set.intersection(*(free.get(r["id"], set()) for r in resources))
            if common:
                options.append((min(common), resources))
        for start, resources in sorted(options, key=lambda item: item[0]):
            yield {
                "date": day_text,
                "start_time": start.strftime("%H:%M"),
                "end_time": (start + duration).strftime("%H:%M"),
                "resource_id": resources[0]["id"],
                "resource_ids": tuple(r["id"] for r in resources),
                "resource_name": " + ".join(r["resource_name"] for r in resources),
                "resource_type": " + ".join(r["resource_type"] for r in resources),
                "days_from_now": offset,
            }


def propose_next_action(
    case_id: int,
    state_code: int,
    dist_code: int,
    court_no: int,
    *,
    db_path=None,
) -> Proposal | None:
    """
    Determine the next task for a case and propose a specific allocation.
    
    Find the earliest feasible slot for the administrator-selected case.
    """
    kwargs = {"db_path": db_path} if db_path else {}
    case = get_case(case_id, **kwargs)
    if not case or tuple(case[k] for k in ('state_code', 'dist_code', 'court_no')) != (int(state_code), int(dist_code), int(court_no)):
        return None

    stage = case.get("stage", "registered")

    # Determine the next task
    if stage == "registered":
        task_type = "scrutiny"
    elif stage == "scrutinized":
        task_type = "hearing"
    else:
        return None  # No further automated tasks

    task_def = TASK_DEFINITIONS[task_type]
    required_types = task_def["required_resources"]

    # Get court resources
    resources = list_resources(state_code, dist_code, court_no, **kwargs)
    if not resources:
        return Proposal(
            case_id=case_id,
            task_type=task_type,
            task_name=task_def["name"],
            proposed_date="",
            proposed_start="",
            proposed_end="",
            resource_id=-1,
            resource_name="",
            resource_type="",
            reason="No resources configured for this court.",
            bottleneck="No resources configured. Add resources in the Resources page.",
        )

    # Filter resources matching required types
    groups = [[r for r in resources if r["resource_type"] == kind] for kind in required_types]
    missing = [kind for kind, group in zip(required_types, groups) if not group]
    if missing:
        return Proposal(
            case_id=case_id,
            task_type=task_type,
            task_name=task_def["name"],
            proposed_date="",
            proposed_start="",
            proposed_end="",
            resource_id=-1,
            resource_name="",
            resource_type="",
            reason=f"No {', '.join(missing)} resources found.",
            bottleneck=f"Add {', '.join(missing)} resources to this court.",
        )

    # Get availability and blocked periods
    availability = get_court_availability(state_code, dist_code, court_no, **kwargs)
    blocked = list_blocked_periods(state_code, dist_code, court_no, **kwargs)

    if not availability:
        return Proposal(
            case_id=case_id,
            task_type=task_type,
            task_name=task_def["name"],
            proposed_date="",
            proposed_start="",
            proposed_end="",
            resource_id=-1,
            resource_name="",
            resource_type="",
            reason="No weekly availability schedule configured.",
            bottleneck="Set up weekly availability for resources in the Resources page.",
        )

    # Surface older cases for the administrator's review.
    all_cases = list_cases(state_code, dist_code, court_no, **kwargs)
    older_pending = [
        c for c in all_cases
        if c.get("stage", "registered") == stage
        and c["id"] != case_id
        and (c["filing_date"], c["id"]) < (case["filing_date"], case_id)
    ]

    candidates = _available_slots(groups, availability, blocked,
                                  task_def["default_duration_minutes"], db_path)
    best_slot = next(candidates, None)
    alternative_slot = next(candidates, None) if best_slot else None

    if best_slot is None:
        return Proposal(
            case_id=case_id,
            task_type=task_type,
            task_name=task_def["name"],
            proposed_date="",
            proposed_start="",
            proposed_end="",
            resource_id=-1,
            resource_name="",
            resource_type="",
            reason="No available slots found in the next 30 days.",
            bottleneck="All slots are booked or blocked for the next 30 days.",
        )

    queue_note = ""
    if older_pending:
        queue_note = f" ({len(older_pending)} older case(s) at same stage in queue.)"

    alt_dict = None
    if alternative_slot:
        alt_dict = {
            "date": alternative_slot["date"],
            "start": alternative_slot["start_time"],
            "end": alternative_slot["end_time"],
            "resource": alternative_slot["resource_name"],
        }

    return Proposal(
        case_id=case_id,
        task_type=task_type,
        task_name=task_def["name"],
        proposed_date=best_slot["date"],
        proposed_start=best_slot["start_time"],
        proposed_end=best_slot["end_time"],
        resource_id=best_slot["resource_id"],
        resource_name=best_slot["resource_name"],
        resource_type=best_slot["resource_type"],
        reason=f"Earliest available {task_def['name'].lower()} slot.{queue_note}",
        alternative=alt_dict,
        days_to_action=best_slot["days_from_now"],
        resource_ids=best_slot["resource_ids"],
    )


def plan_queue(state_code, dist_code, court_no, *, now=None, db_path=None):
    """Plan each ready case in arrival order using a shared reservation calendar."""
    court = (state_code, dist_code, court_no)
    kw = {"db_path": db_path} if db_path else {}
    now = now or datetime.now()
    cases = list_cases(*court, **kw)
    resources = list_resources(*court, **kw)
    availability = get_court_availability(*court, **kw)
    blocked = list_blocked_periods(*court, **kw)
    occupied = defaultdict(list)
    for b in list_bookings(*court, from_date=now.date().isoformat(), **kw):
        occupied[b["resource_id"], b["booking_date"]].append(b)
    plan = {}
    stages = {"registered": "scrutiny", "scrutinized": "hearing"}
    for c in sorted(cases, key=lambda c: (c["ready_at"] or c["created_at"] or c["filing_date"], c["id"])):
        task = stages.get(c["stage"])
        if not task:
            continue
        definition = TASK_DEFINITIONS[task]
        kinds = definition["required_resources"]
        groups = [[r for r in resources if r["resource_type"] == kind] for kind in kinds]
        p = Proposal(c["id"], task, definition["name"], "", "", "", -1, "", "", "")
        plan[c["id"]] = p
        missing = [kind for kind, group in zip(kinds, groups) if not group]
        if missing:
            p.bottleneck = "Waiting for " + ", ".join(missing)
            continue
        slot = next(_available_slots(groups, availability, blocked, definition["default_duration_minutes"],
                                     db_path, occupied, now), None)
        if not slot:
            p.bottleneck = "No shared free time for " + " and ".join(kinds) + " in the next 30 days."
            continue
        p.proposed_date, p.proposed_start, p.proposed_end = slot["date"], slot["start_time"], slot["end_time"]
        p.resource_ids, p.resource_id = slot["resource_ids"], slot["resource_id"]
        p.resource_name, p.resource_type = slot["resource_name"], slot["resource_type"]
        p.reason = "Earliest available slot after earlier ready cases."
        for rid in p.resource_ids:
            occupied[rid, p.proposed_date].append(slot)
    return plan


def approve_proposal(proposal: Proposal, *, db_path=None) -> tuple[bool, str]:
    """Reserve the proposed slot and mark the task scheduled."""
    task_def = TASK_DEFINITIONS.get(proposal.task_type)
    if (task_def is None or not proposal.proposed_date or
            len(proposal.resource_ids) != len(task_def["required_resources"])):
        return False, "Cannot approve: no valid slot proposed."

    kwargs = {"db_path": db_path} if db_path else {}
    expected_stage = "registered" if proposal.task_type == "scrutiny" else "scrutinized"
    if datetime.fromisoformat(f"{proposal.proposed_date}T{proposal.proposed_start}") <= datetime.now():
        return False, "The proposed start time has passed. Request a new proposal."

    if not approve_case_booking(
        proposal.case_id, proposal.task_type, expected_stage,
        proposal.resource_ids, task_def["required_resources"],
        proposal.proposed_date, proposal.proposed_start, proposal.proposed_end, **kwargs,
    ):
        return False, "The case, roster, or booking availability changed. Request a new proposal."
    return True, f"Scheduled {proposal.task_name} with {proposal.resource_name}."
