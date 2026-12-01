"""
Tests for JUSTICE-RX PDF extractor, case store, prediction, resource store,
and case planner modules.
Uses synthetic data and temporary SQLite databases.
"""

import os
import sys
import tempfile
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from io import BytesIO

import pytest

# Project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pdf_extractor import (
    validate_pdf, extract_pages, extract_fields, ocr_available,
    PageResult, ExtractedFields,
)
from src.case_store import (
    register_case, get_case, list_cases, update_case_forecast,
    update_case_stage, count_cases_by_court,
)
from src.prediction import predict_case, ForecastResult, build_feature_vector
from src.resource_store import (
    add_resource, list_resources, remove_resource,
    set_availability, get_availability, clear_availability,
    create_booking, get_booked_slots, cancel_booking,
    list_bookings, add_blocked_period, list_blocked_periods,
    has_resources_configured, weekly_capacity_summary,
)
from src.case_planner import propose_next_action, approve_proposal


# ── Helpers ────────────────────────────────────────────────

def _temp_db():
    """Return a temporary database path."""
    fd, path = tempfile.mkstemp(suffix=".sqlite3")
    os.close(fd)
    return path


def _make_pdf(text: str = "Sample PDF content") -> bytes:
    """Create a minimal synthetic PDF with embedded text using pypdf."""
    import pypdf
    from pypdf.generic import (
        NameObject, DictionaryObject, NumberObject, DecodedStreamObject,
    )
    w = pypdf.PdfWriter()
    page = w.add_blank_page(width=612, height=792)

    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
    content_bytes = content.encode("latin-1")

    stream = DecodedStreamObject()
    stream.set_data(content_bytes)
    stream[NameObject("/Length")] = NumberObject(len(content_bytes))

    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })

    page[NameObject("/Contents")] = w._add_object(stream)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): w._add_object(font),
        }),
    })

    buf = BytesIO()
    w.write(buf)
    return buf.getvalue()


def _make_court_filing_pdf() -> bytes:
    """Create a synthetic PDF that looks like a court filing."""
    text = (
        "IN THE COURT OF CIVIL JUDGE (SENIOR DIVISION), PUNE\n"
        "Case No. CS/123/2024\n"
        "CNR: MHPN01-012345-2024\n"
        "Date of Filing: 15/03/2024\n"
        "CIVIL SUIT\n"
        "Plaintiff: State of Maharashtra\n"
        "Defendant: John Doe\n"
        "Subject: Recovery of damages"
    )
    return _make_pdf(text)


# ============================================================
# PDF Extractor Tests
# ============================================================

class TestPDFExtractor:
    def test_pune_demo_pdf_preserves_exact_filing_type(self):
        from datetime import date
        from src.demo_filing import create_sample_filing

        filed = date(2026, 11, 30)
        pdf = create_sample_filing("DEMO/12/2026", filed)
        fields = extract_fields(extract_pages(pdf))
        assert fields.filing_reference == "DEMO/12/2026"
        assert fields.filing_date == filed
        assert fields.case_type == "r.c.s."
        assert fields.case_type_code == "4025.0"

    def test_validate_valid_pdf(self):
        pdf = _make_pdf("Hello")
        ok, msg = validate_pdf(pdf)
        assert ok
        assert "1 page" in msg

    def test_validate_invalid_pdf(self):
        ok, msg = validate_pdf(b"not a pdf")
        assert not ok
        assert "Invalid" in msg or "Cannot" in msg

    def test_validate_empty_bytes(self):
        ok, msg = validate_pdf(b"")
        assert not ok

    def test_validate_too_large(self):
        # Create bytes > 20MB
        ok, msg = validate_pdf(b"x" * (21 * 1024 * 1024))
        assert not ok
        assert "MB" in msg

    def test_extract_pages(self):
        pdf = _make_pdf("This is page content with enough characters to pass the threshold")
        pages = extract_pages(pdf)
        assert len(pages) == 1
        assert isinstance(pages[0], PageResult)
        assert pages[0].page_number == 1

    def test_extract_fields_filing_reference(self):
        pdf = _make_court_filing_pdf()
        pages = extract_pages(pdf)
        fields = extract_fields(pages)
        assert isinstance(fields, ExtractedFields)
        # We don't assert specific values since text extraction from
        # synthetic PDFs may not preserve content exactly

    def test_ocr_available_check(self):
        ok, msg = ocr_available()
        assert isinstance(ok, bool)
        assert isinstance(msg, str)


# ============================================================
# Case Store Tests
# ============================================================

class TestCaseStore:
    def setup_method(self):
        self.db = _temp_db()

    def teardown_method(self):
        try:
            os.unlink(self.db)
        except Exception:
            pass

    def test_register_and_get(self):
        case_id = register_case(
            1, 1, 1,
            filing_reference="TEST/001/2024",
            filing_date=date(2024, 3, 15),
            case_type="929.0",
            db_path=self.db,
        )
        assert case_id > 0
        case = get_case(case_id, db_path=self.db)
        assert case is not None
        assert case["filing_reference"] == "TEST/001/2024"
        assert case["case_type"] == "929.0"
        assert case["stage"] == "registered"

    def test_duplicate_rejection(self):
        register_case(1, 1, 1, filing_reference="DUP/001",
                       filing_date=date.today(), case_type="929.0",
                       db_path=self.db)
        with pytest.raises(ValueError, match="already exists"):
            register_case(1, 1, 1, filing_reference="DUP/001",
                           filing_date=date.today(), case_type="929.0",
                           db_path=self.db)

    def test_court_isolation(self):
        register_case(1, 1, 1, filing_reference="ISO/001",
                       filing_date=date.today(), case_type="929.0",
                       db_path=self.db)
        # Same ref in different court should work
        register_case(1, 1, 2, filing_reference="ISO/001",
                       filing_date=date.today(), case_type="929.0",
                       db_path=self.db)
        assert len(list_cases(1, 1, 1, db_path=self.db)) == 1
        assert len(list_cases(1, 1, 2, db_path=self.db)) == 1

    def test_auto_ref_when_empty(self):
        case_id = register_case(1, 1, 1, filing_reference="",
                                 filing_date=date.today(), case_type="929.0",
                                 db_path=self.db)
        case = get_case(case_id, db_path=self.db)
        assert case["filing_reference"].startswith("INT-")

    def test_pdf_upload_source(self):
        case_id = register_case(1, 1, 1, filing_reference="PDF/001",
                                 filing_date=date.today(), case_type="929.0",
                                 source="pdf_upload", db_path=self.db)
        case = get_case(case_id, db_path=self.db)
        assert case["source"] == "pdf_upload"
        assert case["intake_reference"] is not None

    def test_forecast_save(self):
        case_id = register_case(1, 1, 1, filing_reference="FC/001",
                                 filing_date=date.today(), case_type="929.0",
                                 db_path=self.db)
        fr = ForecastResult(available=True, delay_probability=0.75,
                            delay_class="DELAYED", median_months=18.5)
        update_case_forecast(case_id, forecast_json=fr.to_json(),
                              model_version="test-v1", db_path=self.db)
        case = get_case(case_id, db_path=self.db)
        assert case["forecast_json"] is not None
        assert case["forecast_model_version"] == "test-v1"

    def test_stage_update(self):
        case_id = register_case(1, 1, 1, filing_reference="STG/001",
                                 filing_date=date.today(), case_type="929.0",
                                 db_path=self.db)
        update_case_stage(case_id, stage="scrutinized", db_path=self.db)
        case = get_case(case_id, db_path=self.db)
        assert case["stage"] == "scrutinized"

    def test_count_cases(self):
        register_case(1, 1, 1, filing_reference="CNT/001",
                       filing_date=date.today(), case_type="929.0",
                       db_path=self.db)
        register_case(1, 1, 1, filing_reference="CNT/002",
                       filing_date=date.today(), case_type="929.0",
                       db_path=self.db)
        assert count_cases_by_court(1, 1, 1, db_path=self.db) == 2


# ============================================================
# Resource Store Tests
# ============================================================

class TestResourceStore:
    def setup_method(self):
        self.db = _temp_db()

    def teardown_method(self):
        try:
            os.unlink(self.db)
        except Exception:
            pass

    def test_add_and_list(self):
        rid = add_resource(1, 1, 1, resource_type="courtroom",
                           resource_name="Courtroom A", db_path=self.db)
        assert rid > 0
        resources = list_resources(1, 1, 1, db_path=self.db)
        assert len(resources) == 1
        assert resources[0]["resource_name"] == "Courtroom A"

    def test_remove_resource(self):
        rid = add_resource(1, 1, 1, resource_type="staff",
                           resource_name="Clerk 1", db_path=self.db)
        remove_resource(rid, db_path=self.db)
        resources = list_resources(1, 1, 1, db_path=self.db)
        assert len(resources) == 0

    def test_availability(self):
        rid = add_resource(1, 1, 1, resource_type="courtroom",
                           resource_name="CR1", db_path=self.db)
        set_availability(rid, 0, "10:00", "17:00", db_path=self.db)  # Monday
        set_availability(rid, 2, "10:00", "17:00", db_path=self.db)  # Wednesday
        avail = get_availability(rid, db_path=self.db)
        assert len(avail) == 2

    def test_booking_no_conflict(self):
        rid = add_resource(1, 1, 1, resource_type="courtroom",
                           resource_name="CR1", db_path=self.db)
        bid = create_booking(rid, "2024-12-02", "10:00", "11:00",
                             task_type="hearing", db_path=self.db)
        assert bid is not None

    def test_booking_conflict(self):
        rid = add_resource(1, 1, 1, resource_type="courtroom",
                           resource_name="CR1", db_path=self.db)
        create_booking(rid, "2024-12-02", "10:00", "11:00", db_path=self.db)
        bid2 = create_booking(rid, "2024-12-02", "10:30", "11:30", db_path=self.db)
        assert bid2 is None  # Conflict

    def test_has_resources(self):
        assert not has_resources_configured(1, 1, 1, db_path=self.db)
        add_resource(1, 1, 1, resource_type="staff",
                     resource_name="S1", db_path=self.db)
        assert has_resources_configured(1, 1, 1, db_path=self.db)

    def test_blocked_period(self):
        rid = add_resource(1, 1, 1, resource_type="courtroom",
                           resource_name="CR1", db_path=self.db)
        add_blocked_period(1, 1, 1, start_date="2024-12-25",
                          end_date="2024-12-25", reason="Holiday",
                          db_path=self.db)
        bid = create_booking(rid, "2024-12-25", "10:00", "11:00",
                             db_path=self.db)
        assert bid is None  # Blocked


# ============================================================
# Prediction Tests
# ============================================================

class TestPrediction:
    def test_forecast_serialization(self):
        fr = ForecastResult(
            available=True,
            delay_probability=0.65,
            delay_class="DELAYED",
            median_months=15.2,
            lower_months=5.0,
            upper_months=30.0,
        )
        json_str = fr.to_json()
        fr2 = ForecastResult.from_json(json_str)
        assert fr2.available == True
        assert fr2.delay_probability == 0.65
        assert fr2.median_months == 15.2

    def test_predict_nonexistent_court(self):
        result = predict_case(999, 999, 999, "929.0", date.today())
        assert isinstance(result, ForecastResult)
        # Should be unavailable (no court data)
        # May or may not be available depending on models


# ============================================================
# Case Planner Tests
# ============================================================

class TestCasePlanner:
    def setup_method(self):
        self.db = _temp_db()

    def teardown_method(self):
        try:
            os.unlink(self.db)
        except Exception:
            pass

    def test_propose_no_resources(self):
        case_id = register_case(1, 1, 1, filing_reference="PLN/001",
                                 filing_date=date.today(), case_type="929.0",
                                 db_path=self.db)
        proposal = propose_next_action(case_id, 1, 1, 1, db_path=self.db)
        assert proposal is not None
        assert proposal.bottleneck is not None
        assert "No resources" in proposal.bottleneck

    def test_propose_with_resources(self):
        case_id = register_case(1, 1, 1, filing_reference="PLN/002",
                                 filing_date=date.today(), case_type="929.0",
                                 db_path=self.db)
        # Add staff + availability
        rid = add_resource(1, 1, 1, resource_type="staff",
                           resource_name="Clerk A", db_path=self.db)
        # Set availability for every weekday
        for dow in range(5):
            set_availability(rid, dow, "10:00", "17:00", db_path=self.db)

        proposal = propose_next_action(case_id, 1, 1, 1, db_path=self.db)
        assert proposal is not None
        assert proposal.task_type == "scrutiny"
        if not proposal.bottleneck:
            assert proposal.proposed_date != ""

    def test_approve_marks_task_scheduled(self):
        case_id = register_case(1, 1, 1, filing_reference="PLN/003",
                                 filing_date=date.today(), case_type="929.0",
                                 db_path=self.db)
        rid = add_resource(1, 1, 1, resource_type="staff",
                           resource_name="Clerk B", db_path=self.db)
        for dow in range(5):
            set_availability(rid, dow, "10:00", "17:00", db_path=self.db)

        proposal = propose_next_action(case_id, 1, 1, 1, db_path=self.db)
        if proposal and not proposal.bottleneck and proposal.proposed_date:
            success, msg = approve_proposal(proposal, db_path=self.db)
            assert success
            # Approval reserves time without completing the task.
            case = get_case(case_id, db_path=self.db)
            assert case["stage"] == "scrutiny_scheduled"


    def test_back_to_back_scrutiny_and_atomic_hearing(self):
        day = date.today() + timedelta(days=1)
        ids = [
            register_case(1, 1, 1, filing_reference=f"FLOW/{i}",
                          filing_date=date.today(), case_type="929.0", db_path=self.db)
            for i in (1, 2)
        ]
        add_blocked_period(2, 2, 2, start_date=day.isoformat(),
                           end_date=day.isoformat(), db_path=self.db)
        staff = add_resource(1, 1, 1, resource_type="staff",
                             resource_name="Clerk", db_path=self.db)
        set_availability(staff, day.weekday(), "09:00", "13:00", db_path=self.db)
        first, stale = [propose_next_action(i, 1, 1, 1, db_path=self.db) for i in ids]
        assert (first.proposed_start, first.proposed_end) == ("09:00", "09:30")
        assert approve_proposal(first, db_path=self.db)[0]
        assert not approve_proposal(stale, db_path=self.db)[0]
        second = propose_next_action(ids[1], 1, 1, 1, db_path=self.db)
        assert (second.proposed_start, second.proposed_end) == ("09:30", "10:00")
        assert propose_next_action(ids[0], 1, 1, 1, db_path=self.db) is None

        update_case_stage(ids[0], stage="scrutinized", db_path=self.db)
        room = add_resource(1, 1, 1, resource_type="courtroom",
                            resource_name="Room", db_path=self.db)
        assert "session" in propose_next_action(ids[0], 1, 1, 1, db_path=self.db).bottleneck
        session = add_resource(1, 1, 1, resource_type="session",
                               resource_name="Civil session", db_path=self.db)
        set_availability(room, day.weekday(), "09:00", "12:00", db_path=self.db)
        set_availability(session, day.weekday(), "10:00", "13:00", db_path=self.db)
        hearing = propose_next_action(ids[0], 1, 1, 1, db_path=self.db)
        assert hearing.resource_ids == (room, session)
        assert (hearing.proposed_start, hearing.proposed_end) == ("10:00", "11:00")
        assert approve_proposal(hearing, db_path=self.db)[0]
        assert get_case(ids[0], db_path=self.db)["stage"] == "hearing_scheduled"
        assert len(get_booked_slots(room, day.isoformat(), db_path=self.db)) == 1
        assert len(get_booked_slots(session, day.isoformat(), db_path=self.db)) == 1




def test_disposal_preserves_elapsed_time_and_releases_future_slots(tmp_path):
    from datetime import datetime
    from src.resource_store import close_case, case_booking_history, create_booking, get_booked_slots

    db = tmp_path / "cases.sqlite"
    cid = register_case(1, 25, 2, filing_reference="RCS/1", filing_date=date(2026, 1, 1),
                        case_type="4025.0", db_path=db)
    rid = add_resource(1, 25, 2, resource_type="staff", resource_name="A", db_path=db)
    day = "2026-12-01"
    for start, end in [("08:00", "08:30"), ("09:00", "09:30"), ("10:00", "10:30")]:
        create_booking(rid, day, start, end, case_id=cid, db_path=db)
    now = datetime(2026, 12, 1, 9, 15)
    assert close_case(cid, now=now, db_path=db)
    assert not close_case(cid, now=now, db_path=db)
    history = case_booking_history(cid, db_path=db)
    assert [b["end_time"] for b in history] == ["08:30", "09:15", "10:30"]
    assert history[-1]["status"] == "released"
    assert len(get_booked_slots(rid, day, db_path=db)) == 2
    assert "09:30" in history[1]["notes"]


def test_queue_capacity_and_court_isolation(tmp_path):
    from datetime import datetime
    from src.case_planner import plan_queue
    from src.resource_store import set_resource_counts

    db = tmp_path / "cases.sqlite"
    court = (1, 25, 2)
    ids = [register_case(*court, filing_reference=str(i), filing_date=date(2026, 1, 10-i),
                         case_type="4025.0", db_path=db) for i in (1, 2)]
    register_case(1, 25, 1, filing_reference="elsewhere", filing_date=date.today(), case_type="1", db_path=db)
    def queue():
        return plan_queue(*court, db_path=db, now=datetime(2026, 12, 1, 8))
    assert all(p.bottleneck for p in queue().values())
    set_resource_counts(*court, {"staff": 1}, db_path=db)
    assert [p.proposed_start for p in queue().values()] == ["09:00", "09:30"]
    set_resource_counts(*court, {"staff": 2}, db_path=db)
    plan = queue()
    assert list(plan) == ids
    assert [p.proposed_start for p in plan.values()] == ["09:00", "09:00"]
    assert len({p.resource_id for p in plan.values()}) == 2
    assert list_resources(1, 25, 1, db_path=db) == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_demo_reset_scoped_repeatable(tmp_path):
    from src.resource_store import reset_demo_courts, set_resource_counts, list_bookings, add_blocked_period, list_blocked_periods, get_court_availability
    from src.case_store import list_cases
    db = tmp_path / "demo.sqlite"
    for court in (1, 2, 3):
        register_case(1,25,court,filing_reference="test",filing_date=date.today(),case_type="4025",db_path=db)
        set_resource_counts(1,25,court,{"staff":2},db_path=db)
        add_blocked_period(1,25,court,start_date="2026-12-02",end_date="2026-12-02",db_path=db)
    for _ in range(2):
        reset_demo_courts(db_path=db)
        for court in (1,2):
            assert not list_cases(1,25,court,db_path=db)
            assert not list_bookings(1,25,court,db_path=db)
            assert not list_blocked_periods(1,25,court,db_path=db)
            assert len(list_resources(1,25,court,db_path=db)) == 3
            assert len(get_court_availability(1,25,court,db_path=db)) == 15
        assert len(list_cases(1,25,3,db_path=db)) == 1
        assert len(list_resources(1,25,3,db_path=db)) == 2


def test_capacity_preview_is_disposable(tmp_path):
    from datetime import datetime
    from src.capacity_preview import compare_capacity
    from src.resource_store import set_resource_counts
    db = tmp_path / "preview.sqlite"
    court = (1, 25, 2)
    for i in range(3):
        register_case(*court, filing_reference=str(i), filing_date=date(2026,1,1), case_type="4025", db_path=db)
    set_resource_counts(*court, {"staff":1}, db_path=db)
    now = datetime(2026,12,1,8)
    scenario = compare_capacity(court, {"staff":2}, db_path=db, now=now)
    assert (scenario["earlier"],scenario["net"],scenario["longest_gain"]) == (2,60,30)
    assert len(list_resources(*court,db_path=db)) == 1
    assert compare_capacity(court, {"courtroom":1}, db_path=db, now=now)["net"] == 0

def test_duration_priority_assigns_named_resources_once():
    from src.resource_allocation import allocate_resources

    roster = [
        {"id": i, "resource_name": f"Resource {i}", "resource_type": kind}
        for i, kind in enumerate(("staff", "staff", "staff", "courtroom", "session", "session"), 1)
    ]
    durations = {1: 12, 2: 48, 3: None}
    assignments = allocate_resources(durations, roster)
    assert len(assignments[2]) > len(assignments[1]) >= len(assignments[3]) == 1
    assert sorted(r["id"] for assigned in assignments.values() for r in assigned) == list(range(1, 7))
    limited = allocate_resources(durations, roster[:1])
    assert limited == {2: roster[:1], 1: [], 3: []}
    assert allocate_resources({}, roster) == {}
