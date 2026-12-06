"""Cross-layer coverage of the public student data read contract.

These fixtures describe adapter responses, independently of query wording. Adding
a validated field must also make it addressable in the lookup catalogue; dropping
an existing response field must not silently erase it during validation.
"""

from copy import deepcopy
from typing import get_args

import pytest
from pydantic import BaseModel, ValidationError

from app.agent.data_catalog import DEFAULTS, FIELDS, SUMMARY_FIELDS
from app.agent.live_data import MODELS
from app.agent.student_api import RESOURCES
from app.schemas.agent import LiveTool as T


PROFILE = {
    "id": "SV-DEMO-03", "display_name": "Sinh viên kiểm thử", "program": "Hệ thống thông tin",
    "cohort": "2024", "group": "CNTT-03", "birth_date": "2006-09-16", "gender": "Nữ",
    "email": "student@example.test", "phone": "0900000000", "address": "Địa chỉ kiểm thử",
    "citizen_id": "000000000003", "bank_account": "000000000123", "advisor_name": "Cố vấn kiểm thử",
    "admission_year": 2024, "year": 3, "academic_year": "2026–2027", "current_term": 5,
    "semester_in_year": 1, "completed_semesters": 4, "status": "Đang học",
}
COURSE = {
    "code": "IT201", "course": "Cơ sở dữ liệu", "credits": 3, "prerequisites": ["PR102"],
    "kind": "required", "term_number": 3, "year": 2, "planned_term": 3,
    "unmet_prerequisites": [], "progress": "passed", "official_score": 7.2,
}
ATTEMPT = {
    "id": "IT201-3-1", "code": "IT201", "course": "Cơ sở dữ liệu", "credits": 3,
    "prerequisites": ["PR102"], "kind": "required", "term_number": 3, "year": 2,
    "term": "2025–2026 · HK1 · Kỳ 3", "academic_year": "2025–2026", "letter": "B",
    "grade_point": 3.0, "attempt_type": "first", "score": 7.2, "passed": True,
    "components": {"attendance": 8.0, "midterm": 7.0, "final": 7.1},
}
SEMESTER = {
    "number": 3, "label": "2025–2026 · HK1 · Kỳ 3", "academic_year": "2025–2026",
    "year": 2, "semester_in_year": 1, "starts_on": "2025-08-24", "status": "completed",
    "gpa": 3.0, "earned_credits": 3, "attempted_credits": 3,
    "cumulative_gpa": 2.5, "cumulative_credits": 35, "courses": [ATTEMPT],
}
EVENT = {
    "date": "2026-12-07", "start": "08:00:00", "end": "09:45:00", "code": "IT201",
    "course": "Cơ sở dữ liệu", "room": "A203", "term_number": 5,
    "academic_year": "2026–2027", "semester_in_year": 1,
}
TUITION_TERM = {
    "term": "Kỳ 4", "term_number": 4, "charge_vnd": 9200000,
    "paid_vnd": 8920000, "balance_vnd": 280000, "due_date": "2026-05-10",
}
CONTRACT_PAYLOADS = {
    T.PROFILE: PROFILE,
    T.GRADES: {
        "gpa": 2.5, "earned_credits": 35, "term": "Kỳ 5", "current_term": 5,
        "latest_completed_term": "Kỳ 4", "semester_gpa": 3.0,
        "courses": [ATTEMPT], "semesters": [SEMESTER],
    },
    T.SCHEDULE: {"entries": [EVENT], "history": [EVENT]},
    T.EXAMS: {"entries": [EVENT], "history": [EVENT]},
    T.TUITION: {
        "term": "Kỳ 5", "balance_vnd": 700000, "current_term": 5, "term_number": 5,
        "due_date": "2026-12-31", "history": [TUITION_TERM],
    },
    T.TRAINING: {
        "term": "Kỳ 4", "term_number": 4, "score": 87,
        "history": [{"term": "Kỳ 3", "term_number": 3, "score": 75}],
    },
    T.CURRICULUM: {"program": "Hệ thống thông tin", "required_credits": 128,
                   "current_term": 5, "courses": [COURSE]},
    T.GRADUATION: {
        "earned_credits": 64, "required_credits": 128, "remaining_credits": 64,
        "requirements": ["Hoàn thành chuẩn ngoại ngữ"], "missing_required": [COURSE],
        "standards": [{"label": "Ngoại ngữ", "completed": False}],
        "assessment": {"target_gpa": 3.2, "remaining_gpa_required": 3.619},
        "current_term": 5, "standard_terms": 8, "expected_credits": 64,
        "overdue_required": ["IT201"], "official_gpa": 2.78,
    },
    T.ANNOUNCEMENTS: {
        "titles": ["Kế hoạch đăng ký"],
        "items": [{"title": "Kế hoạch đăng ký", "category": "academic", "date": "2026-12-06"}],
    },
    T.AWARDS: {"items": [{"term_number": 3, "term": "Kỳ 3", "title": "Học bổng", "amount_vnd": 4500000}]},
    T.WARNINGS: {"items": [{"term_number": 1, "term": "Kỳ 1", "title": "Cảnh báo học tập",
                           "status": "Đã theo dõi sau kỳ học lại"}]},
    T.DECISIONS: {"items": [{"decision_no": "QD-01", "date": "2026-11-15", "title": "Công nhận",
                            "category": "academic", "status": "Hiệu lực"}]},
    T.CERTIFICATES: {"items": [{"name": "Ngoại ngữ", "provider": "Trung tâm kiểm thử",
                               "issued_date": "2026-10-01", "score_or_level": "B1", "status": "Đã duyệt"}]},
    T.REGISTRATION: {
        "plans": {"major": [["SE", "Kỹ thuật phần mềm"]], "orientation": [["APP", "Ứng dụng"]]},
        "selections": {"major": {"code": "SE", "date": "2026-12-06"}, "orientation": None},
    },
}


def _nested_model(annotation):
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    return next((child for arg in get_args(annotation) if (child := _nested_model(arg))), None)


def _leaf_paths(model, prefix=()):
    model.model_rebuild()
    for name, definition in model.model_fields.items():
        path = (*prefix, name)
        nested = _nested_model(definition.annotation)
        if nested:
            yield from _leaf_paths(nested, path)
        else:
            yield path


def _lookup_keys(tool, path):
    # The adapter intentionally turns registration maps and tuples into rows.
    if tool == T.REGISTRATION and path == ("plans",):
        return {"plan", "code", "name"}
    if tool == T.REGISTRATION and path in (("selections", "code"), ("selections", "date")):
        return {"plan", path[-1], "selected"}
    if tool == T.GRADES and path == ("semesters", "number"):
        return {"term_number"}
    if tool == T.GRADUATION and path == ("requirements",):
        return {"requirement"}
    if tool == T.ANNOUNCEMENTS and path == ("titles",):
        return {"title"}
    # Collection envelopes and component/assessment objects are flattened;
    # their leaf names, including Semester.label, remain public query fields.
    return {path[-1]}


def _assert_retains(expected, actual, path=""):
    if isinstance(expected, dict):
        for key, value in expected.items():
            assert key in actual, f"Validation dropped {path}{key}"
            _assert_retains(value, actual[key], f"{path}{key}.")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, value in enumerate(expected):
            _assert_retains(value, actual[i], f"{path}{i}.")
    else:
        assert actual == expected, path


def test_all_fourteen_resources_have_an_adapter_model_and_query_catalogue():
    assert len(T) == 14
    assert set(FIELDS) == set(T) == set(MODELS) == set(RESOURCES) == set(CONTRACT_PAYLOADS)
    assert set(DEFAULTS) == set(T)
    assert len({r.path for r in RESOURCES.values()}) == 14
    assert all(r.scope == f"{r.path}:read" for r in RESOURCES.values())


@pytest.mark.parametrize("tool", list(T))
def test_every_validated_leaf_is_addressable_in_the_query_catalogue(tool):
    missing = {
        ".".join(path): sorted(_lookup_keys(tool, path) - FIELDS[tool].keys())
        for path in _leaf_paths(MODELS[tool])
        if _lookup_keys(tool, path) - FIELDS[tool].keys()
    }
    assert not missing, f"{tool}: validated fields would be inaccessible: {missing}"


@pytest.mark.parametrize("tool", list(T))
def test_existing_adapter_response_fields_survive_validation(tool):
    data = MODELS[tool].model_validate(deepcopy(CONTRACT_PAYLOADS[tool]))
    _assert_retains(CONTRACT_PAYLOADS[tool], data.model_dump(mode="json", exclude_unset=True))


def test_catalogue_defaults_and_summary_fields_reference_addressable_fields():
    for tool in T:
        assert set(DEFAULTS[tool]) <= FIELDS[tool].keys(), tool
        assert SUMMARY_FIELDS.get(tool, set()) <= FIELDS[tool].keys(), tool
        assert all(label and phrases for label, phrases in FIELDS[tool].values()), tool


def test_optional_private_profile_fields_are_retained_only_when_supplied():
    private = {key: PROFILE[key] for key in (
        "gender", "email", "phone", "address", "citizen_id", "bank_account", "advisor_name"
    )}
    complete = MODELS[T.PROFILE].model_validate(PROFILE).model_dump(mode="json", exclude_unset=True)
    assert {key: complete[key] for key in private} == private
    minimal = MODELS[T.PROFILE].model_validate({
        "display_name": "Sinh viên", "program": "CNTT", "cohort": "2026"
    }).model_dump(mode="json", exclude_unset=True)
    assert not (private.keys() & minimal.keys())


@pytest.mark.parametrize("tool", [T.AWARDS, T.WARNINGS, T.DECISIONS, T.CERTIFICATES])
def test_record_history_distinguishes_explicitly_empty_from_absent_or_null(tool):
    assert MODELS[tool].model_validate({"items": []}).items == []
    for incomplete in ({}, {"items": None}):
        with pytest.raises(ValidationError):
            MODELS[tool].model_validate(incomplete)


@pytest.mark.parametrize("tool,path", [
    (T.GRADES, ("earned_credits",)),
    (T.GRADES, ("courses", 0, "score")),
    (T.GRADES, ("courses", 0, "credits")),
    (T.GRADES, ("semesters", 0, "earned_credits")),
    (T.TUITION, ("balance_vnd",)),
    (T.TUITION, ("history", 0, "balance_vnd")),
    (T.TRAINING, ("history", 0, "score")),
    (T.AWARDS, ("items", 0, "amount_vnd")),
])
def test_null_required_measurements_are_invalid_instead_of_becoming_zero(tool, path):
    payload = deepcopy(CONTRACT_PAYLOADS[tool])
    target = payload
    for segment in path[:-1]:
        target = target[segment]
    target[path[-1]] = None
    with pytest.raises(ValidationError):
        MODELS[tool].model_validate(payload)


@pytest.mark.parametrize("tool,updates", [
    (T.GRADES, {"gpa": None, "semester_gpa": None}),
    (T.TRAINING, {"score": None}),
    (T.PROFILE, {"year": None, "completed_semesters": None, "birth_date": None}),
])
def test_unknown_optional_values_stay_unknown(tool, updates):
    payload = {**CONTRACT_PAYLOADS[tool], **updates}
    retained = MODELS[tool].model_validate(payload).model_dump(mode="json", exclude_unset=True)
    assert all(key in retained and retained[key] is None for key in updates)


def test_unpublished_course_components_are_not_fabricated_as_zero():
    payload = deepcopy(CONTRACT_PAYLOADS[T.GRADES])
    payload["semesters"][0]["courses"] = [{
        "code": "IT204", "course": "Khai phá dữ liệu", "credits": 3,
        "score": None, "grade_point": None, "passed": None,
        "components": {"attendance": 7.5, "midterm": None, "final": None},
    }]
    course = MODELS[T.GRADES].model_validate(payload).semesters[0].courses[0]
    assert course.score is None and course.grade_point is None and course.passed is None
    assert course.components.attendance == 7.5
    assert course.components.midterm is None and course.components.final is None
