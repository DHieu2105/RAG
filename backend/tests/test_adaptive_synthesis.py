import json

from app.agent.synthesis import (
    LocalEvidence, build_public_evidence, render_local, render_local_policy, synthesize_public,
)


def _source(text, *, clause=5, page=16):
    return {"part": "2.1", "article": 7, "clauses": [clause], "page_start": page, "page_end": page, "evidence": [text]}


def _respond(package, claims, *, partial=False):
    raw = json.dumps({"claims": claims, "partial": partial}, ensure_ascii=False)
    return synthesize_public(package, lambda *_: raw, online=True, fast_answer=render_local_policy(package))


def test_provider_refusal_preserves_partial_prerequisite_evidence():
    source = _source("Việc đăng ký các học phần phải bảo đảm điều kiện tiên quyết của từng học phần.", clause=6)
    package = build_public_evidence("Học phần tiên quyết là gì?", [source], scoped_policy=False)
    answer = _respond(package, [])
    assert "chưa nêu định nghĩa đầy đủ" in answer["answer"]
    assert "bảo đảm điều kiện tiên quyết" in answer["answer"]
    assert answer["sources"][0]["page_start"] == 16
    assert answer["processing"]["generation_fallback_reason"] == "evidence_available"


def test_swapped_thresholds_and_dropped_exception_fall_back_to_original_clause():
    original = ("Khối lượng đăng ký trong học kỳ chính tối thiểu 12 tín chỉ và tối đa 27 tín chỉ, "
                "trường hợp sinh viên được miễn học phần do công nhận tín chỉ sẽ được xem xét riêng.")
    package = build_public_evidence("Giải thích quy định đăng ký tín chỉ học kỳ chính.", [_source(original)],
                                    scoped_policy=True)
    for claim in (
        "Khối lượng đăng ký tối thiểu 27 tín chỉ và tối đa 12 tín chỉ.",
        "Khối lượng đăng ký học kỳ chính tối thiểu 12 tín chỉ và tối đa 27 tín chỉ.",
    ):
        answer = _respond(package, [{"unit": 1, "text": claim, "quote": original}])
        assert "công nhận tín chỉ sẽ được xem xét riêng" in answer["answer"]
        assert "tối thiểu 27" not in answer["answer"]
        assert answer["processing"]["generation_mode"] == "fallback"


def test_verified_unit_survives_unverified_unit_without_false_citation():
    package = build_public_evidence("So sánh quy định đăng ký tín chỉ.", [
        _source("Khối lượng đăng ký học kỳ chính tối thiểu 12 tín chỉ."),
        _source("Sinh viên phải đáp ứng điều kiện tiên quyết của từng học phần.", clause=6),
    ], scoped_policy=True)
    answer = _respond(package, [
        {"unit": 1, "text": "Học kỳ chính cần đăng ký tối thiểu 12 tín chỉ.",
         "quote": package.units[0].text},
        {"unit": 2, "text": "Sinh viên được bỏ qua mọi điều kiện tiên quyết.",
         "quote": "Đoạn không có trong sổ tay."},
    ])
    assert "Học kỳ chính cần đăng ký tối thiểu 12 tín chỉ" in answer["answer"]
    assert "bỏ qua" not in answer["answer"]
    assert "phải đáp ứng điều kiện tiên quyết" in answer["answer"]
    assert answer["processing"]["generation_fallback_reason"] == "partial_verification"
    assert len(answer["sources"]) == 2


def test_private_or_simple_questions_never_reach_model():
    def unexpected(*_):
        raise AssertionError("External model must not be called")

    source = _source("GPA tối thiểu cần đạt là 2,0.")
    for question in ("Tôi có GPA 2,84 thì sao?", "Mức GPA bao nhiêu?"):
        package = build_public_evidence(question, [source], scoped_policy=False)
        fallback = render_local_policy(package)
        assert synthesize_public(package, unexpected, online=True, fast_answer=fallback) == fallback
    result = render_local(LocalEvidence("GPA cá nhân", "gpa_projection", ("5",), (),
                                        calculations=("GPA dự kiến là 2,84.",),
                                        assumptions=("Giả định các môn là học mới.",)))
    assert result == "GPA dự kiến là 2,84.\n\nGiả định các môn là học mới."


def test_equivalent_decimal_notation_preserves_grade_boundaries():
    excerpt = "Điểm trung bình học kỳ chính đạt dưới 1,0 thì sinh viên được cảnh báo học tập."
    package = build_public_evidence("Giải thích quy định cảnh báo học tập.", [
        {"part": "2.1", "article": 11, "clauses": [1], "page_start": 23, "evidence": [excerpt]},
    ], scoped_policy=True)
    for value, mode in (("1", "gemini"), ("1,1", "fallback")):
        answer = _respond(package, [{"unit": 1, "quote": excerpt, "text": excerpt.replace("1,0", value)}])
        assert answer["processing"]["generation_mode"] == mode
