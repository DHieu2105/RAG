"""Certificate selectors must narrow records before counting or presenting them."""

import pytest

from app.schemas.agent import LiveTool
from tests.test_data_coverage import ask, offline, portal_data, visible


def counts(response):
    return [row for table in response.tables if table.tool == LiveTool.CERTIFICATES for row in table.rows]


@pytest.mark.parametrize('subject', ['IELTS', 'TOEIC'])
def test_absent_named_certificate_has_zero_count_instead_of_all_records(portal_data, subject):
    response = ask(f'Tôi có bao nhiêu chứng chỉ {subject}?', portal_data)
    assert response.status == 'ok'
    assert counts(response) == [[0]]


@pytest.mark.parametrize('subject', ['IELTS', 'TOEIC'])
def test_specific_language_exam_does_not_include_other_certificates(portal_data, subject):
    for name in ['IELTS Academic', 'TOEIC Listening and Reading']:
        portal_data['certificates']['items'].append({
            'name': name, 'provider': 'Language Test Centre',
            'issued_date': '2026-01-10', 'score_or_level': 'Đạt', 'status': 'Đã xác thực',
        })
    response = ask(f'Chứng chỉ {subject} của tôi do ai cấp?', portal_data)
    body = visible(response)
    assert response.status == 'ok'
    assert subject in body and 'Language Test Centre' in body
    assert ('TOEIC' if subject == 'IELTS' else 'IELTS') not in body
    assert 'GDQP' not in body and 'CNTT' not in body


def test_subject_and_provider_are_intersected(portal_data):
    response = ask('Chứng chỉ tin học do Trung tâm GDQP-AN cấp cho tôi', portal_data)
    assert response.status == 'ok'
    assert not response.tables
    assert 'Không ghi nhận bản ghi' in response.answer


def test_provider_name_does_not_establish_the_certificate_subject(portal_data):
    portal_data['certificates']['items'] = [{
        'name': 'Chứng nhận hoạt động tình nguyện', 'provider': 'Trung tâm Tin học',
        'issued_date': '2026-01-10', 'score_or_level': 'Đạt', 'status': 'Đã xác thực',
    }]
    response = ask('Tôi có bao nhiêu chứng chỉ tin học?', portal_data)
    assert response.status == 'ok'
    assert counts(response) == [[0]]


def test_provider_mention_does_not_add_an_unrequested_subject_filter(portal_data):
    portal_data['certificates']['items'].append({
        'name': 'Chứng chỉ Ngoại ngữ B1', 'provider': 'Trung tâm Tin học',
        'issued_date': '2026-01-10', 'score_or_level': 'Đạt', 'status': 'Đã xác thực',
    })
    response = ask('Liệt kê chứng chỉ do Trung tâm Tin học cấp cho tôi', portal_data)
    body = visible(response)
    assert response.status == 'ok'
    assert 'CNTT' in body and 'Ngoại ngữ B1' in body
    assert 'Quốc phòng' not in body
