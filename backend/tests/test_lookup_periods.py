"""Official attempts are selected within the requested academic period."""

import pytest

from app.schemas.agent import LiveTool
from tests.test_data_coverage import ask, attempt, offline, portal_data, visible


@pytest.mark.parametrize('period', ['năm nhất', 'năm học 2024–2025'])
def test_count_uses_attempts_inside_the_requested_year(portal_data, period):
    response = ask(f'Đếm số học phần có điểm cuối kỳ dưới 6 {period}?', portal_data)
    assert response.status == 'ok'
    rows = [row for table in response.tables if table.tool == LiveTool.GRADES for row in table.rows]
    assert rows == [[2]]


def test_filtered_year_does_not_use_a_later_improvement(portal_data):
    response = ask('Môn nào có điểm cuối kỳ dưới 6 năm học 2024–2025?', portal_data)
    body = visible(response)
    assert response.status == 'ok'
    assert 'EN101' in body and 'TE101' in body
    assert '7.8' not in body and 'MA101' not in body


def test_best_attempt_is_still_selected_within_the_requested_year(portal_data):
    improved = attempt('EN101', 'Tiếng Anh 1', 6.2, 2, gp=2.5, kind='improvement')
    portal_data['grades']['courses'].append(improved)
    portal_data['grades']['semesters'].append({
        'number': 2, 'label': 'Kỳ 2', 'year': 1, 'academic_year': '2024–2025',
        'semester_in_year': 2, 'status': 'completed', 'gpa': 2.5,
        'earned_credits': 0, 'courses': [improved],
    })
    response = ask('Đếm số học phần có điểm cuối kỳ dưới 6 năm học 2024–2025?', portal_data)
    assert response.status == 'ok'
    rows = [row for table in response.tables if table.tool == LiveTool.GRADES for row in table.rows]
    assert rows == [[1]]
