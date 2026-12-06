"""Calendar phrases resolve to bounded dates in the student's Vietnam timezone."""

from datetime import date, datetime

import pytest

from app.agent import data_queries
from app.agent.analysis_requests import fold


def freeze(monkeypatch, instant="2026-12-06T03:00:00+00:00"):
    frozen = datetime.fromisoformat(instant)

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return frozen.astimezone(tz) if tz else frozen.replace(tzinfo=None)

    monkeypatch.setattr(data_queries, "datetime", FrozenDatetime)


@pytest.fixture(autouse=True)
def frozen_date(monkeypatch):
    freeze(monkeypatch)


def dates(question):
    return data_queries._dates(fold(question))


@pytest.mark.parametrize("phrase, expected", [
    ("ngày kia tôi học gì", "2026-12-08"),
    ("lịch học ngày mốt", "2026-12-08"),
    ("mốt tôi học môn gì", "2026-12-08"),
    ("lịch học mốt?", "2026-12-08"),
    ("sáng mốt tôi học gì", "2026-12-08"),
    ("hôm kia có lịch học gì", "2026-12-04"),
    ("hôm qua tôi học gì", "2026-12-05"),
    ("lịch học hôm nay", "2026-12-06"),
    ("sáng nay tôi học gì", "2026-12-06"),
    ("chiều nay tôi học gì", "2026-12-06"),
    ("tối nay có tiết nào", "2026-12-06"),
    ("lịch học ngày mai", "2026-12-07"),
    ("chiều mai học môn gì", "2026-12-07"),
])
def test_spoken_relative_days(phrase, expected):
    target = date.fromisoformat(expected)
    assert dates(phrase) == (target, target, None)


@pytest.mark.parametrize("phrase, expected", [
    ("sau 2 ngày tôi học gì", "2026-12-08"),
    ("2 ngày nữa tôi học gì", "2026-12-08"),
    ("lịch học 3 ngày sau", "2026-12-09"),
    ("cách đây 3 ngày tôi học gì", "2026-12-03"),
    ("lịch học 3 ngày trước", "2026-12-03"),
    ("sau một ngày tôi học gì", "2026-12-07"),
    ("hai ngày nữa tôi học gì", "2026-12-08"),
    ("cách đây một ngày tôi học gì", "2026-12-05"),
    ("0 ngày nữa tôi học gì", "2026-12-06"),
    ("sau 366 ngày tôi học gì", "2027-12-07"),
])
def test_numeric_relative_days_are_exact_offsets(phrase, expected):
    target = date.fromisoformat(expected)
    assert dates(phrase) == (target, target, None)


@pytest.mark.parametrize("phrase", [
    "sau 367 ngày tôi học gì", "cách đây 999999999999999999999 ngày tôi học gì",
    "lịch học -2 ngày nữa", "sau -1 ngày tôi học gì", "sau 1.5 ngày tôi học gì",
    "lịch học 1,5 ngày nữa",
])
def test_invalid_day_offsets_request_clarification(phrase):
    start, end, error = dates(phrase)
    assert start is None and end is None
    assert error and "0 đến 366" in error


@pytest.mark.parametrize("instant, phrase, expected", [
    ("2026-12-31T03:00:00+00:00", "ngày kia", "2027-01-02"),
    ("2027-01-01T03:00:00+00:00", "hôm kia", "2026-12-30"),
    ("2024-02-28T03:00:00+00:00", "ngày mai", "2024-02-29"),
    ("2024-02-28T03:00:00+00:00", "ngày kia", "2024-03-01"),
    ("2024-03-01T03:00:00+00:00", "hôm kia", "2024-02-28"),
    ("2026-12-06T18:30:00+00:00", "ngày kia", "2026-12-09"),
    ("2026-12-31T18:30:00+00:00", "hôm nay", "2027-01-01"),
])
def test_boundaries_and_vietnam_date(monkeypatch, instant, phrase, expected):
    freeze(monkeypatch, instant)
    target = date.fromisoformat(expected)
    assert dates(phrase) == (target, target, None)


@pytest.mark.parametrize("phrase, first, last", [
    ("tuần nay", "2026-11-30", "2026-12-06"),
    ("tuần sau", "2026-12-07", "2026-12-13"),
    ("tuần tới", "2026-12-07", "2026-12-13"),
    ("tuần trước", "2026-11-23", "2026-11-29"),
    ("tháng nay", "2026-12-01", "2026-12-31"),
    ("tháng sau", "2027-01-01", "2027-01-31"),
    ("tháng trước", "2026-11-01", "2026-11-30"),
    ("năm nay", "2026-01-01", "2026-12-31"),
    ("năm sau", "2027-01-01", "2027-12-31"),
    ("năm trước", "2025-01-01", "2025-12-31"),
    ("từ hôm nay đến ngày mai", "2026-12-06", "2026-12-07"),
    ("hôm nay đến ngày kia", "2026-12-06", "2026-12-08"),
])
def test_relative_ranges_keep_calendar_bounds(phrase, first, last):
    assert dates(phrase) == (date.fromisoformat(first), date.fromisoformat(last), None)


@pytest.mark.parametrize("phrase", [
    "lịch học hôm nay và ngày mai", "lịch học ngày mai hay ngày kia",
    "lịch học hôm kia hoặc ngày kia", "lịch học tuần nay và tuần sau",
    "lịch học ngày mai tuần trước", "lịch học ngày kia 07/12/2026",
    "lịch học hôm nay và 08/12/2026", "từ ngày kia đến hôm qua",
])
def test_conflicting_dates_do_not_silently_choose_one(phrase):
    start, end, error = dates(phrase)
    assert start is None and end is None and error


@pytest.mark.parametrize("phrase", [
    "một chứng chỉ tin học", "tôi có một quyết định", "học một môn", "sau học kỳ 2",
    "một học phần chưa đạt", "một cố vấn", "một thí sinh",
])
def test_ordinary_one_is_not_the_day_after_tomorrow(phrase):
    assert dates(phrase) == (None, None, None)


def test_unsupported_spoken_count_does_not_take_just_the_last_number_word():
    start, end, error = dates("mười hai ngày nữa tôi học gì")
    assert start is None and end is None and error


@pytest.mark.parametrize("phrase, first, last", [
    ("ngày 08/12/2026", "2026-12-08", "2026-12-08"),
    ("ngày 2026-12-08", "2026-12-08", "2026-12-08"),
    ("từ 06/12/2026 đến 08/12/2026", "2026-12-06", "2026-12-08"),
    ("tháng 2 năm 2024", "2024-02-01", "2024-02-29"),
    ("năm 2025", "2025-01-01", "2025-12-31"),
    ("từ năm 2025 đến năm 2026", "2025-01-01", "2026-12-31"),
    ("ngày kia tức 08/12/2026", "2026-12-08", "2026-12-08"),
])
def test_existing_explicit_dates_and_compatible_relative_dates(phrase, first, last):
    assert dates(phrase) == (date.fromisoformat(first), date.fromisoformat(last), None)


def test_explicit_relative_comparison_operators():
    assert dates("sau ngày mai") == (date(2026, 12, 8), None, None)
    assert dates("trước ngày kia") == (None, date(2026, 12, 7), None)
    assert dates("sau ngày 08/12/2026") == (date(2026, 12, 9), None, None)
    assert dates("trước năm 2026") == (None, date(2025, 12, 31), None)
