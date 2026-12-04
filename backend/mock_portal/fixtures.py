"""Fictional academic records used only by the local mock portal."""

from datetime import datetime, timedelta, timezone


def fixtures() -> dict:
    today = datetime.now(timezone(timedelta(hours=7))).date()

    def calendar(offset, start, end, code, course, room):
        return {
            "date": (today + timedelta(days=offset)).isoformat(),
            "start": start, "end": end, "code": code, "course": course, "room": room,
        }

    students = {}
    examples = [
        ("SV-DEMO-01", "Nguyễn Minh An", 3.65, 112, 92, 0, (8.9, 9.1, 7.7)),
        ("SV-DEMO-02", "Trần Hoàng Bình", 2.74, 93, 78, 1_350_000, (6.2, 3.7, 7.2)),
        ("SV-DEMO-03", "Lê Ngọc Chi", 3.18, 104, 85, 420_000, (7.4, 8.3, 5.8)),
    ]
    courses = [("IT201", "Cơ sở dữ liệu"), ("IT202", "Mạng máy tính"), ("IT203", "Lập trình Web")]
    for index, (student_id, name, gpa, credits, training, balance, grades) in enumerate(examples, start=1):
        students[student_id] = {
            "profile": {"display_name": name, "program": "Công nghệ thông tin", "cohort": "K65"},
            "grades": {
                "gpa": gpa,
                "earned_credits": credits,
                "courses": [
                    {"code": code, "course": course, "credits": 3, "score": score, "passed": score >= 4}
                    for (code, course), score in zip(courses, grades)
                ],
            },
            "schedule": {"entries": [
                calendar(1, "08:00", "09:45", *courses[0], f"A20{index}"),
                calendar(1, "13:30", "15:15", *courses[(index % 2) + 1], f"B10{index}"),
                calendar(4, "10:00", "11:45", *courses[2], f"C30{index}"),
            ]},
            "exams": {"entries": [
                calendar(5, "08:00", "09:30", *courses[1], "T101"),
                calendar(8, "13:30", "15:00", *courses[0], "T202"),
            ]},
            "tuition": {"term": "Kỳ demo", "balance_vnd": balance},
            "training": {"term": "Kỳ demo", "score": training},
            "curriculum": {"program": "Công nghệ thông tin", "required_credits": 125},
            "graduation": {
                "earned_credits": credits, "required_credits": 125,
                "requirements": ["Hoàn thành học phần còn thiếu", "Cập nhật minh chứng chuẩn đầu ra"],
            },
            "announcements": {"titles": ["Kiểm tra lịch thi và thông tin phòng thi trên cổng sinh viên."]},
        }
    return students
