"""Public contract for the portal-facing chat API."""

from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from .chat import ChatResponse


class LiveTool(StrEnum):
    PROFILE = "get_student_profile"
    GRADES = "get_student_grades"
    SCHEDULE = "get_student_schedule"
    EXAMS = "get_exam_schedule"
    TUITION = "get_tuition"
    TRAINING = "get_training_score"
    CURRICULUM = "get_curriculum"
    GRADUATION = "get_graduation_status"
    ANNOUNCEMENTS = "get_announcements"


class HandbookTopic(StrEnum):
    TUITION_POLICY = "quy định miễn giảm học phí"
    RETAKE = "quy định học lại và học cải thiện"
    SCHOLARSHIP = "học bổng khuyến khích học tập"
    GRADUATION = "điều kiện tốt nghiệp và xếp loại tốt nghiệp"
    TRAINING = "quy định điểm rèn luyện"
    CREDITS = "số tín chỉ được đăng ký"
    GRADES = "quy định đánh giá kết quả học tập"
    WARNING = "cảnh báo kết quả học tập"


ConversationIntent = Literal[
    "term_courses", "term_grades", "course_review", "grade_analysis", "grade_summary",
    "gpa_impact", "gpa_projection", "improvement", "exam_advice", "scholarship",
    "graduation", "diploma", "training", "schedule", "exams", "policy", "study_plan",
    "course_history", "failure_scenario", "improvement_options", "grade_weakness",
    "academic_analysis",
]
TermReference = Literal["previous", "current", "next", "page", "previous_reference"]
SourceKind = Literal["handbook", "portal", "page", "calculation"]


class AcademicAssumptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_credits: Annotated[int, Field(ge=1, le=180)] | None = None
    grade_letter: Literal["A+", "A", "B+", "B", "C+", "C", "D+", "D", "F+", "F"] | None = None
    target_class: Literal["good", "excellent"] | None = None
    target_gpa: Annotated[float, Field(ge=0, le=4)] | None = None
    failure_count: Annotated[int, Field(ge=1, le=20)] | None = None
    goal: Literal["on_time", "gpa"] | None = None


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: Literal["gpa", "course_groups", "score_change"]
    operation: Literal["lookup", "compare", "rank", "plan"]
    measure: Literal["semester", "year", "cumulative", "area", "curriculum_kind", "score_gain"] | None = None
    attempt_filter: Literal["prior_failure", "any_repeat"] | None = None
    order: Literal["highest", "lowest"] | None = None
    improvement_limit: Annotated[int, Field(ge=0, le=10)] | None = None
    limit_requested: bool = False
    priority: Literal["graduation_progress"] | None = None


class ConversationContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tools: list[LiveTool] = Field(default_factory=list, max_length=4)
    handbook_topic: HandbookTopic | None = None
    schedule_date: date | None = None
    week_start: date | None = None
    intent: ConversationIntent | None = None
    term: Annotated[int, Field(ge=1, le=40)] | None = None
    term_reference: TermReference | None = None
    academic_years: list[Annotated[int, Field(ge=1, le=20)]] = Field(default_factory=list, max_length=5)
    academic_year: Annotated[str, Field(pattern=r"^\d{4}-\d{4}$")] | None = None
    academic_year_reference: Literal["current", "previous"] | None = None
    semester_in_year: Literal[1, 2] | None = None
    course_code: Annotated[str, Field(pattern=r"^[A-Z]{2,8}-?\d{2,6}[A-Z]?$", max_length=16)] | None = None
    assumptions: AcademicAssumptions | None = None
    analysis: AnalysisRequest | None = None
    sources: list[SourceKind] = Field(default_factory=list, max_length=4)


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    conversation_id: UUID
    context: ConversationContext | None = None
    page_context: "PageContext | None" = None


DisplayText = Annotated[str, Field(max_length=200)]


class PageTable(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: DisplayText
    term: int | None = Field(default=None, ge=1, le=40)
    columns: list[DisplayText] = Field(min_length=1, max_length=14)
    rows: list[Annotated[list[DisplayText], Field(max_length=14)]] = Field(default_factory=list, max_length=24)
    truncated: bool = False


PageKey = Literal["home", "grades", "schedule", "exams", "tuition", "graduation", "curriculum", "announcements"]


class PageContext(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    page: PageKey
    title: DisplayText
    section: DisplayText = ""
    term: int | None = Field(default=None, ge=1, le=40)
    year: int | None = Field(default=None, ge=1, le=20)
    filters: list[DisplayText] = Field(default_factory=list, max_length=4)
    tables: list[PageTable] = Field(default_factory=list, max_length=6)
    text: list[DisplayText] = Field(default_factory=list, max_length=8)
    captured_at: datetime


class PageSource(BaseModel):
    page: PageKey
    title: DisplayText
    section: DisplayText
    term: int | None
    year: int | None
    captured_at: datetime


DataStatus = Literal["ok", "empty", "forbidden", "unauthorized", "unavailable", "timeout", "invalid_data"]


class LiveSource(BaseModel):
    tool: LiveTool
    label: str
    status: DataStatus
    retrieved_at: datetime | None = None


class DataTable(BaseModel):
    tool: LiveTool
    title: str
    columns: list[str]
    rows: list[list[str | int | float]]
    truncated: bool = False


class AgentResponse(ChatResponse):
    conversation_id: UUID
    query_type: Literal["knowledge", "live", "hybrid", "page"]
    status: Literal["ok", "partial", "insufficient_data", "unavailable", "forbidden"]
    live_sources: list[LiveSource] = Field(default_factory=list)
    tables: list[DataTable] = Field(default_factory=list)
    context: ConversationContext = Field(default_factory=ConversationContext)
    mode: Literal["offline", "gemini", "fallback"] = "offline"
    fallback_reason: Literal["rate_limit", "configuration", "provider", "network", "invalid_response"] | None = None
    page_source: PageSource | None = None
    page_tables: list[PageTable] = Field(default_factory=list)
