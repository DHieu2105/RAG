"""Public contract for the portal-facing chat API."""

from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .chat import ChatMessage, ChatResponse, ProcessingInfo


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
    AWARDS = "get_student_awards"
    WARNINGS = "get_student_warnings"
    DECISIONS = "get_student_decisions"
    CERTIFICATES = "get_student_certificates"
    REGISTRATION = "get_student_registration"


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


class ComparisonContext(BaseModel):
    """Only filters may persist in the widget; never student record values."""
    model_config = ConfigDict(extra="forbid")

    kind: Literal["terms", "years"] = "terms"
    periods: list[Annotated[str, Field(pattern=r"^(?:[1-9]|[1-3][0-9]|40|current|previous)$")]] = Field(max_length=8)
    metrics: list[Literal["gpa", "training", "tuition"]] = Field(min_length=1, max_length=3)
    academic_year: Annotated[str, Field(pattern=r"^(?:19|20)\d{2}-(?:19|20)\d{2}$")] | None = None


class LookupFilter(BaseModel):
    """Only nonpersonal, enumerated query predicates may survive navigation."""
    model_config = ConfigDict(extra="forbid")
    field: Literal["category", "status", "attempt_type", "progress", "kind", "plan"]
    op: Literal["eq", "contains", "oneof"]
    value: Literal["academic", "school", "student", "academic|school", "academic|student", "school|student",
                   "academic|school|student", "first", "retake", "improvement", "passed", "failed", "in_progress",
                   "not_registered", "required", "elective", "major", "orientation", "preference", "hoc bong",
                   "da khac phuc", "chua khac phuc", "da xac thuc", "chua xac thuc", "da xac minh", "chua xac minh",
                   "da chi tra", "het hieu luc", "con hieu luc"]


class LookupContext(BaseModel):
    """Bounded lookup filters; arbitrary questions and record values never persist."""
    model_config = ConfigDict(extra="forbid")

    tool: LiveTool
    term: Annotated[int, Field(ge=1, le=40)] | None = None
    date_from: date | None = None
    date_to: date | None = None
    course_code: Annotated[str, Field(pattern=r"^[A-Z]{1,8}[0-9]{1,8}$")] | None = None
    filters: list[LookupFilter] = Field(default_factory=list, max_length=8)
    history: bool = False
    view: Literal["records", "options", "standards", "semesters", "missing_required"] = "records"
    requires_repeat: bool = False
    weekday: Annotated[int, Field(ge=0, le=6)] | None = None
    daypart: Literal["sang", "chieu", "toi"] | None = None

    @model_validator(mode="after")
    def ordered_dates(self):
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("Lookup dates must be ordered")
        return self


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
    comparison: ComparisonContext | None = None
    lookup: LookupContext | None = None

    @model_validator(mode="after")
    def matching_lookup_tool(self):
        if self.lookup and self.lookup.tool not in self.tools:
            raise ValueError("Lookup tool must belong to the selected context tools")
        return self


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    conversation_id: UUID
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)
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
    processing: ProcessingInfo | None = None
    page_source: PageSource | None = None
    page_tables: list[PageTable] = Field(default_factory=list)
