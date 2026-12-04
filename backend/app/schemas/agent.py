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


class ConversationContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tools: list[LiveTool] = Field(default_factory=list, max_length=4)
    handbook_topic: HandbookTopic | None = None
    schedule_date: date | None = None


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
