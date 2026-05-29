from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, validator


class RetrievalExpansion(BaseModel):
    # 检索扩展策略：USER_ONLY 表示只按用户问题检索，USER_PREFERRED 表示优先用户问题但允许扩展。
    mode: Literal["USER_ONLY", "USER_PREFERRED"] = "USER_PREFERRED"


class RetrievalConfig(BaseModel):
    # 前端可传入的检索配置；limit 会被限制在 1~20，避免一次取回过多上下文。
    limit: int = Field(default=5, ge=1, le=20)
    query: Optional[Dict[str, Any]] = None
    expansion: RetrievalExpansion = Field(default_factory=RetrievalExpansion)


class SendMessageRequest(BaseModel):
    # 发送问题时的请求体，content 是用户问题，retrieval 是可选的检索参数。
    content: str
    retrieval: Optional[RetrievalConfig] = None

    @validator("content")
    def content_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("content 不能为空")
        return value


class CreateConversationRequest(BaseModel):
    # 新建会话时可以带一个标题；为空时由存储层保存为 None。
    title: Optional[str] = None


class ConversationResponse(BaseModel):
    # 会话列表和会话详情接口的统一返回结构。
    conversation_id: str
    title: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class Citation(BaseModel):
    # 助手答案引用的知识来源，前端可用它展示“答案依据”。
    citation_id: str
    source_type: str
    source_id: str
    title: Optional[str] = None
    snippet: Optional[str] = None
    score: float = 1.0


class MessageResponse(BaseModel):
    # 单条消息的通用返回结构；assistant 消息通常会带 citations。
    message_id: str
    role: Literal["user", "assistant"]
    content: str
    citations: List[Citation] = Field(default_factory=list)
    created_at: datetime


class HistoryMessageResponse(MessageResponse):
    # 历史消息额外带反馈字段，便于后续做答案质量标注。
    feedback_rating: Optional[str] = None
    feedback_comment: Optional[str] = None
