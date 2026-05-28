from typing import Any, Dict

from temporalio import activity

from qa_app import ask_question


@activity.defn(name="ask_question_activity")
def ask_question_activity(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Temporal 的单个 activity 只表达目标：完成一次问答。"""

    return ask_question(
        conversation_id=payload["conversation_id"],
        question=payload["content"],
        reference_options=payload.get("retrieval"),
    )
