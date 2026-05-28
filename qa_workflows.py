from datetime import timedelta
from typing import Any, Dict

from temporalio import workflow


@workflow.defn
class QAWorkflow:
    @workflow.run
    async def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        activity_timeout = timedelta(minutes=10)

        # Workflow 只负责编排“执行一次问答任务”，细节交给核心服务和 Adapter。
        return await workflow.execute_activity(
            "ask_question_activity",
            payload,
            start_to_close_timeout=activity_timeout,
        )
