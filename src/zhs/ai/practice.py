"""AI 课程刷题模式（practice / practiceSea）

刷题模式的答题链与作业/考试相互独立：

create-practice → get-practice-paper → get-practice-question-detail
→ practice-answer → practice-submit → result-view

其中 get-practice-question-detail 带 returnResult="1" 时，平台会直接在
optionVos[].isCorrect 中返回标准答案（0/1）。暴力模式据此从题目详情里直接
取正确选项 ID 作答，不调用任何 LLM；普通模式先查题库域标准答案，再走 AI
生成，最后随机兜底。

注意：练习的判分接口是 practice-answer（不是作业/考试的 answer/saveAnswer 或
exam/user/submit，那两个接口对练习答案一律判 0）。practice-submit 用于结算
整份练习，结算后 result-view 返回 score/successCount/errorCount/knowledgeList。
"""

from __future__ import annotations

import random
import re
import time
from typing import Any

from loguru import logger

from zhs.ai.course import AiCourseManager
from zhs.config import AIConfig
from zhs.exceptions import ZhsError
from zhs.llm.base import LLMProvider
from zhs.llm.factory import LLMProviderFactory
from zhs.utils.display import msg_done, msg_error, msg_warn, styled, _C
from zhs.utils.html import extract_text

# 选项型题型：单选 / 多选 / 判断，答案 = 正确选项 ID（多选逗号分隔）
_OPTION_TYPES = (1, 2, 14)
# 刷题答案选项内容指纹里的图片 src 提取
_IMG_SRC_RE = re.compile(r'<img[^>]+src="([^"]+)"')


def _option_key(content: str) -> str:
    """选项内容指纹：图片选项取图片 URL，其余取纯文本。"""
    content = content or ""
    srcs = _IMG_SRC_RE.findall(content)
    if srcs:
        return "|".join(srcs)
    return extract_text(content)


class PracticeRunner:
    """AI 课程刷题执行器

    Args:
        manager: 已登录的 AiCourseManager
        ai_config: AI 配置（普通模式用于创建 LLM 提供者）
        course_id: AI 课程 courseId
        class_id: AI 课程 classId
        brute: 暴力模式。True 时取题带 returnResult=1 直取平台标准答案，不初始化 LLM
    """

    def __init__(
        self,
        manager: AiCourseManager,
        ai_config: AIConfig,
        course_id: int | str,
        class_id: int | str,
        *,
        brute: bool = False,
    ) -> None:
        self._manager = manager
        self._course_id = str(course_id)
        self._class_id = str(class_id)
        self._brute = brute
        self._provider: LLMProvider | None = None
        if not brute:
            # 普通模式才初始化 LLM，避免暴力模式下产生任何 AI 调用
            self._provider = LLMProviderFactory.create(
                ai_config,
                session=manager._session,  # noqa: SLF001
                course_id=str(course_id),
                course_name="",
            )

    # --- HTTP 接口封装 ---

    @property
    def _base_url(self) -> str:
        return f"{self._manager._session.urls.ai}/run/gateway/t/ai/partner/"  # noqa: SLF001

    def _call(self, endpoint: str, data: dict[str, Any]) -> dict[str, Any]:
        return self._manager._ai_query(self._base_url + endpoint, data)  # noqa: SLF001

    def create_practice(self, question_count: int) -> int:
        """创建一份练习，返回 recordId（三次重试，防网络抖动）"""
        data = {
            "courseId": self._course_id,
            "questionCount": max(1, int(question_count)),
            "type": 1,
            "themeVOList": [],
        }
        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                result = self._call("create-practice", data)
                record_id = (result.get("data") or {}).get("recordId")
                if record_id:
                    logger.info(f"创建练习: recordId={record_id}, 题数={question_count}")
                    return int(record_id)
                last_error = ZhsError("create-practice 未返回 recordId")
            except Exception as e:  # noqa: BLE001
                last_error = e
            logger.warning(f"创建练习失败(第 {attempt} 次): {last_error}")
            time.sleep(attempt)
        raise ZhsError(f"创建练习失败: {last_error}")

    def get_paper(self, record_id: int) -> list[dict[str, Any]]:
        """获取练习题目列表（答完题后 isCorrect 由 -1 变为 0/1）"""
        data = {
            "courseId": self._course_id,
            "recordId": str(record_id),
            "returnResult": "0",
        }
        result = self._call("get-practice-paper", data)
        questions = (result.get("data") or {}).get("paperQuestions") or []
        return [q for q in questions if isinstance(q, dict)]

    def get_detail(
        self,
        record_id: int,
        question_id: int | str,
        *,
        return_result: bool = False,
    ) -> dict[str, Any]:
        """获取单题详情

        return_result=True 时平台会在 optionVos[].isCorrect 返回标准答案，
        暴力模式靠它直取答案。
        """
        data = {
            "courseId": self._course_id,
            "recordId": str(record_id),
            "questionId": question_id,
            "returnResult": "1" if return_result else "0",
        }
        result = self._call("get-practice-question-detail", data)
        detail = (result.get("data") or {}).get("questionDetail") or {}
        return detail if isinstance(detail, dict) else {}

    def save_answer(self, record_id: int, question_id: int | str, answer: str) -> None:
        """提交单题答案：practice-answer 是练习唯一真正判分的接口"""
        data = {
            "recordId": record_id,
            "courseId": self._course_id,
            "questionId": question_id,
            "answer": answer,
            "isCorrect": 1,
        }
        self._call("practice-answer", data)

    def submit_practice(self, record_id: int) -> None:
        """结算整份练习（score 在结算后才写入 result-view）"""
        self._call("practice-submit", {"recordId": record_id, "courseId": self._course_id})

    def get_result(self, record_id: int) -> dict[str, Any]:
        """获取练习结果：score/total/successCount/errorCount/knowledgeList"""
        result = self._call("result-view", {"courseId": self._course_id, "recordId": str(record_id)})
        payload = result.get("data")
        return payload if isinstance(payload, dict) else {}

    # --- 答案构造 ---

    @staticmethod
    def _correct_option_ids(detail: dict[str, Any]) -> list[str]:
        """从题详情里取 isCorrect=1 的选项 ID（仅 returnResult=1 时可用）"""
        ids: list[str] = []
        for opt in detail.get("optionVos") or []:
            if not isinstance(opt, dict):
                continue
            if opt.get("isCorrect") in (1, "1"):
                ids.append(str(opt.get("id")))
        return ids

    def _bank_option_ids(self, detail: dict[str, Any]) -> list[str]:
        """题库域标准答案：按选项内容把题库正确答案映射回当前题目选项 ID"""
        question_id = detail.get("id")
        options = [o for o in (detail.get("optionVos") or []) if isinstance(o, dict)]
        if not question_id or not options:
            return []
        try:
            bank_contents = self._manager.get_question_option_contents(
                self._course_id, self._class_id, 0, 0, question_id
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"查询题库标准选项失败: question_id={question_id}: {e}")
            return []
        ids: list[str] = []
        for content in bank_contents:
            key = _option_key(str(content))
            for opt in options:
                if _option_key(str(opt.get("content") or "")) == key:
                    ids.append(str(opt.get("id")))
                    break
        return ids

    def _llm_option_ids(self, detail: dict[str, Any]) -> list[str]:
        """普通模式：让 LLM 从选项里选答案（图片选项也能选中，因为按 ID 返回）"""
        provider = self._provider
        if provider is None:
            return []
        question_type = detail.get("questionType")
        if question_type not in _OPTION_TYPES:
            return []
        content = str(detail.get("content") or "")
        choices = [
            {"id": o.get("id"), "content": str(o.get("content") or "")}
            for o in (detail.get("optionVos") or [])
            if isinstance(o, dict)
        ]
        if len(choices) < 2:
            return [str(choices[0]["id"])] if choices else []
        try:
            if question_type == 1:
                ids = provider.single_choice(content, choices, [], {})
            elif question_type == 2:
                ids = provider.multiple_choice(content, choices, [], {})
            else:
                ids = provider.judgement(content, choices, [], {})
            return [str(i) for i in (ids or [])]
        except Exception as e:  # noqa: BLE001
            logger.warning(f"AI 生成答案失败: question_id={detail.get('id')}: {e}")
            return []

    @staticmethod
    def _random_option_id(detail: dict[str, Any]) -> str:
        """兜底：随机选一个选项"""
        options = [o for o in (detail.get("optionVos") or []) if isinstance(o, dict) and o.get("id")]
        return str(random.choice(options)["id"]) if options else ""

    def build_answer(self, detail: dict[str, Any]) -> tuple[str, str]:
        """构造单题答案，返回 (answer, 来源标记)"""
        question_type = detail.get("questionType")
        if question_type not in _OPTION_TYPES:
            logger.warning(f"跳过非选项题: question_id={detail.get('id')}, questionType={question_type}")
            return "", "skip"
        if self._brute:
            ids = self._correct_option_ids(detail)
            if ids:
                return ",".join(ids), "brute"
        else:
            ids = self._bank_option_ids(detail)
            if ids:
                return ",".join(ids), "bank"
            ids = self._llm_option_ids(detail)
            if ids:
                return ",".join(ids), "ai"
        return self._random_option_id(detail), "random"

    # --- 主流程 ---

    def run(self, question_count: int = 10, times: int = 1) -> list[dict[str, Any]]:
        """刷题主流程，返回每轮结果摘要

        Args:
            question_count: 每轮练习的题目数
            times: 连续刷几轮（每轮新建练习）
        """
        summaries: list[dict[str, Any]] = []
        for round_index in range(1, max(1, times) + 1):
            logger.info(f"开始第 {round_index}/{times} 轮刷题（{question_count} 题，暴力模式={self._brute}）")
            record_id = self.create_practice(question_count)
            questions = self.get_paper(record_id)
            if not questions:
                logger.warning(f"练习 {record_id} 没有题目，跳过本轮")
                summaries.append({"recordId": record_id, "score": 0, "successCount": 0, "total": 0})
                continue

            for index, question in enumerate(questions, start=1):
                question_id = question.get("questionId")
                try:
                    detail = self.get_detail(record_id, question_id, return_result=self._brute)
                    answer, source = self.build_answer(detail)
                    if not answer:
                        logger.warning(f"题目 {index}/{len(questions)} 无可用答案，跳过: question_id={question_id}")
                        continue
                    self.save_answer(record_id, question_id, answer)
                    logger.info(f"题目 {index}/{len(questions)}: 已提交（来源={source}）")
                except Exception as e:  # noqa: BLE001
                    logger.error(f"题目 {index}/{len(questions)} 作答失败: question_id={question_id}: {e}")
                time.sleep(random.uniform(0.3, 0.8))

            try:
                self.submit_practice(record_id)
            except Exception as e:  # noqa: BLE001
                logger.error(f"结算练习失败: {record_id}: {e}")

            try:
                result = self.get_result(record_id)
            except Exception as e:  # noqa: BLE001
                logger.error(f"获取练习结果失败: {record_id}: {e}")
                result = {}

            summary = {
                "recordId": record_id,
                "score": int(result.get("score") or 0),
                "successCount": int(result.get("successCount") or 0),
                "errorCount": int(result.get("errorCount") or 0),
                "total": int(result.get("total") or len(questions)),
            }
            summaries.append(summary)
            if summary["score"] >= 100:
                print(msg_done(f"第 {round_index} 轮完成: 得分 {summary['score']}（{summary['successCount']}/{summary['total']}）"))
            else:
                print(msg_warn(f"第 {round_index} 轮完成: 得分 {summary['score']}（{summary['successCount']}/{summary['total']}）"))
            if round_index < times:
                time.sleep(random.uniform(1.0, 2.0))

        return summaries


__all__ = ["PracticeRunner"]
