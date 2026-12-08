"""AI 课程刷题服务

从 __main__.py 抽离的刷题（practiceSea）编排逻辑。
"""

from loguru import logger

from zhs.cli.course_type import parse_ai_course_str
from zhs.config import AppConfig
from zhs.session import ZhsSession
from zhs.utils.display import msg_error, msg_warn


def run_ai_practice(
    session: ZhsSession,
    config: AppConfig,
    course_id: int,
    class_id: int,
    question_count: int = 10,
    times: int = 1,
    brute: bool = False,
) -> None:
    """AI 课程刷题模式（practiceSea）

    Args:
        course_id: AI 课程 courseId
        class_id: AI 课程 classId
        question_count: 每轮练习题数
        times: 连续刷几轮（每轮新建一份练习）
        brute: 暴力模式。True 时直取平台标准答案，不调用 LLM
    """
    from zhs.ai.course import AiCourseManager
    from zhs.ai.practice import PracticeRunner

    if not brute and not config.ai.enabled:
        print(msg_warn("AI 未启用且未开暴力模式，只能随机作答；建议加 --brute 直取平台标准答案"))

    mgr = AiCourseManager(session)
    runner = PracticeRunner(
        mgr,
        config.ai,
        course_id,
        class_id,
        brute=brute,
    )
    try:
        summaries = runner.run(question_count=question_count, times=times)
    except Exception as e:
        logger.error(f"AI 课程刷题失败: {e}")
        print(msg_error(f"AI 课程刷题失败: {e}"))
        raise

    if not summaries:
        print(msg_warn("没有完成任何一轮刷题"))
        return

    total_score = sum(s.get("score", 0) for s in summaries)
    avg = total_score / len(summaries)
    print(f"刷题完成: {len(summaries)} 轮，平均得分 {avg:.1f}")


def run_ai_practice_by_str(
    session: ZhsSession,
    config: AppConfig,
    course_id_str: str,
    question_count: int = 10,
    times: int = 1,
    brute: bool = False,
) -> None:
    """AI 课程刷题（字符串格式 courseId:classId）"""
    parsed = parse_ai_course_str(course_id_str)
    if parsed is None:
        return
    course_id, class_id = parsed
    run_ai_practice(session, config, course_id, class_id, question_count, times, brute)

