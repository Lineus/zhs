"""Task — ai/practice.py 刷题模式 TDD"""

from types import SimpleNamespace

import pytest

from zhs.ai.practice import PracticeRunner, _option_key


class FakeSession:
    def __init__(self) -> None:
        self.urls = SimpleNamespace(ai="https://kg-ai-run.zhihuishu.com")


class FakeManager:
    """按 endpoint 返回响应的假 AiCourseManager"""

    def __init__(self, responses: dict | None = None) -> None:
        self._session = FakeSession()
        self._responses = responses or {}
        self.bank: dict = {}
        self.calls: list[tuple[str, dict]] = []

    def _ai_query(self, url: str, data: dict, content_type: str = "json") -> dict:
        endpoint = url.rsplit("/", 1)[-1]
        self.calls.append((endpoint, data))
        response = self._responses.get(endpoint)
        if callable(response):
            return response(data)
        return response or {}

    def get_question_option_contents(
        self, course_id: str, class_id: str, exam_test_id: int, knowledge_id: int, question_id: int
    ) -> list[str]:
        return self.bank.get(question_id, [])


class FakeProvider:
    def __init__(self, answer: list[str] | None = None) -> None:
        self.answer = answer or []
        self.calls: list[str] = []

    def single_choice(self, content, choices, materials, extra):
        self.calls.append("single_choice")
        return self.answer

    def multiple_choice(self, content, choices, materials, extra):
        self.calls.append("multiple_choice")
        return self.answer

    def judgement(self, content, choices, materials, extra):
        self.calls.append("judgement")
        return self.answer


def make_detail(
    question_id: int = 1,
    question_type: int = 1,
    correct: list[str] | None = None,
    options: list[dict] | None = None,
) -> dict:
    correct = correct or []
    options = options or [
        {"id": "11", "content": "A", "isCorrect": 1 if "11" in correct else 0},
        {"id": "12", "content": "B", "isCorrect": 1 if "12" in correct else 0},
    ]
    return {"id": question_id, "questionType": question_type, "content": "题目", "optionVos": options}


class TestOptionKey:
    def test_text(self) -> None:
        assert _option_key("<p>加速度</p>") == "加速度"

    def test_image(self) -> None:
        assert _option_key('<img src="https://a/b.png">') == "https://a/b.png"


class TestBruteMode:
    def test_single_choice_from_detail(self) -> None:
        runner = PracticeRunner(FakeManager(), None, "1", "2", brute=True)
        assert runner.build_answer(make_detail(correct=["11"])) == ("11", "brute")

    def test_multiple_choice_joins_ids(self) -> None:
        runner = PracticeRunner(FakeManager(), None, "1", "2", brute=True)
        answer, source = runner.build_answer(make_detail(question_type=2, correct=["11", "12"]))
        assert answer == "11,12"
        assert source == "brute"

    def test_no_provider_created(self, monkeypatch: pytest.MonkeyPatch) -> None:
        created: list[object] = []

        def fake_create(*args, **kwargs):
            created.append((args, kwargs))
            return None

        monkeypatch.setattr("zhs.ai.practice.LLMProviderFactory.create", fake_create)
        PracticeRunner(FakeManager(), None, "1", "2", brute=True)
        assert created == []

    def test_judgement(self) -> None:
        runner = PracticeRunner(FakeManager(), None, "1", "2", brute=True)
        detail = make_detail(question_type=14, correct=["12"])
        assert runner.build_answer(detail) == ("12", "brute")

    def test_fill_blank_skipped(self) -> None:
        runner = PracticeRunner(FakeManager(), None, "1", "2", brute=True)
        assert runner.build_answer(make_detail(question_type=3)) == ("", "skip")

    def test_no_correct_flag_falls_back_to_random(self) -> None:
        runner = PracticeRunner(FakeManager(), None, "1", "2", brute=True)
        answer, source = runner.build_answer(make_detail())
        assert answer in ("11", "12")
        assert source == "random"


class TestNormalMode:
    def test_bank_hit_maps_by_content(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("zhs.ai.practice.LLMProviderFactory.create", lambda *a, **k: FakeProvider())
        manager = FakeManager()
        manager.bank[1] = ["<p>B</p>"]
        runner = PracticeRunner(manager, None, "1", "2", brute=False)
        assert runner.build_answer(make_detail()) == ("12", "bank")

    def test_llm_answer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider = FakeProvider(answer=["12"])
        monkeypatch.setattr("zhs.ai.practice.LLMProviderFactory.create", lambda *a, **k: provider)
        runner = PracticeRunner(FakeManager(), None, "1", "2", brute=False)
        assert runner.build_answer(make_detail()) == ("12", "ai")

    def test_llm_empty_falls_back_to_random(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("zhs.ai.practice.LLMProviderFactory.create", lambda *a, **k: FakeProvider())
        runner = PracticeRunner(FakeManager(), None, "1", "2", brute=False)
        answer, source = runner.build_answer(make_detail())
        assert answer in ("11", "12")
        assert source == "random"


class TestRunFlow:
    def test_brute_run_all_correct(self) -> None:
        responses = {
            "create-practice": {"data": {"recordId": 777}},
            "get-practice-paper": {"data": {"paperQuestions": [{"questionId": 1}, {"questionId": 2}]}},
            "get-practice-question-detail": lambda data: {
                "data": {
                    "questionDetail": make_detail(
                        question_id=data["questionId"],
                        correct=["11"],
                    )
                }
            },
            "practice-answer": {},
            "practice-submit": {},
            "result-view": {"data": {"score": 100, "successCount": 2, "errorCount": 0, "total": 2}},
        }
        manager = FakeManager(responses)
        runner = PracticeRunner(manager, None, "1", "2", brute=True)
        summaries = runner.run(question_count=2, times=1)

        assert summaries == [
            {"recordId": 777, "score": 100, "successCount": 2, "errorCount": 0, "total": 2}
        ]
        endpoints = [c[0] for c in manager.calls]
        assert endpoints.count("practice-answer") == 2
        assert "practice-submit" in endpoints
        detail_calls = [c[1] for c in manager.calls if c[0] == "get-practice-question-detail"]
        assert all(call["returnResult"] == "1" for call in detail_calls)

    def test_normal_run_uses_return_result_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("zhs.ai.practice.LLMProviderFactory.create", lambda *a, **k: FakeProvider())
        responses = {
            "create-practice": {"data": {"recordId": 888}},
            "get-practice-paper": {"data": {"paperQuestions": [{"questionId": 9}]}},
            "get-practice-question-detail": lambda data: {
                "data": {"questionDetail": make_detail(question_id=9, correct=["11"])}
            },
            "practice-answer": {},
            "practice-submit": {},
            "result-view": {"data": {"score": 100, "successCount": 1, "total": 1}},
        }
        manager = FakeManager(responses)
        manager.bank[9] = ["A"]
        runner = PracticeRunner(manager, None, "1", "2", brute=False)
        summaries = runner.run(question_count=1, times=1)

        assert summaries[0]["score"] == 100
        detail_calls = [c[1] for c in manager.calls if c[0] == "get-practice-question-detail"]
        assert all(call["returnResult"] == "0" for call in detail_calls)
        answer_calls = [c[1] for c in manager.calls if c[0] == "practice-answer"]
        assert answer_calls[0]["answer"] == "11"


