import httpx

from radion.agent.providers import Endpoint
from radion.bench.live import LiveProviderError, answer_task
from radion.bench.models import AnswerSpec, Task, Tolerance


def _task(kind: str) -> Task:
    return Task(
        id="cxr-scr.case.ctr",
        family="cardiothoracic-ratio",
        skill="measure",
        modality="DX",
        study="study",
        question="What is the cardiothoracic ratio?",
        definition="defs/ratio.md",
        answer=AnswerSpec(kind=kind, unit="ratio" if kind == "scalar" else None, quantity="ratio"),
        tolerance=Tolerance(abs=0.04, reason="test tolerance"),
        patient_key="case",
    )


def test_answer_task_posts_a_bounded_json_vision_request(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured.update(url=url, kwargs=kwargs)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"value": 0.51}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("radion.bench.live.httpx.post", fake_post)
    result = answer_task(
        Endpoint(model="vision", base_url="http://127.0.0.1:9000/v1", api_key=""),
        task=_task("scalar"),
        definition="Measure the ratio.",
        image_url="data:image/png;base64,AAAA",
        timeout=10,
    )
    assert result["answer"] == {"value": 0.51}
    assert captured["url"] == "http://127.0.0.1:9000/v1/chat/completions"
    body = captured["kwargs"]["json"]
    assert body["temperature"] == 0
    assert body["response_format"]["type"] == "json_schema"


def test_answer_task_rejects_non_json(monkeypatch):
    response = httpx.Response(
        200,
        json={"choices": [{"message": {"content": "0.51"}}]},
        request=httpx.Request("POST", "http://127.0.0.1/v1/chat/completions"),
    )
    monkeypatch.setattr("radion.bench.live.httpx.post", lambda *args, **kwargs: response)
    try:
        answer_task(
            Endpoint(model="vision", base_url="http://127.0.0.1/v1", api_key=""),
            task=_task("scalar"),
            definition="Measure the ratio.",
            image_url="data:image/png;base64,AAAA",
            timeout=10,
        )
    except LiveProviderError as exc:
        assert "provider answer" in str(exc)
    else:
        raise AssertionError("malformed provider output was accepted")
