import asyncio
from types import SimpleNamespace

import pytest
from datapizza.core.clients.models import TokenUsage
from datapizza.tools import tool
from datapizza.type import FunctionCallBlock, TextBlock, ThoughtBlock

from datapizza.clients.google.google_client import GoogleClient
from datapizza.clients.google.memory_adapter import GoogleMemoryAdapter


def _part(*, text=None, thought=False, function_call=None, thought_signature=None):
    return SimpleNamespace(
        text=text,
        thought=thought,
        function_call=function_call,
        thought_signature=thought_signature,
    )


def _usage(
    *,
    prompt_token_count=None,
    candidates_token_count=None,
    response_token_count=None,
    cached_content_token_count=None,
    thoughts_token_count=None,
):
    return SimpleNamespace(
        prompt_token_count=prompt_token_count,
        candidates_token_count=candidates_token_count,
        response_token_count=response_token_count,
        cached_content_token_count=cached_content_token_count,
        thoughts_token_count=thoughts_token_count,
    )


def _chunk(
    parts, *, finish_reason="STOP", text="", usage_metadata=None, content_none=False
):
    content = None if content_none else SimpleNamespace(parts=parts)
    fr = SimpleNamespace(value=finish_reason) if finish_reason is not None else None
    return SimpleNamespace(
        text=text,
        usage_metadata=usage_metadata,
        candidates=[
            SimpleNamespace(
                finish_reason=fr,
                content=content,
            )
        ],
    )


class FakeModels:
    def __init__(self, chunks):
        self._chunks = chunks

    def generate_content_stream(self, **kwargs):
        return iter(self._chunks)


class FakeAsyncModels:
    def __init__(self, chunks):
        self._chunks = chunks

    async def generate_content_stream(self, **kwargs):
        async def iterator():
            for chunk in self._chunks:
                yield chunk

        return iterator()


class FakeGoogleGenAIClient:
    def __init__(self, chunks):
        self.models = FakeModels(chunks)
        self.aio = SimpleNamespace(models=FakeAsyncModels(chunks))


def _make_client(chunks):
    client = object.__new__(GoogleClient)
    client.model_name = "gemini-test"
    client.system_prompt = ""
    client.temperature = None
    client.memory_adapter = GoogleMemoryAdapter()
    client.client = FakeGoogleGenAIClient(chunks)
    return client


@tool
def get_weather(location: str, when: str) -> str:
    return "25 C"


def test_stream_invoke_preserves_function_calls():
    client = _make_client(
        [
            _chunk(
                [
                    _part(
                        function_call=SimpleNamespace(
                            name="get_weather",
                            args={"location": "Milan", "when": "tomorrow"},
                        )
                    )
                ]
            )
        ]
    )

    responses = list(
        client._stream_invoke(
            input="weather?",
            tools=[get_weather],
            memory=None,
            tool_choice="auto",
            temperature=None,
            max_tokens=256,
            system_prompt=None,
        )
    )

    final_response = responses[-1]
    assert len(final_response.function_calls) == 1
    assert isinstance(final_response.function_calls[0], FunctionCallBlock)
    assert final_response.function_calls[0].name == "get_weather"
    assert final_response.function_calls[0].arguments == {
        "location": "Milan",
        "when": "tomorrow",
    }


def test_stream_invoke_uses_part_text_without_duplication():
    client = _make_client(
        [
            _chunk([_part(text="Hel")], text="Hel"),
            _chunk([_part(text="lo")], text="lo"),
        ]
    )

    responses = list(
        client._stream_invoke(
            input="hello",
            tools=[],
            memory=None,
            tool_choice="auto",
            temperature=None,
            max_tokens=256,
            system_prompt=None,
        )
    )

    assert [response.delta for response in responses[:-1]] == ["Hel", "lo"]
    assert responses[-1].text == "Hello"


def test_a_stream_invoke_preserves_function_calls():
    client = _make_client(
        [
            _chunk(
                [
                    _part(
                        function_call=SimpleNamespace(
                            name="get_weather",
                            args={"location": "Milan", "when": "tomorrow"},
                        )
                    )
                ]
            )
        ]
    )

    async def collect():
        items = []
        async for response in client._a_stream_invoke(
            input="weather?",
            tools=[get_weather],
            memory=None,
            tool_choice="auto",
            temperature=None,
            max_tokens=256,
            system_prompt=None,
        ):
            items.append(response)
        return items

    responses = asyncio.run(collect())
    final_response = responses[-1]
    assert len(final_response.function_calls) == 1
    assert final_response.function_calls[0].name == "get_weather"


def _run_sync(client, *, tools=None):
    return list(
        client._stream_invoke(
            input="hello",
            tools=tools or [],
            memory=None,
            tool_choice="auto",
            temperature=None,
            max_tokens=256,
            system_prompt=None,
        )
    )


def _run_async(client, *, tools=None):
    async def collect():
        items = []
        async for response in client._a_stream_invoke(
            input="hello",
            tools=tools or [],
            memory=None,
            tool_choice="auto",
            temperature=None,
            max_tokens=256,
            system_prompt=None,
        ):
            items.append(response)
        return items

    return asyncio.run(collect())


@pytest.mark.parametrize("runner", [_run_sync, _run_async])
def test_stream_usage_reconciles_repeated_and_missing_snapshots(runner):
    chunks = [
        _chunk(
            [_part(text="a")],
            finish_reason=None,
            usage_metadata=_usage(
                prompt_token_count=100,
                candidates_token_count=5,
                cached_content_token_count=40,
                thoughts_token_count=10,
            ),
        ),
        _chunk(
            [_part(text="b")],
            finish_reason=None,
            usage_metadata=_usage(
                prompt_token_count=100,
                candidates_token_count=5,
                cached_content_token_count=40,
                thoughts_token_count=10,
            ),
        ),
        _chunk([_part(text="c")], finish_reason=None, usage_metadata=None),
        _chunk(
            [_part(text="d")],
            finish_reason="STOP",
            usage_metadata=_usage(
                prompt_token_count=100,
                candidates_token_count=7,
                cached_content_token_count=None,
                thoughts_token_count=15,
            ),
        ),
    ]

    responses = runner(_make_client(chunks))
    assert [r.delta for r in responses[:-1]] == ["a", "b", "c", "d"]
    final = responses[-1]
    assert final.text == "abcd"
    assert final.stop_reason == "stop"
    assert final.usage == TokenUsage(
        prompt_tokens=100,
        completion_tokens=7,
        cached_tokens=40,
        thinking_tokens=15,
    )
    # Intermediate delta frames must not emit accumulated usage.
    for delta_resp in responses[:-1]:
        assert delta_resp.usage == TokenUsage()


@pytest.mark.parametrize("frame_count", [1, 10, 1000])
@pytest.mark.parametrize("runner", [_run_sync, _run_async])
def test_stream_usage_does_not_multiply_across_frames(runner, frame_count):
    chunks = [
        _chunk(
            [_part(text="x")],
            finish_reason="STOP" if i == frame_count else None,
            usage_metadata=_usage(
                prompt_token_count=500,
                candidates_token_count=i,
                cached_content_token_count=200,
                thoughts_token_count=50,
            ),
        )
        for i in range(1, frame_count + 1)
    ]

    responses = runner(_make_client(chunks))
    final = responses[-1]
    assert final.text == "x" * frame_count
    assert final.usage == TokenUsage(
        prompt_tokens=500,
        completion_tokens=frame_count,
        cached_tokens=200,
        thinking_tokens=50,
    )


@pytest.mark.parametrize("runner", [_run_sync, _run_async])
def test_stream_handles_trailing_usage_only_chunks_and_explicit_zero(runner):
    chunks = [
        _chunk(
            [_part(text="hi")],
            finish_reason="STOP",
            usage_metadata=_usage(
                prompt_token_count=12,
                candidates_token_count=3,
                cached_content_token_count=5,
                thoughts_token_count=2,
            ),
        ),
        # Trailing usage-only frame with no candidates (seen in Gemini/Vertex streams)
        SimpleNamespace(
            text="",
            candidates=[],
            usage_metadata=_usage(
                prompt_token_count=12,
                candidates_token_count=4,
                cached_content_token_count=0,
                thoughts_token_count=None,
            ),
        ),
    ]

    responses = runner(_make_client(chunks))
    final = responses[-1]
    assert final.text == "hi"
    assert final.stop_reason == "stop"
    # Explicit 0 overrides previous cached_tokens=5; None preserves thoughts=2.
    assert final.usage == TokenUsage(
        prompt_tokens=12,
        completion_tokens=4,
        cached_tokens=0,
        thinking_tokens=2,
    )


@pytest.mark.parametrize("runner", [_run_sync, _run_async])
def test_stream_handles_thoughts_text_and_tool_calls_with_identical_sync_async_state(
    runner,
):
    chunks = [
        _chunk(
            [_part(text="plan ", thought=True)],
            finish_reason=None,
            usage_metadata=_usage(prompt_token_count=80, thoughts_token_count=12),
        ),
        _chunk(
            [_part(text="more", thought=True), _part(text="Answer: ")],
            finish_reason=None,
            usage_metadata=_usage(
                prompt_token_count=80, candidates_token_count=4, thoughts_token_count=20
            ),
        ),
        _chunk(
            [
                _part(text="sunny"),
                _part(
                    function_call=SimpleNamespace(
                        name="get_weather",
                        args={"location": "Rome", "when": "today"},
                    ),
                    thought_signature=b"sig-1",
                ),
            ],
            finish_reason="STOP",
            usage_metadata=_usage(
                prompt_token_count=80, candidates_token_count=9, thoughts_token_count=20
            ),
        ),
        # Empty content frame carrying only final metadata
        _chunk(
            [],
            finish_reason=None,
            content_none=True,
            usage_metadata=_usage(candidates_token_count=11),
        ),
    ]

    responses = runner(_make_client(chunks), tools=[get_weather])
    assert [r.delta for r in responses[:-1]] == ["Answer: ", "sunny"]
    final = responses[-1]
    assert isinstance(final.content[0], ThoughtBlock)
    assert final.content[0].content == "plan more"
    assert isinstance(final.content[1], TextBlock)
    assert final.content[1].content == "Answer: sunny"
    assert isinstance(final.content[2], FunctionCallBlock)
    assert final.content[2].id == "fc_0"
    assert final.content[2].thought_signature == b"sig-1"
    assert final.stop_reason == "stop"
    assert final.usage == TokenUsage(
        prompt_tokens=80,
        completion_tokens=11,
        cached_tokens=0,
        thinking_tokens=20,
    )


@pytest.mark.parametrize("runner", [_run_sync, _run_async])
def test_stream_raises_when_chunk_has_no_candidates_and_no_usage(runner):
    chunks = [SimpleNamespace(text="", candidates=[], usage_metadata=None)]
    with pytest.raises(ValueError, match="No candidates in response"):
        runner(_make_client(chunks))


def test_stream_early_cancellation_does_not_emit_final_usage():
    chunks = [
        _chunk(
            [_part(text="one")],
            finish_reason=None,
            usage_metadata=_usage(prompt_token_count=50, candidates_token_count=1),
        ),
        _chunk(
            [_part(text="two")],
            finish_reason="STOP",
            usage_metadata=_usage(prompt_token_count=50, candidates_token_count=2),
        ),
    ]
    client = _make_client(chunks)
    gen = client._stream_invoke(
        input="hi",
        tools=[],
        memory=None,
        tool_choice="auto",
        temperature=None,
        max_tokens=256,
        system_prompt=None,
    )
    first = next(gen)
    gen.close()
    assert first.delta == "one"
    assert first.usage == TokenUsage()


def test_stream_invoke_public_wrapper_records_single_snapshot_usage():
    chunks = [
        _chunk(
            [_part(text="Hel")],
            finish_reason=None,
            usage_metadata=_usage(
                prompt_token_count=120,
                candidates_token_count=3,
                thoughts_token_count=15,
            ),
        ),
        _chunk(
            [_part(text="lo")],
            finish_reason="STOP",
            usage_metadata=_usage(
                prompt_token_count=120,
                candidates_token_count=6,
                thoughts_token_count=15,
            ),
        ),
    ]
    client = _make_client(chunks)
    responses = list(client.stream_invoke("hello"))
    assert responses[-1].prompt_tokens_used == 120
    assert responses[-1].completion_tokens_used == 6
    assert responses[-1].thinking_tokens_used == 15
