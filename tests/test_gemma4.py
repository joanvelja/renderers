"""Focused coverage for Gemma 4's template variants and tool grammar."""

from functools import lru_cache

import pytest
from parity import models_for

from renderers import Gemma4Renderer, create_renderer
from renderers.base import MODEL_RENDERER_MAP, MULTIMODAL_MODELS
from renderers.configs import Gemma4RendererConfig
from tests.model_assets import load_test_processor
from tests.model_assets import load_test_tokenizer as load_tokenizer

pytestmark = pytest.mark.model


_MODELS = tuple(case.model for case in models_for("gemma-checkpoints"))


@lru_cache
def _gemma4():
    tokenizer = load_tokenizer("google/gemma-4-31B-it")
    return tokenizer, create_renderer(tokenizer)


def test_all_instruction_checkpoints_are_registered_as_image_renderers():
    assert MODEL_RENDERER_MAP["google/gemma-4-12B-it"] == "gemma4"
    for model in _MODELS:
        assert MODEL_RENDERER_MAP[model] == "gemma4"
        assert MULTIMODAL_MODELS[model] == {"image"}


def test_disabled_thinking_prefill_tracks_template_revision(monkeypatch):
    tokenizer, current_renderer = _gemma4()
    messages = [{"role": "user", "content": "Hello"}]

    current_text = tokenizer.decode(
        current_renderer.render_ids(messages, add_generation_prompt=True),
        skip_special_tokens=False,
    )
    assert current_text.endswith("<|channel>thought\n<channel|>")

    monkeypatch.setattr(tokenizer, "name_or_path", "google/gemma-4-12B-it")
    monkeypatch.setattr(tokenizer, "chat_template", "")
    dense_12b_renderer = Gemma4Renderer(tokenizer)
    dense_12b_text = tokenizer.decode(
        dense_12b_renderer.render_ids(messages, add_generation_prompt=True),
        skip_special_tokens=False,
    )
    assert dense_12b_text.endswith("<|channel>thought\n<channel|>")

    # E2B/E4B use the otherwise-identical earlier template revision, which
    # stops at the model role opener when thinking is disabled.
    monkeypatch.setattr(tokenizer, "name_or_path", "google/gemma-4-E4B-it")
    monkeypatch.setattr(tokenizer, "chat_template", "")
    earlier_renderer = Gemma4Renderer(tokenizer)
    earlier_text = tokenizer.decode(
        earlier_renderer.render_ids(messages, add_generation_prompt=True),
        skip_special_tokens=False,
    )
    assert earlier_text.endswith("<|turn>model\n")


def test_enable_thinking_controls_derived_retention_and_rejects_conflicts():
    tokenizer, _ = _gemma4()
    disabled = Gemma4Renderer(tokenizer, Gemma4RendererConfig(enable_thinking=False))
    assert disabled.effective_thinking_retention == "all"

    enabled = Gemma4Renderer(tokenizer, Gemma4RendererConfig(enable_thinking=True))
    assert enabled.effective_thinking_retention == "tool_cycle"

    # preserve_thinking widens only the tool-call gate; the bridge policy follows enable_thinking.
    preserved = Gemma4Renderer(
        tokenizer,
        Gemma4RendererConfig(enable_thinking=True, preserve_thinking=True),
    )
    assert preserved.effective_thinking_retention == "tool_cycle"

    # Narrowing the bridge policy is always safe; widening it with thinking on is not.
    conservative = Gemma4Renderer(
        tokenizer,
        Gemma4RendererConfig(enable_thinking=False, thinking_retention="tool_cycle"),
    )
    assert conservative.effective_thinking_retention == "tool_cycle"
    with pytest.raises(ValueError, match="enable_thinking=True implies"):
        Gemma4RendererConfig(enable_thinking=True, thinking_retention="all")


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "tool", "content": "orphan"}],
        [
            {"role": "assistant", "content": "No call."},
            {"role": "tool", "content": "orphan"},
        ],
        [
            {
                "role": "assistant",
                "content": "",
                "tool_responses": [{"name": "legacy", "response": "done"}],
            },
            {"role": "tool", "content": "still orphaned"},
        ],
    ],
)
def test_unconsumed_tool_messages_raise(messages):
    tokenizer, renderer = _gemma4()
    with pytest.raises(ValueError, match="Unconsumed tool message"):
        renderer.render_ids(messages)


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_tool_cycle_matches_canonical_template(enable_thinking):
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(
        tokenizer, Gemma4RendererConfig(enable_thinking=enable_thinking)
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Look up the weather.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"}
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    messages = [
        {"role": "user", "content": "Weather in Berlin?"},
        {
            "role": "assistant",
            "reasoning_content": "I should call the weather tool."
            if not enable_thinking
            else None,
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": {"city": "Berlin"},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": '{"temperature": 24, "unit": "C"}',
        },
        {
            "role": "assistant",
            "reasoning_content": "I can now answer." if not enable_thinking else None,
            "content": "It is 24 C.",
        },
    ]

    expected = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
        return_dict=False,
    )
    assert renderer.render_ids(messages, tools=tools) == list(expected)


def test_disabled_thinking_post_tool_completion_matches_sampled_stream():
    """A post-tool assistant message continues the existing model turn.

    The 26B/31B generation prompt prefills an empty thought channel before the
    initial completion, but the disabled-thinking post-tool prompt does not
    insert another one. A later full rerender must preserve that exact stream.
    """
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(tokenizer, Gemma4RendererConfig(enable_thinking=False))
    tools = [
        {
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Look up the weather.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    user = {"role": "user", "content": "Weather in Berlin?"}
    tool_call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "weather",
                    "arguments": {"city": "Berlin"},
                },
            }
        ],
    }
    tool_response = {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": '{"temperature": 24}',
    }
    final = {"role": "assistant", "content": "It is 24 C."}

    initial_prompt = renderer.render_ids(
        [user], tools=tools, add_generation_prompt=True
    )
    tool_call_prompt = renderer.render_ids(
        [user, tool_call], tools=tools, add_generation_prompt=True
    )
    assert tool_call_prompt[: len(initial_prompt)] == initial_prompt
    tool_call_completion = tool_call_prompt[len(initial_prompt) :]

    post_tool_prompt = renderer.bridge_to_next_turn(
        initial_prompt,
        tool_call_completion,
        [tool_response],
        tools=tools,
    )
    assert post_tool_prompt is not None

    final_completion = tokenizer.encode(final["content"], add_special_tokens=False) + [
        renderer.get_stop_token_ids()[0]
    ]
    reminder = {"role": "user", "content": "Please summarize."}
    extended_stream = renderer.bridge_to_next_turn(
        post_tool_prompt.token_ids,
        final_completion,
        [reminder],
        tools=tools,
    )
    assert extended_stream is not None
    rerendered = renderer.render_ids(
        [user, tool_call, tool_response, final, reminder],
        tools=tools,
        add_generation_prompt=True,
    )
    assert rerendered == extended_stream.token_ids


def test_parser_extracts_reasoning_and_multiple_typed_tool_calls():
    tokenizer, renderer = _gemma4()
    text = (
        "<|channel>thought\nI need two lookups.\n<channel|>"
        '<|tool_call>call:weather{city:<|"|>Berlin<|"|>,days:2}'
        "<tool_call|>"
        "<|tool_call>call:flags{enabled:true,values:[1,null]}<tool_call|>"
    )
    parsed = renderer.parse_response(tokenizer.encode(text, add_special_tokens=False))

    assert parsed.reasoning_content == "I need two lookups."
    assert parsed.content == ""
    assert [(call.name, call.arguments) for call in parsed.tool_calls] == [
        ("weather", {"city": "Berlin", "days": 2}),
        ("flags", {"enabled": True, "values": [1, None]}),
    ]


def test_parser_recovers_prompt_opened_post_tool_reasoning():
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(tokenizer, Gemma4RendererConfig(enable_thinking=True))
    tool_call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "weather", "arguments": {"city": "Berlin"}},
    }
    messages = [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "", "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": "call-1", "content": "sunny"},
    ]
    expected_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
        return_dict=False,
    )
    prompt = renderer.render_ids(messages, add_generation_prompt=True)

    assert prompt == list(expected_prompt)
    assert tokenizer.decode(prompt, skip_special_tokens=False).endswith(
        "<|channel>thought\n"
    )

    completion = tokenizer.encode(
        "Need synthesize.\n<channel|>It is sunny.<turn|>",
        add_special_tokens=False,
    )

    parsed = renderer.parse_response(completion, prompt_ids=prompt)

    assert parsed.reasoning_content == "Need synthesize."
    assert parsed.content == "It is sunny."
    assert parsed.tool_calls == []

    # Initial-turn content without a channel closer remains ordinary content.
    direct = renderer.parse_response(
        tokenizer.encode("Direct answer.<turn|>", add_special_tokens=False)
    )
    assert direct.reasoning_content is None
    assert direct.content == "Direct answer."


def _image_renderer():
    """A Gemma 4 renderer with a live ``Gemma4Processor``, or a skip."""
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(
        tokenizer, processor=load_test_processor("google/gemma-4-31B-it")
    )
    try:
        renderer._get_processor()
    except (RuntimeError, OSError) as exc:  # pragma: no cover - env dependent
        pytest.skip(f"Gemma4Processor unavailable: {exc}")
    return tokenizer, renderer


def _tiny_image():
    from PIL import Image

    return Image.new("RGB", (224, 224), color=(128, 192, 255))


@pytest.mark.multimodal
@pytest.mark.parametrize("size", [(224, 224), (448, 224), (224, 448)])
def test_real_processor_keeps_one_batched_row_per_image(size):
    """Guard the ``MultiModalFieldConfig.batched('image')`` contract with
    live Gemma4Processor output rather than synthetic tensor shapes."""
    from PIL import Image

    _, renderer = _image_renderer()
    image = Image.new("RGB", size, color=(128, 192, 255))
    rendered = renderer.render(
        [{"role": "user", "content": [{"type": "image", "image": image}]}]
    )
    item = rendered.multi_modal_data.mm_items["image"][0]
    placeholder = rendered.multi_modal_data.mm_placeholders["image"][0]

    assert item["pixel_values"].shape[0] == 1
    assert item["image_position_ids"].shape[0] == 1
    assert item["pixel_values"].shape[1] == item["image_position_ids"].shape[1]
    assert placeholder.length > 0


@pytest.mark.multimodal
def test_schema_unified_image_parts_still_expand_image_tokens():
    """``Dataset.from_list`` unifies the Arrow schema across a content list,
    so an image part round-tripped through a dataset carries ``text: None``
    (and text parts carry ``image: None``). Dispatching on ``"text" in part``
    before classifying media would route the image into the text branch,
    emit nothing, and silently skip soft-token expansion."""
    tokenizer, renderer = _image_renderer()
    image = _tiny_image()
    plain = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "What is this?"},
            ],
        }
    ]
    schema_unified = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image, "text": None},
                {"type": "text", "text": "What is this?", "image": None},
            ],
        }
    ]

    baseline = renderer.render(plain)
    roundtripped = renderer.render(schema_unified)

    image_id = tokenizer.convert_tokens_to_ids("<|image|>")
    assert baseline.token_ids.count(image_id) > 0
    assert roundtripped.token_ids == baseline.token_ids
    assert (
        roundtripped.multi_modal_data.mm_hashes == baseline.multi_modal_data.mm_hashes
    )
    assert (
        roundtripped.multi_modal_data.mm_placeholders
        == baseline.multi_modal_data.mm_placeholders
    )


@pytest.mark.multimodal
def test_schema_unified_tool_response_image_parts_survive():
    """Same hazard on the tool-response path, which also has to keep
    accepting untyped text parts."""
    tokenizer, renderer = _image_renderer()
    image = _tiny_image()
    messages = [
        {"role": "user", "content": "Look it up."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "screenshot", "arguments": {}},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": [
                {"type": "image", "image": image, "text": None},
                {"type": "text", "text": "captured", "image": None},
            ],
        },
    ]
    rendered = renderer.render(messages)

    image_id = tokenizer.convert_tokens_to_ids("<|image|>")
    assert rendered.token_ids.count(image_id) > 0
    assert rendered.multi_modal_data.mm_hashes["image"]
    assert "captured" in tokenizer.decode(rendered.token_ids, skip_special_tokens=False)


def test_untyped_text_parts_render_in_tool_responses():
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(tokenizer)
    messages = [
        {"role": "user", "content": "Check."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "check", "arguments": {}},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": [{"text": "all good"}],
        },
    ]
    text = tokenizer.decode(renderer.render_ids(messages), skip_special_tokens=False)
    assert "all good" in text


def test_system_content_lists_reject_media_parts():
    """The text-only guard must not be fooled by a schema-unified image
    part's ``text: None`` key, which would drop the image silently."""
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(tokenizer)
    messages = [
        {
            "role": "system",
            "content": [{"type": "image", "image": object(), "text": None}],
        },
        {"role": "user", "content": "Hi"},
    ]
    with pytest.raises(ValueError, match="text parts only"):
        renderer.render_ids(messages)


def test_legacy_assistant_tool_responses_preserve_mask_contract():
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(tokenizer)
    messages = [
        {"role": "user", "content": "Check."},
        {
            "role": "assistant",
            "content": "Done.",
            "tool_responses": [{"name": "check", "response": {"ok": True}}],
        },
    ]
    rendered = renderer.render(messages)

    for index, message_index in enumerate(rendered.message_indices):
        if message_index == 1:
            assert rendered.is_content[index] == rendered.sampled_mask[index]


def test_legacy_assistant_tool_calls_and_responses_keep_post_response_content_and_close_turn():
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(tokenizer)
    messages = [
        {"role": "user", "content": "Check."},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "check", "arguments": {"city": "Rome"}},
                }
            ],
            "tool_responses": [{"name": "check", "response": {"ok": True}}],
            "content": "Final answer.",
        },
    ]
    rendered = renderer.render(messages)
    decoded = tokenizer.decode(rendered.token_ids, skip_special_tokens=False)
    call_pos = decoded.index("<|tool_call>")
    resp_end_pos = decoded.index("<tool_response|>")
    answer_pos = decoded.index("Final answer.")
    assert call_pos < resp_end_pos < answer_pos
    assert decoded.endswith("Final answer.<turn|>\n")
    for index, message_index in enumerate(rendered.message_indices):
        if message_index == 1:
            assert rendered.is_content[index] == rendered.sampled_mask[index]


def test_bridge_across_user_turn_is_exact_with_thinking_off():
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(tokenizer, Gemma4RendererConfig(enable_thinking=False))
    first = [{"role": "user", "content": "A"}]
    assistant = {"role": "assistant", "content": "B"}
    next_turn = [{"role": "user", "content": "C"}]

    previous_prompt_ids = renderer.render_ids(first, add_generation_prompt=True)
    previous_full_ids = renderer.render_ids(first + [assistant])
    previous_completion_ids = previous_full_ids[len(previous_prompt_ids) :]

    bridged = renderer.bridge_to_next_turn(
        previous_prompt_ids,
        previous_completion_ids,
        next_turn,
    )
    assert bridged is not None
    assert bridged.token_ids == renderer.render_ids(
        first + [assistant] + next_turn,
        add_generation_prompt=True,
    )


@pytest.mark.parametrize("preserve_thinking", [False, True])
def test_bridge_drops_thinking_at_new_user_turn(preserve_thinking):
    """With thinking on, the template strips a non-tool-call turn's reasoning once a
    later user query exists, so the sampled stream cannot be extended in place."""
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(
        tokenizer,
        Gemma4RendererConfig(enable_thinking=True, preserve_thinking=preserve_thinking),
    )
    first = [{"role": "user", "content": "A"}]
    assistant = {"role": "assistant", "content": "B", "reasoning_content": "why B"}
    next_turn = [{"role": "user", "content": "C"}]

    previous_prompt_ids = renderer.render_ids(first, add_generation_prompt=True)
    previous_full_ids = renderer.render_ids(first + [assistant])
    previous_completion_ids = previous_full_ids[len(previous_prompt_ids) :]
    assert "why B" in tokenizer.decode(previous_completion_ids)

    rerendered = renderer.render_ids(
        first + [assistant] + next_turn, add_generation_prompt=True
    )
    assert "why B" not in tokenizer.decode(rerendered)
    assert (
        renderer.bridge_to_next_turn(
            previous_prompt_ids,
            previous_completion_ids,
            next_turn,
        )
        is None
    )


_WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Look up the weather.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def _weather_call(index: int, cities: list[str], content: str, reasoning: str | None):
    """Assistant turn ``index``: one ``weather`` call per city, in order."""
    return {
        "role": "assistant",
        "reasoning_content": reasoning,
        "content": content,
        "tool_calls": [
            {
                "id": f"call-{index}-{k}",
                "type": "function",
                "function": {"name": "weather", "arguments": {"city": city}},
            }
            for k, city in enumerate(cities)
        ],
    }


def _weather_responses(index: int, cities: list[str]):
    """The tool responses to ``_weather_call(index, cities, ...)``, in call order."""
    return [
        {
            "role": "tool",
            "tool_call_id": f"call-{index}-{k}",
            "content": f'{{"temperature": {20 + k}}}',
        }
        for k in range(len(cities))
    ]


@pytest.mark.parametrize("enable_thinking", [False, True])
@pytest.mark.parametrize("cycles", [1, 2])
@pytest.mark.parametrize("calls", [1, 2])
def test_content_before_tool_call_rerenders_as_sampled(enable_thinking, cycles, calls):
    """Visible content on a tool-calling turn precedes all its calls in the stream.

    Generation halts at ``<|tool_response>`` right after the calls, so a
    sampled ``[thought] prose <|tool_call>A<tool_call|>[<|tool_call>B<tool_call|>]``
    turn can only carry its prose before its calls. Re-rendering the parsed
    messages must reproduce that stream byte for byte, across one and two tool
    cycles of one or two calls each: the open turn, the bridged prompt once its
    responses land, and the completed episode.
    """
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(
        tokenizer, Gemma4RendererConfig(enable_thinking=enable_thinking)
    )

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    user = {"role": "user", "content": "Weather in Berlin, Paris, Rome and Oslo?"}
    stream = renderer.render_ids(
        [user], tools=_WEATHER_TOOLS, add_generation_prompt=True
    )
    messages = [user]
    turns = [["Berlin", "Paris"], ["Rome", "Oslo"]]
    for index, turn_cities in enumerate(turns[:cycles]):
        cities = turn_cities[:calls]
        thought = ""
        if enable_thinking:
            # The first turn samples its own opener; after a tool response the
            # bridged prompt already ends with ``<|channel>thought\n``.
            opener = "<|channel>thought\n" if index == 0 else ""
            thought = f"{opener}Need {' and '.join(cities)}.\n<channel|>"
        prose = f"Checking {' and '.join(cities)}."
        completion = encode(
            thought
            + prose
            + "".join(
                f'<|tool_call>call:weather{{city:<|"|>{city}<|"|>}}<tool_call|>'
                for city in cities
            )
            + "<|tool_response>"
        )
        parsed = renderer.parse_response(
            completion, tools=_WEATHER_TOOLS, prompt_ids=stream
        )
        assert parsed.content == prose
        assert [(call.name, call.arguments) for call in parsed.tool_calls] == [
            ("weather", {"city": city}) for city in cities
        ]
        assert parsed.reasoning_content == (
            f"Need {' and '.join(cities)}." if enable_thinking else None
        )
        turn = _weather_call(index, cities, parsed.content, parsed.reasoning_content)
        assert renderer.render_ids([*messages, turn], tools=_WEATHER_TOOLS) == (
            stream + completion
        )

        responses = _weather_responses(index, cities)
        bridged = renderer.bridge_to_next_turn(
            stream, completion, responses, tools=_WEATHER_TOOLS
        )
        assert bridged is not None
        assert bridged.token_ids[: len(stream) + len(completion)] == stream + completion
        messages += [turn, *responses]
        assert bridged.token_ids == renderer.render_ids(
            messages, tools=_WEATHER_TOOLS, add_generation_prompt=True
        )
        stream = list(bridged.token_ids)

    final_thought = "Done.\n<channel|>" if enable_thinking else ""
    final = encode(f"{final_thought}All checked.") + [renderer._turn_end]
    parsed_final = renderer.parse_response(
        final, tools=_WEATHER_TOOLS, prompt_ids=stream
    )
    messages.append(
        {
            "role": "assistant",
            "reasoning_content": parsed_final.reasoning_content,
            "content": parsed_final.content,
        }
    )
    stream += final

    rerendered = renderer.render_ids(messages, tools=_WEATHER_TOOLS)
    assert rerendered == stream + encode("\n")


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_bridge_after_tool_response_matches_rerender_with_pre_call_content(
    enable_thinking,
):
    """Mid-episode state: a tool-calling turn with prose, its response landed.

    The bridged prompt and a full re-render with a generation prompt must
    agree, which requires the turn to stay open after the responses.
    """
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(
        tokenizer, Gemma4RendererConfig(enable_thinking=enable_thinking)
    )
    user = {"role": "user", "content": "Weather in Berlin?"}
    reasoning = "Need Berlin." if enable_thinking else None
    call = _weather_call(0, ["Berlin"], "Checking Berlin.", reasoning)
    responses = _weather_responses(0, ["Berlin"])

    prompt = renderer.render_ids(
        [user], tools=_WEATHER_TOOLS, add_generation_prompt=True
    )
    full = renderer.render_ids(
        [user, call], tools=_WEATHER_TOOLS, add_generation_prompt=True
    )
    assert full[: len(prompt)] == prompt
    completion = full[len(prompt) :]
    assert completion[-1] == renderer._tool_response_start

    bridged = renderer.bridge_to_next_turn(
        prompt, completion, responses, tools=_WEATHER_TOOLS
    )
    assert bridged is not None
    assert bridged.token_ids == renderer.render_ids(
        [user, call, *responses], tools=_WEATHER_TOOLS, add_generation_prompt=True
    )


@pytest.mark.parametrize("calls", [1, 2])
def test_content_before_tool_call_is_a_documented_template_deviation(calls):
    """Pins the stock template's placement so a change to it is noticed.

    Google's template renders a tool-calling message's content after its calls
    and the folded tool responses, then closes the turn (HF discussion #115).
    When the model samples prose before a call, the stream has it there, and
    the trainer needs re-render and bridge byte-identical to that stream, so
    the renderer keeps the prose before the calls and leaves the turn open
    after the responses. With a later assistant message the turn close is
    absent in both, so only the prose moves; mid-episode the template also
    emits a ``<turn|>`` that the renderer omits.
    """
    tokenizer, _ = _gemma4()
    renderer = Gemma4Renderer(tokenizer, Gemma4RendererConfig(enable_thinking=True))
    prose = "Checking the weather."
    cities = ["Berlin", "Paris"][:calls]
    user = {"role": "user", "content": "Weather in Berlin and Paris?"}
    call = _weather_call(0, cities, prose, "Need the weather.")
    responses = _weather_responses(0, cities)
    final = {"role": "assistant", "reasoning_content": "Done.", "content": "20 C."}

    def template(messages):
        return tokenizer.apply_chat_template(
            messages, tools=_WEATHER_TOOLS, tokenize=False, enable_thinking=True
        )

    def ours(messages):
        return tokenizer.decode(renderer.render_ids(messages, tools=_WEATHER_TOOLS))

    completed = [user, call, *responses, final]
    assert template(completed).rindex("<tool_response|>") < template(completed).index(
        prose
    )
    rendered = ours(completed)
    assert rendered.count("<|tool_call>") == calls
    assert (
        rendered.index("<channel|>")
        < rendered.index(prose)
        < rendered.index("<|tool_call>")
    )
    assert rendered.replace(prose, "") == template(completed).replace(prose, "")

    mid_episode = [user, call, *responses]
    assert template(mid_episode).endswith(f"<tool_response|>{prose}<turn|>\n")
    assert ours(mid_episode).endswith("<tool_response|>")
    assert ours(mid_episode).replace(prose, "") + f"{prose}<turn|>\n" == template(
        mid_episode
    )


def teardown_module():
    """Release model resources when this module finishes, not at process exit."""
    _gemma4.cache_clear()
