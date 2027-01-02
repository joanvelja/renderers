"""Gemma 4: several thoughts in one turn, text next to tool calls, and when to bridge."""

from itertools import pairwise

import pytest

from renderers import Message, create_renderer, render_order
from renderers.configs import Gemma4RendererConfig
from tests.model_assets import load_test_tokenizer, official_tokenizer

pytestmark = pytest.mark.model

LABEL = "<|channel>thought\n"
USER: Message = {"role": "user", "content": "Weather?"}


@pytest.fixture(scope="module")
def tokenizer():
    return load_test_tokenizer("google/gemma-4-31B-it")


@pytest.fixture(scope="module")
def renderer(tokenizer):
    return create_renderer(tokenizer)


def _assistant(content="", **keys):
    return {"role": "assistant", "content": content, **keys}


def _parse(tokenizer, text, prompt="<|turn>model\n"):
    parsed = create_renderer(tokenizer).parse_response(
        tokenizer.encode(text, add_special_tokens=False),
        prompt_ids=tokenizer.encode(prompt, add_special_tokens=False),
    )
    calls = [call.name for call in parsed.tool_calls]
    return (
        parsed.reasoning_content,
        parsed.content,
        calls,
        parsed.reasoning_complete,
    )


@pytest.mark.parametrize("prompt", ["<|turn>model\n", LABEL])
def test_every_thought_is_reasoning(tokenizer, prompt):
    """A later thought used to be content, or to hide the content before it."""
    text = "One.<channel|>Yes.<|tool_call>call:f{}<tool_call|>" + LABEL + " Two."
    if prompt != LABEL:
        text = LABEL + text
    parsed = _parse(tokenizer, text, prompt)
    assert parsed == ("One. Two.", "Yes.", ["f"], False)
    parsed = _parse(tokenizer, text + "<channel|>No.", prompt)
    assert parsed == ("One. Two.", "Yes.No.", ["f"], True)


@pytest.mark.parametrize(
    ("text", "prompt", "reasoning", "content"),
    [
        # The newline after the label is one token with those that follow it.
        (LABEL + "\n  Hm.\n<channel|>Yes.", "", "Hm.", "Yes."),
        ("<|channel>", "", "", ""),
        ("<|channel>thought", "", "", ""),
        (LABEL + "Hm.", "", "Hm.", ""),
        # The label of a thought that the prompt has opened is in the prompt.
        ("thought", LABEL, "thought", ""),
        (LABEL + "Hm.", LABEL, "Hm.", ""),
        (f"thought\nHm.<channel|>{LABEL}So", LABEL, "thought\nHm.So", ""),
        ("Yes.<channel|>", "", None, "Yes."),
    ],
)
def test_the_label_of_a_thought_is_not_reasoning(
    tokenizer, text, prompt, reasoning, content
):
    assert _parse(tokenizer, text, prompt)[:2] == (reasoning, content)


@pytest.mark.parametrize(
    "answer",
    [
        [],
        [_assistant("No call.")],
        [_assistant(tool_responses=[{"name": "legacy", "response": "done"}])],
    ],
)
def test_results_without_a_call_are_refused(renderer, answer):
    with pytest.raises(ValueError, match="Unconsumed tool message"):
        renderer.render_ids([*answer, {"role": "tool", "content": "orphan"}])


@pytest.mark.parametrize("thinking", [False, True])
def test_question_after_results_keeps_message_spans_in_order(tokenizer, thinking):
    renderer = create_renderer(
        tokenizer, Gemma4RendererConfig(enable_thinking=thinking)
    )
    message, results = _step(0, 2, thinking)
    messages = [USER, message, *results, USER]
    rendered = renderer.render(messages, add_generation_prompt=True)
    spans = [span for span in rendered.message_token_spans() if span is not None]
    assert len(spans) == len(messages)
    assert all(left[1] <= right[0] for left, right in pairwise(spans))
    assert render_order(renderer, messages) == list(range(len(messages)))
    # The model stopped at the first response opener. The template closes the turn.
    assert tokenizer.decode([rendered.token_ids[spans[1][1] - 1]]) == "<|tool_response>"
    gap = slice(spans[-2][1], spans[-1][0])
    assert tokenizer.decode(rendered.token_ids[gap]) == "<turn|>\n"
    assert not any(rendered.sampled_mask[gap])
    assert not any(rendered.is_content[gap])


@pytest.mark.parametrize("thinking", [False, True])
def test_tool_text_cannot_open_an_assistant_thought(tokenizer, thinking):
    renderer = create_renderer(
        tokenizer, Gemma4RendererConfig(enable_thinking=thinking)
    )
    message, results = _step(0, 1, thinking)
    results[0]["content"] = "Example delimiter: " + LABEL
    prompt = renderer.render_ids([USER, message, *results], add_generation_prompt=True)
    text = ("Easy.<channel|>" if thinking else "") + "Sunny.<turn|>"
    ids = tokenizer.encode(text, add_special_tokens=False)
    parsed = renderer.parse_response(ids, prompt_ids=prompt)
    assert parsed.content == "Sunny."
    assert parsed.reasoning_content == ("Easy." if thinking else None)
    assert parsed.reasoning_complete


def _step(index, calls, thinking):
    """What the model writes with ``calls`` tool calls, as a message, and the results."""
    ids = [f"{index}-{i}" for i in range(calls)]
    keys = {"reasoning_content": f"Thought {index}."} if thinking else {}
    function = {"name": "weather", "arguments": {"city": "Rome"}}
    tool_calls = [{"id": i, "type": "function", "function": function} for i in ids]
    message = _assistant(f"Text {index}.", tool_calls=tool_calls, **keys)
    return message, [
        {"role": "tool", "tool_call_id": i, "content": "sunny"} for i in ids
    ]


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("calls", [1, 2])
def test_text_before_calls_stays_as_sampled(tokenizer, calls, thinking):
    """Over several steps, a full render has the tokens that the model wrote."""
    renderer = create_renderer(
        tokenizer, Gemma4RendererConfig(enable_thinking=thinking)
    )
    call = '<|tool_call>call:weather{city:<|"|>Rome<|"|>}<tool_call|>' * calls
    messages = [USER]
    prompt = renderer.render_ids(messages, add_generation_prompt=True)
    for index in range(3):
        thought = f"Thought {index}.\n<channel|>" if thinking else ""
        if thinking and index == 0:  # later, the prompt has the label
            thought = LABEL + thought
        text = f"{thought}Text {index}.{call}<|tool_response>"
        completion = tokenizer.encode(text, add_special_tokens=False)
        message, results = _step(index, calls, thinking)
        messages.append(message)
        assert renderer.render_ids(messages) == prompt + completion
        messages += results
        bridged = renderer.bridge_to_next_turn(prompt, completion, results)
        assert bridged is not None
        prompt = bridged.token_ids
        assert renderer.render_ids(messages, add_generation_prompt=True) == prompt


def test_the_template_moves_text_behind_the_results(tokenizer, renderer):
    """If this fails, Google has changed the template: compare it with ours again."""
    message, results = _step(0, 1, False)
    messages = [USER, message, *results]
    template = official_tokenizer("google/gemma-4-31B-it").apply_chat_template(
        messages, tokenize=False
    )
    assert template.endswith("<tool_response|>Text 0.<turn|>\n")
    ours = tokenizer.decode(renderer.render_ids(messages))
    assert ours.endswith("<tool_response|>")


def test_text_next_to_results_in_the_same_message_answers_them(tokenizer, renderer):
    message, _ = _step(0, 1, False)
    message["tool_responses"] = [{"name": "weather", "response": "sunny"}]
    rendered = tokenizer.decode(renderer.render_ids([USER, message]))
    assert rendered.endswith("<tool_response|>Text 0.<turn|>\n")


def test_masks_of_results_inside_an_assistant_message(renderer):
    responses = [{"name": "check", "response": {"ok": True}}]
    rendered = renderer.render([USER, _assistant("Done.", tool_responses=responses)])
    for owner, is_content, is_sampled in zip(
        rendered.message_indices, rendered.is_content, rendered.sampled_mask
    ):
        assert owner != 1 or is_content == is_sampled


def test_parts_of_results_inside_an_assistant_message(renderer):
    def render(response):
        responses = [{"name": "check", "response": response}]
        return renderer.render([USER, _assistant("Done.", tool_responses=responses)])

    parts = ["a", {"text": "b"}, {"type": "input_text", "text": "c"}]
    assert render(parts).token_ids == render("abc").token_ids
    with pytest.raises(ValueError, match="Unexpected content part"):
        render([{"type": "unknown"}])


@pytest.mark.parametrize("preserve", [False, True])
def test_a_question_drops_the_thought_of_the_answer_before_it(tokenizer, preserve):
    """Also with ``preserve_thinking``, which keeps thoughts next to tool calls only."""
    config = Gemma4RendererConfig(enable_thinking=True, preserve_thinking=preserve)
    renderer = create_renderer(tokenizer, config)
    prompt = renderer.render_ids([USER], add_generation_prompt=True)
    text = LABEL + "Easy.\n<channel|>Sunny.<turn|>"
    completion = tokenizer.encode(text, add_special_tokens=False)
    assert renderer.bridge_to_next_turn(prompt, completion, [USER]) is None
    messages = [USER, _assistant("Sunny.", reasoning_content="Easy."), USER]
    assert "Easy." not in tokenizer.decode(renderer.render_ids(messages))


def test_thinking_retention_agrees_with_enable_thinking():
    Gemma4RendererConfig(enable_thinking=False, thinking_retention="all")
    Gemma4RendererConfig(enable_thinking=False, thinking_retention="tool_cycle")
    Gemma4RendererConfig(enable_thinking=True, thinking_retention="tool_cycle")
    with pytest.raises(ValueError, match="enable_thinking=True implies"):
        Gemma4RendererConfig(enable_thinking=True, thinking_retention="all")
