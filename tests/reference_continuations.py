"""Live responses derived from the independent template/encoder oracle.

History serialization is not always a live completion: R1 drops reasoning,
Harmony drops final-turn analysis, and Gemma drops empty thinking prefills.
These explicit adapters describe those reference contracts. Never repair a
prefix mismatch by silently slicing at a common prefix or asking our renderer
to supply the expected output.
"""

import hashlib
import json
import re

from reference_rendering import _harmony_messages, render_reference

REASONING = "Check the weather carefully."
ANSWER = "It is sunny in Tokyo."

MESSAGES = [{"role": "user", "content": "Check the weather."}]
"""The conversation every reply the fixture pins answers (``served_key``)."""


def reference_continuation(tok, case, kwargs, messages, tools, *, calls=0, content=""):
    """(prompt, completion, reasoning) of the reference's live reply: ``ANSWER``,
    or ``calls`` tool calls with ``content`` beside them."""
    options = {
        k: v for k, v in (dict(case.oracle_defaults) | kwargs).items() if v is not None
    }

    def render(conversation, generation=False, **overrides):
        return render_reference(
            tok,
            conversation,
            oracle=case.oracle,
            tools=tools,
            add_generation_prompt=generation,
            **(options | overrides),
        )

    prompt = render(messages, generation=True)
    prompt_text = tok.decode(prompt, skip_special_tokens=False)
    # Resolve the mode from a reference user-turn prefix even when a tool
    # observation continues the same assistant turn without repeating it.
    first_user = next(
        i for i, message in enumerate(messages) if message["role"] == "user"
    )
    mode_prefix = tok.decode(render(messages[: first_user + 1], generation=True))
    disabled = bool(
        re.search(r"(?:</think>|</think:opensource>|<channel\|>)\s*$", mode_prefix)
    )
    assistant = {"role": "assistant", "content": content if calls else ANSWER}
    if not disabled:
        assistant["reasoning_content"] = REASONING
    if calls:
        assistant["tool_calls"] = [
            {
                "id": f"functions.get_weather:{index}",
                "type": "function",
                "function": {"name": "get_weather", "arguments": {"city": city}},
            }
            for index, city in enumerate(["Tokyo", "Berlin"][:calls])
        ]
        if case.resolved_renderer in {"deepseek-v3", "deepseek-r1"}:
            # These upstream templates require null content and JSON strings.
            assistant["content"] = content or None
            for call in assistant["tool_calls"]:
                fn = call["function"]
                fn["arguments"] = json.dumps(fn["arguments"])

    # Raw-history modes expect an already serialized assistant body. Serialize
    # our structured fixture through the reference's normal branch; these flags
    # do not change the live generation prefix (checked independently below).
    serialization = {
        key: False
        for key in ("raw_last_assistant", "render_assistant_messages_raw")
        if options.get(key)
    }
    assert render(messages, generation=True, **serialization) == prompt
    full = render(messages + [assistant], **serialization)
    full_text = tok.decode(full, skip_special_tokens=False)

    if case.oracle == "harmony" and not calls:
        from openai_harmony import (
            Conversation,
            HarmonyEncodingName,
            Message,
            Role,
            RenderConversationConfig,
            load_harmony_encoding,
        )

        encoder = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
        history = _harmony_messages(
            messages,
            tools=tools,
            reasoning_effort=options.get("reasoning_effort", "medium"),
            conversation_start_date=options.get("conversation_start_date"),
        )
        history += [
            Message.from_role_and_content(Role.ASSISTANT, REASONING).with_channel(
                "analysis"
            ),
            Message.from_role_and_content(Role.ASSISTANT, ANSWER).with_channel("final"),
        ]
        full = encoder.render_conversation_for_training(
            Conversation.from_messages(history),
            RenderConversationConfig(auto_drop_analysis=False),
        )
    elif case.resolved_renderer == "deepseek-r1" and prompt_text.endswith("<think>\n"):
        # R1's generation prompt opens thinking, but its history branch removes
        # it. Restore the live reasoning segment before the template's answer.
        prefill = "<think>\n"
        assert prompt_text.endswith(prefill)
        history_prefix = prompt_text[: -len(prefill)]
        assert full_text.startswith(history_prefix)
        full_text = (
            prompt_text + REASONING + "</think>" + full_text[len(history_prefix) :]
        )
        full = tok.encode(full_text, add_special_tokens=False)
    elif case.resolved_renderer == "gemma4" and prompt_text.endswith(
        "<|channel>thought\n<channel|>"
    ):
        prefill = "<|channel>thought\n<channel|>"
        assert prompt_text.endswith(prefill)
        history_prefix = prompt_text[: -len(prefill)]
        assert full_text.startswith(history_prefix)
        full_text = prompt_text + full_text[len(history_prefix) :]
        full = tok.encode(full_text, add_special_tokens=False)
    elif (
        case.resolved_renderer == "laguna-s-2.1"
        and disabled
        and options.get("preserve_thinking")
    ):
        # History preserves an empty opener; generation supplies only the close.
        history_prefix = prompt_text.removesuffix("</think>") + "<think></think>"
        assert full_text.startswith(history_prefix)
        full_text = prompt_text + full_text[len(history_prefix) :]
        full = tok.encode(full_text, add_special_tokens=False)

    if (
        case.resolved_renderer in {"kimi-k2.5", "kimi-k2.6"}
        and messages[-1]["role"] == "tool"
    ):
        # Kimi's final-answer history branch strips the preceding tool turn's
        # reasoning as well as the final turn's reasoning. Extract only the
        # last assistant body and preserve the actual sampling prompt.
        header = "<|im_assistant|>assistant<|im_middle|>"
        body = tok.decode(full).rsplit(header, 1)[1]
        if not disabled:
            assert prompt_text.endswith(header + "<think>")
            assert body.startswith("<think></think>")
            body = REASONING + body[len("<think>") :]
        else:
            assert prompt_text.endswith(header + "</think>")
            assert body.startswith("</think>")
            body = body[len("</think>") :]
        full = tok.encode(prompt_text + body, add_special_tokens=False)

    assert full[: len(prompt)] == prompt, (
        "Reference history is not a live continuation; add an explicit oracle adapter",
        case.model,
        kwargs,
        prompt_text[-200:],
        tok.decode(full)[-300:],
    )
    completion = full[len(prompt) :]
    # Expectations come from the reference, never from parse_response. Some
    # non-reasoning templates intentionally ignore reasoning_content inputs.
    reasoning = REASONING if REASONING in tok.decode(completion) else ""
    return prompt, completion, reasoning


AFTER = "\nAfter."
"""Text a reply carries after its last tool call."""

BEFORE = "Before."
"""Content a reference tool-call reply carries beside its call, where the
template puts it (before the call, except Gemma 4 and Harmony's final message)."""

BEFORE_KWARGS: dict[str, dict | None] = {
    # The template can't render text beside a call: it drops the calls.
    "deepseek-v3": None,
}
"""Template settings of the reply with ``BEFORE`` beside its call, by renderer
(default: the template's defaults); ``None`` has no such reply."""

# Hand-written replies, each turning on one rule of its format's vLLM parsers:
# name -> (model, completion text).
SERVED_REPLIES = {
    # deepseek_r1, a legacy reasoning parser: the content is all the text after
    # the first </think>, a repeated one included.
    "deepseek-r1-repeated-think-end": (
        "deepseek-ai/DeepSeek-R1",
        "Check.</think>\n\nSure.</think>\nMore.<｜end▁of▁sentence｜>",
    ),
    # deepseek_v3 under tool_choice="auto": the content resumes after the
    # section's last <｜tool▁calls▁end｜>, a stray one after it included.
    "deepseek-v3-stray-calls-end": (
        "deepseek-ai/DeepSeek-V3",
        "A<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
        '```json\n{"city": "Tokyo"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>B'
        "<｜tool▁calls▁end｜>C<｜end▁of▁sentence｜>",
    ),
    "deepseek-r1-stray-calls-end": (
        "deepseek-ai/DeepSeek-R1",
        "Check.</think>A<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function"
        '<｜tool▁sep｜>get_weather\n```json\n{"city": "Tokyo"}\n```<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>B<｜tool▁calls▁end｜>C<｜end▁of▁sentence｜>",
    ),
}


def tool_reply_with_text_after(
    tok, renderer, case, kwargs, messages, tools, calls, content=""
):
    """The reference tool-call continuation (``content`` beside the calls) up to
    the renderer's first stop token, with ``AFTER`` inserted before that stop."""
    _, sampled, _ = reference_continuation(
        tok, case, kwargs, messages, tools, calls=calls, content=content
    )
    stops = set(renderer.get_stop_token_ids())
    end = next((i for i, token in enumerate(sampled) if token in stops), None)
    after = tok.encode(AFTER, add_special_tokens=False)
    if end is None:
        return sampled + after
    return sampled[:end] + after + [sampled[end]]


AUTO_TOOL_PARSERS = frozenset({"deepseek_v3"})
"""Tool parsers whose replies the fixture pins as served with the tools under
tool_choice="auto", whose parse renderers claims is vLLM's."""


def served_key(model, tools, completion_ids, chat_template_kwargs, tool_choice):
    """The fixture's key for a reply: a digest of the model, whether the request
    offers tools, the reply's token ids, the template kwargs it sends and its
    tool_choice, "auto". It names what vLLM serves only for the fixed
    ``MESSAGES`` and ``TOOLS``. The prompt isn't in it:
    gpt-oss's and Muse Glimmer's print today's date, which vLLM's parse doesn't
    read, so a key over it would expire the fixture daily."""
    if tool_choice != "auto":
        raise ValueError(f"the fixture pins no tool_choice={tool_choice!r} reply")
    inputs = [model, bool(tools), completion_ids, chat_template_kwargs, tool_choice]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
