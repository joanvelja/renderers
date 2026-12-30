"""Rendering with ``process_multimodal=False``: one token per image or clip.

The inference engine gets the raw media next to the token ids and puts the
right number of tokens in place of each one.
"""

from __future__ import annotations

import numpy as np
import pytest

from renderers import create_renderer
from renderers.base import PlaceholderRange, build_training_sample, is_multimodal
from tests.model_assets import load_test_processor, load_test_tokenizer

pytestmark = [pytest.mark.model, pytest.mark.multimodal]

PROCESSED = [
    "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.6-35B-A3B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.8-Flash-Next",
    "Qwen/Qwen4-35B-A3B",
    "moonshotai/Kimi-K2.5",
    "google/gemma-4-26B-A4B-it",
    "thinkingmachines/Inkling",
]
RAW_ONLY = [
    "zai-org/GLM-5.3-Flash-BF16",
    "meta-models/Muse-Glimmer-30B",
    "thinkingmachines/Inkling-2-Mini",
]
TOOL_IMAGES = [
    m
    for m in PROCESSED + RAW_ONLY
    if m not in ("moonshotai/Kimi-K2.5", "thinkingmachines/Inkling")
]
# Tokens that the engine adds before and after the placeholders of an image.
FRAME = {"google/gemma-4-26B-A4B-it": (1, 1), "thinkingmachines/Inkling": (1, 0)}

# Text that spells the token of an image in the raw render.
LITERAL = {
    "google/gemma-4-26B-A4B-it": "<|image|>",
    "thinkingmachines/Inkling": "<|content_image|>",
}


class _NoProcessor:
    def __getattr__(self, name):
        raise AssertionError("the image processor must not be used")


def _renderer(model, *, raw=True):
    renderer = create_renderer(load_test_tokenizer(model))
    if hasattr(renderer, "_processor"):
        renderer._processor = _NoProcessor() if raw else load_test_processor(model)
    return renderer


def _image(model, image):
    if model.startswith("moonshotai/"):  # its template reads only this key
        return {"type": "image_url", "image_url": image}
    return {"type": "image", "image": image}


def _chat(first, second):
    return [
        {"role": "system", "content": "Be brief."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare "},
                first,
                {"type": "text", "text": " with this:"},
                second,
            ],
        },
        {"role": "user", "content": [first, {"type": "text", "text": "And now?"}]},
    ]


def _tool_chat(image):
    call = {"name": "screenshot", "arguments": {"page": 1}}
    return [
        {"role": "user", "content": "Take a screenshot."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function", "function": call}],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "screenshot",
            "content": [{"type": "text", "text": "Done."}, image],
        },
    ]


def _collapse(rendered, model):
    """Turn each expanded image back into the one token that stood for it."""
    before, after = FRAME.get(model, (0, 0))
    spans = sorted(
        (r.offset - before, r.offset + r.length + after)
        for ranges in rendered.multi_modal_data.mm_placeholders.values()
        for r in ranges
    )
    keep = np.ones(len(rendered.token_ids), dtype=bool)
    for start, end in spans:
        keep[start:end] = False
        # Gemma 4's own token is the placeholder, not the begin token before it.
        keep[start + before if after else start] = True
    return [
        np.asarray(column)[keep].tolist()
        for column in (
            rendered.token_ids,
            rendered.message_indices,
            rendered.sampled_mask,
            rendered.is_content,
        )
    ]


def _assert_media(rendered, parts):
    assert [m.part for m in rendered.media] == parts
    offsets = [m.offset for m in rendered.media]
    assert offsets == sorted(set(offsets))
    expected = {}
    for media in rendered.media:
        expected.setdefault(media.kind, []).append(PlaceholderRange(media.offset, 1))
        if rendered.message_indices[media.offset] >= 0:
            assert rendered.is_content[media.offset]
    assert rendered.multi_modal_data.mm_placeholders == expected
    assert not rendered.multi_modal_data.mm_hashes
    assert not rendered.multi_modal_data.mm_items


@pytest.mark.parametrize("model", PROCESSED + RAW_ONLY)
def test_matches_the_official_template(model):
    first = _image(model, "https://example.invalid/a.png")
    second = _image(model, "https://example.invalid/b.png")
    messages = _chat(first, second)
    renderer = _renderer(model)
    rendered = renderer.render(
        messages, add_generation_prompt=True, process_multimodal=False
    )

    tokenizer = load_test_tokenizer(model)
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    expected = tokenizer.encode(text, add_special_tokens=False)
    if model.startswith("thinkingmachines/"):
        # vLLM adds all placeholders after the marker. The template has one.
        pad = tokenizer.convert_tokens_to_ids("<|unused_200054|>")
        expected = [t for t in expected if t != pad]
    assert rendered.token_ids == expected
    _assert_media(rendered, [first, second, first])


@pytest.mark.parametrize("model", PROCESSED)
def test_expands_to_the_processed_render(model):
    Image = pytest.importorskip("PIL.Image")
    first = _image(model, Image.new("RGB", (224, 224), (128, 192, 255)))
    second = _image(model, Image.new("RGB", (448, 224), (10, 20, 30)))
    chats = [_chat(first, second)]
    if model in TOOL_IMAGES:
        chats.append(_tool_chat(first))
    for messages in chats:
        raw = _renderer(model).render(messages, process_multimodal=False)
        processed = _renderer(model, raw=False).render(messages)
        assert processed.media == []
        if model not in FRAME:
            [_, _, _, is_content] = _collapse(processed, model)
            assert is_content == raw.is_content
        assert _collapse(processed, model)[:3] == [
            raw.token_ids,
            raw.message_indices,
            raw.sampled_mask,
        ]


@pytest.mark.parametrize("model", PROCESSED + RAW_ONLY)
def test_bridge_continues_the_raw_prompt(model):
    tokenizer = load_test_tokenizer(model)
    config_type = type(create_renderer(tokenizer).config)
    numbered = "add_vision_id" in config_type.model_fields
    config = config_type(
        thinking_retention="all", **({"add_vision_id": True} if numbered else {})
    )
    renderer = create_renderer(tokenizer, config)
    first = _image(model, "https://example.invalid/a.png")
    second = _image(model, "https://example.invalid/b.png")
    prompt = renderer.render(
        [{"role": "user", "content": [first]}],
        add_generation_prompt=True,
        process_multimodal=False,
    )
    # Sample the marker and repeat it in text before the second real image.
    # Neither may acquire a range or advance the image counter.
    [previous_image] = prompt.multi_modal_data.mm_placeholders["image"]
    pad = prompt.token_ids[previous_image.offset]
    literal = {"type": "text", "text": f"See {tokenizer.decode([pad])}."}
    new = [{"role": "user", "content": [literal, second]}]
    thinking = tokenizer.decode(prompt.token_ids).rstrip().endswith("<think>")
    answer = tokenizer.encode(
        "</think>Yes." if thinking else "Yes.", add_special_tokens=False
    )
    completion = [*answer, pad, renderer.get_stop_token_ids()[0]]
    bridged = renderer.bridge_to_next_turn(
        prompt.token_ids,
        completion,
        new,
        process_multimodal=False,
        previous_multi_modal_data=prompt.multi_modal_data,
    )
    assert bridged is not None
    previous = [*prompt.token_ids, *completion]
    assert bridged.token_ids[: len(previous)] == previous
    [media] = bridged.media
    assert media.part == second
    assert media.offset >= len(previous)
    assert prompt.multi_modal_data.mm_placeholders == {"image": [previous_image]}
    assert bridged.multi_modal_data.mm_placeholders == {
        "image": [previous_image, PlaceholderRange(media.offset, 1)]
    }
    assert bridged.token_ids[media.offset] == pad
    assert media.offset == max(i for i, t in enumerate(bridged.token_ids) if t == pad)
    if numbered:
        assert "Picture 2:" in tokenizer.decode(bridged.token_ids[len(previous) :])

    full = renderer.render(new, process_multimodal=False)
    [placed] = full.multi_modal_data.mm_placeholders["image"]
    assert placed.offset == max(i for i, t in enumerate(full.token_ids) if t == pad)
    assert placed.length == 1


@pytest.mark.parametrize("model", TOOL_IMAGES)
def test_images_in_tool_results(model):
    image = _image(model, "https://example.invalid/a.png")
    renderer = _renderer(model)
    rendered = renderer.render(_tool_chat(image), process_multimodal=False)
    _assert_media(rendered, [image])


def test_inkling_audio():
    model = "thinkingmachines/Inkling"
    renderer = _renderer(model)
    clip = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
    rendered = renderer.render(
        [{"role": "user", "content": [clip]}], process_multimodal=False
    )
    [media] = rendered.media
    assert (media.kind, media.part) == ("audio", clip)
    assert rendered.multi_modal_data.mm_placeholders == {
        "audio": [PlaceholderRange(media.offset, 1)]
    }
    tokens = load_test_tokenizer(model).convert_ids_to_tokens(
        rendered.token_ids[media.offset : media.offset + 3]
    )
    assert tokens == ["<|content_audio_input|>", "<|audio_end|>", "<|end_message|>"]


@pytest.mark.parametrize("model", FRAME)
def test_training_adds_the_tokens_around_placed_images(model):
    Image = pytest.importorskip("PIL.Image")
    before, after = FRAME[model]
    first = _image(model, Image.new("RGB", (224, 224)))
    second = _image(model, Image.new("RGB", (448, 224)))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"literal {LITERAL[model]}"},
                first,
                second,
            ],
        },
        {"role": "assistant", "content": "Two."},
    ]
    renderer = _renderer(model)
    raw = renderer.render(messages, process_multimodal=False)
    train = build_training_sample(
        renderer, messages, process_multimodal=False, content_sft_roles={"user"}
    )
    assert [m.offset for m in train.media] == [
        m.offset + (before + after) * i + before for i, m in enumerate(raw.media)
    ]
    assert len(train.token_ids) == len(raw.token_ids) + (before + after) * 2
    processed = build_training_sample(
        _renderer(model, raw=False), messages, content_sft_roles={"user"}
    )
    repeats = np.ones(len(train.token_ids), dtype=int)
    for m, r in zip(
        train.media, processed.multi_modal_data.mm_placeholders["image"], strict=True
    ):
        repeats[m.offset] = r.length
        assert train.loss_mask[m.offset - 1 : m.offset + 2] == [False, True, False]
    assert np.repeat(train.token_ids, repeats).tolist() == processed.token_ids
    assert np.repeat(train.loss_mask, repeats).tolist() == processed.loss_mask


def test_inkling2_training_sample_matches_the_template():
    """The template has the marker and one placeholder, which training repeats."""
    model = "thinkingmachines/Inkling-2-Mini"
    image = _image(model, "https://example.invalid/a.png")
    messages = _chat(image, image) + [{"role": "assistant", "content": "Two."}]
    sample = build_training_sample(
        _renderer(model), messages, process_multimodal=False, content_sft_roles={"user"}
    )
    tokenizer = load_test_tokenizer(model)
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    assert sample.token_ids == tokenizer.encode(text, add_special_tokens=False)
    pad = tokenizer.convert_tokens_to_ids("<|unused_200054|>")
    offsets = [i for i, t in enumerate(sample.token_ids) if t == pad]
    assert [m.offset for m in sample.media] == offsets and len(offsets) == 3
    for i in offsets:
        assert sample.loss_mask[i - 1 : i + 2] == [False, True, False]


def test_training_sample_lists_unprocessed_images():
    model = "Qwen/Qwen3.5-0.8B"
    image = _image(model, "https://example.invalid/a.png")
    messages = _tool_chat(image) + [{"role": "assistant", "content": "A page."}]
    renderer = _renderer(model)
    sample = build_training_sample(renderer, messages, process_multimodal=False)
    rendered = renderer.render(messages, process_multimodal=False)
    assert sample.token_ids == rendered.token_ids
    assert sample.media == rendered.media
    assert sample.multi_modal_data is None and sample.mm_token_type_ids is None


@pytest.mark.parametrize("model", PROCESSED + RAW_ONLY)
@pytest.mark.parametrize("key", ["image_url", "input_image"])
def test_input_image_is_an_image(model, key):
    """The name in OpenAI's Responses API, which the client sends to vLLM too."""
    renderer = _renderer(model)
    url = "data:image/png;base64,AAAA"
    chats = [
        [{"role": "user", "content": [{"type": "text", "text": "a"}, part]}]
        for part in (
            {"type": "image_url", "image_url": url},
            {"type": "input_image", key: url},
        )
    ]
    expected, actual = (renderer.render(c, process_multimodal=False) for c in chats)
    assert actual.token_ids == expected.token_ids
    assert [m.part for m in actual.media] == [chats[1][0]["content"][1]]


def test_qwen4_lists_audio_and_video():
    renderer = _renderer("Qwen/Qwen4-35B-A3B")
    parts = [{"type": k, k: "x"} for k in ("audio_url", "image_url", "video_url")]
    rendered = renderer.render(
        [{"role": "user", "content": parts}], process_multimodal=False
    )
    assert [(m.kind, m.part) for m in rendered.media] == [
        ("audio", parts[0]),
        ("image", parts[1]),
        ("video", parts[2]),
    ]
    pads = [f"<|{k}_pad|>" for k in ("audio", "image", "video")]
    ids = [rendered.token_ids[m.offset] for m in rendered.media]
    assert renderer._tokenizer.convert_ids_to_tokens(ids) == pads
    assert rendered.multi_modal_data.mm_placeholders == {
        m.kind: [PlaceholderRange(m.offset, 1)] for m in rendered.media
    }


def test_training_sample_needs_a_renderer_with_raw_media(monkeypatch):
    renderer = _renderer("Qwen/Qwen3.5-0.8B")
    monkeypatch.setattr(type(renderer), "supports_process_multimodal", False)
    with pytest.raises(NotImplementedError, match="process_multimodal=False"):
        build_training_sample(
            renderer, [{"role": "user", "content": "Hi"}], process_multimodal=False
        )


def test_training_sample_of_a_text_renderer():
    renderer = _renderer("Qwen/Qwen3-8B")
    assert not is_multimodal(renderer)
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    raw = build_training_sample(renderer, messages, process_multimodal=False)
    assert raw == build_training_sample(renderer, messages)
    assert raw.media == []
