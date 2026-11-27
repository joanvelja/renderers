"""Regenerate ``fixtures/vllm_chat_content.json``: what vLLM's chat path serves
under tool_choice="auto" for each reply ``test_roundtrip.py`` parses with a tool
parser in ``AUTO_TOOL_PARSERS``.

Two steps, from the repo root. The replies come from this project's environment,
so they are the ones the tests build:
``uv run python tests/vllm_chat_reference.py replies replies.json``. vLLM then
serves them where it imports (Linux):
``uv run --no-project --with vllm==0.33.0 --with-editable . python
tests/vllm_chat_reference.py serve replies.json``. The fixture records the vLLM
release that served it, which ``test_roundtrip.py`` requires to be
``VLLM_CHAT_PARITY``.

Each reply goes through vLLM's own parser stack as ``chat_completion/serving.py``
drives it, with the pair its model is served with (``vllm_parsers_for``), the
tools and ``tool_choice="auto"``, whole: the request adjusted as for any
tool_choice but "none" (``online_renderer.py:850-855``), the parser given the
prompt, the reply parsed (``serving.py:1014-1020``) and its message fields
assembled (``message_assembly.py:53-62``), tool calls kept. Its output is
detokenized by vLLM's own v1 detokenizer (``IncrementalDetokenizer``, primed with
the prompt, the stop token excluded), fast or slow as the tokenizer is.

The fixture maps a digest of each reply's inputs (``served_key``: the model,
whether tools are offered, the reply's ids, the template kwargs and the
tool_choice) to an index into its ``messages``, vLLM's content, reasoning and
tool calls (name, arguments), and records each model's pair. A reply whose
reasoning vLLM's pair leaves in the content, where renderers splits it off, is
refused.
"""

import json
import os
import sys
from functools import cache
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

FIXTURE = Path(__file__).parent / "fixtures" / "vllm_chat_content.json"


@cache
def _tokenizer(model):
    from renderers.base import load_tokenizer

    return load_tokenizer(model)


def replies(out_path):
    """Every reply the tests parse, with what serving it needs."""
    from parity import MODEL_CATALOG, TOOLS, kwarg_combinations
    from reference_continuations import (
        AUTO_TOOL_PARSERS,
        BEFORE,
        BEFORE_KWARGS,
        MESSAGES,
        SERVED_REPLIES,
        tool_reply_with_text_after,
    )

    from renderers import create_renderer
    from renderers.base import MODEL_RENDERER_MAP, vllm_parsers_for
    from renderers.configs import config_from_name

    cases = []
    for case in MODEL_CATALOG:
        name = case.resolved_renderer
        pair = vllm_parsers_for(config_from_name(name), case.model)
        if pair is None or pair.tool not in AUTO_TOOL_PARSERS:
            continue
        for kwargs in kwarg_combinations(case):
            for calls in [1, 2]:
                reply_id = f"{case.model}-{kwargs}-calls={calls}"
                cases.append((reply_id, case, case.model, name, kwargs, calls, ""))
        if (kwargs := BEFORE_KWARGS.get(name, {})) is not None:
            reply_id = f"{case.model}-{kwargs}-{BEFORE}-calls=1"
            cases.append((reply_id, case, case.model, name, kwargs, 1, BEFORE))
    for reply_id, (model, text) in SERVED_REPLIES.items():
        cases.append((reply_id, None, model, MODEL_RENDERER_MAP[model], {}, text, ""))

    out = []
    for reply_id, case, model, name, kwargs, how, content in cases:
        tok = _tokenizer(model)
        renderer = create_renderer(
            tok, config_from_name(name), chat_template_kwargs=kwargs or None
        )
        if isinstance(how, str):
            ids = tok.encode(how, add_special_tokens=False)
        else:
            ids = tool_reply_with_text_after(
                tok, renderer, case, kwargs, MESSAGES, TOOLS, how, content
            )
        pair = vllm_parsers_for(config_from_name(name), model)
        entry = {
            "id": reply_id,
            "model": model,
            "renderer": name,
            "pair": [pair.tool, pair.reasoning],
            # A None template kwarg is unset, which the request then doesn't send.
            "chat_template_kwargs": {k: v for k, v in kwargs.items() if v is not None},
            "ids": ids,
            "stops": renderer.get_stop_token_ids(),
        }
        prompt = renderer.render_ids(MESSAGES, tools=TOOLS, add_generation_prompt=True)
        split = renderer.parse_response(ids, tools=TOOLS, prompt_ids=prompt)
        entry["prompt"], entry["reasoning"] = prompt, split.reasoning_content
        out.append(entry)
        print(reply_id, flush=True)
    Path(out_path).write_text(json.dumps(out))


def _detokenize(tok, request, prompt_ids, ids):
    """The text of each of ``ids`` as vLLM's v1 detokenizer emits it for
    ``request``: its own ``IncrementalDetokenizer``, primed with the prompt (a
    ``DecodeStream`` for a fast tokenizer, ``detokenize_incrementally`` for a
    slow one)."""
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.detokenizer import IncrementalDetokenizer

    detokenizer = IncrementalDetokenizer.from_new_request(
        tok,
        EngineCoreRequest(
            request_id="fixture",
            prompt_token_ids=list(prompt_ids),
            mm_features=None,
            sampling_params=request.to_sampling_params(len(ids) + 1, {}),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        ),
    )
    pieces = []
    for t in ids:
        detokenizer.update([t], stop_terminated=False)
        pieces.append(detokenizer.get_next_output_text(finished=False, delta=True))
    return pieces


def _serve(tok, model, pair, prompt_ids, ids, stop_ids, *, ctk):
    """(reasoning, content, tool calls) of vLLM's whole reply to ``ids`` with
    the tools under tool_choice="auto": the calls as (name, arguments)."""
    from parity import TOOLS
    from reference_continuations import MESSAGES
    from vllm.entrypoints.openai.chat_completion.message_assembly import (
        assemble_chat_message_fields,
    )
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.parser_manager import ParserManager

    data = {"model": model, "messages": MESSAGES, "tools": TOOLS, "tool_choice": "auto"}
    if ctk:
        data["chat_template_kwargs"] = ctk
    request = ChatCompletionRequest.model_validate(data)
    parser_cls = ParserManager.get_parser(
        tool_parser_name=pair.tool,
        reasoning_parser_name=pair.reasoning,
        enable_auto_tools=True,
        model_name=model,
        is_harmony=False,
        tokenizer=tok,
    )
    template_kwargs = request.build_chat_params(None, "auto").chat_template_kwargs

    def parser():
        return parser_cls(
            tok, request.tools, chat_template_kwargs=template_kwargs, model_config=None
        )

    # A tool_choice but "none" adjusts the request (online_renderer.py:850-875).
    # The prompt it is given there first (set_prompt_token_ids) only matters to
    # the parse, not to the request.
    request = parser().adjust_request(request=request) or request
    stopped = bool(ids) and ids[-1] in stop_ids
    text_ids = ids[:-1] if stopped else ids
    pieces = _detokenize(tok, request, prompt_ids, text_ids)
    whole = parser()
    whole.set_prompt_token_ids(list(prompt_ids))
    reasoning, content, calls = whole.parse(
        "".join(pieces), request, enable_auto_tools=True, model_output_token_ids=ids
    )
    fields = assemble_chat_message_fields(
        request,
        reasoning,
        content,
        calls,
        enable_auto_tools=True,
        parser_cls=parser_cls,
    )
    return (
        fields.reasoning,
        fields.content,
        tuple((c.function.name, c.function.arguments) for c in fields.tool_calls),
    )


def serve(in_path):
    from importlib.metadata import version

    from parity import TOOLS
    from reference_continuations import served_key

    from renderers import VllmParsers

    pairs, served = {}, {}
    for reply in json.loads(Path(in_path).read_text()):
        model, ctk = reply["model"], reply["chat_template_kwargs"]
        tok = _tokenizer(model)
        pair = VllmParsers(*reply["pair"])
        pairs[model] = reply["pair"]
        reasoning, content, calls = _serve(
            tok,
            model,
            pair,
            reply["prompt"],
            reply["ids"],
            set(reply["stops"]),
            ctk=ctk,
        )
        content = content or ""
        split = reply["reasoning"]
        if reasoning is None and split and split.strip() in content:
            raise ValueError(
                f"{reply['id']}: vLLM's pair {pair} leaves the reasoning in the "
                f"content for {model}: fix the pair"
            )
        key = served_key(model, TOOLS, reply["ids"], ctk, "auto")
        message = (content, reasoning, calls)
        if served.setdefault(key, message) != message:
            raise ValueError(f"{reply['id']}: one input, two replies")
        print(reply["id"], flush=True)
    messages = sorted(set(served.values()), key=json.dumps)
    index = {message: i for i, message in enumerate(messages)}
    fixture = {
        "vllm": version("vllm"),
        "pairs": pairs,
        "messages": [
            {"content": c, "reasoning": r, "tool_calls": calls}
            for c, r, calls in messages
        ],
        "served": {key: index[message] for key, message in served.items()},
    }
    FIXTURE.write_text(json.dumps(fixture, indent=0, sort_keys=True) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    step, path = sys.argv[1], sys.argv[2]
    {"replies": replies, "serve": serve}[step](path)
