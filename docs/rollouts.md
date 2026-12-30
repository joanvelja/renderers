# Rollouts

## Parsing a completion

`parse_response` works on token IDs. Where a format uses special tokens, the same characters written as normal text stay text.

Pass the prompt you sampled from as `prompt_ids`. Many prompts already open the reasoning, and without the prompt the parser can't know that. `tools` tells it whether `true` is a boolean or a string.

**Reasoning**

- If the completion ends inside the reasoning, `reasoning_complete` is `False`. The unfinished part is in `reasoning_content`, never in `content` or `tool_calls`.
- In formats with `<think>`, only a tag at the start opens reasoning. After the closing tag, everything is content. GLM and DeepSeek V4 can open it again, as in vLLM.
- In most formats, the start of a tool call also ends the reasoning, as in vLLM. Laguna and DeepSeek V3 and R1 need the closing tag.

`reasoning_complete` says nothing about the answer. It can still be cut off, so check the engine's finish reason as well.

**Tool calls**

`tool_calls` lists every attempt in order. `status` says what is wrong with it, and `raw` has its text:

| Status | Meaning |
| --- | --- |
| `OK` | Can be executed |
| `INVALID_JSON` | The arguments can't be decoded |
| `UNCLOSED_BLOCK` | The completion ends inside the call. An unfinished argument is left out, or `arguments` is the text so far |
| `MISSING_NAME` | No function name |
| `MALFORMED_STRUCTURE` | The call doesn't follow the format |
| `UNKNOWN_TOOL` | Not one of `tools`. Only GLM, MiniMax and Gemma 4 check this |

Slightly wrong calls that vLLM accepts are accepted here, too.

## Extending the conversation

`bridge_to_next_turn(prompt_ids, completion_ids, new_messages)` returns `RenderedTokens` that start with exactly `prompt_ids + completion_ids`, followed by the new messages and the start of the next assistant turn.

If the completion was cut off, the missing end of the turn is added first. None of the added tokens are in `sampled_mask`.

It returns `None` if the caller has to render the conversation again:

- `new_messages` contains an assistant message. Its tokens would not be the sampled ones.
- The model stopped inside its reasoning.
- The template removes earlier reasoning at this point, usually when a new user message follows. The option [`thinking_retention`](renderer-config.md#thinking_retention) changes this.
- The renderer can't tell which call a tool result belongs to. Pass its `name` to avoid this.

Gemma 4 renders visible content on a tool-calling assistant message before its calls, where a sampled turn has it (generation halts at `<|tool_response>`). When that turn is the last one, it stays open after the tool responses: the model is mid-turn and the next render continues it. Google's template moves the content after the responses and closes the turn with `<turn|>` ([HF discussion #115](https://huggingface.co/google/gemma-4-31B-it/discussions/115)), which would rewrite sampled history. Legacy `tool_responses` messages keep the template's placement.

A renderer can't help if the agent framework changes earlier messages itself.

## Images and audio

With `process_multimodal=False`, each media part occupies one token. `rendered.media` pairs those tokens with the original content parts. On a bridge it lists only the new parts. Pass `previous_multi_modal_data=previous.multi_modal_data` to `bridge_to_next_turn` so `rendered.multi_modal_data.mm_placeholders` covers the entire prompt.

`renderers.client.generate(..., process_multimodal=False)` sends the raw media and their positions to the engine. A literal or sampled token with the same ID stays text. If you supply `prompt_ids=rendered.token_ids` for a prompt with media, also supply `prompt_attribution=rendered` or `multi_modal_data=rendered.multi_modal_data`. The client rejects missing or incomplete ranges before sending the request.

For supervised training, `build_training_sample(..., process_multimodal=False)` also contains the tokens that the engine adds around the repeated ones, such as Gemma 4’s begin and end tokens or Inkling’s content marker. Repeat only the token at each `sample.media` offset. A [custom renderer](custom-renderers.md) declares these tokens in `raw_media_tokens`.

## Prefix stability

`renderer.is_prefix_stable` is `True` if a rendered conversation that ends with an assistant message is always a prefix of the same conversation with more messages. The system prompt, tools and config have to stay the same.

Most templates that remove earlier reasoning are not prefix-stable. For SFT, this means that one render of a whole conversation leaves out reasoning the model would have seen.

`tests/audit_prefix_stability.py` checks the declared values. It isn't part of the normal test run:

```bash
uv run pytest tests/audit_prefix_stability.py
```
