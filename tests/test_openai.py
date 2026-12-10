# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""OpenAI request-progress tests; all SDK calls are mocked."""

from __future__ import annotations

from concurrent.futures import wait
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import openai
import pytest
import tqdm.auto

import bouquet_eval.translate as translation


@pytest.fixture
def sdk(monkeypatch):
    def complete(messages, **kwargs):
        text = messages[-1]["content"]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f" {text} "))]
        )

    create = Mock(side_effect=complete)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    factory = Mock(return_value=client)
    monkeypatch.setattr(openai, "OpenAI", factory)
    return SimpleNamespace(create=create, factory=factory)


@pytest.fixture
def progress(monkeypatch):
    bar = MagicMock()
    context = MagicMock()
    context.__enter__.return_value = bar
    factory = Mock(return_value=context)
    monkeypatch.setattr(tqdm.auto, "tqdm", factory)
    return SimpleNamespace(bar=bar, context=context, factory=factory)


@pytest.mark.parametrize("setting", [None, False, True])
def test_request_progress_counts_completions_and_preserves_input_order(
    sdk, progress, monkeypatch, setting
):
    kwargs = {} if setting is None else {"show_progress": setting}
    translator = translation.OpenAIChatTranslator(
        model="fake", concurrency=3, max_initial_failures=None, **kwargs
    )
    completion_indices = []

    def reverse_completed(futures):
        wait(futures)
        for future in reversed(list(futures)):
            completion_indices.append(futures[future])
            yield future

    monkeypatch.setattr(translation, "as_completed", reverse_completed)
    assert translator.translate(["first", "second", "third"]) == ["first", "second", "third"]
    assert completion_indices == [2, 1, 0]
    assert translator.show_progress is (setting is True)
    progress.factory.assert_called_once_with(total=3, desc="requests", disable=setting is not True)
    assert progress.bar.update.call_args_list == [call(1), call(1), call(1)]
    progress.context.__exit__.assert_called_once_with(None, None, None)
    assert sdk.create.call_count == 3


@pytest.mark.parametrize("enabled", [False, True])
def test_empty_batch_does_not_start_requests_or_progress(sdk, progress, enabled):
    translator = translation.OpenAIChatTranslator(model="fake", show_progress=enabled)
    assert translator.translate([]) == []
    sdk.create.assert_not_called()
    progress.factory.assert_not_called()


def test_failed_request_is_counted_and_exception_still_propagates(sdk, progress):
    error = RuntimeError("request failed after retries")
    sdk.create.side_effect = error
    translator = translation.OpenAIChatTranslator(
        model="fake", show_progress=True, max_initial_failures=None
    )
    with pytest.raises(RuntimeError) as caught:
        translator.translate(["source"])
    assert caught.value is error
    sdk.create.assert_called_once()
    progress.bar.update.assert_called_once_with(1)
    progress.context.__exit__.assert_called_once()
    assert progress.context.__exit__.call_args.args[:2] == (RuntimeError, error)


@pytest.mark.parametrize("n_prompts", [2, 5])
def test_startup_check_aborts_when_all_initial_requests_fail(sdk, progress, n_prompts):
    errors = [RuntimeError(f"bad model {i}") for i in range(5)]
    sdk.create.side_effect = errors
    translator = translation.OpenAIChatTranslator(model="fake", max_initial_failures=3)
    with pytest.raises(RuntimeError, match="startup failed") as caught:
        translator.translate([f"p{i}" for i in range(n_prompts)])
    assert caught.value.__cause__ is errors[0]
    assert sdk.create.call_count == min(3, n_prompts)
    progress.bar.update.assert_not_called()


def test_startup_check_counts_empty_translations_as_failures(sdk, progress):
    sdk.create.side_effect = None
    sdk.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="  "))]
    )
    translator = translation.OpenAIChatTranslator(model="fake", max_initial_failures=2)
    with pytest.raises(RuntimeError, match="all 2 initial requests failed"):
        translator.translate(["a", "b", "c"])
    assert sdk.create.call_count == 2


def test_startup_check_resubmits_failed_prompts_after_first_success(sdk, progress):
    complete = sdk.create.side_effect
    failures = iter([RuntimeError("transient")])

    def flaky(messages, **kwargs):
        if messages[-1]["content"] == "first":
            error = next(failures, None)
            if error is not None:
                raise error
        return complete(messages, **kwargs)

    sdk.create.side_effect = flaky
    translator = translation.OpenAIChatTranslator(model="fake", max_initial_failures=3)
    assert translator.translate(["first", "second", "third"]) == ["first", "second", "third"]
    prompts = [c.kwargs["messages"][-1]["content"] for c in sdk.create.call_args_list]
    # Sequential startup: "first" fails, "second" succeeds; then "first" is retried.
    assert prompts[:2] == ["first", "second"]
    assert sorted(prompts[2:]) == ["first", "third"]
    assert progress.bar.update.call_args_list == [call(1), call(1), call(1)]


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "3"])
def test_invalid_max_initial_failures_is_rejected(sdk, value):
    with pytest.raises(ValueError, match="max_initial_failures"):
        translation.OpenAIChatTranslator(model="fake", max_initial_failures=value)


def test_progress_is_local_and_does_not_change_api_settings(sdk, progress):
    translator = translation.OpenAIChatTranslator(
        model="fake",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        system_prompt="Translate only.",
        max_tokens=512,
        temperature=0.7,
        top_p=0.9,
        seed=42,
        timeout=15,
        max_retries=2,
        extra_body={"custom": True},
        show_progress=True,
    )
    assert translator.translate(["source"]) == ["source"]
    sdk.factory.assert_called_once_with(
        base_url="https://example.invalid/v1",
        api_key="test-key",
        timeout=15,
        max_retries=2,
    )
    sdk.create.assert_called_once_with(
        model="fake",
        messages=[
            {"role": "system", "content": "Translate only."},
            {"role": "user", "content": "source"},
        ],
        max_tokens=512,
        temperature=0.7,
        top_p=0.9,
        seed=42,
        extra_body={"custom": True},
    )


@pytest.mark.parametrize("loader", ["builtin", "custom"])
def test_progress_kwarg_is_available_through_public_factories(sdk, progress, loader):
    if loader == "builtin":
        translator = translation.make_translator("openai", model="fake", show_progress=True)
    else:
        translator = translation.load_translator_from_spec(
            "bouquet_eval.translate:OpenAIChatTranslator",
            {"model": "fake", "show_progress": True},
        )
    assert translator.translate(["source"]) == ["source"]
    progress.factory.assert_called_once_with(total=1, desc="requests", disable=False)


@pytest.fixture
def responses_sdk(monkeypatch):
    def respond(input, **kwargs):
        return SimpleNamespace(output_text=f" {input} ")

    create = Mock(side_effect=respond)
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(openai, "OpenAI", Mock(return_value=client))
    return SimpleNamespace(create=create)


@pytest.mark.parametrize("system_prompt", ["", "Translate only."])
def test_responses_api_maps_settings(responses_sdk, system_prompt):
    translator = translation.OpenAIChatTranslator(
        model="fake",
        api="responses",
        system_prompt=system_prompt,
        max_tokens=512,
        temperature=0.7,
        top_p=0.9,
        seed=42,
        extra_body={"custom": True},
    )
    assert translator.translate(["first", "second"]) == ["first", "second"]
    expected = dict(
        model="fake",
        input="first",
        max_output_tokens=512,
        temperature=0.7,
        top_p=0.9,
        extra_body={"custom": True},
    )
    if system_prompt:
        expected["instructions"] = system_prompt
    assert call(**expected) in responses_sdk.create.call_args_list


def test_unknown_api_is_rejected(sdk):
    with pytest.raises(ValueError, match="Unknown api"):
        translation.OpenAIChatTranslator(model="fake", api="completions")


@pytest.mark.parametrize("enabled", [False, True])
def test_request_bar_is_only_rendered_when_enabled(sdk, capsys, enabled):
    translator = translation.OpenAIChatTranslator(model="fake", show_progress=enabled)
    assert translator.translate(["first", "second"]) == ["first", "second"]
    captured = capsys.readouterr()
    assert captured.out == ""
    if enabled:
        assert "requests" in captured.err
        assert "2/2" in captured.err
    else:
        assert captured.err == ""
