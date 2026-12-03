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
    translator = translation.OpenAIChatTranslator(model="fake", concurrency=3, **kwargs)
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
    translator = translation.OpenAIChatTranslator(model="fake", show_progress=True)
    with pytest.raises(RuntimeError) as caught:
        translator.translate(["source"])
    assert caught.value is error
    sdk.create.assert_called_once()
    progress.bar.update.assert_called_once_with(1)
    progress.context.__exit__.assert_called_once()
    assert progress.context.__exit__.call_args.args[:2] == (RuntimeError, error)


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
