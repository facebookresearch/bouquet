# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Native Llama API tests; SDK calls are mocked and no credentials are needed."""

from __future__ import annotations

import asyncio
import builtins
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

import bouquet_eval.translators.llama_api as llama_api
from bouquet_eval import Translator, load_translator_from_spec
from bouquet_eval.data import Pair
from bouquet_eval.io import read_jsonl

SPEC = "bouquet_eval.translators.llama_api:LlamaApiTranslator"


def response(text):
    return SimpleNamespace(completion_message=SimpleNamespace(content=SimpleNamespace(text=text)))


@pytest.fixture
def fake_engine(monkeypatch):
    factory = Mock()
    factory.return_value.run.return_value = [" Bonjour. "]
    monkeypatch.setattr(llama_api, "LlamaApiEngine", factory)
    return factory


@pytest.fixture
def fake_sdk(monkeypatch):
    sdk = pytest.importorskip("llama_api_client", reason="Install the llama extra for engine tests")
    tenacity = pytest.importorskip("tenacity")
    monkeypatch.setenv("LLAMA_API_KEY", "test-key-not-a-real-credential")
    create = AsyncMock(return_value=response(" Bonjour. "))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=client)
    context.__aexit__ = AsyncMock(return_value=False)
    real_client = sdk.AsyncLlamaAPIClient
    factory = Mock(return_value=context)
    monkeypatch.setattr(sdk, "AsyncLlamaAPIClient", factory)

    def make_engine(**kwargs):
        kwargs.setdefault("max_initial_failures", None)
        engine = llama_api.LlamaApiEngine(
            llama_api.LlamaApiConfig(model_name="model-id", show_progress=False, **kwargs)
        )
        engine._completion_with_retry.retry.wait = tenacity.wait_none()
        return engine

    return SimpleNamespace(
        sdk=sdk,
        create=create,
        context=context,
        factory=factory,
        engine=make_engine,
        real_client=real_client,
    )


def test_defaults_and_public_loader(fake_engine):
    translator = load_translator_from_spec(SPEC, {"model": "Llama-3.3-70B-Instruct"})
    assert isinstance(translator, Translator)
    fake_engine.assert_called_once()
    assert asdict(fake_engine.call_args.args[0]) == {
        "model_name": "Llama-3.3-70B-Instruct",
        "temperature": 0.0,
        "top_p": None,
        "top_k": 0,
        "max_tokens": 4096,
        "max_concurrency": 10,
        "max_retries": 10,
        "timeout": 3600.0,
        "show_progress": False,
        "max_initial_failures": 3,
    }
    assert translator.translate(["Translate Hello."]) == ["Bonjour."]


@pytest.mark.parametrize("sampling", [(0.7, 0.9, 40, 700), (None, None, None, None)])
def test_translator_settings_forwarded(fake_engine, sampling):
    temperature, top_p, top_k, max_tokens = sampling
    translator = llama_api.LlamaApiTranslator(
        model="model-id",
        system_prompt="Only translate.",
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        concurrency=3,
        max_retries=2,
        timeout=42.0,
        show_progress=True,
        max_initial_failures=7,
    )
    assert asdict(fake_engine.call_args.args[0]) == {
        "model_name": "model-id",
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "max_tokens": max_tokens,
        "max_concurrency": 3,
        "max_retries": 2,
        "timeout": 42.0,
        "show_progress": True,
        "max_initial_failures": 7,
    }
    assert translator.system_prompt == "Only translate."


@pytest.mark.parametrize("system_prompt", ["", "  Only translate.\nNo commentary.  "])
def test_messages_output_order_and_failed_responses(fake_engine, system_prompt):
    translator = llama_api.LlamaApiTranslator(model="model-id", system_prompt=system_prompt)
    fake_engine.return_value.run.return_value = ["  translation B\nsecond line  ", "", " Refusal. "]
    prompts = ["  source B\n\nparagraph  ", "", "source A"]
    assert translator.translate(prompts) == ["translation B\nsecond line", "", "Refusal."]
    prefix = [{"role": "system", "content": system_prompt}] if system_prompt else []
    fake_engine.return_value.run.assert_called_once_with(
        [prefix + [{"role": "user", "content": prompt}] for prompt in prompts]
    )


def test_translator_empty_batch(fake_engine):
    translator = llama_api.LlamaApiTranslator(model="model-id")
    assert translator.translate([]) == []
    fake_engine.return_value.run.assert_not_called()


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"max_concurrency": 0}, "concurrency"),
        ({"max_concurrency": -1}, "concurrency"),
        ({"max_retries": 0}, "max_retries"),
        ({"timeout": 0}, "timeout"),
        ({"timeout": -1}, "timeout"),
    ],
)
def test_config_rejects_invalid_infrastructure_settings(settings, message):
    with pytest.raises(ValueError, match=message):
        llama_api.LlamaApiConfig(model_name="model-id", **settings)


def test_invalid_translator_settings_do_not_construct_engine(fake_engine):
    with pytest.raises(ValueError, match="concurrency"):
        llama_api.LlamaApiTranslator(model="model-id", concurrency=0)
    fake_engine.assert_not_called()


def test_sentence_smoke_defaults(fake_engine, capsys):
    from bouquet_eval.prompt import build_prompt

    assert llama_api.main(["--model", "model-id"]) == 0
    fake_engine.return_value.run.assert_called_once_with(
        [[{"role": "user", "content": build_prompt("eng_Latn", "fra_Latn", "Hello, how are you?")}]]
    )
    config = fake_engine.call_args.args[0]
    assert config.model_name == "model-id"
    assert config.max_concurrency == 1
    assert config.max_retries == 1
    assert config.timeout == 60.0
    assert config.show_progress is False
    assert config.top_p is None
    assert config.max_initial_failures == 3
    captured = capsys.readouterr()
    assert captured.out == "Bonjour.\n"
    assert captured.err == ""


@pytest.mark.parametrize("omit", [False, True])
def test_sentence_smoke_parameters_and_prompt(fake_engine, capsys, omit):
    from bouquet_eval.prompt import build_prompt

    values = ["none", "null", "NONE", "NULL"] if omit else ["0.7", "0.9", "40", "512"]
    text = "  Hello.\nHow are you?  "
    assert (
        llama_api.main(
            [
                "--model",
                "model-id",
                "--text",
                text,
                "--src-lang",
                "eng_Latn",
                "--tgt-lang",
                "deu_Latn",
                "--system-prompt",
                "Only translate.",
                "--temperature",
                values[0],
                "--top-p",
                values[1],
                "--top-k",
                values[2],
                "--max-tokens",
                values[3],
                "--max-retries",
                "2",
                "--timeout",
                "15",
                "--max-initial-failures",
                "none" if omit else "2",
            ]
        )
        == 0
    )
    fake_engine.return_value.run.assert_called_once_with(
        [
            [
                {"role": "system", "content": "Only translate."},
                {"role": "user", "content": build_prompt("eng_Latn", "deu_Latn", text)},
            ]
        ]
    )
    config = fake_engine.call_args.args[0]
    assert (config.temperature, config.top_p, config.top_k, config.max_tokens) == (
        (None, None, None, None) if omit else (0.7, 0.9, 40, 512)
    )
    assert config.max_retries == 2
    assert config.timeout == 15.0
    assert config.max_initial_failures == (None if omit else 2)
    assert capsys.readouterr().out == "Bonjour.\n"


def test_sentence_smoke_empty_response_fails(fake_engine, capsys):
    fake_engine.return_value.run.return_value = [" \n"]
    assert llama_api.main(["--model", "model-id"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "empty translation" in captured.err


@pytest.mark.parametrize(
    "error", [ImportError("install llama extra"), ValueError("missing API key")]
)
def test_sentence_smoke_initialization_failure(fake_engine, capsys, error):
    fake_engine.side_effect = error
    assert llama_api.main(["--model", "model-id"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(error) in captured.err


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--model", "model-id", "--temperature", "invalid"],
        ["--model", "model-id", "--top-k", "1.5"],
        ["--model", "model-id", "--text", " \n"],
    ],
)
def test_sentence_smoke_invalid_arguments_do_not_construct_engine(fake_engine, capsys, args):
    with pytest.raises(SystemExit) as caught:
        llama_api.main(args)
    assert caught.value.code == 2
    fake_engine.assert_not_called()
    assert capsys.readouterr().err


def test_sentence_smoke_module_help_without_sdk():
    code = """
import builtins
import runpy
import sys
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'omt', 'llama_api_client', 'tenacity', 'httpcore', 'nest_asyncio'}:
        raise AssertionError('Unexpected optional import: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
sys.argv = ['llama-api', '--help']
runpy.run_module('bouquet_eval.translators.llama_api', run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--model" in result.stdout
    assert "--temperature" in result.stdout
    assert "none" in result.stdout
    assert result.stderr == ""


@pytest.fixture
def key_home(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_API_KEY", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    return tmp_path


def test_api_key_environment_takes_precedence(key_home, monkeypatch):
    (key_home / ".llama_api_key").write_text("file-key", encoding="utf-8")
    monkeypatch.setenv("LLAMA_API_KEY", " environment-key \n")
    assert llama_api.get_api_key() == "environment-key"


def test_api_key_file_fallback(key_home):
    (key_home / ".llama_api_key").write_text(" file-key \n", encoding="utf-8")
    assert llama_api.get_api_key() == "file-key"


@pytest.mark.parametrize("source", ["missing", "empty_env", "empty_file"])
def test_missing_or_empty_keys_rejected(key_home, monkeypatch, source):
    if source == "empty_env":
        monkeypatch.setenv("LLAMA_API_KEY", " \n")
        (key_home / ".llama_api_key").write_text("file-key", encoding="utf-8")
    elif source == "empty_file":
        (key_home / ".llama_api_key").write_text(" \n", encoding="utf-8")
    with pytest.raises(ValueError, match="not found or empty"):
        llama_api.get_api_key()


@pytest.mark.parametrize("missing", ["llama_api_client", "tenacity"])
def test_missing_dependencies_have_actionable_error(monkeypatch, missing):
    original_import = builtins.__import__
    error = ModuleNotFoundError(f"No module named {missing!r}", name=missing)

    def import_without_dependency(name, *args, **kwargs):
        if name == missing:
            raise error
        # Allow the tenacity case even if the optional SDK is not installed.
        if name == "llama_api_client":
            return SimpleNamespace(
                **{
                    name: Mock()
                    for name in (
                        "APIConnectionError",
                        "APITimeoutError",
                        "AsyncLlamaAPIClient",
                        "InternalServerError",
                        "RateLimitError",
                    )
                }
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_dependency)
    with pytest.raises(ImportError, match=r"bouquet-eval\[llama\]") as caught:
        llama_api.LlamaApiEngine(llama_api.LlamaApiConfig(model_name="model-id"))
    assert missing in str(caught.value)
    assert caught.value.__cause__ is error


def test_import_and_config_do_not_require_optional_or_internal_packages():
    code = """
import builtins
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'omt', 'llama_api_client', 'tenacity', 'httpcore', 'nest_asyncio'}:
        raise AssertionError('Unexpected import: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from bouquet_eval.translators.llama_api import LlamaApiConfig, LlamaApiTranslator
from bouquet_eval.cli import build_parser
assert LlamaApiConfig(model_name='test').max_tokens == 4096
assert callable(LlamaApiTranslator)
assert build_parser().prog == 'bouquet-eval'
print('independent')
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "independent"


@pytest.mark.parametrize("omit_sampling", [False, True])
def test_engine_native_request_and_response(fake_sdk, omit_sampling):
    sampling = (
        {"temperature": None, "top_p": None, "top_k": None, "max_tokens": None}
        if omit_sampling
        else {}
    )
    engine = fake_sdk.engine(**sampling)
    conversation = [{"role": "user", "content": "Translate Hello."}]
    assert engine.run([conversation]) == [" Bonjour. "]
    expected = {"model": "model-id", "messages": conversation}
    if not omit_sampling:
        expected.update(temperature=0.0, top_k=0, max_completion_tokens=4096)
    fake_sdk.create.assert_awaited_once_with(**expected)
    fake_sdk.factory.assert_called_once_with(
        api_key="test-key-not-a-real-credential", timeout=3600.0, max_retries=0
    )
    fake_sdk.context.__aexit__.assert_awaited_once()


@pytest.mark.parametrize("structured_content", [False, True])
def test_public_sdk_offline_http_roundtrip(fake_sdk, structured_content):
    import httpx

    requests = []

    def handle(request):
        requests.append(request)
        content = {"type": "text", "text": " Bonjour. "} if structured_content else " Bonjour. "
        return httpx.Response(
            200,
            json={
                "completion_message": {
                    "role": "assistant",
                    "content": content,
                    "stop_reason": "stop",
                },
            },
        )

    def make_client(**kwargs):
        return fake_sdk.real_client(
            base_url="https://example.invalid/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
            _strict_response_validation=True,
            **kwargs,
        )

    fake_sdk.factory.side_effect = make_client
    translator = llama_api.LlamaApiTranslator(
        model="model-id",
        system_prompt="Only translate.",
        top_p=None,
        top_k=None,
        max_tokens=512,
    )
    assert translator.translate(["Translate Hello."]) == ["Bonjour."]
    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/v1/chat/completions"
    assert json.loads(requests[0].content) == {
        "model": "model-id",
        "temperature": 0.0,
        "max_completion_tokens": 512,
        "messages": [
            {"role": "system", "content": "Only translate."},
            {"role": "user", "content": "Translate Hello."},
        ],
    }


def test_engine_empty_batches_do_not_create_client(fake_sdk):
    engine = fake_sdk.engine()
    assert engine.run([]) == []
    assert asyncio.run(engine.run_async([])) == []
    fake_sdk.factory.assert_not_called()


@pytest.mark.parametrize(
    "kind",
    [
        "RateLimitError",
        "APITimeoutError",
        "APIConnectionError",
        "InternalServerError",
        "ReadError",
        "ReadTimeout",
    ],
)
def test_transient_errors_are_retried(fake_sdk, kind):
    import httpcore
    import httpx

    request = httpx.Request("POST", "https://example.invalid/chat/completions")
    if kind in {"ReadError", "ReadTimeout"}:
        error = getattr(httpcore, kind)("transient read failure")
    elif kind in {"APITimeoutError", "APIConnectionError"}:
        error = getattr(fake_sdk.sdk, kind)(request=request)
    else:
        status = 429 if kind == "RateLimitError" else 500
        error = getattr(fake_sdk.sdk, kind)(
            "transient failure", response=httpx.Response(status, request=request), body=None
        )
    fake_sdk.create.side_effect = [error, response("recovered")]
    engine = fake_sdk.engine(max_retries=2)
    assert engine.run([[{"role": "user", "content": "source"}]]) == ["recovered"]
    assert fake_sdk.create.await_count == 2


def test_retry_exhaustion_preserves_row_and_warns(fake_sdk, caplog):
    import httpcore

    fake_sdk.create.side_effect = httpcore.ReadTimeout("still failing")
    engine = fake_sdk.engine(max_retries=3)
    assert engine.run([[{"role": "user", "content": "source"}]]) == [""]
    assert fake_sdk.create.await_count == 3
    assert "1/1 conversations failed" in caplog.text
    assert "index 0" in caplog.text


def test_non_transient_failure_is_not_retried(fake_sdk, caplog):
    fake_sdk.create.side_effect = ValueError("invalid request")
    engine = fake_sdk.engine(max_retries=3)
    assert engine.run([[{"role": "user", "content": "source"}]]) == [""]
    assert fake_sdk.create.await_count == 1
    assert "invalid request" in caplog.text


@pytest.mark.parametrize("bad_response", [SimpleNamespace(), response(None)])
def test_missing_response_text_becomes_failed_row(fake_sdk, caplog, bad_response):
    fake_sdk.create.return_value = bad_response
    engine = fake_sdk.engine()
    assert engine.run([[{"role": "user", "content": "source"}]]) == [""]
    assert "1/1 conversations failed" in caplog.text


def test_timeout_cancels_request_and_preserves_row(fake_sdk, caplog):
    cancelled = []

    async def slow_request(**kwargs):
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.append(True)

    fake_sdk.create.side_effect = slow_request
    engine = fake_sdk.engine(timeout=0.01)
    assert engine.run([[{"role": "user", "content": "source"}]]) == [""]
    assert cancelled == [True]
    assert "1/1 conversations failed" in caplog.text
    fake_sdk.context.__aexit__.assert_awaited_once()


def test_concurrency_order_and_client_lifetime(fake_sdk, caplog):
    active = 0
    peak = 0
    finished = []

    async def complete(messages, **kwargs):
        nonlocal active, peak
        name = messages[0]["content"]
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.03 if name == "0" else 0.001)
            if name == "1":
                raise ValueError("one failed request")
            return response(name)
        finally:
            active -= 1
            finished.append(name)

    async def close(*args):
        assert active == 0
        assert set(finished) == {"0", "1", "2"}
        return False

    fake_sdk.create.side_effect = complete
    fake_sdk.context.__aexit__.side_effect = close
    engine = fake_sdk.engine(max_concurrency=2)
    conversations = [[{"role": "user", "content": str(i)}] for i in range(3)]
    assert asyncio.run(engine.run_async(conversations)) == ["0", "", "2"]
    assert peak == 2
    assert finished[0] == "1"
    assert "1/3 conversations failed" in caplog.text
    fake_sdk.context.__aexit__.assert_awaited_once()


def test_batch_cancellation_cleans_up_client(fake_sdk):
    cancelled = []

    async def check_cancellation():
        started = asyncio.Event()

        async def complete(**kwargs):
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.append(True)

        fake_sdk.create.side_effect = complete
        engine = fake_sdk.engine()
        task = asyncio.create_task(engine.run_async([[{"role": "user", "content": "source"}]]))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(check_cancellation())
    assert cancelled == [True]
    fake_sdk.context.__aexit__.assert_awaited_once()


def test_progress_counts_success_and_failure(fake_sdk, monkeypatch):
    import tqdm.auto

    progress = MagicMock()
    context = MagicMock()
    context.__enter__.return_value = progress
    factory = Mock(return_value=context)
    monkeypatch.setattr(tqdm.auto, "tqdm", factory)
    fake_sdk.create.side_effect = [response("ok"), ValueError("failed")]
    engine = fake_sdk.engine()
    engine.config.show_progress = True
    assert engine.run([[{"role": "user", "content": str(i)}] for i in range(2)]) == ["ok", ""]
    factory.assert_called_once_with(total=2, disable=False)
    assert progress.update.call_args_list == [((1,),), ((1,),)]
    context.__exit__.assert_called_once()


def test_sync_wrapper_uses_existing_loop(fake_sdk, monkeypatch):
    engine = fake_sdk.engine()
    nested = SimpleNamespace(apply=Mock())
    monkeypatch.setitem(sys.modules, "nest_asyncio", nested)
    loop = SimpleNamespace(run_until_complete=asyncio.run)
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    assert engine.run([[{"role": "user", "content": "source"}]]) == [" Bonjour. "]
    nested.apply.assert_called_once_with(loop)


def test_real_notebook_event_loop_in_isolated_process(fake_sdk):
    pytest.importorskip("nest_asyncio")
    code = """
import asyncio
import os
from unittest.mock import AsyncMock
from bouquet_eval.translators.llama_api import LlamaApiConfig, LlamaApiEngine
os.environ['LLAMA_API_KEY'] = 'test-key-not-a-real-credential'
engine = LlamaApiEngine(LlamaApiConfig(model_name='test'))
engine.run_async = AsyncMock(return_value=['notebook result'])
async def check():
    conversations = [[{'role': 'user', 'content': 'source'}]]
    assert engine.run(conversations) == ['notebook result']
    engine.run_async.assert_awaited_once_with(conversations)
asyncio.run(check())
print('notebook works')
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "notebook works"


def test_cli_translation_and_manifest_without_network(tmp_path, monkeypatch, fake_engine):
    from bouquet_eval.cli import main
    from bouquet_eval.prompt import build_prompt

    monkeypatch.setattr("bouquet_eval.translate.seed_everything", lambda seed: None)
    monkeypatch.setattr(
        "bouquet_eval.data.select_directions", lambda **kwargs: [("eng_Latn", "fra_Latn")]
    )
    monkeypatch.setattr(
        "bouquet_eval.data.load_direction",
        lambda *args, **kwargs: [Pair("Hello.", "Bonjour.", "P1-S1")],
    )
    kwargs = {"model": "model-id", "max_tokens": 512, "top_p": None, "system_prompt": "Translate."}
    args = [
        "translate",
        "--translator",
        SPEC,
        "--translator-kwargs",
        json.dumps(kwargs),
        "--directions",
        "eng_Latn-fra_Latn",
        "--limit",
        "1",
        "--output-dir",
        str(tmp_path),
    ]
    assert main(args) == 0
    row = read_jsonl(tmp_path / "eng_Latn-fra_Latn.jsonl")[0]
    assert row["mt_text"] == "Bonjour."
    assert row["src_text"] == "Hello."
    assert row["ref_text"] == "Bonjour."
    assert row["uniq_id"] == "P1-S1"
    fake_engine.return_value.run.assert_called_once_with(
        [
            [
                {"role": "system", "content": "Translate."},
                {"role": "user", "content": build_prompt("eng_Latn", "fra_Latn", "Hello.")},
            ]
        ]
    )
    config = fake_engine.call_args.args[0]
    assert config.max_tokens == 512
    assert config.top_p is None
    manifest = json.loads((tmp_path / "manifest.json").read_text())[0]
    assert manifest["translator"] == SPEC
    assert manifest["translator_kwargs"] == kwargs
    fake_engine.reset_mock()
    assert main(args) == 0
    fake_engine.assert_not_called()


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.5, "3"])
def test_invalid_startup_limit_rejected(limit):
    with pytest.raises(ValueError, match="max_initial_failures must be a positive integer or None"):
        llama_api.LlamaApiConfig(model_name="model-id", max_initial_failures=limit)


@pytest.mark.parametrize("temperature, top_p", [(1.0, None), (None, 0.9), (None, None), (0.0, 0.0)])
def test_sampling_parameters_omitted_independently(fake_sdk, temperature, top_p):
    engine = fake_sdk.engine(temperature=temperature, top_p=top_p)
    engine.run([[{"role": "user", "content": "source"}]])
    request = fake_sdk.create.await_args.kwargs
    for name, value in (("temperature", temperature), ("top_p", top_p)):
        if value is None:
            assert name not in request
        else:
            assert request[name] == value


@pytest.mark.parametrize("limit, batch_size", [(1, 10), (3, 20), (5, 2)])
def test_startup_aborts_without_submitting_suffix(fake_sdk, limit, batch_size):
    error = ValueError("invalid request parameters")
    fake_sdk.create.side_effect = error
    engine = fake_sdk.engine(max_initial_failures=limit, max_concurrency=256)
    conversations = [[{"role": "user", "content": str(index)}] for index in range(batch_size)]
    attempted = min(limit, batch_size)
    with pytest.raises(RuntimeError, match=f"all {attempted} initial requests failed") as caught:
        engine.run(conversations)
    assert fake_sdk.create.await_count == attempted
    assert [call.kwargs["messages"] for call in fake_sdk.create.await_args_list] == conversations[
        :attempted
    ]
    assert caught.value.__cause__ is error
    assert "model-id" in str(caught.value)
    assert f"batch of {batch_size}" in str(caught.value)
    assert "max_initial_failures=None" in str(caught.value)
    fake_sdk.context.__aexit__.assert_awaited_once()


def test_default_startup_guard_reports_http_400(fake_sdk):
    import httpx

    request = httpx.Request("POST", "https://example.invalid/chat/completions")
    error = fake_sdk.sdk.BadRequestError(
        "temperature and top_p cannot both be specified",
        response=httpx.Response(400, request=request),
        body=None,
    )
    fake_sdk.create.side_effect = error
    engine = llama_api.LlamaApiEngine(
        llama_api.LlamaApiConfig(
            model_name="model-id",
            max_concurrency=256,
            show_progress=False,
        )
    )
    conversations = [[{"role": "user", "content": str(index)}] for index in range(20)]
    with pytest.raises(RuntimeError, match="all 3 initial requests failed") as caught:
        engine.run(conversations)
    assert fake_sdk.create.await_count == 3
    assert "BadRequestError" in str(caught.value)
    assert "temperature and top_p" in str(caught.value)
    assert caught.value.__cause__ is error
    fake_sdk.context.__aexit__.assert_awaited_once()


def test_startup_counts_exhausted_requests_not_retry_attempts(fake_sdk):
    import httpcore

    fake_sdk.create.side_effect = [
        httpcore.ReadTimeout("transient"),
        response("first"),
        response("second"),
    ]
    engine = fake_sdk.engine(max_initial_failures=1, max_retries=2)
    conversations = [[{"role": "user", "content": str(index)}] for index in range(2)]
    assert engine.run(conversations) == ["first", "second"]
    assert fake_sdk.create.await_count == 3
    assert [call.kwargs["messages"] for call in fake_sdk.create.await_args_list] == [
        conversations[0],
        conversations[0],
        conversations[1],
    ]


def test_exhausted_rate_limits_abort_startup(fake_sdk):
    import httpx

    error = fake_sdk.sdk.RateLimitError(
        "rate limited",
        response=httpx.Response(429, request=httpx.Request("POST", "https://example.invalid")),
        body=None,
    )
    fake_sdk.create.side_effect = error
    engine = fake_sdk.engine(max_initial_failures=2, max_retries=2)
    with pytest.raises(RuntimeError, match="all 2 initial requests failed") as caught:
        engine.run([[{"role": "user", "content": str(index)}] for index in range(10)])
    assert fake_sdk.create.await_count == 4
    assert caught.value.__cause__ is error


@pytest.mark.parametrize(
    "bad_response", [response(""), response(" \n"), response(None), SimpleNamespace()]
)
def test_empty_or_malformed_startup_response_aborts(fake_sdk, bad_response):
    fake_sdk.create.return_value = bad_response
    engine = fake_sdk.engine(max_initial_failures=1)
    with pytest.raises(RuntimeError, match="all 1 initial requests failed") as caught:
        engine.run([[{"role": "user", "content": "source"}]])
    assert isinstance(caught.value.__cause__, (ValueError, AttributeError))
    assert fake_sdk.create.await_count == 1
    fake_sdk.context.__aexit__.assert_awaited_once()


def test_startup_timeout_aborts_and_cancels_request(fake_sdk):
    cancelled = []

    async def slow_request(**kwargs):
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.append(True)

    fake_sdk.create.side_effect = slow_request
    engine = fake_sdk.engine(max_initial_failures=1, timeout=0.01)
    with pytest.raises(RuntimeError, match="TimeoutError"):
        engine.run([[{"role": "user", "content": "source"}]])
    assert cancelled == [True]
    fake_sdk.context.__aexit__.assert_awaited_once()


def test_startup_is_serial_then_suffix_is_concurrent_and_ordered(fake_sdk, monkeypatch, caplog):
    import tqdm.auto

    seen = []
    active = 0
    peak = 0
    progress = MagicMock()
    progress_context = MagicMock()
    progress_context.__enter__.return_value = progress
    monkeypatch.setattr(tqdm.auto, "tqdm", Mock(return_value=progress_context))

    async def complete(messages, **kwargs):
        nonlocal active, peak
        name = messages[0]["content"]
        seen.append(name)
        if name == "0":
            assert seen == ["0"]
            raise ValueError("first input failed")
        if name == "1":
            assert seen == ["0", "1"]
            return response("1")
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.01 if name == "2" else 0.001)
            return response(name)
        finally:
            active -= 1

    fake_sdk.create.side_effect = complete
    engine = fake_sdk.engine(max_initial_failures=3, max_concurrency=2)
    conversations = [[{"role": "user", "content": str(index)}] for index in range(5)]
    assert engine.run(conversations) == ["", "1", "2", "3", "4"]
    assert peak == 2
    assert seen == ["0", "1", "2", "3", "4"]
    assert fake_sdk.create.await_count == 5
    assert progress.update.call_count == 5
    assert all(call.args == (1,) for call in progress.update.call_args_list)
    assert "1/5 conversations failed" in caplog.text
    progress_context.__exit__.assert_called_once()
    fake_sdk.context.__aexit__.assert_awaited_once()


def test_startup_success_first_input_is_not_repeated(fake_sdk):
    fake_sdk.create.side_effect = [response("first"), response("second"), response("third")]
    engine = fake_sdk.engine(max_initial_failures=3)
    conversations = [[{"role": "user", "content": str(index)}] for index in range(3)]
    assert engine.run(conversations) == ["first", "second", "third"]
    assert fake_sdk.create.await_count == 3
    assert [call.kwargs["messages"] for call in fake_sdk.create.await_args_list] == conversations


def test_startup_guard_rechecks_each_batch(fake_sdk):
    fake_sdk.create.side_effect = [response("first batch"), ValueError("bad"), ValueError("bad")]
    engine = fake_sdk.engine(max_initial_failures=2)
    conversation = [{"role": "user", "content": "source"}]
    assert engine.run([conversation]) == ["first batch"]
    with pytest.raises(RuntimeError, match="all 2 initial requests failed"):
        engine.run([conversation] * 5)
    assert fake_sdk.create.await_count == 3
    assert fake_sdk.context.__aexit__.await_count == 2


def test_disabled_startup_guard_keeps_entirely_failed_results(fake_sdk):
    fake_sdk.create.side_effect = ValueError("invalid request")
    engine = fake_sdk.engine(max_initial_failures=None)
    assert engine.run([[{"role": "user", "content": str(index)}] for index in range(5)]) == [""] * 5
    assert fake_sdk.create.await_count == 5


def test_startup_empty_batch_never_creates_client(fake_sdk):
    engine = fake_sdk.engine(max_initial_failures=3)
    assert engine.run([]) == []
    assert asyncio.run(engine.run_async([])) == []
    fake_sdk.factory.assert_not_called()


def test_startup_cancellation_does_not_submit_suffix(fake_sdk):
    cancelled = []

    async def check_cancellation():
        started = asyncio.Event()

        async def complete(**kwargs):
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.append(True)

        fake_sdk.create.side_effect = complete
        engine = fake_sdk.engine(max_initial_failures=3, max_concurrency=256)
        task = asyncio.create_task(
            engine.run_async([[{"role": "user", "content": str(index)}] for index in range(10)])
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(check_cancellation())
    assert cancelled == [True]
    assert fake_sdk.create.await_count == 1
    fake_sdk.context.__aexit__.assert_awaited_once()


def test_runner_startup_abort_preserves_outputs(tmp_path, monkeypatch, fake_sdk):
    from bouquet_eval import run_translation
    from bouquet_eval.io import write_jsonl

    existing = tmp_path / "eng_Latn-fra_Latn.jsonl"
    write_jsonl(
        existing,
        [
            {
                "src_lang": "eng_Latn",
                "tgt_lang": "fra_Latn",
                "src_text": "Hello.",
                "ref_text": "Bonjour.",
                "mt_text": "already translated",
            }
        ],
    )
    original = existing.read_bytes()
    monkeypatch.setattr(
        "bouquet_eval.data.load_direction",
        lambda *args, **kwargs: [
            Pair("Hello.", "Reference."),
            Pair("Another.", "Other reference."),
        ],
    )
    fake_sdk.create.side_effect = ValueError("invalid parameters")
    translator = llama_api.LlamaApiTranslator(model="model-id", max_initial_failures=3)
    with pytest.raises(RuntimeError, match="all 3 initial requests failed"):
        run_translation(
            translator,
            [("eng_Latn", "fra_Latn"), ("eng_Latn", "deu_Latn"), ("eng_Latn", "spa_Latn")],
            tmp_path,
            progress=False,
            batch_directions=True,
        )
    assert existing.read_bytes() == original
    assert list(tmp_path.glob("*.jsonl")) == [existing]
    assert not (tmp_path / "eng_Latn-deu_Latn.jsonl").exists()
    assert not (tmp_path / "eng_Latn-spa_Latn.jsonl").exists()
    assert fake_sdk.create.await_count == 3
