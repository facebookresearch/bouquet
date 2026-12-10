# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json

import httpx
import openai
import pandas as pd
import pytest

from bouquet_eval.cli import build_parser, main
from bouquet_eval.io import direction_path, write_jsonl
from bouquet_eval.metrics.gemba_esa import GembaESAConfig, GembaESAScorer
from bouquet_eval.metrics.gemba_esa_utils import SYSTEM_PROMPT

BASE_URL = "http://judge.example/v1"
ANNOTATIONS = 'Major:\naccuracy/omission - "blue"\nMinor:\nfluency/grammar - "livres"'


def _row(tgt_lang="fra_Latn", **kwargs):
    return {
        "src_lang": "eng_Latn",
        "tgt_lang": tgt_lang,
        "src_text": "The blue book",
        "mt_text": "Le livres",
        "ref_text": "Le livre bleu",
        **kwargs,
    }


def _mock_judge(monkeypatch, reply):
    requests = []
    real_openai = openai.OpenAI

    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == f"{BASE_URL}/chat/completions"
        body = json.loads(request.content)
        requests.append((request.headers["Authorization"], body))
        text = reply(body)
        if isinstance(text, httpx.Response):
            return text
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": text}}]},
        )

    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kwargs: real_openai(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle))
        ),
    )
    return requests


def test_protocol_uses_independent_chat_requests_and_includes_reference_by_default(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    requests = _mock_judge(
        monkeypatch, lambda body: ANNOTATIONS if body["max_tokens"] == 8192 else '{"score": 68}'
    )
    [result] = GembaESAScorer(GembaESAConfig(base_url=BASE_URL, model="judge")).score([_row()])
    assert [auth for auth, _ in requests] == ["Bearer EMPTY"] * 2
    first, second = (body for _, body in requests)
    assert (first["max_tokens"], second["max_tokens"]) == (8192, 64)
    assert first["temperature"] == second["temperature"] == 0.0
    assert first["top_p"] == 1.0
    for body in (first, second):
        assert body["model"] == "judge"
        assert "chat_template_kwargs" not in body
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        assert body["messages"][0]["content"] == SYSTEM_PROMPT
        prompt = body["messages"][1]["content"]
        assert "English source:\n```The blue book```" in prompt
        assert "French translation:\n```Le livres```" in prompt
        assert "Human reference translation:\n```Le livre bleu```" in prompt
    assert result["gemba_esa_use_ref"] is True
    assert ANNOTATIONS in second["messages"][1]["content"]
    assert result["score_gemba_esa"] == 68.0
    assert result["score_gemba_esa_conversion"] == 87.5
    assert result["gemba_esa_omission"] == "major"
    assert result["gemba_esa_errors"] == [
        {"start": 3, "end": 9, "severity": "minor", "category": "fluency/grammar"}
    ]
    assert result["gemba_esa_p1"] == ANNOTATIONS


def test_reference_domain_thinking_empty_translation_and_missing_score(monkeypatch):
    monkeypatch.setenv("TEST_GEMBA_KEY", "test-key")
    requests = _mock_judge(
        monkeypatch,
        lambda body: (
            ' Major:\nnon-translation - ""\nMinor:\nno-error '
            if body["max_tokens"] == 256
            else None
        ),
    )
    cfg = GembaESAConfig(
        base_url=BASE_URL,
        api_key_env="TEST_GEMBA_KEY",
        use_ref=True,
        thinking=True,
        max_tokens=256,
    )
    rows = [
        _row(
            mt_text="",
            ref_text={"text": "known pseudo ref", "type": "pseudo"},
            dataset_metadata={"domain": "news"},
            src_par_text="source paragraph",
        ),
        _row(ref_text={"text": "unused ref", "type": "not recognized"}),
    ]
    first, second = GembaESAScorer(cfg).score(rows)
    assert len(requests) == 4
    for auth, body in requests:
        assert auth == "Bearer test-key"
        annotation_stage = body["max_tokens"] == 256
        assert body["chat_template_kwargs"] == {"enable_thinking": annotation_stage}
        assert body["temperature"] == (0.6 if annotation_stage else 0.0)
        if annotation_stage:
            assert body["top_p"] == 0.95
        prompt = body["messages"][1]["content"]
        if "source paragraph" in prompt:
            assert "from a news article" in prompt
            assert "High-quality machine translation reference:\n```known pseudo ref```" in prompt
            assert "French translation:\n``````" in prompt
        else:
            assert "unused ref" not in prompt
    assert first["gemba_esa_use_ref"] is True
    assert second["gemba_esa_use_ref"] is False
    assert first["score_gemba_esa_conversion"] == 0.0
    assert first["score_gemba_esa"] is None and second["score_gemba_esa"] is None


@pytest.mark.parametrize("use_ref", [True, False], ids=["default", "opt-out"])
def test_cli_adds_scores_to_existing_run_and_resumes(monkeypatch, tmp_path, use_ref):
    def reply(body):
        prompt = body["messages"][1]["content"]
        assert ("Human reference translation:\n```Le livre bleu```" in prompt) is use_ref
        if body["max_tokens"] == 8192:
            return (
                "Major:\nno-error\nMinor:\nno-error"
                if "German translation" in prompt
                else ANNOTATIONS
            )
        return "garbled" if "German translation" in prompt else '{"score": 75}'

    requests = _mock_judge(monkeypatch, reply)
    for lang in ("fra_Latn", "deu_Latn"):
        write_jsonl(direction_path(tmp_path, "eng_Latn", lang), [_row(lang, uniq_id="row")])
    args = ["score", "--output-dir", str(tmp_path)]
    assert main([*args, "--metrics", "chrf"]) == 0
    assert requests == []
    old = pd.read_csv(tmp_path / "scores.csv")["chrfpp"].tolist()
    judge_args = [*args, "--metrics", "gemba-esa", "--gemba-esa-base-url", BASE_URL]
    if not use_ref:
        judge_args.append("--no-gemba-esa-use-ref")
    assert main(judge_args) == 0
    assert len(requests) == 4
    assert main(judge_args) == 0
    assert len(requests) == 4  # direction-level resume does not call the endpoint again
    summary = pd.read_csv(tmp_path / "scores.csv")
    assert summary["chrfpp"].tolist() == old
    assert summary.loc[1, "score_gemba_esa"] == 75.0
    assert pd.isna(summary.loc[0, "score_gemba_esa"])
    assert summary["score_gemba_esa_conversion"].tolist() == [100, 87.5]
    full = pd.read_parquet(tmp_path / "scored_rows.parquet")
    assert list(full["uniq_id"]) == ["row", "row"]
    assert full.loc[1, "gemba_esa_errors"][0]["start"] == 3
    history = json.loads((tmp_path / "manifest.json").read_text())
    assert len(history) == 2
    assert "gemba_esa" not in history[0]
    assert history[1]["gemba_esa"]["model"] == "google/gemma-4-31B-it"
    assert history[1]["gemba_esa"]["api_key_env"] == "OPENAI_API_KEY"
    assert history[1]["gemba_esa"]["use_ref"] is use_ref


def test_endpoint_error_checkpoints_only_completed_directions(monkeypatch, tmp_path):
    def reply(body):
        prompt = body["messages"][1]["content"]
        if "French translation" in prompt:
            return httpx.Response(400, json={"error": {"message": "bad request"}})
        return ANNOTATIONS if body["max_tokens"] == 8192 else '{"score": 75}'

    _mock_judge(monkeypatch, reply)
    for lang in ("deu_Latn", "fra_Latn"):
        write_jsonl(direction_path(tmp_path, "eng_Latn", lang), [_row(lang)])
    with pytest.raises(openai.BadRequestError):
        main(
            [
                "score",
                "--output-dir",
                str(tmp_path),
                "--metrics",
                "gemba-esa",
                "--gemba-esa-base-url",
                BASE_URL,
            ]
        )
    assert (tmp_path / "eng_Latn-deu_Latn.scored.parquet").exists()
    assert not (tmp_path / "eng_Latn-fra_Latn.scored.parquet").exists()


def test_judge_is_opt_in_and_run_validates_endpoint_before_translation(tmp_path):
    assert build_parser().parse_args(["score", "--output-dir", "unused"]).metrics == (
        "chrf,metricx,glotlid"
    )
    out = tmp_path / "should-not-exist"
    with pytest.raises(SystemExit, match="requires --gemba-esa-base-url"):
        main(["run", "--model", "translator", "--output-dir", str(out), "--metrics", "gemba-esa"])
    assert not out.exists()
