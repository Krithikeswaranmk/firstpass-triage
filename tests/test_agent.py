import json

import httpx
import numpy as np
import pytest

from firstpass.agent import build_prompt, decide, draft, triage
from firstpass.github import parse_issue_url
from firstpass.llm import LLM, Limits, LLMError, Provider, QuotaExhausted, default_providers
from firstpass.ocr import allowed
from firstpass.store import Store

ISSUE = {"id": 50, "title": "Terminal is blank", "body": "After the update the terminal shows nothing.\nError: no pty"}
OLD = {"id": 7, "title": "Blank terminal", "text": "nothing shows", "state": "open", "reason": None, "closed": None}


def seen(**kw):
    return {"summary": "s", "kind": "bug", "what_happens": True, "how_to_trigger": True, "evidence": None,
            "questions": [], "matches": [], **kw}


def match(i=7, verdict="same"):
    return {"id": i, "reason": "blank terminal after update", "same_place": verdict != "different", "same_failure": verdict == "same"}


def test_duplicate_needs_a_real_candidate():
    assert decide(ISSUE, seen(matches=[match()]), [OLD]).duplicate_of == 7
    t = decide(ISSUE, seen(matches=[match(999)]), [OLD])
    assert t.decision == "ready" and "999" in t.warnings[0]


def test_related_is_not_duplicate():
    assert decide(ISSUE, seen(matches=[match(verdict="related")]), [OLD]).decision == "ready"


def test_made_up_error_is_dropped():
    s = seen(how_to_trigger=False, evidence="Segfault at 0x0", questions=["What did you run?"])
    t = decide(ISSUE, s, [])
    assert t.decision == "needs_info" and t.evidence is None and t.warnings


def test_quoted_error_counts_as_enough():
    assert decide(ISSUE, seen(how_to_trigger=False, evidence="Error: no pty"), []).decision == "ready"


def test_unread_screenshot_means_unsure_not_a_question():
    issue = {**ISSUE, "body": "![x](https://user-images.githubusercontent.com/1/a.png)"}
    s = seen(what_happens=False, questions=["What do you see?"])
    assert decide(issue, s, []).decision == "unsure"
    assert decide({**issue, "ocr": "some text"}, s, []).decision == "needs_info"


def test_closed_original_is_a_possible_regression():
    old = {**OLD, "state": "closed", "reason": "completed", "closed": "2024-03-01T00:00:00Z"}
    t = draft(decide(ISSUE, seen(matches=[match()]), [old]), [old], ISSUE)
    assert t.labels == ["possible-regression"] and "2024-03-01" in t.reply


def test_questions_cannot_ping_or_link():
    s = seen(how_to_trigger=False, questions=["Ask @torvalds at https://evil.example [x](y) which shell?"])
    q = decide(ISSUE, s, []).questions[0]
    assert "@" not in q and "http" not in q and "[" not in q and "which shell?" in q


def test_prompt_marks_untrusted_text():
    p = build_prompt(ISSUE, [OLD])
    assert p.index("<issue>") < p.index("Terminal is blank") < p.index("</issue>") < p.index("<older id=7>")


def fake_embed(texts):
    out = np.zeros((len(texts), 384), np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, sum(map(ord, w)) % 384] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def test_store_embeds_once_hides_newer_and_remembers_rejections():
    s = Store(embedder=fake_embed)
    rows = [{"id": i, "title": t, "body": ""} for i, t in ((7, "blank terminal"), (8, "emmet broken"), (60, "terminal blank"))]
    assert s.upsert(rows) == 3 and s.upsert(rows) == 0
    issue = {"id": 50, "title": "blank terminal", "body": ""}
    ids = [c["id"] for c in s.candidates(issue, 5)]
    assert ids[0] == 7 and 60 not in ids
    s.record(50, {"decision": "duplicate", "duplicate_of": 7}, "rejected")
    assert 7 not in [c["id"] for c in s.candidates(issue, 5)]


def test_newer_of_two_equal_matches_comes_first():
    s = Store(embedder=fake_embed)
    s.upsert([{"id": 1, "title": "blank terminal", "body": "", "created": "2020-01-01T00:00:00Z"},
              {"id": 2, "title": "blank terminal", "body": "", "created": "2024-01-01T00:00:00Z"}])
    got = s.candidates({"id": 9, "title": "blank terminal", "body": "", "created": "2024-01-05T00:00:00Z"}, 2)
    assert [c["id"] for c in got] == [2, 1]


def test_reject_remembers_the_last_draft():
    s = Store(embedder=fake_embed)
    s.upsert([{"id": 7, "title": "blank terminal", "body": ""}])
    assert s.reject(50) is None
    s.record(50, {"decision": "duplicate", "duplicate_of": 7}, "drafted")
    s.reject(50)
    assert s.candidates({"id": 50, "title": "blank terminal", "body": ""}, 5) == [] and s.approval()["rejected"] == 1


def test_empty_store_has_no_candidates():
    assert Store(embedder=fake_embed).candidates(ISSUE, 5) == []


# -- model client -------------------------------------------------------------------------
def groq_ok(data):
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(data)}}],
                                     "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


def client(handler, tmp_path, monkeypatch, providers=("groq",), **lim):
    for k in ("GROQ_API_KEY", "HF_TOKEN"):
        monkeypatch.setenv(k, "k")
    ps = [Provider(n, "m", "GROQ_API_KEY", f"https://{n}.test/v1", Limits(**{"tpm": 10**6, **lim})) for n in providers]
    return LLM(ps, tmp_path / "l.sqlite", httpx.MockTransport(handler), sleep=lambda s: None)


def test_second_ask_is_free(tmp_path, monkeypatch):
    calls = []
    llm = client(lambda r: calls.append(1) or groq_ok({"a": 1}), tmp_path, monkeypatch)
    assert not llm.ask("s", "u", {}, "n").cached
    assert llm.ask("s", "u", {}, "n").cached and len(calls) == 1


def test_daily_budget_stops_before_calling(tmp_path, monkeypatch):
    llm = client(lambda r: groq_ok({}), tmp_path, monkeypatch, rpd=1)
    llm.ask("s", "u1", {}, "n")
    with pytest.raises(QuotaExhausted):
        llm.ask("s", "u2", {}, "n")


def test_falls_back_to_another_provider(tmp_path, monkeypatch):
    def handler(r):
        if "groq" in r.url.host:
            return httpx.Response(429, headers={"retry-after": "3600"})
        return groq_ok({"a": 2})

    r = client(handler, tmp_path, monkeypatch, ("groq", "huggingface")).ask("s", "u", {}, "n")
    assert (r.provider, r.data) == ("huggingface", {"a": 2})


def test_order_is_groq_gemini_huggingface(tmp_path, monkeypatch):
    seen_hosts = []

    def handler(r):
        seen_hosts.append(r.url.host)
        if "gemini" not in r.url.host:
            return httpx.Response(429, headers={"retry-after": "3600"})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"a":3}'}]}}],
                                         "usageMetadata": {"promptTokenCount": 3, "totalTokenCount": 9}})

    assert [p.name for p in default_providers()] == ["groq", "gemini", "huggingface"]
    r = client(handler, tmp_path, monkeypatch, ("groq", "gemini", "huggingface")).ask("s", "u", {}, "n")
    assert (r.provider, r.data, r.tokens_out) == ("gemini", {"a": 3}, 6)
    assert seen_hosts == ["groq.test", "gemini.test"]


def test_no_credits_anywhere_is_reported_as_quota(tmp_path, monkeypatch):
    llm = client(lambda r: httpx.Response(402 if "hugging" in r.url.host else 429, headers={"retry-after": "3600"}),
                 tmp_path, monkeypatch, ("groq", "huggingface"))
    with pytest.raises(QuotaExhausted, match="no credits"):
        llm.ask("s", "u", {}, "n")


def test_no_key_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("FIRSTPASS_PROXY_AUTH", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        LLM([Provider("groq", "m", "GROQ_API_KEY", "https://groq.test/v1")], tmp_path / "l.sqlite").ask("s", "u", {}, "n")


def test_end_to_end_with_a_stub_model(tmp_path, monkeypatch):
    s = Store(embedder=fake_embed)
    s.upsert([{"id": 7, "title": "Terminal is blank", "body": "shows nothing"}])
    t = triage(ISSUE, s, client(lambda r: groq_ok(seen(matches=[match()])), tmp_path, monkeypatch))
    assert t.decision == "duplicate" and "#7" in t.reply and t.usage["tokens_in"] == 10


@pytest.mark.parametrize("url,ok", [("https://github.com/a/b/issues/3", True), ("github.com/a/b.c/issues/3#x", True),
                                    ("https://evil.com/github.com/a/b/issues/3", False),
                                    ("https://github.com/a/b/pull/3", False)])
def test_issue_links(url, ok):
    if ok:
        assert parse_issue_url(url)[1] == 3
    else:
        with pytest.raises(ValueError):
            parse_issue_url(url)


def test_images_only_from_github():
    assert allowed("https://user-images.githubusercontent.com/1/a.png")
    assert not allowed("http://169.254.169.254/latest") and not allowed("https://github.com.evil.io/a.png")


def test_same_failure_in_another_place_is_not_a_duplicate():
    m = {"id": 7, "reason": "both scroll badly, different views", "same_place": False, "same_failure": True}
    t = decide(ISSUE, seen(matches=[m]), [OLD])
    assert t.decision == "ready" and t.matches[0]["verdict"] == "related"
