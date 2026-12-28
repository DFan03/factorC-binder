"""Unit tests for .agents/scripts/session_cap.py (COMPACT NOW notice + /compact reset)."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SESSION_CAP_PATH = REPO_ROOT / ".agents" / "scripts" / "session_cap.py"


def _load_session_cap():
    spec = importlib.util.spec_from_file_location("session_cap_under_test", SESSION_CAP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _invoke(mod, monkeypatch: pytest.MonkeyPatch, payload: dict) -> tuple[int, dict]:
    buf = io.StringIO()
    monkeypatch.setattr(mod.sys, "stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr(mod.sys, "stdout", buf)
    rc = mod.main()
    out = json.loads(buf.getvalue().strip())
    return rc, out


@pytest.fixture()
def sc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load_session_cap()
    state_dir = tmp_path / "state"
    monkeypatch.setattr(mod, "STATE_DIR", state_dir)
    monkeypatch.setattr(mod, "LOG", state_dir / "events.log")
    monkeypatch.setattr(mod, "CONV_DIR", tmp_path / "conversations")
    monkeypatch.delenv("AGY_SESSION_CAP", raising=False)
    return mod


def test_below_threshold_silent_allow(sc, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc, "context_usage", lambda _cid: (50_000, 512_000))

    rc, out = _invoke(
        sc,
        monkeypatch,
        {
            "hookEventName": "PreToolUse",
            "conversationId": "conv-ok",
            "stepIdx": 10,
            "toolCall": {"name": "run_command", "args": {"CommandLine": "ls"}},
        },
    )
    assert rc == 0
    assert out == {"decision": "allow"}

    rc_inv, out_inv = _invoke(
        sc,
        monkeypatch,
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-ok",
            "stepIdx": 10,
        },
    )
    assert rc_inv == 0
    assert out_inv == {}


def test_warning_threshold_warning_allow(sc, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc, "context_usage", lambda _cid: (190_000, 512_000))  # ~37%

    rc, out = _invoke(
        sc,
        monkeypatch,
        {
            "hookEventName": "PreToolUse",
            "conversationId": "conv-soft",
            "stepIdx": 40,
            "toolCall": {"name": "read_file", "args": {"Path": "/tmp/a"}},
        },
    )
    assert rc == 0
    assert out["decision"] == "allow"
    assert "soft warning" in out["reason"]
    assert "COMPACT NOW" not in out["reason"]

    rc_inv, out_inv = _invoke(
        sc,
        monkeypatch,
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-soft",
            "stepIdx": 40,
        },
    )
    assert rc_inv == 0
    msg = out_inv["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "soft warning" in msg

    # Second PreInvocation at same stage stays silent to avoid context bloat.
    rc_inv2, out_inv2 = _invoke(
        sc,
        monkeypatch,
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-soft",
            "stepIdx": 41,
        },
    )
    assert rc_inv2 == 0
    assert out_inv2 == {}


def test_upper_threshold_allows_with_compact_now_never_denies(
    sc, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sc, "context_usage", lambda _cid: (246_000, 512_000))  # ~48%

    rc, out = _invoke(
        sc,
        monkeypatch,
        {
            "hookEventName": "PreToolUse",
            "conversationId": "conv-hard",
            "stepIdx": 200,
            "toolCall": {"name": "edit_file", "args": {"Path": "<CONTROL_ROOT>/factorC-binder/foo.py"}},
        },
    )
    assert rc == 0
    assert out["decision"] == "allow"
    assert "COMPACT NOW" in out["reason"]
    assert "/compact" in out["reason"]

    rc_inv, out_inv = _invoke(
        sc,
        monkeypatch,
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-hard",
            "stepIdx": 200,
        },
    )
    assert rc_inv == 0
    assert "terminationBehavior" not in out_inv
    msg = out_inv["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "COMPACT NOW" in msg
    assert "/compact" in msg


def test_compact_resets_step_offset_and_stops_compact_now_spam(
    sc, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = {"tokens": 246_000}
    monkeypatch.setattr(sc, "context_usage", lambda _cid: (usage["tokens"], 512_000))

    # 1. Hit upper cap at high context & high stepIdx
    rc1, out1 = _invoke(
        sc,
        monkeypatch,
        {
            "hookEventName": "PreToolUse",
            "conversationId": "conv-compact",
            "stepIdx": 195,
            "toolCall": {"name": "run_command", "args": {"CommandLine": "echo hi"}},
        },
    )
    assert rc1 == 0
    assert out1["decision"] == "allow"
    assert "COMPACT NOW" in out1["reason"]

    _, out_inv1 = _invoke(
        sc,
        monkeypatch,
        {"hookEventName": "PreInvocation", "conversationId": "conv-compact", "stepIdx": 195},
    )
    assert "COMPACT NOW" in out_inv1["injectSteps"][0]["systemMessage"]["systemMessage"]

    # 2. User runs /compact -> tokens drop sharply (246k -> 70k), while cumulative stepIdx keeps growing
    usage["tokens"] = 70_000
    rc2, out2 = _invoke(
        sc,
        monkeypatch,
        {
            "hookEventName": "PreToolUse",
            "conversationId": "conv-compact",
            "stepIdx": 196,
            "toolCall": {"name": "run_command", "args": {"CommandLine": "echo after"}},
        },
    )
    assert rc2 == 0
    assert out2 == {"decision": "allow"}

    _, out_inv2 = _invoke(
        sc,
        monkeypatch,
        {"hookEventName": "PreInvocation", "conversationId": "conv-compact", "stepIdx": 197},
    )
    assert out_inv2 == {}

    # 3. Subsequent growth back above 45% triggers COMPACT NOW again cleanly
    usage["tokens"] = 240_000
    rc3, out3 = _invoke(
        sc,
        monkeypatch,
        {
            "hookEventName": "PreToolUse",
            "conversationId": "conv-compact",
            "stepIdx": 210,
            "toolCall": {"name": "run_command", "args": {"CommandLine": "echo later"}},
        },
    )
    assert rc3 == 0
    assert out3["decision"] == "allow"
    assert "COMPACT NOW" in out3["reason"]


def test_legacy_retired_state_never_denies_or_terminates(
    sc, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc.save_state(
        "conv-legacy",
        {
            "last_injected_stage": "hard",
            "hard_at": "context 246k/512k (48%), step 57",
            "handoff_sha_at_cap": "deadbeef",
        },
    )
    monkeypatch.setattr(sc, "context_usage", lambda _cid: (70_000, 512_000))

    rc, out = _invoke(
        sc,
        monkeypatch,
        {
            "hookEventName": "PreToolUse",
            "conversationId": "conv-legacy",
            "stepIdx": 58,
            "toolCall": {"name": "run_command", "args": {"CommandLine": "echo ok"}},
        },
    )
    assert rc == 0
    assert out == {"decision": "allow"}
    saved = sc.load_state("conv-legacy")
    assert "hard_at" not in saved
    assert "handoff_sha_at_cap" not in saved
    assert "last_injected_stage" not in saved


def test_env_disable_and_invalid_json_fail_open(sc, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGY_SESSION_CAP", "0")
    rc, out = _invoke(
        sc,
        monkeypatch,
        {"hookEventName": "PreToolUse", "conversationId": "x", "stepIdx": 999},
    )
    assert rc == 0
    assert out == {"decision": "allow"}

    monkeypatch.delenv("AGY_SESSION_CAP", raising=False)
    buf = io.StringIO()
    monkeypatch.setattr(sc.sys, "stdin", io.StringIO("{not-json"))
    monkeypatch.setattr(sc.sys, "stdout", buf)
    rc_bad = sc.main()
    assert rc_bad == 0
    assert json.loads(buf.getvalue().strip()) == {"decision": "allow"}
