from pathlib import Path

from titan.compaction import rebuild_llm_context, wrap_summary_user_message
from titan.config import HarnessConfig
from titan.loop import AgentLoop
from titan.mock_provider import MockProvider
from titan.session import SessionStore
from titan.tools import default_registry
from titan.types import AssistantResponse, Message, Role


def test_rebuild_uses_wrapped_user_summary():
    system = Message(role=Role.SYSTEM, content="sys")
    entries = [
        {"type": "message", "id": "u1", "role": "user", "content": "old"},
        {
            "type": "compaction",
            "id": "c1",
            "summary": "did the old work",
            "first_kept_entry_id": "u2",
            "tokens_before": 99,
        },
        {"type": "message", "id": "u2", "role": "user", "content": "new"},
    ]
    rebuilt = rebuild_llm_context(system, entries)
    assert rebuilt[0].role == Role.SYSTEM
    assert rebuilt[1].role == Role.USER
    assert rebuilt[1].content.startswith(wrap_summary_user_message("x").content[:40].split("x")[0][:20]) or "summary" in rebuilt[1].content.lower()
    assert rebuilt[-1].content == "new"
    assert all(m.content != "old" for m in rebuilt)


def test_loop_compacts_before_provider_when_forced(tmp_path: Path, monkeypatch):
    store = SessionStore(str(tmp_path / "session.jsonl"))
    provider = MockProvider(script=[AssistantResponse(text="ok")])
    cfg = HarnessConfig(permission_mode="allow", max_iterations=4)
    loop = AgentLoop(provider, default_registry(), cfg, session=store)
    called = []

    def fake_compact(history, reason="auto", custom_instructions="", force=False):
        called.append(reason)
        return None

    monkeypatch.setattr(loop.compaction, "maybe_compact", fake_compact)
    loop.run("hi", [Message(role=Role.SYSTEM, content="s")])
    assert called == ["auto"]
