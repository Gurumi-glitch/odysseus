"""A new-runtime turn in a chat started from a note runs in that note's scope.

Upstream #7376 keeps every manage_notes write of such a chat to its own note,
and records it for Undo, by reading the scope `core.note_agent_scope` binds for
the turn. The legacy loop binds it in its stream task; the new runtime's run
task must carry it too, and the turn's user row must list the notes it carried.
"""

from types import SimpleNamespace

import pytest

import routes.chat_routes as chat_routes
from core.database import Note
from core.note_agent_scope import NoteEditScope, current_note_edit_scope
from tests.chat_agent.test_chat_agent_route import (
    _EmptyDb, _Harness, _Request, _switch_on,
)

NOTE = Note(id="note-1", owner="alice", title="Plan", content="- [ ] ship it")
SCOPE = NoteEditScope(session_id="session-1", note_id=NOTE.id)


class _Rows:
    def __init__(self, rows):
        self.rows = rows

    def filter(self, *args, **kwargs):
        return self

    def distinct(self):
        return []

    def first(self):
        return None

    def all(self):
        return self.rows


class _NoteDb(_EmptyDb):
    def query(self, model, *args):
        return _Rows([NOTE] if model is Note else [])

    def close(self):
        return None


@pytest.fixture
def harness(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    monkeypatch.setattr(chat_routes, "SessionLocal", _NoteDb)
    monkeypatch.setattr(chat_routes, "load_note_edit_scope", lambda db, session, owner: SCOPE)
    return harness


@pytest.mark.asyncio
async def test_new_runtime_turn_from_a_note_runs_in_the_notes_scope(harness, monkeypatch):
    _switch_on()
    seen = []
    run_turn = chat_routes.run_chat_agent_turn

    async def recording_turn(turn):
        seen.append(current_note_edit_scope())
        async for chunk in run_turn(turn):
            yield chunk

    monkeypatch.setattr(chat_routes, "run_chat_agent_turn", recording_turn)

    response, _ = await harness.send(_Request("agent"))

    assert response.headers["X-Odysseus-Runtime"] == "chat_agent"
    assert seen == [SCOPE]
    assert current_note_edit_scope() is None


@pytest.mark.asyncio
async def test_new_runtime_user_row_lists_the_notes_the_turn_carried(harness):
    _switch_on()

    await harness.send(_Request("agent"))

    assert harness.captured["build_context"]["context_notes"] == [{"id": NOTE.id, "title": "Plan"}]
