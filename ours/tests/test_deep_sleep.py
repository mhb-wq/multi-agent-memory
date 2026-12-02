"""Offline scripted-model verification; no dataset or network calls."""
import io
import json
import pytest

from ours_memory.backend import FixtureBackend
from ours_memory.config import Settings
from ours_memory.control import Actor
from ours_memory.deep_sleep import run_deep_sleep, session_finished
from ours_memory.groupmem import control_config
from ours_memory.llm import CompatibleJsonModel
from ours_memory.models import ValidationError, stable_id
from ours_memory.multiuser import MultiUserMemory
from ours_memory.store import Store


class Model:
    def __init__(self):
        self.review = lambda p: {"additions": [], "corrections": [], "state_updates": [], "links": []}
        self.calls = []

    def complete(self, stage, payload):
        self.calls.append(stage)
        if stage == "focused_cards":
            return {"cards": [{"subject": payload["author_id"], "claim": payload["text"], "usage": "",
                               "state_topic": ["plan"], "source": {"speaker": payload["author_id"],
                               "quote": payload["text"], "context": []}, "matter": "hike", "participants": []}]}
        if stage == "deep_sleep":
            return self.review(payload)
        if stage == "select":
            return {"card_ids": [c["id"] for c in payload["cards"]], "uses": {}}
        raise AssertionError(stage)


@pytest.fixture
def env(tmp_path):
    store = Store(str(tmp_path / "db.sqlite"))
    settings = Settings(card_mode="direct", joint_state_update_enabled=True,
                        immediate_state_maintenance_enabled=False, deep_sleep_enabled=True,
                        candidate_limit=3, team_agents={"space": ["ingestor", "maintainer", "answerer", "controller"]})
    model = Model()
    memory = MultiUserMemory(settings, FixtureBackend(), model, store,
                             control_config(["alice", "bob"], "space", "shared_pool"),
                             lambda: "2026-11-25T12:00:00+00:00")
    yield memory, model
    store.close()


def add(memory, who, msg, text):
    return memory.ingest_message(Actor(who, "ingestor", "space", "task"), message_id=msg,
                                 text=text, fallback_category="conversation")


def review(memory, ids, batch="s1"):
    return run_deep_sleep(memory, Actor("alice", "maintainer", "space", "task"), ids, batch)


def test_sleep_calls_model_adds_grounded_card_and_is_idempotent(env):
    memory, model = env
    first = add(memory, "alice", "m1", "Alice hikes on Sunday")
    def response(p):
        return {"additions": [{"id": "N1", "message_id": p["batch_message_ids"][0],
                "card": {"subject": "alice", "claim": "Alice is free Sunday", "usage": "Use as a plan",
                         "matter": "Sunday", "state_topic": ["plan"], "participants": [],
                         "source": {"speaker": "alice", "quote": "Sunday", "context": []}}}],
                "corrections": [], "state_updates": [], "links": []}
    model.review = response
    result = review(memory, [first["message_id"]])
    assert result["cards"] == 1
    cards = memory.store.all("card")
    derived = next(c for c in cards if c.get("deep_sleep_source"))
    assert derived["source_message_id"] == first["message_id"]
    assert derived["use_hint"] == "Use as a plan"
    normal = next(c for c in cards if not c.get("deep_sleep_source"))
    assert set(derived) - {"deep_sleep_source"} == set(normal)
    assert memory.store.get("pending_state", derived["id"]) is None
    assert review(memory, [first["message_id"]]) == result
    assert model.calls.count("deep_sleep") == 1


def test_invalid_quote_does_not_commit_and_batch_rejects_other_space(env):
    memory, model = env
    first = add(memory, "alice", "m1", "Alice hikes on Sunday")
    model.review = lambda p: {"additions": [{"id": "N1", "message_id": p["batch_message_ids"][0],
        "card": {"subject": "alice", "claim": "invented", "usage": "", "matter": "",
        "state_topic": [], "participants": [], "source": {"speaker": "alice", "quote": "invented", "context": []}}}],
        "corrections": [], "state_updates": [], "links": []}
    with pytest.raises(ValidationError, match="引文"):
        review(memory, [first["message_id"]])
    assert len(memory.store.all("card")) == 1
    with pytest.raises(ValidationError, match="来源"):
        review(memory, ["not-in-this-space"], "bad")


def test_links_expand_read_within_existing_limit(env):
    memory, model = env
    a = add(memory, "alice", "a", "Alice hikes Sunday")
    b = add(memory, "bob", "b", "Bob cannot join Sunday hike")
    add(memory, "alice", "noise1", "unrelated one")
    add(memory, "alice", "noise2", "unrelated two")
    a_id = a["events"][0]["card_ids"][0]
    b_id = b["events"][0]["card_ids"][0]
    model.review = lambda p: {"additions": [], "corrections": [], "state_updates": [],
        "links": [{"left": a_id, "right": b_id, "relation": "same_matter", "reason": "same hike",
                   "message_ids": p["batch_message_ids"]}]}
    review(memory, [a["message_id"], b["message_id"]])
    # Simulate a native search that misses Bob; the link fills a bounded Top-K slot.
    old_search = memory.backend.search_shared
    memory.backend.search_shared = lambda *args: [x for x in old_search(*args) if x.memory_id != b_id]
    memory.settings.independent_state_read_enabled = False
    bundle = memory.read(Actor("alice", "answerer", "space", "q"), subject_ids=[], query="hike", purpose="current")
    assert b_id in [c["id"] for c in bundle["cards"]]
    assert len(bundle["cards"]) <= 3


def test_state_update_requires_existing_evidence_and_preserves_history(env):
    memory, model = env
    first = add(memory, "alice", "m1", "Alice hikes Sunday")
    card_id = first["events"][0]["card_ids"][0]
    state_key = stable_id("user_state", "space", "alice")
    memory.store.put("user_state", state_key, {"subject": "alice", "topics": {"plan": [
        {"id": "state1", "content": "Alice hikes", "status": "confirmed", "evidence": [card_id]}]}})
    memory.store.remove("pending_state", card_id)
    model.review = lambda p: {"additions": [], "corrections": [], "links": [], "state_updates": [{
        "subject": "alice", "topic": "plan", "state_id": "state1",
        "content": "Alice hikes Sunday", "status": "confirmed", "card_ids": [card_id]}]}
    result = review(memory, [first["message_id"]])
    assert result["state_updates"] == 1
    assert memory.store.get("user_state", state_key)["topics"]["plan"][0]["content"] == "Alice hikes Sunday"
    assert memory.store.all("joint_state_history")[-1]["before"]["topics"]["plan"][0]["content"] == "Alice hikes"


def test_correction_is_retrievable_and_old_card_hidden(env):
    memory, model = env
    first = add(memory, "alice", "m1", "Alice hikes Sunday")
    old_id = first["events"][0]["card_ids"][0]
    model.review = lambda p: {"additions": [], "corrections": [{"id": "N1", "card_id": old_id,
        "message_id": first["message_id"], "card": {"subject": "alice", "claim": "Alice plans to hike Sunday",
        "usage": "", "matter": "hike", "state_topic": ["plan"], "participants": [],
        "source": {"speaker": "alice", "quote": "Alice hikes Sunday", "context": []}}}],
        "state_updates": [], "links": []}
    assert review(memory, [first["message_id"]])["cards"] == 1
    new_id = memory.store.get("card", old_id)["sleep_superseded_by"]
    bundle = memory.read(Actor("alice", "answerer", "space", "q"), subject_ids=[], query="hike", purpose="current")
    ids = [c["id"] for c in bundle["cards"]]
    assert new_id in ids and old_id not in ids


def test_card_correction_updates_state_evidence_to_corrected_card(env):
    memory, model = env
    first = add(memory, "alice", "m1", "Alice hikes Sunday")
    old_id = first["events"][0]["card_ids"][0]
    memory.store.remove("pending_state", old_id)
    state_key = stable_id("user_state", "space", "alice")
    memory.store.put("user_state", state_key, {"subject": "alice", "topics": {"plan": [
        {"id": "state1", "content": "Alice hikes", "status": "confirmed", "evidence": [old_id]}]}})
    model.review = lambda p: {"additions": [], "corrections": [{"id": "N1", "card_id": old_id,
        "message_id": first["message_id"], "card": {"subject": "alice", "claim": "Alice plans to hike Sunday",
        "usage": "", "matter": "hike", "state_topic": ["plan"], "participants": [],
        "source": {"speaker": "alice", "quote": "Alice hikes Sunday", "context": []}}}],
        "state_updates": [{"subject": "alice", "topic": "plan", "state_id": "state1",
        "content": "Alice plans to hike Sunday", "status": "confirmed", "card_ids": [old_id]}], "links": []}
    result = review(memory, [first["message_id"]])
    corrected_id = memory.store.get("card", old_id)["sleep_superseded_by"]
    row = memory.store.get("user_state", state_key)["topics"]["plan"][0]
    assert result["state_updates"] == 1
    assert row["evidence"] == [corrected_id]
    assert row["content"] == "Alice plans to hike Sunday"


def test_card_correction_does_not_bypass_existing_realtime_pending(env):
    memory, model = env
    first = add(memory, "alice", "m1", "Alice hikes Sunday")
    old_id = first["events"][0]["card_ids"][0]
    state_key = stable_id("user_state", "space", "alice")
    memory.store.put("user_state", state_key, {"subject": "alice", "topics": {"plan": [
        {"id": "state1", "content": "Alice hikes", "status": "confirmed", "evidence": [old_id]}]}})
    model.review = lambda p: {"additions": [], "corrections": [{"id": "N1", "card_id": old_id,
        "message_id": first["message_id"], "card": {"subject": "alice", "claim": "Alice plans to hike Sunday",
        "usage": "", "matter": "hike", "state_topic": ["plan"], "participants": [],
        "source": {"speaker": "alice", "quote": "Alice hikes Sunday", "context": []}}}],
        "state_updates": [{"subject": "alice", "topic": "plan", "state_id": "state1",
        "content": "Alice plans to hike Sunday", "status": "confirmed", "card_ids": [old_id]}], "links": []}
    result = review(memory, [first["message_id"]])
    assert result["state_updates"] == 0
    assert memory.store.get("user_state", state_key)["topics"]["plan"][0]["content"] == "Alice hikes"
    assert not memory.store.all("deep_sleep_state_review")


def test_supplement_card_preserves_original_source_and_context_format(env):
    memory, model = env
    first = add(memory, "alice", "m1", "Alice proposes Sunday hiking")
    second = add(memory, "bob", "m2", "Yes, I can go")
    model.review = lambda p: {"additions": [{"id": "N1", "message_id": second["message_id"], "card": {
        "subject": "bob", "claim": "Bob can go hiking Sunday", "usage": "", "matter": "hiking",
        "participants": [], "state_topic": ["plan"], "source": {"speaker": "bob", "quote": "Yes, I can go",
        "context": [{"id": first["message_id"], "speaker": "alice", "quote": "Sunday hiking"}]}}}],
        "corrections": [], "state_updates": [], "links": []}
    assert review(memory, [first["message_id"], second["message_id"]])["cards"] == 1
    card = next(c for c in memory.store.all("card") if c.get("deep_sleep_source"))
    assert card["source"]["speaker"] == "bob"
    assert card["source"]["context"] == [{"id": first["message_id"], "speaker": "alice", "quote": "Sunday hiking"}]


def test_pending_state_is_not_overwritten_or_queued(env):
    memory, model = env
    first = add(memory, "alice", "m1", "Alice hikes Sunday")
    card_id = first["events"][0]["card_ids"][0]
    state_key = stable_id("user_state", "space", "alice")
    memory.store.put("user_state", state_key, {"subject": "alice", "topics": {"plan": [
        {"id": "state1", "content": "Alice hikes", "status": "confirmed", "evidence": [card_id]}]}})
    model.review = lambda p: {"additions": [], "corrections": [], "links": [], "state_updates": [{
        "subject": "alice", "topic": "plan", "state_id": "state1",
        "content": "Alice hikes Sunday", "status": "confirmed", "card_ids": [card_id]}]}
    result = review(memory, [first["message_id"]])
    assert result["state_updates"] == 0
    assert memory.store.get("user_state", state_key)["topics"]["plan"][0]["content"] == "Alice hikes"
    assert not memory.store.all("deep_sleep_state_review")


def test_sessions_trigger_once_at_each_boundary():
    turns = [{"session_id": x} for x in ("s1", "s1", "s2", "s2", "s2", "s3")]
    assert [i for i in range(len(turns)) if session_finished(turns, i)] == [1, 4, 5]


def test_changed_state_is_not_overwritten_after_model_review(env):
    memory, model = env
    first = add(memory, "alice", "m1", "Alice hikes Sunday")
    card_id = first["events"][0]["card_ids"][0]
    state_key = stable_id("user_state", "space", "alice")
    memory.store.remove("pending_state", card_id)
    memory.store.put("user_state", state_key, {"subject": "alice", "topics": {"plan": [
        {"id": "state1", "content": "Alice hikes", "status": "confirmed", "evidence": [card_id]}]}})
    def response(p):
        state = memory.store.get("user_state", state_key)
        state["topics"]["plan"][0]["content"] = "newer state"
        memory.store.put("user_state", state_key, state)
        return {"additions": [], "corrections": [], "links": [], "state_updates": [{
            "subject": "alice", "topic": "plan", "state_id": "state1",
            "content": "Alice hikes Sunday", "status": "confirmed", "card_ids": [card_id]}]}
    model.review = response
    result = review(memory, [first["message_id"]])
    assert result["state_updates"] == 0
    assert memory.store.get("user_state", state_key)["topics"]["plan"][0]["content"] == "newer state"


def test_first_session_review_cannot_see_uningested_next_session(env):
    memory, model = env
    observed = []
    def response(p):
        observed.append([s["text"] for s in p["messages"]])
        return {"additions": [], "corrections": [], "state_updates": [], "links": []}
    model.review = response
    first = add(memory, "alice", "m1", "first session")
    review(memory, [first["message_id"]], "s1")
    second = add(memory, "bob", "m2", "later session")
    review(memory, [second["message_id"]], "s2")
    assert "later session" not in observed[0]
    assert "later session" in observed[1]


def test_real_model_adapter_builds_deep_sleep_request_without_network(monkeypatch):
    settings = Settings(model="fixture-model", base_url="https://example.invalid/v1", api_key_env="FIXTURE_SLEEP_KEY")
    store = Store(":memory:")
    requests = []
    class Response(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *args): self.close()
    class Opener:
        def open(self, request, timeout):
            requests.append(request)
            data = {"choices": [{"finish_reason": "stop", "message": {"content":
                '{"additions":[],"corrections":[],"state_updates":[],"links":[]}'}}], "usage": {}}
            return Response(json.dumps(data).encode())
    monkeypatch.setenv("FIXTURE_SLEEP_KEY", "fixture")
    monkeypatch.setattr("urllib.request.build_opener", lambda *args: Opener())
    result = CompatibleJsonModel(settings, store).complete("deep_sleep", {"messages": []})
    body = json.loads(requests[0].data)
    assert body["model"] == "fixture-model" and "Compare the supplied messages" in body["messages"][0]["content"]
    assert result["links"] == []
    store.close()
