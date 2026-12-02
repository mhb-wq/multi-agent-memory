"""Evidence-grounded batch review for the shared-pool benchmark adapters.

The caller supplies only already-ingested source IDs. Jobs and model proposals are
journalled before application so a retry does not invent a second model result.
"""
from copy import deepcopy

from .control import Actor
from .models import ValidationError, stable_id
from .semantic_views import compact_card
from .state_vector import rank_state_entries


TOPICS = {"preference", "constraint", "plan", "profile", "goal"}


def session_finished(messages, index):
    """True after the final message in this session (zero-based index)."""
    if not 0 <= index < len(messages):
        raise ValidationError("会话消息位置无效")
    return index + 1 == len(messages) or messages[index + 1]["session_id"] != messages[index]["session_id"]


def run_deep_sleep(memory, actor, source_ids, batch_key, *, chunk_size=8):
    """Review ordered, already-seen source messages and commit validated proposals.

    This is intentionally limited to shared pools, whose access model is explicit.
    A model response cannot access benchmark questions, gold labels or future turns.
    """
    with memory.lock:
        memory.control.authenticate(actor)
        if not memory.settings.deep_sleep_enabled:
            raise ValidationError("深度Sleep未启用")
        if memory.control.access_mode != "shared_pool" or not memory.core.focused_schema:
            raise ValidationError("深度Sleep目前仅支持新版共享池")
        if "sleep" not in memory.control.agents[actor.agent_id].get("controls", []):
            raise ValidationError("没有深度Sleep维护职责")
        if not isinstance(batch_key, str) or not batch_key or chunk_size < 1:
            raise ValidationError("无效的深度Sleep批次")
        if len(source_ids) != len(set(source_ids)):
            raise ValidationError("深度Sleep来源重复")
        sources = []
        for key in source_ids:
            row = memory.store.get("source_message_v2", key)
            if not row or row.get("space") != actor.space_id or row.get("deleted") or row.get("blocked"):
                raise ValidationError("深度Sleep来源不可用或属于其他空间")
            sources.append(row)
        sources.sort(key=lambda s: s.get("arrival_sequence", 0))
        if not sources:
            return {"status": "completed", "chunks": 0, "cards": 0, "links": 0, "state_updates": 0}
        job_id = stable_id("deep_sleep_job", actor.space_id, batch_key)
        fingerprint = stable_id("deep_sleep_input", *[s["id"] for s in sources])
        job = memory.store.get("deep_sleep_job", job_id)
        if job and job.get("fingerprint") != fingerprint:
            raise ValidationError("深度Sleep批次已绑定其他来源")
        if job and job.get("status") == "completed":
            return job["result"]
        job = job or {"id": job_id, "space": actor.space_id, "batch_key": batch_key,
                      "fingerprint": fingerprint, "status": "running"}
        memory.store.put("deep_sleep_job", job_id, job)
        counts = {"cards": 0, "links": 0, "state_updates": 0}
        try:
            for index in range(0, len(sources), chunk_size):
                chunk = sources[index:index + chunk_size]
                chunk_id = stable_id("deep_sleep_chunk", job_id, index)
                saved = memory.store.get("deep_sleep_chunk", chunk_id)
                if saved and saved.get("status") == "completed":
                    for key in counts:
                        counts[key] += saved["counts"].get(key, 0)
                    continue
                if saved and saved.get("status") == "prepared":
                    payload, proposal = saved["payload"], saved["proposal"]
                else:
                    payload = _collect(memory, actor, chunk, sources[max(0, index - 2):index])
                    proposal = memory.core._model("deep_sleep", payload)
                    _validate(memory, actor, payload, proposal)
                    saved = {"id": chunk_id, "status": "prepared", "payload": payload, "proposal": proposal}
                    memory.store.put("deep_sleep_chunk", chunk_id, saved)
                outcome = _apply(memory, actor, chunk_id, payload, proposal)
                saved.update(status="completed", counts=outcome)
                memory.store.put("deep_sleep_chunk", chunk_id, saved)
                for key in counts:
                    counts[key] += outcome[key]
            result = {"status": "completed", "chunks": (len(sources) + chunk_size - 1) // chunk_size, **counts}
            job.update(status="completed", result=result)
            memory.store.put("deep_sleep_job", job_id, job)
            return result
        except Exception as exc:
            job.update(status="failed", error=type(exc).__name__)
            memory.store.put("deep_sleep_job", job_id, job)
            raise


def _collect(memory, actor, chunk, context):
    store = memory.store
    source_ids = {s["id"] for s in chunk}
    all_cards = {}
    for card in store.all("card"):
        source = store.get("source_message_v2", card.get("source_message_id", ""))
        contexts = [(store.get("source_message_v2", c.get("id", "")) or {})
                    for c in (card.get("source") or {}).get("context", [])] if card.get("deep_sleep_source") else []
        if (card.get("team_id") == actor.space_id and not card.get("deleted") and not card.get("blocked")
                and not card.get("sleep_superseded_by") and source and source.get("space") == actor.space_id
                and not source.get("deleted") and not source.get("blocked")
                and all(c.get("space") == actor.space_id and not c.get("deleted") and not c.get("blocked") for c in contexts)):
            all_cards[card["id"]] = card
    chosen = {k: v for k, v in all_cards.items() if v.get("source_message_id") in source_ids}
    # Search from each new card. This is a bounded candidate search, not a claim of complete recall.
    policy = stable_id("shared_pool", actor.space_id)
    caller = memory._internal(actor, actor.principal_id)
    for card in list(chosen.values()):
        query = " ".join(x for x in (card.get("claim_text", ""), card.get("matter", "")) if x)
        if not query:
            continue
        for hit in memory.backend.search_shared(query, caller, policy, memory.settings.joint_candidate_limit + 1):
            mapping = store.get("memory", hit.memory_id) or {}
            old = all_cards.get(mapping.get("current_card_id"))
            if old:
                chosen[old["id"]] = old
    # With no extracted cards, search the raw batch so omitted facts can find prior evidence.
    if not chosen:
        query = " ".join(s["text"] for s in chunk)[:6000]
        for hit in memory.backend.search_shared(query, caller, policy, memory.settings.joint_candidate_limit):
            mapping = store.get("memory", hit.memory_id) or {}
            old = all_cards.get(mapping.get("current_card_id"))
            if old:
                chosen[old["id"]] = old
    chosen_ids = set(chosen)
    states, eligible, linked = [], set(), []
    known = set(memory.control.spaces[actor.space_id]["members"]) & set(memory.control.state_subjects)
    for subject in sorted(known):
        state = store.get("user_state", stable_id("user_state", actor.space_id, subject))
        if not state:
            continue
        for topic, rows in state.get("topics", {}).items():
            for row in rows:
                evidence = row.get("evidence") or []
                if row.get("id") and evidence and all(i in all_cards for i in evidence):
                    eligible.add((subject, topic, row["id"]))
                    if chosen_ids.intersection(evidence):
                        linked.append({**deepcopy(row), "subject": subject, "topic": topic})
    query = " ".join((c.get("claim_text") or "") + " " + (c.get("matter") or "")
                     for c in chosen.values() if c.get("source_message_id") in source_ids).strip()
    if not query:
        query = " ".join(s["text"] for s in chunk)[:6000]
    ranked = rank_state_entries(store, memory.backend, actor.space_id, known, query,
                                memory.settings.joint_candidate_limit, allowed_ids=eligible,
                                threshold=memory.settings.state_similarity_threshold)
    entries = linked + [{**deepcopy(e["row"]), "id": e["id"], "subject": e["subject"], "topic": e["topic"]}
                        for _, e in ranked]
    seen_states = set()
    for row in entries:
        address = (row["subject"], row["topic"], row["id"])
        if address in seen_states:
            continue
        seen_states.add(address)
        chosen.update({i: all_cards[i] for i in row["evidence"]})
        states.append(row)
        if len(states) >= memory.settings.joint_candidate_limit:
            break
    messages = {s["id"]: s for s in [*context, *chunk]}
    for card in chosen.values():
        source = store.get("source_message_v2", card.get("source_message_id", ""))
        if source and source.get("space") == actor.space_id and not source.get("deleted") and not source.get("blocked"):
            messages[source["id"]] = source
    ordered = sorted(messages.values(), key=lambda s: s.get("arrival_sequence", 0))
    return {"messages": [{k: s.get(k) for k in ("id", "author_id", "text", "observed_at", "arrival_sequence")}
                          for s in ordered],
            "batch_message_ids": [s["id"] for s in chunk],
            "cards": [compact_card(c) for c in chosen.values()], "states": states,
            "subjects": sorted(memory.control.spaces[actor.space_id]["members"])}


def _validate(memory, actor, payload, proposal):
    if not isinstance(proposal, dict) or set(proposal) != {"additions", "corrections", "state_updates", "links"}:
        raise ValidationError("深度Sleep输出字段无效")
    if any(not isinstance(proposal[k], list) for k in proposal):
        raise ValidationError("深度Sleep输出必须为列表")
    messages = {s["id"]: s for s in payload["messages"]}
    cards = {c["id"]: c for c in payload["cards"]}
    proposed = set()
    for kind in ("additions", "corrections"):
        for row in proposal[kind]:
            required = {"id", "message_id", "card"}
            if kind == "corrections":
                required.add("card_id")
            if not isinstance(row, dict) or set(row) != required:
                raise ValidationError("深度Sleep卡片字段无效")
            key, msg = row["id"], messages.get(row["message_id"])
            if not isinstance(key, str) or not key.startswith("N") or key in proposed or key in cards:
                raise ValidationError("深度Sleep候选卡编号无效")
            proposed.add(key)
            if not msg or (kind == "additions" and row["message_id"] not in payload["batch_message_ids"]):
                raise ValidationError("补卡只能引用本批原文；修正需引用已提供的原文")
            card = row["card"]
            card_fields = {"subject", "claim", "usage", "matter", "participants", "state_topic", "source"}
            if not isinstance(card, dict) or set(card) != card_fields:
                raise ValidationError("深度Sleep补卡格式须与正常Card一致")
            source = card["source"]
            if (not isinstance(source, dict) or set(source) != {"speaker", "quote", "context"}
                    or source["speaker"] != msg["author_id"]):
                raise ValidationError("深度Sleep卡片来源格式或说话人无效")
            if not isinstance(source["quote"], str) or not source["quote"].strip() or source["quote"] not in msg["text"]:
                raise ValidationError("深度Sleep引文不在原文中")
            if (not isinstance(source["context"], list) or len(source["context"]) > 10 or any(
                    not isinstance(c, dict) or set(c) != {"id", "speaker", "quote"}
                    or c["id"] not in messages or c["speaker"] != messages[c["id"]]["author_id"]
                    or not isinstance(c["quote"], str) or not c["quote"].strip()
                    or c["quote"] not in messages[c["id"]]["text"] for c in source["context"])):
                raise ValidationError("深度Sleep上下文引文无效")
            if card["subject"] is not None and card["subject"] not in payload["subjects"]:
                raise ValidationError("深度Sleep主体不在当前空间")
            if (not isinstance(card["claim"], str) or not card["claim"].strip()
                    or not isinstance(card["usage"], str) or len(card["usage"]) > 300
                    or not isinstance(card["matter"], str) or len(card["matter"]) > 300
                    or not isinstance(card["state_topic"], list) or any(t not in TOPICS for t in card["state_topic"])
                    or len(card["state_topic"]) != len(set(card["state_topic"]))
                    or (card["subject"] is None and card["state_topic"])
                    or not isinstance(card["participants"], list) or len(card["participants"]) > 20
                    or any(not isinstance(p, dict) or set(p) != {"name", "role"}
                           or not isinstance(p["name"], str) or not p["name"].strip() or len(p["name"]) > 200
                           or not isinstance(p["role"], str) or len(p["role"]) > 200 for p in card["participants"])):
                raise ValidationError("深度Sleep卡片内容无效")
            if kind == "corrections":
                old = cards.get(row["card_id"])
                stored = memory.store.get("card", row["card_id"])
                if not old or not stored or stored.get("source_message_id") != row["message_id"]:
                    raise ValidationError("修正卡必须引用同一来源的候选旧卡")
    allowed = set(cards) | proposed
    card_sources = {key: (memory.store.get("card", key) or {}).get("source_message_id") for key in cards}
    card_sources.update({row["id"]: row["message_id"] for kind in ("additions", "corrections") for row in proposal[kind]})
    states = {(s["subject"], s["topic"], s["id"]): s for s in payload["states"]}
    for row in proposal["state_updates"]:
        keys = {"subject", "topic", "state_id", "content", "status", "card_ids"}
        if (not isinstance(row, dict) or set(row) != keys or
                (row["subject"], row["topic"], row["state_id"]) not in states or
                row["status"] not in {"confirmed", "uncertain"} or not isinstance(row["content"], str) or
                not isinstance(row["card_ids"], list) or not row["card_ids"] or
                any(i not in allowed for i in row["card_ids"])):
            raise ValidationError("深度Sleep状态更新无效")
        original = states[(row["subject"], row["topic"], row["state_id"])]
        if not row["content"].strip() or not set(original.get("evidence") or []) <= set(row["card_ids"]):
            raise ValidationError("状态更新缺少原有证据或内容")
    for row in proposal["links"]:
        if (not isinstance(row, dict) or set(row) != {"left", "right", "relation", "reason", "message_ids"}
                or row["left"] not in allowed or row["right"] not in allowed or row["left"] == row["right"]
                or row["relation"] != "same_matter" or not isinstance(row["reason"], str)
                or not isinstance(row["message_ids"], list) or not row["message_ids"]
                or any(i not in messages for i in row["message_ids"])
                or not {card_sources[row["left"]], card_sources[row["right"]]} <= set(row["message_ids"])):
            raise ValidationError("深度Sleep关联无效")


def _apply(memory, actor, chunk_id, payload, proposal):
    store = memory.store
    _validate(memory, actor, payload, proposal)
    outcome = {"cards": 0, "links": 0, "state_updates": 0}
    resolved = {c["id"]: c["id"] for c in payload["cards"]}
    replacements = {}
    for kind in ("additions", "corrections"):
        for row in proposal[kind]:
            action_id = stable_id("deep_sleep_card_action", chunk_id, row["id"])
            done = store.get("deep_sleep_card_action", action_id)
            if done:
                resolved[row["id"]] = done["card_id"]
                if kind == "corrections" and done["card_id"] != row["card_id"]:
                    replacements[row["card_id"]] = done["card_id"]
                outcome["cards"] += int(done["kind"] != "already_present")
                continue
            source = store.get("source_message_v2", row["message_id"])
            if not source or source.get("deleted") or source.get("blocked"):
                raise ValidationError("深度Sleep原始消息已不可用")
            contexts = []
            proposed_card = row["card"]
            for context in proposed_card["source"]["context"]:
                cited = store.get("source_message_v2", context["id"])
                if not cited or cited.get("space") != actor.space_id or cited.get("deleted") or cited.get("blocked"):
                    raise ValidationError("深度Sleep上下文已不可用")
                contexts.append({"id": cited["id"], "speaker": cited["author_id"], "quote": context["quote"]})
            duplicate = next((c for c in store.all("card") if c.get("team_id") == actor.space_id
                              and c.get("source_message_id") == source["id"]
                              and c.get("claim_text", "").strip() == proposed_card["claim"].strip()
                              and c.get("subject") == proposed_card["subject"] and not c.get("deleted")
                              and not c.get("blocked") and not c.get("sleep_superseded_by")), None)
            if duplicate and (kind == "additions" or duplicate["id"] == row.get("card_id")):
                store.put("deep_sleep_card_action", action_id, {"id": action_id, "card_id": duplicate["id"],
                          "kind": "already_present", "old_card_id": row.get("card_id")})
                resolved[row["id"]] = duplicate["id"]
                continue
            # Existing message origin is preserved; this is a derived card, not a new chat turn.
            writer = Actor(source["author_id"], "ingestor", actor.space_id, "deep_sleep")
            fields = {"subject": proposed_card["subject"], "claim": proposed_card["claim"].strip(),
                      "source_quote": proposed_card["source"]["quote"], "use_hint": proposed_card["usage"].strip(),
                      "state_topic": proposed_card["state_topic"], "matter": proposed_card["matter"].strip(),
                      "participants": proposed_card["participants"], "source": {"speaker": source["author_id"],
                      "quote": proposed_card["source"]["quote"], "context": contexts}, "evidence_kind": "explicit_user_statement",
                      "scope": "global", "conditions": [], "state_key": None, "value": None,
                      "unit": None, "state_aspect": None}
            result = memory.ingest(writer, event_id=action_id, subject_id=proposed_card["subject"] or source["author_id"],
                                   category="conversation", text=source["text"], observed_at=source.get("observed_at"),
                                   source_message_id=source["id"], metadata={},
                                   state_eligible=proposed_card["subject"] is not None, card_fields=fields)
            if result.get("status") != "done" or len(result.get("card_ids", [])) != 1:
                raise ValidationError("深度Sleep补卡未成功")
            card_id = result["card_ids"][0]
            with store.transaction():
                card = store.get("card", card_id)
                card["deep_sleep_source"] = chunk_id
                store.put("card", card_id, card)
                # Historical derived cards must not be replayed as new current events.
                store.remove("pending_state", card_id)
                if kind == "corrections":
                    old = store.get("card", row["card_id"])
                    old["sleep_superseded_by"] = card_id
                    store.put("card", old["id"], old)
                    replacements[old["id"]] = card_id
                store.put("deep_sleep_card_action", action_id, {"id": action_id, "card_id": card_id,
                          "kind": kind, "old_card_id": row.get("card_id")})
            resolved[row["id"]] = card_id
            outcome["cards"] += 1
    states = {(s["subject"], s["topic"], s["id"]): s for s in payload["states"]}
    for index, row in enumerate(proposal["state_updates"]):
        action_id = stable_id("deep_sleep_state_action", chunk_id, index)
        done = store.get("deep_sleep_state_action", action_id)
        if done:
            outcome["state_updates"] += int(done["updated"])
            continue
        key = stable_id("user_state", actor.space_id, row["subject"])
        original = states[(row["subject"], row["topic"], row["state_id"])]
        original_evidence = [resolved[i] for i in row["card_ids"]]
        evidence = [replacements.get(i, i) for i in original_evidence]
        updated = False
        with store.transaction():
            state = store.get("user_state", key)
            entries = (state or {}).get("topics", {}).get(row["topic"], [])
            current = next((e for e in entries if e.get("id") == row["state_id"]), None)
            expected = {k: v for k, v in original.items() if k not in {"subject", "topic"}}
            # Never overwrite a state that changed since the LLM read it, or build on a superseded card.
            def usable(card_id):
                card = store.get("card", card_id) or {}
                source = store.get("source_message_v2", card.get("source_message_id", "")) or {}
                contexts = [(store.get("source_message_v2", c.get("id", "")) or {})
                            for c in (card.get("source") or {}).get("context", [])] if card.get("deep_sleep_source") else []
                return (card.get("team_id") == actor.space_id and not card.get("sleep_superseded_by")
                        and not card.get("deleted") and not card.get("blocked") and not store.get("pending_state", card_id)
                        and source.get("space") == actor.space_id and not source.get("deleted") and not source.get("blocked")
                        and all(c.get("space") == actor.space_id and not c.get("deleted") and not c.get("blocked") for c in contexts))
            has_batch_evidence = any((store.get("card", i) or {}).get("source_message_id")
                                     in payload["batch_message_ids"] for i in evidence)
            can_update = (current == expected and has_batch_evidence and all(usable(i) for i in evidence)
                          and not any(store.get("pending_state", i) for i in original_evidence))
            if can_update:
                before = deepcopy(state)
                current.update(content=row["content"].strip(), status=row["status"], evidence=list(dict.fromkeys(evidence)))
                store.put("user_state", key, state)
                store.put("joint_state_history", action_id, {"subject": row["subject"], "before": before,
                          "after": state, "source": "deep_sleep", "recorded_at": memory.clock()})
                updated = True
            store.put("deep_sleep_state_action", action_id, {"id": action_id, "space": actor.space_id,
                      "subject": row["subject"], "state_id": row["state_id"],
                      "card_ids": evidence, "updated": updated})
        outcome["state_updates"] += int(updated)
    for row in proposal["links"]:
        left, right = sorted((resolved[row["left"]], resolved[row["right"]]))
        if left == right:
            continue
        key = stable_id("deep_sleep_link", actor.space_id, left, right)
        store.put("deep_sleep_link", key, {"id": key, "space": actor.space_id, "left": left, "right": right,
                  "relation": row["relation"], "reason": row["reason"], "message_ids": row["message_ids"]})
        outcome["links"] += 1
    return outcome
