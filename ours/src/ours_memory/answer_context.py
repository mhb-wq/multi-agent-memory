"""Rendering helpers for explicitly recorded source-message times."""
from __future__ import annotations

import re
from datetime import datetime


def _observed_time(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        # Validate but retain the supplied precision and offset: a date without
        # a time must not be silently changed into a midnight timestamp.
        datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return value.strip()
    except (ValueError, OverflowError):
        return None


def source_message_time(card, observed_at=None):
    """Return a valid source observation time, never an event/processing-time guess."""
    metadata = card.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    if metadata.get("source_time_unknown") == "true":
        return None
    return _observed_time(observed_at) or _observed_time(metadata.get("timestamp"))


def add_observation_times(context, retrieved, cards_by_id):
    """Add verified source timestamps only to already-selected card lines.

    The timestamp describes when the message was recorded, not necessarily when
    the event occurred. Missing or invalid source timestamps remain unspecified.
    This does not read or add extra memories, reorder cards, or modify state text.
    """
    cards_text, marker, state_text = context.partition("\n\nCurrent user states:\n")
    result = []
    annotated = 0
    for line in cards_text.splitlines(keepends=True):
        match = re.match(r"^Memory (\d+) \(speaker=([^\n]*)\):", line)
        if match:
            index = int(match.group(1)) - 1
            if 0 <= index < len(retrieved):
                card = cards_by_id.get(retrieved[index].get("record_id"), {})
                observed = source_message_time(card)
                if observed:
                    head = f"Memory {index + 1} (speaker={match.group(2)}, message_observed_at={observed}):"
                    line = head + line[match.end():]
                    annotated += 1
        result.append(line)
    return "".join(result) + marker + state_text, annotated
