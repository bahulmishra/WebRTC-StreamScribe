"""
server/stage_1_frame_ingestion/prefix_builder.py

Architecture §5.6 — Text Prefix Builder.

Builds the natural-language prefix that is injected into GIT-base's
autoregressive decoder as forced starting tokens.

WHY TEXT NOT BOUNDING BOXES:
GIT and its CLIP encoder were trained on natural photographs. They do not
understand that a coloured rectangle drawn over an image is a hint — they
treat it as a physical object in the scene. A bright bounding box causes GIT
to describe the rectangle, not the object. Text prefix injection is the
correct mechanism: model.generate() with input_ids forces GIT to continue
from the provided tokens and cannot ignore them.
"""
from __future__ import annotations

import logging
from typing import List

from server.shared.models import ObjectChange

logger = logging.getLogger(__name__)


class TextPrefixBuilder:
    """
    Architecture §5.6 — Text Prefix Builder.

    Rules (exact spec from blueprint):
        1 appeared  → "A {label}"
        2 appeared  → "A {label1} and a {label2}"
        1 moved     → "The {label}"
        2 moved     → "The {label1} and the {label2}"
        1 left      → "The {label} just left"
        2 left      → "The {label1} and the {label2} just left"
        mixed       → appeared takes priority over moved;
                      all left items are appended at the end.
    """

    def build(self, changes: List[ObjectChange]) -> str:
        """
        Build the GIT prefix string from a list of ObjectChange objects.

        Args:
            changes: Non-empty list of confirmed ObjectChange events.

        Returns:
            A natural-language prefix string (never empty for non-empty input).
        """
        appeared = [c for c in changes if c.action == "appeared"]
        moved = [c for c in changes if c.action == "changed"]
        left = [c for c in changes if c.action == "disappeared"]

        parts: List[str] = []

        # ── appeared section (highest priority) ───────────────────────
        if appeared:
            if len(appeared) == 1:
                parts.append(f"A {appeared[0].label}")
            elif len(appeared) == 2:
                parts.append(f"A {appeared[0].label} and a {appeared[1].label}")
            else:
                # 3+ appeared: "A dog, a cat, and a person"
                labels = [f"a {c.label}" for c in appeared[1:]]
                parts.append(f"A {appeared[0].label}, " + ", ".join(labels))

        # ── moved section (only when no appeared) ─────────────────────
        elif moved:
            if len(moved) == 1:
                parts.append(f"The {moved[0].label}")
            elif len(moved) == 2:
                parts.append(f"The {moved[0].label} and the {moved[1].label}")
            else:
                labels = [f"the {c.label}" for c in moved[1:]]
                parts.append(f"The {moved[0].label}, " + ", ".join(labels))

        # ── left section (appended always, after any appeared/moved) ──
        if left:
            if len(left) == 1:
                parts.append(f"The {left[0].label} just left")
            elif len(left) == 2:
                parts.append(f"The {left[0].label} and the {left[1].label} just left")
            else:
                labels = [f"the {c.label}" for c in left[1:]]
                parts.append(f"The {left[0].label}, " + ", ".join(labels) + " just left")

        prefix = "; ".join(parts) if parts else "Scene changed"
        logger.debug("TextPrefixBuilder: %s", prefix)
        return prefix
