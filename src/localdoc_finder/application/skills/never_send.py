"""The never-send rules as skills see them: one lookup and one check, used by every skill.

Ask, Chat, Compare and the cloud rerank each must keep never-send files (secrets, the user's
never-send globs and document types) out of a cloud request. They all ask here, so the rule
cannot drift between them.
"""

from collections.abc import Sequence
from pathlib import Path

from localdoc_finder.application.privacy.policy import PrivacyFilter
from localdoc_finder.application.search.retrieval import Candidate
from localdoc_finder.application.skills.base import SkillContext


def privacy_of(ctx: SkillContext) -> PrivacyFilter | None:
    """The context's privacy filter, or ``None`` when none is configured."""
    privacy = ctx.extras.get("privacy")
    return privacy if isinstance(privacy, PrivacyFilter) else None


def is_never_send(ctx: SkillContext, path: str | Path, doc_type: str | None = None) -> bool:
    """Whether ``path`` must never go to a cloud model; ``False`` without a privacy filter."""
    privacy = privacy_of(ctx)
    return privacy is not None and privacy.is_never_send(path, doc_type)


def without_never_send(
    ctx: SkillContext, candidates: Sequence[Candidate]
) -> tuple[list[Candidate], int]:
    """The candidates that may be sent, and how many distinct files were held back."""
    kept = [c for c in candidates if not is_never_send(ctx, c.row["path"])]
    blocked = {c.row["path"] for c in candidates} - {c.row["path"] for c in kept}
    return kept, len(blocked)
