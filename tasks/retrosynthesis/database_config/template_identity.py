"""Resolve catalog keys for exact retro SMARTS while preserving existing reaction IDs."""

import hashlib
from collections.abc import Iterable


def resolve_template_keys(
    cursor, templates: Iterable[tuple[str, str]]
) -> dict[tuple[str, str], tuple[str, int | None]]:
    """Map (fingerprint, SMARTS) to (storage key, existing reaction ID) in input order."""
    exact_hashes = {
        pair: hashlib.sha256(pair[1].encode()).hexdigest()
        for pair in dict.fromkeys(templates)
    }
    if not exact_hashes:
        return {}

    candidates = {fingerprint for fingerprint, _ in exact_hashes}
    candidates.update(exact_hashes.values())
    # Serialize catalog writers until commit so two imports cannot claim the same
    # fingerprint for different rules. Catalog searches can still run concurrently.
    cursor.execute("LOCK TABLE reactions IN SHARE ROW EXCLUSIVE MODE")
    cursor.execute(
        """SELECT template_hash, retro_smarts_template, reaction_id
           FROM reactions WHERE template_hash = ANY(%s)""",
        (list(candidates),),
    )
    owners = {key: (smarts, rid) for key, smarts, rid in cursor.fetchall()}
    resolved = {}
    for (fingerprint, smarts), exact_hash in exact_hashes.items():
        primary = owners.get(fingerprint)
        if primary and primary[0] == smarts:
            key = fingerprint
        elif primary or exact_hash in owners:
            key = exact_hash
        else:
            key = fingerprint
        owner_smarts, rid = owners.setdefault(key, (smarts, None))
        if owner_smarts != smarts:
            raise ValueError(f"Template key {key} belongs to different retro SMARTS")
        resolved[fingerprint, smarts] = (key, rid)
    return resolved
