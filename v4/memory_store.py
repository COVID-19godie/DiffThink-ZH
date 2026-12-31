"""Round 0018: Minimal Pluggable SQLite MemoryProvider (CPU-only, zero vector DB).

Supports:
- Entities & alias normalization (multiple surface aliases -> canonical entity_id)
- Atomic fact cards with provenance (source_id, revision, snapshot_id)
- Explicit boundaries: OK / NO_EVIDENCE / AMBIGUOUS / CONFLICT (never silent picks)
- Snapshot isolation for in-flight tasks during hot reload
- Validated atomic publish & instant rollback to any prior snapshot
- Seamless integration with Round 0017 B0 SurfaceRealizer + FactGuard
"""

from __future__ import annotations

from dataclasses import dataclass, field
import sqlite3
from pathlib import Path
from typing import Optional

from v4.b0_realizer import (
    FactGuard,
    FactPlan,
    ProtectedField,
    SkeletonSegment,
    SurfaceRealizer,
)


@dataclass(frozen=True)
class FactRecord:
    fact_id: str
    subject_id: str
    subject_name: str
    predicate: str
    object_value: str
    object_kind: str
    polarity: str
    source_id: str
    revision: int


@dataclass
class RetrievalResult:
    status: str  # "OK" | "NO_EVIDENCE" | "AMBIGUOUS" | "CONFLICT"
    snapshot_id: int
    records: list[FactRecord] = field(default_factory=list)
    candidate_entities: list[tuple[str, str]] = field(default_factory=list)
    message: str = ""


class MemoryProvider:
    """SQLite-backed atomic fact memory with snapshot isolation & rollback."""

    def __init__(self, db_path: str | Path = ":memory:"):
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS snapshots (
                snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS entities (
                entity_id TEXT NOT NULL,
                canonical_name TEXT NOT NULL,
                snapshot_id INTEGER NOT NULL,
                PRIMARY KEY (entity_id, snapshot_id)
            );
            CREATE TABLE IF NOT EXISTS entity_aliases (
                alias TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                snapshot_id INTEGER NOT NULL,
                PRIMARY KEY (alias, entity_id, snapshot_id)
            );
            CREATE TABLE IF NOT EXISTS sources (
                source_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                trust_level TEXT NOT NULL DEFAULT 'manual_verified'
            );
            CREATE TABLE IF NOT EXISTS facts (
                fact_id TEXT NOT NULL,
                subject_id TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object_value TEXT NOT NULL,
                object_kind TEXT NOT NULL,
                polarity TEXT NOT NULL CHECK (polarity IN ('positive', 'negative')),
                source_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                snapshot_id INTEGER NOT NULL,
                PRIMARY KEY (fact_id, snapshot_id)
            );
            CREATE INDEX IF NOT EXISTS idx_facts_lookup
                ON facts(snapshot_id, subject_id, predicate);
            CREATE INDEX IF NOT EXISTS idx_alias_lookup
                ON entity_aliases(snapshot_id, alias);
            """
        )
        cur.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('active_snapshot', '0')")
        self.conn.commit()

    def active_snapshot(self) -> int:
        row = self.conn.execute("SELECT value FROM meta WHERE key='active_snapshot'").fetchone()
        return int(row["value"]) if row else 0

    def publish_snapshot(
        self,
        label: str,
        entities: list[tuple[str, str]],
        aliases: list[tuple[str, str]],
        sources: list[tuple[str, str, str]],
        facts: list[tuple[str, str, str, str, str, str, str, int]],
    ) -> int:
        """Atomically validate & write a new snapshot, then flip active_snapshot.

        entities: [(entity_id, canonical_name), ...]
        aliases:  [(alias, entity_id), ...]
        sources:  [(source_id, title, trust_level), ...]
        facts:    [(fact_id, subject_id, predicate, object_value, object_kind, polarity, source_id, revision), ...]
        """
        entity_ids = {eid for eid, _ in entities}
        source_ids = {sid for sid, _, _ in sources}
        # Validate BEFORE flipping active pointer
        for alias, eid in aliases:
            if eid not in entity_ids:
                raise ValueError(f"Alias {alias!r} references unknown entity_id {eid!r}")
        for fid, sid, pred, oval, okind, pol, src, rev in facts:
            if sid not in entity_ids:
                raise ValueError(f"Fact {fid!r} references unknown subject_id {sid!r}")
            if src not in source_ids:
                raise ValueError(f"Fact {fid!r} references unknown source_id {src!r}")
            if pol not in ("positive", "negative"):
                raise ValueError(f"Fact {fid!r} has invalid polarity {pol!r}")
            if not oval.strip():
                raise ValueError(f"Fact {fid!r} has empty object_value")

        cur = self.conn.cursor()
        try:
            cur.execute("BEGIN")
            cur.execute("INSERT INTO snapshots(label) VALUES(?)", (label,))
            snap_id = int(cur.lastrowid)
            for src_id, title, trust in sources:
                cur.execute(
                    "INSERT OR REPLACE INTO sources(source_id, title, trust_level) VALUES(?, ?, ?)",
                    (src_id, title, trust),
                )
            cur.executemany(
                "INSERT INTO entities(entity_id, canonical_name, snapshot_id) VALUES(?, ?, ?)",
                [(eid, cname, snap_id) for eid, cname in entities],
            )
            # Always register canonical_name as an alias too
            all_aliases = set(aliases)
            for eid, cname in entities:
                all_aliases.add((cname, eid))
            cur.executemany(
                "INSERT INTO entity_aliases(alias, entity_id, snapshot_id) VALUES(?, ?, ?)",
                [(al, eid, snap_id) for al, eid in sorted(all_aliases)],
            )
            cur.executemany(
                """INSERT INTO facts(
                    fact_id, subject_id, predicate, object_value, object_kind,
                    polarity, source_id, revision, snapshot_id
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [(fid, sid, pred, oval, okind, pol, src, rev, snap_id) for fid, sid, pred, oval, okind, pol, src, rev in facts],
            )
            cur.execute("UPDATE meta SET value=? WHERE key='active_snapshot'", (str(snap_id),))
            self.conn.commit()
            return snap_id
        except Exception:
            self.conn.rollback()
            raise

    def rollback_to(self, snapshot_id: int):
        row = self.conn.execute("SELECT snapshot_id FROM snapshots WHERE snapshot_id=?", (snapshot_id,)).fetchone()
        if not row:
            raise ValueError(f"Snapshot {snapshot_id} does not exist")
        self.conn.execute("UPDATE meta SET value=? WHERE key='active_snapshot'", (str(snapshot_id),))
        self.conn.commit()

    def retrieve(
        self,
        entity_mention: str,
        predicate: str,
        snapshot_id: Optional[int] = None,
    ) -> RetrievalResult:
        """Deterministic exact retrieval on a pinned snapshot."""
        snap = self.active_snapshot() if snapshot_id is None else snapshot_id
        if snap == 0:
            return RetrievalResult("NO_EVIDENCE", snap, message="No active snapshot")

        ent_rows = self.conn.execute(
            """SELECT DISTINCT e.entity_id, e.canonical_name
               FROM entity_aliases a
               JOIN entities e ON a.entity_id = e.entity_id AND a.snapshot_id = e.snapshot_id
               WHERE a.snapshot_id = ? AND a.alias = ?""",
            (snap, entity_mention),
        ).fetchall()

        if not ent_rows:
            return RetrievalResult("NO_EVIDENCE", snap, message=f"Entity not found: {entity_mention}")
        if len(ent_rows) > 1:
            return RetrievalResult(
                "AMBIGUOUS",
                snap,
                candidate_entities=[(r["entity_id"], r["canonical_name"]) for r in ent_rows],
                message=f"Ambiguous entity mention: {entity_mention}",
            )

        eid = ent_rows[0]["entity_id"]
        ename = ent_rows[0]["canonical_name"]
        fact_rows = self.conn.execute(
            """SELECT fact_id, subject_id, predicate, object_value, object_kind,
                      polarity, source_id, revision
               FROM facts
               WHERE snapshot_id = ? AND subject_id = ? AND predicate = ?
               ORDER BY fact_id ASC""",
            (snap, eid, predicate),
        ).fetchall()

        if not fact_rows:
            return RetrievalResult("NO_EVIDENCE", snap, message=f"No fact for ({ename}, {predicate})")

        records = [
            FactRecord(
                fact_id=r["fact_id"],
                subject_id=r["subject_id"],
                subject_name=ename,
                predicate=r["predicate"],
                object_value=r["object_value"],
                object_kind=r["object_kind"],
                polarity=r["polarity"],
                source_id=r["source_id"],
                revision=int(r["revision"]),
            )
            for r in fact_rows
        ]

        # Detect conflicting claims (different object_value or polarity)
        distinct_claims = {(r.object_value, r.polarity) for r in records}
        if len(distinct_claims) > 1:
            return RetrievalResult("CONFLICT", snap, records=records, message="Conflicting fact claims found")

        return RetrievalResult("OK", snap, records=records)

    def realize_strict(
        self,
        entity_mention: str,
        predicate: str,
        segments: list[SkeletonSegment],
        snapshot_id: Optional[int] = None,
    ) -> dict:
        """End-to-end strict grounded path: SQLite -> B0 SurfaceRealizer -> FactGuard.

        NEVER falls back to free generation when status != 'OK'.
        """
        ret = self.retrieve(entity_mention, predicate, snapshot_id=snapshot_id)
        if ret.status != "OK":
            return {
                "status": ret.status,
                "snapshot_id": ret.snapshot_id,
                "text": None,
                "source_ids": [],
                "message": ret.message,
                "candidate_entities": ret.candidate_entities,
            }
        rec = ret.records[0]
        plan = FactPlan(
            plan_id=rec.fact_id,
            fields={
                "S0": ProtectedField("S0", "entity", rec.subject_name, "subject"),
                "O0": ProtectedField("O0", rec.object_kind, rec.object_value, "object"),
            },
            required_slots=("S0", "O0"),
            polarity=rec.polarity,
            ordered_role_pairs=(("S0", "O0"),),
        )
        res = SurfaceRealizer().render(segments, plan)
        rep = FactGuard().validate(res, plan)
        return {
            "status": "OK" if rep.passed else "GUARD_REJECTED",
            "snapshot_id": ret.snapshot_id,
            "text": res.text if rep.passed else None,
            "source_ids": sorted({r.source_id for r in ret.records}),
            "guard_errors": rep.errors,
            "exact_match_count": rep.exact_match_count,
        }

    def close(self):
        self.conn.close()
