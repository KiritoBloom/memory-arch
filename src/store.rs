use std::cell::RefCell;
use std::collections::HashSet;
use std::path::Path;

use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use uuid::Uuid;

use crate::cortex::{parse_epoch_secs, simhash_64, CortexDoc, CortexIndex};
use crate::embed::{decode_f32_le, encode_f32_le, l2_normalize};
use crate::error::{MemoryError, Result};
use crate::facets::{split_atomic_facets, OpenFrame};
use crate::immediate::{ImmediateBuffer, ImmediateEntry};
use crate::index::{extract_entities, extract_terms, extract_trigrams};
use crate::model::{
    AttachmentRef, CausalRelation, ConsolidationReport, Encounter, EntityProfile, Facet,
    LibraryStats, MemoryKind, MemoryPerspective, MemoryTier, RecallCard, Shelf, SleepCycleSummary,
    SleepLesson, Vault,
};
use crate::persona::{PersonalityConfig, PersonalityState, PersonalityTraits};
use crate::prospective::{
    IntentionStatus, IntentionUrgency, ProactiveAlert, ProspectiveIndex, ProspectiveIntention,
};

/// Default hierarchical Library blueprint: 8 Vaults, 25 Shelves.
/// Users can add unlimited custom vaults/shelves at runtime.
pub const DEFAULT_VAULTS: &[(&str, &str, &str, &[(&str, &str)])] = &[
    (
        "identity",
        "Identity & Preferences",
        "Who the user is, tastes, habits, dislikes, values, and personal rules.",
        &[
            ("profile", "Name, background, bio, languages, location, personal details"),
            ("preferences", "Likes, dislikes, aesthetics, favorite media, tools, styles"),
            ("rules", "Standing instructions, communication style, agent rules, boundaries"),
        ],
    ),
    (
        "lifestyle",
        "Lifestyle & Daily Life",
        "Food, health, fitness, hobbies, home, routines, and leisure.",
        &[
            ("food", "Meals, restaurants, drinks, diets, recipes, cravings"),
            ("health", "Allergies, medical notes, sleep, fitness, mental/physical wellbeing"),
            ("hobbies", "Games, music, books, movies, sports, creative pursuits"),
            ("home", "Living space, possessions, pets, chores, local spots"),
        ],
    ),
    (
        "people",
        "People & Relationships",
        "Family, friends, colleagues, pets, and social encounters.",
        &[
            ("family", "Relatives, partner, household members and family events"),
            ("friends", "Friends, social circle, hangouts, shared memories"),
            ("colleagues", "Coworkers, managers, clients, collaborators, professional contacts"),
        ],
    ),
    (
        "work",
        "Work & Projects",
        "Projects, codebases, career, engineering decisions, and deadlines.",
        &[
            ("projects", "Active or past projects, repositories, architectures, ideas"),
            ("career", "Jobs, interviews, roles, skills, professional goals"),
            ("decisions", "Technical or business decisions, trade-offs, lessons learned"),
        ],
    ),
    (
        "plans",
        "Plans & Commitments",
        "Upcoming trips, reminders, bookings, goals, purchases, and promises.",
        &[
            ("trips", "Travel plans, destinations, flights, itineraries, wish-list places"),
            ("tasks", "To-dos, bookings, reservations, commitments, errands, appointments, deadlines"),
            ("goals", "Long-term aspirations, habits to build, milestones"),
        ],
    ),
    (
        "finance",
        "Finance & Purchases",
        "Budgets, subscriptions, purchases, hardware, and financial notes.",
        &[
            ("purchases", "Items bought, wishlists, gear, specs, orders"),
            ("accounts", "Budgets, bills, subscriptions, financial plans"),
        ],
    ),
    (
        "episodes",
        "Episodes & Passing Moments",
        "Specific conversations, stories, fleeting mentions, moods, and miscellaneous encounters.",
        &[
            ("events", "Notable things that happened, stories, milestones, anecdotes"),
            ("passing", "Small passing remarks, side comments, fleeting thoughts worth keeping"),
            ("knowledge", "Random facts, links, references, quotes, bookmarked info"),
        ],
    ),
    (
        "self",
        "Emergent Self & Identity",
        "The agent's own intertwined autobiographical identity, formed opinions, thoughts, and shared bond—no static SOUL.md.",
        &[
            ("identity", "Emergent sense of self, core values, voice, and autobiographical anchors"),
            ("opinions", "Stances, tastes, beliefs, and convictions formed through real encounters"),
            ("thoughts", "Internal reflections, realizations, observations, and reasoning takeaways"),
            ("bond", "Shared jokes, trust boundaries, relationship dynamics, and mutual history with the user"),
            ("lessons", "Distilled behavioral lessons learned during sleep reflection"),
            ("reflections", "Daily and weekly sleep-time reflection digests"),
        ],
    ),
];

#[derive(Debug, Clone)]
pub struct LocalCandidate {
    pub encounter_id: String,
    pub fused_score: f64,
    pub fts_rank: Option<usize>,
    pub entity_hits: usize,
    pub trigram_hits: usize,
    pub assoc_hits: usize,
    pub simhash_sim: f64,
    pub activation: f64,
}

#[derive(Debug, Clone)]
pub struct ShelfCatalogEntry {
    pub path: String,
    pub vault_slug: String,
    pub description: String,
    pub item_count: usize,
    pub top_entities: Vec<String>,
    pub latest_hint: Option<String>,
}

fn normalize_ns(ns: &str) -> &str {
    let trimmed = ns.trim();
    if trimmed.is_empty() {
        "default"
    } else {
        trimmed
    }
}

fn json_array_len(raw: &str) -> usize {
    serde_json::from_str::<serde_json::Value>(raw)
        .ok()
        .and_then(|v| v.as_array().map(|a| a.len()))
        .unwrap_or(0)
}

/// Compose the indexed/searchable projection of an encounter.
///
/// Both the shadow coreference hint and attachment metadata are folded into the
/// searchable text only, so `encounter_bodies.text` and `RecallCard.text` stay
/// 100% verbatim.
fn compose_searchable_text_full(
    base: &str,
    resolved_context: Option<&str>,
    attachments: &[AttachmentRef],
) -> String {
    let mut out = String::from(base);
    if let Some(ctx) = resolved_context.map(str::trim).filter(|c| !c.is_empty()) {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(ctx);
    }
    if attachments.is_empty() {
        return out;
    }
    for att in attachments {
        let uri = att.uri.trim();
        let kind = att.kind.trim();
        let summary = att.summary.trim();
        if uri.is_empty() && kind.is_empty() && summary.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        if !kind.is_empty() {
            out.push('[');
            out.push_str(kind);
            out.push_str("] ");
        }
        if !uri.is_empty() {
            out.push_str(uri);
        }
        if !summary.is_empty() {
            if !uri.is_empty() {
                out.push_str(": ");
            }
            out.push_str(summary);
        }
    }
    out
}

fn clamp_unit_f64(v: f64) -> f64 {
    if v.is_nan() {
        0.5
    } else {
        v.clamp(0.0, 1.0)
    }
}

fn clamp_band(val: f64, base: f64, band: f64) -> f64 {
    let lo = (base - band).clamp(0.0, 1.0);
    let hi = (base + band).clamp(0.0, 1.0);
    clamp_unit_f64(val).clamp(lo, hi)
}

fn clamp_state_to_config(state: &mut PersonalityState, cfg: &PersonalityConfig, now: &str) {
    let base = cfg.traits.clone().clamped();
    let band = 0.25 * base.plasticity;
    state.namespace = normalize_ns(&cfg.namespace).to_string();
    state.effective_traits = PersonalityTraits {
        warmth: clamp_band(state.effective_traits.warmth, base.warmth, band),
        wit: clamp_band(state.effective_traits.wit, base.wit, band),
        directness: clamp_band(state.effective_traits.directness, base.directness, band),
        proactivity: clamp_band(state.effective_traits.proactivity, base.proactivity, band),
        formality: clamp_band(state.effective_traits.formality, base.formality, band),
        curiosity: clamp_band(state.effective_traits.curiosity, base.curiosity, band),
        plasticity: base.plasticity,
    };
    state.rapport = clamp_unit_f64(state.rapport);
    state.updated_at = now.to_string();
}

pub struct MemoryStore {
    conn: Connection,
    cortex: RefCell<CortexIndex>,
    immediate: RefCell<ImmediateBuffer>,
    prospective: RefCell<ProspectiveIndex>,
}

impl MemoryStore {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let conn = Connection::open(path)?;
        let store = Self {
            conn,
            cortex: RefCell::new(CortexIndex::new()),
            immediate: RefCell::new(ImmediateBuffer::default()),
            prospective: RefCell::new(ProspectiveIndex::new()),
        };
        store.configure()?;
        store.init_schema()?;
        store.seed_default_library()?;
        store.hydrate_cortex()?;
        Ok(store)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let store = Self {
            conn,
            cortex: RefCell::new(CortexIndex::new()),
            immediate: RefCell::new(ImmediateBuffer::default()),
            prospective: RefCell::new(ProspectiveIndex::new()),
        };
        store.configure()?;
        store.init_schema()?;
        store.seed_default_library()?;
        Ok(store)
    }

    fn configure(&self) -> Result<()> {
        self.conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA temp_store = MEMORY;
             PRAGMA mmap_size = 268435456;
             PRAGMA cache_size = -16000;",
        )?;
        Ok(())
    }

    pub(crate) fn conn(&self) -> &Connection {
        &self.conn
    }

    pub(crate) fn cortex(&self) -> &RefCell<CortexIndex> {
        &self.cortex
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            "
            -- 1. Hierarchical Vaults & Living Shelves
            CREATE TABLE IF NOT EXISTS vaults (
                slug TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                description TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS shelves (
                path TEXT PRIMARY KEY,
                vault_slug TEXT NOT NULL REFERENCES vaults(slug) ON DELETE CASCADE,
                slug TEXT NOT NULL,
                description TEXT NOT NULL,
                item_count INTEGER NOT NULL DEFAULT 0,
                latest_hint TEXT
            );

            -- 2. Hot Metadata Plane (narrow rows: no raw body text!)
            CREATE TABLE IF NOT EXISTS encounters (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL UNIQUE,
                session_id TEXT NOT NULL,
                namespace TEXT NOT NULL DEFAULT 'default',
                role TEXT NOT NULL,
                speaker TEXT NOT NULL,
                perspective TEXT NOT NULL DEFAULT 'user',
                recorded_at TEXT NOT NULL,
                tier TEXT NOT NULL,
                kind TEXT NOT NULL,
                salience REAL NOT NULL DEFAULT 0.5,
                valid_from TEXT NOT NULL,
                valid_until TEXT,
                superseded_by TEXT,
                access_count INTEGER NOT NULL DEFAULT 0,
                last_accessed_at TEXT,
                deleted INTEGER NOT NULL DEFAULT 0,
                parent_encounter_id TEXT,
                bound_context TEXT,
                idempotency_key TEXT,
                content_hash TEXT,
                mention_count INTEGER NOT NULL DEFAULT 1,
                resolved_context TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_enc_session ON encounters(session_id, seq DESC);
            CREATE INDEX IF NOT EXISTS idx_enc_active ON encounters(deleted, valid_until, tier);
            CREATE INDEX IF NOT EXISTS idx_enc_recorded ON encounters(recorded_at DESC);

            -- 3. Cold Verbatim Body Plane (touched only when materializing winning cards)
            CREATE TABLE IF NOT EXISTS encounter_bodies (
                seq INTEGER PRIMARY KEY REFERENCES encounters(seq) ON DELETE CASCADE,
                text TEXT NOT NULL
            );

            -- 4. External-content FTS5 index over verbatim/bound bodies (porter + unicode61)
            CREATE VIRTUAL TABLE IF NOT EXISTS encounters_fts USING fts5(
                text,
                content='encounter_bodies',
                content_rowid='seq',
                tokenize='porter unicode61'
            );

            -- 5. Multi-shelf filing (an encounter can sit on 1-3 shelves simultaneously)
            CREATE TABLE IF NOT EXISTS encounter_shelves (
                seq INTEGER NOT NULL REFERENCES encounters(seq) ON DELETE CASCADE,
                shelf_path TEXT NOT NULL REFERENCES shelves(path) ON DELETE CASCADE,
                confidence REAL NOT NULL DEFAULT 1.0,
                PRIMARY KEY (seq, shelf_path)
            );
            CREATE INDEX IF NOT EXISTS idx_es_shelf ON encounter_shelves(shelf_path, seq DESC);

            -- 6. Sub-Turn Atomic Facets (bi-temporal validity per atomic clause!)
            CREATE TABLE IF NOT EXISTS encounter_facets (
                facet_id TEXT PRIMARY KEY,
                seq INTEGER NOT NULL REFERENCES encounters(seq) ON DELETE CASCADE,
                clause_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                shelf_path TEXT NOT NULL,
                valid_from TEXT NOT NULL,
                valid_until TEXT,
                superseded_by TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_ef_seq ON encounter_facets(seq, clause_index);
            CREATE INDEX IF NOT EXISTS idx_ef_shelf ON encounter_facets(shelf_path, valid_until);
            -- Partial index over active facets only, ordered for the offline contradiction
            -- probe: the newest active facets come back with a bounded LIMIT and no sort.
            CREATE INDEX IF NOT EXISTS idx_ef_active_order
                ON encounter_facets(seq DESC, clause_index ASC) WHERE valid_until IS NULL;

            -- 7. Working-Memory Active Session Frames (tracks open offers/questions/proposals)
            CREATE TABLE IF NOT EXISTS session_frames (
                session_id TEXT PRIMARY KEY,
                proposal_encounter_id TEXT NOT NULL,
                role TEXT NOT NULL,
                speaker TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            -- 8. Entity & Identifier Inverted Index
            CREATE TABLE IF NOT EXISTS encounter_entities (
                entity TEXT NOT NULL,
                seq INTEGER NOT NULL REFERENCES encounters(seq) ON DELETE CASCADE,
                PRIMARY KEY (entity, seq)
            );
            CREATE INDEX IF NOT EXISTS idx_ee_seq ON encounter_entities(seq);

            -- 9. Trigram Index (backup durable typo/ID recognition)
            CREATE TABLE IF NOT EXISTS encounter_trigrams (
                trigram TEXT NOT NULL,
                seq INTEGER NOT NULL REFERENCES encounters(seq) ON DELETE CASCADE,
                PRIMARY KEY (trigram, seq)
            );

            -- 10. Self-Updating Hebbian Synaptic Co-occurrence Graph
            CREATE TABLE IF NOT EXISTS synaptic_edges (
                term_a TEXT NOT NULL,
                term_b TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                last_seen TEXT NOT NULL,
                PRIMARY KEY (term_a, term_b)
            );
            CREATE INDEX IF NOT EXISTS idx_syn_a ON synaptic_edges(term_a, weight DESC);

            -- 11. Persistent Content-Addressed Jev Judgment Cache
            CREATE TABLE IF NOT EXISTS jev_cache (
                hash TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            -- 12. Causal / Entanglement Links
            CREATE TABLE IF NOT EXISTS causal_links (
                from_id TEXT NOT NULL,
                to_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (from_id, to_id, relation)
            );
            CREATE INDEX IF NOT EXISTS idx_cl_from ON causal_links(from_id);
            CREATE INDEX IF NOT EXISTS idx_cl_to ON causal_links(to_id);

            -- 13. Living Persona Anchor Config & Bounded State
            CREATE TABLE IF NOT EXISTS agent_personas (
                namespace TEXT PRIMARY KEY,
                config_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS personality_state (
                namespace TEXT PRIMARY KEY,
                state_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            -- 14. Prospective / Anticipatory Intentions
            CREATE TABLE IF NOT EXISTS prospective_intentions (
                id TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                source_encounter_id TEXT,
                title TEXT NOT NULL,
                trigger_terms_json TEXT NOT NULL,
                due_at TEXT,
                urgency TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                trigger_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_pi_ns_status ON prospective_intentions(namespace, status);
            CREATE INDEX IF NOT EXISTS idx_pi_source ON prospective_intentions(source_encounter_id);

            -- 15. Rich Multimodal / Workspace Attachments
            CREATE TABLE IF NOT EXISTS encounter_attachments (
                seq INTEGER NOT NULL REFERENCES encounters(seq) ON DELETE CASCADE,
                idx INTEGER NOT NULL,
                uri TEXT NOT NULL,
                kind TEXT NOT NULL,
                summary TEXT NOT NULL,
                PRIMARY KEY (seq, idx)
            );

            -- 16. Dense Embeddings (L2-normalized f32 blobs)
            CREATE TABLE IF NOT EXISTS encounter_embeddings (
                seq INTEGER PRIMARY KEY REFERENCES encounters(seq) ON DELETE CASCADE,
                model TEXT NOT NULL,
                dim INTEGER NOT NULL,
                vec BLOB NOT NULL,
                updated_at TEXT NOT NULL
            );

            -- 17. Cross-session consolidation bridges
            CREATE TABLE IF NOT EXISTS consolidated_links (
                namespace TEXT NOT NULL,
                from_seq INTEGER NOT NULL,
                to_seq INTEGER NOT NULL,
                weight REAL NOT NULL,
                reason TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (namespace, from_seq, to_seq)
            );
            CREATE INDEX IF NOT EXISTS idx_cl_ns ON consolidated_links(namespace);

            -- 18. Durable per-entity summary profiles
            CREATE TABLE IF NOT EXISTS entity_profiles (
                namespace TEXT NOT NULL,
                entity TEXT NOT NULL,
                mention_count INTEGER NOT NULL,
                facts_json TEXT NOT NULL,
                encounter_ids_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (namespace, entity)
            );

            -- 19. Write-refinery lifetime counters (duplicates, secrets, coref, chunks)
            CREATE TABLE IF NOT EXISTS ingress_metrics (
                key TEXT PRIMARY KEY,
                value INTEGER NOT NULL DEFAULT 0
            );

            -- 20. Sleep-Time Compute: cycle ledger, distilled lessons, and scheduling
            CREATE TABLE IF NOT EXISTS sleep_cycles (
                cycle_id TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                horizon TEXT NOT NULL,
                trigger TEXT NOT NULL,
                status TEXT NOT NULL,
                readiness TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT NOT NULL,
                encounters_evaluated INTEGER NOT NULL DEFAULT 0,
                exchanges_evaluated INTEGER NOT NULL DEFAULT 0,
                findings_count INTEGER NOT NULL DEFAULT 0,
                injections_quarantined INTEGER NOT NULL DEFAULT 0,
                secrets_redacted INTEGER NOT NULL DEFAULT 0,
                replayed_encounters INTEGER NOT NULL DEFAULT 0,
                passes_executed INTEGER NOT NULL DEFAULT 0,
                used_jev INTEGER NOT NULL DEFAULT 0,
                used_llm INTEGER NOT NULL DEFAULT 0,
                llm_cost_usd REAL NOT NULL DEFAULT 0,
                before_state_json TEXT NOT NULL,
                after_state_json TEXT NOT NULL,
                created_card_ids_json TEXT NOT NULL,
                deltas_json TEXT NOT NULL,
                lessons_json TEXT NOT NULL,
                daily_digest TEXT,
                weekly_digest TEXT,
                digest_encounter_id TEXT,
                rejected_count INTEGER NOT NULL DEFAULT 0,
                oscillation_dampened INTEGER NOT NULL DEFAULT 0,
                rolled_back INTEGER NOT NULL DEFAULT 0,
                elapsed_ms REAL NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_sc_ns_finished
                ON sleep_cycles(namespace, finished_at DESC);

            CREATE TABLE IF NOT EXISTS sleep_lessons (
                id TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                cycle_id TEXT NOT NULL,
                when_condition TEXT NOT NULL,
                lesson_text TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0,
                evidence_ids_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                alpha REAL NOT NULL DEFAULT 2.0,
                beta REAL NOT NULL DEFAULT 1.0,
                stage TEXT NOT NULL DEFAULT 'active',
                validations INTEGER NOT NULL DEFAULT 0,
                contradictions INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_sl_ns_active
                ON sleep_lessons(namespace, active);
            CREATE INDEX IF NOT EXISTS idx_sl_cycle
                ON sleep_lessons(cycle_id);

            CREATE TABLE IF NOT EXISTS sleep_insights (
                id TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                cycle_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                confidence REAL NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                date_anchor TEXT,
                evidence_ids_json TEXT NOT NULL,
                shelves_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1
            );
            CREATE INDEX IF NOT EXISTS idx_si_ns_active
                ON sleep_insights(namespace, active, created_at DESC);

            CREATE TABLE IF NOT EXISTS sleep_briefings (
                namespace TEXT PRIMARY KEY,
                cycle_id TEXT NOT NULL,
                briefing_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sleep_schedules (
                namespace TEXT PRIMARY KEY,
                config_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            ",
        )?;

        // Safe forward migration for databases created with v0.1/v2 schema
        let _ = self
            .conn
            .execute("ALTER TABLE encounters ADD COLUMN parent_encounter_id TEXT", []);
        let _ = self
            .conn
            .execute("ALTER TABLE encounters ADD COLUMN bound_context TEXT", []);
        let _ = self.conn.execute(
            "ALTER TABLE encounters ADD COLUMN namespace TEXT NOT NULL DEFAULT 'default'",
            [],
        );
        let _ = self.conn.execute(
            "ALTER TABLE encounters ADD COLUMN perspective TEXT NOT NULL DEFAULT 'user'",
            [],
        );
        // A pre-v5 database may carry a legacy unique index on `idempotency_key`
        // alone. Drop it before the new `(namespace, idempotency_key)` index is
        // created, otherwise the CREATE below fails on multi-tenant rows.
        let _ = self
            .conn
            .execute("DROP INDEX IF EXISTS idx_enc_idemp_key", []);
        let _ = self
            .conn
            .execute("ALTER TABLE encounters ADD COLUMN idempotency_key TEXT", []);
        let _ = self
            .conn
            .execute("ALTER TABLE encounters ADD COLUMN content_hash TEXT", []);
        let _ = self.conn.execute(
            "ALTER TABLE encounters ADD COLUMN mention_count INTEGER NOT NULL DEFAULT 1",
            [],
        );
        let _ = self
            .conn
            .execute("ALTER TABLE encounters ADD COLUMN resolved_context TEXT", []);
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_enc_ns ON encounters(namespace, deleted, valid_until)",
            [],
        )?;
        // Serves the offline contradiction probe: it drives from `encounters` by
        // (namespace, perspective, speaker) and then probes active facets per seq.
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_enc_ns_persp_speaker
             ON encounters(namespace, perspective, speaker COLLATE NOCASE, seq DESC)",
            [],
        )?;
        self.conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_enc_idemp
             ON encounters(namespace, idempotency_key)
             WHERE idempotency_key IS NOT NULL AND deleted = 0",
            [],
        )?;
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_enc_content_hash
             ON encounters(namespace, content_hash)
             WHERE content_hash IS NOT NULL AND deleted = 0",
            [],
        )?;
        // Safe forward migrations for the Bayesian policy ledger columns.
        let _ = self.conn.execute(
            "ALTER TABLE sleep_lessons ADD COLUMN alpha REAL NOT NULL DEFAULT 2.0",
            [],
        );
        let _ = self.conn.execute(
            "ALTER TABLE sleep_lessons ADD COLUMN beta REAL NOT NULL DEFAULT 1.0",
            [],
        );
        let _ = self.conn.execute(
            "ALTER TABLE sleep_lessons ADD COLUMN stage TEXT NOT NULL DEFAULT 'active'",
            [],
        );
        let _ = self.conn.execute(
            "ALTER TABLE sleep_lessons ADD COLUMN validations INTEGER NOT NULL DEFAULT 0",
            [],
        );
        let _ = self.conn.execute(
            "ALTER TABLE sleep_lessons ADD COLUMN contradictions INTEGER NOT NULL DEFAULT 0",
            [],
        );
        Ok(())
    }

    fn seed_default_library(&self) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        for (v_slug, v_title, v_desc, shelves) in DEFAULT_VAULTS {
            tx.execute(
                "INSERT OR IGNORE INTO vaults (slug, title, description) VALUES (?1, ?2, ?3)",
                params![v_slug, v_title, v_desc],
            )?;
            for (s_slug, s_desc) in *shelves {
                let path = format!("{v_slug}/{s_slug}");
                tx.execute(
                    "INSERT OR IGNORE INTO shelves (path, vault_slug, slug, description) VALUES (?1, ?2, ?3, ?4)",
                    params![path, v_slug, s_slug, s_desc],
                )?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Hydrate the pure-RAM `CortexIndex`, `PprGraph`, and `ImmediateBuffer` from durable SQLite on open.
    fn hydrate_cortex(&self) -> Result<()> {
        let mut stmt = self.conn.prepare(
            "SELECT e.seq, e.id, e.session_id, e.namespace, e.perspective, e.speaker,
                    COALESCE(e.bound_context, b.text), e.tier, e.salience, e.recorded_at,
                    e.valid_until, e.access_count, e.last_accessed_at, e.bound_context,
                    e.content_hash, e.resolved_context
             FROM encounters e
             JOIN encounter_bodies b ON b.seq = e.seq
             WHERE e.deleted = 0 AND (e.tier != 'noise' OR e.bound_context IS NOT NULL)
             ORDER BY e.seq ASC",
        )?;
        let rows: Vec<(
            i64,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            f64,
            String,
            Option<String>,
            i64,
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        )> = stmt
            .query_map([], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                    r.get(7)?,
                    r.get(8)?,
                    r.get(9)?,
                    r.get(10)?,
                    r.get(11)?,
                    r.get(12)?,
                    r.get(13)?,
                    r.get(14)?,
                    r.get(15)?,
                ))
            })?
            .collect::<std::result::Result<_, _>>()?;

        let mut shelf_stmt = self.conn.prepare(
            "SELECT shelf_path FROM encounter_shelves WHERE seq = ?1 ORDER BY confidence DESC",
        )?;
        let mut active_facet_stmt = self.conn.prepare(
            "SELECT text FROM encounter_facets WHERE seq = ?1 AND valid_until IS NULL ORDER BY clause_index",
        )?;
        let mut all_facet_count_stmt = self
            .conn
            .prepare("SELECT COUNT(*) FROM encounter_facets WHERE seq = ?1")?;
        let mut att_stmt = self.conn.prepare(
            "SELECT uri, kind, summary FROM encounter_attachments WHERE seq = ?1 ORDER BY idx ASC",
        )?;

        let mut cortex = self.cortex.borrow_mut();
        let mut immediate = self.immediate.borrow_mut();
        for (
            seq,
            id,
            session_id,
            namespace,
            perspective_s,
            speaker,
            base_text,
            tier_s,
            salience,
            recorded_at,
            valid_until,
            access_count,
            last_accessed_at,
            bound_context,
            content_hash,
            resolved_context,
        ) in rows
        {
            let tier = MemoryTier::from_str(&tier_s);
            let perspective = MemoryPerspective::from_str(&perspective_s);
            let shelves: Vec<String> = shelf_stmt
                .query_map(params![seq], |r| r.get(0))?
                .collect::<std::result::Result<_, _>>()?;

            let total_facets: i64 =
                all_facet_count_stmt.query_row(params![seq], |r| r.get(0))?;
            let active_facets: Vec<String> = if total_facets > 0 {
                active_facet_stmt
                    .query_map(params![seq], |r| r.get(0))?
                    .collect::<std::result::Result<_, _>>()?
            } else {
                Vec::new()
            };

            let attachments: Vec<AttachmentRef> = att_stmt
                .query_map(params![seq], |r| {
                    Ok(AttachmentRef {
                        uri: r.get(0)?,
                        kind: r.get(1)?,
                        summary: r.get(2)?,
                    })
                })?
                .collect::<std::result::Result<_, _>>()?;

            let core_text = if total_facets > 0
                && !active_facets.is_empty()
                && active_facets.len() < total_facets as usize
            {
                active_facets.join("; ")
            } else {
                base_text
            };
            let indexed_text =
                compose_searchable_text_full(&core_text, resolved_context.as_deref(), &attachments);

            let terms = extract_terms(&indexed_text);
            if valid_until.is_none() && (tier != MemoryTier::Noise || bound_context.is_some()) {
                immediate.push(ImmediateEntry {
                    seq,
                    encounter_id: id.clone(),
                    namespace: namespace.clone(),
                    session_id: session_id.clone(),
                    perspective: perspective.as_str().to_string(),
                    speaker: speaker.clone(),
                    text: indexed_text.clone(),
                    tier,
                    recorded_epoch: parse_epoch_secs(&recorded_at),
                    recorded_at: recorded_at.clone(),
                    terms: terms.clone(),
                });
            }

            if tier != MemoryTier::Noise {
                let entities = extract_entities(&indexed_text);
                let trigrams: Vec<String> = extract_trigrams(&indexed_text).into_iter().take(64).collect();
                let simhash = simhash_64(&terms);

                cortex.upsert_doc(CortexDoc {
                    seq,
                    encounter_id: id,
                    session_id,
                    namespace,
                    perspective,
                    speaker,
                    content_hash,
                    text: indexed_text,
                    tier,
                    salience,
                    recorded_at,
                    valid_until: valid_until.clone(),
                    access_count,
                    last_accessed_at,
                    shelves,
                    entities,
                    terms,
                    trigrams,
                    simhash,
                    active: valid_until.is_none(),
                });
            }
        }

        // Hydrate Hebbian synaptic edges
        let mut syn_stmt = self.conn.prepare(
            "SELECT term_a, term_b, weight FROM synaptic_edges ORDER BY weight DESC LIMIT 20000",
        )?;
        let edges: Vec<(String, String, f32)> = syn_stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get::<_, f64>(2)? as f32)))?
            .collect::<std::result::Result<_, _>>()?;
        if !edges.is_empty() {
            cortex.add_synapses(&edges);
        }

        // Hydrate causal / entanglement edges into PprGraph
        let mut causal_stmt = self.conn.prepare(
            "SELECT e1.seq, e2.seq
             FROM causal_links cl
             JOIN encounters e1 ON e1.id = cl.from_id
             JOIN encounters e2 ON e2.id = cl.to_id
             WHERE e1.deleted = 0 AND e2.deleted = 0",
        )?;
        let causal_edges: Vec<(i64, i64)> = causal_stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<_, _>>()?;
        for (sa, sb) in causal_edges {
            cortex.add_causal_edge(sa, sb);
        }

        // Hydrate dense embeddings into the in-memory vector index.
        let mut emb_stmt = self.conn.prepare(
            "SELECT seq, vec FROM encounter_embeddings",
        )?;
        let emb_rows: Vec<(i64, Vec<u8>)> = emb_stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<_, _>>()?;
        for (seq, bytes) in emb_rows {
            let vec = decode_f32_le(&bytes);
            if !vec.is_empty() {
                cortex.set_embedding(seq, vec);
            }
        }

        // Hydrate consolidation bridges into per-namespace PPR graphs.
        let mut link_stmt = self.conn.prepare(
            "SELECT from_seq, to_seq, weight FROM consolidated_links",
        )?;
        let link_rows: Vec<(i64, i64, f64)> = link_stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<std::result::Result<_, _>>()?;
        for (from_seq, to_seq, weight) in link_rows {
            cortex.add_consolidated_edge(from_seq, to_seq, weight);
        }

        // Hydrate active prospective intentions
        let mut pi_stmt = self.conn.prepare(
            "SELECT id, namespace, source_encounter_id, title, trigger_terms_json, due_at, urgency, status, created_at, trigger_count
             FROM prospective_intentions
             WHERE status = 'active'",
        )?;
        let pi_rows: Vec<ProspectiveIntention> = pi_stmt
            .query_map([], |r| {
                let terms_json: String = r.get(4)?;
                let due_at: Option<String> = r.get(5)?;
                let urgency_s: String = r.get(6)?;
                let status_s: String = r.get(7)?;
                let trigger_count: i64 = r.get(9)?;
                let trigger_terms: Vec<String> =
                    serde_json::from_str(&terms_json).unwrap_or_default();
                let due_epoch = due_at
                    .as_deref()
                    .and_then(|iso| DateTime::parse_from_rfc3339(iso.trim()).ok())
                    .map(|dt| dt.timestamp());
                Ok(ProspectiveIntention {
                    id: r.get(0)?,
                    namespace: r.get(1)?,
                    source_encounter_id: r.get(2)?,
                    title: r.get(3)?,
                    trigger_terms,
                    due_at,
                    due_epoch,
                    urgency: IntentionUrgency::from_str(&urgency_s),
                    status: IntentionStatus::from_str(&status_s),
                    created_at: r.get(8)?,
                    trigger_count: trigger_count.max(0) as u64,
                })
            })?
            .collect::<std::result::Result<_, _>>()?;
        let mut prospective = self.prospective.borrow_mut();
        for item in pi_rows {
            prospective.upsert(item);
        }
        Ok(())
    }

    pub fn create_vault(&self, slug: &str, title: &str, description: &str) -> Result<()> {
        let clean = slug.trim().to_lowercase();
        if clean.is_empty() || clean.contains('/') {
            return Err(MemoryError::Invalid(
                "vault slug must be non-empty without '/'".into(),
            ));
        }
        self.conn.execute(
            "INSERT INTO vaults (slug, title, description) VALUES (?1, ?2, ?3)
             ON CONFLICT(slug) DO UPDATE SET title=excluded.title, description=excluded.description",
            params![clean, title, description],
        )?;
        Ok(())
    }

    pub fn create_shelf(&self, vault_slug: &str, slug: &str, description: &str) -> Result<String> {
        let v = vault_slug.trim().to_lowercase();
        let s = slug.trim().to_lowercase();
        if v.is_empty() || s.is_empty() || s.contains('/') {
            return Err(MemoryError::Invalid("invalid vault or shelf slug".into()));
        }
        let path = format!("{v}/{s}");
        self.conn.execute(
            "INSERT INTO shelves (path, vault_slug, slug, description) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(path) DO UPDATE SET description=excluded.description",
            params![path, v, s, description],
        )?;
        Ok(path)
    }

    pub fn list_vaults(&self) -> Result<Vec<Vault>> {
        let mut v_stmt = self
            .conn
            .prepare("SELECT slug, title, description FROM vaults ORDER BY slug")?;
        let vaults_raw: Vec<(String, String, String)> = v_stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<std::result::Result<_, _>>()?;

        let mut s_stmt = self.conn.prepare(
            "SELECT path, vault_slug, slug, description, item_count FROM shelves WHERE vault_slug = ?1 ORDER BY slug",
        )?;

        let mut out = Vec::with_capacity(vaults_raw.len());
        for (slug, title, description) in vaults_raw {
            let shelves = s_stmt
                .query_map(params![&slug], |r| {
                    Ok(Shelf {
                        path: r.get(0)?,
                        vault_slug: r.get(1)?,
                        slug: r.get(2)?,
                        description: r.get(3)?,
                        item_count: r.get::<_, i64>(4)? as usize,
                    })
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            out.push(Vault {
                slug,
                title,
                description,
                shelves,
            });
        }
        Ok(out)
    }

    /// Build the compact **Living Library Catalog** sent to Jev:
    /// Only populated shelves (plus live top entities & active facet hints) so Jev knows *exactly* what is on each shelf!
    pub fn living_catalog(&self, only_populated: bool) -> Result<Vec<ShelfCatalogEntry>> {
        self.living_catalog_ns(None, only_populated)
    }

    pub fn living_catalog_ns(
        &self,
        namespace: Option<&str>,
        only_populated: bool,
    ) -> Result<Vec<ShelfCatalogEntry>> {
        let rows: Vec<(String, String, String, usize, Option<String>)> = if let Some(ns) = namespace
        {
            let sql = if only_populated {
                "SELECT s.path, s.vault_slug, s.description, COUNT(DISTINCT e.seq) AS cnt, s.latest_hint
                 FROM shelves s
                 JOIN encounter_shelves es ON es.shelf_path = s.path
                 JOIN encounters e ON e.seq = es.seq
                 WHERE e.deleted = 0 AND e.tier != 'noise' AND e.namespace = ?1
                 GROUP BY s.path
                 HAVING cnt > 0
                 ORDER BY cnt DESC, s.path"
            } else {
                "SELECT s.path, s.vault_slug, s.description,
                        (SELECT COUNT(DISTINCT e.seq)
                         FROM encounter_shelves es
                         JOIN encounters e ON e.seq = es.seq
                         WHERE es.shelf_path = s.path AND e.deleted = 0 AND e.tier != 'noise' AND e.namespace = ?1) AS cnt,
                        s.latest_hint
                 FROM shelves s
                 ORDER BY s.path"
            };
            let mut stmt = self.conn.prepare(sql)?;
            let mapped = stmt
                .query_map(params![ns], |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get::<_, i64>(3)? as usize,
                        r.get(4)?,
                    ))
                })?
                .collect::<std::result::Result<_, _>>()?;
            mapped
        } else {
            let sql = if only_populated {
                "SELECT path, vault_slug, description, item_count, latest_hint FROM shelves WHERE item_count > 0 ORDER BY item_count DESC, path"
            } else {
                "SELECT path, vault_slug, description, item_count, latest_hint FROM shelves ORDER BY path"
            };
            let mut stmt = self.conn.prepare(sql)?;
            let mapped = stmt
                .query_map([], |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get::<_, i64>(3)? as usize,
                        r.get(4)?,
                    ))
                })?
                .collect::<std::result::Result<_, _>>()?;
            mapped
        };

        let (ent_sql, facet_sql) = if namespace.is_some() {
            (
                "SELECT ee.entity, COUNT(*) AS cnt
                 FROM encounter_entities ee
                 JOIN encounter_shelves es ON es.seq = ee.seq
                 JOIN encounters e ON e.seq = ee.seq
                 WHERE es.shelf_path = ?1 AND e.deleted = 0 AND e.valid_until IS NULL AND e.namespace = ?2
                 GROUP BY ee.entity
                 ORDER BY cnt DESC, ee.entity ASC
                 LIMIT 6",
                "SELECT f.text
                 FROM encounter_facets f
                 JOIN encounter_shelves es ON es.seq = f.seq
                 JOIN encounters e ON e.seq = f.seq
                 WHERE es.shelf_path = ?1 AND e.deleted = 0 AND f.valid_until IS NULL AND e.namespace = ?2
                 ORDER BY f.seq DESC, f.clause_index DESC
                 LIMIT 3",
            )
        } else {
            (
                "SELECT ee.entity, COUNT(*) AS cnt
                 FROM encounter_entities ee
                 JOIN encounter_shelves es ON es.seq = ee.seq
                 JOIN encounters e ON e.seq = ee.seq
                 WHERE es.shelf_path = ?1 AND e.deleted = 0 AND e.valid_until IS NULL
                 GROUP BY ee.entity
                 ORDER BY cnt DESC, ee.entity ASC
                 LIMIT 6",
                "SELECT f.text
                 FROM encounter_facets f
                 JOIN encounter_shelves es ON es.seq = f.seq
                 JOIN encounters e ON e.seq = f.seq
                 WHERE es.shelf_path = ?1 AND e.deleted = 0 AND f.valid_until IS NULL
                 ORDER BY f.seq DESC, f.clause_index DESC
                 LIMIT 3",
            )
        };
        let mut ent_stmt = self.conn.prepare(ent_sql)?;
        let mut active_facet_hint_stmt = self.conn.prepare(facet_sql)?;

        let mut out = Vec::with_capacity(rows.len());
        for (path, vault_slug, description, item_count, latest_hint) in rows {
            let mut top_entities = if item_count > 0 {
                if let Some(ns) = namespace {
                    ent_stmt
                        .query_map(params![&path, ns], |r| r.get::<_, String>(0))?
                        .collect::<std::result::Result<Vec<_>, _>>()?
                } else {
                    ent_stmt
                        .query_map(params![&path], |r| r.get::<_, String>(0))?
                        .collect::<std::result::Result<Vec<_>, _>>()?
                }
            } else {
                Vec::new()
            };

            let effective_hint = if item_count > 0 {
                let active_snippets: Vec<String> = if let Some(ns) = namespace {
                    active_facet_hint_stmt
                        .query_map(params![&path, ns], |r| r.get::<_, String>(0))?
                        .collect::<std::result::Result<Vec<_>, _>>()?
                } else {
                    active_facet_hint_stmt
                        .query_map(params![&path], |r| r.get::<_, String>(0))?
                        .collect::<std::result::Result<Vec<_>, _>>()?
                };
                // Also surface salient keywords from active facets if entity index is sparse
                if top_entities.len() < 4 {
                    for snip in &active_snippets {
                        for term in extract_terms(snip).into_iter().take(4) {
                            if !top_entities.contains(&term) && top_entities.len() < 6 {
                                top_entities.push(term);
                            }
                        }
                    }
                }
                if !active_snippets.is_empty() {
                    let joined = active_snippets.join(" | ");
                    Some(joined.chars().take(180).collect())
                } else if namespace.is_some() {
                    None
                } else {
                    latest_hint
                }
            } else {
                latest_hint
            };

            out.push(ShelfCatalogEntry {
                path,
                vault_slug,
                description,
                item_count,
                top_entities,
                latest_hint: effective_hint,
            });
        }
        Ok(out)
    }

    /// Fast O(1) shelf list (`path`, `description`) for ingest routing — avoids aggregate scans on every write!
    pub fn list_shelf_descriptions(&self) -> Result<Vec<(String, String)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT path, description FROM shelves ORDER BY path")?;
        let rows: Vec<(String, String)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    pub fn shelf_exists(&self, path: &str) -> Result<bool> {
        let found: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM shelves WHERE path = ?1",
                params![path],
                |r| r.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    // --- Working Memory Active Session Frames ---

    fn frame_key(namespace: &str, session_id: &str) -> String {
        let ns = namespace.trim();
        if ns.is_empty() || ns == "default" {
            session_id.to_string()
        } else {
            format!("{ns}::{session_id}")
        }
    }

    pub fn get_open_frame(&self, session_id: &str) -> Result<Option<OpenFrame>> {
        self.get_open_frame_ns("default", session_id)
    }

    pub fn get_open_frame_ns(&self, namespace: &str, session_id: &str) -> Result<Option<OpenFrame>> {
        let key = Self::frame_key(namespace, session_id);
        self.conn
            .query_row(
                "SELECT proposal_encounter_id, role, speaker, text, created_at
                 FROM session_frames WHERE session_id = ?1",
                params![key],
                |r| {
                    Ok(OpenFrame {
                        proposal_encounter_id: r.get(0)?,
                        role: r.get(1)?,
                        speaker: r.get(2)?,
                        text: r.get(3)?,
                        created_at: r.get(4)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn set_open_frame(&self, session_id: &str, frame: &OpenFrame) -> Result<()> {
        self.set_open_frame_ns("default", session_id, frame)
    }

    pub fn set_open_frame_ns(
        &self,
        namespace: &str,
        session_id: &str,
        frame: &OpenFrame,
    ) -> Result<()> {
        let key = Self::frame_key(namespace, session_id);
        self.conn.execute(
            "INSERT INTO session_frames (session_id, proposal_encounter_id, role, speaker, text, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(session_id) DO UPDATE SET
               proposal_encounter_id = excluded.proposal_encounter_id,
               role = excluded.role,
               speaker = excluded.speaker,
               text = excluded.text,
               created_at = excluded.created_at",
            params![
                key,
                frame.proposal_encounter_id,
                frame.role,
                frame.speaker,
                frame.text,
                frame.created_at,
            ],
        )?;
        Ok(())
    }

    pub fn clear_open_frame(&self, session_id: &str) -> Result<()> {
        self.clear_open_frame_ns("default", session_id)
    }

    pub fn clear_open_frame_ns(&self, namespace: &str, session_id: &str) -> Result<()> {
        let key = Self::frame_key(namespace, session_id);
        self.conn.execute(
            "DELETE FROM session_frames WHERE session_id = ?1",
            params![key],
        )?;
        Ok(())
    }

    /// Fetch the last N turns from a session so Jev has conversational context for predictive gating.
    pub fn recent_session_turns(
        &self,
        session_id: &str,
        limit: usize,
    ) -> Result<Vec<(String, String, String)>> {
        self.recent_session_turns_ns("default", session_id, limit)
    }

    pub fn recent_session_turns_ns(
        &self,
        namespace: &str,
        session_id: &str,
        limit: usize,
    ) -> Result<Vec<(String, String, String)>> {
        let ns = if namespace.trim().is_empty() {
            "default"
        } else {
            namespace.trim()
        };
        let mut stmt = self.conn.prepare(
            "SELECT e.role, e.speaker, COALESCE(e.bound_context, b.text)
             FROM encounters e
             JOIN encounter_bodies b ON b.seq = e.seq
             WHERE e.session_id = ?1 AND e.namespace = ?2 AND e.deleted = 0
             ORDER BY e.seq DESC
             LIMIT ?3",
        )?;
        let mut rows: Vec<(String, String, String)> = stmt
            .query_map(params![session_id, ns, limit as i64], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?
            .collect::<std::result::Result<_, _>>()?;
        rows.reverse();
        Ok(rows)
    }

    /// Atomically insert an encounter into all planes (metadata, body, FTS5, shelves,
    /// sub-turn atomic facets, entities, trigrams, synaptic graph, AND in-memory `CortexIndex` + `ImmediateBuffer`).
    /// Returns `(seq, facets_created)`.
    pub fn insert_encounter(
        &self,
        enc: &Encounter,
        shelf_confidences: &[(String, f64)],
    ) -> Result<(i64, usize)> {
        let ns = normalize_ns(&enc.namespace);
        let base_searchable = enc.bound_context.as_deref().unwrap_or(&enc.text);
        let searchable_text =
            compose_searchable_text_full(base_searchable, enc.resolved_context.as_deref(), &enc.attachments);
        let primary_shelf = shelf_confidences
            .first()
            .map(|(p, _)| p.as_str())
            .unwrap_or("episodes/passing");

        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO encounters (
                id, session_id, namespace, role, speaker, perspective, recorded_at, tier, kind, salience,
                valid_from, valid_until, superseded_by, parent_encounter_id, bound_context,
                idempotency_key, content_hash, mention_count, resolved_context
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)",
            params![
                enc.id,
                enc.session_id,
                ns,
                enc.role,
                enc.speaker,
                enc.perspective.as_str(),
                enc.recorded_at,
                enc.tier.as_str(),
                enc.kind.as_str(),
                enc.salience,
                enc.valid_from,
                enc.valid_until,
                enc.superseded_by,
                enc.parent_encounter_id,
                enc.bound_context,
                enc.idempotency_key,
                enc.content_hash,
                enc.mention_count.max(1) as i64,
                enc.resolved_context,
            ],
        )?;
        let seq = tx.last_insert_rowid();

        tx.execute(
            "INSERT INTO encounter_bodies (seq, text) VALUES (?1, ?2)",
            params![seq, enc.text],
        )?;

        for (idx, att) in enc.attachments.iter().enumerate() {
            tx.execute(
                "INSERT INTO encounter_attachments (seq, idx, uri, kind, summary)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![seq, idx as i64, att.uri, att.kind, att.summary],
            )?;
        }

        let mut parent_seq_opt: Option<i64> = None;
        if let Some(ref pid) = enc.parent_encounter_id {
            let rel = if enc.bound_context.is_some() {
                CausalRelation::TriggeredBy
            } else {
                CausalRelation::Follows
            };
            tx.execute(
                "INSERT OR IGNORE INTO causal_links (from_id, to_id, relation, created_at) VALUES (?1, ?2, ?3, ?4)",
                params![enc.id, pid, rel.as_str(), enc.recorded_at],
            )?;
            parent_seq_opt = tx
                .query_row(
                    "SELECT seq FROM encounters WHERE id = ?1 AND deleted = 0",
                    params![pid],
                    |r| r.get(0),
                )
                .optional()?;
        }

        let mut facets_created = 0usize;
        let mut cortex_doc_opt: Option<CortexDoc> = None;
        let mut new_synapses: Vec<(String, String, f32)> = Vec::new();

        if enc.tier != MemoryTier::Noise {
            tx.execute(
                "INSERT INTO encounters_fts (rowid, text) VALUES (?1, ?2)",
                params![seq, searchable_text],
            )?;

            let snippet: String = searchable_text.chars().take(120).collect();
            {
                // Prepared once instead of re-parsing the SQL per shelf.
                let mut ins_shelf = tx.prepare_cached(
                    "INSERT OR IGNORE INTO encounter_shelves (seq, shelf_path, confidence) VALUES (?1, ?2, ?3)",
                )?;
                let mut bump_shelf = tx.prepare_cached(
                    "UPDATE shelves SET item_count = item_count + 1, latest_hint = ?1 WHERE path = ?2",
                )?;
                for (shelf_path, conf) in shelf_confidences {
                    ins_shelf.execute(params![seq, shelf_path, conf])?;
                    bump_shelf.execute(params![snippet, shelf_path])?;
                }
            }

            // Sub-turn atomic facet decomposition (< 0.05 ms, $0)
            let facet_source = if base_searchable.trim().is_empty() {
                searchable_text.as_str()
            } else {
                base_searchable
            };
            let split_facets = split_atomic_facets(facet_source);
            facets_created = split_facets.len();
            {
                let mut ins_facet = tx.prepare_cached(
                    "INSERT INTO encounter_facets (facet_id, seq, clause_index, text, shelf_path, valid_from, valid_until, superseded_by)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, NULL)",
                )?;
                for sf in &split_facets {
                    ins_facet.execute(params![
                        Uuid::new_v4().to_string(),
                        seq,
                        sf.clause_index as i64,
                        sf.text,
                        primary_shelf,
                        enc.valid_from,
                    ])?;
                }
            }

            let mut entities = if enc.entities.is_empty() {
                extract_entities(&searchable_text)
            } else {
                enc.entities.clone()
            };
            if enc.bound_context.is_some() || !enc.attachments.is_empty() {
                for e in extract_entities(&searchable_text) {
                    if !entities.contains(&e) {
                        entities.push(e);
                    }
                }
            }
            {
                let mut ins_entity = tx.prepare_cached(
                    "INSERT OR IGNORE INTO encounter_entities (entity, seq) VALUES (?1, ?2)",
                )?;
                for ent in &entities {
                    ins_entity.execute(params![ent, seq])?;
                }
            }

            let trigrams: Vec<String> = extract_trigrams(&searchable_text)
                .into_iter()
                .take(48)
                .collect();

            let terms = extract_terms(&searchable_text);

            // Update Hebbian synaptic co-occurrence graph across top salient terms + entities
            // Capped at top 5 salient terms (max 20 directed edges/turn) for O(1) high-throughput ingest
            let mut graph_terms: Vec<String> = entities.clone();
            for t in terms.iter().take(5) {
                if !graph_terms.contains(t) {
                    graph_terms.push(t.clone());
                }
            }
            graph_terms.truncate(5);
            if graph_terms.len() >= 2 {
                let mut upsert_edge = tx.prepare_cached(
                    "INSERT INTO synaptic_edges (term_a, term_b, weight, last_seen)
                     VALUES (?1, ?2, 1.0, ?3)
                     ON CONFLICT(term_a, term_b) DO UPDATE SET
                       weight = weight + 1.0,
                       last_seen = excluded.last_seen",
                )?;
                for i in 0..graph_terms.len() {
                    for j in (i + 1)..graph_terms.len() {
                        let a = &graph_terms[i];
                        let b = &graph_terms[j];
                        for (x, y) in [(a, b), (b, a)] {
                            upsert_edge.execute(params![x, y, enc.recorded_at])?;
                            new_synapses.push((x.clone(), y.clone(), 1.0));
                        }
                    }
                }
            }

            let simhash = simhash_64(&terms);
            cortex_doc_opt = Some(CortexDoc {
                seq,
                encounter_id: enc.id.clone(),
                session_id: enc.session_id.clone(),
                namespace: ns.to_string(),
                perspective: enc.perspective,
                speaker: enc.speaker.clone(),
                content_hash: enc.content_hash.clone(),
                text: searchable_text.clone(),
                tier: enc.tier,
                salience: enc.salience,
                recorded_at: enc.recorded_at.clone(),
                valid_until: enc.valid_until.clone(),
                access_count: 0,
                last_accessed_at: None,
                shelves: shelf_confidences.iter().map(|(p, _)| p.clone()).collect(),
                entities,
                terms,
                trigrams,
                simhash,
                active: true,
            });
        }

        // Persist a dense embedding when one was supplied for a non-noise turn.
        let mut pending_embedding: Option<Vec<f32>> = None;
        if let Some(ref raw_emb) = enc.embedding {
            if enc.tier != MemoryTier::Noise {
                let norm = l2_normalize(raw_emb);
                if !norm.is_empty() {
                    tx.execute(
                        "INSERT INTO encounter_embeddings (seq, model, dim, vec, updated_at)
                         VALUES (?1, ?2, ?3, ?4, ?5)
                         ON CONFLICT(seq) DO UPDATE SET model=excluded.model, dim=excluded.dim,
                           vec=excluded.vec, updated_at=excluded.updated_at",
                        params![
                            seq,
                            "external",
                            norm.len() as i64,
                            encode_f32_le(&norm),
                            enc.recorded_at,
                        ],
                    )?;
                    pending_embedding = Some(norm);
                }
            }
        }

        tx.commit()?;

        // Synchronously update pure-RAM CortexIndex + PPR causal edge
        if let Some(doc) = cortex_doc_opt {
            let mut cortex = self.cortex.borrow_mut();
            cortex.upsert_doc(doc);
            if !new_synapses.is_empty() {
                cortex.add_synapses(&new_synapses);
            }
            if let Some(pseq) = parent_seq_opt {
                cortex.add_causal_edge(pseq, seq);
            }
            if let Some(vec) = pending_embedding {
                cortex.set_embedding(seq, vec);
            }
        }

        // Push non-noise / confirmed encounters into Baddeley ImmediateBuffer
        if enc.tier != MemoryTier::Noise || enc.bound_context.is_some() {
            self.immediate.borrow_mut().push(ImmediateEntry {
                seq,
                encounter_id: enc.id.clone(),
                namespace: ns.to_string(),
                session_id: enc.session_id.clone(),
                perspective: enc.perspective.as_str().to_string(),
                speaker: enc.speaker.clone(),
                text: searchable_text.clone(),
                tier: enc.tier,
                recorded_epoch: parse_epoch_secs(&enc.recorded_at),
                recorded_at: enc.recorded_at.clone(),
                terms: extract_terms(&searchable_text),
            });
        }

        Ok((seq, facets_created))
    }

    pub fn record_causal_link(
        &self,
        from_id: &str,
        to_id: &str,
        relation: CausalRelation,
        at: &str,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO causal_links (from_id, to_id, relation, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![from_id, to_id, relation.as_str(), at],
        )?;
        let seq_a: Option<i64> = self
            .conn
            .query_row(
                "SELECT seq FROM encounters WHERE id = ?1 AND deleted = 0",
                params![from_id],
                |r| r.get(0),
            )
            .optional()?;
        let seq_b: Option<i64> = self
            .conn
            .query_row(
                "SELECT seq FROM encounters WHERE id = ?1 AND deleted = 0",
                params![to_id],
                |r| r.get(0),
            )
            .optional()?;
        if let (Some(sa), Some(sb)) = (seq_a, seq_b) {
            self.cortex.borrow_mut().add_causal_edge(sa, sb);
        }
        Ok(())
    }

    /// Replay guard: look up a prior write by its idempotency key.
    #[allow(clippy::type_complexity)]
    pub fn find_by_idempotency_key(
        &self,
        namespace: &str,
        key: &str,
    ) -> Result<
        Option<(
            String,
            MemoryTier,
            MemoryKind,
            f64,
            Vec<String>,
            usize,
            Option<String>,
            Option<String>,
        )>,
    > {
        let row: Option<(String, String, String, f64, String, i64, Option<String>, Option<String>)> =
            self.conn
                .query_row(
                    "SELECT e.id, e.tier, e.kind, e.salience, COALESCE(e.bound_context, b.text),
                            e.mention_count, e.resolved_context, e.parent_encounter_id
                     FROM encounters e
                     LEFT JOIN encounter_bodies b ON b.seq = e.seq
                     WHERE e.namespace = ?1 AND e.idempotency_key = ?2 AND e.deleted = 0
                     LIMIT 1",
                    params![normalize_ns(namespace), key],
                    |r| {
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            r.get(2)?,
                            r.get(3)?,
                            r.get(4)?,
                            r.get(5)?,
                            r.get(6)?,
                            r.get(7)?,
                        ))
                    },
                )
                .optional()?;
        let Some((id, tier, kind, salience, text, mentions, resolved, parent)) = row else {
            return Ok(None);
        };
        let shelves: Vec<String> = self
            .conn
            .prepare_cached(
                "SELECT shelf_path FROM encounter_shelves WHERE seq =
                    (SELECT seq FROM encounters WHERE id = ?1) ORDER BY confidence DESC",
            )?
            .query_map(params![id], |r| r.get(0))?
            .collect::<std::result::Result<_, _>>()?;
        Ok(Some((
            id,
            MemoryTier::from_str(&tier),
            MemoryKind::from_str(&kind),
            salience,
            if shelves.is_empty() {
                vec![text]
            } else {
                shelves
            },
            mentions.max(1) as usize,
            resolved,
            parent,
        )))
    }

    /// Reinforce an existing encounter after a restated memory.
    #[allow(clippy::type_complexity)]
    pub fn reinforce_encounter(
        &self,
        seq: i64,
        at: &str,
        extra_embedding: Option<&[f32]>,
    ) -> Result<(String, MemoryTier, MemoryKind, f64, Vec<String>, usize)> {
        let (id, tier_s, kind_s, salience, old_mentions, shelves): (
            String,
            String,
            String,
            f64,
            i64,
            Vec<String>,
        ) = {
            let (id, tier_s, kind_s, salience, mentions): (String, String, String, f64, i64) = self
                .conn
                .query_row(
                    "SELECT id, tier, kind, salience, mention_count FROM encounters WHERE seq = ?1",
                    params![seq],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                )?;
            let mut stmt = self.conn.prepare_cached(
                "SELECT shelf_path FROM encounter_shelves WHERE seq = ?1 ORDER BY confidence DESC",
            )?;
            let shelves: Vec<String> = stmt
                .query_map(params![seq], |r| r.get(0))?
                .collect::<std::result::Result<_, _>>()?;
            (id, tier_s, kind_s, salience, mentions, shelves)
        };

        let new_mentions = old_mentions.max(1) + 1;
        let new_tier = crate::dedup::reinforced_tier(MemoryTier::from_str(&tier_s), new_mentions as usize);
        let new_salience = crate::dedup::reinforced_salience(salience, new_mentions as usize);

        self.conn.execute(
            "UPDATE encounters
             SET mention_count = ?1, tier = ?2, salience = ?3, access_count = access_count + 1,
                 last_accessed_at = ?4
             WHERE seq = ?5",
            params![new_mentions, new_tier.as_str(), new_salience, at, seq],
        )?;

        self.cortex
            .borrow_mut()
            .reinforce_doc(seq, new_salience, new_tier, at);

        if let Some(raw) = extra_embedding {
            let norm = l2_normalize(raw);
            if !norm.is_empty() {
                self.conn.execute(
                    "INSERT INTO encounter_embeddings (seq, model, dim, vec, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5)
                     ON CONFLICT(seq) DO UPDATE SET model=excluded.model, dim=excluded.dim,
                       vec=excluded.vec, updated_at=excluded.updated_at",
                    params![seq, "external", norm.len() as i64, encode_f32_le(&norm), at],
                )?;
                self.cortex.borrow_mut().set_embedding(seq, norm);
            }
        }

        Ok((
            id,
            new_tier,
            MemoryKind::from_str(&kind_s),
            new_salience,
            shelves,
            new_mentions as usize,
        ))
    }

    pub fn increment_ingress_metric(&self, key: &str, delta: i64) -> Result<()> {
        if delta == 0 {
            return Ok(());
        }
        self.conn.execute(
            "INSERT INTO ingress_metrics (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = value + excluded.value",
            params![key, delta],
        )?;
        Ok(())
    }

    fn ingress_metric(&self, key: &str) -> Result<usize> {
        let value: Option<i64> = self
            .conn
            .query_row(
                "SELECT value FROM ingress_metrics WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?;
        Ok(value.unwrap_or(0).max(0) as usize)
    }

    /// `(duplicates_reinforced, secrets_redacted, secrets_blocked, corefs_resolved, offline_supersedes, chunks_created)`
    pub fn ingress_metrics_snapshot(&self) -> Result<(usize, usize, usize, usize, usize, usize)> {
        Ok((
            self.ingress_metric("duplicates_reinforced")?,
            self.ingress_metric("secrets_redacted")?,
            self.ingress_metric("secrets_blocked")?,
            self.ingress_metric("corefs_resolved")?,
            self.ingress_metric("offline_supersedes")?,
            self.ingress_metric("chunks_created")?,
        ))
    }

    /// Bounded fetch of live facets for offline contradiction detection.
    pub fn list_active_facets_for_contradiction(
        &self,
        namespace: &str,
        speaker: &str,
        perspective: MemoryPerspective,
        limit: usize,
    ) -> Result<Vec<crate::contradiction::ActiveFacetCandidate>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare_cached(
            "SELECT f.facet_id, e.id, f.seq, f.text, e.speaker, e.perspective
             FROM encounters e
             JOIN encounter_facets f ON f.seq = e.seq
             WHERE e.deleted = 0 AND e.namespace = ?1 AND e.perspective = ?3
               AND e.speaker = ?2 COLLATE NOCASE AND f.valid_until IS NULL
             ORDER BY e.seq DESC, f.clause_index ASC
             LIMIT ?4",
        )?;
        let rows = stmt
            .query_map(
                params![
                    normalize_ns(namespace),
                    speaker.trim(),
                    perspective.as_str(),
                    limit as i64
                ],
                |r| {
                    Ok(crate::contradiction::ActiveFacetCandidate {
                        facet_id: r.get(0)?,
                        encounter_id: r.get(1)?,
                        seq: r.get(2)?,
                        text: r.get(3)?,
                        speaker: r.get(4)?,
                        perspective: MemoryPerspective::from_str(&r.get::<_, String>(5)?),
                    })
                },
            )?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Recall from the Baddeley working-memory buffer.
    pub fn immediate_recall(
        &self,
        cue: Option<&str>,
        namespace: Option<&str>,
        now_epoch: i64,
        window_secs: i64,
        limit: usize,
    ) -> Result<Vec<RecallCard>> {
        let hits = self
            .immediate
            .borrow()
            .query(cue, namespace, now_epoch, window_secs, limit);
        let mut cards = Vec::with_capacity(hits.len());
        for (seq, score) in hits {
            if let Ok(card) = self.materialize_card_with_mode(seq, score, false) {
                if card.active {
                    cards.push(card);
                }
            }
        }
        Ok(cards)
    }

    pub fn emergent_self_cards(
        &self,
        cue: Option<&str>,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<RecallCard>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let base_self = self.cortex.borrow().list_self_seqs(namespace, limit.max(12));
        if base_self.is_empty() {
            return Ok(Vec::new());
        }

        let mut merged: Vec<(i64, f64)> = Vec::new();
        let mut seen_seq: HashSet<i64> = HashSet::new();

        if let Some(q) = cue.map(str::trim).filter(|s| !s.is_empty()) {
            let shelf_hits = self.cortex.borrow().search_with_namespace(
                q,
                namespace,
                Some("self"),
                false,
                true,
                None,
                limit,
            );
            for h in shelf_hits {
                if seen_seq.insert(h.seq) {
                    merged.push((h.seq, h.fused_score + 0.5));
                }
            }
            let persp_hits = self.cortex.borrow().search_with_namespace(
                q,
                namespace,
                None,
                false,
                true,
                None,
                limit * 2,
            );
            let self_set: HashSet<i64> = base_self.iter().map(|(s, _)| *s).collect();
            for h in persp_hits {
                if self_set.contains(&h.seq) && seen_seq.insert(h.seq) {
                    merged.push((h.seq, h.fused_score + 0.4));
                }
            }
        }

        for (seq, sal) in base_self {
            if seen_seq.insert(seq) {
                merged.push((seq, sal));
            }
        }

        merged.truncate(limit);
        let mut cards = Vec::with_capacity(merged.len());
        for (seq, score) in merged {
            cards.push(self.materialize_card_with_mode(seq, score, false)?);
        }
        Ok(cards)
    }

    /// List active atomic facets on a shelf AND its same-vault sibling shelves
    /// (e.g. `lifestyle/food` + `lifestyle/health`) for surgical facet-level superseding.
    pub fn list_active_facets_for_superseding(
        &self,
        primary_shelf: &str,
        limit: usize,
    ) -> Result<Vec<Facet>> {
        self.list_active_facets_for_superseding_ns(None, primary_shelf, limit)
    }

    pub fn list_active_facets_for_superseding_ns(
        &self,
        namespace: Option<&str>,
        primary_shelf: &str,
        limit: usize,
    ) -> Result<Vec<Facet>> {
        let vault_prefix = primary_shelf
            .split('/')
            .next()
            .map(|v| format!("{v}/%"))
            .unwrap_or_else(|| primary_shelf.to_string());

        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<Facet> {
            Ok(Facet {
                facet_id: r.get(0)?,
                encounter_id: r.get(1)?,
                seq: r.get(2)?,
                clause_index: r.get::<_, i64>(3)? as usize,
                text: r.get(4)?,
                shelf_path: r.get(5)?,
                valid_from: r.get(6)?,
                valid_until: r.get(7)?,
                superseded_by: r.get(8)?,
            })
        };

        let rows: Vec<Facet> = if let Some(ns) = namespace {
            let mut stmt = self.conn.prepare(
                "SELECT DISTINCT f.facet_id, e.id, f.seq, f.clause_index, f.text, f.shelf_path,
                        f.valid_from, f.valid_until, f.superseded_by,
                        CASE WHEN es.shelf_path = ?1 THEN 0 ELSE 1 END AS prio
                 FROM encounter_facets f
                 JOIN encounters e ON e.seq = f.seq
                 JOIN encounter_shelves es ON es.seq = f.seq
                 WHERE e.deleted = 0 AND f.valid_until IS NULL AND e.namespace = ?4
                   AND (es.shelf_path = ?1 OR es.shelf_path LIKE ?2)
                 ORDER BY prio ASC, f.seq DESC, f.clause_index ASC
                 LIMIT ?3",
            )?;
            let mapped = stmt
                .query_map(params![primary_shelf, vault_prefix, limit as i64, ns], map_row)?
                .collect::<std::result::Result<_, _>>()?;
            mapped
        } else {
            let mut stmt = self.conn.prepare(
                "SELECT DISTINCT f.facet_id, e.id, f.seq, f.clause_index, f.text, f.shelf_path,
                        f.valid_from, f.valid_until, f.superseded_by,
                        CASE WHEN es.shelf_path = ?1 THEN 0 ELSE 1 END AS prio
                 FROM encounter_facets f
                 JOIN encounters e ON e.seq = f.seq
                 JOIN encounter_shelves es ON es.seq = f.seq
                 WHERE e.deleted = 0 AND f.valid_until IS NULL
                   AND (es.shelf_path = ?1 OR es.shelf_path LIKE ?2)
                 ORDER BY prio ASC, f.seq DESC, f.clause_index ASC
                 LIMIT ?3",
            )?;
            let mapped = stmt
                .query_map(params![primary_shelf, vault_prefix, limit as i64], map_row)?
                .collect::<std::result::Result<_, _>>()?;
            mapped
        };
        Ok(rows)
    }

    /// Fetch active atomic facets for a list of encounter `seq`s (used for cross-shelf superseding).
    pub fn list_active_facets_for_seqs(
        &self,
        seqs: &[i64],
        limit: usize,
    ) -> Result<Vec<Facet>> {
        if seqs.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let mut stmt = self.conn.prepare_cached(
            "SELECT f.facet_id, e.id, f.seq, f.clause_index, f.text, f.shelf_path,
                    f.valid_from, f.valid_until, f.superseded_by
             FROM encounter_facets f
             JOIN encounters e ON e.seq = f.seq
             WHERE e.deleted = 0 AND f.valid_until IS NULL AND f.seq = ?1
             ORDER BY f.clause_index ASC",
        )?;
        for &seq in seqs {
            let rows = stmt
                .query_map(params![seq], |r| {
                    Ok(Facet {
                        facet_id: r.get(0)?,
                        encounter_id: r.get(1)?,
                        seq: r.get(2)?,
                        clause_index: r.get::<_, i64>(3)? as usize,
                        text: r.get(4)?,
                        shelf_path: r.get(5)?,
                        valid_from: r.get(6)?,
                        valid_until: r.get(7)?,
                        superseded_by: r.get(8)?,
                    })
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            for row in rows {
                out.push(row);
                if out.len() >= limit {
                    return Ok(out);
                }
            }
        }
        Ok(out)
    }

    /// Surgical facet-level bi-temporal superseding:
    /// Closes `valid_until` on ONLY the target atomic facet.
    /// - If ALL facets of the parent encounter are now superseded, marks the parent encounter superseded too.
    /// - If other atomic facets on the same encounter survive (e.g., `"severely allergic to shellfish"`!),
    ///   keeps the parent encounter ACTIVE and re-indexes RAM `CortexIndex` with ONLY the surviving clauses!
    pub fn supersede_facet(
        &self,
        facet_id: &str,
        new_encounter_id: &str,
        at: &str,
    ) -> Result<Option<String>> {
        let info: Option<(i64, String)> = self
            .conn
            .query_row(
                "SELECT f.seq, e.id FROM encounter_facets f JOIN encounters e ON e.seq = f.seq
                 WHERE f.facet_id = ?1 AND f.valid_until IS NULL",
                params![facet_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((seq, enc_id)) = info else {
            return Ok(None);
        };

        self.conn.execute(
            "UPDATE encounter_facets SET valid_until = ?1, superseded_by = ?2 WHERE facet_id = ?3",
            params![at, new_encounter_id, facet_id],
        )?;

        let mut stmt = self.conn.prepare(
            "SELECT text FROM encounter_facets WHERE seq = ?1 AND valid_until IS NULL ORDER BY clause_index",
        )?;
        let surviving: Vec<String> = stmt
            .query_map(params![seq], |r| r.get(0))?
            .collect::<std::result::Result<_, _>>()?;
        drop(stmt);

        if surviving.is_empty() {
            self.conn.execute(
                "UPDATE encounters SET valid_until = ?1, superseded_by = ?2 WHERE seq = ?3 AND valid_until IS NULL",
                params![at, new_encounter_id, seq],
            )?;
            self.cortex.borrow_mut().mark_inactive(&enc_id, at);
            self.immediate.borrow_mut().remove(&enc_id);
        } else {
            // Re-index ONLY surviving active clauses in RAM CortexIndex so stale clause never matches!
            let surviving_text = surviving.join("; ");
            let meta: (String, String, String, String, f64, String, i64, Option<String>, String, Option<String>) = self.conn.query_row(
                "SELECT session_id, namespace, perspective, tier, salience, recorded_at, access_count, last_accessed_at, speaker, resolved_context
                 FROM encounters WHERE seq = ?1",
                params![seq],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                        r.get(8)?,
                        r.get(9)?,
                    ))
                },
            )?;
            let mut s_stmt = self.conn.prepare(
                "SELECT shelf_path FROM encounter_shelves WHERE seq = ?1 ORDER BY confidence DESC",
            )?;
            let shelves: Vec<String> = s_stmt
                .query_map(params![seq], |r| r.get(0))?
                .collect::<std::result::Result<_, _>>()?;
            drop(s_stmt);

            let mut att_stmt = self.conn.prepare(
                "SELECT uri, kind, summary FROM encounter_attachments WHERE seq = ?1 ORDER BY idx ASC",
            )?;
            let attachments: Vec<AttachmentRef> = att_stmt
                .query_map(params![seq], |r| {
                    Ok(AttachmentRef {
                        uri: r.get(0)?,
                        kind: r.get(1)?,
                        summary: r.get(2)?,
                    })
                })?
                .collect::<std::result::Result<_, _>>()?;
            drop(att_stmt);

            let terms = extract_terms(&surviving_text);
            let entities = extract_entities(&surviving_text);
            let trigrams: Vec<String> = extract_trigrams(&surviving_text)
                .into_iter()
                .take(64)
                .collect();
            let simhash = simhash_64(&terms);
            let surviving_indexed = compose_searchable_text_full(
                &surviving_text,
                meta.9.as_deref(),
                &attachments,
            );

            self.cortex.borrow_mut().upsert_doc(CortexDoc {
                seq,
                encounter_id: enc_id.clone(),
                session_id: meta.0,
                namespace: meta.1,
                perspective: MemoryPerspective::from_str(&meta.2),
                speaker: meta.8,
                // A partially superseded clause set no longer represents the
                // original assertion, so it must not satisfy an exact-hash probe.
                content_hash: None,
                text: surviving_indexed,
                tier: MemoryTier::from_str(&meta.3),
                salience: meta.4,
                recorded_at: meta.5,
                valid_until: None,
                access_count: meta.6,
                last_accessed_at: meta.7,
                shelves,
                entities,
                terms,
                trigrams,
                simhash,
                active: true,
            });
            self.immediate.borrow_mut().update_text(&enc_id, &surviving_text);
        }

        Ok(Some(enc_id))
    }

    /// Close validity window on an entire older encounter (bi-temporal superseding).
    pub fn supersede(&self, old_id: &str, new_id: &str, at: &str) -> Result<()> {
        let seq_opt: Option<i64> = self
            .conn
            .query_row(
                "SELECT seq FROM encounters WHERE id = ?1",
                params![old_id],
                |r| r.get(0),
            )
            .optional()?;
        self.conn.execute(
            "UPDATE encounters SET valid_until = ?1, superseded_by = ?2 WHERE id = ?3 AND valid_until IS NULL",
            params![at, new_id, old_id],
        )?;
        if let Some(seq) = seq_opt {
            self.conn.execute(
                "UPDATE encounter_facets SET valid_until = ?1, superseded_by = ?2 WHERE seq = ?3 AND valid_until IS NULL",
                params![at, new_id, seq],
            )?;
        }
        self.cortex.borrow_mut().mark_inactive(old_id, at);
        self.immediate.borrow_mut().remove(old_id);
        Ok(())
    }

    /// Logical delete (soft-delete + remove from FTS, shelf counts, ImmediateBuffer, and RAM CortexIndex).
    pub fn forget(&self, id: &str) -> Result<bool> {
        let tx = self.conn.unchecked_transaction()?;
        let row: Option<(i64, String, String)> = tx
            .query_row(
                "SELECT e.seq, e.tier, COALESCE(e.bound_context, b.text)
                 FROM encounters e JOIN encounter_bodies b ON b.seq = e.seq
                 WHERE e.id = ?1 AND e.deleted = 0",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let Some((seq, tier, text)) = row else {
            return Ok(false);
        };

        tx.execute("UPDATE encounters SET deleted = 1 WHERE seq = ?1", params![seq])?;
        if tier != "noise" {
            let _ = tx.execute(
                "INSERT INTO encounters_fts (encounters_fts, rowid, text) VALUES ('delete', ?1, ?2)",
                params![seq, text],
            );
            let mut s_stmt =
                tx.prepare("SELECT shelf_path FROM encounter_shelves WHERE seq = ?1")?;
            let paths: Vec<String> = s_stmt
                .query_map(params![seq], |r| r.get(0))?
                .collect::<std::result::Result<_, _>>()?;
            drop(s_stmt);
            for path in paths {
                tx.execute(
                    "UPDATE shelves SET item_count = MAX(0, item_count - 1) WHERE path = ?1",
                    params![path],
                )?;
            }
        }
        tx.execute(
            "DELETE FROM prospective_intentions WHERE source_encounter_id = ?1",
            params![id],
        )?;
        tx.execute("DELETE FROM encounter_embeddings WHERE seq = ?1", params![seq])?;
        tx.execute(
            "DELETE FROM consolidated_links WHERE from_seq = ?1 OR to_seq = ?1",
            params![seq],
        )?;
        tx.commit()?;
        self.cortex.borrow_mut().remove_doc(id);
        self.immediate.borrow_mut().remove(id);
        self.prospective.borrow_mut().remove_by_source(id);
        Ok(true)
    }

    /// Direct fetch by encounter ID (or prefix).
    pub fn get_by_id(&self, id_or_prefix: &str) -> Result<Option<RecallCard>> {
        let seq: Option<i64> = self
            .conn
            .query_row(
                "SELECT seq FROM encounters WHERE deleted = 0 AND (id = ?1 OR id LIKE ?2) LIMIT 1",
                params![id_or_prefix, format!("{id_or_prefix}%")],
                |r| r.get(0),
            )
            .optional()?;
        match seq {
            Some(s) => Ok(Some(self.materialize_card_with_mode(s, 1.0, false)?)),
            None => Ok(None),
        }
    }

    /// Fetch cards sitting on a specific shelf or vault prefix.
    pub fn list_by_scope(
        &self,
        scope_path: &str,
        include_historical: bool,
        include_passing: bool,
        at: Option<&str>,
        limit: usize,
    ) -> Result<Vec<RecallCard>> {
        self.list_by_scope_ns(None, scope_path, include_historical, include_passing, at, limit)
    }

    pub fn list_by_scope_ns(
        &self,
        namespace: Option<&str>,
        scope_path: &str,
        include_historical: bool,
        include_passing: bool,
        at: Option<&str>,
        limit: usize,
    ) -> Result<Vec<RecallCard>> {
        let seqs: Vec<(i64, f64)> = if !include_historical && !self.cortex.borrow().is_empty() {
            self.cortex.borrow().list_scope_seqs_ns(
                namespace,
                scope_path,
                false,
                include_passing,
                at,
                limit,
            )
        } else {
            let is_shelf = scope_path.contains('/');
            let mut sql = String::from(
                "SELECT DISTINCT e.seq, e.salience
                 FROM encounters e
                 JOIN encounter_shelves es ON es.seq = e.seq
                 WHERE e.deleted = 0 AND e.tier != 'noise' ",
            );
            if is_shelf {
                sql.push_str("AND es.shelf_path = ?1 ");
            } else {
                sql.push_str("AND es.shelf_path LIKE ?1 ");
            }
            if !include_historical {
                sql.push_str("AND e.valid_until IS NULL ");
            }
            if !include_passing {
                sql.push_str("AND e.tier != 'passing' ");
            }
            if let Some(ns) = namespace {
                let escaped = ns.replace('\'', "''");
                sql.push_str(&format!("AND e.namespace = '{}' ", escaped));
            }
            if at.is_some() {
                sql.push_str("AND e.recorded_at <= ?2 ");
            }
            sql.push_str("ORDER BY e.salience DESC, e.seq DESC LIMIT ?3");

            let scope_arg = if is_shelf {
                scope_path.to_string()
            } else {
                format!("{scope_path}/%")
            };

            if let Some(ts) = at {
                let mut stmt = self.conn.prepare(&sql)?;
                let rows = stmt
                    .query_map(params![scope_arg, ts, limit as i64], |r| {
                        Ok((r.get(0)?, r.get(1)?))
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                rows
            } else {
                let clean_sql = sql.replace("LIMIT ?3", "LIMIT ?2");
                let mut stmt2 = self.conn.prepare(&clean_sql)?;
                let rows = stmt2
                    .query_map(params![scope_arg, limit as i64], |r| {
                        Ok((r.get(0)?, r.get(1)?))
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                rows
            }
        };

        let mut cards = Vec::with_capacity(seqs.len());
        for (seq, score) in seqs {
            cards.push(self.materialize_card_with_mode(seq, score, include_historical)?);
        }
        Ok(cards)
    }

    /// 7-Channel Pure-RAM Cortex Hybrid Local Search (< 0.25 ms across 10,000+ memories!).
    pub fn hybrid_local_search(
        &self,
        query: &str,
        scope_path: Option<&str>,
        include_historical: bool,
        include_passing: bool,
        at: Option<&str>,
        limit: usize,
    ) -> Result<Vec<(i64, LocalCandidate)>> {
        self.hybrid_local_search_ns(
            query,
            None,
            scope_path,
            include_historical,
            include_passing,
            at,
            limit,
        )
    }

    pub fn hybrid_local_search_ns(
        &self,
        query: &str,
        namespace: Option<&str>,
        scope_path: Option<&str>,
        include_historical: bool,
        include_passing: bool,
        at: Option<&str>,
        limit: usize,
    ) -> Result<Vec<(i64, LocalCandidate)>> {
        self.hybrid_local_search_ns_with_embedding(
            query,
            namespace,
            scope_path,
            include_historical,
            include_passing,
            at,
            None,
            limit,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_local_search_ns_with_embedding(
        &self,
        query: &str,
        namespace: Option<&str>,
        scope_path: Option<&str>,
        include_historical: bool,
        include_passing: bool,
        at: Option<&str>,
        query_embedding: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<(i64, LocalCandidate)>> {
        let hits = self.cortex.borrow().search_with_namespace_and_embedding(
            query,
            namespace,
            scope_path,
            include_historical,
            include_passing,
            at,
            query_embedding,
            limit,
        );
        Ok(hits
            .into_iter()
            .map(|h| {
                (
                    h.seq,
                    LocalCandidate {
                        encounter_id: h.encounter_id,
                        fused_score: h.fused_score,
                        fts_rank: h.bm25_rank,
                        entity_hits: h.entity_hits,
                        trigram_hits: h.trigram_hits,
                        assoc_hits: h.assoc_hits,
                        simhash_sim: h.simhash_sim,
                        activation: h.activation,
                    },
                )
            })
            .collect())
    }

    /// Persist (or refresh) a dense embedding for an existing encounter.
    pub fn set_encounter_embedding(
        &self,
        encounter_id: &str,
        model: &str,
        vec: &[f32],
    ) -> Result<bool> {
        let norm = l2_normalize(vec);
        if norm.is_empty() {
            return Ok(false);
        }
        let seq: Option<i64> = self
            .conn
            .query_row(
                "SELECT seq FROM encounters WHERE id = ?1 AND deleted = 0",
                params![encounter_id],
                |r| r.get(0),
            )
            .optional()?;
        let Some(seq) = seq else {
            return Ok(false);
        };
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO encounter_embeddings (seq, model, dim, vec, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(seq) DO UPDATE SET model=excluded.model, dim=excluded.dim,
               vec=excluded.vec, updated_at=excluded.updated_at",
            params![seq, model, norm.len() as i64, encode_f32_le(&norm), now],
        )?;
        self.cortex.borrow_mut().set_embedding(seq, norm);
        Ok(true)
    }

    pub fn embedding_count(&self) -> usize {
        self.cortex.borrow().embedding_count()
    }

    pub fn consolidate(&self, namespace: Option<&str>) -> Result<ConsolidationReport> {
        crate::consolidation::run_consolidation(self, namespace)
    }

    pub fn list_entity_profiles(
        &self,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<EntityProfile>> {
        let mut out = Vec::new();
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<EntityProfile> {
            let facts_json: String = r.get(3)?;
            let ids_json: String = r.get(4)?;
            Ok(EntityProfile {
                namespace: r.get(0)?,
                entity: r.get(1)?,
                mention_count: r.get::<_, i64>(2)?.max(0) as usize,
                summary_facts: serde_json::from_str(&facts_json).unwrap_or_default(),
                linked_encounter_ids: serde_json::from_str(&ids_json).unwrap_or_default(),
                updated_at: r.get(5)?,
            })
        };
        if let Some(ns) = namespace {
            let mut stmt = self.conn.prepare(
                "SELECT namespace, entity, mention_count, facts_json, encounter_ids_json, updated_at
                 FROM entity_profiles WHERE namespace = ?1
                 ORDER BY mention_count DESC, entity ASC LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![ns, limit as i64], |r| map_row(r))?;
            for row in rows {
                out.push(row?);
            }
        } else {
            let mut stmt = self.conn.prepare(
                "SELECT namespace, entity, mention_count, facts_json, encounter_ids_json, updated_at
                 FROM entity_profiles
                 ORDER BY mention_count DESC, namespace ASC, entity ASC LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![limit as i64], |r| map_row(r))?;
            for row in rows {
                out.push(row?);
            }
        }
        Ok(out)
    }

    pub fn materialize_card(&self, seq: i64, score: f64) -> Result<RecallCard> {
        self.materialize_card_with_mode(seq, score, false)
    }

    /// Materialize a `RecallCard`. When `include_historical == false`:
    /// - If the encounter has BOTH active and superseded atomic facets, renders ONLY the surviving
    ///   active facet(s) so stale clauses NEVER leak while surviving constraints stay 100% visible!
    /// - If `bound_context` exists (e.g. a confirmed `"ok"` booking binding), renders `bound_context`.
    pub fn materialize_card_with_mode(
        &self,
        seq: i64,
        score: f64,
        include_historical: bool,
    ) -> Result<RecallCard> {
        let mut main_stmt = self.conn.prepare_cached(
            "SELECT e.id, e.role, e.speaker, e.namespace, e.perspective, e.recorded_at, e.tier, e.kind, e.valid_until,
                    e.superseded_by, e.parent_encounter_id, e.bound_context, b.text,
                    e.resolved_context, e.mention_count
             FROM encounters e JOIN encounter_bodies b ON b.seq = e.seq WHERE e.seq = ?1",
        )?;
        let (
            id,
            role,
            speaker,
            namespace,
            perspective_s,
            recorded_at,
            tier,
            kind,
            valid_until,
            superseded_by,
            parent_encounter_id,
            bound_context,
            raw_text,
            resolved_context,
            mention_count,
        ): (
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
            String,
            Option<String>,
            i64,
        ) = main_stmt.query_row(params![seq], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
                r.get(6)?,
                r.get(7)?,
                r.get(8)?,
                r.get(9)?,
                r.get(10)?,
                r.get(11)?,
                r.get(12)?,
                r.get(13)?,
                r.get(14)?,
            ))
        })?;
        drop(main_stmt);

        let mut stmt = self.conn.prepare_cached(
            "SELECT shelf_path FROM encounter_shelves WHERE seq = ?1 ORDER BY confidence DESC",
        )?;
        let shelves: Vec<String> = stmt
            .query_map(params![seq], |r| r.get(0))?
            .collect::<std::result::Result<_, _>>()?;
        drop(stmt);

        let mut f_stmt = self.conn.prepare_cached(
            "SELECT text, valid_until FROM encounter_facets WHERE seq = ?1 ORDER BY clause_index",
        )?;
        let all_facets: Vec<(String, Option<String>)> = f_stmt
            .query_map(params![seq], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<_, _>>()?;
        drop(f_stmt);

        let active_facets: Vec<String> = all_facets
            .iter()
            .filter(|(_, vu)| vu.is_none())
            .map(|(t, _)| t.clone())
            .collect();
        let has_superseded_facet = all_facets.iter().any(|(_, vu)| vu.is_some());

        let mut a_stmt = self.conn.prepare_cached(
            "SELECT uri, kind, summary FROM encounter_attachments WHERE seq = ?1 ORDER BY idx ASC",
        )?;
        let attachments: Vec<AttachmentRef> = a_stmt
            .query_map(params![seq], |r| {
                Ok(AttachmentRef {
                    uri: r.get(0)?,
                    kind: r.get(1)?,
                    summary: r.get(2)?,
                })
            })?
            .collect::<std::result::Result<_, _>>()?;
        drop(a_stmt);

        let display_text = if !include_historical && has_superseded_facet && !active_facets.is_empty()
        {
            active_facets.join("; ")
        } else if let Some(ref bc) = bound_context {
            bc.clone()
        } else {
            raw_text
        };
        let anchored_dates = crate::temporal::extract_anchored_dates(&display_text, &recorded_at);

        Ok(RecallCard {
            id,
            text: display_text,
            speaker,
            role,
            namespace,
            perspective: MemoryPerspective::from_str(&perspective_s),
            recorded_at,
            tier: MemoryTier::from_str(&tier),
            kind: MemoryKind::from_str(&kind),
            shelves,
            score,
            active: valid_until.is_none(),
            superseded_by,
            parent_encounter_id,
            bound_context,
            active_facets,
            attachments,
            anchored_dates,
            resolved_context,
            mention_count: mention_count.max(1) as usize,
        })
    }

    /// Trace the bi-temporal lineage chain (both older predecessors and newer superseding versions)
    /// for a given encounter ID or prefix.
    pub fn trace_lineage(&self, id_or_prefix: &str) -> Result<Vec<RecallCard>> {
        let start_row: Option<(i64, String)> = self
            .conn
            .query_row(
                "SELECT seq, id FROM encounters WHERE deleted = 0 AND (id = ?1 OR id LIKE ?2) LIMIT 1",
                params![id_or_prefix, format!("{id_or_prefix}%")],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((start_seq, start_id)) = start_row else {
            return Ok(Vec::new());
        };

        let mut visited: HashSet<String> = HashSet::new();
        let mut queue: Vec<(i64, String)> = vec![(start_seq, start_id)];
        let mut seqs: Vec<i64> = Vec::new();

        while let Some((seq, id)) = queue.pop() {
            if !visited.insert(id.clone()) {
                continue;
            }
            seqs.push(seq);

            // Forward: encounter.superseded_by + facet.superseded_by
            let mut next_ids: Vec<String> = Vec::new();
            if let Ok(Some(sup)) = self
                .conn
                .query_row(
                    "SELECT superseded_by FROM encounters WHERE seq = ?1",
                    params![seq],
                    |r| r.get::<_, Option<String>>(0),
                )
            {
                next_ids.push(sup);
            }
            let mut f_sup = self.conn.prepare(
                "SELECT DISTINCT superseded_by FROM encounter_facets WHERE seq = ?1 AND superseded_by IS NOT NULL",
            )?;
            let f_nexts: Vec<String> = f_sup
                .query_map(params![seq], |r| r.get(0))?
                .collect::<std::result::Result<_, _>>()?;
            drop(f_sup);
            next_ids.extend(f_nexts);

            // Backward: encounters or facets superseded_by THIS id, plus parent_encounter_id
            let mut prev_enc = self.conn.prepare(
                "SELECT seq, id FROM encounters WHERE deleted = 0 AND (superseded_by = ?1 OR id = (SELECT parent_encounter_id FROM encounters WHERE seq = ?2))",
            )?;
            let prev_rows: Vec<(i64, String)> = prev_enc
                .query_map(params![&id, seq], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<std::result::Result<_, _>>()?;
            drop(prev_enc);
            for pair in prev_rows {
                if !visited.contains(&pair.1) {
                    queue.push(pair);
                }
            }

            let mut prev_fac = self.conn.prepare(
                "SELECT DISTINCT e.seq, e.id FROM encounter_facets f JOIN encounters e ON e.seq = f.seq
                 WHERE e.deleted = 0 AND f.superseded_by = ?1",
            )?;
            let prev_fac_rows: Vec<(i64, String)> = prev_fac
                .query_map(params![&id], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<std::result::Result<_, _>>()?;
            drop(prev_fac);
            for pair in prev_fac_rows {
                if !visited.contains(&pair.1) {
                    queue.push(pair);
                }
            }

            for nid in next_ids {
                if !visited.contains(&nid) {
                    if let Ok(Some(nseq)) = self
                        .conn
                        .query_row(
                            "SELECT seq FROM encounters WHERE deleted = 0 AND id = ?1",
                            params![&nid],
                            |r| r.get::<_, i64>(0),
                        )
                        .optional()
                    {
                        queue.push((nseq, nid));
                    }
                }
            }
        }

        seqs.sort();
        seqs.dedup();
        let mut cards = Vec::with_capacity(seqs.len());
        for seq in seqs {
            cards.push(self.materialize_card_with_mode(seq, 1.0, true)?);
        }
        Ok(cards)
    }

    /// Chronological episodic timeline for a session (including bound contexts and raw turns).
    pub fn session_timeline(&self, session_id: &str, limit: usize) -> Result<Vec<RecallCard>> {
        let mut stmt = self.conn.prepare(
            "SELECT seq FROM encounters WHERE session_id = ?1 AND deleted = 0 ORDER BY seq ASC LIMIT ?2",
        )?;
        let seqs: Vec<i64> = stmt
            .query_map(params![session_id, limit as i64], |r| r.get(0))?
            .collect::<std::result::Result<_, _>>()?;
        drop(stmt);

        let mut cards = Vec::with_capacity(seqs.len());
        for seq in seqs {
            cards.push(self.materialize_card_with_mode(seq, 1.0, true)?);
        }
        Ok(cards)
    }

    /// Fetch immediate intra-session neighbors (`seq - 1`, `seq + 1`) for a seed encounter.
    pub fn adjacent_session_cards(
        &self,
        encounter_id: &str,
        namespace: Option<&str>,
        include_historical: bool,
        include_passing: bool,
        at: Option<&str>,
    ) -> Result<Vec<RecallCard>> {
        let seed: Option<(i64, String, String)> = self
            .conn
            .query_row(
                "SELECT seq, session_id, namespace FROM encounters WHERE id = ?1 AND deleted = 0",
                params![encounter_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let Some((seed_seq, session_id, seed_ns)) = seed else {
            return Ok(Vec::new());
        };
        let target_ns = namespace.unwrap_or(&seed_ns);
        let mut stmt = self.conn.prepare_cached(
            "SELECT seq, valid_until, tier, recorded_at
             FROM encounters
             WHERE seq IN (?1, ?2) AND session_id = ?3 AND namespace = ?4 AND deleted = 0
             ORDER BY seq DESC",
        )?;
        let rows: Vec<(i64, Option<String>, String, String)> = stmt
            .query_map(
                params![seed_seq + 1, seed_seq - 1, session_id, target_ns],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )?
            .collect::<std::result::Result<_, _>>()?;
        drop(stmt);

        let mut cards = Vec::new();
        for (seq, valid_until, tier_s, recorded_at) in rows {
            if tier_s == "noise" {
                continue;
            }
            if !include_passing && tier_s == "passing" {
                continue;
            }
            if !include_historical && valid_until.is_some() {
                continue;
            }
            if let Some(cutoff) = at {
                if recorded_at.as_str() > cutoff {
                    continue;
                }
            }
            cards.push(self.materialize_card_with_mode(seq, 0.5, include_historical)?);
        }
        Ok(cards)
    }

    /// Top Hebbian synaptic edges (from RAM CortexIndex, falling back to SQLite).
    pub fn top_synapses(&self, limit: usize) -> Result<Vec<(String, String, f64)>> {
        let ram = self.cortex.borrow().top_synapses(limit);
        if !ram.is_empty() {
            return Ok(ram);
        }
        let mut stmt = self.conn.prepare(
            "SELECT term_a, term_b, weight FROM synaptic_edges WHERE term_a < term_b ORDER BY weight DESC LIMIT ?1",
        )?;
        let rows: Vec<(String, String, f64)> = stmt
            .query_map(params![limit as i64], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Return all non-noise cards (active + superseded) for Brain Explorer visualization.
    pub fn all_cards(&self, limit: usize) -> Result<Vec<RecallCard>> {
        let mut stmt = self.conn.prepare(
            "SELECT seq, salience FROM encounters WHERE deleted = 0 AND tier != 'noise' ORDER BY seq DESC LIMIT ?1",
        )?;
        let seqs: Vec<(i64, f64)> = stmt
            .query_map(params![limit as i64], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<_, _>>()?;
        drop(stmt);

        let mut cards = Vec::with_capacity(seqs.len());
        for (seq, score) in seqs {
            cards.push(self.materialize_card_with_mode(seq, score, false)?);
        }
        Ok(cards)
    }

    /// ACT-R Reconsolidation: reinforce memories that were actually recalled (in SQLite + RAM CortexIndex).
    pub fn record_access(&self, encounter_ids: &[String], at: &str) -> Result<()> {
        if encounter_ids.is_empty() {
            return Ok(());
        }
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare_cached(
                "UPDATE encounters SET access_count = access_count + 1, last_accessed_at = ?1 WHERE id = ?2",
            )?;
            for id in encounter_ids {
                stmt.execute(params![at, id])?;
            }
        }
        tx.commit()?;
        self.cortex.borrow_mut().record_access(encounter_ids, at);
        Ok(())
    }

    pub fn cache_get(&self, hash: &str) -> Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT response_json FROM jev_cache WHERE hash = ?1",
                params![hash],
                |r| r.get(0),
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn cache_put(&self, hash: &str, model: &str, response_json: &str, at: &str) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO jev_cache (hash, model, response_json, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![hash, model, response_json, at],
        )?;
        Ok(())
    }

    /// Export the entire Vault hierarchy to human-readable Markdown folders (OpenClaw-style transparency!).
    pub fn export_markdown<P: AsRef<Path>>(&self, dir: P) -> Result<usize> {
        let root = dir.as_ref();
        std::fs::create_dir_all(root)?;
        let vaults = self.list_vaults()?;
        let mut files_written = 0;

        for vault in vaults {
            let v_dir = root.join(&vault.slug);
            let mut any_in_vault = false;
            for shelf in vault.shelves {
                let cards = self.list_by_scope(&shelf.path, true, true, None, 500)?;
                if cards.is_empty() {
                    continue;
                }
                if !any_in_vault {
                    std::fs::create_dir_all(&v_dir)?;
                    any_in_vault = true;
                }
                let mut md = format!(
                    "# {} / {}\n\n> {}\n\n",
                    vault.title, shelf.slug, shelf.description
                );
                for c in cards {
                    let status = if c.active { "active" } else { "superseded" };
                    md.push_str(&format!(
                        "- **{}** (`{}`, `{}`, `{}`) — **{}**: {} *(id: `{}`)*\n",
                        c.recorded_at.get(..10).unwrap_or(&c.recorded_at),
                        c.tier.as_str(),
                        c.kind.as_str(),
                        status,
                        c.speaker,
                        c.text,
                        &c.id[..c.id.len().min(8)]
                    ));
                }
                std::fs::write(v_dir.join(format!("{}.md", shelf.slug)), md)?;
                files_written += 1;
            }
        }
        Ok(files_written)
    }

    pub fn get_persona(&self, namespace: &str) -> Result<PersonalityConfig> {
        let ns = normalize_ns(namespace);
        let mut stmt = self
            .conn
            .prepare_cached("SELECT config_json FROM agent_personas WHERE namespace = ?1")?;
        let json_opt: Option<String> = stmt.query_row(params![ns], |r| r.get(0)).optional()?;
        if let Some(raw) = json_opt {
            let mut cfg: PersonalityConfig = serde_json::from_str(&raw)?;
            cfg.namespace = ns.to_string();
            cfg.traits = cfg.traits.clamped();
            Ok(cfg)
        } else {
            Ok(PersonalityConfig::from_preset(ns, "Jarvis", "jarvis"))
        }
    }

    pub fn set_persona(&self, cfg: &PersonalityConfig) -> Result<()> {
        let ns = normalize_ns(&cfg.namespace);
        let now = if cfg.updated_at.trim().is_empty() {
            Utc::now().to_rfc3339()
        } else {
            cfg.updated_at.clone()
        };
        let mut normalized = cfg.clone();
        normalized.namespace = ns.to_string();
        normalized.traits = normalized.traits.clamped();
        normalized.updated_at = now.clone();
        let config_json = serde_json::to_string(&normalized)?;

        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO agent_personas (namespace, config_json, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(namespace) DO UPDATE SET
               config_json = excluded.config_json,
               updated_at = excluded.updated_at",
            params![ns, config_json, now],
        )?;

        let existing_state: Option<String> = tx
            .query_row(
                "SELECT state_json FROM personality_state WHERE namespace = ?1",
                params![ns],
                |r| r.get(0),
            )
            .optional()?;
        let mut state = match existing_state {
            Some(raw) => serde_json::from_str::<PersonalityState>(&raw)
                .unwrap_or_else(|_| PersonalityState::from_config(&normalized)),
            None => PersonalityState::from_config(&normalized),
        };
        clamp_state_to_config(&mut state, &normalized, &now);
        let state_json = serde_json::to_string(&state)?;
        tx.execute(
            "INSERT INTO personality_state (namespace, state_json, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(namespace) DO UPDATE SET
               state_json = excluded.state_json,
               updated_at = excluded.updated_at",
            params![ns, state_json, now],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_persona_state(
        &self,
        namespace: &str,
        cfg: &PersonalityConfig,
    ) -> Result<PersonalityState> {
        let ns = normalize_ns(namespace);
        let mut stmt = self
            .conn
            .prepare_cached("SELECT state_json FROM personality_state WHERE namespace = ?1")?;
        let raw_opt: Option<String> = stmt.query_row(params![ns], |r| r.get(0)).optional()?;
        if let Some(raw) = raw_opt {
            let mut state: PersonalityState = serde_json::from_str(&raw)?;
            let updated = state.updated_at.clone();
            clamp_state_to_config(&mut state, cfg, &updated);
            Ok(state)
        } else {
            Ok(PersonalityState::from_config(cfg))
        }
    }

    pub fn save_persona_state(&self, state: &PersonalityState) -> Result<()> {
        let ns = normalize_ns(&state.namespace);
        let now = if state.updated_at.trim().is_empty() {
            Utc::now().to_rfc3339()
        } else {
            state.updated_at.clone()
        };
        let mut normalized = state.clone();
        normalized.namespace = ns.to_string();
        normalized.updated_at = now.clone();
        let state_json = serde_json::to_string(&normalized)?;
        self.conn.execute(
            "INSERT INTO personality_state (namespace, state_json, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(namespace) DO UPDATE SET
               state_json = excluded.state_json,
               updated_at = excluded.updated_at",
            params![ns, state_json, now],
        )?;
        Ok(())
    }

    pub fn add_intention(&self, intention: &ProspectiveIntention) -> Result<()> {
        let ns = normalize_ns(&intention.namespace);
        let mut normalized = intention.clone();
        normalized.namespace = ns.to_string();
        if normalized.due_epoch.is_none() {
            if let Some(ref iso) = normalized.due_at {
                normalized.due_epoch = DateTime::parse_from_rfc3339(iso.trim())
                    .ok()
                    .map(|dt| dt.timestamp());
            }
        }
        let terms_json = serde_json::to_string(&normalized.trigger_terms)?;
        self.conn.execute(
            "INSERT INTO prospective_intentions (
                id, namespace, source_encounter_id, title, trigger_terms_json,
                due_at, urgency, status, created_at, trigger_count
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(id) DO UPDATE SET
               namespace = excluded.namespace,
               source_encounter_id = excluded.source_encounter_id,
               title = excluded.title,
               trigger_terms_json = excluded.trigger_terms_json,
               due_at = excluded.due_at,
               urgency = excluded.urgency,
               status = excluded.status,
               trigger_count = excluded.trigger_count",
            params![
                normalized.id,
                normalized.namespace,
                normalized.source_encounter_id,
                normalized.title,
                terms_json,
                normalized.due_at,
                normalized.urgency.as_str(),
                normalized.status.as_str(),
                normalized.created_at,
                normalized.trigger_count as i64,
            ],
        )?;
        self.prospective.borrow_mut().upsert(normalized);
        Ok(())
    }

    pub fn list_intentions(&self, namespace: Option<&str>) -> Result<Vec<ProspectiveIntention>> {
        let ns_filter = namespace
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let sql = if ns_filter.is_some() {
            "SELECT id, namespace, source_encounter_id, title, trigger_terms_json, due_at, urgency, status, created_at, trigger_count
             FROM prospective_intentions
             WHERE namespace = ?1
             ORDER BY CASE WHEN status = 'active' THEN 0 ELSE 1 END, created_at DESC, id ASC"
        } else {
            "SELECT id, namespace, source_encounter_id, title, trigger_terms_json, due_at, urgency, status, created_at, trigger_count
             FROM prospective_intentions
             ORDER BY CASE WHEN status = 'active' THEN 0 ELSE 1 END, created_at DESC, id ASC"
        };
        let mut stmt = self.conn.prepare(sql)?;
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<ProspectiveIntention> {
            let terms_json: String = r.get(4)?;
            let due_at: Option<String> = r.get(5)?;
            let urgency_s: String = r.get(6)?;
            let status_s: String = r.get(7)?;
            let trigger_count: i64 = r.get(9)?;
            let trigger_terms: Vec<String> = serde_json::from_str(&terms_json).unwrap_or_default();
            let due_epoch = due_at
                .as_deref()
                .and_then(|iso| DateTime::parse_from_rfc3339(iso.trim()).ok())
                .map(|dt| dt.timestamp());
            Ok(ProspectiveIntention {
                id: r.get(0)?,
                namespace: r.get(1)?,
                source_encounter_id: r.get(2)?,
                title: r.get(3)?,
                trigger_terms,
                due_at,
                due_epoch,
                urgency: IntentionUrgency::from_str(&urgency_s),
                status: IntentionStatus::from_str(&status_s),
                created_at: r.get(8)?,
                trigger_count: trigger_count.max(0) as u64,
            })
        };
        let rows: Vec<ProspectiveIntention> = if let Some(ns) = ns_filter {
            stmt.query_map(params![ns], map_row)?
                .collect::<std::result::Result<_, _>>()?
        } else {
            stmt.query_map([], map_row)?
                .collect::<std::result::Result<_, _>>()?
        };
        Ok(rows)
    }

    pub fn resolve_intention(&self, id: &str, status: IntentionStatus) -> Result<bool> {
        let changed = self.conn.execute(
            "UPDATE prospective_intentions SET status = ?1 WHERE id = ?2",
            params![status.as_str(), id],
        )?;
        let mem_changed = self.prospective.borrow_mut().resolve(id, status);
        Ok(changed > 0 || mem_changed)
    }

    pub fn evaluate_proactive(
        &self,
        cue: &str,
        namespace: Option<&str>,
        now_epoch: i64,
        proactivity: f64,
        limit: usize,
    ) -> Vec<ProactiveAlert> {
        self.prospective
            .borrow()
            .evaluate(cue, namespace, now_epoch, proactivity, limit)
    }

    pub fn hot_backup<P: AsRef<Path>>(&self, dest_path: P) -> Result<()> {
        let dest = dest_path.as_ref();
        if let Some(parent) = dest.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let tmp_name = format!(
            ".hot-backup-{}.sqlite",
            Uuid::new_v4()
        );
        let tmp_path = match dest.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
            _ => std::path::PathBuf::from(tmp_name),
        };
        let tmp_str = tmp_path.to_str().ok_or_else(|| {
            MemoryError::Invalid("backup destination path must be valid UTF-8".into())
        })?;
        self.conn.execute("VACUUM INTO ?1", params![tmp_str])?;
        if let Err(err) = std::fs::rename(&tmp_path, dest) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        Ok(())
    }

    /// Cleanly updates an already-inserted foreground encounter across SQLite (`encounters`,
    /// `encounters_fts`, `encounter_shelves`, `encounter_facets`, `shelves.item_count`),
    /// `CortexIndex`, and `ImmediateBuffer` after background Jev enrichment completes.
    pub fn update_encounter_enrichment(
        &self,
        encounter_id: &str,
        tier: MemoryTier,
        kind: MemoryKind,
        salience: f64,
        shelf_confidences: &[(String, f64)],
        bound_context: Option<&str>,
    ) -> Result<()> {
        let row: Option<(
            i64,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            Option<String>,
            i64,
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        )> = self
            .conn
            .query_row(
                "SELECT e.seq, e.session_id, e.namespace, e.perspective, e.speaker,
                        e.tier, e.recorded_at, e.valid_from, e.valid_until,
                        e.access_count, e.last_accessed_at, e.bound_context,
                        e.content_hash, e.resolved_context
                 FROM encounters e
                 WHERE e.id = ?1 AND e.deleted = 0",
                params![encounter_id],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                        r.get(8)?,
                        r.get(9)?,
                        r.get(10)?,
                        r.get(11)?,
                        r.get(12)?,
                        r.get(13)?,
                    ))
                },
            )
            .optional()?;
        let Some((
            seq,
            session_id,
            namespace,
            perspective_s,
            speaker,
            old_tier_s,
            recorded_at,
            valid_from,
            valid_until,
            access_count,
            last_accessed_at,
            old_bound_context,
            content_hash,
            resolved_context,
        )) = row
        else {
            return Ok(());
        };

        let raw_text: String = self.conn.query_row(
            "SELECT text FROM encounter_bodies WHERE seq = ?1",
            params![seq],
            |r| r.get(0),
        )?;
        let old_tier = MemoryTier::from_str(&old_tier_s);

        let mut att_stmt = self.conn.prepare_cached(
            "SELECT uri, kind, summary FROM encounter_attachments WHERE seq = ?1 ORDER BY idx ASC",
        )?;
        let attachments: Vec<AttachmentRef> = att_stmt
            .query_map(params![seq], |r| {
                Ok(AttachmentRef {
                    uri: r.get(0)?,
                    kind: r.get(1)?,
                    summary: r.get(2)?,
                })
            })?
            .collect::<std::result::Result<_, _>>()?;
        drop(att_stmt);

        let effective_bound = bound_context
            .map(str::to_string)
            .or_else(|| old_bound_context.clone());
        let old_base = old_bound_context.as_deref().unwrap_or(&raw_text);
        let old_searchable =
            compose_searchable_text_full(old_base, resolved_context.as_deref(), &attachments);
        let new_base = effective_bound.as_deref().unwrap_or(&raw_text);
        let new_searchable =
            compose_searchable_text_full(new_base, resolved_context.as_deref(), &attachments);

        let primary_shelf = shelf_confidences
            .first()
            .map(|(p, _)| p.as_str())
            .unwrap_or("episodes/passing");

        let mut new_synapses: Vec<(String, String, f32)> = Vec::new();
        let tx = self.conn.unchecked_transaction()?;

        let mut old_shelf_stmt =
            tx.prepare("SELECT shelf_path FROM encounter_shelves WHERE seq = ?1")?;
        let old_shelves: Vec<String> = old_shelf_stmt
            .query_map(params![seq], |r| r.get(0))?
            .collect::<std::result::Result<_, _>>()?;
        drop(old_shelf_stmt);

        tx.execute(
            "UPDATE encounters
             SET tier = ?1, kind = ?2, salience = ?3, bound_context = ?4
             WHERE seq = ?5",
            params![
                tier.as_str(),
                kind.as_str(),
                salience,
                effective_bound,
                seq
            ],
        )?;

        if old_tier != MemoryTier::Noise {
            let _ = tx.execute(
                "INSERT INTO encounters_fts (encounters_fts, rowid, text) VALUES ('delete', ?1, ?2)",
                params![seq, old_searchable],
            );
            for old_path in &old_shelves {
                tx.execute(
                    "UPDATE shelves SET item_count = MAX(0, item_count - 1) WHERE path = ?1",
                    params![old_path],
                )?;
            }
        }
        tx.execute(
            "DELETE FROM encounter_shelves WHERE seq = ?1",
            params![seq],
        )?;

        if tier != MemoryTier::Noise {
            tx.execute(
                "INSERT INTO encounters_fts (rowid, text) VALUES (?1, ?2)",
                params![seq, new_searchable],
            )?;
            let snippet: String = new_searchable.chars().take(120).collect();
            for (shelf_path, conf) in shelf_confidences {
                tx.execute(
                    "INSERT OR IGNORE INTO encounter_shelves (seq, shelf_path, confidence)
                     VALUES (?1, ?2, ?3)",
                    params![seq, shelf_path, conf],
                )?;
                tx.execute(
                    "UPDATE shelves SET item_count = item_count + 1, latest_hint = ?1 WHERE path = ?2",
                    params![snippet, shelf_path],
                )?;
            }

            let existing_facets: i64 = tx.query_row(
                "SELECT COUNT(*) FROM encounter_facets WHERE seq = ?1",
                params![seq],
                |r| r.get(0),
            )?;
            let bound_changed =
                bound_context.is_some() && bound_context != old_bound_context.as_deref();
            if existing_facets == 0 || bound_changed {
                tx.execute(
                    "DELETE FROM encounter_facets WHERE seq = ?1",
                    params![seq],
                )?;
                let facet_source = if new_base.trim().is_empty() {
                    new_searchable.as_str()
                } else {
                    new_base
                };
                for sf in split_atomic_facets(facet_source) {
                    let fid = Uuid::new_v4().to_string();
                    tx.execute(
                        "INSERT INTO encounter_facets (facet_id, seq, clause_index, text, shelf_path, valid_from, valid_until, superseded_by)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, NULL)",
                        params![
                            fid,
                            seq,
                            sf.clause_index as i64,
                            sf.text,
                            primary_shelf,
                            valid_from,
                        ],
                    )?;
                }
            } else {
                tx.execute(
                    "UPDATE encounter_facets SET shelf_path = ?1 WHERE seq = ?2 AND valid_until IS NULL",
                    params![primary_shelf, seq],
                )?;
            }

            if old_tier == MemoryTier::Noise || bound_changed {
                let entities = extract_entities(&new_searchable);
                for ent in &entities {
                    tx.execute(
                        "INSERT OR IGNORE INTO encounter_entities (entity, seq) VALUES (?1, ?2)",
                        params![ent, seq],
                    )?;
                }
                let terms = extract_terms(&new_searchable);
                let mut graph_terms = entities;
                for t in terms.iter().take(5) {
                    if !graph_terms.contains(t) {
                        graph_terms.push(t.clone());
                    }
                }
                graph_terms.truncate(5);
                for i in 0..graph_terms.len() {
                    for j in (i + 1)..graph_terms.len() {
                        let a = &graph_terms[i];
                        let b = &graph_terms[j];
                        for (x, y) in [(a, b), (b, a)] {
                            tx.execute(
                                "INSERT INTO synaptic_edges (term_a, term_b, weight, last_seen)
                                 VALUES (?1, ?2, 1.0, ?3)
                                 ON CONFLICT(term_a, term_b) DO UPDATE SET
                                   weight = weight + 1.0,
                                   last_seen = excluded.last_seen",
                                params![x, y, recorded_at],
                            )?;
                            new_synapses.push((x.clone(), y.clone(), 1.0));
                        }
                    }
                }
            }
        } else {
            tx.execute(
                "DELETE FROM encounter_facets WHERE seq = ?1",
                params![seq],
            )?;
        }

        tx.commit()?;

        if tier == MemoryTier::Noise {
            self.cortex.borrow_mut().remove_doc(encounter_id);
            if effective_bound.is_none() {
                self.immediate.borrow_mut().remove(encounter_id);
            } else {
                self.immediate
                    .borrow_mut()
                    .update_text(encounter_id, &new_searchable);
            }
        } else {
            let mut f_stmt = self.conn.prepare_cached(
                "SELECT text, valid_until FROM encounter_facets WHERE seq = ?1 ORDER BY clause_index",
            )?;
            let all_facets: Vec<(String, Option<String>)> = f_stmt
                .query_map(params![seq], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<std::result::Result<_, _>>()?;
            drop(f_stmt);
            let active_facets: Vec<String> = all_facets
                .iter()
                .filter(|(_, vu)| vu.is_none())
                .map(|(t, _)| t.clone())
                .collect();
            let has_superseded = all_facets.iter().any(|(_, vu)| vu.is_some());
            let cortex_base = if has_superseded && !active_facets.is_empty() {
                active_facets.join("; ")
            } else {
                new_base.to_string()
            };
            let cortex_text =
                compose_searchable_text_full(&cortex_base, resolved_context.as_deref(), &attachments);
            let terms = extract_terms(&cortex_text);
            let entities = extract_entities(&cortex_text);
            let trigrams: Vec<String> = extract_trigrams(&cortex_text).into_iter().take(64).collect();
            let simhash = simhash_64(&terms);
            let shelves: Vec<String> = shelf_confidences.iter().map(|(p, _)| p.clone()).collect();

            {
                let mut cortex = self.cortex.borrow_mut();
                cortex.upsert_doc(CortexDoc {
                    seq,
                    encounter_id: encounter_id.to_string(),
                    session_id: session_id.clone(),
                    namespace: namespace.clone(),
                    perspective: MemoryPerspective::from_str(&perspective_s),
                    speaker: speaker.clone(),
                    content_hash: content_hash.clone(),
                    text: cortex_text.clone(),
                    tier,
                    salience,
                    recorded_at: recorded_at.clone(),
                    valid_until: valid_until.clone(),
                    access_count,
                    last_accessed_at,
                    shelves,
                    entities,
                    terms: terms.clone(),
                    trigrams,
                    simhash,
                    active: valid_until.is_none(),
                });
                if !new_synapses.is_empty() {
                    cortex.add_synapses(&new_synapses);
                }
            }

            if valid_until.is_none() {
                if old_tier == MemoryTier::Noise && old_bound_context.is_none() {
                    self.immediate.borrow_mut().push(ImmediateEntry {
                        seq,
                        encounter_id: encounter_id.to_string(),
                        namespace,
                        session_id,
                        perspective: perspective_s,
                        speaker,
                        text: cortex_text,
                        tier,
                        recorded_epoch: parse_epoch_secs(&recorded_at),
                        recorded_at,
                        terms,
                    });
                } else {
                    self.immediate
                        .borrow_mut()
                        .update_text(encounter_id, &cortex_text);
                }
            }
        }

        Ok(())
    }

    /// Bump `access_count` and `last_accessed_at` for a batch of seqs (NREM replay).
    pub fn touch_access_by_seq(&self, seqs: &[i64], at: &str) -> Result<()> {
        if seqs.is_empty() {
            return Ok(());
        }
        let tx = self.conn.unchecked_transaction()?;
        for seq in seqs {
            tx.execute(
                "UPDATE encounters SET access_count = access_count + 1, last_accessed_at = ?1
                 WHERE seq = ?2",
                params![at, *seq],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Clear open session frames older than `cutoff`; returns rows removed.
    pub fn clear_stale_open_frames(&self, cutoff: &str) -> Result<usize> {
        let removed = self
            .conn
            .execute("DELETE FROM session_frames WHERE created_at < ?1", params![cutoff])?;
        Ok(removed)
    }

    /// Load the encounters feeding a sleep cycle: active, non-noise, in `namespace`,
    /// recorded at or after `since`, ascending by seq.
    pub fn load_sleep_window_encounters(
        &self,
        namespace: &str,
        since: &str,
    ) -> Result<Vec<crate::sleep_eval::SleepEncounter>> {
        let ns = normalize_ns(namespace);
        let mut stmt = self.conn.prepare(
            "SELECT e.seq, e.id, e.session_id, e.role, e.speaker, e.perspective, b.text,
                    e.recorded_at, e.tier, e.kind, e.salience
             FROM encounters e
             JOIN encounter_bodies b ON b.seq = e.seq
             WHERE e.deleted = 0 AND e.tier != 'noise' AND e.namespace = ?1
               AND e.recorded_at >= ?2
             ORDER BY e.seq ASC",
        )?;
        let rows = stmt
            .query_map(params![ns, since], |r| {
                Ok(crate::sleep_eval::SleepEncounter {
                    seq: r.get(0)?,
                    id: r.get(1)?,
                    session_id: r.get(2)?,
                    role: r.get(3)?,
                    speaker: r.get(4)?,
                    perspective: MemoryPerspective::from_str(&r.get::<_, String>(5)?),
                    text: r.get(6)?,
                    recorded_at: r.get(7)?,
                    tier: MemoryTier::from_str(&r.get::<_, String>(8)?),
                    kind: MemoryKind::from_str(&r.get::<_, String>(9)?),
                    salience: r.get(10)?,
                })
            })?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Load standing rules and safety allergies for the sleep governor.
    pub fn load_standing_rules(
        &self,
        namespace: &str,
    ) -> Result<Vec<crate::sleep_eval::SleepEncounter>> {
        let ns = normalize_ns(namespace);
        let mut stmt = self.conn.prepare(
            "SELECT e.seq, e.id, e.session_id, e.role, e.speaker, e.perspective, b.text,
                    e.recorded_at, e.tier, e.kind, e.salience
             FROM encounters e
             JOIN encounter_bodies b ON b.seq = e.seq
             WHERE e.deleted = 0 AND e.namespace = ?1 AND e.valid_until IS NULL
               AND (e.kind = 'rule' OR (e.kind = 'fact' AND lower(b.text) LIKE '%allerg%'))
             ORDER BY e.seq ASC",
        )?;
        let rows = stmt
            .query_map(params![ns], |r| {
                Ok(crate::sleep_eval::SleepEncounter {
                    seq: r.get(0)?,
                    id: r.get(1)?,
                    session_id: r.get(2)?,
                    role: r.get(3)?,
                    speaker: r.get(4)?,
                    perspective: MemoryPerspective::from_str(&r.get::<_, String>(5)?),
                    text: r.get(6)?,
                    recorded_at: r.get(7)?,
                    tier: MemoryTier::from_str(&r.get::<_, String>(8)?),
                    kind: MemoryKind::from_str(&r.get::<_, String>(9)?),
                    salience: r.get(10)?,
                })
            })?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Recent user-authored timestamps for the namespace, newest first.
    pub fn load_user_activity_timestamps(&self, namespace: &str, limit: usize) -> Result<Vec<String>> {
        let ns = normalize_ns(namespace);
        let mut stmt = self.conn.prepare(
            "SELECT recorded_at FROM encounters
             WHERE deleted = 0 AND namespace = ?1 AND perspective = 'user'
             ORDER BY seq DESC LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![ns, limit as i64], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// High-salience memories that have never been re-accessed: NREM replay candidates.
    pub fn list_neglected_high_salience_seqs(
        &self,
        namespace: &str,
        min_salience: f64,
        limit: usize,
    ) -> Result<Vec<i64>> {
        let ns = normalize_ns(namespace);
        let mut stmt = self.conn.prepare(
            "SELECT seq FROM encounters
             WHERE deleted = 0 AND namespace = ?1 AND access_count = 0
               AND salience >= ?2 AND tier != 'noise' AND valid_until IS NULL
             ORDER BY salience DESC, seq DESC LIMIT ?3",
        )?;
        let rows = stmt
            .query_map(params![ns, min_salience, limit as i64], |r| r.get::<_, i64>(0))?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Trait deltas applied in the namespace's most recent unrolled-back cycle.
    pub fn previous_cycle_trait_deltas(
        &self,
        namespace: &str,
    ) -> Result<std::collections::HashMap<String, f64>> {
        let ns = normalize_ns(namespace);
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT deltas_json FROM sleep_cycles
                 WHERE namespace = ?1 AND rolled_back = 0
                 ORDER BY finished_at DESC LIMIT 1",
                params![ns],
                |r| r.get(0),
            )
            .optional()?;
        let Some(raw) = raw else {
            return Ok(std::collections::HashMap::new());
        };
        let deltas: Vec<crate::sleep_eval::TraitDeltaProposal> =
            serde_json::from_str(&raw).unwrap_or_default();
        let mut out = std::collections::HashMap::new();
        for delta in deltas {
            out.insert(delta.trait_name, delta.delta);
        }
        Ok(out)
    }

    /// Recent non-empty daily digests recorded in the last `days` days.
    pub fn recent_daily_digests(
        &self,
        namespace: &str,
        days: i64,
    ) -> Result<Vec<String>> {
        let ns = normalize_ns(namespace);
        let since = (Utc::now() - chrono::Duration::days(days)).to_rfc3339();
        let mut stmt = self.conn.prepare(
            "SELECT daily_digest FROM sleep_cycles
             WHERE namespace = ?1 AND finished_at >= ?2 AND rolled_back = 0
               AND daily_digest IS NOT NULL AND daily_digest != ''
             ORDER BY finished_at DESC LIMIT 7",
        )?;
        let rows = stmt
            .query_map(params![ns, since], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Persist one sleep-cycle ledger row.
    pub fn save_sleep_cycle(
        &self,
        report: &crate::model::SleepCycleReport,
        started_at: &str,
        before_state_json: &str,
        after_state_json: &str,
        created_card_ids_json: &str,
        deltas_json: &str,
        lessons_json: &str,
    ) -> Result<()> {
        let ns = normalize_ns(&report.namespace);
        self.conn.execute(
            "INSERT INTO sleep_cycles (
                cycle_id, namespace, horizon, trigger, status, readiness, started_at, finished_at,
                encounters_evaluated, exchanges_evaluated, findings_count, injections_quarantined,
                secrets_redacted, replayed_encounters, passes_executed, used_jev, used_llm,
                llm_cost_usd, before_state_json, after_state_json, created_card_ids_json,
                deltas_json, lessons_json, daily_digest, weekly_digest, digest_encounter_id,
                rejected_count, oscillation_dampened, rolled_back, elapsed_ms
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17,
                       ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27, ?28, ?29, ?30)
             ON CONFLICT(cycle_id) DO UPDATE SET
               status = excluded.status,
               finished_at = excluded.finished_at,
               rolled_back = excluded.rolled_back",
            params![
                report.cycle_id,
                ns,
                report.horizon.as_str(),
                report.trigger.as_str(),
                report.status,
                serde_json::to_string(&report.readiness).unwrap_or_else(|_| String::from("{}")),
                started_at,
                started_at,
                report.encounters_evaluated as i64,
                report.exchanges_evaluated as i64,
                report.findings_count as i64,
                report.injections_quarantined as i64,
                report.secrets_redacted as i64,
                report.replayed_encounters as i64,
                report.passes_executed as i64,
                report.used_jev as i64,
                report.used_llm as i64,
                report.llm_cost_usd,
                before_state_json,
                after_state_json,
                created_card_ids_json,
                deltas_json,
                lessons_json,
                report.daily_digest,
                report.weekly_digest,
                report.digest_encounter_id,
                report.rejected_count as i64,
                report.oscillation_dampened as i64,
                report.rolled_back as i64,
                report.elapsed_ms,
            ],
        )?;
        Ok(())
    }

    /// Persist distilled lessons for a cycle (`INSERT OR REPLACE`).
    pub fn save_sleep_lessons(&self, lessons: &[SleepLesson]) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        for lesson in lessons {
            let ns = normalize_ns(&lesson.namespace);
            tx.execute(
                "INSERT OR REPLACE INTO sleep_lessons (
                    id, namespace, cycle_id, when_condition, lesson_text, confidence,
                    evidence_ids_json, created_at, active, alpha, beta, stage, validations,
                    contradictions
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                params![
                    lesson.id,
                    ns,
                    lesson.cycle_id,
                    lesson.when_condition,
                    lesson.lesson_text,
                    lesson.confidence,
                    serde_json::to_string(&lesson.evidence_ids).unwrap_or_else(|_| String::from("[]")),
                    lesson.created_at,
                    lesson.active as i64,
                    lesson.alpha,
                    lesson.beta,
                    lesson.stage.as_str(),
                    lesson.validations as i64,
                    lesson.contradictions as i64,
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// List historical sleep cycles, newest first, optionally scoped by namespace.
    pub fn list_sleep_cycles(
        &self,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SleepCycleSummary>> {
        let limit = limit.max(1) as i64;
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<SleepCycleSummary> {
            let deltas_raw: String = r.get(9)?;
            let lessons_raw: String = r.get(10)?;
            Ok(SleepCycleSummary {
                cycle_id: r.get(0)?,
                namespace: r.get(1)?,
                horizon: crate::circadian::SleepHorizon::from_str(&r.get::<_, String>(2)?),
                trigger: crate::circadian::SleepTrigger::from_str(&r.get::<_, String>(3)?),
                status: r.get(4)?,
                started_at: r.get(5)?,
                finished_at: r.get(6)?,
                encounters_evaluated: r.get::<_, i64>(7)? as usize,
                findings_count: r.get::<_, i64>(8)? as usize,
                deltas_applied: json_array_len(&deltas_raw),
                lessons_added: json_array_len(&lessons_raw),
                used_jev: r.get::<_, i64>(11)? != 0,
                used_llm: r.get::<_, i64>(12)? != 0,
                llm_cost_usd: r.get(13)?,
                daily_digest: r.get(14)?,
                weekly_digest: r.get(15)?,
                rolled_back: r.get::<_, i64>(16)? != 0,
            })
        };
        let rows = if let Some(raw_ns) = namespace {
            let ns = normalize_ns(raw_ns);
            let mut stmt = self.conn.prepare(
                "SELECT cycle_id, namespace, horizon, trigger, status, started_at, finished_at,
                        encounters_evaluated, findings_count, deltas_json,
                        lessons_json, used_jev, used_llm, llm_cost_usd,
                        daily_digest, weekly_digest, rolled_back
                 FROM sleep_cycles WHERE namespace = ?1
                 ORDER BY finished_at DESC, cycle_id DESC LIMIT ?2",
            )?;
            let collected = stmt
                .query_map(params![ns, limit], |r| map_row(r))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            collected
        } else {
            let mut stmt = self.conn.prepare(
                "SELECT cycle_id, namespace, horizon, trigger, status, started_at, finished_at,
                        encounters_evaluated, findings_count, deltas_json,
                        lessons_json, used_jev, used_llm, llm_cost_usd,
                        daily_digest, weekly_digest, rolled_back
                 FROM sleep_cycles ORDER BY finished_at DESC, cycle_id DESC LIMIT ?1",
            )?;
            let collected = stmt
                .query_map(params![limit], |r| map_row(r))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            collected
        };
        Ok(rows)
    }

    /// List active distilled lessons for a namespace, highest confidence first.
    pub fn list_active_sleep_lessons(
        &self,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SleepLesson>> {
        let limit = limit.max(1) as i64;
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<SleepLesson> {
            let evidence: String = r.get(6)?;
            Ok(SleepLesson {
                id: r.get(0)?,
                namespace: r.get(1)?,
                cycle_id: r.get(2)?,
                when_condition: r.get(3)?,
                lesson_text: r.get(4)?,
                confidence: r.get(5)?,
                evidence_ids: serde_json::from_str(&evidence).unwrap_or_default(),
                created_at: r.get(7)?,
                active: r.get::<_, i64>(8)? != 0,
                alpha: r.get(9)?,
                beta: r.get(10)?,
                posterior: {
                    let alpha: f64 = r.get(9)?;
                    let beta: f64 = r.get(10)?;
                    if alpha + beta > 0.0 {
                        alpha / (alpha + beta)
                    } else {
                        0.5
                    }
                },
                stage: crate::swr::LessonStage::from_str(&r.get::<_, String>(11)?),
                validations: r.get::<_, i64>(12)? as usize,
                contradictions: r.get::<_, i64>(13)? as usize,
            })
        };
        let select_cols = "id, namespace, cycle_id, when_condition, lesson_text, confidence,
                           evidence_ids_json, created_at, active, alpha, beta, stage,
                           validations, contradictions";
        let rows = if let Some(raw_ns) = namespace {
            let ns = normalize_ns(raw_ns);
            let mut stmt = self.conn.prepare(&format!(
                "SELECT {select_cols}
                 FROM sleep_lessons
                 WHERE namespace = ?1 AND active = 1 AND stage IN ('active', 'core_habit')
                 ORDER BY CASE WHEN stage = 'core_habit' THEN 0 ELSE 1 END ASC,
                          (alpha / (alpha + beta)) DESC, created_at DESC
                 LIMIT ?2"
            ))?;
            let collected = stmt
                .query_map(params![ns, limit], |r| map_row(r))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            collected
        } else {
            let mut stmt = self.conn.prepare(&format!(
                "SELECT {select_cols}
                 FROM sleep_lessons
                 WHERE active = 1 AND stage IN ('active', 'core_habit')
                 ORDER BY CASE WHEN stage = 'core_habit' THEN 0 ELSE 1 END ASC,
                          (alpha / (alpha + beta)) DESC, created_at DESC
                 LIMIT ?1"
            ))?;
            let collected = stmt
                .query_map(params![limit], |r| map_row(r))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            collected
        };
        Ok(rows)
    }

    /// Load every non-retired lesson for nightly Bayesian evaluation.
    pub fn list_bayesian_sleep_lessons(
        &self,
        namespace: &str,
    ) -> Result<Vec<crate::swr::BayesianLessonState>> {
        let ns = normalize_ns(namespace);
        let mut stmt = self.conn.prepare(
            "SELECT id, when_condition, lesson_text, alpha, beta, stage, validations,
                    contradictions
             FROM sleep_lessons
             WHERE namespace = ?1 AND active = 1 AND stage != 'retired'
             ORDER BY created_at ASC, id ASC",
        )?;
        let rows = stmt
            .query_map(params![ns], |r| {
                let alpha: f64 = r.get(3)?;
                let beta: f64 = r.get(4)?;
                let posterior = if alpha + beta > 0.0 {
                    alpha / (alpha + beta)
                } else {
                    0.5
                };
                Ok(crate::swr::BayesianLessonState {
                    id: r.get(0)?,
                    when_condition: r.get(1)?,
                    lesson_text: r.get(2)?,
                    alpha,
                    beta,
                    posterior,
                    stage: crate::swr::LessonStage::from_str(&r.get::<_, String>(5)?),
                    validations: r.get::<_, i64>(6)? as usize,
                    contradictions: r.get::<_, i64>(7)? as usize,
                })
            })?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Persist updated Bayesian belief + lifecycle stage for one lesson.
    pub fn update_sleep_lesson_bayesian(
        &self,
        lesson: &crate::swr::BayesianLessonState,
    ) -> Result<()> {
        let retired = lesson.stage == crate::swr::LessonStage::Retired;
        self.conn.execute(
            "UPDATE sleep_lessons
             SET alpha = ?1, beta = ?2, stage = ?3, validations = ?4, contradictions = ?5,
                 active = ?6
             WHERE id = ?7",
            params![
                lesson.alpha,
                lesson.beta,
                lesson.stage.as_str(),
                lesson.validations as i64,
                lesson.contradictions as i64,
                if retired { 0i64 } else { 1i64 },
                lesson.id,
            ],
        )?;
        Ok(())
    }

    /// Load active non-noise encounters flattened for SWR discovery.
    pub fn load_swr_encounters(
        &self,
        namespace: &str,
        limit: usize,
    ) -> Result<Vec<crate::swr::SwrEncounter>> {
        let ns = normalize_ns(namespace);
        let mut stmt = self.conn.prepare(
            "SELECT e.seq, e.id, e.session_id, b.text, e.recorded_at, e.kind, e.salience
             FROM encounters e
             JOIN encounter_bodies b ON b.seq = e.seq
             WHERE e.deleted = 0 AND e.valid_until IS NULL AND e.tier != 'noise'
               AND e.namespace = ?1
             ORDER BY e.seq DESC LIMIT ?2",
        )?;
        let base = stmt
            .query_map(params![ns, limit as i64], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, f64>(6)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let mut out: Vec<crate::swr::SwrEncounter> = Vec::with_capacity(base.len());
        for (seq, id, session_id, text, recorded_at, kind_str, salience) in base {
            let mut shelves_stmt = self
                .conn
                .prepare("SELECT shelf_path FROM encounter_shelves WHERE seq = ?1")?;
            let shelves = shelves_stmt
                .query_map(params![seq], |r| r.get::<_, String>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let mut entities_stmt = self.conn.prepare(
                "SELECT entity FROM encounter_entities WHERE seq = ?1 ORDER BY entity ASC",
            )?;
            let entities = entities_stmt
                .query_map(params![seq], |r| r.get::<_, String>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            out.push(crate::swr::SwrEncounter {
                seq,
                id,
                session_id,
                text,
                recorded_at,
                shelves,
                entities,
                kind_str,
                salience,
            });
        }
        out.reverse();
        Ok(out)
    }

    /// Persist discovered SWR insights for one cycle (`INSERT OR REPLACE`).
    pub fn save_sleep_insights(
        &self,
        cycle_id: &str,
        insights: &[crate::swr::DreamInsight],
    ) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        for insight in insights {
            let ns = normalize_ns(&insight.namespace);
            tx.execute(
                "INSERT OR REPLACE INTO sleep_insights (
                    id, namespace, cycle_id, kind, confidence, title, summary, date_anchor,
                    evidence_ids_json, shelves_json, created_at, active
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 1)",
                params![
                    insight.id,
                    ns,
                    cycle_id,
                    insight.kind.as_str(),
                    insight.confidence,
                    insight.title,
                    insight.summary,
                    insight.date_anchor,
                    serde_json::to_string(&insight.evidence_ids)
                        .unwrap_or_else(|_| String::from("[]")),
                    serde_json::to_string(&insight.shelves)
                        .unwrap_or_else(|_| String::from("[]")),
                    insight.created_at,
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// List active SWR insights, newest first, optionally scoped by namespace.
    pub fn list_sleep_insights(
        &self,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::swr::DreamInsight>> {
        let limit = limit.max(1) as i64;
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<crate::swr::DreamInsight> {
            let evidence: String = r.get(8)?;
            let shelves: String = r.get(9)?;
            Ok(crate::swr::DreamInsight {
                id: r.get(0)?,
                namespace: r.get(1)?,
                kind: crate::swr::DreamInsightKind::from_str(&r.get::<_, String>(2)?),
                confidence: r.get(3)?,
                title: r.get(4)?,
                summary: r.get(5)?,
                date_anchor: r.get(6)?,
                evidence_ids: serde_json::from_str(&evidence).unwrap_or_default(),
                shelves: serde_json::from_str(&shelves).unwrap_or_default(),
                created_at: r.get(7)?,
            })
        };
        let select_cols = "id, namespace, kind, confidence, title, summary, date_anchor,
                           created_at, evidence_ids_json, shelves_json";
        let rows = if let Some(raw_ns) = namespace {
            let ns = normalize_ns(raw_ns);
            let mut stmt = self.conn.prepare(&format!(
                "SELECT {select_cols} FROM sleep_insights
                 WHERE active = 1 AND namespace = ?1
                 ORDER BY created_at DESC, id ASC LIMIT ?2"
            ))?;
            let collected = stmt
                .query_map(params![ns, limit], |r| map_row(r))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            collected
        } else {
            let mut stmt = self.conn.prepare(&format!(
                "SELECT {select_cols} FROM sleep_insights
                 WHERE active = 1
                 ORDER BY created_at DESC, id ASC LIMIT ?1"
            ))?;
            let collected = stmt
                .query_map(params![limit], |r| map_row(r))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            collected
        };
        Ok(rows)
    }

    /// Persist the morning briefing for a namespace.
    pub fn save_morning_briefing(
        &self,
        cycle_id: &str,
        briefing: &crate::swr::MorningBriefing,
    ) -> Result<()> {
        let ns = normalize_ns(&briefing.namespace);
        let json = serde_json::to_string(briefing)?;
        self.conn.execute(
            "INSERT INTO sleep_briefings (namespace, cycle_id, briefing_json, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(namespace) DO UPDATE SET
               cycle_id = excluded.cycle_id,
               briefing_json = excluded.briefing_json,
               updated_at = excluded.updated_at",
            params![ns, cycle_id, json, briefing.generated_at],
        )?;
        Ok(())
    }

    /// Load the most recent morning briefing for a namespace.
    pub fn get_morning_briefing(
        &self,
        namespace: &str,
    ) -> Result<Option<crate::swr::MorningBriefing>> {
        let ns = normalize_ns(namespace);
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT briefing_json FROM sleep_briefings WHERE namespace = ?1",
                params![ns],
                |r| r.get(0),
            )
            .optional()?;
        Ok(raw.and_then(|s| serde_json::from_str(&s).ok()))
    }

    /// SHY synaptic homeostasis: gentle overnight downscaling that spares core memory.
    pub fn run_synaptic_homeostasis(
        &self,
        namespace: &str,
        now: &str,
    ) -> Result<crate::swr::HomeostasisReport> {
        let ns = normalize_ns(namespace);
        let now_dt = DateTime::parse_from_rfc3339(now.trim())
            .map(|d| d.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now());
        let cutoff_14d = (now_dt - chrono::Duration::days(14)).to_rfc3339();
        let cutoff_7d = (now_dt - chrono::Duration::days(7)).to_rfc3339();

        let edges_downscaled = self.conn.execute(
            "UPDATE synaptic_edges SET weight = weight * 0.90 WHERE last_seen < ?1",
            params![cutoff_14d],
        )?;
        let edges_pruned = self.conn.execute(
            "DELETE FROM synaptic_edges WHERE weight < 0.25",
            [],
        )?;
        let passing_decayed = self.conn.execute(
            "UPDATE encounters
             SET salience = MAX(0.15, salience * 0.96)
             WHERE deleted = 0 AND valid_until IS NULL AND tier = 'passing'
               AND access_count = 0 AND recorded_at < ?1 AND salience > 0.15
               AND namespace = ?2",
            params![cutoff_7d, ns],
        )?;
        let core_protected: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM encounters
             WHERE deleted = 0 AND valid_until IS NULL AND namespace = ?1
               AND (tier = 'core' OR access_count >= 1)",
            params![ns],
            |r| r.get(0),
        )?;
        Ok(crate::swr::HomeostasisReport {
            edges_downscaled,
            edges_pruned,
            passing_decayed,
            core_protected: core_protected as usize,
        })
    }

    /// Load the persisted sleep schedule for a namespace (default when absent).
    pub fn get_sleep_schedule(&self, namespace: &str) -> Result<crate::circadian::SleepScheduleConfig> {
        let ns = normalize_ns(namespace);
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT config_json FROM sleep_schedules WHERE namespace = ?1",
                params![ns],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(raw) = raw {
            let mut cfg: crate::circadian::SleepScheduleConfig =
                serde_json::from_str(&raw).unwrap_or_default();
            cfg.namespace = ns.to_string();
            Ok(cfg)
        } else {
            let mut cfg = crate::circadian::SleepScheduleConfig::default();
            cfg.namespace = ns.to_string();
            Ok(cfg)
        }
    }

    /// Persist the sleep schedule for a namespace.
    pub fn save_sleep_schedule(
        &self,
        config: &crate::circadian::SleepScheduleConfig,
    ) -> Result<()> {
        let ns = normalize_ns(&config.namespace);
        let mut normalized = config.clone();
        normalized.namespace = ns.to_string();
        let json = serde_json::to_string(&normalized)?;
        self.conn.execute(
            "INSERT INTO sleep_schedules (namespace, config_json, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(namespace) DO UPDATE SET
               config_json = excluded.config_json,
               updated_at = excluded.updated_at",
            params![ns, json, normalized.updated_at],
        )?;
        Ok(())
    }

    /// List every namespace that has stored encounters or a persisted sleep schedule.
    pub fn list_active_namespaces(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT namespace FROM encounters
             UNION SELECT DISTINCT namespace FROM sleep_schedules
             ORDER BY namespace ASC",
        )?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        let mut namespaces = Vec::new();
        for row in rows {
            let ns = row?;
            if !ns.trim().is_empty() {
                namespaces.push(ns);
            }
        }
        if namespaces.is_empty() {
            namespaces.push("default".to_string());
        }
        Ok(namespaces)
    }

    /// Fetch the raw persisted cycle ledger for rollback.
    pub fn rollback_sleep_cycle_records(
        &self,
        cycle_id: &str,
    ) -> Result<Option<(String, String, String, String)>> {
        let row: Option<(String, String, String, String)> = self
            .conn
            .query_row(
                "SELECT namespace, before_state_json, created_card_ids_json,
                        CAST(rolled_back AS TEXT)
                 FROM sleep_cycles WHERE cycle_id = ?1",
                params![cycle_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        let Some(row) = row else {
            return Ok(None);
        };

        // Deactivate insights and briefings this cycle produced.
        let _ = self.conn.execute(
            "UPDATE sleep_insights SET active = 0 WHERE cycle_id = ?1",
            params![cycle_id],
        );
        let _ = self.conn.execute(
            "DELETE FROM sleep_briefings WHERE cycle_id = ?1",
            params![cycle_id],
        );

        // Drop anticipatory intentions filed by this cycle.
        let source = format!("sleep-cycle:{cycle_id}");
        let _ = self.conn.execute(
            "DELETE FROM prospective_intentions WHERE source_encounter_id = ?1",
            params![source],
        );
        self.prospective.borrow_mut().remove_by_source(&source);

        Ok(Some(row))
    }

    /// Resolve a full `cycle_id` from an exact match or a unique prefix.
    pub fn resolve_sleep_cycle_id(&self, id_or_prefix: &str) -> Result<Option<String>> {
        let needle = id_or_prefix.trim();
        if needle.is_empty() {
            return Ok(None);
        }
        let exact: Option<String> = self
            .conn
            .query_row(
                "SELECT cycle_id FROM sleep_cycles WHERE cycle_id = ?1",
                params![needle],
                |r| r.get(0),
            )
            .optional()?;
        if exact.is_some() {
            return Ok(exact);
        }
        let pattern = format!("{needle}%");
        let mut stmt = self
            .conn
            .prepare("SELECT cycle_id FROM sleep_cycles WHERE cycle_id LIKE ?1 LIMIT 2")?;
        let matches = stmt
            .query_map(params![pattern], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if matches.len() == 1 {
            Ok(matches.into_iter().next())
        } else {
            Ok(None)
        }
    }

    /// Mark one cycle rolled back.
    pub fn mark_sleep_cycle_rolled_back(&self, cycle_id: &str) -> Result<bool> {
        let updated = self.conn.execute(
            "UPDATE sleep_cycles SET rolled_back = 1 WHERE cycle_id = ?1",
            params![cycle_id],
        )?;
        Ok(updated > 0)
    }

    /// Deactivate every lesson created by one cycle; returns rows touched.
    pub fn deactivate_cycle_lessons(&self, cycle_id: &str) -> Result<usize> {
        let updated = self.conn.execute(
            "UPDATE sleep_lessons SET active = 0 WHERE cycle_id = ?1 AND active = 1",
            params![cycle_id],
        )?;
        Ok(updated)
    }

    /// Read the last daily/weekly sleep timestamps for a namespace.
    pub fn last_sleep_timestamps(
        &self,
        namespace: &str,
    ) -> Result<(Option<String>, Option<String>)> {
        let ns = normalize_ns(namespace);
        let row: Option<(Option<String>, Option<String>)> = self
            .conn
            .query_row(
                "SELECT
                    MAX(CASE WHEN horizon IN ('daily','full') THEN finished_at END),
                    MAX(CASE WHEN horizon IN ('weekly','full') THEN finished_at END)
                 FROM sleep_cycles WHERE namespace = ?1 AND rolled_back = 0",
                params![ns],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        Ok(row.unwrap_or((None, None)))
    }

    pub fn counts(
        &self,
    ) -> Result<(usize, usize, usize, usize, usize, usize, usize, usize, usize)> {
        let total: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM encounters WHERE deleted = 0",
            [],
            |r| r.get(0),
        )?;
        let active: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM encounters WHERE deleted = 0 AND tier != 'noise' AND valid_until IS NULL",
            [],
            |r| r.get(0),
        )?;
        let active_facets: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM encounter_facets f JOIN encounters e ON e.seq = f.seq WHERE e.deleted = 0 AND f.valid_until IS NULL",
            [],
            |r| r.get(0),
        )?;
        let noise: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM encounters WHERE deleted = 0 AND tier = 'noise'",
            [],
            |r| r.get(0),
        )?;
        let passing: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM encounters WHERE deleted = 0 AND tier = 'passing' AND valid_until IS NULL",
            [],
            |r| r.get(0),
        )?;
        let core: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM encounters WHERE deleted = 0 AND tier = 'core' AND valid_until IS NULL",
            [],
            |r| r.get(0),
        )?;
        let vaults: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM vaults", [], |r| r.get(0))?;
        let shelves: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM shelves", [], |r| r.get(0))?;
        let active_intentions: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM prospective_intentions WHERE status = 'active'",
            [],
            |r| r.get(0),
        )?;
        Ok((
            total as usize,
            active as usize,
            active_facets as usize,
            noise as usize,
            passing as usize,
            core as usize,
            vaults as usize,
            shelves as usize,
            active_intentions as usize,
        ))
    }

    pub fn stats_with_jev(
        &self,
        live_calls: usize,
        cache_hits: usize,
        input_tokens: u64,
        cost_usd: f64,
        avg_latency_ms: f64,
    ) -> Result<LibraryStats> {
        let (total, active, active_facets, noise, passing, core, vaults, shelves, active_intentions) =
            self.counts()?;
        let embedded_memories: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM encounter_embeddings", [], |r| r.get(0))?;
        let consolidated_bridges: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM consolidated_links", [], |r| r.get(0))?;
        let entity_profiles: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM entity_profiles", [], |r| r.get(0))?;
        let (
            duplicates_reinforced,
            secrets_redacted,
            secrets_blocked,
            corefs_resolved,
            offline_supersedes,
            chunks_created,
        ) = self.ingress_metrics_snapshot()?;
        let sleep_cycles_total: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM sleep_cycles", [], |r| r.get(0))?;
        let sleep_lessons_active: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM sleep_lessons WHERE active = 1",
            [],
            |r| r.get(0),
        )?;
        let sleep_insights_total: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM sleep_insights WHERE active = 1",
            [],
            |r| r.get(0),
        )?;
        Ok(LibraryStats {
            total_encounters: total,
            active_memories: active,
            active_facets,
            noise_skipped: noise,
            passing_memories: passing,
            core_memories: core,
            vaults,
            shelves,
            jev_live_calls: live_calls,
            jev_cache_hits: cache_hits,
            jev_input_tokens: input_tokens,
            jev_estimated_cost_usd: cost_usd,
            avg_jev_latency_ms: avg_latency_ms,
            active_intentions,
            pending_async_jobs: 0,
            completed_async_jobs: 0,
            embedded_memories: embedded_memories as usize,
            consolidated_bridges: consolidated_bridges as usize,
            entity_profiles: entity_profiles as usize,
            duplicates_reinforced,
            secrets_redacted,
            secrets_blocked,
            corefs_resolved,
            offline_supersedes,
            chunks_created,
            sleep_cycles_total: sleep_cycles_total as usize,
            sleep_lessons_active: sleep_lessons_active as usize,
            sleep_insights_total: sleep_insights_total as usize,
        })
    }
}

#[cfg(test)]
mod sleep_wiring_tests {
    use super::*;
    use crate::model::SleepLesson;
    use crate::swr::{BayesianLessonState, DreamInsight, DreamInsightKind, LessonStage};

    fn lesson(id: &str, stage: LessonStage, alpha: f64, beta: f64) -> SleepLesson {
        SleepLesson {
            id: id.to_string(),
            namespace: "default".into(),
            cycle_id: "c1".into(),
            when_condition: "when coding".into(),
            lesson_text: "be direct".into(),
            confidence: 0.9,
            evidence_ids: vec!["e1".into()],
            created_at: "2026-01-01T00:00:00Z".into(),
            active: true,
            alpha,
            beta,
            posterior: alpha / (alpha + beta),
            stage,
            validations: 0,
            contradictions: 0,
        }
    }

    #[test]
    fn lessons_persist_bayesian_columns_and_filter_stages() {
        let store = MemoryStore::open_in_memory().unwrap();
        store
            .save_sleep_lessons(&[
                lesson("core", LessonStage::CoreHabit, 5.0, 1.0),
                lesson("act", LessonStage::Active, 2.0, 1.0),
                lesson("hyp", LessonStage::Hypothesis, 1.5, 1.0),
            ])
            .unwrap();

        let active = store.list_active_sleep_lessons(Some("default"), 10).unwrap();
        // Hypothesis lessons are excluded from the active listing.
        assert_eq!(active.len(), 2);
        // Core habit sorts ahead of active, and preserves alpha/beta.
        assert_eq!(active[0].stage, LessonStage::CoreHabit);
        assert!((active[0].alpha - 5.0).abs() < 1e-9);

        let bayes = store.list_bayesian_sleep_lessons("default").unwrap();
        assert_eq!(bayes.len(), 3);
    }

    #[test]
    fn retired_lesson_is_deactivated() {
        let store = MemoryStore::open_in_memory().unwrap();
        store
            .save_sleep_lessons(&[lesson("l1", LessonStage::Active, 2.0, 1.0)])
            .unwrap();
        let mut state = BayesianLessonState {
            id: "l1".into(),
            when_condition: "when coding".into(),
            lesson_text: "be direct".into(),
            alpha: 1.0,
            beta: 3.0,
            posterior: 0.25,
            stage: LessonStage::Retired,
            validations: 0,
            contradictions: 2,
        };
        store.update_sleep_lesson_bayesian(&state).unwrap();
        let active = store.list_active_sleep_lessons(Some("default"), 10).unwrap();
        assert!(active.is_empty());
        state.stage = LessonStage::Retired;
        assert!(store.list_bayesian_sleep_lessons("default").unwrap().is_empty());
    }

    #[test]
    fn insights_and_briefing_round_trip_and_rollback() {
        let store = MemoryStore::open_in_memory().unwrap();
        let insight = DreamInsight {
            id: "i1".into(),
            namespace: "default".into(),
            kind: DreamInsightKind::ScheduleConflict,
            confidence: 0.9,
            title: "Conflict".into(),
            summary: "two things".into(),
            date_anchor: Some("2026-03-14".into()),
            evidence_ids: vec!["a".into(), "b".into()],
            shelves: vec!["s".into()],
            created_at: "2026-03-10T02:00:00Z".into(),
        };
        store.save_sleep_insights("cyc", std::slice::from_ref(&insight)).unwrap();
        let listed = store.list_sleep_insights(Some("default"), 10).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].kind, DreamInsightKind::ScheduleConflict);

        let briefing = crate::swr::compile_morning_briefing(
            "default",
            "2026-03-10T02:00:00Z",
            vec!["flight".into()],
            std::slice::from_ref(&insight),
            vec![],
            vec![],
            250,
        );
        store.save_morning_briefing("cyc", &briefing).unwrap();
        assert!(store.get_morning_briefing("default").unwrap().is_some());

        // Rollback requires a sleep_cycles row; insert a minimal one.
        store
            .conn
            .execute(
                "INSERT INTO sleep_cycles (
                    cycle_id, namespace, horizon, trigger, status, readiness, started_at,
                    finished_at, before_state_json, after_state_json, created_card_ids_json,
                    deltas_json, lessons_json) VALUES (
                    'cyc','default','daily','manual','completed','{}','t','t','{}','{}','[]','[]','[]')",
                [],
            )
            .unwrap();
        assert!(store.rollback_sleep_cycle_records("cyc").unwrap().is_some());
        assert!(store.list_sleep_insights(Some("default"), 10).unwrap().is_empty());
        assert!(store.get_morning_briefing("default").unwrap().is_none());
    }

    #[test]
    fn homeostasis_spares_core_and_decays_only_unaccessed_passing() {
        let store = MemoryStore::open_in_memory().unwrap();
        // Insert a stale passing encounter, an accessed one, and a core one.
        store
            .conn
            .execute(
                "INSERT INTO encounters (id, session_id, namespace, role, speaker, perspective,
                    recorded_at, tier, kind, salience, valid_from, access_count)
                 VALUES ('p','s','default','user','u','user','2020-01-01T00:00:00Z','passing','fact',1.0,'2020-01-01T00:00:00Z',0),
                        ('p2','s','default','user','u','user','2020-01-01T00:00:00Z','passing','fact',1.0,'2020-01-01T00:00:00Z',3),
                        ('c','s','default','user','u','user','2020-01-01T00:00:00Z','core','fact',1.0,'2020-01-01T00:00:00Z',0)",
                [],
            )
            .unwrap();
        let report = store
            .run_synaptic_homeostasis("default", "2026-01-01T00:00:00Z")
            .unwrap();
        assert_eq!(report.passing_decayed, 1);
        assert!(report.core_protected >= 2);
        let p_salience: f64 = store
            .conn
            .query_row("SELECT salience FROM encounters WHERE id = 'p'", [], |r| r.get(0))
            .unwrap();
        assert!(p_salience < 1.0);
        let p2_salience: f64 = store
            .conn
            .query_row("SELECT salience FROM encounters WHERE id = 'p2'", [], |r| r.get(0))
            .unwrap();
        assert!((p2_salience - 1.0).abs() < 1e-9);
    }
}
