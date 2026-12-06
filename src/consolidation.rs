//! Offline consolidation pass: cross-session bridge discovery, Hebbian synapse
//! reinforcement, and durable entity-profile compilation.
//!
//! Pure Rust / zero external API calls. Operates strictly within one namespace
//! at a time so multi-tenant corpora never leak bridges or profiles across
//! tenants.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use chrono::Utc;
use rusqlite::params;

use crate::error::Result;
use crate::index::{extract_entities, extract_terms};
use crate::model::ConsolidationReport;
use crate::store::MemoryStore;

/// One scanned encounter row used to build namespace-local statistics.
struct ScannedEncounter {
    seq: i64,
    encounter_id: String,
    session_id: String,
    text: String,
    entities: Vec<String>,
    terms: Vec<String>,
}

const MAX_BRIDGES_PER_ENCOUNTER: usize = 4;
const MAX_POSTING_SCAN: usize = 64;
const MAX_SYNAPSE_TOKENS: usize = 3;
const SYNAPSE_WEIGHT: f32 = 0.65;
const MAX_ENTITY_PROFILES: usize = 64;
const MAX_FACTS_PER_ENTITY: usize = 6;
const MAX_FACT_CHARS: usize = 220;
const MAX_LINKED_IDS: usize = 12;

/// Run a consolidation pass over active, non-noise encounters.
pub fn run_consolidation(
    store: &MemoryStore,
    namespace: Option<&str>,
) -> Result<ConsolidationReport> {
    let started = Instant::now();

    // 1. Load active, non-noise encounters ordered by (namespace, seq ASC).
    let mut rows: Vec<(String, ScannedEncounter)> = Vec::new();
    {
        let conn = store.conn();
        let mut stmt = conn.prepare(
            "SELECT e.namespace, e.seq, e.id, e.session_id,
                    CASE
                      WHEN EXISTS (
                        SELECT 1 FROM encounter_facets f2
                        WHERE f2.seq = e.seq AND f2.valid_until IS NOT NULL
                      )
                      THEN (
                        SELECT group_concat(f.text, '; ')
                        FROM encounter_facets f
                        WHERE f.seq = e.seq AND f.valid_until IS NULL
                      )
                      ELSE COALESCE(e.bound_context, b.text)
                    END
             FROM encounters e
             JOIN encounter_bodies b ON b.seq = e.seq
             WHERE e.deleted = 0 AND e.tier != 'noise' AND e.valid_until IS NULL
               AND (?1 IS NULL OR e.namespace = ?1)
             ORDER BY e.namespace ASC, e.seq ASC",
        )?;
        let mapped = stmt.query_map(params![namespace], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, Option<String>>(4)?,
            ))
        })?;
        for row in mapped {
            let (ns, seq, id, session_id, text_opt) = row?;
            let text = text_opt.unwrap_or_default();
            if text.trim().is_empty() {
                continue;
            }
            let mut entities = extract_entities(&text);
            entities.sort();
            entities.dedup();
            let mut terms = extract_terms(&text);
            terms.sort();
            terms.dedup();
            rows.push((
                ns,
                ScannedEncounter {
                    seq,
                    encounter_id: id,
                    session_id,
                    text,
                    entities,
                    terms,
                },
            ));
        }
    }

    let encounters_scanned = rows.len();

    // 2. Group by namespace.
    let mut by_ns: HashMap<String, Vec<ScannedEncounter>> = HashMap::new();
    for (ns, enc) in rows {
        by_ns.entry(ns).or_default().push(enc);
    }

    let now = Utc::now().to_rfc3339();
    let mut bridges_created = 0usize;
    let mut synapses_reinforced = 0usize;
    let mut entity_profiles_updated = 0usize;
    let mut namespaces_processed = 0usize;

    let conn = store.conn();

    for (ns, encounters) in &by_ns {
        if encounters.len() < 2 {
            continue;
        }
        let n_ns = encounters.len();

        // Namespace-local inverted index over both entities and terms.
        let mut postings: HashMap<String, Vec<u32>> = HashMap::new();
        let mut entity_set: HashSet<&str> = HashSet::new();
        for (idx, enc) in encounters.iter().enumerate() {
            for ent in &enc.entities {
                entity_set.insert(ent.as_str());
            }
            let mut local: HashSet<&str> = HashSet::new();
            for tok in enc.entities.iter().chain(enc.terms.iter()) {
                local.insert(tok.as_str());
            }
            for tok in local {
                let list = postings.entry(tok.to_string()).or_default();
                if list.len() < MAX_POSTING_SCAN {
                    list.push(idx as u32);
                }
            }
        }

        let df_of = |tok: &str| -> usize { postings.get(tok).map(|v| v.len()).unwrap_or(0) };
        let hub_cap = ((n_ns as f64 * 0.10).ceil() as usize).max(12);
        let is_useful = |tok: &str| -> bool {
            let df = df_of(tok);
            df >= 2 && df <= hub_cap
        };

        // Cross-session pair accumulation.
        struct PairAccum {
            shared_count: usize,
            idf_sum: f64,
            has_rare_entity: bool,
        }
        let mut pairs: HashMap<(i64, i64), PairAccum> = HashMap::new();

        for tok in postings.keys() {
            if !is_useful(tok) {
                continue;
            }
            let df = df_of(tok);
            let idf = (((n_ns as f64 - df as f64 + 0.5) / (df as f64 + 0.5)) + 1.0)
                .ln()
                .max(0.05);
            let rare_entity = entity_set.contains(tok.as_str()) && df <= 8;
            let list = &postings[tok];
            for i in 0..list.len() {
                for j in (i + 1)..list.len() {
                    let ia = list[i] as usize;
                    let ib = list[j] as usize;
                    if ia == ib {
                        continue;
                    }
                    if encounters[ia].session_id == encounters[ib].session_id {
                        continue;
                    }
                    let (a, b) = (encounters[ia].seq, encounters[ib].seq);
                    let key = if a < b { (a, b) } else { (b, a) };
                    let entry = pairs.entry(key).or_insert(PairAccum {
                        shared_count: 0,
                        idf_sum: 0.0,
                        has_rare_entity: false,
                    });
                    entry.shared_count += 1;
                    entry.idf_sum += idf;
                    entry.has_rare_entity |= rare_entity;
                }
            }
        }

        // Qualify pairs and resolve bridge weights.
        let mut qualified: Vec<(i64, i64, f64)> = Vec::new();
        for ((a, b), acc) in &pairs {
            let qualifies =
                acc.shared_count >= 2 || (acc.has_rare_entity && acc.shared_count >= 1);
            if !qualifies {
                continue;
            }
            let weight =
                (0.55 + 0.40 * (acc.idf_sum / (2.0 + acc.idf_sum))).clamp(0.55, 0.95);
            qualified.push((*a, *b, weight));
        }
        qualified.sort_by(|x, y| {
            y.2.partial_cmp(&x.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| x.0.cmp(&y.0))
                .then_with(|| x.1.cmp(&y.1))
        });

        // Keep the top 4 strongest bridges per encounter (pairs deduplicated).
        let mut per_enc_count: HashMap<i64, usize> = HashMap::new();
        let mut chosen_bridges: Vec<(i64, i64, f64)> = Vec::new();
        for (a, b, w) in qualified {
            let ca = *per_enc_count.get(&a).unwrap_or(&0);
            let cb = *per_enc_count.get(&b).unwrap_or(&0);
            if ca >= MAX_BRIDGES_PER_ENCOUNTER || cb >= MAX_BRIDGES_PER_ENCOUNTER {
                continue;
            }
            *per_enc_count.entry(a).or_insert(0) += 1;
            *per_enc_count.entry(b).or_insert(0) += 1;
            chosen_bridges.push((a, b, w));
        }

        // Persist bridges in a single transaction.
        {
            let tx = conn.unchecked_transaction()?;
            {
                let mut stmt = tx.prepare(
                    "INSERT INTO consolidated_links
                       (namespace, from_seq, to_seq, weight, reason, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                     ON CONFLICT(namespace, from_seq, to_seq) DO UPDATE SET
                       weight = excluded.weight,
                       reason = excluded.reason,
                       updated_at = excluded.updated_at",
                )?;
                for (a, b, w) in &chosen_bridges {
                    stmt.execute(params![
                        ns,
                        a,
                        b,
                        w,
                        "cross-session lexical bridge",
                        now
                    ])?;
                }
            }
            tx.commit()?;
        }
        bridges_created += chosen_bridges.len();

        // Push bridges into per-namespace PPR and reinforce cross-session synapses.
        if !chosen_bridges.is_empty() {
            let mut seq_to_enc: HashMap<i64, &ScannedEncounter> = HashMap::new();
            for e in encounters {
                seq_to_enc.insert(e.seq, e);
            }
            let shared_tokens = |a: &ScannedEncounter, b: &ScannedEncounter| -> Vec<String> {
                let b_set: HashSet<&str> = b
                    .terms
                    .iter()
                    .chain(b.entities.iter())
                    .map(|s| s.as_str())
                    .collect();
                let mut out: Vec<(String, usize)> = Vec::new();
                let mut seen: HashSet<&str> = HashSet::new();
                for tok in a.terms.iter().chain(a.entities.iter()) {
                    if !seen.insert(tok.as_str()) {
                        continue;
                    }
                    if b_set.contains(tok.as_str()) && is_useful(tok) {
                        out.push((tok.clone(), df_of(tok)));
                    }
                }
                out.sort_by(|x, y| x.1.cmp(&y.1).then_with(|| x.0.cmp(&y.0)));
                out.into_iter().map(|(t, _)| t).collect()
            };

            let mut synapse_edges: Vec<(String, String, f32)> = Vec::new();
            for (a, b, w) in &chosen_bridges {
                let (Some(ea), Some(eb)) = (seq_to_enc.get(a), seq_to_enc.get(b)) else {
                    continue;
                };
                store
                    .cortex()
                    .borrow_mut()
                    .add_consolidated_edge(*a, *b, *w);
                let shared = shared_tokens(ea, eb);
                let top: Vec<String> = shared.into_iter().take(MAX_SYNAPSE_TOKENS).collect();
                for i in 0..top.len() {
                    for j in (i + 1)..top.len() {
                        synapse_edges.push((top[i].clone(), top[j].clone(), SYNAPSE_WEIGHT));
                        synapse_edges.push((top[j].clone(), top[i].clone(), SYNAPSE_WEIGHT));
                    }
                }
            }
            if !synapse_edges.is_empty() {
                let tx = conn.unchecked_transaction()?;
                {
                    let mut stmt = tx.prepare(
                        "INSERT INTO synaptic_edges (term_a, term_b, weight, last_seen)
                         VALUES (?1, ?2, ?3, ?4)
                         ON CONFLICT(term_a, term_b) DO UPDATE SET
                           weight = weight + excluded.weight,
                           last_seen = excluded.last_seen",
                    )?;
                    for (x, y, weight) in &synapse_edges {
                        stmt.execute(params![x, y, weight, now])?;
                    }
                }
                tx.commit()?;
                store
                    .cortex()
                    .borrow_mut()
                    .add_synapses(&synapse_edges);
                synapses_reinforced += synapse_edges.len();
            }
        }

        // 3. Compile durable entity profiles for this namespace.
        let mut entity_postings: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, enc) in encounters.iter().enumerate() {
            for ent in &enc.entities {
                entity_postings.entry(ent.clone()).or_default().push(idx);
            }
        }
        let mut profiles: Vec<(String, usize, Vec<String>, Vec<String>)> = Vec::new();
        for (entity, idxs) in &entity_postings {
            let df = idxs.len();
            if df < 2 || df > hub_cap {
                continue;
            }
            let mut facts: Vec<String> = Vec::new();
            let mut linked: Vec<String> = Vec::new();
            for &idx in idxs {
                let enc = &encounters[idx];
                if linked.len() < MAX_LINKED_IDS {
                    linked.push(enc.encounter_id.clone());
                }
                if facts.len() < MAX_FACTS_PER_ENTITY {
                    let mut snippet = fact_snippet(&enc.text, entity);
                    if snippet.chars().count() > MAX_FACT_CHARS {
                        snippet = snippet.chars().take(MAX_FACT_CHARS).collect();
                    }
                    if !snippet.is_empty() && !facts.iter().any(|f| f == &snippet) {
                        facts.push(snippet);
                    }
                }
            }
            if facts.is_empty() {
                continue;
            }
            profiles.push((entity.clone(), df, facts, linked));
        }
        profiles.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        profiles.truncate(MAX_ENTITY_PROFILES);

        if !profiles.is_empty() {
            let tx = conn.unchecked_transaction()?;
            {
                let mut stmt = tx.prepare(
                    "INSERT INTO entity_profiles
                       (namespace, entity, mention_count, facts_json, encounter_ids_json, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                     ON CONFLICT(namespace, entity) DO UPDATE SET
                       mention_count = excluded.mention_count,
                       facts_json = excluded.facts_json,
                       encounter_ids_json = excluded.encounter_ids_json,
                       updated_at = excluded.updated_at",
                )?;
                for (entity, count, facts, linked) in &profiles {
                    let facts_json = serde_json::to_string(facts)?;
                    let ids_json = serde_json::to_string(linked)?;
                    stmt.execute(params![
                        ns,
                        entity,
                        *count as i64,
                        facts_json,
                        ids_json,
                        now
                    ])?;
                }
            }
            tx.commit()?;
        }
        entity_profiles_updated += profiles.len();
        namespaces_processed += 1;
    }

    Ok(ConsolidationReport {
        namespaces_processed,
        encounters_scanned,
        bridges_created,
        synapses_reinforced,
        entity_profiles_updated,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Build a concise fact snippet for `entity` from an encounter body.
fn fact_snippet(text: &str, entity: &str) -> String {
    let lower = text.to_lowercase();
    let needle = entity.to_lowercase();
    if let Some(pos) = lower.find(&needle) {
        let start = text[..pos]
            .rfind(['.', '!', '?', ';', ',', '\n'])
            .map(|i| i + 1)
            .unwrap_or(0);
        let end = text[pos..]
            .find(['.', '!', '?', ';', '\n'])
            .map(|i| pos + i + 1)
            .unwrap_or(text.len());
        let snippet = text[start..end].trim();
        if !snippet.is_empty() {
            return snippet.to_string();
        }
    }
    text.split_whitespace()
        .take(40)
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Encounter, MemoryKind, MemoryPerspective, MemoryTier};

    fn enc(id: &str, session: &str, ns: &str, text: &str, at: &str) -> Encounter {
        Encounter {
            id: id.to_string(),
            session_id: session.to_string(),
            namespace: ns.to_string(),
            role: "user".to_string(),
            speaker: "user".to_string(),
            perspective: MemoryPerspective::User,
            text: text.to_string(),
            recorded_at: at.to_string(),
            tier: MemoryTier::Standard,
            kind: MemoryKind::Episode,
            salience: 0.6,
            valid_from: at.to_string(),
            valid_until: None,
            superseded_by: None,
            shelves: vec!["work/projects".to_string()],
            entities: Vec::new(),
            parent_encounter_id: None,
            bound_context: None,
            active_facets: vec![],
            attachments: vec![],
            embedding: None,
            idempotency_key: None,
            content_hash: None,
            mention_count: 1,
            resolved_context: None,
        }
    }

    fn seed(store: &MemoryStore) {
        store
            .insert_encounter(
                &enc(
                    "e1",
                    "s1",
                    "default",
                    "We need Helios migration and ClickHouse for the analytics pipeline",
                    "2026-01-01T10:00:00Z",
                ),
                &[("work/projects".to_string(), 1.0)],
            )
            .unwrap();
        store
            .insert_encounter(
                &enc(
                    "e2",
                    "s2",
                    "default",
                    "The ClickHouse cluster rollout for Helios reporting dashboard",
                    "2026-01-02T10:00:00Z",
                ),
                &[("work/projects".to_string(), 1.0)],
            )
            .unwrap();
        store
            .insert_encounter(
                &enc(
                    "e3",
                    "s3",
                    "default",
                    "Ordered a pour-over coffee at the cafe downtown",
                    "2026-01-03T10:00:00Z",
                ),
                &[("lifestyle/food".to_string(), 1.0)],
            )
            .unwrap();
    }

    #[test]
    fn consolidation_creates_cross_session_bridge_and_keeps_encounter_count() {
        let store = MemoryStore::open_in_memory().unwrap();
        seed(&store);
        let before = store.cortex().borrow().len();
        let report = run_consolidation(&store, Some("default")).unwrap();
        assert!(report.bridges_created >= 1, "expected at least one bridge");
        assert_eq!(report.namespaces_processed, 1);
        assert_eq!(store.cortex().borrow().len(), before);
        let (total, ..) = store.counts().unwrap();
        assert_eq!(total, 3, "consolidation must never create encounters");
        let links: i64 = store
            .conn()
            .query_row("SELECT COUNT(*) FROM consolidated_links", [], |r| r.get(0))
            .unwrap();
        assert!(links >= 1);

        // Multi-hop PPR: bridge should let a seeded "helios" reach "clickhouse".
        let hits = store
            .cortex()
            .borrow()
            .search_with_namespace("helios", Some("default"), None, false, true, None, 5);
        assert!(!hits.is_empty());
    }

    #[test]
    fn consolidation_persists_entity_profiles() {
        let store = MemoryStore::open_in_memory().unwrap();
        seed(&store);
        run_consolidation(&store, None).unwrap();
        let profiles = store.list_entity_profiles(Some("default"), 64).unwrap();
        assert!(!profiles.is_empty());
        assert!(profiles.iter().any(|p| p.entity.contains("helios")));
        let (total, ..) = store.counts().unwrap();
        assert_eq!(total, 3, "entity_profiles must never create encounters");
        let stats = store.stats_with_jev(0, 0, 0, 0.0, 0.0).unwrap();
        assert!(stats.entity_profiles >= 1);
        assert!(stats.consolidated_bridges >= 1);
    }

    #[test]
    fn forget_cleans_up_embeddings_and_bridges() {
        let store = MemoryStore::open_in_memory().unwrap();
        seed(&store);
        run_consolidation(&store, Some("default")).unwrap();
        assert!(store
            .set_encounter_embedding("e1", "test", &[1.0, 2.0, 3.0])
            .unwrap());
        assert!(store.embedding_count() >= 1);
        let e1_seq: i64 = store
            .conn()
            .query_row("SELECT seq FROM encounters WHERE id = 'e1'", [], |r| r.get(0))
            .unwrap();
        assert!(store.forget("e1").unwrap());
        let emb: i64 = store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM encounter_embeddings WHERE seq = ?1",
                params![e1_seq],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(emb, 0);
        let links: i64 = store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM consolidated_links WHERE from_seq = ?1 OR to_seq = ?1",
                params![e1_seq],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(links, 0);
    }
}
