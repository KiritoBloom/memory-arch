use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Utc};

use crate::index::{extract_entities, extract_terms, extract_trigrams};
use crate::model::{MemoryPerspective, MemoryTier};
use crate::ppr::{PprGraph, DEFAULT_CAUSAL_EDGE_WEIGHT, DEFAULT_SESSION_EDGE_WEIGHT};

const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_64_OFFSET;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

/// Compute a deterministic 64-bit SimHash over FNV-1a 64-bit hashes of normalized terms.
pub fn simhash_64(terms: &[String]) -> u64 {
    if terms.is_empty() {
        return 0;
    }
    let mut weights = [0i32; 64];
    for term in terms {
        let h = fnv1a_64(term.as_bytes());
        for (bit, weight) in weights.iter_mut().enumerate() {
            if (h >> bit) & 1 == 1 {
                *weight += 1;
            } else {
                *weight -= 1;
            }
        }
    }
    let mut out = 0u64;
    for (bit, &weight) in weights.iter().enumerate() {
        if weight > 0 {
            out |= 1u64 << bit;
        }
    }
    out
}

/// In-memory document representation stored in [`CortexIndex`].
#[derive(Debug, Clone)]
pub struct CortexDoc {
    pub seq: i64,
    pub encounter_id: String,
    pub session_id: String,
    pub namespace: String,
    pub perspective: MemoryPerspective,
    pub speaker: String,
    pub content_hash: Option<String>,
    pub text: String,
    pub tier: MemoryTier,
    pub salience: f64,
    pub recorded_at: String,
    pub valid_until: Option<String>,
    pub access_count: i64,
    pub last_accessed_at: Option<String>,
    pub shelves: Vec<String>,
    pub entities: Vec<String>,
    pub terms: Vec<String>,
    pub trigrams: Vec<String>,
    pub simhash: u64,
    pub active: bool,
}

/// Ranked candidate produced by [`CortexIndex::search`].
#[derive(Debug, Clone)]
pub struct CortexHit {
    pub seq: i64,
    pub encounter_id: String,
    pub fused_score: f64,
    pub bm25_rank: Option<usize>,
    pub entity_hits: usize,
    pub trigram_hits: usize,
    pub assoc_hits: usize,
    pub simhash_sim: f64,
    pub activation: f64,
    pub dense_sim: f64,
}

/// Zero-SQLite-roundtrip 10-channel in-memory fusion index (including HippoRAG 2 PPR).
#[derive(Debug, Default)]
pub struct CortexIndex {
    postings: HashMap<String, Vec<(i64, u32)>>,
    doc_lengths: Vec<u32>,
    total_doc_len: usize,
    entity_index: HashMap<String, HashSet<i64>>,
    trigram_index: HashMap<String, HashSet<i64>>,
    quadgram_index: HashMap<String, Vec<i64>>,
    doc_quadgrams: HashMap<i64, Vec<String>>,
    shelf_index: HashMap<String, Vec<i64>>,
    synapses: HashMap<String, Vec<(String, f32)>>,
    docs: HashMap<i64, CortexDoc>,
    epoch_secs: Vec<i64>,
    id_to_seq: HashMap<String, i64>,
    ppr_by_ns: HashMap<String, PprGraph>,
    ns_doc_counts: HashMap<String, usize>,
    dense_vecs: HashMap<i64, Vec<f32>>,
    dense_by_ns: HashMap<String, Vec<i64>>,
    last_session_seq: HashMap<(String, String), i64>,
    self_seqs: HashSet<i64>,
    ns_seq_range: HashMap<String, (i64, i64)>,
    content_hash_index: HashMap<String, i64>,
    simhash_buckets: [HashMap<u16, Vec<i64>>; 4],
}

#[derive(Default)]
struct ChannelAccum {
    fused: f64,
    bm25_rank: Option<usize>,
    entity_hits: usize,
    trigram_hits: usize,
    assoc_hits: usize,
}

impl CortexIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// Best-effort default PPR graph when a single namespace is indexed.
    pub fn ppr(&self) -> Option<&PprGraph> {
        if self.ppr_by_ns.len() == 1 {
            self.ppr_by_ns.values().next()
        } else {
            None
        }
    }

    /// Per-namespace PPR graph lookup.
    pub fn ppr_for_namespace(&self, namespace: &str) -> Option<&PprGraph> {
        self.ppr_by_ns.get(namespace)
    }

    pub fn add_causal_edge(&mut self, from_seq: i64, to_seq: i64) {
        self.add_consolidated_edge(from_seq, to_seq, DEFAULT_CAUSAL_EDGE_WEIGHT);
    }

    /// Add a weighted bidirectional edge between two same-namespace passages.
    pub fn add_consolidated_edge(&mut self, seq_a: i64, seq_b: i64, weight: f64) {
        let (Some(a), Some(b)) = (self.docs.get(&seq_a), self.docs.get(&seq_b)) else {
            return;
        };
        if a.namespace != b.namespace {
            return;
        }
        let ns = a.namespace.clone();
        self.ppr_by_ns
            .entry(ns)
            .or_default()
            .add_consolidated_edge(seq_a, seq_b, weight);
    }

    /// Attach an L2-normalized dense embedding to an indexed passage.
    pub fn set_embedding(&mut self, seq: i64, vec: Vec<f32>) {
        let norm = crate::embed::l2_normalize(&vec);
        if norm.is_empty() {
            return;
        }
        let Some(doc) = self.docs.get(&seq) else {
            return;
        };
        let ns = doc.namespace.clone();
        self.dense_vecs.insert(seq, norm);
        let list = self.dense_by_ns.entry(ns).or_default();
        if !list.contains(&seq) {
            list.push(seq);
        }
    }

    pub fn embedding_count(&self) -> usize {
        self.dense_vecs.len()
    }

    fn activation_for(&self, seq: i64, doc: &CortexDoc, now_secs: i64) -> f64 {
        let ref_secs = if seq >= 0 {
            self.epoch_secs
                .get(seq as usize)
                .copied()
                .filter(|&v| v != i64::MIN)
                .unwrap_or(now_secs)
        } else {
            now_secs
        };
        let age_hours = (now_secs - ref_secs).max(60) as f64 / 3600.0;
        let recency = 1.0 / (1.0 + age_hours.powf(0.35));
        let freq = ((1 + doc.access_count.max(0)) as f64).ln() * 0.15;
        let tier_prior = match doc.tier {
            MemoryTier::Core => 0.18,
            MemoryTier::Standard => 0.10,
            MemoryTier::Passing => 0.03,
            MemoryTier::Noise => 0.0,
        };
        (0.35 * doc.salience + 0.30 * recency + freq + tier_prior).min(1.0)
    }

    fn make_hit(
        &self,
        seq: i64,
        doc: &CortexDoc,
        q_hash: u64,
        fused_score: f64,
        bm25_rank: Option<usize>,
        entity_hits: usize,
        trigram_hits: usize,
        assoc_hits: usize,
        dense_sim: f64,
        now_secs: i64,
    ) -> CortexHit {
        let simhash_sim = if q_hash == 0 || doc.simhash == 0 {
            0.0
        } else {
            (64 - (q_hash ^ doc.simhash).count_ones()) as f64 / 64.0
        };
        let activation = self.activation_for(seq, doc, now_secs);
        CortexHit {
            seq,
            encounter_id: doc.encounter_id.clone(),
            fused_score,
            bm25_rank,
            entity_hits,
            trigram_hits,
            assoc_hits,
            simhash_sim,
            activation,
            dense_sim,
        }
    }

    fn focus_df(&self, term: &str, namespace: Option<&str>) -> usize {
        let stem = light_stem(term);
        let mut forms: Vec<&str> = vec![term];
        if let Some(ref s) = stem {
            forms.push(s.as_str());
        }
        let mut seen: HashSet<i64> = HashSet::new();
        for form in forms {
            if let Some(list) = self.postings.get(form) {
                for &(seq, _) in list {
                    if let Some(ns) = namespace {
                        if self.docs.get(&seq).is_some_and(|d| d.namespace == ns) {
                            seen.insert(seq);
                        }
                    } else {
                        seen.insert(seq);
                    }
                }
            }
        }
        seen.len()
    }

    /// O(log N) contiguous slice of a sorted posting list restricted to one namespace.
    fn posting_slice<'a>(
        &self,
        list: &'a [(i64, u32)],
        namespace: Option<&str>,
    ) -> &'a [(i64, u32)] {
        let Some(ns) = namespace else {
            return list;
        };
        let Some(&(min_s, max_s)) = self.ns_seq_range.get(ns) else {
            return &[];
        };
        let start = list.partition_point(|&(s, _)| s < min_s);
        let end = list.partition_point(|&(s, _)| s <= max_s);
        &list[start..end]
    }

    /// O(log N) contiguous slice of a sorted seq list restricted to one namespace.
    fn seq_slice<'a>(&self, list: &'a [i64], namespace: Option<&str>) -> &'a [i64] {
        let Some(ns) = namespace else {
            return list;
        };
        let Some(&(min_s, max_s)) = self.ns_seq_range.get(ns) else {
            return &[];
        };
        let start = list.partition_point(|&s| s < min_s);
        let end = list.partition_point(|&s| s <= max_s);
        &list[start..end]
    }

    /// Insert or update a document, cleaning up stale postings/entity/trigram entries if present.
    pub fn upsert_doc(&mut self, mut doc: CortexDoc) {
        if doc.namespace.trim().is_empty() {
            doc.namespace = "default".to_string();
        }
        if doc.terms.is_empty() {
            doc.terms = extract_terms(&doc.text);
        } else {
            doc.terms = dedup_lowercase(&doc.terms);
        }
        if doc.simhash == 0 {
            doc.simhash = simhash_64(&doc.terms);
        }
        // Index hyphenated/underscored compound sub-parts (e.g. "check-up" -> "check", "up")
        let mut sub_terms = Vec::new();
        for t in &doc.terms {
            if t.contains('-') || t.contains('_') {
                for part in t.split(|c| c == '-' || c == '_') {
                    if part.len() >= 2 {
                        sub_terms.push(part.to_string());
                    }
                }
            }
        }
        for st in sub_terms {
            if !doc.terms.contains(&st) {
                doc.terms.push(st);
            }
        }
        for tok in extract_temporal_tokens(&doc.recorded_at) {
            if !doc.terms.contains(&tok) {
                doc.terms.push(tok);
            }
        }
        for tok in crate::temporal::extract_anchored_temporal_tokens(&doc.text, &doc.recorded_at) {
            if !doc.terms.contains(&tok) {
                doc.terms.push(tok);
            }
        }
        doc.terms = enrich_with_stems(&doc.terms);
        if doc.entities.is_empty() {
            doc.entities = extract_entities(&doc.text);
        } else {
            doc.entities = dedup_lowercase(&doc.entities);
        }
        if doc.trigrams.is_empty() {
            doc.trigrams = extract_trigrams(&doc.text);
        } else {
            doc.trigrams = dedup_lowercase(&doc.trigrams);
        }

        // Remove any prior doc sharing either `seq` or `encounter_id`.
        if let Some(old_by_seq) = self.docs.remove(&doc.seq) {
            let ns_changed = old_by_seq.namespace != doc.namespace;
            self.remove_doc_indices_inner(&old_by_seq, ns_changed);
        }
        if let Some(&prev_seq) = self.id_to_seq.get(&doc.encounter_id) {
            if prev_seq != doc.seq {
                if let Some(old_by_id) = self.docs.remove(&prev_seq) {
                    self.remove_doc_indices(&old_by_id);
                }
            }
        }

        let term_counts = compute_term_frequencies(&doc.text, &doc.terms);
        let mut doc_len = 0usize;
        self.ns_seq_range
            .entry(doc.namespace.clone())
            .and_modify(|(mn, mx)| {
                if doc.seq < *mn {
                    *mn = doc.seq;
                }
                if doc.seq > *mx {
                    *mx = doc.seq;
                }
            })
            .or_insert((doc.seq, doc.seq));
        for (term, tf) in &term_counts {
            let list = self.postings.entry(term.clone()).or_default();
            if list.last().is_none_or(|&(last_seq, _)| last_seq <= doc.seq) {
                list.push((doc.seq, *tf));
            } else {
                let pos = list.partition_point(|&(s, _)| s < doc.seq);
                list.insert(pos, (doc.seq, *tf));
            }
            doc_len += *tf as usize;
        }
        let doc_len = doc_len.max(doc.terms.len());
        if doc.seq >= 0 {
            let idx = doc.seq as usize;
            if idx >= self.doc_lengths.len() {
                self.doc_lengths.resize(idx + 1, 0);
            }
            self.doc_lengths[idx] = doc_len as u32;
        }
        self.total_doc_len += doc_len;

        for ent in &doc.entities {
            self.entity_index
                .entry(ent.clone())
                .or_default()
                .insert(doc.seq);
        }
        for tri in &doc.trigrams {
            self.trigram_index
                .entry(tri.clone())
                .or_default()
                .insert(doc.seq);
        }
        let quadgrams = extract_quadgrams_from_terms(&doc.terms, 20);
        if !quadgrams.is_empty() {
            for qg in &quadgrams {
                let list = self.quadgram_index.entry(qg.clone()).or_default();
                if list.last().is_none_or(|&last_seq| last_seq <= doc.seq) {
                    list.push(doc.seq);
                } else {
                    let pos = list.partition_point(|&s| s < doc.seq);
                    list.insert(pos, doc.seq);
                }
            }
            self.doc_quadgrams.insert(doc.seq, quadgrams);
        }
        for (s_idx, shelf) in doc.shelves.iter().enumerate() {
            if !doc.shelves[..s_idx].iter().any(|prev| prev == shelf) {
                self.shelf_index
                    .entry(shelf.clone())
                    .or_default()
                    .push(doc.seq);
            }
        }

        let ppr_terms: Vec<(String, f64)> = doc
            .terms
            .iter()
            .filter(|t| t.len() >= 2)
            .take(24)
            .map(|t| (t.clone(), 1.0))
            .collect();
        let ppr_entities: Vec<(String, f64)> =
            doc.entities.iter().map(|e| (e.clone(), 1.5)).collect();
        let ns_graph = self.ppr_by_ns.entry(doc.namespace.clone()).or_default();
        ns_graph.upsert_passage(doc.seq, &ppr_terms, &ppr_entities);

        if doc.active && doc.tier != MemoryTier::Noise {
            let ns_sess = (doc.namespace.clone(), doc.session_id.clone());
            if let Some(&prev_seq) = self.last_session_seq.get(&ns_sess) {
                if prev_seq != doc.seq {
                    ns_graph.add_session_edge(prev_seq, doc.seq, DEFAULT_SESSION_EDGE_WEIGHT);
                }
            }
            self.last_session_seq.insert(ns_sess, doc.seq);

            if doc.perspective.is_self_perspective()
                || doc.shelves.iter().any(|s| s.starts_with("self/"))
            {
                self.self_seqs.insert(doc.seq);
            } else {
                self.self_seqs.remove(&doc.seq);
            }
        } else {
            self.self_seqs.remove(&doc.seq);
        }

        let ref_ts = doc.last_accessed_at.as_deref().unwrap_or(&doc.recorded_at);
        let parsed_epoch = parse_epoch_secs(ref_ts);
        if doc.seq >= 0 {
            let idx = doc.seq as usize;
            if idx >= self.epoch_secs.len() {
                self.epoch_secs.resize(idx + 1, i64::MIN);
            }
            self.epoch_secs[idx] = parsed_epoch;
        }
        self.id_to_seq.insert(doc.encounter_id.clone(), doc.seq);
        *self.ns_doc_counts.entry(doc.namespace.clone()).or_insert(0) += 1;
        if Self::dedup_indexable(&doc) {
            self.index_dedup_keys(&doc);
        }
        self.docs.insert(doc.seq, doc);
    }

    /// Only live, non-noise memories participate in deduplication lookups.
    fn dedup_indexable(doc: &CortexDoc) -> bool {
        doc.active && doc.valid_until.is_none() && doc.tier != MemoryTier::Noise
    }

    fn index_dedup_keys(&mut self, doc: &CortexDoc) {
        if let Some(ref hash) = doc.content_hash {
            self.content_hash_index.insert(hash.clone(), doc.seq);
        }
        if doc.simhash != 0 {
            for (band, &key) in crate::dedup::simhash_bands(doc.simhash).iter().enumerate() {
                let list = self.simhash_buckets[band].entry(key).or_default();
                if list.last() != Some(&doc.seq) && !list.contains(&doc.seq) {
                    list.push(doc.seq);
                    if list.len() > 64 {
                        list.remove(0);
                    }
                }
            }
        }
    }

    fn unindex_dedup_keys(&mut self, doc: &CortexDoc) {
        if let Some(ref hash) = doc.content_hash {
            if self.content_hash_index.get(hash) == Some(&doc.seq) {
                self.content_hash_index.remove(hash);
            }
        }
        if doc.simhash != 0 {
            for (band, &key) in crate::dedup::simhash_bands(doc.simhash).iter().enumerate() {
                if let Some(list) = self.simhash_buckets[band].get_mut(&key) {
                    list.retain(|&s| s != doc.seq);
                    if list.is_empty() {
                        self.simhash_buckets[band].remove(&key);
                    }
                }
            }
        }
    }

    /// Mark an encounter as superseded / inactive at `valid_until`.
    pub fn mark_inactive(&mut self, encounter_id: &str, valid_until: &str) {
        if let Some(&seq) = self.id_to_seq.get(encounter_id) {
            if let Some(doc) = self.docs.get_mut(&seq) {
                doc.active = false;
                doc.valid_until = Some(valid_until.to_string());
            }
            self.self_seqs.remove(&seq);
            // Drop dedup keys immediately so a later restatement of the same
            // content creates a fresh active encounter rather than collapsing
            // into the superseded one.
            if let Some(doc) = self.docs.get(&seq) {
                let expired = doc.clone();
                self.unindex_dedup_keys(&expired);
            }
        }
    }

    /// Permanently remove a document and all its inverted index entries.
    pub fn remove_doc(&mut self, encounter_id: &str) {
        if let Some(seq) = self.id_to_seq.remove(encounter_id) {
            if let Some(old) = self.docs.remove(&seq) {
                self.remove_doc_indices(&old);
            }
        }
    }

    /// Increment ACT-R access counters in memory.
    pub fn record_access(&mut self, encounter_ids: &[String], at: &str) {
        let ep = parse_epoch_secs(at);
        for id in encounter_ids {
            if let Some(&seq) = self.id_to_seq.get(id) {
                if let Some(doc) = self.docs.get_mut(&seq) {
                    doc.access_count += 1;
                    doc.last_accessed_at = Some(at.to_string());
                    if seq >= 0 {
                        let idx = seq as usize;
                        if idx >= self.epoch_secs.len() {
                            self.epoch_secs.resize(idx + 1, i64::MIN);
                        }
                        self.epoch_secs[idx] = ep;
                    }
                }
            }
        }
    }

    /// Insert or reinforce directed Hebbian synaptic edges `(term_a, term_b, weight)`.
    pub fn add_synapses(&mut self, edges: &[(String, String, f32)]) {
        for (a, b, w) in edges {
            let a_norm = a.trim().to_lowercase();
            let b_norm = b.trim().to_lowercase();
            if a_norm.is_empty() || b_norm.is_empty() || a_norm == b_norm {
                continue;
            }
            let neighbors = self.synapses.entry(a_norm).or_default();
            if let Some(existing) = neighbors.iter_mut().find(|(t, _)| *t == b_norm) {
                existing.1 += *w;
            } else {
                neighbors.push((b_norm, *w));
            }
            if neighbors.len() > 24 {
                neighbors.sort_by(|x, y| {
                    y.1.partial_cmp(&x.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| x.0.cmp(&y.0))
                });
                neighbors.truncate(24);
            } else if neighbors.len() > 1 {
                neighbors.sort_by(|x, y| {
                    y.1.partial_cmp(&x.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| x.0.cmp(&y.0))
                });
            }
        }
    }

    /// Return the strongest synaptic edges `(term_a, term_b, weight)` sorted descending.
    pub fn top_synapses(&self, limit: usize) -> Vec<(String, String, f64)> {
        let mut all = Vec::new();
        for (a, neighbors) in &self.synapses {
            for (b, w) in neighbors {
                all.push((a.clone(), b.clone(), *w as f64));
            }
        }
        all.sort_by(|x, y| {
            y.2.partial_cmp(&x.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| x.0.cmp(&y.0))
                .then_with(|| x.1.cmp(&y.1))
        });
        all.truncate(limit);
        all
    }

    /// Execute 10-channel pure-RAM fusion search over the indexed documents.
    pub fn search(
        &self,
        query: &str,
        scope_path: Option<&str>,
        include_historical: bool,
        include_passing: bool,
        at: Option<&str>,
        limit: usize,
    ) -> Vec<CortexHit> {
        self.search_with_namespace(
            query,
            None,
            scope_path,
            include_historical,
            include_passing,
            at,
            limit,
        )
    }

    /// Execute 10-channel pure-RAM fusion search (including HippoRAG 2 PPR) scoped to an optional namespace.
    pub fn search_with_namespace(
        &self,
        query: &str,
        namespace: Option<&str>,
        scope_path: Option<&str>,
        include_historical: bool,
        include_passing: bool,
        at: Option<&str>,
        limit: usize,
    ) -> Vec<CortexHit> {
        self.search_with_namespace_and_embedding(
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

    /// 10-channel fusion search scoped to a namespace with an optional dense query embedding.
    pub fn search_with_namespace_and_embedding(
        &self,
        query: &str,
        namespace: Option<&str>,
        scope_path: Option<&str>,
        include_historical: bool,
        include_passing: bool,
        at: Option<&str>,
        query_embedding: Option<&[f32]>,
        limit: usize,
    ) -> Vec<CortexHit> {
        if self.docs.is_empty() || limit == 0 {
            return Vec::new();
        }

        let mut raw_terms = extract_terms(query);
        for ttok in extract_query_temporal_terms(query) {
            if !raw_terms.contains(&ttok) {
                raw_terms.push(ttok);
            }
        }
        if let Some(ref_ts) = at {
            for ttok in crate::temporal::extract_anchored_temporal_tokens(query, ref_ts) {
                if !raw_terms.contains(&ttok) {
                    raw_terms.push(ttok);
                }
            }
        }
        let terms = enrich_with_stems(&raw_terms);
        let entities = extract_entities(query);
        let q_hash = simhash_64(&terms);
        let global_n_docs = self.docs.len().max(1) as f64;
        let effective_n_docs = namespace
            .and_then(|ns| self.ns_doc_counts.get(ns).copied())
            .unwrap_or(self.docs.len());
        let max_idf = (global_n_docs + 1.0).ln().max(1.0);

        let mut candidates: HashMap<i64, ChannelAccum> = HashMap::with_capacity(64);
        let mut top_bm25_coverage = 0.0_f64;

        // Channel 1: Okapi BM25 (k1 = 1.2, b = 0.50) + IDF-Weighted Multi-Term Coverage over raw & stemmed postings
        if !terms.is_empty() {
            let avg_dl = (self.total_doc_len as f64 / global_n_docs).max(1.0);
            const K1: f64 = 1.2;
            const B: f64 = 0.50;

            let mut bm25_scores: HashMap<i64, (f64, f64, u16)> = HashMap::with_capacity(64);
            let mut total_query_idf_sum = 0.0f64;

            for (q_idx, raw_t) in raw_terms.iter().take(16).enumerate() {
                let stemmed = light_stem(raw_t);
                let stemmed2 = if raw_t.ends_with("ies") || raw_t.ends_with("ied") {
                    stemmed.as_deref().and_then(light_stem)
                } else {
                    None
                };
                let df_raw = self.postings.get(raw_t.as_str()).map(|v| v.len()).unwrap_or(0);
                let df_stem = stemmed
                    .as_ref()
                    .and_then(|s| self.postings.get(s.as_str()))
                    .map(|v| v.len())
                    .unwrap_or(0);
                let q_df = df_raw.max(df_stem) as f64;
                let q_idf = ((global_n_docs - q_df + 0.5) / (q_df + 0.5) + 1.0).ln().max(0.05);
                total_query_idf_sum += q_idf;

                let bit = 1u16 << q_idx;
                let forms = [
                    Some(raw_t.as_str()),
                    stemmed.as_deref(),
                    stemmed2.as_deref(),
                ];
                for (f_idx, form_opt) in forms.iter().enumerate() {
                    let Some(form) = form_opt else {
                        continue;
                    };
                    let Some(list) = self.postings.get(*form) else {
                        continue;
                    };
                    let df = list.len() as f64;
                    let idf = ((global_n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.05);
                    let weight = if f_idx == 0 { 1.0 } else { 0.85 };
                    let ns_scoped = self.posting_slice(list, namespace);
                    for &(seq, tf) in ns_scoped.iter().rev().take(512) {
                        let dl = if seq >= 0 {
                            self.doc_lengths
                                .get(seq as usize)
                                .copied()
                                .unwrap_or(1)
                                .max(1) as f64
                        } else {
                            1.0
                        };
                        let tf_f = tf as f64;
                        let denom = tf_f + K1 * (1.0 - B + B * (dl / avg_dl));
                        let score = weight * idf * ((tf_f * (K1 + 1.0)) / denom);
                        let entry = bm25_scores.entry(seq).or_insert((0.0, 0.0, 0));
                        if (entry.2 & bit) == 0 {
                            entry.0 += score;
                            entry.1 += q_idf;
                            entry.2 |= bit;
                        } else if score > 0.0 {
                            entry.0 += score * 0.15;
                        }
                    }
                }
            }

            let total_idf_denom = total_query_idf_sum.max(1e-9);
            let mut ranked_bm25: Vec<(i64, f64, f64)> = bm25_scores
                .into_iter()
                .map(|(seq, (s, matched_idf, _mask))| {
                    (seq, s, (matched_idf / total_idf_denom).min(1.0))
                })
                .collect();
            ranked_bm25.sort_by(|a, b| {
                let sa = a.1 * (1.0 + 0.18 * a.2);
                let sb = b.1 * (1.0 + 0.18 * b.2);
                sb.partial_cmp(&sa)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.0.cmp(&a.0))
            });
            ranked_bm25.truncate(48);

            let max_bm25 = ranked_bm25
                .first()
                .map(|(_, s, _)| *s)
                .unwrap_or(1.0)
                .max(1e-9);
            top_bm25_coverage = ranked_bm25.first().map(|(_, _, c)| *c).unwrap_or(0.0);
            for (idx, (seq, score, coverage)) in ranked_bm25.into_iter().enumerate() {
                let entry = candidates.entry(seq).or_default();
                entry.fused +=
                    0.32 * (score / max_bm25) + 0.14 / (6.0 + idx as f64) + 0.14 * coverage;
                entry.bm25_rank = Some(idx + 1);
            }
        }

        // Channel 2: IDF-Weighted O(1) Entity & Identifier Hash Index
        // Rare entities (codes, people, places) get full boost; high-frequency hub names (>10% of docs) are skipped!
        let mut entity_queries = entities.clone();
        for t in &raw_terms {
            if !entity_queries.contains(t) {
                entity_queries.push(t.clone());
            }
        }
        let hub_entity_cap = ((global_n_docs * 0.05).ceil() as usize).max(16);
        for ent in entity_queries.iter().take(12) {
            if let Some(seqs) = self.entity_index.get(ent) {
                let df = seqs.len();
                if global_n_docs >= 30.0 && df > hub_entity_cap {
                    continue;
                }
                let idf = ((global_n_docs - df as f64 + 0.5) / (df as f64 + 0.5) + 1.0)
                    .ln()
                    .max(0.05);
                let is_identifier = ent.chars().any(|c| c.is_ascii_digit()) || ent.contains('@') || ent.contains('-');
                let scale = if is_identifier { 0.08 } else { 0.04 };
                let boost = scale * (idf / max_idf).clamp(0.15, 1.0);
                for &seq in seqs {
                    if let Some(ns) = namespace {
                        if self.docs.get(&seq).is_some_and(|d| d.namespace != ns) {
                            continue;
                        }
                    }
                    let entry = candidates.entry(seq).or_default();
                    entry.fused += boost;
                    entry.entity_hits += 1;
                }
            }
        }

        let lexical_entity_count = candidates.len();

        // Channel 7: HippoRAG 2 Tripartite Personalized PageRank
        // Triggers when lexical coverage is incomplete or corpus is <= 4000 docs without a decisive exact match.
        if (top_bm25_coverage < 0.85 || lexical_entity_count == 0)
            && self.ppr_by_ns.values().any(|g| g.passage_count() > 0)
            && (effective_n_docs <= 4000 || lexical_entity_count < 4)
        {
            let ppr_hub_cap = ((global_n_docs * 0.12).ceil() as usize).max(16);
            let mut seed_terms: Vec<String> = Vec::new();
            for t in &raw_terms {
                let df = self.postings.get(t).map(|v| v.len()).unwrap_or(0);
                if global_n_docs >= 25.0 && df > ppr_hub_cap {
                    continue;
                }
                if !seed_terms.contains(t) {
                    seed_terms.push(t.clone());
                }
            }
            for e in &entities {
                let df = self.entity_index.get(e).map(|v| v.len()).unwrap_or(0);
                if global_n_docs >= 25.0 && df > ppr_hub_cap {
                    continue;
                }
                if !seed_terms.contains(e) {
                    seed_terms.push(e.clone());
                }
            }

            let mut top_seeds: Vec<(i64, f64)> = candidates
                .iter()
                .filter_map(|(&seq, acc)| {
                    let doc = self.docs.get(&seq)?;
                    if let Some(ns) = namespace {
                        if doc.namespace != ns {
                            return None;
                        }
                    }
                    if !doc.active || doc.tier == MemoryTier::Noise {
                        return None;
                    }
                    Some((seq, acc.fused))
                })
                .collect();
            top_seeds.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.0.cmp(&a.0))
            });
            let seed_seqs: Vec<i64> = top_seeds.into_iter().take(4).map(|(s, _)| s).collect();

            if !seed_terms.is_empty() || !seed_seqs.is_empty() {
                if let Some(ns) = namespace {
                    if let Some(graph) = self.ppr_by_ns.get(ns) {
                        absorb_ppr(graph, &seed_terms, &seed_seqs, &mut candidates);
                    }
                } else if self.ppr_by_ns.len() == 1 {
                    if let Some(graph) = self.ppr_by_ns.values().next() {
                        absorb_ppr(graph, &seed_terms, &seed_seqs, &mut candidates);
                    }
                } else if self.docs.len() <= 4000 {
                    for graph in self.ppr_by_ns.values() {
                        absorb_ppr(graph, &seed_terms, &seed_seqs, &mut candidates);
                    }
                }
            }

            // Intra-session Q&A continuity: if a top seed is a question, surface its immediate
            // same-session reply turn (`seq + 1`) in O(1) RAM lookups.
            for (rank_idx, &seed_seq) in seed_seqs.iter().take(2).enumerate() {
                let Some(seed_doc) = self.docs.get(&seed_seq) else {
                    continue;
                };
                if !seed_doc.text.trim_end().ends_with('?') {
                    continue;
                }
                let base = if rank_idx == 0 { 1.0 } else { 0.65 };
                let nbr_seq = seed_seq + 1;
                if let Some(nbr) = self.docs.get(&nbr_seq) {
                    if nbr.active
                        && nbr.tier != MemoryTier::Noise
                        && nbr.session_id == seed_doc.session_id
                        && nbr.namespace == seed_doc.namespace
                    {
                        let entry = candidates.entry(nbr_seq).or_default();
                        entry.fused += 0.22 * base;
                    }
                }
            }
        }

        // Channel 3: 1-Hop + Damped 2-Hop (0.45 decay) Hebbian Spreading Activation
        // Skip ultra-common hub seeds when corpus is large so speaker names don't flood unrelated turns.
        if !self.synapses.is_empty() && (!raw_terms.is_empty() || !entities.is_empty()) {
            let hub_seed_cap = ((global_n_docs * 0.10).ceil() as usize).max(12);
            let mut seeds: Vec<&str> = Vec::new();
            for t in &raw_terms {
                let df = self.postings.get(t).map(|v| v.len()).unwrap_or(0);
                if global_n_docs >= 25.0 && df > hub_seed_cap {
                    continue;
                }
                if !seeds.contains(&t.as_str()) {
                    seeds.push(t.as_str());
                }
            }
            for e in &entities {
                let df = self.entity_index.get(e).map(|v| v.len()).unwrap_or(0);
                if global_n_docs >= 25.0 && df > hub_seed_cap {
                    continue;
                }
                if !seeds.contains(&e.as_str()) {
                    seeds.push(e.as_str());
                }
            }
            let orig: HashSet<&str> = seeds.iter().copied().collect();

            let norm_w = |w: f32| -> f64 {
                let wp = w.max(0.0) as f64;
                wp / (1.0 + wp)
            };

            // 1-hop neighbors
            let mut hop1: HashMap<String, f64> = HashMap::new();
            for seed in seeds.iter().take(8) {
                if let Some(neighbors) = self.synapses.get(*seed) {
                    for (n1, w1) in neighbors.iter().take(6) {
                        if !orig.contains(n1.as_str()) {
                            let strength = norm_w(*w1);
                            let e = hop1.entry(n1.clone()).or_insert(0.0);
                            if strength > *e {
                                *e = strength;
                            }
                        }
                    }
                }
            }

            // Damped 2-hop neighbors (0.45 decay)
            let mut hop1_sorted: Vec<(String, f64)> =
                hop1.iter().map(|(k, v)| (k.clone(), *v)).collect();
            hop1_sorted.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });

            let mut expanded: HashMap<String, f64> = hop1.clone();
            for (n1, s1) in hop1_sorted.iter().take(8) {
                if let Some(neighbors2) = self.synapses.get(n1) {
                    for (n2, w2) in neighbors2.iter().take(4) {
                        if !orig.contains(n2.as_str()) && !hop1.contains_key(n2) {
                            let s2 = s1 * norm_w(*w2) * 0.45;
                            let e = expanded.entry(n2.clone()).or_insert(0.0);
                            if s2 > *e {
                                *e = s2;
                            }
                        }
                    }
                }
            }

            let mut expanded_sorted: Vec<(String, f64)> = expanded.into_iter().collect();
            expanded_sorted.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            expanded_sorted.truncate(16);

            let mut doc_assoc: HashMap<i64, (f64, usize)> = HashMap::new();
            let assoc_df_cap = ((global_n_docs * 0.12).ceil() as usize).max(64).min(256);
            for (exp_term, weight) in expanded_sorted {
                let mut hit_seqs: HashSet<i64> = HashSet::new();
                if let Some(list) = self.postings.get(&exp_term) {
                    if list.len() <= assoc_df_cap {
                        for &(seq, _) in self.posting_slice(list, namespace) {
                            hit_seqs.insert(seq);
                        }
                    }
                }
                if let Some(seqs) = self.entity_index.get(&exp_term) {
                    if seqs.len() <= assoc_df_cap {
                        for &seq in seqs {
                            if self.docs.get(&seq).is_some_and(|d| {
                                namespace.is_none_or(|ns| d.namespace == ns)
                            }) {
                                hit_seqs.insert(seq);
                            }
                        }
                    }
                }
                for seq in hit_seqs {
                    let e = doc_assoc.entry(seq).or_insert((0.0, 0));
                    e.0 += weight;
                    e.1 += 1;
                }
            }

            let mut assoc_ranked: Vec<(i64, f64, usize)> = doc_assoc
                .into_iter()
                .map(|(seq, (w, cnt))| (seq, w, cnt))
                .collect();
            assoc_ranked.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| b.0.cmp(&a.0))
            });
            assoc_ranked.truncate(24);

            for (idx, (seq, weight, cnt)) in assoc_ranked.into_iter().enumerate() {
                let entry = candidates.entry(seq).or_default();
                entry.fused += (0.14 / (20.0 + idx as f64)) * (0.5 + weight.min(1.0));
                entry.assoc_hits += cnt;
            }
        }

        // Channel 4: In-Memory Trigram Fuzzy Index (triggers when lexical+entity candidate count < 3)
        if lexical_entity_count < 3 && !terms.is_empty() {
            let trigrams = trigrams_from_terms(&terms);
            if !trigrams.is_empty() {
                let max_tri_df = (self.docs.len() / 3).max(200);
                let mut tri_counts: HashMap<i64, usize> = HashMap::new();
                for tri in trigrams.iter().take(24) {
                    if let Some(seqs) = self.trigram_index.get(tri) {
                        if seqs.len() > max_tri_df {
                            continue;
                        }
                        for &seq in seqs {
                            *tri_counts.entry(seq).or_insert(0) += 1;
                        }
                    }
                }
                let min_tri = (trigrams.len().min(24) / 3).max(2);
                let denom = trigrams.len().max(1) as f64;
                for (seq, cnt) in tri_counts {
                    if cnt >= min_tri {
                        let entry = candidates.entry(seq).or_default();
                        entry.fused += 0.03 * (cnt as f64 / denom);
                        entry.trigram_hits = cnt;
                    }
                }
            }
        }

        // Channel 5 fallback: if no candidate matched via Channels 1-4 and query has a SimHash,
        // scan for high-similarity (>= 0.78) SimHash matches.
        if candidates.is_empty() && q_hash != 0 {
            for (&seq, doc) in &self.docs {
                if doc.simhash == 0 {
                    continue;
                }
                let sim = (64 - (q_hash ^ doc.simhash).count_ones()) as f64 / 64.0;
                if sim >= 0.78 {
                    let entry = candidates.entry(seq).or_default();
                    entry.fused += 0.025 * ((sim - 0.5).max(0.0) * 2.0);
                }
            }
        }

        // Channel 8: Rare Subword 4-Gram Char IDF Boost (bridges morphological variants like
        // "photography"<->"photo", "transgender"<->"trans", "allergic"<->"allergies").
        // Strictly gated to <= 5000 docs to preserve 10k P95 < 2.0 ms.
        if effective_n_docs <= 5000 && !raw_terms.is_empty() {
            let q_quadgrams = extract_quadgrams_from_terms(&raw_terms, 24);
            if !q_quadgrams.is_empty() {
                let max_qgram_df = ((global_n_docs * 0.12).ceil() as usize).max(20);
                let mut qgram_doc_scores: HashMap<i64, f64> = HashMap::new();
                let mut active_qgrams = 0usize;
                for qg in &q_quadgrams {
                    if let Some(seqs) = self.quadgram_index.get(qg) {
                        let df = seqs.len();
                        if df > max_qgram_df {
                            continue;
                        }
                        active_qgrams += 1;
                        let idf = ((global_n_docs - df as f64 + 0.5) / (df as f64 + 0.5) + 1.0)
                            .ln()
                            .max(0.05);
                        let idf_weight = (idf / max_idf).clamp(0.15, 1.0);
                        for &seq in self.seq_slice(seqs, namespace) {
                            *qgram_doc_scores.entry(seq).or_insert(0.0) += idf_weight;
                        }
                    }
                }
                if active_qgrams > 0 {
                    let norm_denom = (active_qgrams.min(4) as f64).max(1.0);
                    for (seq, w_sum) in qgram_doc_scores {
                        let boost = 0.06 * (w_sum / norm_denom).clamp(0.0, 1.0);
                        let entry = candidates.entry(seq).or_default();
                        entry.fused += boost;
                    }
                }
            }
        }

        // Channels 5 & 6 + Metadata Filtering (zero-allocation pre-parsed Unix epoch math!)
        let now_secs = Utc::now().timestamp();

        // Shared metadata filter: keeps lexical, dense, and ordinal channels uniform.
        let passes_filter = |doc: &CortexDoc| -> bool {
            if let Some(ns) = namespace {
                if doc.namespace != ns {
                    return false;
                }
            }
            if doc.tier == MemoryTier::Noise {
                return false;
            }
            if !include_passing && doc.tier == MemoryTier::Passing {
                return false;
            }
            if !include_historical && (!doc.active || doc.valid_until.is_some()) {
                return false;
            }
            if include_historical && !doc.active && doc.valid_until.is_none() {
                return false;
            }
            if let Some(cutoff) = at {
                if doc.recorded_at.as_str() > cutoff {
                    return false;
                }
            }
            if let Some(scope) = scope_path {
                let matches_scope = if scope.contains('/') {
                    doc.shelves.iter().any(|s| s == scope)
                } else {
                    let prefix = format!("{scope}/");
                    doc.shelves.iter().any(|s| s.starts_with(&prefix))
                };
                if !matches_scope {
                    return false;
                }
            }
            true
        };

        let mut hits: Vec<CortexHit> = Vec::with_capacity(candidates.len().min(64));
        for (seq, acc) in candidates {
            let Some(doc) = self.docs.get(&seq) else {
                continue;
            };
            if !passes_filter(doc) {
                continue;
            }

            // Channel 5: 64-bit Bitwise SimHash Similarity (single POPCNT instruction)
            let simhash_sim = if q_hash == 0 || doc.simhash == 0 {
                0.0
            } else {
                (64 - (q_hash ^ doc.simhash).count_ones()) as f64 / 64.0
            };
            let simhash_boost = 0.02 * ((simhash_sim - 0.5).max(0.0) * 2.0);

            // Channel 6: ACT-R Base-Level Activation (O(1) integer subtraction, no RFC3339 parse!)
            let activation = self.activation_for(seq, doc, now_secs);
            let fused_score = acc.fused + simhash_boost + 0.018 * activation;

            hits.push(CortexHit {
                seq,
                encounter_id: doc.encounter_id.clone(),
                fused_score,
                bm25_rank: acc.bm25_rank,
                entity_hits: acc.entity_hits,
                trigram_hits: acc.trigram_hits,
                assoc_hits: acc.assoc_hits,
                simhash_sim,
                activation,
                dense_sim: 0.0,
            });
        }

        hits.sort_by(|a, b| {
            b.fused_score
                .partial_cmp(&a.fused_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.seq.cmp(&a.seq))
        });

        // Channel 9: per-namespace dense vector index + adaptive confidence-aware RRF.
        if let Some(q_raw) = query_embedding {
            if !q_raw.is_empty() && !self.dense_vecs.is_empty() {
                let q_vec = crate::embed::l2_normalize(q_raw);
                if !q_vec.is_empty() {
                    let k_pool = (limit * 4).max(48);
                    hits.truncate(k_pool);
                    let max_lex = hits
                        .first()
                        .map(|h| h.fused_score)
                        .unwrap_or(1.0)
                        .max(1e-9);
                    let has_exact_id = !crate::index::extract_identifiers(query).is_empty()
                        && hits.first().is_some_and(|h| h.entity_hits > 0);
                    let lex_w = 1.0_f64;
                    const RRF_K: f64 = 12.0;

                    let dense_seqs: Vec<i64> = match namespace {
                        Some(ns) => self.dense_by_ns.get(ns).cloned().unwrap_or_default(),
                        None => self.dense_vecs.keys().copied().collect(),
                    };
                    let mut dense_ranked: Vec<(i64, f64)> = Vec::with_capacity(dense_seqs.len());
                    for seq in dense_seqs {
                        let (Some(v), Some(doc)) =
                            (self.dense_vecs.get(&seq), self.docs.get(&seq))
                        else {
                            continue;
                        };
                        if v.len() != q_vec.len() || !passes_filter(doc) {
                            continue;
                        }
                        let cos = crate::embed::dot_product(v, &q_vec) as f64;
                        if cos > 0.22 {
                            dense_ranked.push((seq, cos));
                        }
                    }
                    dense_ranked.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| b.0.cmp(&a.0))
                    });
                    dense_ranked.truncate(k_pool);

                    if !dense_ranked.is_empty() {
                        let max_cos = dense_ranked.first().map(|x| x.1).unwrap_or(0.0);
                        let tail_cos = dense_ranked
                            .get(9.min(dense_ranked.len().saturating_sub(1)))
                            .map(|x| x.1)
                            .unwrap_or(0.22);
                        let cos_spread = (max_cos - tail_cos).max(0.0);
                        let dense_peak_conf = ((max_cos - 0.25) / 0.45).clamp(0.0, 1.0);
                        let top_has_entity = hits.first().is_some_and(|h| h.entity_hits > 0);
                        let spread_floor =
                            if top_bm25_coverage < 0.35 && !top_has_entity { 0.55 } else { 0.25 };
                        let dense_spread_conf = (cos_spread / 0.14).clamp(spread_floor, 1.0);
                        let base_dense_w = if has_exact_id {
                            0.20
                        } else if hits.is_empty() {
                            1.25
                        } else if top_bm25_coverage >= 0.65
                            || (top_bm25_coverage >= 0.45 && top_has_entity)
                        {
                            0.40
                        } else if top_bm25_coverage >= 0.30 {
                            0.62
                        } else {
                            1.05
                        };
                        let dense_w =
                            base_dense_w * (0.45 + 0.55 * dense_peak_conf) * dense_spread_conf;

                        let lex_seqs: HashSet<i64> = hits.iter().map(|h| h.seq).collect();
                        let mut fused: HashMap<i64, f64> =
                            HashMap::with_capacity(hits.len() + dense_ranked.len());
                        let mut dense_cos: HashMap<i64, f64> =
                            HashMap::with_capacity(dense_ranked.len());
                        for (r, hit) in hits.iter().enumerate() {
                            let r = r as f64 + 1.0;
                            let contrib = lex_w
                                * (1.0 / (RRF_K + r))
                                * (0.45 + 0.55 * (hit.fused_score / max_lex));
                            *fused.entry(hit.seq).or_insert(0.0) += contrib;
                        }
                        let mut dense_only: Vec<CortexHit> = Vec::new();
                        for (r, &(seq, cos)) in dense_ranked.iter().enumerate() {
                            let r = r as f64 + 1.0;
                            let rel_cos = (cos / max_cos.max(1e-6)).clamp(0.0, 1.0);
                            let abs_cos = ((cos - 0.20) / 0.50).clamp(0.0, 1.0);
                            let contrib = dense_w
                                * (1.0 / (RRF_K + r))
                                * (0.35 + 0.35 * rel_cos + 0.30 * abs_cos);
                            *fused.entry(seq).or_insert(0.0) += contrib;
                            dense_cos.insert(seq, cos);
                            if !lex_seqs.contains(&seq) {
                                if let Some(doc) = self.docs.get(&seq) {
                                    dense_only.push(self.make_hit(
                                        seq, doc, q_hash, 0.0, None, 0, 0, 0, cos, now_secs,
                                    ));
                                }
                            }
                        }

                        let mut merged: Vec<CortexHit> = Vec::with_capacity(fused.len());
                        for mut hit in hits.drain(..) {
                            if let Some(&f) = fused.get(&hit.seq) {
                                hit.fused_score = f;
                                hit.dense_sim = dense_cos.get(&hit.seq).copied().unwrap_or(0.0);
                                merged.push(hit);
                            }
                        }
                        for mut hit in dense_only {
                            if let Some(&f) = fused.get(&hit.seq) {
                                hit.fused_score = f;
                                merged.push(hit);
                            }
                        }
                        merged.sort_by(|a, b| {
                            b.fused_score
                                .partial_cmp(&a.fused_score)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| b.seq.cmp(&a.seq))
                        });
                        hits = merged;
                    }
                }
            }
        }

        // Channel 10: ordinal & chronological occurrence selector.
        if let Some(ord_q) = crate::ordinal::parse_ordinal_query(query) {
            if !ord_q.focus_terms.is_empty() {
                let eff_n = global_n_docs;
                let mut cand_seqs: HashSet<i64> = HashSet::new();
                let mut df_map: HashMap<String, usize> = HashMap::new();
                let mut total_focus_idf = 0.0_f64;
                let mut rarest_term: Option<(String, usize)> = None;
                for ft in &ord_q.focus_terms {
                    let mut forms = vec![ft.as_str()];
                    let stem = light_stem(ft);
                    if let Some(ref s) = stem {
                        forms.push(s.as_str());
                    }
                    let mut seen_seq: HashSet<i64> = HashSet::new();
                    for form in &forms {
                        if let Some(list) = self.postings.get(*form) {
                            for &(seq, _) in self.posting_slice(list, namespace) {
                                if seen_seq.insert(seq) {
                                    cand_seqs.insert(seq);
                                }
                            }
                        }
                    }
                    let df = self.focus_df(ft, namespace);
                    df_map.insert(ft.clone(), df);
                    let idf = (((eff_n - df as f64 + 0.5) / (df as f64 + 0.5)) + 1.0)
                        .ln()
                        .max(0.05);
                    total_focus_idf += idf;
                    if df > 0 {
                        let better = match rarest_term {
                            Some((_, best_df)) => df < best_df,
                            None => true,
                        };
                        if better {
                            rarest_term = Some((ft.clone(), df));
                        }
                    }
                }
                let total_focus_idf = total_focus_idf.max(1e-9);
                let phrase_norm = collapse_ws_lower(&ord_q.focus_phrase);
                let phrase_ok = phrase_norm.len() >= 5;

                struct Occur {
                    seq: i64,
                    idf_cov: f64,
                    phrase_match: bool,
                    rarest_matched: bool,
                }
                let mut occs: Vec<Occur> = Vec::with_capacity(cand_seqs.len());
                for &seq in &cand_seqs {
                    let Some(doc) = self.docs.get(&seq) else {
                        continue;
                    };
                    if !passes_filter(doc) {
                        continue;
                    }
                    let doc_text = collapse_ws_lower(&doc.text);
                    let phrase_match = phrase_ok && doc_text.contains(&phrase_norm);
                    let mut matched_idf = 0.0_f64;
                    let mut rarest_matched = false;
                    for ft in &ord_q.focus_terms {
                        if doc_matches_term(doc, ft) {
                            let df = *df_map.get(ft).unwrap_or(&0);
                            matched_idf += (((eff_n - df as f64 + 0.5) / (df as f64 + 0.5))
                                + 1.0)
                                .ln()
                                .max(0.05);
                            if rarest_term.as_ref().is_some_and(|(rt, _)| rt == ft) {
                                rarest_matched = true;
                            }
                        }
                    }
                    occs.push(Occur {
                        seq,
                        idf_cov: matched_idf / total_focus_idf,
                        phrase_match,
                        rarest_matched,
                    });
                }

                // Resolve chronological occurrences for Nth/Last targets.
                let mut occurrences: Option<Vec<i64>> = None;
                match ord_q.target {
                    crate::ordinal::OrdinalTarget::NthFromStart(_)
                    | crate::ordinal::OrdinalTarget::Last(_) => {
                        let tier_a: Vec<i64> = occs
                            .iter()
                            .filter(|o| o.phrase_match)
                            .map(|o| o.seq)
                            .collect();
                        let mut chosen: Vec<i64> = if tier_a.len() >= 2 {
                            tier_a
                        } else {
                            let max_cov =
                                occs.iter().map(|o| o.idf_cov).fold(0.0_f64, f64::max);
                            let thresh = (max_cov * 0.75).max(0.55);
                            occs.iter()
                                .filter(|o| o.rarest_matched && o.idf_cov >= thresh)
                                .map(|o| o.seq)
                                .collect()
                        };
                        if chosen.len() >= 2 {
                            chosen.sort_by(|&a, &b| {
                                let ea = self
                                    .docs
                                    .get(&a)
                                    .map(|d| parse_epoch_secs(&d.recorded_at))
                                    .unwrap_or(i64::MAX);
                                let eb = self
                                    .docs
                                    .get(&b)
                                    .map(|d| parse_epoch_secs(&d.recorded_at))
                                    .unwrap_or(i64::MAX);
                                ea.cmp(&eb).then_with(|| a.cmp(&b))
                            });
                            occurrences = Some(chosen);
                        }
                    }
                    _ => {}
                }

                // Priority list (target first, then neighbors) per ordinal target.
                let mut priority: Vec<i64> = Vec::new();
                match ord_q.target {
                    crate::ordinal::OrdinalTarget::NthFromStart(k) => {
                        if let Some(occ) = occurrences.as_ref() {
                            if let Some(t) = k.checked_sub(1).filter(|&i| i < occ.len()) {
                                priority.push(occ[t]);
                                for d in [1usize, 2] {
                                    if t >= d {
                                        priority.push(occ[t - d]);
                                    }
                                    if t + d < occ.len() {
                                        priority.push(occ[t + d]);
                                    }
                                }
                            }
                        }
                    }
                    crate::ordinal::OrdinalTarget::Last(k) => {
                        if let Some(occ) = occurrences.as_ref() {
                            if let Some(t) = occ
                                .len()
                                .checked_sub(k)
                                .filter(|&i| k > 0 && i < occ.len())
                            {
                                priority.push(occ[t]);
                                for d in [1usize, 2] {
                                    if t >= d {
                                        priority.push(occ[t - d]);
                                    }
                                    if t + d < occ.len() {
                                        priority.push(occ[t + d]);
                                    }
                                }
                            }
                        }
                    }
                    crate::ordinal::OrdinalTarget::BeforeAnchor
                    | crate::ordinal::OrdinalTarget::AfterAnchor => {
                        let mut best: Option<(f64, f64, i64)> = None;
                        for o in &occs {
                            if o.idf_cov >= 0.55 {
                                let lex = hits
                                    .iter()
                                    .find(|h| h.seq == o.seq)
                                    .map(|h| h.fused_score)
                                    .unwrap_or(0.0);
                                let cand = (o.idf_cov, lex, o.seq);
                                let better = match best {
                                    None => true,
                                    Some((c, l, s)) => {
                                        cand.0 > c
                                            || (cand.0 == c && (cand.1 > l || (cand.1 == l && cand.2 > s)))
                                    }
                                };
                                if better {
                                    best = Some(cand);
                                }
                            }
                        }
                        if let Some((_, _, anchor_seq)) = best {
                            if let Some(anchor_doc) = self.docs.get(&anchor_seq) {
                                let ns_scope = anchor_doc.namespace.clone();
                                let session_count = self
                                    .docs
                                    .values()
                                    .filter(|d| {
                                        d.namespace == ns_scope
                                            && d.session_id == anchor_doc.session_id
                                            && d.active
                                            && passes_filter(d)
                                    })
                                    .count();
                                let mut group: Vec<i64> = Vec::new();
                                for (&seq, doc) in &self.docs {
                                    if doc.namespace != ns_scope {
                                        continue;
                                    }
                                    if session_count >= 2
                                        && doc.session_id != anchor_doc.session_id
                                    {
                                        continue;
                                    }
                                    if !passes_filter(doc) {
                                        continue;
                                    }
                                    group.push(seq);
                                }
                                group.sort_by(|&a, &b| {
                                    let ea = self
                                        .docs
                                        .get(&a)
                                        .map(|d| parse_epoch_secs(&d.recorded_at))
                                        .unwrap_or(i64::MAX);
                                    let eb = self
                                        .docs
                                        .get(&b)
                                        .map(|d| parse_epoch_secs(&d.recorded_at))
                                        .unwrap_or(i64::MAX);
                                    ea.cmp(&eb).then_with(|| a.cmp(&b))
                                });
                                if let Some(pos) = group.iter().position(|&s| s == anchor_seq) {
                                    if matches!(
                                        ord_q.target,
                                        crate::ordinal::OrdinalTarget::BeforeAnchor
                                    ) {
                                        for d in 1..=3 {
                                            if pos >= d {
                                                priority.push(group[pos - d]);
                                            }
                                        }
                                    } else {
                                        for d in 1..=3 {
                                            if pos + d < group.len() {
                                                priority.push(group[pos + d]);
                                            }
                                        }
                                    }
                                    priority.push(anchor_seq);
                                }
                            }
                        }
                    }
                }

                if !priority.is_empty() {
                    let mut by_seq: HashMap<i64, CortexHit> =
                        hits.into_iter().map(|h| (h.seq, h)).collect();
                    let mut out: Vec<CortexHit> = Vec::new();
                    let mut seen: HashSet<i64> = HashSet::new();
                    let mut score = 10.0_f64;
                    for seq in priority {
                        if !seen.insert(seq) {
                            continue;
                        }
                        let mut hit = match by_seq.remove(&seq) {
                            Some(h) => h,
                            None => match self.docs.get(&seq) {
                                Some(doc) => {
                                    self.make_hit(seq, doc, q_hash, 0.0, None, 0, 0, 0, 0.0, now_secs)
                                }
                                None => continue,
                            },
                        };
                        hit.fused_score = score;
                        score = (score - 0.5_f64).max(0.1);
                        out.push(hit);
                    }
                    let floor = out.last().map(|h| h.fused_score).unwrap_or(0.0);
                    let cap = (floor - 0.01).max(0.0);
                    let mut rest: Vec<CortexHit> = by_seq.into_values().collect();
                    rest.sort_by(|a, b| {
                        b.fused_score
                            .partial_cmp(&a.fused_score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| b.seq.cmp(&a.seq))
                    });
                    for mut hit in rest {
                        if hit.fused_score > cap {
                            hit.fused_score = cap;
                        }
                        out.push(hit);
                    }
                    hits = out;
                }
            }
        }

        hits.truncate(limit);
        hits
    }

    /// Pure-RAM scope/vault listing sorted by `(salience DESC, seq DESC)`.
    pub fn list_scope_seqs(
        &self,
        scope_path: &str,
        include_historical: bool,
        include_passing: bool,
        at: Option<&str>,
        limit: usize,
    ) -> Vec<(i64, f64)> {
        self.list_scope_seqs_ns(
            None,
            scope_path,
            include_historical,
            include_passing,
            at,
            limit,
        )
    }

    /// Namespace-aware pure-RAM scope/vault listing sorted by `(salience DESC, seq DESC)`.
    pub fn list_scope_seqs_ns(
        &self,
        namespace: Option<&str>,
        scope_path: &str,
        include_historical: bool,
        include_passing: bool,
        at: Option<&str>,
        limit: usize,
    ) -> Vec<(i64, f64)> {
        if limit == 0 || self.shelf_index.is_empty() {
            return Vec::new();
        }

        let is_shelf = scope_path.contains('/');
        let mut out: Vec<(i64, f64)> = Vec::new();

        if is_shelf {
            if let Some(seqs) = self.shelf_index.get(scope_path) {
                out.reserve(seqs.len().min(limit * 4));
                for &seq in seqs {
                    let Some(doc) = self.docs.get(&seq) else {
                        continue;
                    };
                    if let Some(ns) = namespace {
                        if doc.namespace != ns {
                            continue;
                        }
                    }
                    if doc.tier == MemoryTier::Noise {
                        continue;
                    }
                    if !include_passing && doc.tier == MemoryTier::Passing {
                        continue;
                    }
                    if !include_historical && (!doc.active || doc.valid_until.is_some()) {
                        continue;
                    }
                    if include_historical && !doc.active && doc.valid_until.is_none() {
                        continue;
                    }
                    if let Some(cutoff) = at {
                        if doc.recorded_at.as_str() > cutoff {
                            continue;
                        }
                    }
                    out.push((doc.seq, doc.salience));
                }
            }
        } else {
            let prefix = format!("{scope_path}/");
            let mut seen: HashSet<i64> = HashSet::new();
            for (shelf, seqs) in &self.shelf_index {
                if !shelf.starts_with(&prefix) {
                    continue;
                }
                for &seq in seqs {
                    if !seen.insert(seq) {
                        continue;
                    }
                    let Some(doc) = self.docs.get(&seq) else {
                        continue;
                    };
                    if let Some(ns) = namespace {
                        if doc.namespace != ns {
                            continue;
                        }
                    }
                    if doc.tier == MemoryTier::Noise {
                        continue;
                    }
                    if !include_passing && doc.tier == MemoryTier::Passing {
                        continue;
                    }
                    if !include_historical && (!doc.active || doc.valid_until.is_some()) {
                        continue;
                    }
                    if include_historical && !doc.active && doc.valid_until.is_none() {
                        continue;
                    }
                    if let Some(cutoff) = at {
                        if doc.recorded_at.as_str() > cutoff {
                            continue;
                        }
                    }
                    out.push((doc.seq, doc.salience));
                }
            }
        }

        if out.len() > limit {
            out.select_nth_unstable_by(limit, |a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.0.cmp(&a.0))
            });
            out.truncate(limit);
        }
        out.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.0.cmp(&a.0))
        });
        out
    }

    /// Return active emergent-self encounters (self-perspective or `self/*` shelf),
    /// optionally scoped by `namespace`, sorted by `(salience DESC, seq DESC)`.
    pub fn list_self_seqs(&self, namespace: Option<&str>, limit: usize) -> Vec<(i64, f64)> {
        if limit == 0 || self.self_seqs.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<(i64, f64)> = self
            .self_seqs
            .iter()
            .filter_map(|&seq| {
                let doc = self.docs.get(&seq)?;
                if !doc.active || doc.valid_until.is_some() || doc.tier == MemoryTier::Noise {
                    return None;
                }
                if let Some(ns) = namespace {
                    if doc.namespace != ns {
                        return None;
                    }
                }
                if doc.perspective.is_self_perspective()
                    || doc.shelves.iter().any(|s| s.starts_with("self/"))
                {
                    Some((doc.seq, doc.salience))
                } else {
                    None
                }
            })
            .collect();
        out.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.0.cmp(&a.0))
        });
        out.truncate(limit);
        out
    }

    fn remove_doc_indices(&mut self, old: &CortexDoc) {
        self.remove_doc_indices_inner(old, true);
    }

    /// O(1) reconsolidation-aware duplicate lookup.
    ///
    /// Exact content-hash hits win outright. In `Reinforce` mode a bounded
    /// SimHash band probe (at most 16 unique candidates) then applies the
    /// four-lock `is_near_duplicate` guard, so a paraphrase reinforces while a
    /// changed number, entity, or polarity stays a distinct memory.
    #[allow(clippy::too_many_arguments)]
    pub fn find_duplicate(
        &self,
        namespace: &str,
        perspective: MemoryPerspective,
        speaker: &str,
        content_hash: &str,
        text: &str,
        terms: &[String],
        entities: &[String],
        simhash: u64,
        emb: Option<&[f32]>,
        mode: crate::dedup::DedupMode,
    ) -> Option<(i64, String, crate::dedup::DedupMatchKind, f64)> {
        use crate::dedup::{is_near_duplicate, simhash_bands, DedupMatchKind, DedupMode};

        if mode == DedupMode::Off {
            return None;
        }

        if let Some(&seq) = self.content_hash_index.get(content_hash) {
            if let Some(doc) = self.docs.get(&seq) {
                if Self::dedup_indexable(doc)
                    && doc.namespace == namespace
                    && doc.perspective == perspective
                {
                    return Some((seq, doc.encounter_id.clone(), DedupMatchKind::ExactHash, 1.0));
                }
            }
        }

        if mode == DedupMode::ExactOnly {
            return None;
        }

        let mut candidates: Vec<i64> = Vec::with_capacity(16);
        for (band, &key) in simhash_bands(simhash).iter().enumerate() {
            let Some(list) = self.simhash_buckets[band].get(&key) else {
                continue;
            };
            for &seq in list.iter().rev().take(8) {
                if candidates.len() >= 16 {
                    break;
                }
                if !candidates.contains(&seq) {
                    candidates.push(seq);
                }
            }
            if candidates.len() >= 16 {
                break;
            }
        }

        let mut best: Option<(i64, String, DedupMatchKind, f64)> = None;
        for seq in candidates {
            let Some(doc) = self.docs.get(&seq) else {
                continue;
            };
            if !Self::dedup_indexable(doc)
                || doc.namespace != namespace
                || doc.perspective != perspective
                || !doc.speaker.eq_ignore_ascii_case(speaker)
            {
                continue;
            }
            let cand_emb = self.dense_vecs.get(&seq).map(|v| v.as_slice());
            let Some((kind, sim)) = is_near_duplicate(
                text,
                terms,
                entities,
                simhash,
                emb,
                &doc.text,
                &doc.terms,
                &doc.entities,
                doc.simhash,
                cand_emb,
            ) else {
                continue;
            };
            let better = best.as_ref().is_none_or(|(_, _, _, best_sim)| sim > *best_sim);
            if better {
                best = Some((seq, doc.encounter_id.clone(), kind, sim));
            }
        }
        best
    }

    /// Reinforce a remembered passage in place after a restatement.
    pub fn reinforce_doc(
        &mut self,
        seq: i64,
        new_salience: f64,
        new_tier: MemoryTier,
        at: &str,
    ) {
        if let Some(doc) = self.docs.get_mut(&seq) {
            doc.salience = new_salience;
            doc.tier = new_tier;
            doc.access_count += 1;
            doc.last_accessed_at = Some(at.to_string());
        }
        if seq >= 0 {
            let idx = seq as usize;
            if idx >= self.epoch_secs.len() {
                self.epoch_secs.resize(idx + 1, i64::MIN);
            }
            self.epoch_secs[idx] = parse_epoch_secs(at);
        }
    }

    fn remove_doc_indices_inner(&mut self, old: &CortexDoc, purge_ppr: bool) {
        self.unindex_dedup_keys(old);
        if purge_ppr {
            if let Some(graph) = self.ppr_by_ns.get_mut(&old.namespace) {
                graph.remove_passage(old.seq);
            }
        }
        if let Some(count) = self.ns_doc_counts.get_mut(&old.namespace) {
            *count = count.saturating_sub(1);
        }
        if self.ns_doc_counts.get(&old.namespace) == Some(&0) {
            self.ns_doc_counts.remove(&old.namespace);
            self.ns_seq_range.remove(&old.namespace);
        }
        self.dense_vecs.remove(&old.seq);
        let mut drop_dense_ns = false;
        if let Some(list) = self.dense_by_ns.get_mut(&old.namespace) {
            list.retain(|&s| s != old.seq);
            drop_dense_ns = list.is_empty();
        }
        if drop_dense_ns {
            self.dense_by_ns.remove(&old.namespace);
        }
        self.self_seqs.remove(&old.seq);
        if old.seq >= 0 {
            let idx = old.seq as usize;
            if idx < self.doc_lengths.len() {
                let old_len = self.doc_lengths[idx] as usize;
                self.total_doc_len = self.total_doc_len.saturating_sub(old_len);
                self.doc_lengths[idx] = 0;
            }
            if idx < self.epoch_secs.len() {
                self.epoch_secs[idx] = i64::MIN;
            }
        }
        if self.id_to_seq.get(&old.encounter_id) == Some(&old.seq) {
            self.id_to_seq.remove(&old.encounter_id);
        }
        for term in &old.terms {
            if let Some(list) = self.postings.get_mut(term) {
                list.retain(|(s, _)| *s != old.seq);
                if list.is_empty() {
                    self.postings.remove(term);
                }
            }
        }
        for ent in &old.entities {
            if let Some(set) = self.entity_index.get_mut(ent) {
                set.remove(&old.seq);
                if set.is_empty() {
                    self.entity_index.remove(ent);
                }
            }
        }
        for tri in &old.trigrams {
            if let Some(set) = self.trigram_index.get_mut(tri) {
                set.remove(&old.seq);
                if set.is_empty() {
                    self.trigram_index.remove(tri);
                }
            }
        }
        if let Some(qgrams) = self.doc_quadgrams.remove(&old.seq) {
            for qg in &qgrams {
                if let Some(list) = self.quadgram_index.get_mut(qg) {
                    list.retain(|&s| s != old.seq);
                    if list.is_empty() {
                        self.quadgram_index.remove(qg);
                    }
                }
            }
        }
        for shelf in &old.shelves {
            if let Some(list) = self.shelf_index.get_mut(shelf) {
                list.retain(|&s| s != old.seq);
                if list.is_empty() {
                    self.shelf_index.remove(shelf);
                }
            }
        }
    }
}

/// Absorb a per-namespace PPR ranking into candidate scores, summing across graphs.
fn absorb_ppr(
    graph: &PprGraph,
    seed_terms: &[String],
    seed_seqs: &[i64],
    candidates: &mut HashMap<i64, ChannelAccum>,
) {
    if graph.passage_count() == 0 {
        return;
    }
    for (seq, ppr_score) in graph.rank(seed_terms, seed_seqs, 24) {
        let entry = candidates.entry(seq).or_default();
        entry.fused += 0.18 * ppr_score;
    }
}

/// Lowercase and collapse all whitespace runs to single spaces for substring checks.
fn collapse_ws_lower(text: &str) -> String {
    text.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// True when a document's terms/entities contain `term` or a light stem of it.
fn doc_matches_term(doc: &CortexDoc, term: &str) -> bool {
    if doc.terms.iter().any(|t| t == term)
        || doc.entities.iter().any(|e| e == term)
    {
        return true;
    }
    if let Some(stem) = light_stem(term) {
        if doc.terms.iter().any(|t| *t == stem) || doc.entities.iter().any(|e| *e == stem) {
            return true;
        }
    }
    false
}

fn trigrams_from_terms(terms: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for term in terms {
        let chars: Vec<char> = term.chars().collect();
        if chars.len() < 3 {
            continue;
        }
        for win in chars.windows(3) {
            let tri: String = win.iter().collect();
            if seen.insert(tri.clone()) {
                out.push(tri);
            }
        }
    }
    out
}

pub fn parse_epoch_secs(ts: &str) -> i64 {
    DateTime::parse_from_rfc3339(ts)
        .map(|dt| dt.with_timezone(&Utc).timestamp())
        .unwrap_or_else(|_| Utc::now().timestamp() - 86_400)
}

fn extract_quadgrams_from_terms(terms: &[String], max_quadgrams: usize) -> Vec<String> {
    if max_quadgrams == 0 {
        return Vec::new();
    }
    let word_chars: Vec<Vec<char>> = terms
        .iter()
        .filter(|t| {
            !t.contains(' ')
                && t.chars().any(|c| c.is_alphabetic())
                && t.chars().count() >= 5
        })
        .map(|t| t.chars().collect())
        .collect();
    if word_chars.is_empty() {
        return Vec::new();
    }
    let max_windows = word_chars
        .iter()
        .map(|w| w.len().saturating_sub(3))
        .max()
        .unwrap_or(0);
    let mut seen = HashSet::with_capacity(max_quadgrams);
    let mut out = Vec::with_capacity(max_quadgrams);
    'outer: for offset in 0..max_windows {
        for chars in &word_chars {
            if offset + 4 <= chars.len() {
                let qg: String = chars[offset..offset + 4].iter().collect();
                if seen.insert(qg.clone()) {
                    out.push(qg);
                    if out.len() >= max_quadgrams {
                        break 'outer;
                    }
                }
            }
        }
    }
    out
}

fn month_name_from_num(m: &str) -> Option<&'static str> {
    match m {
        "01" => Some("january"),
        "02" => Some("february"),
        "03" => Some("march"),
        "04" => Some("april"),
        "05" => Some("may"),
        "06" => Some("june"),
        "07" => Some("july"),
        "08" => Some("august"),
        "09" => Some("september"),
        "10" => Some("october"),
        "11" => Some("november"),
        "12" => Some("december"),
        _ => None,
    }
}

fn canonical_month_token(tok: &str) -> Option<&'static str> {
    match tok {
        "january" | "jan" => Some("january"),
        "february" | "feb" => Some("february"),
        "march" | "mar" => Some("march"),
        "april" | "apr" => Some("april"),
        "may" => Some("may"),
        "june" | "jun" => Some("june"),
        "july" | "jul" => Some("july"),
        "august" | "aug" => Some("august"),
        "september" | "sep" | "sept" => Some("september"),
        "october" | "oct" => Some("october"),
        "november" | "nov" => Some("november"),
        "december" | "dec" => Some("december"),
        _ => None,
    }
}

fn parse_day_token(tok: &str) -> Option<u32> {
    let stripped = tok
        .strip_suffix("st")
        .or_else(|| tok.strip_suffix("nd"))
        .or_else(|| tok.strip_suffix("rd"))
        .or_else(|| tok.strip_suffix("th"))
        .unwrap_or(tok);
    if stripped.is_empty() || stripped.len() > 2 || !stripped.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let day: u32 = stripped.parse().ok()?;
    if (1..=31).contains(&day) {
        Some(day)
    } else {
        None
    }
}

fn extract_query_temporal_terms(query: &str) -> Vec<String> {
    let tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric() && c != '-')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let mut out = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if let Some(month) = canonical_month_token(tok) {
            let prev_day = idx.checked_sub(1).and_then(|i| parse_day_token(&tokens[i]));
            let next_day = tokens.get(idx + 1).and_then(|t| parse_day_token(t));
            let day_opt = next_day.or(prev_day);
            let has_year_neighbor = idx
                .checked_sub(1)
                .is_some_and(|i| tokens[i].len() == 4 && tokens[i].bytes().all(|b| b.is_ascii_digit()))
                || tokens
                    .get(idx + 1)
                    .is_some_and(|t| t.len() == 4 && t.bytes().all(|b| b.is_ascii_digit()))
                || tokens
                    .get(idx + 2)
                    .is_some_and(|t| t.len() == 4 && t.bytes().all(|b| b.is_ascii_digit()));
            if month != "may" || day_opt.is_some() || has_year_neighbor {
                out.push(month.to_string());
            }
            if let Some(day) = day_opt {
                out.push(format!("{day} {month}"));
                out.push(format!("{month} {day}"));
                if day < 10 {
                    out.push(format!("0{day}"));
                } else {
                    out.push(day.to_string());
                }
            }
        }
    }
    out
}

fn extract_temporal_tokens(recorded_at: &str) -> Vec<String> {
    let bytes = recorded_at.as_bytes();
    if bytes.len() < 7
        || !bytes[0..4].iter().all(|b| b.is_ascii_digit())
        || bytes[4] != b'-'
        || !bytes[5..7].iter().all(|b| b.is_ascii_digit())
    {
        return Vec::new();
    }
    let year = &recorded_at[0..4];
    let ym = &recorded_at[0..7];
    let month_name = month_name_from_num(&recorded_at[5..7]);
    let mut out = Vec::with_capacity(8);
    out.push(year.to_string());
    out.push(ym.to_string());
    if let Some(m) = month_name {
        out.push(m.to_string());
    }
    if bytes.len() >= 10
        && bytes[7] == b'-'
        && bytes[8..10].iter().all(|b| b.is_ascii_digit())
    {
        let ymd = &recorded_at[0..10];
        out.push(ymd.to_string());
        if let Ok(day) = recorded_at[8..10].parse::<u32>() {
            if (1..=31).contains(&day) {
                let day_unpadded = day.to_string();
                let day_padded = &recorded_at[8..10];
                out.push(day_unpadded.clone());
                if day_padded != day_unpadded {
                    out.push(day_padded.to_string());
                }
                if let Some(m) = month_name {
                    out.push(format!("{day_unpadded} {m}"));
                    out.push(format!("{m} {day_unpadded}"));
                }
            }
        }
    }
    out
}

fn collapse_double_consonant(s: &str) -> String {
    let b = s.as_bytes();
    if b.len() >= 4 {
        let last = b[b.len() - 1];
        let prev = b[b.len() - 2];
        if last == prev
            && last.is_ascii_alphabetic()
            && !matches!(last, b'a' | b'e' | b'i' | b'o' | b'u' | b'l' | b's' | b'f' | b'z')
        {
            return s[..s.len() - 1].to_string();
        }
    }
    s.to_string()
}

fn light_stem(term: &str) -> Option<String> {
    if term.len() < 4 || term.chars().any(|c| c.is_ascii_digit()) {
        return None;
    }
    let stem = if let Some(s) = term.strip_suffix("ies") {
        if s.len() >= 3 { format!("{s}y") } else { return None; }
    } else if let Some(s) = term.strip_suffix("ied") {
        if s.len() >= 3 { format!("{s}y") } else { return None; }
    } else if let Some(s) = term.strip_suffix("ation") {
        if s.len() >= 5 { s.to_string() } else { return None; }
    } else if let Some(s) = term.strip_suffix("ment") {
        if s.len() >= 5 { s.to_string() } else { return None; }
    } else if let Some(s) = term.strip_suffix("ing") {
        if s.len() >= 3 { collapse_double_consonant(s) } else { return None; }
    } else if let Some(s) = term.strip_suffix("ed") {
        if s.len() >= 3 { collapse_double_consonant(s) } else { return None; }
    } else if let Some(s) = term.strip_suffix("es") {
        if s.len() >= 3
            && (s.ends_with("ch")
                || s.ends_with("sh")
                || s.ends_with('s')
                || s.ends_with('x')
                || s.ends_with('z')
                || s.ends_with('o'))
        {
            s.to_string()
        } else if s.len() >= 3 {
            format!("{s}e")
        } else {
            return None;
        }
    } else if let Some(s) = term.strip_suffix("er") {
        if s.len() >= 4 { collapse_double_consonant(s) } else { return None; }
    } else if let Some(s) = term.strip_suffix("ly") {
        if s.len() >= 4 { s.to_string() } else { return None; }
    } else if let Some(s) = term.strip_suffix('s') {
        if !term.ends_with("ss") && s.len() >= 3 { s.to_string() } else { return None; }
    } else if let Some(s) = term.strip_suffix('y') {
        if s.len() >= 5 { s.to_string() } else { return None; }
    } else if let Some(s) = term.strip_suffix('e') {
        if term.len() >= 7 { s.to_string() } else { return None; }
    } else {
        return None;
    };
    if stem != term { Some(stem) } else { None }
}

fn enrich_with_stems(terms: &[String]) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::with_capacity(terms.len() * 2);
    let mut out = Vec::with_capacity(terms.len() * 2);
    for t in terms {
        if seen.insert(t.clone()) {
            out.push(t.clone());
        }
        if let Some(stem) = light_stem(t) {
            if seen.insert(stem.clone()) {
                out.push(stem.clone());
            }
            if t.ends_with("ies") || t.ends_with("ied") {
                if let Some(stem2) = light_stem(&stem) {
                    if seen.insert(stem2.clone()) {
                        out.push(stem2);
                    }
                }
            }
        }
    }
    out
}

fn dedup_lowercase(items: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let norm = item.trim().to_lowercase();
        if !norm.is_empty() && seen.insert(norm.clone()) {
            out.push(norm);
        }
    }
    out
}

fn compute_term_frequencies(text: &str, terms: &[String]) -> Vec<(String, u32)> {
    let term_set: HashSet<&str> = terms.iter().map(|s| s.as_str()).collect();
    let mut counts: HashMap<String, u32> = HashMap::new();
    if !text.is_empty() {
        for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '@') {
            let tok = raw
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            if term_set.contains(tok.as_str()) {
                *counts.entry(tok).or_insert(0) += 1;
            }
        }
    }
    for term in terms {
        counts.entry(term.clone()).or_insert(1);
    }
    counts.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    fn make_doc(
        seq: i64,
        id: &str,
        text: &str,
        tier: MemoryTier,
        shelves: &[&str],
        recorded_at: &str,
    ) -> CortexDoc {
        CortexDoc {
            seq,
            encounter_id: id.to_string(),
            session_id: "s1".to_string(),
            namespace: "default".to_string(),
            perspective: MemoryPerspective::User,
            speaker: "user".to_string(),
            content_hash: None,
            text: text.to_string(),
            tier,
            salience: 2.0,
            recorded_at: recorded_at.to_string(),
            valid_until: None,
            access_count: 0,
            last_accessed_at: None,
            shelves: shelves.iter().map(|s| (*s).to_string()).collect(),
            entities: Vec::new(),
            terms: Vec::new(),
            trigrams: Vec::new(),
            simhash: 0,
            active: true,
        }
    }

    #[test]
    fn bm25_and_upsert_cleanup_work() {
        let mut idx = CortexIndex::new();
        idx.upsert_doc(make_doc(
            1,
            "enc-1",
            "User loves pour-over coffee with Ethiopian beans",
            MemoryTier::Standard,
            &["lifestyle/food"],
            "2026-01-01T10:00:00Z",
        ));
        idx.upsert_doc(make_doc(
            2,
            "enc-2",
            "User bought a Keychron mechanical keyboard for coding",
            MemoryTier::Standard,
            &["finance/purchases"],
            "2026-01-02T10:00:00Z",
        ));

        let hits = idx.search("Ethiopian coffee", None, false, true, None, 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].encounter_id, "enc-1");
        assert!(hits[0].bm25_rank == Some(1));

        // Upserting seq=1 with completely new text must purge old postings
        idx.upsert_doc(make_doc(
            1,
            "enc-1",
            "User switched to matcha green tea",
            MemoryTier::Standard,
            &["lifestyle/food"],
            "2026-01-03T10:00:00Z",
        ));
        let old_hits = idx.search("Ethiopian", None, false, true, None, 5);
        assert!(old_hits.is_empty());
        let new_hits = idx.search("matcha tea", None, false, true, None, 5);
        assert_eq!(new_hits.len(), 1);
        assert_eq!(new_hits[0].encounter_id, "enc-1");
    }

    #[test]
    fn entity_matching_and_scope_filtering() {
        let mut idx = CortexIndex::new();
        idx.upsert_doc(make_doc(
            1,
            "enc-prj",
            "Assigned ticket PRJ-4092 to Alice in backend",
            MemoryTier::Core,
            &["work/projects"],
            "2026-01-05T10:00:00Z",
        ));
        idx.upsert_doc(make_doc(
            2,
            "enc-trip",
            "Alice wants to visit Kyoto next spring",
            MemoryTier::Standard,
            &["plans/trips"],
            "2026-01-05T11:00:00Z",
        ));

        let hits = idx.search("PRJ-4092", None, false, true, None, 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].encounter_id, "enc-prj");
        assert!(hits[0].entity_hits >= 1);

        // Prefix scope vs exact shelf scope
        let work_hits = idx.search("Alice", Some("work"), false, true, None, 5);
        assert_eq!(work_hits.len(), 1);
        assert_eq!(work_hits[0].encounter_id, "enc-prj");

        let exact_hits = idx.search("Alice", Some("plans/trips"), false, true, None, 5);
        assert_eq!(exact_hits.len(), 1);
        assert_eq!(exact_hits[0].encounter_id, "enc-trip");
    }

    #[test]
    fn two_hop_hebbian_spreading_activation() {
        let mut idx = CortexIndex::new();
        idx.upsert_doc(make_doc(
            10,
            "enc-roast",
            "Prefers light roast single-origin brew",
            MemoryTier::Standard,
            &["lifestyle/food"],
            "2026-01-10T10:00:00Z",
        ));
        idx.upsert_doc(make_doc(
            11,
            "enc-cafe",
            "Visited Blue Bottle coffee bar downtown",
            MemoryTier::Standard,
            &["lifestyle/food"],
            "2026-01-10T11:00:00Z",
        ));

        // 2-hop graph: espresso -> coffee -> roast
        idx.add_synapses(&[
            ("espresso".to_string(), "coffee".to_string(), 2.0),
            ("coffee".to_string(), "roast".to_string(), 1.5),
        ]);
        let top = idx.top_synapses(2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].0, "espresso");

        let hits = idx.search("espresso", None, false, true, None, 5);
        assert_eq!(hits.len(), 2);
        // 1-hop ("coffee") must outrank 2-hop ("roast") due to 0.45 damping, and both have assoc_hits > 0
        assert_eq!(hits[0].encounter_id, "enc-cafe");
        assert_eq!(hits[1].encounter_id, "enc-roast");
        assert!(hits[0].assoc_hits >= 1);
        assert!(hits[1].assoc_hits >= 1);
    }

    #[test]
    fn trigram_typo_recovery_recovers_keychron_keyboard() {
        let mut idx = CortexIndex::new();
        idx.upsert_doc(make_doc(
            1,
            "enc-kb",
            "Bought a Keychron Q1 Pro mechanical keyboard",
            MemoryTier::Standard,
            &["finance/purchases"],
            "2026-01-01T10:00:00Z",
        ));
        idx.upsert_doc(make_doc(
            2,
            "enc-other",
            "Went hiking in Yosemite Valley",
            MemoryTier::Standard,
            &["episodes/events"],
            "2026-01-01T11:00:00Z",
        ));

        let hits = idx.search("Keychrn keybord", None, false, true, None, 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].encounter_id, "enc-kb");
        assert!(hits[0].trigram_hits >= 2);
    }

    #[test]
    fn simhash_similarity_and_temporal_filtering() {
        let t1: Vec<String> = ["rust", "sqlite", "memory", "engine", "index"]
            .into_iter()
            .map(String::from)
            .collect();
        let t2: Vec<String> = ["rust", "sqlite", "memory", "engine", "search"]
            .into_iter()
            .map(String::from)
            .collect();
        let t3: Vec<String> = ["banana", "smoothie", "pineapple", "coconut", "yogurt"]
            .into_iter()
            .map(String::from)
            .collect();

        let h1 = simhash_64(&t1);
        let h2 = simhash_64(&t2);
        let h3 = simhash_64(&t3);
        let sim_close = (64 - (h1 ^ h2).count_ones()) as f64 / 64.0;
        let sim_far = (64 - (h1 ^ h3).count_ones()) as f64 / 64.0;
        assert!(sim_close > sim_far);

        let mut idx = CortexIndex::new();
        idx.upsert_doc(make_doc(
            1,
            "enc-old",
            "Lives in Boston working on robotics",
            MemoryTier::Core,
            &["identity/profile"],
            "2025-01-01T00:00:00Z",
        ));
        idx.upsert_doc(make_doc(
            2,
            "enc-new",
            "Lives in Seattle working on robotics",
            MemoryTier::Core,
            &["identity/profile"],
            "2026-02-01T00:00:00Z",
        ));
        idx.upsert_doc(make_doc(
            3,
            "enc-pass",
            "Passing mention of Boston robotics club",
            MemoryTier::Passing,
            &["episodes/passing"],
            "2026-02-02T00:00:00Z",
        ));
        idx.mark_inactive("enc-old", "2026-02-01T00:00:00Z");
        idx.record_access(&["enc-new".to_string()], "2026-02-05T00:00:00Z");

        // Default excludes historical & can exclude passing
        let active_only = idx.search("robotics", None, false, false, None, 10);
        assert_eq!(active_only.len(), 1);
        assert_eq!(active_only[0].encounter_id, "enc-new");
        assert!(active_only[0].simhash_sim > 0.5);

        // Historical + point-in-time cutoff
        let past_only = idx.search(
            "robotics",
            None,
            true,
            true,
            Some("2025-06-01T00:00:00Z"),
            10,
        );
        assert_eq!(past_only.len(), 1);
        assert_eq!(past_only[0].encounter_id, "enc-old");

        // remove_doc cleans up completely
        idx.remove_doc("enc-new");
        assert_eq!(idx.len(), 2);
        let after_remove = idx.search("Seattle", None, true, true, None, 10);
        assert!(after_remove.is_empty());
    }

    #[test]
    fn sub_millisecond_search_over_2000_docs() {
        let mut idx = CortexIndex::new();
        for i in 0..2000 {
            let text = if i == 1337 {
                "Special titanium espresso grinder DF64 Gen2 on kitchen counter".to_string()
            } else {
                format!(
                    "Daily engineering log entry {i} covering server metrics latency memory storage"
                )
            };
            idx.upsert_doc(make_doc(
                i as i64 + 1,
                &format!("enc-{i}"),
                &text,
                MemoryTier::Standard,
                &["work/projects"],
                "2026-02-01T12:00:00Z",
            ));
        }

        let start = Instant::now();
        let hits = idx.search("titanium espresso grinder DF64", None, false, true, None, 5);
        let elapsed = start.elapsed();

        assert!(!hits.is_empty());
        assert_eq!(hits[0].encounter_id, "enc-1337");
        assert!(
            elapsed.as_micros() < 1000,
            "expected < 1ms search latency over 2000 docs, took {:?}",
            elapsed
        );
    }

    #[test]
    fn ppr_multi_hop_and_adjacent_dialogue_bridging() {
        let mut idx = CortexIndex::new();
        // Multi-hop: Dev -> Project Helios -> ClickHouse
        let mut d1 = make_doc(
            1,
            "enc-dev",
            "Dev leads Project Helios in backend engineering",
            MemoryTier::Standard,
            &["work/projects"],
            "2026-03-01T10:00:00Z",
        );
        d1.session_id = "s-mh-1".into();
        let mut d2 = make_doc(
            2,
            "enc-ch",
            "Project Helios stores telemetry in ClickHouse",
            MemoryTier::Standard,
            &["work/projects"],
            "2026-03-01T11:00:00Z",
        );
        d2.session_id = "s-mh-2".into();
        idx.upsert_doc(d1);
        idx.upsert_doc(d2);

        let mh_hits = idx.search("Which analytics database does Dev work with?", None, false, true, None, 5);
        assert!(
            mh_hits.iter().any(|h| h.encounter_id == "enc-ch"),
            "expected ClickHouse doc via Project Helios bridge, got {mh_hits:?}"
        );

        // Adjacent dialogue bridging: McGee's bar -> stout and lager
        let mut b1 = make_doc(
            3,
            "enc-bar",
            "Let's meet at McGee's bar after work",
            MemoryTier::Standard,
            &["episodes/events"],
            "2026-03-02T18:00:00Z",
        );
        b1.session_id = "s-bar".into();
        let mut b2 = make_doc(
            4,
            "enc-beer",
            "They serve incredible stout and lager on tap",
            MemoryTier::Standard,
            &["lifestyle/food"],
            "2026-03-02T18:02:00Z",
        );
        b2.session_id = "s-bar".into();
        idx.upsert_doc(b1);
        idx.upsert_doc(b2);

        let bar_hits = idx.search("What drinks at McGee's bar?", None, false, true, None, 5);
        assert!(
            bar_hits.iter().any(|h| h.encounter_id == "enc-beer"),
            "expected stout and lager turn via session edge, got {bar_hits:?}"
        );
    }

    #[test]
    fn channel8_quadgram_bridges_morphological_variants_and_temporal_day_month_cues() {
        let mut idx = CortexIndex::new();
        idx.upsert_doc(make_doc(
            1,
            "enc-photo",
            "She bought a new photo lens for her trip",
            MemoryTier::Standard,
            &["lifestyle/hobbies"],
            "2023-05-07T14:00:00Z",
        ));
        idx.upsert_doc(make_doc(
            2,
            "enc-allergy",
            "Severe allergic reaction to tree nuts",
            MemoryTier::Core,
            &["lifestyle/health"],
            "2023-06-12T10:00:00Z",
        ));

        let hits_morph = idx.search("photography lens", None, false, true, None, 5);
        assert!(
            hits_morph.iter().any(|h| h.encounter_id == "enc-photo"),
            "expected 'photography' to bridge to 'photo' via Channel 8, got {hits_morph:?}"
        );

        let hits_allergy = idx.search("food allergies", None, false, true, None, 5);
        assert!(
            hits_allergy.iter().any(|h| h.encounter_id == "enc-allergy"),
            "expected 'allergies' to bridge to 'allergic' via Channel 8, got {hits_allergy:?}"
        );

        let hits_date = idx.search("What happened on 7 May 2023?", None, false, true, None, 5);
        assert_eq!(
            hits_date.first().map(|h| h.encounter_id.as_str()),
            Some("enc-photo"),
            "expected 7 May 2023 temporal query to rank enc-photo first, got {hits_date:?}"
        );
    }

    fn make_doc_ns(
        seq: i64,
        id: &str,
        session: &str,
        ns: &str,
        text: &str,
        recorded_at: &str,
    ) -> CortexDoc {
        let mut doc = make_doc(seq, id, text, MemoryTier::Standard, &[], recorded_at);
        doc.session_id = session.to_string();
        doc.namespace = ns.to_string();
        doc
    }

    #[test]
    fn channel9_dense_rrf_surfaces_semantic_match() {
        let mut idx = CortexIndex::new();
        idx.upsert_doc(make_doc(
            1,
            "enc-lexical",
            "User drinks caffeine every morning",
            MemoryTier::Standard,
            &[],
            "2026-01-01T10:00:00Z",
        ));
        idx.upsert_doc(make_doc(
            2,
            "enc-dense",
            "The barista pulls a smooth espresso shot",
            MemoryTier::Standard,
            &[],
            "2026-01-02T10:00:00Z",
        ));
        idx.set_embedding(1, vec![0.0, 1.0]);
        idx.set_embedding(2, vec![1.0, 0.0]);
        assert_eq!(idx.embedding_count(), 2);

        let hits = idx.search_with_namespace_and_embedding(
            "caffeine morning",
            Some("default"),
            None,
            false,
            true,
            None,
            Some(&[1.0, 0.0]),
            5,
        );
        assert!(
            hits.iter().any(|h| h.encounter_id == "enc-dense"),
            "dense-only doc must surface via RRF: {hits:?}"
        );
        assert!(
            hits.iter().any(|h| h.dense_sim > 0.5),
            "expected dense similarity recorded: {hits:?}"
        );
    }

    #[test]
    fn channel10_ordinal_selects_first_second_and_last() {
        let mut idx = CortexIndex::new();
        let dates = [
            "2026-01-01T10:00:00Z",
            "2026-02-01T10:00:00Z",
            "2026-03-01T10:00:00Z",
            "2026-04-01T10:00:00Z",
        ];
        for (i, d) in dates.iter().enumerate() {
            idx.upsert_doc(make_doc(
                i as i64 + 1,
                &format!("dep{i}"),
                &format!("deployment number {}", i + 1),
                MemoryTier::Standard,
                &[],
                d,
            ));
        }
        let first = idx.search("what was the 1st deployment?", None, false, true, None, 5);
        assert_eq!(
            first.first().map(|h| h.encounter_id.as_str()),
            Some("dep0"),
            "{first:?}"
        );
        let second = idx.search("what was the 2nd deployment?", None, false, true, None, 5);
        assert_eq!(
            second.first().map(|h| h.encounter_id.as_str()),
            Some("dep1"),
            "{second:?}"
        );
        let last = idx.search("what was the last deployment?", None, false, true, None, 5);
        assert_eq!(
            last.first().map(|h| h.encounter_id.as_str()),
            Some("dep3"),
            "{last:?}"
        );
    }

    #[test]
    fn channel10_before_after_anchor_selects_adjacent_turns() {
        let mut idx = CortexIndex::new();
        idx.upsert_doc(make_doc_ns(1, "m0", "s1", "default", "We discussed quarterly planning", "2026-01-01T09:00:00Z"));
        idx.upsert_doc(make_doc_ns(2, "m1", "s1", "default", "Backed up the production database", "2026-01-01T10:00:00Z"));
        idx.upsert_doc(make_doc_ns(3, "m2", "s1", "default", "Ran the database migration to Postgres", "2026-01-01T11:00:00Z"));
        idx.upsert_doc(make_doc_ns(4, "m3", "s1", "default", "Monitored the migration dashboard for errors", "2026-01-01T12:00:00Z"));
        idx.upsert_doc(make_doc_ns(5, "m4", "s1", "default", "Closed the sprint retro notes", "2026-01-01T13:00:00Z"));

        let before = idx.search(
            "what happened right before the database migration?",
            None,
            false,
            true,
            None,
            5,
        );
        assert_eq!(
            before.first().map(|h| h.encounter_id.as_str()),
            Some("m1"),
            "{before:?}"
        );
        let after = idx.search(
            "what happened immediately after the database migration?",
            None,
            false,
            true,
            None,
            5,
        );
        assert_eq!(
            after.first().map(|h| h.encounter_id.as_str()),
            Some("m3"),
            "{after:?}"
        );
    }

    #[test]
    fn channel10_rejects_ordinal_false_positives() {
        assert!(crate::ordinal::parse_ordinal_query("How long ago was Caroline's 18th birthday?")
            .is_none());
        assert!(crate::ordinal::parse_ordinal_query("How many plants did I acquire in the last month?")
            .is_none());
    }

    #[test]
    fn multi_tenant_ns_counts_and_ppr_isolation() {
        let mut idx = CortexIndex::new();
        idx.upsert_doc(make_doc_ns(1, "a1", "sa", "alpha", "Helios analytics pipeline build", "2026-01-01T10:00:00Z"));
        idx.upsert_doc(make_doc_ns(2, "a2", "sa", "alpha", "Helios dashboard drilldown build", "2026-01-02T10:00:00Z"));
        idx.upsert_doc(make_doc_ns(3, "b1", "sb", "beta", "Kyoto travel itinerary planning", "2026-01-03T10:00:00Z"));

        assert_eq!(idx.ns_doc_counts.get("alpha").copied(), Some(2));
        assert_eq!(idx.ns_doc_counts.get("beta").copied(), Some(1));

        // Same-namespace causal edge only.
        idx.add_causal_edge(1, 2);
        assert_eq!(
            idx.ppr_for_namespace("alpha").map(|g| g.passage_count()),
            Some(2)
        );
        assert_eq!(
            idx.ppr_for_namespace("beta").map(|g| g.passage_count()),
            Some(1)
        );

        let beta_hits =
            idx.search_with_namespace("planning", Some("beta"), None, false, true, None, 5);
        assert!(!beta_hits.is_empty(), "expected a beta hit");
        assert!(
            beta_hits.iter().all(|h| h.encounter_id == "b1"),
            "beta search must not leak alpha docs: {beta_hits:?}"
        );

        // Removing a doc decrements the tenant count exactly once.
        idx.remove_doc("a2");
        assert_eq!(idx.ns_doc_counts.get("alpha").copied(), Some(1));
        assert_eq!(idx.len(), 2);
    }

    #[test]
    fn relative_date_yesterday_resolves_to_may_7() {
        let mut idx = CortexIndex::new();
        idx.upsert_doc(make_doc_ns(1, "d1", "s1", "default", "Bought a new mountain bike", "2026-05-07T10:00:00Z"));
        idx.upsert_doc(make_doc_ns(2, "d2", "s1", "default", "Attended a Rust conference talk", "2026-05-05T10:00:00Z"));
        let hits = idx.search(
            "what did I do yesterday",
            None,
            false,
            true,
            Some("2026-05-08T12:00:00Z"),
            5,
        );
        assert_eq!(
            hits.first().map(|h| h.encounter_id.as_str()),
            Some("d1"),
            "{hits:?}"
        );
    }

    #[test]
    fn multi_tenant_idf_and_bm25_unaffected_by_200_other_namespaces() {
        let mut idx = CortexIndex::new();
        let mut seq = 1i64;
        // 200 distractor tenants x 20 docs, each repeating the common word "budget"
        // so its global DF is 4000+ while the rare term "quasar" stays at DF 1.
        for ns in 0..200 {
            let name = format!("tenant_{ns:03}");
            for d in 0..20 {
                let text = format!(
                    "tenant {ns} daily budget memo number {d} covering ordinary operating expenses"
                );
                let mut doc = make_doc(
                    seq,
                    &format!("enc-{ns}-{d}"),
                    &text,
                    MemoryTier::Standard,
                    &[],
                    "2026-01-01T10:00:00Z",
                );
                doc.namespace = name.clone();
                doc.session_id = format!("s-{ns}-{d}");
                idx.upsert_doc(doc);
                seq += 1;
            }
        }
        // Target tenant: ten docs; only the first mentions the rare "quasar" term.
        for d in 0..10 {
            let text = if d == 0 {
                "The quasar astronomy project requested a budget extension".to_string()
            } else {
                format!("Routine tenant target budget note {d} about general operations")
            };
            let mut doc = make_doc(
                seq,
                &format!("enc-target-{d}"),
                &text,
                MemoryTier::Standard,
                &[],
                "2026-01-01T10:00:00Z",
            );
            doc.namespace = "tenant_target".to_string();
            doc.session_id = format!("s-target-{d}");
            idx.upsert_doc(doc);
            seq += 1;
        }

        assert_eq!(idx.docs.len(), 4010);
        let start = Instant::now();
        let hits = idx.search_with_namespace(
            "quasar budget",
            Some("tenant_target"),
            None,
            false,
            true,
            None,
            5,
        );
        let elapsed = start.elapsed();
        assert!(!hits.is_empty(), "expected hits for tenant_target");
        assert_eq!(
            hits[0].encounter_id, "enc-target-0",
            "rare-term doc must rank #1 despite 4000+ distractor budget docs: {hits:?}"
        );
        assert!(
            elapsed.as_micros() < 2000,
            "expected < 2ms namespaced search over 4010 docs, took {:?}",
            elapsed
        );
    }
}
