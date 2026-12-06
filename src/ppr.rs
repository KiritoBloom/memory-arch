use std::cell::RefCell;
use std::collections::HashMap;

/// Default bidirectional weight for intra-session dialogue continuity edges.
pub const DEFAULT_SESSION_EDGE_WEIGHT: f64 = 0.65;
/// Default bidirectional weight for causal / entanglement edges (e.g. user turn <-> agent thought).
pub const DEFAULT_CAUSAL_EDGE_WEIGHT: f64 = 0.90;
/// Default bidirectional weight for cross-session consolidation bridges.
pub const DEFAULT_CONSOLIDATED_EDGE_WEIGHT: f64 = 0.72;

const PPR_ALPHA: f64 = 0.22;
const PPR_ITERATIONS: usize = 8;
const MIN_SCORE_THRESHOLD: f64 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeKind {
    Passage(i64),
    Concept,
    Inactive,
}

#[derive(Debug, Default)]
struct PprScratch {
    p: Vec<f64>,
    cur: Vec<f64>,
    next: Vec<f64>,
    p_indices: Vec<u32>,
}

thread_local! {
    static PPR_SCRATCH: RefCell<PprScratch> = RefCell::new(PprScratch::default());
}

/// HippoRAG 2-inspired pure-Rust sparse tripartite Personalized PageRank graph.
///
/// Connects:
/// - Passage nodes (`seq: i64`) <-> Concept/Entity/Temporal nodes (`term: String`)
/// - Passage nodes <-> Passage nodes via intra-session continuity and causal edges
#[derive(Debug, Clone, Default)]
pub struct PprGraph {
    passage_to_id: HashMap<i64, u32>,
    concept_to_id: HashMap<String, u32>,
    node_kind: Vec<NodeKind>,
    adj: Vec<Vec<(u32, f64)>>,
    out_weight: Vec<f64>,
    edge_count: usize,
}

impl PprGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn passage_count(&self) -> usize {
        self.passage_to_id.len()
    }

    pub fn concept_count(&self) -> usize {
        self.concept_to_id.len()
    }

    pub fn node_count(&self) -> usize {
        self.node_kind.len()
    }

    /// Number of directed edges currently stored in the graph.
    pub fn edge_count(&self) -> usize {
        self.edge_count
    }

    fn get_or_insert_passage(&mut self, seq: i64) -> u32 {
        if let Some(&id) = self.passage_to_id.get(&seq) {
            return id;
        }
        let id = self.node_kind.len() as u32;
        self.node_kind.push(NodeKind::Passage(seq));
        self.adj.push(Vec::new());
        self.out_weight.push(0.0);
        self.passage_to_id.insert(seq, id);
        id
    }

    fn get_or_insert_concept(&mut self, term: &str) -> u32 {
        if let Some(&id) = self.concept_to_id.get(term) {
            return id;
        }
        let id = self.node_kind.len() as u32;
        self.node_kind.push(NodeKind::Concept);
        self.adj.push(Vec::new());
        self.out_weight.push(0.0);
        self.concept_to_id.insert(term.to_string(), id);
        id
    }

    fn upsert_directed_edge(&mut self, u: u32, v: u32, weight: f64) {
        let u_idx = u as usize;
        for (nbr, existing_w) in &mut self.adj[u_idx] {
            if *nbr == v {
                let new_w = existing_w.max(weight);
                self.out_weight[u_idx] += new_w - *existing_w;
                *existing_w = new_w;
                return;
            }
        }
        self.adj[u_idx].push((v, weight));
        self.out_weight[u_idx] += weight;
        self.edge_count += 1;
    }

    fn remove_neighbor_edge(&mut self, node_id: u32, target: u32, expected_weight: f64) {
        let idx = node_id as usize;
        let list = &mut self.adj[idx];
        if let Some(pos) = list.iter().position(|&(nbr, _)| nbr == target) {
            list.swap_remove(pos);
            self.edge_count = self.edge_count.saturating_sub(1);
        }
        if list.is_empty() {
            self.out_weight[idx] = 0.0;
        } else {
            self.out_weight[idx] = (self.out_weight[idx] - expected_weight).max(0.0);
        }
    }

    /// Insert or update a passage node's bidirectional edges to concept/entity/temporal terms.
    ///
    /// Any prior concept edges for `seq` are cleanly removed while preserving passage-to-passage
    /// session or causal edges.
    pub fn upsert_passage(
        &mut self,
        seq: i64,
        terms_with_weights: &[(String, f64)],
        entities_with_weights: &[(String, f64)],
    ) {
        let p_id = self.get_or_insert_passage(seq);
        let p_idx = p_id as usize;

        // Detach prior concept edges while retaining passage-to-passage edges.
        let old_edges = std::mem::take(&mut self.adj[p_idx]);
        self.edge_count = self.edge_count.saturating_sub(old_edges.len());
        let mut kept_edges = Vec::new();
        let mut kept_weight = 0.0;

        for (nbr_id, old_w) in old_edges {
            match self.node_kind[nbr_id as usize] {
                NodeKind::Concept => {
                    self.remove_neighbor_edge(nbr_id, p_id, old_w);
                }
                NodeKind::Passage(_) => {
                    kept_edges.push((nbr_id, old_w));
                    kept_weight += old_w;
                    self.edge_count += 1;
                }
                NodeKind::Inactive => {}
            }
        }
        self.adj[p_idx] = kept_edges;
        self.out_weight[p_idx] = kept_weight;

        // Merge & deduplicate normalized terms and entities.
        let mut merged: HashMap<String, f64> =
            HashMap::with_capacity(terms_with_weights.len() + entities_with_weights.len());
        for (raw, w) in terms_with_weights.iter().chain(entities_with_weights.iter()) {
            if !w.is_finite() || *w <= 0.0 {
                continue;
            }
            let key = raw.trim().to_lowercase();
            if key.is_empty() {
                continue;
            }
            *merged.entry(key).or_insert(0.0) += *w;
        }

        if merged.is_empty() {
            return;
        }

        self.adj[p_idx].reserve(merged.len());
        let mut added_p_weight = 0.0;
        for (term, w) in merged {
            let c_id = self.get_or_insert_concept(&term);
            self.adj[p_idx].push((c_id, w));
            self.adj[c_id as usize].push((p_id, w));
            self.out_weight[c_id as usize] += w;
            added_p_weight += w;
            self.edge_count += 2;
        }
        self.out_weight[p_idx] += added_p_weight;
    }

    /// Add a bidirectional intra-session dialogue continuity edge between consecutive turns.
    pub fn add_session_edge(&mut self, prev_seq: i64, seq: i64, weight: f64) {
        self.add_passage_edge(prev_seq, seq, weight);
    }

    /// Add a bidirectional causal/entanglement edge linking user events and agent thoughts/confirmations.
    pub fn add_causal_edge(&mut self, from_seq: i64, to_seq: i64, weight: f64) {
        self.add_passage_edge(from_seq, to_seq, weight);
    }

    /// Add a bidirectional consolidation bridge between two cross-session passages.
    pub fn add_consolidated_edge(&mut self, seq_a: i64, seq_b: i64, weight: f64) {
        self.add_passage_edge(seq_a, seq_b, weight);
    }

    fn add_passage_edge(&mut self, seq_a: i64, seq_b: i64, weight: f64) {
        if seq_a == seq_b || !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let a_id = self.get_or_insert_passage(seq_a);
        let b_id = self.get_or_insert_passage(seq_b);
        self.upsert_directed_edge(a_id, b_id, weight);
        self.upsert_directed_edge(b_id, a_id, weight);
    }

    /// Cleanly detach a forgotten passage and all its incident edges from the graph.
    pub fn remove_passage(&mut self, seq: i64) {
        let Some(p_id) = self.passage_to_id.remove(&seq) else {
            return;
        };
        let p_idx = p_id as usize;
        let neighbors = std::mem::take(&mut self.adj[p_idx]);
        self.edge_count = self.edge_count.saturating_sub(neighbors.len());
        for (nbr_id, old_w) in neighbors {
            self.remove_neighbor_edge(nbr_id, p_id, old_w);
        }
        self.out_weight[p_idx] = 0.0;
        self.node_kind[p_idx] = NodeKind::Inactive;
    }

    /// Run 8 power iterations of degree-normalized Personalized PageRank (`alpha = 0.22`)
    /// seeded from `seed_terms` (inverse-log-degree weighted) and `seed_seqs`.
    ///
    /// Returns top `limit` passage `(seq, normalized_score)` pairs sorted descending.
    pub fn rank(&self, seed_terms: &[String], seed_seqs: &[i64], limit: usize) -> Vec<(i64, f64)> {
        if limit == 0 || self.node_kind.is_empty() || self.passage_to_id.is_empty() {
            return Vec::new();
        }

        PPR_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.rank_with_scratch(seed_terms, seed_seqs, limit, &mut scratch)
            } else {
                let mut local = PprScratch::default();
                self.rank_with_scratch(seed_terms, seed_seqs, limit, &mut local)
            }
        })
    }

    fn rank_with_scratch(
        &self,
        seed_terms: &[String],
        seed_seqs: &[i64],
        limit: usize,
        scratch: &mut PprScratch,
    ) -> Vec<(i64, f64)> {
        let n = self.node_kind.len();
        scratch.p.clear();
        scratch.p.resize(n, 0.0);
        scratch.cur.clear();
        scratch.cur.resize(n, 0.0);
        scratch.next.clear();
        scratch.next.resize(n, 0.0);
        scratch.p_indices.clear();

        let mut p_sum = 0.0_f64;

        for raw_term in seed_terms {
            let trimmed = raw_term.trim();
            if trimmed.is_empty() {
                continue;
            }
            let c_id_opt = if trimmed.bytes().all(|b| !b.is_ascii_uppercase()) {
                self.concept_to_id.get(trimmed).copied()
            } else {
                let lower = trimmed.to_lowercase();
                self.concept_to_id.get(&lower).copied()
            };
            let Some(c_id) = c_id_opt else {
                continue;
            };
            let idx = c_id as usize;
            let deg = self.adj[idx].len() as f64;
            let weight = 1.0 / (1.0 + (1.0 + deg).ln());
            let prev = scratch.p[idx];
            if prev == 0.0 {
                scratch.p_indices.push(c_id);
            }
            if weight > prev {
                p_sum += weight - prev;
                scratch.p[idx] = weight;
            }
        }

        for &seq in seed_seqs {
            let Some(&p_id) = self.passage_to_id.get(&seq) else {
                continue;
            };
            let idx = p_id as usize;
            let prev = scratch.p[idx];
            if prev == 0.0 {
                scratch.p_indices.push(p_id);
            }
            if 1.0 > prev {
                p_sum += 1.0 - prev;
                scratch.p[idx] = 1.0;
            }
        }

        if p_sum <= 0.0 {
            return Vec::new();
        }

        let inv_p_sum = 1.0 / p_sum;
        for &idx in &scratch.p_indices {
            let i = idx as usize;
            scratch.p[i] *= inv_p_sum;
            scratch.cur[i] = scratch.p[i];
        }

        let one_minus_alpha = 1.0 - PPR_ALPHA;
        for _ in 0..PPR_ITERATIONS {
            scratch.next.fill(0.0);
            for &idx in &scratch.p_indices {
                let i = idx as usize;
                scratch.next[i] = PPR_ALPHA * scratch.p[i];
            }

            let mut dangling_mass = 0.0_f64;
            for u in 0..n {
                let cur_u = scratch.cur[u];
                if cur_u <= 1e-12 {
                    continue;
                }
                let out_w = self.out_weight[u];
                if out_w <= 0.0 {
                    dangling_mass += cur_u;
                    continue;
                }
                let scale = one_minus_alpha * cur_u / out_w;
                for &(v, w) in &self.adj[u] {
                    scratch.next[v as usize] += scale * w;
                }
            }

            if dangling_mass > 0.0 {
                let d_scale = one_minus_alpha * dangling_mass;
                for &idx in &scratch.p_indices {
                    let i = idx as usize;
                    scratch.next[i] += d_scale * scratch.p[i];
                }
            }

            std::mem::swap(&mut scratch.cur, &mut scratch.next);
        }

        let mut results: Vec<(i64, f64)> = Vec::with_capacity(limit.min(self.passage_to_id.len()));
        let mut max_score = 0.0_f64;
        for (u, &kind) in self.node_kind.iter().enumerate() {
            if let NodeKind::Passage(seq) = kind {
                let score = scratch.cur[u];
                if score > MIN_SCORE_THRESHOLD {
                    if score > max_score {
                        max_score = score;
                    }
                    results.push((seq, score));
                }
            }
        }

        if max_score > 0.0 {
            let inv_max = 1.0 / max_score;
            for (_, score) in &mut results {
                *score *= inv_max;
            }
        }

        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        results.truncate(limit);
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn term_weights(terms: &[&str]) -> Vec<(String, f64)> {
        terms.iter().map(|t| ((*t).to_string(), 1.0)).collect()
    }

    fn entity_weights(entities: &[&str]) -> Vec<(String, f64)> {
        entities.iter().map(|e| ((*e).to_string(), 2.2)).collect()
    }

    #[test]
    fn multi_hop_entity_chain_surfaces_clickhouse_via_helios() {
        let mut graph = PprGraph::new();

        // Passage 1: "Dev works on Project Helios"
        graph.upsert_passage(
            1,
            &term_weights(&["dev", "works", "project", "helios"]),
            &entity_weights(&["Dev", "Project Helios"]),
        );
        // Passage 2: "Project Helios runs on ClickHouse"
        graph.upsert_passage(
            2,
            &term_weights(&["project", "helios", "runs", "clickhouse"]),
            &entity_weights(&["Project Helios", "ClickHouse"]),
        );
        // Unrelated Passage 3: "Alice prefers green tea"
        graph.upsert_passage(
            3,
            &term_weights(&["alice", "prefers", "green", "tea"]),
            &entity_weights(&["Alice"]),
        );

        let hits = graph.rank(&["Dev".to_string(), "database".to_string()], &[], 10);
        let seqs: Vec<i64> = hits.iter().map(|(seq, _)| *seq).collect();

        assert!(seqs.contains(&1), "1-hop Dev doc should appear: {hits:?}");
        assert!(
            seqs.contains(&2),
            "2-hop/3-hop ClickHouse doc should surface via Project Helios: {hits:?}"
        );
        assert!(!seqs.contains(&3), "unrelated doc must not surface: {hits:?}");
    }

    #[test]
    fn adjacent_dialogue_bridging_surfaces_answer_turn() {
        let mut graph = PprGraph::new();

        // Turn 1: "What beer does McGee's bar serve?"
        graph.upsert_passage(
            14,
            &term_weights(&["beer", "mcgee", "bar", "serve"]),
            &entity_weights(&["McGee"]),
        );
        // Turn 2: "They have stout and lager on tap." (zero keyword overlap with query)
        graph.upsert_passage(
            15,
            &term_weights(&["stout", "lager", "tap"]),
            &[],
        );
        // Unrelated Turn 20
        graph.upsert_passage(
            20,
            &term_weights(&["weather", "sunny", "outside"]),
            &[],
        );

        graph.add_session_edge(14, 15, DEFAULT_SESSION_EDGE_WEIGHT);

        let hits = graph.rank(
            &["McGee".to_string(), "bar".to_string(), "beer".to_string()],
            &[],
            10,
        );
        let seqs: Vec<i64> = hits.iter().map(|(seq, _)| *seq).collect();

        assert!(seqs.contains(&14), "question turn should appear: {hits:?}");
        assert!(
            seqs.contains(&15),
            "answer turn with stout and lager must bridge via session edge: {hits:?}"
        );
        assert!(!seqs.contains(&20), "unrelated turn must not surface: {hits:?}");
    }

    #[test]
    fn causal_edge_and_upsert_and_remove_cleanly_update_graph() {
        let mut graph = PprGraph::new();

        graph.upsert_passage(1, &term_weights(&["coffee", "espresso"]), &[]);
        graph.upsert_passage(2, &term_weights(&["roast", "beans"]), &[]);
        graph.add_causal_edge(1, 2, DEFAULT_CAUSAL_EDGE_WEIGHT);

        let hits = graph.rank(&["espresso".to_string()], &[], 5);
        assert!(hits.iter().any(|(s, _)| *s == 2));

        // Re-upsert passage 1 with completely different terms; old concept edges must detach,
        // while causal edge to 2 remains intact.
        graph.upsert_passage(1, &term_weights(&["matcha", "latte"]), &[]);
        let old_hits = graph.rank(&["espresso".to_string()], &[], 5);
        assert!(
            old_hits.is_empty(),
            "old concept espresso should have been detached: {old_hits:?}"
        );

        let new_hits = graph.rank(&["matcha".to_string()], &[], 5);
        assert!(new_hits.iter().any(|(s, _)| *s == 1));
        assert!(
            new_hits.iter().any(|(s, _)| *s == 2),
            "causal edge 1<->2 should survive re-upsert of 1: {new_hits:?}"
        );

        // Remove passage 1 cleanly.
        graph.remove_passage(1);
        assert_eq!(graph.passage_count(), 1);
        let after_remove = graph.rank(&["matcha".to_string()], &[], 5);
        assert!(after_remove.is_empty());
    }

    #[test]
    fn rare_terms_outweigh_hub_terms_in_personalization() {
        let mut graph = PprGraph::new();

        // Create a hub term "project" across 40 passages, and a rare entity "zephyr".
        for seq in 1..=40 {
            graph.upsert_passage(seq, &term_weights(&["project", "update"]), &[]);
        }
        graph.upsert_passage(
            41,
            &term_weights(&["zephyr", "protocol"]),
            &entity_weights(&["zephyr"]),
        );

        let hits = graph.rank(&["project".to_string(), "zephyr".to_string()], &[], 5);
        assert_eq!(
            hits.first().map(|(s, _)| *s),
            Some(41),
            "rare entity zephyr should outrank common hub term project: {hits:?}"
        );
    }

    #[test]
    fn benchmark_1000_passages_ppr_latency() {
        let mut graph = PprGraph::new();
        for seq in 1..=1000i64 {
            let mut terms = Vec::with_capacity(12);
            terms.push((format!("topic_{}", seq % 50), 1.0));
            terms.push((format!("cluster_{}", seq % 17), 1.0));
            terms.push((format!("uniq_{}", seq), 1.5));
            for k in 0..9 {
                terms.push((format!("word_{}", (seq * 7 + k) % 400), 1.0));
            }
            graph.upsert_passage(seq, &terms, &[]);
            if seq > 1 && seq % 5 != 0 {
                graph.add_session_edge(seq - 1, seq, DEFAULT_SESSION_EDGE_WEIGHT);
            }
        }

        let seed_terms = vec!["uniq_42".to_string(), "topic_7".to_string()];
        // Warm up thread-local scratch buffers.
        let warm = graph.rank(&seed_terms, &[], 15);
        assert!(!warm.is_empty());

        let runs = 20u32;
        let t0 = Instant::now();
        for _ in 0..runs {
            let res = graph.rank(&seed_terms, &[], 15);
            assert!(!res.is_empty());
        }
        let avg_us = t0.elapsed().as_micros() / runs as u128;

        #[cfg(not(debug_assertions))]
        assert!(
            avg_us < 500,
            "release PPR rank over 1,000 passages took {avg_us} us (expected < 500 us)"
        );
        #[cfg(debug_assertions)]
        assert!(
            avg_us < 15_000,
            "debug PPR rank over 1,000 passages took {avg_us} us"
        );
    }
}
