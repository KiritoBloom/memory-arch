use std::collections::VecDeque;

use crate::index::extract_terms;
use crate::model::MemoryTier;

/// Default capacity of the Baddeley-inspired hippocampal immediate memory ring buffer.
pub const DEFAULT_IMMEDIATE_CAPACITY: usize = 64;

/// A single recent conversational entry held in [`ImmediateBuffer`].
#[derive(Debug, Clone)]
pub struct ImmediateEntry {
    pub seq: i64,
    pub encounter_id: String,
    pub namespace: String,
    pub session_id: String,
    pub perspective: String,
    pub speaker: String,
    pub text: String,
    pub tier: MemoryTier,
    pub recorded_epoch: i64,
    pub recorded_at: String,
    pub terms: Vec<String>,
}

/// Baddeley-inspired hippocampal immediate memory ring buffer.
///
/// Retains the most recent `max_entries` turns in chronological order so just-occurred events
/// surface reliably even with zero keyword overlap before sliding out of the active time window.
#[derive(Debug, Clone)]
pub struct ImmediateBuffer {
    entries: VecDeque<ImmediateEntry>,
    max_entries: usize,
}

impl Default for ImmediateBuffer {
    fn default() -> Self {
        Self::new(DEFAULT_IMMEDIATE_CAPACITY)
    }
}

impl ImmediateBuffer {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(max_entries),
            max_entries,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn entries(&self) -> &VecDeque<ImmediateEntry> {
        &self.entries
    }

    /// Push an entry into the ring buffer, deduplicating by `seq`, maintaining chronological order,
    /// and evicting the oldest entry from the front when exceeding `max_entries`.
    pub fn push(&mut self, mut entry: ImmediateEntry) {
        if self.max_entries == 0 {
            return;
        }

        if entry.terms.is_empty() {
            entry.terms = extract_terms(&entry.text);
        } else {
            let mut deduped = Vec::with_capacity(entry.terms.len());
            for t in entry.terms {
                let lower = t.trim().to_lowercase();
                if !lower.is_empty() && !deduped.contains(&lower) {
                    deduped.push(lower);
                }
            }
            entry.terms = deduped;
        }

        // Deduplicate by `seq` if re-pushed.
        if let Some(pos) = self.entries.iter().position(|e| e.seq == entry.seq) {
            self.entries.remove(pos);
        }

        // Keep chronological order by `(recorded_epoch, seq)`.
        let key = (entry.recorded_epoch, entry.seq);
        if self
            .entries
            .back()
            .is_none_or(|b| (b.recorded_epoch, b.seq) <= key)
        {
            self.entries.push_back(entry);
        } else {
            let insert_at = self
                .entries
                .iter()
                .position(|e| (e.recorded_epoch, e.seq) > key)
                .unwrap_or(self.entries.len());
            self.entries.insert(insert_at, entry);
        }

        while self.entries.len() > self.max_entries {
            self.entries.pop_front();
        }
    }

    /// Remove any entry matching `encounter_id`.
    pub fn remove(&mut self, encounter_id: &str) {
        self.entries.retain(|e| e.encounter_id != encounter_id);
    }

    /// Update the text (and recompute normalized terms) of any entry matching `encounter_id`.
    pub fn update_text(&mut self, encounter_id: &str, new_text: &str) {
        for entry in &mut self.entries {
            if entry.encounter_id == encounter_id {
                entry.text = new_text.to_string();
                entry.terms = extract_terms(new_text);
            }
        }
    }

    /// Query entries within `[now_epoch - window_secs, now_epoch + 60]` (and optional `namespace`),
    /// scoring by smooth recency decay plus optional cue term overlap.
    ///
    /// Returns `(seq, score)` sorted descending by `(score, seq)` up to `limit`.
    pub fn query(
        &self,
        cue: Option<&str>,
        namespace: Option<&str>,
        now_epoch: i64,
        window_secs: i64,
        limit: usize,
    ) -> Vec<(i64, f64)> {
        if limit == 0 || self.entries.is_empty() || window_secs < 0 {
            return Vec::new();
        }

        let cue_terms: Vec<String> = cue
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(extract_terms)
            .unwrap_or_default();

        let mut scored: Vec<(i64, f64)> = Vec::with_capacity(self.entries.len());

        for entry in &self.entries {
            if let Some(ns) = namespace {
                if entry.namespace != ns {
                    continue;
                }
            }

            let age_secs = now_epoch - entry.recorded_epoch;
            if age_secs > window_secs || age_secs < -60 {
                continue;
            }

            let recency = 1.0 / (1.0 + (age_secs.max(0) as f64 / 300.0));
            let cue_bonus = if cue_terms.is_empty() {
                0.0
            } else {
                let mut hits = 0usize;
                for ct in &cue_terms {
                    if entry.terms.iter().any(|t| t == ct) {
                        hits += 1;
                    }
                }
                if hits == 0 {
                    0.0
                } else {
                    let overlap_ratio = hits as f64 / cue_terms.len() as f64;
                    0.65 * overlap_ratio + 0.15 * (hits.min(4) as f64)
                }
            };

            scored.push((entry.seq, recency + cue_bonus));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        scored.truncate(limit);
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn make_entry(
        seq: i64,
        namespace: &str,
        text: &str,
        recorded_epoch: i64,
    ) -> ImmediateEntry {
        ImmediateEntry {
            seq,
            encounter_id: format!("enc-{seq}"),
            namespace: namespace.to_string(),
            session_id: "sess-1".to_string(),
            perspective: "user".to_string(),
            speaker: "User".to_string(),
            text: text.to_string(),
            tier: MemoryTier::Standard,
            recorded_epoch,
            recorded_at: "2026-12-04T10:00:00Z".to_string(),
            terms: extract_terms(text),
        }
    }

    #[test]
    fn time_window_expiry_and_zero_keyword_surfacing() {
        let mut buf = ImmediateBuffer::new(64);
        let now = 1_700_000_000;

        buf.push(make_entry(1, "default", "Had ramen for lunch", now - 3600));
        buf.push(make_entry(2, "default", "Picked up coffee beans", now - 600));
        buf.push(make_entry(3, "default", "Opened the laptop", now - 30));

        // Zero-overlap cue ("something completely unrelated") and None cue should still
        // surface in-window entries (seq 3, seq 2) while excluding expired entry (seq 1).
        let hits_none = buf.query(None, Some("default"), now, 1800, 10);
        let seqs_none: Vec<i64> = hits_none.iter().map(|(s, _)| *s).collect();
        assert_eq!(seqs_none, vec![3, 2]);

        let hits_unrelated = buf.query(Some("quantum astrophysics"), Some("default"), now, 1800, 10);
        let seqs_unrelated: Vec<i64> = hits_unrelated.iter().map(|(s, _)| *s).collect();
        assert_eq!(seqs_unrelated, vec![3, 2]);
    }

    #[test]
    fn namespace_isolation_filters_other_namespaces() {
        let mut buf = ImmediateBuffer::new(64);
        let now = 1_700_000_000;

        buf.push(make_entry(10, "ns_a", "Secret project alpha", now - 20));
        buf.push(make_entry(11, "ns_b", "Secret project beta", now - 10));

        let hits_a = buf.query(Some("secret"), Some("ns_a"), now, 1800, 10);
        assert_eq!(hits_a.len(), 1);
        assert_eq!(hits_a[0].0, 10);

        let hits_b = buf.query(Some("secret"), Some("ns_b"), now, 1800, 10);
        assert_eq!(hits_b.len(), 1);
        assert_eq!(hits_b[0].0, 11);

        let hits_all = buf.query(Some("secret"), None, now, 1800, 10);
        assert_eq!(hits_all.len(), 2);
    }

    #[test]
    fn cue_relevance_boosts_matching_item_above_newer_unrelated_item() {
        let mut buf = ImmediateBuffer::new(64);
        let now = 1_700_000_000;

        buf.push(make_entry(
            1,
            "default",
            "My Keychron mechanical keyboard arrived today",
            now - 120,
        ));
        buf.push(make_entry(
            2,
            "default",
            "Watered the balcony plants",
            now - 10,
        ));

        let hits = buf.query(Some("Keychron keyboard"), Some("default"), now, 1800, 10);
        assert_eq!(hits.len(), 2);
        assert_eq!(
            hits[0].0, 1,
            "matching entry should outrank slightly newer unrelated entry: {hits:?}"
        );
        assert_eq!(hits[1].0, 2);
    }

    #[test]
    fn capacity_eviction_dedup_remove_and_update_text() {
        let mut buf = ImmediateBuffer::new(3);
        let now = 1_700_000_000;

        buf.push(make_entry(1, "default", "First message", now - 40));
        buf.push(make_entry(2, "default", "Second message", now - 30));
        // Re-push seq 2 with updated epoch/text -> deduplicates instead of duplicating.
        buf.push(make_entry(2, "default", "Second updated message", now - 25));
        assert_eq!(buf.len(), 2);

        buf.push(make_entry(3, "default", "Third message", now - 20));
        buf.push(make_entry(4, "default", "Fourth message", now - 10));
        assert_eq!(buf.len(), 3);
        let seqs: Vec<i64> = buf.entries().iter().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![2, 3, 4], "oldest seq 1 should have been evicted");

        buf.update_text("enc-3", "Keychron Q1 Pro keyboard");
        let hits = buf.query(Some("Keychron"), Some("default"), now, 1800, 5);
        assert_eq!(hits[0].0, 3);

        buf.remove("enc-2");
        assert_eq!(buf.len(), 2);
        let seqs_after: Vec<i64> = buf.entries().iter().map(|e| e.seq).collect();
        assert_eq!(seqs_after, vec![3, 4]);
    }

    #[test]
    fn benchmark_64_entry_query_latency() {
        let mut buf = ImmediateBuffer::new(64);
        let now = 1_700_000_000;
        for i in 0..64i64 {
            buf.push(make_entry(
                i + 1,
                "default",
                &format!("Turn {i} discussing project helios clickhouse memory buffer"),
                now - (64 - i) * 15,
            ));
        }

        let runs = 200u32;
        let t0 = Instant::now();
        for _ in 0..runs {
            let res = buf.query(Some("helios buffer"), Some("default"), now, 1800, 10);
            assert_eq!(res.len(), 10);
        }
        let avg_us = t0.elapsed().as_micros() / runs as u128;

        #[cfg(not(debug_assertions))]
        assert!(
            avg_us < 50,
            "release ImmediateBuffer query took {avg_us} us (expected < 50 us)"
        );
        #[cfg(debug_assertions)]
        assert!(
            avg_us < 1_000,
            "debug ImmediateBuffer query took {avg_us} us"
        );
    }
}
