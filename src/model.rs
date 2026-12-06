use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPerspective {
    #[default]
    User,
    Agent,
    AgentThought,
    AgentOpinion,
    SharedBond,
}

impl MemoryPerspective {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Agent => "agent",
            Self::AgentThought => "agent_thought",
            Self::AgentOpinion => "agent_opinion",
            Self::SharedBond => "shared_bond",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "agent" | "assistant" => Self::Agent,
            "agent_thought" | "thought" => Self::AgentThought,
            "agent_opinion" | "opinion" => Self::AgentOpinion,
            "shared_bond" | "bond" => Self::SharedBond,
            _ => Self::User,
        }
    }

    pub fn infer_from_role(role: &str) -> Self {
        match role.trim().to_lowercase().as_str() {
            "assistant" | "agent" => Self::Agent,
            "agent_thought" | "thought" => Self::AgentThought,
            "agent_opinion" | "opinion" => Self::AgentOpinion,
            "shared_bond" | "bond" => Self::SharedBond,
            _ => Self::User,
        }
    }

    pub fn is_self_perspective(&self) -> bool {
        matches!(self, Self::AgentThought | Self::AgentOpinion | Self::SharedBond)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalRelation {
    TriggeredBy,
    ShapedBy,
    Reinforces,
    Supersedes,
    Follows,
}

impl CausalRelation {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TriggeredBy => "triggered_by",
            Self::ShapedBy => "shaped_by",
            Self::Reinforces => "reinforces",
            Self::Supersedes => "supersedes",
            Self::Follows => "follows",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTier {
    /// Pure conversational filler ("ok", "lol", "thanks"). Kept in session log only.
    Noise,
    /// Mentioned in passing — still indexed on its shelf so tiny details are never lost.
    Passing,
    /// Useful concrete fact, event, or context.
    Standard,
    /// High-value identity, preference, constraint, relationship, or commitment.
    Core,
}

impl MemoryTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Noise => "noise",
            Self::Passing => "passing",
            Self::Standard => "standard",
            Self::Core => "core",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s {
            "noise" => Self::Noise,
            "passing" => Self::Passing,
            "core" => Self::Core,
            _ => Self::Standard,
        }
    }

    pub fn from_score(score: f64) -> Self {
        if score < 0.65 {
            Self::Noise
        } else if score < 1.5 {
            Self::Passing
        } else if score < 2.35 {
            Self::Standard
        } else {
            Self::Core
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    Preference,
    Fact,
    Episode,
    Commitment,
    Relationship,
    Rule,
    PassingDetail,
}

impl MemoryKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Preference => "preference",
            Self::Fact => "fact",
            Self::Episode => "episode",
            Self::Commitment => "commitment",
            Self::Relationship => "relationship",
            Self::Rule => "rule",
            Self::PassingDetail => "passing_detail",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s {
            "preference" => Self::Preference,
            "fact" => Self::Fact,
            "episode" => Self::Episode,
            "commitment" => Self::Commitment,
            "relationship" => Self::Relationship,
            "rule" => Self::Rule,
            _ => Self::PassingDetail,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Vault {
    pub slug: String,
    pub title: String,
    pub description: String,
    pub shelves: Vec<Shelf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Shelf {
    pub path: String, // e.g. "lifestyle/food"
    pub vault_slug: String,
    pub slug: String,
    pub description: String,
    pub item_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AttachmentRef {
    #[serde(default, alias = "url", alias = "name")]
    pub uri: String,
    #[serde(default, alias = "mime_type")]
    pub kind: String,
    #[serde(default, alias = "content")]
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnInput {
    pub text: String,
    #[serde(default = "default_role")]
    pub role: String,
    #[serde(default = "default_speaker")]
    pub speaker: String,
    #[serde(default = "default_session")]
    pub session_id: String,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    /// Optional ISO-8601 timestamp; defaults to current UTC time.
    pub at: Option<String>,
    /// Optional explicit vault/shelf pin (e.g. "lifestyle/food").
    pub shelf_hint: Option<String>,
    #[serde(default)]
    pub perspective: Option<MemoryPerspective>,
    #[serde(default)]
    pub causal_parent_id: Option<String>,
    #[serde(default)]
    pub attachments: Vec<AttachmentRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    /// Replay-safe write key; a repeated key returns the original encounter untouched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
    /// Per-turn override for long-document auto-chunking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_chunk: Option<bool>,
    /// Per-turn override for the secret & PII firewall.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secret_policy: Option<crate::sanitize::SecretPolicy>,
    /// Per-turn override for reconsolidation-aware deduplication.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dedup_mode: Option<crate::dedup::DedupMode>,
}

impl Default for TurnInput {
    fn default() -> Self {
        Self {
            text: String::new(),
            role: default_role(),
            speaker: default_speaker(),
            session_id: default_session(),
            namespace: default_namespace(),
            at: None,
            shelf_hint: None,
            perspective: None,
            causal_parent_id: None,
            attachments: Vec::new(),
            embedding: None,
            idempotency_key: None,
            auto_chunk: None,
            secret_policy: None,
            dedup_mode: None,
        }
    }
}

fn default_role() -> String {
    "user".to_string()
}
fn default_speaker() -> String {
    "user".to_string()
}
fn default_session() -> String {
    "default".to_string()
}
fn default_namespace() -> String {
    "default".to_string()
}
pub(crate) fn default_one() -> usize {
    1
}
fn is_zero(value: &usize) -> bool {
    *value == 0
}

/// What the write refinery actually did with an incoming turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum IngestAction {
    /// A fresh encounter was persisted.
    #[default]
    Created,
    /// The turn restated an existing memory and reinforced it instead of duplicating.
    Reinforced,
    /// The idempotency key matched an earlier write; nothing was written.
    IdempotentReplay,
    /// The secret firewall refused the write.
    Blocked,
    /// A long document was split into a parent summary plus linked child chunks.
    Chunked,
    /// Trivial chatter, held in the session log only.
    NoiseSkipped,
}

/// Namespace-level defaults for the Hippocampal Write Refinery.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngressConfig {
    #[serde(default)]
    pub secret_policy: crate::sanitize::SecretPolicy,
    #[serde(default)]
    pub dedup_mode: crate::dedup::DedupMode,
    #[serde(default)]
    pub contradiction_mode: crate::contradiction::ContradictionMode,
    #[serde(default)]
    pub coref_mode: crate::coref::CorefMode,
    #[serde(default)]
    pub auto_chunk: bool,
    #[serde(default)]
    pub chunk_config: crate::chunker::ChunkConfig,
}

impl Default for IngressConfig {
    fn default() -> Self {
        Self {
            secret_policy: crate::sanitize::SecretPolicy::Redact,
            dedup_mode: crate::dedup::DedupMode::Reinforce,
            contradiction_mode: crate::contradiction::ContradictionMode::Auto,
            coref_mode: crate::coref::CorefMode::Auto,
            auto_chunk: false,
            chunk_config: crate::chunker::ChunkConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProposalResolution {
    Confirmed,
    Declined,
    Modified,
    Unrelated,
}

impl ProposalResolution {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Confirmed => "confirmed",
            Self::Declined => "declined",
            Self::Modified => "modified",
            Self::Unrelated => "unrelated",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s {
            "confirmed" => Self::Confirmed,
            "declined" => Self::Declined,
            "modified" => Self::Modified,
            _ => Self::Unrelated,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Facet {
    pub facet_id: String,
    pub encounter_id: String,
    pub seq: i64,
    pub clause_index: usize,
    pub text: String,
    pub shelf_path: String,
    pub valid_from: String,
    pub valid_until: Option<String>,
    pub superseded_by: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Encounter {
    pub id: String,
    pub session_id: String,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    pub role: String,
    pub speaker: String,
    #[serde(default)]
    pub perspective: MemoryPerspective,
    pub text: String,
    pub recorded_at: String,
    pub tier: MemoryTier,
    pub kind: MemoryKind,
    pub salience: f64,
    pub valid_from: String,
    pub valid_until: Option<String>,
    pub superseded_by: Option<String>,
    pub shelves: Vec<String>,
    pub entities: Vec<String>,
    #[serde(default)]
    pub parent_encounter_id: Option<String>,
    #[serde(default)]
    pub bound_context: Option<String>,
    #[serde(default)]
    pub active_facets: Vec<String>,
    #[serde(default)]
    pub attachments: Vec<AttachmentRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    #[serde(default)]
    pub idempotency_key: Option<String>,
    #[serde(default)]
    pub content_hash: Option<String>,
    #[serde(default = "default_one")]
    pub mention_count: usize,
    #[serde(default)]
    pub resolved_context: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestReport {
    pub encounter_id: String,
    pub tier: MemoryTier,
    pub kind: MemoryKind,
    pub salience: f64,
    pub shelves: Vec<String>,
    pub used_jev: bool,
    pub superseded_ids: Vec<String>,
    #[serde(default)]
    pub proposal_resolution: Option<ProposalResolution>,
    #[serde(default)]
    pub bound_context: Option<String>,
    #[serde(default)]
    pub facets_created: usize,
    pub elapsed_ms: f64,
    #[serde(default)]
    pub action: IngestAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dedup_of: Option<String>,
    #[serde(default = "default_one")]
    pub mention_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redacted_secrets: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coref_resolutions: Vec<crate::coref::CorefBinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_context: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub chunks_created: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub child_encounter_ids: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallPath {
    DirectAddress,
    FastLocal,
    JevSpeculativeOnePass,
    JevHierarchical,
    JevReranked,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallOptions {
    pub limit: usize,
    pub include_historical: bool,
    pub include_passing: bool,
    /// Force Jev semantic routing/reranking even if local lookup looks confident.
    pub force_jev: bool,
    /// Restrict to a specific vault or shelf prefix (e.g. "lifestyle" or "lifestyle/food").
    pub scope_path: Option<String>,
    /// Optional point-in-time ISO-8601 filter.
    pub at: Option<String>,
    pub immediate_window_secs: Option<i64>,
    pub max_tokens: Option<usize>,
    pub include_self: bool,
    pub namespace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_embedding: Option<Vec<f32>>,
}

impl Default for RecallOptions {
    fn default() -> Self {
        Self {
            limit: 5,
            include_historical: false,
            include_passing: true,
            force_jev: false,
            scope_path: None,
            at: None,
            immediate_window_secs: Some(1800),
            max_tokens: None,
            include_self: true,
            namespace: None,
            query_embedding: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallCard {
    pub id: String,
    pub text: String,
    pub speaker: String,
    pub role: String,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    #[serde(default)]
    pub perspective: MemoryPerspective,
    pub recorded_at: String,
    pub tier: MemoryTier,
    pub kind: MemoryKind,
    pub shelves: Vec<String>,
    pub score: f64,
    pub active: bool,
    pub superseded_by: Option<String>,
    #[serde(default)]
    pub parent_encounter_id: Option<String>,
    #[serde(default)]
    pub bound_context: Option<String>,
    #[serde(default)]
    pub active_facets: Vec<String>,
    #[serde(default)]
    pub attachments: Vec<AttachmentRef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchored_dates: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_context: Option<String>,
    #[serde(default = "default_one")]
    pub mention_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmergentSelfSnapshot {
    pub identity: Vec<RecallCard>,
    pub opinions: Vec<RecallCard>,
    pub recent_thoughts: Vec<RecallCard>,
    pub shared_bond: Vec<RecallCard>,
    pub rendered: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallResult {
    pub query: String,
    pub path: RecallPath,
    pub routed_shelves: Vec<String>,
    pub cards: Vec<RecallCard>,
    #[serde(default)]
    pub immediate: Vec<RecallCard>,
    #[serde(default)]
    pub emergent_self: Vec<RecallCard>,
    #[serde(default)]
    pub proactive_alerts: Vec<crate::prospective::ProactiveAlert>,
    pub used_jev: bool,
    pub jev_calls: usize,
    pub elapsed_ms: f64,
}

impl RecallResult {
    /// Render a razor-sharp, context-minimal memory block ready to inject into an agent prompt.
    pub fn render_for_agent(&self) -> String {
        self.render_for_agent_budget(None)
    }

    /// Render the recall result with an optional approximate token budget (`~(toks * 4)` chars),
    /// capping cleanly on line boundaries without dropping the top primary card.
    pub fn render_for_agent_budget(&self, max_tokens: Option<usize>) -> String {
        if self.cards.is_empty()
            && self.immediate.is_empty()
            && self.emergent_self.is_empty()
            && self.proactive_alerts.is_empty()
        {
            return String::from("[memory-arch: no matching memories found]");
        }

        let mut lines: Vec<String> = Vec::new();
        for card in &self.cards {
            let shelf = card
                .shelves
                .first()
                .map(|s| s.as_str())
                .unwrap_or("unfiled");
            let status = if card.active { "" } else { " [superseded]" };
            lines.push(format!(
                "- [{shelf} | {date} | {tier}{status}] ({speaker}): \"{text}\" (id:{id})",
                shelf = shelf,
                date = card.recorded_at.get(..10).unwrap_or(&card.recorded_at),
                tier = card.tier.as_str(),
                status = status,
                speaker = card.speaker,
                text = card.text,
                id = &card.id[..card.id.len().min(8)],
            ));
        }

        if !self.proactive_alerts.is_empty() {
            lines.push(String::from("[JARVIS ANTICIPATORY ALERTS]"));
            for alert in &self.proactive_alerts {
                lines.push(format!(
                    "- [{urgency} | score={score:.2}] {title} ({reason})",
                    urgency = alert.urgency.as_str(),
                    score = alert.score,
                    title = alert.title,
                    reason = alert.reason,
                ));
            }
        }

        let immediate_extra: Vec<&RecallCard> = self
            .immediate
            .iter()
            .filter(|ic| !self.cards.iter().any(|c| c.id == ic.id || c.text == ic.text))
            .take(3)
            .collect();
        if !immediate_extra.is_empty() {
            lines.push(String::from("[IMMEDIATE MEMORY]"));
            for ic in immediate_extra {
                lines.push(format!(
                    "- [immediate | {persp} | {speaker}]: \"{text}\"",
                    persp = ic.perspective.as_str(),
                    speaker = ic.speaker,
                    text = ic.text,
                ));
            }
        }

        if !self.emergent_self.is_empty() {
            lines.push(String::from("[EMERGENT SELF]"));
            for sc in &self.emergent_self {
                lines.push(format!(
                    "- [self | {persp}]: \"{text}\"",
                    persp = sc.perspective.as_str(),
                    text = sc.text,
                ));
            }
        }

        if lines.is_empty() {
            return String::from("[memory-arch: no matching memories found]");
        }

        let max_chars = max_tokens.map(|t| t.saturating_mul(4));
        let mut out = String::new();
        for (idx, line) in lines.iter().enumerate() {
            let addition = line.len() + 1;
            if let Some(cap) = max_chars {
                // Never drop the top primary card (or the very first line when cards is empty).
                let is_mandatory_first = idx == 0;
                if !is_mandatory_first && out.len() + addition > cap {
                    break;
                }
            }
            out.push_str(line);
            out.push('\n');
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LibraryStats {
    pub total_encounters: usize,
    pub active_memories: usize,
    pub active_facets: usize,
    pub noise_skipped: usize,
    pub passing_memories: usize,
    pub core_memories: usize,
    pub vaults: usize,
    pub shelves: usize,
    pub jev_live_calls: usize,
    pub jev_cache_hits: usize,
    pub jev_input_tokens: u64,
    pub jev_estimated_cost_usd: f64,
    pub avg_jev_latency_ms: f64,
    #[serde(default)]
    pub active_intentions: usize,
    #[serde(default)]
    pub pending_async_jobs: usize,
    #[serde(default)]
    pub completed_async_jobs: usize,
    #[serde(default)]
    pub embedded_memories: usize,
    #[serde(default)]
    pub consolidated_bridges: usize,
    #[serde(default)]
    pub entity_profiles: usize,
    #[serde(default)]
    pub duplicates_reinforced: usize,
    #[serde(default)]
    pub secrets_redacted: usize,
    #[serde(default)]
    pub secrets_blocked: usize,
    #[serde(default)]
    pub corefs_resolved: usize,
    #[serde(default)]
    pub offline_supersedes: usize,
    #[serde(default)]
    pub chunks_created: usize,
    #[serde(default)]
    pub sleep_cycles_total: usize,
    #[serde(default)]
    pub sleep_lessons_active: usize,
    #[serde(default)]
    pub sleep_insights_total: usize,
}

/// A whole document handed to the write refinery (auto-chunked on demand).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentInput {
    pub text: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default = "default_speaker")]
    pub speaker: String,
    #[serde(default = "default_role")]
    pub role: String,
    #[serde(default = "default_session")]
    pub session_id: String,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    #[serde(default)]
    pub at: Option<String>,
    #[serde(default)]
    pub shelf_hint: Option<String>,
    #[serde(default)]
    pub source_uri: Option<String>,
    #[serde(default)]
    pub secret_policy: Option<crate::sanitize::SecretPolicy>,
    #[serde(default)]
    pub chunk_target_chars: Option<usize>,
    #[serde(default)]
    pub chunk_max_chars: Option<usize>,
    #[serde(default)]
    pub overlap_sentences: Option<usize>,
}

impl Default for DocumentInput {
    fn default() -> Self {
        Self {
            text: String::new(),
            title: None,
            speaker: default_speaker(),
            role: default_role(),
            session_id: default_session(),
            namespace: default_namespace(),
            at: None,
            shelf_hint: None,
            source_uri: None,
            secret_policy: None,
            chunk_target_chars: None,
            chunk_max_chars: None,
            overlap_sentences: None,
        }
    }
}

/// A conversation handed to the write refinery, either pre-split or as raw transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationInput {
    #[serde(default)]
    pub turns: Vec<TurnInput>,
    #[serde(default)]
    pub transcript: Option<String>,
    #[serde(default = "default_session")]
    pub session_id: String,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    #[serde(default)]
    pub at: Option<String>,
    #[serde(default)]
    pub secret_policy: Option<crate::sanitize::SecretPolicy>,
    #[serde(default)]
    pub dedup_mode: Option<crate::dedup::DedupMode>,
    #[serde(default)]
    pub auto_chunk: Option<bool>,
    #[serde(default)]
    pub consolidate: bool,
}

impl Default for ConversationInput {
    fn default() -> Self {
        Self {
            turns: Vec::new(),
            transcript: None,
            session_id: default_session(),
            namespace: default_namespace(),
            at: None,
            secret_policy: None,
            dedup_mode: None,
            auto_chunk: None,
            consolidate: false,
        }
    }
}

/// Aggregate outcome of ingesting a whole conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationIngestReport {
    pub reports: Vec<IngestReport>,
    pub turns_processed: usize,
    pub created: usize,
    pub reinforced: usize,
    pub idempotent_replays: usize,
    pub noise_skipped: usize,
    pub blocked: usize,
    pub secrets_redacted: usize,
    pub corefs_resolved: usize,
    pub superseded_count: usize,
    pub chunks_created: usize,
    pub consolidation: Option<ConsolidationReport>,
    pub elapsed_ms: f64,
}

/// Durable per-entity summary profile compiled during consolidation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityProfile {
    pub namespace: String,
    pub entity: String,
    pub mention_count: usize,
    pub summary_facts: Vec<String>,
    pub linked_encounter_ids: Vec<String>,
    pub updated_at: String,
}

/// Summary of a consolidation pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidationReport {
    pub namespaces_processed: usize,
    pub encounters_scanned: usize,
    pub bridges_created: usize,
    pub synapses_reinforced: usize,
    pub entity_profiles_updated: usize,
    pub elapsed_ms: f64,
}

fn default_true() -> bool {
    true
}

fn default_alpha() -> f64 {
    2.0
}

fn default_beta() -> f64 {
    1.0
}

fn default_posterior() -> f64 {
    2.0 / 3.0
}

/// Options for one 3-tier sleep-time compute cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepOptions {
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub horizon: crate::circadian::SleepHorizon,
    #[serde(default)]
    pub trigger: crate::circadian::SleepTrigger,
    #[serde(default)]
    pub now: Option<String>,
    #[serde(default)]
    pub force: bool,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default = "default_true")]
    pub use_llm: bool,
}

impl Default for SleepOptions {
    fn default() -> Self {
        Self {
            namespace: None,
            horizon: crate::circadian::SleepHorizon::Daily,
            trigger: crate::circadian::SleepTrigger::Manual,
            now: None,
            force: false,
            dry_run: false,
            use_llm: true,
        }
    }
}

/// A durable behavioral lesson distilled during sleep reflection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepLesson {
    pub id: String,
    pub namespace: String,
    pub cycle_id: String,
    pub when_condition: String,
    pub lesson_text: String,
    pub confidence: f64,
    pub evidence_ids: Vec<String>,
    pub created_at: String,
    pub active: bool,
    #[serde(default = "default_alpha")]
    pub alpha: f64,
    #[serde(default = "default_beta")]
    pub beta: f64,
    #[serde(default = "default_posterior")]
    pub posterior: f64,
    #[serde(default)]
    pub stage: crate::swr::LessonStage,
    #[serde(default)]
    pub validations: usize,
    #[serde(default)]
    pub contradictions: usize,
}

/// Full outcome of one sleep-time compute cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepCycleReport {
    pub cycle_id: String,
    pub namespace: String,
    pub horizon: crate::circadian::SleepHorizon,
    pub trigger: crate::circadian::SleepTrigger,
    pub status: String,
    pub readiness: crate::circadian::SleepReadiness,
    pub encounters_evaluated: usize,
    pub exchanges_evaluated: usize,
    pub findings_count: usize,
    pub injections_quarantined: usize,
    pub secrets_redacted: usize,
    pub consolidation: Option<ConsolidationReport>,
    pub replayed_encounters: usize,
    pub passes_executed: usize,
    pub used_jev: bool,
    pub used_llm: bool,
    pub llm_cost_usd: f64,
    pub trait_deltas: Vec<crate::sleep_eval::TraitDeltaProposal>,
    pub lessons_added: Vec<SleepLesson>,
    pub rejected_count: usize,
    pub oscillation_dampened: usize,
    pub daily_digest: Option<String>,
    pub weekly_digest: Option<String>,
    pub digest_encounter_id: Option<String>,
    pub rolled_back: bool,
    pub elapsed_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dream_replay: Option<crate::dream_replay::DreamReplayReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub insights_discovered: Vec<crate::swr::DreamInsight>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub homeostasis: Option<crate::swr::HomeostasisReport>,
    #[serde(default)]
    pub lessons_promoted_to_core: usize,
    #[serde(default)]
    pub lessons_retired: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morning_briefing: Option<crate::swr::MorningBriefing>,
}

/// Condensed row describing a historical sleep cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepCycleSummary {
    pub cycle_id: String,
    pub namespace: String,
    pub horizon: crate::circadian::SleepHorizon,
    pub trigger: crate::circadian::SleepTrigger,
    pub status: String,
    pub started_at: String,
    pub finished_at: String,
    pub encounters_evaluated: usize,
    pub findings_count: usize,
    pub deltas_applied: usize,
    pub lessons_added: usize,
    pub used_jev: bool,
    pub used_llm: bool,
    pub llm_cost_usd: f64,
    pub daily_digest: Option<String>,
    pub weekly_digest: Option<String>,
    pub rolled_back: bool,
}

/// Outcome of reverting one sleep cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepRollbackReport {
    pub cycle_id: String,
    pub namespace: String,
    pub restored_traits: crate::persona::PersonalityTraits,
    pub lessons_deactivated: usize,
    pub cards_forgotten: usize,
    pub rolled_back: bool,
}

/// Persisted sleep scheduling status for one namespace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepScheduleStatus {
    pub config: crate::circadian::SleepScheduleConfig,
    pub profile: crate::circadian::CircadianProfile,
    pub last_daily_at: Option<String>,
    pub last_weekly_at: Option<String>,
}
