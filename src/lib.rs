// The MCP `tool_schemas()` macro builds a deeply nested JSON literal; the default
// recursion budget is not enough for the full v5.1 tool surface.
#![recursion_limit = "256"]

pub mod chunker;
pub mod circadian;
pub mod consolidation;
pub mod contradiction;
pub mod coref;
pub mod cortex;
pub mod dedup;
pub mod dream_replay;
pub mod embed;
pub mod error;
pub mod facets;
pub mod immediate;
pub mod index;
pub mod jev;
pub mod librarian;
pub mod model;
pub mod ordinal;
pub mod persona;
pub mod ppr;
pub mod prospective;
pub mod sanitize;
pub mod server;
pub mod sleep;
pub mod sleep_eval;
pub mod sleep_llm;
pub mod store;
pub mod swr;
pub mod temporal;
pub mod tools;
pub mod viz;

pub use chunker::ChunkConfig;
pub use contradiction::ContradictionMode;
pub use consolidation::run_consolidation;
pub use coref::{CorefBinding, CorefMode};
pub use cortex::{simhash_64, CortexDoc, CortexHit, CortexIndex};
pub use dedup::DedupMode;
pub use embed::{Embedder, HttpEmbedder};
pub use error::{MemoryError, Result};
pub use facets::{
    classify_offline_resolution, has_open_proposal, is_short_response, split_atomic_facets,
    OfflineResolution, OpenFrame, SplitFacet,
};
pub use immediate::ImmediateBuffer;
pub use jev::{
    FallbackJevBackend, HttpJevClient, JevBackend, JevResponse, OpenAiCompatBackend, Question,
    DEFAULT_JEV_MODEL,
};
pub use dream_replay::{DreamReplayReport, DreamTrial, DreamVerdict};
pub use librarian::{AsyncMemoryArch, MemoryArch};
pub use model::{
    AttachmentRef, CausalRelation, ConsolidationReport, ConversationIngestReport,
    ConversationInput, DocumentInput, EmergentSelfSnapshot, Encounter, EntityProfile, Facet,
    IngestAction, IngestReport, IngressConfig, LibraryStats, MemoryKind, MemoryPerspective,
    MemoryTier, ProposalResolution, RecallCard, RecallOptions, RecallPath, RecallResult, Shelf,
    SleepCycleReport, SleepCycleSummary, SleepLesson, SleepOptions, SleepRollbackReport,
    SleepScheduleStatus, TurnInput, Vault,
};
pub use persona::{
    LivingPersonaPacket, PersonalityConfig, PersonalityState, PersonalityTraits,
};
pub use ordinal::{parse_ordinal_query, OrdinalQuery, OrdinalTarget};
pub use ppr::PprGraph;
pub use prospective::{
    new_intention, IntentionStatus, IntentionUrgency, ProactiveAlert, ProspectiveIndex,
    ProspectiveIntention,
};
pub use sanitize::{SecretDetection, SecretKind, SecretPolicy};
pub use server::ServerConfig;
pub use circadian::{
    compute_circadian_profile, CircadianProfile, SleepHorizon, SleepReadiness, SleepScheduleConfig,
    SleepTrigger,
};
pub use sleep_eval::{
    build_deterministic_digest, diagnose_exchanges, govern_proposals, pair_exchanges, ExchangePair,
    FrictionFinding, GovernedOutcome, LessonProposal, SleepEncounter, TraitDeltaProposal,
};
pub use sleep_llm::{HttpReflectionClient, ReflectionBackend};
pub use sleep::{rollback_sleep_cycle, run_sleep_cycle};
pub use swr::{
    BayesianLessonState, DreamInsight, DreamInsightKind, HomeostasisReport, LessonStage,
    MorningBriefing, SwrEncounter,
};
pub use store::MemoryStore;
pub use temporal::{extract_anchored_dates, extract_anchored_temporal_tokens};
