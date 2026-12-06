use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use chrono::Utc;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::cortex::parse_epoch_secs;
use crate::dedup::{compute_content_hash, DedupMode};
use crate::embed::Embedder;
use crate::error::Result;
use crate::facets::{
    classify_offline_resolution, has_open_proposal, is_short_response, OfflineResolution, OpenFrame,
};
use crate::index::{
    extract_entities, extract_identifiers, extract_terms, is_trivial_noise, parse_direct_address,
    DirectAddress,
};
use crate::jev::{compute_request_hash, JevBackend, JevResponse, Question};
use crate::model::{
    CausalRelation, ConsolidationReport, ConversationIngestReport, ConversationInput,
    DocumentInput, EmergentSelfSnapshot, Encounter, EntityProfile, Facet, IngestAction,
    IngestReport, IngressConfig, LibraryStats, MemoryKind, MemoryPerspective, MemoryTier,
    ProposalResolution, RecallCard, RecallOptions, RecallPath, RecallResult, TurnInput, Vault,
};
use crate::persona::{adapt_traits, LivingPersonaPacket, PersonalityConfig};
use crate::prospective::{
    extract_auto_intentions, IntentionStatus, ProactiveAlert, ProspectiveIntention,
};
use crate::sanitize::SecretPolicy;
use crate::store::MemoryStore;
use crate::viz::render_brain_html;

#[derive(Debug, Clone)]
pub struct EnrichmentRequest {
    pub encounter_id: String,
    pub namespace: String,
    pub session_id: String,
    pub now: String,
    pub state: Value,
    pub questions: HashMap<String, Question>,
    pub raw_text: String,
    pub shelf_hint: Option<String>,
    pub open_frame: Option<OpenFrame>,
}

#[derive(Debug, Clone)]
pub struct SupersedeProbe {
    pub encounter_id: String,
    pub now: String,
    pub candidates: Vec<Facet>,
    pub state: Value,
    pub questions: HashMap<String, Question>,
}

/// The Memory Arch v4 ("Cortex Engine") Librarian:
/// Balances sub-millisecond in-memory Rust Cortex indexing with surgical TypeSafe Jev System One judgments.
pub struct MemoryArch {
    store: MemoryStore,
    jev: Option<Arc<dyn JevBackend>>,
    embedder: Option<Arc<dyn Embedder>>,
    reflection_llm: Option<Arc<dyn crate::sleep_llm::ReflectionBackend>>,
    ingress_config: IngressConfig,
    discourse: RefCell<crate::coref::DiscourseTracker>,
}

impl MemoryArch {
    pub fn open<P: AsRef<Path>>(db_path: P, jev: Option<Arc<dyn JevBackend>>) -> Result<Self> {
        let store = MemoryStore::open(db_path)?;
        Ok(Self {
            store,
            jev,
            embedder: None,
            reflection_llm: None,
            ingress_config: IngressConfig::default(),
            discourse: RefCell::new(crate::coref::DiscourseTracker::default()),
        })
    }

    pub fn open_in_memory(jev: Option<Arc<dyn JevBackend>>) -> Result<Self> {
        let store = MemoryStore::open_in_memory()?;
        Ok(Self {
            store,
            jev,
            embedder: None,
            reflection_llm: None,
            ingress_config: IngressConfig::default(),
            discourse: RefCell::new(crate::coref::DiscourseTracker::default()),
        })
    }

    /// Override the namespace-level write-refinery defaults.
    pub fn with_ingress_config(mut self, config: IngressConfig) -> Self {
        self.ingress_config = config;
        self
    }

    pub fn ingress_config(&self) -> &IngressConfig {
        &self.ingress_config
    }

    pub fn store(&self) -> &MemoryStore {
        &self.store
    }

    pub fn jev_backend(&self) -> Option<Arc<dyn JevBackend>> {
        self.jev.clone()
    }

    pub fn with_reflection_llm(
        mut self,
        llm: Option<Arc<dyn crate::sleep_llm::ReflectionBackend>>,
    ) -> Self {
        self.reflection_llm = llm;
        self
    }

    pub fn reflection_llm(&self) -> Option<Arc<dyn crate::sleep_llm::ReflectionBackend>> {
        self.reflection_llm.clone()
    }

    /// Run one full sleep-time compute cycle.
    pub fn sleep_run(&self, opts: crate::model::SleepOptions) -> Result<crate::model::SleepCycleReport> {
        crate::sleep::run_sleep_cycle(self, opts)
    }

    /// List historical sleep cycles, newest first.
    pub fn sleep_history(
        &self,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::model::SleepCycleSummary>> {
        self.store.list_sleep_cycles(namespace, limit)
    }

    /// List active distilled sleep lessons.
    pub fn sleep_lessons(
        &self,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::model::SleepLesson>> {
        self.store.list_active_sleep_lessons(namespace, limit)
    }

    /// Load the most recent morning briefing for a namespace.
    pub fn sleep_briefing(
        &self,
        namespace: Option<&str>,
    ) -> Result<Option<crate::swr::MorningBriefing>> {
        let ns = namespace
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        self.store.get_morning_briefing(ns)
    }

    /// List active SWR insights, newest first.
    pub fn sleep_insights(
        &self,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::swr::DreamInsight>> {
        self.store.list_sleep_insights(namespace, limit)
    }

    /// Roll back one sleep cycle by exact id or unique prefix.
    pub fn sleep_rollback(&self, cycle_id: &str) -> Result<crate::model::SleepRollbackReport> {
        crate::sleep::rollback_sleep_cycle(&self.store, cycle_id)
    }

    /// Read the sleep schedule and current circadian profile for a namespace.
    pub fn sleep_schedule_get(&self, namespace: &str) -> Result<crate::model::SleepScheduleStatus> {
        let ns = if namespace.trim().is_empty() {
            "default"
        } else {
            namespace.trim()
        };
        let config = self.store.get_sleep_schedule(ns)?;
        let timestamps = self.store.load_user_activity_timestamps(ns, 512)?;
        let (last_daily_at, last_weekly_at) = self.store.last_sleep_timestamps(ns)?;
        let profile = crate::circadian::compute_circadian_profile(
            &timestamps,
            last_daily_at.as_deref(),
            last_weekly_at.as_deref(),
            chrono::Utc::now(),
            &config,
        );
        Ok(crate::model::SleepScheduleStatus {
            config,
            profile,
            last_daily_at,
            last_weekly_at,
        })
    }

    /// Persist a sleep schedule for its namespace, returning the stored status.
    pub fn sleep_schedule_set(
        &self,
        config: crate::circadian::SleepScheduleConfig,
    ) -> Result<crate::model::SleepScheduleStatus> {
        self.store.save_sleep_schedule(&config)?;
        self.sleep_schedule_get(&config.namespace)
    }

    pub fn with_embedder(mut self, embedder: Option<Arc<dyn Embedder>>) -> Self {
        self.embedder = embedder;
        self
    }

    pub fn embedder(&self) -> Option<Arc<dyn Embedder>> {
        self.embedder.clone()
    }

    /// Run a sleep-consolidation pass (cross-session PPR bridges + entity profiles).
    pub fn consolidate(&self, namespace: Option<&str>) -> Result<ConsolidationReport> {
        self.store.consolidate(namespace)
    }

    /// Read durable per-entity summary profiles compiled during consolidation.
    pub fn entity_profiles(
        &self,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<EntityProfile>> {
        self.store.list_entity_profiles(namespace, limit)
    }

    pub fn get_persona(&self, namespace: &str) -> Result<PersonalityConfig> {
        self.store.get_persona(namespace)
    }

    pub fn set_persona(&self, mut cfg: PersonalityConfig) -> Result<PersonalityConfig> {
        let ns = if cfg.namespace.trim().is_empty() {
            "default".to_string()
        } else {
            cfg.namespace.trim().to_string()
        };
        cfg.namespace = ns;
        cfg.traits = cfg.traits.clamped();
        if cfg.updated_at.trim().is_empty() {
            cfg.updated_at = Utc::now().to_rfc3339();
        }
        self.store.set_persona(&cfg)?;
        Ok(cfg)
    }

    pub fn set_persona_preset(
        &self,
        namespace: &str,
        name: &str,
        archetype: &str,
    ) -> Result<PersonalityConfig> {
        let cfg = PersonalityConfig::from_preset(namespace, name, archetype);
        self.store.set_persona(&cfg)?;
        Ok(cfg)
    }

    /// Apply a partial (or full) persona JSON patch: starts from the named preset/archetype when
    /// supplied, otherwise from the namespace's existing configuration, then overrides only the
    /// fields present in `patch` and persists the merged result.
    pub fn patch_persona(&self, patch: &Value) -> Result<PersonalityConfig> {
        let ns = patch
            .get("namespace")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        let preset = patch
            .get("preset")
            .and_then(|v| v.as_str())
            .or_else(|| patch.get("archetype").and_then(|v| v.as_str()));

        let mut cfg = if let Some(p) = preset {
            let name = patch
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("Jarvis");
            PersonalityConfig::from_preset(ns, name, p)
        } else {
            self.store.get_persona(ns)?
        };

        if let Some(name) = patch.get("name").and_then(|v| v.as_str()) {
            if !name.trim().is_empty() {
                cfg.name = name.trim().to_string();
            }
        }
        if let Some(traits) = patch.get("traits").and_then(|v| v.as_object()) {
            for (key, value) in traits {
                let Some(val) = value.as_f64() else { continue };
                match key.as_str() {
                    "warmth" => cfg.traits.warmth = val,
                    "wit" => cfg.traits.wit = val,
                    "directness" => cfg.traits.directness = val,
                    "proactivity" => cfg.traits.proactivity = val,
                    "formality" => cfg.traits.formality = val,
                    "curiosity" => cfg.traits.curiosity = val,
                    "plasticity" => cfg.traits.plasticity = val,
                    _ => {}
                }
            }
        }
        if let Some(values) = patch.get("core_values").and_then(|v| v.as_array()) {
            cfg.core_values = values
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
        }
        if let Some(values) = patch.get("boundaries").and_then(|v| v.as_array()) {
            cfg.boundaries = values
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
        }
        if let Some(voice) = patch.get("voice_notes").and_then(|v| v.as_str()) {
            cfg.voice_notes = voice.to_string();
        }
        cfg.namespace = ns.to_string();
        self.set_persona(cfg)
    }

    pub fn living_persona(
        &self,
        cue: Option<&str>,
        namespace: &str,
    ) -> Result<LivingPersonaPacket> {
        let ns = if namespace.trim().is_empty() {
            "default"
        } else {
            namespace.trim()
        };
        let cfg = self.store.get_persona(ns)?;
        let state = self.store.get_persona_state(ns, &cfg)?;
        let snapshot = self.emergent_self(cue, Some(ns), 4)?;
        let now_epoch = Utc::now().timestamp();
        let alerts = self.store.evaluate_proactive(
            cue.unwrap_or(""),
            Some(ns),
            now_epoch,
            state.effective_traits.proactivity,
            5,
        );
        let proactive_cues = alerts
            .into_iter()
            .map(|a| format!("[{}] {} — {}", a.urgency.as_str().to_uppercase(), a.title, a.reason))
            .collect();
        Ok(LivingPersonaPacket::from_snapshot(
            cfg,
            state,
            snapshot,
            proactive_cues,
        )
        .with_learned_lessons(
            self.store
                .list_active_sleep_lessons(Some(ns), 8)?
                .into_iter()
                .map(|lesson| {
                    format!(
                        "[{}] When {} -> {}",
                        match lesson.stage {
                            crate::swr::LessonStage::CoreHabit => "CoreHabit",
                            crate::swr::LessonStage::Active => "Active",
                            crate::swr::LessonStage::Hypothesis => "Hypothesis",
                            crate::swr::LessonStage::Retired => "Retired",
                        },
                        lesson.when_condition,
                        lesson.lesson_text
                    )
                })
                .collect(),
        ))
    }

    pub fn add_intention(&self, intention: &ProspectiveIntention) -> Result<()> {
        self.store.add_intention(intention)
    }

    pub fn list_intentions(&self, namespace: Option<&str>) -> Result<Vec<ProspectiveIntention>> {
        self.store.list_intentions(namespace)
    }

    pub fn resolve_intention(&self, id: &str, status: IntentionStatus) -> Result<bool> {
        self.store.resolve_intention(id, status)
    }

    pub fn proactive_alerts(
        &self,
        cue: &str,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<ProactiveAlert>> {
        let target_ns = namespace
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        let cfg = self.store.get_persona(target_ns)?;
        let state = self.store.get_persona_state(target_ns, &cfg)?;
        let now_epoch = Utc::now().timestamp();
        Ok(self.store.evaluate_proactive(
            cue,
            namespace,
            now_epoch,
            state.effective_traits.proactivity,
            limit,
        ))
    }

    pub fn hot_backup<P: AsRef<Path>>(&self, dest_path: P) -> Result<()> {
        self.store.hot_backup(dest_path)
    }

    pub fn create_vault(&self, slug: &str, title: &str, description: &str) -> Result<()> {
        self.store.create_vault(slug, title, description)
    }

    pub fn create_shelf(&self, vault_slug: &str, slug: &str, description: &str) -> Result<String> {
        self.store.create_shelf(vault_slug, slug, description)
    }

    pub fn catalog(&self) -> Result<Vec<Vault>> {
        self.store.list_vaults()
    }

    pub fn forget(&self, encounter_id: &str) -> Result<bool> {
        self.store.forget(encounter_id)
    }

    pub fn trace_lineage(&self, id_or_prefix: &str) -> Result<Vec<RecallCard>> {
        self.store.trace_lineage(id_or_prefix)
    }

    pub fn session_timeline(&self, session_id: &str, limit: usize) -> Result<Vec<RecallCard>> {
        self.store.session_timeline(session_id, limit)
    }

    pub fn export_markdown<P: AsRef<Path>>(&self, dir: P) -> Result<usize> {
        self.store.export_markdown(dir)
    }

    /// Render the self-contained, zero-CDN interactive HTML Brain & Vault Explorer as a String.
    pub fn render_brain_html_string(&self) -> Result<String> {
        let vaults = self.store.list_vaults()?;
        let cards = self.store.all_cards(500)?;
        let synapses = self.store.top_synapses(180)?;
        let stats = self.stats()?;
        Ok(render_brain_html(&vaults, &cards, &synapses, &stats))
    }

    /// Generate a self-contained, zero-CDN interactive HTML Brain & Vault Explorer.
    pub fn export_brain_html<P: AsRef<Path>>(&self, path: P) -> Result<usize> {
        let html = self.render_brain_html_string()?;
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, &html)?;
        Ok(html.len())
    }

    pub fn immediate_recall(
        &self,
        cue: Option<&str>,
        namespace: Option<&str>,
        at: Option<&str>,
        window_secs: i64,
        limit: usize,
    ) -> Result<Vec<RecallCard>> {
        let now_epoch = at
            .map(parse_epoch_secs)
            .unwrap_or_else(|| Utc::now().timestamp());
        self.store
            .immediate_recall(cue, namespace, now_epoch, window_secs, limit)
    }

    pub fn emergent_self(
        &self,
        cue: Option<&str>,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<EmergentSelfSnapshot> {
        let cards = self
            .store
            .emergent_self_cards(cue, namespace, (limit * 4).max(16))?;
        let mut identity = Vec::new();
        let mut opinions = Vec::new();
        let mut recent_thoughts = Vec::new();
        let mut shared_bond = Vec::new();

        for card in cards {
            let has_shelf = |path: &str| card.shelves.iter().any(|s| s == path);
            if has_shelf("self/identity") {
                if identity.len() < limit {
                    identity.push(card);
                }
            } else if card.perspective == MemoryPerspective::AgentOpinion
                || has_shelf("self/opinions")
            {
                if opinions.len() < limit {
                    opinions.push(card);
                }
            } else if card.perspective == MemoryPerspective::AgentThought
                || has_shelf("self/thoughts")
            {
                if recent_thoughts.len() < limit {
                    recent_thoughts.push(card);
                }
            } else if card.perspective == MemoryPerspective::SharedBond || has_shelf("self/bond") {
                if shared_bond.len() < limit {
                    shared_bond.push(card);
                }
            } else if identity.len() < limit {
                identity.push(card);
            }
        }

        let rendered = if identity.is_empty()
            && opinions.is_empty()
            && recent_thoughts.is_empty()
            && shared_bond.is_empty()
        {
            String::from("[memory-arch: no emergent self memories found]")
        } else {
            let mut out = String::new();
            let push_section = |out: &mut String, title: &str, items: &[RecallCard]| {
                if items.is_empty() {
                    return;
                }
                out.push_str(title);
                out.push('\n');
                for c in items {
                    let date = c.recorded_at.get(..10).unwrap_or(&c.recorded_at);
                    out.push_str(&format!("- ({date}) {}\n", c.text));
                }
            };
            push_section(&mut out, "[SELF IDENTITY]", &identity);
            push_section(&mut out, "[AGENT OPINIONS]", &opinions);
            push_section(&mut out, "[RECENT THOUGHTS]", &recent_thoughts);
            push_section(&mut out, "[SHARED BOND]", &shared_bond);
            out
        };

        Ok(EmergentSelfSnapshot {
            identity,
            opinions,
            recent_thoughts,
            shared_bond,
            rendered,
        })
    }

    pub fn stats(&self) -> Result<LibraryStats> {
        if let Some(j) = &self.jev {
            self.store.stats_with_jev(
                j.live_calls(),
                j.cache_hits(),
                j.input_tokens(),
                j.estimated_cost_usd(),
                j.avg_latency_ms(),
            )
        } else {
            self.store.stats_with_jev(0, 0, 0, 0.0, 0.0)
        }
    }

    /// Cached Jev invocation: checks persistent SQLite `jev_cache` first ($0, < 0.2ms).
    fn ask_jev(
        &self,
        state: &Value,
        questions: &HashMap<String, Question>,
    ) -> Result<Option<JevResponse>> {
        let Some(jev) = &self.jev else {
            return Ok(None);
        };
        let hash = compute_request_hash(jev.model(), state, questions);
        if let Some(cached_json) = self.store.cache_get(&hash)? {
            if let Ok(parsed) = serde_json::from_str::<JevResponse>(&cached_json) {
                jev.record_cache_hit();
                return Ok(Some(parsed));
            }
        }
        let resp = jev.ask(state, questions)?;
        let serialized = serde_json::to_string(&resp)?;
        let _ = self
            .store
            .cache_put(&hash, jev.model(), &serialized, &Utc::now().to_rfc3339());
        Ok(Some(resp))
    }

    fn adapt_persona_for_turn(
        &self,
        namespace: &str,
        text: &str,
        perspective: MemoryPerspective,
        now: &str,
    ) -> Result<()> {
        let cfg = self.store.get_persona(namespace)?;
        let mut state = self.store.get_persona_state(namespace, &cfg)?;
        adapt_traits(&cfg, &mut state, text, perspective, now);
        self.store.save_persona_state(&state)
    }

    /// Build the Jev System One prompt payload without acquiring any external locks.
    pub fn prepare_jev_enrichment(
        &self,
        encounter_id: &str,
        turn: &TurnInput,
        open_frame: Option<OpenFrame>,
        now: &str,
    ) -> Result<Option<EnrichmentRequest>> {
        if self.jev.is_none() {
            return Ok(None);
        }
        let ns = if turn.namespace.trim().is_empty() {
            "default".to_string()
        } else {
            turn.namespace.trim().to_string()
        };
        let perspective = turn
            .perspective
            .unwrap_or_else(|| MemoryPerspective::infer_from_role(&turn.role));
        let resolving_open_frame = open_frame.as_ref().filter(|f| {
            f.role != turn.role || is_short_response(&turn.text) || is_trivial_noise(&turn.text)
        });
        let recent_turns = self.store.recent_session_turns_ns(&ns, &turn.session_id, 3)?;
        let all_shelves = self.store.list_shelf_descriptions()?;
        let (state, questions) = build_ingest_jev_prompt(
            turn,
            &ns,
            perspective,
            now,
            resolving_open_frame,
            &recent_turns,
            &all_shelves,
        );
        Ok(Some(EnrichmentRequest {
            encounter_id: encounter_id.to_string(),
            namespace: ns,
            session_id: turn.session_id.clone(),
            now: now.to_string(),
            state,
            questions,
            raw_text: turn.text.clone(),
            shelf_hint: turn.shelf_hint.clone(),
            open_frame,
        }))
    }

    /// Apply Stage 1 Jev classification & proposal binding to an already-inserted foreground
    /// encounter, returning an optional Stage 2 superseding probe if `updates_prior >= 0.55`.
    pub fn apply_jev_enrichment_stage1(
        &self,
        req: &EnrichmentRequest,
        resp: &JevResponse,
    ) -> Result<Option<SupersedeProbe>> {
        let role = req.state["message"]["role"].as_str().unwrap_or("user");
        let perspective = req.state["message"]["perspective"]
            .as_str()
            .map(MemoryPerspective::from_str)
            .unwrap_or_else(|| MemoryPerspective::infer_from_role(role));

        let mut tier = MemoryTier::Standard;
        let mut kind = MemoryKind::Episode;
        let mut salience = 0.55;
        let mut shelf_assignments: Vec<(String, f64)> = Vec::new();
        let mut updates_prior_prob = 0.0;
        let mut parent_encounter_id: Option<String> = None;
        let mut bound_context: Option<String> = None;

        if let Some(score) = resp.score("worthiness") {
            tier = MemoryTier::from_score(score);
            salience = (score / 3.0).clamp(0.05, 1.0);
        }
        if let Some((k, _)) = resp.choice("kind") {
            kind = MemoryKind::from_str(k);
        }
        if let Some((top_shelf, probs)) = resp.choice("shelf") {
            let mut ranked: Vec<(String, f64)> = probs.into_iter().collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            if let Some((first, p1)) = ranked.first() {
                shelf_assignments.push((first.clone(), *p1));
            } else {
                shelf_assignments.push((top_shelf.to_string(), 1.0));
            }
            for (sec, p2) in ranked.iter().skip(1).take(1) {
                if *p2 >= 0.22 {
                    shelf_assignments.push((sec.clone(), *p2));
                }
            }
        }
        if let Some(u) = resp.noul("updates_prior") {
            updates_prior_prob = u;
        }

        let resolving_open_frame = req.open_frame.as_ref().filter(|f| {
            f.role != role || is_short_response(&req.raw_text) || is_trivial_noise(&req.raw_text)
        });
        if let Some(frame) = resolving_open_frame {
            if let Some((res_str, _)) = resp.choice("proposal_resolution") {
                let parsed = ProposalResolution::from_str(res_str);
                apply_proposal_binding(
                    parsed,
                    frame,
                    &req.raw_text,
                    &mut parent_encounter_id,
                    &mut bound_context,
                    &mut tier,
                    &mut kind,
                    &mut salience,
                );
            }
        }

        let all_shelves = self.store.list_shelf_descriptions()?;
        finalize_tier_and_shelves(
            &self.store,
            perspective,
            req.shelf_hint.as_deref(),
            bound_context.as_deref().unwrap_or(&req.raw_text),
            &all_shelves,
            &mut tier,
            &mut salience,
            &mut shelf_assignments,
        )?;

        if tier != MemoryTier::Noise {
            let effective_text = bound_context.as_deref().unwrap_or(&req.raw_text);
            for intention in
                extract_auto_intentions(effective_text, &req.namespace, &req.encounter_id, &req.now)
            {
                self.store.add_intention(&intention)?;
            }
        }

        self.store.update_encounter_enrichment(
            &req.encounter_id,
            tier,
            kind,
            salience,
            &shelf_assignments,
            bound_context.as_deref(),
        )?;

        if let Some(ref pid) = parent_encounter_id {
            let _ = self.store.record_causal_link(
                &req.encounter_id,
                pid,
                CausalRelation::TriggeredBy,
                &req.now,
            );
        }

        if tier != MemoryTier::Noise && updates_prior_prob >= 0.55 {
            let shelf_paths: Vec<String> =
                shelf_assignments.iter().map(|(p, _)| p.clone()).collect();
            let effective_text = bound_context.as_deref().unwrap_or(&req.raw_text);
            let probe = self.build_supersede_probe(
                &req.encounter_id,
                &req.namespace,
                perspective,
                effective_text,
                &shelf_paths,
                &req.now,
            )?;
            return Ok(probe);
        }

        Ok(None)
    }

    /// Apply Stage 2 Jev superseding judgments to existing atomic facets.
    pub fn apply_jev_superseding(
        &self,
        probe: &SupersedeProbe,
        resp: &JevResponse,
    ) -> Result<Vec<String>> {
        let mut superseded_ids = Vec::new();
        for (i, f) in probe.candidates.iter().enumerate() {
            if resp.noul(&format!("sup_{i}")).unwrap_or(0.0) >= 0.60 {
                if let Some(enc_id) =
                    self.store
                        .supersede_facet(&f.facet_id, &probe.encounter_id, &probe.now)?
                {
                    if !superseded_ids.contains(&enc_id) {
                        superseded_ids.push(enc_id);
                    }
                }
            }
        }
        Ok(superseded_ids)
    }

    /// Apply a completed Stage 1 `JevResponse` (and run Stage 2 superseding if needed).
    pub fn apply_jev_enrichment(
        &self,
        req: EnrichmentRequest,
        resp: JevResponse,
    ) -> Result<()> {
        if let Some(probe) = self.apply_jev_enrichment_stage1(&req, &resp)? {
            if let Ok(Some(sup_resp)) = self.ask_jev(&probe.state, &probe.questions) {
                let _ = self.apply_jev_superseding(&probe, &sup_resp)?;
            }
        }
        Ok(())
    }

    /// Run full Jev enrichment for an already-inserted foreground encounter using `jev`.
    pub fn enrich_encounter_with_jev(
        &self,
        jev: &dyn JevBackend,
        encounter_id: &str,
        turn_snapshot: &TurnInput,
        recent_turns: &[(String, String, String)],
    ) -> Result<()> {
        let ns = if turn_snapshot.namespace.trim().is_empty() {
            "default".to_string()
        } else {
            turn_snapshot.namespace.trim().to_string()
        };
        let now = turn_snapshot
            .at
            .clone()
            .unwrap_or_else(|| Utc::now().to_rfc3339());
        let perspective = turn_snapshot
            .perspective
            .unwrap_or_else(|| MemoryPerspective::infer_from_role(&turn_snapshot.role));
        let all_shelves = self.store.list_shelf_descriptions()?;
        let (state, questions) = build_ingest_jev_prompt(
            turn_snapshot,
            &ns,
            perspective,
            &now,
            None,
            recent_turns,
            &all_shelves,
        );
        let req = EnrichmentRequest {
            encounter_id: encounter_id.to_string(),
            namespace: ns,
            session_id: turn_snapshot.session_id.clone(),
            now,
            state,
            questions,
            raw_text: turn_snapshot.text.clone(),
            shelf_hint: turn_snapshot.shelf_hint.clone(),
            open_frame: None,
        };
        let resp = jev.ask(&req.state, &req.questions)?;
        if let Some(probe) = self.apply_jev_enrichment_stage1(&req, &resp)? {
            let sup_resp = jev.ask(&probe.state, &probe.questions)?;
            let _ = self.apply_jev_superseding(&probe, &sup_resp)?;
        }
        Ok(())
    }

    fn build_supersede_probe(
        &self,
        encounter_id: &str,
        ns: &str,
        perspective: MemoryPerspective,
        effective_text: &str,
        shelf_paths: &[String],
        now: &str,
    ) -> Result<Option<SupersedeProbe>> {
        let mut candidate_facets = Vec::new();
        let mut seen_fids = HashSet::new();
        let mut check_shelves: Vec<&str> = shelf_paths.iter().take(2).map(|s| s.as_str()).collect();
        if perspective == MemoryPerspective::AgentOpinion && !check_shelves.contains(&"self/opinions")
        {
            check_shelves.push("self/opinions");
        }
        for sp in check_shelves {
            for f in self
                .store
                .list_active_facets_for_superseding_ns(Some(ns), sp, 8)?
            {
                if f.encounter_id != encounter_id && seen_fids.insert(f.facet_id.clone()) {
                    candidate_facets.push(f);
                }
            }
        }
        let cross_hits = self.store.hybrid_local_search_ns(
            effective_text,
            Some(ns),
            None,
            false,
            true,
            None,
            6,
        )?;
        let cross_seqs: Vec<i64> = cross_hits.into_iter().map(|(s, _)| s).collect();
        for f in self.store.list_active_facets_for_seqs(&cross_seqs, 12)? {
            if f.encounter_id != encounter_id && seen_fids.insert(f.facet_id.clone()) {
                candidate_facets.push(f);
            }
        }
        candidate_facets.truncate(14);
        if candidate_facets.is_empty() {
            return Ok(None);
        }

        let state = json!({
            "new_memory": effective_text,
            "existing_facets": candidate_facets.iter().enumerate().map(|(i, f)| json!({
                "slot": format!("f{i}"),
                "shelf": f.shelf_path,
                "clause": f.text,
                "valid_from": f.valid_from,
            })).collect::<Vec<_>>(),
        });
        let mut questions = HashMap::new();
        for (i, f) in candidate_facets.iter().enumerate() {
            questions.insert(
                format!("sup_{i}"),
                Question::noul(format!(
                    "Does `new_memory` update, replace, cancel, or contradict this specific existing clause `f{i}` (\"{}\") so that `f{i}` is no longer current? Answer YES if `f{i}` is now outdated (e.g. old city after moving, old diet after switching, old tool/opinion), and NO for unrelated facts or allergies that remain true.",
                    f.text.chars().take(180).collect::<String>()
                )),
            );
        }

        Ok(Some(SupersedeProbe {
            encounter_id: encounter_id.to_string(),
            now: now.to_string(),
            candidates: candidate_facets,
            state,
            questions,
        }))
    }

    /// Ultra-fast `< 0.6 ms` local-only ingest (SQLite + ImmediateBuffer + CortexIndex + PPR +
    /// offline working memory + persona plasticity + auto-intentions), without waiting on Jev.
    pub fn ingest_fast_local(&self, turn: TurnInput) -> Result<IngestReport> {
        let (report, _) = self.ingest_internal(turn, false)?;
        Ok(report)
    }

    pub(crate) fn ingest_fast_local_with_prep(
        &self,
        turn: TurnInput,
    ) -> Result<(IngestReport, Option<EnrichmentRequest>)> {
        self.ingest_internal(turn, false)
    }

    /// Ingest a single conversation turn (sent or received) using Brain-Inspired Working-Memory
    /// Predictive Gating, Atomic Facet Decomposition, and Facet-Level Bi-Temporal Superseding.
    pub fn ingest(&self, turn: TurnInput) -> Result<IngestReport> {
        let (report, _) = self.ingest_internal(turn, true)?;
        Ok(report)
    }

    fn ingest_internal(
        &self,
        mut turn: TurnInput,
        allow_jev: bool,
    ) -> Result<(IngestReport, Option<EnrichmentRequest>)> {
        let started = Instant::now();
        let now = turn.at.clone().unwrap_or_else(|| Utc::now().to_rfc3339());
        let id = Uuid::new_v4().to_string();
        let perspective = turn
            .perspective
            .unwrap_or_else(|| MemoryPerspective::infer_from_role(&turn.role));
        let ns = if turn.namespace.trim().is_empty() {
            "default".to_string()
        } else {
            turn.namespace.trim().to_string()
        };

        // 1. Normalize effective policies for this turn.
        let secret_policy = turn.secret_policy.unwrap_or(self.ingress_config.secret_policy);
        let dedup_mode = turn.dedup_mode.unwrap_or(self.ingress_config.dedup_mode);
        let effective_auto_chunk = turn.auto_chunk.unwrap_or(self.ingress_config.auto_chunk);
        let contradiction_mode = self.ingress_config.contradiction_mode;
        let coref_mode = self.ingress_config.coref_mode;

        let mut redacted_secrets: Vec<String> = Vec::new();
        let mut coref_resolutions: Vec<crate::coref::CorefBinding> = Vec::new();
        let mut resolved_context: Option<String> = None;

        // 2. Idempotency replay: a repeated key is a no-op replay, never a new write.
        let idem_key = turn
            .idempotency_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(str::to_string);
        if let Some(ref key) = idem_key {
            if let Some((existing_id, tier, kind, salience, shelves, mentions, resolved, _)) =
                self.store.find_by_idempotency_key(&ns, key)?
            {
                return Ok((
                    IngestReport {
                        encounter_id: existing_id.clone(),
                        tier,
                        kind,
                        salience,
                        shelves,
                        used_jev: false,
                        superseded_ids: Vec::new(),
                        proposal_resolution: None,
                        bound_context: None,
                        facets_created: 0,
                        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                        action: IngestAction::IdempotentReplay,
                        dedup_of: Some(existing_id),
                        mention_count: mentions,
                        redacted_secrets: Vec::new(),
                        coref_resolutions: Vec::new(),
                        resolved_context: resolved,
                        chunks_created: 0,
                        child_encounter_ids: Vec::new(),
                    },
                    None,
                ));
            }
        }

        // 3. Secret & PII firewall runs before anything is persisted.
        if secret_policy != SecretPolicy::Allow {
            let sanitized = crate::sanitize::sanitize_turn(
                &turn.text,
                &turn.attachments,
                secret_policy,
            );
            let mut labels: Vec<String> = Vec::new();
            for detection in &sanitized.detections {
                if !labels.contains(&detection.label) {
                    labels.push(detection.label.clone());
                }
            }
            if sanitized.blocked {
                self.store.increment_ingress_metric("secrets_blocked", 1)?;
                return Ok((
                    IngestReport {
                        encounter_id: String::new(),
                        tier: MemoryTier::Noise,
                        kind: MemoryKind::PassingDetail,
                        salience: 0.0,
                        shelves: Vec::new(),
                        used_jev: false,
                        superseded_ids: Vec::new(),
                        proposal_resolution: None,
                        bound_context: None,
                        facets_created: 0,
                        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                        action: IngestAction::Blocked,
                        dedup_of: None,
                        mention_count: 1,
                        redacted_secrets: labels,
                        coref_resolutions: Vec::new(),
                        resolved_context: None,
                        chunks_created: 0,
                        child_encounter_ids: Vec::new(),
                    },
                    None,
                ));
            }
            if !sanitized.detections.is_empty() {
                self.store.increment_ingress_metric(
                    "secrets_redacted",
                    sanitized.detections.len() as i64,
                )?;
                redacted_secrets = labels;
                turn.text = sanitized.text;
                turn.attachments = sanitized.attachments;
            }
        }
        let entities = extract_entities(&turn.text);

        // 4. Bounded persona plasticity. Must precede dedup so every attempt still
        //    trains the persona (100 identical turns => interaction_count >= 100).
        self.adapt_persona_for_turn(&ns, &turn.text, perspective, &now)?;

        // 1. Check Working Memory for an active open proposal/offer in this session!
        let open_frame = self.store.get_open_frame_ns(&ns, &turn.session_id)?;

        // If the assistant asks an open question/offer (e.g. "Would you like me to book a table at 8?"),
        // hold it in Working Memory (`session_frames`) and the raw episodic log WITHOUT prematurely
        // filing an unconfirmed commitment on the shelves!
        if turn.role == "assistant"
            && !perspective.is_self_perspective()
            && turn.shelf_hint.is_none()
            && has_open_proposal(&turn.role, &turn.text)
        {
            let enc = Encounter {
                id: id.clone(),
                session_id: turn.session_id.clone(),
                namespace: ns.clone(),
                role: turn.role.clone(),
                speaker: turn.speaker.clone(),
                perspective,
                text: turn.text.clone(),
                recorded_at: now.clone(),
                tier: MemoryTier::Noise,
                kind: MemoryKind::Episode,
                salience: 0.15,
                valid_from: now.clone(),
                valid_until: None,
                superseded_by: None,
                shelves: vec![],
                entities,
                parent_encounter_id: turn.causal_parent_id.clone(),
                bound_context: None,
                active_facets: vec![],
                attachments: turn.attachments,
                embedding: None,
                idempotency_key: idem_key.clone(),
                content_hash: None,
                mention_count: 1,
                resolved_context: None,
            };
            self.store.insert_encounter(&enc, &[])?;
            self.store.set_open_frame_ns(
                &ns,
                &turn.session_id,
                &OpenFrame {
                    proposal_encounter_id: id.clone(),
                    role: turn.role,
                    speaker: turn.speaker,
                    text: turn.text,
                    created_at: now,
                },
            )?;
            return Ok((
                IngestReport {
                    encounter_id: id,
                    tier: MemoryTier::Noise,
                    kind: MemoryKind::Episode,
                    salience: 0.15,
                    shelves: vec![],
                    used_jev: false,
                    superseded_ids: vec![],
                    proposal_resolution: None,
                    bound_context: None,
                    facets_created: 0,
                    elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                    action: IngestAction::NoiseSkipped,
                    dedup_of: None,
                    mention_count: 1,
                    redacted_secrets,
                    coref_resolutions: Vec::new(),
                    resolved_context: None,
                    chunks_created: 0,
                    child_encounter_ids: Vec::new(),
                },
                None,
            ));
        }

        // Fast-path: ONLY skip trivial noise at $0 when NOT self-perspective AND NO open proposal waiting!
        if !perspective.is_self_perspective()
            && turn.shelf_hint.is_none()
            && open_frame.is_none()
            && turn.attachments.is_empty()
            && is_trivial_noise(&turn.text)
        {
            let enc = Encounter {
                id: id.clone(),
                session_id: turn.session_id,
                namespace: ns,
                role: turn.role,
                speaker: turn.speaker,
                perspective,
                text: turn.text,
                recorded_at: now.clone(),
                tier: MemoryTier::Noise,
                kind: MemoryKind::PassingDetail,
                salience: 0.05,
                valid_from: now,
                valid_until: None,
                superseded_by: None,
                shelves: vec![],
                entities,
                parent_encounter_id: turn.causal_parent_id,
                bound_context: None,
                active_facets: vec![],
                attachments: turn.attachments,
                embedding: None,
                idempotency_key: idem_key,
                content_hash: None,
                mention_count: 1,
                resolved_context: None,
            };
            self.store.insert_encounter(&enc, &[])?;
            return Ok((
                IngestReport {
                    encounter_id: id,
                    tier: MemoryTier::Noise,
                    kind: MemoryKind::PassingDetail,
                    salience: 0.05,
                    shelves: vec![],
                    used_jev: false,
                    superseded_ids: vec![],
                    proposal_resolution: None,
                    bound_context: None,
                    facets_created: 0,
                    elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                    action: IngestAction::NoiseSkipped,
                    dedup_of: None,
                    mention_count: 1,
                    redacted_secrets,
                    coref_resolutions: Vec::new(),
                    resolved_context: None,
                    chunks_created: 0,
                    child_encounter_ids: Vec::new(),
                },
                None,
            ));
        }

        // Determine if this turn is resolving an open proposal in Working Memory
        let resolving_open_frame = open_frame
            .as_ref()
            .filter(|f| f.role != turn.role || is_short_response(&turn.text) || is_trivial_noise(&turn.text));

        // Capture enrichment request BEFORE modifying open_frame or inserting encounter (so recent_context is accurate)
        let prep_request = if !allow_jev && self.jev.is_some() {
            self.prepare_jev_enrichment(&id, &turn, open_frame.clone(), &now)?
        } else {
            None
        };

        let all_shelves = self.store.list_shelf_descriptions()?;

        // 5. Auto-chunk long documents into a parent summary plus linked child chunks.
        if effective_auto_chunk
            && resolving_open_frame.is_none()
            && turn.text.chars().count() > self.ingress_config.chunk_config.min_chunk_threshold
        {
            return self.ingest_chunked_internal(
                &turn,
                &ns,
                perspective,
                &now,
                allow_jev,
                effective_auto_chunk,
                idem_key.clone(),
                redacted_secrets,
            );
        }

        // 6. Shadow coreference resolution: the verbatim text is never rewritten,
        //    only an indexed context hint is attached.
        if resolving_open_frame.is_none() && coref_mode == crate::coref::CorefMode::Auto {
            let coref = self.discourse.borrow_mut().resolve_and_record(
                &ns,
                &turn.session_id,
                &turn.speaker,
                &turn.text,
                crate::coref::CorefMode::Auto,
            );
            if !coref.bindings.is_empty() {
                coref_resolutions = coref.bindings;
                resolved_context = coref.resolved_context;
                self.store.increment_ingress_metric("corefs_resolved", 1)?;
            }
        }

        // 7. Reconsolidation-aware deduplication (exact hash, then guarded near-dup).
        let mut content_hash_cache: Option<String> = None;
        if dedup_mode != DedupMode::Off && resolving_open_frame.is_none() {
            let content_hash = compute_content_hash(
                &ns,
                perspective.as_str(),
                &turn.speaker,
                &turn.text,
            );
            let terms = extract_terms(&turn.text);
            let entities_for_dedup = extract_entities(&turn.text);
            let sh = crate::cortex::simhash_64(&terms);
            let found = self.store.cortex().borrow().find_duplicate(
                &ns,
                perspective,
                &turn.speaker,
                &content_hash,
                &turn.text,
                &terms,
                &entities_for_dedup,
                sh,
                turn.embedding.as_deref(),
                dedup_mode,
            );
            if let Some((dup_seq, dup_id, _kind, _sim)) = found {
                let (_, tier, kind, salience, shelves, mention_count) = self
                    .store
                    .reinforce_encounter(dup_seq, &now, turn.embedding.as_deref())?;
                self.store.increment_ingress_metric("duplicates_reinforced", 1)?;
                return Ok((
                    IngestReport {
                        encounter_id: dup_id.clone(),
                        tier,
                        kind,
                        salience,
                        shelves,
                        used_jev: false,
                        superseded_ids: Vec::new(),
                        proposal_resolution: None,
                        bound_context: None,
                        facets_created: 0,
                        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                        action: IngestAction::Reinforced,
                        dedup_of: Some(dup_id),
                        mention_count,
                        redacted_secrets,
                        coref_resolutions,
                        resolved_context,
                        chunks_created: 0,
                        child_encounter_ids: Vec::new(),
                    },
                    None,
                ));
            }
            content_hash_cache = Some(content_hash);
        }

        let mut tier = MemoryTier::Standard;
        let mut kind = MemoryKind::Episode;
        let mut salience = 0.55;
        let mut shelf_assignments: Vec<(String, f64)> = Vec::new();
        let mut updates_prior_prob = 0.0;
        let mut used_jev = false;
        let mut proposal_resolution: Option<ProposalResolution> = None;
        let mut parent_encounter_id: Option<String> = None;
        let mut bound_context: Option<String> = None;

        if allow_jev && self.jev.is_some() {
            let recent_turns = self.store.recent_session_turns_ns(&ns, &turn.session_id, 3)?;
            let (state, questions) = build_ingest_jev_prompt(
                &turn,
                &ns,
                perspective,
                &now,
                resolving_open_frame,
                &recent_turns,
                &all_shelves,
            );

            if let Ok(Some(resp)) = self.ask_jev(&state, &questions) {
                used_jev = true;
                if let Some(score) = resp.score("worthiness") {
                    tier = MemoryTier::from_score(score);
                    salience = (score / 3.0).clamp(0.05, 1.0);
                }
                if let Some((k, _)) = resp.choice("kind") {
                    kind = MemoryKind::from_str(k);
                }
                if let Some((top_shelf, probs)) = resp.choice("shelf") {
                    let mut ranked: Vec<(String, f64)> = probs.into_iter().collect();
                    ranked.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    if let Some((first, p1)) = ranked.first() {
                        shelf_assignments.push((first.clone(), *p1));
                    } else {
                        shelf_assignments.push((top_shelf.to_string(), 1.0));
                    }
                    for (sec, p2) in ranked.iter().skip(1).take(1) {
                        if *p2 >= 0.22 {
                            shelf_assignments.push((sec.clone(), *p2));
                        }
                    }
                }
                if let Some(u) = resp.noul("updates_prior") {
                    updates_prior_prob = u;
                }
                if let Some(frame) = resolving_open_frame {
                    if let Some((res_str, _)) = resp.choice("proposal_resolution") {
                        let parsed = ProposalResolution::from_str(res_str);
                        proposal_resolution = Some(parsed);
                        apply_proposal_binding(
                            parsed,
                            frame,
                            &turn.text,
                            &mut parent_encounter_id,
                            &mut bound_context,
                            &mut tier,
                            &mut kind,
                            &mut salience,
                        );
                    }
                }
            }
        } else if let Some(frame) = resolving_open_frame {
            // Offline brain-inspired fallback: still binds "ok" / "no" / "actually 9pm" to open proposals!
            let offline = classify_offline_resolution(&turn.text);
            let mapped = match offline {
                OfflineResolution::Confirmed => ProposalResolution::Confirmed,
                OfflineResolution::Declined => ProposalResolution::Declined,
                OfflineResolution::Modified => ProposalResolution::Modified,
                OfflineResolution::Unknown => ProposalResolution::Unrelated,
            };
            if mapped != ProposalResolution::Unrelated {
                proposal_resolution = Some(mapped);
                apply_proposal_binding(
                    mapped,
                    frame,
                    &turn.text,
                    &mut parent_encounter_id,
                    &mut bound_context,
                    &mut tier,
                    &mut kind,
                    &mut salience,
                );
            }
        }

        // Clear any consumed open frame once the next turn arrives
        if open_frame.is_some() {
            let _ = self.store.clear_open_frame_ns(&ns, &turn.session_id);
        }

        // If this turn itself introduces a new open question/proposal, record it in Working Memory
        if !perspective.is_self_perspective() && has_open_proposal(&turn.role, &turn.text) {
            let _ = self.store.set_open_frame_ns(
                &ns,
                &turn.session_id,
                &OpenFrame {
                    proposal_encounter_id: id.clone(),
                    role: turn.role.clone(),
                    speaker: turn.speaker.clone(),
                    text: turn.text.clone(),
                    created_at: now.clone(),
                },
            );
        }

        let effective_text = bound_context.as_deref().unwrap_or(&turn.text);
        let had_shelves = !shelf_assignments.is_empty();
        finalize_tier_and_shelves(
            &self.store,
            perspective,
            turn.shelf_hint.as_deref(),
            effective_text,
            &all_shelves,
            &mut tier,
            &mut salience,
            &mut shelf_assignments,
        )?;
        if !had_shelves && tier != MemoryTier::Noise && proposal_resolution.is_none() {
            tier = deterministic_tier(effective_text);
            if perspective.is_self_perspective() && tier == MemoryTier::Passing {
                tier = MemoryTier::Standard;
            }
            // Offline semantic classifier refines the kind, then calibration follows
            // from (tier, kind, information density) rather than a flat lookup.
            if !allow_jev || self.jev.is_none() {
                kind = crate::chunker::classify_offline_kind(effective_text);
                salience = crate::chunker::compute_offline_salience(effective_text, tier, kind);
                if !perspective.is_self_perspective() && shelf_assignments.len() == 1 {
                    let primary = shelf_assignments[0].0.clone();
                    let secondary = crate::chunker::score_offline_shelves(
                        effective_text,
                        &all_shelves,
                    )
                    .into_iter()
                    .find(|(path, conf)| {
                        *path != primary
                            && *conf >= 0.6
                            && all_shelves.iter().any(|(p, _)| p == path)
                    });
                    if let Some((path, conf)) = secondary {
                        shelf_assignments.push((path, conf * 0.75));
                    }
                }
            } else {
                salience = match tier {
                    MemoryTier::Core => 0.9,
                    MemoryTier::Standard => 0.65,
                    MemoryTier::Passing => 0.35,
                    MemoryTier::Noise => 0.05,
                };
            }
        }

        let shelf_paths: Vec<String> = shelf_assignments.iter().map(|(p, _)| p.clone()).collect();

        // Surgical FACET-LEVEL Bi-Temporal Superseding ONLY when Jev signals updates_prior >= 0.55
        let mut superseded_ids = Vec::new();
        if allow_jev && tier != MemoryTier::Noise && updates_prior_prob >= 0.55 && self.jev.is_some() {
            if let Some(probe) = self.build_supersede_probe(
                &id,
                &ns,
                perspective,
                effective_text,
                &shelf_paths,
                &now,
            )? {
                if let Ok(Some(resp)) = self.ask_jev(&probe.state, &probe.questions) {
                    superseded_ids = self.apply_jev_superseding(&probe, &resp)?;
                }
            }
        } else if (!allow_jev || self.jev.is_none())
            && contradiction_mode == crate::contradiction::ContradictionMode::Auto
            && tier != MemoryTier::Noise
        {
            // One fused gate: tokenize the turn once, and only touch SQLite when the
            // analysis actually filled a state slot that could supersede a facet.
            if let Some(probe) =
                crate::contradiction::ContradictionProbe::for_turn(effective_text, &turn.speaker)
            {
                // Recent facets only: a state flip targets the current claim, and a bounded
                // window keeps the offline contradiction probe O(1) on the ingest hot path.
                let candidates = self.store.list_active_facets_for_contradiction(
                    &ns,
                    &turn.speaker,
                    perspective,
                    12,
                )?;
                for m in probe.matches(perspective, &candidates) {
                    if self.store.supersede_facet(&m.facet_id, &id, &now)?.is_some() {
                        self.store.record_causal_link(
                            &id,
                            &m.encounter_id,
                            CausalRelation::Supersedes,
                            &now,
                        )?;
                        if !superseded_ids.contains(&m.encounter_id) {
                            superseded_ids.push(m.encounter_id);
                        }
                        self.store.increment_ingress_metric("offline_supersedes", 1)?;
                    }
                }
            }
        }

        // Auto-extract prospective intentions when non-noise
        if tier != MemoryTier::Noise {
            for intention in extract_auto_intentions(effective_text, &ns, &id, &now) {
                self.store.add_intention(&intention)?;
            }
        }

        let embedding: Option<Vec<f32>> = if let Some(ref v) = turn.embedding {
            Some(v.clone())
        } else if allow_jev && tier != MemoryTier::Noise {
            self.embedder
                .as_ref()
                .and_then(|emb| emb.embed_one(effective_text).ok())
        } else {
            None
        };

        let enc = Encounter {
            id: id.clone(),
            session_id: turn.session_id,
            namespace: ns,
            role: turn.role,
            speaker: turn.speaker,
            perspective,
            text: turn.text,
            recorded_at: now.clone(),
            tier,
            kind,
            salience,
            valid_from: now.clone(),
            valid_until: None,
            superseded_by: None,
            shelves: shelf_paths.clone(),
            entities,
            parent_encounter_id: parent_encounter_id.or_else(|| turn.causal_parent_id.clone()),
            bound_context: bound_context.clone(),
            active_facets: vec![],
            attachments: turn.attachments,
            embedding,
            idempotency_key: idem_key,
            content_hash: if tier == MemoryTier::Noise {
                None
            } else {
                content_hash_cache
            },
            mention_count: 1,
            resolved_context: resolved_context.clone(),
        };
        let (_seq, facets_created) = self.store.insert_encounter(&enc, &shelf_assignments)?;
        if let Some(ref pid) = turn.causal_parent_id {
            self.store
                .record_causal_link(&id, pid, CausalRelation::ShapedBy, &now)?;
        }

        Ok((
            IngestReport {
                encounter_id: id,
                tier,
                kind,
                salience,
                shelves: shelf_paths,
                used_jev,
                superseded_ids,
                proposal_resolution,
                bound_context,
                facets_created,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                action: IngestAction::Created,
                dedup_of: None,
                mention_count: 1,
                redacted_secrets,
                coref_resolutions,
                resolved_context,
                chunks_created: 0,
                child_encounter_ids: Vec::new(),
            },
            prep_request,
        ))
    }

    /// Chunk a long document into a parent summary plus linked child encounters.
    #[allow(clippy::too_many_arguments)]
    fn ingest_chunked_internal(
        &self,
        turn: &TurnInput,
        ns: &str,
        perspective: MemoryPerspective,
        now: &str,
        allow_jev: bool,
        effective_auto_chunk: bool,
        parent_idem_key: Option<String>,
        redacted_secrets: Vec<String>,
    ) -> Result<(IngestReport, Option<EnrichmentRequest>)> {
        let started = Instant::now();
        let chunk_text = turn.text.clone();
        let cfg = self.ingress_config.chunk_config.clone();
        let chunks = crate::chunker::chunk_document(&chunk_text, &cfg);
        let total = chunks.len();

        let summary = crate::chunker::build_parent_summary(None, &chunk_text, total);
        let parent_id = Uuid::new_v4().to_string();
        let parent_enc = Encounter {
            id: parent_id.clone(),
            session_id: turn.session_id.clone(),
            namespace: ns.to_string(),
            role: turn.role.clone(),
            speaker: turn.speaker.clone(),
            perspective,
            text: summary,
            recorded_at: now.to_string(),
            tier: MemoryTier::Standard,
            kind: MemoryKind::Fact,
            salience: 0.6,
            valid_from: now.to_string(),
            valid_until: None,
            superseded_by: None,
            shelves: Vec::new(),
            entities: Vec::new(),
            parent_encounter_id: turn.causal_parent_id.clone(),
            bound_context: None,
            active_facets: Vec::new(),
            attachments: Vec::new(),
            embedding: None,
            idempotency_key: parent_idem_key,
            content_hash: None,
            mention_count: 1,
            resolved_context: None,
        };
        self.store.insert_encounter(&parent_enc, &[])?;

        let mut child_ids: Vec<String> = Vec::new();
        let mut previous: Option<String> = None;
        for chunk in &chunks {
            let child = TurnInput {
                text: chunk.text.clone(),
                role: turn.role.clone(),
                speaker: turn.speaker.clone(),
                session_id: turn.session_id.clone(),
                namespace: turn.namespace.clone(),
                at: Some(now.to_string()),
                shelf_hint: turn.shelf_hint.clone(),
                perspective: Some(perspective),
                causal_parent_id: Some(parent_id.clone()),
                attachments: Vec::new(),
                embedding: None,
                idempotency_key: None,
                auto_chunk: Some(false),
                secret_policy: Some(SecretPolicy::Allow),
                dedup_mode: Some(DedupMode::Off),
            };
            let (report, _) = self.ingest_internal(child, allow_jev)?;
            if !report.encounter_id.is_empty() {
                if let Some(ref prev) = previous {
                    self.store.record_causal_link(
                        &report.encounter_id,
                        prev,
                        CausalRelation::Follows,
                        now,
                    )?;
                }
                previous = Some(report.encounter_id.clone());
                child_ids.push(report.encounter_id);
            }
        }

        let chunks_created = child_ids.len();
        if chunks_created > 0 {
            self.store
                .increment_ingress_metric("chunks_created", chunks_created as i64)?;
        }
        let _ = effective_auto_chunk;

        Ok((
            IngestReport {
                encounter_id: parent_id,
                tier: MemoryTier::Standard,
                kind: MemoryKind::Fact,
                salience: 0.6,
                shelves: Vec::new(),
                used_jev: false,
                superseded_ids: Vec::new(),
                proposal_resolution: None,
                bound_context: None,
                facets_created: 0,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                action: IngestAction::Chunked,
                dedup_of: None,
                mention_count: 1,
                redacted_secrets,
                coref_resolutions: Vec::new(),
                resolved_context: None,
                chunks_created,
                child_encounter_ids: child_ids,
            },
            None,
        ))
    }

    /// Ingest a whole document, applying its own chunking overrides.
    pub fn ingest_document(&self, doc: DocumentInput) -> Result<IngestReport> {
        let ns = if doc.namespace.trim().is_empty() {
            "default".to_string()
        } else {
            doc.namespace.trim().to_string()
        };
        let secret_policy = doc.secret_policy.unwrap_or(self.ingress_config.secret_policy);
        let sanitized =
            crate::sanitize::sanitize_turn(&doc.text, &[], secret_policy);
        let mut labels: Vec<String> = Vec::new();
        for detection in &sanitized.detections {
            if !labels.contains(&detection.label) {
                labels.push(detection.label.clone());
            }
        }
        if sanitized.blocked {
            self.store.increment_ingress_metric("secrets_blocked", 1)?;
            return Ok(IngestReport {
                encounter_id: String::new(),
                tier: MemoryTier::Noise,
                kind: MemoryKind::PassingDetail,
                salience: 0.0,
                shelves: Vec::new(),
                used_jev: false,
                superseded_ids: Vec::new(),
                proposal_resolution: None,
                bound_context: None,
                facets_created: 0,
                elapsed_ms: 0.0,
                action: IngestAction::Blocked,
                dedup_of: None,
                mention_count: 1,
                redacted_secrets: labels,
                coref_resolutions: Vec::new(),
                resolved_context: None,
                chunks_created: 0,
                child_encounter_ids: Vec::new(),
            });
        }
        if !sanitized.detections.is_empty() {
            self.store
                .increment_ingress_metric("secrets_redacted", sanitized.detections.len() as i64)?;
        }

        let mut cfg = self.ingress_config.chunk_config.clone();
        if let Some(v) = doc.chunk_target_chars {
            cfg.target_chars = v.max(1);
        }
        if let Some(v) = doc.chunk_max_chars {
            cfg.max_chars = v.max(1);
        }
        if let Some(v) = doc.overlap_sentences {
            cfg.overlap_sentences = v;
        }
        cfg.max_chars = cfg.max_chars.max(cfg.target_chars);

        let perspective = MemoryPerspective::infer_from_role(&doc.role);
        let now = doc.at.clone().unwrap_or_else(|| Utc::now().to_rfc3339());
        let chunks = crate::chunker::chunk_document(&sanitized.text, &cfg);
        let total = chunks.len();
        let summary = crate::chunker::build_parent_summary(doc.title.as_deref(), &sanitized.text, total);

        let parent_id = Uuid::new_v4().to_string();
        let parent_enc = Encounter {
            id: parent_id.clone(),
            session_id: doc.session_id.clone(),
            namespace: ns.clone(),
            role: doc.role.clone(),
            speaker: doc.speaker.clone(),
            perspective,
            text: summary,
            recorded_at: now.clone(),
            tier: MemoryTier::Standard,
            kind: MemoryKind::Fact,
            salience: 0.6,
            valid_from: now.clone(),
            valid_until: None,
            superseded_by: None,
            shelves: Vec::new(),
            entities: Vec::new(),
            parent_encounter_id: None,
            bound_context: None,
            active_facets: Vec::new(),
            attachments: Vec::new(),
            embedding: None,
            idempotency_key: None,
            content_hash: None,
            mention_count: 1,
            resolved_context: None,
        };
        self.store.insert_encounter(&parent_enc, &[])?;

        let mut child_ids: Vec<String> = Vec::new();
        let mut previous: Option<String> = None;
        for chunk in &chunks {
            let child = TurnInput {
                text: chunk.text.clone(),
                role: doc.role.clone(),
                speaker: doc.speaker.clone(),
                session_id: doc.session_id.clone(),
                namespace: ns.clone(),
                at: Some(now.clone()),
                shelf_hint: doc.shelf_hint.clone(),
                perspective: Some(perspective),
                causal_parent_id: Some(parent_id.clone()),
                attachments: doc
                    .source_uri
                    .as_deref()
                    .map(|uri| {
                        vec![crate::model::AttachmentRef {
                            uri: uri.to_string(),
                            kind: "document".to_string(),
                            summary: chunk.heading.clone().unwrap_or_default(),
                        }]
                    })
                    .unwrap_or_default(),
                embedding: None,
                idempotency_key: None,
                auto_chunk: Some(false),
                secret_policy: Some(SecretPolicy::Allow),
                dedup_mode: Some(DedupMode::Off),
            };
            let (report, _) = self.ingest_internal(child, false)?;
            if !report.encounter_id.is_empty() {
                if let Some(ref prev) = previous {
                    self.store.record_causal_link(
                        &report.encounter_id,
                        prev,
                        CausalRelation::Follows,
                        &now,
                    )?;
                }
                previous = Some(report.encounter_id.clone());
                child_ids.push(report.encounter_id);
            }
        }

        let chunks_created = child_ids.len();
        if chunks_created > 0 {
            self.store
                .increment_ingress_metric("chunks_created", chunks_created as i64)?;
        }

        Ok(IngestReport {
            encounter_id: parent_id,
            tier: MemoryTier::Standard,
            kind: MemoryKind::Fact,
            salience: 0.6,
            shelves: Vec::new(),
            used_jev: false,
            superseded_ids: Vec::new(),
            proposal_resolution: None,
            bound_context: None,
            facets_created: 0,
            elapsed_ms: 0.0,
            action: IngestAction::Chunked,
            dedup_of: None,
            mention_count: 1,
            redacted_secrets: labels,
            coref_resolutions: Vec::new(),
            resolved_context: None,
            chunks_created,
            child_encounter_ids: child_ids,
        })
    }

    /// Ingest a conversation, optionally parsing a raw transcript first.
    pub fn ingest_conversation(
        &self,
        conv: ConversationInput,
    ) -> Result<ConversationIngestReport> {
        let started = Instant::now();
        let ns = if conv.namespace.trim().is_empty() {
            "default".to_string()
        } else {
            conv.namespace.trim().to_string()
        };
        let conv_session = if conv.session_id.trim().is_empty() {
            "default".to_string()
        } else {
            conv.session_id.trim().to_string()
        };

        let turns: Vec<TurnInput> = if !conv.turns.is_empty() {
            conv.turns
        } else if let Some(ref raw) = conv.transcript {
            crate::chunker::parse_raw_transcript(raw)
                .into_iter()
                .map(|t| TurnInput {
                    text: t.text,
                    role: t.role,
                    speaker: t.speaker,
                    namespace: ns.clone(),
                    session_id: conv_session.clone(),
                    at: conv.at.clone(),
                    secret_policy: conv.secret_policy,
                    dedup_mode: conv.dedup_mode,
                    auto_chunk: conv.auto_chunk,
                    ..Default::default()
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut reports = Vec::with_capacity(turns.len());
        let mut created = 0usize;
        let mut reinforced = 0usize;
        let mut idempotent_replays = 0usize;
        let mut noise_skipped = 0usize;
        let mut blocked = 0usize;
        let mut secrets_redacted = 0usize;
        let mut corefs_resolved = 0usize;
        let mut superseded_count = 0usize;
        let mut chunks_created = 0usize;

        for mut t in turns {
            let turn_ns = t.namespace.trim();
            if turn_ns.is_empty() || (turn_ns == "default" && ns != "default") {
                t.namespace = ns.clone();
            }
            if t.session_id.trim().is_empty() || t.session_id == "default" {
                t.session_id = conv_session.clone();
            }
            if t.at.is_none() {
                t.at = conv.at.clone();
            }
            if t.secret_policy.is_none() {
                t.secret_policy = conv.secret_policy;
            }
            if t.dedup_mode.is_none() {
                t.dedup_mode = conv.dedup_mode;
            }
            if t.auto_chunk.is_none() {
                t.auto_chunk = conv.auto_chunk;
            }
            let report = self.ingest(t)?;
            match report.action {
                IngestAction::Created | IngestAction::Chunked => created += 1,
                IngestAction::Reinforced => reinforced += 1,
                IngestAction::IdempotentReplay => idempotent_replays += 1,
                IngestAction::NoiseSkipped => noise_skipped += 1,
                IngestAction::Blocked => blocked += 1,
            }
            secrets_redacted += report.redacted_secrets.len();
            corefs_resolved += report.coref_resolutions.len();
            superseded_count += report.superseded_ids.len();
            chunks_created += report.chunks_created;
            reports.push(report);
        }

        let consolidation = if conv.consolidate {
            Some(self.consolidate(Some(&ns))?)
        } else {
            None
        };

        Ok(ConversationIngestReport {
            turns_processed: reports.len(),
            created,
            reinforced,
            idempotent_replays,
            noise_skipped,
            blocked,
            secrets_redacted,
            corefs_resolved,
            superseded_count,
            chunks_created,
            consolidation,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            reports,
        })
    }

    fn build_recall_result(
        &self,
        query: &str,
        path: RecallPath,
        routed_shelves: Vec<String>,
        cards: Vec<RecallCard>,
        used_jev: bool,
        jev_calls: usize,
        started: Instant,
        opts: &RecallOptions,
        limit: usize,
    ) -> Result<RecallResult> {
        let now_epoch = opts
            .at
            .as_deref()
            .map(parse_epoch_secs)
            .unwrap_or_else(|| Utc::now().timestamp());
        let immediate = if let Some(win) = opts.immediate_window_secs.filter(|&w| w > 0) {
            self.store.immediate_recall(
                Some(query),
                opts.namespace.as_deref(),
                now_epoch,
                win,
                limit.min(6),
            )?
        } else {
            Vec::new()
        };
        let emergent_self = if opts.include_self {
            self.store
                .emergent_self_cards(Some(query), opts.namespace.as_deref(), 4)?
        } else {
            Vec::new()
        };
        let target_ns = opts
            .namespace
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        let cfg = self.store.get_persona(target_ns)?;
        let state = self.store.get_persona_state(target_ns, &cfg)?;
        let proactive_alerts = self.store.evaluate_proactive(
            query,
            opts.namespace.as_deref(),
            now_epoch,
            state.effective_traits.proactivity,
            limit.clamp(1, 5),
        );
        Ok(RecallResult {
            query: query.to_string(),
            path,
            routed_shelves,
            cards,
            immediate,
            emergent_self,
            proactive_alerts,
            used_jev,
            jev_calls,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Recall memories with the optimal **Code vs. Jev** balance:
    /// - Direct addresses (`vault:...`, `shelf:...`, `id:...`): **< 0.2ms, $0**
    /// - Exact identifiers, typos, or unambiguous 7-channel RAM Cortex matches: **< 0.25ms, $0**
    /// - Semantic / vague / zero-lexical-overlap cues:
    ///   **1-Call Speculative Living-Catalog + Local-Candidate Jev Verification** (`JevSpeculativeOnePass`),
    ///   escalating to Stage 2 precision rerank (`JevHierarchical`) ONLY when Jev identifies an uninspected shelf!
    pub fn recall(&self, query: &str, opts: RecallOptions) -> Result<RecallResult> {
        let started = Instant::now();
        let now = Utc::now().to_rfc3339();
        let limit = opts.limit.clamp(1, 32);
        let ns_opt = opts.namespace.as_deref();

        // Resolve a dense query vector: explicit caller embedding wins, otherwise embed locally
        // only when the index actually contains dense vectors.
        let query_vec: Option<Vec<f32>> = if let Some(ref v) = opts.query_embedding {
            Some(v.clone())
        } else if let Some(ref emb) = self.embedder {
            if self.store.embedding_count() > 0 {
                emb.embed_one(query).ok()
            } else {
                None
            }
        } else {
            None
        };

        // Path 1: Direct Address (< 0.2ms, $0)
        if let Some(addr) = parse_direct_address(query) {
            let (cards, routed) = match addr {
                DirectAddress::EncounterId(id) => {
                    (self.store.get_by_id(&id)?.into_iter().collect(), vec![])
                }
                DirectAddress::ShelfPath(path) => (
                    self.store.list_by_scope_ns(
                        ns_opt,
                        &path,
                        opts.include_historical,
                        opts.include_passing,
                        opts.at.as_deref(),
                        limit,
                    )?,
                    vec![path],
                ),
                DirectAddress::VaultSlug(slug) => (
                    self.store.list_by_scope_ns(
                        ns_opt,
                        &slug,
                        opts.include_historical,
                        opts.include_passing,
                        opts.at.as_deref(),
                        limit,
                    )?,
                    vec![slug],
                ),
            };
            let ids: Vec<String> = cards.iter().map(|c| c.id.clone()).collect();
            let _ = self.store.record_access(&ids, &now);
            return self.build_recall_result(
                query,
                RecallPath::DirectAddress,
                routed,
                cards,
                false,
                0,
                started,
                &opts,
                limit,
            );
        }

        // Path 2: 7-Channel Pure-RAM Cortex Hybrid Search (< 0.25ms, $0)
        let local_hits = self.store.hybrid_local_search_ns_with_embedding(
            query,
            ns_opt,
            opts.scope_path.as_deref(),
            opts.include_historical,
            opts.include_passing,
            opts.at.as_deref(),
            query_vec.as_deref(),
            limit.max(12),
        )?;

        let identifiers = extract_identifiers(query);
        let query_terms = extract_terms(query);

        // Decide whether pure Rust Cortex is already decisively confident (zero Jev cost!)
        let exact_id_hit = !identifiers.is_empty()
            && local_hits
                .first()
                .map(|(_, c)| c.entity_hits > 0)
                .unwrap_or(false);
        let strong_unambiguous_local = if let Some((_, top)) = local_hits.first() {
            let second_score = local_hits
                .get(1)
                .map(|(_, c)| c.fused_score)
                .unwrap_or(0.0);
            let clear_margin = top.fused_score > second_score * 1.25 || local_hits.len() == 1;
            let strong_signal = (top.fts_rank == Some(1)
                && (top.entity_hits > 0 || query_terms.len() <= 2))
                || (top.trigram_hits >= 3 && query_terms.len() <= 3);
            strong_signal && clear_margin
        } else {
            false
        };

        if (!opts.force_jev && (exact_id_hit || strong_unambiguous_local)) || self.jev.is_none() {
            let mut cards = Vec::new();
            for (seq, cand) in local_hits.into_iter().take(limit) {
                cards.push(self.store.materialize_card_with_mode(
                    seq,
                    cand.fused_score,
                    opts.include_historical,
                )?);
            }
            let ids: Vec<String> = cards.iter().map(|c| c.id.clone()).collect();
            let _ = self.store.record_access(&ids, &now);
            return self.build_recall_result(
                query,
                RecallPath::FastLocal,
                vec![],
                cards,
                false,
                0,
                started,
                &opts,
                limit,
            );
        }

        // Path 3: 1-Call Speculative Living-Catalog + Local-Candidate Jev Recall!
        let mut jev_calls = 0;
        let mut routed_shelves: Vec<String> = Vec::new();
        let mut local_cards: Vec<RecallCard> = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();

        for (seq, cand) in local_hits.iter().take(6) {
            let card = self.store.materialize_card_with_mode(
                *seq,
                cand.fused_score,
                opts.include_historical,
            )?;
            if seen_ids.insert(card.id.clone()) {
                local_cards.push(card);
            }
        }

        let populated = self.store.living_catalog_ns(ns_opt, true)?;
        let scoped_catalog: Vec<_> = if let Some(scope) = &opts.scope_path {
            populated
                .into_iter()
                .filter(|s| s.path == *scope || s.vault_slug == *scope)
                .collect()
        } else {
            populated
        };

        let mut candidate_cards = local_cards.clone();
        let mut one_pass_scores: HashMap<String, f64> = HashMap::new();
        let mut need_stage2 = false;

        if !scoped_catalog.is_empty() || !local_cards.is_empty() {
            let catalog_state: Vec<Value> = scoped_catalog
                .iter()
                .map(|s| {
                    json!({
                        "shelf": s.path,
                        "about": s.description,
                        "count": s.item_count,
                        "top_entities": s.top_entities,
                        "latest": s.latest_hint,
                    })
                })
                .collect();

            let local_state: Vec<Value> = local_cards
                .iter()
                .enumerate()
                .map(|(j, c)| {
                    json!({
                        "slot": format!("c{j}"),
                        "shelf": c.shelves.first(),
                        "recorded_at": c.recorded_at,
                        "speaker": c.speaker,
                        "text": c.text.chars().take(260).collect::<String>(),
                    })
                })
                .collect();

            let state = json!({
                "query": query,
                "library_catalog": catalog_state,
                "top_local_candidates": local_state,
            });

            let mut questions = HashMap::new();
            for (i, s) in scoped_catalog.iter().enumerate() {
                questions.insert(
                    format!("s{i}"),
                    Question::noul(format!(
                        "Could library shelf `{}` ({}) contain a memory that helps answer `query`?",
                        s.path, s.description
                    )),
                );
            }
            for (j, c) in local_cards.iter().enumerate() {
                let date_tag: String = c.recorded_at.chars().take(10).collect();
                questions.insert(
                    format!("c{j}"),
                    Question::noul(format!(
                        "Does local candidate `c{j}` ([{date_tag}] \"{}\") directly help answer or inform `query`?",
                        c.text.chars().take(200).collect::<String>()
                    )),
                );
            }

            if let Ok(Some(resp)) = self.ask_jev(&state, &questions) {
                jev_calls += 1;

                // Score local candidates from the speculative pass
                let mut best_local_p = 0.0_f64;
                for (j, c) in local_cards.iter().enumerate() {
                    let p = resp.noul(&format!("c{j}")).unwrap_or(0.0);
                    if p > best_local_p {
                        best_local_p = p;
                    }
                    one_pass_scores.insert(c.id.clone(), p);
                }

                // Rank shelves from the Living Catalog
                let mut shelf_scores: Vec<(String, f64)> = scoped_catalog
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| resp.noul(&format!("s{i}")).map(|p| (s.path.clone(), p)))
                    .collect();
                shelf_scores.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });

                let mut added_from_shelves = 0usize;
                let mut high_prob_uninspected_shelf = false;
                for (path, prob) in shelf_scores.into_iter().take(3) {
                    if prob >= 0.40 || routed_shelves.is_empty() {
                        routed_shelves.push(path.clone());
                        let mut new_in_this_shelf = 0usize;

                        // Within-shelf Cortex+PPR retrieval (finds multi-month hits across large shelves)
                        let cortex_shelf_hits = self.store.hybrid_local_search_ns_with_embedding(
                            query,
                            ns_opt,
                            Some(&path),
                            opts.include_historical,
                            opts.include_passing,
                            opts.at.as_deref(),
                            query_vec.as_deref(),
                            4,
                        )?;
                        for (seq, cand) in cortex_shelf_hits {
                            let card = self.store.materialize_card_with_mode(
                                seq,
                                cand.fused_score,
                                opts.include_historical,
                            )?;
                            if seen_ids.insert(card.id.clone()) {
                                candidate_cards.push(card);
                                added_from_shelves += 1;
                                new_in_this_shelf += 1;
                            }
                        }

                        // Plus up to 4 newest/salient active cards on the shelf for zero-overlap recall
                        let shelf_cards = self.store.list_by_scope_ns(
                            ns_opt,
                            &path,
                            opts.include_historical,
                            opts.include_passing,
                            opts.at.as_deref(),
                            4,
                        )?;
                        for card in shelf_cards {
                            if seen_ids.insert(card.id.clone()) {
                                candidate_cards.push(card);
                                added_from_shelves += 1;
                                new_in_this_shelf += 1;
                            }
                        }
                        if new_in_this_shelf > 0 && prob >= 0.55 {
                            high_prob_uninspected_shelf = true;
                        }
                    }
                }

                // Enrich candidates with immediate intra-session Q&A neighbors of top 2 local seeds
                for lc in local_cards.iter().take(2) {
                    if let Ok(nbrs) = self.store.adjacent_session_cards(
                        &lc.id,
                        ns_opt,
                        opts.include_historical,
                        opts.include_passing,
                        opts.at.as_deref(),
                    ) {
                        for card in nbrs {
                            if seen_ids.insert(card.id.clone()) {
                                candidate_cards.push(card);
                                added_from_shelves += 1;
                            }
                        }
                    }
                }

                // Speculative One-Pass short-circuit:
                // If local candidates already yielded strong hit(s) (>= 0.78) AND no uninspected shelf
                // scored high (>= 0.55) -> DONE IN ONE JEV CALL!
                let one_pass_winner_count = local_cards
                    .iter()
                    .filter(|c| *one_pass_scores.get(&c.id).unwrap_or(&0.0) >= 0.40)
                    .count();
                if best_local_p >= 0.78
                    && !high_prob_uninspected_shelf
                    && one_pass_winner_count >= limit.min(2)
                {
                    let mut winners: Vec<RecallCard> = local_cards
                        .into_iter()
                        .filter_map(|mut c| {
                            let p = *one_pass_scores.get(&c.id).unwrap_or(&0.0);
                            c.score = p;
                            if p >= 0.40 { Some(c) } else { None }
                        })
                        .collect();
                    winners.sort_by(|a, b| {
                        b.score
                            .partial_cmp(&a.score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    winners.truncate(limit);
                    let ids: Vec<String> = winners.iter().map(|c| c.id.clone()).collect();
                    let _ = self.store.record_access(&ids, &now);
                    return self.build_recall_result(
                        query,
                        RecallPath::JevSpeculativeOnePass,
                        routed_shelves,
                        winners,
                        true,
                        jev_calls,
                        started,
                        &opts,
                        limit,
                    );
                }

                need_stage2 = added_from_shelves > 0 || one_pass_scores.is_empty();
            }
        }

        // Stage 2: Precision Rerank over newly fetched shelf candidates (+ local candidates)
        candidate_cards.truncate(20);
        let mut final_cards = candidate_cards;
        let mut used_rerank = false;

        if need_stage2 && !final_cards.is_empty() {
            let state = json!({
                "query": query,
                "candidates": final_cards.iter().enumerate().map(|(i, c)| json!({
                    "slot": format!("c{i}"),
                    "shelf": c.shelves.first(),
                    "recorded_at": c.recorded_at,
                    "speaker": c.speaker,
                    "text": c.text.chars().take(280).collect::<String>(),
                })).collect::<Vec<_>>(),
            });
            let mut questions = HashMap::new();
            for (i, c) in final_cards.iter().enumerate() {
                let date_tag: String = c.recorded_at.chars().take(10).collect();
                questions.insert(
                    format!("c{i}"),
                    Question::noul(format!(
                        "Does candidate memory `c{i}` ([{date_tag}] \"{}\") directly help answer or inform `query`?",
                        c.text.chars().take(200).collect::<String>()
                    )),
                );
            }

            if let Ok(Some(resp)) = self.ask_jev(&state, &questions) {
                jev_calls += 1;
                used_rerank = true;
                let mut scored_cards: Vec<(f64, RecallCard)> = final_cards
                    .into_iter()
                    .enumerate()
                    .map(|(i, mut c)| {
                        let p = resp.noul(&format!("c{i}")).unwrap_or(0.0);
                        c.score = p;
                        (p, c)
                    })
                    .collect();
                scored_cards.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut reranked: Vec<RecallCard> = scored_cards
                    .iter()
                    .filter(|(p, _)| *p >= 0.35)
                    .map(|(_, c)| c.clone())
                    .collect();
                if reranked.len() < limit {
                    for (p, c) in scored_cards {
                        if p < 0.35 && p >= 0.18 {
                            reranked.push(c);
                            if reranked.len() >= limit {
                                break;
                            }
                        }
                    }
                }
                reranked.truncate(limit);
                final_cards = reranked;
            } else {
                final_cards.truncate(limit);
            }
        } else if !one_pass_scores.is_empty() {
            let mut reranked: Vec<RecallCard> = final_cards
                .into_iter()
                .filter_map(|mut c| {
                    let p = *one_pass_scores.get(&c.id).unwrap_or(&0.0);
                    c.score = p;
                    if p >= 0.35 { Some(c) } else { None }
                })
                .collect();
            reranked.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            reranked.truncate(limit);
            final_cards = reranked;
        } else {
            final_cards.truncate(limit);
        }

        let ids: Vec<String> = final_cards.iter().map(|c| c.id.clone()).collect();
        let _ = self.store.record_access(&ids, &now);

        let path = if !routed_shelves.is_empty() {
            if jev_calls == 1 {
                RecallPath::JevSpeculativeOnePass
            } else {
                RecallPath::JevHierarchical
            }
        } else if used_rerank {
            RecallPath::JevReranked
        } else {
            RecallPath::FastLocal
        };

        self.build_recall_result(
            query,
            path,
            routed_shelves,
            final_cards,
            jev_calls > 0,
            jev_calls,
            started,
            &opts,
            limit,
        )
    }
}

enum AsyncJob {
    Enrich(EnrichmentRequest),
    Embed {
        encounter_id: String,
        text: String,
        model: String,
    },
    Consolidate {
        namespace: String,
    },
}

/// Non-blocking write-behind wrapper around `MemoryArch`:
/// returns `< 1 ms` from `ingest_async()` via `ingest_fast_local()` while running Jev enrichment
/// HTTP calls outside the `Mutex` on a dedicated background worker thread.
pub struct AsyncMemoryArch {
    arch: Arc<Mutex<MemoryArch>>,
    tx: Option<mpsc::Sender<AsyncJob>>,
    pending: Arc<AtomicUsize>,
    completed: Arc<AtomicUsize>,
    worker: Option<JoinHandle<()>>,
    embedder_opt: Option<Arc<dyn Embedder>>,
    ns_non_noise_counts: Mutex<HashMap<String, usize>>,
}

impl AsyncMemoryArch {
    pub fn new(arch: MemoryArch) -> Self {
        let jev_opt = arch.jev_backend();
        let embedder_opt = arch.embedder();
        let arch = Arc::new(Mutex::new(arch));
        let pending = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));

        // Always spawn the lightweight sleeping worker: it blocks on `recv()` and consumes
        // zero CPU when the queue is empty, regardless of whether Jev or an embedder is set.
        let (tx, rx) = mpsc::channel::<AsyncJob>();
        let arch_bg = Arc::clone(&arch);
        let pending_bg = Arc::clone(&pending);
        let completed_bg = Arc::clone(&completed);
        let worker_jev = jev_opt.clone();
        let worker_embedder = embedder_opt.clone();
        let worker = thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                match job {
                    AsyncJob::Enrich(req) => {
                        if let Some(ref jev) = worker_jev {
                            let _ = run_async_enrichment(&arch_bg, &**jev, req);
                        }
                    }
                    AsyncJob::Embed {
                        encounter_id,
                        text,
                        model,
                    } => {
                        if let Some(ref emb) = worker_embedder {
                            // Embedding (network/CPU) runs strictly OUTSIDE the arch Mutex.
                            if let Ok(vec) = emb.embed_one(&text) {
                                let guard = arch_bg.lock().unwrap_or_else(|e| e.into_inner());
                                let _ = guard.store().set_encounter_embedding(
                                    &encounter_id,
                                    &model,
                                    &vec,
                                );
                            }
                        }
                    }
                    AsyncJob::Consolidate { namespace } => {
                        let guard = arch_bg.lock().unwrap_or_else(|e| e.into_inner());
                        let _ = guard.consolidate(Some(&namespace));
                    }
                }
                pending_bg.fetch_sub(1, Ordering::SeqCst);
                completed_bg.fetch_add(1, Ordering::SeqCst);
            }
        });

        Self {
            arch,
            tx: Some(tx),
            pending,
            completed,
            worker: Some(worker),
            embedder_opt,
            ns_non_noise_counts: Mutex::new(HashMap::new()),
        }
    }

    pub fn ingest_async(&self, turn: TurnInput) -> Result<IngestReport> {
        // Snapshot the pieces background jobs need BEFORE `turn` is moved into ingest.
        let turn_text = turn.text.clone();
        let turn_had_no_embedding = turn.embedding.is_none();
        let ns = if turn.namespace.trim().is_empty() {
            "default".to_string()
        } else {
            turn.namespace.trim().to_string()
        };

        let (report, req_opt) = {
            let guard = self.arch.lock().unwrap_or_else(|e| e.into_inner());
            guard.ingest_fast_local_with_prep(turn)?
        };

        // Only a brand-new encounter has work left for the background workers.
        // Reinforced / replayed / blocked / noise turns must never spend a job.
        if report.action != IngestAction::Created {
            return Ok(report);
        }

        // Enqueue Jev enrichment (only when a Jev backend is configured).
        if let Some(req) = req_opt {
            self.enqueue(AsyncJob::Enrich(req));
        }

        // Enqueue background embedding for non-noise turns that arrived without one.
        if let Some(ref emb) = self.embedder_opt {
            if turn_had_no_embedding && report.tier != MemoryTier::Noise {
                let text = report
                    .bound_context
                    .as_deref()
                    .unwrap_or(&turn_text)
                    .to_string();
                self.enqueue(AsyncJob::Embed {
                    encounter_id: report.encounter_id.clone(),
                    text,
                    model: emb.model_id().to_string(),
                });
            }
        }

        // Every 24th non-noise turn per namespace triggers background sleep-consolidation.
        if report.tier != MemoryTier::Noise {
            let mut counts = self
                .ns_non_noise_counts
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let count = counts.entry(ns.clone()).or_insert(0);
            *count += 1;
            let should_consolidate = *count % 24 == 0;
            drop(counts);
            if should_consolidate {
                self.enqueue(AsyncJob::Consolidate { namespace: ns });
            }
        }

        Ok(report)
    }

    fn enqueue(&self, job: AsyncJob) {
        if let Some(ref tx) = self.tx {
            self.pending.fetch_add(1, Ordering::SeqCst);
            if tx.send(job).is_err() {
                self.pending.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }

    pub fn consolidate(&self, namespace: Option<&str>) -> Result<ConsolidationReport> {
        self.with_arch(|a| a.consolidate(namespace))
    }

    pub fn flush(&self) {
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut spins = 0u32;
        while self.pending.load(Ordering::SeqCst) > 0 && Instant::now() < deadline {
            if spins < 16 {
                thread::yield_now();
            } else {
                thread::sleep(Duration::from_millis(2));
            }
            spins = spins.saturating_add(1);
        }
    }

    pub fn with_arch<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&MemoryArch) -> R,
    {
        let guard = self.arch.lock().unwrap_or_else(|e| e.into_inner());
        f(&guard)
    }

    pub fn stats(&self) -> Result<LibraryStats> {
        let mut s = self.with_arch(|arch| arch.stats())?;
        s.pending_async_jobs = self.pending.load(Ordering::SeqCst);
        s.completed_async_jobs = self.completed.load(Ordering::SeqCst);
        Ok(s)
    }
}

impl Drop for AsyncMemoryArch {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn ask_jev_cached_unlocked(
    arch: &Arc<Mutex<MemoryArch>>,
    jev: &dyn JevBackend,
    state: &Value,
    questions: &HashMap<String, Question>,
) -> Result<JevResponse> {
    let hash = compute_request_hash(jev.model(), state, questions);
    {
        let guard = arch.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached_json) = guard.store().cache_get(&hash)? {
            if let Ok(parsed) = serde_json::from_str::<JevResponse>(&cached_json) {
                jev.record_cache_hit();
                return Ok(parsed);
            }
        }
    }
    // Network call strictly OUTSIDE any Mutex!
    let resp = jev.ask(state, questions)?;
    if let Ok(serialized) = serde_json::to_string(&resp) {
        let guard = arch.lock().unwrap_or_else(|e| e.into_inner());
        let _ = guard
            .store()
            .cache_put(&hash, jev.model(), &serialized, &Utc::now().to_rfc3339());
    }
    Ok(resp)
}

fn run_async_enrichment(
    arch: &Arc<Mutex<MemoryArch>>,
    jev: &dyn JevBackend,
    req: EnrichmentRequest,
) -> Result<()> {
    let resp = ask_jev_cached_unlocked(arch, jev, &req.state, &req.questions)?;
    let probe_opt = {
        let guard = arch.lock().unwrap_or_else(|e| e.into_inner());
        guard.apply_jev_enrichment_stage1(&req, &resp)?
    };
    if let Some(probe) = probe_opt {
        let sup_resp = ask_jev_cached_unlocked(arch, jev, &probe.state, &probe.questions)?;
        let guard = arch.lock().unwrap_or_else(|e| e.into_inner());
        let _ = guard.apply_jev_superseding(&probe, &sup_resp)?;
    }
    Ok(())
}

fn build_ingest_jev_prompt(
    turn: &TurnInput,
    ns: &str,
    perspective: MemoryPerspective,
    now: &str,
    resolving_open_frame: Option<&OpenFrame>,
    recent_turns: &[(String, String, String)],
    all_shelves: &[(String, String)],
) -> (Value, HashMap<String, Question>) {
    let mut shelf_criteria: HashMap<String, String> = HashMap::new();
    for (path, desc) in all_shelves {
        shelf_criteria.insert(path.clone(), desc.clone());
    }

    let mut kind_criteria = HashMap::new();
    kind_criteria.insert(
        "preference".into(),
        "A like, dislike, taste, or enduring personal preference.".into(),
    );
    kind_criteria.insert(
        "fact".into(),
        "A concrete fact, detail, identifier, location, or attribute.".into(),
    );
    kind_criteria.insert(
        "episode".into(),
        "Something that happened, an experience, declined offer, or encounter.".into(),
    );
    kind_criteria.insert(
        "commitment".into(),
        "A confirmed booking, reservation, plan, wish, promise, reminder, trip, or deadline.".into(),
    );
    kind_criteria.insert(
        "relationship".into(),
        "Information about a person, pet, or social connection.".into(),
    );
    kind_criteria.insert(
        "rule".into(),
        "A standing instruction, workflow rule, or constraint.".into(),
    );
    kind_criteria.insert(
        "passing_detail".into(),
        "A small side remark, mood, or passing mention.".into(),
    );

    let state = json!({
        "message": {
            "role": turn.role,
            "speaker": turn.speaker,
            "perspective": perspective.as_str(),
            "namespace": ns,
            "text": turn.text,
            "recorded_at": now,
        },
        "open_proposal": resolving_open_frame.map(|f| json!({
            "role": f.role,
            "speaker": f.speaker,
            "text": f.text,
        })),
        "recent_context": recent_turns.iter().map(|(r, s, t)| json!({
            "role": r, "speaker": s, "text": t.chars().take(180).collect::<String>()
        })).collect::<Vec<_>>(),
    });

    let mut questions = HashMap::new();
    let worthiness_prompt = if perspective.is_self_perspective() {
        format!(
            "Evaluate this internal self-perspective memory (`perspective={}`). Agent thoughts, formed opinions, and shared bond reflections are valuable autobiographical memories; score at least 1-3 unless completely empty.",
            perspective.as_str()
        )
    } else if resolving_open_frame.is_some() {
        "Evaluate `message.text` as a direct response to `open_proposal` (and `recent_context`). If a short reply like 'ok', 'yes', 'no', or 'make it 9pm' confirms, declines, or modifies an action/booking/plan in `open_proposal`, score it 2 or 3 because that resolution is critical to remember.".to_string()
    } else {
        "Considering `message.text` in light of `recent_context`, how worth remembering is this message for future personal-assistant conversations? Small specific details or mood remarks like 'I'm bored' tied to meaningful work/life context in `recent_context` should score >= 1, whereas empty standalone 'I'm bored' with no meaningful context scores 0.".to_string()
    };
    questions.insert(
        "worthiness".into(),
        Question::score(
            worthiness_prompt,
            vec![
                "0: Pure conversational filler or empty acknowledgement with zero future recall value (e.g. 'ok', 'haha', or empty standalone 'I'm bored' with no meaningful context or open proposal).".into(),
                "1: Passing detail, side remark, or mood remark (such as 'I'm bored') tied to meaningful work/life context in recent_context that might be useful if asked about later.".into(),
                "2: Clear useful fact, event, project detail, person detail, declined offer, agent reflection, or concrete plan.".into(),
                "3: High-value core memory: enduring preference, allergy/constraint, identity fact, formed agent opinion/bond, standing rule, or confirmed booking/commitment.".into(),
            ],
        ),
    );
    let shelf_prompt = if perspective.is_self_perspective() {
        format!(
            "Which library shelf best fits this `{}` self-perspective memory? File agent thoughts onto `self/thoughts`, formed opinions onto `self/opinions`, shared bond dynamics onto `self/bond`, or emergent identity onto `self/identity`, and you may also assign weight >= 0.22 to a secondary topic shelf (e.g. `work/decisions` + `self/opinions`).",
            perspective.as_str()
        )
    } else if resolving_open_frame.is_some() {
        "Which library shelf best fits the combined meaning of `open_proposal` resolved by `message.text`?".to_string()
    } else {
        "Which library shelf best fits `message.text`?".to_string()
    };
    questions.insert(
        "shelf".into(),
        Question::choice(shelf_prompt, shelf_criteria),
    );
    questions.insert(
        "kind".into(),
        Question::choice("What kind of memory is this?", kind_criteria),
    );
    questions.insert(
        "updates_prior".into(),
        Question::noul(
            "Does `message.text` explicitly or implicitly update, replace, change, move away from, cancel, complete, or contradict a previously held preference, location, fact, opinion, or plan (e.g., moving to a new city, changing diet, switching tools, or revising a schedule)?",
        ),
    );

    if resolving_open_frame.is_some() {
        let mut res_criteria = HashMap::new();
        res_criteria.insert(
            "confirmed".into(),
            "The message accepts, agrees to, or confirms the offer/booking/plan in `open_proposal` (e.g. 'ok', 'yes', 'sure', 'sounds good').".into(),
        );
        res_criteria.insert(
            "declined".into(),
            "The message rejects, declines, or says no to the offer/action in `open_proposal` (e.g. 'no', 'nope', 'don't cancel it').".into(),
        );
        res_criteria.insert(
            "modified".into(),
            "The message accepts or responds to `open_proposal` with a modification (e.g. different time/place/condition).".into(),
        );
        res_criteria.insert(
            "unrelated".into(),
            "The message ignores `open_proposal` and changes topic or is unrelated filler.".into(),
        );
        questions.insert(
            "proposal_resolution".into(),
            Question::choice(
                "How does `message.text` resolve the pending `open_proposal`?",
                res_criteria,
            ),
        );
    }

    (state, questions)
}

#[allow(clippy::too_many_arguments)]
fn finalize_tier_and_shelves(
    store: &MemoryStore,
    perspective: MemoryPerspective,
    shelf_hint: Option<&str>,
    effective_text: &str,
    all_shelves: &[(String, String)],
    tier: &mut MemoryTier,
    salience: &mut f64,
    shelf_assignments: &mut Vec<(String, f64)>,
) -> Result<()> {
    if perspective.is_self_perspective() && *tier == MemoryTier::Noise {
        *tier = MemoryTier::Standard;
        *salience = salience.max(0.65);
    }

    if perspective.is_self_perspective() && shelf_hint.is_none() && !shelf_assignments.is_empty() {
        let expected_self_shelf = match perspective {
            MemoryPerspective::AgentOpinion => Some("self/opinions"),
            MemoryPerspective::AgentThought => Some("self/thoughts"),
            MemoryPerspective::SharedBond => Some("self/bond"),
            _ => None,
        };
        if let Some(ss) = expected_self_shelf {
            let already_has_self = shelf_assignments.iter().any(|(p, _)| p.starts_with("self/"));
            if !already_has_self && all_shelves.iter().any(|(p, _)| p == ss) {
                shelf_assignments.push((ss.to_string(), 0.50));
            }
        }
    }

    if let Some(hint) = shelf_hint {
        let norm = hint.trim().to_lowercase();
        if store.shelf_exists(&norm)? {
            shelf_assignments.retain(|(p, _)| p != &norm);
            shelf_assignments.insert(0, (norm, 1.0));
            if *tier == MemoryTier::Noise {
                *tier = MemoryTier::Standard;
                *salience = 0.65;
            }
        }
    }

    if shelf_assignments.is_empty() && *tier != MemoryTier::Noise {
        if perspective.is_self_perspective() {
            let self_shelf = match perspective {
                MemoryPerspective::AgentOpinion => "self/opinions",
                MemoryPerspective::AgentThought => "self/thoughts",
                MemoryPerspective::SharedBond => "self/bond",
                _ => "self/identity",
            };
            if all_shelves.iter().any(|(p, _)| p == self_shelf) {
                shelf_assignments.push((self_shelf.to_string(), 0.85));
            }
            let topic_shelf = deterministic_shelf(effective_text, all_shelves);
            if topic_shelf != "episodes/passing" && topic_shelf != self_shelf {
                shelf_assignments.push((topic_shelf, 0.55));
            }
            if shelf_assignments.is_empty() {
                shelf_assignments.push((self_shelf.to_string(), 0.7));
            }
        } else {
            let fallback_shelf = deterministic_shelf(effective_text, all_shelves);
            shelf_assignments.push((fallback_shelf, 0.7));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_proposal_binding(
    res: ProposalResolution,
    frame: &OpenFrame,
    reply_text: &str,
    parent_encounter_id: &mut Option<String>,
    bound_context: &mut Option<String>,
    tier: &mut MemoryTier,
    kind: &mut MemoryKind,
    salience: &mut f64,
) {
    match res {
        ProposalResolution::Confirmed => {
            *parent_encounter_id = Some(frame.proposal_encounter_id.clone());
            *bound_context = Some(format!(
                "Confirmed (\"{}\") -> {}",
                reply_text.trim(),
                frame.text.trim()
            ));
            if *tier == MemoryTier::Noise || *tier == MemoryTier::Passing {
                *tier = MemoryTier::Core;
            }
            *kind = MemoryKind::Commitment;
            if *salience < 0.85 {
                *salience = 0.90;
            }
        }
        ProposalResolution::Declined => {
            *parent_encounter_id = Some(frame.proposal_encounter_id.clone());
            *bound_context = Some(format!(
                "Declined (\"{}\") -> {}",
                reply_text.trim(),
                frame.text.trim()
            ));
            if *tier == MemoryTier::Noise || *tier == MemoryTier::Passing {
                *tier = MemoryTier::Standard;
            }
            *kind = MemoryKind::Episode;
            if *salience < 0.70 {
                *salience = 0.78;
            }
        }
        ProposalResolution::Modified => {
            *parent_encounter_id = Some(frame.proposal_encounter_id.clone());
            *bound_context = Some(format!(
                "Modified (\"{}\") in response to: {}",
                reply_text.trim(),
                frame.text.trim()
            ));
            if *tier == MemoryTier::Noise || *tier == MemoryTier::Passing {
                *tier = MemoryTier::Core;
            }
            *kind = MemoryKind::Commitment;
            if *salience < 0.82 {
                *salience = 0.88;
            }
        }
        ProposalResolution::Unrelated => {}
    }
}

/// Fast offline fallback shelf router (keyword overlap against shelf descriptions).
fn deterministic_shelf(text: &str, shelves: &[(String, String)]) -> String {
    let lower = text.to_lowercase();
    let rules: &[(&[&str], &str)] = &[
        (
            &[
                "book a table",
                "reservation",
                "appointment",
                "dentist",
                "remind",
                "deadline",
                "tomorrow",
                "meeting",
                "schedule",
                "todo",
                "confirmed",
                "declined",
            ],
            "plans/tasks",
        ),
        (
            &[
                "pizza",
                "ramen",
                "coffee",
                "espresso",
                "food",
                "eat",
                "dinner",
                "lunch",
                "restaurant",
                "drink",
                "tea",
                "sushi",
                "spicy",
                "vegetarian",
                "pescatarian",
                "vegan",
            ],
            "lifestyle/food",
        ),
        (
            &[
                "allergy", "allergic", "shellfish", "peanut", "doctor", "sleep", "gym", "workout",
                "medicine", "headache", "health",
            ],
            "lifestyle/health",
        ),
        (
            &["game", "music", "movie", "book", "dune", "guitar", "hobby", "chess", "anime"],
            "lifestyle/hobbies",
        ),
        (
            &["mom", "dad", "sister", "brother", "wife", "husband", "partner", "family"],
            "people/family",
        ),
        (&["friend", "hangout", "buddy"], "people/friends"),
        (
            &["boss", "coworker", "colleague", "teammate", "client", "manager", "team"],
            "people/colleagues",
        ),
        (
            &[
                "rust", "python", "repo", "github", "project", "code", "deploy", "server", "api",
                "bug", "sql", "postgres", "ticket",
            ],
            "work/projects",
        ),
        (
            &["flight", "trip", "travel", "hotel", "kyoto", "tokyo", "paris", "vacation"],
            "plans/trips",
        ),
        (
            &["bought", "order", "price", "budget", "subscription", "paid", "keyboard", "$"],
            "finance/purchases",
        ),
        (
            &["always", "never", "prefer", "hate", "love", "favorite"],
            "identity/preferences",
        ),
    ];
    for (keywords, path) in rules {
        let matched = keywords.iter().any(|k| {
            if k.contains(' ') || k == &"$" {
                lower.contains(k)
            } else {
                lower
                    .split(|c: char| !c.is_alphanumeric() && c != '\'')
                    .any(|tok| tok == *k)
            }
        });
        if matched {
            if shelves.iter().any(|(p, _)| p == *path) {
                return (*path).to_string();
            }
        }
    }
    "episodes/passing".to_string()
}

fn deterministic_tier(text: &str) -> MemoryTier {
    let lower = text.to_lowercase();
    if [
        "allergic",
        "allergy",
        "always",
        "never",
        "my name is",
        "i love",
        "i hate",
        "favorite",
        "prefer",
        "confirmed",
    ]
    .iter()
    .any(|k| lower.contains(k))
    {
        MemoryTier::Core
    } else if text.split_whitespace().count() >= 6 {
        MemoryTier::Standard
    } else {
        MemoryTier::Passing
    }
}
