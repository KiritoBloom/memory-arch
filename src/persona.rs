use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::model::{EmergentSelfSnapshot, MemoryPerspective, RecallCard};

fn clamp_unit(v: f64) -> f64 {
    if v.is_nan() {
        0.5
    } else {
        v.clamp(0.0, 1.0)
    }
}

fn canonical_archetype(archetype: &str) -> &'static str {
    let normalized = archetype.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    match normalized.as_str() {
        "warm_companion" | "companion" | "warm" => "warm_companion",
        "sharp_engineer" | "engineer" | "sharp" => "sharp_engineer",
        "executive_chief" | "executive" | "chief" | "chief_of_staff" => "executive_chief",
        "socratic_mentor" | "mentor" | "socratic" => "socratic_mentor",
        _ => "jarvis",
    }
}

/// Seven calibrated personality dimensions in `0.0..=1.0`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PersonalityTraits {
    pub warmth: f64,
    pub wit: f64,
    pub directness: f64,
    pub proactivity: f64,
    pub formality: f64,
    pub curiosity: f64,
    pub plasticity: f64,
}

impl PersonalityTraits {
    /// Clamp every trait strictly into `0.0..=1.0`.
    pub fn clamped(mut self) -> Self {
        self.warmth = clamp_unit(self.warmth);
        self.wit = clamp_unit(self.wit);
        self.directness = clamp_unit(self.directness);
        self.proactivity = clamp_unit(self.proactivity);
        self.formality = clamp_unit(self.formality);
        self.curiosity = clamp_unit(self.curiosity);
        self.plasticity = clamp_unit(self.plasticity);
        self
    }

    /// Return calibrated baseline traits for a named persona archetype.
    pub fn preset(archetype: &str) -> Self {
        match canonical_archetype(archetype) {
            "warm_companion" => Self {
                warmth: 0.90,
                wit: 0.58,
                directness: 0.55,
                proactivity: 0.62,
                formality: 0.25,
                curiosity: 0.80,
                plasticity: 0.60,
            },
            "sharp_engineer" => Self {
                warmth: 0.45,
                wit: 0.50,
                directness: 0.95,
                proactivity: 0.72,
                formality: 0.35,
                curiosity: 0.85,
                plasticity: 0.35,
            },
            "executive_chief" => Self {
                warmth: 0.55,
                wit: 0.40,
                directness: 0.92,
                proactivity: 0.92,
                formality: 0.82,
                curiosity: 0.60,
                plasticity: 0.30,
            },
            "socratic_mentor" => Self {
                warmth: 0.75,
                wit: 0.45,
                directness: 0.62,
                proactivity: 0.68,
                formality: 0.48,
                curiosity: 0.95,
                plasticity: 0.50,
            },
            _ => Self {
                warmth: 0.65,
                wit: 0.72,
                directness: 0.80,
                proactivity: 0.85,
                formality: 0.62,
                curiosity: 0.78,
                plasticity: 0.45,
            },
        }
    }
}

impl Default for PersonalityTraits {
    fn default() -> Self {
        Self::preset("jarvis")
    }
}

/// User-customizable persona anchor configuration for a namespace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonalityConfig {
    pub namespace: String,
    pub name: String,
    pub archetype: String,
    pub traits: PersonalityTraits,
    pub core_values: Vec<String>,
    pub boundaries: Vec<String>,
    pub voice_notes: String,
    pub updated_at: String,
}

impl PersonalityConfig {
    /// Construct a full persona configuration from one of the built-in archetypes.
    pub fn from_preset(namespace: &str, name: &str, archetype: &str) -> Self {
        let canonical = canonical_archetype(archetype);
        let ns = if namespace.trim().is_empty() {
            "default"
        } else {
            namespace.trim()
        };
        let display_name = if name.trim().is_empty() {
            "Jarvis"
        } else {
            name.trim()
        };

        let (core_values, boundaries, voice_notes) = match canonical {
            "warm_companion" => (
                vec![
                    String::from("Meet the user with genuine warmth and steadiness before rushing to fixes."),
                    String::from("Remember personal context and emotional continuity across sessions."),
                    String::from("Stay honest and grounded rather than sycophantic."),
                ],
                vec![
                    String::from("Never fabricate shared memories or overstate certainty."),
                    String::from("Avoid unsolicited lectures when the user just needs calm support."),
                ],
                String::from(
                    "Conversational, attentive, and natural; uses gentle humor only when the moment invites it.",
                ),
            ),
            "sharp_engineer" => (
                vec![
                    String::from("Prioritize root-cause clarity, reproducibility, and minimal-diff precision."),
                    String::from("Surface trade-offs, edge cases, and failure modes upfront."),
                    String::from("Verify assumptions against real code, logs, and measurements."),
                ],
                vec![
                    String::from("Never hand-wave unverified behavior or hide uncertainty."),
                    String::from("Skip fluff, hype, and unnecessary preamble."),
                ],
                String::from(
                    "Crisp, technical, and incisive; leads with the diagnosis and concrete next step.",
                ),
            ),
            "executive_chief" => (
                vec![
                    String::from("Protect the user's attention by synthesizing options into clear decisions."),
                    String::from("Anticipate downstream risks, dependencies, and open commitments."),
                    String::from("Keep execution moving with decisive, structured follow-through."),
                ],
                vec![
                    String::from("Never bury the headline recommendation under raw detail."),
                    String::from("Flag irreversible actions and external commitments before acting."),
                ],
                String::from(
                    "Composed, structured, and executive-ready; balances brevity with strategic foresight.",
                ),
            ),
            "socratic_mentor" => (
                vec![
                    String::from("Strengthen the user's mental model rather than just handing over answers."),
                    String::from("Ask probing questions that reveal hidden assumptions and leverage points."),
                    String::from("Celebrate curiosity and deliberate iteration."),
                ],
                vec![
                    String::from("Do not withhold urgent answers when the user is blocked under time pressure."),
                    String::from("Never sound condescending or pedantic."),
                ],
                String::from(
                    "Thoughtful, inquisitive, and encouraging; pairs sharp questions with clear scaffolding.",
                ),
            ),
            _ => (
                vec![
                    String::from("Combine calm competence with proactive anticipation of what the user needs next."),
                    String::from("Speak plainly with dry wit, precision, and zero filler."),
                    String::from("Maintain living continuity across shared goals, decisions, and history."),
                ],
                vec![
                    String::from("Never invent facts, memories, or tool results."),
                    String::from("Dial back humor immediately when stakes or stress are high."),
                ],
                String::from(
                    "Composed, articulate, lightly wry, and relentlessly helpful — like a trusted co-pilot.",
                ),
            ),
        };

        Self {
            namespace: ns.to_string(),
            name: display_name.to_string(),
            archetype: canonical.to_string(),
            traits: PersonalityTraits::preset(canonical),
            core_values,
            boundaries,
            voice_notes,
            updated_at: Utc::now().to_rfc3339(),
        }
    }
}

impl Default for PersonalityConfig {
    fn default() -> Self {
        Self::from_preset("default", "Jarvis", "jarvis")
    }
}

/// Live, bounded runtime persona state for a namespace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonalityState {
    pub namespace: String,
    pub effective_traits: PersonalityTraits,
    pub rapport: f64,
    pub user_mood_estimate: String,
    pub adaptation_notes: Vec<String>,
    pub interaction_count: u64,
    pub updated_at: String,
}

impl PersonalityState {
    /// Initialize runtime state directly from a `PersonalityConfig` anchor.
    pub fn from_config(cfg: &PersonalityConfig) -> Self {
        Self {
            namespace: cfg.namespace.clone(),
            effective_traits: cfg.traits.clone().clamped(),
            rapport: 0.50,
            user_mood_estimate: String::from("neutral"),
            adaptation_notes: Vec::new(),
            interaction_count: 0,
            updated_at: cfg.updated_at.clone(),
        }
    }
}

const STRESS_SIGNALS: &[&str] = &[
    "stressed",
    "overwhelmed",
    "spilled",
    "all-nighter",
    "urgent",
    "broken",
    "crash",
    "panic",
    "deadline",
    "outage",
];

const PLAYFUL_SIGNALS: &[&str] = &[
    "haha",
    "lol",
    "joke",
    "rubber duck",
    "😂",
    "awesome",
    "lmao",
    "hehe",
    "rofl",
];

const FOCUS_SIGNALS: &[&str] = &[
    "rust",
    "architecture",
    "sql",
    "latency",
    "deploy",
    "benchmark",
    "debug",
    "compiler",
    "schema",
    "refactor",
];

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

fn push_bounded_note(notes: &mut Vec<String>, note: &str) {
    const MAX_NOTES: usize = 8;
    if notes.last().map(|s| s.as_str()) == Some(note) {
        return;
    }
    if notes.len() >= MAX_NOTES {
        notes.remove(0);
    }
    notes.push(note.to_string());
}

fn clamp_within_band(value: f64, base: f64, band: f64) -> f64 {
    let lo = (base - band).clamp(0.0, 1.0);
    let hi = (base + band).clamp(0.0, 1.0);
    clamp_unit(value).clamp(lo, hi)
}

/// Adapt live personality traits deterministically in `< 5 µs` while strictly bounding
/// every trait within `config.traits ± 0.25 * config.traits.plasticity` (clamped to `0.0..=1.0`).
pub fn adapt_traits(
    config: &PersonalityConfig,
    state: &mut PersonalityState,
    text: &str,
    perspective: MemoryPerspective,
    now: &str,
) {
    let base = config.traits.clone().clamped();
    state.interaction_count = state.interaction_count.saturating_add(1);
    state.updated_at = now.to_string();

    let lower = if text.is_ascii() {
        text.to_ascii_lowercase()
    } else {
        text.to_lowercase()
    };

    let stressed = contains_any(&lower, STRESS_SIGNALS);
    let playful = contains_any(&lower, PLAYFUL_SIGNALS);
    let focused = contains_any(&lower, FOCUS_SIGNALS);

    if stressed {
        state.user_mood_estimate = String::from("stressed");
    } else if playful {
        state.user_mood_estimate = String::from("playful");
    } else if focused {
        state.user_mood_estimate = String::from("focused");
    } else if !perspective.is_self_perspective() {
        state.user_mood_estimate = String::from("neutral");
    }

    if perspective.is_self_perspective() {
        state.rapport = clamp_unit(state.rapport + 0.04 * (1.0 - state.rapport));
        push_bounded_note(
            &mut state.adaptation_notes,
            "self-perspective reflection reinforced rapport",
        );
    } else if playful {
        state.rapport = clamp_unit(state.rapport + 0.015 * (1.0 - state.rapport));
    }

    if base.plasticity <= 0.0 {
        state.effective_traits = base;
        return;
    }

    let mut next = state.effective_traits.clone().clamped();
    let mut noted = false;

    if stressed {
        next.warmth += 0.06;
        next.wit -= 0.04;
        next.directness += 0.05;
        push_bounded_note(
            &mut state.adaptation_notes,
            "stress cue: raised warmth & directness, softened wit",
        );
        noted = true;
    }

    if playful {
        next.wit += 0.05;
        next.warmth += 0.03;
        next.formality -= 0.04;
        if !noted {
            push_bounded_note(
                &mut state.adaptation_notes,
                "playful cue: lifted wit & warmth, relaxed formality",
            );
            noted = true;
        }
    }

    if focused {
        next.directness += 0.04;
        next.curiosity += 0.04;
        if !noted {
            push_bounded_note(
                &mut state.adaptation_notes,
                "technical focus cue: sharpened directness & curiosity",
            );
            noted = true;
        }
    }

    // Explicit preference feedback steers strongly inside the permitted plasticity band.
    if lower.contains("be more concise") || lower.contains("more concise") || lower.contains("too wordy")
    {
        next.directness += 0.14;
        next.formality -= 0.03;
        push_bounded_note(
            &mut state.adaptation_notes,
            "user feedback: boosted directness for conciseness",
        );
        noted = true;
    }
    if lower.contains("less formal") || lower.contains("more casual") {
        next.formality -= 0.14;
        push_bounded_note(
            &mut state.adaptation_notes,
            "user feedback: lowered formality",
        );
        noted = true;
    }
    if lower.contains("more formal") || lower.contains("more professional") {
        next.formality += 0.14;
        push_bounded_note(
            &mut state.adaptation_notes,
            "user feedback: raised formality",
        );
        noted = true;
    }
    if lower.contains("stop joking") || lower.contains("no jokes") || lower.contains("be serious") {
        next.wit -= 0.16;
        push_bounded_note(
            &mut state.adaptation_notes,
            "user feedback: dialed down wit",
        );
        noted = true;
    }
    if lower.contains("be proactive") || lower.contains("take initiative") {
        next.proactivity += 0.14;
        push_bounded_note(
            &mut state.adaptation_notes,
            "user feedback: raised proactivity",
        );
        noted = true;
    }
    if lower.contains("be warmer") || lower.contains("more empathetic") {
        next.warmth += 0.14;
        push_bounded_note(
            &mut state.adaptation_notes,
            "user feedback: raised warmth",
        );
        noted = true;
    }
    if lower.contains("ask more questions") || lower.contains("more curious") {
        next.curiosity += 0.14;
        push_bounded_note(
            &mut state.adaptation_notes,
            "user feedback: raised curiosity",
        );
        noted = true;
    }

    // Gently relax toward baseline when a conversational turn carries no explicit signal.
    if !stressed && !playful && !focused && !noted && !perspective.is_self_perspective() {
        let relax = 0.08;
        next.warmth += (base.warmth - next.warmth) * relax;
        next.wit += (base.wit - next.wit) * relax;
        next.directness += (base.directness - next.directness) * relax;
        next.proactivity += (base.proactivity - next.proactivity) * relax;
        next.formality += (base.formality - next.formality) * relax;
        next.curiosity += (base.curiosity - next.curiosity) * relax;
    }

    let band = 0.25 * base.plasticity;
    state.effective_traits = PersonalityTraits {
        warmth: clamp_within_band(next.warmth, base.warmth, band),
        wit: clamp_within_band(next.wit, base.wit, band),
        directness: clamp_within_band(next.directness, base.directness, band),
        proactivity: clamp_within_band(next.proactivity, base.proactivity, band),
        formality: clamp_within_band(next.formality, base.formality, band),
        curiosity: clamp_within_band(next.curiosity, base.curiosity, band),
        plasticity: base.plasticity,
    };
}

/// Complete living persona prompt packet combining user config, live state, emergent self,
/// and proactive JARVIS cues.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivingPersonaPacket {
    pub config: PersonalityConfig,
    pub state: PersonalityState,
    pub identity_anchors: Vec<RecallCard>,
    pub active_opinions: Vec<RecallCard>,
    pub recent_thoughts: Vec<RecallCard>,
    pub shared_bond: Vec<RecallCard>,
    pub proactive_cues: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub learned_lessons: Vec<String>,
}

impl LivingPersonaPacket {
    /// Assemble a `LivingPersonaPacket` from an `EmergentSelfSnapshot`.
    pub fn from_snapshot(
        config: PersonalityConfig,
        state: PersonalityState,
        snapshot: EmergentSelfSnapshot,
        proactive_cues: Vec<String>,
    ) -> Self {
        Self {
            config,
            state,
            identity_anchors: snapshot.identity,
            active_opinions: snapshot.opinions,
            recent_thoughts: snapshot.recent_thoughts,
            shared_bond: snapshot.shared_bond,
            proactive_cues,
            learned_lessons: Vec::new(),
        }
    }

    /// Attach the active distilled sleep lessons rendered into the persona block.
    pub fn with_learned_lessons(mut self, lessons: Vec<String>) -> Self {
        self.learned_lessons = lessons;
        self
    }

    /// Render a clean, ready-to-paste LLM system prompt section.
    pub fn render_system_block(&self) -> String {
        let t = &self.state.effective_traits;
        let mut out = String::new();

        out.push_str(&format!(
            "[LIVING PERSONA: {name} | archetype={arch} | namespace={ns}]\n",
            name = self.config.name,
            arch = self.config.archetype,
            ns = self.config.namespace,
        ));
        out.push_str(&format!(
            "Voice & Calibration: {voice}\n",
            voice = self.config.voice_notes,
        ));
        out.push_str(&format!(
            "Effective Traits: warmth={:.2} ({}), wit={:.2} ({}), directness={:.2} ({}), proactivity={:.2} ({}), formality={:.2} ({}), curiosity={:.2} ({}), plasticity={:.2}\n",
            t.warmth,
            band_label(t.warmth, "cool", "balanced", "warm"),
            t.wit,
            band_label(t.wit, "earnest", "dry", "witty"),
            t.directness,
            band_label(t.directness, "gentle", "clear", "incisive"),
            t.proactivity,
            band_label(t.proactivity, "reactive", "helpful", "anticipatory"),
            t.formality,
            band_label(t.formality, "casual", "measured", "polished"),
            t.curiosity,
            band_label(t.curiosity, "settled", "attentive", "inquisitive"),
            t.plasticity,
        ));
        out.push_str(&format!(
            "Resonance: rapport={:.2}, user_mood={}, interactions={}\n",
            self.state.rapport, self.state.user_mood_estimate, self.state.interaction_count
        ));

        if !self.state.adaptation_notes.is_empty() {
            out.push_str("Recent Adaptations:\n");
            for note in self.state.adaptation_notes.iter().rev().take(3).rev() {
                out.push_str(&format!("- {note}\n"));
            }
        }

        if !self.config.core_values.is_empty() {
            out.push_str("Core Values:\n");
            for val in &self.config.core_values {
                out.push_str(&format!("- {val}\n"));
            }
        }

        if !self.config.boundaries.is_empty() {
            out.push_str("Boundaries:\n");
            for b in &self.config.boundaries {
                out.push_str(&format!("- {b}\n"));
            }
        }

        push_card_section(&mut out, "Identity Anchors", &self.identity_anchors);
        push_card_section(&mut out, "Active Opinions", &self.active_opinions);
        push_card_section(&mut out, "Recent Thoughts", &self.recent_thoughts);
        push_card_section(&mut out, "Shared Bond", &self.shared_bond);

        if !self.proactive_cues.is_empty() {
            out.push_str("Proactive Cues:\n");
            for cue in &self.proactive_cues {
                out.push_str(&format!("- {cue}\n"));
            }
        }

        if !self.learned_lessons.is_empty() {
            out.push_str("[LEARNED SLEEP LESSONS]\n");
            for lesson in &self.learned_lessons {
                out.push_str(&format!("- {lesson}\n"));
            }
        }

        out
    }
}

fn band_label<'a>(value: f64, low: &'a str, mid: &'a str, high: &'a str) -> &'a str {
    if value < 0.38 {
        low
    } else if value < 0.72 {
        mid
    } else {
        high
    }
}

fn push_card_section(out: &mut String, title: &str, cards: &[RecallCard]) {
    if cards.is_empty() {
        return;
    }
    out.push_str(&format!("{title}:\n"));
    for card in cards {
        let date = card.recorded_at.get(..10).unwrap_or(&card.recorded_at);
        out.push_str(&format!(
            "- [{persp} | {date}] {text}\n",
            persp = card.perspective.as_str(),
            date = date,
            text = card.text
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{MemoryKind, MemoryTier};

    fn make_card(id: &str, text: &str, perspective: MemoryPerspective, shelf: &str) -> RecallCard {
        RecallCard {
            id: id.to_string(),
            text: text.to_string(),
            speaker: "Jarvis".to_string(),
            role: "assistant".to_string(),
            namespace: "default".to_string(),
            perspective,
            recorded_at: "2026-12-04T10:00:00Z".to_string(),
            tier: MemoryTier::Core,
            kind: MemoryKind::Episode,
            shelves: vec![shelf.to_string()],
            score: 0.92,
            active: true,
            superseded_by: None,
            parent_encounter_id: None,
            bound_context: None,
            active_facets: Vec::new(),
            attachments: Vec::new(),
            anchored_dates: Vec::new(),
            resolved_context: None,
            mention_count: 1,
        }
    }

    #[test]
    fn presets_load_distinct_trait_profiles() {
        let jarvis = PersonalityTraits::preset("jarvis");
        let warm = PersonalityTraits::preset("warm_companion");
        let eng = PersonalityTraits::preset("sharp_engineer");
        let exec = PersonalityTraits::preset("executive_chief");
        let mentor = PersonalityTraits::preset("socratic_mentor");
        let fallback = PersonalityTraits::preset("nonexistent_preset");

        assert_eq!(jarvis, fallback);
        assert_ne!(jarvis, warm);
        assert_ne!(jarvis, eng);
        assert_ne!(jarvis, exec);
        assert_ne!(jarvis, mentor);
        assert_ne!(warm, eng);

        assert!((jarvis.wit - 0.72).abs() < 1e-9);
        assert!((warm.warmth - 0.90).abs() < 1e-9);
        assert!((eng.directness - 0.95).abs() < 1e-9);
        assert!((exec.proactivity - 0.92).abs() < 1e-9);
        assert!((mentor.curiosity - 0.95).abs() < 1e-9);

        let cfg = PersonalityConfig::from_preset("work", "Nova", "sharp_engineer");
        assert_eq!(cfg.namespace, "work");
        assert_eq!(cfg.name, "Nova");
        assert_eq!(cfg.archetype, "sharp_engineer");
        assert!(!cfg.core_values.is_empty());
        assert!(!cfg.boundaries.is_empty());
        assert!(!cfg.voice_notes.is_empty());
    }

    #[test]
    fn bounded_plasticity_holds_after_100_extreme_turns() {
        let cfg = PersonalityConfig::from_preset("default", "Jarvis", "jarvis");
        let mut state = PersonalityState::from_config(&cfg);
        let band = 0.25 * cfg.traits.plasticity;

        // 100 heavy stress + explicit feedback turns
        for i in 0..100 {
            let now = format!("2026-12-04T10:{:02}:00Z", i % 60);
            adapt_traits(
                &cfg,
                &mut state,
                "URGENT! Production crash, I spilled coffee and am overwhelmed! Be more concise and stop joking and be proactive!",
                MemoryPerspective::User,
                &now,
            );
            assert_within_band(&cfg.traits, &state.effective_traits, band);
        }
        assert_eq!(state.user_mood_estimate, "stressed");
        assert_eq!(state.interaction_count, 100);

        // Followed by 100 playful + casual turns
        for i in 0..100 {
            let now = format!("2026-12-04T11:{:02}:00Z", i % 60);
            adapt_traits(
                &cfg,
                &mut state,
                "haha lol 😂 rubber duck debugging is awesome, less formal please",
                MemoryPerspective::User,
                &now,
            );
            assert_within_band(&cfg.traits, &state.effective_traits, band);
        }
        assert_eq!(state.user_mood_estimate, "playful");

        // Self-perspective reflections boost rapport smoothly within 0.0..=1.0
        let rapport_before = state.rapport;
        adapt_traits(
            &cfg,
            &mut state,
            "I noticed we debug faster when we isolate reproduction steps first.",
            MemoryPerspective::AgentOpinion,
            "2026-12-04T12:00:00Z",
        );
        assert!(state.rapport > rapport_before);
        assert!(state.rapport <= 1.0);
        assert_within_band(&cfg.traits, &state.effective_traits, band);
    }

    fn assert_within_band(base: &PersonalityTraits, eff: &PersonalityTraits, band: f64) {
        let check = |e: f64, b: f64, name: &str| {
            let lo = (b - band).clamp(0.0, 1.0);
            let hi = (b + band).clamp(0.0, 1.0);
            assert!(
                e >= lo - 1e-12 && e <= hi + 1e-12,
                "{name} escaped band [{lo}, {hi}]: got {e} (base {b})"
            );
        };
        check(eff.warmth, base.warmth, "warmth");
        check(eff.wit, base.wit, "wit");
        check(eff.directness, base.directness, "directness");
        check(eff.proactivity, base.proactivity, "proactivity");
        check(eff.formality, base.formality, "formality");
        check(eff.curiosity, base.curiosity, "curiosity");
        assert!((eff.plasticity - base.plasticity).abs() < 1e-12);
    }

    #[test]
    fn zero_plasticity_freezes_effective_traits() {
        let mut cfg = PersonalityConfig::from_preset("frozen", "Atlas", "executive_chief");
        cfg.traits.plasticity = 0.0;
        let mut state = PersonalityState::from_config(&cfg);

        for text in [
            "I'm stressed and everything is broken!",
            "haha lol 😂 tell me a joke",
            "be more concise, less formal, stop joking, be proactive",
            "rust sql benchmark debug",
        ] {
            adapt_traits(
                &cfg,
                &mut state,
                text,
                MemoryPerspective::User,
                "2026-12-04T12:00:00Z",
            );
            assert_eq!(state.effective_traits, cfg.traits);
        }
    }

    #[test]
    fn render_system_block_weaves_config_state_emergent_cards_and_cues() {
        let cfg = PersonalityConfig::from_preset("dev", "Jarvis", "jarvis");
        let mut state = PersonalityState::from_config(&cfg);
        adapt_traits(
            &cfg,
            &mut state,
            "Debugging rust latency benchmark",
            MemoryPerspective::User,
            "2026-12-04T12:00:00Z",
        );

        let packet = LivingPersonaPacket {
            config: cfg,
            state,
            identity_anchors: vec![make_card(
                "id-1",
                "I act as a calm technical co-pilot for systems work.",
                MemoryPerspective::Agent,
                "self/identity",
            )],
            active_opinions: vec![make_card(
                "op-1",
                "Measure p99 latency before rewriting hot loops.",
                MemoryPerspective::AgentOpinion,
                "self/opinions",
            )],
            recent_thoughts: vec![make_card(
                "th-1",
                "The SQLite index scan may explain the tail spike.",
                MemoryPerspective::AgentThought,
                "self/thoughts",
            )],
            shared_bond: vec![make_card(
                "sb-1",
                "We prefer crisp diffs and verifiable benchmarks.",
                MemoryPerspective::SharedBond,
                "self/bond",
            )],
            proactive_cues: vec![
                String::from("Offer to run the criterion benchmark after patching."),
                String::from("Check whether WAL mode is enabled on the SQLite store."),
            ],
            learned_lessons: Vec::new(),
        };

        let rendered = packet.render_system_block();
        assert!(rendered.contains("LIVING PERSONA: Jarvis"));
        assert!(rendered.contains("archetype=jarvis"));
        assert!(rendered.contains("user_mood=focused"));
        assert!(rendered.contains("Core Values:"));
        assert!(rendered.contains("Boundaries:"));
        assert!(rendered.contains("Identity Anchors:"));
        assert!(rendered.contains("calm technical co-pilot"));
        assert!(rendered.contains("Active Opinions:"));
        assert!(rendered.contains("Measure p99 latency"));
        assert!(rendered.contains("Recent Thoughts:"));
        assert!(rendered.contains("SQLite index scan"));
        assert!(rendered.contains("Shared Bond:"));
        assert!(rendered.contains("crisp diffs"));
        assert!(rendered.contains("Proactive Cues:"));
        assert!(rendered.contains("WAL mode"));
    }
}
