use std::io::{self, BufRead, Write};

use serde_json::{json, Value};

use crate::error::Result;
use crate::librarian::MemoryArch;
use crate::model::{
    AttachmentRef, ConversationInput, DocumentInput, MemoryPerspective, RecallOptions, TurnInput,
};
use crate::prospective::{new_intention, IntentionUrgency};

/// JSON Schema definitions for OpenAI / Anthropic / MCP tool-calling agents.
pub fn tool_schemas() -> Value {
    let tools = core_tool_schemas();
    if let Some(items) = tools.as_array() {
        let mut merged = items.clone();
        merged.extend(extended_tool_schemas().as_array().cloned().unwrap_or_default());
        return Value::Array(merged);
    }
    tools
}

fn core_tool_schemas() -> Value {
    json!([
        {
            "name": "memory_ingest",
            "description": "Save a conversation turn or internal agent self-perspective memory. Rust skips obvious user filler at $0; Jev gates worthiness, files it onto the right Vault/Shelf (including self/*), and closes superseded memories. Idempotency keys make replays safe, dedup reinforces restated facts, and a secret firewall redacts or blocks credentials before anything is persisted.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Verbatim message text" },
                    "role": { "type": "string", "enum": ["user", "assistant", "tool"], "default": "user" },
                    "speaker": { "type": "string", "default": "user" },
                    "session_id": { "type": "string", "default": "default" },
                    "namespace": { "type": "string", "default": "default", "description": "Optional isolation namespace" },
                    "perspective": { "type": "string", "enum": ["user", "agent", "agent_thought", "agent_opinion", "shared_bond"], "description": "Memory perspective (auto-inferred from role if omitted)" },
                    "causal_parent_id": { "type": "string", "description": "Optional encounter ID that shaped or triggered this memory" },
                    "at": { "type": "string", "description": "Optional ISO-8601 timestamp" },
                    "shelf_hint": { "type": "string", "description": "Optional explicit vault/shelf path e.g. 'lifestyle/food' or 'self/opinions'" },
                    "idempotency_key": { "type": "string", "description": "Replay-safe write key; a repeated key returns the original encounter untouched" },
                    "auto_chunk": { "type": "boolean", "description": "Split a long document into a parent summary plus linked child chunks" },
                    "secret_policy": { "type": "string", "enum": ["redact", "block", "allow"], "description": "Per-turn override for the secret & PII firewall" },
                    "dedup_mode": { "type": "string", "enum": ["reinforce", "exact_only", "off"], "description": "Per-turn override for reconsolidation-aware deduplication" },
                    "embedding": { "type": "array", "items": { "type": "number" }, "description": "Optional precomputed dense embedding for the text" },
                    "attachments": {
                        "type": "array",
                        "description": "Optional multimodal attachments",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string" },
                                "mime_type": { "type": "string" },
                                "content": { "type": "string" },
                                "url": { "type": "string" },
                                "metadata": { "type": "object" }
                            }
                        }
                    }
                },
                "required": ["text"]
            }
        },
        {
            "name": "memory_recall",
            "description": "Recall exact memories with minimal context. Uses sub-millisecond local Rust Cortex+PPR indexing when unambiguous, and Jev hierarchical catalog routing + reranking when semantic intelligence is needed. Supports direct addresses like 'vault:lifestyle/food' or 'id:<prefix>'.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Natural language cue or direct address (vault:..., shelf:..., id:...)" },
                    "limit": { "type": "integer", "default": 5, "minimum": 1, "maximum": 32 },
                    "namespace": { "type": "string", "description": "Optional namespace filter" },
                    "scope_path": { "type": "string", "description": "Optional vault or shelf filter e.g. 'lifestyle' or 'work/projects'" },
                    "include_historical": { "type": "boolean", "default": false },
                    "include_passing": { "type": "boolean", "default": true },
                    "include_self": { "type": "boolean", "default": true },
                    "immediate_window_secs": { "type": "integer", "default": 1800 },
                    "max_tokens": { "type": "integer", "description": "Optional approximate token budget for rendered output" },
                    "at": { "type": "string", "description": "Optional ISO-8601 point-in-time cutoff" },
                    "query_embedding": { "type": "array", "items": { "type": "number" }, "description": "Optional precomputed dense query embedding" },
                    "force_jev": { "type": "boolean", "default": false }
                },
                "required": ["query"]
            }
        },
        {
            "name": "memory_immediate",
            "description": "Surface recent memories from the Baddeley-inspired hippocampal immediate memory buffer (default 30m window), even with zero keyword overlap.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "cue": { "type": "string", "description": "Optional semantic/lexical cue to boost matching recent items" },
                    "namespace": { "type": "string", "description": "Optional namespace filter" },
                    "window_secs": { "type": "integer", "default": 1800 },
                    "limit": { "type": "integer", "default": 8, "minimum": 1, "maximum": 32 }
                }
            }
        },
        {
            "name": "memory_self",
            "description": "Inspect the agent's Emergent Self snapshot (identity, formed opinions, recent thoughts, shared bond) from the living library.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "cue": { "type": "string", "description": "Optional cue to activate relevant self memories" },
                    "namespace": { "type": "string", "description": "Optional namespace filter" },
                    "limit": { "type": "integer", "default": 6, "minimum": 1, "maximum": 24 }
                }
            }
        },
        {
            "name": "memory_catalog",
            "description": "Inspect the Vault & Shelf library map with item counts.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "memory_forget",
            "description": "Logically delete a specific memory encounter by ID.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string" }
                },
                "required": ["id"]
            }
        },
        {
            "name": "memory_timeline",
            "description": "Retrieve chronological episodic timeline for a conversation session, including bound proposal confirmations/declines.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": { "type": "string", "default": "default" },
                    "limit": { "type": "integer", "default": 50, "minimum": 1, "maximum": 500 }
                }
            }
        },
        {
            "name": "memory_lineage",
            "description": "Trace the bi-temporal superseding lineage chain (past -> current versions) for an encounter ID or prefix.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string" }
                },
                "required": ["id"]
            }
        },
        {
            "name": "memory_stats",
            "description": "Report library counts, Jev calls, cache hits, and estimated USD spend.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "memory_persona_get",
            "description": "Fetch the living persona packet (config, live state, identity anchors, opinions, thoughts, bond, proactive cues) and a ready-to-paste `system_prompt`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string", "default": "default" },
                    "cue": { "type": "string", "description": "Optional cue to activate relevant self memories" }
                }
            }
        },
        {
            "name": "memory_persona_set",
            "description": "Update a namespace persona. Starts from a named preset/archetype when supplied, otherwise from the existing config, overriding only the fields provided.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string", "default": "default" },
                    "name": { "type": "string" },
                    "preset": { "type": "string", "description": "Built-in archetype preset: jarvis, warm_companion, sharp_engineer, executive_chief, socratic_mentor" },
                    "archetype": { "type": "string", "description": "Alias for preset" },
                    "traits": {
                        "type": "object",
                        "description": "Partial trait overrides in 0.0..=1.0",
                        "properties": {
                            "warmth": { "type": "number" },
                            "wit": { "type": "number" },
                            "directness": { "type": "number" },
                            "proactivity": { "type": "number" },
                            "formality": { "type": "number" },
                            "curiosity": { "type": "number" },
                            "plasticity": { "type": "number" }
                        }
                    },
                    "core_values": { "type": "array", "items": { "type": "string" } },
                    "boundaries": { "type": "array", "items": { "type": "string" } },
                    "voice_notes": { "type": "string" }
                }
            }
        },
        {
            "name": "memory_proactive",
            "description": "Retrieve anticipatory JARVIS alerts for prospective intentions triggered by a cue and upcoming 24h deadlines.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "cue": { "type": "string", "description": "Current conversational cue to evaluate against stored intentions" },
                    "namespace": { "type": "string" },
                    "limit": { "type": "integer", "default": 6, "minimum": 1, "maximum": 32 }
                },
                "required": ["cue"]
            }
        },
        {
            "name": "memory_add_intention",
            "description": "Register a prospective intention (reminder, conditional trigger, or deadline) for the agent to surface proactively.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "trigger_terms": { "type": "array", "items": { "type": "string" } },
                    "urgency": { "type": "string", "enum": ["low", "normal", "high", "safety"], "default": "normal" },
                    "due_at": { "type": "string", "description": "Optional ISO-8601 deadline" },
                    "namespace": { "type": "string", "default": "default" }
                },
                "required": ["title"]
            }
        },
        {
            "name": "memory_consolidate",
            "description": "Run a sleep-consolidation pass: build cross-session PPR bridges and refresh durable entity profiles.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string", "description": "Optional namespace to consolidate" }
                }
            }
        },
        {
            "name": "memory_entities",
            "description": "List durable per-entity summary profiles compiled during consolidation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string", "description": "Optional namespace filter" },
                    "limit": { "type": "integer", "default": 20, "minimum": 1, "maximum": 500 }
                }
            }
        }
    ])
}

fn extended_tool_schemas() -> Value {
    json!([
        {
            "name": "memory_ingest_document",
            "description": "Ingest a whole document (Markdown, notes, transcripts, reports). The refinery sanitizes secrets, splits long text into a parent summary plus linked chunks, and files every chunk so needle facts deep in the document are recallable.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Full document text" },
                    "title": { "type": "string", "description": "Optional document title used in the parent summary" },
                    "speaker": { "type": "string", "default": "user" },
                    "role": { "type": "string", "default": "user" },
                    "session_id": { "type": "string", "default": "default" },
                    "namespace": { "type": "string", "default": "default" },
                    "at": { "type": "string", "description": "Optional ISO-8601 timestamp" },
                    "shelf_hint": { "type": "string", "description": "Optional explicit vault/shelf path" },
                    "source_uri": { "type": "string", "description": "Optional source URI attached to every chunk" },
                    "secret_policy": { "type": "string", "enum": ["redact", "block", "allow"] },
                    "chunk_target_chars": { "type": "integer", "description": "Per-document target chunk size in characters" },
                    "chunk_max_chars": { "type": "integer", "description": "Per-document hard maximum chunk size in characters" },
                    "overlap_sentences": { "type": "integer", "description": "Sentence overlap between adjacent chunks" }
                },
                "required": ["text"]
            }
        },
        {
            "name": "memory_ingest_conversation",
            "description": "Ingest a whole multi-speaker conversation either as pre-split turns or as a raw transcript string. Applies per-turn secret policy, dedup, auto-chunking, and optionally runs a sleep-consolidation pass afterwards.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "turns": {
                        "type": "array",
                        "description": "Pre-split turns",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": { "type": "string" },
                                "role": { "type": "string", "enum": ["user", "assistant", "tool"] },
                                "speaker": { "type": "string" },
                                "session_id": { "type": "string" },
                                "namespace": { "type": "string" },
                                "at": { "type": "string" },
                                "shelf_hint": { "type": "string" }
                            },
                            "required": ["text"]
                        }
                    },
                    "transcript": { "type": "string", "description": "Raw multi-speaker transcript (e.g. 'Alice: ...\\nBob: ...')" },
                    "session_id": { "type": "string", "default": "default" },
                    "namespace": { "type": "string", "default": "default" },
                    "at": { "type": "string", "description": "Optional ISO-8601 timestamp" },
                    "secret_policy": { "type": "string", "enum": ["redact", "block", "allow"] },
                    "dedup_mode": { "type": "string", "enum": ["reinforce", "exact_only", "off"] },
                    "auto_chunk": { "type": "boolean" },
                    "consolidate": { "type": "boolean", "default": false, "description": "Run a sleep-consolidation pass after ingestion" }
                }
            }
        }
    ])
}

pub fn dispatch_tool(arch: &MemoryArch, name: &str, args: &Value) -> Value {
    match name {
        "memory_ingest" => {
            let text = match args.get("text").and_then(|v| v.as_str()) {
                Some(t) if !t.trim().is_empty() => t.to_string(),
                _ => return json!({ "error": "missing non-empty 'text'" }),
            };
            let turn = TurnInput {
                text,
                role: args
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string(),
                speaker: args
                    .get("speaker")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string(),
                session_id: args
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("default")
                    .to_string(),
                namespace: args
                    .get("namespace")
                    .and_then(|v| v.as_str())
                    .unwrap_or("default")
                    .to_string(),
                at: args.get("at").and_then(|v| v.as_str()).map(String::from),
                shelf_hint: args
                    .get("shelf_hint")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                perspective: args
                    .get("perspective")
                    .and_then(|v| v.as_str())
                    .map(MemoryPerspective::from_str),
                causal_parent_id: args
                    .get("causal_parent_id")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                attachments: args
                    .get("attachments")
                    .cloned()
                    .and_then(|v| serde_json::from_value::<Vec<AttachmentRef>>(v).ok())
                    .unwrap_or_default(),
                embedding: args
                    .get("embedding")
                    .and_then(|v| serde_json::from_value::<Vec<f32>>(v.clone()).ok()),
                idempotency_key: args
                    .get("idempotency_key")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                auto_chunk: args.get("auto_chunk").and_then(|v| v.as_bool()),
                secret_policy: args
                    .get("secret_policy")
                    .and_then(|v| v.as_str())
                    .map(crate::sanitize::SecretPolicy::from_str),
                dedup_mode: args
                    .get("dedup_mode")
                    .and_then(|v| v.as_str())
                    .map(crate::dedup::DedupMode::from_str),
            };
            match arch.ingest(turn) {
                Ok(report) => serde_json::to_value(report).unwrap_or_else(|e| json!({"error": e.to_string()})),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_recall" => {
            let query = match args.get("query").and_then(|v| v.as_str()) {
                Some(q) if !q.trim().is_empty() => q,
                _ => return json!({ "error": "missing non-empty 'query'" }),
            };
            let max_tokens = args
                .get("max_tokens")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            let immediate_window_secs = if let Some(val) = args.get("immediate_window_secs") {
                if val.is_null() {
                    None
                } else {
                    val.as_i64()
                }
            } else {
                Some(1800)
            };
            let opts = RecallOptions {
                limit: args.get("limit").and_then(|v| v.as_u64()).unwrap_or(5) as usize,
                include_historical: args
                    .get("include_historical")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                include_passing: args
                    .get("include_passing")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                force_jev: args
                    .get("force_jev")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                scope_path: args
                    .get("scope_path")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                at: args.get("at").and_then(|v| v.as_str()).map(String::from),
                immediate_window_secs,
                max_tokens,
                include_self: args
                    .get("include_self")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                namespace: args
                    .get("namespace")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                query_embedding: args
                    .get("query_embedding")
                    .and_then(|v| serde_json::from_value::<Vec<f32>>(v.clone()).ok()),
            };
            match arch.recall(query, opts) {
                Ok(res) => json!({
                    "rendered": res.render_for_agent_budget(max_tokens),
                    "path": res.path,
                    "routed_shelves": res.routed_shelves,
                    "used_jev": res.used_jev,
                    "jev_calls": res.jev_calls,
                    "elapsed_ms": res.elapsed_ms,
                    "cards": res.cards,
                    "immediate": res.immediate,
                    "emergent_self": res.emergent_self,
                    "proactive_alerts": res.proactive_alerts,
                }),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_immediate" => {
            let cue = args
                .get("cue")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty());
            let namespace = args
                .get("namespace")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty());
            let window_secs = args
                .get("window_secs")
                .and_then(|v| v.as_i64())
                .unwrap_or(1800);
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
            match arch.immediate_recall(cue, namespace, None, window_secs, limit) {
                Ok(cards) => serde_json::to_value(cards)
                    .unwrap_or_else(|e| json!({"error": e.to_string()})),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_self" => {
            let cue = args
                .get("cue")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty());
            let namespace = args
                .get("namespace")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty());
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(6) as usize;
            match arch.emergent_self(cue, namespace, limit) {
                Ok(snap) => serde_json::to_value(snap)
                    .unwrap_or_else(|e| json!({"error": e.to_string()})),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_catalog" => match arch.catalog() {
            Ok(cat) => serde_json::to_value(cat).unwrap_or_else(|e| json!({"error": e.to_string()})),
            Err(e) => json!({ "error": e.to_string() }),
        },
        "memory_forget" => {
            let id = match args.get("id").and_then(|v| v.as_str()) {
                Some(s) => s,
                None => return json!({ "error": "missing 'id'" }),
            };
            match arch.forget(id) {
                Ok(deleted) => json!({ "deleted": deleted }),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_timeline" => {
            let session_id = args
                .get("session_id")
                .and_then(|v| v.as_str())
                .unwrap_or("default");
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
            match arch.session_timeline(session_id, limit) {
                Ok(cards) => serde_json::to_value(cards)
                    .unwrap_or_else(|e| json!({"error": e.to_string()})),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_lineage" => {
            let id = match args.get("id").and_then(|v| v.as_str()) {
                Some(s) => s,
                None => return json!({ "error": "missing 'id'" }),
            };
            match arch.trace_lineage(id) {
                Ok(cards) => serde_json::to_value(cards)
                    .unwrap_or_else(|e| json!({"error": e.to_string()})),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_stats" => match arch.stats() {
            Ok(st) => serde_json::to_value(st).unwrap_or_else(|e| json!({"error": e.to_string()})),
            Err(e) => json!({ "error": e.to_string() }),
        },
        "memory_persona_get" => {
            let namespace = args
                .get("namespace")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("default");
            let cue = args
                .get("cue")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty());
            match arch.living_persona(cue, namespace) {
                Ok(packet) => {
                    let mut val = serde_json::to_value(&packet)
                        .unwrap_or_else(|e| json!({"error": e.to_string()}));
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "system_prompt".to_string(),
                            json!(packet.render_system_block()),
                        );
                    }
                    val
                }
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_persona_set" => match arch.patch_persona(args) {
            Ok(cfg) => serde_json::to_value(cfg)
                .unwrap_or_else(|e| json!({"error": e.to_string()})),
            Err(e) => json!({ "error": e.to_string() }),
        },
        "memory_proactive" => {
            let cue = args.get("cue").and_then(|v| v.as_str()).unwrap_or("");
            let namespace = args
                .get("namespace")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(6) as usize;
            match arch.proactive_alerts(cue, namespace, limit) {
                Ok(alerts) => serde_json::to_value(alerts)
                    .unwrap_or_else(|e| json!({"error": e.to_string()})),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_add_intention" => {
            let title = match args
                .get("title")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(t) => t,
                None => return json!({ "error": "missing non-empty 'title'" }),
            };
            let namespace = args
                .get("namespace")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("default");
            let trigger_terms: Vec<String> = args
                .get("trigger_terms")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let urgency = args
                .get("urgency")
                .and_then(|v| v.as_str())
                .map(IntentionUrgency::from_str)
                .unwrap_or(IntentionUrgency::Normal);
            let due_at = args
                .get("due_at")
                .and_then(|v| v.as_str())
                .map(String::from);
            let intention = new_intention(
                title,
                trigger_terms,
                urgency,
                due_at,
                namespace,
                None,
            );
            match arch.add_intention(&intention) {
                Ok(()) => serde_json::to_value(&intention)
                    .unwrap_or_else(|e| json!({"error": e.to_string()})),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_consolidate" => {
            let namespace = args
                .get("namespace")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            match arch.consolidate(namespace) {
                Ok(report) => serde_json::to_value(report)
                    .unwrap_or_else(|e| json!({ "error": e.to_string() })),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_entities" => {
            let namespace = args
                .get("namespace")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
            match arch.entity_profiles(namespace, limit) {
                Ok(profiles) => serde_json::to_value(profiles)
                    .unwrap_or_else(|e| json!({ "error": e.to_string() })),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_ingest_document" => {
            let text = match args.get("text").and_then(|v| v.as_str()) {
                Some(t) if !t.trim().is_empty() => t.to_string(),
                _ => return json!({ "error": "missing non-empty 'text'" }),
            };
            let doc = DocumentInput {
                text,
                title: args.get("title").and_then(|v| v.as_str()).map(String::from),
                speaker: args
                    .get("speaker")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string(),
                role: args
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string(),
                session_id: args
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("default")
                    .to_string(),
                namespace: args
                    .get("namespace")
                    .and_then(|v| v.as_str())
                    .unwrap_or("default")
                    .to_string(),
                at: args.get("at").and_then(|v| v.as_str()).map(String::from),
                shelf_hint: args
                    .get("shelf_hint")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                source_uri: args
                    .get("source_uri")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                secret_policy: args
                    .get("secret_policy")
                    .and_then(|v| v.as_str())
                    .map(crate::sanitize::SecretPolicy::from_str),
                chunk_target_chars: args
                    .get("chunk_target_chars")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize),
                chunk_max_chars: args
                    .get("chunk_max_chars")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize),
                overlap_sentences: args
                    .get("overlap_sentences")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize),
            };
            match arch.ingest_document(doc) {
                Ok(report) => serde_json::to_value(report)
                    .unwrap_or_else(|e| json!({ "error": e.to_string() })),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        "memory_ingest_conversation" => {
            let turns: Vec<TurnInput> = args
                .get("turns")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| serde_json::from_value::<TurnInput>(v.clone()).ok())
                        .collect()
                })
                .unwrap_or_default();
            let transcript = args
                .get("transcript")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(String::from);
            if turns.is_empty() && transcript.is_none() {
                return json!({ "error": "missing 'turns' array or non-empty 'transcript'" });
            }
            let conv = ConversationInput {
                turns,
                transcript,
                session_id: args
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("default")
                    .to_string(),
                namespace: args
                    .get("namespace")
                    .and_then(|v| v.as_str())
                    .unwrap_or("default")
                    .to_string(),
                at: args.get("at").and_then(|v| v.as_str()).map(String::from),
                secret_policy: args
                    .get("secret_policy")
                    .and_then(|v| v.as_str())
                    .map(crate::sanitize::SecretPolicy::from_str),
                dedup_mode: args
                    .get("dedup_mode")
                    .and_then(|v| v.as_str())
                    .map(crate::dedup::DedupMode::from_str),
                auto_chunk: args.get("auto_chunk").and_then(|v| v.as_bool()),
                consolidate: args
                    .get("consolidate")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            };
            match arch.ingest_conversation(conv) {
                Ok(report) => serde_json::to_value(report)
                    .unwrap_or_else(|e| json!({ "error": e.to_string() })),
                Err(e) => json!({ "error": e.to_string() }),
            }
        }
        _ => json!({ "error": format!("unknown tool: {name}") }),
    }
}

/// Minimal, zero-dependency stdio MCP (Model Context Protocol) JSON-RPC 2.0 server.
pub fn run_mcp_stdio(arch: &MemoryArch) -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // Notifications without an id require no reply
        let Some(req_id) = id else {
            continue;
        };

        let result = match method {
            "initialize" => json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "memory-arch", "version": env!("CARGO_PKG_VERSION") }
            }),
            "tools/list" => json!({ "tools": tool_schemas() }),
            "tools/call" => {
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let out = dispatch_tool(arch, name, &args);
                json!({
                    "content": [{ "type": "text", "text": serde_json::to_string_pretty(&out).unwrap_or_default() }]
                })
            }
            _ => json!({ "error": format!("unsupported method: {method}") }),
        };

        let reply = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": result,
        });
        writeln!(stdout, "{}", serde_json::to_string(&reply)?)?;
        stdout.flush()?;
    }
    Ok(())
}
