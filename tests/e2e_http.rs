use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};

use memory_arch::server::{spawn_server, spawn_server_with_config, ServerConfig};
use memory_arch::MemoryArch;

fn status_of(result: Result<ureq::Response, ureq::Error>) -> u16 {
    match result {
        Ok(resp) => resp.status(),
        Err(ureq::Error::Status(code, _)) => code,
        Err(err) => panic!("transport error: {err}"),
    }
}

#[test]
fn http_server_all_endpoints_e2e_over_real_tcp() {
    let arch = MemoryArch::open_in_memory(None).expect("open in-memory MemoryArch");
    let server = spawn_server(arch, "127.0.0.1:0").expect("spawn HTTP server on loopback");
    let base = format!("http://127.0.0.1:{}", server.addr.port());

    // 1. GET /health
    let health_resp = ureq::get(&format!("{base}/health"))
        .call()
        .expect("GET /health");
    assert_eq!(health_resp.status(), 200);
    let health: Value = health_resp.into_json().expect("parse /health JSON");
    assert_eq!(health["status"], "ok");

    // 2. POST /v1/ingest: User turn, Assistant proposal, User "ok" confirmation, AgentOpinion, SharedBond, and isolated ns
    let user_turn: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "I want to organize an anniversary dinner tonight",
            "role": "user",
            "speaker": "alex",
            "session_id": "http-e2e",
            "namespace": "default"
        }))
        .expect("ingest user turn")
        .into_json()
        .expect("parse user turn response");
    assert!(user_turn.get("encounter_id").is_some());

    let proposal: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "Would you like me to book a table at Osteria Mozza at 8pm tonight?",
            "role": "assistant",
            "speaker": "assistant",
            "session_id": "http-e2e",
            "namespace": "default"
        }))
        .expect("ingest assistant proposal")
        .into_json()
        .expect("parse proposal response");
    assert!(proposal.get("encounter_id").is_some());

    let confirm: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "ok",
            "role": "user",
            "speaker": "alex",
            "session_id": "http-e2e",
            "namespace": "default"
        }))
        .expect("ingest user confirmation")
        .into_json()
        .expect("parse confirmation response");
    assert_eq!(confirm["proposal_resolution"], "confirmed");
    assert!(confirm["bound_context"]
        .as_str()
        .unwrap_or("")
        .contains("Osteria Mozza"));

    let opinion: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "Minimal Rust services with zero async bloat stay easier to reason about",
            "role": "assistant",
            "speaker": "agent",
            "session_id": "http-e2e",
            "namespace": "default",
            "perspective": "agent_opinion"
        }))
        .expect("ingest agent opinion")
        .into_json()
        .expect("parse opinion response");
    assert!(opinion.get("encounter_id").is_some());

    let bond: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "We always joke about blaming cosmic rays before checking our SQL queries",
            "role": "assistant",
            "speaker": "agent",
            "session_id": "http-e2e",
            "namespace": "default",
            "perspective": "shared_bond"
        }))
        .expect("ingest shared bond")
        .into_json()
        .expect("parse bond response");
    assert!(bond.get("encounter_id").is_some());

    let isolated: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "ISOLATED_TOP_SECRET_KEY_8842 must never leak to default",
            "role": "user",
            "speaker": "eve",
            "session_id": "http-iso",
            "namespace": "isolated"
        }))
        .expect("ingest isolated turn")
        .into_json()
        .expect("parse isolated response");
    assert!(isolated.get("encounter_id").is_some());

    // 3. GET /v1/immediate
    let imm_resp = ureq::get(&format!("{base}/v1/immediate?namespace=default&window_secs=1800"))
        .call()
        .expect("GET /v1/immediate");
    assert_eq!(imm_resp.status(), 200);
    let imm: Value = imm_resp.into_json().expect("parse /v1/immediate JSON");
    let imm_arr = imm.as_array().expect("/v1/immediate must return array");
    assert!(!imm_arr.is_empty(), "expected recent turns in /v1/immediate");
    assert!(imm_arr.iter().all(|c| c["namespace"] == "default"));

    // 4. GET /v1/self
    let self_resp = ureq::get(&format!("{base}/v1/self?namespace=default&cue=Rust"))
        .call()
        .expect("GET /v1/self");
    assert_eq!(self_resp.status(), 200);
    let self_val: Value = self_resp.into_json().expect("parse /v1/self JSON");
    assert!(
        self_val["opinions"]
            .as_array()
            .is_some_and(|ops| ops.iter().any(|o| {
                o["text"].as_str().unwrap_or("").contains("Minimal Rust")
            })),
        "expected emergent self opinion about Minimal Rust: {self_val}"
    );

    // 5. POST /v1/recall (Osteria Mozza)
    let recall_resp = ureq::post(&format!("{base}/v1/recall"))
        .send_json(json!({
            "query": "Osteria Mozza",
            "namespace": "default"
        }))
        .expect("POST /v1/recall");
    assert_eq!(recall_resp.status(), 200);
    let recall_val: Value = recall_resp.into_json().expect("parse /v1/recall JSON");
    let rendered = recall_val["rendered"]
        .as_str()
        .expect("/v1/recall must include rendered");
    assert!(
        rendered.contains("Osteria Mozza"),
        "expected Osteria Mozza in rendered: {rendered}"
    );
    assert!(
        recall_val["cards"]
            .as_array()
            .is_some_and(|cards| cards.iter().any(|c| {
                c["bound_context"]
                    .as_str()
                    .unwrap_or("")
                    .contains("Osteria Mozza")
                    || c["text"].as_str().unwrap_or("").contains("Osteria Mozza")
            })),
        "expected confirmed booking card in /v1/recall: {recall_val}"
    );

    // 6. POST /v1/recall namespace isolation
    let iso_check: Value = ureq::post(&format!("{base}/v1/recall"))
        .send_json(json!({
            "query": "ISOLATED_TOP_SECRET_KEY_8842",
            "namespace": "default"
        }))
        .expect("POST /v1/recall isolated check")
        .into_json()
        .expect("parse isolated check JSON");
    assert!(
        !iso_check["rendered"]
            .as_str()
            .unwrap_or("")
            .contains("ISOLATED_TOP_SECRET_KEY_8842"),
        "isolated secret leaked into default namespace: {iso_check}"
    );

    // 7. GET /v1/catalog
    let cat_resp = ureq::get(&format!("{base}/v1/catalog"))
        .call()
        .expect("GET /v1/catalog");
    assert_eq!(cat_resp.status(), 200);
    let catalog: Value = cat_resp.into_json().expect("parse /v1/catalog JSON");
    let cat_arr = catalog.as_array().expect("/v1/catalog must return array");
    assert_eq!(cat_arr.len(), 8, "expected 8 vaults in catalog: {cat_arr:?}");
    assert!(
        cat_arr.iter().any(|v| v["slug"] == "self"),
        "expected 'self' vault in catalog: {cat_arr:?}"
    );

    // 8. GET /v1/stats
    let stats_resp = ureq::get(&format!("{base}/v1/stats"))
        .call()
        .expect("GET /v1/stats");
    assert_eq!(stats_resp.status(), 200);
    let stats: Value = stats_resp.into_json().expect("parse /v1/stats JSON");
    assert!(
        stats["total_encounters"].as_u64().unwrap_or(0) >= 6,
        "expected >= 6 encounters in stats: {stats}"
    );

    // 9. GET /v1/brain
    let brain_resp = ureq::get(&format!("{base}/v1/brain"))
        .call()
        .expect("GET /v1/brain");
    assert_eq!(brain_resp.status(), 200);
    let content_type = brain_resp.header("Content-Type").unwrap_or("");
    assert!(
        content_type.contains("text/html"),
        "expected text/html Content-Type, got {content_type}"
    );
    let body = brain_resp.into_string().expect("read /v1/brain HTML");
    assert!(body.contains("<!DOCTYPE html>"), "missing <!DOCTYPE html>");
    assert!(body.contains("Osteria Mozza"), "missing Osteria Mozza in brain HTML");
    assert!(
        body.contains("Brain &amp; Vault Explorer"),
        "missing Brain &amp; Vault Explorer title in brain HTML"
    );

    // Clean shutdown
    server.shutdown();
}

#[test]
fn http_enterprise_auth_rate_limit_and_metrics() {
    let arch = MemoryArch::open_in_memory(None).expect("open arch");
    let server = spawn_server_with_config(
        arch,
        "127.0.0.1:0",
        ServerConfig {
            api_key: Some("secret-key".into()),
            rate_limit_per_min: 600,
            max_body_bytes: 512,
            ..Default::default()
        },
    )
    .expect("spawn configured server");
    let base = format!("http://127.0.0.1:{}", server.addr.port());

    // Health is public even with auth enabled.
    let health = ureq::get(&format!("{base}/health"))
        .call()
        .expect("GET /health");
    assert_eq!(health.status(), 200);

    // Everything else requires a Bearer token.
    assert_eq!(
        status_of(ureq::get(&format!("{base}/v1/stats")).call()),
        401
    );
    assert_eq!(
        status_of(
            ureq::get(&format!("{base}/v1/stats"))
                .set("Authorization", "Bearer wrong-token")
                .call()
        ),
        401
    );
    let stats = ureq::get(&format!("{base}/v1/stats"))
        .set("Authorization", "Bearer secret-key")
        .call()
        .expect("GET /v1/stats with auth");
    assert_eq!(stats.status(), 200);
    let _: Value = stats.into_json().expect("parse stats JSON");

    // Prometheus text exposition.
    let metrics = ureq::get(&format!("{base}/metrics"))
        .set("Authorization", "Bearer secret-key")
        .call()
        .expect("GET /metrics");
    assert_eq!(metrics.status(), 200);
    assert!(
        metrics
            .header("Content-Type")
            .unwrap_or("")
            .contains("text/plain"),
        "unexpected /metrics content type"
    );
    let metrics_text = metrics.into_string().expect("read metrics body");
    assert!(metrics_text.contains("memory_arch_encounters_total"));
    assert!(metrics_text.contains("memory_arch_http_requests_total"));
    assert!(metrics_text.contains("memory_arch_active_intentions"));

    // Oversized body is rejected before routing.
    let oversized = "x".repeat(4096);
    assert_eq!(
        status_of(
            ureq::post(&format!("{base}/v1/ingest"))
                .set("Authorization", "Bearer secret-key")
                .send_json(json!({ "text": oversized, "namespace": "big" }))
        ),
        413
    );

    server.shutdown();

    // Dedicated server for the rolling per-IP rate limiter.
    let limited_arch = MemoryArch::open_in_memory(None).expect("open limited arch");
    let limited = spawn_server_with_config(
        limited_arch,
        "127.0.0.1:0",
        ServerConfig {
            api_key: None,
            rate_limit_per_min: 2,
            max_body_bytes: 1_048_576,
            ..Default::default()
        },
    )
    .expect("spawn rate-limited server");
    let limited_base = format!("http://127.0.0.1:{}", limited.addr.port());
    assert_eq!(
        status_of(ureq::get(&format!("{limited_base}/health")).call()),
        200
    );
    assert_eq!(
        status_of(ureq::get(&format!("{limited_base}/health")).call()),
        200
    );
    assert_eq!(
        status_of(ureq::get(&format!("{limited_base}/health")).call()),
        429
    );
    limited.shutdown();
}

#[test]
fn http_v4_workflow_persona_intentions_async_flush_and_backup() {
    let tmp = tempfile::tempdir().expect("create temp dir");
    let arch = MemoryArch::open_in_memory(None).expect("open arch");
    let server = spawn_server_with_config(arch, "127.0.0.1:0", ServerConfig::default())
        .expect("spawn server");
    let base = format!("http://127.0.0.1:{}", server.addr.port());

    // GET /v1/persona returns the living packet plus a rendered system block.
    let persona: Value = ureq::get(&format!("{base}/v1/persona"))
        .query("namespace", "v4")
        .call()
        .expect("GET /v1/persona")
        .into_json()
        .expect("parse persona");
    assert!(
        persona["system_prompt"]
            .as_str()
            .unwrap_or("")
            .contains("[LIVING PERSONA:"),
        "missing system_prompt: {persona}"
    );

    // PUT /v1/persona applies a preset patch.
    let updated: Value = ureq::put(&format!("{base}/v1/persona"))
        .send_json(json!({
            "namespace": "v4",
            "preset": "sharp_engineer",
            "name": "Ada",
            "traits": { "proactivity": 0.90 }
        }))
        .expect("PUT /v1/persona")
        .into_json()
        .expect("parse updated persona");
    assert_eq!(updated["archetype"], "sharp_engineer");
    assert_eq!(updated["name"], "Ada");

    let fetched: Value = ureq::get(&format!("{base}/v1/persona"))
        .query("namespace", "v4")
        .call()
        .expect("GET /v1/persona after patch")
        .into_json()
        .expect("parse fetched persona");
    assert_eq!(fetched["config"]["name"], "Ada");
    assert!(fetched["system_prompt"].as_str().unwrap_or("").contains("Ada"));

    // POST /v1/intentions registers a proactive intention.
    let intention: Value = ureq::post(&format!("{base}/v1/intentions"))
        .send_json(json!({
            "title": "Book the Kyoto ryokan",
            "trigger_terms": ["kyoto", "ryokan", "book"],
            "urgency": "high",
            "namespace": "v4"
        }))
        .expect("POST /v1/intentions")
        .into_json()
        .expect("parse intention");
    let intention_id = intention["id"].as_str().expect("intention id").to_string();

    let alerts: Value = ureq::get(&format!("{base}/v1/proactive"))
        .query("namespace", "v4")
        .query("cue", "book the kyoto ryokan")
        .call()
        .expect("GET /v1/proactive")
        .into_json()
        .expect("parse alerts");
    assert!(
        alerts
            .as_array()
            .is_some_and(|arr| arr.iter().any(|a| a["intention_id"] == intention_id.as_str())),
        "expected proactive alert for intention: {alerts}"
    );

    // POST /v1/intentions/resolve closes it.
    let resolved: Value = ureq::post(&format!("{base}/v1/intentions/resolve"))
        .send_json(json!({ "intention_id": intention_id, "status": "fulfilled" }))
        .expect("POST /v1/intentions/resolve")
        .into_json()
        .expect("parse resolution");
    assert_eq!(resolved["resolved"], true);
    assert_eq!(resolved["status"], "fulfilled");

    // Async ingest with attachments, followed by flush.
    let ingest: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "The signed lease agreement is attached",
            "namespace": "v4",
            "session_id": "v4-http",
            "speaker": "alex",
            "async_write": true,
            "attachments": [{
                "uri": "file:///docs/lease.pdf",
                "mime_type": "application/pdf",
                "content": "12 month lease"
            }]
        }))
        .expect("POST /v1/ingest async")
        .into_json()
        .expect("parse ingest");
    let encounter_id = ingest["encounter_id"].as_str().expect("encounter id").to_string();

    let flush: Value = ureq::post(&format!("{base}/v1/flush"))
        .send_json(json!({}))
        .expect("POST /v1/flush")
        .into_json()
        .expect("parse flush");
    assert_eq!(flush["flushed"], true);

    // Recall verifies the attachment survived the pipeline.
    let recall: Value = ureq::post(&format!("{base}/v1/recall"))
        .send_json(json!({
            "query": format!("id:{encounter_id}"),
            "namespace": "v4",
            "include_historical": true
        }))
        .expect("POST /v1/recall")
        .into_json()
        .expect("parse recall");
    let card = recall["cards"]
        .as_array()
        .and_then(|cards| cards.iter().find(|c| c["id"] == encounter_id.as_str()))
        .expect("recalled card");
    assert_eq!(card["attachments"][0]["uri"], "file:///docs/lease.pdf");

    // Backup writes a queryable SQLite snapshot.
    let backup_path = tmp.path().join("http-backup.sqlite");
    let backup: Value = ureq::post(&format!("{base}/v1/backup"))
        .send_json(json!({ "path": backup_path.to_string_lossy() }))
        .expect("POST /v1/backup")
        .into_json()
        .expect("parse backup");
    assert_eq!(backup["backed_up"], true);
    assert!(backup_path.exists(), "backup file was not created");

    server.shutdown();
}

#[test]
fn http_v5_batch_consolidate_entities_embeddings_and_metrics() {
    let arch = MemoryArch::open_in_memory(None).expect("open arch");
    let server = spawn_server_with_config(arch, "127.0.0.1:0", ServerConfig::default())
        .expect("spawn server");
    let base = format!("http://127.0.0.1:{}", server.addr.port());

    // Missing `turns` array is a 400, never a crash.
    assert_eq!(
        status_of(
            ureq::post(&format!("{base}/v1/ingest_batch")).send_json(json!({ "async": true }))
        ),
        400
    );

    let batch: Value = ureq::post(&format!("{base}/v1/ingest_batch"))
        .send_json(json!({
            "turns": [
                {
                    "text": "Quarterly revenue target is forty two million dollars",
                    "namespace": "v5",
                    "session_id": "batch-1",
                    "embedding": [1.0, 0.0, 0.0, 0.0]
                },
                {
                    "text": "We need the Helios migration and ClickHouse analytics",
                    "namespace": "v5",
                    "session_id": "batch-2"
                },
                {
                    "text": "   ",
                    "namespace": "v5",
                    "session_id": "batch-3"
                }
            ]
        }))
        .expect("POST /v1/ingest_batch")
        .into_json()
        .expect("parse batch");
    assert_eq!(batch["count"], 2, "blank turn must be skipped: {batch}");
    assert_eq!(batch["reports"].as_array().unwrap().len(), 2);

    // Dense recall via `query_embedding` lifts a zero-lexical-overlap match.
    let rec: Value = ureq::post(&format!("{base}/v1/recall"))
        .send_json(json!({
            "query": "monetary ambition figures",
            "namespace": "v5",
            "include_self": false,
            "immediate_window_secs": 0,
            "query_embedding": [1.0, 0.0, 0.0, 0.0]
        }))
        .expect("POST /v1/recall dense")
        .into_json()
        .expect("parse dense recall");
    let cards = rec["cards"].as_array().cloned().unwrap_or_default();
    assert!(!cards.is_empty(), "dense recall returned no cards: {rec}");
    assert!(
        cards[0]["text"]
            .as_str()
            .unwrap_or("")
            .contains("revenue target"),
        "unexpected dense top card: {rec}"
    );

    // Consolidate accepts an empty object body and returns a report.
    let consolidation: Value = ureq::post(&format!("{base}/v1/consolidate"))
        .send_json(json!({}))
        .expect("POST /v1/consolidate")
        .into_json()
        .expect("parse consolidate");
    assert!(
        consolidation.get("bridges_created").is_some(),
        "{consolidation}"
    );

    let entities: Value = ureq::get(&format!("{base}/v1/entities"))
        .query("namespace", "v5")
        .query("limit", "10")
        .call()
        .expect("GET /v1/entities")
        .into_json()
        .expect("parse entities");
    assert!(entities.is_array(), "entities must be a JSON array: {entities}");

    // New metrics gauges are exposed.
    let metrics = ureq::get(&format!("{base}/metrics"))
        .call()
        .expect("GET /metrics")
        .into_string()
        .expect("read metrics");
    assert!(metrics.contains("memory_arch_embedded_memories"));
    assert!(metrics.contains("memory_arch_consolidated_bridges"));
    assert!(metrics.contains("memory_arch_entity_profiles"));

    server.shutdown();
}

#[test]
fn http_v51_ingress_refinery_document_conversation_and_metrics() {
    let arch = MemoryArch::open_in_memory(None).expect("open arch");
    let server = spawn_server_with_config(arch, "127.0.0.1:0", ServerConfig::default())
        .expect("spawn server");
    let base = format!("http://127.0.0.1:{}", server.addr.port());

    // --- /v1/ingest: idempotency replays return the original encounter. ---
    let first: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "My passport lives in the top drawer of the hallway cabinet",
            "session_id": "http-v51",
            "namespace": "v51",
            "idempotency_key": "http-idem-1"
        }))
        .expect("ingest with idempotency key")
        .into_json()
        .expect("parse ingest");
    assert_eq!(first["action"], "created", "{first}");
    let original_id = first["encounter_id"].as_str().expect("encounter id").to_string();

    let replay: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "A totally different body that must be ignored",
            "session_id": "http-v51",
            "namespace": "v51",
            "idempotency_key": "http-idem-1"
        }))
        .expect("replay")
        .into_json()
        .expect("parse replay");
    assert_eq!(replay["action"], "idempotent_replay", "{replay}");
    assert_eq!(replay["encounter_id"].as_str(), Some(original_id.as_str()));

    // --- /v1/ingest: dedup reinforcement via per-turn dedup_mode. ---
    let dup1: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "Biscuit loves squeaky blue ball",
            "session_id": "http-v51",
            "namespace": "v51",
            "dedup_mode": "reinforce"
        }))
        .expect("dedup base")
        .into_json()
        .expect("parse dedup base");
    assert_eq!(dup1["action"], "created", "{dup1}");
    let dup2: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "Biscuit loves squeaky blue ball",
            "session_id": "http-v51",
            "namespace": "v51",
            "dedup_mode": "reinforce"
        }))
        .expect("dedup replay")
        .into_json()
        .expect("parse dedup replay");
    assert_eq!(dup2["action"], "reinforced", "{dup2}");
    assert_eq!(dup2["encounter_id"], dup1["encounter_id"]);
    assert_eq!(dup2["mention_count"], 2, "{dup2}");

    // --- /v1/ingest: secret redact vs block. ---
    let secret = "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789";
    let redacted: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": format!("Please rotate the deployment key {secret} before Friday"),
            "session_id": "http-v51",
            "namespace": "v51",
            "secret_policy": "redact"
        }))
        .expect("redact ingest")
        .into_json()
        .expect("parse redact");
    assert_eq!(redacted["action"], "created", "{redacted}");
    assert!(
        redacted["redacted_secrets"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "expected redacted_secrets labels: {redacted}"
    );

    let blocked: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": format!("Store this live token {secret} permanently"),
            "session_id": "http-v51",
            "namespace": "v51",
            "secret_policy": "block"
        }))
        .expect("block ingest")
        .into_json()
        .expect("parse block");
    assert_eq!(blocked["action"], "blocked", "{blocked}");

    // --- /v1/ingest: shadow coreference context hint. ---
    ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "My sister Elena moved to Lisbon.",
            "session_id": "http-coref",
            "namespace": "v51"
        }))
        .expect("coref antecedent");
    let coref: Value = ureq::post(&format!("{base}/v1/ingest"))
        .send_json(json!({
            "text": "She started a sourdough bakery there.",
            "session_id": "http-coref",
            "namespace": "v51"
        }))
        .expect("coref follow-up")
        .into_json()
        .expect("parse coref");
    assert_eq!(
        coref["resolved_context"].as_str(),
        Some("[context: She=Elena, there=Lisbon]"),
        "{coref}"
    );

    // --- /v1/ingest/document ---
    assert_eq!(
        status_of(ureq::post(&format!("{base}/v1/ingest/document")).send_json(json!({
            "text": "   ",
            "namespace": "v51"
        }))),
        400,
        "blank document must be rejected"
    );
    assert_eq!(
        status_of(ureq::post(&format!("{base}/v1/ingest/document")).send_string("not json")),
        400,
        "invalid JSON must be rejected"
    );

    let long_body = {
        let filler = "Operations review covered staffing, logistics, vendor negotiations, \
                      warehouse throughput, and regional compliance audits across regions. ";
        let mut out = String::from("# Helios Report\n\n");
        for _ in 0..220 {
            out.push_str(filler);
            out.push_str("\n\n");
        }
        out.push_str("## Credentials\nVault access code is 4471-ZULU and rotates monthly.\n");
        out
    };
    let doc: Value = ureq::post(&format!("{base}/v1/ingest/document"))
        .send_json(json!({
            "text": long_body,
            "title": "Helios Report",
            "namespace": "v51",
            "source_uri": "file:///reports/helios.md"
        }))
        .expect("POST /v1/ingest/document")
        .into_json()
        .expect("parse document report");
    assert_eq!(doc["action"], "chunked", "{doc}");
    assert!(
        doc["chunks_created"].as_u64().unwrap_or(0) >= 4,
        "expected multiple chunks: {doc}"
    );

    let needle: Value = ureq::post(&format!("{base}/v1/recall"))
        .send_json(json!({
            "query": "4471-ZULU Helios vault access code",
            "namespace": "v51",
            "include_self": false,
            "immediate_window_secs": 0
        }))
        .expect("recall needle")
        .into_json()
        .expect("parse needle recall");
    assert!(
        needle["cards"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(|c| c["text"].as_str())
            .map(|t| t.contains("4471-ZULU"))
            .unwrap_or(false),
        "buried needle must rank #1: {needle}"
    );

    // --- /v1/ingest/conversation ---
    assert_eq!(
        status_of(
            ureq::post(&format!("{base}/v1/ingest/conversation"))
                .send_json(json!({ "namespace": "v51" }))
        ),
        400,
        "empty turns + empty transcript must be rejected"
    );
    assert_eq!(
        status_of(
            ureq::post(&format!("{base}/v1/ingest/conversation")).send_string("not json")
        ),
        400,
        "invalid conversation JSON must be rejected"
    );

    let conversation: Value = ureq::post(&format!("{base}/v1/ingest/conversation"))
        .send_json(json!({
            "transcript": "Caroline: I run a sourdough bakery in Denver.\n\
                           Melanie: I practice emergency medicine in Seattle.\n\
                           Caroline: My starter is finally stable.\n\
                           Melanie: I am allergic to shellfish so watch the menu.",
            "session_id": "http-conv",
            "namespace": "v51"
        }))
        .expect("POST /v1/ingest/conversation")
        .into_json()
        .expect("parse conversation report");
    assert!(
        conversation["turns_processed"].as_u64().unwrap_or(0) >= 4,
        "{conversation}"
    );
    assert!(
        conversation["created"].as_u64().unwrap_or(0) >= 3,
        "{conversation}"
    );

    let pre_split: Value = ureq::post(&format!("{base}/v1/ingest/conversation"))
        .send_json(json!({
            "turns": [
                { "text": "I finally bought a road bike for weekend rides", "speaker": "alex" }
            ],
            "session_id": "http-conv-2",
            "namespace": "v51"
        }))
        .expect("POST pre-split conversation")
        .into_json()
        .expect("parse pre-split conversation");
    assert_eq!(pre_split["turns_processed"], 1, "{pre_split}");

    // --- /metrics: all six new v5.1 gauges ---
    let metrics = ureq::get(&format!("{base}/metrics"))
        .call()
        .expect("GET /metrics")
        .into_string()
        .expect("read metrics");
    for gauge in [
        "memory_arch_duplicates_reinforced",
        "memory_arch_secrets_redacted",
        "memory_arch_secrets_blocked",
        "memory_arch_corefs_resolved",
        "memory_arch_offline_supersedes",
        "memory_arch_chunks_created",
    ] {
        assert!(metrics.contains(gauge), "missing metric {gauge}:\n{metrics}");
    }
    assert!(metrics.contains("memory_arch_duplicates_reinforced 1"));
    assert!(metrics.contains("memory_arch_secrets_blocked 1"));

    server.shutdown();
}

#[test]
fn python_sdk_end_to_end_against_live_server() {
    let sdk_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("sdk")
        .join("python");
    assert!(
        sdk_dir.join("memory_arch_client.py").exists(),
        "python SDK missing at {sdk_dir:?}"
    );

    let tmp = tempfile::tempdir().expect("create temp dir");
    let script_path = tmp.path().join("sdk_e2e.py");
    let backup_path = tmp.path().join("py-backup.sqlite");
    let script = r#"
import json
import os
import sys

sys.path.insert(0, os.environ["MEMORY_ARCH_SDK"])
from memory_arch_client import MemoryArchClient, MemoryArchError

base_url = sys.argv[1]
api_key = sys.argv[2]
backup_path = sys.argv[3]
namespace = "pysdk"

client = MemoryArchClient(base_url=base_url, api_key=api_key, namespace=namespace)
health = client.health()
assert health["status"] == "ok", health

cfg = client.set_persona({"namespace": namespace, "preset": "jarvis", "name": "PyJarvis"})
assert cfg["archetype"] == "jarvis", cfg
packet = client.get_persona()
assert packet["config"]["name"] == "PyJarvis", packet
assert "[LIVING PERSONA:" in packet["system_prompt"], packet

intention = client.add_intention(
    "Pack for the Kyoto trip", trigger_terms=["kyoto", "pack"], urgency="high"
)
assert intention["id"], intention

report = client.ingest(
    "I have a severe allergy to shellfish",
    async_write=True,
    attachments=[
        {
            "uri": "file:///docs/allergy.pdf",
            "kind": "application/pdf",
            "summary": "Allergy panel results",
        }
    ],
)
assert report["encounter_id"], report

flushed = client.flush()
assert flushed.get("flushed") is True, flushed

alerts = client.proactive(
    cue="Recommend a seafood restaurant menu and remind me about the Kyoto trip"
)
assert any(a["urgency"] == "safety" for a in alerts), alerts
assert any(a["intention_id"] == intention["id"] for a in alerts), alerts

recall = client.recall("severe allergy shellfish")
assert "rendered" in recall, recall
all_cards = list(recall.get("cards", [])) + list(recall.get("immediate", []))
assert any(
    any(att.get("uri") == "file:///docs/allergy.pdf" for att in card.get("attachments", []))
    for card in all_cards
), recall

resolved = client.resolve_intention(intention["id"], "fulfilled")
assert resolved.get("resolved") is True, resolved

stats = client.stats()
assert stats["total_encounters"] >= 1, stats

metrics = client.metrics()
assert "memory_arch_" in metrics, metrics[:200]
assert "memory_arch_embedded_memories" in metrics, metrics[:400]

batch = client.ingest_batch(
    [
        {
            "text": "I keep my passport in the blue drawer",
            "embedding": [1.0, 0.0, 0.0, 0.0],
        },
        {"text": "The Kyoto flight is booked for March", "session_id": "pysdk-batch"},
        {"text": "   "},
    ]
)
assert batch.get("count") == 2, batch
assert len(batch.get("reports", [])) == 2, batch

dense = client.recall(
    "travel document location", query_embedding=[1.0, 0.0, 0.0, 0.0]
)
assert "rendered" in dense, dense

consolidation = client.consolidate()
assert "bridges_created" in consolidation, consolidation

entities = client.entities(limit=5)
assert isinstance(entities, list), entities

backup = client.backup(backup_path)
assert backup.get("backed_up") is True, backup
assert os.path.exists(backup_path), backup

# --- v5.1 Ingress refinery: document + conversation + per-turn controls ---
doc_report = client.ingest_document(
    '# Helios notes\n\n' + ("Operations review covered staffing and logistics. " * 80),
    title="Helios notes",
    session_id="pysdk-doc",
    source_uri="file:///docs/helios.md",
    chunk_target_chars=600,
    chunk_max_chars=900,
    overlap_sentences=1,
)
assert doc_report["action"] == "chunked", doc_report
assert doc_report["chunks_created"] >= 2, doc_report

conv_report = client.ingest_conversation(
    transcript=(
        "Caroline: I run a sourdough bakery in Denver.\n"
        "Melanie: I practice emergency medicine in Seattle.\n"
    ),
    session_id="pysdk-conv",
    consolidate=False,
)
assert conv_report["turns_processed"] >= 2, conv_report
assert conv_report["created"] >= 2, conv_report

pre_split = client.ingest_conversation(
    turns=[{"text": "I finally bought a road bike for weekend rides", "speaker": "alex"}],
    session_id="pysdk-conv-2",
)
assert pre_split["turns_processed"] == 1, pre_split

idem_first = client.ingest(
    "My passport lives in the top drawer of the hallway cabinet",
    session_id="pysdk-idem",
    idempotency_key="pysdk-idem-key",
)
assert idem_first["action"] == "created", idem_first
idem_replay = client.ingest(
    "A totally different body that must be ignored",
    session_id="pysdk-idem",
    idempotency_key="pysdk-idem-key",
)
assert idem_replay["action"] == "idempotent_replay", idem_replay
assert idem_replay["encounter_id"] == idem_first["encounter_id"], idem_replay

redacted = client.ingest(
    "Please rotate the deployment key sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789 soon",
    session_id="pysdk-secret",
    secret_policy="redact",
)
assert redacted["redacted_secrets"], redacted

dedup_a = client.ingest(
    "Biscuit loves squeaky blue ball", session_id="pysdk-dupe", dedup_mode="reinforce"
)
dedup_b = client.ingest(
    "Biscuit loves squeaky blue ball", session_id="pysdk-dupe", dedup_mode="reinforce"
)
assert dedup_b["action"] == "reinforced", dedup_b
assert dedup_b["encounter_id"] == dedup_a["encounter_id"], dedup_b

bad = MemoryArchClient(base_url=base_url, api_key="definitely-wrong", namespace=namespace)
try:
    bad.stats()
except MemoryArchError as exc:
    assert exc.status == 401, exc.status
else:
    raise SystemExit("expected MemoryArchError(401) for a wrong API key")

print(json.dumps({"ok": True}))
"#;
    std::fs::write(&script_path, script).expect("write python e2e script");

    let arch = MemoryArch::open_in_memory(None).expect("open arch");
    let server = spawn_server_with_config(
        arch,
        "127.0.0.1:0",
        ServerConfig {
            api_key: Some("python-secret".into()),
            rate_limit_per_min: 600,
            max_body_bytes: 1_048_576,
            ..Default::default()
        },
    )
    .expect("spawn server for python SDK");
    let base = format!("http://127.0.0.1:{}", server.addr.port());

    let python = if Command::new("python").arg("--version").output().is_ok() {
        "python"
    } else {
        "python3"
    };
    let output = Command::new(python)
        .arg(&script_path)
        .arg(&base)
        .arg("python-secret")
        .arg(&backup_path)
        .env("MEMORY_ARCH_SDK", &sdk_dir)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("spawn python subprocess");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "python SDK e2e failed (status {:?})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
    assert!(
        stdout.contains("\"ok\": true"),
        "unexpected python SDK stdout: {stdout}"
    );

    server.shutdown();
}


#[test]
fn http_v6_sleep_endpoints_python_sdk_and_cron_e2e() {
    let arch = MemoryArch::open_in_memory(None).expect("open arch");
    let server = spawn_server_with_config(
        arch,
        "127.0.0.1:0",
        ServerConfig {
            api_key: Some("sleep-secret".into()),
            rate_limit_per_min: 600,
            max_body_bytes: 1_048_576,
            ..Default::default()
        },
    )
    .expect("spawn server for sleep e2e");
    let base = format!("http://127.0.0.1:{}", server.addr.port());
    let ns = "sleep-http";

    let ingest = |text: &str, role: &str, session: &str, at: &str, shelf: Option<&str>| {
        let mut body = json!({
            "text": text,
            "role": role,
            "speaker": if role == "assistant" { "assistant" } else { "alex" },
            "session_id": session,
            "namespace": ns,
            "at": at,
        });
        if let Some(s) = shelf {
            body["shelf_hint"] = json!(s);
        }
        ureq::post(&format!("{base}/v1/ingest"))
            .set("Authorization", "Bearer sleep-secret")
            .send_json(body)
            .expect("POST /v1/ingest")
            .into_json::<Value>()
            .expect("parse ingest report")
    };

    // Cross-shelf schedule collision + correction friction.
    ingest("Board meeting on 2026-08-20 at the Berlin office", "user", "sched-a", "2026-08-06T09:00:00Z", Some("work/projects"));
    ingest("Flight booked for 2026-08-20 to Lisbon", "user", "sched-b", "2026-08-06T09:01:00Z", Some("plans/trips"));
    ingest("Explain the deploy pipeline", "user", "fric", "2026-08-06T09:02:00Z", None);
    ingest("A perfectly concise deployment answer.", "assistant", "fric", "2026-08-06T09:03:00Z", None);
    ingest("too long, be concise", "user", "fric", "2026-08-06T09:04:00Z", None);

    // 1. GET /v1/sleep/schedule
    let sched: Value = ureq::get(&format!("{base}/v1/sleep/schedule?namespace={ns}"))
        .set("Authorization", "Bearer sleep-secret")
        .call()
        .expect("GET /v1/sleep/schedule")
        .into_json()
        .expect("parse schedule");
    assert_eq!(sched["config"]["namespace"], ns, "{sched}");

    // 2. PUT /v1/sleep/schedule
    let updated: Value = ureq::put(&format!("{base}/v1/sleep/schedule"))
        .set("Authorization", "Bearer sleep-secret")
        .send_json(json!({
            "namespace": ns,
            "enabled": true,
            "idle_minutes": 30,
            "preferred_quiet_start_hour": 1,
            "preferred_quiet_end_hour": 7
        }))
        .expect("PUT /v1/sleep/schedule")
        .into_json()
        .expect("parse updated schedule");
    assert_eq!(updated["config"]["idle_minutes"], 30, "{updated}");
    assert_eq!(updated["config"]["preferred_quiet_start_hour"], 1, "{updated}");

    // 3. POST /v1/sleep (forced, deterministic)
    let report: Value = ureq::post(&format!("{base}/v1/sleep"))
        .set("Authorization", "Bearer sleep-secret")
        .send_json(json!({
            "namespace": ns,
            "horizon": "daily",
            "trigger": "manual",
            "force": true,
            "use_llm": false,
            "now": "2026-08-06T10:00:00Z"
        }))
        .expect("POST /v1/sleep")
        .into_json()
        .expect("parse sleep report");
    assert_eq!(report["status"], "completed", "{report}");
    let cycle_id = report["cycle_id"].as_str().expect("cycle id").to_string();
    assert!(
        report["insights_discovered"]
            .as_array()
            .map(|a| a.iter().any(|i| i["kind"] == "schedule_conflict"))
            .unwrap_or(false),
        "expected a schedule conflict insight: {report}"
    );

    // 4. GET /v1/sleep/history
    let history: Value = ureq::get(&format!("{base}/v1/sleep/history?namespace={ns}&limit=5"))
        .set("Authorization", "Bearer sleep-secret")
        .call()
        .expect("GET /v1/sleep/history")
        .into_json()
        .expect("parse history");
    assert!(
        history.as_array().map(|a| a.iter().any(|c| c["cycle_id"] == cycle_id)).unwrap_or(false),
        "history must include the cycle: {history}"
    );

    // 5. GET /v1/sleep/lessons
    let _lessons: Value = ureq::get(&format!("{base}/v1/sleep/lessons?namespace={ns}&limit=10"))
        .set("Authorization", "Bearer sleep-secret")
        .call()
        .expect("GET /v1/sleep/lessons")
        .into_json()
        .expect("parse lessons");

    // 6. GET /v1/sleep/briefing
    let briefing: Value = ureq::get(&format!("{base}/v1/sleep/briefing?namespace={ns}"))
        .set("Authorization", "Bearer sleep-secret")
        .call()
        .expect("GET /v1/sleep/briefing")
        .into_json()
        .expect("parse briefing");
    assert!(briefing["briefing"].is_object(), "briefing must be present: {briefing}");

    // 7. GET /v1/sleep/insights
    let insights: Value = ureq::get(&format!("{base}/v1/sleep/insights?namespace={ns}&limit=20"))
        .set("Authorization", "Bearer sleep-secret")
        .call()
        .expect("GET /v1/sleep/insights")
        .into_json()
        .expect("parse insights");
    assert!(
        insights.as_array().map(|a| !a.is_empty()).unwrap_or(false),
        "insights must be persisted: {insights}"
    );

    // 8. POST /v1/sleep/rollback
    let rollback: Value = ureq::post(&format!("{base}/v1/sleep/rollback"))
        .set("Authorization", "Bearer sleep-secret")
        .send_json(json!({ "cycle_id": cycle_id }))
        .expect("POST /v1/sleep/rollback")
        .into_json()
        .expect("parse rollback");
    assert_eq!(rollback["rolled_back"], true, "{rollback}");

    // 9. GET /metrics exposes the sleep gauges.
    let metrics = ureq::get(&format!("{base}/metrics"))
        .set("Authorization", "Bearer sleep-secret")
        .call()
        .expect("GET /metrics")
        .into_string()
        .expect("metrics body");
    for gauge in [
        "memory_arch_sleep_cycles_total",
        "memory_arch_sleep_lessons_active",
        "memory_arch_sleep_insights_total",
    ] {
        assert!(metrics.contains(gauge), "missing metric {gauge}:\n{metrics}");
    }

    // 10. Python SDK: exercise all 8 sleep_* methods against the live server.
    let sdk_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("sdk")
        .join("python");
    assert!(sdk_dir.join("memory_arch_client.py").exists(), "python SDK missing at {sdk_dir:?}");
    let tmp = tempfile::tempdir().expect("create temp dir");
    let script_path = tmp.path().join("sleep_sdk_e2e.py");
    let script = r#"
import json
import os
import sys

sys.path.insert(0, os.environ["MEMORY_ARCH_SDK"])
from memory_arch_client import MemoryArchClient

base_url = sys.argv[1]
api_key = sys.argv[2]
namespace = "sleep-sdk"

client = MemoryArchClient(base_url=base_url, api_key=api_key, namespace=namespace)

sched = client.sleep_schedule_get()
assert sched["config"]["namespace"] == namespace, sched

updated = client.sleep_schedule_set(idle_minutes=15, enabled=True)
assert updated["config"]["idle_minutes"] == 15, updated

client.ingest("Team conference on 2026-09-10 in Berlin", session_id="sdk-a", shelf_hint="work/projects")
client.ingest("Flight booked for 2026-09-10 to Lisbon", session_id="sdk-b", shelf_hint="plans/trips")

report = client.sleep_run(force=True, use_llm=False)
assert report["status"] == "completed", report
cycle_id = report["cycle_id"]

history = client.sleep_history(limit=5)
assert any(c["cycle_id"] == cycle_id for c in history), history

lessons = client.sleep_lessons(limit=10)
assert isinstance(lessons, list), lessons

briefing = client.sleep_briefing()
assert isinstance(briefing.get("briefing"), dict), briefing

insights = client.sleep_insights(limit=20)
assert isinstance(insights, list), insights

rolled = client.sleep_rollback(cycle_id)
assert rolled["rolled_back"] is True, rolled

print(json.dumps({"ok": True}))
"#;
    std::fs::write(&script_path, script).expect("write sleep sdk script");

    let python = if Command::new("python").arg("--version").output().is_ok() {
        "python"
    } else {
        "python3"
    };
    let output = Command::new(python)
        .arg(&script_path)
        .arg(&base)
        .arg("sleep-secret")
        .env("MEMORY_ARCH_SDK", &sdk_dir)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("spawn python subprocess");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "python sleep SDK e2e failed (status {:?})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
    assert!(stdout.contains("\"ok\": true"), "unexpected python sleep SDK stdout: {stdout}");

    // 11. sleep_cron.py --mode http against the live server.
    let cron_script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("sleep_cron.py");
    assert!(cron_script.exists(), "sleep_cron.py missing at {cron_script:?}");
    let cron_out = Command::new(python)
        .arg(&cron_script)
        .arg("--mode")
        .arg("http")
        .arg("--url")
        .arg(&base)
        .arg("--api-key")
        .arg("sleep-secret")
        .arg("--namespace")
        .arg("sleep-cron")
        .arg("--force")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("spawn sleep_cron subprocess");
    let cron_stdout = String::from_utf8_lossy(&cron_out.stdout);
    let cron_stderr = String::from_utf8_lossy(&cron_out.stderr);
    assert!(
        cron_out.status.success(),
        "sleep_cron.py failed (status {:?})\nstdout:\n{cron_stdout}\nstderr:\n{cron_stderr}",
        cron_out.status
    );
    let cron_json: Value =
        serde_json::from_str(cron_stdout.trim()).expect("sleep_cron must emit a JSON report");
    assert!(
        cron_json.get("status").and_then(|v| v.as_str()).is_some(),
        "cron report must carry a status: {cron_json}"
    );

    server.shutdown();
}
