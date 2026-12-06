use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use serde_json::{json, Value};

fn send_rpc<W: Write, R: BufRead>(stdin: &mut W, stdout: &mut R, req: &Value) -> Value {
    let line = serde_json::to_string(req).expect("serialize JSON-RPC request");
    writeln!(stdin, "{line}").expect("write JSON-RPC request to mcp-serve");
    stdin.flush().expect("flush stdin");

    let mut resp_line = String::new();
    let n = stdout
        .read_line(&mut resp_line)
        .expect("read JSON-RPC response from mcp-serve");
    assert!(n > 0, "expected non-empty JSON-RPC response line");

    let resp: Value = serde_json::from_str(&resp_line).expect("parse JSON-RPC response");
    assert_eq!(resp["jsonrpc"], "2.0");
    assert_eq!(resp["id"], req["id"]);
    resp
}

fn call_tool<W: Write, R: BufRead>(
    stdin: &mut W,
    stdout: &mut R,
    id: u64,
    name: &str,
    arguments: Value,
) -> Value {
    let resp = send_rpc(
        stdin,
        stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments,
            }
        }),
    );
    let text = resp["result"]["content"][0]["text"]
        .as_str()
        .expect("tools/call response must include result.content[0].text");
    serde_json::from_str(text).expect("tool output text must be valid JSON")
}

#[test]
fn mcp_stdio_server_e2e_protocol_and_working_memory() {
    let tmp = tempfile::tempdir().expect("create temp dir");
    let db_path = tmp.path().join("e2e_mcp.sqlite");

    let mut child = Command::new(env!("CARGO_BIN_EXE_memory-arch"))
        .arg("--db")
        .arg(&db_path)
        .arg("--offline")
        .arg("mcp-serve")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn memory-arch mcp-serve");

    let mut stdin = child.stdin.take().expect("take child stdin");
    let stdout_pipe = child.stdout.take().expect("take child stdout");
    let mut stdout = BufReader::new(stdout_pipe);

    // 1. initialize
    let init = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "e2e-test", "version": "0.1.0" }
            }
        }),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "memory-arch");

    // 2. tools/list
    let listed = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }),
    );
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("tools/list must return tools array");
    let names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for expected in [
        "memory_ingest",
        "memory_recall",
        "memory_immediate",
        "memory_self",
        "memory_catalog",
        "memory_timeline",
        "memory_lineage",
        "memory_forget",
        "memory_stats",
        "memory_consolidate",
        "memory_entities",
    ] {
        assert!(
            names.contains(&expected),
            "missing tool '{expected}' in tools/list: {names:?}"
        );
    }

    // 3. Assistant asks an open booking proposal
    let offer = call_tool(
        &mut stdin,
        &mut stdout,
        3,
        "memory_ingest",
        json!({
            "text": "Would you like me to book a table at Osteria Mozza at 8pm tonight?",
            "role": "assistant",
            "speaker": "assistant",
            "session_id": "mcp-e2e"
        }),
    );
    assert!(offer.get("encounter_id").is_some());

    // 4. User replies "ok" in the same session -> bound as confirmed
    let ack = call_tool(
        &mut stdin,
        &mut stdout,
        4,
        "memory_ingest",
        json!({
            "text": "ok",
            "role": "user",
            "speaker": "alex",
            "session_id": "mcp-e2e"
        }),
    );
    assert_eq!(ack["proposal_resolution"], "confirmed");
    let bound = ack["bound_context"]
        .as_str()
        .expect("bound_context must be present");
    assert!(bound.contains("Osteria Mozza"), "bound_context={bound}");

    // 5. User ingests deploy ticket, then "ok" with NO open proposal -> "ok" skipped as noise
    let ticket = call_tool(
        &mut stdin,
        &mut stdout,
        5,
        "memory_ingest",
        json!({
            "text": "Deploy ticket ENG-9001 goes live Friday",
            "role": "user",
            "speaker": "alex",
            "session_id": "mcp-e2e"
        }),
    );
    let ticket_id = ticket["encounter_id"]
        .as_str()
        .expect("ticket encounter_id")
        .to_string();

    let noise = call_tool(
        &mut stdin,
        &mut stdout,
        6,
        "memory_ingest",
        json!({
            "text": "ok",
            "role": "user",
            "speaker": "alex",
            "session_id": "mcp-e2e"
        }),
    );
    assert_eq!(noise["tier"], "noise");
    assert!(noise["proposal_resolution"].is_null());

    // 6. Recall Osteria Mozza and ENG-9001
    let rec_booking = call_tool(
        &mut stdin,
        &mut stdout,
        7,
        "memory_recall",
        json!({ "query": "Osteria Mozza" }),
    );
    let booking_rendered = rec_booking["rendered"].as_str().unwrap_or("");
    assert!(
        booking_rendered.contains("Osteria Mozza"),
        "expected Osteria Mozza in recall: {booking_rendered}"
    );

    let rec_ticket = call_tool(
        &mut stdin,
        &mut stdout,
        8,
        "memory_recall",
        json!({ "query": "ENG-9001" }),
    );
    let ticket_rendered = rec_ticket["rendered"].as_str().unwrap_or("");
    assert!(
        ticket_rendered.contains("Deploy ticket ENG-9001 goes live Friday"),
        "expected ENG-9001 exact quote in recall: {ticket_rendered}"
    );

    // 7. memory_timeline, memory_catalog, memory_forget, memory_stats
    let timeline = call_tool(
        &mut stdin,
        &mut stdout,
        9,
        "memory_timeline",
        json!({ "session_id": "mcp-e2e", "limit": 20 }),
    );
    let tl_arr = timeline
        .as_array()
        .expect("memory_timeline must return JSON array");
    assert_eq!(tl_arr.len(), 4);

    let catalog = call_tool(&mut stdin, &mut stdout, 10, "memory_catalog", json!({}));
    assert!(
        !catalog
            .as_array()
            .expect("memory_catalog must return JSON array")
            .is_empty()
    );

    let forgotten = call_tool(
        &mut stdin,
        &mut stdout,
        11,
        "memory_forget",
        json!({ "id": ticket_id }),
    );
    assert_eq!(forgotten["deleted"], true);

    let stats = call_tool(&mut stdin, &mut stdout, 12, "memory_stats", json!({}));
    assert_eq!(stats["total_encounters"].as_u64(), Some(3));
    assert!(stats["noise_skipped"].as_u64().unwrap_or(0) >= 1);

    let imm = call_tool(
        &mut stdin,
        &mut stdout,
        13,
        "memory_immediate",
        json!({ "limit": 5 }),
    );
    assert!(imm.as_array().is_some_and(|a| !a.is_empty()));

    let self_snap = call_tool(
        &mut stdin,
        &mut stdout,
        14,
        "memory_self",
        json!({ "limit": 4 }),
    );
    assert!(self_snap.get("rendered").is_some());

    // 8. v3: AgentOpinion + Namespace isolation over MCP stdio JSON-RPC
    let op_ingest = call_tool(
        &mut stdin,
        &mut stdout,
        15,
        "memory_ingest",
        json!({
            "text": "I strongly prefer explicit error handling in Rust services",
            "role": "assistant",
            "speaker": "agent",
            "session_id": "mcp-ns-session",
            "namespace": "mcp_user",
            "perspective": "agent_opinion"
        }),
    );
    assert!(op_ingest.get("encounter_id").is_some());

    let secret_ingest = call_tool(
        &mut stdin,
        &mut stdout,
        16,
        "memory_ingest",
        json!({
            "text": "MCP_SECRET_TOKEN_99 belongs strictly to mcp_user",
            "role": "user",
            "speaker": "alice",
            "session_id": "mcp-ns-session",
            "namespace": "mcp_user"
        }),
    );
    assert!(secret_ingest.get("encounter_id").is_some());

    let self_ns = call_tool(
        &mut stdin,
        &mut stdout,
        17,
        "memory_self",
        json!({ "namespace": "mcp_user", "cue": "Rust", "limit": 4 }),
    );
    let opinions = self_ns["opinions"]
        .as_array()
        .expect("memory_self must return opinions array");
    assert!(
        opinions
            .iter()
            .any(|o| o["text"].as_str().unwrap_or("").contains("explicit error handling")),
        "expected AgentOpinion in memory_self for mcp_user: {self_ns}"
    );

    let imm_ns = call_tool(
        &mut stdin,
        &mut stdout,
        18,
        "memory_immediate",
        json!({ "namespace": "mcp_user", "window_secs": 1800, "limit": 8 }),
    );
    let imm_arr = imm_ns.as_array().expect("memory_immediate must return JSON array");
    assert!(
        imm_arr
            .iter()
            .any(|c| c["text"].as_str().unwrap_or("").contains("MCP_SECRET_TOKEN_99")),
        "expected recent turn in memory_immediate for mcp_user: {imm_ns}"
    );

    // Verify namespace isolation: `other_ns` cannot see `mcp_user`'s secret or opinion
    let other_recall = call_tool(
        &mut stdin,
        &mut stdout,
        19,
        "memory_recall",
        json!({ "query": "MCP_SECRET_TOKEN_99", "namespace": "other_ns" }),
    );
    assert!(
        !other_recall["rendered"]
            .as_str()
            .unwrap_or("")
            .contains("MCP_SECRET_TOKEN_99"),
        "mcp_user secret leaked into other_ns recall: {other_recall}"
    );
    let other_imm = call_tool(
        &mut stdin,
        &mut stdout,
        20,
        "memory_immediate",
        json!({ "namespace": "other_ns", "window_secs": 1800, "limit": 8 }),
    );
    assert!(
        other_imm.as_array().is_some_and(|a| a.is_empty()),
        "mcp_user leaked into other_ns immediate: {other_imm}"
    );
    let other_self = call_tool(
        &mut stdin,
        &mut stdout,
        21,
        "memory_self",
        json!({ "namespace": "other_ns", "cue": "Rust", "limit": 4 }),
    );
    assert!(
        other_self["opinions"].as_array().is_some_and(|a| a.is_empty()),
        "mcp_user opinion leaked into other_ns self: {other_self}"
    );

    // Cleanly close stdin and wait for exit code 0
    drop(stdin);
    let status = child.wait().expect("wait for mcp-serve child");
    assert!(status.success(), "mcp-serve exited with {status}");
}

#[test]
fn mcp_v4_persona_intentions_proactive_attachments_and_recall() {
    let tmp = tempfile::tempdir().expect("create temp dir");
    let db_path = tmp.path().join("e2e_mcp_v4.sqlite");

    let mut child = Command::new(env!("CARGO_BIN_EXE_memory-arch"))
        .arg("--db")
        .arg(&db_path)
        .arg("--offline")
        .arg("mcp-serve")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn memory-arch mcp-serve");

    let mut stdin = child.stdin.take().expect("take child stdin");
    let stdout_pipe = child.stdout.take().expect("take child stdout");
    let mut stdout = BufReader::new(stdout_pipe);

    let init = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "e2e-v4", "version": "0.1.0" }
            }
        }),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "memory-arch");

    let listed = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
    );
    let names: Vec<&str> = listed["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for expected in [
        "memory_persona_get",
        "memory_persona_set",
        "memory_proactive",
        "memory_add_intention",
        "memory_ingest_document",
        "memory_ingest_conversation",
        "memory_sleep_run",
        "memory_sleep_history",
        "memory_sleep_lessons",
        "memory_sleep_rollback",
        "memory_sleep_schedule_get",
        "memory_sleep_schedule_set",
        "memory_sleep_briefing",
        "memory_sleep_insights",
    ] {
        assert!(
            names.contains(&expected),
            "missing tool '{expected}' in tools/list: {names:?}"
        );
    }
    assert_eq!(
        names.len(),
        25,
        "expected 25 MCP tools after v6 sleep surface: {names:?}"
    );

    // 1. Persona set + get round-trip with a rendered system prompt.
    let cfg = call_tool(
        &mut stdin,
        &mut stdout,
        3,
        "memory_persona_set",
        json!({
            "namespace": "mcp_v4",
            "preset": "sharp_engineer",
            "name": "Ada",
            "traits": { "proactivity": 0.90 }
        }),
    );
    assert_eq!(cfg["archetype"], "sharp_engineer");
    assert_eq!(cfg["name"], "Ada");

    let packet = call_tool(
        &mut stdin,
        &mut stdout,
        4,
        "memory_persona_get",
        json!({ "namespace": "mcp_v4", "cue": "deploy" }),
    );
    assert_eq!(packet["config"]["name"], "Ada");
    let system_prompt = packet["system_prompt"]
        .as_str()
        .expect("memory_persona_get must include system_prompt");
    assert!(
        system_prompt.contains("[LIVING PERSONA: Ada | archetype=sharp_engineer"),
        "unexpected system prompt: {system_prompt}"
    );

    // 2. Manual intention registration.
    let intention = call_tool(
        &mut stdin,
        &mut stdout,
        5,
        "memory_add_intention",
        json!({
            "title": "Book the Kyoto ryokan",
            "trigger_terms": ["kyoto", "ryokan"],
            "urgency": "high",
            "namespace": "mcp_v4"
        }),
    );
    let intention_id = intention["id"]
        .as_str()
        .expect("intention id")
        .to_string();

    // 3. Ingest with attachments that also auto-extracts a Safety allergy intention.
    let ingest = call_tool(
        &mut stdin,
        &mut stdout,
        6,
        "memory_ingest",
        json!({
            "text": "The allergen report confirms a severe allergy to shellfish and tree nuts",
            "role": "user",
            "speaker": "alice",
            "session_id": "mcp-v4",
            "namespace": "mcp_v4",
            "attachments": [{
                "uri": "file:///reports/allergy.pdf",
                "mime_type": "application/pdf",
                "content": "IgE panel: shellfish and tree nuts"
            }]
        }),
    );
    let encounter_id = ingest["encounter_id"]
        .as_str()
        .expect("encounter id")
        .to_string();

    // 4. Proactive alerts surface both Safety and the manual High intention.
    let alerts = call_tool(
        &mut stdin,
        &mut stdout,
        7,
        "memory_proactive",
        json!({
            "cue": "Recommend a seafood dinner menu and plan the Kyoto ryokan",
            "namespace": "mcp_v4",
            "limit": 10
        }),
    );
    let alert_arr = alerts.as_array().expect("memory_proactive must return array");
    assert!(
        alert_arr.iter().any(|a| a["urgency"] == "safety"),
        "expected Safety allergy alert: {alerts}"
    );
    assert!(
        alert_arr
            .iter()
            .any(|a| a["intention_id"].as_str() == Some(intention_id.as_str())),
        "expected manual High intention alert: {alerts}"
    );

    // 5. Recall returns proactive_alerts plus attachment metadata.
    let recall = call_tool(
        &mut stdin,
        &mut stdout,
        8,
        "memory_recall",
        json!({
            "query": "allergen report shellfish",
            "namespace": "mcp_v4",
            "include_historical": true
        }),
    );
    assert!(
        recall["proactive_alerts"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "expected proactive_alerts in recall: {recall}"
    );

    let mut attachment_found = false;
    for bucket in ["cards", "immediate"] {
        if let Some(cards) = recall[bucket].as_array() {
            for card in cards {
                if card["id"].as_str() != Some(encounter_id.as_str()) {
                    continue;
                }
                if let Some(attachments) = card["attachments"].as_array() {
                    if attachments
                        .iter()
                        .any(|a| a["uri"] == "file:///reports/allergy.pdf")
                    {
                        attachment_found = true;
                    }
                }
            }
        }
    }
    assert!(
        attachment_found,
        "attachment metadata missing from recall: {recall}"
    );

    // 6. Sleep-consolidation and entity profiles are exposed over MCP stdio.
    let consolidation = call_tool(
        &mut stdin,
        &mut stdout,
        20,
        "memory_consolidate",
        json!({ "namespace": "mcp_v4" }),
    );
    assert!(
        consolidation.get("bridges_created").is_some(),
        "memory_consolidate must return a ConsolidationReport: {consolidation}"
    );

    let entities = call_tool(
        &mut stdin,
        &mut stdout,
        21,
        "memory_entities",
        json!({ "namespace": "mcp_v4", "limit": 10 }),
    );
    assert!(
        entities.is_array(),
        "memory_entities must return a JSON array: {entities}"
    );

    // 7. v5.1 ingress tools over real stdio JSON-RPC.
    let doc = call_tool(
        &mut stdin,
        &mut stdout,
        22,
        "memory_ingest_document",
        json!({
            "text": format!(
                "# Helios runbook\n\n{}",
                "Operations review covered staffing and logistics. ".repeat(80)
            ),
            "title": "Helios runbook",
            "namespace": "mcp_v51",
            "session_id": "mcp-v51-doc",
            "source_uri": "file:///docs/helios.md",
            "chunk_target_chars": 600,
            "chunk_max_chars": 900
        }),
    );
    assert_eq!(doc["action"], "chunked", "memory_ingest_document: {doc}");
    assert!(
        doc["chunks_created"].as_u64().unwrap_or(0) >= 2,
        "expected multiple chunks: {doc}"
    );

    let conv = call_tool(
        &mut stdin,
        &mut stdout,
        23,
        "memory_ingest_conversation",
        json!({
            "transcript": "Caroline: I run a sourdough bakery in Denver.\n\
                           Melanie: I practice emergency medicine in Seattle.",
            "namespace": "mcp_v51",
            "session_id": "mcp-v51-conv"
        }),
    );
    assert!(
        conv["turns_processed"].as_u64().unwrap_or(0) >= 2,
        "memory_ingest_conversation transcript: {conv}"
    );
    assert_eq!(
        conv["reports"].as_array().map(|a| a.len()).unwrap_or(0),
        conv["turns_processed"].as_u64().unwrap_or(99) as usize,
        "{conv}"
    );

    let conv_turns = call_tool(
        &mut stdin,
        &mut stdout,
        24,
        "memory_ingest_conversation",
        json!({
            "turns": [
                { "text": "I finally bought a road bike for weekend rides", "speaker": "alex" }
            ],
            "namespace": "mcp_v51",
            "session_id": "mcp-v51-conv-2"
        }),
    );
    assert_eq!(conv_turns["turns_processed"], 1, "{conv_turns}");

    // --- v6 sleep surface over stdio JSON-RPC ---
    let sched_set = call_tool(
        &mut stdin,
        &mut stdout,
        30,
        "memory_sleep_schedule_set",
        json!({
            "namespace": "mcp_v6",
            "idle_minutes": 20,
            "preferred_quiet_start_hour": 1,
            "preferred_quiet_end_hour": 6
        }),
    );
    assert_eq!(sched_set["config"]["idle_minutes"], 20, "{sched_set}");

    let sched_get = call_tool(
        &mut stdin,
        &mut stdout,
        31,
        "memory_sleep_schedule_get",
        json!({ "namespace": "mcp_v6" }),
    );
    assert_eq!(sched_get["config"]["idle_minutes"], 20, "{sched_get}");
    assert!(sched_get.get("profile").is_some(), "{sched_get}");

    // Two cross-shelf schedule commitments on the same date.
    let _ = call_tool(
        &mut stdin,
        &mut stdout,
        32,
        "memory_ingest",
        json!({
            "text": "Board meeting on 2026-08-20 at the Berlin office",
            "role": "user",
            "speaker": "alex",
            "session_id": "mcp-v6-a",
            "namespace": "mcp_v6",
            "at": "2026-08-06T09:00:00Z",
            "shelf_hint": "work/projects"
        }),
    );
    let _ = call_tool(
        &mut stdin,
        &mut stdout,
        33,
        "memory_ingest",
        json!({
            "text": "Flight booked for 2026-08-20 to Lisbon",
            "role": "user",
            "speaker": "alex",
            "session_id": "mcp-v6-b",
            "namespace": "mcp_v6",
            "at": "2026-08-06T09:01:00Z",
            "shelf_hint": "plans/trips"
        }),
    );

    let sleep_run = call_tool(
        &mut stdin,
        &mut stdout,
        34,
        "memory_sleep_run",
        json!({
            "namespace": "mcp_v6",
            "horizon": "daily",
            "trigger": "manual",
            "force": true,
            "use_llm": false,
            "now": "2026-08-06T10:00:00Z"
        }),
    );
    assert_eq!(sleep_run["status"], "completed", "{sleep_run}");
    let cycle_id = sleep_run["cycle_id"].as_str().expect("cycle id").to_string();
    assert!(
        sleep_run["insights_discovered"]
            .as_array()
            .map(|a| a.iter().any(|i| i["kind"] == "schedule_conflict"))
            .unwrap_or(false),
        "expected a schedule conflict insight: {sleep_run}"
    );

    let hist = call_tool(
        &mut stdin,
        &mut stdout,
        35,
        "memory_sleep_history",
        json!({ "namespace": "mcp_v6", "limit": 5 }),
    );
    assert!(
        hist.as_array()
            .map(|a| a.iter().any(|c| c["cycle_id"] == cycle_id.as_str()))
            .unwrap_or(false),
        "history must include the cycle: {hist}"
    );

    let lessons = call_tool(
        &mut stdin,
        &mut stdout,
        36,
        "memory_sleep_lessons",
        json!({ "namespace": "mcp_v6", "limit": 10 }),
    );
    assert!(lessons.is_array(), "{lessons}");

    let briefing = call_tool(
        &mut stdin,
        &mut stdout,
        37,
        "memory_sleep_briefing",
        json!({ "namespace": "mcp_v6" }),
    );
    assert!(briefing["briefing"].is_object(), "{briefing}");

    let insights = call_tool(
        &mut stdin,
        &mut stdout,
        38,
        "memory_sleep_insights",
        json!({ "namespace": "mcp_v6", "limit": 20 }),
    );
    assert!(
        insights.as_array().map(|a| !a.is_empty()).unwrap_or(false),
        "insights must be persisted: {insights}"
    );

    let rollback = call_tool(
        &mut stdin,
        &mut stdout,
        39,
        "memory_sleep_rollback",
        json!({ "cycle_id": cycle_id }),
    );
    assert_eq!(rollback["rolled_back"], true, "{rollback}");

    drop(stdin);
    let status = child.wait().expect("wait for mcp-serve child");
    assert!(status.success(), "mcp-serve exited with {status}");
}

