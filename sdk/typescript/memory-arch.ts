export type MemoryPerspective =
  | "user"
  | "agent"
  | "agent_thought"
  | "agent_opinion"
  | "shared_bond";

export type MemoryTier = "noise" | "passing" | "standard" | "core";

export type MemoryKind =
  | "preference"
  | "fact"
  | "episode"
  | "commitment"
  | "relationship"
  | "rule"
  | "passing_detail";

export type RecallPath =
  | "direct_address"
  | "fast_local"
  | "jev_speculative_one_pass"
  | "jev_hierarchical"
  | "jev_reranked";

export type ProposalResolution = "confirmed" | "declined" | "modified" | "unrelated";

export type SecretPolicy = "redact" | "block" | "allow";

export type DedupMode = "reinforce" | "exact_only" | "off";

export type IngestAction =
  | "created"
  | "reinforced"
  | "idempotent_replay"
  | "blocked"
  | "chunked"
  | "noise_skipped";

export interface CorefBinding {
  mention: string;
  referent: string;
}

export interface AttachmentInput {
  name?: string;
  mime_type?: string;
  content?: string;
  url?: string;
  metadata?: Record<string, unknown>;
}

export interface TurnInput {
  text: string;
  role?: "user" | "assistant" | "tool" | string;
  speaker?: string;
  session_id?: string;
  namespace?: string;
  perspective?: MemoryPerspective;
  causal_parent_id?: string;
  at?: string;
  shelf_hint?: string;
  attachments?: AttachmentInput[];
  embedding?: number[];
  async_write?: boolean;
  idempotency_key?: string;
  auto_chunk?: boolean;
  secret_policy?: SecretPolicy;
  dedup_mode?: DedupMode;
}

export interface DocumentInput {
  text: string;
  title?: string;
  speaker?: string;
  role?: string;
  session_id?: string;
  namespace?: string;
  at?: string;
  shelf_hint?: string;
  source_uri?: string;
  secret_policy?: SecretPolicy;
  chunk_target_chars?: number;
  chunk_max_chars?: number;
  overlap_sentences?: number;
}

export interface ConversationInput {
  turns?: TurnInput[];
  transcript?: string;
  session_id?: string;
  namespace?: string;
  at?: string;
  secret_policy?: SecretPolicy;
  dedup_mode?: DedupMode;
  auto_chunk?: boolean;
  consolidate?: boolean;
}

export interface ConversationIngestReport {
  reports: IngestReport[];
  turns_processed: number;
  created: number;
  reinforced: number;
  idempotent_replays: number;
  noise_skipped: number;
  blocked: number;
  secrets_redacted: number;
  corefs_resolved: number;
  superseded_count: number;
  chunks_created: number;
  consolidation?: ConsolidationReport | null;
  elapsed_ms: number;
}

export interface IngestReport {
  encounter_id: string;
  tier: MemoryTier;
  kind: MemoryKind;
  salience: number;
  shelves: string[];
  used_jev: boolean;
  superseded_ids: string[];
  proposal_resolution?: ProposalResolution | null;
  bound_context?: string | null;
  facets_created: number;
  elapsed_ms: number;
  queued?: boolean;
  job_id?: string;
  action?: IngestAction;
  dedup_of?: string | null;
  mention_count?: number;
  redacted_secrets?: string[];
  coref_resolutions?: CorefBinding[];
  resolved_context?: string | null;
  chunks_created?: number;
  child_encounter_ids?: string[];
}

export interface RecallOptions {
  limit?: number;
  namespace?: string;
  scope_path?: string;
  include_historical?: boolean;
  include_passing?: boolean;
  include_self?: boolean;
  immediate_window_secs?: number | null;
  max_tokens?: number | null;
  force_jev?: boolean;
  at?: string;
  query_embedding?: number[];
}

export interface RecallCard {
  id: string;
  text: string;
  speaker: string;
  role: string;
  namespace: string;
  perspective: MemoryPerspective;
  recorded_at: string;
  tier: MemoryTier;
  kind: MemoryKind;
  shelves: string[];
  score: number;
  active: boolean;
  superseded_by?: string | null;
  parent_encounter_id?: string | null;
  bound_context?: string | null;
  active_facets: string[];
  anchored_dates?: string[];
  resolved_context?: string | null;
  mention_count?: number;
}

export interface RecallResult {
  query: string;
  path: RecallPath;
  routed_shelves: string[];
  cards: RecallCard[];
  immediate: RecallCard[];
  emergent_self: RecallCard[];
  used_jev: boolean;
  jev_calls: number;
  elapsed_ms: number;
  rendered?: string;
}

export interface EmergentSelfSnapshot {
  identity: RecallCard[];
  opinions: RecallCard[];
  recent_thoughts: RecallCard[];
  shared_bond: RecallCard[];
  rendered: string;
}

export interface Shelf {
  path: string;
  vault_slug: string;
  slug: string;
  description: string;
  item_count: number;
}

export interface Vault {
  slug: string;
  title: string;
  description: string;
  shelves: Shelf[];
}

export interface HealthResponse {
  status: string;
  engine: string;
  version: string;
}

export interface PersonalityConfig {
  namespace?: string;
  name?: string;
  system_prompt?: string;
  tone?: string;
  traits?: string[];
  values?: string[];
  boundaries?: string[];
  [key: string]: unknown;
}

export interface ProspectiveIntention {
  id?: string;
  intention_id?: string;
  title: string;
  trigger_terms?: string[];
  urgency?: string;
  due_at?: string | null;
  status?: string;
  namespace?: string;
  created_at?: string;
  resolved_at?: string | null;
  [key: string]: unknown;
}

export interface AddIntentionOptions {
  trigger_terms?: string[];
  urgency?: string;
  due_at?: string;
  namespace?: string;
}

export interface ProactiveAlert {
  intention_id?: string;
  title: string;
  message?: string;
  urgency?: string;
  score?: number;
  matched_terms?: string[];
  due_at?: string | null;
  [key: string]: unknown;
}

export interface LibraryStats {
  total_encounters: number;
  active_memories: number;
  active_facets: number;
  noise_skipped: number;
  passing_memories: number;
  core_memories: number;
  vaults: number;
  shelves: number;
  jev_live_calls: number;
  jev_cache_hits: number;
  jev_input_tokens: number;
  jev_estimated_cost_usd: number;
  avg_jev_latency_ms: number;
  embedded_memories: number;
  consolidated_bridges: number;
  entity_profiles: number;
  duplicates_reinforced: number;
  secrets_redacted: number;
  secrets_blocked: number;
  corefs_resolved: number;
  offline_supersedes: number;
  chunks_created: number;
}

export interface FlushResult {
  flushed: boolean;
  pending_async_jobs: number;
  completed_async_jobs: number;
  [key: string]: unknown;
}

export interface BackupResult {
  path: string;
  bytes_written?: number;
  ok?: boolean;
  [key: string]: unknown;
}

export interface EntityProfile {
  namespace: string;
  entity: string;
  mention_count: number;
  summary_facts: string[];
  linked_encounter_ids: string[];
  updated_at: string;
}

export interface ConsolidationReport {
  namespaces_processed: number;
  encounters_scanned: number;
  bridges_created: number;
  synapses_reinforced: number;
  entity_profiles_updated: number;
  elapsed_ms: number;
}

export interface IngestBatchResult {
  reports: IngestReport[];
  count: number;
  elapsed_ms: number;
}

export interface MemoryArchClientOptions {
  baseUrl?: string;
  apiKey?: string;
  namespace?: string;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
}

export class MemoryArchError extends Error {
  readonly status: number | null;
  readonly payload: unknown;

  constructor(message: string, status: number | null = null, payload: unknown = null) {
    super(status !== null ? `HTTP ${status}: ${message}` : message);
    this.name = "MemoryArchError";
    this.status = status;
    this.payload = payload;
  }
}

export class MemoryArchClient {
  readonly baseUrl: string;
  readonly apiKey?: string;
  readonly namespace: string;
  readonly timeoutMs: number;
  private readonly fetchImpl: typeof fetch;

  constructor(options: MemoryArchClientOptions = {}) {
    const cleaned = (options.baseUrl ?? "http://127.0.0.1:7742").replace(/\/+$/, "");
    if (!cleaned) {
      throw new Error("baseUrl must be a non-empty HTTP(S) URL");
    }
    this.baseUrl = cleaned;
    this.apiKey = options.apiKey;
    this.namespace = options.namespace ?? "default";
    this.timeoutMs = options.timeoutMs ?? 15_000;
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  }

  private resolveNamespace(namespace?: string): string | undefined {
    const resolved = namespace ?? this.namespace;
    return resolved ? resolved : undefined;
  }

  private buildUrl(path: string, query?: Record<string, string | number | boolean | undefined>): string {
    const base = `${this.baseUrl}${path}`;
    if (!query) return base;
    const params = new URLSearchParams();
    for (const [k, v] of Object.entries(query)) {
      if (v !== undefined && v !== null) {
        params.set(k, String(v));
      }
    }
    const qs = params.toString();
    return qs ? `${base}?${qs}` : base;
  }

  private async request<T>(
    method: string,
    path: string,
    options: {
      query?: Record<string, string | number | boolean | undefined>;
      body?: unknown;
      expectText?: boolean;
    } = {},
  ): Promise<T> {
    const url = this.buildUrl(path, options.query);
    const headers: Record<string, string> = {
      Accept: options.expectText ? "text/plain" : "application/json",
    };
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }
    let bodyStr: string | undefined;
    if (options.body !== undefined) {
      bodyStr = JSON.stringify(options.body);
      headers["Content-Type"] = "application/json; charset=utf-8";
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const resp = await this.fetchImpl(url, {
        method,
        headers,
        body: bodyStr,
        signal: controller.signal,
      });
      const raw = await resp.text();
      if (!resp.ok) {
        let parsed: unknown = raw;
        let msg = resp.statusText || "HTTP error";
        if (raw.trim()) {
          try {
            parsed = JSON.parse(raw);
            if (typeof parsed === "object" && parsed !== null && "error" in parsed) {
              msg = String((parsed as { error: unknown }).error);
            } else {
              msg = raw;
            }
          } catch {
            msg = raw;
          }
        }
        throw new MemoryArchError(msg, resp.status, parsed);
      }
      if (options.expectText) {
        return raw as unknown as T;
      }
      return (raw.trim() ? JSON.parse(raw) : {}) as T;
    } catch (err) {
      if (err instanceof MemoryArchError) throw err;
      throw new MemoryArchError(err instanceof Error ? err.message : String(err));
    } finally {
      clearTimeout(timer);
    }
  }

  health(): Promise<HealthResponse> {
    return this.request<HealthResponse>("GET", "/health");
  }

  metrics(): Promise<string> {
    return this.request<string>("GET", "/metrics", { expectText: true });
  }

  ingest(input: TurnInput): Promise<IngestReport> {
    const payload: TurnInput = {
      ...input,
      role: input.role ?? "user",
      speaker: input.speaker ?? "user",
      session_id: input.session_id ?? "default",
      namespace: this.resolveNamespace(input.namespace) ?? "default",
    };
    if (!payload.async_write) {
      delete payload.async_write;
    }
    return this.request<IngestReport>("POST", "/v1/ingest", { body: payload });
  }

  ingestDocument(input: DocumentInput): Promise<IngestReport> {
    const payload: DocumentInput = {
      ...input,
      speaker: input.speaker ?? "user",
      role: input.role ?? "user",
      session_id: input.session_id ?? "default",
      namespace: this.resolveNamespace(input.namespace) ?? "default",
    };
    return this.request<IngestReport>("POST", "/v1/ingest/document", { body: payload });
  }

  ingestConversation(input: ConversationInput): Promise<ConversationIngestReport> {
    const hasTranscript = typeof input.transcript === "string" && input.transcript.trim() !== "";
    if ((!input.turns || input.turns.length === 0) && !hasTranscript) {
      throw new Error("provide either non-empty 'turns' or a non-empty 'transcript'");
    }
    const payload: ConversationInput = {
      ...input,
      session_id: input.session_id ?? "default",
      namespace: this.resolveNamespace(input.namespace) ?? "default",
      consolidate: input.consolidate ?? false,
    };
    return this.request<ConversationIngestReport>("POST", "/v1/ingest/conversation", {
      body: payload,
    });
  }

  recall(query: string, options: RecallOptions = {}): Promise<RecallResult> {
    const payload: Record<string, unknown> = {
      query,
      limit: options.limit ?? 5,
      include_historical: options.include_historical ?? false,
      include_passing: options.include_passing ?? true,
      include_self: options.include_self ?? true,
      immediate_window_secs:
        options.immediate_window_secs === undefined ? 1800 : options.immediate_window_secs,
      force_jev: options.force_jev ?? false,
    };
    const ns = this.resolveNamespace(options.namespace);
    if (ns !== undefined) payload.namespace = ns;
    if (options.scope_path !== undefined) payload.scope_path = options.scope_path;
    if (options.max_tokens !== undefined) payload.max_tokens = options.max_tokens;
    if (options.at !== undefined) payload.at = options.at;
    if (options.query_embedding !== undefined) {
      payload.query_embedding = options.query_embedding;
    }
    return this.request<RecallResult>("POST", "/v1/recall", { body: payload });
  }

  ingestBatch(
    turns: TurnInput[],
    options: { async_write?: boolean } = {},
  ): Promise<IngestBatchResult> {
    const prepared = turns.map((input) => ({
      ...input,
      role: input.role ?? "user",
      speaker: input.speaker ?? "user",
      session_id: input.session_id ?? "default",
      namespace: this.resolveNamespace(input.namespace) ?? "default",
    }));
    const payload: Record<string, unknown> = { turns: prepared };
    if (options.async_write) payload.async_write = true;
    return this.request<IngestBatchResult>("POST", "/v1/ingest_batch", { body: payload });
  }

  consolidate(namespace?: string): Promise<ConsolidationReport> {
    const body: Record<string, unknown> = {};
    const ns = this.resolveNamespace(namespace);
    if (ns !== undefined) body.namespace = ns;
    return this.request<ConsolidationReport>("POST", "/v1/consolidate", { body });
  }

  entities(namespace?: string, limit = 20): Promise<EntityProfile[]> {
    return this.request<EntityProfile[]>("GET", "/v1/entities", {
      query: { namespace: this.resolveNamespace(namespace), limit },
    });
  }

  immediate(
    cue?: string,
    options: { namespace?: string; window_secs?: number; limit?: number } = {},
  ): Promise<RecallCard[]> {
    return this.request<RecallCard[]>("GET", "/v1/immediate", {
      query: {
        cue,
        namespace: this.resolveNamespace(options.namespace),
        window_secs: options.window_secs ?? 1800,
        limit: options.limit ?? 8,
      },
    });
  }

  emergentSelf(
    cue?: string,
    options: { namespace?: string; limit?: number } = {},
  ): Promise<EmergentSelfSnapshot> {
    return this.request<EmergentSelfSnapshot>("GET", "/v1/self", {
      query: {
        cue,
        namespace: this.resolveNamespace(options.namespace),
        limit: options.limit ?? 8,
      },
    });
  }

  getPersona(namespace?: string): Promise<PersonalityConfig> {
    return this.request<PersonalityConfig>("GET", "/v1/persona", {
      query: { namespace: this.resolveNamespace(namespace) },
    });
  }

  setPersona(config: PersonalityConfig): Promise<PersonalityConfig> {
    const payload: PersonalityConfig =
      config.namespace === undefined && this.namespace
        ? { namespace: this.namespace, ...config }
        : config;
    return this.request<PersonalityConfig>("PUT", "/v1/persona", { body: payload });
  }

  proactive(
    cue = "",
    options: { namespace?: string; limit?: number } = {},
  ): Promise<ProactiveAlert[]> {
    return this.request<ProactiveAlert[]>("GET", "/v1/proactive", {
      query: {
        cue: cue || undefined,
        namespace: this.resolveNamespace(options.namespace),
        limit: options.limit ?? 6,
      },
    });
  }

  addIntention(title: string, options: AddIntentionOptions = {}): Promise<ProspectiveIntention> {
    const payload: Record<string, unknown> = {
      title,
      urgency: options.urgency ?? "normal",
      namespace: this.resolveNamespace(options.namespace) ?? "default",
    };
    if (options.trigger_terms !== undefined) payload.trigger_terms = options.trigger_terms;
    if (options.due_at !== undefined) payload.due_at = options.due_at;
    return this.request<ProspectiveIntention>("POST", "/v1/intentions", { body: payload });
  }

  resolveIntention(intentionId: string, status = "fulfilled"): Promise<ProspectiveIntention> {
    return this.request<ProspectiveIntention>("POST", "/v1/intentions/resolve", {
      body: { intention_id: intentionId, status },
    });
  }

  catalog(): Promise<Vault[]> {
    return this.request<Vault[]>("GET", "/v1/catalog");
  }

  stats(): Promise<LibraryStats> {
    return this.request<LibraryStats>("GET", "/v1/stats");
  }

  backup(path: string): Promise<BackupResult> {
    return this.request<BackupResult>("POST", "/v1/backup", { body: { path } });
  }

  flush(): Promise<FlushResult> {
    return this.request<FlushResult>("POST", "/v1/flush");
  }
}

export default MemoryArchClient;
