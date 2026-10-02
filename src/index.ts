import { randomUUID } from "node:crypto";
import { exec as execCallback } from "node:child_process";
import { appendFile, mkdir, readFile, writeFile, rename, rm } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { promisify } from "node:util";

import type {
  ExtensionAPI,
  ExtensionCommandContext,
  ExtensionContext,
} from "@earendil-works/pi-coding-agent";

const exec = promisify(execCallback);

const DEFAULT_CONFIG_PATH = join(
  homedir(),
  ".pi",
  "agent",
  "dynamic-models.json",
);
const DEFAULT_MODELS_PATH = "models";
const DEFAULT_TIMEOUT_MS = 10_000;
const DEFAULT_API_KEY = "dynamic-models";
const DEFAULT_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
const DEFAULT_INPUT: ("text" | "image")[] = ["text"];
const LOG_PATH = join(homedir(), ".pi", "agent", "dynamic-models.log");
const DEBUG_ENABLED = /^(1|true|yes|on)$/i.test(
  process.env.PI_DYNAMIC_MODELS_DEBUG ?? "",
);

interface DynamicModelsConfig {
  endpoints?: EndpointConfig[];
}

interface EndpointConfig {
  name: string;
  baseUrl?: string;
  modelsUrl?: string;
  modelsPath?: string;
  api?: "openai-completions" | "openai-responses";
  authHeader?: boolean;
  apiKey?: ResolvableString;
  headers?: Record<string, ResolvableString>;
  timeoutMs?: number;
  enabled?: boolean;
  includeEmbeddings?: boolean;
  includePatterns?: string[];
  excludePatterns?: string[];
  defaults?: ModelDefaults;
  modelOverrides?: Record<string, ModelOverride>;
}

interface ModelDefaults {
  name?: string;
  reasoning?: boolean;
  input?: ("text" | "image")[];
  contextWindow?: number;
  maxTokens?: number;
  cost?: Partial<typeof DEFAULT_COST>;
  compat?: Record<string, unknown>;
  headers?: Record<string, ResolvableString>;
}

interface ModelOverride extends ModelDefaults {
  enabled?: boolean;
}

type ResolvableString =
  | string
  | { env?: string; command?: string; literal?: string };

interface RefreshOptions {
  reason: "startup" | "session_start" | "command";
  notify?: boolean;
  ctx?: ExtensionContext;
}

interface ProviderStatus {
  baseUrl: string;
  modelsUrl: string;
  api: "openai-completions" | "openai-responses";
  authHeader: boolean;
}

interface RefreshSummary {
  configPath: string;
  loadedProviders: string[];
  removedProviders: string[];
  providerModelCounts: Record<string, number>;
  providerModels: Record<string, JsonRecord[]>;
  providerStatus: Record<string, ProviderStatus>;
  errors: string[];
  skipped: string[];
}

interface ModelsListResponse {
  data?: unknown[];
  models?: unknown[];
  items?: unknown[];
}

interface JsonRecord {
  [key: string]: unknown;
}

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Read one capability flag from either shape an endpoint may advertise it in:
 * a record of booleans (`{ "vision": true }`) or a list of enabled names
 * (`["chat", "vision"]`, as mlx-serve sends). Returns undefined when the field
 * carries neither shape — and also when a list omits the name, since a partial
 * list is not a reliable "no" and an explicit `defaults.reasoning` should still
 * be able to win.
 */
function capabilityFlag(value: unknown, ...keys: string[]): boolean | undefined {
  if (Array.isArray(value)) {
    const names = value.map((entry) => String(entry).toLowerCase());
    return keys.some((key) => names.includes(key.toLowerCase())) ? true : undefined;
  }
  if (isRecord(value)) {
    return pickBoolean(...keys.map((key) => value[key]));
  }
  return undefined;
}

function getConfigPath(): string {
  return process.env.PI_DYNAMIC_MODELS_CONFIG || DEFAULT_CONFIG_PATH;
}

function debugLog(message: string, details?: unknown): void {
  if (!DEBUG_ENABLED) return;
  if (details !== undefined) {
    console.error(`[pi-dynamic-models:debug] ${message}`, details);
  } else {
    console.error(`[pi-dynamic-models:debug] ${message}`);
  }
}

async function appendLogLine(
  level: "info" | "warning" | "error",
  message: string,
): Promise<void> {
  try {
    await mkdir(dirname(LOG_PATH), { recursive: true });
    await appendFile(
      LOG_PATH,
      `${new Date().toISOString()} [${level}] ${message}\n`,
      "utf8",
    );
  } catch (error) {
    debugLog(
      `failed to append log line to ${LOG_PATH}: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
}

function trimTrailingSlashes(value: string): string {
  return value.replace(/\/+$/, "");
}

function ensureTrailingSlash(value: string): string {
  return value.endsWith("/") ? value : `${value}/`;
}

function uniqueStrings(values: string[]): string[] {
  return [...new Set(values.filter(Boolean))];
}

function pickString(...values: unknown[]): string | undefined {
  for (const value of values) {
    if (typeof value === "string") {
      const trimmed = value.trim();
      if (trimmed) return trimmed;
    }
  }
  return undefined;
}

function pickNumber(...values: unknown[]): number | undefined {
  for (const value of values) {
    if (typeof value === "number" && Number.isFinite(value)) return value;
    if (typeof value === "string" && value.trim()) {
      const parsed = Number(value);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  return undefined;
}

function pickBoolean(...values: unknown[]): boolean | undefined {
  for (const value of values) {
    if (typeof value === "boolean") return value;
    if (typeof value === "string") {
      const normalized = value.trim().toLowerCase();
      if (normalized === "true") return true;
      if (normalized === "false") return false;
    }
  }
  return undefined;
}

function escapeRegExp(value: string): string {
  return value.replace(/[|\\{}()[\]^$+*?.]/g, "\\$&");
}

function globToRegExp(pattern: string): RegExp {
  const escaped = escapeRegExp(pattern)
    .replace(/\\\*/g, ".*")
    .replace(/\\\?/g, ".");
  return new RegExp(`^${escaped}$`, "i");
}

function matchesPatterns(value: string, patterns?: string[]): boolean {
  if (!patterns || patterns.length === 0) return true;
  return patterns.some((pattern) => globToRegExp(pattern).test(value));
}

function matchesExcludePatterns(value: string, patterns?: string[]): boolean {
  if (!patterns || patterns.length === 0) return false;
  return patterns.some((pattern) => globToRegExp(pattern).test(value));
}

function isLikelyEmbeddingModel(id: string, raw: JsonRecord): boolean {
  const objectType = pickString(
    raw.object,
    raw.type,
    raw.task,
    raw.kind,
  )?.toLowerCase();
  if (objectType?.includes("embedding")) return true;

  const idLower = id.toLowerCase();
  if (idLower.includes("embedding") || idLower.includes("embed")) return true;

  const modalities = [
    raw.modalities,
    raw.input_modalities,
    raw.input,
    raw.capabilities,
  ]
    .flatMap((value) => {
      if (Array.isArray(value)) return value;
      if (isRecord(value))
        return Object.keys(value).filter((key) =>
          Boolean((value as JsonRecord)[key]),
        );
      return [];
    })
    .map((value) => String(value).toLowerCase());

  return modalities.includes("embedding") || modalities.includes("embeddings");
}

function normalizeInputTypes(
  raw: JsonRecord,
  defaults?: ModelDefaults,
  override?: ModelOverride,
): ("text" | "image")[] {
  if (override?.input && override.input.length > 0) {
    return uniqueStrings(override.input) as ("text" | "image")[];
  }

  const capabilities = isRecord(raw.capabilities)
    ? raw.capabilities
    : undefined;
  const sourceValues: unknown[] = [
    raw.input,
    raw.inputs,
    raw.modalities,
    raw.input_modalities,
    raw.inputModalities,
    capabilities
      ? Object.keys(capabilities).filter((key) => Boolean(capabilities[key]))
      : undefined,
    // List-form capabilities (`["chat", "vision"]`), which is a complete
    // enumeration rather than a map of flags.
    Array.isArray(raw.capabilities) ? raw.capabilities : undefined,
  ];

  const normalized = new Set<"text" | "image">();
  for (const source of sourceValues) {
    if (!Array.isArray(source)) continue;
    for (const item of source) {
      const value = String(item).toLowerCase();
      if (value.includes("image") || value.includes("vision"))
        normalized.add("image");
      if (value.includes("text") || value.includes("chat"))
        normalized.add("text");
    }
  }

  if (normalized.size > 0) return [...normalized];
  if (defaults?.input && defaults.input.length > 0) {
    return uniqueStrings(defaults.input) as ("text" | "image")[];
  }
  return [...DEFAULT_INPUT];
}

function normalizeCost(
  raw: JsonRecord,
  defaults?: ModelDefaults,
  override?: ModelOverride,
): { input: number; output: number; cacheRead: number; cacheWrite: number } {
  const pricing = isRecord(raw.pricing) ? raw.pricing : undefined;
  const rawCost = {
    input: pickNumber(
      raw.input_cost,
      raw.inputCost,
      pricing?.input,
      pricing?.prompt,
      pricing?.input_cost,
    ),
    output: pickNumber(
      raw.output_cost,
      raw.outputCost,
      pricing?.output,
      pricing?.completion,
      pricing?.output_cost,
    ),
    cacheRead: pickNumber(
      raw.cache_read_cost,
      raw.cacheReadCost,
      pricing?.cache_read,
      pricing?.cacheRead,
    ),
    cacheWrite: pickNumber(
      raw.cache_write_cost,
      raw.cacheWriteCost,
      pricing?.cache_write,
      pricing?.cacheWrite,
    ),
  };

  return {
    input:
      override?.cost?.input ??
      rawCost.input ??
      defaults?.cost?.input ??
      DEFAULT_COST.input,
    output:
      override?.cost?.output ??
      rawCost.output ??
      defaults?.cost?.output ??
      DEFAULT_COST.output,
    cacheRead:
      override?.cost?.cacheRead ??
      rawCost.cacheRead ??
      defaults?.cost?.cacheRead ??
      DEFAULT_COST.cacheRead,
    cacheWrite:
      override?.cost?.cacheWrite ??
      rawCost.cacheWrite ??
      defaults?.cost?.cacheWrite ??
      DEFAULT_COST.cacheWrite,
  };
}

function normalizeCompat(
  raw: JsonRecord,
  defaults?: ModelDefaults,
  override?: ModelOverride,
): Record<string, unknown> | undefined {
  const compat = {
    ...(isRecord(raw.compat) ? raw.compat : {}),
    ...(defaults?.compat ?? {}),
    ...(override?.compat ?? {}),
  };
  return Object.keys(compat).length > 0 ? compat : undefined;
}

async function buildModelDefinition(
  rawModel: unknown,
  endpoint: EndpointConfig,
): Promise<JsonRecord | undefined> {
  const raw = isRecord(rawModel) ? rawModel : { id: String(rawModel) };
  const id = pickString(raw.id, raw.model, raw.name);
  if (!id) return undefined;

  const override = endpoint.modelOverrides?.[id];
  if (override?.enabled === false) return undefined;
  if (!endpoint.includeEmbeddings && isLikelyEmbeddingModel(id, raw))
    return undefined;
  if (!matchesPatterns(id, endpoint.includePatterns)) return undefined;
  if (matchesExcludePatterns(id, endpoint.excludePatterns)) return undefined;

  const defaults = endpoint.defaults;
  const architecture = isRecord(raw.architecture)
    ? raw.architecture
    : undefined;
  const limits = isRecord(raw.limits) ? raw.limits : undefined;
  const metadata = isRecord(raw.metadata) ? raw.metadata : undefined;
  const topProvider = isRecord(raw.top_provider)
    ? raw.top_provider
    : undefined;
  const contextWindow =
    override?.contextWindow ??
    pickNumber(
      raw.contextWindow,
      raw.context_window,
      raw.max_context_tokens,
      raw.maxContextTokens,
      raw.max_model_len,              // vLLM / SGLang / TGI / LM Studio / oMLX
      raw.maxModelLen,                // camelCase variant
      raw.context_length,             // top-level (ds4 / TGI / MLX gateways)
      topProvider?.context_length,    // nested top_provider (some gateways)
      architecture?.context_length,
      architecture?.max_context_length,
      limits?.context_window,
      limits?.contextWindow,
      metadata?.context_length,
      metadata?.context_window,
    ) ??
    defaults?.contextWindow ??
    128000;

  const maxTokens =
    override?.maxTokens ??
    pickNumber(
      raw.maxTokens,
      raw.max_tokens,
      raw.max_completion_tokens,
      raw.maxCompletionTokens,
      topProvider?.max_completion_tokens, // nested top_provider (some gateways)
      limits?.max_tokens,
      limits?.max_output_tokens,
      metadata?.max_tokens,
    ) ??
    defaults?.maxTokens ??
    16384;

  const reasoning =
    override?.reasoning ??
    pickBoolean(
      raw.reasoning,
      raw.supports_reasoning,
      raw.supportsReasoning,
      raw.reasoning_capable,
      capabilityFlag(raw.capabilities, "reasoning", "thinking"),
    ) ??
    defaults?.reasoning ??
    false;

  const modelHeaders = await resolveHeaders({
    ...(defaults?.headers ?? {}),
    ...(override?.headers ?? {}),
  });
  const compat = normalizeCompat(raw, defaults, override);
  const definition: JsonRecord = {
    id,
    name: override?.name ?? pickString(raw.name) ?? defaults?.name ?? id,
    reasoning,
    input: normalizeInputTypes(raw, defaults, override),
    cost: normalizeCost(raw, defaults, override),
    contextWindow,
    maxTokens,
  };

  if (compat) definition.compat = compat;
  if (modelHeaders && Object.keys(modelHeaders).length > 0)
    definition.headers = modelHeaders;

  return definition;
}

function parseModelsPayload(payload: unknown): unknown[] {
  if (Array.isArray(payload)) return payload;
  if (!isRecord(payload)) return [];
  const typed = payload as ModelsListResponse;
  if (Array.isArray(typed.data)) return typed.data;
  if (Array.isArray(typed.models)) return typed.models;
  if (Array.isArray(typed.items)) return typed.items;
  return [];
}

async function resolveValue(
  value: ResolvableString | undefined,
): Promise<string | undefined> {
  if (value === undefined) return undefined;

  if (typeof value === "string") {
    if (value.startsWith("env:")) {
      return process.env[value.slice(4)] || undefined;
    }
    if (value.startsWith("!")) {
      const { stdout } = await exec(value.slice(1));
      const trimmed = stdout.trim();
      return trimmed || undefined;
    }
    return value;
  }

  if (value.literal !== undefined) return value.literal;
  if (value.env) return process.env[value.env] || undefined;
  if (value.command) {
    const { stdout } = await exec(value.command);
    const trimmed = stdout.trim();
    return trimmed || undefined;
  }

  return undefined;
}

async function resolveHeaders(
  headers?: Record<string, ResolvableString>,
): Promise<Record<string, string> | undefined> {
  if (!headers) return undefined;
  const resolved: Record<string, string> = {};
  for (const [key, value] of Object.entries(headers)) {
    const headerValue = await resolveValue(value);
    if (headerValue) resolved[key] = headerValue;
  }
  return Object.keys(resolved).length > 0 ? resolved : undefined;
}

async function readConfig(configPath: string): Promise<DynamicModelsConfig> {
  const raw = await readFile(configPath, "utf8");
  const parsed = JSON.parse(raw) as DynamicModelsConfig;
  return parsed;
}

async function fetchJson(
  url: string,
  headers: Record<string, string>,
  timeoutMs: number,
): Promise<unknown> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, {
      method: "GET",
      headers,
      signal: controller.signal,
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}: ${await response.text()}`);
    }
    return await response.json();
  } finally {
    clearTimeout(timeout);
  }
}

function buildModelsUrl(endpoint: EndpointConfig): string {
  if (endpoint.modelsUrl) return endpoint.modelsUrl;
  if (!endpoint.baseUrl?.trim()) {
    throw new Error(`Endpoint ${endpoint.name} is missing 'baseUrl' or 'modelsUrl'`);
  }
  const baseUrl = ensureTrailingSlash(trimTrailingSlashes(endpoint.baseUrl));
  const modelsPath = (endpoint.modelsPath || DEFAULT_MODELS_PATH).replace(
    /^\/+/,
    "",
  );
  return new URL(modelsPath, baseUrl).toString();
}

function buildFetchHeaders(
  resolvedHeaders: Record<string, string> | undefined,
  resolvedApiKey: string | undefined,
  authHeader: boolean,
): Record<string, string> {
  const headers: Record<string, string> = {
    Accept: "application/json",
    ...(resolvedHeaders ?? {}),
  };

  if (authHeader && resolvedApiKey && !headers.Authorization) {
    headers.Authorization = `Bearer ${resolvedApiKey}`;
  }

  return headers;
}

async function configureEndpoints(ctx: ExtensionCommandContext): Promise<boolean> {
  const path = getConfigPath();
  const readCurrent = async () => {
    try { return await readFile(path, "utf8"); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
      throw error;
    }
  };
  const original = await readCurrent();
  const parsed: unknown = original === undefined ? {} : JSON.parse(original);
  if (!isRecord(parsed) || (parsed.endpoints !== undefined &&
      (!Array.isArray(parsed.endpoints) || parsed.endpoints.some(
        (endpoint) => !isRecord(endpoint) || typeof endpoint.name !== "string",
      )))) {
    throw new Error("Config must be an object with an endpoints array");
  }
  const config = parsed as DynamicModelsConfig;
  const endpoints = [...(config.endpoints ?? [])];
  const action = await ctx.ui.select("Dynamic model endpoints", ["Add endpoint", "Edit endpoint", "Remove endpoint"]);
  if (!action) return false;
  let index = -1;
  if (action !== "Add endpoint") {
    if (!endpoints.length) {
      ctx.ui.notify("No endpoints configured yet", "info");
      return false;
    }
    const labels = endpoints.map((endpoint, i) => `${i + 1}. ${endpoint.name}`);
    const selected = await ctx.ui.select("Choose endpoint", labels);
    if (!selected) return false;
    index = labels.indexOf(selected);
    if (index < 0) return false;
  }
  if (action === "Remove endpoint") {
    if (!await ctx.ui.confirm("Remove endpoint", `Remove ${endpoints[index].name}?`)) return false;
    endpoints.splice(index, 1);
  } else {
    const endpoint: EndpointConfig = index < 0 ? { name: "" } : { ...endpoints[index] };
    if (index < 0) {
      const name = await ctx.ui.input("Endpoint name");
      if (name === undefined) return false;
      endpoint.name = name.trim();
      const url = await ctx.ui.input("OpenAI-compatible base URL", "http://localhost:8000/v1");
      if (url === undefined) return false;
      endpoint.baseUrl = url.trim();
    } else {
      const field = await ctx.ui.select(`Edit ${endpoint.name}`, ["Name", "Base URL", "Models URL", "Authentication", "API", "Enabled"]);
      if (!field) return false;
      if (field === "Name" || field === "Base URL" || field === "Models URL") {
        const key = field === "Name" ? "name" : field === "Base URL" ? "baseUrl" : "modelsUrl";
        const value = await ctx.ui.input(`New ${field.toLowerCase()}`, endpoint[key]);
        if (value === undefined) return false;
        if (key === "modelsUrl" && !value.trim()) delete endpoint.modelsUrl;
        else endpoint[key] = value.trim();
      } else if (field === "API") {
        const api = await ctx.ui.select("Provider API", ["openai-completions", "openai-responses"]);
        if (!api) return false;
        endpoint.api = api as EndpointConfig["api"];
      } else if (field === "Enabled") {
        const enabled = await ctx.ui.select("Endpoint state", ["Enabled", "Disabled"]);
        if (!enabled) return false;
        endpoint.enabled = enabled === "Enabled";
      }
      if (field !== "Authentication") {
        // Preserve all other endpoint settings, including custom headers and overrides.
        return await saveEndpoint();
      }
    }
    const auth = await ctx.ui.select("Authentication", ["None", "Bearer token from environment variable"]);
    if (!auth) return false;
    if (auth === "None") {
      delete endpoint.apiKey;
      endpoint.authHeader = false;
    } else {
      const env = await ctx.ui.input("API key environment variable", "OPENAI_API_KEY");
      if (env === undefined) return false;
      if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(env.trim())) throw new Error("Enter a valid environment variable name");
      endpoint.apiKey = { env: env.trim() };
      endpoint.authHeader = true;
    }
    return await saveEndpoint();

    async function saveEndpoint(): Promise<boolean> {
      if (!endpoint.name || endpoints.some((other, i) => i !== index && other.name.trim() === endpoint.name)) {
        throw new Error("Endpoint name must be nonempty and unique");
      }
      if (!endpoint.baseUrl && !endpoint.modelsUrl) throw new Error("An endpoint URL is required");
      for (const url of [endpoint.baseUrl, endpoint.modelsUrl].filter(Boolean)) {
        if (!["http:", "https:"].includes(new URL(url!).protocol)) throw new Error("Endpoint URLs must use HTTP or HTTPS");
      }
      if (index < 0) endpoints.push(endpoint);
      else endpoints[index] = endpoint;
      return await save();
    }
  }
  return await save();

  async function save(): Promise<boolean> {
    await mkdir(dirname(path), { recursive: true });
    const temporary = `${path}.${randomUUID()}.tmp`;
    try {
      await writeFile(temporary, JSON.stringify({ ...config, endpoints }, null, 2) + "\n", { mode: 0o600, flag: "wx" });
      if (await readCurrent() !== original) throw new Error("Config changed while editing; reopen the command and try again");
      await rename(temporary, path);
    } finally {
      await rm(temporary, { force: true });
    }
    ctx.ui.notify(`Saved endpoints to ${path}`, "info");
    return true;
  }
}

function formatPrimitive(value: unknown): string {
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  return JSON.stringify(value);
}

function formatModelStatusLines(
  model: JsonRecord,
): string[] {
  const id = pickString(model.id) ?? "<unknown>";
  const name = pickString(model.name) ?? id;
  const reasoning = pickBoolean(model.reasoning);
  const input = Array.isArray(model.input)
    ? model.input.map((value) => String(value)).join(", ")
    : undefined;
  const contextWindow = pickNumber(model.contextWindow);
  const maxTokens = pickNumber(model.maxTokens);
  const cost = isRecord(model.cost) ? model.cost : undefined;
  const compat = isRecord(model.compat) ? model.compat : undefined;
  const headers = isRecord(model.headers) ? model.headers : undefined;

  const lines = [`- ${id}${name !== id ? ` (${name})` : ""}`];
  if (input) lines.push(`  input: ${input}`);
  if (reasoning !== undefined) lines.push(`  reasoning: ${reasoning}`);
  if (contextWindow !== undefined) {
    lines.push(`  contextWindow: ${contextWindow.toLocaleString()}`);
  }
  if (maxTokens !== undefined) {
    lines.push(`  maxTokens: ${maxTokens.toLocaleString()}`);
  }
  if (cost) {
    lines.push(
      `  cost: input=${pickNumber(cost.input) ?? 0} output=${pickNumber(cost.output) ?? 0} cacheRead=${pickNumber(cost.cacheRead) ?? 0} cacheWrite=${pickNumber(cost.cacheWrite) ?? 0}`,
    );
  }
  if (compat && Object.keys(compat).length > 0) {
    lines.push(
      `  compat: ${Object.entries(compat)
        .map(([key, value]) => `${key}=${formatPrimitive(value)}`)
        .join(", ")}`,
    );
  }
  if (headers && Object.keys(headers).length > 0) {
    lines.push(`  headerKeys: ${Object.keys(headers).join(", ")}`);
  }
  return lines;
}

function formatProviderStatusLines(
  provider: string,
  summary: RefreshSummary,
): string[] {
  const status = summary.providerStatus[provider];
  const models = [...(summary.providerModels[provider] ?? [])].sort((a, b) => {
    const aName = pickString(a.name, a.id) ?? "";
    const bName = pickString(b.name, b.id) ?? "";
    return aName.localeCompare(bName);
  });

  const lines = [
    `${provider}: ${summary.providerModelCounts[provider] ?? models.length} models`,
  ];

  if (status) {
    lines.push(
      `  api: ${status.api}  authHeader: ${status.authHeader}  baseUrl: ${status.baseUrl}`,
      `  modelsUrl: ${status.modelsUrl}`,
    );
  }

  for (const model of models) {
    lines.push(...formatModelStatusLines(model));
  }

  return lines;
}

function formatSummary(summary: RefreshSummary): string {
  const loaded = summary.loadedProviders
    .map(
      (provider) =>
        `${provider}(${summary.providerModelCounts[provider] ?? 0})`,
    )
    .join(", ");
  const removed =
    summary.removedProviders.length > 0
      ? ` removed=${summary.removedProviders.join(",")}`
      : "";
  const errors =
    summary.errors.length > 0 ? ` errors=${summary.errors.length}` : "";
  return loaded
    ? `dynamic models: ${loaded}${removed}${errors}`
    : `dynamic models: none${removed}${errors}`;
}

export default async function (pi: ExtensionAPI) {
  let managedProviders = new Set<string>();
  let lastSummary: RefreshSummary = {
    configPath: getConfigPath(),
    loadedProviders: [],
    removedProviders: [],
    providerModelCounts: {},
    providerModels: {},
    providerStatus: {},
    errors: [],
    skipped: [],
  };
  let refreshPromise: Promise<RefreshSummary> | null = null;

  const runRefresh = async ({
    reason,
    notify = false,
    ctx,
  }: RefreshOptions): Promise<RefreshSummary> => {
    if (refreshPromise) return refreshPromise;

    refreshPromise = (async () => {
      const configPath = getConfigPath();
      debugLog(`refresh start reason=${reason} config=${configPath}`);
      const loadedProviders: string[] = [];
      const removedProviders: string[] = [];
      const providerModelCounts: Record<string, number> = {};
      const providerModels: Record<string, JsonRecord[]> = {};
      const providerStatus: Record<string, ProviderStatus> = {};
      const errors: string[] = [];
      const skipped: string[] = [];
      const nextManagedProviders = new Set<string>();

      try {
        const config = await readConfig(configPath);
        const endpoints =
          config.endpoints?.filter((endpoint) => endpoint?.enabled !== false) ??
          [];

        for (const endpoint of endpoints) {
          try {
            if (!endpoint.name?.trim())
              throw new Error("Endpoint is missing 'name'");
            if (!endpoint.baseUrl?.trim() && !endpoint.modelsUrl?.trim()) {
              throw new Error(
                `Endpoint ${endpoint.name} is missing 'baseUrl' or 'modelsUrl'`,
              );
            }

            const providerName = endpoint.name.trim();
            const authHeader = endpoint.authHeader === true;
            const resolvedApiKey = await resolveValue(endpoint.apiKey);
            const resolvedHeaders = await resolveHeaders(endpoint.headers);
            const fetchHeaders = buildFetchHeaders(
              resolvedHeaders,
              resolvedApiKey,
              authHeader,
            );
            const modelsUrl = buildModelsUrl(endpoint);
            const timeoutMs = endpoint.timeoutMs ?? DEFAULT_TIMEOUT_MS;
            debugLog(
              `discover provider=${providerName} modelsUrl=${modelsUrl} timeoutMs=${timeoutMs}`,
            );
            const payload = await fetchJson(modelsUrl, fetchHeaders, timeoutMs);
            const rawModels = parseModelsPayload(payload);
            const models = (
              await Promise.all(
                rawModels.map((rawModel) =>
                  buildModelDefinition(rawModel, endpoint),
                ),
              )
            ).filter((model): model is JsonRecord => Boolean(model));

            if (models.length === 0) {
              skipped.push(`${providerName}: no matching chat models`);
              debugLog(
                `discover provider=${providerName} no matching chat models`,
              );
              continue;
            }

            debugLog(
              `discover provider=${providerName} matchedModels=${models.length}`,
            );

            const runtimeApiKey = resolvedApiKey ?? DEFAULT_API_KEY;
            pi.registerProvider(providerName, {
              baseUrl: trimTrailingSlashes(
                endpoint.baseUrl || new URL(".", modelsUrl).toString(),
              ),
              apiKey: runtimeApiKey,
              authHeader,
              headers: resolvedHeaders ?? {},
              api: endpoint.api ?? "openai-completions",
              models: models as never,
            });

            nextManagedProviders.add(providerName);
            loadedProviders.push(providerName);
            providerModelCounts[providerName] = models.length;
            providerModels[providerName] = models;
            providerStatus[providerName] = {
              baseUrl: trimTrailingSlashes(
                endpoint.baseUrl || new URL(".", modelsUrl).toString(),
              ),
              modelsUrl,
              api: endpoint.api ?? "openai-completions",
              authHeader,
            };
          } catch (error) {
            const message = `${endpoint.name || "<unnamed>"}: ${error instanceof Error ? error.message : String(error)}`;
            errors.push(message);
            debugLog(
              `discover provider=${endpoint.name || "<unnamed>"} failed`,
              error,
            );
            await appendLogLine("error", `refresh ${reason}: ${message}`);
          }
        }
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        errors.push(message);
        debugLog(
          `refresh failed before endpoint processing reason=${reason}`,
          error,
        );
        await appendLogLine("error", `refresh ${reason}: ${message}`);
      }

      for (const providerName of managedProviders) {
        if (!nextManagedProviders.has(providerName)) {
          pi.unregisterProvider(providerName);
          removedProviders.push(providerName);
        }
      }

      managedProviders = nextManagedProviders;
      lastSummary = {
        configPath,
        loadedProviders,
        removedProviders,
        providerModelCounts,
        providerModels,
        providerStatus,
        errors,
        skipped,
      };

      if (ctx?.hasUI) {
        ctx.ui.setStatus(
          "dynamic-models",
          loadedProviders.length > 0 || errors.length > 0
            ? formatSummary(lastSummary)
            : undefined,
        );
        if (notify) {
          ctx.ui.notify(
            formatSummary(lastSummary),
            errors.length > 0 ? "warning" : "info",
          );
          for (const error of errors)
            ctx.ui.notify(`dynamic models: ${error}`, "warning");
        }
      }

      if (errors.length > 0) {
        for (const error of errors)
          console.error(`[pi-dynamic-models] ${error}`);
      }

      debugLog(
        `refresh complete reason=${reason} summary=${formatSummary(lastSummary)}`,
      );
      await appendLogLine(
        errors.length > 0 ? "warning" : "info",
        `refresh ${reason}: ${formatSummary(lastSummary)}`,
      );

      return lastSummary;
    })().finally(() => {
      refreshPromise = null;
    });

    return refreshPromise;
  };

  await runRefresh({ reason: "startup" });

  pi.on("session_start", async (_event, ctx) => {
    await runRefresh({ reason: "session_start", ctx });
  });

  let configuring = false;
  pi.registerCommand("dynamic-models-config", {
    description: "Add, edit, or remove endpoints and discover their models automatically",
    handler: async (_args, ctx) => {
      if (!ctx.hasUI) {
        throw new Error("dynamic-models-config requires interactive mode");
      }
      if (configuring) {
        ctx.ui.notify("Endpoint configuration is already open", "warning");
        return;
      }
      configuring = true;
      try {
        if (await configureEndpoints(ctx)) {
          if (refreshPromise) await refreshPromise;
          await runRefresh({ reason: "command", ctx, notify: true });
        }
      } catch (error) {
        ctx.ui.notify(`dynamic models: ${error instanceof Error ? error.message : String(error)}`, "error");
      } finally {
        configuring = false;
      }
    },
  });

  pi.registerCommand("dynamic-models-reload", {
    description: "Reload dynamic model providers from dynamic-models.json",
    handler: async (_args, ctx) => {
      await runRefresh({ reason: "command", ctx, notify: true });
    },
  });

  pi.registerCommand("dynamic-models-status", {
    description: "Show the last dynamic model discovery result",
    handler: async (_args, ctx: ExtensionCommandContext) => {
      const lines = [
        `Config: ${lastSummary.configPath}`,
        `Loaded providers: ${lastSummary.loadedProviders.length > 0 ? lastSummary.loadedProviders.join(", ") : "none"}`,
      ];

      for (const provider of lastSummary.loadedProviders) {
        lines.push(
          ...formatProviderStatusLines(provider, lastSummary),
        );
      }

      if (lastSummary.removedProviders.length > 0) {
        lines.push(
          "Removed providers:",
          ...lastSummary.removedProviders.map((entry) => `- ${entry}`),
        );
      }

      if (lastSummary.skipped.length > 0) {
        lines.push(
          "Skipped:",
          ...lastSummary.skipped.map((entry) => `- ${entry}`),
        );
      }

      if (lastSummary.errors.length > 0) {
        lines.push(
          "Errors:",
          ...lastSummary.errors.map((entry) => `- ${entry}`),
        );
      }

      if (ctx.hasUI) {
        ctx.ui.notify(
          lines.join("\n"),
          lastSummary.errors.length > 0 ? "warning" : "info",
        );
      }
    },
  });
}

export const __test__ = {
  appendLogLine,
  buildFetchHeaders,
  buildModelDefinition,
  buildModelsUrl,
  formatModelStatusLines,
  formatProviderStatusLines,
  formatSummary,
  globToRegExp,
  isLikelyEmbeddingModel,
  matchesExcludePatterns,
  matchesPatterns,
  normalizeCompat,
  normalizeCost,
  normalizeInputTypes,
  parseModelsPayload,
  pickBoolean,
  pickNumber,
  pickString,
  readConfig,
  resolveHeaders,
  resolveValue,
  trimTrailingSlashes,
  uniqueStrings,
};
