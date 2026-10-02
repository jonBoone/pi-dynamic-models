import { mkdir, mkdtemp, writeFile, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

function jsonResponse(data: unknown, init?: ResponseInit): Response {
  return new Response(JSON.stringify(data), {
    status: init?.status ?? 200,
    headers: {
      "content-type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
}

async function createTempHome(config: unknown): Promise<{
  homeDir: string;
  agentDir: string;
  configPath: string;
}> {
  const homeDir = await mkdtemp(join(tmpdir(), "pi-dynamic-models-"));
  const agentDir = join(homeDir, ".pi", "agent");
  const configPath = join(agentDir, "dynamic-models.json");
  await mkdir(agentDir, { recursive: true });
  await writeFile(configPath, JSON.stringify(config, null, 2), "utf8");
  return { homeDir, agentDir, configPath };
}

async function loadModule(config: unknown) {
  const paths = await createTempHome(config);
  vi.resetModules();
  vi.stubEnv("HOME", paths.homeDir);
  vi.stubEnv("PI_DYNAMIC_MODELS_CONFIG", paths.configPath);
  const mod = await import("../src/index.ts");
  return { ...paths, mod };
}

function createPiMock() {
  const providers = new Map<string, any>();
  const commands = new Map<string, any>();
  const events = new Map<string, any>();

  return {
    providers,
    commands,
    events,
    registerProvider: vi.fn((name: string, config: any) => {
      providers.set(name, config);
    }),
    unregisterProvider: vi.fn((name: string) => {
      providers.delete(name);
    }),
    registerCommand: vi.fn((name: string, command: any) => {
      commands.set(name, command);
    }),
    on: vi.fn((event: string, handler: any) => {
      events.set(event, handler);
    }),
  };
}

function createCommandContext(overrides: Record<string, unknown> = {}) {
  const ui = {
    notify: vi.fn(),
    select: vi.fn(),
    input: vi.fn(),
    confirm: vi.fn(),
    setStatus: vi.fn(),
    setWorkingMessage: vi.fn(),
  };

  return {
    hasUI: true,
    ui,
    model: undefined,
    isIdle: vi.fn(() => true),
    waitForIdle: vi.fn(async () => undefined),
    ...overrides,
  };
}

describe("pi-dynamic-models", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
    vi.spyOn(console, "error").mockImplementation(() => undefined);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("builds model definitions with defaults, overrides, and resolved headers", async () => {
    vi.stubGlobal("fetch", vi.fn());
    vi.stubEnv("MODEL_HEADER_TOKEN", "secret-token");
    const { mod } = await loadModule({ endpoints: [] });
    const { buildModelDefinition } = mod.__test__;

    const definition = await buildModelDefinition(
      {
        id: "gpt-pro",
        name: "Raw Name",
        modalities: ["text", "image"],
        metadata: { context_length: "262144" },
        pricing: { prompt: "0.1", completion: "0.2" },
        compat: { rawCompat: true },
      },
      {
        name: "demo",
        baseUrl: "https://example.com/v1",
        defaults: {
          reasoning: false,
          input: ["text"],
          contextWindow: 131072,
          maxTokens: 8192,
          cost: { input: 1, output: 2 },
          compat: { defaultCompat: true },
          headers: { "x-default": "env:MODEL_HEADER_TOKEN" },
        },
        modelOverrides: {
          "gpt-pro": {
            name: "GPT Pro",
            reasoning: true,
            maxTokens: 16384,
            compat: { overrideCompat: "yes" },
            headers: { "x-override": { literal: "override-value" } },
          },
        },
      },
    );

    expect(definition).toEqual({
      id: "gpt-pro",
      name: "GPT Pro",
      reasoning: true,
      input: ["text", "image"],
      cost: {
        input: 0.1,
        output: 0.2,
        cacheRead: 0,
        cacheWrite: 0,
      },
      contextWindow: 262144,
      maxTokens: 16384,
      compat: {
        rawCompat: true,
        defaultCompat: true,
        overrideCompat: "yes",
      },
      headers: {
        "x-default": "secret-token",
        "x-override": "override-value",
      },
    });
  });

  it("reads reasoning and vision from a list-shaped capabilities array (mlx-serve style)", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { mod } = await loadModule({ endpoints: [] });
    const { buildModelDefinition } = mod.__test__;

    const definition = await buildModelDefinition(
      {
        id: "Qwen3.8-Flash-Next-Abliterated-MLX-Serve-mixed-4-8bit",
        object: "model",
        capabilities: [
          "chat",
          "tool_use",
          "streaming",
          "vision",
          "reasoning",
          "json_schema",
        ],
        input_modalities: ["text", "image", "video"],
        context_length: 262144,
      },
      { name: "ds4-server", baseUrl: "http://127.0.0.1:18080/v1" },
    );

    expect(definition?.reasoning).toBe(true);
    expect(definition?.input).toEqual(["text", "image"]);
    expect(definition?.contextWindow).toBe(262144);
  });

  it("still detects vision when only a list-shaped capabilities array advertises it", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { mod } = await loadModule({ endpoints: [] });
    const { buildModelDefinition } = mod.__test__;

    const definition = await buildModelDefinition(
      { id: "list-only", capabilities: ["chat", "vision"] },
      { name: "local", baseUrl: "http://127.0.0.1:8080/v1" },
    );

    expect(definition?.input).toEqual(["text", "image"]);
  });

  it("lets defaults.reasoning win when a list-shaped capabilities array omits the name", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { mod } = await loadModule({ endpoints: [] });
    const { buildModelDefinition } = mod.__test__;

    const definition = await buildModelDefinition(
      { id: "partial-list", capabilities: ["chat", "streaming"] },
      {
        name: "local",
        baseUrl: "http://127.0.0.1:8080/v1",
        defaults: { reasoning: true },
      },
    );

    expect(definition?.reasoning).toBe(true);
  });

  it("keeps reading record-shaped capabilities", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { mod } = await loadModule({ endpoints: [] });
    const { buildModelDefinition } = mod.__test__;

    const definition = await buildModelDefinition(
      { id: "record-shaped", capabilities: { vision: true, reasoning: true } },
      { name: "local", baseUrl: "http://127.0.0.1:8080/v1" },
    );

    expect(definition?.reasoning).toBe(true);
    // Pre-existing record-form behaviour: keys are mapped literally, so a
    // record that lists only `vision` yields image without text.
    expect(definition?.input).toContain("image");
  });

  it("reads top-level context_length and top_provider metadata (ds4-style gateway)", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { mod } = await loadModule({ endpoints: [] });
    const { buildModelDefinition } = mod.__test__;

    const definition = await buildModelDefinition(
      {
        id: "deepseek-v4-flash",
        name: "DeepSeek V4 Flash Vision Experimental",
        input: ["text", "image"],
        context_length: 256000,
        top_provider: {
          context_length: 256000,
          max_completion_tokens: 4000,
          is_moderated: false,
        },
      },
      { name: "ds4-server", baseUrl: "http://127.0.0.1:18080/v1" },
    );

    expect(definition).toMatchObject({
      id: "deepseek-v4-flash",
      contextWindow: 256000,
      maxTokens: 4000,
    });
  });

  it("reads nested top_provider.context_length when top-level is absent", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { mod } = await loadModule({ endpoints: [] });
    const { buildModelDefinition } = mod.__test__;

    const definition = await buildModelDefinition(
      {
        id: "nested-model",
        top_provider: { context_length: 131072 },
      },
      { name: "demo", baseUrl: "https://example.com/v1" },
    );

    expect(definition).toMatchObject({
      id: "nested-model",
      contextWindow: 131072,
    });
  });

  it("falls back to 128000 when the endpoint advertises no context window", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { mod } = await loadModule({ endpoints: [] });
    const { buildModelDefinition } = mod.__test__;

    const definition = await buildModelDefinition(
      { id: "bare-model" },
      { name: "demo", baseUrl: "https://example.com/v1" },
    );

    expect(definition).toMatchObject({
      id: "bare-model",
      contextWindow: 128000,
    });
  });

  it("filters embeddings and applies include/exclude glob patterns", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { mod } = await loadModule({ endpoints: [] });
    const { buildModelDefinition } = mod.__test__;
    const endpoint = {
      name: "demo",
      baseUrl: "https://example.com/v1",
      includePatterns: ["gpt-*"],
      excludePatterns: ["*mini"],
    };

    await expect(
      buildModelDefinition({ id: "text-embedding-3-small" }, endpoint),
    ).resolves.toBeUndefined();

    await expect(
      buildModelDefinition({ id: "gpt-4o-mini" }, endpoint),
    ).resolves.toBeUndefined();

    await expect(
      buildModelDefinition({ id: "gpt-4o", modalities: ["text"] }, endpoint),
    ).resolves.toMatchObject({ id: "gpt-4o" });
  });

  it("builds model discovery URLs, headers, and parses common payload shapes", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { mod } = await loadModule({ endpoints: [] });
    const { buildModelsUrl, buildFetchHeaders, parseModelsPayload } = mod.__test__;

    expect(
      buildModelsUrl({
        name: "demo",
        baseUrl: "https://example.com/v1/",
        modelsPath: "/catalog/models",
      }),
    ).toBe("https://example.com/v1/catalog/models");

    expect(
      buildFetchHeaders({ "x-api-version": "2026-03-17" }, "secret", true),
    ).toEqual({
      Accept: "application/json",
      Authorization: "Bearer secret",
      "x-api-version": "2026-03-17",
    });

    expect(parseModelsPayload({ data: [1] })).toEqual([1]);
    expect(parseModelsPayload({ models: [2] })).toEqual([2]);
    expect(parseModelsPayload({ items: [3] })).toEqual([3]);
    expect(parseModelsPayload("invalid")).toEqual([]);
  });

  it("registers providers on startup and shows rich status output", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({
        data: [
          {
            id: "gpt-4o",
            name: "GPT 4o",
            modalities: ["text", "image"],
            reasoning: true,
            context_window: 128000,
            max_tokens: 4096,
            pricing: { input: 0.1, output: 0.2 },
            compat: { supportsTools: true },
          },
          {
            id: "text-embedding-3-small",
          },
        ],
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const { mod } = await loadModule({
      endpoints: [
        {
          name: "demo",
          baseUrl: "https://example.com/v1",
          authHeader: true,
          apiKey: "env:DEMO_API_KEY",
        },
      ],
    });
    vi.stubEnv("DEMO_API_KEY", "secret-key");

    const pi = createPiMock();
    mod.default(pi as any);

    await vi.waitFor(() => {
      expect(pi.registerProvider).toHaveBeenCalledTimes(1);
    });

    expect(fetchMock).toHaveBeenCalledWith(
      "https://example.com/v1/models",
      expect.objectContaining({ method: "GET" }),
    );

    expect(pi.providers.get("demo")).toMatchObject({
      baseUrl: "https://example.com/v1",
      apiKey: "secret-key",
      authHeader: true,
      api: "openai-completions",
      models: [
        expect.objectContaining({
          id: "gpt-4o",
          name: "GPT 4o",
          reasoning: true,
          input: ["text", "image"],
          contextWindow: 128000,
          maxTokens: 4096,
        }),
      ],
    });

    const statusHandler = pi.commands.get("dynamic-models-status")?.handler;
    const ctx = createCommandContext();
    await statusHandler([], ctx);

    expect(ctx.ui.notify).toHaveBeenCalledWith(
      expect.stringContaining("Loaded providers: demo"),
      "info",
    );

    const statusText = ctx.ui.notify.mock.calls.at(-1)?.[0] as string;
    expect(statusText).toContain("demo: 1 models");
    expect(statusText).toContain("api: openai-completions");
    expect(statusText).toContain("baseUrl: https://example.com/v1");
    expect(statusText).toContain("modelsUrl: https://example.com/v1/models");
    expect(statusText).toContain("- gpt-4o (GPT 4o)");
  });

  it("shows skipped endpoints and refresh errors in status output", async () => {
    const fetchMock = vi.fn(async (input: string | URL) => {
      const url = String(input);
      if (url.includes("skip.example")) {
        return jsonResponse({ data: [{ id: "text-embedding-3-small" }] });
      }
      return new Response("boom", { status: 500 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const { mod } = await loadModule({
      endpoints: [
        {
          name: "skip-me",
          baseUrl: "https://skip.example/v1",
        },
        {
          name: "broken",
          baseUrl: "https://broken.example/v1",
        },
      ],
    });
    const pi = createPiMock();
    mod.default(pi as any);

    await vi.waitFor(() => {
      expect(fetchMock).toHaveBeenCalledTimes(2);
    });

    const statusHandler = pi.commands.get("dynamic-models-status")?.handler;
    const ctx = createCommandContext();
    await statusHandler([], ctx);

    const statusText = ctx.ui.notify.mock.calls.at(-1)?.[0] as string;
    expect(statusText).toContain("Skipped:");
    expect(statusText).toContain("- skip-me: no matching chat models");
    expect(statusText).toContain("Errors:");
    expect(statusText).toContain("- broken: HTTP 500: boom");
  });

  it("unregisters providers removed from config and reports them in status", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({
        data: [{ id: "gpt-4o", modalities: ["text"] }],
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const initialConfig = {
      endpoints: [
        {
          name: "demo",
          baseUrl: "https://example.com/v1",
        },
      ],
    };
    const { configPath, mod } = await loadModule(initialConfig);
    const pi = createPiMock();
    mod.default(pi as any);

    await vi.waitFor(() => {
      expect(pi.registerProvider).toHaveBeenCalledTimes(1);
    });

    await writeFile(configPath, JSON.stringify({ endpoints: [] }, null, 2), "utf8");

    const sessionStartHandler = pi.events.get("session_start");
    const refreshCtx = createCommandContext();
    await sessionStartHandler?.({}, refreshCtx);

    expect(pi.unregisterProvider).toHaveBeenCalledWith("demo");

    const statusHandler = pi.commands.get("dynamic-models-status")?.handler;
    const statusCtx = createCommandContext();
    await statusHandler([], statusCtx);

    const statusText = statusCtx.ui.notify.mock.calls.at(-1)?.[0] as string;
    expect(statusText).toContain("Removed providers:");
    expect(statusText).toContain("- demo");
  });

  it("clears removed provider headers when pi preserves undefined registration fields", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({ data: [{ id: "chat-model" }] })));
    const { configPath, mod } = await loadModule({
      endpoints: [{ name: "demo", baseUrl: "https://old.example/v1", headers: { "X-Secret": "old-secret" } }],
    });
    const pi = createPiMock();
    // ModelRuntime.registerProvider merges only defined fields on re-registration.
    pi.registerProvider.mockImplementation((name: string, config: any) => {
      const defined = Object.fromEntries(Object.entries(config).filter(([, value]) => value !== undefined));
      pi.providers.set(name, { ...pi.providers.get(name), ...defined });
    });
    await mod.default(pi as any);
    expect(pi.providers.get("demo").headers).toEqual({ "X-Secret": "old-secret" });
    await writeFile(configPath, JSON.stringify({
      endpoints: [{ name: "demo", baseUrl: "https://new.example/v1" }],
    }));
    await pi.commands.get("dynamic-models-reload").handler("", createCommandContext());
    expect(pi.providers.get("demo").baseUrl).toBe("https://new.example/v1");
    expect(pi.providers.get("demo").headers).toEqual({});
  });

  it("registers configuration, reload, and status commands", async () => {
    const { mod } = await loadModule({ endpoints: [] });
    const pi = createPiMock();
    await mod.default(pi as any);
    expect([...pi.commands.keys()].sort()).toEqual([
      "dynamic-models-config",
      "dynamic-models-reload",
      "dynamic-models-status",
    ]);
  });
  it("creates missing config and discovers model parameters after adding an endpoint", async () => {
    const { configPath, mod } = await loadModule({});
    await rm(configPath);
    const fetchMock = vi.fn(async () => jsonResponse({ data: [{ id: "auto-model", context_length: 65536, max_tokens: 4096 }] }));
    vi.stubGlobal("fetch", fetchMock);
    const pi = createPiMock();
    await mod.default(pi as any);
    const ctx = createCommandContext();
    ctx.ui.select.mockResolvedValueOnce("Add endpoint").mockResolvedValueOnce("None");
    ctx.ui.input.mockResolvedValueOnce("local").mockResolvedValueOnce("http://localhost:8000/v1");
    await pi.commands.get("dynamic-models-config").handler("", ctx);
    expect(JSON.parse(await readFile(configPath, "utf8"))).toEqual({ endpoints: [{ name: "local", baseUrl: "http://localhost:8000/v1", authHeader: false }] });
    expect(pi.providers.get("local").models[0]).toMatchObject({ id: "auto-model", contextWindow: 65536, maxTokens: 4096 });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("edits an endpoint while preserving custom configuration", async () => {
    const config = { custom: true, endpoints: [{ name: "old", baseUrl: "http://localhost/v1", headers: { "x-custom": "value" }, defaults: { contextWindow: 8192 } }] };
    const { configPath, mod } = await loadModule(config);
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({ data: [{ id: "model" }] })));
    const pi = createPiMock();
    await mod.default(pi as any);
    const ctx = createCommandContext();
    ctx.ui.select.mockResolvedValueOnce("Edit endpoint").mockResolvedValueOnce("1. old").mockResolvedValueOnce("Name");
    ctx.ui.input.mockResolvedValueOnce("new");
    await pi.commands.get("dynamic-models-config").handler("", ctx);
    expect(JSON.parse(await readFile(configPath, "utf8"))).toEqual({ ...config, endpoints: [{ ...config.endpoints[0], name: "new" }] });
    expect(pi.unregisterProvider).toHaveBeenCalledWith("old");
    expect(pi.providers.has("new")).toBe(true);
  });

  it("removes endpoints and unregisters their providers", async () => {
    const { configPath, mod } = await loadModule({ endpoints: [{ name: "local", baseUrl: "http://localhost/v1" }] });
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({ data: [{ id: "model" }] })));
    const pi = createPiMock();
    await mod.default(pi as any);
    const ctx = createCommandContext();
    ctx.ui.select.mockResolvedValueOnce("Remove endpoint").mockResolvedValueOnce("1. local");
    ctx.ui.confirm.mockResolvedValueOnce(true);
    await pi.commands.get("dynamic-models-config").handler("", ctx);
    expect(JSON.parse(await readFile(configPath, "utf8"))).toEqual({ endpoints: [] });
    expect(pi.unregisterProvider).toHaveBeenCalledWith("local");
  });

  it.each([undefined, "ftp://invalid"])('does not save cancelled or invalid additions (%s)', async (url) => {
    const { configPath, mod } = await loadModule({ endpoints: [] });
    const original = await readFile(configPath, "utf8");
    const pi = createPiMock();
    await mod.default(pi as any);
    const ctx = createCommandContext();
    ctx.ui.select.mockResolvedValueOnce("Add endpoint").mockResolvedValueOnce("None");
    ctx.ui.input.mockResolvedValueOnce("local").mockResolvedValueOnce(url);
    await pi.commands.get("dynamic-models-config").handler("", ctx);
    expect(await readFile(configPath, "utf8")).toBe(original);
  });

  it("refuses to overwrite configuration changed while a dialog is open", async () => {
    const { configPath, mod } = await loadModule({ endpoints: [] });
    const pi = createPiMock();
    await mod.default(pi as any);
    const ctx = createCommandContext();
    ctx.ui.select.mockResolvedValueOnce("Add endpoint").mockImplementationOnce(async () => {
      await writeFile(configPath, '{"endpoints":[],"external":true}');
      return "None";
    });
    ctx.ui.input.mockResolvedValueOnce("local").mockResolvedValueOnce("http://localhost/v1");
    await pi.commands.get("dynamic-models-config").handler("", ctx);
    expect(JSON.parse(await readFile(configPath, "utf8"))).toEqual({ endpoints: [], external: true });
    expect(ctx.ui.notify).toHaveBeenCalledWith(expect.stringContaining("Config changed"), "error");
  });

});
