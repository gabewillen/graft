/**
 * Ambient type declarations matching installed Pi v1.10.0 packages:
 *   @earendil-works/pi-agent-core
 *   @earendil-works/pi-ai
 *   @earendil-works/pi-tui
 *   @earendil-works/pi-coding-agent
 *
 * Kept local so `@earendil-works/pi-*` remain strictly `peerDependencies: "*"`
 * with zero physical duplicate copies in `node_modules/`.
 */

declare module "@earendil-works/pi-agent-core" {
  import type {
    Api,
    AssistantMessage,
    AssistantMessageEvent,
    AssistantMessageEventStream,
    ImageContent,
    JsonValue,
    Message,
    Model,
    SimpleStreamOptions,
    TextContent,
    Tool,
    ToolResultMessage,
    TranscriptContext,
    Usage,
  } from "@earendil-works/pi-ai";

  export type ThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
  export type ToolExecutionMode = "sequential" | "parallel";

  export interface CustomAgentMessages {}
  export type AgentMessage = Message | CustomAgentMessages[keyof CustomAgentMessages];

  export interface AgentToolResult<T = JsonValue | undefined> {
    content: (TextContent | ImageContent)[];
    details: T;
    structuredContent?: JsonValue;
    usage?: Usage;
    isError?: boolean;
    terminate?: boolean;
  }

  export type AgentToolUpdateCallback<T = any> = (partialResult: AgentToolResult<T>) => void;

  export interface AgentTool<TParameters extends object = object, TDetails = any>
    extends Tool<TParameters> {
    label: string;
    prepareArguments?: (args: unknown) => any;
    outputSchema?: object;
    execute: (
      toolCallId: string,
      params: any,
      signal?: AbortSignal,
      onUpdate?: AgentToolUpdateCallback<TDetails>,
    ) => Promise<AgentToolResult<TDetails>>;
    replay?: "never" | "safe";
    executionMode?: ToolExecutionMode;
  }

  export type StreamFn = (
    model: Model<Api>,
    context: TranscriptContext,
    options?: SimpleStreamOptions,
  ) => AssistantMessageEventStream | Promise<AssistantMessageEventStream>;

  export type {
    Api,
    AssistantMessage,
    AssistantMessageEvent,
    AssistantMessageEventStream,
    Message,
    Model,
    SimpleStreamOptions,
    ToolResultMessage,
    TranscriptContext,
    Usage,
  };
}

declare module "@earendil-works/pi-ai" {
  export type KnownApi =
    | "openai-completions"
    | "mistral-conversations"
    | "openai-responses"
    | "azure-openai-responses"
    | "openai-codex-responses"
    | "anthropic-messages"
    | "bedrock-converse-stream"
    | "google-generative-ai"
    | "google-vertex"
    | "pi-messages";
  export type Api = KnownApi | (string & {});
  export type ProviderId = string;
  export type ThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
  export type ModelThinkingLevel = Exclude<ThinkingLevel, "off">;
  export type ToolChoice = "auto" | "none";
  export type StopReason =
    | "pending"
    | "stop"
    | "length"
    | "toolUse"
    | "error"
    | "aborted"
    | "deferred";

  export type JsonValue =
    | null
    | boolean
    | number
    | string
    | readonly JsonValue[]
    | JsonObject;
  export type JsonObject = { [key: string]: JsonValue };

  export interface TextContent {
    type: "text";
    text: string;
    textSignature?: string;
  }

  export interface ThinkingContent {
    type: "thinking";
    thinking: string;
    thinkingSignature?: string;
    redacted?: boolean;
  }

  export interface ImageContent {
    type: "image";
    data: string;
    mimeType: string;
  }

  export interface ToolCall {
    type: "toolCall";
    id: string;
    name: string;
    arguments: JsonObject;
    thoughtSignature?: string;
    namespace?: string;
    argumentsError?: string;
  }

  export interface Usage {
    input: number;
    output: number;
    cacheRead: number;
    cacheWrite: number;
    cacheWrite1h?: number;
    reasoning?: number;
    totalTokens: number;
    cost: {
      input: number;
      output: number;
      cacheRead: number;
      cacheWrite: number;
      total: number;
      totalFromProvider?: boolean;
    };
  }

  export interface Tool<TParameters extends object = object> {
    name: string;
    description: string;
    parameters: TParameters;
  }

  export interface ToolReference {
    name: string;
  }

  export interface SystemMessage {
    role: "system";
    content: string | TextContent[];
    sections?: Record<string, string | null>;
    toolsAdded?: Tool[];
    toolsRemoved?: ToolReference[];
    timestamp: number;
  }

  export interface UserMessage {
    role: "user";
    content: string | (TextContent | ImageContent)[];
    timestamp: number;
  }

  export interface AssistantMessage {
    role: "assistant";
    content: (TextContent | ThinkingContent | ToolCall)[];
    api: Api;
    provider: ProviderId;
    model: string;
    responseModel?: string;
    responseId?: string;
    providerThinkingLevel?: string;
    thinkingLevel?: ModelThinkingLevel;
    usage: Usage;
    stopReason: StopReason;
    errorMessage?: string;
    rawStopReason?: string;
    endTurn?: boolean;
    timestamp: number;
    durationMs?: number;
  }

  export interface ToolResultMessage<TDetails = JsonValue> {
    role: "toolResult";
    toolCallId: string;
    toolName: string;
    content: (TextContent | ImageContent)[];
    details?: TDetails;
    usage?: Usage;
    isError: boolean;
    timestamp: number;
    durationMs?: number;
  }

  export type Message = SystemMessage | UserMessage | AssistantMessage | ToolResultMessage;

  export interface Context {
    systemPrompt?: string;
    messages: Message[];
    tools?: Tool[];
  }

  declare const transcriptContextBrand: unique symbol;
  export type TranscriptContext = {
    messages: Message[];
    readonly [transcriptContextBrand]: true;
  };

  export type ProviderHeaders = Record<string, string | null>;

  export interface StreamOptions {
    signal?: AbortSignal;
    apiKey?: string;
    headers?: ProviderHeaders;
    temperature?: number;
    maxTokens?: number;
    sessionId?: string;
    timeoutMs?: number;
    metadata?: Record<string, unknown>;
  }

  export interface SimpleStreamOptions extends StreamOptions {
    toolChoice?: ToolChoice;
    reasoning?: ThinkingLevel;
  }

  export interface ModelsRequestTransforms {
    transformHeaders?: (headers: ProviderHeaders) => ProviderHeaders | Promise<ProviderHeaders>;
  }

  export type ModelsSimpleStreamOptions = SimpleStreamOptions & ModelsRequestTransforms;

  export type AssistantMessageEvent =
    | { type: "start"; partial: AssistantMessage }
    | { type: "text_start"; contentIndex: number; partial: AssistantMessage }
    | { type: "text_delta"; contentIndex: number; delta: string; partial: AssistantMessage }
    | { type: "text_end"; contentIndex: number; content: string; partial: AssistantMessage }
    | { type: "thinking_start"; contentIndex: number; partial: AssistantMessage }
    | { type: "thinking_delta"; contentIndex: number; delta: string; partial: AssistantMessage }
    | { type: "thinking_end"; contentIndex: number; content: string; partial: AssistantMessage }
    | { type: "toolcall_start"; contentIndex: number; partial: AssistantMessage }
    | { type: "toolcall_delta"; contentIndex: number; delta: string; partial: AssistantMessage }
    | { type: "toolcall_end"; contentIndex: number; toolCall: ToolCall; partial: AssistantMessage }
    | {
        type: "done";
        reason: Extract<StopReason, "stop" | "length" | "toolUse" | "deferred">;
        message: AssistantMessage;
      }
    | {
        type: "error";
        reason: Extract<StopReason, "aborted" | "error">;
        error: AssistantMessage;
      };

  export class EventStream<T, R = T> implements AsyncIterable<T> {
    constructor(isComplete: (event: T) => boolean, extractResult: (event: T) => R);
    push(event: T): void;
    end(result?: R): void;
    [Symbol.asyncIterator](): AsyncIterator<T>;
    result(): Promise<R>;
  }

  export class AssistantMessageEventStream extends EventStream<
    AssistantMessageEvent,
    AssistantMessage
  > {
    constructor();
    push(event: AssistantMessageEvent): void;
    end(result?: AssistantMessage): void;
  }

  export interface Model<TApi extends Api = Api> {
    id: string;
    name: string;
    api: TApi;
    provider: ProviderId;
    baseUrl: string;
    input: ("text" | "image")[];
    type?: "chat";
    reasoning: boolean;
    contextWindow: number;
    maxTokens: number;
    cost: {
      input: number;
      output: number;
      cacheRead: number;
      cacheWrite: number;
    };
    headers?: Record<string, string>;
  }
}

declare module "@earendil-works/pi-tui" {
  export interface Component {
    render(width: number): string[];
    invalidate?(): void;
  }

  export interface TUI {
    requestRender(): void;
  }

  export interface AutocompleteItem {
    value: string;
    label: string;
    description?: string;
  }

  export type KeyId = string;
  export type Keybinding = string;

  export interface DefaultTextStyle {
    color?: (text: string) => string;
    bgColor?: (text: string) => string;
    bold?: boolean;
    italic?: boolean;
    strikethrough?: boolean;
    underline?: boolean;
  }

  export interface MarkdownTheme {
    heading: (text: string) => string;
    link: (text: string) => string;
    linkUrl: (text: string) => string;
    code: (text: string) => string;
    codeBlock: (text: string) => string;
    codeBlockBorder: (text: string) => string;
    quote: (text: string) => string;
    quoteBorder: (text: string) => string;
    hr: (text: string) => string;
    listBullet: (text: string) => string;
    bold: (text: string) => string;
    italic: (text: string) => string;
    strikethrough: (text: string) => string;
    underline: (text: string) => string;
    highlightCode?: (code: string, lang?: string) => string[];
    codeBlockIndent?: string;
  }

  export interface MarkdownOptions {
    preserveOrderedListMarkers?: boolean;
    preserveBackslashEscapes?: boolean;
    transform?: (markdown: string, availableWidth: number) => string;
    renderLatex?: boolean;
  }

  export class Markdown implements Component {
    constructor(
      text: string,
      paddingX: number,
      paddingY: number,
      theme: MarkdownTheme,
      defaultTextStyle?: DefaultTextStyle,
      options?: MarkdownOptions,
    );
    setText(text: string): void;
    invalidate(): void;
    render(width: number): string[];
  }

  export class Text implements Component {
    constructor(
      text?: string,
      paddingX?: number,
      paddingY?: number,
      customBgFn?: (text: string) => string,
    );
    setText(text: string): void;
    setCustomBgFn(customBgFn?: (text: string) => string): void;
    setPaddingX(paddingX: number): void;
    invalidate(): void;
    render(width: number): string[];
  }
}

declare module "@earendil-works/pi-coding-agent" {
  import type {
    AgentMessage,
    AgentTool,
    AgentToolResult,
    AgentToolUpdateCallback,
    ThinkingLevel,
    ToolExecutionMode,
  } from "@earendil-works/pi-agent-core";
  import type {
    Api,
    AssistantMessage,
    AssistantMessageEventStream,
    Context,
    ImageContent,
    JsonValue,
    Model,
    ModelsSimpleStreamOptions,
    TextContent,
  } from "@earendil-works/pi-ai";
  import type {
    AutocompleteItem,
    Component,
    Keybinding,
    KeyId,
    MarkdownTheme,
    TUI,
  } from "@earendil-works/pi-tui";

  export interface Theme {
    fg(color: string, text: string): string;
    bg(color: string, text: string): string;
    bold(text: string): string;
    italic(text: string): string;
    underline(text: string): string;
    inverse(text: string): string;
    strikethrough(text: string): string;
  }

  export function getMarkdownTheme(): MarkdownTheme;

  export interface CustomMessage<T = unknown> {
    role: "custom";
    customType: string;
    content: string | (TextContent | ImageContent)[];
    display: boolean;
    details?: T;
    timestamp: number;
  }

  export interface KeybindingHints {
    keyText(keybinding: Keybinding): string;
    keyHint(keybinding: Keybinding, description: string): string;
  }

  export interface MessageRenderOptions extends KeybindingHints {
    expanded: boolean;
    outputPad: number;
  }

  export type MessageRenderer<T = unknown> = (
    message: CustomMessage<T>,
    options: MessageRenderOptions,
    theme: Theme,
  ) => Component | undefined;

  export type WidgetPlacement = "aboveEditor" | "belowEditor";

  export interface ExtensionWidgetOptions {
    placement?: WidgetPlacement;
  }

  export type TerminalInputHandler = (
    data: string,
  ) => { consume?: boolean; data?: string } | undefined;

  export interface ExtensionUIDialogOptions {
    signal?: AbortSignal;
    timeout?: number;
  }

  export interface ExtensionUIContext {
    select(
      title: string,
      options: string[],
      opts?: ExtensionUIDialogOptions,
    ): Promise<string | undefined>;
    confirm(title: string, message: string, opts?: ExtensionUIDialogOptions): Promise<boolean>;
    input(
      title: string,
      placeholder?: string,
      opts?: ExtensionUIDialogOptions,
    ): Promise<string | undefined>;
    notify(message: string, type?: "info" | "warning" | "error"): void;
    onTerminalInput(handler: TerminalInputHandler): () => void;
    setStatus(key: string, text: string | undefined): void;
    setWorkingMessage(message?: string): void;
    setWorkingVisible(visible: boolean): void;
    setWidget(key: string, content: string[] | undefined, options?: ExtensionWidgetOptions): void;
    setWidget(
      key: string,
      content: ((tui: TUI, theme: Theme) => Component & { dispose?(): void }) | undefined,
      options?: ExtensionWidgetOptions,
    ): void;
    readonly theme: Theme;
  }

  export interface SessionEntryBase {
    type: string;
    id: string;
    parentId: string | null;
    timestamp: string;
  }

  export interface SessionMessageEntry extends SessionEntryBase {
    type: "message";
    message: AgentMessage;
  }

  export type SessionEntry = SessionMessageEntry | (SessionEntryBase & Record<string, unknown>);

  export interface ReadonlySessionManager {
    getCwd(): string;
    getSessionDir(): string;
    getSessionId(): string;
    getSessionFile(): string | undefined;
    getSessionName(): string | undefined;
    getBranch?(): SessionEntry[];
    getEntries?(): SessionEntry[];
  }

  export class ModelRegistry {
    getAll(): Model<Api>[];
    getAvailable(): Model<Api>[];
    find(provider: string, modelId: string): Model<Api> | undefined;
    hasConfiguredAuth(model: Model<Api>): boolean;
    streamSimple(
      model: Model<Api>,
      context: Context,
      options?: ModelsSimpleStreamOptions,
    ): AssistantMessageEventStream;
    complete(
      model: Model<Api>,
      context: Context,
      options?: ModelsSimpleStreamOptions,
    ): Promise<AssistantMessage>;
  }

  export type ExtensionMode = "tui" | "rpc" | "json" | "print";

  export interface ExtensionContext {
    ui: ExtensionUIContext;
    mode: ExtensionMode;
    hasUI: boolean;
    cwd: string;
    sessionManager: ReadonlySessionManager;
    modelRegistry: ModelRegistry;
    model: Model<any> | undefined;
    thinkingLevel?: ThinkingLevel;
    isIdle(): boolean;
    isProjectTrusted(): boolean;
    signal: AbortSignal | undefined;
    abort(): void;
    hasPendingMessages(): boolean;
    shutdown(): void;
    getSystemPrompt(): string;
  }

  export interface ExecuteToolOptions {
    signal?: AbortSignal;
    onUpdate?: AgentToolUpdateCallback;
  }

  export interface AgentToolCallOutcome {
    toolCall: { type: "toolCall"; id: string; name: string; arguments: Record<string, unknown> };
    result: AgentToolResult<any>;
    isError: boolean;
  }

  export interface ExtensionToolContext extends ExtensionContext {
    readonly tools: readonly AgentTool[];
    executeTool(
      name: string,
      args: unknown,
      options?: ExecuteToolOptions,
    ): Promise<AgentToolCallOutcome>;
  }

  export interface ExtensionCommandContext extends ExtensionContext {
    waitForIdle(): Promise<void>;
  }

  export interface ToolRenderResultOptions {
    expanded: boolean;
    isPartial: boolean;
  }

  export interface ToolRenderContext<TState = any, TArgs = any> extends KeybindingHints {
    args: TArgs;
    toolCallId: string;
    invalidate: () => void;
    lastComponent: Component | undefined;
    state: TState;
    cwd: string;
    executionStarted: boolean;
    argsComplete: boolean;
    isPartial: boolean;
    expanded: boolean;
    showImages: boolean;
    isError: boolean;
    durationMs: number | undefined;
    outputPad: number;
  }

  export type ToolExposure = "direct" | "model-only" | "codemode" | "deferred" | "hidden";

  export interface ToolDefinition<
    TParams extends Record<string, unknown> = Record<string, unknown>,
    TDetails = unknown,
    TState = any,
  > {
    name: string;
    label: string;
    description: string;
    promptSnippet?: string;
    promptGuidelines?: string[];
    parameters: TParams;
    renderShell?: "default" | "self";
    prepareArguments?: (args: unknown) => any;
    outputSchema?: Record<string, unknown>;
    exposure?: ToolExposure;
    defaultActive?: boolean;
    executionMode?: ToolExecutionMode;
    execute(
      toolCallId: string,
      params: any,
      signal: AbortSignal | undefined,
      onUpdate: AgentToolUpdateCallback<TDetails> | undefined,
      ctx: ExtensionToolContext,
    ): Promise<AgentToolResult<TDetails>>;
    renderCall?: (
      args: any,
      theme: Theme,
      context: ToolRenderContext<TState, any>,
    ) => Component;
    renderResult?: (
      result: AgentToolResult<TDetails>,
      options: ToolRenderResultOptions,
      theme: Theme,
      context: ToolRenderContext<TState, any>,
    ) => Component;
  }

  export interface BuildSystemPromptOptions {
    customPrompt?: string;
    forceSystemPrompt?: string;
    selectedTools?: string[];
    hiddenTools?: string[];
    toolSnippets?: Record<string, string>;
    toolGuidelines?: Record<string, string[]>;
    promptGuidelines?: string[];
    appendSystemPrompt?: string;
    sections?: Record<string, string>;
    cwd: string;
    contextFiles?: Array<{ path: string; content: string }>;
    skills?: Skill[];
  }

  export type NormalizedBuildSystemPromptOptions = BuildSystemPromptOptions & {
    selectedTools: string[];
    hiddenTools: string[];
    toolSnippets: Record<string, string>;
    toolGuidelines: Record<string, string[]>;
    promptGuidelines: string[];
    appendSystemPrompt: string;
    sections: Record<string, string>;
    contextFiles: Array<{ path: string; content: string }>;
    skills: Skill[];
  };

  export interface SessionBeforeCompactEvent {
    type: "session_before_compact";
    preparation: unknown;
    branchEntries: SessionEntry[];
    customInstructions?: string;
    reason: "manual" | "threshold" | "overflow";
    willRetry: boolean;
    signal: AbortSignal;
  }

  export interface SessionBeforeCompactResult {
    cancel?: boolean;
    compaction?: unknown;
  }

  export interface ContextEvent {
    type: "context";
    messages: AgentMessage[];
  }

  export interface ContextEventResult {
    messages?: AgentMessage[];
  }

  interface BeforeAgentStartEventBase {
    type: "before_agent_start";
    readonly systemPrompt: string;
    systemPromptOptions: NormalizedBuildSystemPromptOptions;
  }

  export interface BeforeAgentStartUserEvent extends BeforeAgentStartEventBase {
    messageType: "user";
    prompt: string;
    images?: ImageContent[];
  }

  export interface BeforeAgentStartCustomEvent extends BeforeAgentStartEventBase {
    messageType: "custom";
    message: CustomMessage;
  }

  export type BeforeAgentStartEvent = BeforeAgentStartUserEvent | BeforeAgentStartCustomEvent;

  export interface BeforeAgentStartEventResult {
    message?: Pick<CustomMessage, "customType" | "content" | "display" | "details">;
    systemPrompt?: string;
  }

  export interface AgentStartEvent {
    type: "agent_start";
  }

  export interface AgentEndEvent {
    type: "agent_end";
    messages: AgentMessage[];
  }

  export interface AgentSettledEvent {
    type: "agent_settled";
    aborted: boolean;
  }

  export interface MessageEndEvent {
    type: "message_end";
    message: AgentMessage;
  }

  export interface MessageEndEventResult {
    message?: AgentMessage;
  }

  export interface ToolCallEvent {
    type: "tool_call";
    toolCallId: string;
    parentToolCallId?: string;
    toolName: string;
    input: Record<string, unknown>;
  }

  export interface ToolCallEventResult {
    block?: boolean;
    reason?: string;
    terminate?: boolean;
  }

  export interface SessionStartEvent {
    type: "session_start";
    reason: "startup" | "reload" | "new" | "resume" | "fork";
    previousSessionFile?: string;
  }

  export interface SessionShutdownEvent {
    type: "session_shutdown";
    reason: "quit" | "reload" | "new" | "resume" | "fork";
    targetSessionFile?: string;
  }

  export type ModelSelectSource = "set" | "cycle" | "restore";

  export interface ModelSelectEvent {
    type: "model_select";
    model: Model<any>;
    previousModel: Model<any> | undefined;
    source: ModelSelectSource;
  }

  export interface ThinkingLevelSelectEvent {
    type: "thinking_level_select";
    level: ThinkingLevel;
    previousLevel: ThinkingLevel;
  }

  export type InputSource = "interactive" | "rpc" | "extension";

  export interface InputEvent {
    type: "input";
    text: string;
    images?: ImageContent[];
    source: InputSource;
    streamingBehavior?: "steer" | "followUp";
  }

  export type InputEventResult =
    | { action: "continue" }
    | { action: "transform"; text: string; images?: ImageContent[] }
    | { action: "handled" };

  export type ExtensionHandler<E, R = undefined> = (
    event: E,
    ctx: ExtensionContext,
  ) => Promise<R | void> | R | void;

  export interface RegisteredCommand {
    name: string;
    description?: string;
    getArgumentCompletions?: (
      argumentPrefix: string,
    ) => AutocompleteItem[] | null | Promise<AutocompleteItem[] | null>;
    handler: (args: string, ctx: ExtensionCommandContext) => Promise<void>;
  }

  export type SourceScope = "user" | "project" | "temporary";
  export type SourceOrigin = "package" | "top-level";

  export interface SourceInfo {
    path: string;
    source: string;
    scope: SourceScope;
    origin: SourceOrigin;
    baseDir?: string;
    changelogPath?: string;
  }

  export interface ResourceCollision {
    resourceType: "extension" | "skill" | "prompt" | "theme";
    name: string;
    winnerPath: string;
    loserPath: string;
    winnerSource?: string;
    loserSource?: string;
  }

  export interface ResourceDiagnostic {
    type: "warning" | "error" | "collision";
    message: string;
    path?: string;
    collision?: ResourceCollision;
  }

  export interface SkillFrontmatter {
    name?: string;
    description?: string;
    "disable-model-invocation"?: boolean;
    [key: string]: unknown;
  }

  export interface Skill {
    name: string;
    description: string;
    filePath: string;
    baseDir: string;
    sourceInfo: SourceInfo;
    disableModelInvocation: boolean;
  }

  export interface LoadSkillsResult {
    skills: Skill[];
    diagnostics: ResourceDiagnostic[];
  }

  export interface LoadSkillsOptions {
    cwd: string;
    agentDir: string;
    skillPaths: string[];
    includeDefaults: boolean;
  }

  export type SlashCommandSource = "extension" | "prompt" | "skill";

  export interface SlashCommandInfo {
    name: string;
    description?: string;
    source: SlashCommandSource;
    sourceInfo: SourceInfo;
  }

  export interface Settings {
    skills?:
      | string[]
      | {
          enableSkillCommands?: boolean;
          customDirectories?: string[];
        };
    enableSkillCommands?: boolean;
    [key: string]: unknown;
  }

  export interface ExtensionAPI {
    on(event: "session_start", handler: ExtensionHandler<SessionStartEvent>): () => void;
    on(
      event: "session_before_compact",
      handler: ExtensionHandler<SessionBeforeCompactEvent, SessionBeforeCompactResult>,
    ): () => void;
    on(event: "session_shutdown", handler: ExtensionHandler<SessionShutdownEvent>): () => void;
    on(event: "context", handler: ExtensionHandler<ContextEvent, ContextEventResult>): () => void;
    on(
      event: "before_agent_start",
      handler: ExtensionHandler<BeforeAgentStartEvent, BeforeAgentStartEventResult>,
    ): () => void;
    on(event: "agent_start", handler: ExtensionHandler<AgentStartEvent>): () => void;
    on(event: "agent_end", handler: ExtensionHandler<AgentEndEvent>): () => void;
    on(event: "agent_settled", handler: ExtensionHandler<AgentSettledEvent>): () => void;
    on(
      event: "message_end",
      handler: ExtensionHandler<MessageEndEvent, MessageEndEventResult>,
    ): () => void;
    on(event: "tool_call", handler: ExtensionHandler<ToolCallEvent, ToolCallEventResult>): () => void;
    on(event: "model_select", handler: ExtensionHandler<ModelSelectEvent>): () => void;
    on(
      event: "thinking_level_select",
      handler: ExtensionHandler<ThinkingLevelSelectEvent>,
    ): () => void;
    on(event: "input", handler: ExtensionHandler<InputEvent, InputEventResult>): () => void;

    registerTool<
      TParams extends Record<string, unknown> = Record<string, unknown>,
      TDetails = unknown,
      TState = any,
    >(tool: ToolDefinition<TParams, TDetails, TState>): void;
    registerCommand(name: string, options: Omit<RegisteredCommand, "name">): void;
    registerShortcut(
      shortcut: KeyId,
      options: {
        description?: string;
        handler: (ctx: ExtensionContext) => Promise<void> | void;
      },
    ): void;
    registerFlag(
      name: string,
      options:
        | { description?: string; type: "boolean"; default?: boolean }
        | { description?: string; type: "string"; default?: string },
    ): void;
    getFlag(name: string): boolean | string | undefined;
    registerMessageRenderer<T = unknown>(customType: string, renderer: MessageRenderer<T>): void;
    sendMessage<T = unknown>(
      message: Pick<CustomMessage<T>, "customType" | "content" | "display" | "details">,
      options?: {
        triggerTurn?: boolean;
        deliverAs?: "steer" | "followUp" | "nextTurn";
      },
    ): void;
    sendUserMessage(
      content: string | (TextContent | ImageContent)[],
      options?: { deliverAs?: "steer" | "followUp"; expandPromptTemplates?: boolean },
    ): void;
    appendEntry<T = unknown>(customType: string, data?: T): void;
    getActiveTools(): string[];
    setActiveTools?(toolNames: string[]): void;
    getSettings(): Settings;
    getCommands(): SlashCommandInfo[];
    getThinkingLevel(): ThinkingLevel;
    setThinkingLevel(level: ThinkingLevel): void;
  }

  export type ExtensionFactory = (pi: ExtensionAPI) => void | Promise<void>;

  export function getAgentDir(): string;
  export function loadSkills(options: LoadSkillsOptions): LoadSkillsResult;
  export function loadProjectContextFiles(options: {
    cwd: string;
    agentDir: string;
  }): Array<{
    path: string;
    content: string;
  }>;

  export function createReadTool(cwd: string, options?: Record<string, unknown>): AgentTool<any>;
  export function createGrepTool(cwd: string, options?: Record<string, unknown>): AgentTool<any>;
  export function createFindTool(cwd: string, options?: Record<string, unknown>): AgentTool<any>;
  export function createLsTool(cwd: string, options?: Record<string, unknown>): AgentTool<any>;
  export function createEditTool(cwd: string, options?: Record<string, unknown>): AgentTool<any>;
  export function createWriteTool(cwd: string, options?: Record<string, unknown>): AgentTool<any>;
  export function createBashTool(cwd: string, options?: Record<string, unknown>): AgentTool<any>;
  export function createCodingTools(cwd: string, options?: Record<string, unknown>): AgentTool<any>[];
  export function createReadOnlyTools(cwd: string, options?: Record<string, unknown>): AgentTool<any>[];

  export type { AgentTool, AgentToolResult, ThinkingLevel };
}
