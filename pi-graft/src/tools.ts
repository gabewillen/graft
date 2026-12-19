/**
 * The host's tools, in the shape of an MCP tool definition (spec: Host Interface, Tools).
 *
 * Faithful port of `graft/tools.py`.
 */

// MCP tool names: 1-128 characters of letters, digits, _ - . (the model APIs refuse anything else).
export const TOOL_NAME = /^[A-Za-z0-9_.-]{1,128}$/;

// Canonical model-facing Graft tool names (Pi snake_case `graft_` prefix).
export const GRAFT_TOOL_FORK = "graft_fork";
export const GRAFT_TOOL_STOP = "graft_stop";
export const GRAFT_TOOL_SEARCH = "graft_search";
export const GRAFT_TOOL_MERGE = "graft_merge";

export const GRAFT_TOOL_NAMES = [
  GRAFT_TOOL_FORK,
  GRAFT_TOOL_STOP,
  GRAFT_TOOL_SEARCH,
  GRAFT_TOOL_MERGE,
] as const;

// Graft's own tools: a host tool may not take one of these names.
export const RESERVED: ReadonlySet<string> = new Set<string>(GRAFT_TOOL_NAMES);

export interface ToolDefinition {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
  title?: string;
  outputSchema?: Record<string, unknown>;
  annotations?: Record<string, unknown>;
}

export interface CallToolResultDict {
  content: Array<Record<string, unknown>>;
  isError: boolean;
  structuredContent?: unknown;
}

const ALLOWED_RESULT_KEYS = new Set(["content", "structuredContent", "isError", "_meta"]);

export class CallToolResult {
  readonly content: Array<Record<string, unknown>>;
  readonly structuredContent: unknown;
  readonly isError: boolean;

  constructor(options: {
    content?: Array<Record<string, unknown>>;
    structuredContent?: unknown;
    isError?: boolean;
  } = {}) {
    this.content = options.content ? [...options.content] : [];
    this.structuredContent = options.structuredContent ?? null;
    this.isError = options.isError ?? false;
  }

  toDict(): CallToolResultDict {
    const out: CallToolResultDict = {
      content: [...this.content],
      isError: this.isError,
    };
    if (this.structuredContent !== null && this.structuredContent !== undefined) {
      out.structuredContent = this.structuredContent;
    }
    return out;
  }

  /**
   * Convert a tool function's return value into a CallToolResult:
   * - a string becomes one text block;
   * - a CallToolResult or its MCP JSON form is taken as-is;
   * - anything else returns null (not a valid result).
   */
  static fromValue(value: unknown): CallToolResult | null {
    if (typeof value === "string") {
      return new CallToolResult({ content: [{ type: "text", text: value }] });
    }
    if (value instanceof CallToolResult) {
      return value;
    }
    if (value !== null && typeof value === "object" && !Array.isArray(value)) {
      const obj = value as Record<string, unknown>;
      const keys = Object.keys(obj);
      if (!keys.every((k) => ALLOWED_RESULT_KEYS.has(k))) {
        return null;
      }
      const blocks = obj.content === undefined ? [] : obj.content;
      if (
        Array.isArray(blocks) &&
        blocks.every((b) => b !== null && typeof b === "object" && !Array.isArray(b))
      ) {
        return new CallToolResult({
          content: [...(blocks as Array<Record<string, unknown>>)],
          structuredContent: obj.structuredContent ?? null,
          isError: obj.isError === true,
        });
      }
    }
    return null;
  }

  /**
   * What the model reads: the text blocks, joined; with none, the structured content as JSON.
   */
  text(): string {
    const texts: string[] = [];
    for (const b of this.content) {
      if (b.type === "text" && typeof b.text === "string") {
        texts.push(b.text);
      }
    }
    if (texts.length > 0) {
      return texts.join("\n");
    }
    if (this.structuredContent !== null && this.structuredContent !== undefined) {
      try {
        return JSON.stringify(this.structuredContent);
      } catch {
        return "(structured content that is not JSON)";
      }
    }
    return "";
  }
}

/**
 * Per-invocation context passed to host tools as a second parameter (`fn(args, call)`).
 * Stays strictly in-process (branches never appear on the A2A wire).
 */
export interface ToolContext {
  readonly branch: string;
  readonly branchName: string | null;
  readonly toolUseId: string;
  readonly metadata: Readonly<Record<string, unknown>>;
  readonly signal?: AbortSignal;
}

export function createToolContext(options: {
  branch: string;
  branchName?: string | null;
  toolUseId?: string;
  metadata?: Record<string, unknown>;
  signal?: AbortSignal;
}): ToolContext {
  return Object.freeze({
    branch: options.branch,
    branchName: options.branchName ?? null,
    toolUseId: options.toolUseId ?? "",
    metadata: Object.freeze({ ...(options.metadata ?? {}) }),
    ...(options.signal ? { signal: options.signal } : {}),
  });
}

export type ToolFn = (
  args: Record<string, unknown>,
  call: ToolContext,
) => unknown | Promise<unknown>;

/**
 * Invoke a host tool function: JS/TS functions naturally ignore extra arguments,
 * so passing `(args, call)` works seamlessly for both 1-arg `(args) => ...` and
 * 2-arg `(args, call) => ...` tools.
 */
export function invokeTool(
  fn: ToolFn,
  args: Record<string, unknown>,
  call: ToolContext,
): unknown | Promise<unknown> {
  return fn(args, call);
}

export interface GraftToolOptions {
  name: string;
  inputSchema: Record<string, unknown>;
  fn: ToolFn;
  description?: string;
  title?: string | null;
  outputSchema?: Record<string, unknown> | null;
  annotations?: Record<string, unknown> | null;
}

export class GraftTool {
  readonly name: string;
  readonly inputSchema: Record<string, unknown>;
  readonly fn: ToolFn;
  readonly description: string;
  readonly title: string | null;
  readonly outputSchema: Record<string, unknown> | null;
  readonly annotations: Record<string, unknown> | null;

  constructor(options: GraftToolOptions) {
    if (typeof options.name !== "string" || !TOOL_NAME.test(options.name)) {
      throw new Error(`tool name ${JSON.stringify(options.name)} is not an MCP tool name`);
    }
    if (RESERVED.has(options.name)) {
      throw new Error(`tool name ${JSON.stringify(options.name)} is graft's own`);
    }
    if (
      options.inputSchema === null ||
      typeof options.inputSchema !== "object" ||
      Array.isArray(options.inputSchema) ||
      options.inputSchema.type !== "object"
    ) {
      throw new Error(`tool ${options.name}: inputSchema must be a JSON Schema object (type: object)`);
    }
    if (typeof options.fn !== "function") {
      throw new Error(`tool ${options.name}: fn must be callable`);
    }
    this.name = options.name;
    this.inputSchema = options.inputSchema;
    this.fn = options.fn;
    this.description = options.description ?? "";
    this.title = options.title ?? null;
    this.outputSchema = options.outputSchema ?? null;
    this.annotations = options.annotations ?? null;
  }

  /** The MCP tool definition (without the function). */
  definition(): ToolDefinition {
    const out: ToolDefinition = {
      name: this.name,
      description: this.description,
      inputSchema: this.inputSchema,
    };
    if (this.title !== null) {
      out.title = this.title;
    }
    if (this.outputSchema !== null) {
      out.outputSchema = this.outputSchema;
    }
    if (this.annotations !== null) {
      out.annotations = this.annotations;
    }
    return out;
  }
}

/** Map tools by name; refuses non-GraftTool instances and duplicate names. */
export function byName(tools: readonly GraftTool[]): Record<string, GraftTool> {
  const out: Record<string, GraftTool> = {};
  for (const t of tools) {
    if (!(t instanceof GraftTool)) {
      throw new TypeError(`tools must be GraftTool instances, got ${typeof t}`);
    }
    if (Object.prototype.hasOwnProperty.call(out, t.name)) {
      throw new Error(`two tools are named ${JSON.stringify(t.name)}`);
    }
    out[t.name] = t;
  }
  return out;
}
