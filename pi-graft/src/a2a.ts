/**
 * The A2A (Agent2Agent) objects graft speaks to its host, version 1.0.1 (spec: Host Interface).
 *
 * Faithful port of `graft/a2a.py`.
 *
 * Each class is one A2A object in its ProtoJSON form: `toDict()` gives exactly the JSON the
 * protocol defines (camelCase fields, enum names, unset fields left out) and `fromDict()` takes it
 * back, validating it whole, since what a host sends is untrusted input. Nothing here is graft's
 * own vocabulary: branches, forks and merges never appear in these objects.
 */

export const PROTOCOL_VERSION = "1.0";

// Task states (A2A TaskState), by their ProtoJSON names.
export const SUBMITTED = "TASK_STATE_SUBMITTED" as const;
export const WORKING = "TASK_STATE_WORKING" as const;
export const COMPLETED = "TASK_STATE_COMPLETED" as const;
export const FAILED = "TASK_STATE_FAILED" as const;
export const CANCELED = "TASK_STATE_CANCELED" as const;
export const INPUT_REQUIRED = "TASK_STATE_INPUT_REQUIRED" as const;
export const REJECTED = "TASK_STATE_REJECTED" as const;
export const AUTH_REQUIRED = "TASK_STATE_AUTH_REQUIRED" as const;

export const STATES = [
  SUBMITTED,
  WORKING,
  COMPLETED,
  FAILED,
  CANCELED,
  INPUT_REQUIRED,
  REJECTED,
  AUTH_REQUIRED,
] as const;

export type TaskState = (typeof STATES)[number];

export const TERMINAL: ReadonlySet<string> = new Set([COMPLETED, FAILED, CANCELED, REJECTED]);
export const INTERRUPTED: ReadonlySet<string> = new Set([INPUT_REQUIRED, AUTH_REQUIRED]);

export const ROLE_USER = "ROLE_USER" as const;
export const ROLE_AGENT = "ROLE_AGENT" as const;
export const ROLES = [ROLE_USER, ROLE_AGENT] as const;
export type A2ARole = (typeof ROLES)[number];

// Bounds on what a host may send (spec: Host Interface, Surface): untrusted input never reaches the
// machines unbounded.
export const MAX_TEXT_CHARS = 100_000;
export const MAX_PARTS = 64;
export const MAX_ID_CHARS = 256;
export const MAX_METADATA_CHARS = 16_000;
export const MAX_PAGE_SIZE = 100;
export const MAX_HISTORY = 10_000;
export const RESERVED_METADATA = "graft";

const DECIMAL_RE = /^-?[0-9]{1,10}$/;
const STATES_SET: ReadonlySet<string> = new Set(STATES);
const ROLES_SET: ReadonlySet<string> = new Set(ROLES);

// ------------------------------------------------------------------ errors
export class A2AError extends Error {
  readonly code: number = -32603;
  readonly a2aName: string = "InternalError";

  constructor(message: string) {
    super(message);
    this.name = new.target.name;
    Object.setPrototypeOf(this, new.target.prototype);
  }

  toDict(): Record<string, unknown> {
    return {
      code: this.code,
      message: this.message,
      data: [
        {
          "@type": "type.googleapis.com/google.rpc.ErrorInfo",
          reason: this.a2aName,
          domain: "a2a-protocol.org",
        },
      ],
    };
  }
}

export class InvalidParams extends A2AError {
  override readonly code = -32602;
  override readonly a2aName = "InvalidParamsError";
}

export class TaskNotFound extends A2AError {
  override readonly code = -32001;
  override readonly a2aName = "TaskNotFoundError";
}

export class TaskNotCancelable extends A2AError {
  override readonly code = -32002;
  override readonly a2aName = "TaskNotCancelableError";
}

export class PushNotificationNotSupported extends A2AError {
  override readonly code = -32003;
  override readonly a2aName = "PushNotificationNotSupportedError";
}

export class UnsupportedOperation extends A2AError {
  override readonly code = -32004;
  override readonly a2aName = "UnsupportedOperationError";
}

export class ContentTypeNotSupported extends A2AError {
  override readonly code = -32005;
  override readonly a2aName = "ContentTypeNotSupportedError";
}

// ------------------------------------------------------------------ validation
function asObj(value: unknown, where: string): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new InvalidParams(`${where} must be an object`);
  }
  return value as Record<string, unknown>;
}

function asStr(
  d: Record<string, unknown>,
  key: string,
  where: string,
  options: { required?: boolean; limit?: number } = {},
): string | null {
  const required = options.required ?? false;
  const limit = options.limit ?? MAX_ID_CHARS;
  const value = d[key];
  if (value === undefined || value === null || (value === "" && !required)) {
    if (required) {
      throw new InvalidParams(`${where}.${key} is required`);
    }
    return null;
  }
  if (typeof value !== "string") {
    throw new InvalidParams(`${where}.${key} must be a string`);
  }
  if (required && !value) {
    throw new InvalidParams(`${where}.${key} must not be empty`);
  }
  if (value.length > limit) {
    throw new InvalidParams(`${where}.${key} is longer than ${limit} characters`);
  }
  return value;
}

function asInt(
  d: Record<string, unknown>,
  key: string,
  where: string,
  options: { low: number; high: number },
): number | null {
  let value = d[key];
  if (value === undefined || value === null) {
    return null;
  }
  if (typeof value === "string" && DECIMAL_RE.test(value)) {
    value = Number.parseInt(value, 10);
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new InvalidParams(`${where}.${key} must be an integer`);
  }
  if (value < options.low || value > options.high) {
    throw new InvalidParams(`${where}.${key} must be between ${options.low} and ${options.high}`);
  }
  return value;
}

function asBool(d: Record<string, unknown>, key: string, where: string): boolean | null {
  const value = d[key];
  if (value === undefined || value === null) {
    return null;
  }
  if (typeof value !== "boolean") {
    throw new InvalidParams(`${where}.${key} must be a boolean`);
  }
  return value;
}

function asMetadata(d: Record<string, unknown>, where: string): Record<string, unknown> | null {
  const value = d.metadata;
  if (value === undefined || value === null) {
    return null;
  }
  if (typeof value !== "object" || Array.isArray(value)) {
    throw new InvalidParams(`${where}.metadata must be an object`);
  }
  let size: number;
  try {
    const serialized = JSON.stringify(value);
    if (serialized === undefined) {
      throw new TypeError("non-JSON metadata");
    }
    size = serialized.length;
  } catch (err) {
    const errName = err instanceof Error ? err.name : "Error";
    throw new InvalidParams(`${where}.metadata is not JSON: ${errName}`);
  }
  if (size > MAX_METADATA_CHARS) {
    throw new InvalidParams(`${where}.metadata is larger than ${MAX_METADATA_CHARS} characters`);
  }
  return value as Record<string, unknown>;
}

function asStrings(
  d: Record<string, unknown>,
  key: string,
  where: string,
  limit = 32,
): string[] {
  const value = d[key];
  if (value === undefined || value === null) {
    return [];
  }
  if (
    !Array.isArray(value) ||
    value.length > limit ||
    !value.every((x) => typeof x === "string" && x.length <= MAX_ID_CHARS)
  ) {
    throw new InvalidParams(`${where}.${key} must be a list of at most ${limit} short strings`);
  }
  return [...value];
}

function dropEmpty(d: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(d)) {
    if (v === null || v === undefined) {
      continue;
    }
    if (Array.isArray(v) && v.length === 0) {
      continue;
    }
    if (typeof v === "object" && !Array.isArray(v) && Object.keys(v as object).length === 0) {
      continue;
    }
    out[k] = v;
  }
  return out;
}

// ------------------------------------------------------------------ core objects
export class Part {
  readonly text: string;
  readonly metadata: Record<string, unknown> | null;
  readonly mediaType: string | null;

  constructor(options: {
    text: string;
    metadata?: Record<string, unknown> | null;
    mediaType?: string | null;
  }) {
    this.text = options.text;
    this.metadata = options.metadata ?? null;
    this.mediaType = options.mediaType ?? null;
  }

  toDict(): Record<string, unknown> {
    return dropEmpty({
      text: this.text,
      metadata: this.metadata,
      mediaType: this.mediaType,
    });
  }

  static fromDict(value: unknown, where = "part"): Part {
    const d = asObj(value, where);
    for (const kind of ["raw", "url", "data"] as const) {
      if (d[kind] !== undefined && d[kind] !== null) {
        throw new ContentTypeNotSupported(`${where}: only text parts are supported, not ${kind}`);
      }
    }
    const text = d.text;
    if (typeof text !== "string") {
      throw new InvalidParams(`${where}.text must be a string`);
    }
    const media = asStr(d, "mediaType", where);
    if (media !== null && media !== "text/plain") {
      throw new ContentTypeNotSupported(
        `${where}: media type ${JSON.stringify(media.slice(0, 40))} is not supported; send text/plain`,
      );
    }
    return new Part({
      text,
      metadata: asMetadata(d, where),
      mediaType: media,
    });
  }
}

export class Message {
  readonly messageId: string;
  readonly role: A2ARole;
  readonly parts: Part[];
  readonly contextId: string | null;
  readonly taskId: string | null;
  readonly metadata: Record<string, unknown> | null;
  readonly extensions: string[];
  readonly referenceTaskIds: string[];

  constructor(options: {
    messageId: string;
    role: A2ARole;
    parts: Part[];
    contextId?: string | null;
    taskId?: string | null;
    metadata?: Record<string, unknown> | null;
    extensions?: string[];
    referenceTaskIds?: string[];
  }) {
    this.messageId = options.messageId;
    this.role = options.role;
    this.parts = [...options.parts];
    this.contextId = options.contextId ?? null;
    this.taskId = options.taskId ?? null;
    this.metadata = options.metadata ?? null;
    this.extensions = options.extensions ? [...options.extensions] : [];
    this.referenceTaskIds = options.referenceTaskIds ? [...options.referenceTaskIds] : [];
  }

  get text(): string {
    return this.parts.map((p) => p.text).join("");
  }

  toDict(): Record<string, unknown> {
    return dropEmpty({
      messageId: this.messageId,
      contextId: this.contextId,
      taskId: this.taskId,
      role: this.role,
      parts: this.parts.map((p) => p.toDict()),
      metadata: this.metadata,
      extensions: this.extensions.length > 0 ? this.extensions : null,
      referenceTaskIds: this.referenceTaskIds.length > 0 ? this.referenceTaskIds : null,
    });
  }

  static fromDict(value: unknown, where = "message"): Message {
    const d = asObj(value, where);
    const role = d.role;
    if (typeof role !== "string" || !ROLES_SET.has(role)) {
      throw new InvalidParams(`${where}.role must be one of ${ROLES.join(", ")}`);
    }
    const parts = d.parts;
    if (!Array.isArray(parts) || parts.length === 0) {
      throw new InvalidParams(`${where}.parts must be a non-empty list`);
    }
    if (parts.length > MAX_PARTS) {
      throw new InvalidParams(`${where}.parts has more than ${MAX_PARTS} parts`);
    }
    const messageId = asStr(d, "messageId", where, { required: true })!;
    const parsedParts = parts.map((p, i) => Part.fromDict(p, `${where}.parts[${i}]`));
    const message = new Message({
      messageId,
      role: role as A2ARole,
      parts: parsedParts,
      contextId: asStr(d, "contextId", where),
      taskId: asStr(d, "taskId", where),
      metadata: asMetadata(d, where),
      extensions: asStrings(d, "extensions", where),
      referenceTaskIds: asStrings(d, "referenceTaskIds", where),
    });
    const totalChars = message.parts.reduce((acc, p) => acc + p.text.length, 0);
    if (totalChars > MAX_TEXT_CHARS) {
      throw new InvalidParams(`${where}: text is longer than ${MAX_TEXT_CHARS} characters`);
    }
    return message;
  }
}

export class TaskStatus {
  readonly state: TaskState;
  readonly message: Message | null;
  readonly timestamp: string | null;

  constructor(options: {
    state: TaskState;
    message?: Message | null;
    timestamp?: string | null;
  }) {
    this.state = options.state;
    this.message = options.message ?? null;
    this.timestamp = options.timestamp ?? null;
  }

  toDict(): Record<string, unknown> {
    return dropEmpty({
      state: this.state,
      message: this.message ? this.message.toDict() : null,
      timestamp: this.timestamp,
    });
  }

  static fromDict(value: unknown, where = "status"): TaskStatus {
    const d = asObj(value, where);
    const state = d.state;
    if (typeof state !== "string" || !STATES_SET.has(state)) {
      throw new InvalidParams(`${where}.state must be a task state name`);
    }
    const message = d.message;
    return new TaskStatus({
      state: state as TaskState,
      message: message ? Message.fromDict(message, `${where}.message`) : null,
      timestamp: asStr(d, "timestamp", where),
    });
  }
}

export class Task {
  readonly id: string;
  readonly contextId: string;
  readonly status: TaskStatus;
  readonly history: Message[];
  readonly metadata: Record<string, unknown> | null;

  constructor(options: {
    id: string;
    contextId: string;
    status: TaskStatus;
    history?: Message[];
    metadata?: Record<string, unknown> | null;
  }) {
    this.id = options.id;
    this.contextId = options.contextId;
    this.status = options.status;
    this.history = options.history ? [...options.history] : [];
    this.metadata = options.metadata ?? null;
  }

  toDict(): Record<string, unknown> {
    return dropEmpty({
      id: this.id,
      contextId: this.contextId,
      status: this.status.toDict(),
      history: this.history.length > 0 ? this.history.map((m) => m.toDict()) : null,
      metadata: this.metadata,
    });
  }

  static fromDict(value: unknown, where = "task"): Task {
    const d = asObj(value, where);
    const history = d.history ?? [];
    if (!Array.isArray(history)) {
      throw new InvalidParams(`${where}.history must be a list`);
    }
    return new Task({
      id: asStr(d, "id", where, { required: true })!,
      contextId: asStr(d, "contextId", where, { required: true })!,
      status: TaskStatus.fromDict(d.status, `${where}.status`),
      history: history.map((m, i) => Message.fromDict(m, `${where}.history[${i}]`)),
      metadata: asMetadata(d, where),
    });
  }
}

export class TaskStatusUpdateEvent {
  readonly taskId: string;
  readonly contextId: string;
  readonly status: TaskStatus;
  readonly metadata: Record<string, unknown> | null;

  constructor(options: {
    taskId: string;
    contextId: string;
    status: TaskStatus;
    metadata?: Record<string, unknown> | null;
  }) {
    this.taskId = options.taskId;
    this.contextId = options.contextId;
    this.status = options.status;
    this.metadata = options.metadata ?? null;
  }

  toDict(): Record<string, unknown> {
    return dropEmpty({
      taskId: this.taskId,
      contextId: this.contextId,
      status: this.status.toDict(),
      metadata: this.metadata,
    });
  }

  static fromDict(value: unknown, where = "statusUpdate"): TaskStatusUpdateEvent {
    const d = asObj(value, where);
    return new TaskStatusUpdateEvent({
      taskId: asStr(d, "taskId", where, { required: true })!,
      contextId: asStr(d, "contextId", where, { required: true })!,
      status: TaskStatus.fromDict(d.status, `${where}.status`),
      metadata: asMetadata(d, where),
    });
  }
}

export class StreamResponse {
  readonly task: Task | null;
  readonly message: Message | null;
  readonly statusUpdate: TaskStatusUpdateEvent | null;

  constructor(options: {
    task?: Task | null;
    message?: Message | null;
    statusUpdate?: TaskStatusUpdateEvent | null;
  }) {
    this.task = options.task ?? null;
    this.message = options.message ?? null;
    this.statusUpdate = options.statusUpdate ?? null;
  }

  toDict(): Record<string, unknown> {
    if (this.task !== null) {
      return { task: this.task.toDict() };
    }
    if (this.message !== null) {
      return { message: this.message.toDict() };
    }
    return { statusUpdate: this.statusUpdate!.toDict() };
  }

  static fromDict(value: unknown, where = "event"): StreamResponse {
    const d = asObj(value, where);
    const kinds = (["task", "message", "statusUpdate"] as const).filter(
      (k) => d[k] !== undefined && d[k] !== null,
    );
    if (kinds.length !== 1) {
      throw new InvalidParams(`${where} must hold exactly one of task, message, statusUpdate`);
    }
    const kind = kinds[0];
    if (kind === "task") {
      return new StreamResponse({ task: Task.fromDict(d.task, `${where}.task`) });
    }
    if (kind === "message") {
      return new StreamResponse({ message: Message.fromDict(d.message, `${where}.message`) });
    }
    return new StreamResponse({
      statusUpdate: TaskStatusUpdateEvent.fromDict(d.statusUpdate, `${where}.statusUpdate`),
    });
  }
}

// ------------------------------------------------------------------ requests and responses
export class SendMessageConfiguration {
  readonly acceptedOutputModes: string[];
  readonly historyLength: number | null;
  readonly returnImmediately: boolean;

  constructor(options: {
    acceptedOutputModes?: string[];
    historyLength?: number | null;
    returnImmediately?: boolean;
  } = {}) {
    this.acceptedOutputModes = options.acceptedOutputModes ? [...options.acceptedOutputModes] : [];
    this.historyLength = options.historyLength ?? null;
    this.returnImmediately = options.returnImmediately ?? false;
  }

  toDict(): Record<string, unknown> {
    return dropEmpty({
      acceptedOutputModes: this.acceptedOutputModes.length > 0 ? this.acceptedOutputModes : null,
      historyLength: this.historyLength,
      returnImmediately: this.returnImmediately || null,
    });
  }

  static fromDict(value: unknown, where = "configuration"): SendMessageConfiguration {
    const d = asObj(value, where);
    if (d.taskPushNotificationConfig !== undefined && d.taskPushNotificationConfig !== null) {
      throw new PushNotificationNotSupported("push notifications are not supported");
    }
    return new SendMessageConfiguration({
      acceptedOutputModes: asStrings(d, "acceptedOutputModes", where),
      historyLength: asInt(d, "historyLength", where, { low: 0, high: MAX_HISTORY }),
      returnImmediately: Boolean(asBool(d, "returnImmediately", where)),
    });
  }
}

export class SendMessageRequest {
  readonly message: Message;
  readonly configuration: SendMessageConfiguration;
  readonly metadata: Record<string, unknown> | null;
  readonly tenant: string | null;

  constructor(options: {
    message: Message;
    configuration?: SendMessageConfiguration;
    metadata?: Record<string, unknown> | null;
    tenant?: string | null;
  }) {
    this.message = options.message;
    this.configuration = options.configuration ?? new SendMessageConfiguration();
    this.metadata = options.metadata ?? null;
    this.tenant = options.tenant ?? null;
  }

  toDict(): Record<string, unknown> {
    const cfg = this.configuration.toDict();
    return dropEmpty({
      message: this.message.toDict(),
      configuration: Object.keys(cfg).length > 0 ? cfg : null,
      metadata: this.metadata,
      tenant: this.tenant,
    });
  }

  static fromDict(value: unknown, where = "params"): SendMessageRequest {
    const d = asObj(value, where);
    if (d.message === undefined || d.message === null) {
      throw new InvalidParams(`${where}.message is required`);
    }
    const message = Message.fromDict(d.message, `${where}.message`);
    if (message.role !== ROLE_USER) {
      throw new InvalidParams(`${where}.message.role must be ${ROLE_USER}`);
    }
    if (message.metadata !== null && Object.prototype.hasOwnProperty.call(message.metadata, RESERVED_METADATA)) {
      throw new InvalidParams(
        `${where}.message.metadata: the key ${JSON.stringify(RESERVED_METADATA)} is graft's own`,
      );
    }
    const configuration = d.configuration;
    return new SendMessageRequest({
      message,
      configuration:
        configuration !== undefined && configuration !== null
          ? SendMessageConfiguration.fromDict(configuration, `${where}.configuration`)
          : new SendMessageConfiguration(),
      metadata: asMetadata(d, where),
      tenant: asStr(d, "tenant", where),
    });
  }
}

export class SendMessageResponse {
  readonly task: Task;

  constructor(task: Task) {
    this.task = task;
  }

  toDict(): Record<string, unknown> {
    return { task: this.task.toDict() };
  }
}

export class GetTaskRequest {
  readonly id: string;
  readonly historyLength: number | null;
  readonly tenant: string | null;

  constructor(options: { id: string; historyLength?: number | null; tenant?: string | null }) {
    this.id = options.id;
    this.historyLength = options.historyLength ?? null;
    this.tenant = options.tenant ?? null;
  }

  toDict(): Record<string, unknown> {
    return dropEmpty({
      id: this.id,
      historyLength: this.historyLength,
      tenant: this.tenant,
    });
  }

  static fromDict(value: unknown, where = "params"): GetTaskRequest {
    const d = asObj(value, where);
    return new GetTaskRequest({
      id: asStr(d, "id", where, { required: true })!,
      historyLength: asInt(d, "historyLength", where, { low: 0, high: MAX_HISTORY }),
      tenant: asStr(d, "tenant", where),
    });
  }
}

export class CancelTaskRequest {
  readonly id: string;
  readonly metadata: Record<string, unknown> | null;
  readonly tenant: string | null;

  constructor(options: {
    id: string;
    metadata?: Record<string, unknown> | null;
    tenant?: string | null;
  }) {
    this.id = options.id;
    this.metadata = options.metadata ?? null;
    this.tenant = options.tenant ?? null;
  }

  toDict(): Record<string, unknown> {
    return dropEmpty({
      id: this.id,
      metadata: this.metadata,
      tenant: this.tenant,
    });
  }

  static fromDict(value: unknown, where = "params"): CancelTaskRequest {
    const d = asObj(value, where);
    return new CancelTaskRequest({
      id: asStr(d, "id", where, { required: true })!,
      metadata: asMetadata(d, where),
      tenant: asStr(d, "tenant", where),
    });
  }
}

export class SubscribeToTaskRequest {
  readonly id: string;
  readonly tenant: string | null;

  constructor(options: { id: string; tenant?: string | null }) {
    this.id = options.id;
    this.tenant = options.tenant ?? null;
  }

  toDict(): Record<string, unknown> {
    return dropEmpty({ id: this.id, tenant: this.tenant });
  }

  static fromDict(value: unknown, where = "params"): SubscribeToTaskRequest {
    const d = asObj(value, where);
    return new SubscribeToTaskRequest({
      id: asStr(d, "id", where, { required: true })!,
      tenant: asStr(d, "tenant", where),
    });
  }
}

export class ListTasksRequest {
  readonly contextId: string | null;
  readonly status: TaskState | null;
  readonly pageSize: number | null;
  readonly pageToken: string | null;
  readonly historyLength: number | null;
  readonly includeArtifacts: boolean;
  readonly tenant: string | null;

  constructor(options: {
    contextId?: string | null;
    status?: TaskState | null;
    pageSize?: number | null;
    pageToken?: string | null;
    historyLength?: number | null;
    includeArtifacts?: boolean;
    tenant?: string | null;
  } = {}) {
    this.contextId = options.contextId ?? null;
    this.status = options.status ?? null;
    this.pageSize = options.pageSize ?? null;
    this.pageToken = options.pageToken ?? null;
    this.historyLength = options.historyLength ?? null;
    this.includeArtifacts = options.includeArtifacts ?? false;
    this.tenant = options.tenant ?? null;
  }

  toDict(): Record<string, unknown> {
    return dropEmpty({
      contextId: this.contextId,
      status: this.status,
      pageSize: this.pageSize,
      pageToken: this.pageToken,
      historyLength: this.historyLength,
      includeArtifacts: this.includeArtifacts || null,
      tenant: this.tenant,
    });
  }

  static fromDict(value: unknown, where = "params"): ListTasksRequest {
    const d = asObj(value === undefined || value === null ? {} : value, where);
    const status = d.status;
    if (status !== undefined && status !== null && (typeof status !== "string" || !STATES_SET.has(status))) {
      throw new InvalidParams(`${where}.status must be a task state name`);
    }
    if (d.statusTimestampAfter !== undefined && d.statusTimestampAfter !== null) {
      throw new UnsupportedOperation(
        "statusTimestampAfter is not supported: task statuses carry no timestamp",
      );
    }
    return new ListTasksRequest({
      contextId: asStr(d, "contextId", where),
      status: (status as TaskState | null) ?? null,
      pageSize: asInt(d, "pageSize", where, { low: 1, high: MAX_PAGE_SIZE }),
      pageToken: asStr(d, "pageToken", where),
      historyLength: asInt(d, "historyLength", where, { low: 0, high: MAX_HISTORY }),
      includeArtifacts: Boolean(asBool(d, "includeArtifacts", where)),
      tenant: asStr(d, "tenant", where),
    });
  }
}

export class ListTasksResponse {
  readonly tasks: Task[];
  readonly nextPageToken: string;
  readonly pageSize: number;
  readonly totalSize: number;

  constructor(options: {
    tasks: Task[];
    nextPageToken: string;
    pageSize: number;
    totalSize: number;
  }) {
    this.tasks = [...options.tasks];
    this.nextPageToken = options.nextPageToken;
    this.pageSize = options.pageSize;
    this.totalSize = options.totalSize;
  }

  toDict(): Record<string, unknown> {
    return {
      tasks: this.tasks.map((t) => t.toDict()),
      nextPageToken: this.nextPageToken,
      pageSize: this.pageSize,
      totalSize: this.totalSize,
    };
  }
}

// ------------------------------------------------------------------ discovery
export class AgentSkill {
  readonly id: string;
  readonly name: string;
  readonly description: string;
  readonly tags: string[];

  constructor(options: { id: string; name: string; description: string; tags: string[] }) {
    this.id = options.id;
    this.name = options.name;
    this.description = options.description;
    this.tags = [...options.tags];
  }

  toDict(): Record<string, unknown> {
    return {
      id: this.id,
      name: this.name,
      description: this.description,
      tags: [...this.tags],
    };
  }
}

export class AgentInterface {
  readonly url: string;
  readonly protocolBinding: string;
  readonly protocolVersion: string;

  constructor(options: { url: string; protocolBinding: string; protocolVersion?: string }) {
    this.url = options.url;
    this.protocolBinding = options.protocolBinding;
    this.protocolVersion = options.protocolVersion ?? PROTOCOL_VERSION;
  }

  toDict(): Record<string, unknown> {
    return {
      url: this.url,
      protocolBinding: this.protocolBinding,
      protocolVersion: this.protocolVersion,
    };
  }
}

export class AgentCard {
  readonly name: string;
  readonly description: string;
  readonly version: string;
  readonly supportedInterfaces: AgentInterface[];
  readonly skills: AgentSkill[];
  readonly streaming: boolean;

  constructor(options: {
    name: string;
    description: string;
    version: string;
    supportedInterfaces: AgentInterface[];
    skills: AgentSkill[];
    streaming?: boolean;
  }) {
    this.name = options.name;
    this.description = options.description;
    this.version = options.version;
    this.supportedInterfaces = [...options.supportedInterfaces];
    this.skills = [...options.skills];
    this.streaming = options.streaming ?? true;
  }

  toDict(): Record<string, unknown> {
    return {
      name: this.name,
      description: this.description,
      supportedInterfaces: this.supportedInterfaces.map((i) => i.toDict()),
      version: this.version,
      capabilities: {
        streaming: this.streaming,
        pushNotifications: false,
        extendedAgentCard: false,
      },
      defaultInputModes: ["text/plain"],
      defaultOutputModes: ["text/plain"],
      skills: this.skills.map((s) => s.toDict()),
    };
  }
}
