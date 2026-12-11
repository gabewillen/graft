/**
 * The scribe machine: serializes fire-and-forget writes (status mirrors, trace lines, reports).
 *
 * Faithful TypeScript port of `graft/machine/scribe.py` on `@stateforward/hsm.ts`.
 */

import * as hsm from "@stateforward/hsm.ts";
import {
  ErrorEvent,
  defer,
  defineModel,
  effect,
  forward,
  guard,
  initial,
  io,
  on,
  sendSelf,
  state,
  target,
  transition,
  type HsmContext,
  type HsmEvent,
  type MachineAware,
} from "./plumbing.js";
import type { ScribeHost, ScribeNote } from "./types.js";

export interface ScribeMachines {
  host: ScribeHost;
  session: hsm.Instance | null;
  scribe: Scribe | null;
  timelines: Record<string, hsm.Instance>;
}

export class Scribe extends hsm.Instance implements MachineAware {
  readonly host: ScribeHost;
  readonly machines: ScribeMachines;
  note: ScribeNote | null = null;

  constructor(machines: ScribeMachines) {
    super();
    this.host = machines.host;
    this.machines = machines;
  }
}

function scribeWrite(inst: Scribe, _event: HsmEvent): unknown {
  const note = inst.note;
  if (!note) {
    return undefined;
  }
  const [action] = note;
  switch (action.method) {
    case "mirror":
      return inst.host.mirror(action.tl, action.status);
    case "report":
      return inst.host.report(
        action.kind,
        action.src,
        action.branches,
        action.error,
        action.quiet,
        action.background,
        action.fails ?? [],
      );
    case "flush":
      return inst.host.flush();
    case "trace":
      return inst.host.trace(action.text);
    case "traceLine":
      return inst.host.traceLine(action.text);
    case "graftFailed":
      return inst.host.graftFailed(action.tl, action.error);
    case "markWithdrawn":
      return inst.host.markWithdrawn(action.timelines, action.rows);
    case "closeToolUses":
      return inst.host.closeToolUses(action.tl, action.known);
  }
}

function takeNote(_ctx: HsmContext, inst: Scribe, event: HsmEvent): void {
  inst.note = event.data as ScribeNote;
}

function isReport(_ctx: HsmContext, inst: Scribe, _event: HsmEvent): boolean {
  return inst.note !== null && inst.note[0].method === "report";
}

function isFlush(_ctx: HsmContext, inst: Scribe, _event: HsmEvent): boolean {
  return inst.note !== null && inst.note[0].method === "flush";
}

function toldAfterWrite(ctx: HsmContext, inst: Scribe, event: HsmEvent): boolean {
  return (
    inst.note !== null &&
    inst.note[1] !== null &&
    !isReport(ctx, inst, event) &&
    !isFlush(ctx, inst, event)
  );
}

function reportLine(_ctx: HsmContext, inst: Scribe, event: HsmEvent): void {
  const [line, fails] = event.data as [string | null, readonly string[]];
  if (line !== null) {
    forward(inst.machines.session, "report", [line, [...fails]]);
  }
}

function flushed(_ctx: HsmContext, inst: Scribe, _event: HsmEvent): void {
  forward(inst.machines.session, "scribe_flushed");
}

function tellKept(_ctx: HsmContext, inst: Scribe, _event: HsmEvent): void {
  const error = inst.note ? inst.note[1] : null;
  const note: ScribeNote = [
    {
      method: "report",
      kind: "machine",
      src: null,
      branches: [],
      error,
      quiet: false,
      background: false,
    },
    null,
  ];
  sendSelf(inst, "note", note);
}

function reportWrite(_ctx: HsmContext, inst: Scribe, event: HsmEvent): void {
  const note: ScribeNote = [
    {
      method: "report",
      kind: "mirror",
      src: null,
      branches: [],
      error: event.data,
      quiet: false,
      background: false,
    },
    null,
  ];
  sendSelf(inst, "note", note);
}

function lineLost(_ctx: HsmContext, inst: Scribe, event: HsmEvent): void {
  forward(inst.machines.session, "failure", [event.data]);
}

export const SCRIBE = defineModel(
  "Scribe",
  initial(target("ready")),
  state(
    "ready",
    transition(...on("note"), target("../writing"), effect<Scribe>(takeNote)),
  ),
  state(
    "writing",
    io<Scribe>("written", scribeWrite),
    defer("note"),
    transition(...on("written"), target("../ready"), guard<Scribe>(isReport), effect<Scribe>(reportLine)),
    transition(...on("written"), target("../ready"), guard<Scribe>(isFlush), effect<Scribe>(flushed)),
    transition(...on("written"), target("../ready"), guard<Scribe>(toldAfterWrite), effect<Scribe>(tellKept)),
    transition(...on("written"), target("../ready")),
    transition(...on(ErrorEvent), target("../ready"), guard<Scribe>(isReport), effect<Scribe>(lineLost)),
    transition(...on(ErrorEvent), target("../ready"), effect<Scribe>(reportWrite)),
  ),
);
