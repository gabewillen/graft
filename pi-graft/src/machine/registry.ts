/**
 * The `Machines` registry: starts, addresses, and stops the session, scribe, and timeline HSMs.
 *
 * Faithful TypeScript port of `graft/machine/registry.py` on `@stateforward/hsm.ts`.
 */

import * as hsm from "@stateforward/hsm.ts";
import { Deferred, hsmRuntime, makeEvent } from "./plumbing.js";
import { SCRIBE, Scribe } from "./scribe.js";
import { SESSION, Session } from "./session.js";
import { TIMELINE } from "./timeline.js";
import { Timeline } from "./timeline_ops.js";
import { Request, TransitionRefused, type Host } from "./types.js";

/** Registry of machines and event dispatch interface used by the harness. */
export class Machines {
  readonly host: Host;
  readonly timelines: Record<string, Timeline> = {};
  session: Session | null = null;
  scribe: Scribe | null = null;
  root: string | null = null;
  requests = 0;

  constructor(host: Host) {
    this.host = host;
  }

  async startRoot(tl: string, contextId = "context", position = 0): Promise<void> {
    if (this.root !== null) {
      throw new TransitionRefused("root already started");
    }
    this.scribe = new Scribe(this);
    await hsmRuntime.started(null, this.scribe, SCRIBE, hsm.Config({ ID: "scribe" }));
    this.session = new Session(this, contextId, position);
    this.session.root = tl;
    await hsmRuntime.started(null, this.session, SESSION, hsm.Config({ ID: "session" }));
    const sm = new Timeline({
      machines: this,
      timelineId: tl,
      sourceId: null,
      kind: "original",
      canFork: true,
    });
    this.timelines[tl] = sm;
    this.root = tl;
    await hsmRuntime.started(null, sm, TIMELINE, hsm.Config({ ID: tl }));
  }

  future<T = unknown>(): Deferred<T> {
    return new Deferred<T>();
  }

  request(
    text: string,
    task: string | null = null,
    metadata?: Record<string, unknown> | null,
  ): Request {
    this.requests += 1;
    const reply = this.future<unknown>();
    return new Request({
      id: this.requests,
      text,
      reply,
      task,
      metadata: metadata ? { ...metadata } : {},
    });
  }

  private target(tl: string, name: string): hsm.Instance {
    const sm = tl === "session" ? this.session : this.timelines[tl];
    if (!sm) {
      throw new TransitionRefused(`no machine for ${tl}`);
    }
    if (!sm.state()) {
      throw new TransitionRefused(`${tl}: '${name}' refused in state closed (the harness is closed)`);
    }
    return sm;
  }

  async send(tl: string, name: string, data?: unknown): Promise<void> {
    await hsm.Dispatch(null, this.target(tl, name), makeEvent(name, data));
  }

  post(tl: string, name: string, data?: unknown): void {
    void hsm.Dispatch(null, this.target(tl, name), makeEvent(name, data));
  }

  async ask<T>(tl: string, name: string, build: (reply: Deferred<T>) => unknown): Promise<T> {
    const reply = this.future<T>();
    this.post(tl, name, build(reply));
    return await reply.promise;
  }

  /**
   * Graceful shutdown through the Session machine (stops all running grafts, drains joins,
   * closes root, flushes scribe, stops all HSMs), followed by stopping the Session machine itself.
   */
  async close(): Promise<void> {
    if (this.session && this.session.state()) {
      await this.ask<void>("session", "shutdown", (r) => r);
    }
    await this.stop();
  }

  async stop(): Promise<void> {
    for (const sm of Object.values(this.timelines)) {
      if (sm.state()) {
        await hsmRuntime.stop(sm);
      }
    }
    for (const sm of [this.session, this.scribe]) {
      if (sm && sm.state()) {
        await hsmRuntime.stop(sm);
      }
    }
  }
}
