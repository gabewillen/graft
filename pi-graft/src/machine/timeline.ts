/**
 * Timeline (original / focus graft) and background graft state machine graphs and async activities.
 *
 * Faithful TypeScript port of `graft/machine/timeline.py` on `@stateforward/hsm.ts`.
 */

import * as hsm from "@stateforward/hsm.ts";
import {
  ErrorEvent,
  activity,
  choice,
  classifyFailure,
  contextToAbortSignal,
  defer,
  defineModel,
  effect,
  entry,
  exit,
  finalState,
  guard,
  hsmRuntime,
  initial,
  into,
  io,
  isAbortLikeError,
  makeEvent,
  mirrored,
  on,
  rawActivity,
  refuseRequest,
  state,
  target,
  transition,
  type HsmContext,
  type HsmEvent,
  type HsmPart,
} from "./plumbing.js";
import {
  Timeline,
  abandonHead,
  abandonQueuedChildren,
  addRunWaiter,
  addWatcher,
  allChildrenQueued,
  answerEnded,
  answerHandback,
  answerHandedOff,
  answerJoined,
  answerPending,
  answerTrue,
  answersHandback,
  answersInbox,
  applied,
  appliesNext,
  applyFailed,
  applyIo,
  arrivesBehindJoins,
  arrivesWithdrawn,
  askSource,
  beginDriven,
  beginRun,
  bgRunFailedLate,
  branchDone,
  branchDropped,
  branchRefusalNotWritten,
  branchRefusedWritten,
  branchRowIo,
  branchRowLost,
  branchWaits,
  callFinished,
  callFinishedAndForward,
  callsClosed,
  callsNotClosed,
  canForkGuard,
  cancelHead,
  cancelLanded,
  cancelRowsCrashed,
  cancelRowsFailed,
  cancelRowsIo,
  cancelsOnly,
  cancelsWritten,
  carriesCancels,
  checkedWithPending,
  checksFrom,
  closeAbandoned,
  closeAndRelease,
  closeCallsIo,
  closeOutFailed,
  closeOutWritten,
  closeRoot,
  closesClean,
  closesOutAtRest,
  closesOutFirst,
  closingOutIo,
  comeToRest,
  commitIo,
  committed,
  decideJoinReason,
  decline,
  drainsNow,
  dropBranch,
  dropMessage,
  endDriven,
  endRun,
  endedAs,
  endedByJoin,
  endsRun,
  endsWake,
  enqueue,
  errorAlreadyShown,
  errorForUser,
  errorReported,
  errorShown,
  errorToUser,
  finalClean,
  finalOutFirst,
  finalWaits,
  focusBack,
  focusCancelled,
  focusCancelledWithChildren,
  focusDrainsChildren,
  focusFailureIo,
  focusFailureNotRecorded,
  focusQuietHandback,
  focusRunsChildren,
  focusWaitsAfter,
  forced,
  forwardToFocus,
  forwardToSource,
  graftWanted,
  graphAllows,
  handBackJoin,
  handOver,
  handedLiveToAnswer,
  handedLiveWithQueue,
  handedWithdrawsRun,
  handsOver,
  hasJoined,
  hasQueue,
  hasQueuedOnly,
  hasRunningChildren,
  hasUnreported,
  headCancellable,
  headRefused,
  ignore,
  inboxAfter,
  isDriven,
  isExternal,
  isFocus,
  isHeld,
  joinBackIo,
  joinRaised,
  joinsBack,
  keepUnstored,
  lastCommitFailed,
  lastPending,
  letGraftGo,
  madeForLive,
  markFailed,
  markRowsIo,
  mayTry,
  noRunningChildren,
  noteLateWithdrawal,
  noteWithdrawn,
  nothingToMark,
  oneOfPending,
  otherPending,
  ownGraft,
  passInbox,
  preparationCrashed,
  quietAfter,
  recordCrashed,
  recordIo,
  recorded,
  refuseBranchCall,
  refuseCancelCall,
  refuseHead,
  refuseIo,
  rejectIo,
  rejectedInPreparation,
  reportAbandoned,
  reportNext,
  reportOne,
  requestDropped,
  requestFailed,
  requestLive,
  requestWritten,
  retryLeft,
  returnToSource,
  rowLost,
  rowNotWritten,
  rowRecorded,
  rowsMarked,
  rowsWritten,
  runFailedAfterItEnded,
  runGoesOn,
  runJoined,
  runRaised,
  runReplied,
  setClosing,
  setClosingAndForward,
  setFinal,
  setQuietHandback,
  spawnFailed,
  spawned,
  startChecking,
  startJoining,
  startsBusy,
  startsRunning,
  startsWithdrawn,
  stashMessage,
  stopGraft,
  stopLiveChildren,
  stopOne,
  stopsDue,
  takeBranch,
  takeCancel,
  takeHandOver,
  takeHanded,
  takeHandedAndBegin,
  takeInbox,
  takeMessage,
  takePrepared,
  takeRowFailures,
  takeTool,
  tasksOf,
  tellGivenUp,
  tickStop,
  toMark,
  toolRaised,
  toolResultKept,
  toolRowFailed,
  toolRowFailedLate,
  toolRowWritten,
  undone,
  unprepareFailed,
  unprepareIo,
  unspawnFailed,
  viewers,
  wakeRun,
  withdrawAndForward,
  withdrawnAfter,
  withdrawsLate,
  withdrawsLateAtRest,
  withdrawsLateOnly,
  withdrawsOwnFocus,
  withdrawsWaiting,
  writeRequestIo,
} from "./timeline_ops.js";
import { CANCELLED, MESSAGES, REQUESTS, RETURNED } from "./types.js";

// ------------------------------------------------------------------ async activities
// Every activity snapshots all machine inputs synchronously BEFORE its first `await` (AC-06).

async function busyActivity(ctx: HsmContext, inst: Timeline, _event: HsmEvent): Promise<void> {
  const host = inst.host;
  const tl = inst.timelineId;
  const kind = inst.kind;
  const closeOutArgs = [...inst.step.closeOut];
  const unmarked = [...inst.req.unmarked];
  const currentViewers = viewers(inst);
  const woken = inst.mode.name === "wake" ? [...inst.joins.news] : null;
  const runsFor = [
    ...(inst.req.answering !== null ? [inst.req.answering] : []),
    ...inst.req.wokenFor,
  ];
  const tasks = tasksOf(runsFor);
  const { signal, dispose } = contextToAbortSignal(ctx);
  const finish = inst.trackActivity(ctx);

  let outcome;
  try {
    for (const args of closeOutArgs) {
      host.recover(
        args.tl,
        args.known,
        args.closeCalls,
        args.viewers,
        args.rows,
        args.cancels,
      );
    }
    if (unmarked.length > 0) {
      host.markWithdrawn(currentViewers, unmarked);
    }
    outcome = await host.runBusy(tl, kind, woken, tasks, signal);
  } catch (error) {
    dispose();
    finish();
    const failure = classifyFailure(ctx, error);
    if (failure !== null && !ctx.done) {
      void inst.dispatch(inst.context(), makeEvent("run_failed", failure));
    }
    return;
  }
  dispose();
  finish();
  if (!ctx.done) {
    await inst.dispatch(inst.context(), makeEvent("turn_done", outcome));
  }
}

async function backgroundActivity(
  ctx: HsmContext,
  inst: Timeline,
  _event: HsmEvent,
): Promise<void> {
  const host = inst.host;
  const tl = inst.timelineId;
  const { signal, dispose } = contextToAbortSignal(ctx);
  const finish = inst.trackActivity(ctx);

  let outcome;
  try {
    outcome = await host.runBackground(tl, signal);
  } catch (error) {
    dispose();
    finish();
    const failure = classifyFailure(ctx, error);
    if (failure !== null && !ctx.done) {
      void inst.dispatch(inst.context(), makeEvent("run_failed", failure));
    }
    return;
  }
  dispose();
  finish();
  if (!ctx.done) {
    await inst.dispatch(inst.context(), makeEvent("finish", outcome));
  }
}

async function toolActivity(ctx: HsmContext, inst: Timeline, _event: HsmEvent): Promise<void> {
  const host = inst.host;
  const tl = inst.timelineId;
  const call = inst.step.tool!;
  inst.step.unstored[call.use.id] = [call.interrupted, true];
  const { signal, dispose } = contextToAbortSignal(ctx);
  const finish = inst.trackActivity(ctx);

  let content: string;
  let isError: boolean;
  try {
    [content, isError] = await host.callTool(tl, call.use, signal);
  } catch (error) {
    dispose();
    finish();
    const failure = classifyFailure(ctx, error);
    if (failure === null || ctx.done) {
      return;
    }
    const cancelled = isAbortLikeError(error);
    content = cancelled ? call.cancelled : call.failed;
    isError = true;
    void inst.dispatch(inst.context(), makeEvent("tool_returned", [content, isError]));
    return;
  }
  dispose();
  finish();
  if (!ctx.done) {
    void inst.dispatch(inst.context(), makeEvent("tool_returned", [content, isError]));
  }
}

async function storeActivity(ctx: HsmContext, inst: Timeline, _event: HsmEvent): Promise<void> {
  const host = inst.host;
  const tl = inst.timelineId;
  const call = inst.step.tool!;
  const [content, isError] = inst.step.unstored[call.use.id];
  try {
    host.storeResult(tl, call.use, content, isError);
  } catch (error) {
    const failure = classifyFailure(ctx, error);
    if (failure !== null && !ctx.done) {
      void inst.dispatch(inst.context(), makeEvent("tool_unstored", failure));
    }
    return;
  }
  if (!ctx.done) {
    void inst.dispatch(inst.context(), makeEvent("tool_stored"));
  }
}

async function prepareActivity(ctx: HsmContext, inst: Timeline, _event: HsmEvent): Promise<void> {
  const host = inst.host;
  const src = inst.timelineId;
  const branch = inst.step.branch!;
  const unmarked = [...inst.req.unmarked];
  const currentViewers = viewers(inst);
  const { signal, dispose } = contextToAbortSignal(ctx);
  const finish = inst.trackActivity(ctx);

  let prepared;
  try {
    if (unmarked.length > 0) {
      host.markWithdrawn(currentViewers, unmarked);
    }
    prepared = await host.prepareBranch(src, branch, signal);
  } finally {
    dispose();
    finish();
  }
  if (!ctx.done) {
    void inst.dispatch(inst.context(), makeEvent("prepared", prepared));
  }
}

async function spawnActivity(ctx: HsmContext, inst: Timeline, _event: HsmEvent): Promise<void> {
  const machines = inst.machines;
  const source = inst.timelineId;
  const branch = inst.step.branch!;
  const plans = [...inst.step.spawnPlan].sort((a, b) => Number(a.focus) - Number(b.focus)); // focus graft last
  const held = inst.mode.name === "external";
  const withdrawn = new Set(inst.req.withdrawn);
  const made: Timeline[] = [];

  try {
    for (const plan of plans) {
      const sm = new Timeline({
        machines,
        timelineId: plan.child,
        sourceId: source,
        kind: plan.focus ? "focus" : "background",
        held,
        waiters: plan.waiters,
        answering: plan.answering,
        madeFor: plan.madeFor,
        withdrawn,
        canFork: plan.canFork,
      });
      machines.timelines[plan.child] = sm;
      made.push(sm);
      await hsmRuntime.started(
        null,
        sm,
        plan.focus ? TIMELINE : BACKGROUND,
        hsm.Config({ ID: plan.child }),
      );
    }
  } catch (error) {
    const failure = classifyFailure(ctx, error);
    if (failure !== null && !ctx.done) {
      void inst.dispatch(
        inst.context(),
        makeEvent("spawn_failed", [made.map((s) => s.timelineId), failure]),
      );
    }
    return;
  }
  if (!ctx.done) {
    void inst.dispatch(inst.context(), makeEvent("spawned", branch));
  }
}

async function unspawnActivity(ctx: HsmContext, inst: Timeline, _event: HsmEvent): Promise<void> {
  const made = [...inst.step.spawnedIds];
  const grafts = inst.step.branch ? inst.step.branch.pairs.map(([g]) => g) : [];
  const error = inst.step.spawnError;
  const machines = inst.machines;
  const host = inst.host;
  const source = inst.timelineId;

  for (const child of made) {
    const sm = machines.timelines[child];
    delete machines.timelines[child];
    if (sm && sm.state()) {
      await hsmRuntime.stop(sm);
    }
  }
  host.abandonBranch(source, grafts);
  if (!ctx.done) {
    void inst.dispatch(inst.context(), makeEvent("unspawned", error));
  }
}

// ------------------------------------------------------------------ graph builders

function stoppingSubgraph(): HsmPart[] {
  return [
    initial(target("gate")),
    choice(
      "gate",
      transition(target("stopping"), guard<Timeline>(stopsDue)),
      transition(target("still"), effect<Timeline>(tellGivenUp)),
    ),
    state("still"),
    state(
      "stopping",
      entry<Timeline>(tickStop),
      transition(...on("stop_tick"), target("../stop_next")),
    ),
    choice(
      "stop_next",
      transition(target("stopping"), guard<Timeline>(stopsDue), effect<Timeline>(stopOne)),
      transition(target("still"), effect<Timeline>(tellGivenUp)),
    ),
  ];
}

function workState(name: string, ...extras: HsmPart[]): HsmPart {
  return state(
    name,
    ...extras,
    exit<Timeline>(answerPending),
    initial(target("running")),
    state(
      "running",
      transition(
        ...on("branch_request"),
        target("../steps/cancels"),
        guard<Timeline>(carriesCancels),
        effect<Timeline>(takeBranch),
      ),
      transition(...on("branch_request"), target("../branch_gate"), effect<Timeline>(takeBranch)),
      transition(...on("cancel_request"), target("../steps/cancels"), effect<Timeline>(takeCancel)),
      transition(...on("tool_request"), target("../calling"), effect<Timeline>(takeTool)),
    ),
    state(
      "calling",
      activity<Timeline>(toolActivity),
      transition(...on("tool_returned"), target("../storing"), effect<Timeline>(toolResultKept)),
      transition(...on(ErrorEvent), target("../storing"), effect<Timeline>(toolRaised)),
    ),
    state(
      "storing",
      activity<Timeline>(storeActivity),
      transition(...on("tool_stored"), target("../running"), effect<Timeline>(toolRowWritten)),
      transition(
        ...on("tool_unstored", ErrorEvent),
        target("../running"),
        effect<Timeline>(toolRowFailed),
      ),
    ),
    choice(
      "branch_gate",
      transition(target("preparing"), guard<Timeline>(mayTry)),
      transition(target("steps/branching/rejecting"), effect<Timeline>(decline)),
    ),
    state(
      "preparing",
      activity<Timeline>(prepareActivity),
      transition(...on("prepared"), target("../prepared_gate"), effect<Timeline>(takePrepared)),
      transition(
        ...on(ErrorEvent),
        target("../steps/branching/rejecting"),
        effect<Timeline>(preparationCrashed),
      ),
      transition(
        ...on("withdraw"),
        target("../../../unpreparing"),
        guard<Timeline>(endsRun),
        effect<Timeline>(noteWithdrawn),
      ),
      transition(
        ...on("withdraw"),
        guard<Timeline>(withdrawsLate),
        effect<Timeline>(noteLateWithdrawal),
      ),
      transition(...on("withdraw"), effect<Timeline>(noteWithdrawn)),
      transition(
        ...on("run_failed"),
        target("../../../unpreparing"),
        guard<Timeline>(errorToUser),
        effect<Timeline>(errorForUser),
      ),
      transition(
        ...on("run_failed"),
        target("../../../unpreparing"),
        guard<Timeline>(errorAlreadyShown),
        effect<Timeline>(errorShown),
      ),
      transition(
        ...on("run_failed"),
        target("../../../unpreparing"),
        effect<Timeline>(errorReported),
      ),
      transition(...on("shutdown"), target("../../../unpreparing"), effect<Timeline>(setFinal)),
      transition(...on("driven_done"), target("../../../unpreparing"), effect<Timeline>(endDriven)),
    ),
    choice(
      "prepared_gate",
      transition(target("steps/branching/rejecting"), guard<Timeline>(rejectedInPreparation)),
      transition(target("steps/branching/committing"), guard<Timeline>(graphAllows)),
      transition(target("steps/branching/refusing")),
    ),
    state(
      "steps",
      initial(target("cancels")),
      defer("shutdown", "driven_done", "run_failed"),
      state(
        "branching",
        initial(target("rejecting")),
        defer("focus_joined", "graft_queued"),
        transition(
          ...on("withdraw"),
          guard<Timeline>(withdrawsWaiting),
          effect<Timeline>(noteWithdrawn),
        ),
        transition(
          ...on("withdraw"),
          guard<Timeline>(withdrawsLate),
          effect<Timeline>(noteLateWithdrawal),
        ),
        transition(...on("withdraw"), effect<Timeline>(withdrawAndForward)),
        state(
          "rejecting",
          io<Timeline>("rejected", rejectIo),
          transition(
            ...on("rejected"),
            target("../../../resume"),
            effect<Timeline>(branchRefusedWritten),
          ),
          transition(
            ...on(ErrorEvent),
            target("../../../resume"),
            effect<Timeline>(branchRefusalNotWritten),
          ),
        ),
        state(
          "refusing",
          io<Timeline>("refused", refuseIo),
          transition(
            ...on("refused"),
            target("../../../resume"),
            effect<Timeline>(branchRefusedWritten),
          ),
          transition(
            ...on(ErrorEvent),
            target("../../../resume"),
            effect<Timeline>(branchRefusalNotWritten),
          ),
        ),
        state(
          "committing",
          io<Timeline>("committed", commitIo),
          transition(...on("committed"), target("../spawning"), effect<Timeline>(committed)),
          transition(...on(ErrorEvent), target("../refusing")),
        ),
        state(
          "spawning",
          rawActivity<Timeline>(spawnActivity),
          defer("withdraw", "graft_step"),
          transition(...on("spawned"), target("../recording"), effect<Timeline>(spawned)),
          transition(...on("spawn_failed"), target("../unspawning"), effect<Timeline>(spawnFailed)),
        ),
        state(
          "unspawning",
          activity<Timeline>(unspawnActivity),
          defer("graft_step"),
          transition(...on("unspawned"), target("../refusing"), effect<Timeline>(undone)),
          transition(...on(ErrorEvent), target("../refusing"), effect<Timeline>(unspawnFailed)),
        ),
        state(
          "recording",
          io<Timeline>("row_written", branchRowIo),
          transition(
            ...on("row_written"),
            target("../../../branch_choice"),
            effect<Timeline>(rowRecorded),
          ),
          transition(
            ...on(ErrorEvent),
            target("../../../branch_choice"),
            effect<Timeline>(rowNotWritten),
          ),
        ),
        state(
          "flushing",
          io<Timeline>("flushed", closeCallsIo),
          transition(...on("flushed"), target("../../../handed"), effect<Timeline>(callsClosed)),
          transition(
            ...on(ErrorEvent),
            target("../../../handed"),
            effect<Timeline>(callsNotClosed),
          ),
        ),
      ),
      state(
        "cancels",
        entry<Timeline>(checksFrom),
        defer("branch_request"),
        transition(
          ...on("withdraw"),
          guard<Timeline>(withdrawsLate),
          effect<Timeline>(noteLateWithdrawal),
        ),
        transition(...on("withdraw"), effect<Timeline>(noteWithdrawn)),
        transition(
          ...on("graft_queued"),
          guard<Timeline>(oneOfPending),
          effect<Timeline>(cancelLanded),
        ),
        transition(...on("graft_queued"), guard<Timeline>(ownGraft), effect<Timeline>(enqueue)),
        transition(...on("graft_queued"), effect<Timeline>(ignore)),
        initial(target("checking")),
        state(
          "checking",
          entry<Timeline>(startChecking),
          transition(...on("check"), target("../check_choice")),
        ),
        choice(
          "check_choice",
          transition(
            target("checking"),
            guard<Timeline>(headCancellable),
            effect<Timeline>(cancelHead),
          ),
          transition(target("checking"), guard<Timeline>(headRefused), effect<Timeline>(refuseHead)),
          transition(target("waiting"), guard<Timeline>(checkedWithPending)),
          transition(target("writing")),
        ),
        state(
          "waiting",
          transition(
            ...on("graft_queued"),
            target("../writing"),
            guard<Timeline>(lastPending),
            effect<Timeline>(cancelLanded),
          ),
          transition(
            ...on("graft_queued"),
            guard<Timeline>(otherPending),
            effect<Timeline>(cancelLanded),
          ),
          transition(...on("graft_queued"), guard<Timeline>(ownGraft), effect<Timeline>(enqueue)),
          transition(...on("graft_queued"), effect<Timeline>(ignore)),
        ),
        state(
          "writing",
          io<Timeline>("cancel_rows", cancelRowsIo),
          transition(
            ...on("cancel_rows"),
            target("../../../cancels_done"),
            guard<Timeline>(rowsWritten),
            effect<Timeline>(cancelsWritten),
          ),
          transition(
            ...on("cancel_rows"),
            target("../row_choice"),
            effect<Timeline>(takeRowFailures),
          ),
          transition(
            ...on(ErrorEvent),
            target("../../../cancels_done"),
            effect<Timeline>(cancelRowsCrashed),
          ),
        ),
        state(
          "reporting",
          entry<Timeline>(reportNext),
          transition(...on("report_next"), target("../row_choice")),
        ),
        choice(
          "row_choice",
          transition(
            target("reporting"),
            guard<Timeline>(hasUnreported),
            effect<Timeline>(reportOne),
          ),
          transition(target("../../cancels_done"), effect<Timeline>(cancelRowsFailed)),
        ),
      ),
    ),
    choice(
      "branch_choice",
      transition(
        target("steps/branching/flushing"),
        guard<Timeline>(handsOver),
        effect<Timeline>(takeHandOver),
      ),
      transition(target("resume"), guard<Timeline>(rowLost), effect<Timeline>(branchRowLost)),
      transition(target("resume"), effect<Timeline>(branchDone)),
    ),
    choice(
      "resume",
      transition(target("running"), guard<Timeline>(runGoesOn)),
      transition(target("../../closing_calls")),
    ),
    choice("handed", transition(target("../../../passing"), effect<Timeline>(passInbox))),
    choice(
      "cancels_done",
      transition(target("branch_gate"), guard<Timeline>(branchWaits)),
      transition(target("running"), guard<Timeline>(branchDropped), effect<Timeline>(dropBranch)),
      transition(target("running"), guard<Timeline>(cancelsOnly)),
      transition(target("../../closing_calls")),
    ),
  );
}

// ------------------------------------------------------------------ TIMELINE (original & focus)

export const TIMELINE = defineModel(
  "Timeline",
  initial(target("start")),
  choice(
    "start",
    transition(target("live/engaged/busy/run"), guard<Timeline>(startsBusy)),
    transition(target("live/engaged/withdrawing"), guard<Timeline>(startsWithdrawn)),
    transition(target("live/idle")),
  ),
  transition(
    ...on(...REQUESTS, RETURNED, "when_queued", "may_continue", "tool_request"),
    effect(refuseRequest),
  ),
  transition(
    ...on("withdraw"),
    guard<Timeline>(withdrawsLate),
    effect<Timeline>(noteLateWithdrawal),
  ),
  transition(...on("withdraw"), effect<Timeline>(noteWithdrawn)),
  transition(...on("call_done"), effect<Timeline>(callFinished)),
  transition(...on("graft_step"), guard<Timeline>(graftWanted), effect<Timeline>(letGraftGo)),
  transition(...on("graft_step"), effect<Timeline>(stopGraft)),
  transition(...on("result_unstored"), effect<Timeline>(keepUnstored)),
  transition(...on("inbox_handed"), effect<Timeline>(takeHanded)),
  transition(...on("rest_request"), guard<Timeline>(hasJoined), effect<Timeline>(answerJoined)),
  transition(...on("rest_request"), effect(refuseRequest)),
  transition(...on("graft_queued"), guard<Timeline>(ownGraft), effect<Timeline>(enqueue)),
  transition(...on("graft_queued"), effect<Timeline>(ignore)),
  transition(...on("branch_request"), effect<Timeline>(refuseBranchCall)),
  transition(...on("cancel_request"), effect<Timeline>(refuseCancelCall)),
  transition(
    ...on("poke", "shutdown", "check", "tool_returned", "tool_stored", "stop_tick"),
    effect<Timeline>(ignore),
  ),
  transition(...on("tool_unstored"), effect<Timeline>(toolRowFailedLate)),
  transition(...on("run_failed"), effect<Timeline>(runFailedAfterItEnded)),
  transition(...on("closing"), effect<Timeline>(setClosing)),
  state(
    "live",
    initial(target("idle")),
    transition(
      ...on("join"),
      target("../queued"),
      guard<Timeline>(isFocus),
      effect<Timeline>(handBackJoin),
    ),
    transition(...on("join"), effect(refuseRequest)),
    transition(...on("shutdown"), target("../closed"), effect<Timeline>(closeRoot)),
    state(
      "idle",
      mirrored("active"),
      transition(
        ...on(...MESSAGES),
        guard<Timeline>(arrivesWithdrawn),
        effect<Timeline>(dropMessage),
      ),
      transition(
        ...on(...MESSAGES),
        target("../engaged/joining"),
        guard<Timeline>(arrivesBehindJoins),
        effect<Timeline>(stashMessage),
      ),
      transition(...on(...MESSAGES), target("../engaged/requesting"), effect<Timeline>(takeMessage)),
      transition(
        ...on("turn_request"),
        target("../engaged/busy/driven"),
        guard<Timeline>(isExternal),
        effect<Timeline>(beginDriven),
      ),
      transition(...on("turn_request"), target("../engaged/busy/run"), effect<Timeline>(beginRun)),
      transition(...on("graft_queued"), target("../receiving"), guard<Timeline>(ownGraft)),
      transition(...on("graft_queued"), effect<Timeline>(ignore)),
      transition(
        ...on("drain_request"),
        target("../engaged/joining"),
        guard<Timeline>(hasQueue),
        effect<Timeline>(addRunWaiter),
      ),
      transition(...on("drain_request"), effect<Timeline>(answerEnded)),
      transition(...on("rest_request"), effect<Timeline>(answerEnded)),
      transition(...on("poke"), target("../engaged/joining"), guard<Timeline>(hasQueue)),
      transition(...on("poke"), effect<Timeline>(ignore)),
      transition(
        ...on("shutdown"),
        target("../engaged/joining"),
        guard<Timeline>(hasQueue),
        effect<Timeline>(setFinal),
      ),
      transition(
        ...on("shutdown"),
        target("../engaged/closing_out"),
        guard<Timeline>(closesOutAtRest),
        effect<Timeline>(setFinal),
      ),
      transition(...on("shutdown"), target("../../closed"), effect<Timeline>(closeRoot)),
      transition(
        ...on("inbox_handed"),
        target("../engaged/joining"),
        guard<Timeline>(handedLiveWithQueue),
        effect<Timeline>(takeHanded),
      ),
      transition(
        ...on("inbox_handed"),
        target("../engaged/requesting"),
        guard<Timeline>(handedLiveToAnswer),
        effect<Timeline>(takeHandedAndBegin),
      ),
      transition(...on("inbox_handed"), effect<Timeline>(takeHanded)),
      transition(
        ...on("withdraw"),
        target("../engaged/handing_back"),
        guard<Timeline>(withdrawsOwnFocus),
        effect<Timeline>(noteLateWithdrawal),
      ),
      transition(
        ...on("withdraw"),
        target("gate"),
        guard<Timeline>(withdrawsLateAtRest),
        effect<Timeline>(noteLateWithdrawal),
      ),
      transition(...on("withdraw"), target("gate"), effect<Timeline>(noteWithdrawn)),
      ...stoppingSubgraph(),
    ),
    state(
      "engaged",
      initial(target("requesting")),
      defer("shutdown"),
      transition(...on(...MESSAGES), effect<Timeline>(stashMessage)),
      transition(...on("rest_request", "drain_request"), effect<Timeline>(addRunWaiter)),
      state(
        "requesting",
        mirrored("active"),
        io<Timeline>("request_written", writeRequestIo),
        transition(
          ...on("request_written"),
          target("../busy/run"),
          guard<Timeline>(requestLive),
          effect<Timeline>(requestWritten),
        ),
        transition(
          ...on("request_written"),
          target("../dropping"),
          effect<Timeline>(requestDropped),
        ),
        transition(...on(ErrorEvent), target("../rest"), effect<Timeline>(requestFailed)),
      ),
      state(
        "dropping",
        io<Timeline>("dropped", markRowsIo),
        transition(...on("dropped"), target("../rest"), effect<Timeline>(rowsMarked)),
        transition(...on(ErrorEvent), target("../rest"), effect<Timeline>(markFailed)),
      ),
      state(
        "busy",
        initial(target("run")),
        mirrored("active"),
        transition(...on("run_failed", ErrorEvent), target("../failing"), guard<Timeline>(isFocus)),
        transition(
          ...on("run_failed", ErrorEvent),
          target("../closing_calls"),
          guard<Timeline>(errorToUser),
          effect<Timeline>(errorForUser),
        ),
        transition(
          ...on("run_failed", ErrorEvent),
          target("../closing_calls"),
          guard<Timeline>(errorAlreadyShown),
          effect<Timeline>(errorShown),
        ),
        transition(
          ...on("run_failed", ErrorEvent),
          target("../closing_calls"),
          effect<Timeline>(errorReported),
        ),
        transition(
          ...on("withdraw"),
          target("../closing_calls"),
          guard<Timeline>(endsRun),
          effect<Timeline>(noteWithdrawn),
        ),
        transition(
          ...on("withdraw"),
          target("../closing_calls"),
          guard<Timeline>(endsWake),
          effect<Timeline>(noteLateWithdrawal),
        ),
        transition(
          ...on("withdraw"),
          guard<Timeline>(withdrawsLateOnly),
          effect<Timeline>(noteLateWithdrawal),
        ),
        transition(...on("withdraw"), effect<Timeline>(noteWithdrawn)),
        transition(
          ...on("may_continue"),
          guard<Timeline>(runGoesOn),
          effect<Timeline>(answerTrue),
        ),
        transition(...on("may_continue"), target("../closing_calls")),
        transition(
          ...on("inbox_handed"),
          target("../closing_calls"),
          guard<Timeline>(handedWithdrawsRun),
          effect<Timeline>(takeHanded),
        ),
        transition(...on("inbox_handed"), effect<Timeline>(takeHanded)),
        transition(...on("shutdown"), target("../closing_calls"), effect<Timeline>(setFinal)),
        workState(
          "run",
          activity<Timeline>(busyActivity),
          transition(...on("turn_done"), target("../../ran"), effect<Timeline>(endRun)),
        ),
        workState(
          "driven",
          transition(...on("driven_done"), target("../../rest"), effect<Timeline>(endDriven)),
        ),
      ),
      state(
        "unpreparing",
        io<Timeline>("unprepared", unprepareIo),
        transition(...on("unprepared"), target("../unwound")),
        transition(...on(ErrorEvent), target("../unwound"), effect<Timeline>(unprepareFailed)),
      ),
      choice(
        "unwound",
        transition(target("rest"), guard<Timeline>(isDriven)),
        transition(target("closing_calls")),
      ),
      choice(
        "ran",
        transition(target("waiting_children"), guard<Timeline>(focusRunsChildren)),
        transition(target("joining"), guard<Timeline>(focusDrainsChildren)),
        transition(target("handing_back"), guard<Timeline>(joinsBack)),
        transition(target("rest")),
      ),
      state(
        "waiting_children",
        mirrored("active"),
        transition(
          ...on("graft_queued"),
          target("../joining"),
          guard<Timeline>(allChildrenQueued),
          effect<Timeline>(enqueue),
        ),
        transition(...on("graft_queued"), guard<Timeline>(ownGraft), effect<Timeline>(enqueue)),
        transition(...on("graft_queued"), effect<Timeline>(ignore)),
        transition(
          ...on("withdraw"),
          target("../draining_children"),
          guard<Timeline>(withdrawsOwnFocus),
          effect<Timeline>(noteLateWithdrawal),
        ),
        transition(
          ...on("withdraw"),
          target("../draining_children"),
          guard<Timeline>(endsRun),
          effect<Timeline>(noteWithdrawn),
        ),
        transition(
          ...on("withdraw"),
          guard<Timeline>(withdrawsLate),
          effect<Timeline>(noteLateWithdrawal),
        ),
        transition(...on("withdraw"), effect<Timeline>(noteWithdrawn)),
        transition(
          ...on("shutdown"),
          target("../../../closed"),
          effect<Timeline>(abandonQueuedChildren, closeRoot),
        ),
      ),
      state(
        "draining_children",
        entry<Timeline>(stopLiveChildren),
        transition(
          ...on("check"),
          target("../handing_back"),
          guard<Timeline>(noRunningChildren),
          effect<Timeline>(abandonQueuedChildren),
        ),
        transition(
          ...on("graft_queued"),
          target("../handing_back"),
          guard<Timeline>(allChildrenQueued),
          effect<Timeline>(enqueue, abandonQueuedChildren),
        ),
        transition(...on("graft_queued"), guard<Timeline>(ownGraft), effect<Timeline>(enqueue)),
        transition(...on("graft_queued"), effect<Timeline>(ignore)),
        transition(
          ...on("shutdown"),
          target("../../../closed"),
          effect<Timeline>(abandonQueuedChildren, closeRoot),
        ),
      ),
      state(
        "handing_back",
        entry<Timeline>(decideJoinReason),
        io<Timeline>("join_computed", joinBackIo),
        transition(
          ...on("join_computed"),
          target("../../../queued"),
          effect<Timeline>(handBackJoin),
        ),
        transition(
          ...on(ErrorEvent),
          target("../unrecorded"),
          effect<Timeline>(focusFailureNotRecorded),
        ),
      ),
      state(
        "closing_calls",
        io<Timeline>("calls_closed", closeCallsIo),
        transition(
          ...on("calls_closed"),
          target("../withdrawn_choice"),
          effect<Timeline>(callsClosed),
        ),
        transition(
          ...on(ErrorEvent),
          target("../withdrawn_choice"),
          effect<Timeline>(callsNotClosed),
        ),
      ),
      choice(
        "withdrawn_choice",
        transition(target("withdrawn_end"), guard<Timeline>(nothingToMark)),
        transition(target("withdrawing")),
      ),
      state(
        "withdrawing",
        entry<Timeline>(toMark),
        io<Timeline>("rows_marked", markRowsIo),
        transition(
          ...on("rows_marked"),
          target("../withdrawn_end"),
          effect<Timeline>(rowsMarked),
        ),
        transition(...on(ErrorEvent), target("../withdrawn_end"), effect<Timeline>(markFailed)),
      ),
      choice(
        "withdrawn_end",
        transition(target("draining_children"), guard<Timeline>(focusCancelledWithChildren)),
        transition(target("handing_back"), guard<Timeline>(focusCancelled)),
        transition(target("rest")),
      ),
      state(
        "failing",
        io<Timeline>("failure_recorded", focusFailureIo),
        transition(
          ...on("failure_recorded"),
          target("../../../queued"),
          effect<Timeline>(handBackJoin),
        ),
        transition(
          ...on(ErrorEvent),
          target("../unrecorded"),
          effect<Timeline>(focusFailureNotRecorded),
        ),
      ),
      choice("unrecorded", transition(target("../../queued"), effect<Timeline>(handBackJoin))),
      state(
        "joining",
        mirrored("joining"),
        entry<Timeline>(startJoining),
        transition(...on("shutdown"), effect<Timeline>(setFinal)),
        initial(target("next")),
        choice(
          "next",
          transition(target("applying"), guard<Timeline>(appliesNext)),
          transition(target("../after")),
        ),
        state(
          "applying",
          io<Timeline>("applied", applyIo),
          transition(...on("applied"), target("../next"), effect<Timeline>(applied)),
          transition(
            ...on(ErrorEvent),
            target("../next"),
            guard<Timeline>(retryLeft),
            effect<Timeline>(applyFailed),
          ),
          transition(
            ...on(ErrorEvent),
            target("../giving_up"),
            effect<Timeline>(lastCommitFailed),
          ),
        ),
        choice("giving_up", transition(target("abandoning"), effect<Timeline>(reportAbandoned))),
        choice("abandoning", transition(target("next"), effect<Timeline>(abandonHead))),
      ),
      choice(
        "rest",
        transition(target("stops"), guard<Timeline>(stopsDue)),
        transition(target("resting"), effect<Timeline>(tellGivenUp)),
      ),
      state(
        "stops",
        entry<Timeline>(tickStop),
        transition(...on("stop_tick"), target("../stops_next")),
      ),
      choice(
        "stops_next",
        transition(target("stops"), guard<Timeline>(stopsDue), effect<Timeline>(stopOne)),
        transition(target("resting"), effect<Timeline>(tellGivenUp)),
      ),
      choice(
        "resting",
        transition(target("joining"), guard<Timeline>(drainsNow)),
        transition(target("../shutting"), guard<Timeline>(closesClean), into("active")),
        transition(target("closing_out"), guard<Timeline>(closesOutFirst)),
        transition(target("requesting"), guard<Timeline>(answersInbox), effect<Timeline>(takeInbox)),
        transition(target("../idle"), effect<Timeline>(comeToRest)),
      ),
      choice(
        "after",
        transition(target("../shutting"), guard<Timeline>(finalClean), into("active")),
        transition(target("closing_out"), guard<Timeline>(finalOutFirst)),
        transition(target("../idle"), guard<Timeline>(finalWaits), effect<Timeline>(comeToRest)),
        transition(target("withdrawing"), guard<Timeline>(withdrawnAfter)),
        transition(target("requesting"), guard<Timeline>(inboxAfter), effect<Timeline>(takeInbox)),
        transition(target("waiting_children"), guard<Timeline>(focusWaitsAfter)),
        transition(
          target("handing_back"),
          guard<Timeline>(focusQuietHandback),
          effect<Timeline>(setQuietHandback),
        ),
        transition(target("../idle"), guard<Timeline>(quietAfter), effect<Timeline>(comeToRest)),
        transition(
          target("busy/run"),
          guard<Timeline>(answersHandback),
          effect<Timeline>(answerHandback),
        ),
        transition(target("busy/run"), effect<Timeline>(wakeRun)),
      ),
      state(
        "closing_out",
        io<Timeline>("closed_out", closingOutIo),
        transition(
          ...on("closed_out"),
          target("../../shutting"),
          effect<Timeline>(closeOutWritten),
          into("active"),
        ),
        transition(
          ...on(ErrorEvent),
          target("../../shutting"),
          effect<Timeline>(closeOutFailed),
          into("active"),
        ),
      ),
    ),
    choice("shutting", transition(target("../closed"), effect<Timeline>(closeRoot))),
    choice("passing", transition(target("branched"), effect<Timeline>(handOver))),
    choice("receiving", transition(target("engaged/joining"), effect<Timeline>(enqueue))),
    state(
      "branched",
      mirrored("branched"),
      transition(...on("closing"), effect<Timeline>(setClosingAndForward)),
      transition(...on("user_message"), effect<Timeline>(forwardToFocus)),
      transition(...on(RETURNED), effect<Timeline>(stashMessage)),
      transition(
        ...on("withdraw"),
        target("gate"),
        guard<Timeline>(withdrawsLate),
        effect<Timeline>(noteLateWithdrawal),
      ),
      transition(...on("withdraw"), target("gate"), effect<Timeline>(withdrawAndForward)),
      ...stoppingSubgraph(),
      transition(...on("call_done"), effect<Timeline>(callFinishedAndForward)),
      transition(...on("focus_joined"), target("../engaged/joining"), effect<Timeline>(focusBack)),
      transition(...on("rest_request"), effect<Timeline>(answerHandedOff)),
      transition(...on("shutdown"), target("../releasing"), effect<Timeline>(closeAndRelease)),
    ),
    state(
      "releasing",
      io<Timeline>("released", closingOutIo),
      transition(...on("released"), target("../../closed"), effect<Timeline>(closeRoot)),
      transition(
        ...on(ErrorEvent),
        target("../../closed"),
        effect<Timeline>(closeOutFailed, closeRoot),
      ),
    ),
  ),
  state(
    "queued",
    mirrored("queued"),
    transition(...on("join_commit", "join_rollback"), target("../joined"), into("joined")),
    transition(
      ...on("join_abandon"),
      target("../abandoned"),
      into("abandoned"),
      effect<Timeline>(closeAbandoned),
    ),
    transition(...on("user_message"), effect<Timeline>(returnToSource)),
    transition(...on("inbox_handed"), effect<Timeline>(forwardToSource)),
    transition(...on("rest_request"), effect<Timeline>(answerJoined)),
  ),
  finalState("joined"),
  finalState("abandoned"),
  finalState("closed"),
);

// ------------------------------------------------------------------ BACKGROUND

export const BACKGROUND = defineModel(
  "BackgroundTimeline",
  initial(target("start")),
  choice(
    "start",
    transition(target("live/background/held"), guard<Timeline>(isHeld)),
    transition(target("live/background/running"), guard<Timeline>(startsRunning)),
    transition(target("live/recording"), effect<Timeline>(endedAs(CANCELLED, false))),
  ),
  transition(
    ...on(...REQUESTS, "rest_request", "may_continue", "tool_request"),
    effect(refuseRequest),
  ),
  transition(...on("when_queued"), effect<Timeline>(answerTrue)),
  transition(...on("result_unstored"), effect<Timeline>(keepUnstored)),
  transition(...on("graft_step"), guard<Timeline>(graftWanted), effect<Timeline>(letGraftGo)),
  transition(...on("graft_step"), effect<Timeline>(stopGraft)),
  transition(...on("graft_queued"), guard<Timeline>(ownGraft), effect<Timeline>(enqueue)),
  transition(...on("graft_queued"), effect<Timeline>(ignore)),
  transition(...on("cancel_request"), effect<Timeline>(refuseCancelCall)),
  transition(...on("branch_request"), effect<Timeline>(refuseBranchCall)),
  transition(
    ...on("shutdown", "finish", "closing", "check", "tool_returned", "tool_stored", "cancel"),
    effect<Timeline>(ignore),
  ),
  transition(...on("run_failed"), effect<Timeline>(bgRunFailedLate)),
  transition(...on("tool_unstored"), effect<Timeline>(toolRowFailedLate)),
  state(
    "live",
    initial(target("background")),
    transition(...on("when_queued"), effect<Timeline>(addWatcher)),
    state(
      "background",
      initial(target("held")),
      mirrored("background"),
      transition(...on("finish"), target("../ending")),
      transition(...on("cancel"), target("../stop_check"), effect<Timeline>(endedAs(CANCELLED, true))),
      transition(...on("shutdown"), target("../stop_check"), effect<Timeline>(endedAs("failed", true))),
      transition(...on("join"), target("../stop_check"), effect<Timeline>(forced)),
      transition(...on("run_failed", ErrorEvent), target("../stop_check"), effect<Timeline>(runRaised)),
      state("held"),
      state(
        "running",
        activity<Timeline>(backgroundActivity),
        exit<Timeline>(answerPending),
        transition(...on("may_continue"), guard<Timeline>(madeForLive), effect<Timeline>(askSource)),
        transition(
          ...on("may_continue"),
          target("../../stop_check"),
          effect<Timeline>(endedAs(CANCELLED, true)),
        ),
        initial(target("stepping")),
        state(
          "stepping",
          transition(
            ...on("branch_request"),
            target("../steps/cancels"),
            guard<Timeline>(carriesCancels),
            effect<Timeline>(takeBranch),
          ),
          transition(...on("branch_request"), target("../branch_gate"), effect<Timeline>(takeBranch)),
          transition(
            ...on("cancel_request"),
            target("../steps/cancels"),
            guard<Timeline>(canForkGuard),
            effect<Timeline>(takeCancel),
          ),
          transition(...on("tool_request"), target("../calling"), effect<Timeline>(takeTool)),
        ),
        state(
          "calling",
          activity<Timeline>(toolActivity),
          transition(...on("tool_returned"), target("../storing"), effect<Timeline>(toolResultKept)),
          transition(...on(ErrorEvent), target("../storing"), effect<Timeline>(toolRaised)),
        ),
        state(
          "storing",
          activity<Timeline>(storeActivity),
          transition(...on("tool_stored"), target("../stepping"), effect<Timeline>(toolRowWritten)),
          transition(
            ...on("tool_unstored", ErrorEvent),
            target("../stepping"),
            effect<Timeline>(toolRowFailed),
          ),
        ),
        choice(
          "branch_gate",
          transition(target("preparing"), guard<Timeline>(mayTry)),
          transition(target("steps/branching/rejecting"), effect<Timeline>(decline)),
        ),
        state(
          "preparing",
          activity<Timeline>(prepareActivity),
          transition(...on("prepared"), target("../prepared_gate"), effect<Timeline>(takePrepared)),
          transition(
            ...on(ErrorEvent),
            target("../steps/branching/rejecting"),
            effect<Timeline>(preparationCrashed),
          ),
        ),
        choice(
          "prepared_gate",
          transition(target("steps/branching/rejecting"), guard<Timeline>(rejectedInPreparation)),
          transition(target("steps/branching/committing"), guard<Timeline>(graphAllows)),
          transition(target("steps/branching/refusing")),
        ),
        state(
          "steps",
          initial(target("cancels")),
          defer("cancel", "shutdown", "join", "run_failed"),
          state(
            "branching",
            initial(target("rejecting")),
            defer("graft_queued"),
            state(
              "rejecting",
              io<Timeline>("rejected", rejectIo),
              transition(
                ...on("rejected"),
                target("../../../stepping"),
                effect<Timeline>(branchRefusedWritten),
              ),
              transition(
                ...on(ErrorEvent),
                target("../../../stepping"),
                effect<Timeline>(branchRefusalNotWritten),
              ),
            ),
            state(
              "refusing",
              io<Timeline>("refused", refuseIo),
              transition(
                ...on("refused"),
                target("../../../stepping"),
                effect<Timeline>(branchRefusedWritten),
              ),
              transition(
                ...on(ErrorEvent),
                target("../../../stepping"),
                effect<Timeline>(branchRefusalNotWritten),
              ),
            ),
            state(
              "committing",
              io<Timeline>("committed", commitIo),
              transition(...on("committed"), target("../spawning"), effect<Timeline>(committed)),
              transition(...on(ErrorEvent), target("../refusing")),
            ),
            state(
              "spawning",
              rawActivity<Timeline>(spawnActivity),
              defer("graft_step"),
              transition(...on("spawned"), target("../recording"), effect<Timeline>(spawned)),
              transition(
                ...on("spawn_failed"),
                target("../unspawning"),
                effect<Timeline>(spawnFailed),
              ),
            ),
            state(
              "unspawning",
              activity<Timeline>(unspawnActivity),
              defer("graft_step"),
              transition(...on("unspawned"), target("../refusing"), effect<Timeline>(undone)),
              transition(
                ...on(ErrorEvent),
                target("../refusing"),
                effect<Timeline>(unspawnFailed),
              ),
            ),
            state(
              "recording",
              io<Timeline>("row_written", branchRowIo),
              transition(
                ...on("row_written"),
                target("../../../bg_branch_done"),
                effect<Timeline>(rowRecorded),
              ),
              transition(
                ...on(ErrorEvent),
                target("../../../bg_branch_done"),
                effect<Timeline>(rowNotWritten),
              ),
            ),
          ),
          state(
            "cancels",
            entry<Timeline>(checksFrom),
            defer("branch_request"),
            transition(
              ...on("graft_queued"),
              guard<Timeline>(oneOfPending),
              effect<Timeline>(cancelLanded),
            ),
            transition(...on("graft_queued"), guard<Timeline>(ownGraft), effect<Timeline>(enqueue)),
            transition(...on("graft_queued"), effect<Timeline>(ignore)),
            initial(target("checking")),
            state(
              "checking",
              entry<Timeline>(startChecking),
              transition(...on("check"), target("../check_choice")),
            ),
            choice(
              "check_choice",
              transition(
                target("checking"),
                guard<Timeline>(headCancellable),
                effect<Timeline>(cancelHead),
              ),
              transition(
                target("checking"),
                guard<Timeline>(headRefused),
                effect<Timeline>(refuseHead),
              ),
              transition(target("waiting"), guard<Timeline>(checkedWithPending)),
              transition(target("writing")),
            ),
            state(
              "waiting",
              transition(
                ...on("graft_queued"),
                target("../writing"),
                guard<Timeline>(lastPending),
                effect<Timeline>(cancelLanded),
              ),
              transition(
                ...on("graft_queued"),
                guard<Timeline>(otherPending),
                effect<Timeline>(cancelLanded),
              ),
              transition(
                ...on("graft_queued"),
                guard<Timeline>(ownGraft),
                effect<Timeline>(enqueue),
              ),
              transition(...on("graft_queued"), effect<Timeline>(ignore)),
            ),
            state(
              "writing",
              io<Timeline>("cancel_rows", cancelRowsIo),
              transition(
                ...on("cancel_rows"),
                target("../../../bg_cancels_done"),
                guard<Timeline>(rowsWritten),
                effect<Timeline>(cancelsWritten),
              ),
              transition(
                ...on("cancel_rows"),
                target("../row_choice"),
                effect<Timeline>(takeRowFailures),
              ),
              transition(
                ...on(ErrorEvent),
                target("../../../bg_cancels_done"),
                effect<Timeline>(cancelRowsCrashed),
              ),
            ),
            state(
              "reporting",
              entry<Timeline>(reportNext),
              transition(...on("report_next"), target("../row_choice")),
            ),
            choice(
              "row_choice",
              transition(
                target("reporting"),
                guard<Timeline>(hasUnreported),
                effect<Timeline>(reportOne),
              ),
              transition(target("../../bg_cancels_done"), effect<Timeline>(cancelRowsFailed)),
            ),
          ),
        ),
        choice(
          "bg_branch_done",
          transition(target("stepping"), guard<Timeline>(rowLost), effect<Timeline>(branchRowLost)),
          transition(target("stepping"), effect<Timeline>(branchDone)),
        ),
        choice(
          "bg_cancels_done",
          transition(target("branch_gate"), guard<Timeline>(branchWaits)),
          transition(
            target("stepping"),
            guard<Timeline>(branchDropped),
            effect<Timeline>(dropBranch),
          ),
          transition(target("stepping")),
        ),
      ),
    ),
    choice(
      "ending",
      transition(target("waiting_children"), guard<Timeline>(hasRunningChildren)),
      transition(target("joining"), guard<Timeline>(hasQueuedOnly)),
      transition(target("recording"), guard<Timeline>(runJoined), effect<Timeline>(endedByJoin)),
      transition(
        target("recording"),
        guard<Timeline>(runReplied),
        effect<Timeline>(endedAs("done", false)),
      ),
      transition(target("recording"), effect<Timeline>(endedAs("failed", false))),
    ),
    state(
      "waiting_children",
      transition(
        ...on("graft_queued"),
        target("../joining"),
        guard<Timeline>(allChildrenQueued),
        effect<Timeline>(enqueue),
      ),
      transition(...on("graft_queued"), guard<Timeline>(ownGraft), effect<Timeline>(enqueue)),
      transition(...on("graft_queued"), effect<Timeline>(ignore)),
      transition(
        ...on("cancel"),
        target("../stop_check"),
        effect<Timeline>(endedAs(CANCELLED, false)),
      ),
      transition(
        ...on("shutdown"),
        target("../stop_check"),
        effect<Timeline>(endedAs("failed", false)),
      ),
      transition(...on("join"), target("../stop_check"), effect<Timeline>(forced)),
    ),
    state(
      "joining",
      entry<Timeline>(startJoining),
      defer("cancel", "shutdown", "join"),
      initial(target("next")),
      choice(
        "next",
        transition(target("applying"), guard<Timeline>(appliesNext)),
        transition(target("../background/running")),
      ),
      state(
        "applying",
        io<Timeline>("applied", applyIo),
        transition(...on("applied"), target("../next"), effect<Timeline>(applied)),
        transition(
          ...on(ErrorEvent),
          target("../next"),
          guard<Timeline>(retryLeft),
          effect<Timeline>(applyFailed),
        ),
        transition(...on(ErrorEvent), target("../giving_up"), effect<Timeline>(lastCommitFailed)),
      ),
      choice("giving_up", transition(target("abandoning"), effect<Timeline>(reportAbandoned))),
      choice("abandoning", transition(target("next"), effect<Timeline>(abandonHead))),
    ),
    choice(
      "stop_check",
      transition(target("draining_children"), guard<Timeline>(hasRunningChildren)),
      transition(target("recording"), effect<Timeline>(abandonQueuedChildren)),
    ),
    state(
      "draining_children",
      entry<Timeline>(stopLiveChildren),
      transition(
        ...on("check"),
        target("../recording"),
        guard<Timeline>(noRunningChildren),
        effect<Timeline>(abandonQueuedChildren),
      ),
      transition(
        ...on("graft_queued"),
        target("../recording"),
        guard<Timeline>(allChildrenQueued),
        effect<Timeline>(enqueue, abandonQueuedChildren),
      ),
      transition(...on("graft_queued"), guard<Timeline>(ownGraft), effect<Timeline>(enqueue)),
      transition(...on("graft_queued"), effect<Timeline>(ignore)),
    ),
    state(
      "recording",
      initial(target("writing")),
      state(
        "writing",
        io<Timeline>("recorded", recordIo),
        transition(...on("recorded"), target("../report_choice"), effect<Timeline>(recorded)),
        transition(...on(ErrorEvent), target("../report_choice"), effect<Timeline>(recordCrashed)),
      ),
      state(
        "reporting",
        entry<Timeline>(reportNext),
        transition(...on("report_next"), target("../report_choice")),
      ),
      choice(
        "report_choice",
        transition(
          target("reporting"),
          guard<Timeline>(hasUnreported),
          effect<Timeline>(reportOne),
        ),
        transition(target("../../queued"), effect<Timeline>(joinRaised)),
      ),
    ),
  ),
  state(
    "queued",
    mirrored("queued"),
    transition(...on("join_commit", "join_rollback"), target("../joined"), into("joined")),
    transition(
      ...on("join_abandon"),
      target("../abandoned"),
      into("abandoned"),
      effect<Timeline>(closeAbandoned),
    ),
  ),
  finalState("joined"),
  finalState("abandoned"),
);
