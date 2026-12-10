// Run: node --test lib/lock-fsm.test.mjs   (Node >= 22.18, no dependencies)
import test from "node:test"
import assert from "node:assert/strict"
import { step, effectsFor, isLockedState, showsPasswordField } from "./lock-fsm.ts"

const STATES = ["UNLOCKED", "WAITING", "SCANNING", "PASSWORD"]
const EVENTS = ["IDLE_TIMEOUT", "WAKE_WORD", "FACE_MATCH", "SCAN_TIMEOUT",
  "PASSWORD_OK", "PASSWORD_BAD", "PASSWORD_IDLE"]

// run events from UNLOCKED; return the list of states visited (excluding start)
function run(events, face = true, start = "UNLOCKED") {
  const path = []
  let s = start
  for (const e of events) { s = step(s, e, face); path.push(s) }
  return path
}
const last = (a) => a[a.length - 1]

test("S1 full path with face", () => {
  assert.deepEqual(run(["IDLE_TIMEOUT", "WAKE_WORD", "FACE_MATCH", "PASSWORD_OK"]),
    ["WAITING", "SCANNING", "PASSWORD", "UNLOCKED"])
})
test("S2 face unlock OFF: wake goes straight to password", () => {
  assert.deepEqual(run(["IDLE_TIMEOUT", "WAKE_WORD", "PASSWORD_OK"], false),
    ["WAITING", "PASSWORD", "UNLOCKED"])
})
test("S3 wake word while unlocked is ignored (twice)", () => {
  assert.deepEqual(run(["WAKE_WORD", "WAKE_WORD"]), ["UNLOCKED", "UNLOCKED"])
})
test("S4 scan timeout returns to WAITING, detector off", () => {
  const p = run(["IDLE_TIMEOUT", "WAKE_WORD", "SCAN_TIMEOUT"])
  assert.equal(last(p), "WAITING")
  assert.equal(effectsFor(last(p)).detector, "stop")
  assert.equal(effectsFor(last(p)).wakeWord, "start")
})
test("S5 wrong password twice stays in PASSWORD", () => {
  assert.equal(last(run(["IDLE_TIMEOUT", "WAKE_WORD", "FACE_MATCH", "PASSWORD_BAD", "PASSWORD_BAD"])), "PASSWORD")
})
test("S6 extra wake words ignored while scanning / password", () => {
  assert.equal(last(run(["IDLE_TIMEOUT", "WAKE_WORD", "WAKE_WORD", "FACE_MATCH", "WAKE_WORD"])), "PASSWORD")
})
test("S7 late events after unlock change nothing", () => {
  assert.equal(last(run(["IDLE_TIMEOUT", "WAKE_WORD", "FACE_MATCH", "PASSWORD_OK", "WAKE_WORD", "FACE_MATCH"])), "UNLOCKED")
})
test("S8 face match while only waiting is ignored", () => {
  assert.equal(last(run(["IDLE_TIMEOUT", "FACE_MATCH"])), "WAITING")
})
test("S9 password idle returns to WAITING", () => {
  assert.equal(last(run(["IDLE_TIMEOUT", "WAKE_WORD", "FACE_MATCH", "PASSWORD_IDLE"])), "WAITING")
})
test("S10 password without a face match cannot unlock", () => {
  assert.equal(last(run(["IDLE_TIMEOUT", "WAKE_WORD", "PASSWORD_OK"])), "SCANNING")
  assert.equal(last(run(["IDLE_TIMEOUT", "PASSWORD_OK"])), "WAITING")
})

test("invariants over every state x event x face setting (56 combos)", () => {
  let n = 0
  for (const s of STATES) for (const e of EVENTS) for (const face of [true, false]) {
    n++
    const t = step(s, e, face)
    assert.ok(STATES.includes(t), `${s}+${e} -> unknown state ${t}`)
    // only PASSWORD_OK from PASSWORD can reach UNLOCKED from a locked state
    if (s !== "UNLOCKED" && t === "UNLOCKED") assert.ok(s === "PASSWORD" && e === "PASSWORD_OK", `${s}+${e} unlocked`)
    // UNLOCKED only exits on IDLE_TIMEOUT
    if (s === "UNLOCKED" && t !== "UNLOCKED") assert.equal(e, "IDLE_TIMEOUT")
    // wake word and face detector are never both on
    const fx = effectsFor(t)
    assert.ok(!(fx.wakeWord === "start" && fx.detector === "start"), `${t} runs both`)
    // password field only in PASSWORD; locked unless UNLOCKED
    assert.equal(showsPasswordField(t), t === "PASSWORD")
    assert.equal(isLockedState(t), t !== "UNLOCKED")
  }
  assert.equal(n, 56)
})
test("effects table", () => {
  assert.deepEqual(effectsFor("UNLOCKED"), { wakeWord: "stop", detector: "stop" })
  assert.deepEqual(effectsFor("WAITING"),  { wakeWord: "start", detector: "stop" })
  assert.deepEqual(effectsFor("SCANNING"), { wakeWord: "stop", detector: "start" })
  assert.deepEqual(effectsFor("PASSWORD"), { wakeWord: "stop", detector: "stop" })
})
