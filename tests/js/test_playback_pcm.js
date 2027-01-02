// Node 单测：验证 web/p7/playback.js 的 ServerPcmPlayer 无缝排程与 ended/stopped 上报。
// 由 tests/test_p7_playback_js.py 调用：node tests/js/test_playback_pcm.js
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const srcPath = path.join(__dirname, '..', '..', 'web', 'p7', 'playback.js');
const code = fs.readFileSync(srcPath, 'utf8') +
  '\n;globalThis.ServerPcmPlayer = ServerPcmPlayer;\n';
const sandbox = { console };
vm.createContext(sandbox);
vm.runInContext(code, sandbox);
const ServerPcmPlayer = sandbox.ServerPcmPlayer;

function makeChunk(samples) {
  return new Int16Array(samples).buffer;  // 16k 单声道，samples/16 = ms
}

function makeCtx() {
  const created = [];
  const ctx = {
    currentTime: 0,
    destination: {},
    createBuffer(channels, length, sampleRate) {
      return { duration: length / sampleRate, length, sampleRate, copyToChannel() {} };
    },
    createBufferSource() {
      const s = {
        buffer: null,
        onended: null,
        started: null,
        stopped: false,
        connect() {},
        start(at) { this.started = at; created.push(this); },
        stop() { this.stopped = true; },
      };
      return s;
    },
  };
  return { ctx, created };
}

// 1) 5×40ms 块：应一次性排程且首尾相接（旧实现只排 1 块，并在每块间插 ~20ms 空隙）
{
  const events = [];
  const p = new ServerPcmPlayer((ev) => events.push(ev));
  const { ctx, created } = makeCtx();
  p.setContext(ctx);
  for (let i = 0; i < 5; i++) p.enqueue(makeChunk(640), 's#t1');
  assert.strictEqual(created.length, 5, '5 个 40ms 块应全部排程，而不是等 onended 逐个排');
  assert.strictEqual(created[0].started, 0.02, '首块应在 now+20ms 起播');
  for (let i = 1; i < created.length; i++) {
    const gap = created[i].started - created[i - 1].started;
    assert.ok(Math.abs(gap - 0.04) < 1e-9, '块间应首尾相接（40ms），实际间隔 ' + gap);
  }
  assert.strictEqual(events[0].event, 'started');
  p.markDone('s#t1');
  assert.ok(!events.some((e) => e.event === 'ended'), '尚有活动块时不应提前 ended');
  for (const s of created) s.onended();
  const ended = events.find((e) => e.event === 'ended');
  assert.ok(ended, '所有块结束后应上报 ended');
  assert.strictEqual(ended.position_ms, 200, 'ended 位置应为累计已播时长 200ms');
}

// 2) 晚到的块（下一句）应从当前时间接着播，不排在早已过去的旧时间轴
{
  const events = [];
  const p = new ServerPcmPlayer((ev) => events.push(ev));
  const { ctx, created } = makeCtx();
  p.setContext(ctx);
  p.enqueue(makeChunk(640), 's#t1');
  p.enqueue(makeChunk(640), 's#t1');
  ctx.currentTime = 2.0;
  p.enqueue(makeChunk(640), 's#t1');
  const last = created[created.length - 1];
  assert.ok(last.started >= 2.0, '晚到块应从当前时间起播，实际 ' + last.started);
  assert.ok(last.started <= 2.03, '晚到块只应留 20ms 调度余量');
}

// 3) 取消：停止所有活动源并上报已播位置，之后不再 ended
{
  const events = [];
  const p = new ServerPcmPlayer((ev) => events.push(ev));
  const { ctx, created } = makeCtx();
  p.setContext(ctx);
  for (let i = 0; i < 10; i++) p.enqueue(makeChunk(640), 's#t1');
  ctx.currentTime = 0.10;  // 已播 0.02–0.10 = 80ms
  p.cancel('client_stop');
  const stopped = events.find((e) => e.event === 'stopped');
  assert.ok(stopped, '取消应上报 stopped');
  assert.strictEqual(stopped.position_ms, 80, 'stopped 位置应约等于已播时长 80ms');
  assert.strictEqual(stopped.reason, 'client_stop');
  assert.ok(created.every((s) => s.stopped), '取消应停止所有活动源');
  assert.ok(!events.some((e) => e.event === 'ended'), '取消后不应再上报 ended');
}

console.log('test_playback_pcm: OK');
