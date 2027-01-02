// P7.0 浏览器 TTS 适配器：SpeechSynthesis 播放队列，可立即清空/停止（打断用）。
// 上报 playback_event（started/ended/stopped）到服务端写入统一时间轴。
class BrowserTTSPlayer {
  constructor(sendEvent) {
    this.sendEvent = sendEvent;
    this.queue = [];
    this.current = null;
    this.speaking = false;
  }

  static detectLang(text) {
    return /[\u4e00-\u9fff]/.test(text || '') ? 'zh-CN' : 'en-US';
  }

  enqueue(text, turnId) {
    if (!text) return;
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = BrowserTTSPlayer.detectLang(text);
    utter.rate = 1.05;
    const item = { utter, text, turnId };
    utter.onstart = () => {
      if (this.current !== item) return;
      this.sendEvent({ event: 'started', text, turn_id: turnId });
    };
    utter.onend = () => {
      if (this.current !== item) return;
      this.current = null;
      this.speaking = false;
      this.sendEvent({ event: 'ended', text, turn_id: turnId });
      this._next();
    };
    utter.onerror = (err) => {
      if (this.current !== item) return;
      this.current = null;
      this.speaking = false;
      this.sendEvent({ event: 'ended', text, turn_id: turnId, error: String((err && err.error) || err) });
      this._next();
    };
    this.queue.push(item);
    this._next();
  }

  _next() {
    if (this.speaking || this.current) return;
    const item = this.queue.shift();
    if (!item) return;
    this.current = item;
    this.speaking = true;
    try {
      window.speechSynthesis.speak(item.utter);
    } catch (e) {
      const it = this.current;
      this.current = null;
      this.speaking = false;
      if (it) this.sendEvent({ event: 'ended', text: it.text, turn_id: it.turnId, error: String(e) });
      this._next();
    }
  }

  // 打断/停止：立即清空队列 + 停止当前播放；上报 stopped。
  cancel(reason) {
    const items = [];
    if (this.current) items.push(this.current);
    for (const it of this.queue) items.push(it);
    this.current = null;
    this.queue = [];
    this.speaking = false;
    try {
      window.speechSynthesis.cancel();
    } catch (e) {
      /* ignore */
    }
    for (const it of items) {
      this.sendEvent({ event: 'stopped', text: it.text, turn_id: it.turnId, reason: reason || 'cancel' });
    }
  }

  get pending() {
    return (this.current ? 1 : 0) + this.queue.length;
  }
}

// P7.1 服务端流式 TTS 播放器：接收 16kHz mono PCM16 二进制帧 → WebAudio 队列播放；
// 支持立即清空/停止（打断），并在队列播完时上报 playback_event ended + position_ms。
class ServerPcmPlayer {
  constructor(sendEvent) {
    this.sendEvent = sendEvent;
    this.ctx = null;
    this.queue = [];
    this.active = new Set();  // 已排程且尚未结束的块（含尚未到起播时间的预留块）
    this.turnId = null;
    this.started = false;
    this.playedMs = 0;
    this.nextStartTime = 0;
    this.doneTurns = new Set();
  }

  setContext(ctx) {
    this.ctx = ctx;
  }

  enqueue(arrayBuffer, turnId) {
    if (!this.ctx || !arrayBuffer) return;
    const int16 = new Int16Array(arrayBuffer);
    if (!int16.length) return;
    const f32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) f32[i] = int16[i] / 32768;
    const audioBuf = this.ctx.createBuffer(1, f32.length, 16000);
    audioBuf.copyToChannel(f32, 0);
    if (this.turnId !== turnId) {
      if (this.turnId !== null) {
        for (const entry of this.active) {
          try { entry.src.onended = null; entry.src.stop(); } catch (e) { /* ignore */ }
        }
      }
      this.active.clear();
      this.queue = [];
      this.turnId = turnId;
      this.started = false;
      this.playedMs = 0;
      this.nextStartTime = 0;
    }
    this.queue.push({ audioBuf, turnId, durationMs: audioBuf.duration * 1000 });
    this._pump();
  }

  markDone(turnId) {
    if (turnId) this.doneTurns.add(turnId);
    this._maybeEnd();
  }

  _pump() {
    // 关键：把已到达的块按时间轴首尾相接地一次性排完，不等上一块 onended 再排下一块。
    // 旧实现每 40ms 块都要等 onended 后再在 now+20ms 起播 → 每块插入约 20ms 空隙（占空比 ~50%），
    // 听感断续发机械音。这里 nextStartTime 逐块累加块时长，块间零空隙；后续块晚到时再补齐。
    if (!this.ctx || !this.queue.length) {
      this._maybeEnd();
      return;
    }
    const now = this.ctx.currentTime;
    if (!this.nextStartTime || this.nextStartTime < now + 0.02) {
      this.nextStartTime = now + 0.02;
    }
    while (this.queue.length) {
      const item = this.queue.shift();
      const src = this.ctx.createBufferSource();
      src.buffer = item.audioBuf;
      src.connect(this.ctx.destination);
      const startAt = this.nextStartTime;
      this.nextStartTime += item.audioBuf.duration;
      const entry = { src, item, startAt };
      this.active.add(entry);
      if (!this.started) {
        this.started = true;
        this.sendEvent({ event: 'started', turn_id: item.turnId });
      }
      src.onended = () => {
        if (!this.active.has(entry)) return;
        this.active.delete(entry);
        this.playedMs += item.durationMs;
        this._maybeEnd();
      };
      try {
        src.start(startAt);
      } catch (e) {
        this.active.delete(entry);
      }
    }
    this._maybeEnd();
  }

  _maybeEnd() {
    if (this.active.size || this.queue.length) return;
    if (!this.turnId || !this.doneTurns.has(this.turnId)) return;
    const turn = this.turnId;
    this.sendEvent({ event: 'ended', turn_id: turn, position_ms: Math.round(this.playedMs) });
    this.doneTurns.delete(turn);
    this.started = false;
    this.playedMs = 0;
    this.nextStartTime = 0;
  }

  cancel(reason) {
    const turn = this.turnId;
    const now = this.ctx ? this.ctx.currentTime : 0;
    let pos = this.playedMs;
    for (const entry of this.active) {
      // 播放中块补上已播部分（已播完块已由 onended 计入 playedMs；尚未起播的块 elapsed<=0）
      const elapsedMs = Math.max(0, (now - entry.startAt) * 1000);
      pos += Math.min(entry.item.durationMs, elapsedMs);
    }
    const had = this.started || this.active.size > 0 || this.queue.length > 0;
    for (const entry of this.active) {
      try {
        entry.src.onended = null;
        entry.src.stop();
      } catch (e) { /* ignore */ }
    }
    this.queue = [];
    this.active.clear();
    this.started = false;
    this.nextStartTime = 0;
    this.playedMs = 0;
    this.doneTurns.clear();
    if (had) {
      this.sendEvent({
        event: 'stopped', turn_id: turn, position_ms: Math.round(pos), reason: reason || 'cancel',
      });
    }
  }
}
