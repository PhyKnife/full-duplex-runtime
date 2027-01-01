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
    this.current = null;
    this.turnId = null;
    this.started = false;
    this.playedMs = 0;
    this.scheduleTime = 0;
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
      this.turnId = turnId;
      this.started = false;
      this.playedMs = 0;
      this.scheduleTime = 0;
    }
    this.queue.push({ audioBuf, turnId, durationMs: audioBuf.duration * 1000 });
    this._schedule();
  }

  markDone(turnId) {
    if (turnId) this.doneTurns.add(turnId);
    this._maybeEnd();
  }

  _schedule() {
    if (!this.ctx || this.current) return;
    const item = this.queue.shift();
    if (!item) {
      this._maybeEnd();
      return;
    }
    const src = this.ctx.createBufferSource();
    src.buffer = item.audioBuf;
    src.connect(this.ctx.destination);
    const now = this.ctx.currentTime;
    const startAt = Math.max(now + 0.02, this.scheduleTime || now + 0.02);
    this.scheduleTime = startAt;
    this.current = { src, item };
    if (!this.started) {
      this.started = true;
      this.sendEvent({ event: 'started', turn_id: item.turnId });
    }
    src.onended = () => {
      if (!this.current || this.current.src !== src) return;
      this.playedMs += this.current.item.durationMs;
      this.current = null;
      this._schedule();
    };
    try {
      src.start(startAt);
    } catch (e) {
      this.current = null;
      this._maybeEnd();
    }
  }

  _maybeEnd() {
    if (this.current || this.queue.length) return;
    if (!this.turnId || !this.doneTurns.has(this.turnId)) return;
    const turn = this.turnId;
    this.sendEvent({ event: 'ended', turn_id: turn, position_ms: Math.round(this.playedMs) });
    this.doneTurns.delete(turn);
    this.started = false;
    this.playedMs = 0;
    this.scheduleTime = 0;
  }

  cancel(reason) {
    const had = this.started || !!this.current;
    const turn = this.turnId;
    const pos = Math.round(this.playedMs);
    if (this.current) {
      try {
        this.current.src.onended = null;
        this.current.src.stop();
      } catch (e) { /* ignore */ }
    }
    this.queue = [];
    this.current = null;
    this.started = false;
    this.scheduleTime = 0;
    this.playedMs = 0;
    this.doneTurns.clear();
    if (had) {
      this.sendEvent({ event: 'stopped', turn_id: turn, position_ms: pos, reason: reason || 'cancel' });
    }
  }
}
