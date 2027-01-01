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
