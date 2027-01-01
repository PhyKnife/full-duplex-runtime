// P7 采集 AudioWorklet：浏览器音频 → 16kHz mono PCM16，40ms（640 samples）一帧。
// 输入采样率不是 16k 时按比例抽取（桌面 Chrome 优先请求 16k AudioContext）。
class P7CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.frameSamples = 640; // 40ms @ 16k
    this.ratio = sampleRate / this.targetRate;
    this.acc = 0;
    this.buffer = new Int16Array(this.frameSamples);
    this.pos = 0;
  }

  _pushSample(sample) {
    const s = Math.max(-1, Math.min(1, sample));
    this.buffer[this.pos++] = s < 0 ? s * 0x8000 : s * 0x7fff;
    if (this.pos >= this.frameSamples) {
      const out = this.buffer;
      this.buffer = new Int16Array(this.frameSamples);
      this.pos = 0;
      this.port.postMessage(out.buffer, [out.buffer]);
    }
  }

  process(inputs) {
    const input = inputs[0];
    const channel = input && input[0];
    if (!channel) return true;
    if (Math.abs(this.ratio - 1) < 1e-6) {
      for (let i = 0; i < channel.length; i++) this._pushSample(channel[i]);
    } else {
      // 简单抽取重采样（48k→16k 每 3 个样本取 1 个）；P7.0 逻辑验证足够
      for (let i = 0; i < channel.length; i++) {
        this.acc += 1;
        while (this.acc >= this.ratio) {
          this.acc -= this.ratio;
          this._pushSample(channel[i]);
        }
      }
    }
    return true;
  }
}

registerProcessor('p7-capture', P7CaptureProcessor);
