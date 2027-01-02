// P7.0 浏览器客户端（纯 JS，无构建）：
// - 采集：getUserMedia({echoCancellation,noiseSuppression,autoGainControl}) → AudioWorklet → 16k PCM16 40ms 帧
// - 传输：WebSocket 二进制帧 + JSON 控制/事件
// - 全双工：ptt 模式按键期间上传；duplex 模式连续上传（是否允许打断由服务端 AEC 门控决定）
// - 播放：浏览器 SpeechSynthesis 适配器（playback.js），可立即取消；上报 playback_event
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const ui = {
    conn: $('pillConn'), mode: $('pillMode'), policy: $('pillPolicy'), aec: $('pillAec'), vad: $('pillVad'),
    partial: $('partial'), transcript: $('transcript'), assistant: $('assistant'),
    playbackStatus: $('playbackStatus'), decisions: $('decisions'), log: $('log'), hint: $('hint'),
    btnConnect: $('btnConnect'), btnTalk: $('btnTalk'), btnStop: $('btnStop'), btnEnd: $('btnEnd'),
    btnAec: $('btnAec'),
  };
  const st = {
    ws: null, ready: false, connected: false, sessionId: null, mode: 'ptt', policy: 'sft',
    aecOk: false, sessionStartPerf: 0, pttDown: false, muted: false, audio: null,
    assistantText: '', decisions: 0, aecChecked: false, aecProbeActive: false,
    ttsMode: 'browser', currentTurnId: null,
    // P8：心跳/断线降级（不自动重试，避免重试风暴）
    connecting: false, intentionalEnd: false, heartbeatTimer: null, lastPong: 0,
  };
  let logLines = [];

  function nowMs() {
    return st.sessionStartPerf ? Math.round(performance.now() - st.sessionStartPerf) : 0;
  }
  function setHint(text, isError) {
    ui.hint.textContent = text;
    ui.hint.className = 'row hint' + (isError ? ' err' : '');
  }
  function log(msg) {
    const line = '[' + String(nowMs()).padStart(6, ' ') + 'ms] ' + msg;
    logLines.push(line);
    if (logLines.length > 300) logLines = logLines.slice(-300);
    ui.log.textContent = logLines.join('\n');
    ui.log.scrollTop = ui.log.scrollHeight;
  }
  function sendJson(obj) {
    if (st.ws && st.ws.readyState === WebSocket.OPEN) {
      st.ws.send(JSON.stringify(obj));
    }
  }
  function stopHeartbeat() {
    if (st.heartbeatTimer) {
      clearInterval(st.heartbeatTimer);
      st.heartbeatTimer = null;
    }
  }
  function startHeartbeat() {
    stopHeartbeat();
    st.lastPong = performance.now();
    st.heartbeatTimer = setInterval(() => {
      if (!st.ws || st.ws.readyState !== WebSocket.OPEN) return;
      sendJson({ type: 'ping', t_ms: nowMs() });
      if (performance.now() - st.lastPong > 15000) {
        log('心跳超时：超过 15s 未收到 pong，判定连接中断，主动断开');
        try { st.ws.close(); } catch (e) { /* ignore */ }
      }
    }, 5000);
  }
  function resetSessionState() {
    st.connected = false;
    st.ready = false;
    st.connecting = false;
    st.aecProbeActive = false;
    st.pttDown = false;
    st.muted = false;
    st.sessionId = null;
    st.currentTurnId = null;
    st.assistantText = '';
    stopHeartbeat();
  }
  function onDisconnected(reason) {
    const intentional = st.intentionalEnd;
    resetSessionState();
    teardownAudio();
    player.cancel('disconnect');
    serverPlayer.cancel('disconnect');
    ui.btnTalk.disabled = true;
    ui.btnStop.disabled = true;
    ui.btnAec.disabled = true;
    ui.btnEnd.disabled = true;
    ui.btnConnect.disabled = false;
    updatePills();
    if (intentional) {
      st.intentionalEnd = false;
      log('连接已关闭（会话已结束）');
      setHint('会话已结束；需要时点击“连接并开始”重新连接（不会自动重试）。', false);
    } else {
      log('连接断开/降级：' + reason + '；已停播并清空缓冲队列，重置为继续听');
      setHint('连接已断开：已停止播放并清空缓冲队列，会话重置为继续听；' +
        '请手动点击“连接并开始”重连（不会自动重试）。', true);
    }
  }
  function updatePills() {
    ui.conn.textContent = st.ready ? '已连接 ' + (st.sessionId || '') : '未连接';
    ui.conn.className = 'pill ' + (st.ready ? 'on' : 'off');
    ui.mode.textContent = '模式 ' + st.mode;
    ui.mode.className = 'pill ' + (st.mode === 'duplex' ? 'on' : 'off');
    ui.policy.textContent = '策略 ' + st.policy;
    ui.policy.className = 'pill on';
    ui.aec.textContent = 'AEC ' + (st.aecOk ? '通过' : '未通过');
    if (st.aecProbeActive) ui.aec.textContent = 'AEC 检查中';
    else if (!st.aecChecked) ui.aec.textContent = 'AEC 待检查';
    ui.aec.className = 'pill ' + (st.aecOk ? 'on' : 'off');
  }

  // ---------------- 播放（浏览器 TTS 适配器） ----------------
  const player = new BrowserTTSPlayer((ev) => {
    sendJson(Object.assign({ type: 'playback_event', t_ms: nowMs() }, ev));
    if (ev.event === 'started') ui.playbackStatus.textContent = '播放状态：播放中';
    else if (ev.event === 'ended' || ev.event === 'stopped') ui.playbackStatus.textContent = '播放状态：空闲';
  });
  const serverPlayer = new ServerPcmPlayer((ev) => {
    sendJson(Object.assign({ type: 'playback_event', t_ms: nowMs() }, ev));
    if (ev.event === 'started') ui.playbackStatus.textContent = '播放状态：播放中（服务端 TTS）';
    else if (ev.event === 'ended' || ev.event === 'stopped') ui.playbackStatus.textContent = '播放状态：空闲';
  });

  function shouldSend() {
    if (!st.ready || !st.ws || st.ws.readyState !== WebSocket.OPEN) return false;
    if (st.aecProbeActive) return true;  // 回环检查期间持续上传麦克风
    if (st.mode === 'duplex') return !st.muted;
    return st.pttDown;
  }

  function playAecProbeTone(msg) {
    const ctx = st.audio && st.audio.ctx;
    const durationMs = msg.duration_ms || 1500;
    const freq = msg.freq || 440;
    const amp = msg.amp || 0.25;
    if (ctx) {
      try {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.value = freq;
        gain.gain.value = amp;
        osc.connect(gain);
        gain.connect(ctx.destination);
        const now = ctx.currentTime;
        osc.start(now);
        osc.stop(now + durationMs / 1000);
      } catch (e) {
        log('参考音播放失败: ' + e);
      }
    } else {
      log('无 AudioContext，无法播放参考音');
    }
    setTimeout(() => {
      sendJson({ type: 'aec_check_end' });
      log('AEC 参考音结束，提交回环检查');
    }, durationMs + 300);
  }

  // ---------------- 采集 ----------------
  async function setupAudio() {
    if (st.audio) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('浏览器不支持 getUserMedia（需 localhost 或 HTTPS）');
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    let ctx;
    try {
      ctx = new AudioContext({ sampleRate: 16000 });
    } catch (e) {
      ctx = new AudioContext();
    }
    await ctx.audioWorklet.addModule('/p7/capture-worklet.js');
    const source = ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(ctx, 'p7-capture');
    node.port.onmessage = (ev) => {
      if (shouldSend()) st.ws.send(ev.data);
    };
    const silent = ctx.createGain();
    silent.gain.value = 0;
    source.connect(node);
    node.connect(silent);
    silent.connect(ctx.destination);
    if (ctx.state === 'suspended') await ctx.resume();
    st.audio = { stream, ctx, source, node };
    serverPlayer.setContext(ctx);
    log('音频采集已启动（AudioContext sampleRate=' + ctx.sampleRate + '，AEC/NS/AGC 请求已开启）');
  }

  function teardownAudio() {
    try {
      if (st.audio) {
        st.audio.source.disconnect();
        st.audio.node.disconnect();
        st.audio.stream.getTracks().forEach((t) => t.stop());
        st.audio.ctx.close();
      }
    } catch (e) { /* ignore */ }
    st.audio = null;
  }

  // ---------------- 连接 ----------------
  async function connect() {
    if (st.connected || st.connecting) return;
    st.connecting = true;
    st.intentionalEnd = false;
    ui.btnConnect.disabled = true;
    setHint('正在请求麦克风并连接服务端…');
    try {
      await setupAudio();
      const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
      // 测试/调试注入点：window.P7_WS_URL 可覆盖 WS 地址（默认同源 /ws；生产不设置）
      const wsUrl = (typeof window !== 'undefined' && window.P7_WS_URL)
        ? String(window.P7_WS_URL)
        : proto + location.host + '/ws';
      const ws = new WebSocket(wsUrl);
      ws.binaryType = 'arraybuffer';
      st.ws = ws;
      st.connected = true;
      ws.onopen = () => {
        sendJson({ type: 'session_start', session_id: null, client: { ua: navigator.userAgent } });
        log('WebSocket 已连接，发送 session_start');
        startHeartbeat();
      };
      ws.onmessage = (ev) => {
        if (typeof ev.data !== 'string') {
          if (ev.data instanceof ArrayBuffer && st.ttsMode !== 'browser') {
            serverPlayer.enqueue(ev.data, st.currentTurnId || 'unknown');
          }
          return;
        }
        let msg;
        try { msg = JSON.parse(ev.data); } catch (e) { log('非法消息: ' + ev.data); return; }
        handleJson(msg);
      };
      ws.onclose = () => {
        log('WebSocket 已关闭');
        onDisconnected('ws_closed');
      };
      ws.onerror = () => { log('WebSocket 错误'); setHint('WebSocket 连接失败', true); };
    } catch (err) {
      log('连接失败: ' + err);
      setHint('失败：' + (err && err.message ? err.message : err), true);
      st.connecting = false;
      ui.btnConnect.disabled = false;
      teardownAudio();
    }
  }

  function handleJson(msg) {
    switch (msg.type) {
      case 'hello':
        st.mode = msg.mode || st.mode;
        st.policy = msg.policy || st.policy;
        st.aecOk = !!msg.aec_ok;
        st.aecChecked = !!msg.aec_ok;
        st.ttsMode = msg.tts_mode || st.ttsMode;
        updatePills();
        log('hello：mode=' + msg.mode + ' policy=' + msg.policy + ' vad=' + msg.vad + ' asr=' +
          msg.asr + (msg.asr_model ? ':' + msg.asr_model : '') + ' tts=' + msg.tts_mode);
        break;
      case 'session_ready':
        st.sessionId = msg.session_id;
        st.mode = msg.mode || st.mode;
        st.policy = msg.policy || st.policy;
        st.aecOk = !!msg.aec_ok;
        st.ttsMode = msg.tts_mode || st.ttsMode;
        st.ready = true;
        st.sessionStartPerf = performance.now();
        ui.btnConnect.disabled = true;
        ui.btnTalk.disabled = st.mode !== 'ptt';
        ui.btnStop.disabled = false;
        ui.btnAec.disabled = st.mode !== 'duplex';
        ui.btnEnd.disabled = false;
        updatePills();
        log('session_ready：session=' + msg.session_id + ' tts=' + msg.tts_mode +
          ' bargein_allowed=' + msg.bargein_allowed);
        if (st.mode === 'duplex' && !st.aecOk) {
          log('duplex 尚未通过 AEC 回环检查 → 打断判定禁用；点击“AEC 回环检查”');
          setHint('duplex 尚未通过 AEC 检查：先点“AEC 回环检查”，通过后才允许打断。', false);
        } else if (st.mode === 'duplex') {
          setHint('duplex 模式：连续采集，说话即可尝试打断（AEC 已通过）。', false);
        } else {
          setHint('ptt 模式：按住“按住说话”或空格上传音频，松开后停留等待识别/决策/播放。', false);
        }
        break;
      case 'vad':
        ui.vad.textContent = 'VAD ' + (msg.event === 'speech_start' ? 'speech_start' : 'speech_end') +
          ' @' + msg.t_ms + 'ms';
        ui.vad.className = 'pill ' + (msg.event === 'speech_start' ? 'on' : 'off');
        log('vad：' + msg.event + ' t=' + msg.t_ms + 'ms prob=' + msg.prob);
        break;
      case 'asr_partial':
        ui.partial.textContent = msg.text || '';
        log('asr_partial：' + (msg.text || ''));
        break;
      case 'asr_committed': {
        ui.partial.textContent = '';
        const item = document.createElement('div');
        item.className = 'transcript-item';
        const txt = document.createElement('div');
        txt.textContent = msg.text || '(空)';
        item.appendChild(txt);
        if (Array.isArray(msg.words) && msg.words.length) {
          const words = document.createElement('div');
          words.className = 'words';
          for (const w of msg.words) {
            const s = document.createElement('span');
            s.textContent = w.text + ' [' + w.start_ms + '–' + w.end_ms + 'ms]';
            words.appendChild(s);
          }
          item.appendChild(words);
        }
        ui.transcript.appendChild(item);
        while (ui.transcript.children.length > 50) ui.transcript.removeChild(ui.transcript.firstChild);
        log('asr_committed：' + (msg.text || '') + '（词数 ' + ((msg.words || []).length) + '）');
        break;
      }
      case 'decision': {
        st.decisions += 1;
        const tr = document.createElement('tr');
        const cells = [
          String(msg.t_ms),
          (msg.state_before || '') + '→' + (msg.state_next || ''),
          msg.action || '',
          Number(msg.confidence || 0).toFixed(3),
          msg.policy || '',
        ];
        cells.forEach((c, i) => {
          const td = document.createElement('td');
          td.textContent = c;
          if (i === 2) td.className = 'action-' + (msg.action || '');
          tr.appendChild(td);
        });
        const note = document.createElement('td');
        const notes = [];
        if (msg.fallback_used) notes.push('回退:' + (msg.fallback_reason || ''));
        if (msg.suppressed_action) notes.push('AEC抑制:' + msg.suppressed_action);
        if (msg.policy_used && msg.policy_used !== msg.policy) notes.push('used:' + msg.policy_used);
        note.textContent = notes.join(' ');
        tr.appendChild(note);
        ui.decisions.appendChild(tr);
        while (ui.decisions.children.length > 300) ui.decisions.removeChild(ui.decisions.firstChild);
        break;
      }
      case 'llm_token':
        st.assistantText += msg.token || '';
        ui.assistant.textContent = st.assistantText;
        break;
      case 'llm_done':
        if (st.ttsMode !== 'browser') serverPlayer.markDone(msg.turn_id);
        log('llm_done：' + msg.turn_id);
        break;
      case 'agent_turn_start':
        st.assistantText = '';
        ui.assistant.textContent = '';
        st.currentTurnId = msg.turn_id;
        log('agent_turn_start：' + msg.turn_id + ' kind=' + msg.kind);
        break;
      case 'agent_turn_end':
        log('agent_turn_end：' + msg.turn_id + ' status=' + msg.status);
        if (msg.status === 'cancelled') ui.playbackStatus.textContent = '播放状态：已取消';
        break;
      case 'tts_text':
        log('tts_text：' + msg.text);
        if (st.ttsMode === 'browser') player.enqueue(msg.text, msg.turn_id);
        break;
      case 'tts_done':
        log('tts_done：' + msg.turn_id + ' chunks=' + msg.n_chunks + ' bytes=' + msg.n_bytes);
        break;
      case 'bargein':
        log('bargein：' + (msg.reason || '') + ' source=' + (msg.source || ''));
        player.cancel(msg.reason || 'bargein');
        serverPlayer.cancel(msg.reason || 'bargein');
        break;
      case 'aec_probe':
        st.aecProbeActive = true;
        updatePills();
        log('aec_probe：播放参考音 freq=' + msg.freq + 'Hz duration=' + msg.duration_ms + 'ms');
        setHint('AEC 回环检查中：请保持环境安静，正在播放参考音并采集麦克风…', false);
        playAecProbeTone(msg);
        break;
      case 'aec_result':
        st.aecProbeActive = false;
        st.aecChecked = true;
        st.aecOk = !!msg.passed;
        updatePills();
        log('aec_result：passed=' + msg.passed + ' corr=' + msg.corr_max + ' lag=' + msg.lag_ms +
          'ms echo_ratio=' + msg.echo_ratio + ' bargein_allowed=' + msg.bargein_allowed);
        if (msg.passed) setHint('AEC 回环检查通过：duplex 打断判定已启用。', false);
        else setHint('AEC 回环检查未通过（检测到系统回声）：保持 push-to-talk，禁用打断判定。', true);
        break;
      case 'tts_cancel':
        log('tts_cancel：' + (msg.reason || ''));
        player.cancel(msg.reason || 'tts_cancel');
        serverPlayer.cancel(msg.reason || 'tts_cancel');
        break;
      case 'session_end':
        log('session_end：log_hash=' + msg.log_hash + ' n_records=' + msg.n_records);
        setHint('会话结束：log_hash=' + String(msg.log_hash || '').slice(0, 16) +
          '…（完整时间轴在服务端 .cache/p7/sessions/）', false);
        st.ready = false;
        stopHeartbeat();
        updatePills();
        break;
      case 'error':
        log('错误：' + msg.message);
        if (st.aecProbeActive) { st.aecProbeActive = false; updatePills(); }
        setHint('服务端错误：' + msg.message, true);
        break;
      case 'pong':
        st.lastPong = performance.now();
        break;
      default:
        log('未知消息：' + msg.type);
    }
  }

  // ---------------- PTT / 打断 / 结束 ----------------
  function talkDown() {
    if (!st.ready || st.mode !== 'ptt' || st.pttDown) return;
    st.pttDown = true;
    ui.btnTalk.classList.add('active');
    ui.btnTalk.textContent = '松开发送…';
    log('按住说话：开始上传音频');
  }
  function talkUp() {
    if (!st.pttDown) return;
    st.pttDown = false;
    ui.btnTalk.classList.remove('active');
    ui.btnTalk.textContent = '按住说话（或按住空格）';
    sendJson({ type: 'ptt_up' });
    log('松开：audio_end');
  }
  function onPointerDown(e) {
    if (e.cancelable) e.preventDefault();
    talkDown();
  }
  function onPointerUp(e) {
    if (e.cancelable) e.preventDefault();
    talkUp();
  }
  ui.btnTalk.addEventListener('pointerdown', onPointerDown);
  ui.btnTalk.addEventListener('pointerup', onPointerUp);
  ui.btnTalk.addEventListener('pointercancel', onPointerUp);
  ui.btnTalk.addEventListener('pointerleave', () => { if (st.pttDown) talkUp(); });
  ui.btnTalk.addEventListener('contextmenu', (e) => e.preventDefault());

  window.addEventListener('keydown', (e) => {
    if (e.code !== 'Space' || e.repeat) return;
    const tag = (e.target && e.target.tagName) || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    e.preventDefault();
    talkDown();
  });
  window.addEventListener('keyup', (e) => {
    if (e.code !== 'Space') return;
    const tag = (e.target && e.target.tagName) || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    e.preventDefault();
    talkUp();
  });

  ui.btnStop.addEventListener('click', () => {
    log('点击：停止播放/打断');
    player.cancel('client_stop');
    serverPlayer.cancel('client_stop');
    sendJson({ type: 'bargein', reason: 'client_stop' });
  });

  ui.btnAec.addEventListener('click', () => {
    if (!st.ready) return;
    log('点击：AEC 回环检查');
    setHint('AEC 回环检查：发送请求，等待服务端下发参考音…', false);
    sendJson({ type: 'aec_check_start' });
  });

  ui.btnEnd.addEventListener('click', () => {
    log('点击：结束会话');
    st.intentionalEnd = true;
    player.cancel('session_end');
    serverPlayer.cancel('session_end');
    sendJson({ type: 'session_end' });
    ui.btnTalk.disabled = true;
    ui.btnStop.disabled = true;
    ui.btnAec.disabled = true;
    ui.btnEnd.disabled = true;
  });

  ui.btnConnect.addEventListener('click', connect);
  updatePills();
})();
