/* AI小说创作 - 单页前端（原生JS） */
"use strict";

// ---------- 全局状态 ----------
const S = {
  novelId: localStorage.getItem("novel_id") || "",
  novel: null,          // 当前小说全量数据
  novels: [],
  activeTab: parseInt(localStorage.getItem("active_tab") || "0"),
  generating: false,
  memoryStatus: null,   // TODO 1.1：台账/摘要状态缓存（refreshNovel 时刷新）
};

const TABS = [
  ["🌍 世界观", "world"], ["👤 人物", "characters"], ["📋 大纲", "outline"],
  ["📖 章节", "chapter"], ["📝 AI 评审", "review"], ["✍️ 续写", "continue"],
  ["🎨 润色", "polish"], ["🔎 查找替换", "findreplace"],
  ["🕸️ 角色图谱", "graph"], ["📤 导出", "export"], ["🧩 Skill管理", "skills"],
];

// ---------- 工具 ----------
const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// 可折叠区块：details.box 包裹，默认收起（不带 open 属性即为收起态）
function collapsibleBox(titleHtml, { open = false } = {}) {
  const d = el("details", "box collapsible");
  if (open) d.open = true;
  const s = el("summary");
  s.innerHTML = titleHtml;
  d.append(s);
  return d;
}

// 「?」问号键：点击展开/收起一段通俗说明（用于按钮与区块旁）
function helpBtn(text) {
  const wrap = el("span", "help-wrap");
  const b = el("button", "btn help-btn", "?");
  b.type = "button";
  b.setAttribute("aria-label", "查看说明");
  const body = el("div", "help-body hidden", text);
  b.onclick = () => body.classList.toggle("hidden");
  wrap.append(b, body);
  return wrap;
}

// CRC32（与后端 zlib.crc32 一致，用于评审快照指纹比对）
const CRC32_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c >>> 0;
  }
  return t;
})();
function crc32(str) {
  const bytes = new TextEncoder().encode(str);
  let c = 0xFFFFFFFF;
  for (let i = 0; i < bytes.length; i++) c = CRC32_TABLE[(c ^ bytes[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}
function contentHash(text) { return crc32(text).toString(16).padStart(8, "0"); }

async function api(path, opts = {}) {
  if (opts.body && typeof opts.body !== "string") {
    opts.body = JSON.stringify(opts.body);
    opts.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
  }
  const resp = await fetch(path, opts);
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try { msg = (await resp.json()).detail || msg; } catch (e) { /* ignore */ }
    throw new Error(msg);
  }
  return resp.json();
}

function alertMsg(kind, text, ms = 6000) {
  const area = $("#alert-area");
  const d = el("div", `msg ${kind}`, text);
  area.appendChild(d);
  setTimeout(() => d.remove(), ms);
}

// ---------- 生成任务（SSE） ----------
const STEP_NAMES = {
  world_setting: "世界观", characters: "人物设定", outline: "大纲",
  chapter: "章节", chapter_beats: "场景节拍", golden_chapter: "黄金开篇",
  continue: "续写", polish: "润色", chapter_review: "章节评审", chapter_revise: "章节改写",
  content_review: "AI 评审", content_rewrite: "按评审改写",
  style_fingerprint: "文风指纹", humanize: "去AI腔", batch_chapters: "批量生成",
  consistency: "一致性检查", relation_graph: "角色图谱", distill: "技能蒸馏",
  extend_outline: "扩展大纲", volume_chapters: "逐章概要", rewrite_outline: "局部改写大纲",
  migrate_cards: "迁移角色卡", memory_rebuild: "同步账本", rewrite_preview: "改写建议预览",
  validate_beats: "校验节拍",
};

function runGeneration(step, params, { onToken, onDone, onError, streamTarget } = {}) {
  S.generating = true;
  renderTabs();
  const overlay = $("#gen-overlay");
  const statusEl = $("#gen-status");
  const streamEl = $("#gen-stream");
  const reasoningEl = $("#gen-reasoning");
  const stageEl = $("#gen-stage");
  const metaEl = $("#gen-meta");
  const elapsedEl = $("#gen-elapsed");
  const errorEl = $("#gen-error");
  const closeBtn = $("#gen-close");
  const cancelBtn = $("#gen-cancel");
  const spinnerEl = overlay.querySelector(".spinner");
  statusEl.textContent = `正在生成：${STEP_NAMES[step] || step}…`;
  stageEl.classList.add("hidden");
  metaEl.classList.add("hidden");
  streamEl.textContent = "";
  streamEl.classList.toggle("hidden", !streamTarget && !onToken);
  reasoningEl.textContent = "";
  reasoningEl.classList.add("hidden");
  // 错误反馈与关闭按钮初始化为隐藏，spinner 恢复显示
  errorEl.classList.add("hidden");
  errorEl.textContent = "";
  closeBtn.classList.add("hidden");
  spinnerEl.classList.remove("hidden");
  // 取消按钮：生成期间常显
  cancelBtn.classList.remove("hidden");
  cancelBtn.disabled = false;
  cancelBtn.textContent = "⏹ 取消生成";
  overlay.classList.remove("hidden");
  // 耗时计时
  const startTs = Date.now();
  const fmtElapsed = () => {
    const sec = Math.floor((Date.now() - startTs) / 1000);
    return sec < 60 ? `已耗时 ${sec} 秒` : `已耗时 ${Math.floor(sec / 60)} 分 ${sec % 60} 秒`;
  };
  elapsedEl.textContent = fmtElapsed();
  elapsedEl.classList.remove("hidden");
  const elapsedTimer = setInterval(() => { elapsedEl.textContent = fmtElapsed(); }, 1000);

  api("/api/generate", { method: "POST", body: { novel_id: S.novelId, step, params } })
    .then(({ task_id }) => {
      cancelBtn.onclick = async () => {
        if (!confirm("确定取消当前生成？服务端请求会被立即中断，已生成的进度会保留。")) return;
        cancelBtn.disabled = true;
        cancelBtn.textContent = "正在取消…";
        try { await api(`/api/tasks/${task_id}/cancel`, { method: "POST", body: {} }); }
        catch (e) { /* 任务可能已结束，忽略 */ }
      };
      const es = new EventSource(`/api/tasks/${task_id}/stream`);
      let streamed = "";
      let reasoned = "";
      es.addEventListener("progress", (e) => {
        const d = JSON.parse(e.data);
        if (typeof d === "string") { statusEl.textContent = d; return; }
        // 结构化进度：{msg, stage?, stage_total?, phase?}
        statusEl.textContent = d.msg || "";
        if (d.stage && d.stage_total > 1) {
          stageEl.textContent = `阶段 ${d.stage} / ${d.stage_total}`;
          stageEl.classList.remove("hidden");
        }
        if (d.phase === "requesting" && !streamed) {
          metaEl.textContent = "等待模型响应…";
          metaEl.classList.remove("hidden");
        }
      });
      es.addEventListener("reasoning", (e) => {
        // 推理模型思考过程：暗色区域独立滚动，不混入正文
        reasoned += JSON.parse(e.data);
        metaEl.textContent = `🧠 思考中 · 已思考 ${reasoned.length} 字`;
        metaEl.classList.remove("hidden");
        reasoningEl.classList.remove("hidden");
        reasoningEl.textContent = reasoned;
        reasoningEl.scrollTop = reasoningEl.scrollHeight;
      });
      es.addEventListener("token", (e) => {
        const tok = JSON.parse(e.data);
        streamed += tok;
        metaEl.textContent = `正在接收输出 · 已收到 ${streamed.length} 字`;
        metaEl.classList.remove("hidden");
        streamEl.classList.remove("hidden");
        streamEl.textContent = streamed;
        streamEl.scrollTop = streamEl.scrollHeight;
        if (onToken) onToken(tok, streamed);
        if (streamTarget) { streamTarget.value = streamed; }
      });
      es.addEventListener("chapter_done", (e) => {
        const d = JSON.parse(e.data);
        alertMsg("success", `✅ 第${d.num}章「${d.title}」生成完成`);
        refreshNovel(true);
      });
      // 服务端请求用户决策（如场景生成失败：重试/稍后继续/取消）
      es.addEventListener("need_confirm", (e) => {
        const d = JSON.parse(e.data);
        showTaskConfirm(task_id, d.msg || "", d.options || []);
      });
      es.addEventListener("done", (e) => {
        es.close(); finish();
        S.generating = false; renderTabs();
        const result = JSON.parse(e.data);
        if (result.warning) alertMsg("warn", result.warning, 10000);
        refreshNovel(true);
        if (onDone) onDone(result);
      });
      es.addEventListener("error", (e) => {
        es.close();
        const msg = JSON.parse(e.data);
        finish(msg);
        S.generating = false; renderTabs();
        alertMsg("error", msg, 12000);
        refreshNovel(true);  // 暂停/失败也可能产生断点数据，刷新以便立即查看已完成场景
        if (onError) onError(msg);
      });
      es.onerror = () => {
        // EventSource 自动重连；仅在任务已结束时关闭
      };
    })
    .catch((err) => {
      finish(err.message);
      S.generating = false; renderTabs();
      alertMsg("error", err.message, 12000);
      if (onError) onError(err.message);
    });

  function finish(errMsg) {
    clearInterval(elapsedTimer);
    document.querySelectorAll(".task-confirm-overlay").forEach(n => n.remove());
    overlay.classList.remove("confirming");
    cancelBtn.classList.add("hidden");
    if (errMsg) {
      // 错误：遮罩常驻，显示错误信息与关闭按钮，停止 spinner
      spinnerEl.classList.add("hidden");
      statusEl.textContent = "生成失败";
      errorEl.textContent = `❌ ${errMsg}`;
      errorEl.classList.remove("hidden");
      closeBtn.classList.remove("hidden");
    } else {
      overlay.classList.add("hidden");
    }
  }
  closeBtn.onclick = () => { overlay.classList.add("hidden"); };
}

// 任务内用户决策对话框（阻塞在服务端，直到用户点击或前端连接断开）
function showTaskConfirm(taskId, msg, options) {
  // 同时只保留一个确认框；确认期间隐藏底层生成遮罩，避免双层底板叠加
  document.querySelectorAll(".task-confirm-overlay").forEach(n => n.remove());
  const genOverlay = $("#gen-overlay");
  genOverlay.classList.add("confirming");
  const ov = el("div", "task-confirm-overlay");
  const card = el("div", "task-confirm-card");
  const opts = options.length ? options : [{ action: "retry", label: "重试" }];
  const msgEl = el("div", "task-confirm-msg", msg);
  const row = el("div", "row");
  row.style.marginTop = "14px";

  const respond = async (action) => {
    card.querySelectorAll("button").forEach(x => x.disabled = true);
    try {
      await api(`/api/tasks/${taskId}/respond`, { method: "POST", body: { action } });
      ov.remove();
      genOverlay.classList.remove("confirming");
    } catch (err) {
      alertMsg("error", `响应失败：${err.message}`);
      card.querySelectorAll("button").forEach(x => x.disabled = false);
    }
  };

  // 关闭 = 稍后决定：只保留断点并暂停任务，不会选择“从头生成”等破坏性操作
  if (opts.some(o => o.action === "resume_later")) {
    const close = el("button", "task-confirm-close", "×");
    close.type = "button";
    close.title = "稍后决定（保留进度）";
    close.setAttribute("aria-label", "关闭并稍后决定");
    close.onclick = () => respond("resume_later");
    card.appendChild(close);
  }

  for (const o of opts) {
    const b = el("button", o.action === "retry" || o.action === "resume" ? "btn primary small" : "btn small", o.label || o.action);
    b.onclick = () => respond(o.action);
    row.appendChild(b);
  }
  card.append(msgEl, row);
  ov.appendChild(card);
  document.body.appendChild(ov);
}

// ---------- 数据加载 ----------
async function refreshNovel(keepTab = false) {
  await flushPendingSaves();
  if (!S.novelId) { S.novel = null; S.memoryStatus = null; renderAll(); return; }
  try {
    S.novel = await api(`/api/novels/${encodeURIComponent(S.novelId)}`);
  } catch (e) {
    S.novel = null; S.novelId = ""; localStorage.removeItem("novel_id");
  }
  // TODO 1.1：顺带刷新台账/摘要状态（失败忽略，不影响主流程）
  try {
    S.memoryStatus = S.novel
      ? await api(`/api/novels/${encodeURIComponent(S.novelId)}/memory/status`) : null;
  } catch (e) { /* ignore */ }
  renderAll();
}

async function refreshNovelList() {
  const { novels } = await api("/api/novels");
  S.novels = novels;
  renderNovelManager();
  renderCurrentNovelCard();
}

async function refreshUsage() {
  try {
    const u = await api("/api/usage");
    const s = u.session, c = u.cumulative;
    const body = $("#usage-body");
    body.innerHTML = "";

    const mkRow = (html) => { const d = el("div", "caption"); d.innerHTML = html; return d; };
    body.appendChild(mkRow(`<b>本次会话</b>：${s.calls} 次调用 · 输入 ${s.prompt_tokens} / 输出 ${s.completion_tokens} tokens`));
    body.appendChild(mkRow(`字符量：入 ${s.total_chars_in} / 出 ${s.total_chars_out}`));
    body.appendChild(mkRow(`<b>历史总用量</b>：${c.calls} 次 · 输入 ${c.prompt_tokens} / 输出 ${c.completion_tokens} tokens`));

    // 单模型用量（拆分输入/输出 token）
    const models = Object.entries(u.by_model || {});
    if (models.length) {
      body.appendChild(mkRow(`<b>按模型统计</b>：`));
      for (const [model, m] of models) {
        const row = el("div", "caption");
        row.style.cssText = "display:flex;justify-content:space-between;align-items:center;gap:6px";
        const txt = el("span");
        txt.innerHTML = `${esc(model)}：${m.calls} 次 · 输入 ${m.prompt_tokens} / 输出 ${m.completion_tokens} · 合计 ${m.prompt_tokens + m.completion_tokens}`;
        const clr = el("button", "btn small shrink", "清除");
        clr.onclick = async () => {
          if (!confirm(`清除模型「${model}」的用量统计？（将从总用量中扣减）`)) return;
          await api("/api/usage/clear", { method: "POST", body: { model } });
          refreshUsage();
        };
        row.append(txt, clr);
        body.appendChild(row);
      }
    }

    const clearAll = el("button", "btn small", "🗑️ 清除全部用量统计");
    clearAll.style.marginTop = "6px";
    clearAll.onclick = async () => {
      if (!confirm("清除全部用量统计？（含本次会话、历史总用量和所有单模型用量）")) return;
      await api("/api/usage/clear", { method: "POST", body: {} });
      refreshUsage();
    };
    body.appendChild(clearAll);
  } catch (e) { $("#usage-body").innerHTML = `<div class="caption">${esc(e.message)}</div>`; }
}

async function refreshProviders() {
  const { providers, active } = await api("/api/providers");
  const body = $("#provider-config-body");
  body.innerHTML = "";
  const sel = el("select");
  sel.innerHTML = `<option value="">-- 新增自定义配置 --</option>` +
    providers.map(p => `<option value="${esc(p.name)}" ${p.name === active.name ? "selected" : ""}>${esc(p.name)}</option>`).join("");
  sel.onchange = async () => {
    if (sel.value) {
      const sw = await api("/api/providers/active", { method: "POST", body: { name: sel.value } });
      alertMsg("success", `已切换到配置「${sel.value}」，正在自动测试连接…`);
      if (sw && sw.running_tasks > 0) {
        alertMsg("warn", `注意：有 ${sw.running_tasks} 个任务正在使用旧配置（${(sw.running_models || []).join("、")}）运行，`
          + `切换不影响它们；如需立即停止，请在生成遮罩中点「⏹ 取消生成」。刷新页面不会中断后台任务！`, 12000);
      }
      refreshUsage();
      // 切换配置后自动测试连接
      const p = providers.find(x => x.name === sel.value);
      if (p) {
        const r = await testProviderConn(p);
        alertMsg(r.ok ? "success" : "error", `${r.msg}（${r.latency}ms）`);
        if (r.ok) refreshProviders();  // 探测写回能力信息后刷新表单（解锁思考强度下拉）
      } else {
        renderConnStatus();
      }
    }
  };
  body.appendChild(sel);

  // 带说明文字的输入字段：label + hint + input
  const mkField = (labelText, hintText, placeholder) => {
    const wrap = el("div");
    wrap.style.marginTop = "8px";
    const lb = el("label", "field", labelText);
    lb.style.margin = "0";
    const input = el("input"); input.type = "text"; input.placeholder = placeholder;
    const hint = el("div", "field-hint", hintText);
    wrap.append(lb, input, hint);
    body.appendChild(wrap);
    return input;
  };
  const nameI = mkField("配置名称", "自定义名字，仅用于本地保存和区分多组配置（如：豆包-主用、DeepSeek-备用），与接口模型名无关", "如：豆包-主用");
  const keyI = mkField("API Key", "服务商后台获取的接口密钥，只保存在本地 user_config.json", "sk-...");
  const baseI = mkField("API Base URL", "接口地址（OpenAI 兼容格式），如火山方舟 https://ark.cn-beijing.volces.com/api/v3/chat/completions", "https://.../chat/completions");
  const modelI = mkField("接口模型名", "服务商要求填写的模型 ID（这才是发给接口的模型名），如 doubao-pro-32k、deepseek-chat", "如 doubao-pro-32k");
  const maxOutI = mkField("单次输出上限 max_output（可选）", "模型单次最大输出 token 数，请查服务商文档填写（如 65536 / 131072）。留空默认 65536。注意：推理模型的「思考」也占用此额度", "65536");
  maxOutI.inputMode = "numeric";
  // 关闭思考（仅部分服务商支持，如 DeepSeek/豆包；测试连接会探测支持情况）
  const tdWrap = el("div");
  tdWrap.style.marginTop = "8px";
  tdWrap.innerHTML = `<label class="caption" style="display:flex;align-items:center;gap:6px;cursor:pointer">
    <input type="checkbox" id="thinking-disabled"> 关闭思考模式（仅推理模型）</label>
    <div class="field-hint">勾选后请求会携带「关闭思考」参数（DeepSeek/豆包等支持；不支持的接口会在测试连接或生成时提示）。关闭后 temperature 调节才生效，生成更快更省 token；需要更强推理质量时请勿勾选。</div>`;
  const tdI = tdWrap.querySelector("#thinking-disabled");
  body.appendChild(tdWrap);
  // 思考强度（探测出推理模型后可选）
  const effortWrap = el("div");
  effortWrap.style.marginTop = "8px";
  effortWrap.innerHTML = `<label class="field" style="margin:0">思考强度（仅推理模型）</label>`;
  const effortSel = el("select");
  const effortHint = el("div", "field-hint", "需先「测试连接」探测模型能力；留「默认」则不向接口传该参数");
  effortWrap.append(effortSel, effortHint);
  body.appendChild(effortWrap);
  // 选中配置时回填
  const fill = () => {
    const p = providers.find(x => x.name === sel.value);
    if (p) {
      nameI.value = p.name; keyI.value = p.api_key || ""; baseI.value = p.api_base || ""; modelI.value = p.model || "";
      maxOutI.value = p.max_output || "";
      tdI.checked = !!p.thinking_disabled;
      const tdHint = tdWrap.querySelector(".field-hint");
      if (p.reasoning && p.thinking_disable === false) {
        // 探测已确认：发送关闭思考参数后仍输出思考 → 确定性表达（不写"可能"）
        tdHint.textContent = p.thinking_disabled
          ? "⚠️ 已确认该接口不支持关闭思考（测试探测：发送关闭思考参数后仍输出思考内容）。勾选不会生效，生成预算已自动放大，建议取消勾选。"
          : "⚠️ 该接口不支持关闭思考（测试探测已确认），勾选「关闭思考」也不会生效。";
      } else if (p.reasoning && p.thinking_disabled && p.thinking_disable !== true) {
        // 勾选了但能力未知（未探测/探测失败）→ 诚实告知未确认
        tdHint.textContent = "⚠️ 该接口的「关闭思考」能力尚未通过测试连接确认，勾选可能不生效。建议先点「测试连接」验证。";
      }
      const opts = ["", ...(p.reasoning_effort_options || [])];
      effortSel.innerHTML = opts.map(o => `<option value="${o}" ${o === (p.reasoning_effort || "") ? "selected" : ""}>${o || "默认（不传参）"}</option>`).join("");
      effortSel.disabled = !p.reasoning;
      effortWrap.querySelector("label").innerHTML =
        `思考强度（仅推理模型）${p.reasoning ? ' <span title="测试连接已探测为推理模型">🧠</span>' : ""}`;
    } else {
      effortSel.innerHTML = `<option value="">默认（不传参）</option>`;
      effortSel.disabled = true;
    }
  };
  sel.addEventListener("change", fill); fill();

  const row = el("div", "row"); row.style.marginTop = "8px";
  const saveBtn = el("button", "btn primary small", "💾 保存并启用");
  saveBtn.onclick = async () => {
    try {
      const body = { name: nameI.value, api_key: keyI.value, api_base: baseI.value, model: modelI.value,
                     max_output: +maxOutI.value || null, reasoning_effort: effortSel.value || null,
                     thinking_disabled: tdI.checked };
      await api("/api/providers", { method: "POST", body });
      alertMsg("success", "配置已保存并启用，正在自动测试连接…");
      refreshProviders(); refreshUsage();
      const r = await testProviderConn(body);
      alertMsg(r.ok ? "success" : "error", `${r.msg}（${r.latency}ms）`);
      refreshProviders();  // 测试探测会写回推理能力信息，刷新表单（思考强度下拉）
    } catch (e) { alertMsg("error", e.message); }
  };
  const testBtn = el("button", "btn small", "🔌 测试连接");
  testBtn.onclick = async () => {
    testBtn.disabled = true; testBtn.textContent = "测试中…";
    const r = await testProviderConn({ name: nameI.value, api_key: keyI.value, api_base: baseI.value, model: modelI.value, max_output: +maxOutI.value || null });
    if (r.msg) alertMsg(r.ok ? "success" : "error", `${r.msg}（${r.latency}ms）`);
    testBtn.disabled = false; testBtn.textContent = "🔌 测试连接";
    // 探测结果已写回同名配置（推理能力/思考强度档位），刷新表单以解锁下拉框
    if (r.ok) refreshProviders();
  };
  const delBtn = el("button", "btn small", "🗑️ 删除");
  delBtn.onclick = async () => {
    if (!sel.value || !confirm(`删除配置「${sel.value}」？`)) return;
    await api(`/api/providers/${encodeURIComponent(sel.value)}`, { method: "DELETE" });
    refreshProviders(); renderConnStatus();
  };  row.append(saveBtn, testBtn, delBtn);
  body.appendChild(row);

  // ---- 高级设置：每步 max_tokens 覆盖 ----
  const adv = el("details");
  adv.style.marginTop = "10px";
  adv.innerHTML = `<summary class="caption">⚙️ 高级设置：每步 max_tokens 覆盖（留空 = 用默认值）</summary>`;
  const advInner = el("div");
  advInner.style.marginTop = "6px";
  adv.appendChild(advInner);
  body.appendChild(adv);
  adv.addEventListener("toggle", async () => {
    if (!adv.open || advInner.dataset.loaded) return;
    try {
      const s = await api("/api/settings/max-tokens");
      const STEP_LABELS = { ...STEP_NAMES, ...(s.extra_steps || {}) };
      const allSteps = { ...s.defaults };
      for (const k of Object.keys(s.extra_steps || {})) allSteps[k] = null; // 内部计算步骤无固定默认
      const tbl = el("div");
      for (const [k, def] of Object.entries(allSteps)) {
        const r = el("div", "row");
        r.style.cssText = "align-items:center;gap:6px;margin-top:4px";
        const lb = el("label", "caption shrink", STEP_LABELS[k] || k);
        lb.style.minWidth = "110px";
        const inp = el("input");
        inp.type = "number"; inp.min = "100"; inp.step = "100";
        inp.style.width = "110px";
        inp.placeholder = def ? `默认 ${def}` : "自动计算";
        inp.value = (s.overrides || {})[k] || "";
        inp.dataset.step = k;
        r.append(lb, inp);
        tbl.appendChild(r);
      }
      const saveOv = el("button", "btn small", "💾 保存覆盖设置");
      saveOv.style.marginTop = "8px";
      saveOv.onclick = async () => {
        const overrides = {};
        tbl.querySelectorAll("input").forEach(i => { if (+i.value > 0) overrides[i.dataset.step] = +i.value; });
        await api("/api/settings/max-tokens", { method: "POST", body: { overrides } });
        alertMsg("success", "max_tokens 覆盖已保存（全局生效）");
      };
      advInner.append(tbl, saveOv);
      advInner.dataset.loaded = "1";
    } catch (e) { advInner.textContent = e.message; }
  });
}

async function renderConnStatus() {
  const wrap = $("#conn-status");
  const raw = localStorage.getItem("conn_status");
  let html = `<span style="color:var(--fg-dim)">⚪ 未测试连接</span>`;
  if (raw) {
    try {
      const r = JSON.parse(raw);
      if (r.testing) {
        html = `<span style="color:var(--yellow)">🟡 模型 ${esc(r.model || r.name || "")} 测试连接中…</span>`;
      } else {
        html = r.ok
          ? `<span style="color:var(--green)">🟢 ${esc(r.msg)}${r.latency ? `（${r.latency}ms）` : ""}</span>`
          : `<span style="color:var(--red)">🔴 ${esc(r.msg)}</span>`;
      }
    } catch (e) { /* ignore */ }
  }
  let activeHtml = "";
  try {
    const { active } = await api("/api/providers");
    if (active && active.name) {
      activeHtml = `<div class="caption">当前配置：<b>${esc(active.name)}</b>${active.model ? `<br>接口模型：<code>${esc(active.model)}</code>` : ""}</div>`;
    }
  } catch (e) { /* ignore */ }
  wrap.innerHTML = `<div class="caption">连接状态</div>${html}${activeHtml}`;
}

// 测试某个配置连通性：先置「测试连接中」状态，完成后更新结果
async function testProviderConn(p) {
  localStorage.setItem("conn_status", JSON.stringify({ testing: true, name: p.name, model: p.model }));
  renderConnStatus();
  try {
    const r = await api("/api/providers/test", { method: "POST", body: { name: p.name, api_key: p.api_key || "", api_base: p.api_base || "", model: p.model || "", max_output: +p.max_output || null } });
    localStorage.setItem("conn_status", JSON.stringify(r));
    renderConnStatus();
    return r;
  } catch (e) {
    localStorage.setItem("conn_status", JSON.stringify({ ok: false, msg: e.message, latency: 0 }));
    renderConnStatus();
    return { ok: false, msg: e.message, latency: 0 };
  }
}

// ---------- 侧边栏：小说管理 ----------
function renderCurrentNovelCard() {
  const wrap = $("#current-novel-card");
  if (!S.novelId) { wrap.innerHTML = `<div class="caption">尚未选择小说</div>`; return; }
  const name = S.novel?.name || S.novelId;
  wrap.innerHTML = `<h3>📖 ${esc(name)}</h3>`;
  const row = el("div", "row");
  const input = el("input"); input.type = "text"; input.placeholder = "输入新名称";
  const btn = el("button", "btn small shrink", "改名");
  btn.onclick = async () => {
    if (!input.value.trim()) return;
    await api(`/api/novels/${encodeURIComponent(S.novelId)}/rename`, { method: "POST", body: { name: input.value.trim() } });
    input.value = "";
    refreshNovel(); refreshNovelList();
  };
  row.append(input, btn);
  wrap.appendChild(row);
}

function renderNovelManager() {
  const body = $("#novel-manager-body");
  body.innerHTML = "";
  const row = el("div", "row");
  const input = el("input"); input.type = "text"; input.placeholder = "输入小说名称，点击创建";
  const btn = el("button", "btn primary small shrink", "➕ 创建");
  btn.onclick = async () => {
    if (!input.value.trim()) { alertMsg("error", "请输入小说名称"); return; }
    const dup = S.novels.find(n => n.name === input.value.trim());
    if (dup && !confirm(`已存在同名小说《${dup.name}》，仍要创建吗？`)) return;
    const r = await api("/api/novels", { method: "POST", body: { name: input.value.trim() } });
    input.value = "";
    S.novelId = r.id; localStorage.setItem("novel_id", r.id);
    await refreshNovelList(); refreshNovel();
  };
  row.append(input, btn);
  body.appendChild(row);

  for (const n of S.novels) {
    const item = el("div", `novel-item ${n.id === S.novelId ? "active" : ""}`);
    item.innerHTML = `<div>${n.id === S.novelId ? "📖 " : "📕 "}<b>${esc(n.name)}</b></div>
      <div class="meta">设定${n.type_counts.setting} · 人物${n.type_counts.character} · 大纲${n.type_counts.outline} · 章节${n.type_counts.chapter}</div>`;
    item.onclick = () => {
      S.novelId = n.id; localStorage.setItem("novel_id", n.id);
      refreshNovelList(); refreshNovel();
    };
    const ops = el("div", "ops");
    const del = el("button", "btn small", "🗑️ 删除");
    del.onclick = async (ev) => {
      ev.stopPropagation();
      if (!confirm(`确定删除《${n.name}》？此操作不可恢复！`)) return;
      await api(`/api/novels/${encodeURIComponent(n.id)}`, { method: "DELETE" });
      if (S.novelId === n.id) { S.novelId = ""; localStorage.removeItem("novel_id"); S.novel = null; }
      refreshNovelList(); refreshNovel();
    };
    ops.appendChild(del);
    item.appendChild(ops);
    body.appendChild(item);
  }
  if (S.novels.length > 1) {
    const delAll = el("button", "btn small", "🗑️ 删除全部小说");
    delAll.style.marginTop = "8px";
    delAll.onclick = async () => {
      if (!confirm(`确定删除全部 ${S.novels.length} 本小说？不可恢复！`)) return;
      if (!confirm("再次确认：真的要删除所有小说吗？")) return;
      await api("/api/novels", { method: "DELETE" });
      S.novelId = ""; localStorage.removeItem("novel_id"); S.novel = null;
      refreshNovelList(); refreshNovel();
    };
    body.appendChild(delAll);
  }
}

// ---------- 顶部进度 ----------
function renderProgress() {
  const wrap = $("#progress-bar-wrap");
  if (!S.novel) { wrap.innerHTML = ""; return; }
  const done = [S.novel.world_setting, S.novel.characters, S.novel.outline,
    Object.keys(S.novel.chapters || {}).length ? "y" : ""].filter(Boolean).length;
  const words = Object.values(S.novel.chapters || {}).reduce((a, c) => a + (c.content || "").length, 0);
  wrap.innerHTML = `创作进度 ${done}/4 步 · 总字数 ${words}
    <div class="progress-track"><div class="progress-fill" style="width:${done / 4 * 100}%"></div></div>`;
}

// ---------- Tabs ----------
function renderTabs() {
  const nav = $("#tabs");
  nav.innerHTML = "";
  TABS.forEach(([label], i) => {
    const b = el("button", i === S.activeTab ? "active" : "", label);
    b.onclick = () => { S.activeTab = i; localStorage.setItem("active_tab", i); renderTabContent(); renderTabs(); };
    nav.appendChild(b);
  });
}

function requireNovel() {
  if (!S.novel) {
    $("#tab-content").innerHTML = `<div class="msg info">请先在左侧「小说管理」中创建或选择一本小说。</div>`;
    return false;
  }
  return true;
}

function extra(key, dflt = "") { return (S.novel?.extra || {})[key] ?? dflt; }

function saveSection(type, title, content) {
  syncNovelSection(type, title, content);
  return api(`/api/novels/${encodeURIComponent(S.novelId)}/section`, { method: "PUT", body: { type, title, content } });
}
function delSection(type, title) {
  return api(`/api/novels/${encodeURIComponent(S.novelId)}/section?type=${encodeURIComponent(type)}&title=${encodeURIComponent(title)}`, { method: "DELETE" });
}
function saveExtra(key, value) {
  return api(`/api/novels/${encodeURIComponent(S.novelId)}/extra/${encodeURIComponent(key)}`, { method: "PUT", body: { value } });
}
function delExtra(key) {
  return api(`/api/novels/${encodeURIComponent(S.novelId)}/extra/${encodeURIComponent(key)}`, { method: "DELETE" });
}

/* 保存后同步内存缓存：避免切 tab 重渲染（纯读 S.novel）读到旧数据。
   在 PUT 发出前同步更新（乐观），保证 flush 后立即重渲染也是新内容。 */
function syncNovelSection(type, title, content) {
  if (!S.novel) return;
  if (type === "setting" && title === "world_setting") {
    S.novel.world_setting = content;
  } else if (type === "character") {
    S.novel.characters = content;
  } else if (type === "outline" && title === "full_outline") {
    S.novel.outline = content;
  } else if (type === "chapter") {
    const m = title.match(/^chapter_(\d+)$/);
    if (m && S.novel.chapters?.[m[1]]) {
      const ch = S.novel.chapters[m[1]];
      const m2 = content.match(/^第\d+章\s*(.*)$/);
      if (m2) ch.title = m2[1].trim();
      ch.content = content.replace(/^第\d+章[^\n]*\n?/, "");
    }
  }
}

/* 待保存防抖 flush 注册表（textarea → flush 函数）：
   重渲染/重新拉取前先把未落盘的编辑写出去，避免防抖窗口内重渲染丢弃输入。 */
const pendingSaves = new Map();
async function flushPendingSaves() {
  const flushes = [...pendingSaves.values()];
  pendingSaves.clear();
  await Promise.allSettled(flushes.map((f) => f() || Promise.resolve()));
}

/* 通用生成块：prompt 输入 + 按钮 + 参数 */
function genBlock({ label, placeholder, promptValue = "", btnText, step, extraFields = "", collectParams, disabled = false }) {
  const wrap = el("div", "box");
  wrap.innerHTML = `<label class="field">${esc(label)}</label>
    <textarea rows="3" placeholder="${esc(placeholder)}">${esc(promptValue)}</textarea>
    ${extraFields}
    <div style="margin-top:10px"><button class="btn primary" ${disabled ? "disabled" : ""}>${esc(btnText)}</button></div>`;
  const btn = wrap.querySelector("button");
  btn.onclick = () => {
    const params = collectParams(wrap);
    if (params === null) return;
    runGeneration(step, params);
  };
  return wrap;
}

/* 可编辑内容视图：显示 + 编辑自动保存 + 清除 + 原始对比 */
/* 大纲文本切分：卷级部分（「## 逐章概要」标记之前）与逐章概要段（含标记本身）。
   逐章概要在「大纲扩展操作」区独立编辑，主编辑区只显示卷级部分。 */
const OUTLINE_SUMMARY_MARKERS = ["## 逐章概要", "## 逐章大纲"];
function splitOutlineSummary(outline) {
  let idx = -1;
  for (const m of OUTLINE_SUMMARY_MARKERS) {
    const i = outline.indexOf(m);
    if (i >= 0 && (idx < 0 || i < idx)) idx = i;
  }
  if (idx < 0) return { base: outline, summaries: "" };
  return { base: outline.slice(0, idx).replace(/(?:\n---)+\s*$/, "").trimEnd(), summaries: outline.slice(idx) };
}
function mergeOutlineSummary(base, summaries) {
  const b = base.replace(/(?:\n---)+\s*$/, "").trimEnd();
  if (!summaries.trim()) return b;
  return b + `\n\n---\n\n${summaries.trimStart()}`;
}

function editableContent({ title, content, type, sectionTitle, originalKey, promptKey, onCleared, onSave, collapsible = false, defaultOpen = false }) {
  const wrap = collapsible ? collapsibleBox(esc(title), { open: defaultOpen }) : el("div", "box");
  const ta = el("textarea"); ta.rows = 14; ta.value = content;
  const status = el("div", "caption", "编辑后自动保存");
  let timer = null;
  const saver = onSave || ((v) => saveSection(type, sectionTitle, v));
  const saveNow = async () => {
    await saver(ta.value);
    status.textContent = "✅ 已自动保存 " + new Date().toLocaleTimeString();
  };
  // 重渲染前 flush：取消防抖立即落盘（saveSection 已同步内存，重渲染读到的是新内容）
  const flush = () => {
    if (!timer) return null;
    clearTimeout(timer);
    timer = null;
    pendingSaves.delete(ta);
    return saveNow().catch((e) => { status.textContent = `保存失败：${e.message}`; });
  };
  ta.oninput = () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      timer = null;
      pendingSaves.delete(ta);
      try { await saveNow(); } catch (e) { status.textContent = `保存失败：${e.message}`; }
    }, 800);
    pendingSaves.set(ta, flush);
  };
  const ops = el("div", "row");
  const clearBtn = el("button", "btn small shrink", "🗑️ 清除");
  clearBtn.onclick = async () => {
    if (!confirm(`确定清除「${title}」？`)) return;
    await delSection(type, sectionTitle);
    if (originalKey) await delExtra(originalKey);
    if (promptKey) await delExtra(promptKey);
    refreshNovel(true);
    if (onCleared) onCleared();
  };
  ops.append(clearBtn);
  wrap.append(ta, status, ops);

  const original = originalKey ? extra(originalKey) : "";
  if (original && original !== content) {
    const det = el("details");
    det.innerHTML = `<summary class="caption">🔍 查看原始 AI 输出（与当前编辑版本不同）</summary><div class="content-view">${esc(original)}</div>`;
    wrap.appendChild(det);
  }
  const promptText = promptKey ? extra(promptKey) : "";
  if (promptText) {
    const det = el("details");
    det.innerHTML = `<summary class="caption">📝 生成时使用的需求描述</summary><div class="content-view">${esc(promptText)}</div>`;
    wrap.appendChild(det);
  }
  return wrap;
}

// ---------- 各 Tab 渲染 ----------

function tabWorld(root) {
  root.append(genBlock({
    label: "描述你想要的世界观（时代背景、力量体系、社会环境等）",
    placeholder: "例如：修仙世界，宗门林立，弱肉强食……",
    promptValue: extra("world_setting_prompt"),
    btnText: S.novel.world_setting ? "🔄 重新生成世界观" : "🚀 生成世界观",
    step: "world_setting",
    collectParams: (w) => {
      const p = w.querySelector("textarea").value.trim();
      if (!p) { alertMsg("error", "请输入世界观描述"); return null; }
      return { prompt: p };
    },
  }));
  if (S.novel.world_setting) {
    root.append(editableContent({
      title: "世界观设定", content: S.novel.world_setting,
      type: "setting", sectionTitle: "world_setting",
      originalKey: "world_setting_original", promptKey: "world_setting_prompt",
    }));
    root.insertAdjacentHTML("beforeend", `<div class="caption">💡 世界观按 #/## 小节自动分档注入正文：开篇/早期只给「时代/地理/规则」等稳定背景，中期加「势力格局」，后期才全量。想控制每档内容，请用小节标题标注（如「## 4. 势力格局」「## 5. 情感脉络」）。</div>`);
  }
}

function tabCharacters(root) {
  const ef = `<div class="row" style="margin-top:8px">
    <div><label class="field">主角人数</label><input type="number" id="num-main" min="1" max="10" value="${esc(extra("characters_num_main", "2"))}"></div>
    <div><label class="field">配角人数</label><input type="number" id="num-support" min="0" max="20" value="${esc(extra("characters_num_support", "5"))}"></div>
  </div>`;
  if (!S.novel.world_setting) {
    root.insertAdjacentHTML("beforeend", `<div class="msg warn">⚠️ 建议先生成世界观设定，再生成人物。</div>`);
  }
  root.append(genBlock({
    label: "描述人物要求（主角性格、背景、关系等）",
    placeholder: "例如：主角是冷静理智的年轻修士……",
    promptValue: extra("characters_prompt"),
    btnText: S.novel.characters ? "🔄 重新生成人物" : "🚀 生成人物设定",
    step: "characters", extraFields: ef,
    collectParams: (w) => {
      const p = w.querySelector("textarea").value.trim();
      if (!p) { alertMsg("error", "请输入人物设定要求"); return null; }
      return { prompt: p, num_main: +w.querySelector("#num-main").value, num_support: +w.querySelector("#num-support").value };
    },
  }));
  // 角色卡编辑器（结构化模式唯一视图；旧版自由文本小说会在其中提示迁移）
  renderCharacterCards(root);
}

/* TODO 2.4：角色卡编辑器（structured 模式）/ AI 迁移入口（freetext 模式） */
async function renderCharacterCards(root) {
  const box = el("div", "box");
  box.innerHTML = `<h4>🗂️ 角色卡</h4><div class="caption">加载中…</div>`;
  root.append(box);
  let data;
  try {
    data = await api(`/api/novels/${encodeURIComponent(S.novelId)}/character_cards`);
  } catch (e) {
    box.innerHTML = `<h4>🗂️ 角色卡</h4><div class="msg error">${esc(e.message)}</div>`;
    return;
  }
  const { cards, mode, has_freetext } = data;
  box.innerHTML = `<h4>🗂️ 角色卡（${mode === "structured" ? `共 ${cards.length} 张` : "暂未创建角色卡"}）</h4>
    <div class="caption">点击角色块查看/编辑详情。各环节读取规则：<br>
      · 大纲：注入全部角色卡（不设上限）<br>
      · 卷逐章概要：按本卷章节区间过滤，只注入本卷登场角色<br>
      · 章节正文 / 章节评审：按登场/退场章过滤，只注入本章在场角色；开篇/早期只给精简卡（名字/身份/性格）<br>
      · 「别名/代号」字段（如 林晚→夜莺）：用于实体时间锁——未登场角色的名字/代号在正文上下文中会被自动遮蔽，登场后才恢复，防止提前剧透</div>`;

  if (mode !== "structured") {
    // 旧版自由文本小说：一次性的迁移入口（card-only 模式下不提供自由文本编辑）
    box.innerHTML += `<div class="msg info">检测到旧版自由文本人物设定。建议先由 AI 一次性整理为角色卡（解析可能丢失细节，请核对预览后再确认）。</div>`;
    if (has_freetext) {
      const migBtn = el("button", "btn primary", "🔄 AI 迁移为角色卡");
      migBtn.style.marginTop = "8px";
      migBtn.onclick = () => {
        if (!confirm("AI 解析可能丢失细节，迁移前会展示预览供核对。继续？")) return;
        runGeneration("migrate_cards", {}, {
          onDone: (r) => {
            if (!r.preview) { alertMsg("error", "迁移解析失败，请重试或先检查人物设定"); return; }
            renderMigrationPreview(box, r.preview);
          },
        });
      };
      box.append(migBtn);
    }
    return;
  }

  // 多宫格 + 点开详情（card-only 结构化模式唯一视图）
  const grid = el("div", "card-grid");
  const detail = el("div", "card-detail");
  let selected = -1;

  const newCard = () => ({ name: "", role: "support", identity: "", personality: "",
    relationships: "", appearance_chapter: 1, exit_chapter: null, notes: "" });

  const fieldRow = (label, inputEl) => {
    const w = el("div");
    const lb = el("label", "field", label);
    w.append(lb, inputEl);
    return w;
  };

  const roleLabel = (r) => (r === "main" ? "主角" : "配角");

  const renderGrid = () => {
    grid.innerHTML = "";
    cards.forEach((c, i) => {
      const cell = el("div", "card-cell" + (i === selected ? " selected" : ""));
      const role = c.role === "main" ? "main" : "support";
      cell.innerHTML = `<div class="card-cell-name">${esc(c.name || "（未命名）")}</div>
        <span class="card-badge ${role}">${roleLabel(c.role)}</span>
        <div class="card-cell-sub">登场·第${c.appearance_chapter || 1}章${c.exit_chapter ? ` → 第${c.exit_chapter}章退场` : ""}</div>
        <div class="card-cell-preview">${esc((c.identity || c.personality || "点击编辑详情…").slice(0, 40))}</div>`;
      cell.onclick = () => select(i);
      grid.append(cell);
    });
    const addCell = el("div", "card-cell card-empty");
    addCell.innerHTML = `<div style="text-align:center;opacity:.7">➕<br>新增角色</div>`;
    addCell.onclick = () => { cards.push(newCard()); select(cards.length - 1); };
    grid.append(addCell);
  };

  const renderDetail = (i) => {
    detail.innerHTML = "";
    if (i < 0 || i >= cards.length) return;
    const c = cards[i];
    const head = el("div", "row");
    head.innerHTML = `<b class="shrink" style="align-self:center">✏️ 编辑 #${i + 1}</b>`;
    const delBtn = el("button", "btn small shrink", "🗑️ 删除本角色");
    delBtn.onclick = () => {
      if (!confirm(`删除角色卡「${c.name || "#" + (i + 1)}」？`)) return;
      cards.splice(i, 1);
      selected = -1;
      renderGrid();
      renderDetail(-1);
    };
    head.append(delBtn);
    detail.append(head);

    const nameI = el("input"); nameI.type = "text"; nameI.value = c.name || ""; nameI.placeholder = "角色姓名（必填）";
    nameI.oninput = () => { c.name = nameI.value; const cell = grid.children[i]; if (cell) cell.querySelector(".card-cell-name").textContent = c.name || "（未命名）"; };
    const roleSel = el("select");
    roleSel.innerHTML = `<option value="main" ${c.role === "main" ? "selected" : ""}>主角</option>
      <option value="support" ${c.role !== "main" ? "selected" : ""}>配角</option>`;
    roleSel.onchange = () => { c.role = roleSel.value; renderGrid(); renderDetail(i); };
    const r1 = el("div", "row");
    const aliasI = el("input"); aliasI.type = "text"; aliasI.value = c.alias || ""; aliasI.placeholder = "如：夜莺（实体时间锁用）";
    aliasI.oninput = () => { c.alias = aliasI.value; };
    r1.append(fieldRow("姓名", nameI), fieldRow("别名/代号", aliasI), fieldRow("类型", roleSel));
    detail.append(r1);

    const idI = el("input"); idI.type = "text"; idI.value = c.identity || ""; idI.placeholder = "如：青云宗外门弟子";
    idI.oninput = () => { c.identity = idI.value; };
    const persI = el("input"); persI.type = "text"; persI.value = c.personality || ""; persI.placeholder = "如：冷静理智、外冷内热";
    persI.oninput = () => { c.personality = persI.value; };
    const r2 = el("div", "row");
    r2.append(fieldRow("身份", idI), fieldRow("性格", persI));
    detail.append(r2);

    const relI = el("input"); relI.type = "text"; relI.value = c.relationships || ""; relI.placeholder = "如：与张三为师徒，与李四为敌";
    relI.oninput = () => { c.relationships = relI.value; };
    const appI = el("input"); appI.type = "number"; appI.min = "1"; appI.value = c.appearance_chapter || 1;
    appI.oninput = () => { c.appearance_chapter = +appI.value || 1; };
    const exitI = el("input"); exitI.type = "number"; exitI.min = "1"; exitI.placeholder = "留空=不退场";
    if (c.exit_chapter) exitI.value = c.exit_chapter;
    exitI.oninput = () => { c.exit_chapter = exitI.value ? +exitI.value : null; };
    const r3 = el("div", "row");
    r3.append(fieldRow("人物关系", relI), fieldRow("登场章节", appI), fieldRow("退场章节", exitI));
    detail.append(r3);

    const notesI = el("input"); notesI.type = "text"; notesI.value = c.notes || ""; notesI.placeholder = "其他备注（可选）";
    notesI.oninput = () => { c.notes = notesI.value; };
    detail.append(fieldRow("备注", notesI));
  };

  const select = (i) => { selected = i; renderGrid(); renderDetail(i); };
  select(0);

  box.append(grid, detail);

  const ops = el("div", "row");
  ops.style.marginTop = "10px";
  const saveBtn = el("button", "btn primary small shrink", "💾 保存角色卡");
  saveBtn.onclick = async () => {
    const clean = cards.filter(c => (c.name || "").trim());
    if (clean.length !== cards.length && !confirm("存在未填写姓名的角色卡，将被忽略。继续保存？")) return;
    try {
      await api(`/api/novels/${encodeURIComponent(S.novelId)}/character_cards`, { method: "PUT", body: { cards: clean } });
      alertMsg("success", `已保存 ${clean.length} 张角色卡`);
      // TODO 4.1 联动：保存/新增主角后检查其登场章节是否在大纲中有安排
      for (const c of clean.filter(x => x.role === "main")) {
        try {
          const chk = await api(`/api/novels/${encodeURIComponent(S.novelId)}/characters/check_appearance`,
            { method: "POST", body: { name: c.name, chapter: c.appearance_chapter || 1 } });
          if (!chk.mentioned) {
            alertMsg("warn", `⚠️ 主角「${c.name}」：大纲第${c.appearance_chapter || 1}章附近未安排该角色登场，可到大纲 tab 使用局部改写补充`, 10000);
          }
        } catch (e) { /* ignore */ }
      }
      refreshNovel(true);
    } catch (e) { alertMsg("error", e.message); }
  };
  ops.append(saveBtn);
  box.append(ops);
}

/* TODO 2.2：AI 迁移预览——确认后才 PUT 入库 */
function renderMigrationPreview(box, preview) {
  const old = box.querySelector("#migrate-preview");
  if (old) old.remove();
  const pv = el("div", "box");
  pv.id = "migrate-preview";
  pv.innerHTML = `<h4>🔍 迁移预览（共 ${(preview.cards || []).length} 张卡，请核对）</h4>
    <div class="content-view preview-scroll">${esc(preview.rendered || "")}</div>`;
  const row = el("div", "row");
  row.style.marginTop = "8px";
  const okBtn = el("button", "btn primary small shrink", "✅ 确认入库");
  okBtn.onclick = async () => {
    try {
      await api(`/api/novels/${encodeURIComponent(S.novelId)}/character_cards`, { method: "PUT", body: { cards: preview.cards } });
      alertMsg("success", "角色卡已入库");
      refreshNovel(true);
    } catch (e) { alertMsg("error", e.message); }
  };
  const cancelBtn = el("button", "btn small shrink", "取消");
  cancelBtn.onclick = () => pv.remove();
  row.append(okBtn, cancelBtn);
  pv.append(row);
  box.append(pv);
}

function tabOutline(root) {
  if (!S.novel.characters) {
    root.insertAdjacentHTML("beforeend", `<div class="msg warn">⚠️ 建议先生成人物设定，再生成大纲。</div>`);
  }
  const ef = `<div class="row" style="margin-top:8px">
    <div><label class="field">总章节数（可填范围如 30-50，取上限）</label><input type="text" id="total-chapters" value="${esc(extra("outline_total_chapters", "50"))}"></div>
    <div><label class="field">每章目标字数</label><input type="number" id="words-per-chapter" min="500" max="10000" step="100" value="${esc(extra("outline_words_per_chapter", "2000"))}"></div>
  </div>`;
  root.append(genBlock({
    label: "描述大纲要求（故事主线、节奏、结局走向等）",
    placeholder: "例如：主角从底层崛起，经历三次重大转折……",
    promptValue: extra("outline_prompt"),
    btnText: S.novel.outline ? "🔄 重新生成大纲" : "🚀 生成小说大纲",
    step: "outline", extraFields: ef,
    collectParams: (w) => {
      const p = w.querySelector("textarea").value.trim();
      if (!p) { alertMsg("error", "请输入大纲要求"); return null; }
      const tcRaw = w.querySelector("#total-chapters").value.trim();
      const m = tcRaw.match(/(\d+)\s*[-~—]\s*(\d+)/);
      const total = m ? parseInt(m[2]) : parseInt(tcRaw) || 50;
      return { prompt: p, total_chapters: total, words_per_chapter: +w.querySelector("#words-per-chapter").value || 2000 };
    },
  }));
  if (S.novel.outline) {
    const { base, summaries } = splitOutlineSummary(S.novel.outline);
    root.append(editableContent({
      title: "小说大纲", content: base,
      type: "outline", sectionTitle: "full_outline",
      originalKey: "outline_original", promptKey: "outline_prompt",
      collapsible: true,
      onSave: async (content) => {
        const cur = splitOutlineSummary(S.novel.outline || "");
        const full = mergeOutlineSummary(content, cur.summaries);
        const r = await saveSection("outline", "full_outline", full);
        S.novel.outline = full;
        return r;
      },
    }));
    root.insertAdjacentHTML("beforeend", `<div class="caption">💡 此处仅编辑卷级大纲；逐章概要在下方「大纲扩展操作」区独立编辑。</div>`);
  }
  // TODO 3.1 / 3.2 / 3.3 / 4.1：大纲扩展操作区
  renderOutlineExtra(root);
}

/* TODO 3.1/3.3/4.1：扩展大纲、卷细纲、插入卷标题、局部改写大纲 */
function renderOutlineExtra(root) {
  const box = el("div", "box");
  box.innerHTML = `<h4>🧩 大纲扩展操作</h4>`;

  // TODO 3.1：扩展大纲（末尾追加，原文逐字保留）
  const extRow = el("div", "row");
  extRow.innerHTML = `<label class="field shrink" style="align-self:center">📈 扩展大纲</label>
    <div><label class="field">新增章数</label><input type="number" id="ext-count" min="1" max="200" value="20" style="width:90px"></div>`;
  const extBtn = el("button", "btn small shrink", "🚀 在末尾追加");
  extBtn.style.alignSelf = "flex-end";
  extBtn.onclick = () => {
    const n = +extRow.querySelector("#ext-count").value;
    if (!n || n <= 0) { alertMsg("error", "请输入有效的新增章数"); return; }
    if (!confirm("将在现有大纲末尾追加，原有内容逐字保留。继续？")) return;
    runGeneration("extend_outline", { additional_chapters: n }, { onDone: () => refreshNovel(true) });
  };
  extRow.append(extBtn);
  box.append(extRow);

  // TODO 3.2：逐章概要手动提前生成（章节生成遇到无概要的卷也会自动生成）
  const vp = extra("volume_plan", null);
  if (Array.isArray(vp) && vp.length) {
    const volWrap = el("div");
    volWrap.innerHTML = `<label class="field" style="margin-top:10px">📚 逐章概要</label>
      <div class="caption">每卷各章的一句话概要。章节生成遇到无概要的卷时会自动生成，此处可提前手动生成。</div>`;
    for (const v of vp) {
      const row = el("div", "row");
      const done = !!(v.chapters_done || extra(`volume_chapters_${v.index}`));
      row.innerHTML = `<span class="caption shrink" style="align-self:center">${esc(v.name || `第${v.index}卷`)}（第${v.start}-${v.end}章）· ${done ? "✅ 已生成概要" : "⏳ 待生成"}</span>`;
      if (!done) {
        const b = el("button", "btn small shrink", "生成该卷概要");
        b.onclick = () => runGeneration("volume_chapters", { volume_index: v.index }, { onDone: () => refreshNovel(true) });
        row.append(b);
      } else {
        // 已生成概要的卷：允许重新生成（替换旧细纲，写入时按卷切分不再混入后续卷内容）
        const rb = el("button", "btn small shrink", "🔄 重新生成概要");
        rb.style.marginLeft = "6px";
        rb.onclick = () => {
          if (!confirm(`将重新生成「${v.name || `第${v.index}卷`}」的逐章概要并替换旧内容。继续？`)) return;
          runGeneration("volume_chapters", { volume_index: v.index, force: true }, { onDone: () => refreshNovel(true) });
        };
        row.append(rb);
      }
      volWrap.append(row);
    }
    box.append(volWrap);
  }

  // TODO 3.3：插入卷标题（追加到卷级部分末尾、逐章概要之前，不写 editableContent 内部）
  const vtBtn = el("button", "btn small", "🏷️ 插入卷标题");
  vtBtn.style.marginTop = "10px";
  vtBtn.onclick = async () => {
    const name = prompt("输入卷名（如：风起云涌）：");
    if (!name || !name.trim()) return;
    const outline = S.novel.outline || "";
    let maxV = 0;
    for (const m of outline.matchAll(/### 第(\d+)卷/g)) maxV = Math.max(maxV, +m[1]);
    const { base, summaries } = splitOutlineSummary(outline);
    const base2 = base.trimEnd() + `\n\n### 第${maxV + 1}卷 ${name.trim()}\n`;
    const text = mergeOutlineSummary(base2, summaries);
    await saveSection("outline", "full_outline", text);
    alertMsg("success", `已在卷级大纲末尾插入「### 第${maxV + 1}卷 ${name.trim()}」`);
    refreshNovel(true);
  };
  box.append(vtBtn);

  // TODO 4.1：局部改写指定章节范围的大纲条目，其余逐字保留
  const rwWrap = el("div");
  rwWrap.innerHTML = `<label class="field" style="margin-top:10px">✂️ 局部改写大纲</label>
    <div class="row">
      <div><label class="field">起始章</label><input type="number" id="rw-start" min="1" value="1"></div>
      <div><label class="field">结束章</label><input type="number" id="rw-end" min="1" value="1"></div>
    </div>
    <textarea rows="3" id="rw-instruction" placeholder="改写要求，如：在第5章附近安排新角色「叶青」登场…"></textarea>
    <div style="margin-top:6px"><button class="btn primary small" id="rw-btn">🚀 局部改写</button></div>`;
  rwWrap.querySelector("#rw-btn").onclick = () => {
    const start = +rwWrap.querySelector("#rw-start").value;
    const end = +rwWrap.querySelector("#rw-end").value;
    const instruction = rwWrap.querySelector("#rw-instruction").value.trim();
    if (!instruction || !start || end < start) { alertMsg("error", "请填写改写要求，且章节范围有效"); return; }
    if (!confirm(`将改写第 ${start}-${end} 章的大纲条目，其余内容逐字保留。继续？`)) return;
    runGeneration("rewrite_outline", { start, end, instruction }, { onDone: () => refreshNovel(true) });
  };
  box.append(rwWrap);

  // TODO 3.2b：逐章概要独立编辑（数据仍存于大纲「## 逐章概要」之后，卷级部分不动）
  if (S.novel.outline) {
    const sumWrap = collapsibleBox("📝 编辑逐章概要");
    const sumHint = el("div", "caption",
      "独立编辑大纲中的逐章概要段（「## 逐章概要」之后全部内容），卷级大纲不受影响；保存后与「小说大纲」编辑区同步。逐章概要生成时会按角色卡标注的登场章安排角色出场。");
    const sumTa = el("textarea"); sumTa.rows = 10;
    sumTa.style.width = "100%";
    const sumStatus = el("div", "caption", "加载中…");
    sumWrap.append(sumHint, sumTa, sumStatus);
    let sumTimer = null;
    const saveSum = async () => {
      const r = await api(`/api/novels/${encodeURIComponent(S.novelId)}/chapter_summaries`, { method: "PUT", body: { content: sumTa.value } });
      S.novel.outline = r.outline || S.novel.outline;
      sumStatus.textContent = "✅ 已自动保存 " + new Date().toLocaleTimeString();
    };
    // 重渲染前 flush：乐观合并进 S.novel.outline，保证重渲染（大纲主编辑区）读到新概要
    const sumFlush = () => {
      if (!sumTimer) return null;
      clearTimeout(sumTimer);
      sumTimer = null;
      pendingSaves.delete(sumTa);
      S.novel.outline = mergeOutlineSummary(splitOutlineSummary(S.novel.outline || "").base, sumTa.value);
      return saveSum().catch((e) => { sumStatus.textContent = `保存失败：${e.message}`; });
    };
    sumTa.oninput = () => {
      clearTimeout(sumTimer);
      sumTimer = setTimeout(async () => {
        sumTimer = null;
        pendingSaves.delete(sumTa);
        try { await saveSum(); } catch (e) { sumStatus.textContent = `保存失败：${e.message}`; }
      }, 800);
      pendingSaves.set(sumTa, sumFlush);
    };
    api(`/api/novels/${encodeURIComponent(S.novelId)}/chapter_summaries`)
      .then((r) => { sumTa.value = r.summaries || ""; sumStatus.textContent = "编辑后自动保存"; })
      .catch((e) => { sumStatus.textContent = `加载失败：${e.message}`; });
    box.append(sumWrap);
  }

  root.append(box);
}

// ---- 章节 Tab（最复杂） ----
const chUI = { page: 0, pageSize: 10, deleteMode: false, toDelete: new Set(), activeKey: "", addMode: "generate", adderOpen: undefined };
// 编辑章节触发账本失效提示的节流（同章 60s 内只弹一次，避免防抖保存连续弹）
const lastLedgerWarn = {};
// 场景节拍未保存草稿（按章号暂存，重渲染后恢复）
const beatsDrafts = {};

function tabChapter(root) {
  if (!S.novel.outline) {
    root.insertAdjacentHTML("beforeend", `<div class="msg warn">⚠️ 建议先生成大纲，再生成章节。</div>`);
  }
  renderChapterManager(root);
  renderChapterAdder(root);
  renderChapterEditor(root);
  renderImpactScan(root);
}

/* 新增章节区：AI 生成 / 空白章节 / 导入章节 三种方式平级切换 */
function renderChapterAdder(root) {
  // 默认展开；用户手动收起后状态持久化（chUI.adderOpen），切换模式重渲染不再折叠
  const box = collapsibleBox("➕ 新增章节", { open: chUI.adderOpen !== false });
  box.addEventListener("toggle", () => { chUI.adderOpen = box.open; });
  const tabsRow = el("div", "row");
  const modes = [["generate", "✍️ AI 生成"], ["blank", "➕ 空白章节"], ["import", "📥 导入章节"]];
  for (const [m, label] of modes) {
    const b = el("button", "btn small shrink", label);
    if (chUI.addMode === m) b.style.borderColor = "var(--accent)";
    b.onclick = () => { chUI.addMode = m; renderTabContent(); };
    tabsRow.append(b);
  }
  box.append(tabsRow);
  const content = el("div");
  content.style.marginTop = "10px";
  if (chUI.addMode === "blank") renderBlankChapterArea(content);
  else if (chUI.addMode === "import") content.append(renderImportArea());
  else renderChapterGenerator(content, true);
  box.append(content);
  root.append(box);
}

function renderChapterManager(root) {
  const chapters = S.novel.chapters || {};
  const keys = Object.keys(chapters).sort((a, b) => +a - +b);
  const box = el("div", "box");
  box.innerHTML = `<h4>📚 章节管理（共 ${keys.length} 章）</h4>`;

  const opsRow = el("div", "row");
  const modeBtn = el("button", "btn small shrink", chUI.deleteMode ? "退出批量删除" : "🗑️ 批量删除");
  modeBtn.onclick = () => { chUI.deleteMode = !chUI.deleteMode; chUI.toDelete.clear(); renderTabContent(); };
  opsRow.append(modeBtn);
  if (chUI.deleteMode && chUI.toDelete.size) {
    // 批量删除：明确列出具体章节号，而不只是数量
    const nums = [...chUI.toDelete].sort((a, b) => +a - +b);
    const doDel = el("button", "btn primary small shrink", `确认删除（第${nums.join("、")}章）`);
    doDel.onclick = async () => {
      if (!confirm(`确定删除以下章节？不可恢复！\n第${nums.join("、")}章（共 ${nums.length} 章）`)) return;
      for (const k of chUI.toDelete) await delSection("chapter", `chapter_${k}`);
      chUI.deleteMode = false; chUI.toDelete.clear();
      refreshNovel(true);
    };
    opsRow.append(doDel);
  }
  const sizeSel = el("select");
  sizeSel.className = "shrink"; sizeSel.style.width = "90px";
  [10, 15, 20, 50].forEach(n => sizeSel.innerHTML += `<option ${n === chUI.pageSize ? "selected" : ""}>${n}</option>`);
  sizeSel.onchange = () => { chUI.pageSize = +sizeSel.value; chUI.page = 0; renderTabContent(); };
  opsRow.append(sizeSel);
  box.append(opsRow);
  if (!keys.length) { root.append(box); return; }

  const pages = Math.max(1, Math.ceil(keys.length / chUI.pageSize));
  chUI.page = Math.min(chUI.page, pages - 1);
  const pageKeys = keys.slice(chUI.page * chUI.pageSize, (chUI.page + 1) * chUI.pageSize);
  const volPlan = extra("volume_plan", []) || [];
  const grid = el("div", "chapter-grid");
  for (const k of pageKeys) {
    const c = chapters[k];
    const words = (c.content || "").length;
    const colorCls = words >= 1500 ? "c-green" : words >= 500 ? "c-orange" : "c-red";
    const card = el("div", `chapter-card ${colorCls} ${k === chUI.activeKey ? "active" : ""} ${chUI.deleteMode ? "selecting" : ""} ${chUI.toDelete.has(k) ? "selected" : ""}`);
    // TODO 1.3：空白章（无正文）显示"待写"徽标，提示手写/填充意图
    const vol = volPlan.find(v => +k >= v.start && +k <= v.end);
    const volLabel = vol ? `第${vol.index}卷 · ` : "";
    card.innerHTML = `<div class="t">第${k}章 ${esc(c.title)}</div><div class="w">${volLabel}${words ? words + " 字" : "待写"}</div>`;
    card.onclick = () => {
      if (chUI.deleteMode) {
        chUI.toDelete.has(k) ? chUI.toDelete.delete(k) : chUI.toDelete.add(k);
        renderTabContent();
      } else {
        chUI.activeKey = chUI.activeKey === k ? "" : k; renderTabContent();
        if (chUI.activeKey === k) setTimeout(() => $("#chapter-editor")?.scrollIntoView({ behavior: "smooth" }), 50);
      }
    };
    grid.append(card);
  }
  box.append(grid);
  if (pages > 1) {
    const pg = el("div", "row");
    const prev = el("button", "btn small shrink", "◀ 上一页");
    prev.disabled = chUI.page === 0;
    prev.onclick = () => { chUI.page--; renderTabContent(); };
    const next = el("button", "btn small shrink", "下一页 ▶");
    next.disabled = chUI.page >= pages - 1;
    next.onclick = () => { chUI.page++; renderTabContent(); };
    pg.append(prev, el("span", "caption", `第 ${chUI.page + 1}/${pages} 页`), next);
    box.append(pg);
  }
  root.append(box);
}

/* TODO 1.2：导入外部章节区（粘贴文本或选择 .txt/.md 文件）——内嵌于"新增章节"区 */
function renderImportArea() {
  const chapters = S.novel.chapters || {};
  const wrap = el("div");
  wrap.innerHTML = `<div class="row">
      <div><label class="field">章节号</label><input type="number" id="imp-num" min="1" value="1"></div>
      <div><label class="field">标题（留空自动取内容首行或"第N章"）</label><input type="text" id="imp-title" placeholder="章节标题"></div>
    </div>
    <textarea rows="8" id="imp-content" placeholder="粘贴章节正文，或点击下方选择 .txt/.md 文件"></textarea>
    <div style="margin-top:6px"><input type="file" id="imp-file" accept=".txt,.md"></div>
    <div style="margin-top:8px"><button class="btn primary small" id="imp-btn">📥 导入</button></div>`;
  const numI = wrap.querySelector("#imp-num");
  const titleI = wrap.querySelector("#imp-title");
  const contentTa = wrap.querySelector("#imp-content");
  // 默认章节号取当前最大章号+1
  const keys = Object.keys(chapters).sort((a, b) => +a - +b);
  numI.value = keys.length ? +keys[keys.length - 1] + 1 : 1;

  wrap.querySelector("#imp-file").onchange = (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {
      contentTa.value = String(reader.result || "");
      // 自动填标题为文件名（去扩展名）
      if (!titleI.value.trim()) titleI.value = f.name.replace(/\.[^.]+$/, "");
    };
    reader.readAsText(f);
    e.target.value = "";
  };

  wrap.querySelector("#imp-btn").onclick = async () => {
    const chapter_num = +numI.value;
    const content = contentTa.value.trim();
    let title = titleI.value.trim();
    if (!chapter_num || !content) { alertMsg("error", "请提供有效的章节号与正文内容"); return; }
    if (!title) {
      // 留空自动取内容首行
      const firstLine = content.split("\n").map(s => s.trim()).filter(Boolean)[0] || "";
      title = firstLine.length && firstLine.length <= 30 ? firstLine : `第${chapter_num}章`;
    }
    const existing = chapters[String(chapter_num)];
    if (existing && (existing.content || "").trim()
        && !confirm(`第${chapter_num}章已有正文（${(existing.content || "").length} 字），导入将覆盖。确定？`)) return;
    try {
      const r = await api(`/api/novels/${encodeURIComponent(S.novelId)}/chapters/import`,
        { method: "POST", body: { chapter_num, title, content } });
      alertMsg("success", `✅ 已导入第${r.chapter_num}章「${r.title}」（${r.length} 字）`);
      if (r.ledger_stale) alertMsg("warn", "⚠️ 台账已标记待重建（可在下方长篇记忆面板重建）", 10000);
      refreshNovel(true);
    } catch (e) { alertMsg("error", e.message); }
  };
  return wrap;
}

/* TODO 1.3：新建空白章节（手写入口；标题可从大纲选择）——内嵌于"新增章节"区 */
function renderBlankChapterArea(container) {
  const chapters = S.novel.chapters || {};
  const keys = Object.keys(chapters).sort((a, b) => +a - +b);
  const wrap = el("div");
  wrap.innerHTML = `<div class="caption">创建无正文的章节占位，供手写；批量生成默认跳过空白章（尊重手写意图）。</div>
    <div class="row">
      <div><label class="field">章节号</label><input type="number" id="blank-num" min="1" value="${keys.length ? +keys[keys.length - 1] + 1 : 1}"></div>
      <div><label class="field">标题</label><input type="text" id="blank-title" placeholder="留空自动为「第N章」"></div>
      <button class="btn small shrink" id="blank-from-outline" style="align-self:flex-end">📋 从大纲选</button>
    </div>
    <div id="blank-title-sel"></div>
    <div style="margin-top:8px"><button class="btn primary small" id="blank-create">➕ 创建</button></div>`;
  wrap.querySelector("#blank-from-outline").onclick = async () => {
    try {
      const { titles } = await api(`/api/novels/${encodeURIComponent(S.novelId)}/outline_titles`);
      const sel = el("select");
      sel.innerHTML = `<option value="">-- 选择大纲标题 --</option>` +
        Object.keys(titles).sort((a, b) => +a - +b)
          .map(k => `<option value="${k}">第${k}章 ${esc(titles[k])}</option>`).join("");
      sel.onchange = () => {
        if (!sel.value) return;
        wrap.querySelector("#blank-num").value = sel.value;
        wrap.querySelector("#blank-title").value = titles[sel.value];
      };
      const holder = wrap.querySelector("#blank-title-sel");
      holder.innerHTML = ""; holder.append(sel);
    } catch (e) { alertMsg("error", e.message); }
  };
  wrap.querySelector("#blank-create").onclick = async () => {
    const chapter_num = +wrap.querySelector("#blank-num").value;
    const title = wrap.querySelector("#blank-title").value.trim();
    if (!chapter_num) { alertMsg("error", "请提供有效的章节号"); return; }
    try {
      const r = await api(`/api/novels/${encodeURIComponent(S.novelId)}/chapters/blank`,
        { method: "POST", body: { chapter_num, title } });
      alertMsg("success", `✅ 已创建空白章节：第${chapter_num}章「${r.title || title || "第" + chapter_num + "章"}」`);
      chUI.activeKey = String(chapter_num);   // 直接渲染编辑器供手写
      refreshNovel(true);
    } catch (e) { alertMsg("error", e.message); }
  };
  container.append(wrap);
}

function renderChapterGenerator(root, bare = false) {
  const box = bare ? el("div") : el("div", "box");
  if (!bare) box.innerHTML = `<h4>✍️ 生成章节</h4>`;
  const chapters = S.novel.chapters || {};
  const keys = Object.keys(chapters).sort((a, b) => +a - +b);

  const row1 = el("div", "row");
  // 章节号：可选已有章节或新章节
  const selWrap = el("div"); selWrap.innerHTML = `<label class="field">选择已有章节（或留空新建）</label>`;
  const sel = el("select");
  sel.innerHTML = `<option value="">-- 新建章节 --</option>` +
    keys.map(k => `<option value="${k}">第${k}章 ${esc(chapters[k].title)}</option>`).join("");
  selWrap.append(sel);
  const numWrap = el("div");
  numWrap.innerHTML = `<label class="field">章节号</label><input type="number" id="ch-num" min="1" value="${keys.length ? +keys[keys.length - 1] + 1 : 1}">`;
  const titleWrap = el("div");
  titleWrap.innerHTML = `<label class="field">章节标题</label><input type="text" id="ch-title" placeholder="留空则由 AI 拟定（优先取大纲）">`;
  const wordsWrap = el("div");
  wordsWrap.innerHTML = `<label class="field">目标字数</label><input type="number" id="ch-words" min="500" max="10000" step="100" placeholder="留空按大纲字数">`;
  row1.append(selWrap, numWrap, titleWrap, wordsWrap);
  box.append(row1);

  // 已有章节标题三选一
  const titleSrcWrap = el("div", "row hidden");
  titleSrcWrap.innerHTML = `<label class="field shrink" style="align-self:center">标题来源：</label>`;
  let titleSrc = "keep";
  [["keep", "保持原标题"], ["outline", "用大纲标题"], ["manual", "手动输入"]].forEach(([v, t]) => {
    const b = el("button", "btn small shrink", t);
    b.onclick = async () => {
      titleSrc = v;
      titleSrcWrap.querySelectorAll("button").forEach(x => x.style.borderColor = "");
      b.style.borderColor = "var(--accent)";
      if (v === "outline") {
        try {
          const { titles } = await api(`/api/novels/${encodeURIComponent(S.novelId)}/outline_titles`);
          const t2 = titles[sel.value];
          if (t2) box.querySelector("#ch-title").value = t2;
          else alertMsg("info", "大纲中未找到该章标题");
        } catch (e) { alertMsg("error", e.message); }
      }
    };
    titleSrcWrap.append(b);
  });
  box.append(titleSrcWrap);

  sel.onchange = () => {
    if (sel.value) {
      const c = chapters[sel.value];
      box.querySelector("#ch-num").value = sel.value;
      box.querySelector("#ch-title").value = c.title;
      titleSrcWrap.classList.remove("hidden");
    } else {
      titleSrcWrap.classList.add("hidden");
    }
  };

  // 场景节拍
  const beatsBox = el("div");
  beatsBox.innerHTML = `<label class="field">场景节拍（可选，提供时按场景逐段生成，质量更稳）</label>
    <div class="caption">未保存时自动预填大纲逐章概要；保存后独立存储，大纲更新时会提示可重新预填。生成时系统会自动校验节拍是否点名了尚未登场的角色，越界会自动带问题定位重生成；也可用「🔍 校验节拍」手动复查。</div>
    <div class="caption" style="opacity:.75">🔍 校验原理：纯程序比对（零 AI 成本、不调用模型）——把每个场景与「角色卡+登场章节」注册表逐词比对，发现尚未登场角色即标记越界，并列出场景原文与问题点供重生成参考。</div>`;
  const beatsTa = el("textarea"); beatsTa.rows = 5;
  beatsTa.placeholder = "可留空；点击「生成场景节拍」让 AI 规划 3-6 个场景";
  // 大纲概要更新提示条（默认隐藏）
  const beatsNotice = el("div", "msg warn hidden");
  beatsNotice.style.cssText = "display:flex;align-items:center;gap:8px;margin-top:4px";
  const beatsNoticeTxt = el("span", "", "📄 大纲该章概要已更新，与已保存节拍不一致");
  beatsNoticeTxt.style.flex = "1";
  const beatsRefill = el("button", "btn small shrink", "↻ 重新预填");
  const beatsDismiss = el("button", "btn small shrink", "忽略");
  beatsNotice.append(beatsNoticeTxt, beatsRefill, beatsDismiss);
  const beatsOps = el("div", "row");
  const beatsBtn = el("button", "btn small shrink", "🧩 生成场景节拍");
  beatsBtn.onclick = () => {
    const num = +box.querySelector("#ch-num").value;
    const title = box.querySelector("#ch-title").value.trim();
    runGeneration("chapter_beats", { chapter_num: num, chapter_title: title, target_words: +box.querySelector("#ch-words").value || 0 }, {
      onDone: (r) => { if (r.beats) { beatsTa.value = r.beats; beatsDrafts[num] = r.beats; } },
    });
  };
  const beatsSave = el("button", "btn small shrink", "💾 保存节拍");
  const getOutlineTitle = async (num) => {
    if (!outlineTitlesCache) {
      const { titles } = await api(`/api/novels/${encodeURIComponent(S.novelId)}/outline_titles`);
      outlineTitlesCache = titles || {};
    }
    return outlineTitlesCache[String(num)] || "";
  };
  beatsSave.onclick = async () => {
    const num = +box.querySelector("#ch-num").value;
    await saveExtra(`chapter_beats_${num}`, beatsTa.value);
    // 记录保存时的大纲概要基准，用于日后检测大纲是否更新
    let src = "";
    try { src = await getOutlineTitle(num); } catch (e) { /* ignore */ }
    await saveExtra(`chapter_beats_src_${num}`, src);
    delete beatsDrafts[num];
    beatsNotice.classList.add("hidden");
    alertMsg("success", "场景节拍已保存");
  };
  // 节拍校验（实体时间锁）：检查各场景是否点名了尚未登场的角色/代号
  const beatsCheck = el("button", "btn small shrink", "🔍 校验节拍");
  beatsCheck.onclick = () => {
    const num = +box.querySelector("#ch-num").value;
    const text = beatsTa.value.trim();
    if (!text) { alertMsg("warn", "请先生成或填写节拍内容"); return; }
    runGeneration("validate_beats", { chapter_num: num, beats: text }, {
      onDone: (r) => {
        if (r.ok) alertMsg("success", "✅ 节拍校验通过：所有场景均未点名未登场角色");
        else alertMsg("error", `节拍越界：\n${(r.issues || []).slice(0, 5).join("\n")}`, 12000);
      },
    });
  };
  beatsOps.append(beatsBtn, beatsCheck, beatsSave);
  beatsBox.append(beatsTa, beatsNotice, beatsOps);
  box.append(beatsBox);
  // 加载节拍：已保存 > 未保存草稿 > 大纲逐章概要预填
  let outlineTitlesCache = null;
  const loadBeats = async () => {
    const num = +box.querySelector("#ch-num").value;
    beatsNotice.classList.add("hidden");
    const saved = extra(`chapter_beats_${num}`, "");
    if (saved) {
      beatsTa.value = saved;
      // 弱双向：已保存节拍的大纲基准与当前概要不一致时提示可重新预填
      const src = extra(`chapter_beats_src_${num}`, null);
      if (src !== null) {
        try {
          const cur = await getOutlineTitle(num);
          if (cur && cur !== src) beatsNotice.classList.remove("hidden");
        } catch (e) { /* ignore */ }
      }
      return;
    }
    if (beatsDrafts[num] !== undefined) { beatsTa.value = beatsDrafts[num]; return; }
    try { beatsTa.value = await getOutlineTitle(num); } catch (e) { /* ignore */ }
  };
  beatsRefill.onclick = async () => {
    const num = +box.querySelector("#ch-num").value;
    try { beatsTa.value = await getOutlineTitle(num); } catch (e) { /* ignore */ }
    beatsNotice.classList.add("hidden");
  };
  beatsDismiss.onclick = () => beatsNotice.classList.add("hidden");
  beatsTa.addEventListener("input", () => {
    const num = +box.querySelector("#ch-num").value;
    if (!extra(`chapter_beats_${num}`, "")) beatsDrafts[num] = beatsTa.value;  // 只暂存未保存的章
  });
  box.querySelector("#ch-num").addEventListener("change", () => loadBeatsGuarded());
  sel.addEventListener("change", () => loadBeatsGuarded());
  // 节拍异步加载期间禁用生成按钮，避免用户以空 beats 提交导致断点匹配失败（引用在按钮创建后注入）
  let genBtnRef = null;
  const loadBeatsGuarded = () => {
    if (genBtnRef) genBtnRef.disabled = true;
    Promise.resolve(loadBeats()).finally(() => { if (genBtnRef) genBtnRef.disabled = false; });
  };

  // 黄金开篇
  const goldenRow = el("div", "row");
  goldenRow.innerHTML = `<label class="caption shrink" style="align-self:center"><input type="checkbox" id="use-golden"> 🏆 黄金开篇模式（第1-3章推荐：生成两个版本+AI评审择优，约4次API调用）</label>`;
  box.append(goldenRow);

  const genRow = el("div", "row");
  const genBtn = el("button", "btn primary", "🚀 生成本章");
  genBtn.onclick = () => {
    const num = +box.querySelector("#ch-num").value;
    const title = box.querySelector("#ch-title").value.trim();
    const params = {
      chapter_num: num, chapter_title: title,
      target_words: +box.querySelector("#ch-words").value || 0,
      beats: beatsTa.value.trim(),
    };
    runGeneration(box.querySelector("#use-golden").checked ? "golden_chapter" : "chapter", params, {
      onDone: (r) => { if (r.generated_title) box.querySelector("#ch-title").value = r.generated_title; },
    });
  };
  genRow.append(genBtn);
  box.append(genRow);
  genBtnRef = genBtn;
  loadBeatsGuarded();  // 首次加载节拍（替代原先的裸 loadBeats() 调用）
  // 断点提示：本章有未完成的按场景生成进度时显示
  const partialHint = el("div", "msg warn hidden");
  partialHint.style.marginTop = "6px";
  const partialDetail = el("details", "partial-detail hidden");
  box.append(partialHint, partialDetail);
  const refreshPartialHint = async () => {
    const num = +box.querySelector("#ch-num").value;
    partialHint.classList.add("hidden");
    partialDetail.classList.add("hidden");
    partialDetail.innerHTML = "";
    try {
      const { partials } = await api(`/api/novels/${encodeURIComponent(S.novelId)}/chapter-partials`);
      const p = (partials || []).find(x => x.chapter_num === num);
      if (p) {
        partialHint.textContent = `⏸️ 本章有未完成进度（已生成 ${p.done_scenes}${p.total_scenes ? `/${p.total_scenes}` : ""} 个场景），点击「生成本章」时将询问是否从断点续写`;
        partialHint.classList.remove("hidden");

        // 断点正文已随小说 extra 数据加载，直接展示已完成场景，避免“进度存在但看不见”
        const saved = extra(`chapter_partial_${num}`, null);
        const parts = saved?.parts || [];
        if (parts.length) {
          const summary = el("summary", "", `📄 查看已完成进度（${parts.length} 个场景，共 ${parts.join("").length} 字）`);
          const list = el("div", "partial-scene-list");
          parts.forEach((part, i) => {
            const scene = el("details", "partial-scene");
            const sceneSummary = el("summary", "", `场景 ${i + 1} · ${part.length} 字`);
            const content = el("div", "content-view preview-scroll", part);
            scene.append(sceneSummary, content);
            list.appendChild(scene);
          });
          partialDetail.append(summary, list);
          partialDetail.classList.remove("hidden");
        }
      }
    } catch (e) { /* ignore */ }
  };
  box.querySelector("#ch-num").addEventListener("change", refreshPartialHint);
  sel.addEventListener("change", refreshPartialHint);
  refreshPartialHint();

  // 批量生成
  const batch = el("details");
  batch.innerHTML = `<summary class="caption">📦 批量连续生成</summary>`;
  const bInner = el("div");
  bInner.innerHTML = `<div class="row">
    <div><label class="field">起始章节</label><input type="number" id="batch-start" min="1" value="1"></div>
    <div><label class="field">生成数量（≤20）</label><input type="number" id="batch-count" min="1" max="20" value="3"></div>
    <div><label class="field">目标字数</label><input type="number" id="batch-words" min="500" max="10000" step="100" placeholder="留空按大纲字数"></div>
  </div>
  <label class="caption"><input type="checkbox" id="batch-beats"> 每章自动生成场景节拍（更稳但多一次API调用）</label>
  <label class="caption"><input type="checkbox" id="batch-fill-blank"> 填充空白章（默认跳过空白章，尊重手写意图）</label>
  <div class="caption">已有章节会自动跳过；每章约2-6次API调用</div>
  <button class="btn primary" style="margin-top:8px">🚀 开始批量生成</button>`;
  bInner.querySelector("button").onclick = () => {
    runGeneration("batch_chapters", {
      start: +bInner.querySelector("#batch-start").value,
      count: Math.min(20, +bInner.querySelector("#batch-count").value),
      target_words: +bInner.querySelector("#batch-words").value || 0,
      auto_beats: bInner.querySelector("#batch-beats").checked,
      fill_blank: bInner.querySelector("#batch-fill-blank").checked,  // TODO 1.3：勾选才填充空白章
    }, { onDone: (r) => { if (r.summary) alertMsg("info", `批量生成完成：${r.summary}`, 15000); } });
  };
  batch.append(bInner);
  box.append(batch);
  root.append(box);
}

function renderMemorySidebar() {
  const root = $("#memory-panel-body");
  root.innerHTML = "";
  if (!S.novel) {
    root.innerHTML = `<div class="caption">请先在「小说管理」中创建或选择一本小说。</div>`;
    return;
  }
  const ledger = extra("state_ledger");
  const summaryFull = extra("rolling_summary_full") || extra("rolling_summary");
  const summaryRecent = extra("rolling_summary_recent");
  const ms = S.memoryStatus;
  const det = el("details", "box");
  det.open = true;
  det.innerHTML = `<summary><b>🧠 剧情账本（AI 自动记账）</b></summary>`;
  det.querySelector("summary").appendChild(helpBtn(
    "「剧情账本」是 AI 在每章写完后自动记的账：角色现在在哪、什么状态（位置/伤势/关系/实力）、发生过什么大事、埋了什么伏笔还没收。它和两份剧情摘要（全书梗概 + 近期摘要）一起，在写下一章时喂给 AI，保证长篇小说前后不矛盾。所有记录都存在本地文件里，你可以随时查看和修正。"));

  // ---- 状态行（人话） ----
  const deltas = (ms && ms.delta_chapters) || [];
  const fsw = (ms && ms.foreshadowing) || { total: 0, recovered: 0, overdue: 0 };
  const health = el("div", "caption");
  health.style.margin = "4px 0";
  let htext = [];
  const upto = (ms && ms.covered_upto) || (deltas.length ? deltas[deltas.length - 1] : 0);
  if (upto) htext.push(`账本已记到第 ${upto} 章`);
  else if (ms && ms.has_ledger) htext.push("账本有内容但尚无按章记录");
  if (ms && ms.has_full_summary) htext.push("全书梗概 ✓");
  if (ms && ms.has_summary) htext.push("近期摘要 ✓");
  if (fsw.total) htext.push(`待回收伏笔 ${fsw.total - fsw.recovered} · 已回收 ${fsw.recovered}`);
  if (fsw.overdue) htext.push(`⚠️ 逾期 ${fsw.overdue} 条`);
  if (ms && ms.manual_fixes) htext.push("含人工修改");
  health.textContent = htext.join(" · ") || "账本还是空的：生成章节后 AI 会自动开始记账";
  det.append(health);
  // 有正文但缺账页 → 无条件醒目提示（不再依赖 ledger_stale 标志）
  const missing = (ms && ms.missing_chapters) || [];
  if (ms && missing.length) {
    const warn = el("div", "msg warn");
    warn.textContent = `⚠️ 检测到第 ${missing[0]}~${missing[missing.length - 1]} 章有正文但账本为空/过期（章节被编辑或生成失败）。生成下一章前会自动补齐，也可以点下面的「同步账本」立即补齐（约 ${missing.length} 次调用）。`;
    det.append(warn);
  }

  // ---- 摘要展示（双通道，各带 ?） ----
  if (summaryFull) {
    const d1 = el("details");
    d1.innerHTML = `<summary class="caption">📖 全书剧情梗概</summary><div class="content-view">${esc(summaryFull)}</div>`;
    d1.querySelector("summary").appendChild(helpBtn(
      "AI 对整本书主线的压缩版回顾（≤300字），重点保留早期设定和主角目标，防止写到后面忘了开头。每生成一章后自动更新，一般不需要手动操作。"));
    det.append(d1);
  }
  if (summaryRecent) {
    const d2 = el("details");
    d2.innerHTML = `<summary class="caption">📖 近期剧情摘要</summary><div class="content-view">${esc(summaryRecent)}</div>`;
    d2.querySelector("summary").appendChild(helpBtn(
      "AI 对最近约 10 章剧情的详细回顾（≤500字），保留事件细节与状态变化，让写下一章时能接上最近的剧情。每生成一章后自动更新。"));
    det.append(d2);
  }

  // ---- 角色状态账本（可编辑，写入人工修正层） ----
  if (ledger && typeof ledger === "object") {
    const chars = Array.isArray(ledger.characters) ? ledger.characters : [];
    if (chars.length) {
      const chBox = el("div");
      const chTitle = el("h4");
      chTitle.innerHTML = "👥 角色状态账本";
      chTitle.appendChild(helpBtn(
        "AI 记录的每个角色的当前状态（位置/伤势/关系/实力等），按最后活跃章节排序。觉得哪条记错了，点「编辑」直接改——你改的内容写进「人工修正层」，之后无论 AI 怎么重建账本都不会覆盖你的修改。"));
      chBox.appendChild(chTitle);
      for (const c of chars) {
        const row = el("div", "row");
        const upd = c.updated_chapter ? `（第${c.updated_chapter}章活跃）` : "";
        row.innerHTML = `<span class="caption shrink" style="align-self:center;min-width:90px">${esc(c.name)}${upd}</span>`;
        const st = el("span", "caption", esc(c.status || ""));
        st.style.flex = "1";
        const editBtn = el("button", "btn small shrink", "✏️ 编辑");
        editBtn.onclick = async () => {
          const v = prompt(`编辑「${c.name}」的当前状态：`, c.status || "");
          if (v === null) return;
          try {
            await api(`/api/novels/${encodeURIComponent(S.novelId)}/memory/fix`, {
              method: "POST", body: { type: "character", key: c.name, patch: { status: v.trim() } },
            });
            alertMsg("success", `已修正「${c.name}」状态`);
            refreshNovel(true);
          } catch (e) { alertMsg("error", `修正失败：${e.message}`); }
        };
        row.append(st, editBtn);
        chBox.append(row);
      }
      det.append(chBox);
    }

    // ---- 剧情大事记（只读） ----
    const tl = Array.isArray(ledger.timeline) ? ledger.timeline.slice(-12).reverse() : [];
    if (tl.length) {
      const tlBox = el("div");
      const tlTitle = el("h4");
      tlTitle.innerHTML = "🕐 剧情大事记（最近 12 条）";
      tlTitle.appendChild(helpBtn(
        "AI 给每章提炼的一句话核心事件，按章号去重排列。只读展示，方便你快速回顾剧情走到哪了。"));
      tlBox.appendChild(tlTitle);
      for (const t of tl) {
        const row = el("div", "caption");
        row.textContent = `第${t.chapter ?? "?"}章：${t.event || ""}`;
        tlBox.append(row);
      }
      det.append(tlBox);
    }

    // ---- 伏笔看板 ----
    const fs = Array.isArray(ledger.foreshadowing) ? ledger.foreshadowing : [];
    if (fs.length) {
      const now = deltas.length ? deltas[deltas.length - 1] : 0;
      const pending = fs.filter((f) => f.status !== "已回收");
      const recovered = fs.filter((f) => f.status === "已回收");
      const overdue = pending.filter((f) => f.target_chapter && f.target_chapter < now);
      const sortKey = (f) => {
        const t = f.target_chapter || 0;
        if (t && t < now) return 0;
        if (t && t - now <= 5) return 1;
        return 2;
      };
      pending.sort((a, b) => sortKey(a) - sortKey(b));
      const fsBox = el("div");
      const fsTitle = el("h4");
      fsTitle.innerHTML = `🎣 伏笔看板（待回收 ${pending.length} · 已回收 ${recovered.length}${overdue.length ? ` · 逾期 ${overdue.length}` : ""}）`;
      fsTitle.appendChild(helpBtn(
        "「伏笔」指先埋下、后面才兑现的线索。看板按紧急程度排序：目标章已过的「逾期」→ 5 章内的「临近」→ 远期。写作时 AI 会优先提醒待回收的伏笔。AI 有时会漏报「已回收」：当剧情里伏笔已经兑现，点「标记已回收」手动告诉系统——你的标记永久有效，不会被 AI 覆盖。"));
      fsBox.appendChild(fsTitle);
      const mkRow = (f, markBtn) => {
        const row = el("div", "row");
        const label = el("span", "caption", `第${f.planted_chapter ?? "?"}章埋设${f.target_chapter ? ` → 目标第${f.target_chapter}章` : ""}：${esc(f.item)}`);
        label.style.flex = "1";
        row.append(label);
        if (markBtn) {
          const b = el("button", "btn small shrink", "✓ 标记已回收");
          b.onclick = async () => {
            try {
              await api(`/api/novels/${encodeURIComponent(S.novelId)}/memory/fix`, {
                method: "POST", body: { type: "foreshadowing", key: f.item, patch: { status: "已回收" } },
              });
              alertMsg("success", `已标记「${f.item}」回收`);
              refreshNovel(true);
            } catch (e) { alertMsg("error", `标记失败：${e.message}`); }
          };
          row.append(b);
        }
        return row;
      };
      const pBox = el("div");
      pBox.innerHTML = `<span class="caption" style="font-weight:bold">待回收</span>`;
      for (const f of pending) pBox.append(mkRow(f, true));
      const rBox = el("div");
      rBox.innerHTML = `<span class="caption" style="font-weight:bold">已回收</span>`;
      for (const f of recovered) rBox.append(mkRow(f, false));
      fsBox.append(pBox, rBox);
      det.append(fsBox);
    }
  }

  // ---- 操作区：同步账本 / 清空账本（两按钮，各带 ?） ----
  const ops = el("div");
  ops.style.marginTop = "8px";
  const opsRow = el("div", "row");
  const syncBtn = el("button", "btn small", "🔄 同步账本");
  syncBtn.appendChild(helpBtn(
    "把账本和正文对齐。账本由 AI 每章写完后自动更新，不用你管；但当某章被重写/编辑/导入后，基于旧版本记的账就不可信了，系统会标记「过期」。点「同步账本」让 AI 重新读取这些章的最新正文、把账补上。\n\n· 没有过期章节时：点击直接完成，不调用 AI（零成本）\n· 有过期章节时：先弹窗告诉你需要重读哪几章、约几次调用，确认后才执行"));
  syncBtn.onclick = async () => {
    const missingNow = (S.memoryStatus && S.memoryStatus.missing_chapters) || [];
    if (!missingNow.length) {
      try {
        await api(`/api/novels/${encodeURIComponent(S.novelId)}/memory/rebuild`, { method: "POST", body: {} });
        alertMsg("success", "账本与正文一致，已同步（未调用 AI）");
        refreshNovel(true);
      } catch (e) { alertMsg("error", `同步失败：${e.message}`); }
      return;
    }
    const choice = await memorySyncDialog(missingNow);
    if (!choice) return;
    runGeneration("memory_rebuild", { regen: true, all: choice.all }, { onDone: () => refreshNovel(true) });
  };
  const clearBtn = el("button", "btn small", "🗑 清空账本");
  clearBtn.appendChild(helpBtn(
    "把 AI 记的所有账（角色状态/大事记/伏笔/摘要）连同你在面板上的手动修改全部删除，小说正文不受影响。删除后 AI 会从下一章开始重新积累账本，但旧伏笔、旧状态不会再被提醒——连载中请谨慎。此操作不可恢复。"));
  clearBtn.onclick = async () => {
    if (!confirm("将删除 AI 记的所有账（角色状态/大事记/伏笔/摘要）以及你做过的手动修改。\n小说正文不受影响；删除后 AI 会从下一章开始重新积累，但旧伏笔、旧状态不会再被提醒。\n\n此操作不可恢复，确定清空？")) return;
    if (!confirm("再次确认：确定彻底清空账本？")) return;
    try {
      await api(`/api/novels/${encodeURIComponent(S.novelId)}/memory/clear`, { method: "POST", body: { deep: true } });
      alertMsg("success", "账本已清空");
      refreshNovel(true);
    } catch (e) { alertMsg("error", `清空失败：${e.message}`); }
  };
  opsRow.append(syncBtn, clearBtn);
  ops.append(opsRow);
  det.append(ops);
  root.append(det);
}

// 「同步账本」确认弹窗：返回 {all: boolean}（all=true 表示从第1章全量重写）或 null（取消）
function memorySyncDialog(missing) {
  return new Promise((resolve) => {
    const ov = el("div", "task-confirm-overlay");
    const card = el("div", "task-confirm-card");
    const first = missing[0], last = missing[missing.length - 1];
    const msg = el("div", "task-confirm-msg");
    msg.innerHTML = `第 <b>${first}~${last}</b> 章的账本已过期（这些章节被改写过，旧账不可信）。<br>将重新读取这些章的最新正文、让 AI 重写账本，共 <b>${missing.length}</b> 次 API 调用（有 token 成本）。<br><span class="caption">「全量重写」会连第 1 章起所有章节的账本一起重写（调用次数更多），一般只在怀疑早期账本也记错时使用。</span>`;
    const row = el("div", "row");
    row.style.marginTop = "14px";
    const mk = (label, value, primary) => {
      const b = el("button", primary ? "btn primary small" : "btn small", label);
      b.onclick = () => { ov.remove(); resolve(value); };
      row.appendChild(b);
    };
    mk("只重算过期章", { all: false }, true);
    mk("全量重写（从第1章）", { all: true });
    mk("取消", null);
    card.append(msg, row);
    ov.appendChild(card);
    document.body.appendChild(ov);
  });
}

function renderChapterEditor(root) {
  const chapters = S.novel.chapters || {};
  const key = chUI.activeKey;
  if (!key || !chapters[key]) return;
  const c = chapters[key];
  const box = collapsibleBox(`📖 第${key}章 ${esc(c.title)}（${(c.content || "").length} 字）`);
  box.id = "chapter-editor";
  const titleCap = el("div", "caption", "章节标题");
  const titleInput = el("input");
  titleInput.type = "text";
  titleInput.value = c.title || "";
  titleInput.placeholder = "留空则无标题";
  const ta = el("textarea"); ta.rows = 20; ta.value = c.content;
  const status = el("div", "caption", "编辑后自动保存");
  let timer = null;
  const saveNow = async () => {
    const title = titleInput.value.trim();
    const r = await saveSection("chapter", `chapter_${key}`, `第${key}章 ${title}\n${ta.value}`);
    status.textContent = "✅ 已自动保存 " + new Date().toLocaleTimeString();
    // 账本失效衔接：只提示不自动补账（全部手动），同章 60s 节流
    if (r && r.ledger_invalidated) {
      const now = Date.now();
      if ((lastLedgerWarn[key] || 0) + 60000 < now) {
        lastLedgerWarn[key] = now;
        // alertMsg("warn",
        //   `✏️ 已编辑第${key}章，AI 账本中该章及之后 ${r.affected_chapters || 1} 章已作废（旧账基于旧正文，不可信）。`
        //   + `生成下一章前会自动补账；也可到侧边栏「🧠 剧情账本」点「同步账本」立即补（约 ${r.affected_chapters || 1} 次调用）`, 12000);
      }
    }
  };
  // 重渲染前 flush：取消防抖立即落盘（saveSection 已同步内存，重渲染读到的是新内容）
  const flush = () => {
    if (!timer) return null;
    clearTimeout(timer);
    timer = null;
    pendingSaves.delete(ta);
    pendingSaves.delete(titleInput);
    return saveNow().catch((e) => { status.textContent = `保存失败：${e.message}`; });
  };
  const scheduleSave = () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      timer = null;
      pendingSaves.delete(ta);
      pendingSaves.delete(titleInput);
      try { await saveNow(); } catch (e) { status.textContent = `保存失败：${e.message}`; }
    }, 800);
    pendingSaves.set(ta, flush);
    pendingSaves.set(titleInput, flush);
  };
  ta.oninput = scheduleSave;
  titleInput.oninput = scheduleSave;
  const ops = el("div", "row");
  // TODO 4.2 第3步：融入新设定重写本章（人工确认后整章重写）
  const rewriteBtn = el("button", "btn small shrink", "🔁 融入新设定重写");
  rewriteBtn.onclick = () => {
    const instruction = prompt("输入要融入的新设定/变更说明（如：新角色「叶青」已于第3章登场）：");
    if (!instruction || !instruction.trim()) return;
    if (!confirm(`将按新设定重写第${key}章并覆盖原内容，确定？`)) return;
    runGeneration("chapter", {
      chapter_num: +key, chapter_title: titleInput.value.trim() || c.title,
      target_words: 2000, extra_instruction: instruction.trim(),
    }, { onDone: () => refreshNovel(true) });
  };
  const delBtn = el("button", "btn small shrink", "🗑️ 删除本章");
  delBtn.onclick = async () => {
    if (!confirm(`确定删除第${key}章？不可恢复！`)) return;
    await delSection("chapter", `chapter_${key}`);
    chUI.activeKey = "";
    refreshNovel(true);
  };
  ops.append(rewriteBtn, delBtn);
  box.append(titleCap, titleInput, ta, status, ops);

  // 黄金开篇落选版本对比
  const golden = extra(`chapter_golden_${key}`);
  if (golden && golden.alt_content) {
    const goldenStale = typeof golden.hash === "string" && contentHash(ta.value) !== golden.hash;
    const det = el("details", "box");
    det.innerHTML = `<summary><b>🏆 黄金开篇：落选版本对比</b>（得分 ${esc(String(golden.scores?.[0]))} / ${esc(String(golden.scores?.[1]))}）</summary>
      ${goldenStale ? `<div class="caption" style="color:#b45309">⚠️ 当前正文与获选版本不一致（已被编辑或换用），评审分数仅供参考。</div>` : ""}
      <h4>落选版本正文</h4><div class="content-view">${esc(golden.alt_content)}</div>
      <h4>落选版本评审</h4><div class="content-view">${esc(golden.alt_review || "")}</div>`;
    const swap = el("button", "btn small", "🔄 换用落选版本");
    swap.onclick = async () => {
      if (!confirm("用落选版本替换当前章节内容？")) return;
      await saveSection("chapter", `chapter_${key}`, `第${key}章 ${c.title}\n${golden.alt_content}`);
      refreshNovel(true);
    };
    det.append(swap);
    box.append(det);
  }
  root.append(box);
}

/* TODO 4.2：新增设定回溯扫描——只提示+人工确认，不会自动批量重写 */
function renderImpactScan(root) {
  const chapters = S.novel.chapters || {};
  if (!Object.keys(chapters).length) return;
  const box = el("div", "box");
  box.innerHTML = `<h4>🔎 新增设定回溯扫描</h4>
    <div class="caption">新增角色/核心设定变更后，扫描已生成章节中受影响的章节。原则：只提示+人工确认，不会自动批量重写。</div>
    <div class="row">
      <div><label class="field">关键词</label><input type="text" id="scan-keywords" placeholder="多个关键词用逗号分隔，如新增主角名字"></div>
      <button class="btn primary small shrink" id="scan-btn" style="align-self:flex-end">🔍 扫描受影响章节</button>
    </div>
    <div id="scan-result"></div>`;
  const resultBox = box.querySelector("#scan-result");
  box.querySelector("#scan-btn").onclick = async () => {
    const raw = box.querySelector("#scan-keywords").value.trim();
    const keywords = raw.split(/[,，、\n]/).map(s => s.trim()).filter(Boolean);
    if (!keywords.length) { alertMsg("error", "请输入至少一个关键词"); return; }
    try {
      const { impacted } = await api(`/api/novels/${encodeURIComponent(S.novelId)}/impact_scan`,
        { method: "POST", body: { keywords } });
      resultBox.innerHTML = impacted.length
        ? `<div class="msg info">共 ${impacted.length} 章提及关键词：</div>`
        : `<div class="msg success">✅ 没有章节提及这些关键词，无需回溯。</div>`;
      for (const it of impacted) {
        const item = el("div", "box");
        item.style.marginTop = "6px";
        const hits = Object.entries(it.hits).map(([k, n]) => `${esc(k)}×${n}`).join("、");
        item.innerHTML = `<div class="row"><b class="shrink" style="align-self:center">第${it.chapter}章 ${esc(it.title)}</b>
          <span class="caption shrink" style="align-self:center">（命中：${hits}）</span></div>`;
        const pvBtn = el("button", "btn small shrink", "🤖 AI 改写建议预览");
        pvBtn.onclick = () => {
          const holder = item.querySelector("#rw-pv-" + it.chapter);
          holder.innerHTML = `<div class="caption">生成预览中…（完成后在此展开）</div>`;
          runGeneration("rewrite_preview", { chapter_num: it.chapter, instruction: keywords.join("，") }, {
            onDone: (r) => {
              holder.innerHTML = `<h4>改写建议预览</h4><div class="content-view preview-scroll">${esc(r.preview || "")}</div>`;
              const confirmBtn = el("button", "btn primary small", "✅ 确认重写本章");
              confirmBtn.style.marginTop = "6px";
              confirmBtn.onclick = () => {
                if (!confirm(`将按预览建议重写第${it.chapter}章并覆盖原内容，确定？`)) return;
                runGeneration("chapter", {
                  chapter_num: it.chapter, chapter_title: it.title,
                  extra_instruction: r.preview || keywords.join("，"),
                }, { onDone: () => refreshNovel(true) });
              };
              holder.append(confirmBtn);
            },
          });
        };
        item.querySelector(".row").append(pvBtn);
        const pvHolder = el("div"); pvHolder.id = "rw-pv-" + it.chapter;
        item.append(pvHolder);
        resultBox.append(item);
      }
    } catch (e) { alertMsg("error", e.message); }
  };
  root.append(box);
}

// ---- AI 评审 Tab（评审 → 一键重写 → 一键替换/一键还原，含历史记录） ----
const REVIEW_TYPES = [["world_setting", "🌍 世界观"], ["characters", "👤 人物"], ["outline", "📋 大纲"], ["chapter", "📖 章节"]];
const RW_STATUS_LABEL = { draft: "草稿", applied: "✅ 已应用", restored: "↩️ 已还原", superseded: "⏸️ 已被覆盖" };
const reviewUI = { type: "world_setting", chapter: "" };

function fmtTime(ts) {
  if (!ts) return "（旧数据）";
  const d = new Date(ts * 1000);
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

function reviewCurrentContent(type) {
  if (type === "chapter") return (S.novel.chapters?.[reviewUI.chapter]?.content) || "";
  if (type === "world_setting") return S.novel.world_setting || "";
  if (type === "characters") return S.novel.characters || "";
  if (type === "outline") return S.novel.outline || "";
  return "";
}

function reviewTypeLabel(type) {
  return REVIEW_TYPES.find(([k]) => k === type)?.[1] || type;
}

function reviewTargetLabel(item) {
  const base = reviewTypeLabel(item.type);
  if (item.type === "chapter") return `${base} 第${item.chapter_num}章${item.chapter_title ? " " + item.chapter_title : ""}`;
  return base;
}

// 某条评审记录对应的「当前内容」（章节记录取记录自身的章，而非 UI 当前选中章）
function reviewCurrentContentFor(item) {
  if (item.type === "chapter") return (S.novel.chapters?.[item.chapter_num]?.content) || "";
  return reviewCurrentContent(item.type);
}

// 评审是否基于旧版本内容（正文/设定已修改 → 意见可能不适用，禁用一键重写）
function isReviewStale(item) {
  if (item.type === "chapter" && !S.novel.chapters?.[item.chapter_num]) return true;
  if (!item.hash) return false;  // 无快照指纹的旧数据不判过期
  return contentHash(reviewCurrentContentFor(item)) !== item.hash;
}

function rewriteFromReview(item) {
  const snapshot = item.snapshot || reviewCurrentContentFor(item);
  if (!snapshot.trim()) { alertMsg("error", "该评审对象已无内容，无法改写"); return; }
  if (!confirm("将根据该条评审意见生成改写稿（生成后保存在下方「改写历史」，确认后再一键替换原文，不会直接覆盖）。继续？")) return;
  const params = { type: item.type, content: snapshot, review: item.review || "", review_id: item.id };
  if (item.type === "chapter") {
    params.chapter_num = +item.chapter_num;
    params.chapter_title = item.chapter_title || "";
  }
  runGeneration("content_rewrite", params, { onDone: () => refreshNovel(true) });
}

function tabReview(root) {
  const chapters = S.novel.chapters || {};
  const chKeys = Object.keys(chapters).sort((a, b) => +a - +b);
  if (!chKeys.includes(reviewUI.chapter)) reviewUI.chapter = chKeys[0] || "";

  // 对象选择
  const selRow = el("div", "row");
  const typeWrap = el("div");
  typeWrap.innerHTML = `<label class="field">评审对象</label>`;
  const typeSel = el("select");
  typeSel.innerHTML = REVIEW_TYPES.map(([k, label]) => `<option value="${k}">${label}</option>`).join("");
  typeSel.value = reviewUI.type;
  typeSel.onchange = () => { reviewUI.type = typeSel.value; renderTabContent(); };
  typeWrap.append(typeSel);
  selRow.append(typeWrap);
  const chWrap = el("div");
  chWrap.innerHTML = `<label class="field">选择章节</label>`;
  const chSel = el("select");
  chSel.innerHTML = chKeys.map(k => `<option value="${k}">第${k}章 ${esc(chapters[k].title || "")}</option>`).join("");
  chSel.value = reviewUI.chapter || "";
  chSel.onchange = () => { reviewUI.chapter = chSel.value; renderTabContent(); };
  chWrap.append(chSel);
  chWrap.style.display = reviewUI.type === "chapter" ? "" : "none";
  selRow.append(chWrap);
  root.append(selRow);

  // 当前内容预览（只读，评审以此刻内容为快照）
  if (reviewUI.type === "chapter" && !chKeys.length) {
    root.insertAdjacentHTML("beforeend", `<div class="msg info">还没有章节，请先到「章节」Tab 生成或导入章节。</div>`);
  }
  if (reviewUI.type === "characters" && !S.novel.characters) {
    root.insertAdjacentHTML("beforeend", `<div class="msg info">当前没有自由文本人物设定（结构化角色卡模式时不在此评审）。如已生成角色卡，评审对象请选择其他类型。</div>`);
  }
  const contentTa = el("textarea");
  contentTa.rows = 8;
  contentTa.readOnly = true;
  contentTa.value = reviewCurrentContent(reviewUI.type);
  const cap = el("div", "caption", "以下为提交评审的内容快照（只读预览，评审基于此刻内容）");
  root.append(cap, contentTa);

  // 评审按钮
  const btnRow = el("div", "row");
  const reviewBtn = el("button", "btn primary", "📝 AI 评审");
  const hasContent = contentTa.value.trim().length > 0;
  reviewBtn.disabled = !hasContent;
  reviewBtn.title = hasContent ? "" : "该对象暂无内容，请先在对应 Tab 生成";
  reviewBtn.onclick = () => {
    const type = reviewUI.type;
    const params = { type, content: contentTa.value };
    if (type === "chapter") {
      params.chapter_num = +(reviewUI.chapter || chKeys[0] || 0);
      params.chapter_title = chapters[params.chapter_num]?.title || "";
    }
    runGeneration("content_review", params, { onDone: () => refreshNovel(true) });
  };
  btnRow.append(reviewBtn);
  root.append(btnRow);

  renderReviewHistory(root);
  renderRewriteHistory(root);
  renderWholeBookConsistency(root);
}

// 全书一致性体检（原「一致性」Tab 并入）：逐对交叉比对设定 + 章节分批送检，
// 与上方单对象评审互补（评审是单点质量，这里是全书审计）
function renderWholeBookConsistency(root) {
  const done = [S.novel.world_setting, S.novel.characters, S.novel.outline].filter(Boolean).length
    + (Object.keys(S.novel.chapters || {}).length ? 1 : 0);
  const box = el("div", "box");
  box.innerHTML = `<h4>🔍 全书一致性体检</h4>
    <div class="caption">检查设定之间的矛盾（世界观×人物×大纲逐对交叉比对）以及章节正文与设定/大纲的冲突（章节分批送检）。与上方单对象评审互补：评审看单点质量，体检做全书审计。</div>`;
  const btn = el("button", "btn primary", "🚀 开始全书检查");
  btn.style.marginTop = "8px";
  btn.disabled = done < 2;
  btn.title = done < 2 ? "至少需要完成两个步骤（世界观/人物/大纲/章节）才能检查" : "";
  btn.onclick = () => runGeneration("consistency", {}, { onDone: () => refreshNovel(true) });
  box.append(btn);
  const result = extra("consistency_result");
  if (result) {
    const det = el("details");
    det.style.marginTop = "8px";
    det.innerHTML = `<summary class="caption">📋 上次检查结果（${(result || "").length} 字）</summary><div class="content-view preview-scroll">${esc(result)}</div>`;
    const clear = el("button", "btn small shrink", "🗑️ 清除结果");
    clear.style.marginLeft = "6px";
    clear.onclick = async () => { await delExtra("consistency_result"); refreshNovel(true); };
    det.querySelector("summary").append(clear);
    box.append(det);
  }
  root.append(box);
}

function renderReviewHistory(root) {
  const history = (extra("ai_review_history", null) || []).slice()
    .sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
  const box = el("div", "box");
  box.innerHTML = `<h4>🗂️ 评审历史（${history.length} 条）</h4>
    <div class="caption">每条评审保留评审时的内容快照；内容被修改后该条会标记「已过期」，过期评审不能一键重写。</div>`;
  if (!history.length) {
    box.innerHTML += `<div class="caption">暂无评审记录</div>`;
    root.append(box);
    return;
  }
  for (const item of history) {
    const stale = isReviewStale(item);
    const det = el("details", "box");
    det.style.marginTop = "6px";
    det.innerHTML = `<summary><b>${esc(reviewTargetLabel(item))}</b> <span class="caption">${fmtTime(item.created_at)}</span>
      ${stale ? `<span class="caption" style="color:#b45309">⚠️ 已过期</span>` : ""}
      <span class="caption">（${(item.review || "").length} 字）</span></summary>`;
    if (stale) {
      det.insertAdjacentHTML("beforeend",
        `<div class="caption" style="color:#b45309">⚠️ 该评审基于旧版本内容（当前内容已修改），意见可能不适用，请重新评审。</div>`);
    }
    const view = el("div", "content-view preview-scroll");
    view.textContent = item.review || "";
    det.append(view);
    const ops = el("div", "row");
    ops.style.marginTop = "8px";
    const rwBtn = el("button", "btn small shrink", "🔧 一键重写");
    rwBtn.disabled = stale;
    rwBtn.title = stale ? "评审已过期（内容已修改），请重新评审后再改写" : "按该评审意见生成改写稿（不直接覆盖原文）";
    rwBtn.onclick = () => rewriteFromReview(item);
    const delBtn = el("button", "btn small shrink", "🗑️ 删除");
    delBtn.onclick = async () => {
      if (!confirm("删除该条评审记录？（其生成的改写稿不受影响）")) return;
      try {
        await api(`/api/novels/${encodeURIComponent(S.novelId)}/ai-review-history/${encodeURIComponent(item.legacy_key || item.id)}`, { method: "DELETE" });
        refreshNovel(true);
      } catch (e) { alertMsg("error", `删除失败：${e.message}`); }
    };
    ops.append(rwBtn, delBtn);
    det.append(ops);
    box.append(det);
  }
  root.append(box);
}

function renderRewriteHistory(root) {
  const history = (extra("ai_rewrite_history", null) || []).slice()
    .sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
  const reviews = extra("ai_review_history", null) || [];
  const box = el("div", "box");
  box.innerHTML = `<h4>✍️ 改写历史（${history.length} 条）</h4>
    <div class="caption">改写稿默认不覆盖原文：点「一键替换」才写入正文；替换后可「一键还原」回到替换前版本，可无限往返。草稿可直接编辑。</div>`;
  if (!history.length) {
    box.innerHTML += `<div class="caption">暂无改写记录（先评审，再点评审旁的「一键重写」）</div>`;
    root.append(box);
    return;
  }
  for (const item of history) {
    const det = el("div", "box");
    det.style.marginTop = "6px";
    const status = RW_STATUS_LABEL[item.status] || item.status;
    const revRef = reviews.find(r => r.id === item.review_id);
    det.innerHTML = `<h4 style="margin:0">${esc(reviewTargetLabel(item))} · <span class="caption">${status}</span>
      <span class="caption" style="font-weight:normal">${fmtTime(item.created_at)}</span></h4>`;
    if (item.review_id) {
      det.insertAdjacentHTML("beforeend", `<div class="caption">基于评审：${esc(revRef ? reviewTargetLabel(revRef) + " " + fmtTime(revRef.created_at) : item.review_id)}</div>`);
    }
    const ta = el("textarea");
    ta.rows = 8;
    ta.value = item.content || "";
    if (item.status === "applied") ta.readOnly = true;
    det.append(ta);
    const ops = el("div", "row");
    ops.style.marginTop = "6px";
    const applied = item.status === "applied";
    const applyBtn = el("button", applied ? "btn primary small shrink" : "btn small shrink",
      applied ? "↩️ 一键还原" : "✅ 一键替换");
    applyBtn.onclick = async () => {
      try {
        if (!applied) {
          if (!confirm(`将用该改写稿替换当前${reviewTargetLabel(item)}内容（替换前原文快照自动保留，可一键还原）。确定？`)) return;
          if (ta.value !== (item.content || "")) {
            await api(`/api/novels/${encodeURIComponent(S.novelId)}/ai-rewrite-history/${encodeURIComponent(item.id)}`,
              { method: "PUT", body: { content: ta.value } });
          }
          await api(`/api/novels/${encodeURIComponent(S.novelId)}/ai-rewrite/apply`, { method: "POST", body: { rewrite_id: item.id } });
          alertMsg("success", "✅ 已替换到正文");
          if (item.type !== "chapter") {
            alertMsg("warn", "⚠️ 设定已变更，建议到「章节」Tab 使用「新增设定回溯扫描」检查已生成章节是否受影响", 12000);
          }
        } else {
          if (!confirm("将恢复为替换前的版本（改写稿保留在历史中，可再次替换）。确定？")) return;
          await api(`/api/novels/${encodeURIComponent(S.novelId)}/ai-rewrite/restore`, { method: "POST", body: { rewrite_id: item.id } });
          alertMsg("success", "↩️ 已还原为替换前版本");
        }
        refreshNovel(true);
      } catch (e) { alertMsg("error", `${applied ? "还原" : "替换"}失败：${e.message}`); }
    };
    ops.append(applyBtn);
    if (!applied) {
      const saveBtn = el("button", "btn small shrink", "💾 保存编辑");
      saveBtn.onclick = async () => {
        try {
          await api(`/api/novels/${encodeURIComponent(S.novelId)}/ai-rewrite-history/${encodeURIComponent(item.id)}`,
            { method: "PUT", body: { content: ta.value } });
          alertMsg("success", "已保存编辑");
          refreshNovel(true);
        } catch (e) { alertMsg("error", `保存失败：${e.message}`); }
      };
      ops.append(saveBtn);
    }
    const delBtn = el("button", "btn small shrink", "🗑️ 删除");
    delBtn.disabled = applied;
    delBtn.title = applied ? "已应用的版本是「一键还原」的依据，请先还原再删除" : "删除该条改写记录（不影响当前正文）";
    delBtn.onclick = async () => {
      if (!confirm("删除该条改写记录？（不影响当前正文）")) return;
      try {
        await api(`/api/novels/${encodeURIComponent(S.novelId)}/ai-rewrite-history/${encodeURIComponent(item.id)}`, { method: "DELETE" });
        refreshNovel(true);
      } catch (e) { alertMsg("error", `删除失败：${e.message}`); }
    };
    ops.append(delBtn);
    det.append(ops);
    box.append(det);
  }
  root.append(box);
}

// ---- 续写 Tab ----
function tabContinue(root) {
  const chapters = S.novel.chapters || {};
  const keys = Object.keys(chapters).sort((a, b) => +a - +b);
  const box = el("div", "box");
  box.innerHTML = `<h4>✍️ 续写</h4>`;
  const srcRow = el("div", "row");
  const selWrap = el("div");
  selWrap.innerHTML = `<label class="field">从已有章节续写（或留空自由输入）</label>`;
  const sel = el("select");
  sel.innerHTML = `<option value="">-- 自由输入 --</option>` +
    keys.map(k => `<option value="${k}">第${k}章 ${esc(chapters[k].title)}</option>`).join("");
  selWrap.append(sel);
  srcRow.append(selWrap);
  box.append(srcRow);
  const ta = el("textarea"); ta.rows = 10; ta.placeholder = "输入或粘贴需要续写的文本";
  sel.onchange = () => { if (sel.value) ta.value = chapters[sel.value].content || ""; };
  box.append(ta);
  const row2 = el("div", "row");
  row2.innerHTML = `
    <div><label class="field">续写要求</label><input type="text" id="cont-prompt" value="继续往下写"></div>
    <div><label class="field">目标长度：约 <span id="cont-len-label">1500</span> 字</label>
      <input type="range" id="cont-len" min="500" max="3000" step="100" value="1500" style="width:100%"></div>`;
  box.append(row2);
  row2.querySelector("#cont-len").oninput = (e) => row2.querySelector("#cont-len-label").textContent = e.target.value;
  const btn = el("button", "btn primary", "🚀 开始续写");
  box.append(btn);
  const resultBox = el("div");
  box.append(resultBox);
  btn.onclick = () => {
    const text = ta.value.trim();
    if (!text) { alertMsg("error", "请输入需要续写的内容"); return; }
    runGeneration("continue", {
      continue_text: text,
      continue_prompt: row2.querySelector("#cont-prompt").value.trim() || "继续往下写",
      continue_length: +row2.querySelector("#cont-len").value,
    }, {
      onDone: (r) => {
        resultBox.innerHTML = `<div class="divider"></div><h4>续写结果（${(r.result || "").length} 字）</h4>
          <div class="content-view">${esc(r.result)}</div>`;
        if (sel.value) {
          const appendBtn = el("button", "btn primary small", `📎 追加到第${sel.value}章末尾`);
          appendBtn.onclick = async () => {
            const k = sel.value;
            const merged = (chapters[k].content || "") + "\n\n" + r.result;
            await saveSection("chapter", `chapter_${k}`, `第${k}章 ${chapters[k].title}\n${merged}`);
            alertMsg("success", "已追加到章节末尾");
            refreshNovel(true);
          };
          resultBox.append(appendBtn);
        }
      },
    });
  };
  root.append(box);
}

// ---- 润色 Tab ----
function tabPolish(root) {
  const chapters = S.novel.chapters || {};
  const keys = Object.keys(chapters).sort((a, b) => +a - +b);
  const box = el("div", "box");
  box.innerHTML = `<h4>🎨 风格润色</h4>`;
  const selWrap = el("div");
  selWrap.innerHTML = `<label class="field">润色来源（或自由输入）</label>`;
  const sel = el("select");
  sel.innerHTML = `<option value="">-- 自由输入 --</option>` +
    keys.map(k => `<option value="${k}">第${k}章 ${esc(chapters[k].title)}</option>`).join("");
  selWrap.append(sel);
  box.append(selWrap);
  const ta = el("textarea"); ta.rows = 8; ta.placeholder = "输入要润色的文本";
  sel.onchange = () => { if (sel.value) ta.value = chapters[sel.value].content || ""; };
  box.append(ta);

  const styleRow = el("div", "row");
  styleRow.innerHTML = `
    <div><label class="field">风格类型</label><select id="style-type">
      <option>作品</option><option>描述</option><option>作家</option></select></div>
    <div><label class="field">风格参考</label><input type="text" id="style-ref" placeholder="作品名 / 作家名 / 风格描述"></div>`;
  box.append(styleRow);

  const btn = el("button", "btn primary", "🚀 开始润色");
  box.append(btn);
  const resultBox = el("div");
  box.append(resultBox);
  btn.onclick = () => {
    const text = ta.value.trim();
    const ref = styleRow.querySelector("#style-ref").value.trim();
    if (!text || !ref) { alertMsg("error", "请输入要润色的文本和风格参考"); return; }
    runGeneration("polish", { polish_text: text, style_reference: ref, style_type: styleRow.querySelector("#style-type").value }, {
      onDone: (r) => {
        resultBox.innerHTML = `<div class="divider"></div><h4>润色对比（风格：${esc(r.style_label || "")}）</h4>
          <div class="two-col">
            <div><h4>原文</h4><div class="content-view">${esc(r.original)}</div></div>
            <div><h4>润色后</h4><div class="content-view">${esc(r.result)}</div></div>
          </div>`;
        if (sel.value) {
          const rep = el("button", "btn primary small", `🔄 替换第${sel.value}章内容`);
          rep.onclick = async () => {
            if (!confirm("用润色结果覆盖原章节内容？")) return;
            const k = sel.value;
            await saveSection("chapter", `chapter_${k}`, `第${k}章 ${chapters[k].title}\n${r.result}`);
            alertMsg("success", "已替换章节内容");
            refreshNovel(true);
          };
          resultBox.append(rep);
        }
      },
    });
  };
  root.append(box);

  // 文风指纹
  const fpBox = el("div", "box");
  fpBox.innerHTML = `<h4>🧬 文风指纹（提取后自动注入后续生成）</h4>`;
  const fp = extra("style_fingerprint");
  if (fp) {
    fpBox.innerHTML += `<div class="content-view">${esc(fp)}</div>`;
    const clear = el("button", "btn small", "🗑️ 清除文风指纹");
    clear.onclick = async () => { await delExtra("style_fingerprint"); refreshNovel(true); };
    fpBox.append(clear);
  } else {
    fpBox.innerHTML += `<textarea rows="4" id="fp-sample" placeholder="粘贴文风样例文本（可选）"></textarea>
      <input type="text" id="fp-desc" placeholder="或用文字描述目标文风（可选）" style="margin-top:6px">
      <button class="btn primary" style="margin-top:8px">🧬 提取文风指纹</button>`;
    fpBox.querySelector("button").onclick = () => {
      runGeneration("style_fingerprint", {
        sample: fpBox.querySelector("#fp-sample").value,
        description: fpBox.querySelector("#fp-desc").value,
      });
    };
  }
  root.append(fpBox);

  // 自定义套话黑名单
  const blBox = el("div", "box");
  blBox.innerHTML = `<h4>🚫 自定义套话黑名单</h4>
    <div class="caption">每行一个词，生成时会被规避，生成后会被检测</div>`;
  const blTa = el("textarea"); blTa.rows = 4;
  const bl = extra("custom_cliche_blacklist", []);
  blTa.value = Array.isArray(bl) ? bl.join("\n") : String(bl || "");
  const blSave = el("button", "btn small", "💾 保存黑名单");
  blSave.style.marginTop = "6px";
  blSave.onclick = async () => {
    const list = blTa.value.split("\n").map(s => s.trim()).filter(Boolean);
    await saveExtra("custom_cliche_blacklist", list);
    alertMsg("success", "黑名单已保存");
  };
  blBox.append(blTa, blSave);
  root.append(blBox);

  // 去AI腔
  const hmBox = el("div", "box");
  hmBox.innerHTML = `<h4>🧹 去 AI 腔</h4>`;
  const hmTa = el("textarea"); hmTa.rows = 6; hmTa.placeholder = "输入要去除 AI 腔的文本";
  const hmBtn = el("button", "btn primary", "🧹 开始改写");
  hmBtn.style.marginTop = "8px";
  const hmResult = el("div");
  hmBtn.onclick = () => {
    if (!hmTa.value.trim()) { alertMsg("error", "请输入文本"); return; }
    runGeneration("humanize", { humanize_text: hmTa.value }, {
      onDone: (r) => {
        hmResult.innerHTML = `<h4>改写结果</h4><div class="content-view">${esc(r.result)}</div>`;
      },
    });
  };
  hmBox.append(hmTa, hmBtn, hmResult);
  root.append(hmBox);
}

// ---- 一致性 Tab ----
// ---- 查找替换 Tab ----
function tabFindReplace(root) {
  const hasContent = S.novel.world_setting || S.novel.characters || S.novel.outline
    || Object.keys(S.novel.chapters || {}).length;
  if (!hasContent) {
    root.innerHTML = `<div class="msg warn">⚠️ 当前小说没有任何内容，无法查找替换。</div>`;
    return;
  }
  const box = el("div", "box");
  box.innerHTML = `<h4>🔎 全局查找替换</h4>
    <div class="caption">在所有设定和章节中查找并替换文本，例如修改人物名字、地名等。</div>
    <div class="row">
      <div><label class="field">🔍 查找内容</label><input type="text" id="find-text" placeholder="例如：李明"></div>
      <div><label class="field">✏️ 替换为</label><input type="text" id="replace-text" placeholder="例如：张三"></div>
    </div>`;
  const preview = el("div");
  box.append(preview);
  const findText = box.querySelector("#find-text");
  let debounce = null;
  const doFind = async () => {
    const q = findText.value.trim();
    if (!q) { preview.innerHTML = ""; return; }
    try {
      const { results } = await api(`/api/novels/${encodeURIComponent(S.novelId)}/find`, { method: "POST", body: { find_text: q } });
      if (results.length) {
        const total = results.reduce((a, r) => a + (parseInt((r.match(/找到 (\d+) 处/) || [])[1] || "0") || 0), 0);
        preview.innerHTML = `<div class="msg success">✅ 找到 ${total} 处匹配：</div>` +
          results.map(r => `<div class="caption" style="margin:5px 0">• ${esc(r)}</div>`).join("");
      } else {
        preview.innerHTML = `<div class="msg info">未找到「${esc(q)}」</div>`;
      }
    } catch (e) { preview.innerHTML = `<div class="msg error">${esc(e.message)}</div>`; }
  };
  findText.oninput = () => { clearTimeout(debounce); debounce = setTimeout(doFind, 500); };

  const repBtn = el("button", "btn primary", "🔄 执行替换");
  repBtn.style.marginTop = "10px";
  repBtn.onclick = async () => {
    const f = findText.value.trim();
    const r = box.querySelector("#replace-text").value;
    if (!f || !r) { alertMsg("error", "请输入查找内容和替换内容"); return; }
    const { results } = await api(`/api/novels/${encodeURIComponent(S.novelId)}/find`, { method: "POST", body: { find_text: f } });
    if (!results.length) { alertMsg("info", "没有找到需要替换的内容"); return; }
    if (!confirm(`⚠️ 即将在所有内容中将「${f}」替换为「${r}」，此操作不可撤销！确定？`)) return;
    const res = await api(`/api/novels/${encodeURIComponent(S.novelId)}/replace`, { method: "POST", body: { find_text: f, replace_text: r } });
    if (res.changes.length) {
      alertMsg("success", "✅ 替换完成！\n" + res.changes.join("\n"), 12000);
      refreshNovel(true);
    } else {
      alertMsg("info", "没有找到需要替换的内容");
    }
  };
  box.append(repBtn);
  root.append(box);
}

// ---- 角色图谱 Tab ----
function tabGraph(root) {
  const box = el("div", "box");
  box.innerHTML = `<h4>🕸️ 角色关系图谱</h4>
    <div class="caption">AI自动提取角色关系，生成可视化关系图谱。拖动平移，滚轮缩放。</div>`;
  const btn = el("button", "btn primary", "🚀 生成/更新图谱");
  btn.style.margin = "8px 0";
  btn.onclick = () => runGeneration("relation_graph", {}, {
    onDone: (r) => { if (r.graph) drawGraph(r.graph); refreshNovel(true); },
  });
  box.append(btn);
  const err = extra("relation_graph_raw_error");
  if (err) {
    box.innerHTML += `<div class="msg error">上次生成解析失败：${esc(err)}</div>
      <details><summary class="caption">AI 返回原文</summary><div class="content-view">${esc(extra("relation_graph_raw"))}</div></details>`;
  }
  root.append(box);

  const graph = extra("relation_graph");
  if (graph && graph.characters) {
    const wrap = el("div");
    wrap.id = "graph-container";
    root.append(wrap);
    setTimeout(() => drawGraph(graph), 0);
  } else {
    root.insertAdjacentHTML("beforeend", `<div class="msg info">还没有图谱数据，点击上方按钮生成。</div>`);
  }
}

const REL_COLORS = {
  "师徒": "#4fc3f7", "恋人": "#f06292", "敌人": "#ef5350", "朋友": "#48bb78",
  "主仆": "#ffca28", "同门": "#26c6da", "亲属": "#ab47bc", "对手": "#ed8936", "盟友": "#9ccc65",
};
const ROLE_COLORS = { "主角": "#4fc3f7", "反派": "#ef5350", "配角": "#ffca28" };

function drawGraph(graph) {
  const container = $("#graph-container") || $("#tab-content");
  container.querySelector("#graph-wrap")?.remove();
  container.querySelector(".char-cards")?.remove();
  container.querySelector(".rel-list")?.remove();

  const wrap = el("div"); wrap.id = "graph-wrap";
  const canvas = el("canvas"); canvas.id = "graph-canvas";
  canvas.width = Math.min(900, container.clientWidth || 900);
  canvas.height = 560;
  wrap.append(canvas);
  container.prepend(wrap);

  const chars = graph.characters || [];
  const rels = graph.relations || [];
  // 布局：主角居中，其余按角度环形
  const n = chars.length;
  const mainIdx = chars.findIndex(c => /主角/.test(c.role || ""));
  const pos = {};
  const cx = canvas.width / 2, cy = canvas.height / 2;
  const R = Math.min(cx, cy) - 80;
  let ring = 0;
  chars.forEach((c, i) => {
    if (i === mainIdx) { pos[c.name] = { x: cx, y: cy }; return; }
    const angle = (ring / Math.max(1, n - 1)) * Math.PI * 2 - Math.PI / 2;
    pos[c.name] = { x: cx + R * Math.cos(angle), y: cy + R * Math.sin(angle) };
    ring++;
  });

  // 视图变换（拖动/缩放）
  const view = { x: 0, y: 0, scale: 1 };
  const ctx = canvas.getContext("2d");
  function draw() {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(view.scale, 0, 0, view.scale, view.x, view.y);
    // 边
    for (const r of rels) {
      const a = pos[r.from], b = pos[r.to];
      if (!a || !b) continue;
      const color = REL_COLORS[r.type] || "#94a3b8";
      ctx.strokeStyle = color; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      // 箭头
      const ang = Math.atan2(b.y - a.y, b.x - a.x);
      const ex = b.x - 30 * Math.cos(ang), ey = b.y - 30 * Math.sin(ang);
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 8 * Math.cos(ang - 0.4), ey - 8 * Math.sin(ang - 0.4));
      ctx.lineTo(ex - 8 * Math.cos(ang + 0.4), ey - 8 * Math.sin(ang + 0.4));
      ctx.closePath(); ctx.fillStyle = color; ctx.fill();
      // 关系标签
      ctx.fillStyle = color; ctx.font = "11px sans-serif"; ctx.textAlign = "center";
      ctx.fillText(r.type || "", (a.x + b.x) / 2, (a.y + b.y) / 2 - 4);
    }
    // 节点
    for (const c of chars) {
      const p = pos[c.name];
      if (!p) continue;
      const border = ROLE_COLORS[c.role] || "#94a3b8";
      ctx.fillStyle = "#1a1a2e";
      ctx.strokeStyle = border; ctx.lineWidth = 2;
      const w = Math.max(64, c.name.length * 14 + 16), h = 34;
      ctx.beginPath();
      ctx.roundRect(p.x - w / 2, p.y - h / 2, w, h, 8);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#e2e8f0"; ctx.font = "13px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(c.name, p.x, p.y);
    }
  }
  draw();
  // 交互
  let drag = null;
  canvas.onmousedown = (e) => { drag = { x: e.offsetX, y: e.offsetY, vx: view.x, vy: view.y }; };
  canvas.onmousemove = (e) => {
    if (!drag) return;
    view.x = drag.vx + (e.offsetX - drag.x);
    view.y = drag.vy + (e.offsetY - drag.y);
    draw();
  };
  canvas.onmouseup = canvas.onmouseleave = () => { drag = null; };
  canvas.onwheel = (e) => {
    e.preventDefault();
    const k = e.deltaY < 0 ? 1.1 : 0.9;
    const ns = Math.min(5, Math.max(0.2, view.scale * k));
    view.x = e.offsetX - (e.offsetX - view.x) * (ns / view.scale);
    view.y = e.offsetY - (e.offsetY - view.y) * (ns / view.scale);
    view.scale = ns;
    draw();
  };
  const resetBtn = el("button", "btn small", "重置视图");
  resetBtn.style.cssText = "position:absolute;top:8px;right:8px";
  resetBtn.onclick = () => { view.x = 0; view.y = 0; view.scale = 1; draw(); };
  wrap.append(resetBtn);

  // 角色卡片
  const cards = el("div", "char-cards");
  for (const c of chars) {
    cards.innerHTML += `<div class="char-card">
      <div class="name">${esc(c.name)}</div>
      <div class="role">${esc(c.role || "")}</div>
      <div class="desc">${esc(c.desc || "")}</div></div>`;
  }
  container.append(cards);
  // 关系列表
  if (rels.length) {
    const list = el("div", "box rel-list");
    list.innerHTML = `<h4>关系详情</h4>` + rels.map(r =>
      `<div class="caption">• <b>${esc(r.from)}</b> → <b>${esc(r.to)}</b>
        <span style="color:${REL_COLORS[r.type] || "#94a3b8"}">[${esc(r.type || "")}]</span> ${esc(r.desc || "")}</div>`
    ).join("");
    container.append(list);
  }
}

// ---- 导出 Tab ----
function tabExport(root) {
  const chapters = S.novel.chapters || {};
  if (!Object.keys(chapters).length) {
    root.innerHTML = `<div class="msg info">还没有任何章节内容，无法导出。</div>`;
    return;
  }
  const box = el("div", "box");
  box.innerHTML = `<h4>📤 导出小说</h4>
    <div class="caption">Markdown 含世界观/人物/大纲/正文；docx 为投稿排版（仅正文）；EPUB 为上架格式（含目录）。</div>`;
  const row = el("div", "row");
  [["md", "⬇️ 下载 Markdown"], ["docx", "⬇️ 下载 docx"], ["epub", "⬇️ 下载 EPUB"]].forEach(([fmt, label]) => {
    const a = el("a", "btn primary shrink", label);
    a.href = `/api/novels/${encodeURIComponent(S.novelId)}/export/${fmt}`;
    a.style.textDecoration = "none"; a.style.textAlign = "center";
    row.append(a);
  });
  row.style.marginTop = "10px";
  box.append(row);
  root.append(box);
}

// ---- Skill 管理 Tab ----
function tabSkills(root) {
  // 注入设置（单技能注入正文的字数上限，全局生效）
  const cfgBox = el("div", "box");
  cfgBox.innerHTML = `<h4>⚙️ 注入设置</h4>
    <div class="caption">技能正文超过上限将被截断；总注入量 = 当前步骤匹配的技能数 × 上限。</div>
    <div class="row" style="margin-top:6px">
      <label class="field">单个技能注入字数上限 <input type="number" id="inject-chars" min="100" max="20000" step="100" style="width:110px"></label>
      <button class="btn small shrink" id="inject-save">💾 保存</button>
    </div>`;
  root.append(cfgBox);
  api("/api/skills/inject_limit").then(({ skill_inject_chars }) => {
    cfgBox.querySelector("#inject-chars").value = skill_inject_chars;
  }).catch(() => {});
  cfgBox.querySelector("#inject-save").onclick = async () => {
    const v = parseInt(cfgBox.querySelector("#inject-chars").value, 10);
    if (!v || v < 100 || v > 20000) { alertMsg("error", "请输入 100-20000 之间的数值"); return; }
    try {
      await api("/api/skills/inject_limit", { method: "PUT", body: { value: v } });
      alertMsg("success", `已保存：单个技能最多注入 ${v} 字`);
    } catch (e) { alertMsg("error", e.message); }
  };

  const box = el("div", "box");
  box.innerHTML = `<h4>🧩 Skill 技能包管理</h4>
    <div class="caption">技能包会在对应创作步骤自动注入 Prompt。启停状态按当前小说独立保存。</div>
    <div id="skills-list">加载中…</div>`;
  root.append(box);
  loadSkillsList();

  // 蒸馏
  const disBox = el("div", "box");
  disBox.innerHTML = `<h4>🧪 从文章蒸馏技能</h4>
    <textarea rows="5" id="distill-articles" placeholder="粘贴一篇或多篇写作方法论文章…"></textarea>
    <button class="btn primary" style="margin-top:8px">🧪 开始蒸馏</button>
    <div id="distill-result"></div>`;
  disBox.querySelector("button").onclick = () => {
    const articles = disBox.querySelector("#distill-articles").value.trim();
    if (!articles) { alertMsg("error", "请粘贴参考文章内容"); return; }
    runGeneration("distill", { articles, max_tokens: 6000 }, {
      onDone: (r) => {
        $("#distill-result").innerHTML = `<h4>蒸馏结果（确认后保存）</h4>
          <textarea rows="10" id="distill-text">${esc(r.result)}</textarea>
          <button class="btn primary small" id="distill-save" style="margin-top:6px">💾 保存为新技能</button>`;
        $("#distill-save").onclick = async () => {
          const text = $("#distill-text").value;
          const nameM = text.match(/name:\s*(.+)/);
          const dir = (nameM ? nameM[1].trim() : `distilled_${Date.now()}`).replace(/[\\/:*?"<>|\s]/g, "_");
          await api("/api/skills", { method: "POST", body: { dir_name: dir, meta: parseSkillMeta(text), body: stripSkillMeta(text) } });
          alertMsg("success", `技能已保存到 ${dir}`);
          loadSkillsList();
        };
      },
    });
  };
  root.append(disBox);

  // 导入 + 新建
  const impBox = el("div", "box");
  impBox.innerHTML = `<h4>📥 导入 / 新建技能</h4>
    <input type="file" id="skill-file" accept=".zip,.md">
    <div class="caption">支持 .zip（含 SKILL.md）或单个 .md 文件</div>
    <div class="divider"></div>
    <div class="row">
      <input type="text" id="new-skill-dir" placeholder="目录名（英文/数字）">
      <input type="text" id="new-skill-name" placeholder="技能名称">
    </div>
    <textarea rows="3" id="new-skill-body" placeholder="技能正文（注入 Prompt 的指令内容）" style="margin-top:6px"></textarea>
    <button class="btn primary small" id="new-skill-btn" style="margin-top:6px">➕ 新建技能</button>`;
  impBox.querySelector("#skill-file").onchange = async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    try {
      const resp = await fetch("/api/skills/import", { method: "POST", body: fd });
      const r = await resp.json();
      if (!resp.ok) throw new Error(r.detail || "导入失败");
      alertMsg("success", `已导入到 ${r.dir}`);
      loadSkillsList();
    } catch (err) { alertMsg("error", err.message); }
    e.target.value = "";
  };
  impBox.querySelector("#new-skill-btn").onclick = async () => {
    const dir = impBox.querySelector("#new-skill-dir").value.trim();
    const name = impBox.querySelector("#new-skill-name").value.trim();
    const body = impBox.querySelector("#new-skill-body").value;
    if (!dir || !name) { alertMsg("error", "请填写目录名和技能名称"); return; }
    await api("/api/skills", { method: "POST", body: { dir_name: dir, meta: { name, enabled: true, apply_to: ["chapter", "continue", "polish"] }, body } });
    alertMsg("success", "技能已创建");
    loadSkillsList();
  };
  root.append(impBox);
}

function parseSkillMeta(text) {
  const m = text.match(/^---\s*\n([\s\S]*?)\n---/);
  const meta = { enabled: true, apply_to: ["chapter", "continue", "polish"] };
  if (m) {
    m[1].split("\n").forEach(line => {
      const mm = line.match(/^(\w+):\s*(.+)$/);
      if (mm) meta[mm[1]] = mm[2].trim();
    });
  }
  return meta;
}
function stripSkillMeta(text) {
  return text.replace(/^---\s*\n[\s\S]*?\n---\s*\n?/, "").trim();
}

async function loadSkillsList() {
  const wrap = $("#skills-list");
  try {
    const { skills, step_labels } = await api(`/api/skills?novel_id=${encodeURIComponent(S.novelId)}`);
    if (!skills.length) { wrap.innerHTML = `<div class="caption">暂无技能包</div>`; return; }
    wrap.innerHTML = "";
    const groups = [["✅ 已启用", skills.filter(s => s.effective_enabled)], ["⏸️ 未启用", skills.filter(s => !s.effective_enabled)]];
    for (const [title, list] of groups) {
      if (!list.length) continue;
      wrap.insertAdjacentHTML("beforeend", `<h4 style="margin-top:12px">${title}</h4>`);
      for (const s of list) {
        const item = el("div", "skill-item");
        const overrideBadge = s.novel_override !== null && s.novel_override !== undefined
          ? `<span class="badge">本小说${s.novel_override ? "启用" : "停用"}</span>` : "";
        item.innerHTML = `<div class="head">
            <span class="name">${esc(s.name)}</span>
            <span class="badge ${s.effective_enabled ? "on" : "off"}">${s.effective_enabled ? "生效中" : "未生效"}</span>
            ${overrideBadge}
            <span class="badge">适用：${(s.apply_to || []).map(a => step_labels[a] || a).join("、") || "未指定"}</span>
            <span class="badge">${s.chars} 字</span>
          </div>
          <div class="caption">${esc(s.description || "")}</div>`;
        const ops = el("div", "row");
        const mkBtn = (label, fn) => { const b = el("button", "btn small shrink", label); b.onclick = fn; return b; };
        ops.append(
          mkBtn("✅ 本小说启用", () => toggleSkill(s.dir, true)),
          mkBtn("⏸️ 本小说停用", () => toggleSkill(s.dir, false)),
          mkBtn("↩️ 跟随全局", () => toggleSkill(s.dir, null)),
        );
        const editBtn = mkBtn("✏️ 编辑", () => {
          const editArea = el("div");
          editArea.innerHTML = `<label class="field">适用步骤（逗号分隔：world,characters,outline,chapter,continue,polish,consistency,relations）</label>
            <input type="text" value="${esc((s.apply_to || []).join(","))}" id="edit-apply">
            <label class="field">正文</label><textarea rows="8" id="edit-body">${esc(s.body)}</textarea>
            <button class="btn primary small" style="margin-top:6px">💾 保存</button>`;
          editArea.querySelector("button").onclick = async () => {
            await api(`/api/skills/${encodeURIComponent(s.dir)}`, {
              method: "PUT",
              body: {
                meta: { name: s.name, description: s.description, enabled: s.enabled, source: s.source, keywords: s.keywords, phases: s.phases, apply_to: editArea.querySelector("#edit-apply").value.split(",").map(x => x.trim()).filter(Boolean) },
                body: editArea.querySelector("#edit-body").value,
              },
            });
            alertMsg("success", "已保存");
            loadSkillsList();
          };
          item.append(editArea);
          editBtn.remove();
        });
        ops.append(editBtn);
        ops.append(mkBtn("🗑️ 删除", async () => {
          if (!confirm(`删除技能「${s.name}」？`)) return;
          await api(`/api/skills/${encodeURIComponent(s.dir)}`, { method: "DELETE" });
          loadSkillsList();
        }));
        item.append(ops);
        wrap.append(item);
      }
    }
  } catch (e) { wrap.innerHTML = `<div class="msg error">${esc(e.message)}</div>`; }
}

async function toggleSkill(dir, enabled) {
  await api(`/api/skills/${encodeURIComponent(dir)}/toggle`, { method: "POST", body: { novel_id: S.novelId, enabled } });
  loadSkillsList();
}

// ---------- 渲染入口 ----------
function renderTabContent() {
  flushPendingSaves();
  const root = $("#tab-content");
  root.innerHTML = "";
  if (!requireNovel()) return;
  const key = TABS[S.activeTab][1];
  ({
    world: tabWorld, characters: tabCharacters, outline: tabOutline, chapter: tabChapter,
    review: tabReview, continue: tabContinue, polish: tabPolish,
    findreplace: tabFindReplace, graph: tabGraph, export: tabExport, skills: tabSkills,
  })[key](root);
}

function renderAll() {
  renderProgress();
  renderTabs();
  renderMemorySidebar();
  renderTabContent();
  renderCurrentNovelCard();
}

// ---------- 启动 ----------
$("#sidebar-toggle").onclick = () => $("#sidebar").classList.toggle("collapsed");

// 主题切换（白/黑），持久化到 localStorage（元素可能因缓存旧页面缺失，做防御判断）
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const btn = $("#theme-toggle");
  if (btn) btn.textContent = theme === "light" ? "☀️" : "🌙";
  try { localStorage.setItem("theme", theme); } catch (e) { /* ignore */ }
}
{
  const themeBtn = $("#theme-toggle");
  if (themeBtn) themeBtn.onclick = () =>
    applyTheme(document.documentElement.dataset.theme === "light" ? "dark" : "light");
}
applyTheme(localStorage.getItem("theme") || "dark");

// 右侧悬浮面板（模型配置/连接状态/API用量）展开/收起，状态持久化
function applyRightbar(open) {
  $("#rightbar").classList.toggle("collapsed", !open);
  document.body.classList.toggle("rightbar-open", open);
  try { localStorage.setItem("rightbar_open", open ? "1" : "0"); } catch (e) { /* ignore */ }
}
$("#rightbar-toggle").onclick = () =>
  applyRightbar($("#rightbar").classList.contains("collapsed"));
applyRightbar(localStorage.getItem("rightbar_open") === "1");
(async function init() {
  renderTabs();
  renderConnStatus();
  await refreshNovelList();
  await refreshNovel();
  refreshProviders();
  refreshUsage();
  setInterval(refreshUsage, 30000);
})();
