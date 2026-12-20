(() => {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const log = $("#log"), form = $("#form"), msg = $("#msg"), send = $("#send");
  let info = { mode: "extractive", examples: [], demo_orders: [], threshold: 0 };
  let sid = newId();
  let pending = false;

  const ORDER_QUESTIONS = {
    KG100204: "Where is order KG100204?",
    KG100205: "Please cancel order KG100205.",
    KG100201: "Can I return order KG100201?",
    KG100203: "Which items in order KG100203 can I still return?",
    KG100208: "Can I return order KG100208?",
  };

  function newId() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    return "s" + Math.random().toString(36).slice(2) + Date.now().toString(36);
  }

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  async function api(path, body) {
    const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    let r;
    try { r = await fetch(path, opts); } catch (e) { throw new Error("Can't reach the server. Check that it is still running."); }
    let data = {};
    try { data = await r.json(); } catch (e) { /* non-JSON error page */ }
    if (!r.ok) throw new Error(data.error || "Request failed (" + r.status + ").");
    return data;
  }

  function scrollDown() { window.scrollTo({ top: document.body.scrollHeight }); }
  function hideEmpty() { const e = $("#empty"); if (e) e.remove(); }

  function addUser(text) {
    hideEmpty();
    log.appendChild(el("div", "msg user", text));
    scrollDown();
  }

  function addPending() {
    const box = el("div", "msg bot pending");
    const dots = el("span", "dots"); dots.append(el("i"), el("i"), el("i"));
    box.append(dots, document.createTextNode("Checking our help pages\u2026"));
    log.appendChild(box); scrollDown();
    return box;
  }

  const FLAGS = {
    no_info: "Not covered by our help pages",
    refused: "Message not processed",
    escalated: "Passed to our support team",
    error: "Temporary problem",
  };
  const REASONS = {
    prompt_injection: "The message looked like an attempt to change the assistant's rules.",
    too_long: "The message was longer than the limit.",
    empty: "The message was empty.",
    sensitive_topic: "Fraud, legal and complaint matters are handled by people only.",
    removed_invalid_citations: "A source that could not be verified was removed from the answer.",
    step_limit: "The assistant reached its step limit.",
    no_citation: "The answer did not cite a source.",
  };
  const clean = (t) => t.replace(/\s*\[[a-z_]+#\d+\]/g, "").replace(/ +\n/g, "\n").trim();
  const humanDoc = (id) => { const s = id.split("#")[0].replace(/_/g, " "); return s.charAt(0).toUpperCase() + s.slice(1); };

  function toolStep(t) {
    const a = t.args || {};
    const id = a.order_id ? a.order_id : "";
    if (t.tool === "check_order_status") return t.ok ? ["Looked up order " + id, "ok", ""] : ["Order details did not match", "warn", "Check the order ID and phone digits."];
    if (t.tool === "get_return_eligibility") return t.ok ? ["Checked return eligibility for " + id, "ok", ""] : ["Order details did not match", "warn", ""];
    if (t.tool === "cancel_order") {
      if (t.ok) return ["Cancelled order " + id, "ok", "Cancellation needs your explicit yes first."];
      return ["Cancellation not done", "warn", "Waiting for your confirmation, or the order can no longer be cancelled."];
    }
    if (t.tool === "create_ticket") {
      const r = t.result || {};
      return ["Created a support ticket", "ok", r.ticket_id ? "Ticket " + r.ticket_id + ", first reply " + (r.first_response || "") : ""];
    }
    return ["Used " + t.tool, t.ok === false ? "warn" : "ok", ""];
  }

  function buildSteps(res) {
    const steps = [];
    const reason = (res.warnings || []).find((w) => REASONS[w]);
    if (res.action === "refused") {
      steps.push(["Checked your message", "warn", REASONS[reason] || "The message was not processed."]);
      return steps;
    }
    if (res.action === "escalated") {
      steps.push(["Checked your message", "warn", REASONS[reason] || ""]);
    } else {
      steps.push(["Checked your message", "ok", "No safety flags."]);
      const n = (res.retrieved || []).length;
      const strong = res.confidence >= res.threshold;
      if (!strong && (res.tool_trace || []).length) {
        steps.push(["Help pages not needed", "neutral", "Answered from your order data."]);
      } else {
        steps.push([strong ? "Found " + n + " matching help-page sections" : "No help page matched well enough", strong ? "ok" : "neutral",
          "Match strength " + Number(res.confidence).toFixed(2) + ", needs " + Number(res.threshold).toFixed(2) + (strong ? "." : ", so no policy text was used.")]);
      }
    }
    (res.tool_trace || []).forEach((t) => steps.push(toolStep(t)));
    (res.warnings || []).forEach((w) => {
      if (w.indexOf("llm_error") === 0) steps.push(["The language model could not be reached", "warn", w.slice(11, 211)]);
      else if (REASONS[w] && w !== reason) steps.push([REASONS[w], "warn", ""]);
    });
    const u = res.usage || {};
    const tokens = (u.input_tokens || u.output_tokens) ? " Tokens: " + u.input_tokens + " in, " + u.output_tokens + " out." : "";
    const done = res.action === "no_info" ? "Said it could not answer" : res.action === "error" ? "Could not finish" : res.action === "escalated" ? "Replied with the ticket" : "Wrote the answer";
    steps.push([done, res.action === "error" ? "warn" : "ok", res.steps + " step" + (res.steps === 1 ? "" : "s") + ", " + Number(res.latency_s).toFixed(1) + " s." + tokens]);
    return steps;
  }

  function renderBot(res) {
    const box = el("article", "msg bot " + res.action);
    if (FLAGS[res.action]) box.appendChild(el("p", "flag", FLAGS[res.action]));
    const body = el("div", "body");
    clean(res.text).split(/\n{2,}/).forEach((p) => body.appendChild(el("p", "", p)));
    box.appendChild(body);

    const cites = res.citations || [];
    if (cites.length) {
      const ul = el("ul", "cites"), panel = el("div", "source"); panel.hidden = true;
      const labels = {};
      (res.sources || []).forEach((x) => { labels[x.id] = x; });
      cites.forEach((id) => {
        const li = el("li"), b = el("button", "cite", (labels[id] && labels[id].heading) || humanDoc(id));
        if (labels[id] && labels[id].title) b.setAttribute("aria-label", "Source: " + labels[id].title + ", " + labels[id].heading);
        b.type = "button"; b.setAttribute("aria-expanded", "false"); b.title = "Show the source text";
        b.addEventListener("click", async () => {
          const open = b.getAttribute("aria-expanded") === "true";
          ul.querySelectorAll(".cite").forEach((x) => x.setAttribute("aria-expanded", "false"));
          if (open) { panel.hidden = true; return; }
          b.setAttribute("aria-expanded", "true");
          try {
            const s = await api("/api/source?id=" + encodeURIComponent(id));
            panel.replaceChildren(el("h3", "", (s.title ? s.title + ": " : "") + (s.heading || humanDoc(id))), el("code", "", s.id), el("pre", "", s.text));
          } catch (e) { panel.replaceChildren(el("p", "", e.message)); }
          panel.hidden = false;
        });
        li.appendChild(b); ul.appendChild(li);
      });
      box.append(ul, panel);
    }

    const det = el("details", "trace"), sum = el("summary");
    const bits = [];
    if (cites.length) bits.push(cites.length + (cites.length === 1 ? " source" : " sources"));
    const nt = (res.tool_trace || []).length;
    if (nt) bits.push(nt + (nt === 1 ? " tool call" : " tool calls"));
    bits.push(Number(res.latency_s).toFixed(1) + " s");
    sum.append(el("b", "", "How this was answered"), document.createTextNode("  " + bits.join(", ")));
    const ol = el("ol", "steps");
    buildSteps(res).forEach(([t, kind, d]) => {
      const li = el("li", kind === "ok" ? "" : kind);
      li.appendChild(el("span", "t", t));
      if (d) li.appendChild(el("span", "d", d));
      ol.appendChild(li);
    });
    det.append(sum, ol); box.appendChild(det);

    if (res.action === "no_info" && info.mode === "gemini") {
      const act = el("div", "actions"), b = el("button", "btn btn-line", "Create a support ticket");
      b.type = "button";
      b.addEventListener("click", () => { b.disabled = true; ask("Please create a support ticket for my last question."); });
      act.appendChild(b); box.appendChild(act);
    }
    return box;
  }

  function renderError(text, original) {
    const box = el("article", "msg bot error");
    box.appendChild(el("p", "flag", "Message not sent"));
    const eb = el("div", "body"); eb.appendChild(el("p", "", text)); box.appendChild(eb);
    const act = el("div", "actions"), b = el("button", "btn btn-line", "Try again");
    b.type = "button";
    b.addEventListener("click", () => { box.remove(); ask(original, true); });
    act.appendChild(b); box.appendChild(act);
    return box;
  }

  async function ask(text, isRetry) {
    text = (text || "").trim();
    if (!text || pending) return;
    pending = true; send.disabled = true;
    if (!isRetry) addUser(text);
    const wait = addPending();
    try {
      const res = await api("/api/chat", { session_id: sid, message: text });
      wait.replaceWith(renderBot(res));
    } catch (e) {
      wait.replaceWith(renderError(e.message, text));
    } finally {
      pending = false; send.disabled = false; scrollDown(); msg.focus();
    }
  }

  function grow() { msg.style.height = "auto"; msg.style.height = Math.min(msg.scrollHeight, 144) + "px"; }
  form.addEventListener("submit", (e) => { e.preventDefault(); const t = msg.value; msg.value = ""; grow(); ask(t); });
  msg.addEventListener("input", grow);
  msg.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); }
  });

  $("#new-chat").addEventListener("click", async () => {
    try { await api("/api/reset", { session_id: sid }); } catch (e) { /* a new id is used anyway */ }
    sid = newId();
    log.replaceChildren();
    const empty = el("section", "empty"); empty.id = "empty";
    empty.append(el("h2", "", "How can we help?"), el("p", "", "Ask about returns, shipping, payments or warranty. For an order, include the order ID and the last 4 digits of your phone number."));
    log.appendChild(empty); msg.focus();
  });

  function fillSide() {
    const orders = $("#orders"), note = $("#orders-note"), ex = $("#examples");
    const canTools = info.mode === "gemini";
    if (!canTools) {
      note.hidden = false;
      note.textContent = "Order lookups and cancellation need the Gemini mode. Start the server with --mode gemini.";
    }
    info.demo_orders.forEach((o) => {
      const li = el("li"), b = el("button", "slip"); b.type = "button"; b.disabled = !canTools;
      b.append(el("b", "", o.order_id), el("span", "", o.note), el("small", "", "phone digits " + o.phone_last4));
      b.addEventListener("click", () => ask((ORDER_QUESTIONS[o.order_id] || "Where is order " + o.order_id + "?") + " Phone last 4: " + o.phone_last4));
      li.appendChild(b); orders.appendChild(li);
    });
    info.examples.forEach((q) => {
      const li = el("li"), b = el("button", "ex", q); b.type = "button";
      b.addEventListener("click", () => ask(q));
      li.appendChild(b); ex.appendChild(li);
    });
  }

  api("/api/info").then((i) => {
    info = i;
    $("#mode").textContent = i.mode === "gemini" ? "Gemini" + (i.model ? " (" + i.model + ")" : "") : "Offline baseline, no LLM";
    fillSide();
  }).catch((e) => { $("#mode").textContent = e.message; });
  msg.focus();
})();
