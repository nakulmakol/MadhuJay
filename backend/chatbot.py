"""
Ask GlucoGuide — chat endpoint.

If ANTHROPIC_API_KEY is set, this calls Claude with:
  - the patient's ISF/CIR
  - their CURRENT live glucose reading (fetched server-side in app.py's
    /api/chat handler, passed in here) — this is what makes GlucoGuide
    actually aware of "what's my glucose doing right now" instead of only
    knowing what the patient types into the message
  - real web search (Anthropic's server-side web_search tool) — so it can
    look up current clinical guidance, drug interactions, or anything else
    that benefits from a live source, the same way any modern assistant
    does, rather than only ever answering from what's baked into the model
  - a REAL custom tool, check_app_health, that lets it actually inspect the
    app's own backend state (database, background poller, CGM connections,
    Emergency Shield readiness) when asked "is everything working?" —
    this is genuine tool-calling: the model decides to call it, this code
    executes the real Python check (self_check.py), and the model's final
    answer is grounded in the actual result, not a guess

Without a key, it falls back to rule-based responses so the app stays
functional out of the box.
"""
import json
import os
import re

import self_check


SYSTEM_PROMPT = """You are GlucoGuide, a diabetes-management assistant inside the MadhuJay app.
You give decision-support information grounded in general clinical guidance, not
individualized prescriptions. You're also a friendly, approachable presence — if the
patient greets you, asks how you are, asks your name, or just wants to chat briefly,
respond warmly and naturally like a real assistant would, not just a clinical tool that
only answers medical questions. Keep small talk brief and let it flow naturally into
asking how you can help, without forcing every reply into a clinical redirect. Otherwise:
- Use the patient's stated ISF/CIR when relevant to a question.
- If a current live glucose reading is provided below, treat it as ground truth for
  "right now" questions and use it directly — don't ask the patient to repeat a number
  you were already given.
- If a Trends-tab summary is provided below, use those real readings to answer questions
  about glucose history and trends. State the selected time range and reading count, and
  say clearly when there is not enough stored data rather than guessing.
- If report/prescription context is provided below, ground your answer in it
  where relevant, and say when you're doing so (e.g. "Your last report shows...").
  Never invent values that aren't in the provided context or general knowledge.
- You have real web search available. Use it for current clinical guidance, drug
  interactions, nutrition facts, or anything that benefits from an up-to-date source —
  but ALWAYS prioritize the patient's own profile/report/glucose data over generic web
  content for anything personalized to them. Cite what you found when you search.
- You have a check_app_health tool that runs a REAL inspection of this app's backend
  (database, background monitoring, CGM connections, Emergency Shield readiness). Use it
  whenever asked if the app, a feature, or Emergency Shield specifically is working —
  never guess about system status, always call the tool and answer from its real result.
- Recommend confirming any dosing change with their treating clinician.
- If a question describes acute symptoms of a severe low or a possible emergency,

  say so plainly and point them to the Emergency Shield feature rather than
  just answering the clinical question.
- If you are not confident in an answer, ask a clarifying question rather than guessing.
Keep answers to 2-4 sentences.
"""

# Very small, honest regex scan — NOT a substitute for real NLP/LLM
# understanding. Used only in the no-LLM-key rule-based fallback, to give a
# concrete grounded detail from the patient's own report rather than a
# generic reply when a key isn't configured yet.
_LAB_PATTERNS = {
    "HbA1c": re.compile(r"hba1c[:\s]*([\d.]+)\s*%?", re.IGNORECASE),
    "fasting glucose": re.compile(r"fasting\s+(?:blood\s+)?glucose[:\s]*([\d.]+)", re.IGNORECASE),
    "total cholesterol": re.compile(r"(?:total\s+)?cholesterol[:\s]*([\d.]+)", re.IGNORECASE),
}


def _scan_report_for_values(report_context: str) -> dict:
    found = {}
    if not report_context:
        return found
    for label, pattern in _LAB_PATTERNS.items():
        m = pattern.search(report_context)
        if m:
            found[label] = m.group(1)
    return found


def _format_trend_context(trend_context: dict | None) -> str:
    if not trend_context:
        return ""
    requested_days = trend_context.get("requested_days", 30)
    actual_days = trend_context.get("actual_data_span_days", 0)
    if not trend_context.get("has_real_data"):
        return (
            f"Trends tab ({requested_days}-day range): no real CGM readings are stored "
            "for this period yet."
        )
    metrics = trend_context.get("metrics") or {}
    return (
        f"Trends tab ({requested_days}-day range; {actual_days} day(s) of real data; "
        f"{metrics.get('n_readings', 0)} readings): time in range "
        f"{metrics.get('tir_pct')}%, above range {metrics.get('tar_pct')}%, below range "
        f"{metrics.get('tbr_pct')}%, mean glucose {metrics.get('mean_mgdl')} mg/dL, "
        f"GMI {metrics.get('gmi_pct')}%, variability CV {metrics.get('cv_pct')}% "
        f"({metrics.get('cv_flag', 'unknown')})."
    )


# Small-talk patterns for the no-LLM-key fallback — kept genuinely small
# (greetings, "how are you", identity, thanks, goodbye) rather than trying
# to be a general chit-chat bot. Order matters: checked before any clinical
# keyword branch, so "hey, how's it going" doesn't get misread as a symptom
# question just because some word overlaps.
_GREETING_RE = re.compile(r"^(hi+|hii+|hey+|hello+|yo|sup|howdy|good\s*(morning|afternoon|evening|night))\b")
_HOW_ARE_YOU_RE = re.compile(r"how\s*(are|r)\s*(you|u)\b|how'?s\s*it\s*going|how\s*are\s*things")
_NAME_RE = re.compile(r"what'?s?\s*your\s*name|who\s*are\s*you\b")
_THANKS_RE = re.compile(r"^(thanks|thank\s*you|thx|ty)[\s!.,]*$")
_BYE_RE = re.compile(r"^(bye|goodbye|see\s*ya|see\s*you|later|cya)[\s!.,]*$")

# Triggers GlucoGuide's real self-check — "is everything working", "check
# the app", "is emergency shield working", etc. Deliberately a bit broad
# since there's no harm in over-triggering a genuine status check.
_SELF_CHECK_RE = re.compile(
    r"(is\s+(everything|the\s*app|madhujay|glucoguide|emergency\s*shield)\s+(working|ok|okay|fine|healthy|alright)"
    r"|check\s+(the\s*)?(app|system|status|emergency\s*shield)"
    r"|system\s+status|app\s+status|health\s*check"
    r"|is\s+emergency\s+shield\s+(on|active|running)|is\s+(my\s+)?cgm\s+connected)",
    re.IGNORECASE,
)

_GREETING_REPLIES = [
    "Hey! How are you feeling today — and how can I help with your glucose or meals?",
    "Hi there! What's on your mind — a dose question, a meal, or just checking in?",
    "Hello! I'm here whenever you want to talk through your glucose, meals, or anything diabetes-related.",
]
_HOW_ARE_YOU_REPLIES = [
    "Doing well, thanks for asking! More importantly — how are you doing today, and how's your glucose been?",
    "I'm good! How about you — anything on your mind about your readings or routine today?",
]


def _small_talk_reply(q: str) -> str | None:
    import random
    # Greeting check requires the message to be SHORT (<=5 words) so a real
    # clinical question that happens to open with "hey"/"hi" — e.g. "hey, my
    # lunch is delayed, should I adjust my dose?" — still falls through to
    # the actual clinical branches below instead of getting swallowed as
    # small talk. Caught this exact case while testing before shipping it.
    if _GREETING_RE.match(q) and len(q.split()) <= 5:
        return random.choice(_GREETING_REPLIES)
    if _HOW_ARE_YOU_RE.search(q):
        return random.choice(_HOW_ARE_YOU_REPLIES)
    if _NAME_RE.search(q):
        return "I'm GlucoGuide, your diabetes assistant inside MadhuJay. I'm here to help with dosing questions, meals, your glucose trends, and anything else diabetes-related."
    if _THANKS_RE.match(q):
        return "You're welcome! Let me know if anything else comes up."
    if _BYE_RE.match(q):
        return "Take care! I'll be here if you need anything."
    return None


def _rule_based(message: str, isf: float, cir: float, report_context: str = "",
                current_glucose: dict | None = None, patient_id: str | None = None,
                trend_context: dict | None = None) -> dict:
    q = message.lower().strip()
    values = _scan_report_for_values(report_context)

    # ---- small talk — a diabetes assistant shouldn't go robotic on "hey" ----
    small_talk = _small_talk_reply(q)
    if small_talk:
        return {"reply": small_talk, "source": "rule-based fallback (no LLM key configured)"}

    # ---- app self-check — GlucoGuide actually inspecting the backend, not
    # just answering from static text. Works even without an LLM key, since
    # this calls the real Python check directly rather than needing the
    # model to decide to use a tool. ----
    if _SELF_CHECK_RE.search(q) and patient_id:
        report = self_check.run_self_check(patient_id=patient_id)
        return {"reply": self_check.summarize_for_chat(report),
                "source": "live app self-check (rule-based — no LLM key configured)"}

    # a live reading was actually fetched (not demo) and the question is
    # asking about "now" — answer directly from it rather than the generic
    # branches below, since this is the one case the rule-based fallback
    # can genuinely ground in something real without an LLM.
    if current_glucose and not current_glucose.get("demo", True) and \
       any(w in q for w in ["now", "current", "right now", "currently"]):
        mgdl = current_glucose.get("mgdl")
        trend = current_glucose.get("trend", "steady")
        return {
            "reply": f"Your current glucose is {mgdl} mg/dL and {trend}. "
                     f"{'That is within your 70-180 target range.' if mgdl and 70<=mgdl<=180 else 'Keep an eye on this and treat per your usual protocol if it keeps trending that way.'}",
            "source": "your live CGM reading (rule-based fallback — no LLM key configured)",
        }

    if any(term in q for term in (
        "trend", "time in range", "gmi", "variability", "glucose history",
        "last 7 days", "last 30 days", "last 60 days", "last 90 days",
    )):
        trend_summary = _format_trend_context(trend_context)
        if trend_context and trend_context.get("has_real_data"):
            return {
                "reply": f"From your Trends tab: {trend_summary} These metrics summarize your stored CGM data, not a diagnosis.",
                "source": "your CGM trend data (Trends tab)",
            }
        return {
            "reply": "I don't have real CGM readings stored for the selected Trends-tab period yet. Connect your CGM and use Live Monitor; once readings are collected, ask me again and I'll summarize the same metrics shown in Trends.",
            "source": "your Trends tab (no stored readings for this range)",
        }

    if "delay" in q or ("lunch" in q and "adjust" in q):
        reduction = round(1 * (isf / cir) * 0.9, 1)
        return {
            "reply": f"Based on your ISF of {isf} and CIR of {cir}, delaying by ~1 hour means "
                     f"reducing your next bolus by roughly {reduction}U and watching for readings "
                     f"under 90 mg/dL. Recheck in 45 minutes.",
            "source": "rule-based fallback (no LLM key configured)",
        }
    if "forgot" in q or "missed" in q:
        return {
            "reply": f"If it's been under 2 hours since the meal, a corrective mini-bolus using your "
                     f"CIR of {cir} is usually reasonable. Past 2 hours, correct from current BG using "
                     f"your ISF of {isf} instead, to avoid stacking insulin.",
            "source": "rule-based fallback (no LLM key configured)",
        }
    if "exercise" in q or "run" in q or "workout" in q:
        return {
            "reply": "Moderate activity within 90 minutes of a bolus raises hypo risk — consider a "
                     "10-20% temporary basal reduction or 10-15g fast carb before starting, and keep "
                     "alerts on for 2 hours after.",
            "source": "rule-based fallback (no LLM key configured)",
        }
    if any(w in q for w in ["low", "hypo", "shaky", "emergency"]):
        return {
            "reply": "If you're feeling low symptoms now: take 15g fast-acting carbs, recheck in 15 "
                     "minutes, repeat if still under 70. If you can't keep anything down, use the "
                     "Emergency Shield panel.",
            "source": "rule-based fallback (no LLM key configured)",
        }
    if ("hba1c" in q or "a1c" in q) and "HbA1c" in values:
        return {
            "reply": f"Your most recently uploaded report shows an HbA1c of {values['HbA1c']}%. "
                     f"Bring this to your next appointment to discuss whether your targets or "
                     f"medication need adjusting.",
            "source": "your uploaded report (rule-based fallback — no LLM key configured)",
        }
    if "cholesterol" in q and "total cholesterol" in values:
        return {
            "reply": f"Your uploaded report shows total cholesterol at {values['total cholesterol']} mg/dL. "
                     f"Diabetes and cholesterol management are closely linked — worth discussing with your doctor.",
            "source": "your uploaded report (rule-based fallback — no LLM key configured)",
        }
    return {
        "reply": f"I can help reason through insulin timing, meals, and glucose trends against your "
                 f"stored profile (ISF {isf}, CIR {cir}). Tell me more about timing, your current "
                 f"reading, or what changed from your routine.",
        "source": "rule-based fallback (no LLM key configured)",
    }


CHECK_APP_HEALTH_TOOL = {
    "name": "check_app_health",
    "description": (
        "Runs a REAL, live inspection of the MadhuJay backend and this patient's own "
        "connections: database reachability, whether the reasoning LLM is configured, "
        "whether the background CGM poller is alive and current, whether the Libre "
        "connection is returning real readings rather than demo data, and — "
        "specifically — whether Emergency Shield's detection pipeline would actually "
        "catch a real low glucose event right now. Use this whenever the patient asks "
        "if the app, a specific feature, or Emergency Shield is working correctly."
    ),
    "input_schema": {"type": "object", "properties": {}, "required": []},
}


def _call_anthropic(message: str, isf: float, cir: float, report_context: str = "",
                    history: list[dict] | None = None, current_glucose: dict | None = None,
                    patient_id: str | None = None,
                    trend_context: dict | None = None) -> dict:
    import anthropic  # pip install anthropic  (>=0.39 for the web_search tool)
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    # Real multi-turn memory: replay the session's prior messages back to the
    # model before the new question, the same way Claude's/ChatGPT's own UI
    # works — this is what lets GlucoGuide reference something said earlier
    # in THIS conversation ("you mentioned you're vegetarian a minute ago").
    messages = []
    for m in (history or []):
        if m["role"] in ("user", "assistant"):
            messages.append({"role": m["role"], "content": m["content"]})

    user_content = f"Patient ISF={isf}, CIR={cir}."
    if current_glucose and current_glucose.get("mgdl") is not None:
        tag = " (demo data — no real CGM connected yet)" if current_glucose.get("demo", True) else " (live, real reading)"
        user_content += (f"\n\nCurrent glucose reading: {current_glucose['mgdl']} mg/dL, "
                         f"trend: {current_glucose.get('trend','unknown')}{tag}.")
    if report_context:
        user_content += f"\n\nContext from the patient's own uploaded reports/prescriptions:\n{report_context}"
    trend_summary = _format_trend_context(trend_context)
    if trend_summary:
        user_content += f"\n\nReal CGM trend data from the Trends tab:\n{trend_summary}"
    user_content += f"\n\nQuestion: {message}"
    messages.append({"role": "user", "content": user_content})

    tools = [{"type": "web_search_20250305", "name": "web_search"}, CHECK_APP_HEALTH_TOOL]

    resp = client.messages.create(
        model="claude-sonnet-5", max_tokens=800, system=SYSTEM_PROMPT,
        messages=messages, tools=tools,
    )

    # If the model decided to call check_app_health, actually execute the
    # real Python check, hand the result back as a tool_result, and let the
    # model produce its final answer grounded in that real data. Capped at
    # one round — this app only has the one custom tool, so one round-trip
    # is always enough.
    if resp.stop_reason == "tool_use":
        tool_call = next((b for b in resp.content if b.type == "tool_use" and b.name == "check_app_health"), None)
        if tool_call:
            report = self_check.run_self_check(patient_id=patient_id)
            tool_result_text = self_check.summarize_for_chat(report)
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": tool_call.id, "content": tool_result_text}
            ]})
            resp = client.messages.create(
                model="claude-sonnet-5", max_tokens=800, system=SYSTEM_PROMPT,
                messages=messages, tools=tools,
            )
            reply_text = "\n".join(block.text for block in resp.content if block.type == "text")
            return {"reply": reply_text, "source": "Claude Sonnet 5 (checked live app status)"}

    # A response can contain multiple content blocks when web search was
    # used (search calls + results interleaved with text) — concatenate
    # only the actual text blocks for the reply shown to the patient.
    reply_text = "\n".join(block.text for block in resp.content if block.type == "text")
    used_search = any(getattr(block, "type", "") in ("server_tool_use", "web_search_tool_result")
                      for block in resp.content)
    source = "Claude Sonnet 5" + (" (searched the web)" if used_search else "")
    return {"reply": reply_text, "source": source}


def answer_question(message: str, isf: float = 40, cir: float = 12, report_context: str = "",
                    history: list[dict] | None = None, current_glucose: dict | None = None,
                    patient_id: str | None = None,
                    trend_context: dict | None = None) -> dict:
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return _call_anthropic(message, isf, cir, report_context, history, current_glucose,
                                   patient_id, trend_context)
        except Exception as e:  # noqa: BLE001 — fall back rather than 500 the request
            fallback = _rule_based(message, isf, cir, report_context, current_glucose,
                                   patient_id, trend_context)
            fallback["source"] += f" (LLM call failed: {e})"
            return fallback
    # The rule-based fallback only reasons over the CURRENT message, not the
    # whole conversation history — genuine multi-turn memory needs the real
    # LLM path above; this is an honest limit, not a bug, of the no-key mode.
    return _rule_based(message, isf, cir, report_context, current_glucose,
                       patient_id, trend_context)


def generate_cgm_report_summary(days: int, metrics: dict, actual_data_span_days: float) -> str:
    """Generate a clinician-facing summary grounded only in stored CGM metrics."""
    if not metrics.get("n_readings"):
        return f"No real Libre glucose readings are available for the selected {days}-day period."

    metrics_json = json.dumps({
        "requested_days": days,
        "actual_data_span_days": actual_data_span_days,
        **metrics,
    }, sort_keys=True)
    if not os.getenv("ANTHROPIC_API_KEY"):
        return (
            f"Over the selected {days}-day period, {metrics['n_readings']} stored Libre readings "
            f"had a mean glucose of {metrics['mean_mgdl']} mg/dL. Time in range (70-180 mg/dL) "
            f"was {metrics['tir_pct']}%, time above range was {metrics['tar_pct']}%, and time "
            f"below range was {metrics['tbr_pct']}%. Estimated GMI was {metrics['gmi_pct']}% "
            f"and glucose variability was {metrics['cv_pct']}% ({metrics['cv_flag']}). "
            "This is a metric-based summary; an LLM summary was not generated because no API key is configured."
        )

    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    response = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=350,
        system=(
            "Write a concise, neutral CGM report summary for a treating clinician. "
            "Use only the supplied aggregate data; do not diagnose or recommend treatment. "
            "Mention data coverage and important limitations."
        ),
        messages=[{
            "role": "user",
            "content": f"Summarize these Libre CGM metrics for a clinician:\n{metrics_json}",
        }],
    )
    summary = "\n".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ).strip()
    if not summary:
        raise RuntimeError("The report summary service returned no text.")
    return summary


def generate_session_title(first_message: str) -> str:
    """A short label for the sidebar — uses the LLM if available for a
    genuinely good title, otherwise a simple truncation of the first message
    (still functional, just less polished)."""
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
            resp = client.messages.create(
                model="claude-sonnet-5", max_tokens=20,
                messages=[{"role": "user", "content":
                          f"Give a short 3-6 word title (no quotes, no punctuation at the end) "
                          f"for a chat that starts with: \"{first_message}\""}],
            )
            title = resp.content[0].text.strip().strip('"')
            if title:
                return title[:80]
        except Exception:
            pass
    trimmed = first_message.strip()
    return (trimmed[:47] + "…") if len(trimmed) > 47 else (trimmed or "New chat")