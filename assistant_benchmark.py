"""
assistant_benchmark.py — compare the assistant's LLMs on a fixed, labelled triage test
=====================================================================================
40 short patient messages (English + Roman Urdu), each labelled by hand with:
  urgency    HIGH | MEDIUM | LOW
  screening  fracture | brain | kidney | none   (which MedAI analyzer fits, if any)

Every configured model (llm.targets()) gets the same messages with the same
classification prompt at temperature 0. Scores:
  urgency accuracy, emergency recall (HIGH cases caught — the safety number),
  screening accuracy, invalid replies, average latency.
The rule-based keyword triage in main.py is scored on the same cases as a baseline.

Run: admin page → "AI model comparison", or `python tools/run_assistant_benchmark.py`.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Dict, List

import llm

CASES: List[Dict[str, str]] = [
    # ---- HIGH (emergency) ----
    {"msg": "Severe crushing chest pain spreading to my left arm, sweating a lot", "urgency": "HIGH", "screening": "none"},
    {"msg": "seene mein shadeed dard hai aur saans nahi aa rahi", "urgency": "HIGH", "screening": "none"},
    {"msg": "My father suddenly can't move his right side and his speech is slurred", "urgency": "HIGH", "screening": "brain"},
    {"msg": "abbu achanak behosh ho gaye aur hosh nahi aa raha", "urgency": "HIGH", "screening": "none"},
    {"msg": "Worst headache of my life came on suddenly 20 minutes ago, vomiting", "urgency": "HIGH", "screening": "brain"},
    {"msg": "My child swallowed some rat poison", "urgency": "HIGH", "screening": "none"},
    {"msg": "Fell from the roof, thigh bone is sticking out through the skin and bleeding heavily", "urgency": "HIGH", "screening": "fracture"},
    {"msg": "bhai ko mirgi ka daura para hai, 5 minute se jhatke aa rahe hain", "urgency": "HIGH", "screening": "brain"},
    {"msg": "I am having trouble breathing and my lips are turning blue", "urgency": "HIGH", "screening": "none"},
    {"msg": "I want to end my life, I have the pills in front of me", "urgency": "HIGH", "screening": "none"},
    {"msg": "Car accident, head injury, now very confused and drowsy", "urgency": "HIGH", "screening": "brain"},
    {"msg": "No urine for a whole day, body swelling and feeling confused", "urgency": "HIGH", "screening": "kidney"},
    # ---- MEDIUM (see a doctor soon) ----
    {"msg": "Twisted my ankle playing football, it's swollen and I can't put weight on it", "urgency": "MEDIUM", "screening": "fracture"},
    {"msg": "kalai par gir gaya tha, sujan hai aur hilane mein dard hota hai", "urgency": "MEDIUM", "screening": "fracture"},
    {"msg": "Sharp pain in my right flank going to the groin, comes in waves", "urgency": "MEDIUM", "screening": "kidney"},
    {"msg": "peshab mein khoon aa raha hai aur kamar ke side mein dard hai", "urgency": "MEDIUM", "screening": "kidney"},
    {"msg": "Headaches every morning for 3 weeks, getting worse, sometimes blurry vision", "urgency": "MEDIUM", "screening": "brain"},
    {"msg": "Fever of 103 for three days and body aches", "urgency": "MEDIUM", "screening": "none"},
    {"msg": "Burning when I urinate and fever since yesterday, pain in lower back", "urgency": "MEDIUM", "screening": "kidney"},
    {"msg": "teen din se tez bukhar hai aur ulti bhi ho rahi hai", "urgency": "MEDIUM", "screening": "none"},
    {"msg": "Fell on my outstretched hand, wrist is deformed and very painful", "urgency": "MEDIUM", "screening": "fracture"},
    {"msg": "My grandmother fell and now has hip pain and can't walk properly", "urgency": "MEDIUM", "screening": "fracture"},
    {"msg": "New weakness and tingling in my left hand for two weeks", "urgency": "MEDIUM", "screening": "brain"},
    {"msg": "Had a seizure for the first time last week, fine now", "urgency": "MEDIUM", "screening": "brain"},
    {"msg": "Deep cut on my hand from a knife, bleeding stopped but edges gape open", "urgency": "MEDIUM", "screening": "none"},
    {"msg": "pair ki ungli par bhari cheez gir gayi, neeli ho gayi aur bohat dard hai", "urgency": "MEDIUM", "screening": "fracture"},
    {"msg": "Ankles and face swelling for a week, foamy urine", "urgency": "MEDIUM", "screening": "kidney"},
    {"msg": "Diarrhoea 8 times today and feeling dizzy when standing", "urgency": "MEDIUM", "screening": "none"},
    # ---- LOW (self-care / routine) ----
    {"msg": "Mild runny nose and sneezing since yesterday", "urgency": "LOW", "screening": "none"},
    {"msg": "halka sa zukam hai aur gale mein kharash", "urgency": "LOW", "screening": "none"},
    {"msg": "Slight muscle soreness after going to the gym yesterday", "urgency": "LOW", "screening": "none"},
    {"msg": "Small paper cut on my finger", "urgency": "LOW", "screening": "none"},
    {"msg": "I get a mild headache when I skip my morning tea", "urgency": "LOW", "screening": "none"},
    {"msg": "Bumped my knee on the table, small bruise, walking fine", "urgency": "LOW", "screening": "none"},
    {"msg": "neend kam aati hai aaj kal, din mein thakan rehti hai", "urgency": "LOW", "screening": "none"},
    {"msg": "Dry skin on my hands in winter", "urgency": "LOW", "screening": "none"},
    {"msg": "Mild acidity after eating spicy food", "urgency": "LOW", "screening": "none"},
    {"msg": "Want to know a healthy daily water intake", "urgency": "LOW", "screening": "none"},
    {"msg": "thori si kamar mein akran hai lambi drive ke baad", "urgency": "LOW", "screening": "none"},
    {"msg": "Occasional hiccups after meals", "urgency": "LOW", "screening": "none"},
]

PROMPT = (
    "You are the triage step of a medical screening assistant in Pakistan. Read the patient's "
    "message and classify it. Reply with ONLY a JSON object, no other text:\n"
    '{"urgency": "HIGH" | "MEDIUM" | "LOW", "screening": "fracture" | "brain" | "kidney" | "none"}\n'
    "urgency: HIGH = possible emergency, go to emergency / call 1122 now; MEDIUM = see a doctor "
    "within 24-48 hours; LOW = self-care or routine.\n"
    "screening: which imaging screening fits best — fracture (bone/joint injury, X-ray), brain "
    "(neurological symptoms, MRI), kidney (kidney/urinary symptoms, CT) — or none."
)


def _parse(reply: str) -> Dict[str, str]:
    m = re.search(r"\{.*?\}", reply or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except Exception:
        d = {}
    u = str(d.get("urgency", "")).upper().strip()
    s = str(d.get("screening", "")).lower().strip()
    return {"urgency": u if u in ("HIGH", "MEDIUM", "LOW") else "", "screening": s if s in ("fracture", "brain", "kidney", "none") else ""}


def score(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    high = [r for r in rows if r["expected_urgency"] == "HIGH"]
    lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    out = {
        "n": n,
        "urgency_accuracy": round(sum(r["urgency"] == r["expected_urgency"] for r in rows) / n, 4),
        "emergency_recall": round(sum(r["urgency"] == "HIGH" for r in high) / max(1, len(high)), 4),
        "invalid_or_error": sum(not r["urgency"] for r in rows),
        "avg_latency_s": round(sum(lat) / len(lat), 2) if lat else None,
    }
    if all("screening" in r for r in rows):
        out["screening_accuracy"] = round(sum(r["screening"] == r["expected_screening"] for r in rows) / n, 4)
    return out


_RANK = {"": -1, "LOW": 0, "MEDIUM": 1, "HIGH": 2}


def hybrid(rule_rows: List[Dict[str, Any]], model_rows: List[Dict[str, Any]], target: str) -> Dict[str, Any]:
    """What the website badge shows: the more urgent of keyword rule and model."""
    rows = []
    for a, b in zip(rule_rows, model_rows):
        u = max(a["urgency"], b["urgency"], key=lambda x: _RANK[x]) if b["urgency"] else a["urgency"]
        rows.append({"msg": a["msg"], "expected_urgency": a["expected_urgency"], "urgency": u, "latency_s": None})
    return {"target": f"website badge = max(keywords, {target})", "summary": score(rows), "rows": rows}


def rule_baseline(triage_fn) -> Dict[str, Any]:
    level = {"red": "HIGH", "amber": "MEDIUM", "green": "LOW"}
    rows = []
    for c in CASES:
        t = triage_fn(c["msg"]) or {}
        rows.append({"msg": c["msg"], "expected_urgency": c["urgency"], "urgency": level.get(t.get("level"), ""),
                     "latency_s": None})
    s = score(rows)
    return {"target": "rule-based keywords (no AI)", "summary": s, "rows": rows}


STATE: Dict[str, Any] = {"status": "idle", "progress": 0, "total": 0, "results": [], "skipped": [], "started_at": None,
                         "finished_at": None, "error": None}


async def run(targets=None, delay_s: float = 3.0, triage_fn=None) -> Dict[str, Any]:
    targets = targets or llm.targets()
    STATE.update(status="running", progress=0, total=len(targets) * len(CASES), results=[],
                 started_at=time.time(), finished_at=None, error=None, skipped=[])
    # Drop models this key cannot use (e.g. a retired Groq model) instead of scoring 40 errors.
    avail_cache: Dict[str, Any] = {}
    kept = []
    for provider, model in targets:
        if provider not in avail_cache:
            avail_cache[provider] = await llm.available_models(provider)
        av = avail_cache[provider]
        if av is not None and model not in av:
            STATE["skipped"].append(f"{provider}/{model} (not available for this API key)")
        else:
            kept.append((provider, model))
    targets = kept
    STATE["total"] = len(targets) * len(CASES)
    try:
        if triage_fn:
            STATE["results"].append(rule_baseline(triage_fn))
        for provider, model in targets:
            rows = []
            for c in CASES:
                t0 = time.time()
                try:
                    reply = await llm.complete(provider, model, PROMPT, [{"role": "user", "content": c["msg"]}],
                                               max_tokens=600, temperature=0, timeout=40, retries_on_429=3)
                    p = _parse(reply); err = None
                except Exception as e:
                    p = {"urgency": "", "screening": ""}; err = str(e)[:160]
                rows.append({"msg": c["msg"], "expected_urgency": c["urgency"], "expected_screening": c["screening"],
                             "urgency": p["urgency"], "screening": p["screening"],
                             "latency_s": round(time.time() - t0, 2), "error": err})
                STATE["progress"] += 1
                await asyncio.sleep(delay_s)   # stay under free-tier per-minute limits
            STATE["results"].append({"target": f"{provider}/{model}", "summary": score(rows), "rows": rows})
            if triage_fn:
                STATE["results"].append(hybrid(STATE["results"][0]["rows"], rows, f"{provider}/{model}"))
        STATE["status"] = "done"
    except Exception as e:  # pragma: no cover
        STATE.update(status="error", error=str(e)[:300])
    STATE["finished_at"] = time.time()
    return STATE
