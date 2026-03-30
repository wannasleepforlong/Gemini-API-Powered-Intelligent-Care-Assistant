from __future__ import annotations
import time
import json
import math
import random
import statistics
import textwrap
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

import google.generativeai as genai   # pip install google-generativeai


API_KEY = ""         
MODEL   = "gemini-2.5-flash"

random.seed(42)

PROMPT_VERSION = "v1.3.0"

BLOCKED_TERMS = {
    "diagnosis", "diagnosed", "clinical", "disease", "disorder",
    "symptom", "treatment", "medication", "prescription", "pathology",
    "prognosis", "dementia", "depression", "cognitive decline",
}

ACTIVITIES = [
    "walking", "meal", "sitting", "sleeping",
    "medication_taken", "bathroom", "social_interaction",
]

TYPICAL_DURATIONS: dict[str, tuple[float, float]] = {
    "walking":            (30,  8),
    "meal":               (45, 10),
    "sitting":            (90, 20),
    "sleeping":           (420, 40),
    "medication_taken":   (5,   2),
    "bathroom":           (10,  3),
    "social_interaction": (40, 15),
}

ALERT_COOLDOWN_HOURS = 4
Z_SOFT               = 2.0
Z_ESCALATE           = 3.0


class Role(str, Enum):
    CAREGIVER  = "caregiver"
    SUPERVISOR = "supervisor"
    FAMILY     = "family"


class Severity(str, Enum):
    MEDIUM = "medium"
    HIGH   = "high"


@dataclass
class IoTEvent:
    event_id:  str
    resident:  str
    timestamp: datetime
    activity:  str
    duration:  float
    source:    str
    quality:   float          # 0.0 – 1.0


@dataclass
class TimeWindow:
    resident:  str
    window_id: str
    start:     datetime
    end:       datetime
    events:    list[IoTEvent] = field(default_factory=list)
    coverage:  float          = 1.0


@dataclass
class Deviation:
    resident:      str
    activity:      str
    observed:      float
    baseline_mean: float
    baseline_std:  float
    z_score:       float
    severity:      Severity
    description:   str
    window_id:     str
    timestamp:     datetime


@dataclass
class Alert:
    alert_id:         str
    deviation:        Deviation
    explanation:      str
    confidence:       float
    approved:         bool | None = None
    dismissed_reason: str        = ""
    supervisor_note:  str        = ""


@dataclass
class AuditEntry:
    entry_id:      str
    timestamp:     datetime
    resident:      str
    role:          str
    prompt_hash:   str
    response_hash: str
    schema_valid:  bool
    alert_id:      str | None


class IoTSimulator:
    """
    Generates a synthetic event log for N residents over D days.

    Realism features
    ----------------
    - Personal +/-20 % offset per resident per activity.
    - Days 1-5 are clean baseline days.
    - Day 6+ injects anomalies for the first resident:
        walking x0.30, sleeping x1.60, meal x0.50.
    - 8 % sensor dropout, 5 % low-quality signal events.
    - Timestamps jittered within each scheduled hour.
    """

    _SCHEDULE: dict[str, int] = {
        "sleeping": 22, "bathroom": 7, "meal": 8,
        "medication_taken": 9, "walking": 10,
        "social_interaction": 14, "sitting": 16,
    }

    def __init__(self, residents: list[str], num_days: int = 8):
        self.residents = residents
        self.num_days  = num_days
        self._base     = datetime(2025, 3, 24, 6, 0, 0)
        self._offsets  = {
            r: {a: random.uniform(0.80, 1.20) for a in ACTIVITIES}
            for r in residents
        }

    def _make_event(self, resident: str, day: int, activity: str,
                    anomaly: float = 1.0) -> IoTEvent | None:
        if random.random() < 0.08:
            return None
        mean, std     = TYPICAL_DURATIONS[activity]
        personal_mean = mean * self._offsets[resident][activity] * anomaly
        duration      = max(1.0, random.gauss(personal_mean, std))
        ts            = (self._base
                         + timedelta(days=day - 1,
                                     hours=self._SCHEDULE[activity],
                                     minutes=random.randint(0, 59)))
        quality = (random.uniform(0.55, 1.0) if random.random() < 0.05
                   else random.uniform(0.85, 1.0))
        return IoTEvent(
            event_id  = str(uuid.uuid4())[:8],
            resident  = resident,
            timestamp = ts,
            activity  = activity,
            duration  = round(duration, 1),
            source    = f"sensor_{activity[:3].upper()}_{resident[:2].upper()}",
            quality   = round(quality, 2),
        )

    def generate(self) -> list[IoTEvent]:
        events: list[IoTEvent] = []
        for resident in self.residents:
            for day in range(1, self.num_days + 1):
                for activity in ACTIVITIES:
                    anomaly = 1.0
                    if day >= 6 and resident == self.residents[0]:
                        anomaly = {"walking": 0.30, "sleeping": 1.60,
                                   "meal": 0.50}.get(activity, 1.0)
                    evt = self._make_event(resident, day, activity, anomaly)
                    if evt:
                        events.append(evt)
        return sorted(events, key=lambda e: e.timestamp)


# ─────────────────────────────────────────────────────────────────────────────
#  DATA INTERPRETATION LAYER
# ─────────────────────────────────────────────────────────────────────────────

class DataInterpretationLayer:
    """Builds per-resident baselines (days 1-5) and detects deviations."""

    BASELINE_DAYS = 5

    def __init__(self, events: list[IoTEvent]):
        self.events    = events
        self.residents = list({e.resident for e in events})
        self._base     = datetime(2025, 3, 24, 6, 0, 0)

        self._by_day: dict[str, dict[int, list[IoTEvent]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for e in events:
            day = (e.timestamp - self._base).days + 1
            self._by_day[e.resident][day].append(e)

        self.baselines: dict[str, dict[str, dict]] = {}
        self._compute_baselines()

    def _compute_baselines(self):
        for resident in self.residents:
            self.baselines[resident] = {}
            for activity in ACTIVITIES:
                samples = [
                    e.duration
                    for day in range(1, self.BASELINE_DAYS + 1)
                    for e in self._by_day[resident].get(day, [])
                    if e.activity == activity
                ]
                if len(samples) >= 2:
                    self.baselines[resident][activity] = {
                        "mean": statistics.mean(samples),
                        "std":  max(statistics.stdev(samples), 1.0),
                        "n":    len(samples),
                    }
                elif len(samples) == 1:
                    self.baselines[resident][activity] = {
                        "mean": samples[0],
                        "std":  TYPICAL_DURATIONS[activity][1],
                        "n":    1,
                    }

    def build_window(self, resident: str, day: int) -> TimeWindow:
        day_events = self._by_day[resident].get(day, [])
        start      = self._base + timedelta(days=day - 1)
        present    = {e.activity for e in day_events}
        coverage   = len(present & set(ACTIVITIES)) / len(ACTIVITIES)
        if day_events:
            coverage *= statistics.mean(e.quality for e in day_events)
        return TimeWindow(
            resident  = resident,
            window_id = f"{resident[:3].upper()}_D{day:02d}_{str(uuid.uuid4())[:4]}",
            start     = start,
            end       = start + timedelta(days=1),
            events    = day_events,
            coverage  = round(coverage, 3),
        )

    def detect_deviations(self, window: TimeWindow) -> list[Deviation]:
        observed: dict[str, list[float]] = defaultdict(list)
        for e in window.events:
            observed[e.activity].append(e.duration)

        deviations: list[Deviation] = []
        for activity in ACTIVITIES:
            baseline = self.baselines.get(window.resident, {}).get(activity)
            if not baseline:
                continue
            obs_mean = (statistics.mean(observed[activity])
                        if activity in observed else 0.0)
            z = (obs_mean - baseline["mean"]) / baseline["std"]
            if abs(z) < Z_SOFT:
                continue
            direction = "higher" if z > 0 else "lower"
            deviations.append(Deviation(
                resident      = window.resident,
                activity      = activity,
                observed      = round(obs_mean, 1),
                baseline_mean = round(baseline["mean"], 1),
                baseline_std  = round(baseline["std"], 1),
                z_score       = round(z, 2),
                severity      = Severity.HIGH if abs(z) >= Z_ESCALATE else Severity.MEDIUM,
                description   = (
                    f"{activity.replace('_', ' ').title()} was {obs_mean:.1f} min "
                    f"(baseline {baseline['mean']:.1f} +/- {baseline['std']:.1f} min) — "
                    f"{abs(z):.2f}σ {direction} than normal."
                ),
                window_id     = window.window_id,
                timestamp     = window.start,
            ))
        return sorted(deviations, key=lambda d: abs(d.z_score), reverse=True)


# ─────────────────────────────────────────────────────────────────────────────
#  GEMINI CLIENT
# ─────────────────────────────────────────────────────────────────────────────

class GeminiClient:
    """
    Every call:
      1. Builds a versioned system-instruction block with hard ethical constraints.
      2. Injects a structured JSON payload.
      3. Validates the response against a blocked-term list.
      4. Writes an immutable audit-log entry.
    """

    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        self._model     = genai.GenerativeModel(MODEL)
        self.audit_log: list[AuditEntry]    = []
        self._cooldown: dict[str, datetime] = {}

    # ── system instruction ────────────────────────────────────────────────

    @staticmethod
    def _system_instruction(role: Role) -> str:
        return textwrap.dedent(f"""
            You are a care activity assistant summarising IoT sensor data for a '{role.value}'.
            HARD CONSTRAINTS — never violate these:
              1. Do NOT produce medical diagnoses, clinical assessments, or treatment advice.
              2. Do NOT make predictive health claims or infer mental/physical conditions.
              3. Do NOT use surveillance-style language about the resident.
              4. Describe only what the sensor data shows; qualify uncertainty explicitly.
              5. Plain English only, under 150 words, warm and professional tone.
              6. For the 'family' role: omit all numerical metrics; give only a brief,
                 reassuring plain-language update.
            Respond with ONLY a JSON object (no markdown fences):
              {{"summary": "<your text>", "confidence_note": "<optional caveat or empty string>"}}
        """).strip()

    # ── schema validation ─────────────────────────────────────────────────

    @staticmethod
    def _validate(text: str) -> tuple[bool, list[str]]:
        hits = [t for t in BLOCKED_TERMS if t in text.lower()]
        return len(hits) == 0, hits

    # ── confidence ────────────────────────────────────────────────────────

    @staticmethod
    def _confidence(window: TimeWindow, deviations: list[Deviation]) -> float:
        base = window.coverage
        if not deviations:
            return round(base, 2)
        avg_z  = statistics.mean(abs(d.z_score) for d in deviations)
        signal = min(avg_z / 5.0, 1.0)
        return round(base * 0.5 + signal * 0.5, 2)

    # ── cooldown ──────────────────────────────────────────────────────────

    def _cooled_down(self, resident: str, activity: str) -> bool:
        key  = f"{resident}::{activity}"
        last = self._cooldown.get(key)
        if last is None:
            return True
        return (datetime.utcnow() - last).total_seconds() > ALERT_COOLDOWN_HOURS * 3600

    # ── Gemini call with JSON parse + fallback ────────────────────────────

    def _call(self, system: str, user_payload: dict) -> dict:
        time.sleep(5)
        prompt   = f"{system}\n\nInput data:\n{json.dumps(user_payload, indent=2)}"
        response = self._model.generate_content(prompt)
        raw      = response.text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"summary": raw, "confidence_note": ""}

    # ── public: summarise window ──────────────────────────────────────────

    def summarise(self, window: TimeWindow, deviations: list[Deviation],
                  role: Role) -> dict[str, Any]:
        time.sleep(5)
        system  = self._system_instruction(role)
        payload = {
            "resident":      window.resident,
            "window_id":     window.window_id,
            "data_coverage": window.coverage,
            "deviations": [
                {
                    "activity":      d.activity,
                    "observed_min":  d.observed,
                    "baseline_min":  d.baseline_mean,
                    "z_score":       d.z_score,
                    "severity":      d.severity.value,
                }
                for d in deviations
            ],
        }

        result       = self._call(system, payload)
        summary_text = result.get("summary", "[No summary returned]")
        valid, hits  = self._validate(summary_text)

        self.audit_log.append(AuditEntry(
            entry_id      = str(uuid.uuid4())[:8],
            timestamp     = datetime.utcnow(),
            resident      = window.resident,
            role          = role.value,
            prompt_hash   = str(hash(system + json.dumps(payload)))[:10],
            response_hash = str(hash(summary_text))[:10],
            schema_valid  = valid,
            alert_id      = None,
        ))

        if not valid:
            summary_text = (
                f"[REDACTED — blocked terms: {hits}. Supervisor review required.]"
            )

        confidence = self._confidence(window, deviations)
        return {
            "window_id":        window.window_id,
            "resident":         window.resident,
            "role":             role.value,
            "summary":          summary_text,
            "confidence":       confidence,
            "uncertainty_note": result.get("confidence_note", ""),
            "schema_valid":     valid,
            "deviation_count":  len(deviations),
            "prompt_version":   PROMPT_VERSION,
        }

    # ── public: explain alert ─────────────────────────────────────────────

    def explain_alert(self, deviation: Deviation, window: TimeWindow) -> Alert | None:
        time.sleep(5)
        if not self._cooled_down(deviation.resident, deviation.activity):
            return None
        self._cooldown[f"{deviation.resident}::{deviation.activity}"] = datetime.utcnow()

        system = textwrap.dedent(f"""
            You are a care alert assistant explaining an activity deviation to a supervisor.
            HARD CONSTRAINTS:
              1. No medical diagnoses, clinical assessments, or treatment recommendations.
              2. Explain what changed vs baseline and why a check-in may be warranted.
              3. Under 100 words, professional and calm tone.
            Respond with ONLY a JSON object (no markdown fences):
              {{"explanation": "<your text>"}}
        """).strip()

        payload = {
            "resident":      deviation.resident,
            "activity":      deviation.activity,
            "observed_min":  deviation.observed,
            "baseline_mean": deviation.baseline_mean,
            "baseline_std":  deviation.baseline_std,
            "z_score":       deviation.z_score,
            "severity":      deviation.severity.value,
        }

        result      = self._call(system, payload)
        explanation = result.get("explanation", "[No explanation returned]")
        valid, hits = self._validate(explanation)

        if not valid:
            explanation = f"[Schema violation — blocked terms: {hits}. Manual review required.]"

        alert = Alert(
            alert_id    = str(uuid.uuid4())[:8],
            deviation   = deviation,
            explanation = explanation,
            confidence  = round(min(abs(deviation.z_score) / 5.0, 1.0), 2),
        )

        self.audit_log.append(AuditEntry(
            entry_id      = str(uuid.uuid4())[:8],
            timestamp     = datetime.utcnow(),
            resident      = deviation.resident,
            role          = Role.SUPERVISOR.value,
            prompt_hash   = str(hash(system + json.dumps(payload)))[:10],
            response_hash = str(hash(explanation))[:10],
            schema_valid  = valid,
            alert_id      = alert.alert_id,
        ))
        return alert


# ─────────────────────────────────────────────────────────────────────────────
#  SUPERVISOR REVIEW QUEUE
# ─────────────────────────────────────────────────────────────────────────────

class SupervisorReviewQueue:
    """Approve / dismiss alerts; surfaces prompt-refinement signals."""

    def __init__(self):
        self._queue:       list[Alert] = []
        self._resolved:    list[Alert] = []
        self._corrections: list[dict]  = []

    def enqueue(self, alert: Alert):
        self._queue.append(alert)

    def _find(self, alert_id: str) -> Alert:
        match = next((a for a in self._queue + self._resolved
                      if a.alert_id == alert_id), None)
        if not match:
            raise ValueError(f"Alert {alert_id} not found.")
        return match

    def approve(self, alert_id: str, note: str = ""):
        alert = self._find(alert_id)
        alert.approved = True
        alert.supervisor_note = note
        self._resolved.append(alert)
        self._queue = [a for a in self._queue if a.alert_id != alert_id]
        print(f"  ✅  {alert_id} APPROVED — {note or '—'}")

    def dismiss(self, alert_id: str, reason: str):
        alert = self._find(alert_id)
        alert.approved = False
        alert.dismissed_reason = reason
        self._corrections.append({
            "alert_id":        alert_id,
            "original_output": alert.explanation,
            "supervisor_note": reason,
            "timestamp":       datetime.utcnow().isoformat(),
        })
        self._resolved.append(alert)
        self._queue = [a for a in self._queue if a.alert_id != alert_id]
        print(f"  ❌  {alert_id} DISMISSED — {reason}")

    @property
    def pending(self) -> list[Alert]:
        return list(self._queue)

    def drift_report(self) -> dict:
        total        = len(self._resolved)
        dismissed    = sum(1 for a in self._resolved if a.approved is False)
        approved     = sum(1 for a in self._resolved if a.approved is True)
        dismiss_rate = dismissed / total if total else 0.0
        reasons: dict[str, int] = defaultdict(int)
        for c in self._corrections:
            key = " ".join(c["supervisor_note"].lower().split()[:4])
            reasons[key] += 1
        return {
            "total_resolved":                total,
            "approved":                      approved,
            "dismissed":                     dismissed,
            "dismiss_rate":                  round(dismiss_rate, 2),
            "top_dismiss_reasons":           dict(sorted(reasons.items(),
                                                         key=lambda x: -x[1])[:5]),
            "prompt_refinement_recommended": dismiss_rate > 0.30,
        }


# ─────────────────────────────────────────────────────────────────────────────
#  ROLE-AWARE OUTPUT RENDERER
# ─────────────────────────────────────────────────────────────────────────────

class OutputRenderer:
    @staticmethod
    def render(summary: dict[str, Any], role: Role) -> dict[str, Any]:
        out: dict[str, Any] = {
            "resident": summary["resident"],
            "summary":  summary["summary"],
            "role":     role.value,
        }
        if summary.get("uncertainty_note"):
            out["uncertainty_note"] = summary["uncertainty_note"]

        if role == Role.CAREGIVER:
            out["deviation_count"] = summary["deviation_count"]
            out["confidence"]      = summary["confidence"]

        elif role == Role.SUPERVISOR:
            out["deviation_count"] = summary["deviation_count"]
            out["confidence"]      = summary["confidence"]
            out["schema_valid"]    = summary["schema_valid"]
            out["prompt_version"]  = summary["prompt_version"]

        # Family: only resident + summary — no metrics
        return out


# ─────────────────────────────────────────────────────────────────────────────
#  PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

class CareAssistantPipeline:
    """IoT events → deviation detection → Gemini AI → role-filtered output → review queue."""

    def __init__(self, residents: list[str], num_days: int = 8):
        print("=" * 68)
        print("  Intelligent Care Assistant")
        print(f"  Residents: {residents}  |  Days: {num_days}  |  Model: {MODEL}")
        print("=" * 68)

        events = IoTSimulator(residents, num_days).generate()
        print(f"\n[Ingestion]  {len(events)} IoT events generated.\n")

        self.dil      = DataInterpretationLayer(events)
        self.gemini   = GeminiClient(API_KEY)
        self.queue    = SupervisorReviewQueue()
        self.renderer = OutputRenderer()
        self.num_days = num_days

    def run(self) -> list[dict]:
        all_summaries: list[dict] = []
        analysis_days = range(DataInterpretationLayer.BASELINE_DAYS + 1, self.num_days + 1)

        for resident in self.dil.residents:
            print(f"\n{'─'*60}\n  Resident: {resident}\n{'─'*60}")

            for day in analysis_days:
                window     = self.dil.build_window(resident, day)
                deviations = self.dil.detect_deviations(window)

                print(f"\n  Day {day} | {window.window_id} | "
                      f"Coverage {window.coverage:.0%} | "
                      f"Deviations: {len(deviations)}")

                for role in Role:
                    summary  = self.gemini.summarise(window, deviations, role)
                    rendered = self.renderer.render(summary, role)
                    all_summaries.append(rendered)

                for dev in [d for d in deviations if d.severity == Severity.HIGH]:
                    alert = self.gemini.explain_alert(dev, window)
                    if alert:
                        self.queue.enqueue(alert)
                        print(f"  🚨  Alert [{alert.alert_id}] "
                              f"{dev.activity} | z={dev.z_score:+.2f}")

        return all_summaries

    def simulate_supervisor_review(self):
        print(f"\n{'='*68}\n  SUPERVISOR REVIEW QUEUE\n{'='*68}")
        pending = self.queue.pending
        if not pending:
            print("  No alerts pending.")
            return
        for i, alert in enumerate(pending):
            print(f"\n  ID         : {alert.alert_id}")
            print(f"  Resident   : {alert.deviation.resident}")
            print(f"  Activity   : {alert.deviation.activity}")
            print(f"  Severity   : {alert.deviation.severity.value.upper()}")
            print(f"  z-score    : {alert.deviation.z_score:+.2f}")
            print(f"  Confidence : {alert.confidence:.0%}")
            print(f"  Explanation:\n    {alert.explanation}")
            if i < math.ceil(len(pending) / 2):
                self.queue.approve(alert.alert_id,
                                   note="Pattern confirmed — notifying care lead.")
            else:
                self.queue.dismiss(alert.alert_id,
                                   reason="Resident feeling well; likely sensor drift.")

    def print_audit_summary(self):
        log = self.gemini.audit_log
        print(f"\n{'='*68}\n  AUDIT LOG\n{'='*68}")
        print(f"  Total calls      : {len(log)}")
        print(f"  Schema violations: {sum(1 for e in log if not e.schema_valid)}")
        print(f"  Prompt version   : {PROMPT_VERSION}")
        roles: dict[str, int] = defaultdict(int)
        for e in log:
            roles[e.role] += 1
        for role, n in sorted(roles.items()):
            print(f"  '{role}' calls   : {n}")

    def print_drift_report(self):
        report = self.queue.drift_report()
        print(f"\n{'='*68}\n  DRIFT REPORT\n{'='*68}")
        for k, v in report.items():
            print(f"  {k:<42}: {v}")
        flag = report["prompt_refinement_recommended"]
        print(f"\n  {'⚠  Dismiss rate >30 % — prompt refinement recommended.' if flag else '✅  Alert quality within bounds.'}")

    def print_role_sample(self, summaries: list[dict]):
        first  = self.dil.residents[0]
        sample = [s for s in summaries if s["resident"] == first][-3:]
        print(f"\n{'='*68}")
        print(f"  ROLE OUTPUT SAMPLE  ({first}, last analysis day)")
        print(f"{'='*68}")
        for s in sample:
            print(f"\n  Role    : {s['role'].upper()}")
            print(f"  Summary : {s['summary']}")
            extras = {k: v for k, v in s.items()
                      if k not in ("resident", "summary", "role")}
            for k, v in extras.items():
                print(f"  {k}: {v}")


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not API_KEY:
        raise ValueError("Set API_KEY at the top of the file before running.")

    pipeline  = CareAssistantPipeline(residents=["Alice", "Bob", "Carol"], num_days=2)
    summaries = pipeline.run()

    pipeline.simulate_supervisor_review()
    pipeline.print_audit_summary()
    pipeline.print_drift_report()
    pipeline.print_role_sample(summaries)