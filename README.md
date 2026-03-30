# Intelligent Care Assistant

A Python-based pipeline for generating, analyzing, and summarizing IoT-based care activity data for residents, with AI-powered deviation detection, role-aware summaries, and supervisor review.

Features
- Synthetic IoT event generation for multiple residents over multiple days.
- Baseline computation for care activities and anomaly detection.
- Deviation scoring with z-scores and severity levels.
- AI-powered summaries using Google Gemini (gemini-2.5-flash).
- Role-based summaries for:
  - Caregivers (detailed metrics)
  - Supervisors (detailed metrics + schema validation)
  - Family (plain-language, metric-free)
- Alert generation for high-severity deviations with cooldown management.
- Supervisor review queue for approving/dismissing alerts and tracking drift.
- Audit logging of AI calls and schema compliance.
