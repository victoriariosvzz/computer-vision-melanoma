# Clinical Context

## Why Melanoma Detection Matters

Melanoma is the deadliest form of skin cancer, responsible for the majority of skin cancer deaths despite being less common than other types. When detected early (Stage I), the 5-year survival rate exceeds 98%. When detected at Stage IV, it drops below 30%. Early detection is the single most impactful intervention.

Dermoscopy — examination of skin lesions under polarized light magnification — significantly improves diagnostic accuracy over naked-eye examination. However, dermoscopy interpretation requires specialist training, and access to dermatologists is unevenly distributed globally and within the Netherlands.

## How This Tool Is Designed to Be Used

This system is designed as a **clinical decision support tool**, not a diagnostic device. The intended workflow is:

1. A general practitioner or nurse photographs a suspicious lesion with a dermoscope
2. The image is uploaded to the system
3. The system returns a triage result (high/low melanoma risk) and a ranked differential diagnosis
4. The clinician uses this as one input — alongside clinical history, patient factors, and their own examination — to decide whether to refer to a dermatologist
5. The Grad-CAM heatmap can help the clinician understand which lesion features the model weighted most heavily

The system is explicitly **not** designed to make autonomous diagnostic decisions.

## Uncertainty and Human Review

Every prediction includes a Monte Carlo Dropout uncertainty estimate. When the standard deviation across 30 inference passes exceeds 0.15, the system flags the prediction as uncertain and recommends human review. This threshold was chosen conservatively — it is better to flag borderline cases than to present false confidence.

## What Responsible Deployment Would Require

Before this system could be used in a real clinical setting it would require:

- **Clinical validation** on a prospective dataset representative of the target patient population, including adequate representation of Fitzpatrick skin types IV–VI
- **CE marking** under EU MDR 2017/745 Class IIa, including clinical evaluation report, technical documentation, and notified body assessment
- **ISO 13485** quality management system for the development and maintenance process
- **GDPR compliance** — dermoscopy images are special category health data under Article 9; appropriate legal basis, data processing agreements, and pseudonymization would be required
- **Post-market surveillance** plan for monitoring real-world performance and detecting distribution shift
- **Clinician training** on appropriate use, limitations, and when to override the system

## Known Limitations

- Dataset skews toward Fitzpatrick skin types I–III — documented lower performance on darker skin tones
- Trained on standardized dermoscopy images — performance on smartphone photos is untested and likely degraded
- Rare classes (vascular lesion, dermatofibroma) have small sample sizes — AUC estimates are high-variance
- No temporal information — the system sees a single image, not lesion evolution over time
- Explainability outputs (Grad-CAM, SHAP) are approximations — they indicate correlation, not causation
