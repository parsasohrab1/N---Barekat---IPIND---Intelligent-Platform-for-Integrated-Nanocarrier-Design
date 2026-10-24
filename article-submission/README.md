# Article submission content

Material for the article planned for this product. The product code on the default branch is unchanged.

| Item | Value |
|------|-------|
| Target venue | ICMHI 2027 – International Conference on Medical and Health Informatics |
| Type | conf |
| Deadline | 2026-12-10 – فهرست‌های متفاوت: ۱۰ دسامبر ۲۰۲۶ یا ۱۵ آوریل ۲۰۲۷ – تأیید شود |
| Official page | https://www.myhuiban.com/conference/3352?lang=en-us |
| Abstract rule (EasyChair conference) | Plain-text abstract pasted into the EasyChair form; avoid formatting, special symbols and references. Typical length 150–250 words; keywords 3–6. |

## Title
Applicability Domain of Lipid-Nanoparticle Property Models: Conformal Coverage under Chemical-Series Shift

## Abstract (draft)
Machine-learning models for the design of lipid nanoparticles are trained on libraries of related lipids and then used on new chemical series, where their error estimates may no longer hold. We study the applicability domain of a property-prediction model for ionisable lipids and test whether conformal prediction intervals stay valid when the test lipids belong to a chemical series that was not seen in training. Using the public LANTERN/AGILE data of about 1,100 lipids, we compare random splits with series-level splits. Under series-level shift the empirical coverage of the intervals was 0.72 against a nominal 0.90, a clear warning that random-split evaluation overstates reliability. Series-aware cross-conformal calibration, a second regressor (a graph model or a pretrained chemistry model), a second lipid data set and repeated seeds are [to be measured]. We conclude that uncertainty claims for delivery-system design models should be tested under chemical-series shift, and we provide a reproducible protocol for doing so, relevant to medical and health informatics applications of AI-designed delivery systems.

**Keywords:** lipid nanoparticles; applicability domain; conformal prediction; distribution shift; health informatics

## Before submitting
1. Replace every `[bracketed]` placeholder with values the team measured; nothing marked `[to be measured]` has a result yet.
2. Patent rule: do not disclose methods covered by this product's filed claims; a patent attorney must review before submission.
3. Add author names and affiliations; confirm the abstract limits in the venue's author guidelines (the limits above are typical for the venue family).
4. Numbers are the results recorded for this venue in the page database (owner's own runs). Check them against the paper-drafts before use; anything marked [to be measured] has not been measured. Topic fit with a medical-informatics venue should be checked.
5. The Word file for the submission system is in the platform repository (`outputs/abstracts/`).
