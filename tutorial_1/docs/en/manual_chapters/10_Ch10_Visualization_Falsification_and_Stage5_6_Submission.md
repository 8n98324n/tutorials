> **Part II: PsychAI Scientist Complete Workbench User Manual (Setup, Stages 1–6 & All Platform Features)** | [Back to Table of Contents](./00_Table_of_Contents.md)

# Chapter 10　Publication-Grade Visualization, OpenScientist Falsification Auditing, and End-to-End Submission Engineering (Stages 4.2, 4.3, and Stages 5/6)

## 10.1 Stage 4.2: Principles of Pure-Python 300-DPI Conversational Plotting

### 10.1.1 Why Top Journals Strictly Prohibit AI Raster Image Generation

Using generative models to "draw a nice-looking flowchart" does not work at submission. First, there is policy: *Nature* explicitly does not accept images produced by generative AI (Nature, 2023), and the *Science* family also prohibits AI-generated text and images (Thorp, 2023). Second, there is traceability: a data figure is another expression of statistical results, and bar heights must be a function of the numerical values; diffusion models output pixel samples, text drifts, and numbers may disagree with the main text while still appearing highly professional. Third, there is image-integrity review: editorial offices screen for splicing and duplication with forensic tools (Bik et al., 2016), and the texture features of AI images readily trigger manual scrutiny.

The platform therefore adopts "conversational plotting, code-generated figures": researchers describe their needs in natural language, the large language model writes only matplotlib code, and the code reads the real result tables in `psychai_outputs/` and executes locally, outputting 300-DPI PNGs and vector PDFs, with the script archived alongside the figure. The model never generates pixels directly.

### 10.1.2 Palette Aesthetics: NPG, Science, and APA 7

The platform uses the NPG palette by default: red `#E64B35`, cyan `#4DBBD5`, dark green `#00A087`, navy `#3C5488`, light orange `#F39B7F`, and gray-purple `#8491B4`, with moderate saturation and clear lightness differences. The Science style is dominated by dark blue, dark red, and neutral gray, suitable for two or three categories. APA 7 does not prescribe colors but requires readability in black-and-white printing and consistent color semantics throughout the text (American Psychological Association, 2020).

Two hard rules: avoid rainbow colormaps with non-monotonic lightness, which create false boundaries (Crameri et al., 2020); and accommodate red–green color vision deficiency (Wong, 2011) by never making red–green the sole cue. In the four main figures of this case, navy always represents Study 1 or the baseline, red represents Study 2 or the final winning model, and dark green represents Study 3 or the fusion method, so readers need not repeatedly consult the legend.

### 10.1.3 3× Print-Grade Font Sizes, No Built-In Main Title, and Statistics Annotated on the Figure

A journal's full two-column width is about 180 mm (about 7.1 inches). Figure 10.1 is 5426 × 2906 pixels, i.e., 18.1 × 9.7 inches at 300 DPI, and will be reduced to about 40% during typesetting. Canvas font sizes must therefore be about 3 times the print font size: labels about 20 to 24 pt, panel letters about 36 pt, falling within the 8 to 14 pt recommended by APA 7 after reduction. The effective resolution after scaling is about 764 DPI, above the common lower bound for line art.

APA 7's figure number and italicized figure title are placed above the image by the typesetting system, so the PNG no longer draws a top main title and retains only panel letters and axis labels. Key statistics are annotated directly at bar tops or beside reference lines; correspondingly, the main text states only patterns without copying values, avoiding figure–text inconsistency (Rougier et al., 2014).

### 10.1.4 Grid Alignment and Vector Drawing of Orthogonal Elbow Flowcharts

The platform draws flowcharts with matplotlib (Hunter, 2007) vector primitives: it first fixes the canvas width, left and right margins, the number of modules per row, and the module spacing, then automatically divides each module's width and horizontal coordinate evenly on an equal-width grid, snapping all boxes precisely to the grid. In-row arrows run horizontally from the midpoint of the right edge of the left box to the midpoint of the left edge of the right box; cross-study connectors use three-segment orthogonal elbows—vertically down from the bottom edge of the last box in the previous row to the midline between the two rows, horizontally left, then vertically down to the top edge of the first box in the next row—with all bend points automatically aligned to the grid.

```python
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
W, k, g, m = 100, 4, 2.5, 3
w = (W - 2*m - (k-1)*g) / k
xs = [m + j*(w + g) for j in range(k)]
fig, ax = plt.subplots(figsize=(18, 9.7)); ax.set_xlim(0, W); ax.set_ylim(0, 54); ax.axis("off")

def box(x, y, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="white", ec=color, lw=3))
    ax.text(x + w/2, y + 0.72*h, title, ha="center", fontsize=22, weight="bold")
    ax.text(x + w/2, y + 0.35*h, body, ha="center", va="center", fontsize=18)

def elbow(x0, y0, x1, y1, ymid, color):
    ax.plot([x0, x0, x1], [y0, ymid, ymid], color=color, lw=3)
    ax.annotate("", xy=(x1, y1), xytext=(x1, ymid),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=3, mutation_scale=30))

fig.savefig("fig0_experimental_workflow.png", dpi=300, bbox_inches="tight")
fig.savefig("fig0_experimental_workflow.pdf")
```

When a researcher says in the conversation "change the cross-study connectors to red," the model changes only the parameter, and the grid relationships remain unchanged.

### 10.1.5 Three-Part Cards and Kernel Parameters

The first part, "Figure Planning," lists the outcome variables already registered in Stages 3 and 4.1; the researcher determines which hypothesis each figure answers and selects the journal style. The second part, "Code Generation and Rendering," has kernel parameters `dpi` (default 300), `figsize`, `font_scale` (default 3.0), `palette`, and `annotate_stats`, and outputs PNG, PDF, and a same-named `.py` to `psychai_outputs/stage4_viz/`. The third part, "Compliance Check," verifies DPI, converted font sizes, and color-vision-deficiency simulation, and traces each value on the figure back to its source in the result tables one by one, flagging in red any value that cannot be found.

### 10.1.6 Reading Guide: Study Flowchart

![Figure 10.1　Progressive experimental flowchart of the three studies in "Emotions of 'Saying One Thing and Meaning Another'" (pure-Python vector drawing, 300 DPI)](../../../psychai_outputs/stage4_viz/fig0_experimental_workflow.png)

This figure has no axes; read it in the order "rows first, then columns, and finally inter-row connectors." The three color bands are Study 1 (navy), Study 2 (red), and Study 3 (dark green), with hypothesis numbers noted in parentheses in the titles: H1a and H1b, H2 and H3a and H3b, H4a and H4b, so at a glance one can confirm that no hypothesis is omitted. Each row's four equal-width boxes are, in order, data source, preprocessing, kernel analysis, and conclusion landing point, with left edges strictly aligned; the last box has a light background tint, e.g., Study 1 lists hierarchical regression R² = 0.960, mediation ab = .001 non-significant, and Ridge prediction of BDI with OOF R² = .422. Study 3's last box uses a near-black border, with content being 80 label permutations for falsification and Holm/BH-FDR correction, signaling that this is a line of defense rather than a new finding.

The inter-row elbows carry the argumentative logic. The first is labeled "Limitation of Self-Report: Social Desirability & Masking -> Objective Lab Sensing," stating the motivation for Study 2; the second is labeled "Single-Channel Noise & LLM Anchoring -> Adaptive Multimodal Integration," stating the motivation for Study 3. Reviewers often ask "what is the relationship among the three studies," and these two elbows are the answer.

All values in the boxes are traceable. Study 2's AU26 r = -.834* and thermal imaging -.593** are starred according to uncorrected p (p = .0391, p = .0058), whereas the forehead–nose temperature difference's BH-FDR q = .070 did not pass correction, which the figure note must state. "Human ICC = 0.518" corresponds to ICC(A, k) across three raters on 120 trials.

### 10.1.7 Reading Guide: Cross-Paradigm Arousal Decoding Results Figure

![Figure 10.2　Arousal decoding performance comparison (A: unimodal and four fusion strategies; B: large language model, metadata machine learning, and early fusion)](../../../psychai_outputs/stage4_viz/fig1_cross_paradigm_arousal.png)

In Panel A, the vertical axis is cross-validated ROC-AUC (N = 36), and the horizontal axis has the four unimodal models on the left and the four fusion strategies on the right. The navy dashed line is the best unimodal baseline, 0.868 (Audio), and the light gray dotted line is chance level, 0.500. The key to reading the figure is the position of the bars relative to the dashed line: early fusion (red, 0.906) and attention fusion (dark green, 0.896) rise above the dashed line, with red text at the bar tops giving increments of +0.038 and +0.028; late fusion (0.819) and stacking (0.823) fall below the dashed line, with increments of −0.049 and −0.045 written in white inside the light orange bars. Color encodes both method category and direction relative to the baseline.

What is worth pausing to consider is that Thermal's AUC is only 0.127. An AUC below 0.5 is not "no information" but reversed ranking direction: after reversing the scores it becomes 0.873, higher than Audio. Checking the documentation shows that stacking fusion assigned thermal imaging a weight of 0.44, precisely exploiting this reversed information; attention fusion instead gave weight to speech (0.456) and face (0.446), with text and thermal imaging at only 0.049 each. With N = 36, this may stem from label or feature-direction conventions, or from sampling fluctuation, and the authors must explain it in the text.

In Panel B, the four light orange bars on the left are the accuracies of DeepSeek's four prompting strategies, all 0.333; the navy line above is mean self-rated confidence (0.80, 0.81, 0.81, 0.80), and the vertical dashed arrow marks the gap between "confidence" and "performance," i.e., the calibration deficit described by H3b. The gray-purple bars on the right are metadata-model AUROCs (naive Bayes 0.484, random forest 0.500, logistic regression 0.528), hugging chance level; the rightmost red bar repeats early fusion's 0.906 as an anchor.

Panel B has a flaw that students should discover on their own: the same vertical axis mixes accuracy and AUROC, and the sample sizes also differ. The large language model results come from a pilot run with N = 6, in which all six clips were judged LowArousal and two were indeed low arousal, hence an accuracy of 2/6; the metadata models come from subject-disjoint three-fold cross-validation with N = 120. The chance baseline for accuracy depends on class proportions and is not equal to 0.5. The submission version should unify the metric or split into subpanels with N labeled separately.

### 10.1.8 APA 7 Reporting Sentence Examples

Figure note: "*Note.* Bars show cross-validated ROC-AUC (Panel A, N = 36 clips) or the metric in parentheses (Panel B). The dashed line marks the best unimodal baseline; the dotted line marks chance level. Values in parentheses give the difference from that baseline."

Main text: "Early and attention-weighted fusion exceeded the best unimodal baseline, whereas equal-weight late fusion and stacking fell below it (Figure 2A). All four LLM prompting strategies labelled every clip as low arousal while reporting high confidence (Figure 2B)."

### 10.1.9 Common Pitfalls and Reviewer-Proofing Points

Starring figures according to uncorrected p while the main text says "significant" invites multiple-comparison objections; mixing metrics on a shared vertical axis; submitting only PNG without a vector version; showing only bar charts for small-sample continuous data without overlaying scatter points (Weissgerber et al., 2015); inconsistent decimal places across figures, tables, and text (0.906, 0.9062, .91); and ASCII "->" in flowcharts should be replaced with the formal arrow →.

## 10.2 Stage 4.3: Principles of OpenScientist Falsification and Negative-Control Auditing

### 10.2.1 Statistical Philosophy: Try to Refute Yourself First

Falsifiability is the hallmark of a scientific proposition (Popper, 1959). In practice, this means asking before declaring "the model works": if there were no signal in the data at all, would my pipeline still produce pretty results? Researcher degrees of freedom (Simmons et al., 2011), cross-validation leakage, and overly wide error bars under small samples (Varoquaux, 2018) can all let a signal-free pipeline obtain R² > 0. OpenScientist therefore does three things: construct negative controls in which the signal is destroyed, remove extreme cases to test robustness, and list competing explanations for each hypothesis. It does not seek new evidence supporting hypotheses but is responsible only for finding holes; only when all three pass does the stop decision change from "needs more falsification" to "ready to write."

### 10.2.2 Random Label Permutation: Constructing the Null Distribution

Let the observed statistic be the out-of-fold R² of three-fold cross-validated Ridge regression. Under the null hypothesis (no learnable relationship between features and target), randomly shuffle the target labels y B times, recomputing the out-of-fold R² each time with exactly the same pipeline (including standardization, tuning, and fold splitting), thereby building an empirical null distribution. The final permutation significance p_perm equals "the number of null-distribution values greater than or equal to the true observed value plus 1" divided by "the total number of permutations B plus 1"; meanwhile, the standardized permutation score z_perm is obtained by subtracting the null-distribution mean from the true observed value and dividing by the null-distribution standard deviation.

Adding 1 to both numerator and denominator is because the true observed permutation itself also belongs to the reference set under the null hypothesis, which guarantees that p_perm is never zero and maintains the nominal Type I error rate (Phipson & Smyth, 2010). It follows that the smallest reportable value is 1/(B+1), which for B = 80 is 1/81 ≈ 0.0123. Compared with parametric tests, the permutation test does not assume that out-of-fold R² follows any known distribution, which is crucial: the folds of cross-validation share training samples and are not independent, so a t test on fold scores underestimates variance, whereas the permutation distribution is generated directly by the same pipeline and automatically absorbs this dependence. For machine-learning results, permutation must also place the entire pipeline inside the loop and permute by subject in nested data (Ojala & Garriga, 2010).

### 10.2.3 Example: Negative Control for the Study 1 Depression Prediction Model

The negative control is executed for H1b: data `mediation_hierreg_epi_bfi.csv`, N = 231, predicting BDI from eight personality and trait-anxiety indicators, three-fold cross-validated Ridge L2.

Table 10.1　Label-Permutation Negative-Control Results for Study 1 Ridge Regression

| Metric | Value |
|---|---|
| Number of permutations B | 80 |
| Observed out-of-fold R² | 0.4163 |
| Null distribution M ± SD | −0.0683 ± 0.0390 |
| p_perm | 0.0123 |
| Out-of-fold R² after removing 5% extreme values | 0.3476 |
| Audit decision | passed |

Three points deserve attention when reading the table. First, the null mean is negative: out-of-fold R² = 1 - SS_res/SS_tot, and after labels are shuffled the model learns noise, so predictions are worse than the mean—precisely showing that the control works; if the null mean were clearly above zero, that would indicate leakage. Second, p_perm = 0.0123 = 1/81, meaning none of the 80 permutations reached the observed value, so p has hit its floor and cannot be written as p < .001. What is more informative here is z_perm = (0.4163 + 0.0683)/0.0390 ≈ 12.4; if a more precise p is needed, B should be increased to 1000 or more. Third, the permutation test shows only that the model learned something beyond chance; it does not rule out construct contamination from content overlap among neuroticism, trait anxiety, and BDI items.

### 10.2.4 Sensitivity Check Removing the 5% Most Extreme Values

The permutation test cannot rule out that "the signal is driven by a few cases." After removing the 5% most extreme cases (about 11 to 12 cases) and recomputing with the original pipeline, R² drops from 0.4163 to 0.3476, a relative decrease of about 16.5%. The decrease is expected because extreme cases are mostly at the high-score end, and removing them shrinks the outcome variance. The criterion is whether the value after removal is still far from the null distribution: 0.3476 is about 10.7 null standard deviations from the null mean, so the conclusion does not depend on extreme cases. If it dropped close to zero, the paper should be rewritten as "the model mainly identifies high-symptom individuals."

### 10.2.5 Hypothesis-Evolution Evidence Tree

OpenScientist maintains a status node for each hypothesis (supported, partial, falsified, or pending), with confidence, an evidence summary, and next actions. This case retained two snapshots. In the first audit, the negative control was not executed because of a data-path error, the stop decision was `needs_more_falsification`, and H1, H2, H3, and H4 were partial (55), partial (40), pending (35), and partial (45), respectively, noting that the hierarchical regression R² = 0.960 carried overfitting risk. After the fix, the second audit produced Table 10.1, the decision changed to `ready_to_write`, and the hypotheses were subdivided into seven, all marked supported.

Table 10.2　Second-Audit Status and Manual Review Recommendations

| Hypothesis | Platform status (confidence) | Key evidence | Manual review |
|---|---|---|---|
| H1a | supported (96) | KMO = 0.815; hierarchical R² = 0.960; ab = +0.001, 95% CI [−0.014, +0.018] | Overfitting concern unaddressed; additionally report VIF and out-of-fold R² |
| H1b | supported (94) | Out-of-fold R² = 0.422, r = 0.651; permutation passed | Maintain |
| H2 | supported (88) | AU26 p = .0391; forehead–nose temperature difference q = .070; text r = -0.128 | Downgrade to partial: no feature passed FDR, and no formal between-channel comparison was conducted |
| H3a, H3b | supported (92, 95) | Acc = 0.333, κ = 0.000, confidence 0.80 to 0.81 | Direction holds, but N = 6 is only preliminary evidence |
| H4a | supported (95) | Early 0.9062, Attention 0.8958 | Downgrade to partial: DeLong test and AUC confidence intervals still missing |
| H4b | supported (93) | Late 0.8194, Stacking 0.8229 | Maintain; add weight sensitivity analysis |

The evidence tree is generated synthetically by the large language model and is easily drawn by the salient information that "permutation passed," spreading one hypothesis's pass to other hypotheses. In fact, the negative control covers only H1b. The platform's supported is a starting point for review, not a conclusion, and the authors bear full responsibility for the final wording.

### 10.2.6 Systematic Counter-Hypothesis De-risking

The second audit lists three counter-hypotheses. The first is subject-identity leakage across folds; the platform responds that the Study 3 metadata model already used subject-disjoint three-fold cross-validation, which is supported by the verification documentation; however, the response's statement that "80 label permutations confirmed that the permutation distribution returns to the random baseline" is inconsistent with the facts—the permutation control's data are Study 1's questionnaires, not Study 3's metadata. The second is demographic confounding; the platform cites ANOVA on N = 447 (p = .347), Mann–Whitney U (p = .368), and 500 permutations (p = .407), with all three methods consistently showing no effect of gender on education level. The third is multiple-comparison inflation; the response is that all univariate results are accompanied by BH-FDR q values (Benjamini & Hochberg, 1995), with the fusion model as the primary inference.

A counter-hypothesis counts as ruled out only when the suggested test has been executed and has numerical results. The counter-hypothesis raised in the first audit—"low-arousal misjudgments stem from prompting or class imbalance"—disappeared in the second audit, yet no random-baseline or prompt-ablation results can be found; such counter-hypotheses should be written verbatim into the limitations paragraph.

### 10.2.7 Three-Part Cards and Kernel Parameters

The first part sets the data table, outcome variable, predictor variables, grouping column (mandatory for nested data), fold splitting, and metric; the kernel parameters are `n_permutations` (default 80; at least 1000 recommended for submission) and the random seed. The second part sets the extreme-value removal proportion (default 5%) and updates the evidence tree. The third part outputs the stop decision, hypothesis statuses, and counter-hypotheses, written to `falsification_report.json`; unruled-out counter-hypotheses automatically enter the Stage 5 limitations draft.

### 10.2.8 APA 7 Reporting Sentence Examples

"As a negative control, BDI scores were randomly shuffled 80 times and the full Ridge pipeline was refitted on each shuffle. The observed out-of-fold R² (0.4163) exceeded every permuted value (null M = -0.0683, SD = 0.0390), p_perm = .0123, the smallest value attainable with 80 permutations. After removing the 5% most extreme cases, out-of-fold R² was 0.3476."

### 10.2.9 Common Pitfalls and Reviewer-Proofing Points

When B is too small, the lower bound on p is too high and will be artificially judged non-significant under multiple-comparison correction; leaving feature selection outside the permutation loop causes leakage; permuting by trial in nested data makes the null distribution too narrow; generalizing one hypothesis's negative control to other hypotheses; reporting only the extreme-value-removed result while hiding the original, or using a removal rule that was not preregistered.

## 10.3 Stages 5.1 to 5.6: End-to-End Writing, Multi-Model Joint Review, and One-Click Submission Packaging

### 10.3.1 Stage 5.1: Journal Targeting and Lock-In

The journal determines word limits, abstract structure, citation format, figure/table caps, and preregistration requirements, so it must be locked in before writing begins. The platform recommends candidates from SJR Q1 and Q2 journals based on the research-value card and results, listing scope fit, recent same-topic publications, and review turnaround; once locked, the author guidelines are parsed into a constraint checklist for checking at every subsequent step. Changing journals requires returning to 5.1 to re-lock.

### 10.3.2 Stage 5.2: Pure-Prose Academic Writing

Four style rules: zero bold and zero bullet points, with causal argument carried by paragraphs; figures and tables entirely in English, because journals will not translate in-figure text; values in figures are not repeated in the main text; results state only findings, while the discussion handles interpretation and dialogue with the literature without repeating values. The writing module reads the falsification report: supported hypotheses generate results paragraphs, partial hypotheses state their boundaries in the discussion, and unruled-out counter-hypotheses enter the limitations paragraph, so that strength of language corresponds to strength of evidence. For example, H2 should be written as "the direction is consistent with the hypothesis, but it did not survive multiple-comparison correction." As another example, a list-like sentence in the draft such as "We found: (1) early fusion is best; (2) late fusion is worse" should be rewritten as a causally coherent paragraph of prose: early and attention fusion exceeded the best unimodal baseline, whereas equal-weight late fusion and stacking fell below it, indicating that fusion gains depend on whether weak channels can be down-weighted (Figure 2A). Written this way, readers see the mechanism rather than a ranking.

### 10.3.3 Stage 5.3: 1-to-1 Reference Checking and DOI Verification

Large language models fabricate citations or get authors, years, and volume/issue numbers wrong (Walters & Wilder, 2023). The platform performs bidirectional checking: every in-text citation has one and only one corresponding entry in the reference list, and every reference-list entry is cited at least once. Each DOI is sent to Crossref and OpenAlex, and the returned title, authors, year, journal, and volume/issue/pages are compared field by field; entries without a DOI are searched by title, and those still not found are marked for manual verification and must not enter the submission package. The platform also compares cited abstracts with the citing sentence for consistency, but the final judgment must be made by the authors reading the original.

### 10.3.4 Stage 5.4: Independent Parallel Multi-Model Joint Review

When the same model writes and reviews the manuscript, it favors its own phrasing and misses blind spots. The platform has DeepSeek, Qwen, and Zhipu—differing in training corpora and alignment strategies—review independently. There are three anti-cross-contamination mechanisms: each model sees only the manuscript and the journal's review criteria in an independent session and cannot see the others' opinions; opinions are output in a fixed structure of overall evaluation, major issues, minor issues, recommended decision, and manuscript location; and during aggregation, issues are clustered by location and content to distinguish "independently raised by multiple models" from "raised by only one model." The former are usually real problems, while the latter are often false alarms caused by a model's unfamiliarity with field conventions. Authors must judge each comment as accept, partially accept, or reject with stated reasons; accepting everything wholesale only bloats the manuscript and diverts it from the main line.

### 10.3.5 Stage 5.5: PaperPush Desk-Reject Prevention Checkup

Editors' initial screening often takes only a few minutes, and formatting or compliance problems are enough for outright rejection. PaperPush performs five scans before packaging. The double-blind anonymization scan checks for identifying information in the main text, acknowledgments, document metadata, image EXIF, self-citation phrasing, ethics approval numbers, and repository links. The AI-residue scan checks for conversational boilerplate, prompt fragments, and residual Markdown symbols; the purpose is not to hide AI use—journals require honest declaration—but to remove draft traces. The placeholder scan checks for "[CITATION]," "TBD," and missing figure/table numbers. The 300-DPI check converts effective resolution according to the target column width and checks format and color mode. Reviewer recommendations are based on OpenAlex author and collaboration networks (Priem et al., 2022), retrieving active scholars relevant to the keywords, excluding candidates with recent co-authorship, shared affiliation, or advisor–student relationships, and attaching representative works and match rationale for author confirmation; the platform never contacts anyone automatically.

### 10.3.6 Stage 5.6 and Stage 6: Template Library and Anonymous Reproducibility Package

The template library covers APA Journals, Elsevier, Springer Nature, IEEE, and ACM, rendering the same structured manuscript into the corresponding template and handling citation format, heading levels, figure/table placement, and title page; for double-blind journals it additionally generates an anonymized main text. The reproducibility package follows the FAIR principles (Wilkinson et al., 2016) and open-science norms (Nosek et al., 2015), containing `data/`, `code/` (including plotting scripts), `outputs/` (including the falsification report and figures), and a version-locked `environment/`. At submission, use an OSF view-only anonymous link or an anonymous GitHub mirror; names and email addresses in Git commit history are the most easily overlooked leak points. After acceptance, Stage 6 replaces the anonymous link with the formal DOI and freezes the archive package as a read-only version.

### 10.3.7 Common Pitfalls and Reviewer-Proofing Points

Writing "significantly better" in the main text while the falsification report marks the hypothesis partial; reproducibility scripts failing to reproduce the paper's numbers because seeds were not fixed or dependencies were not locked; collaborators slipping into recommended reviewers; pasting model review comments directly into the response letter; and missing or vague AI-use declarations.

## Chapter Summary

Stage 4.2 replaces generative models with code for figure production, making every value traceable to data and scripts; when reading figures, one must understand the pattern and also identify mixed metrics and below-chance AUCs. The permutation control in Stage 4.3 shows that the observed out-of-fold R² = 0.4163 exceeds all 80 null values, with p_perm hitting the floor of 0.0123, and remains 0.3476 after removing the 5% most extreme values; however, the control covers only H1b, and the remaining supported statuses require manual review. Stage 5 translates evidence strength into correspondingly strong paper language and completes the submission loop through citation checking, multi-model joint review, and the PaperPush checkup.

## References

American Psychological Association. (2020). *Publication manual of the American Psychological Association* (7th ed.). https://doi.org/10.1037/0000165-000

Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological), 57*(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

Bik, E. M., Casadevall, A., & Fang, F. C. (2016). The prevalence of inappropriate image duplication in biomedical research publications. *mBio, 7*(3), Article e00809-16. https://doi.org/10.1128/mBio.00809-16

Crameri, F., Shephard, G. E., & Heron, P. J. (2020). The misuse of colour in science communication. *Nature Communications, 11*, Article 5444. https://doi.org/10.1038/s41467-020-19160-7

DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. *Biometrics, 44*(3), 837–845. https://doi.org/10.2307/2531595

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

Nature. (2023). Why Nature will not allow the use of generative AI in images and video. *Nature, 618*, 214. https://doi.org/10.1038/d41586-023-01546-4

Nosek, B. A., Alter, G., Banks, G. C., Borsboom, D., Bowman, S. D., Breckler, S. J., Buck, S., Chambers, C. D., Chin, G., Christensen, G., Contestabile, M., Dafoe, A., Eich, E., Freese, J., Glennerster, R., Goroff, D., Green, D. P., Hesse, B., Humphreys, M., … Yarkoni, T. (2015). Promoting an open research culture. *Science, 348*(6242), 1422–1425. https://doi.org/10.1126/science.aab2374

Ojala, M., & Garriga, G. C. (2010). Permutation tests for studying classifier performance. *Journal of Machine Learning Research, 11*, 1833–1863.

Phipson, B., & Smyth, G. K. (2010). Permutation p-values should never be zero: Calculating exact p-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology, 9*(1), Article 39. https://doi.org/10.2202/1544-6115.1585

Popper, K. R. (1959). *The logic of scientific discovery*. Hutchinson.

Priem, J., Piwowar, H., & Orr, R. (2022). *OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts* (arXiv:2205.01833). arXiv. https://doi.org/10.48550/arXiv.2205.01833

Rougier, N. P., Droettboom, M., & Bourne, P. E. (2014). Ten simple rules for better figures. *PLOS Computational Biology, 10*(9), Article e1003833. https://doi.org/10.1371/journal.pcbi.1003833

Simmons, J. P., Nelson, L. D., & Simonsohn, U. (2011). False-positive psychology: Undisclosed flexibility in data collection and analysis allows presenting anything as significant. *Psychological Science, 22*(11), 1359–1366. https://doi.org/10.1177/0956797611417632

Thorp, H. H. (2023). ChatGPT is fun, but not an author. *Science, 379*(6630), 313. https://doi.org/10.1126/science.adg7879

Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage, 180*, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061

Walters, W. H., & Wilder, E. I. (2023). Fabrication and errors in

---

[← Previous: Chapter 9](./09_Ch09_Research_Design_Data_Mounting_and_Stage4_1_Scheduling.md) | [Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 11 →](./11_Ch11_Case_Study_Launch_Design_and_Data_Mounting.md)
