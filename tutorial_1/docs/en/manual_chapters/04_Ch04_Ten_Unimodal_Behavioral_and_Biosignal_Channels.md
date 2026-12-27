> **Part I: Core Analysis Toolboxes — Algorithm Principles & Usage Reference (Stage 4.1, 9 Toolboxes / 74 Modules)** | [Back to Table of Contents](./00_Table_of_Contents.md)

# Chapter 4 A Complete Principle Manual for the Ten Raw Unimodal Objective Behavioral and Neurophysiological Toolboxes

## 4.1 The Raw-Sensor-Data-Direct-Input Principle and the Unified Three-Step Card

### 4.1.1 Why Second-Hand Features Are Rejected

When many laboratories conduct multimodal research, their starting point is an "emotion index" exported by commercial software. Facial software reports "joy 0.73," wearable devices report "stress score 62," and text software reports "positive emotion words 4.1%." These numbers come from black-box algorithms whose versions, thresholds, and training data are usually undisclosed, so researchers cannot reproduce them. When reviewers ask "what exactly does this index measure?", researchers cannot answer either. PsychAI Scientist therefore adopts the raw-sensor-data-direct-input principle: each unimodal tool accepts only raw video, audio, transcribed text, or multichannel physiological waveforms, and features are computed frame by frame by open-source algorithms within the platform, with every parameter registered in the card. The cost is slower computation; the benefit is that any feature value can be traced back to a specific document, a specific frame, and a specific computation rule. This is where the zero-fabrication closed loop described in Chapter 1 lands on the data side.

### 4.1.2 The Three-Step Card

The card structure is identical across all ten tools.

Step 1 generates a temporal animation or spectral brain map for one example document, such as `facial_demo_animation.gif`, `thermal_roi_demo.gif`, and `eeg_demo_spectral.png`. Researchers use this to confirm with their own eyes whether the detector found the right face, whether landmarks drift, and whether the signal is saturated. This step produces no statistics, yet it is the most important quality gate: any document in which detection failure is visible in the animation should be registered as excluded before entering Step 2.

Step 2 extracts features in batch for all documents and saves them as `psychai_outputs/data/<channel>_features.csv`, with one row per document and `pid` as the key. Frame-level time series are summarized into two classes of statistics. Static features (median, mean, maximum) describe the average level of the entire segment, whereas dynamic features (variance, standard deviation, last segment minus first segment) describe the magnitude of change. The (S) and (D) in the vertical-axis labels of the summary plots refer to these two classes, respectively.

Step 3 merges the feature table with the outcome variable by `pid` and then fits a simple linear regression for each feature one at a time. The dependent variable is the outcome variable and the independent variable is a single feature; the regression yields the slope β and the proportion of outcome variance explained by that feature, R². The correlation coefficient r is the square root of R², with its sign matching that of the slope. A t test with n − 2 degrees of freedom is then used to determine whether r is significantly different from zero.

A single channel often tests dozens of features at once; if only uncorrected p values are examined, "significant" results arising purely by chance will appear in batches. The platform therefore applies Benjamini–Hochberg correction (Benjamini & Hochberg, 1995) to all tests within the same channel, computed as follows:

- Sort all p values in that channel from smallest to largest.
- Multiply each p value by "total number of tests divided by its rank," capping the result at 1.
- Take cumulative minima from the last rank backward, ensuring that q values at earlier ranks are not larger than those at later ranks; the result is the FDR q value.

Intuitively, the q value indicates: if this feature and all features with smaller p values were declared significant, what proportion of them would be expected to be false discoveries.

Results are written to `<channel>_univariate_results.csv`, with columns including `statLabel`, `effectSize` (i.e., r), `r2`, `p`, `fdrQ`, and `sig`. A special reminder: the `sig` column and the red bars in the summary plots are both marked according to uncorrected p < .05; whether a result passes FDR must be checked in `fdrQ`. As will be seen below, in this case no feature falls below .05 after FDR correction.

Except for the text channel, the nine summary figures in this chapter share the same layout. Panel A is a horizontal bar chart of the top ten features sorted by |r|, with the horizontal axis showing the Pearson r between that feature and `dv_intensity` and a dashed line at r = 0. Panel B is a scatter plot of the strongest feature with an OLS fit line, with r and the uncorrected p given in the title. Once readers have mastered the reading method in Section 4.2, subsequent sections discuss only what is special about each figure.

Table 6-1 summarizes the matched sample size and strongest feature for the ten channels.

| Channel | Documents | Matched n | Strongest feature | r | p | FDR q |
|---|---|---|---|---|---|---|
| Facial expression | 36 | 6 | median_AU26 | −.834 | .0391 | .8108 |
| Speech acoustics | 72 | 6 | mfcc_1_std | −.775 | .0702 | .6276 |
| Text lexicon | 36 | 216 | punct_emphasis_ratio | −.128 | .0601 | — |
| Eye tracking | 24 | 4 | end_to_begin_left_iris_relative_x | −.947 | .0532 | .567 |
| Thermal imaging | 20 | 20 | forehead_nose_gradient | −.593 | .0058 | .0697 |
| EEG | 20 | 20 | eeg_spectral_entropy | −.439 | .053 | .4657 |
| Posture | 24 | 4 | variance_right_head_angle | +.775 | .2252 | .8365 |
| Gait | 20 | 20 | knee_symmetry_diff | +.336 | .1471 | .9757 |
| Cardiac | 20 | 20 | ecg_lead_ii_max | −.337 | .1458 | .5155 |
| Electrodermal activity | 20 | 20 | eda_microsiemens_mean | +.202 | .393 | .9775 |

Note: The verification document for the text channel reports only Pearson tests and does not provide FDR-corrected values.

In addition to the ten channels in the table above, the unimodal toolbox now also supports a micro-expression optical-flow strain analyzer (`micro_expression`), which detects transient micro-expression burst points of 40–500 ms and performs optical-flow strain analysis on three facial regions. Its principles and usage points are given at the end of Section 4.2. The teaching case in this chapter has not yet incorporated results from this tool, so neither Table 6-1 nor the summary figures include it.

## 4.2 Facial Expression Recognition (`facial_expression`)

The expression-suppression experiment of Gross and Levenson (1993) showed that participants instructed to conceal emotion displayed fewer overt expressions while sympathetic activation increased. This is precisely the physiological prototype of "saying one thing while feeling another." It also suggests that during concealment the face is not blank but leaves traces in regions that are harder to control voluntarily, such as the jaw, chin, and lips. Ekman and Friesen's (1978) Facial Action Coding System (FACS) is anatomically based and decomposes facial movement into action units. For example, AU17 corresponds to chin raise caused by contraction of the mentalis, and AU26 corresponds to jaw drop caused by relaxation of the masticatory muscles.

The platform uses MediaPipe Face Landmarker (Kartynnik et al., 2019) to estimate 478 three-dimensional facial mesh points frame by frame, of which 468 cover the facial surface and 10 describe the bilateral irises. A lightweight regression network then outputs 52 blendshape coefficients, each ranging from 0 to 1 and representing the degree of a certain facial deformation. It should be noted that blendshapes were originally deformation bases in the animation field and are not FACS codes. The platform maps some coefficients to AU labels according to anatomical correspondence (e.g., jawOpen to AU26); this mapping is only approximate, and papers should write "blendshape-based approximate AU estimation" rather than "FACS coding." Frame-level coefficients are summarized into features such as the median and variance of each coefficient across the entire video, while geometric quantities such as head yaw angle (Yaw) and face-box width are also retained.

Step 1 of the card outputs `facial_demo_animation.gif` and key frames for checking whether the mesh fits. Step 2 registers 28 features. Step 3 matches only 6 samples with ratings among the 36 video documents.

![Figure 6-1 Univariate summary for facial expression (Study 2, n = 6)](../../../psychai_outputs/figures/facial_univariate_summary.png)

Reading guide. First read the horizontal axis of Panel A: the range is approximately −0.8 to +0.8, with a dashed line at zero. median_AU26 is the only red bar, extending left to about −0.83, indicating that the larger the median degree of jaw opening, the lower the rated intensity. Immediately after it, median_AU17 extends right to about +0.79; median_AU23 (lip pressing), median_AU15, and median_AU01 are also positive. Reading these bars together reveals an interpretable pattern: high-intensity stimuli are accompanied by chin raise, lip tightening, and jaw closure, consistent with the "clenching the teeth" description during expression suppression.

Now read Panel B: the horizontal axis median_AU26 ranges from about 0.03 to 0.12, and the vertical axis `dv_intensity` from about 59 to 77. Among the six points, the lower-right point (AU26 about 0.12, intensity about 59) is farthest from the group and has strong leverage on the fitted slope. Removing just this point could substantially reduce the correlation strength; this is a typical risk when n = 6.

The verification document reports: median_AU26, r = −.834, β = −154.767, R² = .695, p = .0391, FDR q = .8108; median_AU17, r = +.789, R² = .622, p = .0624, q = .8108.

> In the facial-expression channel (n = 6 matched samples, 28 blendshape-derived features), the median jaw-drop coefficient (AU26) was negatively associated with rated intensity, r = −.83, R² = .70, p = .039; this association did not survive Benjamini–Hochberg correction (q = .81).

There are three reviewer-proofing points. First, when n = 6 the degrees of freedom are only 4, and |r| must exceed about .81 to reach p < .05. A large effect is a necessary condition for significance in a small sample and does not indicate strong evidence. Second, blendshapes are sensitive to lighting, head rotation, and facial occlusion. The appearance of median_Yaw and face-box width in the top ten suggests that head pose may covary with ratings and should be checked as a covariate. Third, the review by Barrett et al. (2019) points out that the same facial action can correspond to different emotions in different contexts. Papers may only state that AU features correlate with ratings, not that "concealed anger was detected."

### Supplement: Micro-Expression Optical-Flow Strain Analyzer (`micro_expression`)

The blendshape features above summarize the expression level across the entire video and cannot capture fleeting micro-expressions. Micro-expressions are involuntary facial actions lasting about 40–500 ms, often occurring when participants try to conceal their true emotions, and are therefore directly relevant to the "saying one thing while feeling another" theme of this section. The unimodal toolbox now also supports a micro-expression optical-flow strain analyzer (`micro_expression`), specifically designed to handle signals at this time scale.

Its computation proceeds in two steps. The first is optical-flow estimation: adjacent frames are compared to determine in which direction and how far each facial pixel moved during that interval, yielding a per-pixel motion field. The second is strain computation: how sharply the motion field varies spatially is examined, that is, whether neighboring pixels move inconsistently. When the whole head translates, all pixels move together and strain is near zero; when the skin is stretched or compressed by local muscles, the motion difference between neighboring pixels increases and strain rises accordingly. Compared with simple displacement, strain is more sensitive to subtle skin deformation and less sensitive to overall head motion, making it suitable for capturing very small micro-expressions.

The platform divides the face into three regions and computes strain separately for each (the specific partitioning is registered in the card parameters), then searches along the time axis for burst points. A burst point is defined as a rapid rise in strain followed by a peak and decline, with the entire process falling within a 40–500 ms time window. Events outside this window are not counted as micro-expressions: shorter durations are mostly noise, and longer ones belong to ordinary macro-expressions. Output features include the number of bursts, peak strain, and duration for each region, helping researchers determine which region transient responses are concentrated in.

Three points should be noted in use. First, to reliably capture events on the order of 40 ms, the video frame rate should be at least 25 frames per second; where conditions permit, a higher-frame-rate camera should be used, and the frame rate should be reported in the Methods. Second, blinking, speaking, and rapid head movements all produce strain spikes resembling bursts, and the corresponding exclusion or correction rules should be reported. Third, as with blendshape features, detecting a strain burst only indicates that a brief local facial deformation occurred; it cannot be written directly as "recognizing some concealed emotion."

## 4.3 Speech Acoustics and Prosody (`unimodal_audio`)

Vocalization can be understood through the source–filter model: the glottis vibrates at the fundamental frequency F0 to produce the sound source, and the vocal tract acts as a filter shaping formants. Emotional arousal increases laryngeal muscle tension and subglottal pressure, raising F0 and loudness and shifting spectral energy toward higher frequencies (Scherer, 2003). The platform combines the openSMILE eGeMAPS parameter set (Eyben et al., 2016) with frame-level spectral features.

The meanings of several core features are as follows:

- F0 is expressed in semitones. The platform uses 27.5 Hz (the lowest piano note, A0) as the reference and converts the fundamental frequency into how many semitones above the reference it lies. This measures pitch differences on a ratio scale matching human auditory perception, so male and female voices can be compared on the same ruler.
- Spectral centroid is the average frequency weighted by the amplitude at each frequency, equivalent to the "center of gravity" of the spectrum. Higher values sound brighter and sharper.
- Zero-crossing rate is the proportion of adjacent sample points between which the signal changes sign. More noise and voiceless consonants yield a higher zero-crossing rate.

The computation of Mel-frequency cepstral coefficients (MFCCs) proceeds in three steps (Davis & Mermelstein, 1980). First, the power spectrum is passed through a set of triangular filters arranged on the Mel scale, densely at low frequencies and sparsely at high frequencies, to mimic the ear's pitch resolution, yielding the energy of each filter. Second, the logarithms of these energies are taken to mimic the ear's loudness perception. Third, a discrete cosine transform compresses the highly correlated energies of adjacent filters into 13 nearly uncorrelated coefficients. Low-order coefficients describe the overall spectral envelope, and high-order coefficients describe details.

The first coefficient (mfcc_1) roughly reflects the overall spectral tilt, i.e., the ratio of low-frequency to high-frequency energy. Its standard deviation across frames, mfcc_1_std, describes the magnitude of timbre fluctuation within a sentence.

Step 1 of the card outputs `audio_opensmile_demo.png` and allows playback of the example audio. Step 2 registers 29 features. Step 3 matches 6 samples among the 72 audio documents.

![Figure 6-2 Univariate summary for speech acoustics (Study 2, n = 6)](../../../psychai_outputs/figures/audio_univariate_summary.png)

Reading guide. Panel A has no red bars, indicating that no feature reaches uncorrected p < .05. The first six bars are all negative and all are dynamic features (labeled D): the greater the fluctuation in mfcc_1, spectral centroid, zero-crossing rate, loudness variation, and mfcc_2, the lower the rated intensity. This consistent direction is more informative than any single p value; it suggests that speech in high-intensity trials is actually "flatter," consistent with deliberate vocal control during concealment. The bars extending right are harmonic-to-noise ratio (HNR) and the 80th percentile of F0, indicating higher intensity when the voice is clearer and higher-pitched.

The horizontal axis of Panel B, mfcc_1_std, ranges from about 97 to 133. Four points cluster on the left between 97 and 101, and only two points lie near 125 and 133; the slope of the fit line is almost determined by these two points.

The verification document reports: mfcc_1_std, r = −.775, R² = .601, p = .0702, q = .6276; spectral centroid standard deviation r = −.734, p = .0964; zero-crossing rate standard deviation r = −.717, p = .1086.

> Acoustic analysis (n = 6, 29 features) showed a negative but non-significant association between MFCC-1 variability and rated intensity, r = −.78, R² = .60, p = .070, q = .63.

There are two methodological pitfalls. First, MFCCs and spectral centroid are highly sensitive to microphone frequency response, recording distance, and room reverberation. If different conditions are recorded on different devices, device differences can masquerade as emotion effects. Second, only 6 of 72 documents were matched; the report should explain why the remaining documents could not be matched, to rule out selective missingness.

## 4.4 Text Psychological Lexicon (`unimodal_text`)

The psychological logic of word-frequency analysis is that the way people use function words and emotion words partly reflects attentional focus and psychological state. For example, the frequency of first-person singular pronouns is related to self-focus (Tausczik & Pennebaker, 2010). LIWC is the representative of this tradition, but its lexicon is protected by commercial license and cannot be distributed within an open-source platform, nor can reviewers check it word by word. The platform therefore uses the open psychological lexicon POPL (PsychAI Open Psychological Lexicon). The word list is released in plain text with the platform, so anyone can check which category a word belongs to.

Feature computation is straightforward: for each document and each psychological category, count how many words in the document appear in that category's word list, then divide by the document's total number of tokens to obtain the category proportion. The punctuation emphasis ratio punct_emphasis_ratio is computed in the same way, i.e., the number of emphasis punctuation marks such as exclamation marks and question marks divided by the total number of tokens.

The text in the teaching case consists of neutral scripts, i.e., sentences that all participants read aloud with identical content or neutral semantics. This design makes the text channel a natural control: if emotion leaks only through "how it is said" and not through "what is said," text features should not correlate with intensity ratings. The verification document shows that 36 documents matched a total of N = 216 records. Among the 15 features, the strongest is punct_emphasis_ratio, r = −.128, R² = .016, p = .060; next are popl_self_reference, r = −.106, p = .122; and popl_agency_drive, r = .095, p = .165.

> Lexical features from neutral scripts (N = 216, 15 POPL features) were not associated with rated intensity; the largest coefficient was for punctuation emphasis, r = −.13, R² = .02, p = .060.

There are two methodological pitfalls. First, the 216 records come from 36 documents and are not 216 independent participants; the Pearson test overestimates degrees of freedom, and formal analysis should use a mixed model with participant as a random effect. Second, proportion features in short texts have very small denominators, so one more or one fewer word can drastically change the proportion; the distribution of token counts per text should be reported.

## 4.5 Eye Tracking (`unimodal_eye_tracking`)

Attention allocation is an early stage of emotion regulation, and avoiding gaze at distressing stimuli is a common regulatory strategy (Holmqvist et al., 2011). The platform does not rely on a dedicated infrared eye tracker but instead uses the 10 iris points in the facial mesh to compute the relative position of the iris center within the eye socket.

The horizontal algorithm is: first measure the horizontal distance from the iris center to the inner canthus, then divide by the distance between the inner and outer canthi to obtain the iris's proportion within the palpebral fissure, and finally subtract 0.5. A result of 0 indicates a centered iris, negative values indicate a shift toward the inner canthus, and positive values indicate a shift toward the outer canthus, with a range of roughly −0.5 to +0.5. The vertical direction is analogous, using the upper and lower eyelids as references. Dividing by the palpebral fissure width cancels scale changes caused by the participant's distance from the camera. These frame-level positions are then summarized into 14 features such as mean, variance, maximum, and last segment minus first segment (end_to_begin).

It should be noted that what is measured here is "where the eyeball is偏向 within the orbit," not "which point on the screen the gaze falls on"; the latter requires per-person calibration.

![Figure 6-3 Univariate summary for eye tracking (Study 2, n = 4)](../../../psychai_outputs/figures/eye_tracking_univariate_summary.png)

Reading guide. The horizontal axis of Panel A extends from −1.0 to +1.0, and the |r| values of the first three bars all exceed .85, yet none is red. This is the figure in this chapter most worth pondering repeatedly, and the reason lies in Panel B: there are only four points. The upper-left point (horizontal axis about −0.005, intensity about 77) sits alone on the left, while the other three points cluster between 0.008 and 0.011; the fit line is almost a straight line connecting the isolated upper-left point to the centroid of the right-hand cluster. When n = 4 the degrees of freedom are 2, and |r| must exceed about .95 to reach p < .05.

The verification document reports: end_to_begin_left_iris_relative_x, r = −.947, R² = .896, p = .0532, q = .567; variance_right_iris_relative_x, r = +.894, p = .1063.

> Iris-position features (n = 4, 14 features) yielded large but non-significant coefficients; the end-to-begin shift of the left iris showed r = −.95, R² = .90, p = .053, q = .57.

There are two proofing points. First, do not write in the abstract that "eye movements were highly correlated with intensity (r = −.95)." With only four points, the 95% CI of the correlation coefficient covers almost the entire range from −1 to 1. Second, webcam iris estimation is affected by blinking and eyelid occlusion, and the exclusion rules for blink frames should be reported.

## 4.6 Facial Infrared Thermal Imaging (`unimodal_thermal`)

Thermal imaging measures infrared radiation from the skin surface. Psychological stress activates the sympathetic nervous system, which via α-adrenergic receptors constricts peripheral arterioles and nasal arteriovenous anastomoses, reducing subcutaneous blood flow and lowering nose-tip temperature. Forehead vessels are weakly innervated by sympathetic vasoconstrictor fibers and their temperature is relatively stable (Ioannou et al., 2014). Therefore, the temperature difference between forehead and nose tip is regarded as a contactless stress index. Participants can hardly control this index voluntarily, making it very suitable for studying "saying one thing while feeling another."

Ordinary face detectors fail on thermal images because thermal images lack visible-light color and texture. The platform uses a dedicated detector trained by the IS2AI team on thermal face data (Kuzdeuov et al., 2022), first locating the face box and then regressing 54 thermal facial landmarks, supplemented by 7 auxiliary points for regions such as the forehead and throat, for a total of 61 points. The ROI segmentation algorithm uses subsets of landmarks to define eight regions: forehead, left and right eyebrows, nose tip, left and right cheeks, chin, and throat. The mean pixel intensity is taken within each region, and two composite indices are derived:

- Forehead–nose temperature difference forehead_nose_gradient: forehead mean minus nose-tip mean.
- Cheek asymmetry: left cheek mean minus right cheek mean.

There are also the inter-frame standard deviation of nose-tip intensity and the last-minus-first segment of the forehead, for a total of 12 features. Note that "intensity" here is thermal grayscale, which can be converted to degrees Celsius only on radiometrically calibrated devices.

![Figure 6-4 Univariate summary for thermal imaging (Study 2, N = 20)](../../../psychai_outputs/figures/thermal_univariate_summary.png)

Reading guide. Panel A has three red bars: forehead_nose_gradient extends left to about −0.59, while nose_tip_intensity and chin_intensity extend right to about +0.55 and +0.50, respectively; the remaining regions such as the throat and eyebrows are all within ±0.25. This combination indicates that the effect is concentrated in the nose tip and chin rather than the whole face warming or cooling together. Such spatial specificity is an important sign of whether thermal results are credible. The 20 points in Panel B are fairly scattered, with the horizontal axis temperature difference ranging from about −45 to 158; there is an isolated point near 158 at the lower right, and the point at −45 on the left indicates that the nose tip is brighter than the forehead.

The verification document reports: forehead_nose_gradient, r = −.593, β = −0.077, R² = .352, p = .0058, q = .0697; nose_tip_intensity, r = +.551, R² = .304, p = .0117, q = .0705; chin_intensity, r = +.501, R² = .251, p = .0245, q = .0982.

The direction of the effect deserves careful discussion. The classic stress model predicts that during high arousal the nose tip cools and the temperature difference increases, whereas here the higher the rated intensity, the brighter the nose tip and the smaller the temperature difference. There are three possible explanations:

- `dv_intensity` is the intensity rating of the stimulus, not the participant's own stress level.
- Nose-tip cooling usually appears tens of seconds after the stimulus, and the whole-segment mean may include the recovery period.
- Positive high-intensity stimuli may be accompanied by increased facial blood flow.

Papers should report the direction faithfully and propose testable explanations in the Discussion, rather than rewriting the hypothesized direction after the fact.

> Thermal ROI analysis (N = 20, 12 features) showed that rated intensity was negatively associated with the forehead–nose gradient, r = −.59, R² = .35, p = .006, and positively associated with nose-tip intensity, r = .55, p = .012, and chin intensity, r = .50, p = .025; none remained significant after Benjamini–Hochberg correction (q = .070–.098).

There are two proofing points. First, ambient temperature, the duration of temperature adaptation after participants enter the laboratory, and occlusion by eyeglasses must all be reported in the Methods. Second, the three features come from the same set of pixels and are not independent of one another; the three significant results cannot be treated as three independent replications.

## 4.7 Central EEG Signals and Spectra (`unimodal_eeg`)

Scalp EEG records the sum of postsynaptic potentials generated synchronously by large populations of cortical pyramidal cells. Rhythms in different frequency bands are associated with different psychological states: Alpha rhythms are enhanced during relaxation, eyes-closed rest, and cortical inhibition; Theta is associated with working memory and emotional processing; and Beta is associated with alertness and motor preparation. Davidson's approach–withdrawal model posits that relative left prefrontal activation corresponds to approach motivation and right prefrontal activation to withdrawal motivation (Coan & Allen, 2004).

For each channel, the platform estimates the power spectrum using Welch's method (Welch, 1967), as follows:

- The continuous signal is segmented into a number of short, overlapping segments.
- Each segment is first multiplied by a window function that tapers at both ends to reduce spectral leakage caused by truncation, and then Fourier-transformed to obtain the power at each frequency for that segment.
- The power spectra of all segments are averaged.

The estimate from a single periodogram is very noisy; averaging markedly reduces the fluctuations. The cost is that each segment becomes shorter, and frequency resolution decreases accordingly.

The relative power of a frequency band is the proportion of the area under the power spectrum curve within that band to the total area across all bands. The commonly used bands are Delta (1–4 Hz), Theta (4–8 Hz), Alpha (8–13 Hz), Beta (13–30 Hz), and Gamma (above 30 Hz); the specific boundaries are registered in the card parameters.

On this basis, the platform computes three classes of derived metrics:

- Frontal Alpha Asymmetry (FAA): the natural logarithm of Alpha power is taken separately for the right and left sides, and the left is then subtracted from the right; this platform uses F4 and F3. Taking logarithms both brings the distribution closer to normality and converts the ratio of the two sides' power into a difference. Because Alpha power is inversely related to cortical activation, a positive FAA means stronger Alpha on the right, i.e., relatively greater activity on the left.
- Spectral entropy: the proportion of total power at each frequency point is treated as a probability distribution, and its information entropy is computed. Entropy is high when energy is spread evenly across frequencies and low when it is concentrated in a few frequencies.
- Hjorth (1970) parameters, which describe the signal in the time domain. Activity is the variance of the signal, corresponding to total power. Mobility is the square root of the ratio of the variance of the signal's first-order change (the difference between adjacent samples) to the variance of the original signal, approximately reflecting mean frequency; the faster the change, the larger the value. Complexity is the mobility of the first-order change divided by the mobility of the original signal, describing the extent to which the waveform deviates from a pure sine wave; a pure sine wave has a complexity of 1, and the more irregular the waveform, the larger the value.

In the teaching case of this chapter, the first segment of the card generates a four-panel figure for the example participant S01's 8-channel, 256 Hz recording, as shown in Figure 6-5. In the latest version, the first segment has been upgraded to a 5-panel static figure plus a separate 360° interactive 3D EEG spatiotemporal surface plot:

- The 5-panel static figure consists, in order, of multi-channel waveforms, the power spectrum, and one top-down scalp topographic map each for the Theta, Alpha, and Beta bands. The three bands are presented side by side, allowing direct comparison of the spatial distribution of different rhythms on the scalp rather than examining only the Alpha band.
- The three-dimensional view that was previously crowded into the static figure in the four-panel layout is now output separately as an independent interactive 3D EEG spatiotemporal surface plot. It unfolds the signal simultaneously along two dimensions—electrode spatial position and time—so that researchers can rotate it 360° with the mouse and zoom in or out to inspect, from any angle, whether abnormal fluctuations occur at a given channel or time period.

The reading guide below refers to the four-panel figure actually output in this case. In the upgraded version, the waveform, power spectrum, and topographic map panels are read in the same way, and the interpolation-extrapolation limitation of the topographic maps applies equally to all three bands.

![Figure 6-5. Four-panel spectral and topographic plot for the EEG example participant S01](../../../psychai_outputs/figures/eeg_demo_spectral.png)

Reading guide. Panel A shows 1-second waveforms for the four channels C3, C4, F3, and F4, each Z-standardized and vertically offset; the vertical-axis values are only offsets and do not represent microvolts. When reading such a plot, one can count the number of peaks within 1 second to roughly estimate the dominant frequency, and check for flat tops (amplifier saturation) or a large drift in a single channel (loose electrode).

Panel B shows the Welch relative power averaged across all 8 channels: Delta 24.0%, Theta 11.8%, Alpha 38.7%, Beta 19.8%, and Gamma 5.7%, summing to 100%. Alpha has the highest proportion, consistent with the typical spectral shape of a quiet waking state. The Theta/Beta ratio in the verification document is 0.594.

Panel C is a top-down scalp topographic map in the international 10–20 system, with the nose pointing up and the ears on the left and right; the 8 black dots are, in order, FP1, FP2, F3, F4, C3, C4, O1, and O2. The color at any scalp location is obtained by a weighted average of the values at the 8 electrodes, with weights decaying with distance according to a Gaussian function: electrodes closer to the location receive greater weight, and more distant electrodes have less influence. The rate of decay is controlled by a width parameter; the larger the width, the smoother the topographic map.

The color scale runs from blue at about 21% to red at about 50%, representing the relative Alpha power at that location. In the figure, C4 on the right is dark red while C3 on the left is blue-green, and the orange of F4 is warmer than the yellow-green of F3, indicating that Alpha in the right hemisphere is overall higher than in the left hemisphere. This is consistent in direction with S01's FAA = +0.286 in the verification document. It must be noted that there are no electrodes at the scalp margins to the left of C3 and to the right of C4; the deepest blue and red there are produced by interpolation and extrapolation and cannot be interpreted as genuine temporal-lobe activity. A topographic map based on 8 electrodes can only reveal broad interhemispheric gradients.

Panel D projects the same values onto a three-dimensional hemisphere, which helps in understanding the stereotaxic positions of the electrodes, but some labels are occluded by the viewing angle. It provides no new information beyond Panel C, and papers usually retain only the two-dimensional topographic map.

The third segment matched N = 20 across 20 documents.

![Figure 6-6. EEG univariate summary (Study 2, N = 20)](../../../psychai_outputs/figures/eeg_univariate_summary.png)

Reading guide. Panel A has no red bars, and all |r| values are below .44. Spectral entropy and Hjorth mobility are negative, while peak-to-peak and RMS are positive; these can be understood together as indicating that trials with higher intensity ratings have larger EEG amplitude and energy more concentrated at low frequencies. Notably, FAA did not enter the top ten, indicating that in these data the approach–withdrawal index is unrelated to stimulus intensity—itself a reportable result. In Panel B, the horizontal axis (spectral entropy) ranges from about 3.2 to 4.47, and the isolated point at 3.2 in the upper left contributes substantially to the slope.

The verification document gives: eeg_spectral_entropy, r = −.439, β = −8.604, R² = .193, p = .053, q = .4657; eeg_peak_to_peak, r = +.372, p = .1063; eeg_hjorth_mobility, r = −.369, p = .1093; eeg_rms_uv, r = +.355, p = .1242; eeg_theta_rel, r = −.313, p = .1788.

> Resting-state spectral analysis of 8-channel EEG (N = 20, 256 Hz) showed a marginal negative association between spectral entropy and rated intensity, r = −.44, R² = .19, p = .053, q = .47; frontal alpha asymmetry was not among the leading predictors.

There are three cautionary points. First, FAA is extremely sensitive to the reference scheme; earlobe reference, average reference, and Cz reference may yield results in opposite directions (Allen et al., 2004), so the reference method must be reported. Second, ocular and muscular artifacts mainly contaminate Delta and Gamma, especially in the frontal channels FP1 and FP2, so the artifact rejection method should be reported. Third, the relative powers of the bands always sum to 1, so structural negative correlations exist among band features and they cannot be treated as five independent findings.

## 4.8 Body Pose Estimation (`unimodal_pose`)

Body posture is regarded as an "embodied" expression of emotion. A lowered head, hunched shoulders, and a rigid upper body are often associated with shame, defensiveness, and anxiety; in socially evaluative situations, participants may control their faces while failing to control their head and shoulders. The platform uses MediaPipe Pose (Bazarevsky et al., 2020) to estimate 33 body keypoints frame by frame, defining tilt angle as the angle (in degrees) between the line connecting two keypoints and the horizontal. A four-quadrant arctangent is used in the computation, which distinguishes leftward from rightward tilt. Head tilt is taken from the line connecting the ipsilateral ear and shoulder, and shoulder tilt from the line connecting the two shoulders; these are then summarized into 9 features, including mean, maximum, variance, and last-segment minus first-segment. A small angular variance means the body is frozen and motionless, which can serve as a behavioral proxy for defensive freezing.

![Figure 6-7. Pose univariate summary (Study 2, n = 4)](../../../psychai_outputs/figures/pose_univariate_summary.png)

Reading guide. In Panel A, all bars are positive; the longest, variance_right_head_angle, is about +0.78, and the maximum and mean of the left head angle are about +0.6. Panel B has only four points, with right head-angle variance on the horizontal axis (about 0.5 to 2.0); the lower-left and upper-right points determine the fitted line. With n = 4, it is not surprising that all bars point in the same direction, because the head-angle features of the same participants are highly correlated with one another.

The verification document gives: variance_right_head_angle, r = +.775, R² = .600, p = .2252, q = .8365; max_left_head_angle, r = +.635, p = .3654; mean_left_head_angle, r = +.592, p = .4077.

> Head and shoulder angle features (n = 4, 9 features) were not associated with rated intensity; the largest coefficient, for right head-angle variance, was r = .78, p = .23, q = .84.

There are two cautionary points. First, pose angles are affected by camera pitch and the participant's seating distance, so they should be corrected using a baseline segment before cross-participant comparison. Second, in videos that capture only the upper body, the confidence of keypoints such as the hips is very low, and they should be excluded according to a keypoint-visibility threshold.

## 4.9 Gait Dynamics Analysis (`unimodal_gait`)

Depression and sadness are accompanied by reduced walking speed, shortened stride length, and a forward-leaning upper body; gait research has provided fairly consistent evidence for this (Michalak et al., 2009). The platform computes the knee angle from the whole-body skeleton: with the knee as the vertex, the angle between the segment from knee to hip and the segment from knee to ankle is calculated. When the leg is fully extended, the angle is about 180°; the deeper the knee flexion, the smaller the angle. Left–right knee symmetry difference is the absolute value of the difference between the mean left knee angle and the mean right knee angle.

The cadence proxy is the dominant frequency of the ankle's longitudinal trajectory, and the stride proxy is the horizontal distance between the two ankles; there are also longitudinal sway of the hip center of mass and ankle lift, for a total of 9 features. They are called "proxies" because monocular video lacks depth information, so the measured values differ systematically from true gait parameters measured by pressure walkways or inertial sensors.

![Figure 6-8. Gait univariate summary (Study 2, N = 20)](../../../psychai_outputs/figures/gait_univariate_summary.png)

Reading guide. In Panel A, the horizontal axis spans only −0.2 to +0.35, and all bars are short; the longest, knee_symmetry_diff, is about +0.34. In Panel B, the 20 points form an almost shapeless cloud, with knee-angle difference on the horizontal axis ranging from 0 to 13 degrees; the slope of the fitted line is supported mainly by two or three points with larger knee-angle differences on the right. This is the typical appearance of a "null-effect" scatterplot and can be contrasted directly with Figure 6-4.

The verification document gives: knee_symmetry_diff, r = +.336, R² = .113, p = .1471, q = .9757; stride_variability_sd, r = −.224, p = .3435; cadence_proxy_hz, r = −.168, p = .4787.

> Gait features derived from whole-body pose estimation (N = 20, 9 features) were unrelated to rated intensity, largest r = .34 for knee-angle asymmetry, p = .147, q = .98.

Cautionary point: gait features address "how one walks." If the experimental task mainly involves viewing stimuli while seated, gait and trial-level emotion have no temporal correspondence, and construct validity is questionable. The method should specify when walking clips were collected and how they relate to the task.

## 4.10 Cardiac Waveforms and Heart Rate Variability (`unimodal_cardiac`)

The heart is innervated by both the sympathetic and parasympathetic nervous systems. The high-frequency component of heart rate variability (HRV) mainly reflects vagal tone and is widely regarded as a physiological index of emotion regulation capacity (Laborde et al., 2017). Standard HRV computation first detects ECG R peaks to obtain the RR interval series between successive heartbeats, and then computes two classes of metrics (Task Force, 1996):

- Time-domain metric RMSSD: the differences between adjacent RR intervals are computed, squared, averaged, and then square-rooted. It reflects the magnitude of beat-to-beat variation in heartbeat intervals and is mainly regulated by the vagus nerve.
- Frequency-domain metric: the high-frequency power of the RR interval series in the 0.15–0.40 Hz range.

In this case, the `unimodal_cardiac` tool reads raw two-lead ECG (lead II and lead V) and photoplethysmography (PPG). The 9 features registered in the second segment are the mean, standard deviation, and maximum of each of the three waveforms; these are waveform amplitude statistics, not HRV metrics derived from RR intervals. Amplitude is mainly affected by electrode placement, skin impedance, and cardiac electrical axis, and is only indirectly related to autonomic tone. This setting is retained in the teaching case so that readers can see clearly that a step of R-peak detection still separates the "cardiac channel" from "HRV metrics." Formal research should enable R-peak detection in the card and report RMSSD and high-frequency power.

![Figure 6-9. Cardiac univariate summary (Study 2, N = 20)](../../../psychai_outputs/figures/cardiac_univariate_summary.png)

Reading guide. In Panel A, ecg_lead_ii_max is about −0.34 and ecg_lead_v (S) (lead V mean) is about +0.31; the remaining bars are shorter, and all PPG-related features are within ±0.2. In Panel B, the horizontal axis is lead II peak value (about 0.5 to 1.5); four low-intensity points cluster in the lower-right region around 1.3 to 1.5 and are the main source of the negative slope.

The verification document gives: ecg_lead_ii_max, r = −.337, R² = .114, p = .1458, q = .5155; ecg_lead_v_mean, r = +.305, p = .1913; ecg_lead_ii_mean, r = −.283, p = .2269.

> Raw ECG and PPG amplitude features (N = 20, 9 features) did not predict rated intensity, largest r = −.34 for lead II maximum, p = .146, q = .52.

There are three cautionary points. First, RMSSD requires at least 1 minute and frequency-domain HRV at least 2 minutes of clean recording; frequency-domain HRV should not be reported for short trials. Second, respiratory rate alters the high-frequency component, so respiration should be recorded or controlled. Third, waveform amplitude features must be explicitly labeled as amplitude, not HRV.

## 4.11 Electrodermal Activity (`unimodal_eda`)

Eccrine sweat glands are innervated only by sympathetic cholinergic fibers, with no parasympathetic antagonism; skin conductance is therefore regarded as the purest peripheral index of sympathetic arousal (Boucsein, 2012). The skin conductance signal can be viewed as the sum of three components:

- A slowly drifting tonic level (SCL).
- A series of stimulus-evoked phasic responses (SCR), each with its own amplitude and latency and roughly shaped as a relatively rapid rise followed by a slow decline.
- Random noise.

The goal of decomposition is to estimate the onset time and amplitude of each SCR from the total signal. The tool in this case extracts only three features from the entire recording—mean, standard deviation, and maximum (in μS)—and has not yet performed SCL/SCR decomposition.

![Figure 6-10. Electrodermal univariate summary (Study 2, N = 20)](../../../psychai_outputs/figures/eda_univariate_summary.png)

Reading guide. Panel A has only three bars: the mean is about +0.20, the maximum about +0.11, and the standard deviation is almost zero. In Panel B, the horizontal axis (mean SCL) is concentrated between 13.0 and 15.6 μS, and the 20 points show no clear trend. The whole-recording mean mainly reflects individual baseline differences, whereas intensity ratings are trial-level variables; this level mismatch is the most likely reason for the null result.

The verification document gives: eda_microsiemens_mean, r = +.202, R² = .041, p = .393, q = .9775; eda_microsiemens_max, r = +.108, p = .6517; eda_microsiemens_sd, r = −.002, p = .9918.

> Skin conductance features (N = 20, 3 features) were not associated with rated intensity, largest r = .20 for mean conductance, p = .393, q = .98.

There are three cautionary points. First, some participants are electrodermal nonresponders, and their proportion and handling should be reported. Second, between-participant SCL differences can be severalfold, so within-participant Z-standardization or baseline subtraction should be performed first. Third, SCR must be time-locked to stimulus onset, typically using a window of 1 to 4 seconds after the stimulus; a whole-recording mean cannot capture this.

## Chapter Summary

The ten unimodal tools share the same pipeline: raw documents first undergo visual quality control in the first segment, a traceable feature table is generated in the second segment, and each feature is regressed in the third segment with BH-FDR correction applied. The newly added micro-expression optical-flow strain analyzer (`micro_expression`) follows the same three-segment card structure, extending facial analysis from the whole-recording level to the 40–500 ms transient scale.

The picture provided by the teaching case is as follows:

- Thermal imaging produced three uncorrected significant and spatially consistent effects in N = 20, but after FDR correction q ranged between .070 and .098.
- Facial and eye-movement analyses showed very large correlation coefficients, but these were based on only 4 to 6 matched samples.
- EEG, gait, cardiac, and electrodermal measures were essentially null results.
- Neutral text, as expected, carried no intensity information.

These results are not yet sufficient to support conclusions about any single channel on their own. Their value lies in providing candidate features for the multimodal fusion in subsequent chapters and in prompting researchers to increase the matched sample size.

## References

Allen, J. J. B., Coan, J. A., & Nazarian, M. (2004). Issues and assumptions on the road from raw signals to metrics of frontal EEG asymmetry in emotion. *Biological Psychology, 67*(1–2), 183–218. https://doi.org/10.1016/j.biopsycho.2004.03.007

Barrett, L. F., Adolphs, R., Marsella, S., Martinez, A. M., & Pollak, S. D. (2019). Emotional expressions reconsidered: Challenges to inferring emotion from human facial movements. *Psychological Science in the Public Interest, 20*(1), 1–68. https://doi.org/10.1177/1529100619832930

Bazarevsky, V., Grishchenko, I., Raveendran, K., Zhu, T., Zhang, F., & Grundmann, M. (2020). *BlazePose: On-device real-time body pose tracking* (arXiv:2006.10204). arXiv. https://doi.org/10.48550/arXiv.2006.10204

Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological), 57*(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

Boucsein, W. (2012). *Electrodermal activity* (2nd ed.). Springer. https://doi.org/10.1007/978-1-4614-1126-0

Coan, J. A., & Allen, J. J. B. (2004). Frontal EEG asymmetry as a moderator and mediator of emotion. *Biological Psychology, 67*(1–2), 7–50. https://doi.org/10.1016/j.biopsycho.2004.03.002

Davis, S., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 28*(4), 357–366. https://doi.org/10.1109/TASSP.1980.1163420

Ekman, P., & Friesen, W. V. (1978). *Facial action coding system: A technique for the measurement of facial movement*. Consulting Psychologists Press.

Eyben, F., Scherer, K. R., Schuller, B. W., Sundberg, J., André, E., Busso, C., Devillers, L. Y., Epps, J., Laukka, P., Narayanan, S. S., & Truong, K. P. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing, 7*(2), 190–202. https://doi.org/10.1109/TAFFC.2015.2457417

Gross, J. J., & Levenson, R. W. (1993). Emotional suppression: Physiology, self-report, and expressive behavior. *Journal of Personality and Social Psychology, 64*(6), 970–986. https://doi.org/10.1037/0022-3514.64.6.970

Hjorth, B. (1970). EEG analysis based on time domain properties. *Electroencephalography and Clinical Neurophysiology, 29*(3), 306–310. https://doi.org/10.1016/0013-4694(70)90143-4

Holmqvist, K., Nyström, M., Andersson, R., Dewhurst, R., Jarodzka, H., & van de Weijer, J. (2011). *Eye tracking: A comprehensive guide to methods and measures*. Oxford University Press.

Ioannou, S., Gallese, V., & Merla, A. (2014). Thermal infrared imaging in psychophysiology: Potentialities and limits. *Psychophysiology, 51*(10), 951–963. https://doi.org/10.1111/psyp.12243

Kartynnik, Y., Ablavatski, A., Grishchenko, I., & Grundmann, M. (2019). *Real-time facial surface geometry from monocular video on mobile GPUs* (arXiv:1907.06724). arXiv. https://doi.org/10.48550/arXiv.1907.06724

Kuzdeuov, A., Aubakirova, D., Koishigarina, D., & Varol, H. A. (2022). TFW: Annotated thermal faces in the wild dataset. *IEEE Transactions on Information Forensics and Security, 17*, 2084–2094. https://doi.org/10.1109/TIFS.2022.3177949

Laborde, S., Mosley, E., & Thayer, J. F. (2017). Heart rate variability and cardiac vagal tone in psychophysiological research: Recommendations for experiment planning, data analysis, and data reporting. *Frontiers in Psychology, 8*, 213. https://doi.org/10.3389/fpsyg.2017.00213

Michalak, J., Troje, N. F., Fischer, J., Vollmar, P., Heidenreich, T., & Schulte, D. (2009). Embodiment of sadness and depression: Gait patterns associated with dysphoric mood. *Psychosomatic Medicine, 71*(5), 580–587. https://doi.org/10.1097/PSY.0b013e3181a2515c

Scherer, K. R. (2003). Vocal communication of emotion: A review of research paradigms. *Speech Communication, 40*(1–2), 227–256. https://doi.org/10.1016/S0167-6393(02)00084-5

Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology. (1996). Heart rate variability: Standards of measurement, physiological interpretation, and clinical use. *Circulation, 93*(5), 1043–1065. https://doi.org/10.1161/01.CIR.93.5.1043

Tausczik, Y. R., & Pennebaker, J. W. (2010). The psychological meaning of words: LIWC and computerized text analysis methods. *Journal of Language and Social Psychology, 29*(1), 24–54. https://doi.org/10.1177/0261927X09351676

Welch, P. (1967). The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms. *IEEE Transactions on Audio and Electroacoustics, 15*(2), 70–73. https://doi.org/10.1109/TAU.1967.1161901

---

[← Previous: Chapter 3](./03_Ch03_Traditional_Statistics_and_Robustness.md) | [Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 5 →](./05_Ch05_NLP_and_Computer_Vision_Toolboxes.md)
