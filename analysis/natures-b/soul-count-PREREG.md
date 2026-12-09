# The first count of souls: pre-registration

Written 9 December 2026, before computing any of it. The question is Diego's, from the start: how many souls does the space hold? This note asks how many natures stage A's fingerprint can tell apart, in bits. The data is the stage A run `q38-27b-abl__natures_a_rung1_exp`. The fingerprints are the 204 numbers, standardised by the main set's means and sds, as in `stage_b.py`. The method is the lead's. The free choices are fixed here.

## 1. Identification (a lower bound)

- **Crossed set: 40 natures × 15 costumes, leave-one-costume-out.**
  - For each costume in turn, each nature's fingerprint under that costume is assigned to the nearest of the 40 nature centroids, by Euclidean distance.
  - Each centroid is that nature's mean over the other 14 costumes.
  - Accuracy is taken over the 600 assignments.
- **Experiences set: 20 natures × 10 histories, leave-one-history-out.**
  - Centroids are means over the other 9 histories.
  - Accuracy is over 200 assignments. The same is also reported with heavy histories held out against ordinary-only centroids.
- **Bits implied.** The primary figure is Fano's lower bound on the information transmitted: I ≥ log2 K − H(Pe) − Pe · log2(K − 1), where Pe is the error rate and K the number of natures. The plug-in mutual information of the confusion matrix is reported beside it.
- **This is a lower bound, and it is capped at log2 K:** 5.32 bits for 40 natures and 4.32 bits for 20.

## 2. Channel capacity (an upper bound)

- **Signal and noise.**
  - Signal is the variance between natures: the variance of the 40 nature means, less the within-nature variance / 15.
  - Noise is the variance within nature: costume plus residual.
  - Both are computed in the crossed set.
- **Per dimension.** For each of the 5 replicated factors, and separately for the 20 principal components above the null (fit on the main set, as in N2), the character's score on that dimension gives S and N. The figure is the sum over dimensions of ½ log2(1 + S/N).
- **Correlations.** The dimensions can be correlated within the crossed set. So the joint Gaussian capacity, ½ log2 det(I + N⁻¹S) from the signal and noise covariance matrices, is reported too.
- **Interval.** A bootstrap 95% interval comes from 1,000 draws that resample natures and costumes independently.
- **What this bounds.** It is an upper bound for souls described in words and read by questionnaire, under Gaussian assumptions. It is limited by the 40-phrase pool the natures were built from: more varied natures could hold more.
- **Number of souls.** The count is 2^bits.

## 3. How the count grows with items

- The identification of section 1 (crossed set) is repeated on random subsets of 12, 24 and 48 of the 114 base items (20 draws each), on the delivered 48-prompt short form, and on all 114.
- A reaction item brings its 4 numbers.
- Accuracy and Fano bits are reported per size, with the joint capacity alongside.

## The three numbers for a newcomer

1. The bits: the capacity estimate, with its interval.
2. The count of souls those bits imply.
3. The bound that applies: identification as the floor (capped at 40 natures), capacity as the ceiling for word-built, questionnaire-read souls.
