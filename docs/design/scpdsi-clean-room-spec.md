# Self-calibrating Palmer Drought Severity Index (SC-PDSI): clean-room specification

Internal design document (`docs/design/` is excluded from the published docs).
Status: proposed. The open choices in Section 5 await the maintainer's decisions.
Tracking issue: [#1765](https://github.com/monocongo/climate_indices/issues/1765).
Sources: [Wells et al. (2004)](https://doi.org/10.1175/1520-0442(2004)017%3C2335:ASPDSI%3E2.0.CO;2)
and [Palmer (1965)](https://ncei.noaa.gov/monitoring-content/temp-and-precip/drought/docs/palmer.pdf),
both listed in [`sources.yaml`](../research/reference-papers/sources/sources.yaml).

## 1. Provenance

| Source id | Work | PDF pages read | Printed pages read | Offset |
|---|---|---|---|---|
| `wells-2004` | Wells, N., Goddard, S., and Hayes, M. J. (2004), A self-calibrating Palmer Drought Severity Index, J. Climate 17, 2335-2351 | 1-17 (the whole file) | 2335-2351 | printed page = PDF page + 2334 |
| `palmer-1965` | Palmer, W. C. (1965), Meteorological Drought, U.S. Weather Bureau Research Paper No. 45 | 1-64 (the whole file) | title page, ii-vi, 1-58 | PDF pages 1-6 are the unnumbered title page and roman pages ii-vi; for arabic pages, printed page = PDF page - 6 |

No other source was read. Nothing in this document comes from software, from other papers, or from prior knowledge of how this index is computed elsewhere. Where the two papers leave something undetermined, the gap is recorded in Section 5 and is not filled.

Reading-quality note. `palmer-1965` is a scan and was read as page images. Table 12 (printed p. 31, PDF p. 37) is printed sideways in small type, and not every digit in it was legible in the page image. This specification relies only on (a) the Table 12 values that Palmer repeats in the running text on pp. 32-33 and (b) cells that were re-derived arithmetically from Palmer's Eqs. 25 and 28-32 and found consistent with the legible digits. The same caution applies to individual digits quoted from Tables 2, 5, 6, 9, 13 and 16. Anyone who uses those tables as test data should read the cells from the page.

Labels that are not in either paper are marked "(label used here)".

## 2. Scope

This specification covers the monthly self-calibrating Palmer Drought Severity Index as Wells et al. (2004) describe it, starting from the monthly moisture departure $d$. It covers:

- the second approximation of the climatic characteristic, $K'$, and the first-pass moisture anomaly;
- the automatic calculation of separate duration factors for dry and wet spells;
- the month-by-month computation of the three intermediate indices $X_1$, $X_2$, $X_3$, the test for the end of an established spell, and the selection (with later revision, called backtracking) of the reported index value. Wells et al. do not describe this part and rely on Palmer (1965), so it is specified from Palmer (1965);
- the recalibration of the climatic characteristic from the 2nd and 98th percentiles of the first-pass index, and the final index;
- the classification of index values.

The following are inputs and are not specified here: the two-layer water balance, potential evapotranspiration, the potential values, the long-term monthly means, the CAFEC coefficients, the CAFEC precipitation and the moisture departure itself. Each is defined by citation in Section 3.1.

The following are outside the scope: time steps other than one month (Wells et al. say the index can be updated weekly or biweekly but give no separate procedure) (wells-2004, p. 2346); Palmer's original climatic characteristic with the constant 17.67, which the SC-PDSI does not use and which appears here only in checks (wells-2004, p. 2337, Eq. 2); and the NCDC and CPC variants that Wells et al. compare against.

## 3. Notation, inputs and outputs

Index conventions used here: $i$ is the position of a month in the series; $c$ or $c(i)$ is its calendar month (January to December); $t$ is the length of an interval in months; $j$ is a lag in months.

### 3.1 Inputs (computed before the moisture departure; not specified here)

| Symbol | Meaning | Unit | Defined at |
|---|---|---|---|
| $P$ | Precipitation for the month | inches | (palmer-1965, p. 7) |
| $PE$ | Potential evapotranspiration for the month | inches | (palmer-1965, p. 6) (palmer-1965, p. 7) |
| $ET$ | Computed evapotranspiration | inches | (palmer-1965, p. 9) (palmer-1965, p. 10, Table 1) |
| $R$ | Recharge: net gain in soil moisture during the month | inches | (palmer-1965, p. 9) (palmer-1965, p. vi) |
| $RO$ | Computed runoff | inches | (palmer-1965, p. 8) (palmer-1965, p. 9) |
| $L$ | Net loss of soil moisture during the month, from both layers | inches | (palmer-1965, p. 7, Eq. 1) (palmer-1965, p. 7, Eq. 2) (palmer-1965, p. 9) |
| $AWC$, $S'$ | Available water capacity of the soil; available moisture in both layers at the start of the month | inches | (palmer-1965, p. 7) (palmer-1965, p. 10) |
| $PR$ | Potential recharge | inches | (palmer-1965, p. 10, Eq. 3) |
| $PL$ | Potential loss | inches | (palmer-1965, p. 10, Eq. 4) |
| $PRO$ | Potential runoff | inches | (palmer-1965, p. 11, Eq. 5) |
| $\overline{P}_c,\overline{PE}_c,\overline{ET}_c,\overline{R}_c,\overline{RO}_c,\overline{L}_c,\overline{PR}_c,\overline{PRO}_c,\overline{PL}_c$ | Long-term mean of each quantity for calendar month $c$ | inches | (palmer-1965, p. 11) (palmer-1965, p. 12, Table 2) |
| $\alpha,\beta,\gamma,\delta$ | Coefficients of evapotranspiration, recharge, runoff and loss, one value per calendar month | none | (palmer-1965, p. 11, Eq. 6) (palmer-1965, p. 13, Eq. 7) (palmer-1965, p. 13, Eq. 8) (palmer-1965, p. 13, Eq. 9) |
| $\hat{ET},\hat{R},\hat{RO},\hat{L}$ | CAFEC evapotranspiration, recharge, runoff and loss | inches | (palmer-1965, p. 14, Eq. 10) (palmer-1965, p. 14, Eq. 11) (palmer-1965, p. 14, Eq. 12) (palmer-1965, p. 14, Eq. 13) |
| $\hat{P}$ | CAFEC precipitation | inches | (palmer-1965, p. 14, Eq. 14) |
| $d_i$ | Moisture departure for month $i$, $d = P - \hat{P}$ | inches | (palmer-1965, p. 15, Eq. 15) |

Of these, the procedure in Section 4 uses directly only the series $d_i$ and, for each calendar month, the five means $\overline{PE}_c$, $\overline{R}_c$, $\overline{RO}_c$, $\overline{P}_c$ and $\overline{L}_c$. Wells et al. restate all of these definitions in their review section (wells-2004, p. 2336).

Unit. Palmer's water-balance values and departures are in inches of water (palmer-1965, p. 10, Table 1) (palmer-1965, p. 19). Wells et al. state no unit for $d$. Because $\overline{D}$ sits inside a logarithm with fitted constants in the $K'$ equation, $K'$ depends on the unit; see OC-03.

One further input is an option: the calibration interval, which by default is the whole record (wells-2004, p. 2340). See OC-02.

### 3.2 Quantities computed by the procedure

| Symbol | Meaning | Unit | Defined at |
|---|---|---|---|
| $\overline{D}_c$ | Mean of the absolute values of $d$ for calendar month $c$ (see OC-01) | inches | (palmer-1965, p. 25) (palmer-1965, p. v) |
| $K'_c$ | Second approximation of the climatic characteristic for calendar month $c$ | not given | (wells-2004, p. 2337, Eq. 1) (palmer-1965, p. 25, Eq. 26) (palmer-1965, p. v) |
| $Z'_i$ (label used here) | First-pass moisture anomaly, $d_i K'_{c(i)}$; Wells et al. call it a first-order approximation of $Z$ | index number, no unit | (wells-2004, p. 2339) |
| $t$ | Length of an interval | months | (palmer-1965, p. 21) (wells-2004, p. 2341) |
| $S(t)$ (label used here) | Most extreme accumulated moisture anomaly over an interval of length $t$; one set for dry and one for wet conditions | index number | (palmer-1965, p. 20, Table 7) (wells-2004, p. 2341) |
| $m$, $b$ | Slope and y intercept of the straight line relating $S(t)$ to $t$ | index number per month; index number | (wells-2004, p. 2342, Eq. 16) (wells-2004, p. 2343, Eq. 21) |
| $C$ | Index value to which the line is calibrated: $-4$ for dry spells, $+4$ for wet spells | index number | (wells-2004, p. 2342, Eq. 17) |
| $p$, $q$ | Duration factors: weights of the previous index value and of the current anomaly. Subscripts $d$ (dry) and $w$ (wet) are labels used here | none | (wells-2004, p. 2340, Eq. 10) (wells-2004, p. 2342, Eq. 19) (wells-2004, p. 2342, Eq. 20) |
| $X_1$ | Severity index of a wet spell that is becoming established; never negative | index number | (palmer-1965, p. 32) (palmer-1965, p. vi) |
| $X_2$ | Severity index of a drought that is becoming established; never positive | index number | (palmer-1965, p. 32) (palmer-1965, p. vi) |
| $X_3$ | Severity index of a wet spell or drought that has become established; zero when none is established | index number | (palmer-1965, p. 32) (wells-2004, p. 2337) |
| $X$ | The reported index value (PDSI) for the month, chosen from $X_1$, $X_2$, $X_3$ | index number | (palmer-1965, p. 21) (wells-2004, p. 2337) |
| $U_w$ | Effective wetness: amount of wetness that counts toward ending a drought | index number | (palmer-1965, p. 29, Eq. 29) |
| $U_d$ | Effective dryness: amount of dryness that counts toward ending a wet spell | index number | (palmer-1965, p. 30, Eq. 32) |
| $V$ | Accumulated $U_w$ or $U_d$ since the current ending period opened; numerator of Palmer's Eq. 30 | index number | (palmer-1965, p. 29, Eq. 30) (palmer-1965, p. 31, Table 12) |
| $Z_e$ | Moisture anomaly that would end the established spell in a single month | index number | (palmer-1965, p. 29, Eq. 28) (palmer-1965, p. 30, Eq. 31) |
| $Q$ | Denominator of Palmer's Eq. 30, $Z_e$ plus the previously accumulated $V$ | index number | (palmer-1965, p. 29, Eq. 30) (palmer-1965, p. 31, Table 12) |
| $P_e$ | Percentage "probability" that the established spell has ended | percent | (palmer-1965, p. 29, Eq. 30) |
| $j^*$ | Lag of the first month of the current ending period | months | (palmer-1965, p. 29) |
| $f_e$ | Frequency assigned to extreme conditions; 2 percent in Wells et al. | percent | (wells-2004, p. 2339) |
| $\pi_2$, $\pi_{98}$ (labels used here) | 2nd and 98th percentiles of the first-pass index values | index number | (wells-2004, p. 2339, Eq. 9) |
| $\tilde{K}$ | Ratio of the expected to the observed percentile of the index | none | (wells-2004, p. 2339, Eq. 8) |
| $K$ | Self-calibrated climatic characteristic | not given | (wells-2004, p. 2339, Eq. 9) |
| $Z_i$ | Final moisture anomaly (Z index), $d_i K$ | index number, no unit | (wells-2004, p. 2337, Eq. 3) (palmer-1965, p. 19, Eq. 19) |

Palmer notes that $X_1$ and $X_2$, multiplied by 100, can also be read as the percentage chance that a wet spell or a drought has begun (palmer-1965, p. 27) (palmer-1965, p. 32).

### 3.3 Outputs

| Output | Meaning | Defined at |
|---|---|---|
| $X_i$ for every month | The SC-PDSI value, after all revisions by later months | (wells-2004, p. 2345) (wells-2004, p. 2337) |
| $Z_i$ for every month | The final moisture anomaly, usable alone as a single-month measure | (wells-2004, p. 2337, Eq. 3) |
| Class of each $X_i$ | One of 11 named classes | (wells-2004, p. 2336, Table 1) (palmer-1965, p. 28, Table 11) |
| $p_d, q_d, p_w, q_w$; $K'_c$; $\pi_2$, $\pi_{98}$ | Calibration results for the location | (wells-2004, p. 2342, Eq. 19) (wells-2004, p. 2339, Eq. 9) |

### 3.4 Where the two papers use different symbols or words for one quantity

| Quantity | `wells-2004` | `palmer-1965` |
|---|---|---|
| Reported index | "PDSI value", $X_i$ (wells-2004, p. 2337, Eq. 4) | "index of drought (or wet spell) severity", $X$ (palmer-1965, p. vi) |
| Moisture anomaly | $Z$ throughout (wells-2004, p. 2337, Eq. 3) | $z = dk$ for the preliminary estimate, $Z = dK$ for the final one; from p. 23 onward $z$ and $k$ in Eqs. 19-25 are to be read as $Z$ and $K$ (palmer-1965, p. 19, Eq. 19) (palmer-1965, p. 23) |
| Mean absolute departure | $\overline{D}_i$ in Eqs. 1-2, and $\lvert\overline{d}_j\rvert$ in Eqs. 5-6 (wells-2004, p. 2337, Eq. 1) (wells-2004, p. 2338, Eq. 5) | $\overline{D}$; $\overline{d}$ is reserved for the plain mean, which is zero (palmer-1965, p. v) (palmer-1965, p. 16, Table 5) |
| Weights in the recursion | "duration factors" $p$ and $q$; Palmer's values are 0.897 and 1/3 (wells-2004, p. 2340, Eq. 10) | No symbols. Palmer writes $1/3$ and the coefficient $c = -0.103$, so $p = 1 + c$ (palmer-1965, p. 22, Eq. 23) (palmer-1965, p. 22, Eq. 25) |
| Calendar-month index | Subscript $i$ on coefficients and $K$, and $j$ inside sums; $i$ is also used for the time index of $X$ and $Z$ (wells-2004, p. 2336) (wells-2004, p. 2337, Eq. 2) | $i$ is a month in a series; $j$ is a number of months of lag (palmer-1965, p. v) |
| Class names | "Extreme wet spell", "Severe wet spell", "Moderate wet spell", "Mild wet spell", "Normal" (wells-2004, p. 2336, Table 1) | "Extremely wet", "Very wet", "Moderately wet", "Slightly wet", "Near normal" (palmer-1965, p. 28, Table 11) |
| $X_1$ and $X_2$ | Stated both ways; see OC-11 (wells-2004, p. 2337) (wells-2004, p. 2343) | $X_1$ wet, $X_2$ dry (palmer-1965, p. 32) |

## 4. Procedure

Wells et al. summarise the whole procedure in seven steps: compute the departures; compute anomalies with $K'$; compute the duration factors from those anomalies; compute the PDSI; find its 98th and 2nd percentiles; compute new anomalies; compute the SC-PDSI (wells-2004, p. 2345). Their step 1 is an input here. Steps 1-14 below expand the other six.

### Part A. Second approximation of the climatic characteristic

**Step 1. Mean absolute departure.** For each of the 12 calendar months $c$, compute $\overline{D}_c$ as the mean of $\lvert d_i\rvert$ over all months $i$ in the calibration interval whose calendar month is $c$. Depends on OC-01, OC-02. (palmer-1965, p. 25, Table 9) (palmer-1965, p. 16, Table 5)

**Step 2. $K'$ for each calendar month.** For each calendar month $c$ compute

$$K'_c = 1.5\,\log_{10}\!\left(\frac{\dfrac{\overline{PE}_c+\overline{R}_c+\overline{RO}_c}{\overline{P}_c+\overline{L}_c}+2.8}{\overline{D}_c}\right)+0.5 .$$

The means are those of the calendar month concerned, not annual means divided by 12. Depends on OC-02, OC-03, OC-04. (wells-2004, p. 2337, Eq. 1) (palmer-1965, p. 25, Eq. 26) (palmer-1965, p. 26)

**Step 3. First-pass moisture anomaly.** For every month $i$ compute $Z'_i = d_i\,K'_{c(i)}$. Palmer's further adjustment of $K'$ by the constant 17.67 is not applied at any point of the SC-PDSI. (wells-2004, p. 2339) (wells-2004, p. 2345)

### Part B. Duration factors

Carry out Steps 4-9 twice: once for dry conditions with $C=-4$, and once for wet conditions with $C=+4$. The result is two pairs, $(p_d,q_d)$ and $(p_w,q_w)$. (wells-2004, p. 2342) (wells-2004, p. 2343)

**Step 4. Choose the interval lengths.** Fix a set of interval lengths $t_1<t_2<\dots<t_n$, in months, for which extreme accumulations will be found. The text of neither paper lists the lengths. The one example figure in Wells et al. shows ten points for each sign. Depends on OC-05. (wells-2004, p. 2337, Fig. 2) (palmer-1965, p. 20, Table 7)

**Step 5. Find the most extreme accumulation for each length.** For each length $t$, find $S(t)$: for dry conditions the most negative sum of the first-pass anomaly $Z'$ accumulated over an interval of $t$ months, and for wet conditions the most positive such sum. This automates what Palmer did for his driest intervals, which he selected as representing the maximum rate at which negative index values accumulated. Depends on OC-02, OC-06. (wells-2004, p. 2341) (palmer-1965, p. 20, Table 7) (wells-2004, p. 2345)

**Step 6. Screen the points by linear correlation.** Compute the linear correlation between $t$ and $S(t)$ over the points. While the correlation has not reached the threshold of $\pm 0.85$ (negative for dry, positive for wet) and more than four points remain, discard the point with the longest interval and recompute. At least four points must remain for the calculation. Depends on OC-07. (wells-2004, p. 2344) (wells-2004, p. 2345)

**Step 7. Fit the line.** Fit, by least squares, the straight line

$$S(t)=\sum_{i=1}^{t} Z_i = m\,t+b$$

through the points that remain after Step 6. (wells-2004, p. 2343, Eq. 21)

**Step 8. Move the intercept outward.** Keep the slope $m$. Replace the intercept $b$ by a more extreme value, so that the line lies lower than the best-fit line for dry conditions and higher for wet conditions. The purpose is a line that represents the most extreme periods instead of their average; a best-fit line would leave several points beyond it and so let the index pass $\mp 4$. The papers give no rule for the size of the change. Depends on OC-08. (wells-2004, p. 2343) (wells-2004, p. 2337, Fig. 2)

**Step 9. Compute the duration factors.** With the slope from Step 7, the adjusted intercept from Step 8, and $C=-4$ (dry) or $C=+4$ (wet):

$$p = 1-\frac{m}{m+b}, \qquad q=\frac{C}{m+b}.$$

With Palmer's line, $m=-1.236$, $b=-10.764$ and $C=-4$, these give $p=0.897$ and $q=1/3$. Depends on OC-09. (wells-2004, p. 2342, Eq. 19) (wells-2004, p. 2342, Eq. 20) (wells-2004, p. 2345)

### Part C. First-pass index

**Step 10. Compute the index from an anomaly series.** Apply sub-steps 10.1-10.9 to the series $Z'_i$ (Step 3) with the duration factors of Step 9. The result is the first-pass PDSI. The sub-steps are Palmer's computational routine, with the generalised recursion of Wells et al. in place of Palmer's fixed one. Wells et al. describe the three indices only in outline and say that how backtracking works is "beyond the scope of this study". (wells-2004, p. 2345) (wells-2004, p. 2337) (palmer-1965, p. 30)

The recursion used throughout is

$$X_i = p\,X_{i-1}+q\,Z_i ,$$

which with $p=0.897$ and $q=1/3$ is Palmer's $X_i = X_{i-1}+Z_i/3-0.103\,X_{i-1}$. (wells-2004, p. 2340, Eq. 10) (palmer-1965, p. 22, Eq. 25)

**10.1 Starting state.** Before the first month, $X_1=X_2=X_3=0$, $V=0$, no ending period is open, and no month is waiting for its value. Palmer treats an initial month as having a previous index of zero. Depends on OC-22. (palmer-1965, p. 22, Eq. 21) (palmer-1965, p. 27)

**10.2 Candidate indices for month $i$.** Compute

$$X_{1,i}=\max\!\bigl(0,\;p_w X_{1,i-1}+q_w Z_i\bigr), \qquad X_{2,i}=\min\!\bigl(0,\;p_d X_{2,i-1}+q_d Z_i\bigr).$$

$X_{1,i-1}$ and $X_{2,i-1}$ are the values carried from the previous month, which are zero whenever sub-step 10.3, 10.5 or 10.7 has reset them. Depends on OC-11, OC-12. (wells-2004, p. 2343) (palmer-1965, p. 31, Table 12) (palmer-1965, p. 33)

**10.3 If no spell was established at the end of month $i-1$ ($X_{3,i-1}=0$).**

- (a) If $X_{1,i}\ge 1.00$, a wet spell is established. Set $X_{3,i}=X_{1,i}$ and $X_i=X_{3,i}$. The calculation for this spell continues in $X_3$, and the value of $X_1$ carried to the next month is zero.
- (b) If $X_{2,i}\le -1.00$, a drought is established. Set $X_{3,i}=X_{2,i}$ and $X_i=X_{3,i}$. The value of $X_2$ carried to the next month is zero.
- (c) Otherwise $X_{3,i}=0$, and $X_i$ is chosen by sub-step 10.8.

When a spell is established, months that were still waiting under sub-step 10.8 are settled as described there. Depends on OC-13, OC-21. (palmer-1965, p. 32) (palmer-1965, p. 33)

**10.4 If a spell was established at the end of month $i-1$ ($X_{3,i-1}\ne 0$): update $X_3$.** Compute $X_{3,i}=p\,X_{3,i-1}+q\,Z_i$, with the dry pair when the established spell is a drought and the wet pair when it is a wet spell. This value stands unless sub-step 10.7(iii) replaces it. Depends on OC-14. (wells-2004, p. 2340, Eq. 10) (palmer-1965, p. 32)

**10.5 Decide whether an ending period is open.** An ending period is a run of months during which the possible end of the established spell is being evaluated. If none is open, one opens in the first month whose weather opposes the spell: for a drought, the first month with $Z_i\ge -0.15$ (that is, $U_w\ge 0$); for a wet spell, by the mirror-image rule, the first month with $Z_i\le +0.15$ (that is, $U_d\le 0$). If no ending period is open and none opens this month, then $P_e=0$, $X_{1,i}$ and $X_{2,i}$ are set to zero, $X_i=X_{3,i}$, and the month is finished. Depends on OC-15, OC-16. (palmer-1965, p. 29) (palmer-1965, p. 30) (palmer-1965, p. 32)

**10.6 Ending-period arithmetic.** If an ending period is open or opens this month, compute the following.

- Effective wetness or dryness. For a drought, $U_i=U_w=Z_i+0.15$. For a wet spell, $U_i=U_d=Z_i-0.15$.
- Accumulation. $V_i=V_{i-1}+U_i$, where $V_{i-1}=0$ if the ending period opens this month. Months that go against the ending (negative $U_w$, positive $U_d$) are included in the sum. If the sum has the wrong sign ($V_i<0$ for a drought; by the mirror-image rule $V_i>0$ for a wet spell), set $V_i=0$.
- Anomaly needed to end the spell in this month, from the previous month's $X_3$. For a drought, $Z_{e,i}=-2.691\,X_{3,i-1}-1.50$. For a wet spell, $Z_{e,i}=-2.691\,X_{3,i-1}+1.50$.
- Denominator. $Q_i=Z_{e,i}+V_{i-1}$.
- Percentage. $P_{e,i}=100\,V_i/Q_i$. A value above 100 is entered as 100.

Palmer writes the same percentage as

$$P_e=\frac{\displaystyle\sum_{j=0}^{j^*}U_{i-j}}{\displaystyle Z_e+\sum_{j=0}^{j^*}U_{i-j}-U_i}\times 100=\frac{100\,V}{Q},$$

where $j^*$ reaches back to the first month of the current ending period.

The constants $2.691$, $1.50$ and $0.15$ belong to $p=0.897$ and $q=1/3$. Palmer obtains $Z_e$ by setting $X_i=\mp 0.50$ in his recursion, and obtains $0.15$ as the size of the $Z$ that holds $X$ at $\mp 0.50$. Carrying out the same substitutions in the generalised recursion gives $Z_{e,i}=(\mp 0.50-p\,X_{3,i-1})/q$ and $U_i=Z_i\pm 0.50\,(1-p)/q$, with the upper signs for a drought and the lower signs for a wet spell. Neither paper prints these general forms. Depends on OC-15, OC-16, OC-17. (palmer-1965, p. 29, Eq. 28) (palmer-1965, p. 29, Eq. 29) (palmer-1965, p. 29, Eq. 30) (palmer-1965, p. 30, Eq. 31) (palmer-1965, p. 30, Eq. 32) (palmer-1965, p. 31, Table 12) (palmer-1965, p. 32)

**10.7 Act on $P_{e,i}$.**

- (i) $P_{e,i}=0$ (that is, $V_i=0$). The ending period closes and the spell continues. Set $X_{1,i}=X_{2,i}=0$. Set $X=X_3$ for month $i$ and for every earlier month of this ending period.
- (ii) $0<P_{e,i}<100$. The question is undecided. Keep $X_{1,i}$, $X_{2,i}$ and $X_{3,i}$ as computed, and leave $X_i$ waiting. No new spell is established in such a month, even if $X_{1,i}\ge 1.00$ or $X_{2,i}\le -1.00$; the candidate indices continue to be computed until $P_e$ reaches 0 or 100 or the candidate returns to zero.
- (iii) $P_{e,i}=100$. The spell has ended. Its last month is the last month in which the percentage was not greater than zero, that is, the month before this ending period opened. Close the ending period and set $V=0$. If $X_{1,i}\ge 1.00$, a wet spell is established at once: set $X_{3,i}=X_{1,i}$ and carry $X_1=0$. If $X_{2,i}\le -1.00$, a drought is established at once: set $X_{3,i}=X_{2,i}$ and carry $X_2=0$. Otherwise set $X_{3,i}=0$. The months of the ending period, including month $i$, are no longer part of an established spell; their values of $X$ come from $X_1$ or $X_2$ by sub-step 10.8 (a month in which a new spell is established takes $X_3$, which equals the transferred candidate).

Depends on OC-18. (palmer-1965, p. 30) (palmer-1965, p. 32) (palmer-1965, p. 33) (palmer-1965, p. 34)

**10.8 Choose $X$ for months that are not in an established spell.** Take the months in time order.

- If $X_{1,i}=0$ and $X_{2,i}\neq 0$, set $X_i=X_{2,i}$, and give every earlier month that is still waiting its own $X_2$ value.
- If $X_{2,i}=0$ and $X_{1,i}\neq 0$, set $X_i=X_{1,i}$, and give every earlier month that is still waiting its own $X_1$ value.
- If both are non-zero, month $i$ waits for a later month in which one of them returns to zero.

This is Palmer's rule. Wells et al. state a different rule for the same situation: take whichever of $X_1$ and $X_2$ has the larger absolute value. Depends on OC-19, OC-21. (palmer-1965, p. 33) (wells-2004, p. 2337)

**10.9 Values revised later, and months undecided at the end of the record.** A value of $X$ is final only when later months have settled it under 10.7 or 10.8; replacing an earlier value in this way is what Wells et al. call backtracking. For a month that is still undecided when the record ends, Wells et al. give the current value as $X_3$ when $X_3$ is not zero, and otherwise whichever of $X_1$ and $X_2$ is larger in absolute value. Palmer leaves such a month unassigned until later data arrive. Depends on OC-20. (wells-2004, p. 2337) (palmer-1965, p. 33)

### Part D. Self-calibration of the climatic characteristic and final index

**Step 11. Percentiles of the first-pass index.** From the first-pass PDSI values of Step 10, taken together over all calendar months, find the 2nd percentile $\pi_2$ and the 98th percentile $\pi_{98}$. One pair of percentiles serves the whole location, because the correcting ratio is meant to vary over space and not over time. Depends on OC-02, OC-23, OC-24. (wells-2004, p. 2345) (wells-2004, p. 2339) (wells-2004, p. 2338)

**Step 12. Self-calibrated climatic characteristic and final anomaly.** For every month $i$ compute

$$K_i=\begin{cases}K'_{c(i)}\,\dfrac{-4.00}{\pi_2}, & d_i<0,\\[2ex] K'_{c(i)}\,\dfrac{4.00}{\pi_{98}}, & d_i\ge 0,\end{cases}\qquad Z_i=d_i\,K_i .$$

Depends on OC-25. (wells-2004, p. 2339, Eq. 9) (wells-2004, p. 2337, Eq. 3) (wells-2004, p. 2345)

**Step 13. Final index.** Repeat Step 10 (all of sub-steps 10.1-10.9) with the series $Z_i$ of Step 12 in place of $Z'_i$. The resulting $X_i$ are the SC-PDSI. The papers do not say whether the duration factors are computed again from the new anomalies. Depends on OC-10. (wells-2004, p. 2345) (wells-2004, p. 2339)

**Step 14. Classification.** Assign each $X_i$ to one of the 11 classes: extreme, severe, moderate and mild wet spell or drought with limits at $\pm 4.00$, $\pm 3.00$, $\pm 2.00$ and $\pm 1.00$; incipient wet spell or drought between $\pm 0.50$ and $\pm 1.00$; and normal between $-0.50$ and $+0.50$. Depends on OC-26. (wells-2004, p. 2336, Table 1) (palmer-1965, p. 28, Table 11)

General dependencies. Every step assumes a complete monthly series (OC-27) and unrounded arithmetic (OC-28). Several steps touch material that Wells et al. delegate to sources that were not read (OC-29). (wells-2004, p. 2346) (wells-2004, p. 2350)

## 5. Open choices

| Id | What is left open | Where | Options | Evidence in the papers | Paper-side default | Decision | Basis |
|---|---|---|---|---|---|---|---|
| OC-01 | Whether $\overline{D}$ is the mean of the absolute departures, the absolute value of the mean departure, or the plain mean departure. | (wells-2004, p. 2336) (wells-2004, p. 2338, Eq. 5) (palmer-1965, p. 25) | (a) mean of $\lvert d\rvert$; (b) absolute value of the mean of $d$; (c) mean of $d$. | Wells et al. call $\overline{D}_i$ "the average moisture departure for the appropriate month" and write the bar inside the absolute-value signs in Eqs. 5-6, yet describe that term in words as the average absolute value of $d$. Palmer defines $\overline{D}$ as "the mean of the absolute values of $d$". In Palmer's Table 5 the plain mean of $d$ is 0 for every calendar month, and the January $\overline{D}$ of 0.26 equals the sum of the positive and negative totals (9.50 and 9.21) divided by 71 years. Options (b) and (c) would make $K'$ undefined. | (a) | | |
| OC-02 | What the calibration interval governs: the means and $\overline{D}$ in $K'$, the search for extreme accumulations, the percentiles, or all of them; and how months outside the interval are treated. | (wells-2004, p. 2340) | (a) one interval for every statistic, index computed for all months; (b) the interval applies only to some statistics. | Wells et al. say an option defines the calibration interval, that the default is the entire record, and that changing the record changes the index. They do not list the statistics it governs. Palmer computed his coefficients and $\overline{D}$ on a base period and applied them to years outside it (palmer-1965, p. 16, Table 5) (palmer-1965, p. 40). | Entire record for every statistic (the stated default). For a shorter interval: none. | | |
| OC-03 | Unit of $d$ and of the monthly means. | (wells-2004, p. 2337, Eq. 1) (palmer-1965, p. 25, Eq. 26) | (a) inches; (b) any other unit, converted to inches first; (c) another unit used directly. | Palmer's water-balance values and departures are in inches (palmer-1965, p. 10, Table 1) (palmer-1965, p. 19). $\overline{D}$ enters $K'$ inside a logarithm with constants fitted to those data, so $K'$ changes with the unit. Wells et al. state no unit for $d$. | (a) | | |
| OC-04 | What to do when $K'$ cannot be evaluated: $\overline{P}_c+\overline{L}_c=0$, $\overline{D}_c=0$, or a non-positive argument of the logarithm. | (wells-2004, p. 2337, Eq. 1) | Any substitute value or exclusion rule. | Neither paper mentions these cases. Palmer gives a rule for a 0/0 coefficient $\alpha$ (palmer-1965, p. 12) but nothing for $K'$. | none | | |
| OC-05 | The set of interval lengths for which extreme accumulations are found. | (wells-2004, p. 2343) (wells-2004, p. 2337, Fig. 2) (wells-2004, p. 2345) | (a) the ten lengths plotted in Fig. 2 of Wells et al., converted to months; (b) lengths selected as representing the maximum rate of accumulation, as in Palmer's Table 7; (c) every length from one month up to some maximum. | The text of Wells et al. names no lengths. Their Fig. 2 (a weekly example) shows ten points per sign; read from the figure, they lie at about 13, 26, 39 and 52 weeks and then every 26 weeks up to 208 weeks. The text confirms ten points ("all ten points are used") and that seven remain after three are dropped. Palmer's Table 7 used 13 intervals of 3 to 42 months, selected as representing the maximum rate at which negative index values accumulated, and his line was fixed at $t=1$ and $t=48$ months (palmer-1965, p. 20, Table 7) (palmer-1965, p. 21). | none stated in text; the figure indicates ten lengths reaching about four years | | |
| OC-06 | How the most extreme accumulation for a given length is found. | (wells-2004, p. 2341) (palmer-1965, p. 20) | (a) most negative (dry) or most positive (wet) sum of $Z$ over any $t$ consecutive months of the record; (b) sums taken only inside periods already identified as droughts or wet spells; (c) sums counted from the start of a spell. | Palmer selected periods "representing the maximum rate" at which negative index values accumulated over various intervals. Wells et al. say Palmer summed $Z$ "over the periods of severe droughts", and elsewhere speak of "accumulated Z-index values over various lengths of time" (wells-2004, p. 2343). Neither gives a search rule. | (a) | | |
| OC-07 | Details of the correlation screen: the formula for "linear correlation"; whether the threshold is met at exactly 0.85; and what happens when four points remain and the threshold is still not met. | (wells-2004, p. 2344) (wells-2004, p. 2345) | Floor reading: (a) stop discarding at four points and use them regardless; (b) treat the location as failing. | Wells et al. "repeatedly throw out the point corresponding to the longest interval" until a "minimum threshold of ±0.85" is reached, and add a requirement of "at least four points". The example passes at $-0.85983$ after starting at $-0.744922$. No formula is given and the failing case is not discussed. | Discard the longest while the magnitude is below 0.85 and more than four points remain; then fit what remains. | | |
| OC-08 | By how much, and by what rule, the intercept is moved outward. | (wells-2004, p. 2343) | (a) move the line until no retained point lies beyond it; (b) a fixed or proportional offset; (c) move the line through a chosen point. | The text says only: "Only the y intercept was changed; the slope remains the same." The stated aim is a line more representative of the most extreme periods. Palmer drew his line by eye to take in the most severe conditions (palmer-1965, p. 20) (wells-2004, p. 2341). In Fig. 2 the revised lines lie outside the original lines, and they appear to lie at or beyond the plotted points. | none (the figure is consistent with (a), but no rule is stated) | | |
| OC-09 | Degenerate results of the duration-factor calculation: $m+b=0$; $m$ or $b$ with a sign opposite to $C$; $p$ outside the range 0 to 1; a record too short to supply the longer intervals or four points. | (wells-2004, p. 2342, Eq. 19) (wells-2004, p. 2342, Eq. 20) | Reject the location; fall back to Palmer's 0.897 and 1/3; or another rule. | Not covered. Wells et al. analysed only stations with at least 25 complete years (wells-2004, p. 2346). | none | | |
| OC-10 | Whether the duration factors are recomputed from the recalibrated anomalies before the final index is computed. | (wells-2004, p. 2345) | (a) reuse the factors of Step 9; (b) repeat Steps 5-9 on the final $Z$. | Summary step 3 ties the factors to the anomalies of step 2, and step 7 says only "Calculate the SC-PDSI." By Eqs. 19-21, multiplying every $Z$ by one constant multiplies $m$ and $b$ by it, leaves $p$ unchanged and divides $q$ by it, so recomputation would largely cancel the recalibration. | (a) | | |
| OC-11 | Which of $X_1$ and $X_2$ is the wet index and which the dry index, and therefore which duration factors each uses. | (wells-2004, p. 2343) (wells-2004, p. 2337) | (a) $X_1$ wet, $X_2$ dry; (b) $X_1$ dry, $X_2$ wet. | Wells et al. first say $X_1$ and $X_2$ are for a wet or dry spell "respectively", then later write "X1 for dry spells and X2 for wet spells". Palmer uses $X_1$ for wet and $X_2$ for dry throughout (palmer-1965, p. 32). The choice changes labels only, provided wet factors go with the wet index. | (a) | | |
| OC-12 | Whether $X_1$ is held at zero from below and $X_2$ at zero from above. | (palmer-1965, p. 31, Table 12) (palmer-1965, p. 33) | (a) limit at zero as in sub-step 10.2; (b) let the candidates change sign. | Palmer gives no equation. His example shows it: $X_1$ "became zero" in December 1888 from 0.02 with a negative anomaly, and wet months reduce $X_2$ "to zero". Definitions make $X_1$ a wet-spell index and $X_2$ a drought index. | (a) | | |
| OC-13 | The value a candidate index must reach for a spell to be established. | (wells-2004, p. 2337) (palmer-1965, p. 32) | (a) $X_1\ge 1.00$ or $X_2\le -1.00$; (b) $\pm 0.5$. | Wells et al.: "A spell becomes established when it reaches the threshold of ±0.5", justified by the normal range. Palmer: established means $X_1\ge 1.00$ or $X_2\le -1.00$; $\pm 0.50$ is the level at which a spell ends (palmer-1965, p. 28) (palmer-1965, p. 29). Palmer's example follows 1.00: $X_2$ stood at $-0.59$ in February 1890 and drought was established only in March at $-1.12$ (palmer-1965, p. 31, Table 12). Wells et al. say their review is based directly on Palmer (wells-2004, p. 2336). | (a) | | |
| OC-14 | Which duration factors $X_3$ uses. | (wells-2004, p. 2343) | (a) by the kind of spell established: dry pair for a drought, wet pair for a wet spell; (b) by the sign of the current anomaly; (c) another rule. | Wells et al. create two instances of Eq. 18, for the two candidate indices, and say nothing about $X_3$. They describe the two sets as "one each for dry periods and wet periods" (wells-2004, p. 2342). $X_3$ takes over the value of $X_1$ or $X_2$ when a spell is established (palmer-1965, p. 32). | (a) | | |
| OC-15 | Whether the constants in the end-of-spell equations ($2.691$, $1.50$, $0.15$) are kept as printed or re-derived from the location's duration factors; and, if re-derived, whether Palmer's rounding of 0.1545 to 0.15 is kept. | (palmer-1965, p. 29, Eq. 28) (palmer-1965, p. 29, Eq. 29) (palmer-1965, p. 30, Eq. 31) (palmer-1965, p. 30, Eq. 32) | (a) printed constants; (b) $Z_e=(\mp0.50-pX_{3,i-1})/q$ and $U=Z\pm0.50(1-p)/q$ with the pair that $X_3$ uses. | Palmer derives the constants by substituting $X=\mp0.50$ into his Eq. 25 and $\Delta X=0$ into Eq. 24, so they are consequences of 0.897 and 1/3. He defines $Z_e$ as the anomaly that ends a spell in a single month. Wells et al. say the SC-PDSI replaces the duration factors and "all empirical constants" (wells-2004, p. 2337) (wells-2004, p. 2345) but print no revised end-of-spell equations. | (b), because only it keeps Palmer's definition of $Z_e$ true once $p$ and $q$ change; the rounding question has no default | | |
| OC-16 | The wet-spell forms of two rules Palmer writes only for droughts: when an ending period opens, and when the accumulated $V$ is reset to zero. | (palmer-1965, p. 29) (palmer-1965, p. 30) | (a) mirror images: opens at the first month with $U_d\le0$; $V$ reset to 0 when the sum of $U_d$ is positive; (b) another reading. | Palmer states "the first month having $Z\ge-0.15$" and "If $\Sigma U_w<0$, $\Sigma U=0$" for droughts, then says wet spells need "some sign changes" and that $U=U_d$ in Eq. 30. Table 12 shows the wet-spell case: after June and July 1888 the wet August returns $P_e$ to 0. | (a) | | |
| OC-17 | What to do when $Q\le 0$, so that $P_e$ is negative or undefined. | (palmer-1965, p. 29, Eq. 30) | (a) treat the spell as ended; (b) treat $P_e$ as 0; (c) another rule. | Not covered. It can arise when $X_{3,i-1}$ has already drifted inside about $\mp0.56$ without an ending period having opened, which makes $Z_e$ change sign; near-normal months slightly on the spell's side of $\mp0.15$ allow this. Palmer says a drought has definitely ended when the index reaches $-0.50$. | none | | |
| OC-18 | How a new spell is established in connection with an ending period: whether the test at $P_e=100$ uses only that month's $X_1$ and $X_2$ or also earlier months of the ending period; and what happens when the candidate of the same sign as the old spell is beyond $\mp1.00$. | (palmer-1965, p. 33) (palmer-1965, p. 34) | (a) test the current month's candidates in the month $P_e$ reaches 100; (b) establish the new spell from the first month the candidate passed the threshold; (c) other. | Palmer: a candidate that passes 1.00 while the drought has not ended cannot start a wet spell "unless the drought ends", and its computation continues until $P_e$ reaches 0 or 100 or it returns to zero. In Table 12, $X_1$ was 1.35 in March 1891 with $P_e$ at 81; the wet spell appears in $X_3$ only in May, when $P_e$ reached 100, with $X_3=X_1=1.60$ (palmer-1965, p. 31, Table 12). The same-sign case is not discussed. | (a) | | |
| OC-19 | The rule for choosing between $X_1$ and $X_2$ when no spell is established. | (palmer-1965, p. 33) (wells-2004, p. 2337) | (a) Palmer: the index that is non-zero when the other returns to zero, assigned back through the waiting months; (b) Wells et al.: each month, the index with the larger absolute value; (c) rule (a) for settled months and rule (b) only for months not yet settled. | Palmer describes rule (a) through his example and calls it "somewhat arbitrary". Wells et al. give rule (b): "which is simply the index with a larger absolute value", and then defer the details of backtracking to Palmer. In the Table 12 months checked for this specification (October-November 1888, January-February 1889, December 1889-January 1890, February and April 1891) both rules pick the same index (palmer-1965, p. 31, Table 12). | (a) for months that later months settle; see OC-20 for the rest | | |
| OC-20 | The value reported for a month still undecided when the record ends (an open ending period, or both candidates non-zero). | (wells-2004, p. 2337) (palmer-1965, p. 33) | (a) $X_3$ if non-zero, otherwise the larger in absolute value of $X_1$, $X_2$; (b) leave the month without a value; (c) other. | Wells et al. give (a) as the value for the current month and say it may later be replaced. Palmer says the assignment "must await further developments". Wells et al. left the last two years out of their analysis to reduce the effects of backtracking (wells-2004, p. 2347). | (a) | | |
| OC-21 | Cases the selection rule does not cover: $X_1=X_2=0$ with no spell; both candidates returning to zero in the same month while earlier months wait; a spell becoming established while the other candidate is non-zero or while earlier months wait; and what the other candidate's carried value is after establishment. | (palmer-1965, p. 33) | For each case: $X=0$; the established candidate assigned back; or another rule. | Not covered. Palmer's examples show the transferred candidate carried as zero after establishment ($X_2$ is 0 in April 1890 after $-1.12$ in March) and both candidates at zero while a spell continues undisturbed (palmer-1965, p. 31, Table 12). With separate wet and dry duration factors these cases are less remote than with Palmer's single pair. | none | | |
| OC-22 | Starting values at the first month of the record, and whether early months are set aside. | (palmer-1965, p. 22, Eq. 21) | (a) all three indices and $V$ zero; (b) another start, or a discarded run-in period. | Palmer treats an initial month as following an index of zero. The first values of his long series agree: January 1887, $-0.21\times2.58/3=-0.18$ (palmer-1965, p. 16, Table 5) (palmer-1965, p. 35, Table 13). Wells et al. disregarded the first four years in their analysis, without saying this is part of the computation (wells-2004, p. 2347). | (a) | | |
| OC-23 | The method for computing the 2nd and 98th percentiles from a finite set of values. | (wells-2004, p. 2339, Eq. 9) | Any sample-percentile rule (nearest rank, interpolation between ranks, and so on). | The percentiles are named and no method is given. | none | | |
| OC-24 | Which index values enter the percentiles: the values after all backtracking or provisional ones; all months of the record or only the calibration interval; with or without early and late months. | (wells-2004, p. 2345) (wells-2004, p. 2340) | (a) final first-pass values for all months of the calibration interval; (b) a subset. | The summary says "Find the 98th and 2d percentile values of the PDSI" computed in the step before. The default calibration interval is the whole record. The exclusion of the first four and last two years is described for the evaluation only (wells-2004, p. 2347). | (a) | | |
| OC-25 | What to do when a percentile has the wrong sign or is zero ($\pi_2\ge0$ or $\pi_{98}\le0$), which makes the ratio in Eq. 9 negative or undefined. | (wells-2004, p. 2339, Eq. 9) | Leave $K=K'$ on that side; reject the location; or another rule. | Not covered. | none | | |
| OC-26 | Class limits and names: the class of exactly $\pm4.00$; values that fall between printed limits (for example 0.495); and which set of names to use. | (wells-2004, p. 2336, Table 1) (palmer-1965, p. 28, Table 11) | (a) Palmer's limits ($\ge4.00$, $\le-4.00$) with half-open intervals between the printed limits; (b) Wells's Table 1 as printed ("Above 4.00", "Below −4.00"). | Wells's Table 1 leaves exactly $\pm4.00$ unassigned, but their Tables 2 and 3 count extremes as $\le-4.00$ and $\ge4.00$ (wells-2004, p. 2342, Table 2). Palmer's Table 11 uses $\ge4.00$ and $\le-4.00$. Both tables print limits to two decimals and leave gaps. The names differ (Section 3.4). | (a) for the limits; none for the gaps and the names | | |
| OC-27 | Missing months in the departure series. | (wells-2004, p. 2346) | Reject the series; restart the recursion after a gap; fill the gap. | Not covered. Wells et al. used stations with at least 25 serially complete years and a serially complete divisional dataset (wells-2004, p. 2348). | none | | |
| OC-28 | Rounding of intermediate values, and whether the tests at 1.00, 0.50 and 100 percent use rounded values. | (palmer-1965, p. 31, Table 12) | (a) no rounding of intermediates; (b) two decimals as in Palmer's hand computation. | Palmer's tables carry two decimals and whole percentages. His printed results for the Fig. 2 sequences differ from the unrounded recursion by up to 0.03 (Section 6, check 5). Neither paper prescribes rounding. | none | | |
| OC-29 | Whether to consult the sources to which Wells et al. delegate detail. | (wells-2004, p. 2344) (wells-2004, p. 2350) (wells-2004, p. 2337) | (a) settle OC-05 to OC-10 and OC-14 to OC-21 by decision, staying clean-room; (b) consult the delegated sources, which ends the clean-room condition. | Wells et al. refer to Wells (2002) "for more details", state that the SC-PDSI source code can be downloaded, and say backtracking is "beyond the scope of this study". None of these was read. | none | | |

## 6. Checks from the papers

Checks 1-13 need no data beyond what is printed in the papers. Checks 14-17 need data that the papers do not contain.

| No. | What it is | Where | Inputs needed | What it tests |
|---|---|---|---|---|
| 1 | Palmer's line reproduces Palmer's duration factors: $m=-1.236$, $b=-10.764$, $C=-4$ give $p=0.897$, $q=1/3$. | (wells-2004, p. 2342, Eq. 19) (palmer-1965, p. 22, Eq. 25) | None. | Step 9. |
| 2 | Palmer's extreme-drought line passes through $t=1$, $\Sigma z=-12.0$ and $t=48$, $\Sigma z=-70.1$; at $X=-4.0$ and $t=12$ the accumulated anomaly is $-25.60$. | (palmer-1965, p. 21, Eq. 20) (palmer-1965, p. 23) (wells-2004, p. 2341, Eq. 11) | None. | The line form used in Steps 7-9. |
| 3 | Anomaly needed to hold the index constant: $z=-0.309$ holds $X=-1.0$ and $z=-0.927$ holds $X=-3.0$, at either $t=2$ or $t=10$. | (palmer-1965, p. 22, Table 8) | None. | The recursion with $p=0.897$, $q=1/3$. |
| 4 | Three dry months of 1947 in central Iowa: $Z=-2.42,-3.15,-3.14$ give $X=-0.81,-1.78,-2.65$. The July anomaly is $d=-1.89$ times $K=1.28$. | (palmer-1965, p. 27, Table 10) (palmer-1965, p. 26) | The three $Z$ values; start at zero. | Sub-steps 10.1, 10.2 and 10.4 with Palmer's factors. |
| 5 | Six months of $z=-1.0$ then four of $z=-4.0$: printed severity $-1.54$ after month 6 and $-5.55$ after month 10. Four months of $z=-4.0$ alone: printed $-4.53$. The unrounded recursion gives $-1.55$, $-5.57$ and $-4.56$, so agreement is to a few hundredths (see OC-28). | (palmer-1965, p. 27) (palmer-1965, p. 21, Fig. 2) | None. | The recursion; rounding tolerance. |
| 6 | Decay under normal weather: with $Z=0$, $X=-1.10$ becomes $-0.99$ after one month and $-0.52$ after seven; $Z=+2.97$ would bring $-1.10$ to zero in one month. | (palmer-1965, p. 28) | None. | The recursion. |
| 7 | August 1933, western Kansas: previous index $-4.07$, $Z=+3.59$ give $Z_e=+9.45$, $U_w=+3.74$, $P_e=40$ percent, and an index of $-2.45$ at the end of the month. | (palmer-1965, p. 29) (palmer-1965, p. 30) | None. | Sub-steps 10.4-10.6 with Palmer's constants. |
| 8 | The 40-month worked example of the whole routine (April 1888 to July 1891, western Kansas), with a column for every intermediate quantity and a month-by-month commentary. Values confirmed in the text: start from $X_1=0.27$ after March 1888 ($Z=+0.81$); April 1888 $Z=3.13$, $X_1=X_3=1.28$; May $X_3=1.55$; June $Z=-0.73$, $Z_e=-2.67$, $U_d=-0.88$, $P_e=33$, $X_2=-0.24$, $X_3=1.15$; July $P_e=26$, $X_2$ at 8 percent; August $P_e=0$; December 1888 $P_e=100$; August 1889 $P_e=13$, $X_2=-0.02$, $X_3=0.98$; September 1889 $P_e=100$, $X=-0.70$; March 1890 drought established; April 1890 $P_e=100$; greatest severity $-3.22$ in September 1890; drought ended and wet spell begun by May 1891. | (palmer-1965, p. 31, Table 12) (palmer-1965, p. 32) (palmer-1965, p. 33) | Column 2 of the table ($Z$) and the starting value. | All of Step 10 with $p=0.897$, $q=1/3$ and the printed constants, including the choice of $X$ and its later revision. |
| 9 | $K'$ for nine places and 12 months. Two cells were recomputed for this specification from the means in Table 2 and $\overline{D}$: western Kansas January (means 0.05, 0.34, trace, 0.37, 0.02; $\overline{D}=0.26$) gives 2.25; central Iowa July (6.13, 0, 0, 3.44, 2.12; $\overline{D}=1.12$) gives 1.31. Both match the table as read from the scan. | (palmer-1965, p. 25, Table 9) (palmer-1965, p. 12, Table 2) | Monthly means from Table 2 (also Table 20 on p. 47 for North Dakota) and $\overline{D}$ from Table 9, 5 or 6. | Step 2. |
| 10 | $\overline{D}$ for each calendar month in western Kansas and central Iowa, with the positive and negative totals and the zero mean printed beneath the departure tables. | (palmer-1965, p. 16, Table 5) (palmer-1965, p. 17, Table 6) | The departures in the same tables, for the base years named in the footnotes. | Step 1 and OC-01. |
| 11 | Complete monthly series of Palmer's original index for western Kansas (1887-1962) and central Iowa (1930-1962). The first values confirm the zero start: January 1887, $-0.18$; January 1930, $0.26\times1.55/3=0.13$. | (palmer-1965, p. 35, Table 13) (palmer-1965, p. 41, Table 16) | $d$ from Tables 5 and 6; Palmer's final $K$ from column 7 of Table 3 (p. 12); $p=0.897$, $q=1/3$. | Step 10 end to end, for the original index (not the self-calibrated one). |
| 12 | Lists of drought periods (first month, last month, maximum severity, months in each class) for western Kansas, central Iowa and northwestern North Dakota. | (palmer-1965, p. 43, Table 17) (palmer-1965, p. 44, Table 18) (palmer-1965, p. 48, Table 21) | The series of check 11 (the North Dakota series is not printed). | Establishment and ending of spells; Step 14. |
| 13 | Departures and anomalies for western Kansas, June 1932 to May 1935 (columns 12 and 14). | (palmer-1965, p. 15, Table 4) (palmer-1965, p. 12, Table 3) | $d$ from column 12 and Palmer's $K$ from Table 3. | The product $Z=dK$ only; the $K$ is Palmer's, not the self-calibrated one. |
| 14 | Correlation screen at Sidney 6 NNW, Nebraska (1948-2001): the ten dry points have a correlation of $-0.744922$; after the three longest are dropped the seven remaining points give $-0.85983$; all ten wet points are used. | (wells-2004, p. 2344) (wells-2004, p. 2345) (wells-2004, p. 2337, Fig. 2) | Station data not in the paper (and the example is weekly). | Steps 5-8. |
| 15 | Time series of the original and self-calibrated index at Minden and Crescent Lake, Nebraska; frequency distributions at Minden and Clay Center. | (wells-2004, p. 2338, Fig. 3) (wells-2004, p. 2339, Fig. 4) (wells-2004, p. 2340, Fig. 5) | Station temperature, precipitation and soil data not in the paper. | Whole procedure, by visual comparison only. |
| 16 | Frequency statistics of the self-calibrated index. At 156 Nebraska stations: average time at or below $-4.00$ is 1.93 percent and at or above $4.00$ is 2.11 percent; 98.08 percent of sites have extreme drought between 1 and 3 percent of the time. At 761 stations: 1.85 and 2.32 percent; 85.15 percent of sites. For the 344 climate divisions: no division in extreme drought more than 8 percent of the time and all but nine below 5 percent. | (wells-2004, p. 2342, Table 2) (wells-2004, p. 2342, Table 3) (wells-2004, p. 2350) | Station and divisional data not in the paper. | Whole procedure, statistically. |
| 17 | Maps and distribution plots for the 344 climate divisions. | (wells-2004, p. 2343, Fig. 7) (wells-2004, p. 2344, Fig. 8) (wells-2004, p. 2345, Fig. 9) | Divisional data not in the paper. | Whole procedure, statistically. |

Stated properties that an implementation can be tested against with any input series:

- After recalibration the index should be extreme (beyond $\pm4$) about 2 percent of the time, and its range should be close to $-5$ to $5$. Because the recalibration is applied once, these are approximate targets, not identities. (wells-2004, p. 2346) (wells-2004, p. 2349)
- For dry conditions, lowering the intercept $b$ makes $p$ larger and $q$ smaller. (wells-2004, p. 2343)
- Changing the period of record used for calibration changes the index values. (wells-2004, p. 2340)
- The reported value equals $X_3$ in every month that finally belongs to an established spell, and $X_1$ or $X_2$ otherwise. (palmer-1965, p. 32) (palmer-1965, p. 33)
- When $P_e=0$ in an established spell, $X_1$ and $X_2$ are zero. (palmer-1965, p. 32)
- $P_e$ never goes below 0 or above 100. (palmer-1965, p. 29) (palmer-1965, p. 32)
- It follows algebraically from $Q_i=Z_{e,i}+V_{i-1}$ and $V_i=V_{i-1}+U_i$ that, when $Q_i>0$, $P_e$ reaches 100 exactly when $U_i\ge Z_{e,i}$. (palmer-1965, p. 29, Eq. 30) (palmer-1965, p. 31, Table 12)
- As an input check, the mean of $d$ over the calibration years is zero for each calendar month. (palmer-1965, p. 14) (palmer-1965, p. 16, Table 5)
