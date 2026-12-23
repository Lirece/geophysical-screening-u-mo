# Spatial validation of geophysical screening for uranium and molybdenum

**Version 3.0.0** · [Yuanzhe Wu](https://orcid.org/0000-0001-7380-2299)

Geophysical screening of uranium and molybdenum enrichment in coal-bearing strata using spatially grouped validation.

This software accompanies the study *Laboratory geophysical proxies for screening uranium and molybdenum enrichment in coal-bearing strata of Xinjiang, NW China*.

## Data and scope

The example file `SIMULATED.csv` contains 110 synthetic records for 100 simulated parent samples. Its invented measurements, spatial codes and associations exercise the workflow with replicates, ties and missing values. It supplies no study observations or actual fold assignments. Use it to check the workflow. Reproducing the numerical estimates in the paper requires the original study data.

## Use and citation

The [Non-Commercial Academic Research License](LICENSE) permits non-commercial academic use, modification and redistribution under the same terms. Retain the original attribution and license, identify and date changes, and cite the software version. Commercial use requires separate written permission. Third-party software and weights have their own terms.

Wu, Y. *Spatial validation of geophysical screening for uranium and molybdenum* (Version 3.0.0) [Software]. [GitHub](https://github.com/Lirece/geophysical-screening-u-mo/releases/tag/v3.0.0).

See [CITATION.cff](CITATION.cff). Record your Python version, platform, dependencies and the release tag or commit used.

## Run the main analysis

Use Python 3.11 in a dedicated environment. The tested interpreter was CPython 3.11.9. Install the dependencies from requirements.txt. The main program runs offline and does not require a GPU or pretrained weights. From the repository root (the directory containing `run.py`), run

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m unittest -v
python run.py --all --output demo_selected
python run.py --all --choices demo_selected/choices.csv --output demo_refit
python run.py --output demo_loco
python run.py --choices demo_loco/choices.csv --output demo_loco_refit
python verify_demo.py
```

Use a local filesystem with support for directory rename. Linux requires libc and a filesystem supporting renameat2 with RENAME_NOREPLACE. The programs stage files beside the destination and commit only after success. Both entry points set numerical pool limits to one before scientific imports. The logged limits describe configured capacity, not observed CPU usage.

The first analysis selects the auxiliary model and GR weight anew within each development set. The second validates the saved choices and refits the same configurations. All output directories must be new. Leave Python assertions enabled. Use `--input measurements.csv` for a dataset with the schema below. Without `--all`, both commands evaluate coalfield holdouts only. Always use the same scope in both commands.

The three schemes are leave-one-coalfield-out (LOCO, Coalfield), leave-one-locality-out (LOLO, Location) and leave-one-sampling-group-out (LOGO, Group_ID). The example with `--all` has 35 outer folds and 140 configurations. Every parent has one held-out evaluation per scheme.

## Input CSV

Use UTF-8 CSV with optional BOM, standard quoting, unique nonempty headers and complete rows. The five identifier and material columns are opaque text. Leading zeros are significant. Empty or padded labels are invalid. Use plain finite decimal or scientific notation and signed 64-bit integers for priorities and order. Only a genuinely empty physical property cell denotes missing data. A literal NA in a numeric column is invalid.

For example, the first two input lines are

```csv
Sample_ID,sample_order,tie_priority,cal_priority,Coalfield,Location,Group_ID,Lithology,DEN,GR,MS,Vp,RES,U_CC,Mo_CC,U
synthetic_0000,0,93,9,0,0,0,Coal,2.26749,2,,2746,79.60997,3.5,0.6,10.15
```

Every row represents a parent or a replicate measurement of a parent. Supply quality-controlled observations. Mark unavailable physical measurements with empty cells. The program takes the median of each available property within each parent before computing features. All replicates must agree on identifiers, priorities, lithology and targets. Use the indicated units before reading the CSV.

| Column | Unit | Required meaning |
|---|---|---|
| DEN | g/cm³ | Density, positive when measured |
| MS | 10⁻³ SI | Magnetic susceptibility, reported in units of one thousandth SI |
| GR | μGy/h | Natural gamma dose rate |
| RES | MΩ·m | Raw, untransformed electrical resistivity, nonnegative when measured |
| Vp | m/s | P-wave velocity |
| U | μg/g | Measured uranium concentration on the original scale |
| U_CC | dimensionless | Uranium concentration coefficient |
| Mo_CC | dimensionless | Molybdenum concentration coefficient |
| Sample_ID | key | Opaque parent identifier shared by replicates |
| Coalfield, Location, Group_ID | keys | Nested spatial units. Each group belongs to one locality and each locality to one coalfield |
| Lithology | category | Material class, e.g. Coal or Rock |
| sample_order | integer | Unique stable order per parent, used for fitting, resampling and holdout membership |
| tie_priority | integer | Unique, predetermined priority per parent. Smaller values win equal scores |
| cal_priority | integer | Unique priority per group, constant for all its members. Controls detector calibration |

**Enter raw RES in MΩ·m.** The code computes `log10(RES + 0.001)` internally for the screening features that use log resistivity. The quantitative forest uses raw RES. Supply nonnegative U, U_CC and Mo_CC. Calculate the concentration coefficients by dividing concentration by the corresponding independently specified lithology-specific background. Never estimate a background using held-out targets.

Assign stable orders and priorities before evaluation. For an established study carry the existing integer priorities through anonymization. Preserve the three priority/order columns when changing labels or shuffling rows. The first fit orders integer unit codes numerically and other unit labels lexically. To preserve an established order on a new selection, use integer codes in the intended order. Sampling-group, locality and coalfield codes must each be globally unique within their level. The labels used in a saved configuration are represented by membership and ordinal position.

Development folds must have finite medians for all required features. The inner design requires four training fields in LOCO and three training units in LOLO and LOGO. The detector needs at least five fitting negatives and two calibration negatives after its group split. A negative for detector calibration has CC ≤ 2.

## Methods and correspondence to the paper

| Analysis | Included implementation and interpretation |
|---|---|
| Spatial evaluation | Each outer fold withholds one spatial unit. Use four inner folds for LOCO and three otherwise. Within each outer development set, assign whole units by descending parent count, breaking ties by descending global unit ordinal. Choose the least populated fold, breaking ties by ascending fold index. Within a fold, process validation units by ascending ordinal and keep sample_order within each batch. Each held-out unit is assessed separately. Fold numbering concatenates LOGO, LOLO and LOCO, starting at zero, even in a LOCO-only run. |
| Reference rankings | GR uses high GR for U and joint screening. Mo GR uses absolute deviation from the development negative median. HighGR gives the direct Mo comparison. GR_Mo gives the two-sided reference for joint screening. |
| U correction | OffsetLinear_F04 is the bounded linear correction. OffsetGAM_F04 and GR_Logit are additional comparisons. |
| Mo screening and ablation | Ridge_F05 is the primary fixed ranking. Ridge_F01 through Ridge_F09 are evaluated in A. F05 and F06 are also evaluated in B. PyODMax_absolute and PyODMax_field use the maximum of three calibrated detector scores. |
| Inner-selected strategy | Inner compares Logit, Ridge, RF and PyODMax on F04. The GR weights are 1, 0.9, 0.75, 0.5 and 0. The criterion is total 20% hits at CC > 2, followed by mean valid AP. Ties favor the larger GR weight, then the listed helper order. Fewer than five inner positives or fewer than two positive batches triggers GR alone. At endpoint weights the component's raw scores determine the ranking. |
| Joint screening | EqualPercentile averages the U bounded-linear and Mo F05 percentiles with equal weights. Other comparisons include U_only and Mo_only from F04 logistic models, MeanRank, MaxRank, RF and Logit. A joint positive exceeds the threshold for either element and counts once. |
| Quantitative U | Five-property random forest with development medians, scaling, 80 trees, depth 5, minimum leaf size 3 and seed 42. The model fits log(1 + U) and returns predictions to the original concentration scale. |
| Uncertainty and RES sensitivity | Whole-field resampling of fixed held-out selections, exact U and Mo recall enumeration for up to five fields and paired test-only perturbations of log RES. |
| Optional Mo comparison | The standalone TabPFN F04 script below uses a separately supplied classifier checkpoint. |

F01 uses GR. F02 uses DEN and GR. F03 adds MS and F04 adds Vp. F05 adds log RES. F06, F07 and F08 multiply the standardized log RES feature by 0.5, 0.25 and 0.1 respectively. F09 includes the five raw properties, log RES, DEN × Vp, GR × DEN, MS / DEN and log RES × Vp.

OffsetLinear_F04 fits a GR logistic baseline on each inner development set. Its grouped out-of-fold logits enter the outer development loss as offsets. The non-GR predictors add 0.5 tanh(2Xβ) on the logit scale with penalty 2.5‖β‖². The held-out baseline is refitted on the complete outer development set. Mo Ridge predicts ln(1 + Mo_CC) with α = 10.

PyODMax orders groups containing task negatives by cal_priority and reserves every third group from the first for calibration. Remaining negatives fit an isolation forest, an empirical tail score and fifth-neighbor distance. The scores are negative isolation score_samples, a sum of feature-wise maximum negative log tail probabilities including a skew-directed term, and Euclidean distance to neighbor five. Center and scale each by calibration mean and population standard deviation (use 1 if ≤ 1e-10), then take the maximum. The field variant first uses field medians and IQRs, falling back to development statistics for fewer than five valid field observations or negligible spread. The detector requires enough negatives after this split in each applicable development set. The Mo reference also requires a finite negative GR. Single-class logistic and RF classifiers return a smoothed constant.

A maps scores to development mid-percentiles, interpolating linearly between distinct reference values. Outside the range, divide the nearest tail probability by 1 + distance / range (minimum range 1e-12). For a single reference value use 0.5 + arctan(score − reference) / π. B uses (average batch rank − 0.5) / batch size. Intermediate fusion uses α times the GR percentile plus (1 − α) times the helper percentile. At α = 1 or 0 retain the respective raw component score for selection and evaluation.

All imputation, scaling and supervised fitting use the corresponding development set. Scenario A uses development score references. B can use the unlabeled test batch for percentile ranks and, in the field-normalized detector, for field-specific robust scaling. B receives no test targets during fitting or ranking.

The package covers the screening and quantitative procedures above. The concentration sensitivity regressions, separate random-list comparator, geochemical association analyses, subgroup-specific refits, assay quality control, full sample-level source tables and figure rendering are outside its scope. The uncertainty output covers LOCO. The package contains no measured study records, fitted predictions or model weights.

### Interpreting joint screening

For the study's joint screening comparison, use the number of distinct positive parents selected at the specified assay budget. Each parent with U or Mo above the CC threshold counts once, including parents positive for both. In `overlap.csv`, compare `equal_hits` and `high_GR_hits` at the same quota. The union of two separate lists can use more assays.

The program also reports exploratory joint ranking metrics. It evaluates AP and ROC-AUC over the entire held-out batch for both allocation rules and calculates Spearman's rho against the larger of U_CC and Mo_CC. These additional joint metrics do not enter the paper's joint hit counts.

## Reusing choices safely

Use screening-3 choices only. Earlier formats require fresh selection without `--choices`. Use the complete file. The program validates all rows before fitting or creating the output directory. A changed spatial or parent label or CSV row order is allowed when the underlying members and stable priorities are preserved. The program recovers the selected spatial order from membership fingerprints, then checks the actual outer and inner partitions. A change in an input value, a replicate, the allocation of parents to units, a target, the evaluation scope, a feature definition, or a saved selection requires a new selection. Files lacking the compatibility fields cannot be used for fixed refitting.

The input check uses the parsed numeric values at full precision, including replicate measurements. Preserve numeric precision when relabeling. A changed CSV representation that rounds numeric values can require reselection. These fingerprints detect incompatibility and accidental edits. They do not establish the origin of a configuration. Treat all outputs generated from controlled inputs as private.

The configuration checks input and design compatibility. The feature hash includes AST representations of data, models, strict_csv, selection and ordering. Python minor versions may change ASTs. Reuse the same interpreter and numeric environment. Check all source files separately against a trusted distribution manifest. Configuration hashes do not verify the full source tree, installed dependencies, numerical libraries or hardware. The demo verifier compares business keys, missing cells and data types after decoding gzip. Counts and configurations must agree exactly. Continuous values use absolute tolerance 1e-12 plus relative tolerance 1e-11. For two simulated runs, use `python verify_demo.py --other path/to/second/geophysical-screening-u-mo`. Different numeric implementations can produce small floating differences or change tree splits. Investigate mismatches before interpreting results.

## Output files and fields

All main-program outputs are CSV files, with gzip compression where indicated. Undefined statistics use NA. Thresholds 2, 5 and 10 are strict. Budget is the nominal percentage, with 10%, 20%, 30% and 50% quotas rounded up in each batch as (N × percent + 99) // 100. Common ranking uses the entire batch. Quota allocation uses largest remainders across lithologies and ranks within each class. Use integer quotient and remainder of class size times batch quota divided by batch size. Equal remainders favor lexically smaller original class labels.

| File | Use and manuscript correspondence |
|---|---|
| choices.csv | Selected auxiliary method and GR weight used by the inner-selected curves. Provides a complete configuration for refitting. |
| screening.csv | Fold-aggregated performance and budget counts, including the ranking and hit comparisons in Fig. 10. Filter by scheme, task, mode, method, cut, budget and allocation. |
| quantitative.csv | Pooled held-out errors and rank correlation for the five-property U reference. |
| overlap.csv | Single-element list intersection and union versus equal-percentile and high-GR joint screening at CC > 2. |
| uncertainty.csv | LOCO common rankings only. Paired mean hit differences correspond to Fig. 11. U and Mo recall intervals cover the main-program comparisons in Table S6. |
| ridge_perturb_fold_draw.csv.gz | Per-batch perturbation records underlying Fig. 13. |
| ridge_perturbation.csv | Fig. 13 summary across paired draws after summing hits across held-out units in each draw. |

Individual coalfield bars in Fig. 11 and individual sample ranks in Fig. 12 are not exported by this aggregate example.

### Configuration fields

- fold is the zero-based outer index. task is U or Mo. mode is A or B. helper is the auxiliary method and alpha is the GR weight.
- format identifies the compatibility schema. scope is fields or all. scheme names the holdout design. held_unit is the zero-based unit ordinal within that design. n_train and n_test count parents.
- held_sha256 identifies the held-out membership. input_sha256 covers numeric values, lithology, stable priorities and replicates. design_sha256 covers grouping, scope and ordered folds. split_sha256 covers the outer and inner membership of the fold. features_sha256 covers feature definitions, preprocessing, model, selection and ordering code. config_sha256 checks the complete row set and selected parameters.

### Performance and uncertainty fields

- scheme, task, mode and method identify the design, element or Joint, information scenario and scoring procedure. cut is the strict CC threshold. allocation is common or quota. budget is the nominal percentage.
- n, positives, sent and hits are pooled parent, positive, selected and selected-positive counts. Recall is hits / positives. Precision is hits / sent.
- expected sums batch-specific expected random hits, separately by lithology for quota allocation. field_expectation sums expected hits using pooled prevalence and sent counts in each coalfield. Lift_batch and Lift_CF divide hits by the respective expectation.
- AP is the equal-weight mean average precision of positive-containing batches. AUC is the equal-weight mean ROC-AUC of two-class batches. rho is mean within-batch Spearman correlation where both variables vary, using the larger CC for Joint. Negative-only batches still contribute to sent counts.
- In quantitative.csv, n counts evaluated parents. R2, MAE, RMSE and Spearman are pooled across held-out predictions, with MAE and RMSE in μg/g.
- In overlap.csv, quota is the pooled list size for each single ranking. intersection and union are counts of shared and distinct parents. union_hits, equal_hits and high_GR_hits are joint positives in the union, equal-percentile list and high-GR list. The union can exceed the assay budget.
- In uncertainty.csv, measure identifies mean_hits_minus_GR or recall_enumeration. The first uses 2,000 paired whole-field draws with seed 42. For U and Mo only, the second enumerates ordered whole-field resamples with replacement for at most five fields. Sum hits and positives with multiplicity before division and omit zero denominators. With no valid draws, valid is zero and both limits are NA. Joint screening has paired comparisons only. valid counts usable draws. low and high are the 2.5th and 97.5th percentiles, conditional on fixed selections.

### Perturbation fields

- held is the zero-based ordinal of the withheld unit. feature denotes F04–F09. amplitude is the maximum absolute change in log10 RES units. draw runs from 0 to 31. Perturb only the withheld batch in log10(RES + 0.001), with a floor of −3. Reconstruct raw RES from the perturbed log value with a zero floor and update the log feature and its Vp interaction together. Keep the trained model fixed. Each fold uses seed [42, fold] and the same underlying uniform draws across amplitudes, features and budgets.
- n and sent give batch size and assay count. original_hits, hits and delta_hits describe the baseline, perturbed and changed hit count. rho compares original and perturbed ranks. Jaccard is the intersection divided by the union of the two lists.
- The summary reports draws, original_hits, hits_mean, hits_min, hits_max and the corresponding delta_mean, delta_min and delta_max relative to the original hit count. mean_rank_rho and mean_Jaccard average the batch statistics across draws. The minima and maxima describe a perturbation range. They should not be interpreted as confidence limits.

## Optional TabPFN comparator

Run this script only if you have independently obtained the authorized TabPFN v2 classifier checkpoint and are permitted to use it. No checkpoint is provided or downloaded. Use a separate environment with the core requirements, tabpfn 6.4.1 and CUDA-enabled PyTorch. The tested combination used PyTorch 2.3.1 with CUDA 11.8. The main analysis never imports these optional packages.

```sh
python run_tabpfn.py --checkpoint weights/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt --all --output demo_tabpfn
```

This optional script covers the Mo aggregate comparison only. It does not export all study results or reconstruct paper figures. The script checks the local file against the reference SHA-256 in run_tabpfn.py before loading. It uses two estimators, seed 42, a single preprocessing job and the F04 physical features. Mo CC > 2 defines the fitting labels. The same absolute F04 score applies to both scenarios. The comparator writes tabpfn_screening.csv with scheme, cut, budget, allocation, n, positives, sent, hits, expected, AP, AUC, rho, Recall, Precision and Lift_batch as defined above. It does not participate in inner selection or joint screening.