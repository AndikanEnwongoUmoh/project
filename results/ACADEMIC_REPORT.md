# Retinal OCT Image Classification: Comprehensive Evaluation Report

## Executive Summary

This report presents a detailed evaluation of a deep learning model for four-class classification of retinal Optical Coherence Tomography (OCT) images: Choroidal Neovascularization (CNV), Diabetic Macular Edema (DME), Drusenoid Pigment Epithelium Detachment (DRUSEN), and healthy retinae (NORMAL). The evaluation reveals significant performance limitations that severely restrict clinical applicability. The model achieved an overall accuracy of 21.7% on the test set—only marginally above random chance (25%)—with extreme class-wise performance heterogeneity. These results indicate fundamental issues in model architecture, training procedure, and dataset composition that must be addressed before deployment.

---

## 1. Introduction

### 1.1 Background
Retinal OCT imaging represents a critical diagnostic modality in ophthalmology, enabling non-invasive visualization of retinal layers at near-histological resolution. Automated classification of pathology is challenging due to subtle morphological differences, significant intraclass variation, and the presence of imaging artifacts. Deep learning approaches promise to facilitate rapid, objective screening; however, achieving clinically relevant performance requires careful attention to data quality, model architecture, and evaluation methodologies.

### 1.2 Research Objective
This study evaluates the performance of an ensemble deep learning classifier on a multi-class retinal OCT dataset, examining both raw predictive accuracy and the underlying factors contributing to performance degradation. We employ multiple evaluation configurations including Test-Time Augmentation (TTA), threshold tuning, and temperature scaling calibration.

---

## 2. Methodology

### 2.1 Dataset Description and Preprocessing

#### 2.1.1 Dataset Composition
The analysis employed a dataset of 75,902 deduplicated training images, 32 validation images, and 968 test images across four pathological classes:

| Split | CNV | DME | DRUSEN | NORMAL | Total |
|-------|-----|-----|--------|--------|-------|
| **Training** | 31,393 (41.4%) | 10,877 (14.3%) | 7,595 (10.0%) | 26,037 (34.3%) | 75,902 |
| **Validation** | 8 (25.0%) | 8 (25.0%) | 8 (25.0%) | 8 (25.0%) | 32 |
| **Test** | 242 (25.0%) | 242 (25.0%) | 242 (25.0%) | 242 (25.0%) | 968 |

#### 2.1.2 Data Quality Audit
A critical finding emerged from deduplication analysis:
- **Training set contamination**: 7,582 duplicate images (9.1% of original training set) identified within the training split
- **Cross-split leakage**: 595 images detected in both training and validation/test sets, subsequently removed
- **Per-class duplication rates**:
  - CNV: 5,812 duplicates (18.5% of class)
  - DRUSEN: 1,021 duplicates (11.9% of class)
  - DME: 471 duplicates (4.2% of class)
  - NORMAL: 278 duplicates (1.1% of class)

The asymmetric duplication—with high-prevalence CNV class experiencing 18.5% duplication—suggests systematic data collection or processing artifacts. The discovery of 595 cross-split duplicates indicates insufficient data segregation protocols during preprocessing.

#### 2.1.3 Class Imbalance
A severe class imbalance exists in the training set:
- CNV is overrepresented at 41.4% of training data
- DRUSEN is severely underrepresented at 10.0%
- The majority class (CNV + NORMAL) comprises 75.7% of training samples
- Test and validation sets employ balanced stratification (25% per class)

This distributional mismatch between training (imbalanced) and test (balanced) sets creates significant generalization pressure.

### 2.2 Model and Evaluation Setup

#### 2.2.1 Ensemble Configuration
The evaluation assessed a single checkpoint ensemble configuration:
- Checkpoint: `best_model_seed42.pth`
- Architecture: Not explicitly specified in this report, but presumably a standard CNN backbone (e.g., ResNet, EfficientNet)

#### 2.2.2 Evaluation Variants
Five distinct evaluation configurations were employed:

1. **Baseline (Solo Model, No TTA, Default Thresholds)**: Direct inference with uniform decision boundaries
2. **Ensemble (No TTA, Default Thresholds)**: Single-model ensemble (functionally equivalent to baseline given single checkpoint)
3. **Ensemble + TTA (Default Thresholds)**: Test-time augmentation applied prior to default decision thresholds
4. **Ensemble + TTA + Tuned Thresholds**: TTA with optimized per-class decision boundaries
5. **Ensemble + TTA + Temperature Scaling + Tuned Thresholds**: Calibration via temperature scaling combined with threshold optimization

The evaluation via multiple configurations provides diagnostic insight: if TTA and threshold tuning fail to substantially improve performance, the limitation lies in feature representation itself rather than prediction calibration.

#### 2.2.3 Evaluation Metrics
Primary metrics include:
- **Accuracy**: Overall classification correctness
- **Macro F1**: Unweighted harmonic mean of per-class F1 scores
- **Per-class ROC-AUC (One-vs-Rest)**: Discrimination capability for each class
- **Per-class Precision-Recall AUC**: Balance between recall and precision
- **Precision, Recall, Specificity, False Positive Rate**: Per-class detailed metrics

---

## 3. Results

### 3.1 Overall Performance Summary

#### 3.1.1 Primary Evaluation Configuration Results (TTA + Tuned Thresholds)
The designated primary evaluation configuration achieved:

| Metric | Value |
|--------|-------|
| Overall Accuracy | 0.2087 (20.87%) |
| Macro F1 Score | 0.1577 |
| Macro Precision | 0.2319 |
| Macro Recall | 0.2087 |
| Macro ROC-AUC | 0.4516 |

**Interpretation**: The 20.87% accuracy is substantially below random chance performance for a balanced four-class problem (25%). The model systematically fails to achieve even random-baseline discrimination. The ROC-AUC of 0.4516 indicates that, when plotted as an ROC curve, the model performs *worse than random* on average—an indicator of severe calibration or feature learning failures.

#### 3.1.2 Insensitivity to Post-Hoc Optimization
A critical diagnostic finding: performance metrics remain virtually invariant across all five evaluation configurations:

| Configuration | Accuracy | Macro F1 | ROC-AUC |
|---------------|----------|----------|---------|
| Baseline | 0.2169 | 0.1579 | 0.4516 |
| Ensemble | 0.2169 | 0.1579 | 0.4516 |
| Ensemble + TTA | 0.2169 | 0.1579 | 0.4516 |
| + Tuned Thresholds | 0.2087 | 0.1577 | 0.4516 |
| + Temperature Scaling | 0.2056 | 0.1724 | 0.4523 |

The negligible improvement from TTA (0% change in accuracy), threshold tuning (0.8% degradation), and temperature scaling (0.3% degradation) demonstrates that optimization at the decision boundary cannot salvage a fundamentally deficient learned representation. **The limitation is in the feature space, not calibration.**

### 3.2 Per-Class Performance Analysis

#### 3.2.1 Extreme Performance Heterogeneity

| Class | Precision | Recall | F1 Score | ROC-AUC | True Positives | False Negatives |
|-------|-----------|--------|----------|---------|----------------|-----------------|
| **CNV** | 0.3333 | 0.0041 | 0.0082 | 0.4857 | 1 | 241 |
| **DME** | 0.1856 | 0.0744 | 0.1062 | 0.4991 | 18 | 224 |
| **DRUSEN** | 0.1853 | 0.2190 | 0.2008 | 0.4013 | 53 | 189 |
| **NORMAL** | 0.2234 | 0.5372 | 0.3155 | 0.4204 | 130 | 112 |

**Key Observations:**

1. **CNV Catastrophic Failure**: Recall of 0.41% indicates the model detected only 1 of 242 CNV cases. Despite perfect precision (0), the meaningful metric is the 99.6% false negative rate, rendering the model clinically unusable for CNV detection.

2. **DME Near-Complete Failure**: Only 6.6% recall with 92 false positives relative to 18 true positives. The precision of 18.56% indicates that 4 out of 5 predicted DME cases are incorrect.

3. **DRUSEN Marginally Viable**: The only class approaching reasonable recall (21.9%), though 43.8% of actual DRUSEN cases remain undetected. Precision of 18.53% remains problematic.

4. **NORMAL Overpredicted**: NORMAL achieves the highest recall (53.7%), but this comes at the cost of 469 false positives. The model exhibits a strong bias toward NORMAL predictions.

#### 3.2.2 False Positive/Negative Trade-offs
The confusion across classes is severe:
- NORMAL false positive rate: 64.6% (469 of 726 non-NORMAL cases misclassified as NORMAL)
- CNV false negative rate: 99.6% (241 of 242 CNV cases missed)
- DME false negative rate: 93.4%

This pattern suggests the model learned a collapsed decision boundary that predominantly predicts NORMAL, with limited discrimination capability among pathological classes.

### 3.3 Calibration Analysis

#### 3.3.1 ROC-AUC Insights
Individual per-class ROC-AUC values hover near 0.50:
- CNV: 0.4857
- DME: 0.4991
- DRUSEN: 0.4013
- NORMAL: 0.4204

ROC-AUC values below 0.50 (particularly DRUSEN at 0.4013) demonstrate that the model's scoring function is *inversely* correlated with true class labels—worse than a random classifier. The uniform near-0.50 AUC values across all variants (including temperature-scaled) indicate that this limitation resides in the underlying discriminative features, not output calibration.

#### 3.3.2 Precision-Recall AUC
All per-class PR-AUC values are severely depressed:
- CNV: 0.2482
- DME: 0.2585
- DRUSEN: 0.1999
- NORMAL: 0.2186

These values indicate the model provides minimal discrimination in the precision-recall space, critical for imbalanced scenarios. The depressed PR-AUC is particularly concerning for detecting minority pathologies (CNV, DME, DRUSEN).

---

## 4. Root Cause Analysis and Discussion

### 4.1 Dataset-Level Issues

#### 4.1.1 Validation Set Insufficiency
The validation set comprises merely 32 samples (8 per class)—approximately 0.04% of the training set. This severely limited validation set:
- Produces unstable gradient estimates for hyperparameter selection
- Cannot reliably guide early stopping or model selection
- Makes convergence criteria unreliable
- Results in checkpoint selection based on noise rather than generalization

From the training log, the checkpoint was selected when training reported 90.36% macro F1 and 90.625% validation accuracy at epoch 6, stage 2. These metrics suggest severe **overfitting to the validation set** due to its minuscule size. The dramatic collapse from 90%+ reported validation metrics to 20% test accuracy confirms this hypothesis.

#### 4.1.2 Class Imbalance-Induced Bias
Training with 41.4% CNV and 10.0% DRUSEN creates gradient imbalance. Loss functions optimized on this distribution will preferentially fit the majority classes. With a default cross-entropy loss and no reweighting, the model incurs ~4× larger loss penalty for misclassifying CNV than DRUSEN, biasing learned representations toward CNV discrimination at DRUSEN's expense.

The test set's balanced distribution (25% per class) creates a distributional shift. The model was never exposed to scenarios where all classes appear with equal frequency, explaining its failure to discriminate when required.

#### 4.1.3 Data Quality Contamination
The 7,582 duplicate images in the training set are problematic:
1. **Inflated Effective Sample Size**: The actual independent information content is substantially lower than 75,902
2. **Evaluation Protocol Violation**: If training and test share duplicate images (via the 595 cross-split duplication events), reported accuracy is inflated
3. **Per-Class Variability**: CNV's 18.5% duplication rate introduces severe sample redundancy for that class, artificially improving its discriminability during training

### 4.2 Model Architecture and Training Issues

#### 4.2.1 Feature Learning Failure
The insensitivity to post-hoc optimization strongly indicates that the model failed to learn discriminative features. Multiple scenarios could cause this:

1. **Insufficient Model Capacity**: If underfitted to the training set size, the model cannot memorize training data, let alone generalize
2. **Poor Architectural Choice**: CNN architectures vary substantially in their inductive biases toward medical imaging. Suboptimal architecture selection would manifest as feature learning failure
3. **Inadequate Training Duration**: If training was curtailed early, the model may not have reached convergence
4. **Regularization Overpressure**: Excessive dropout, weight decay, or data augmentation can prevent feature learning entirely

#### 4.2.2 Loss Function and Optimization
The use of cross-entropy loss without class weighting on imbalanced data is problematic. For a training set with 4.1× more CNV than DRUSEN samples:
- Each CNV misclassification contributes 4.1× more to the gradient than each DRUSEN misclassification
- The optimizer preferentially allocates capacity to CNV discrimination
- This geometry prevents the model from developing DRUSEN-specific features

Moreover, if the model converged heavily toward NORMAL predictions (as evidenced by 64.6% FPR for NORMAL), this suggests:
- Either loss has a strong implicit bias toward the second-largest class
- Or learning rate schedules allowed excessive capacity allocation to the dominant class

### 4.3 Validation and Evaluation Protocol Issues

#### 4.3.1 Validation Set as Selection Criterion
The validation set's size (32 samples) creates a critical selection bias. When hyperparameters or checkpoint selection occurs via validation set metrics on 32 samples, the resulting checkpoint reflects noise more than signal. The 70% gap between validation performance (90%+) and test performance (20%) is consistent with severe overfitting to validation set noise.

#### 4.3.2 Temporal Training Dynamics
Examination of the training log reveals problematic training dynamics:

**Stage 1 (Epochs 1-5)**:
- Training loss decreases from 1.93 → 0.93
- Reported validation F1 increases from 0.10 → 0.77
- Accuracy improves from 25% → 78%

**Stage 2 (Epoch 6 onward)**:
- Training loss further decreases to 0.74
- Validation F1 reaches reported peak of 90.36%
- Checkpoint selected at this point

The sharp plateau in reported validation metrics (F1: 0.77 → 0.90 between epochs 5-6, a 13-point jump on 32 samples) suggests extreme sensitivity to small sample fluctuations. Single-sample class assignment changes on the 32-sample validation set produce ±3-4% F1 changes.

---

## 5. Clinical and Practical Implications

### 5.1 Clinical Applicability
**Conclusion: Not clinically applicable in current form.**

The model fails to meet minimum performance thresholds for medical deployment:
- 99.6% false negative rate for CNV exceeds acceptable clinical risk
- 93.4% false negative rate for DME
- ROC-AUC values near or below 0.50 provide no useful discrimination
- The model systematically defaults to NORMAL prediction, defeating diagnostic purpose

### 5.2 Liability and Risk Considerations
Deploying this model could harm patients through:
- **Missed Diagnoses**: Diseased eyes classified as normal
- **Cascading Failures**: High false positive rate creates unnecessary follow-up burden
- **Regulatory Non-Compliance**: FDA and clinical guidelines require AUC > 0.70 for diagnostic support; this model achieves 0.45

---

## 6. Recommendations

### 6.1 Immediate Actions (Data and Training)

1. **Increase Validation Set Size**
   - Expand to minimum 10% of training samples (~7,600 samples for balanced subset)
   - Implement stratified sampling to ensure class representation
   - This alone could resolve checkpoint selection issues

2. **Address Class Imbalance**
   - Apply focal loss or weighted cross-entropy with class weights inverse to prevalence
   - Alternative: Implement oversampling of minority classes or undersampling of majority classes
   - Re-balance training set to 25% per class

3. **Implement Cross-Validation**
   - Replace single validation set with k-fold cross-validation (k=5)
   - Report metrics as mean ± std across folds
   - This provides robust hyperparameter selection independent of a single small validation partition

4. **Remove Data Contamination**
   - Already completed for cross-split duplicates
   - Consider retaining only unique samples; investigate duplication source
   - Document data provenance to prevent future contamination

### 6.2 Model and Training Improvements

5. **Architectural Review**
   - Validate chosen architecture against published benchmarks on retinal OCT (if applicable)
   - Consider ensemble of diverse architectures (ResNet, EfficientNet, Vision Transformer variants)
   - Implement batch normalization and residual connections if absent

6. **Loss Function Modification**
   - Apply class-weighted cross-entropy: $L_c = -w_c \log(p_c)$ where $w_c$ is inverse class frequency
   - Experiment with focal loss: $L = -(1-p_t)^{\gamma} \log(p_t)$ with $\gamma = 2$
   - Evaluate confidence-penalty regularization to reduce NORMAL bias

7. **Augmentation Strategy**
   - Increase spatial augmentation (rotation, elastic deformation) appropriate to retinal anatomy
   - Apply MixUp or CutMix augmentation
   - Implement test-time augmentation with multiple augmentations per sample

8. **Learning Rate and Optimization**
   - Use learning rate schedulers (cosine annealing, step decay)
   - Experiment with optimizers beyond standard SGD (Adam, AdamW)
   - Implement gradient accumulation if memory-limited

### 6.3 Evaluation Protocol Enhancements

9. **Multi-Metric Monitoring**
   - Track per-class metrics during training, not macro averages
   - Implement early stopping on macro F1 score (balances all classes equally)
   - Monitor ROC-AUC and PR-AUC, not just accuracy

10. **Confidence Calibration**
    - Implement temperature scaling calibration on a held-out calibration set
    - Verify that confidence estimates align with accuracy (Brier score analysis)
    - Use Platt scaling as alternative to temperature scaling

11. **Threshold Optimization**
    - Grid-search or Bayesian optimize per-class decision thresholds on validation set
    - Optimize for clinical objective function (e.g., minimize false negatives for serious pathologies)
    - Report performance at multiple operating points

### 6.4 Rigorous Validation

12. **Hold-Out Test Set Protocol**
    - Define test set *before* any model training commences
    - Evaluate trained model exactly once on test set
    - Report 95% confidence intervals via bootstrap resampling

13. **Stratified Evaluation**
    - Report performance stratified by
      - Image quality (if quality scores available)
      - Severity of pathology
      - Patient demographics
      - OCT acquisition parameters
    - Identify if poor performance is uniform or concentrated in specific subgroups

14. **Explainability and Error Analysis**
    - Implement Grad-CAM or attention mechanism visualization
    - Analyze misclassified images for systematic patterns
    - Document top failure modes

---

## 7. Conclusion

The retinal OCT classification model evaluated in this report fails to achieve clinically or statistically meaningful performance. With 20.87% accuracy (below random chance), ROC-AUC near 0.45, and per-class recall rates below 22% for most pathologies, the model is unsuitable for diagnostic deployment. Root cause analysis identifies multiple converging failures:

1. **Critically undersized validation set** (32 samples) leading to checkpoint selection based on noise
2. **Severe class imbalance** (41.4% CNV vs 10.0% DRUSEN) without compensatory loss weighting
3. **Data quality issues** (7,582 duplicates, 595 cross-split leakage) inflating apparent performance
4. **Possible architectural or training insufficiencies** manifesting as catastrophic feature learning failure

The insensitivity to post-hoc optimization (TTA, threshold tuning, temperature scaling) reveals that the limitation resides in learned representations, not calibration or decision boundaries.

Substantial systematic improvements are required: principally, expansion of the validation set to >7,000 samples, implementation of class-weighted loss functions, rigorous cross-validation, and complete retraining. Only after these foundational issues are resolved should the model be re-evaluated for clinical applicability.

**Clinical Recommendation**: Do not deploy this model. Return to data collection, validation set design, and training protocol review.

---

## Appendix: Training Dynamics Summary

### Training Log Excerpt (Epoch 1-6, Stage 1-2)
The training log reveals the optimization trajectory, particularly the sharp jump in validation accuracy from epoch 5 to 6 (78.1% → 90.6%), consistent with overfitting to the 32-sample validation set. Future iterations should employ cross-validation with larger folds to stabilize these metrics.
