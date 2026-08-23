# 🧠 Spatially-Grounded Narrative Synthesis: A Recursive YOLO-Attention and ModVoxel LLM Framework for Hallucination-Robust Brain Tumor Analysis

**Based on the research paper:**
📄 *Spatially-Grounded Narrative Synthesis: A Recursive YOLO-Attention and ModVoxel LLM Framework for Hallucination-Robust Brain Tumor Analysis*

**Authors:** [Dr. Irshad Ibrahim](https://github.com/Dr-irshad) · [Umar Farooq](https://github.com/imumarfarooq)
**Status:** Under review for journal publication
**Contact:** [irshad@modgenix.com](mailto:irshad@modgenix.com)

---

## 🧩 Repository Status

![Contributors](https://img.shields.io/github/contributors/Dr-irshad/Spatially-Grounded-Narrative-Synthesis-A-Recursive-YOLO-Attention-and-ModVoxel-LLM-Framework-for-Ha?style=flat-square\&color=00B7C2)
![Stars](https://img.shields.io/github/stars/Dr-irshad/Spatially-Grounded-Narrative-Synthesis-A-Recursive-YOLO-Attention-and-ModVoxel-LLM-Framework-for-Ha?style=flat-square\&color=7D7CFD)
![Issues](https://img.shields.io/github/issues/Dr-irshad/Spatially-Grounded-Narrative-Synthesis-A-Recursive-YOLO-Attention-and-ModVoxel-LLM-Framework-for-Ha?style=flat-square\&color=0047AB)
![License](https://img.shields.io/github/license/Dr-irshad/Spatially-Grounded-Narrative-Synthesis-A-Recursive-YOLO-Attention-and-ModVoxel-LLM-Framework-for-Ha?style=flat-square\&color=gray)

---

## 🧠 Overview

This repository presents an end-to-end **spatially grounded AI framework for automated brain tumor analysis**, integrating deep learning-based tumor detection and volumetric segmentation with Large Language Model (LLM)-based clinical narrative synthesis.

The proposed framework combines a specialized **YOLO-Attention detection module**, a heterogeneous deep learning ensemble for volumetric segmentation, and the **ModVoxel clinical language model** into a unified neuroimaging analysis pipeline.

Unlike conventional medical AI systems that terminate at tumor detection or segmentation, this framework extends the analysis toward **structured, interpretable, and anatomically grounded clinical narratives**. A recursive refinement protocol uses explicit anatomical grounding axioms to constrain the generated narrative and suppress unsupported or hallucinated clinical statements.

### End-to-End Pipeline

**MRI Acquisition → YOLO-Attention Detection → Volumetric Segmentation → Spatial Feature Extraction → ModVoxel LLM → Recursive Narrative Refinement → Clinical Narrative**

---

## 🚀 Key Highlights

* **YOLO-Attention Detection:** Specialized YOLO architecture incorporating **Shuffle Attention** and **Global Attention** mechanisms.
* **97.70% Detection Recall:** Reported benchmark-leading detection recall across the **BRISC, GBM, and SARTAJ** datasets.
* **Attention Ablation:** Removing the attention mechanisms reduces reported accuracy from **97.70% to 93.00%**, demonstrating a **4.70 percentage-point performance difference**.
* **Heterogeneous Segmentation Ensemble:** Four deep learning backbones are combined for volumetric tumor segmentation.
* **0.905 Dice Similarity Coefficient:** The segmentation ensemble achieves a reported **DSC of 0.905**.
* **ModVoxel Clinical LLM:** Converts structured spatial tumor information into clinical diagnostic narratives.
* **Recursive Refinement:** Generated narratives are iteratively refined using explicit anatomical grounding axioms.
* **98.2% Hallucination Suppression Rate:** The generative module achieves a reported **98.2% HSR**.
* **Clinical Narrative Quality:** Reports a **0.92 BLEU score** and **0.95 clinical relevance rating**.
* **Expert Validation:** Evaluated through a **200-case blinded expert review**.
* **Real-Time Processing:** The integrated framework achieves approximately **30 FPS** throughput.
* **Domain-Shift Resilience:** Designed to maintain performance across variations in datasets and institutional imaging environments.

---

## 🧬 Dataset Overview

The proposed detection framework was evaluated across multiple MRI datasets to assess tumor localization performance and generalization.

| Dataset    | Role                 | Modality  |
| ---------- | -------------------- | --------- |
| **BRISC**  | Detection evaluation | Brain MRI |
| **GBM**    | Detection evaluation | Brain MRI |
| **SARTAJ** | Detection evaluation | Brain MRI |

The use of multiple datasets enables evaluation under diverse imaging characteristics and supports analysis of **cross-institutional domain shift**.

> Dataset-specific preprocessing, annotation formats, train/validation/test splits, and augmentation configurations should be referenced from the accompanying experimental materials.

### 📊 Dataset Visualization

![Dataset Overview](data/Dataset.png)

---

## 🧩 System Architecture

The framework connects visual perception, spatial reasoning, volumetric segmentation, and clinical language generation into a unified pipeline.

### 🧠 Architecture Diagram

![Hybrid Architecture](data/modVoxel-archiecture.png)

### Core Components

1. **MRI Acquisition**
   Raw brain MRI images and associated metadata are provided as input.

2. **Preprocessing**
   Images undergo appropriate preprocessing and normalization before analysis.

3. **YOLO-Attention Detection**
   The proposed detection module localizes tumor regions using YOLO with **Shuffle Attention** and **Global Attention** mechanisms.

4. **Volumetric Segmentation Ensemble**
   Four heterogeneous deep learning backbones are combined to estimate tumor boundaries and volumetric characteristics.

5. **Spatial Feature Extraction**
   Tumor localization, segmentation, and anatomical information are transformed into structured evidence.

6. **ModVoxel Clinical LLM**
   The ModVoxel language model receives grounded tumor information and generates a structured clinical narrative.

7. **Recursive Refinement Protocol**
   The generated narrative is recursively evaluated and refined using explicit anatomical grounding axioms.

8. **Clinical Visualization**
   Tumor detection, segmentation, and generated narrative outputs are presented through an interpretable interface.

9. **Real-Time Inference**
   The integrated framework is designed for approximately **30 FPS** processing throughput.

---

## 📊 Performance Metrics

### Detection and Segmentation

| Metric                               | Result                     |
| ------------------------------------ | -------------------------- |
| **Detection Recall**                 | **97.70%**                 |
| **Accuracy with Attention**          | **97.70%**                 |
| **Accuracy without Attention**       | **93.00%**                 |
| **Attention Performance Difference** | **4.70 percentage points** |
| **Segmentation DSC**                 | **0.905**                  |
| **Real-Time Throughput**             | **30 FPS**                 |

### ModVoxel Narrative Generation

| Metric                                   | Result        |
| ---------------------------------------- | ------------- |
| **Hallucination Suppression Rate (HSR)** | **98.2%**     |
| **BLEU Score**                           | **0.92**      |
| **Clinical Relevance Rating**            | **0.95**      |
| **Blinded Expert Review**                | **200 cases** |

> The reported results demonstrate the combined contribution of attention-enhanced visual detection, heterogeneous volumetric segmentation, and spatially grounded recursive language generation.

---

## 🔬 Attention Ablation Analysis

A dedicated ablation sensitivity analysis was performed to evaluate the contribution of the proposed attention mechanisms.

| Configuration                                      | Reported Accuracy          |
| -------------------------------------------------- | -------------------------- |
| **YOLO-Attention with Shuffle + Global Attention** | **97.70%**                 |
| **Without Attention Mechanisms**                   | **93.00%**                 |
| **Absolute Difference**                            | **4.70 percentage points** |

The ablation results indicate that the integration of attention mechanisms provides a substantial performance contribution to the visual detection stage.

The **Shuffle Attention** and **Global Attention** components enhance the model's ability to capture relevant spatial and global contextual features, supporting more effective tumor localization.

---

## 🧠 ModVoxel Clinical Narrative Synthesis

A central component of the proposed framework is the integration of the **ModVoxel clinical language model**.

Following tumor detection and volumetric segmentation, structured visual information is passed to ModVoxel for narrative synthesis.

Instead of relying on unconstrained text generation, the framework introduces a **recursive refinement protocol** based on explicit anatomical grounding axioms.

### Narrative Generation Process

**Tumor Detection → Segmentation → Spatial Evidence → Anatomical Grounding → Narrative Generation → Recursive Refinement → Final Clinical Narrative**

This process is designed to ensure that generated statements remain grounded in the available visual and anatomical evidence.

### Reported Generative Performance

* **98.2% Hallucination Suppression Rate**
* **0.92 BLEU Score**
* **0.95 Clinical Relevance Rating**
* **200-case blinded expert review**

![LLM Output](data/ModVoxel-Giloma-Sample.png)

---

## 🧭 Spatial Grounding and Hallucination Robustness

The defining characteristic of the proposed framework is the explicit connection between **spatial visual evidence** and **language generation**.

The system follows the principle:

> **Visual Evidence → Anatomical Grounding → Recursive Refinement → Clinical Narrative**

The spatial grounding mechanism provides the language model with structured evidence derived from tumor localization and segmentation.

The recursive refinement protocol then evaluates the generated narrative against anatomical grounding constraints, reducing unsupported statements and improving factual consistency.

This design aims to address a major limitation of generative medical AI systems: **hallucination caused by unconstrained language generation**.

---

## 🔄 Recursive Refinement Framework

The recursive refinement mechanism operates as a feedback process between generated language and the available spatial evidence.

### Conceptual Workflow

1. **Extract spatial evidence** from tumor detection and segmentation.
2. **Construct anatomically grounded context** from the extracted evidence.
3. **Generate an initial clinical narrative** using ModVoxel.
4. **Evaluate the narrative** against anatomical grounding axioms.
5. **Identify unsupported or inconsistent statements.**
6. **Refine the narrative** using the grounded evidence.
7. **Repeat the refinement process** until the narrative satisfies the defined grounding constraints.
8. **Return the final clinically relevant narrative.**

This process bridges **sub-symbolic feature extraction** with **symbolic-style clinical reasoning**.

---

## 🧠 From Sub-Symbolic Perception to Symbolic Reasoning

The proposed framework establishes a connection between two complementary forms of artificial intelligence.

### Sub-Symbolic Intelligence

Deep learning models process MRI data to identify:

* Tumor location
* Tumor boundaries
* Spatial characteristics
* Volumetric information
* Visual representations

### Symbolic-Style Clinical Reasoning

The ModVoxel layer uses structured evidence and anatomical constraints to produce:

* Interpretable narratives
* Evidence-grounded descriptions
* Structured clinical summaries
* Reduced hallucination
* Context-aware pre-diagnostic information

This combination enables the system to move beyond raw model predictions toward **spatially grounded clinical narrative synthesis**.

---

## 🧪 Expert Validation

The ModVoxel narrative generation component was evaluated through a **200-case blinded expert review**.

The evaluation focused on the clinical quality and relevance of generated narratives, with the reported results including:

* **0.95 Clinical Relevance Rating**
* **0.92 BLEU Score**
* **98.2% Hallucination Suppression Rate**

The expert validation provides an additional assessment layer beyond conventional computer vision metrics.

---

## ⚡ Real-Time Performance

The integrated framework operates at approximately:

### **30 FPS**

This real-time throughput demonstrates the potential for deployment in high-radiology-load environments where rapid image analysis and automated reporting can help reduce diagnostic latency and clinician reporting burden.

Potential deployment scenarios include:

* Radiology research environments
* Hospital imaging workflows
* Clinical decision-support systems
* Neuro-oncology research
* High-volume MRI analysis
* AI-assisted pre-diagnostic workflows

---

## 🧰 Core Technologies

| Category                 | Technologies / Methods                                    |
| ------------------------ | --------------------------------------------------------- |
| **Detection**            | YOLO-based detection, Shuffle Attention, Global Attention |
| **Segmentation**         | Heterogeneous deep learning ensemble                      |
| **Volumetric Analysis**  | Tumor volume and spatial characterization                 |
| **Language Model**       | ModVoxel Clinical LLM                                     |
| **Narrative Generation** | Recursive refinement                                      |
| **Grounding**            | Anatomical grounding axioms                               |
| **Evaluation**           | Recall, Accuracy, DSC, BLEU, HSR, Clinical Relevance      |
| **Validation**           | 200-case blinded expert review                            |
| **Inference**            | Approximately 30 FPS                                      |

---

## 📚 Research Context

This work addresses the gap between **high-performance medical image analysis** and **reliable clinical narrative generation**.

Traditional computer vision systems can provide accurate tumor localization and segmentation, but their outputs may remain difficult to interpret in a clinical context.

Conversely, LLM-based systems can generate fluent medical narratives but may produce unsupported or hallucinated information when they are not adequately grounded in visual evidence.

The proposed framework addresses this gap by combining:

* **YOLO-Attention-based tumor localization**
* **Volumetric segmentation**
* **Spatial feature extraction**
* **Anatomical grounding**
* **Recursive narrative refinement**
* **ModVoxel clinical language generation**
* **Hallucination suppression**
* **Expert clinical evaluation**

The resulting architecture provides a pathway toward **interpretable, evidence-grounded, and scalable neuroimaging analysis**.

---

## 🏥 Potential Clinical Impact

The proposed framework is designed to support high-radiology-load environments by automating several stages of the neuroimaging workflow.

Potential benefits include:

* Reduced diagnostic processing time
* Automated tumor localization
* Automated volumetric characterization
* Structured clinical narrative generation
* Improved interpretability of AI predictions
* Reduced reporting burden
* Greater resilience to domain variation
* More reliable LLM-generated medical narratives

The system is intended to function as an **AI-assisted decision-support tool**, rather than an autonomous diagnostic replacement.

---

## ⚕️ Intended Use and Disclaimer

This repository represents a **research-oriented medical AI and clinical decision-support framework**.

It is **not intended to replace qualified radiologists, neurologists, oncologists, or other healthcare professionals**.

The generated outputs should be treated as **AI-assisted pre-diagnostic information** and must be independently reviewed and clinically validated by qualified professionals before being used for patient care.

---

## 📖 Citation

If you use or reference this work, please cite the research paper:

### APA 7th

```text
Ibrahim, I., & Farooq, U. (2026).
Spatially-Grounded Narrative Synthesis: A Recursive YOLO-Attention and ModVoxel LLM Framework for Hallucination-Robust Brain Tumor Analysis.
```

### IEEE

```text
I. Ibrahim and U. Farooq,
"Spatially-Grounded Narrative Synthesis: A Recursive YOLO-Attention and ModVoxel LLM Framework for Hallucination-Robust Brain Tumor Analysis."
```

![Journal Status](https://img.shields.io/badge/Journal-Under_Review-green?style=flat-square)
![Detection Recall](https://img.shields.io/badge/Detection_Recall-97.70%25-blue?style=flat-square)
![Segmentation DSC](https://img.shields.io/badge/Segmentation_DSC-0.905-purple?style=flat-square)
![Hallucination Suppression](https://img.shields.io/badge/HSR-98.2%25-orange?style=flat-square)
![Real Time](https://img.shields.io/badge/Throughput-30_FPS-red?style=flat-square)

---

## 🤝 Acknowledgments

* Contributors to the **BRISC**, **GBM**, and **SARTAJ** datasets.
* Researchers and developers whose work contributed to the underlying deep learning and attention architectures.
* **Dr. Irshad Ibrahim** and **Umar Farooq** for the conceptual, methodological, and experimental contributions to this research.

---

## 📜 License

Licensed under the **MIT License**.

All datasets, pretrained models, and third-party resources remain the property of their respective creators and are subject to their individual licenses.

---

> *“From spatial evidence to grounded narrative: bridging visual intelligence and clinical reasoning for robust brain tumor analysis.”*
