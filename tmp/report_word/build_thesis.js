// Builds the thesis skeleton (.docx) following the IU-CSE thesis structure:
// cover, approval, acknowledgments, TOC, lists, abstract, chapters 1-7, references, appendix.
// Yellow-highlighted "[TODO ...]" text marks content that still needs results or writing.
//
//   NODE_PATH=<dir with node_modules/docx> node tmp/report_word/build_thesis.js
//
// Output: outputs/report_word/Thesis_Image_Forgery_Localization.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, PageBreak, Footer, PageNumber, NumberFormat,
  TableOfContents, LevelFormat, SectionType,
} = require("docx");

const FONT = "Times New Roman";
const TEXT_W = 9072; // A4 width 11906 - left 1700 - right 1134 (DXA)

// ---------- inline helpers ----------
// A part is a string or {t, b, i, todo, sub, sup}.
function runs(parts) {
  if (!Array.isArray(parts)) parts = [parts];
  return parts.map((x) => {
    if (typeof x === "string") return new TextRun({ text: x });
    if (x.tbd) return new TextRun({ text: "TBD", highlight: "yellow", italics: true });
    if (x.todo) return new TextRun({ text: `[TODO: ${x.todo}]`, highlight: "yellow", italics: true });
    return new TextRun({ text: x.t, bold: x.b, italics: x.i, subScript: x.sub, superScript: x.sup });
  });
}
const TODO = (t) => ({ todo: t });
const B = (t) => ({ t, b: true });
const I = (t) => ({ t, i: true });

const P = (parts, opt = {}) => new Paragraph({ children: runs(parts), alignment: AlignmentType.JUSTIFIED, ...opt });
const C = (parts, opt = {}) => new Paragraph({ children: runs(parts), alignment: AlignmentType.CENTER, ...opt });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const BUL = (parts) => new Paragraph({ children: runs(parts), numbering: { reference: "bullets", level: 0 } });
const NUM = (ref, parts) => new Paragraph({ children: runs(parts), numbering: { reference: ref, level: 0 } });
const BREAK = () => new Paragraph({ children: [new PageBreak()] });
const EQ = (text, n) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 120, after: 120 },
  children: [new TextRun({ text, italics: true }), new TextRun({ text: `        (${n})` })],
});

function chapter(n, title) {
  return [
    ...(n === 1 ? [] : [new Paragraph({ children: [new PageBreak()] })]),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 1200, after: 0 },
      children: [new TextRun({ text: `Chapter ${n}`, size: 32, bold: true })] }),
    new Paragraph({ heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER,
      spacing: { before: 120, after: 480 }, children: [new TextRun(`${n} ${title}`)] }),
  ];
}

// Captions are numbered by hand; the lists of tables/figures are generated from the same data.
const TABLES = [];
const FIGURES = [];
function caption(kind, id, text) {
  (kind === "Table" ? TABLES : FIGURES).push(`${kind} ${id}  ${text}`);
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 240 },
    children: [new TextRun({ text: `${kind} ${id}: `, bold: true, size: 22 }), new TextRun({ text, size: 22 })] });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };
function cell(parts, w, header) {
  return new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: header ? { type: ShadingType.CLEAR, fill: "D9E2F3", color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ spacing: { before: 0, after: 0, line: 260 },
      children: runs(header ? [B(parts)] : parts).map((r) => r) })],
  });
}
function table(id, title, headers, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  return [
    caption("Table", id, title),
    new Table({
      width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [
        new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], true)) }),
        ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false)) })),
      ],
    }),
    new Paragraph({ children: [] }),
  ];
}
function figure(id, title, todo) {
  return [
    new Table({
      width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [TEXT_W],
      rows: [new TableRow({ children: [new TableCell({
        width: { size: TEXT_W, type: WidthType.DXA },
        borders: { top: { style: BorderStyle.DASHED, size: 6, color: "999999" }, bottom: { style: BorderStyle.DASHED, size: 6, color: "999999" },
          left: { style: BorderStyle.DASHED, size: 6, color: "999999" }, right: { style: BorderStyle.DASHED, size: 6, color: "999999" } },
        margins: { top: 600, bottom: 600, left: 200, right: 200 },
        children: [C([TODO(`FIGURE — ${todo}`)])],
      })] })],
    }),
    caption("Figure", id, title),
  ];
}

const T = { tbd: true }; // a missing number in a table, shown as highlighted TBD

// ---------- front matter ----------
const cover = [
  C([B("VIETNAM NATIONAL UNIVERSITY HO CHI MINH CITY")], { spacing: { before: 0, after: 0 } }),
  C([B("INTERNATIONAL UNIVERSITY")], { spacing: { after: 0 } }),
  C([B("SCHOOL OF COMPUTER SCIENCE AND ENGINEERING")], { spacing: { after: 1600 } }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1200 },
    children: [new TextRun({ text: "Deep Learning-Based Image Forgery Detection and Localization with U-Net and Transformer Segmentation Models", bold: true, size: 36 })] }),
  C(["By"], { spacing: { after: 0 } }),
  C([B("Ho Ngoc An")], { spacing: { after: 0 } }),
  C([TODO("student ID")], { spacing: { after: 1200 } }),
  C(["A thesis submitted to the School of Computer Science and Engineering"], { spacing: { after: 0 } }),
  C(["in partial fulfillment of the requirements for the degree of"], { spacing: { after: 0 } }),
  C([TODO("degree, e.g. Bachelor of Engineering in Information Technology / pre-thesis report")], { spacing: { after: 1600 } }),
  C(["Ho Chi Minh City, Vietnam"], { spacing: { after: 0 } }),
  C([TODO("month and year of submission")]),
  BREAK(),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 600, after: 1200 },
    children: [new TextRun({ text: "Deep Learning-Based Image Forgery Detection and Localization with U-Net and Transformer Segmentation Models", bold: true, size: 30 })] }),
  new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "APPROVED BY:", bold: true })] }),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { before: 600 }, children: runs([TODO("supervisor name")]) }),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { before: 600 }, children: runs([TODO("committee member")]) }),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { before: 600 }, children: runs([TODO("committee member")]) }),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { before: 1200 }, children: [new TextRun({ text: "THESIS COMMITTEE", bold: true })] }),
];

const acknowledgments = [
  H1("Acknowledgments"),
  P(["I would like to express my sincere gratitude to my supervisor, ", TODO("supervisor name"),
    ", for the guidance and constructive feedback throughout this project. ", TODO("thank the lab / compute providers (Google Colab, Kaggle) and anyone else")]),
];

const tocPage = [
  BREAK(),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: "Table of Contents", bold: true, size: 32 })] }),
  P([TODO("right-click the table below and choose Update Field (or press F9) if page numbers are missing")]),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-3" }),
];

const abstract = [
  BREAK(), H1("Abstract"),
  P(["Digitally manipulated images are easy to produce and hard to spot by eye. This thesis studies ", I("image forgery localization"),
    ": predicting, for every pixel, whether it was manipulated, and deriving from that map an image-level Real/Fake decision with a confidence score, bounding boxes and the suspicious area. ",
    "A U-Net with an ImageNet-pretrained ResNet34 encoder is trained on CASIA v2 under one controlled protocol with three input representations (RGB, RGB plus a noise residual, and RGB plus block-DCT frequency energy) and three random seeds each, and is compared with SegFormer (Mix Transformer) models trained under the same protocol."]),
  P(["On the held-out CASIA v2 test split (1,714 images), micro-averaged Dice is 0.292 ± 0.022 for RGB, 0.330 ± 0.038 for RGB+Noise and 0.300 ± 0.025 for RGB+DCT (mean ± SD over three seeds). ",
    TODO("one sentence each: SegFormer result, image-level AUC/F1, cross-dataset (Coverage/Columbia/IMD2020/NIST16) result, robustness to JPEG/resize/noise/blur"),
    " A Gradio web demo returns the decision, mask, probability map and bounding boxes for an uploaded image. ",
    TODO("one sentence on the main limitation, e.g. many tampered images receive empty masks; models were still improving at the last epoch")]),
];

function listPage(title, items) {
  return [BREAK(), H1(title), ...items.map((t) => new Paragraph({ spacing: { after: 60 }, children: [new TextRun(t)] }))];
}

// ---------- Chapter 1 ----------
const ch1 = [
  ...chapter(1, "INTRODUCTION"),
  H2("1.1 Motivation"),
  P(["Image editing software and generative models make it easy to splice objects between photographs, copy regions within an image, or remove content. Such manipulations are used in misinformation, fraud and fabricated evidence, and they are often invisible to a human viewer. ",
    "Image forensics therefore needs methods that not only flag an image as manipulated (classification) but also show ", I("where"), " it was manipulated (localization), because a mask is easier to verify and to explain than a single score."]),
  P(["Manipulation leaves traces that are weak in the RGB content but can be stronger in the high-frequency noise of the image or in its JPEG/DCT statistics. Whether such hand-designed forensic inputs still help a pretrained segmentation network, and whether a Transformer encoder localizes better than a CNN encoder, are the practical questions this thesis addresses. ",
    TODO("add 1–2 citations on the impact of image manipulation, e.g. Verdoliva [20]")]),
  H2("1.2 Problem Statement"),
  P(["Let x ∈ [0,1]", { t: "3×H×W", sup: true }, " be an RGB image and M ∈ {0,1}", { t: "H×W", sup: true },
    " its ground-truth manipulation mask, where M", { t: "ij", sub: true }, " = 1 marks a manipulated pixel; an authentic image has M = 0. A feature builder φ maps x to a C-channel input (C = 3 for RGB, 6 for RGB+Noise or RGB+DCT), and a segmentation network f", { t: "θ", sub: true }, " predicts a probability map:"]),
  EQ("P = σ( f_θ( φ(x) ) ) ∈ [0,1]^(H×W),     M̂ = 1[ P ≥ τ_pix ]", "1.1"),
  P(["The image-level manipulation score aggregates the most suspicious pixels, and the image is declared Forged when the score reaches a threshold τ", { t: "img", sub: true }, " chosen on the validation split only:"]),
  EQ("s(x) = mean of the top 1% values of P,     ŷ = 1[ s(x) ≥ τ_img ]", "1.2"),
  P(["The localization problem is to maximize the overlap between M̂ and M; the detection problem is to separate authentic from manipulated images with s(x). Both must hold beyond the training distribution (other datasets) and under common post-processing (JPEG recompression, resizing, noise, blur)."]),
  H2("1.3 Research Questions"),
  NUM("rq", [B("RQ1: Input representation. "), "Does adding a noise-residual or a block-DCT frequency input to RGB improve pixel-level localization of a pretrained U-Net–ResNet34 under an identical training protocol?"]),
  NUM("rq", [B("RQ2: CNN versus Transformer. "), "Does a SegFormer (Mix Transformer) encoder localize manipulations better than the ResNet34 U-Net under the same data, input and training budget?"]),
  NUM("rq", [B("RQ3: Image-level decision. "), "How reliably can a Real/Fake decision with a confidence score be derived from the pixel map (top-k pooling) or from a dedicated classification head?"]),
  NUM("rq", [B("RQ4: Generalization and robustness. "), "How much performance is retained on unseen datasets (Coverage, Columbia, IMD2020, NIST16) and under JPEG, resize, noise and blur perturbations, and does robustness-oriented training (Phase 2) reduce the drop?"]),
  H2("1.4 Contributions"),
  NUM("contrib", [B("Controlled input-representation study. "), "Nine U-Net–ResNet34 runs (three inputs × seeds 7, 21, 42) under one protocol (controlled_multiseed_v1), reported as mean ± SD on the CASIA v2 test split. RGB+Noise reaches the highest micro Dice (0.330 ± 0.038 versus 0.292 ± 0.022 for RGB). ", TODO("state whether the difference is larger than the seed variation")]),
  NUM("contrib", [B("CNN versus Transformer comparison. "), TODO("SegFormer MiT-b0/b2 results under the same protocol")]),
  NUM("contrib", [B("Calibrated detection and user-facing outputs. "), "An image-level score selected and thresholded on validation only, plus connected-region bounding boxes and suspicious-area fraction. ", TODO("AUC / F1 numbers")]),
  NUM("contrib", [B("Generalization and robustness evaluation. "), "Zero-shot evaluation on four external datasets with leakage-aware manifests, and perturbation tests. ", TODO("main numbers")]),
  NUM("contrib", [B("Reproducible prototype. "), "A tested Python package, a self-contained Colab notebook that runs the whole pipeline top to bottom, frozen checkpoints with SHA-256 hashes, and a Gradio web demo."]),
  H2("1.5 Scope and Data"),
  P(["Training uses CASIA v2 [4] with verified pixel masks; images are resized to 256 × 256. After auditing image–mask pairs and grouping images that share a source, the data are split into 8,765 training, 1,768 validation and 1,714 test images. ",
    TODO("give the authentic / tampered counts per split and the number of pairs removed by the audit")]),
  P(["External test sets (no fine-tuning, no threshold change): Coverage [5], Columbia uncompressed [6], IMD2020 [7] and NIST16 [8]. The study covers splicing, copy-move and removal present in these datasets; fully synthetic (GAN/diffusion) images and video are out of scope."]),
];

// ---------- Chapter 2 ----------
const ch2 = [
  ...chapter(2, "RELATED WORK"),
  H2("2.1 Image Manipulation and Forensic Traces"),
  H3("2.1.1 Manipulation Types"),
  P(["Splicing pastes content from another image; copy-move duplicates a region within the same image; removal (inpainting) hides content. ", TODO("short description of each with an example figure; cite Verdoliva [20]")]),
  H3("2.1.2 Noise Residuals"),
  P(["Camera pipelines leave a noise pattern that pasted regions do not share. Steganalysis rich models (SRM) [9] extract such residuals with high-pass filters, and RGB-N [10] fed them to a second network stream. ", TODO("expand; relate to the Gaussian high-pass residual used here")]),
  H3("2.1.3 JPEG and Frequency-Domain Traces"),
  P(["Double JPEG compression changes the statistics of 8 × 8 block DCT coefficients. CAT-Net [13] exploits DCT coefficients explicitly. ", TODO("expand; ELA as a simpler baseline")]),
  H2("2.2 Semantic Segmentation Architectures"),
  H3("2.2.1 U-Net and Residual Encoders"),
  P(["U-Net [1] combines a contracting encoder and an expanding decoder with skip connections, which preserves fine spatial detail. Replacing the encoder with an ImageNet-pretrained ResNet [2], [18] is a strong baseline for small datasets. ", TODO("architecture figure + short explanation of skip connections")]),
  ...figure("2.1", "U-Net with a ResNet34 encoder.", "draw encoder stages, decoder, skip connections, 1-channel output"),
  H3("2.2.2 Vision Transformers and SegFormer"),
  P(["SegFormer [3] uses a hierarchical Mix Transformer (MiT) encoder with overlapping patch embeddings and efficient self-attention, and a lightweight all-MLP decoder. ", TODO("explain why global context could help find inconsistent regions")]),
  H2("2.3 Deep Learning for Forgery Localization"),
  P(["ManTra-Net [11] learns manipulation-trace features and detects local anomalies; MVSS-Net [12] combines edge supervision with a noise-sensitive branch; CAT-Net [13] fuses RGB and DCT streams; TruFor [14] combines RGB with a learned noise fingerprint and outputs a reliability map. ", TODO("one paragraph per method family; table of reported CASIA / Coverage results")]),
  H2("2.4 Losses for Imbalanced Segmentation"),
  P(["Manipulated pixels are a small fraction of each image. Dice loss [15] optimizes overlap directly, and Tversky loss [16] weights false negatives and false positives separately, which suits masks that are often missed entirely."]),
  H2("2.5 Benchmarks and Evaluation Practice"),
  P([TODO("describe CASIA v1/v2, Coverage, Columbia, IMD2020, NIST16; note known issues: CASIA leakage between authentic sources, inconsistent mask conventions, threshold choice on test data in some papers")]),
  H2("2.6 Position of This Study"),
  P(["Rather than proposing a new architecture, this thesis isolates two design choices — the forensic input representation and the encoder family — under one fixed training protocol with several seeds, calibrates every threshold on validation data only, and reports cross-dataset and robustness behaviour alongside in-domain results. ", TODO("contrast with the papers above")]),
];

// ---------- Chapter 3 ----------
const ch3 = [
  ...chapter(3, "METHODOLOGY"),
  H2("3.1 Task and End-to-End Pipeline"),
  P(["The pipeline (Figure 3.1) goes from audited image–mask pairs through grouped manifests, feature construction and a segmentation network to a probability map, from which the Real/Fake decision, the binary mask, bounding boxes and the suspicious area are derived."]),
  ...figure("3.1", "End-to-end forgery localization pipeline.", "dataset audit → manifests → φ(x) → U-Net/SegFormer → P → threshold → mask, boxes, area, score → decision"),
  H2("3.2 CASIA v2 Data and Provenance"),
  H3("3.2.1 Dataset Audit and Mask Verification"),
  P(["Every tampered image must have a verified ground-truth mask; authentic images receive an all-zero mask. Mask formats are normalized to {0,1} and any thresholding is explicitly approved. ", TODO("describe how pairs were matched and how many were rejected; cite scripts/audit_dataset.py")]),
  H3("3.2.2 Leakage-Aware Splits"),
  P(["Tampered images are created from authentic sources, so images sharing a source are kept in the same split (source_group column). The final manifests (baseline_v3) contain:"]),
  ...table("3.1", "CASIA v2 manifests (baseline_v3).",
    ["Split", "Images", "Authentic", "Tampered"],
    [["Train", "8,765", T, T], ["Validation", "1,768", T, T], ["Test", "1,714", T, T], ["Total", "12,247", T, T]],
    [2700, 2124, 2124, 2124]),
  H3("3.2.3 Preprocessing"),
  P(["Images and masks are resized to 256 × 256. During training, image and mask are flipped together with a deterministic schedule derived from sha256(seed, epoch, index), so two runs with the same seed see identical batches."]),
  H2("3.3 Input Representations"),
  P(["Three feature builders φ share the same RGB normalization (ImageNet mean and standard deviation):"]),
  BUL([B("RGB (3 channels). "), "Normalized RGB only."]),
  BUL([B("RGB+Noise (6 channels). "), "RGB plus a high-pass residual r = (x − G ∗ x) / σ, where G is a 5 × 5 Gaussian kernel applied per channel with reflect padding and σ the ImageNet standard deviation."]),
  BUL([B("RGB+DCT (6 channels). "), "RGB plus three frequency maps: the gray image is split into 8 × 8 blocks, a 2-D DCT is applied, and the mean squared coefficient is computed in three bands (u + v ∈ [1,3], [4,7], [8,14]); each map is log-scaled as log(1 + e)/log 65 and upsampled to full resolution."]),
  ...figure("3.2", "Example inputs: RGB, noise residual and the three DCT band-energy maps.", "export one CASIA example of each channel from the notebook"),
  H2("3.4 Model Architectures"),
  H3("3.4.1 U-Net–ResNet34"),
  P(["The baseline uses the segmentation_models_pytorch [19] U-Net with an ImageNet-pretrained ResNet34 encoder and a single-channel logit output. For 6-channel inputs the first convolution keeps its pretrained RGB weights and the three extra channels are initialized to zero, so at initialization the model behaves exactly like the RGB model."]),
  H3("3.4.2 SegFormer (Mix Transformer)"),
  P(["SegFormer with MiT-b0 (light) and MiT-b2 encoders, and a hybrid U-Net with an MiT-b2 encoder, are trained under the same protocol. ", TODO("parameter counts and FLOPs table")]),
  H3("3.4.3 Image-Level Classification Head (Phase 2)"),
  P(["Optionally, a head (global average pooling, dropout, linear layer) on the deepest encoder feature predicts the image-level Real/Fake logit. It is attached after the segmentation model is initialized, so the encoder and decoder start from the same weights as the model without a head."]),
  H2("3.5 Training Objectives"),
  H3("3.5.1 Weighted BCE plus Dice"),
  EQ("L_seg = BCE_w(logits, M; pos_weight = 3) + (1 − 2 Σ P·M / (Σ P + Σ M))", "3.1"),
  P(["The positive weight compensates for the small fraction of manipulated pixels; Dice is computed over the whole batch in float32."]),
  H3("3.5.2 Tversky Loss and Classification Loss (Phase 2)"),
  EQ("L_Tv = 1 − TP / (TP + α·FP + β·FN),     L = L_seg + 0.5 · BCE(image logit, y)", "3.2"),
  P([TODO("state α and β used by --seg-loss bce_tversky and why β > α penalizes missed regions")]),
  ...table("3.2", "Notation and configuration values.",
    ["Symbol", "Meaning", "Value"],
    [["H × W", "input resolution", "256 × 256"], ["C", "input channels", "3 (RGB) / 6 (Noise, DCT)"],
     ["τ_pix", "pixel threshold", "0.5"], ["τ_img", "image threshold", "chosen on validation"],
     ["pos_weight", "BCE positive weight", "3"], ["λ_cls", "classification loss weight", "0.5"],
     ["seeds", "random seeds", "7, 21, 42"]],
    [1800, 4272, 3000]),
  H2("3.6 Training Protocol (controlled_multiseed_v1)"),
  ...table("3.3", "Training hyper-parameters shared by every run.",
    ["Setting", "Value"],
    [["Optimizer", "AdamW, learning rate 1e-4, weight decay 1e-4"], ["Batch size / epochs", "8 / 10"],
     ["Precision", "fp16 autocast (CUDA), Dice in float32"], ["Augmentation", "deterministic paired flips; Phase 2 adds random JPEG/resize/noise/blur with p = 0.5"],
     ["Checkpoint selection", "best validation micro Dice@0.5, lower validation loss as tie-break"],
     ["Test data", "never read during training or selection"], ["Hardware", TODO("Colab GPU type, training time per run")]],
    [3000, 6072]),
  P(["Each configuration is trained with seeds 7, 21 and 42; a seed fixes weight initialization of the decoder, data order and augmentation, so the spread over seeds estimates run-to-run variation."]),
  H2("3.7 From Probability Map to User Outputs"),
  P(["The image score s(x) is computed from P with one of several pooling rules (maximum, mean of the top 0.1%, 1% or 5% pixels, mean, area fraction). The rule and τ", { t: "img", sub: true }, " are selected on the validation split only (scripts/score_study.py); the default is the top-1% mean. Bounding boxes are the connected components of M̂, and the suspicious area is the fraction of pixels in M̂. The confidence reported to the user is the decision margin between s(x) and τ", { t: "img", sub: true }, "."]),
  H2("3.8 Evaluation Definitions"),
  H3("3.8.1 Pixel-Level Metrics"),
  EQ("Dice = 2TP / (2TP + FP + FN),     IoU = TP / (TP + FP + FN)", "3.3"),
  P(["Micro scores accumulate TP, FP and FN over all test pixels; per-image scores are averaged over tampered images only. False-positive pixels on authentic images are reported separately."]),
  H3("3.8.2 Image-Level Metrics"),
  P(["Accuracy, precision, recall, F1, ROC-AUC and the confusion matrix, with Forged as the positive class."]),
  H3("3.8.3 Cross-Dataset and Robustness Protocol"),
  P(["External datasets are evaluated zero-shot with the CASIA-validation thresholds. Robustness is measured by re-evaluating the test set after JPEG (quality 70, ", TODO("other levels"), "), resizing, Gaussian noise and blur. Results are reported as mean ± SD over three seeds."]),
];

// ---------- Chapter 4 ----------
const ch4 = [
  ...chapter(4, "PROTOTYPING"),
  H2("4.1 System Architecture"),
  P(["The prototype has three layers: (1) a tested Python package (forgery_localization) with datasets, features, models, training, evaluation and inference; (2) a self-contained Colab notebook that runs the full experiment from data download to report tables; (3) a Gradio web demo built on the inference module. Artifacts (manifests, checkpoints, result tables) live on Google Drive."]),
  ...figure("4.1", "System architecture: package, Colab experiment runner, Drive storage and Gradio demo.", "component diagram"),
  H2("4.2 Actors and Use Cases"),
  BUL([B("End user: "), "uploads an image, chooses a model, receives the decision, confidence, mask, heat map and boxes."]),
  BUL([B("Researcher: "), "prepares manifests, trains runs, calibrates thresholds, evaluates on CASIA and external datasets, exports tables."]),
  ...figure("4.2", "Use-case diagram for the end user and the researcher.", "UML use-case diagram"),
  H2("4.3 Data and Artifact Storage"),
  P(["Manifests are CSV files (image path, mask path, label, source_group). Each run directory stores best.pt, the training history and the configuration; the frozen result folder final_results/casia_stage1_3modes_3seeds_v1 contains final_manifest.json with the SHA-256 hash and test metrics of every checkpoint. ", TODO("Drive folder tree figure")]),
  H2("4.4 Inference Workflow"),
  ...figure("4.3", "Single-image inference: load → φ(x) → model → P → score, mask, boxes, area.", "sequence diagram of inference.Predictor"),
  H2("4.5 Experiment Workflow and Reproducibility"),
  P(["The notebook is organized as: configuration, GPU and Drive setup, CASIA manifests, training, validation calibration, CASIA test, cross-dataset, result tables, success/failure examples, single-image prediction, extra analyses, evidence export and web demo. ", TODO("activity diagram")]),
];

// ---------- Chapter 5 ----------
const ch5 = [
  ...chapter(5, "IMPLEMENTATION"),
  H2("5.1 Package Structure"),
  ...table("5.1", "Main modules of the forgery_localization package.",
    ["Module", "Responsibility"],
    [["datasets/casia_dataset.py, mask_utils.py", "manifest loading, mask normalization, paired transforms"],
     ["features.py", "RGB / Noise / DCT feature builders"],
     ["models/factory.py, unet.py", "U-Net–ResNet34, SegFormer, channel expansion, classification head, checkpoint loading"],
     ["training/losses.py, trainer.py", "BCE, Dice, Tversky, training loop, early stopping"],
     ["evaluation/metrics.py, image_metrics.py, postprocess.py", "pixel and image metrics, score pooling, connected regions"],
     ["perturbations.py", "JPEG / resize / noise / blur for testing and robust training"],
     ["inference.py", "Predictor used by the CLI and the demo"]],
    [3800, 5272]),
  H2("5.2 Model and Loss Implementation"),
  P([TODO("short code listing of build_model and expand_input_channels; explain zero-initialized extra channels")]),
  H2("5.3 Command-Line Tools"),
  P(["train_multiinput.py (training), evaluate.py (pixel and image metrics, --perturb), score_study.py (score rule selection), build_external_manifest.py (external datasets), summarize_results.py (mean ± SD tables), predict.py (single image)."]),
  H2("5.4 Testing"),
  P(["Unit tests (pytest) cover mask formats, the CASIA dataset, U-Net shapes, features and models, training, post-processing, analyses and the Kaggle workflow. ", TODO("number of tests and a screenshot of a passing run in Colab")]),
  H2("5.5 Web Demo User Interface"),
  ...figure("5.1", "Gradio demo: input image, model selector and decision report.", "screenshot"),
  ...figure("5.2", "Demo outputs: overlay with boxes, binary mask and probability map.", "screenshot of a correctly localized forgery"),
];

// ---------- Chapter 6 ----------
const ch6 = [
  ...chapter(6, "RESULTS AND DISCUSSION"),
  H2("6.1 Training Behaviour"),
  P(["For all nine U-Net–ResNet34 runs the best validation Dice was reached at epoch 9 or 10 of 10, so the models were still improving when training stopped. ", TODO("training/validation curves; discuss whether a longer schedule would change the ranking")]),
  ...figure("6.1", "Training loss and validation Dice per epoch (mean over seeds).", "plot from history files"),
  H2("6.2 Pixel-Level Localization on CASIA v2 (RQ1)"),
  ...table("6.1", "CASIA v2 test, U-Net–ResNet34, mean ± SD over seeds 7, 21, 42.",
    ["Input", "Micro Dice", "Micro IoU", "Pixel F1 (mean)", "Empty masks on tampered"],
    [["RGB", "0.292 ± 0.022", T, T, T], ["RGB+Noise", "0.330 ± 0.038", T, T, T], ["RGB+DCT", "0.300 ± 0.025", T, T, T]],
    [1700, 1800, 1700, 1872, 2000]),
  P(["RGB+Noise has the highest mean micro Dice, about 0.04 above RGB, but the seed standard deviations (0.022–0.038) are of the same order, so the ranking is suggestive rather than conclusive. ", TODO("add per-seed values and a paired comparison")]),
  H2("6.3 CNN versus Transformer (RQ2)"),
  ...table("6.2", "U-Net–ResNet34 versus SegFormer on CASIA v2 test.",
    ["Model", "Input", "Micro Dice", "Micro IoU", "Params"],
    [["U-Net–ResNet34", "best input", T, T, T], ["SegFormer MiT-b0", T, T, T, T], ["SegFormer MiT-b2", T, T, T, T]],
    [2400, 1600, 1700, 1700, 1672]),
  H2("6.4 Image-Level Real/Fake Decision (RQ3)"),
  ...table("6.3", "Image-level detection on CASIA v2 test (threshold from validation).",
    ["Model / score", "Acc", "Precision", "Recall", "F1", "AUC"],
    [["RGB, top-1% mean", T, T, T, T, T], ["Noise, top-1% mean", T, T, T, T, T], ["DCT, top-1% mean", T, T, T, T, T], ["Phase 2, cls head", T, T, T, T, T]],
    [2572, 1300, 1300, 1300, 1300, 1300]),
  ...figure("6.2", "Confusion matrix and ROC curve of the best model.", "export from notebook section 7"),
  P([TODO("score-rule study: which pooling rule was selected on validation and why")]),
  H2("6.5 Cross-Dataset Generalization (RQ4)"),
  ...table("6.4", "Zero-shot pixel Dice / image AUC on external datasets.",
    ["Model", "CASIA v2", "Coverage", "Columbia", "IMD2020", "NIST16"],
    [["RGB", "0.292", T, T, T, T], ["Noise", "0.330", T, T, T, T], ["DCT", "0.300", T, T, T, T], ["SegFormer", T, T, T, T, T]],
    [1772, 1460, 1460, 1460, 1460, 1460]),
  H2("6.6 Robustness to Post-Processing (RQ4)"),
  ...table("6.5", "Micro Dice on CASIA v2 test under perturbations.",
    ["Model", "Clean", "JPEG 70", "Resize", "Noise", "Blur"],
    [["RGB", "0.292", T, T, T, T], ["Noise", "0.330", T, T, T, T], ["DCT", "0.300", T, T, T, T], ["Phase 2", T, T, T, T, T]],
    [1772, 1460, 1460, 1460, 1460, 1460]),
  H2("6.7 Comparison with Published Methods"),
  P([TODO("table of reported CASIA/Coverage results of ManTra-Net, MVSS-Net, CAT-Net, TruFor; state clearly that training data, resolution and threshold rules differ, so this is not a controlled comparison")]),
  H2("6.8 Error Analysis"),
  P(["The median Dice over tampered test images is 0, and 38–72% of tampered test images (depending on input and seed) receive an empty predicted mask: the mean Dice is driven by images that are localized well while many manipulations are missed entirely. ", TODO("success and failure examples (notebook section 8); which manipulation types / sizes fail")]),
  ...figure("6.3", "Success and failure examples: image, ground truth, prediction.", "grid from notebook section 8"),
  H2("6.9 Inference Time"),
  P([TODO("time per image on GPU and CPU for each model")]),
  H2("6.10 Limitations"),
  BUL(["Ten epochs per run; best epochs at the end of training indicate undertraining."]),
  BUL(["Only three seeds; differences smaller than the seed spread are not claimed."]),
  BUL(["256 × 256 resizing may destroy small manipulations and resampling traces."]),
  BUL([TODO("dataset-specific limitations, e.g. CASIA bias, mask quality of external sets")]),
];

// ---------- Chapter 7 ----------
const ch7 = [
  ...chapter(7, "CONCLUSION"),
  P(["This thesis built and evaluated an image forgery localization pipeline on CASIA v2 under one controlled protocol. Among the U-Net–ResNet34 variants, RGB+Noise reached the highest test micro Dice (0.330 ± 0.038) against 0.292 ± 0.022 for RGB and 0.300 ± 0.025 for RGB+DCT, a gain within about one seed standard deviation. ",
    TODO("summarize RQ2–RQ4 answers with numbers")]),
  P(["These results do not show that the models localize most manipulations: many tampered images receive empty masks, and training stopped while validation Dice was still rising. ", TODO("what the results do and do not support")]),
  P([B("Future work. "), "Longer training schedules and higher resolution, more seeds, stronger forensic inputs (learned noise fingerprints), and human evaluation of the demo outputs. ", TODO("adjust after final results")]),
];

// ---------- References ----------
const refs = [
  "O. Ronneberger, P. Fischer and T. Brox, \"U-Net: Convolutional networks for biomedical image segmentation,\" in Proc. MICCAI, 2015.",
  "K. He, X. Zhang, S. Ren and J. Sun, \"Deep residual learning for image recognition,\" in Proc. CVPR, 2016.",
  "E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez and P. Luo, \"SegFormer: Simple and efficient design for semantic segmentation with transformers,\" in Proc. NeurIPS, 2021.",
  "J. Dong, W. Wang and T. Tan, \"CASIA image tampering detection evaluation database,\" in Proc. IEEE ChinaSIP, 2013.",
  "B. Wen, Y. Zhu, R. Subramanian, T.-T. Ng, X. Shen and S. Winkler, \"COVERAGE — A novel database for copy-move forgery detection,\" in Proc. ICIP, 2016.",
  "Y.-F. Hsu and S.-F. Chang, \"Detecting image splicing using geometry invariants and camera characteristics consistency,\" in Proc. ICME, 2006.",
  "A. Novozámský, B. Mahdian and S. Saic, \"IMD2020: A large-scale annotated dataset tailored for detecting manipulated images,\" in Proc. WACV Workshops, 2020.",
  "NIST, \"Nimble Challenge 2016 dataset (NIST16),\" National Institute of Standards and Technology, 2016.",
  "J. Fridrich and J. Kodovský, \"Rich models for steganalysis of digital images,\" IEEE Trans. Inf. Forensics Security, vol. 7, no. 3, 2012.",
  "P. Zhou, X. Han, V. I. Morariu and L. S. Davis, \"Learning rich features for image manipulation detection,\" in Proc. CVPR, 2018.",
  "Y. Wu, W. AbdAlmageed and P. Natarajan, \"ManTra-Net: Manipulation tracing network for detection and localization of image forgeries with anomalous features,\" in Proc. CVPR, 2019.",
  "X. Chen, C. Dong, J. Ji, J. Cao and X. Li, \"Image manipulation detection by multi-view multi-scale supervision,\" in Proc. ICCV, 2021.",
  "M.-J. Kwon, I.-J. Yu, S.-H. Nam and H.-K. Lee, \"CAT-Net: Compression artifact tracing network for detection and localization of image splicing,\" in Proc. WACV, 2021.",
  "F. Guillaro, D. Cozzolino, A. Sud, N. Dufour and L. Verdoliva, \"TruFor: Leveraging all-round clues for trustworthy image forgery detection and localization,\" in Proc. CVPR, 2023.",
  "F. Milletari, N. Navab and S.-A. Ahmadi, \"V-Net: Fully convolutional neural networks for volumetric medical image segmentation,\" in Proc. 3DV, 2016.",
  "S. S. M. Salehi, D. Erdogmus and A. Gholipour, \"Tversky loss function for image segmentation using 3D fully convolutional deep networks,\" in Proc. MLMI, 2017.",
  "I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" in Proc. ICLR, 2019.",
  "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei, \"ImageNet: A large-scale hierarchical image database,\" in Proc. CVPR, 2009.",
  "P. Iakubovskii, \"Segmentation Models Pytorch,\" GitHub repository, 2019. https://github.com/qubvel/segmentation_models.pytorch",
  "L. Verdoliva, \"Media forensics and deepfakes: An overview,\" IEEE J. Sel. Topics Signal Process., vol. 14, no. 5, 2020.",
];
const references = [
  BREAK(), H1("References"),
  P([TODO("check every entry against the original paper before submission")]),
  ...refs.map((r, i) => new Paragraph({ indent: { left: 567, hanging: 567 }, spacing: { after: 80 },
    children: [new TextRun(`[${i + 1}]\t${r}`)] })),
];

// ---------- Appendix ----------
const appendix = [
  BREAK(),
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("A LISTINGS")] }),
  H2("A.1 Terminology"),
  ...table("A.1", "Terms used in this thesis.",
    ["Term", "Meaning"],
    [["Localization", "per-pixel prediction of manipulated regions"], ["Detection", "image-level Real/Fake decision"],
     ["Micro Dice", "Dice computed from TP/FP/FN summed over all test pixels"], ["Zero-shot", "evaluation on a dataset without fine-tuning or re-thresholding"],
     ["Seed", "random seed fixing initialization, data order and augmentation"]],
    [2500, 6572]),
  H2("A.2 Data and Model Identity"),
  P(["Manifests: manifests/baseline_v3/{train,val,test}.csv. Frozen checkpoints: final_results/casia_stage1_3modes_3seeds_v1/ with final_manifest.json. ", TODO("table of the nine checkpoints with SHA-256 prefixes and test Dice")]),
  H2("A.3 Source and Measurement Artifacts"),
  P(["Repository: ", TODO("repository URL"), ". Notebook: notebooks/topic2_end_to_end_colab.ipynb. ", TODO("list of evidence PDFs/screenshots saved during the runs")]),
  H2("A.4 Supplementary Figures"),
  P([TODO("additional qualitative examples, per-seed curves")]),
];

// ---------- assemble ----------
const footer = (fmt) => new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ children: [PageNumber.CURRENT] })] })] });
const page = { size: { width: 11906, height: 16838 }, margin: { top: 1418, bottom: 1418, left: 1700, right: 1134 } };

const body = [...ch1, ...ch2, ...ch3, ...ch4, ...ch5, ...ch6, ...ch7, ...references, ...appendix];
// Lists are filled after the body is built, because captions register themselves while building.
const front = [...acknowledgments, ...tocPage, ...listPage("List of Tables", TABLES), ...listPage("List of Figures", FIGURES), ...abstract];

const headingStyle = (size, before, after) => ({ run: { font: FONT, size, bold: true, color: "000000" },
  paragraph: { spacing: { before, after }, keepNext: true } });

const doc = new Document({
  creator: "Ho Ngoc An",
  title: "Deep Learning-Based Image Forgery Detection and Localization",
  features: { updateFields: true },
  styles: {
    default: {
      document: { run: { font: FONT, size: 24 }, paragraph: { spacing: { after: 140, line: 336 } } },
      heading1: headingStyle(32, 360, 240),
      heading2: headingStyle(28, 280, 140),
      heading3: headingStyle(24, 200, 100),
    },
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    ...["rq", "contrib"].map((reference) => ({ reference, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.",
      alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] })),
  ] },
  sections: [
    { properties: { page }, children: cover },
    { properties: { type: SectionType.NEXT_PAGE, page: { ...page, pageNumbers: { start: 1, formatType: NumberFormat.LOWER_ROMAN } } },
      footers: { default: footer() }, children: front },
    { properties: { type: SectionType.NEXT_PAGE, page: { ...page, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } } },
      footers: { default: footer() }, children: body },
  ],
});

const out = path.join("outputs", "report_word", "Thesis_Image_Forgery_Localization.docx");
fs.mkdirSync(path.dirname(out), { recursive: true });
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out, TABLES.length, "tables", FIGURES.length, "figures"); });
