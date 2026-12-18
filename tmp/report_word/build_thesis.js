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
// size: optional font size in half-points (tables use a smaller size).
function runs(parts, size) {
  if (!Array.isArray(parts)) parts = [parts];
  return parts.map((x) => {
    if (typeof x === "string") return new TextRun({ text: x, size });
    if (x.tbd) return new TextRun({ text: "TBD", highlight: "yellow", italics: true, size });
    if (x.todo) return new TextRun({ text: `[TODO: ${x.todo}]`, highlight: "yellow", italics: true, size });
    return new TextRun({ text: x.t, bold: x.b, italics: x.i, subScript: x.sub, superScript: x.sup, size });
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
// Monospaced code listing on a light grey background, kept on one page where possible.
const CODE = (title, lines) => [
  ...lines.map((l, i) => new Paragraph({
    spacing: { before: i === 0 ? 120 : 0, after: 0, line: 240 }, keepNext: true, keepLines: true,
    shading: { type: ShadingType.CLEAR, fill: "F2F2F2", color: "auto" },
    children: [new TextRun({ text: l.length ? l : " ", font: "Courier New", size: 17 })] })),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 200 },
    children: [new TextRun({ text: title, italics: true, size: 21 })] }),
];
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
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 240 }, keepNext: kind === "Table",
    children: [new TextRun({ text: `${kind} ${id}: `, bold: true, size: 22 }), new TextRun({ text, size: 22 })] });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };
function cell(parts, w, header) {
  return new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: header ? { type: ShadingType.CLEAR, fill: "D9E2F3", color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 70, right: 70 },
    children: [new Paragraph({ spacing: { before: 0, after: 0, line: 240 }, keepNext: true,
      children: runs(header ? [B(parts)] : parts, 19) })],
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
    "A U-Net with an ImageNet-pretrained ResNet34 encoder is trained on CASIA v2 under one controlled protocol with three input representations (RGB, RGB plus a noise residual, and RGB plus block-DCT frequency energy) and three random seeds each, and is compared with a SegFormer-B2 (Mix Transformer) model trained under the same protocol. A second SegFormer phase adds robustness augmentation, an image-level Real/Fake head and a Tversky loss."]),
  P(["On the held-out CASIA v2 test split (1,714 images), SegFormer-B2 reaches a micro-averaged Dice of 0.500 ± 0.027 (mean ± SD over three seeds), against 0.29–0.33 for the U-Net variants. Among the U-Net inputs, RGB+Noise has the highest mean (0.330 ± 0.038 versus 0.293 ± 0.022 for RGB), but the per-seed differences change sign, so no input is shown to be better. ",
    "The Phase-2 classification head raises image-level accuracy from 0.77 to 0.89 and F1 from 0.63 to 0.78 while keeping Dice unchanged (0.495 ± 0.038), and it makes the decision stable across seeds. ",
    "Generalization is weak: zero-shot micro Dice falls to 0.05–0.14 on Coverage and 0.15–0.29 on Columbia, and SegFormer, best in-domain, generalizes worse than the U-Net. JPEG recompression at quality 90 already removes a third to a half of the in-domain Dice. ",
    "Robust training roughly doubles the Dice under JPEG quality 70 (0.15 → 0.28–0.33) and keeps image-level AUC above 0.90 under JPEG quality 70–90, but it does not close the gap to the clean result. ",
    "On real-world IMD2020 photographs Dice is 0.18–0.25 and image-level ROC-AUC only 0.52–0.61. ",
    "A Gradio web demo returns the decision, mask, probability map and bounding boxes for an uploaded image."]),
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
    "Verdoliva [20] gives an overview of the threats and of forensic countermeasures."]),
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
  NUM("contrib", [B("Controlled input-representation study. "), "Nine U-Net–ResNet34 runs (three inputs × seeds 7, 21, 42) under one protocol (controlled_multiseed_v1), reported as mean ± SD on the CASIA v2 test split. RGB+Noise has the highest mean micro Dice (0.330 ± 0.038 versus 0.293 ± 0.022 for RGB), but the same-seed differences change sign, so the gain is within run-to-run variation."]),
  NUM("contrib", [B("CNN versus Transformer comparison. "), "Under the same data, input and budget, SegFormer-B2 reaches 0.500 ± 0.027 micro Dice on CASIA v2 test, about 0.17–0.21 above every U-Net variant, but it generalizes worse to Coverage and Columbia."]),
  NUM("contrib", [B("Calibrated detection and user-facing outputs. "), "Thresholds chosen on validation only, plus connected-region bounding boxes and suspicious-area fraction. The Phase-2 classification head reaches 0.894 image accuracy and 0.78 F1 on CASIA v2 test with a seed SD below 0.01."]),
  NUM("contrib", [B("Generalization and robustness evaluation. "), "Zero-shot evaluation on external datasets with leakage-aware manifests, and five perturbation tests, showing that in-domain gains do not carry over and that JPEG recompression is the most damaging post-processing."]),
  NUM("contrib", [B("Reproducible prototype. "), "A tested Python package, a self-contained Colab notebook that runs the whole pipeline top to bottom, frozen checkpoints with SHA-256 hashes, and a Gradio web demo."]),
  H2("1.5 Scope and Data"),
  P(["Training uses CASIA v2 [4] with verified pixel masks; images are resized to 256 × 256. After auditing image–mask pairs and grouping images that share a source, the data are split into 8,765 training (4,576 authentic, 4,189 tampered), 1,768 validation (1,360 authentic, 408 tampered) and 1,714 test images (1,359 authentic, 355 tampered). ",
    TODO("number of pairs removed by the audit")]),
  P(["External test sets (no fine-tuning, no threshold change): Coverage [5], Columbia uncompressed [6], IMD2020 [7] and NIST16 [8]. The study covers splicing, copy-move and removal present in these datasets; fully synthetic (GAN/diffusion) images and video are out of scope."]),
];

// ---------- Chapter 2 ----------
const ch2 = [
  ...chapter(2, "RELATED WORK"),
  P(["This chapter reviews the forensic traces that manipulation leaves, the segmentation architectures used in this thesis, the main deep-learning methods for forgery localization, losses for small foreground regions, and the benchmarks and evaluation practice of the field. Surveys of the area are given by Verdoliva [20]."]),
  H2("2.1 Image Manipulation and Forensic Traces"),
  H3("2.1.1 Manipulation Types"),
  P(["Three manipulation types dominate the public benchmarks. ", B("Splicing"), " pastes a region taken from a different photograph, so the inserted region can differ from its surroundings in camera noise, compression history, lighting and blur. ", B("Copy-move"), " duplicates a region inside the same image, for example to repeat an object or to cover another one; because source and target come from the same camera and compression pipeline, low-level statistics are almost identical, and classical detectors instead search for matching blocks or keypoints [24]. ", B("Removal"), " (inpainting) fills a region with synthesized content so that an object disappears. In practice the manipulated image is then resized, recompressed or filtered, which weakens all of these traces."]),
  P(["Detection asks whether an image was manipulated; localization asks which pixels were. Localization is the harder task, but a mask can be checked by a person and explains a decision, which a single score cannot."]),
  H3("2.1.2 Noise Residuals"),
  P(["Every camera leaves a characteristic noise pattern, from sensor non-uniformity (photo-response non-uniformity, PRNU [22]) to the demosaicing and denoising steps of its processing pipeline. A spliced region usually carries the pattern of another camera, and a heavily edited region carries none. The image content is much stronger than this noise, so forensic methods first suppress the content with a high-pass filter and analyse the residual."]),
  P(["Steganalysis rich models (SRM) [9] use a bank of fixed high-pass filters for this purpose. RGB-N [10] adds an SRM-filtered noise stream to an RGB object-detection network and fuses the two, and Bayar and Stamm [26] constrain the first convolution of a CNN to act as a learnable prediction-error filter. Noiseprint [23] goes further and learns a camera-model fingerprint with a Siamese network, so that inconsistencies of the fingerprint reveal the manipulated area. The noise input in this thesis follows the simplest form of this idea: the residual between the image and a 5 × 5 Gaussian-blurred copy, normalized per image, given to the network as three extra channels."]),
  H3("2.1.3 JPEG and Frequency-Domain Traces"),
  P(["JPEG compresses each 8 × 8 block with a discrete cosine transform (DCT) followed by quantization. When a JPEG image is edited and saved again, the untouched area is quantized twice while a pasted region often follows a different quantization history, and the histograms of DCT coefficients reveal the difference [25]. Error level analysis (ELA) [21] is a simple visual heuristic built on the same effect: it recompresses the image at a known quality and displays the per-pixel error, which tends to differ for regions with another compression history."]),
  P(["CAT-Net [13] is the best-known learned method that uses these traces: a dedicated stream takes quantized DCT coefficients together with the quantization table and is fused with an RGB stream, which makes it strong on JPEG splicing but dependent on the image being a JPEG with an aligned 8 × 8 grid. The frequency input of this thesis is a lighter variant: block-DCT energy in three frequency bands, computed for every image whatever its format. Both kinds of trace are fragile: resizing destroys the block grid and recompression overwrites the earlier quantization, which is why robustness to post-processing is evaluated separately (Section 6.6)."]),
  H2("2.2 Semantic Segmentation Architectures"),
  H3("2.2.1 U-Net and Residual Encoders"),
  P(["U-Net [1] is an encoder–decoder network. The encoder reduces resolution step by step while increasing the number of channels; the decoder upsamples back to the input size, and at each scale a skip connection concatenates the encoder features of the same resolution with the decoder features. The skip connections carry fine spatial detail that would otherwise be lost in the bottleneck, which matters for thin manipulation boundaries. Replacing the original encoder with an ImageNet-pretrained [18] ResNet [2] gives better features when the training set is small; the segmentation_models_pytorch library [19] provides this combination and is used here (Figure 2.1)."]),
  ...figure("2.1", "U-Net with a ResNet34 encoder.", "draw encoder stages, decoder, skip connections, 1-channel output"),
  H3("2.2.2 Vision Transformers and SegFormer"),
  P(["The Vision Transformer (ViT) [27] splits an image into patches and relates every patch to every other one with self-attention, so each feature can use context from the whole image. A plain ViT produces a single low-resolution feature map and its attention cost grows with the square of the number of patches, which makes it awkward for dense prediction. SegFormer [3] addresses both points: its Mix Transformer (MiT) encoder builds a four-level feature pyramid with overlapping patch embeddings, reduces the cost of attention by shrinking the key and value sequences, and replaces explicit position encodings with a 3 × 3 convolution inside the feed-forward block; a lightweight all-MLP decoder fuses the four levels."]),
  P(["Global context is attractive for forensics because a manipulated region is defined by its inconsistency with the rest of the image, not by its content alone. Transformer-based localizers such as ObjectFormer [29] and IML-ViT [30] build on this argument. Whether the added capacity learns transferable traces or dataset-specific cues is one of the questions examined in Chapter 6."]),
  H2("2.3 Deep Learning for Forgery Localization"),
  P(["Learned forgery localizers differ mainly in which traces they look at and how they are trained. Table 2.1 summarizes the methods most often used as reference points."]),
  ...table("2.1", "Representative forgery localization methods.",
    ["Method", "Venue", "Main idea", "Forensic cues"],
    [["RGB-N [10]", "CVPR 2018", "Two-stream Faster R-CNN, box-level output", "RGB + SRM noise"],
     ["ManTra-Net [11]", "CVPR 2019", "Trace features learned on many synthetic manipulation types, local anomaly detection", "Learned + SRM + constrained conv."],
     ["CAT-Net [13]", "WACV 2021", "RGB stream fused with a DCT-coefficient stream", "RGB + JPEG DCT"],
     ["MVSS-Net [12]", "ICCV 2021", "Edge-supervised branch and noise branch, multi-scale supervision", "RGB + edges + noise"],
     ["PSCC-Net [28]", "TCSVT 2022", "Coarse-to-fine masks with spatio-channel correlation", "RGB"],
     ["ObjectFormer [29]", "CVPR 2022", "Transformer relating object-level and patch-level features", "RGB + frequency"],
     ["TruFor [14]", "CVPR 2023", "Transformer fusing RGB with a learned noise fingerprint; reliability map", "RGB + Noiseprint++"]],
    [1800, 1350, 3824, 2100]),
  P(["ManTra-Net [11] treats localization as anomaly detection: a network pretrained to recognise hundreds of synthetic manipulation types extracts trace features, and a second stage marks pixels whose features deviate from their surroundings. MVSS-Net [12] argues that boundary artefacts and noise inconsistencies generalize better than semantic content, and supervises an edge branch and a noise branch at pixel, edge and image level. CAT-Net [13] specializes in JPEG traces as described in Section 2.1.3. PSCC-Net [28] predicts masks progressively from coarse to fine scales. ObjectFormer [29] and TruFor [14] use Transformers; TruFor combines RGB with a learned Noiseprint++ fingerprint and also outputs a reliability map and an image-level score, which is close in spirit to the detection head of Phase 2 in this thesis."]),
  P(["Two observations from this literature shape the present study. First, most methods combine RGB with a noise or frequency representation, but the benefit of that extra input is rarely isolated from changes in architecture, training data and schedule. Second, methods are trained on different data — large synthetic sets for ManTra-Net and PSCC-Net, CASIA v2 for MVSS-Net, a mixture of public and synthetic splicing data for CAT-Net and TruFor — so their published numbers are not directly comparable."]),
  H2("2.4 Losses for Imbalanced Segmentation"),
  P(["Manipulated pixels are a small fraction of each image, and authentic images contain none, so plain binary cross-entropy is dominated by easy background pixels. Weighting the positive class in the cross-entropy (pos_weight) partly corrects this. Dice loss [15] optimizes the overlap between prediction and mask directly and is insensitive to the number of background pixels, but it is unstable on images with an empty mask; computing it over the whole batch, as done here, avoids division by an empty mask. Tversky loss [16] generalizes Dice with separate weights for false negatives and false positives; raising the weight of false negatives suits masks that are often missed entirely, which is the dominant error of the models in this thesis (Section 6.8)."]),
  H2("2.5 Benchmarks and Evaluation Practice"),
  P(["CASIA v1 and v2 [4] are the most widely used training and test sets. CASIA v2 contains 7,491 authentic and 5,123 tampered images of mixed format and size, mostly spliced or copy-moved objects with some post-processing; the official release has no pixel masks, and the commonly used masks were produced later by Pham et al. [31]. Coverage [5] holds 100 copy-move pairs in which the duplicated object resembles another object of the scene, which makes content cues misleading. The Columbia uncompressed set [6] contains 180 spliced and 183 authentic TIFF images with simple content and no compression. IMD2020 [7] collects real-world manipulated photographs from the Internet with their originals and hand-made masks. NIST16 [8] provides high-resolution manipulations created by professionals, with splicing, copy-move and removal."]),
  P(["Several practices in the literature make published results hard to compare. CASIA tampered images are built from authentic images in the same set, so a random split can place an authentic image in training and a forgery derived from it in testing. Mask conventions differ (black or white for the manipulated region, soft or binary masks, different sizes). Many papers report pixel F1 or AUC with the best threshold chosen per image or per dataset on the test data, which gives an upper bound rather than a deployable result, and image-level metrics are often reported without the class balance of the test set. Recent benchmarks such as IMDL-BenCo [32] re-train and test many methods under one protocol for this reason."]),
  H2("2.6 Position of This Study"),
  P(["Rather than proposing a new architecture, this thesis isolates two design choices — the forensic input representation and the encoder family — under one fixed training protocol with three seeds, so that differences can be compared with run-to-run variation. It differs from the methods above in four ways. The noise and DCT inputs are hand-designed and fed to the same pretrained segmentation network, so their effect is not confounded with a new architecture. Splits are grouped by source image to prevent the CASIA leakage described in Section 2.5. Every threshold, including the image-score rule, is chosen on validation data and frozen before the test, external and perturbed sets are read. Finally, the study reports cross-dataset and post-processing results next to in-domain ones, because the literature shows that in-domain gains often do not carry over."]),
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
    [["Train", "8,765", "4,576", "4,189"], ["Validation", "1,768", "1,360", "408"], ["Test", "1,714", "1,359", "355"], ["Total", "12,247", "7,295", "4,952"]],
    [2700, 2124, 2124, 2124]),
  P(["The class balance differs between splits: the training set is close to balanced (52% authentic), whereas validation and test are about 77–79% authentic. Thresholds are therefore calibrated on validation, whose class balance matches the test split, and image-level precision on test is read against a tampered share of about 21%."]),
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
  P(["All Transformer experiments use SegFormer with the MiT-b2 encoder, trained under the same protocol as the U-Net. The package also implements MiT-b0 and a hybrid U-Net with an MiT-b2 encoder, but these were not trained in this study. ", TODO("parameter counts and FLOPs of U-Net–ResNet34 and SegFormer-B2")]),
  H3("3.4.3 Image-Level Classification Head (Phase 2)"),
  P(["Optionally, a head (global average pooling, dropout, linear layer) on the deepest encoder feature predicts the image-level Real/Fake logit. It is attached after the segmentation model is initialized, so the encoder and decoder start from the same weights as the model without a head."]),
  H2("3.5 Training Objectives"),
  H3("3.5.1 Weighted BCE plus Dice"),
  EQ("L_seg = BCE_w(logits, M; pos_weight = 3) + (1 − 2 Σ P·M / (Σ P + Σ M))", "3.1"),
  P(["The positive weight compensates for the small fraction of manipulated pixels; Dice is computed over the whole batch in float32."]),
  H3("3.5.2 Tversky Loss and Classification Loss (Phase 2)"),
  EQ("L_Tv = 1 − TP / (TP + α·FP + β·FN),     L = L_seg + 0.5 · BCE(image logit, y)", "3.2"),
  P(["Phase 2 uses α = 0.3 for false positives and β = 0.7 for false negatives (--seg-loss bce_tversky), together with the same weighted BCE term. With α = β = 0.5 the Tversky index equals the Dice coefficient; with β > α a missed manipulated pixel costs more than a falsely flagged authentic pixel, which pushes the model towards larger predicted regions. This targets the dominant error of the Phase-1 models, tampered images that receive an empty mask (Section 6.8). The extra false positives it may cause are controlled afterwards by the validation-calibrated thresholds. As for Dice, TP, FP and FN are soft counts accumulated over the whole batch in float32, with a smoothing constant of 1 in numerator and denominator. The image-level BCE of the classification head is added with weight 0.5 (--cls-weight 0.5)."]),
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
     ["Precision", "fp16 autocast (CUDA), Dice in float32"], ["Augmentation", "deterministic paired flips; Phase 2 additionally degrades 50% of images with one or two of JPEG (quality 50–95), down-and-up scaling (0.5–0.9), Gaussian noise (σ 1–8) or Gaussian blur"],
     ["Checkpoint selection", "best validation micro Dice@0.5, lower validation loss as tie-break"],
     ["Test data", "never read during training or selection"], ["Hardware", TODO("Colab GPU type, training time per run")]],
    [3000, 6072]),
  P(["Each configuration is trained with seeds 7, 21 and 42; a seed fixes weight initialization of the decoder, data order and augmentation, so the spread over seeds estimates run-to-run variation."]),
  H2("3.7 From Probability Map to User Outputs"),
  P(["The image score s(x) is computed from P with one of several pooling rules (maximum, mean of the top 0.1%, 1% or 5% pixels, mean, area fraction). The rule and τ", { t: "img", sub: true }, " are selected on the validation split only (scripts/score_study.py); the default is the top-1% mean, and the validation study in Section 6.4 compares all rules. Phase-2 models use the probability of the classification head instead (score method cls), thresholded the same way. Bounding boxes are the connected components of M̂, and the suspicious area is the fraction of pixels in M̂. The confidence reported to the user is the decision margin between s(x) and τ", { t: "img", sub: true }, "."]),
  H2("3.8 Evaluation Definitions"),
  H3("3.8.1 Pixel-Level Metrics"),
  EQ("Dice = 2TP / (2TP + FP + FN),     IoU = TP / (TP + FP + FN)", "3.3"),
  P(["Micro scores accumulate TP, FP and FN over all test pixels; per-image scores are averaged over tampered images only. False-positive pixels on authentic images are reported separately."]),
  H3("3.8.2 Image-Level Metrics"),
  P(["Accuracy, precision, recall, F1, ROC-AUC and the confusion matrix, with Forged as the positive class."]),
  H3("3.8.3 Cross-Dataset and Robustness Protocol"),
  P(["External datasets are evaluated zero-shot with the CASIA-validation thresholds; Coverage keeps 191 images after nine forged images whose masks do not match the image size are skipped; IMD2020 keeps 2,420 images (412 authentic, 2,008 tampered) after four exact duplicates are skipped, with masks binarised at 127 and checked visually before evaluation. Robustness is measured by re-evaluating the CASIA test set after JPEG recompression (quality 90, 70, 50), down-and-up scaling by 0.5, and additive Gaussian noise (σ = 5 on the 0–255 scale, seeded per image so every model sees the same noise); masks and thresholds are unchanged. In-domain and cross-dataset results are mean ± SD over three seeds; robustness is currently reported for seed 7."]),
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
  P(["All networks are created by one factory function (Listing 5.1). It builds the segmentation_models_pytorch model with three input channels and ImageNet weights, widens the first convolution when the mode needs six channels, and optionally attaches the classification head of Phase 2."]),
  ...CODE("Listing 5.1: Model factory (src/forgery_localization/models/factory.py, abridged).", [
    "def build_model(architecture, mode, pretrained=True, seed=None, cls_head=False):",
    "    class_name, encoder = ARCHITECTURES[architecture]   # e.g. (\"Unet\", \"resnet34\")",
    "    if seed is not None:",
    "        torch.manual_seed(seed)",
    "    model = getattr(smp, class_name)(encoder_name=encoder,",
    "        encoder_weights=\"imagenet\" if pretrained else None,",
    "        in_channels=3, classes=1, activation=None)",
    "    expand_input_channels(model, input_channels(mode))  # 3 or 6",
    "    if cls_head:                                         # Phase 2",
    "        with torch.random.fork_rng(devices=[]):",
    "            head = ClassificationHead(model.encoder.out_channels[-1],",
    "                                      classes=1, pooling=\"avg\", dropout=0.2)",
    "            initialize_head(head)",
    "        model.classification_head = head",
    "    return model",
  ]),
  P(["The six-channel models reuse the pretrained RGB stem instead of training a new one (Listing 5.2). The new first convolution copies the three pretrained RGB filters and sets the weights of the three extra channels to zero, so at initialization a six-channel model computes exactly the same output as the RGB model, and the noise or DCT channels only influence the prediction once training gives them non-zero weights. The new layer is created inside fork_rng, so it does not consume random numbers: the decoder of an RGB+Noise run is initialized identically to the RGB run with the same seed, and the comparison of inputs is not confounded by different initial weights."]),
  ...CODE("Listing 5.2: Widening the first convolution with zero-initialized extra channels (abridged).", [
    "def expand_input_channels(model, channels):",
    "    if channels == 3:",
    "        return",
    "    parent, attribute, old = _first_rgb_conv(model.encoder)",
    "    with torch.random.fork_rng(devices=[]):        # keep the seeded RNG stream intact",
    "        new = nn.Conv2d(channels, old.out_channels, kernel_size=old.kernel_size,",
    "                        stride=old.stride, padding=old.padding, bias=old.bias is not None)",
    "    with torch.no_grad():",
    "        new.weight.zero_()                         # extra channels start at zero",
    "        new.weight[:, :3].copy_(old.weight)        # pretrained RGB filters kept",
    "        if old.bias is not None:",
    "            new.bias.copy_(old.bias)",
    "    setattr(parent, attribute, new)",
  ]),
  H2("5.3 Command-Line Tools"),
  P(["train_multiinput.py (training), evaluate.py (pixel and image metrics, --perturb), score_study.py (score rule selection), build_external_manifest.py (external datasets), summarize_results.py (mean ± SD tables), predict.py (single image)."]),
  H2("5.4 Testing"),
  P(["Unit tests (pytest) cover mask formats, the CASIA dataset, U-Net shapes, features and models, training, post-processing, analyses and the Kaggle workflow: 82 test functions in 9 files, many of them parametrized over input modes, architectures, perturbations and mask formats. The notebook runs the full suite in Colab after installing the package and stops if any test fails, so every reported result was produced by code that passed the tests. ", TODO("screenshot of the passing pytest run in Colab")]),
  H2("5.5 Web Demo User Interface"),
  ...figure("5.1", "Gradio demo: input image, model selector and decision report.", "screenshot"),
  ...figure("5.2", "Demo outputs: overlay with boxes, binary mask and probability map.", "screenshot of a correctly localized forgery"),
];

// ---------- Chapter 6 ----------
const ch6 = [
  ...chapter(6, "RESULTS AND DISCUSSION"),
  H2("6.1 Training Behaviour"),
  P(["All runs use the same ten-epoch budget. For the nine U-Net–ResNet34 runs the best validation Dice was reached at epoch 9 or 10, so these models were still improving when training stopped. SegFormer reaches a higher validation Dice within two to three epochs but fluctuates strongly from epoch to epoch (one run falls from about 0.46 to 0.26 and returns to 0.52 one epoch later). Because the checkpoint is chosen by the best validation Dice, validation scores are optimistic; only test scores are compared below. The reproduction check re-evaluated the nine frozen U-Net checkpoints with the current code and matched the earlier test Dice within 0.0001."]),
  ...figure("6.1", "Validation micro Dice and loss per epoch (line = mean over seeds, band = min–max).", "03_learning_curves.png from the evidence folder"),
  H2("6.2 Pixel-Level Localization on CASIA v2 (RQ1)"),
  ...table("6.1", "CASIA v2 test, U-Net–ResNet34, mean ± SD over seeds 7, 21, 42.",
    ["Input", "Micro Dice", "Micro IoU", "Mean tampered Dice", "Auth. FP pixels (%)"],
    [["RGB", "0.2925 ± 0.0218", "0.1714 ± 0.0149", "0.1523 ± 0.0407", "0.30 ± 0.08"],
     ["RGB+Noise", "0.3300 ± 0.0383", "0.1980 ± 0.0274", "0.1581 ± 0.0188", "0.27 ± 0.07"],
     ["RGB+DCT", "0.2998 ± 0.0245", "0.1765 ± 0.0169", "0.1583 ± 0.0166", "0.25 ± 0.04"]],
    [1700, 1900, 1900, 1872, 1700]),
  ...table("6.2", "Per-seed CASIA v2 test micro Dice of the U-Net–ResNet34.",
    ["Input", "Seed 7", "Seed 21", "Seed 42"],
    [["RGB", "0.3102", "0.2991", "0.2682"], ["RGB+Noise", "0.3339", "0.2898", "0.3658"], ["RGB+DCT", "0.3015", "0.2740", "0.3233"]],
    [2700, 2124, 2124, 2124]),
  P(["RGB+Noise has the highest mean micro Dice, 0.037 above RGB, but the same-seed differences are +0.024, −0.009 and +0.098: the sign changes and the mean gain is about one seed standard deviation. RGB+DCT differs from RGB by −0.009, −0.025 and +0.055. The answer to RQ1 is therefore that neither forensic input gives a reliable in-domain gain for the U-Net under this budget. Mean Dice over tampered images (0.15–0.16) is about half of the micro Dice, which shows that large, well-localized regions dominate the micro score."]),
  H2("6.3 CNN versus Transformer (RQ2)"),
  ...table("6.3", "U-Net–ResNet34 versus SegFormer-B2 on CASIA v2 test (mean ± SD, three seeds).",
    ["Model", "Input", "Micro Dice", "Micro IoU", "Mean tampered Dice"],
    [["U-Net–ResNet34", "RGB", "0.2925 ± 0.0218", "0.1714 ± 0.0149", "0.1523 ± 0.0407"],
     ["U-Net–ResNet34", "RGB+Noise", "0.3300 ± 0.0383", "0.1980 ± 0.0274", "0.1581 ± 0.0188"],
     ["SegFormer-B2", "RGB", "0.5002 ± 0.0266", "0.3338 ± 0.0239", "0.2401 ± 0.0211"],
     ["SegFormer-B2 (Phase 2)", "RGB", "0.4951 ± 0.0381", "0.3296 ± 0.0336", "0.2536 ± 0.0161"],
     ["SegFormer-B2 (Phase 2)", "RGB+Noise", "0.4936 ± 0.0473", "0.3285 ± 0.0409", "0.2772 ± 0.0107"],
     ["SegFormer-B2 (Phase 2)", "RGB+DCT", "0.4539 ± 0.0374", "0.2941 ± 0.0317", "0.2589 ± 0.0281"]],
    [2472, 1400, 1800, 1800, 1600]),
  P(["SegFormer-B2 improves micro Dice from 0.29 to 0.50 with RGB input, a gain of about eight seed standard deviations, and also raises the mean tampered Dice from 0.15 to 0.24. This is the clearest result of the study. Phase-2 training (robustness augmentation, classification head, Tversky loss) leaves the micro Dice unchanged within seed variation (0.495 versus 0.500) and slightly raises the mean tampered Dice. In the Transformer, as in the CNN, the noise and DCT inputs do not improve in-domain Dice. ", TODO("parameter counts and inference cost of both models")]),
  H2("6.4 Image-Level Real/Fake Decision (RQ3)"),
  ...table("6.4", "Image-level detection on CASIA v2 test, threshold from validation (mean ± SD over three seeds).",
    ["Model / score", "Acc", "Precision", "Recall", "F1", "AUC"],
    [["U-Net RGB, top-1%", "0.768 ± 0.029", "0.462 ± 0.046", "0.664 ± 0.046", "0.544 ± 0.024", "0.829 ± 0.022"],
     ["U-Net Noise, top-1%", "0.801 ± 0.003", "0.514 ± 0.004", "0.743 ± 0.037", "0.607 ± 0.012", "0.871 ± 0.011"],
     ["U-Net DCT, top-1%", "0.794 ± 0.013", "0.502 ± 0.022", "0.724 ± 0.033", "0.593 ± 0.025", "0.857 ± 0.022"],
     ["SegFormer RGB, top-1%", "0.772 ± 0.154", "0.527 ± 0.177", "0.838 ± 0.096", "0.629 ± 0.136", "0.883 ± 0.084"],
     ["Phase 2 RGB, cls head", "0.894 ± 0.007", "0.687 ± 0.025", "0.900 ± 0.025", "0.779 ± 0.008", "0.950 ± 0.006"],
     ["Phase 2 Noise, cls head", "0.894 ± 0.005", "0.685 ± 0.011", "0.906 ± 0.009", "0.780 ± 0.008", "0.951 ± 0.002"],
     ["Phase 2 DCT, cls head", "0.892 ± 0.006", "0.679 ± 0.020", "0.908 ± 0.016", "0.777 ± 0.007", "0.951 ± 0.004"]],
    [2572, 1300, 1300, 1300, 1300, 1300]),
  P(["Pooling the pixel map is a weak and fragile detector. For the SegFormer without a head, the validation threshold transfers badly for seed 21: 656 of 1,359 authentic test images are flagged (accuracy 0.593), whereas seeds 7 and 42 reach 0.862 and 0.860. The Phase-2 classification head removes this instability and raises accuracy to 0.89, F1 to 0.78 and ROC-AUC to 0.95 for every input (0.83–0.88 without the head), with standard deviations below 0.01. Its errors are mostly false alarms (123–162 authentic images flagged per run against 28–45 missed forgeries), so the operating point favours recall; with 355 tampered against 1,359 authentic test images, precision stays near 0.69. ",
    "Precision and recall are averaged from the per-run confusion matrices; the other columns come from the re-evaluated summary tables, so they can differ in the third decimal. ",
    "The models without a head in Table 6.4 use the default top-1% mean; the score-rule study below shows which rule validation actually selects."]),
  ...table("6.5", "Image score rule selected on validation versus the default top-1% mean, CASIA v2 test (mean ± SD over three seeds).",
    ["Model", "Selected rule", "F1, top-1%", "F1, selected", "AUC, top-1%", "AUC, selected"],
    [["U-Net RGB", "mean", "0.544 ± 0.023", "0.588 ± 0.026", "0.829 ± 0.022", "0.859 ± 0.021"],
     ["U-Net Noise", "mean", "0.607 ± 0.012", "0.632 ± 0.017", "0.871 ± 0.011", "0.878 ± 0.012"],
     ["U-Net DCT", "mean", "0.593 ± 0.025", "0.592 ± 0.054", "0.857 ± 0.022", "0.859 ± 0.028"],
     ["SegFormer RGB", "mean", "0.629 ± 0.136", "0.687 ± 0.092", "0.883 ± 0.084", "0.909 ± 0.050"],
     ["Phase 2 RGB", "cls", "0.690 ± 0.019", "0.779 ± 0.008", "0.918 ± 0.012", "0.950 ± 0.006"],
     ["Phase 2 Noise", "cls", "0.686 ± 0.076", "0.780 ± 0.008", "0.920 ± 0.027", "0.951 ± 0.002"],
     ["Phase 2 DCT", "cls", "0.696 ± 0.012", "0.777 ± 0.007", "0.928 ± 0.005", "0.951 ± 0.004"]],
    [2172, 1300, 1400, 1400, 1400, 1400]),
  P(["For every rule and run the threshold was chosen on CASIA validation (maximum F1) and frozen, and the rule for each configuration was picked by mean validation F1 over seeds, so the test sets played no part in the choice. Validation selected the plain mean probability for every model without a head and the classification head (cls) for every Phase-2 model; the area fraction was the weakest rule everywhere (test AUC 0.69–0.77). ",
    "The mean raises test F1 by 0.03–0.06 for three of the four configurations (unchanged for U-Net DCT) and narrows, but does not remove, the seed-to-seed spread of the plain SegFormer (F1 SD 0.136 → 0.092). ",
    "Most of the Phase-2 gain comes from the head itself: pooling the same Phase-2 probability maps gives F1 0.69–0.70 and AUC 0.92–0.93, against 0.78 and 0.95 with the head. ",
    "No rule helps out of domain. With the CASIA thresholds frozen, ROC-AUC stays at 0.50–0.54 on Coverage, 0.52–0.61 on IMD2020 and 0.59–0.72 on Columbia for every rule, and the selected rules keep only 1–28% of the external authentic images as Real (specificity 0.01–0.28), so the threshold itself does not transfer."]),
  ...figure("6.2", "Confusion matrix and ROC curve of the best model.", "export from notebook section 7"),
  H2("6.5 Cross-Dataset Generalization (RQ4)"),
  ...table("6.6", "Zero-shot micro Dice on external datasets (trained on CASIA v2, mean ± SD over three seeds).",
    ["Model", "Input", "CASIA v2 test", "Coverage", "Columbia", "IMD2020"],
    [["U-Net–ResNet34", "RGB", "0.293 ± 0.022", "0.114 ± 0.038", "0.226 ± 0.025","0.188 ± 0.038"],
     ["U-Net–ResNet34", "RGB+Noise", "0.330 ± 0.038", "0.138 ± 0.041", "0.288 ± 0.068","0.195 ± 0.007"],
     ["U-Net–ResNet34", "RGB+DCT", "0.300 ± 0.025", "0.105 ± 0.020", "0.222 ± 0.088","0.199 ± 0.043"],
     ["SegFormer-B2", "RGB", "0.500 ± 0.027", "0.049 ± 0.039", "0.154 ± 0.016","0.181 ± 0.051"],
     ["SegFormer-B2 (Phase 2)", "RGB", "0.495 ± 0.038", "0.066 ± 0.029", "0.178 ± 0.082","0.239 ± 0.037"],
     ["SegFormer-B2 (Phase 2)", "RGB+Noise", "0.494 ± 0.047", "0.107 ± 0.009", "0.213 ± 0.078","0.252 ± 0.023"],
     ["SegFormer-B2 (Phase 2)", "RGB+DCT", "0.454 ± 0.037", "0.098 ± 0.043", "0.216 ± 0.060","0.238 ± 0.037"]],
    [2372, 1300, 1400, 1300, 1300, 1400]),
  P(["Every model loses most of its in-domain Dice on unseen data, and the ranking reverses: SegFormer-B2, best on CASIA, is the weakest on Coverage (0.049) and Columbia (0.154), while the U-Net with RGB+Noise is the strongest (0.138 and 0.288). The Transformer appears to fit CASIA-specific cues rather than general manipulation traces. Phase-2 training together with a forensic input recovers part of the loss (Coverage 0.049 → 0.107 with Noise, Columbia 0.154 → 0.216 with DCT), so the noise and frequency inputs help out of domain even though they do not help in domain. At the image level, ROC-AUC on Coverage is 0.50–0.54 and accuracy 0.47–0.50 for every model, about chance level for its 100 authentic and 91 forged images, while Columbia reaches an AUC of 0.64–0.71. Out of domain the models also flag far more authentic pixels (0.6–4.4% on Coverage and Columbia against 0.15–0.30% on CASIA). Coverage contains only copy-move forgeries of visually similar objects, a setting the CASIA-trained models do not handle. NIST16 could not be evaluated because access to the dataset was not granted in time. ",
    "On IMD2020 (2,420 images: 412 authentic, 2,008 tampered real-world photographs) the ranking is different again: Phase-2 training gives the best Dice (0.24–0.25), while the plain SegFormer (0.181) and the U-Nets (0.19–0.20) are close to each other; the plain SegFormer flags the fewest authentic pixels (0.67% against 1.4–3.1% for the others). The image-level numbers on IMD2020 need care. F1 is 0.83–0.89, but 83% of the images are tampered, so labelling every image as forged would already give F1 = 0.91 and accuracy 0.83; every model stays below that trivial baseline, flags 252–384 of the 412 authentic images, and reaches a ROC-AUC of only 0.52–0.54 for the U-Nets and 0.57–0.61 for the SegFormers. The image decision therefore barely separates real from forged IMD2020 photographs, although the Phase-2 head is the least poor (AUC 0.60–0.61)."]),
  H2("6.6 Robustness to Post-Processing (RQ4)"),
  ...table("6.7", "CASIA v2 test micro Dice under perturbations (seed 7, thresholds unchanged; Clean = three-seed mean).",
    ["Model", "Clean", "JPEG 90", "JPEG 70", "JPEG 50", "Resize 0.5", "Noise σ5"],
    [["U-Net RGB", "0.293", "0.198", "0.112", "0.106", "0.191", "0.274"],
     ["U-Net Noise", "0.330", "0.179", "0.111", "0.083", "0.186", "0.276"],
     ["U-Net DCT", "0.300", "0.138", "0.086", "0.077", "0.165", "0.250"],
     ["SegFormer-B2 RGB", "0.500", "0.311", "0.149", "0.177", "0.445", "0.379"],
     ["Phase 2 RGB", "0.495", "0.356", "0.281", "0.248", "0.400", "0.428"],
     ["Phase 2 Noise", "0.494", "0.400", "0.330", "0.260", "0.434", "0.472"],
     ["Phase 2 DCT", "0.454", "0.306", "0.258", "0.173", "0.396", "0.370"]],
    [2272, 1100, 1140, 1140, 1140, 1140, 1140]),
  P(["JPEG recompression is the most damaging operation. Without robust training, quality 90 already removes 36–54% of the U-Net Dice (relative to its seed-7 clean value) and about 38% of the SegFormer Dice (relative to its three-seed mean), and at quality 70 every model falls to 0.09–0.15. The noise and DCT inputs, which rely on high-frequency traces, are hurt most in the U-Net (DCT 0.302 → 0.077 at quality 50)."]),
  P(["Robust training (Phase 2) roughly doubles the Dice under JPEG quality 70 (0.149 → 0.28–0.33) and raises it under quality 50 (0.177 → 0.25–0.26 for RGB and Noise) and, for RGB and Noise inputs, under Gaussian noise (0.379 → 0.43–0.47). It does not help under down-and-up scaling, where the SegFormer without robust training stays slightly ahead (0.445 against 0.40–0.43). At the image level, Phase 2 keeps an ROC-AUC of 0.90–0.92 under JPEG 70 and 90, against 0.84–0.87 for the SegFormer without the head and 0.80–0.84 for the U-Net; under JPEG 50 all models fall below 0.86. Within Phase 2, the RGB+Noise input is the most robust to JPEG and noise, whereas RGB+DCT degrades most at quality 50 (0.173) and then flags 1.09% of authentic pixels. This is the setting in which a forensic input makes a consistent difference, but it rests on one seed. ",
    "Perturbed results are from seed 7 and are compared with the three-seed clean mean, so differences of a few hundredths are within run-to-run variation."]),
  H2("6.7 Comparison with Published Methods"),
  P(["The methods of Table 2.1 are not re-trained here, and their published numbers are deliberately not placed next to the results of this thesis. They were trained on other data (synthetic sets, or mixtures that include IMD2020), tested at other resolutions, and usually report pixel F1 or AUC with thresholds chosen on the test data, whereas this thesis trains on CASIA v2 alone at 256 × 256 and freezes every threshold on validation. A table of such numbers would mostly compare protocols rather than models. Two qualitative points can still be made. The weak transfer to Coverage and the false alarms on authentic images agree with the motivation of MVSS-Net and TruFor, which target generalization through noise and boundary cues and through a reliability estimate. And the large Phase-2 gain in image-level detection agrees with the choice of recent methods, such as TruFor, to predict the image decision with a dedicated output rather than by pooling the mask. A controlled comparison would require re-training those methods under the protocol of Chapter 3, which is left to future work (Chapter 7)."]),
  H2("6.8 Error Analysis"),
  P(["For the U-Net, the median Dice over tampered test images is 0, and 38–72% of tampered test images (depending on input and seed) receive an empty predicted mask: the micro Dice is driven by images that are localized well while many manipulations are missed entirely. SegFormer raises the mean tampered Dice from about 0.15 to 0.24–0.28, but authentic images still receive 0.15–0.30% false-positive pixels on average. Figure 6.3 shows test examples of the model with the best validation Dice (SegFormer-B2, RGB, seed 7; validation micro Dice 0.524). Its best tampered images reach a Dice of 0.96–0.97, although one of them also has 1,528 false-positive pixels outside the forged region. Its worst tampered images receive an empty mask (Dice 0, no false positives), so the forgery is missed rather than mislocalized. The worst authentic images are flagged on 1,791–8,379 pixels. ", TODO("describe what the missed and false-alarm images have in common: object size, texture, JPEG quality")]),
  ...figure("6.3", "Best and worst CASIA v2 test examples of SegFormer-B2 (RGB, seed 7): image, ground truth, probability map, prediction.", "evidence/run_2026-12-14_1505/08_examples/ (best_tampered, worst_tampered, worst_authentic_fp)"),
  H2("6.9 Inference Time"),
  P([TODO("time per image on GPU and CPU for each model")]),
  H2("6.10 Limitations"),
  BUL(["Ten epochs per run; U-Net best epochs at the end of training indicate undertraining, and SegFormer validation Dice fluctuates strongly between epochs."]),
  BUL(["Only three seeds; differences smaller than the seed spread are not claimed. Robustness is reported for one seed."]),
  BUL(["256 × 256 resizing may destroy small manipulations and resampling traces."]),
  BUL(["All models are trained on CASIA v2 only; external results show that in-domain scores overstate real-world performance. NIST16 was not available."]),
  BUL(["Image-level precision is limited by the 1:3.8 tampered-to-authentic ratio of the test split and by a recall-oriented threshold."]),
];

// ---------- Chapter 7 ----------
const ch7 = [
  ...chapter(7, "CONCLUSION"),
  P(["This thesis built and evaluated an image forgery localization pipeline on CASIA v2 under one controlled protocol with three seeds per configuration (21 trained models). ",
    "RQ1: for the U-Net–ResNet34, RGB+Noise reached the highest mean test micro Dice (0.330 ± 0.038 against 0.293 ± 0.022 for RGB), but same-seed differences change sign, so no input representation is shown to be better in domain. ",
    "RQ2: SegFormer-B2 raised micro Dice to 0.500 ± 0.027, the largest and most reliable effect in the study. ",
    "RQ3: an image-level classification head trained with robustness augmentation reached 0.894 accuracy and 0.78 F1 on CASIA test, stable across seeds, whereas pooling the pixel map gave 0.77–0.80 accuracy and one badly calibrated SegFormer run. ",
    "RQ4: zero-shot Dice fell to 0.05–0.14 on Coverage, 0.15–0.29 on Columbia and 0.18–0.25 on IMD2020, where image-level ROC-AUC stayed at 0.52–0.61; the SegFormer generalized worse than the U-Net, and noise or DCT inputs combined with robust training recovered part of that loss. JPEG recompression at quality 70 reduced every model trained without augmentation to 0.09–0.15 Dice. ",
    "Robust training roughly doubled the Dice under JPEG quality 70 (0.15 → 0.28–0.33) and kept image-level AUC at 0.90–0.92 under JPEG quality 70–90, with the RGB+Noise input the most robust, although these perturbation results come from a single seed. "]),
  P(["These results do not show that the models localize most manipulations, nor that they would work outside CASIA-like data: many tampered images receive empty masks, external datasets reduce Dice by half or more, and the image decision on Coverage and IMD2020 is at or near chance level. The in-domain advantage of the Transformer should therefore not be read as a better forensic detector in general."]),
  P([B("Future work. "), "Training on several datasets instead of CASIA alone, longer schedules with a learning-rate schedule to reduce SegFormer's epoch-to-epoch variance, higher input resolution, learned noise fingerprints instead of fixed residuals, robustness evaluation over all seeds, and human evaluation of the demo outputs."]),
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
  "N. Krawetz, \"A picture's worth: Digital image analysis and forensics,\" Black Hat Briefings, 2007.",
  "J. Lukáš, J. Fridrich and M. Goljan, \"Digital camera identification from sensor pattern noise,\" IEEE Trans. Inf. Forensics Security, vol. 1, no. 2, 2006.",
  "D. Cozzolino and L. Verdoliva, \"Noiseprint: A CNN-based camera model fingerprint,\" IEEE Trans. Inf. Forensics Security, vol. 15, 2020.",
  "V. Christlein, C. Riess, J. Jordan, C. Riess and E. Angelopoulou, \"An evaluation of popular copy-move forgery detection approaches,\" IEEE Trans. Inf. Forensics Security, vol. 7, no. 6, 2012.",
  "T. Bianchi and A. Piva, \"Image forgery localization via block-grained analysis of JPEG artifacts,\" IEEE Trans. Inf. Forensics Security, vol. 7, no. 3, 2012.",
  "B. Bayar and M. C. Stamm, \"A deep learning approach to universal image manipulation detection using a new convolutional layer,\" in Proc. ACM IH&MMSec, 2016.",
  "A. Dosovitskiy et al., \"An image is worth 16x16 words: Transformers for image recognition at scale,\" in Proc. ICLR, 2021.",
  "X. Liu, Y. Liu, J. Chen and X. Liu, \"PSCC-Net: Progressive spatio-channel correlation network for image manipulation detection and localization,\" IEEE Trans. Circuits Syst. Video Technol., vol. 32, no. 11, 2022.",
  "J. Wang, Z. Wu, J. Chen, X. Han, A. Shrivastava, S.-N. Lim and Y.-G. Jiang, \"ObjectFormer for image manipulation detection and localization,\" in Proc. CVPR, 2022.",
  "X. Ma, B. Du, Z. Jiang, A. Y. Al Hammadi and J. Zhou, \"IML-ViT: Benchmarking image manipulation localization by vision transformer,\" arXiv:2307.14863, 2023.",
  "N. T. Pham, J.-W. Lee, G.-R. Kwon and C.-S. Park, \"Hybrid image-retrieval method for image-splicing validation,\" Symmetry, vol. 11, no. 1, 2019.",
  "X. Ma et al., \"IMDL-BenCo: A comprehensive benchmark and codebase for image manipulation detection & localization,\" in Proc. NeurIPS Datasets and Benchmarks Track, 2024.",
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
  P(["Repository: https://github.com/ngocan-dev/image-forgery-localization (public). Notebook: notebooks/topic2_end_to_end_colab.ipynb. ", TODO("list of evidence PDFs/screenshots saved during the runs")]),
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
