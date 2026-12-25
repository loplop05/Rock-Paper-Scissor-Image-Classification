"""Generate reports and documentation from executed metrics, never from target scores."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import sys
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.improve_project import EXPLANATIONS


def read(path):
    return json.loads((ROOT / path).read_text())


def text(path, content):
    (ROOT / path).write_text(content, encoding="utf-8")


def percentage(number):
    return f"{number * 100:.2f}%"


def main():
    baseline = read("notebooks/results/selection.json")
    lock = read("Phase3/selection_lock.json")
    test = read("Phase3/test_metrics.json")
    legacy = read("dataset/legacy_metrics.json")
    paths = sorted((ROOT / "notebooks/results/experiments").glob("*.json")) + sorted((ROOT / "Phase3/experiments").glob("*.json"))
    records = [json.loads(p.read_text()) for p in paths]
    selected = next(r for r in records if r["config"]["name"] == lock["model"])
    runtime = {"python": platform.python_version(), "platform": platform.platform(), "execution": "Local CPU, not Google Colab",
               "packages": {name: importlib.metadata.version(name) for name in ["torch", "torchvision", "numpy", "Pillow", "scikit-learn", "matplotlib", "nbformat", "nbclient", "Flask", "reportlab"]},
               "seed": 42, "cpu_threads": 2, "deterministic_algorithms": True,
               "experiment_plan": "2 baseline optimizers then 3 regularized candidates; max 30 epochs, patience 8 after at least 10 epochs; no experiments after final test.",
               "acceptance": "Not met: validation Scissors recall=0; test Scissors recall=1/30. 85% target not achieved."}
    text("Phase3/runtime.json", json.dumps(runtime, indent=2))
    # Replace obsolete Phase 2 summaries instead of leaving inconsistent current results.
    text("notebooks/results/training_history.json", json.dumps(baseline, indent=2))
    summary_table = "| Model | Optimizer / LR | Best / run epochs | Val accuracy | Macro F1 | Recall P/R/S |\n|---|---|---|---|---|---|\n"
    for r in records:
        v, c = r["validation"], r["config"]
        recalls = "/".join(percentage(v["report"][name]["recall"]) for name in ["paper", "rock", "scissors"])
        summary_table += f"| {c['name']} | {c['optimizer']} / {c['lr']} | {r['best_epoch']} / {r['epochs_executed']} | {percentage(v['accuracy'])} | {v['macro_f1']:.4f} | {recalls} |\n"
    per_class = "| Class | Precision | Recall | F1 | Support |\n|---|---|---|---|---|\n"
    for name in ["paper", "rock", "scissors"]:
        r = test["report"][name]
        per_class += f"| {name} | {percentage(r['precision'])} | {percentage(r['recall'])} | {r['f1-score']:.4f} | 30 |\n"
    limitation = ("Historical test results (67/90) were already known. The revised subset is not claimed completely untouched. "
                  "No current model was selected using test results, and no experiment followed the final test evaluation. "
                  "Filename groups prevent related named sequences crossing splits; subject/asset independence and all near-duplicates cannot be guaranteed. "
                  "Only one validation sequence per class and 90 test images limit confidence. Synthetic-to-real generalization remains unmeasured.")
    data_note = ("Laurence Moroney (2019), Rock Paper Scissors, official TensorFlow archives. "
                 "The existing project records CC BY 2.0, source checked on 2026-12-03. "
                 "The TensorFlow catalog was retrieved during this revision; the creator's current licence page could not be retrieved. "
                 "Current independent licence reconfirmation remains pending. No new dataset images are committed. "
                 "Changes: balanced subset selection, RGB conversion, resizing, normalization, training-only augmentation.")
    phase2_summary = (f"# Phase 2 progress\n\nExecuted locally on CPU. Selected {baseline['config']['name']} at epoch {baseline['best_epoch']}. "
                      f"Validation accuracy {percentage(baseline['validation']['accuracy'])}, macro F1 {baseline['validation']['macro_f1']:.4f}; "
                      "Scissors recall remains zero. Test inference is absent from Phase 2.\n\n"
                      "600 images, balanced 140/30/30 per class. Seed 42; fixed sequence-isolated manifest; no exact file/RGB/resized duplicates. "
                      "Resize 64x64 RGB, pixels [0,1], simple two-block CNN, SGD 0.01 vs Adam 0.001, batch 32, max 30 epochs. "
                      "Saved checkpoint restores best validation macro F1 rather than final epoch.\n\n" + data_note + "\n\n"
                      "Artifacts: RPS_Phase2_Colab.ipynb, selection.json, experiments/, training_examples.png, training_validation_curves.png, validation_confusion_matrix.png.\n")
    text("notebooks/results/phase2_progress_summary.md", phase2_summary)
    summary = (f"# Verified revised results\n\nSelected model: **{lock['model']}**. Validation-only selection: macro F1, then minimum recall, accuracy, loss. "
               "The rule rewards balanced performance but does not impose a minimum per-class recall; it selected a model with a class failure. "
               "This limitation is reported, not repaired by post-test tuning.\n\n" + summary_table + "\n"
               f"Phase 2 to Phase 3 on the same split: accuracy {percentage(baseline['validation']['accuracy'])} -> {percentage(lock['validation']['accuracy'])}; "
               f"macro F1 {baseline['validation']['macro_f1']:.4f} -> {lock['validation']['macro_f1']:.4f}. "
               f"Chance accuracy is 33.33%; selected validation accuracy exceeds chance by {(lock['validation']['accuracy']-1/3)*100:.2f} percentage points. "
               "This does not establish per-class reliability.\n\n"
               f"Final test: **{percentage(test['accuracy'])}**, {sum(a==b for a,b in zip(test['truth'],test['prediction']))}/90 correct, "
               f"loss {test['loss']:.6f}, macro F1 {test['report']['macro avg']['f1-score']:.4f}.\n\n" + per_class + "\n"
               f"Confusion matrix (actual rows, predicted columns; paper/rock/scissors): `{test['confusion_matrix']}`.\n\n"
               "**Performance acceptance failed:** 85% not reached; Scissors validation recall 0%, test recall 3.33%. "
               "Augmentation-only candidate recovered 70% validation Scissors recall at the cost of paper recall 13.33%, supporting class-dependent failure rather than a universal missing class index. "
               "No class mapping or train/validation preprocessing mismatch was found. Candidate transformations did not yield a reliable classifier.\n\n"
               "Old saved Phase 2 checkpoint: validation accuracy 64.44%, Scissors recall 10%, despite history peak 88.89%. "
               "Old Phase 3: validation 86.67%, test 74.44%; old split shared 21 train/validation sequence prefixes. "
               "These old/new split results are not a controlled performance comparison.\n\n" + limitation + "\n\n" + data_note + "\n\n"
               "Local CPU execution with saved notebook outputs; Colab execution and live/recorded demo remain to be performed. "
               "No commit, push, merge or Moodle submission was performed.\n")
    text("Phase3/Results_Summary.md", summary)
    text("Phase3/README.md", "# Phase 3 deliverables\n\n" + summary + "\nRun the final notebook after Phase 2, from top to bottom. All revised files must be uploaded to Colab until published; cloning the remote alone will retrieve the older revision.\n")
    text("README.md", "# Rock-Paper-Scissors Image Classification\n\nComputer Vision 0135326, Al-Zaytoonah University of Jordan. "
         "CNN from scratch, PyTorch; Phase 1 unchanged.\n\n**Reliability target not met.** This is an experimental academic classifier; Scissors failure remains.\n\n"
         + summary_table + f"\nFinal test accuracy **{percentage(test['accuracy'])}**, macro F1 **{test['report']['macro avg']['f1-score']:.4f}**.\n\n"
         + limitation + "\n\n"
         "## Run\n\n"
         "1. Open `notebooks/RPS_Phase2_Colab.ipynb` in Colab; upload this revised repository and run cells top to bottom.\n"
         "2. Run `Phase3/RPS_Phase3_Final_Colab.ipynb`, reusing Phase 2 artifacts. The final test follows a saved selection lock. Do not tune after seeing it.\n"
         "3. For local reproduction: `python tools/improve_project.py`. This retrains the fixed plan and stores actual notebook outputs.\n"
         "4. Rebuild documentation: `python tools/build_deliverables.py`; verify: `python tools/verify_project.py`.\n"
         "5. Local demo: `python web/app.py`, then http://127.0.0.1:5000. Confidence is uncalibrated softmax.\n\n"
         "The official archives download only if missing. Internet access is needed on first run. Colab normally provides training dependencies. "
         "Install `requirements.txt` for local execution; exact executed package versions are recorded in `Phase3/runtime.json`. "
         "Saved outputs were executed on local CPU, not verified in Colab. Revised files have not been pushed.\n\n"
         "## Evidence and deliverables\n\n"
         "- `dataset/split_manifest.csv`: exact 600 source paths, labels, split, sequence IDs and hashes.\n"
         "- `dataset/audit.json`, `near_duplicate_review.json`: counts and leakage checks; no independence guarantee.\n"
         "- `dataset/legacy_metrics.json`: previous checkpoint validation and historical comparison. Original local artifacts: `tmp/before_improvement/` (ignored).\n"
         "- `notebooks/results/`: Phase 2 checkpoint, experiments, validation metrics and figures.\n"
         "- `Phase3/`: final checkpoint, five-candidate comparison (two Phase 2 + three Phase 3), test predictions, per-class metrics, errors, figures and selection lock.\n"
         "- `docs/Phase2_Progress_Report.pdf`: one page. `docs/RPS_Final_Report_Ammar.pdf`: five pages.\n"
         "- `docs/Teaching_Guide_AR.md`: Jordanian Arabic code walkthrough; `docs/Demo_Script.md`: 3-5 minute live demo plan, not a recording.\n"
         "- `RPS_Phase3_Complete.zip`: current notebooks, results, reports, manifest and demo code; source images excluded.\n\n"
         + data_note + "\n\nSources: [TensorFlow catalog](https://www.tensorflow.org/datasets/catalog/rock_paper_scissors), "
         "[creator](https://laurencemoroney.com/datasets.html), [licence reference](https://creativecommons.org/licenses/by/2.0/).\n")
    text("dataset/README.md", "# Dataset and reproducible split\n\n" + data_note + "\n\n"
         "Source links: https://www.tensorflow.org/datasets/catalog/rock_paper_scissors, https://laurencemoroney.com/datasets.html, https://creativecommons.org/licenses/by/2.0/. "
         "Download: https://storage.googleapis.com/download.tensorflow.org/data/rps.zip and https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip. "
         "Catalog counts: 2,520 official train and 372 official test; 300x300 RGB source images.\n\n"
         "600 selected images: each class has 140 training, 30 validation, 30 test. Training/validation originate in the official training archive; test originates in the official test archive, as Phase 1 specifies.\n\n"
         "Algorithm (seed 42): group filename stems before their final dash; reserve every official test sequence name; "
         "remove matching sequence names from training candidates (notably testscissors01/02/03); shuffle remaining group names; "
         "reserve the first entire sequence for validation, sample 140 from remaining sequences, sample 30 from validation sequence and 30 from official test. "
         "Sort inputs before seeded shuffling. Persist relative source paths, class mapping, sequences, file SHA256, decoded RGB and resized-pixel SHA256. "
         "Existing manifest must equal regenerated selection, or execution stops.\n\n"
         "No duplicate file, decoded RGB, or 64x64 resized RGB among the 600. Zero shared sequence IDs between any splits. "
         "Nearest cross-split 32x32 RGB MAE review found no pairs below the fixed 0.005 flag; this is a heuristic, not proof of no visual near-duplicates. "
         "Sequence IDs do not guarantee different people/assets. Only three validation sequences total; uncertainty remains. "
         "Labels are inherited from official class folders and mapped paper=0, rock=1, scissors=2. Training contact sheet reviewed for representative label plausibility, not every image relabelled.\n\n"
         "The notebook downloads and regenerates the subset from the manifest procedure. Images remain ignored; no dataset redistribution is added. "
         "Phase 2 reads test pixels only for integrity auditing, never test predictions or model selection.\n")
    text("Phase3/Project_Requirements_Checklist.md", "# Requirement status\n\n"
         "- [x] Track A; three classes; from-scratch PyTorch CNN, 64x64 RGB, seed 42.\n"
         "- [x] Phase 1 proposal preserved unchanged.\n"
         "- [x] 600 labelled source-folder images; exact balanced 420/90/90 manifest and official download links.\n"
         "- [x] Sequence grouping, exact decoded/file/resized duplicate checks and heuristic similarity review.\n"
         "- [x] Loading, training visualization, resizing, RGB conversion, normalization.\n"
         "- [x] Phase 2 SGD/Adam comparison, epoch histories, validation per-class metrics, loss curves, chance comparison, best checkpoint.\n"
         "- [x] Three fixed Phase 3 candidates, augmentation only in train, Dropout, BatchNorm, small extra block, Early Stopping.\n"
         "- [x] Same split across candidates; validation-only selection lock before final test.\n"
         "- [x] Final test accuracy, per-class precision/recall/F1, confusion matrix, all prediction rows and error analysis.\n"
         "- [x] Notebooks with successful local execution outputs, one-page progress PDF and five-page final PDF.\n"
         "- [x] Website loads matching checkpoint/metrics and reports poor Scissors reliability.\n"
         "- [ ] Reliability and 85% target: not achieved.\n"
         "- [ ] Completely untouched test: unavailable; prior results disclosed.\n"
         "- [ ] Subject/asset independence and real-photo generalization: not established.\n"
         "- [ ] Independent current creator licence-page reconfirmation: inaccessible during revision; historical attribution retained.\n"
         "- [ ] Colab runtime verification: notebooks executed locally only.\n"
         "- [ ] 3-5 minute recorded/live demo: script prepared, presentation not performed.\n"
         "- [ ] Moodle submission / Git publication: not performed.\n")
    text("docs/Teaching_Guide_AR.md", "# شرح الخلايا والقرارات\n\n"
         "للتشغيل على Colab: ارفع ملفات النسخة المعدلة، افتح Phase 2 وشغّل الخلايا بالترتيب، بعدين Phase 3. "
         "احتفظ بالـmanifest وresults بين الـnotebooks. ما في test inference بـPhase 2. "
         "الكود الأساسي موجود بـtools/rps_pipeline.py ومضمّن كاملًا داخل الـnotebooks عشان يشتغلوا بدون import من ملف خارجي.\n\n"
         + "\n\n".join(f"## {title}\n\n{explanation}" for title, explanation in EXPLANATIONS.items())
         + "\n\n## أسئلة متوقعة\n\n"
         "- ليش Scissors precision عالية وrecall ضعيفة؟ النموذج توقع Scissors مرة وحدة وصح، بس ضيّع 29 صورة؛ precision لحالها مضللة.\n"
         "- ليش accuracy الجديدة أقل من القديمة؟ التقسيم القديم خلط sequences؛ المقارنة القديمة/الجديدة مش controlled.\n"
         "- ليش macro F1 اختار نموذج عنده صفر recall؟ الاختيار ما فرض minimum recall؛ هاد قيد بالقاعدة وموثّق. ما غيّرناها بعد test.\n"
         "- ليش ما زوّدت التجارب بعد test؟ عشان ما نختار إعدادات بناءً على test؛ أي دراسة لاحقة بدها validation plan ثابت وتقييم مستقل جديد.\n"
         "- شو الخطوة العلمية الجاية؟ نراجع كل labels ونوع الاختلاف بين sequences، ونجمع evaluation مستقل لصور حقيقية بعد تثبيت خطة جديدة. هاي توصيات مش تجارب منفذة.\n"
         "- هل شغّلنا Colab؟ لا؛ saved outputs من CPU محلي، وتشغيل Colab لسه لازم يتأكد.\n")
    text("docs/Demo_Script.md", "# Live demo plan: 3-5 minutes\n\nThis is a script, not evidence of a completed presentation or recording.\n\n"
         "- 0:00-0:40: Explain Track A, three classes, 600 synthetic images and 420/90/90 split. Show unchanged Phase 1 proposal.\n"
         "- 0:40-1:30: Open the manifest and contact sheet. Explain RGB, resize 64x64, [0,1], filename sequence grouping and its limits.\n"
         "- 1:30-2:20: Show the two-block Phase 2 model, SGD/Adam validation comparison and saved best epoch. Explain why final-epoch weights can be worse.\n"
         "- 2:20-3:15: Show fixed Phase 3 candidates, loss curves, selected model and confusion matrix. Read real metrics including poor Scissors recall. Disclose previous test exposure and local execution.\n"
         "- 3:15-4:15: Start `python web/app.py`; upload a genuinely new hand photograph. Show prediction probabilities; explain uncalibrated confidence and synthetic/real domain shift. Do not promise a correct prediction.\n"
         "- 4:15-4:45: Explain unmet reliability target, inherited labels, limited independent sequences, pending Colab check and future independent evaluation.\n")
    text("web/README.md", "# RPS Vision Lab demo\n\nRun `python web/app.py` from the project root; visit http://127.0.0.1:5000.\n\n"
         "The app shares build_model and PREPROCESS with tools/rps_pipeline.py, uses checkpoint class mapping/architecture metadata, "
         "and requires the model hash to match both selection_lock.json and test_metrics.json. Current results are read from CSV, not hardcoded. "
         "Precision/recall/F1 tables contain only the three actual classes. Predictions return uncalibrated softmax scores. "
         "The page explicitly reports Scissors failure and prior test exposure. This is an experimental academic demo with no verified real-photo reliability. "
         "Sample images are illustrative dataset inputs, not independent performance evidence. Upload limit is 8 MB.\n")
    text("requirements.txt", "# Local training and demo; Colab normally includes training packages.\ntorch\ntorchvision\nnumpy\nPillow\nscikit-learn\nmatplotlib\nFlask\n# Notebook execution and report generation tools.\nnbformat\nnbclient\nipykernel\nreportlab\npypdf\nPyMuPDF\n")

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallBody", parent=styles["BodyText"], fontSize=9, leading=12, spaceAfter=7))
    styles.add(ParagraphStyle(name="CaptionSmall", parent=styles["BodyText"], fontSize=8, leading=10, textColor=colors.HexColor("#475569")))
    body = styles["SmallBody"]
    def paragraph(value, style=body):
        return Paragraph(escape(value), style)
    def heading(value):
        return Paragraph(escape(value), styles["Heading2"])
    def table(data, widths=None):
        cells = [[paragraph(str(c), styles["CaptionSmall"]) for c in row] for row in data]
        result = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=1)
        result.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce9f2")),
                                   ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        return result
    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(42, 25, "Computer Vision 0135326 | Rock-Paper-Scissors | verified local CPU run")
        canvas.drawRightString(A4[0] - 42, 25, str(doc.page))
    def pdf(path, story):
        SimpleDocTemplate(str(ROOT / path), pagesize=A4, rightMargin=42, leftMargin=42,
                          topMargin=35, bottomMargin=42).build(story, onFirstPage=footer, onLaterPages=footer)
    progress = [paragraph("Phase 2 - Design and Implementation", styles["Title"]),
                paragraph("Rock-Paper-Scissors Image Classification | Track A | PyTorch CNN from scratch"),
                heading("Dataset and integrity"), paragraph("600 labelled CGI images, 200/class. Balanced train/validation/test = 420/90/90 (140/30/30 per class). Seed 42. Filename sequences are isolated; official-test sequence names excluded from train/validation. No exact file, decoded RGB, or resized-pixel duplicates. Source labels inherited; subject independence unverified."),
                paragraph(data_note), heading("Preprocessing and baseline"),
                paragraph("RGB conversion, 64x64 resize and normalization to [0,1]. Two Conv-ReLU-MaxPool blocks (3->16->32), flatten, Linear(8192,32), ReLU, Linear(32,3). CrossEntropyLoss; batch size 32. Compare SGD (lr=0.01, momentum=0.9) and Adam (lr=0.001), up to 30 epochs; early stop after 8 unimproved epochs, minimum 10. Save best validation macro F1, with minimum recall/accuracy/loss tie-breaks."),
                table([["Baseline", "Val accuracy", "Macro F1", "Best/run epochs"]] +
                      [[r["config"]["name"], percentage(r["validation"]["accuracy"]), f"{r['validation']['macro_f1']:.4f}", f"{r['best_epoch']}/{r['epochs_executed']}"] for r in records if "baseline" in r["config"]["name"]], [165, 95, 90, 145]),
                heading("Verified progress and remaining work"),
                paragraph(f"Selected {baseline['config']['name']}: {percentage(baseline['validation']['accuracy'])} validation accuracy vs 33.33% chance. Scissors recall is zero; baseline reliability remains inadequate. Loss curves, validation confusion matrix, per-class results, saved checkpoint and executed notebook are included. No test predictions or test-driven selection in Phase 2. Test pixels used only for integrity checks."),
                paragraph("Executed on local CPU; Colab runtime verification remains pending. Phase 3 improvements and final test are documented separately. Current creator licence reconfirmation and the live/recorded demo remain pending."),
                paragraph("Artifacts: notebooks/RPS_Phase2_Colab.ipynb; notebooks/results/; dataset/split_manifest.csv; dataset/audit.json; dataset/README.md.")]
    pdf("docs/Phase2_Progress_Report.pdf", progress)
    exp_rows = [["Model", "Val acc", "Macro F1", "Best/run", "Recall P/R/S"]]
    for r in records:
        exp_rows.append([r["config"]["name"], percentage(r["validation"]["accuracy"]), f"{r['validation']['macro_f1']:.4f}",
                         f"{r['best_epoch']}/{r['epochs_executed']}", "/".join(str(round(r["validation"]["report"][c]["recall"]*100)) for c in ["paper", "rock", "scissors"])])
    report = [paragraph("Rock-Paper-Scissors Image Classification", styles["Title"]),
              paragraph("Final Report | Computer Vision 0135326 | Track A", styles["Heading2"]),
              heading("1. Problem, approved scope and outcome"),
              paragraph("Classify one hand image as paper, rock or scissors with a simple CNN trained from scratch. The approved Phase 1 scope is unchanged: 600 labelled images, 420/90/90 split, 64x64 RGB, PyTorch, Google Colab-compatible notebooks and seed 42. No transfer learning or pretrained models were introduced."),
              paragraph(f"Five fixed experiments were executed locally on CPU. Phase 2 selected Adam; Phase 3 selected {lock['model']} using validation macro F1. Validation accuracy increased on the same revised split from {percentage(baseline['validation']['accuracy'])} to {percentage(lock['validation']['accuracy'])}. Final test accuracy is {percentage(test['accuracy'])}, macro F1 {test['report']['macro avg']['f1-score']:.4f}. The 85% target and reliable performance for every class were not achieved."),
              heading("2. Requirements and deliverable status"),
              paragraph("The instructor requires source and split justification; classical preprocessing; model architecture and training loop; loss curves; accuracy, per-class precision/recall and confusion matrix; unseen-data evaluation, error analysis, a 4-6 page final PDF and a 3-5 minute demo. This five-page report accompanies executed local notebooks, checkpoints, split manifest, figures, prediction CSVs and a working local upload demo. A presentation script is provided; no recorded/live demo or Colab execution is claimed."),
              heading("Evaluation integrity"), paragraph(limitation),
              paragraph("Old saved Phase 2 checkpoint was rechecked on its old validation files: accuracy 64.44%, Scissors recall 10%; its history peak was 88.89%, but final-epoch weights had been saved. Old Phase 3 records reported validation 86.67% and test 74.44%. Shared sequences made the old validation easier; old and revised results are not directly comparable."),
              PageBreak(),
              heading("3. Data source, labelling and split"), paragraph(data_note),
              paragraph("The official archives contain 2,520 training and 372 test images. The project selects 140/30 training/validation images per class from the official training archive, and 30 test images per class from the official test archive. Folder labels map alphabetically to paper=0, rock=1, scissors=2; code asserts the fixed mapping. Representative training images were visually reviewed; every source label has not been independently relabelled."),
              paragraph("Each filename stem before the final dash identifies a sequence. Official-test sequence names are reserved first, including the overlapping testscissors01/02/03 prefixes. The first shuffled remaining group per class supplies validation; all other eligible groups supply training. Selection is sorted and seeded. The persisted 600-row manifest records source path, label, split, sequence and hashes; regenerated selection must match exactly."),
              paragraph("No shared filename sequences exist across splits and no duplicate files, decoded RGB or resized RGB pixels occur in the selected subset. A cross-split 32x32 RGB nearest-image review found no distances below the fixed MAE flag of 0.005; this heuristic cannot establish complete visual independence. Validation contains only one sequence per class. Different sequences may share CGI assets, people or poses."),
              heading("4. Classical preprocessing"),
              paragraph("All images are opened as RGB, resized to 64x64 using torchvision Resize and converted to float tensors in [0,1]. This preserves the Phase 1 decisions. The demo imports the exact same transform and architecture builder as training. Phase 3 training augmentation only: horizontal flip p=0.5 and small affine rotation +/-10 degrees, translation up to 5%, scale 0.9-1.1 with white fill. Validation/test have no random augmentation."),
              Image(str(ROOT / "notebooks/results/training_examples.png"), width=4.5*inch, height=3.5*inch),
              PageBreak(),
              heading("5. Model and controlled experiment plan"),
              paragraph("Baseline: Conv(3,16,3,padding=1), ReLU, MaxPool(2); Conv(16,32,3,padding=1), ReLU, MaxPool(2); flatten; Linear(8192,32), ReLU, Linear(32,3). Raw logits feed CrossEntropyLoss. SGD uses lr 0.01 and momentum 0.9; Adam uses lr 0.001. Batch size 32, seed reset for every candidate, at most 30 epochs. Early Stopping uses eight epochs without validation-selection improvement, after at least ten epochs."),
              paragraph("Phase 3 reuses the selected Phase 2 optimizer and learning rate. Candidates add (1) training augmentation and Dropout 0.30, (2) BatchNorm after each convolution, and (3) one additional 64-channel Conv-BatchNorm-ReLU-Pool block. The final candidate has feature shape 64x8x8 and the same 32-unit hidden layer. All models are small, from scratch and use the same manifest."),
              table(exp_rows, [145, 65, 65, 65, 155]), Spacer(1, 10),
              paragraph("Checkpoint selection prioritizes validation macro F1, then minimum class recall, accuracy, and lower loss. This rule does not require a minimum recall and selected a model with zero validation Scissors recall; that is an explicit weakness, not a successful balanced classifier. No rule or candidate was changed after test evaluation."),
              Image(str(ROOT / "Phase3/figures/training_validation_curves.png"), width=6.7*inch, height=2.24*inch),
              paragraph("Training/validation cross-entropy and macro F1 are recorded for every executed epoch. The best state is deep-copied and restored, rather than saving the final epoch blindly. A locked checkpoint/manifest hash binds selection to subsequent test metrics. CPU/GPU executions can differ; exact local package versions are recorded in runtime.json."),
              PageBreak(),
              heading("6. Final evaluation and observed failures"),
              paragraph(f"After validation selection was locked, the selected checkpoint was evaluated once on the revised 90-image test subset. Correct predictions: {sum(a==b for a,b in zip(test['truth'],test['prediction']))}/90; accuracy {percentage(test['accuracy'])}; cross-entropy {test['loss']:.6f}; macro F1 {test['report']['macro avg']['f1-score']:.4f}. No new training experiment followed this result."),
              table([["Class", "Precision", "Recall", "F1", "Support"]] +
                    [[c, percentage(test["report"][c]["precision"]), percentage(test["report"][c]["recall"]), f"{test['report'][c]['f1-score']:.4f}", "30"] for c in ["paper", "rock", "scissors"]], [90, 105, 105, 100, 95]),
              Spacer(1, 10), Image(str(ROOT / "Phase3/figures/confusion_matrix.png"), width=3.7*inch, height=2.96*inch),
              paragraph("Rows are actual labels, columns predicted: paper/rock/scissors. Scissors is predicted only once, correctly: 100% precision but 3.33% recall. Twenty-four Scissors images were predicted as paper, and five as rock. High precision in this case is not evidence of reliable recognition."),
              paragraph("The old class mapping and basic train/validation preprocessing were consistent; a universal index mismatch was not found. Scissors performance varies by candidate: augmentation+Dropout reached 70% validation Scissors recall but only 13.33% paper recall. The three-block candidate improved aggregate validation macro F1 while retaining zero Scissors recall. Sequence domain shift and features correlated with CGI appearance are plausible hypotheses, not proven causes."),
              paragraph("Every test prediction is recorded, including path, label, class and softmax confidence. Softmax is uncalibrated and can be confident when wrong. Error_Analysis.md lists all mistakes; the next page shows representative failures."),
              PageBreak(),
              heading("7. Error examples, limitations and next steps"),
              Image(str(ROOT / "Phase3/figures/error_examples.png"), width=6.7*inch, height=4.02*inch),
              paragraph("Observed failures are representative of the saved prediction table; causal explanations remain hypotheses. Fine finger details are compressed at 64x64, named sequences differ in pose/appearance, and plain CGI backgrounds provide weak evidence of robustness to real photographs."),
              paragraph(limitation),
              paragraph("Future work, not executed here: manually review all source labels and sequence semantics; pre-register a model-selection rule with a minimum per-class recall requirement; improve training data diversity within the approved scope; assess multiple grouped validation folds; obtain a genuinely independent final evaluation set before another tuning cycle. Existing test results cannot be made untouched again."),
              heading("Reproduction and demo"),
              paragraph("Run the Phase 2 then Phase 3 notebook cells top to bottom in Colab after uploading the revised files. Local rebuild: python tools/improve_project.py; regenerate reports with tools/build_deliverables.py; verify integrity and demo inference with tools/verify_project.py. Start web/app.py for the upload demo. docs/Demo_Script.md outlines a 3-5 minute presentation. No successful real-photo demo, Colab runtime run, Moodle submission or Git publication is claimed."),
              heading("References"),
              paragraph("Instructor: CV_0135326_Project_Requirements.pdf, supplied course specification. Phase1_Proposal.pdf, approved project decisions (preserved). Moroney, L. (2019), Rock Paper Scissors Dataset. https://www.tensorflow.org/datasets/catalog/rock_paper_scissors ; https://laurencemoroney.com/datasets.html ; https://creativecommons.org/licenses/by/2.0/ . Current creator-page reconfirmation pending; existing attribution retained.")]
    pdf("docs/RPS_Final_Report_Ammar.pdf", report)
    assert len(PdfReader(ROOT / "docs/Phase2_Progress_Report.pdf").pages) == 1
    assert len(PdfReader(ROOT / "docs/RPS_Final_Report_Ammar.pdf").pages) == 5
    # Rebuild the old download link from current artifacts. Source images and private proposal excluded.
    with ZipFile(ROOT / "RPS_Phase3_Complete.zip", "w", ZIP_DEFLATED) as archive:
        for folder in ["Phase3", "notebooks", "web", "tools"]:
            for file in (ROOT / folder).rglob("*"):
                if file.is_file() and "__pycache__" not in file.parts and file.suffix != ".pyc":
                    archive.write(file, file.relative_to(ROOT))
        for file in [ROOT / "README.md", ROOT / "requirements.txt", *list((ROOT / "dataset").glob("*.*")),
                     ROOT / "docs/Phase2_Progress_Report.pdf", ROOT / "docs/RPS_Final_Report_Ammar.pdf",
                     ROOT / "docs/Teaching_Guide_AR.md", ROOT / "docs/Demo_Script.md"]:
            if file.is_file():
                archive.write(file, file.relative_to(ROOT))
    print("Generated data-driven documentation, 1-page progress PDF, 5-page final PDF and current download ZIP")


if __name__ == "__main__":
    main()
