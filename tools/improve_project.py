"""Build self-contained teaching notebooks and execute the fixed experiment plan."""
from pathlib import Path
import json
import shutil
import sys

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def preserve_originals():
    backup = ROOT / "tmp" / "before_improvement"
    if backup.exists():
        return
    backup.mkdir(parents=True)
    for name in ["notebooks", "Phase3", "docs", "RPS_Phase3_Complete.zip"]:
        source = ROOT / name
        if source.is_dir():
            shutil.copytree(source, backup / name)
        elif source.exists():
            shutil.copy2(source, backup / name)
    old_history = json.loads((ROOT / "notebooks/results/training_history.json").read_text())
    from tools.rps_pipeline import build_model, evaluate, seed_everything
    import torch
    from torchvision.datasets import ImageFolder
    from torchvision import transforms
    from torch.utils.data import DataLoader
    seed_everything()
    model = build_model()
    model.load_state_dict(torch.load(ROOT / "notebooks/results/rps_baseline.pt", map_location="cpu", weights_only=True)["model_state_dict"])
    dataset = ImageFolder(ROOT / "phase3_runtime_data/rps_subset/validation",
                          transform=transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()]))
    old_metrics = evaluate(model, DataLoader(dataset, batch_size=32))
    groups = {}
    for split in ["train", "validation", "test"]:
        groups[split] = {p.stem.rsplit("-", 1)[0] for p in (ROOT / "phase3_runtime_data/rps_subset" / split).rglob("*.png")}
    evidence = {"phase2_saved_checkpoint_validation": old_metrics,
                "phase2_history_best_validation_accuracy": max(old_history["history"]["validation_accuracy"]),
                "phase3_reported_validation_accuracy": 78 / 90,
                "phase3_reported_test_accuracy": 67 / 90,
                "old_train_validation_sequence_overlap": sorted(groups["train"] & groups["validation"]),
                "old_train_test_sequence_overlap": sorted(groups["train"] & groups["test"]),
                "note": "Old Phase 2 saved weights re-evaluated on existing old validation files. Phase 3 figures are historical saved results; test not re-run. Different revised split makes before/after non-controlled."}
    (ROOT / "dataset/legacy_metrics.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


EXPLANATIONS = {
    "Setup": "هون منثبت seed=42 وclass mapping: paper=0, rock=1, scissors=2. Resize بخلي الصورة 64x64 وToTensor بحوّلها لـRGB tensor ضمن [0,1]. المخرجات بتعتمد على CPU/GPU؛ الأرقام المحفوظة بالنسخة الحالية انحسبت محليًا، مش داخل Colab.",
    "Dataset source, sequence grouping and integrity": "منستخدم المصدر الرسمي نفسه. الاسم قبل آخر dash هو sequence؛ بنحجز sequence كاملة لقسم واحد. منستبعد أي training sequence اسمها موجود بأرشيف test، وبناخذ 140/30/30 لكل class. SHA-256 للملف والـpixels بفحص التطابق؛ هاد مش إثبات إن كل الصور المختلفة بصريًا مستقلة. labels من folder المصدر وبدها مراجعة بشرية بالـcontact sheet. السؤال المتوقع: ليش random split لحاله مش كافي؟ لأنه frames متقاربة ممكن تتوزع بين الأقسام.",
    "Load and inspect only train and validation during Phase 2": "Dataset بيفتح الصور RGB وبراجع hash قبل الاستخدام. num_workers=0 بسيط ومتوافق مع Windows وColab. augmentation بتشتغل على training فقط وبتحافظ على gesture: flip واحتمال rotation لحد 10 درجات، translation 5% وscale 0.9–1.1. fill=1 أبيض. Validation ثابتة وما إلها augmentation. الـcontact sheet من training فقط.",
    "Simple CNN from scratch": "Conv2d بتتعلم features مع padding=1؛ ReLU بتضيف nonlinearity؛ MaxPool2d(2) بنصّف العرض والطول. بعد blockين: 32x16x16؛ مع الثالث: 64x8x8. Linear(…,32) ثم 3 logits. ما منحط softmax قبل CrossEntropyLoss. BatchNorm اختياري وDropout=0.3 بشتغلوا حسب train/eval mode. ما في pretrained weights.",
    "Metrics, training loop and validation-only checkpoint selection": "train() بفعل Dropout وBatchNorm؛ zero_grad ثم forward ثم loss ثم backward ثم optimizer.step. eval() وinference_mode بوقفوا gradient والـtraining behavior. Loss المتوسط موزون بعدد الصور. selection_key بيختار validation macro-F1 أولًا حتى ما نهمل class؛ ties حسب أقل recall ثم accuracy ثم loss. deepcopy بحفظ أحسن weights بدل آخر epoch. Early Stopping بعد 8 epochs بدون تحسن، وبعد أول 10 epochs، والحد 30. SGD lr=0.01 momentum=0.9 مقابل Adam lr=0.001، batch=32. هاي settings ثابتة قبل التنفيذ، مش نتائج متوقعة.",
    "Figures and validation experiment summaries": "الرسم بعرض validation macro-F1 لكل تجربة وloss train/validation للنموذج المختار. الخط المتقطع عند best epoch. Chance accuracy=1/3 للداتا balanced؛ التفوق عليها لحاله مش إثبات generalization. Confusion matrix: rows actual وcolumns predicted. Precision=TP/(TP+FP)، Recall=TP/(TP+FN)، F1 المتوسط التوافقي. zero_division=0 بيظهر failure بدل إخفائه.",
    "Phase 3 candidates and locked validation selection (no test access)": "بنقارن baseline مع ثلاث تجارب محددة: augmentation+Dropout، ثم BatchNorm، ثم Conv block ثالث صغير. نفس manifest ونفس seed لكل تجربة. ممكن baseline يضل الأفضل. selection_lock بحفظ hash للـcheckpoint والـmanifest قبل test؛ test مش جزء من اختيار النموذج. النتائج القديمة للـtest كانت معروفة، فهالنسخة مش اختبار مستقل تمامًا.",
    "Final test evaluation after the model and split are locked": "هون فقط منحمّل test وبنقيّم selected checkpoint. Accuracy وprecision وrecall وF1 والـconfusion matrix محفوظين من نفس predictions. ممنوع نرجع نعدّل بناءً على هالنتيجة. Softmax confidence مش calibrated probability. Error analysis بيفرّق بين الملاحظات وأسباب محتملة؛ real photos بدها تقييم جديد مستقل.",
}


def make_notebook(phase):
    source = (ROOT / "tools/rps_pipeline.py").read_text(encoding="utf-8")
    sections = source.split("# SECTION: ")[1:]
    notebook = nbf.v4.new_notebook()
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "colab": {"provenance": []}}
    notebook.cells = [nbf.v4.new_markdown_cell(
        f"# Phase {phase}: Rock-Paper-Scissors CNN from scratch\n\n"
        "Computer Vision 0135326. Fixed 600 images / 420 train / 90 validation / 90 test. "
        "64x64 RGB, PyTorch, seed 42.\n\n"
        "شغّل الخلايا من فوق لتحت. كل section تحتها شرح وcode. النتائج المحفوظة تنفيذ محلي CPU؛ "
        "الكود جاهز لـColab لكن ما تم ادعاء تشغيله هناك. أول خلية بتلاقي repo أو بتنزل نفس المشروع. "
        "Phase 1 محفوظة بدون تغيير. Source/licence: Laurence Moroney (2019), previously documented CC BY 2.0; "
        "current creator page could not be retrieved during this revision. "
        "https://www.tensorflow.org/datasets/catalog/rock_paper_scissors\n\n"
        "تنبيه أكاديمي: في test results سابقة؛ ما منسمي test هون completely untouched. "
        "التقسيم الجديد منع filename-sequence overlap، بس مش ضمان subject independence.")]
    notebook.cells.append(nbf.v4.new_code_cell(
        "from pathlib import Path\nimport os\nimport subprocess\n"
        "project = Path.cwd()\n"
        "if not (project / 'AGENTS.md').exists():\n"
        "    if (project.parent / 'AGENTS.md').exists():\n"
        "        project = project.parent\n"
        "    else:\n"
        "        project = Path('/content/Rock-Paper-Scissor-Image-Classification')\n"
        "        if not project.exists():\n"
        "            subprocess.run(['git', 'clone', 'https://github.com/loplop05/Rock-Paper-Scissor-Image-Classification.git', str(project)], check=True)\n"
        "os.chdir(project)\nprint('Project:', project)\n"
        "# These revised files must be uploaded to Colab until the revision is published.\n"
        "# Colab includes torch, torchvision, sklearn, matplotlib, numpy and Pillow.\n"))
    for section in sections:
        title, code = section.split("\n", 1)
        if phase == 2 and title.startswith(("Phase 3", "Final test")):
            continue
        notebook.cells.extend([nbf.v4.new_markdown_cell(f"## {title}\n\n{EXPLANATIONS[title]}"),
                               nbf.v4.new_code_cell(code.strip())])
    if phase == 2:
        notebook.cells.append(nbf.v4.new_code_cell("selected_phase2 = run_phase2()\nprint('Chance = 33.33%; selected validation accuracy =', selected_phase2['validation']['accuracy'])"))
        directory = "notebooks/results"
        figures = ["training_examples.png", "training_validation_curves.png", "validation_confusion_matrix.png", "validation_comparison.png"]
    else:
        notebook.cells.append(nbf.v4.new_markdown_cell("## Reuse Phase 2, then compare Phase 3\n\nارفع dataset/split_manifest.csv وnotebooks/results/selection.json وexperiments من Phase 2. إذا مش موجودين، الخلية بتعيد Phase 2 أولًا بنفس الخطة. ما بتستخدم test."))
        notebook.cells.append(nbf.v4.new_code_cell("if not (PHASE2 / 'selection.json').exists():\n    run_phase2()\nelse:\n    prepare_data()\nlock = run_phase3_selection()"))
        notebook.cells.append(nbf.v4.new_markdown_cell("## Final evaluation\n\nكل tuning خلص وselection_lock محفوظ. شغّل test evaluation مرة بعد الاختيار. إعادة التشغيل لإعادة الإنتاج فقط؛ لا تغيّر configuration بعد مشاهدة test."))
        notebook.cells.append(nbf.v4.new_code_cell("final_metrics = final_test()"))
        directory = "Phase3/figures"
        figures = ["training_validation_curves.png", "validation_comparison.png", "confusion_matrix.png", "error_examples.png"]
    notebook.cells.append(nbf.v4.new_code_cell(
        "from IPython.display import display, Image as DisplayImage\n"
        f"for name in {figures!r}:\n"
        f"    figure = ROOT / '{directory}' / name\n"
        "    if figure.exists():\n        display(DisplayImage(filename=str(figure)))"))
    if phase == 3:
        notebook.cells.extend([nbf.v4.new_markdown_cell("## Demo on new input\n\nشغّل upload بالـColab على صورة إيد جديدة. هاي demo فقط مش test metric. Softmax مش calibrated، وصور حقيقية وخلفيات مختلفة ممكن تفشل."),
            nbf.v4.new_code_cell(
                "def predict_new_image(path):\n"
                "    checkpoint = torch.load(PHASE3 / 'RPS_Final_Model.pt', map_location='cpu', weights_only=True)\n"
                "    model = build_model(checkpoint['dropout_rate'], checkpoint['batch_norm'], checkpoint['extra_block'])\n"
                "    model.load_state_dict(checkpoint['model_state_dict'])\n    model.eval()\n"
                "    with Image.open(path) as image:\n        tensor = PREPROCESS(image.convert('RGB')).unsqueeze(0)\n"
                "    with torch.inference_mode():\n        probabilities = model(tensor).softmax(1)[0]\n"
                "    return {label: float(p) for label, p in zip(CLASSES, probabilities)}\n"
                "# In Colab, uncomment these three lines when you are ready to upload:\n"
                "# from google.colab import files\n# for name in files.upload():\n#     print(name, predict_new_image(name))")])
    return notebook


def run():
    preserve_originals()
    for phase, path in [(2, ROOT / "notebooks/RPS_Phase2_Colab.ipynb"),
                        (3, ROOT / "Phase3/RPS_Phase3_Final_Colab.ipynb")]:
        if "--phase3-only" in sys.argv and phase != 3:
            continue
        notebook = make_notebook(phase)
        nbf.write(notebook, path)
        try:
            NotebookClient(notebook, timeout=3600, kernel_name="python3",
                           resources={"metadata": {"path": str(ROOT)}}).execute()
        finally:
            nbf.write(notebook, path)  # Keep actual outputs, including any failure.
        print(f"Executed Phase {phase}: {path}", flush=True)


if __name__ == "__main__":
    run()
