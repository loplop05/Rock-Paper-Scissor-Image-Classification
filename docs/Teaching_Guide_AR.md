# شرح الخلايا والقرارات

للتشغيل على Colab: ارفع ملفات النسخة المعدلة، افتح Phase 2 وشغّل الخلايا بالترتيب، بعدين Phase 3. احتفظ بالـmanifest وresults بين الـnotebooks. ما في test inference بـPhase 2. الكود الأساسي موجود بـtools/rps_pipeline.py ومضمّن كاملًا داخل الـnotebooks عشان يشتغلوا بدون import من ملف خارجي.

## Setup

هون منثبت seed=42 وclass mapping: paper=0, rock=1, scissors=2. Resize بخلي الصورة 64x64 وToTensor بحوّلها لـRGB tensor ضمن [0,1]. المخرجات بتعتمد على CPU/GPU؛ الأرقام المحفوظة بالنسخة الحالية انحسبت محليًا، مش داخل Colab.

## Dataset source, sequence grouping and integrity

منستخدم المصدر الرسمي نفسه. الاسم قبل آخر dash هو sequence؛ بنحجز sequence كاملة لقسم واحد. منستبعد أي training sequence اسمها موجود بأرشيف test، وبناخذ 140/30/30 لكل class. SHA-256 للملف والـpixels بفحص التطابق؛ هاد مش إثبات إن كل الصور المختلفة بصريًا مستقلة. labels من folder المصدر وبدها مراجعة بشرية بالـcontact sheet. السؤال المتوقع: ليش random split لحاله مش كافي؟ لأنه frames متقاربة ممكن تتوزع بين الأقسام.

## Load and inspect only train and validation during Phase 2

Dataset بيفتح الصور RGB وبراجع hash قبل الاستخدام. num_workers=0 بسيط ومتوافق مع Windows وColab. augmentation بتشتغل على training فقط وبتحافظ على gesture: flip واحتمال rotation لحد 10 درجات، translation 5% وscale 0.9–1.1. fill=1 أبيض. Validation ثابتة وما إلها augmentation. الـcontact sheet من training فقط.

## Simple CNN from scratch

Conv2d بتتعلم features مع padding=1؛ ReLU بتضيف nonlinearity؛ MaxPool2d(2) بنصّف العرض والطول. بعد blockين: 32x16x16؛ مع الثالث: 64x8x8. Linear(…,32) ثم 3 logits. ما منحط softmax قبل CrossEntropyLoss. BatchNorm اختياري وDropout=0.3 بشتغلوا حسب train/eval mode. ما في pretrained weights.

## Metrics, training loop and validation-only checkpoint selection

train() بفعل Dropout وBatchNorm؛ zero_grad ثم forward ثم loss ثم backward ثم optimizer.step. eval() وinference_mode بوقفوا gradient والـtraining behavior. Loss المتوسط موزون بعدد الصور. selection_key بيختار validation macro-F1 أولًا حتى ما نهمل class؛ ties حسب أقل recall ثم accuracy ثم loss. deepcopy بحفظ أحسن weights بدل آخر epoch. Early Stopping بعد 8 epochs بدون تحسن، وبعد أول 10 epochs، والحد 30. SGD lr=0.01 momentum=0.9 مقابل Adam lr=0.001، batch=32. هاي settings ثابتة قبل التنفيذ، مش نتائج متوقعة.

## Figures and validation experiment summaries

الرسم بعرض validation macro-F1 لكل تجربة وloss train/validation للنموذج المختار. الخط المتقطع عند best epoch. Chance accuracy=1/3 للداتا balanced؛ التفوق عليها لحاله مش إثبات generalization. Confusion matrix: rows actual وcolumns predicted. Precision=TP/(TP+FP)، Recall=TP/(TP+FN)، F1 المتوسط التوافقي. zero_division=0 بيظهر failure بدل إخفائه.

## Phase 3 candidates and locked validation selection (no test access)

بنقارن baseline مع ثلاث تجارب محددة: augmentation+Dropout، ثم BatchNorm، ثم Conv block ثالث صغير. نفس manifest ونفس seed لكل تجربة. ممكن baseline يضل الأفضل. selection_lock بحفظ hash للـcheckpoint والـmanifest قبل test؛ test مش جزء من اختيار النموذج. النتائج القديمة للـtest كانت معروفة، فهالنسخة مش اختبار مستقل تمامًا.

## Final test evaluation after the model and split are locked

هون فقط منحمّل test وبنقيّم selected checkpoint. Accuracy وprecision وrecall وF1 والـconfusion matrix محفوظين من نفس predictions. ممنوع نرجع نعدّل بناءً على هالنتيجة. Softmax confidence مش calibrated probability. Error analysis بيفرّق بين الملاحظات وأسباب محتملة؛ real photos بدها تقييم جديد مستقل.

## أسئلة متوقعة

- ليش Scissors precision عالية وrecall ضعيفة؟ النموذج توقع Scissors مرة وحدة وصح، بس ضيّع 29 صورة؛ precision لحالها مضللة.
- ليش accuracy الجديدة أقل من القديمة؟ التقسيم القديم خلط sequences؛ المقارنة القديمة/الجديدة مش controlled.
- ليش macro F1 اختار نموذج عنده صفر recall؟ الاختيار ما فرض minimum recall؛ هاد قيد بالقاعدة وموثّق. ما غيّرناها بعد test.
- ليش ما زوّدت التجارب بعد test؟ عشان ما نختار إعدادات بناءً على test؛ أي دراسة لاحقة بدها validation plan ثابت وتقييم مستقل جديد.
- شو الخطوة العلمية الجاية؟ نراجع كل labels ونوع الاختلاف بين sequences، ونجمع evaluation مستقل لصور حقيقية بعد تثبيت خطة جديدة. هاي توصيات مش تجارب منفذة.
- هل شغّلنا Colab؟ لا؛ saved outputs من CPU محلي، وتشغيل Colab لسه لازم يتأكد.
