"""
Safe-Dose 5.0 "Prescription Shield" - Full-Order Multi-Drug Clinical Safety Engine.

Pure Python (no new dependencies). Reuses the already-wired V5.0 `SafeDoseMLEngine`
bilingual LASA scorer (`predict_pair` -> calibrated probability + 3-group TreeSHAP).

Layers
  1. Intra-Order LASA Matrix  - every unique drug pair scored by V5.0 (flag >= 0.65)
  2. Renal / Pediatric / Pregnancy guard - Cockcroft-Gault CrCl, CKD stage, 20 renally
     cleared drugs, pediatric weight-based check, pregnancy teratogens
  3. Critical DDI, Duplicate Therapy & Never-Event guard - 30 DDI rules, 12 duplicate
     classes, Methotrexate-daily never-event, WHO / ISMP error-prone abbreviations

Zero-PII: only anonymized biometrics (age_years, weight_kg, serum_creatinine_mg_dl, sex,
pregnant) and medication lines are accepted. Nothing is stored, logged or echoed back.
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

LASA_THRESHOLD = 0.65
MIN_MEDS, MAX_MEDS = 2, 15
ENGINE_VERSION = "prescription-shield-5.0"

ALLOWED_MED_KEYS = {"name", "dose", "frequency", "route"}
ALLOWED_CTX_KEYS = {"age_years", "weight_kg", "serum_creatinine_mg_dl", "sex", "pregnant"}

SEV_RANK = {"CRITICAL": 0, "HIGH": 1, "MODERATE": 2, "LOW": 3}
SEV_WEIGHT = {"CRITICAL": 40, "HIGH": 20, "MODERATE": 10, "LOW": 3}

# --------------------------------------------------------------------------- drug classes
NSAIDS = frozenset(
    "ibuprofen naproxen diclofenac ketorolac indomethacin celecoxib meloxicam etoricoxib "
    "piroxicam ketoprofen mefenamic".split()
)
STATINS = frozenset(
    "atorvastatin rosuvastatin simvastatin pravastatin lovastatin fluvastatin pitavastatin".split()
)
ACEI = frozenset("lisinopril enalapril ramipril captopril perindopril quinapril benazepril".split())
ARB = frozenset("losartan valsartan candesartan irbesartan telmisartan olmesartan".split())
ACEI_ARB = ACEI | ARB
BETA_BLOCKERS = frozenset(
    "metoprolol atenolol bisoprolol carvedilol propranolol nebivolol labetalol".split()
)
PPIS = frozenset("omeprazole esomeprazole pantoprazole lansoprazole rabeprazole".split())
SSRIS = frozenset("sertraline fluoxetine paroxetine citalopram escitalopram fluvoxamine".split())
ANTICOAGULANTS = frozenset(
    "warfarin heparin enoxaparin dalteparin rivaroxaban apixaban dabigatran edoxaban fondaparinux".split()
)
DOACS = frozenset("rivaroxaban apixaban dabigatran edoxaban".split())
SULFONYLUREAS = frozenset("glibenclamide glyburide gliclazide glimepiride glipizide".split())
BENZOS = frozenset("diazepam lorazepam alprazolam midazolam clonazepam bromazepam".split())
OPIOIDS = frozenset(
    "morphine fentanyl oxycodone tramadol codeine hydromorphone methadone pethidine "
    "meperidine buprenorphine".split()
)
LOOP_DIURETICS = frozenset("furosemide bumetanide torsemide".split())
MACROLIDES = frozenset("azithromycin clarithromycin erythromycin".split())
SEROTONERGIC = SSRIS | {"venlafaxine", "duloxetine", "tramadol", "trazodone"}
NSAID_ASA = NSAIDS | {"aspirin"}
QT_FQ = frozenset({"levofloxacin", "moxifloxacin", "ciprofloxacin"})

DUPLICATE_CLASSES: List[Tuple[str, str, str, frozenset, str]] = [
    ("NSAIDs", "مضادات الالتهاب غير الستيرويدية", "NSAIDs", NSAIDS, "HIGH"),
    ("Statins", "الستاتينات", "Statins", STATINS, "MODERATE"),
    ("ACEi / ARB", "مثبطات ACE / حاصرات ARB", "ACEi/ARB", ACEI_ARB, "HIGH"),
    ("Beta-Blockers", "حاصرات بيتا", "BB", BETA_BLOCKERS, "MODERATE"),
    ("PPIs", "مثبطات مضخة البروتون", "PPI", PPIS, "MODERATE"),
    ("SSRIs", "مثبطات استرجاع السيروتونين", "SSRI", SSRIS, "HIGH"),
    ("Anticoagulants", "مضادات التخثر", "AC", ANTICOAGULANTS, "HIGH"),
    ("Sulfonylureas", "السلفونيل يوريا", "SU", SULFONYLUREAS, "HIGH"),
    ("Benzodiazepines", "البنزوديازيبينات", "BZD", BENZOS, "HIGH"),
    ("Opioids", "المواد الأفيونية", "OPI", OPIOIDS, "HIGH"),
    ("Loop Diuretics", "مدرات العروة", "LOOP", LOOP_DIURETICS, "MODERATE"),
    ("Macrolides", "الماكروليدات", "MAC", MACROLIDES, "MODERATE"),
]

_EXTRA_GENERICS = set(
    "metformin vancomycin gentamicin amikacin digoxin gabapentin pregabalin meropenem piperacillin "
    "ciprofloxacin levofloxacin allopurinol lithium colchicine spironolactone methotrexate isotretinoin "
    "valproate amiodarone fluconazole kcl clopidogrel sildenafil tadalafil nitroglycerin isosorbide "
    "linezolid verapamil diltiazem tizanidine hydrochlorothiazide cotrimoxazole azathioprine theophylline "
    "carbamazepine ketoconazole metronidazole".split()
)
_UNIVERSE = set().union(
    NSAID_ASA, STATINS, ACEI_ARB, BETA_BLOCKERS, PPIS, SSRIS, ANTICOAGULANTS, SULFONYLUREAS,
    BENZOS, OPIOIDS, LOOP_DIURETICS, MACROLIDES, SEROTONERGIC, QT_FQ, _EXTRA_GENERICS,
)

_BRAND_ALIASES: Dict[str, str] = {
    "coumadin": "warfarin", "marevan": "warfarin", "lovenox": "enoxaparin", "clexane": "enoxaparin",
    "glucophage": "metformin", "brufen": "ibuprofen", "advil": "ibuprofen", "motrin": "ibuprofen",
    "voltaren": "diclofenac", "lipitor": "atorvastatin", "crestor": "rosuvastatin", "zocor": "simvastatin",
    "plavix": "clopidogrel", "prilosec": "omeprazole", "nexium": "esomeprazole", "viagra": "sildenafil",
    "lasix": "furosemide", "aldactone": "spironolactone", "lanoxin": "digoxin", "zyvox": "linezolid",
    "cipro": "ciprofloxacin", "septrin": "cotrimoxazole", "bactrim": "cotrimoxazole",
    "tmp-smx": "cotrimoxazole", "sulfamethoxazole": "cotrimoxazole", "trimethoprim": "cotrimoxazole",
    "co-trimoxazole": "cotrimoxazole", "glyceryl trinitrate": "nitroglycerin", "gtn": "nitroglycerin",
    "valproic acid": "valproate", "depakine": "valproate", "epilim": "valproate", "accutane": "isotretinoin",
    "mtx": "methotrexate", "asa": "aspirin", "acetylsalicylic acid": "aspirin", "klacid": "clarithromycin",
    "cordarone": "amiodarone", "diflucan": "fluconazole", "tazocin": "piperacillin",
    "pip-tazo": "piperacillin", "xarelto": "rivaroxaban", "eliquis": "apixaban", "pradaxa": "dabigatran",
    "neurontin": "gabapentin", "lyrica": "pregabalin", "potassium chloride": "kcl", "k-cl": "kcl",
    "hctz": "hydrochlorothiazide", "mefenamic acid": "mefenamic", "zovirax": "acyclovir",
    "وارفارين": "warfarin", "ميثوتريكسات": "methotrexate", "ايبوبروفين": "ibuprofen",
    "إيبوبروفين": "ibuprofen", "ميتفورمين": "metformin", "اينوكسابارين": "enoxaparin",
    "إينوكسابارين": "enoxaparin", "اتورفاستاتين": "atorvastatin", "أتورفاستاتين": "atorvastatin",
    "روسوفاستاتين": "rosuvastatin", "اسبرين": "aspirin", "أسبرين": "aspirin", "اوميبرازول": "omeprazole",
    "أوميبرازول": "omeprazole", "كلوبيدوجريل": "clopidogrel", "فانكومايسين": "vancomycin",
    "جنتامايسين": "gentamicin", "ديجوكسين": "digoxin", "اميودارون": "amiodarone", "أميودارون": "amiodarone",
}
_ALIASES: Dict[str, str] = {g: g for g in _UNIVERSE}
_ALIASES.update(_BRAND_ALIASES)
_ALIAS_RES = [
    (re.compile(r"(?<![a-z\u0600-\u06FF])" + re.escape(a) + r"(?![a-z\u0600-\u06FF])"), c)
    for a, c in _ALIASES.items()
]

_FORM_WORDS = re.compile(
    r"\b(tablets?|tabs?|capsules?|caps?|injection|inj|iv|im|sc|po|oral|syrup|solution|infusion|"
    r"cream|ointment|vial|ampoule|sr|xr|er|mr|cr)\b|\d+(\.\d+)?\s*(mg|mcg|g|ml|iu|units?|%|u)\b|[\d.]+",
    re.IGNORECASE,
)


def _generics(name: str) -> frozenset:
    text = str(name or "").lower()
    return frozenset(c for rx, c in _ALIAS_RES if rx.search(text))


def _clean_name(name: str) -> str:
    cleaned = _FORM_WORDS.sub(" ", str(name or ""))
    return re.sub(r"\s+", " ", cleaned).strip(" -/,()") or str(name or "").strip()


# --------------------------------------------------------------------------- renal table
# generic -> (avoid_if_crcl_below | None, adjust_if_crcl_below, action_en, action_ar)
RENAL_DRUGS: Dict[str, Tuple[Optional[float], float, str, str]] = {
    "metformin": (30, 45, "Contraindicated at CrCl < 30 (lactic acidosis); reassess/reduce dose at 30-45.",
                  "ممنوع عند تصفية الكرياتينين < 30 (خطر الحماض اللبني)؛ أعد التقييم وخفّض الجرعة عند 30-45."),
    "enoxaparin": (None, 30, "CrCl < 30: reduce to 1 mg/kg once daily (treatment) or 30 mg daily (prophylaxis); monitor anti-Xa.",
                   "تصفية < 30: خفّض إلى 1 ملغ/كغ مرة يومياً (علاج) أو 30 ملغ يومياً (وقاية) مع مراقبة anti-Xa."),
    "vancomycin": (None, 50, "Use AUC/trough-guided dosing and extend the interval; monitor renal function.",
                   "اعتمد الجرعات الموجّهة بمستوى الدواء ومدّد الفاصل الزمني وراقب وظائف الكلى."),
    "gentamicin": (None, 60, "Extended-interval dosing with levels; avoid with other nephrotoxins.",
                   "جرعات بفاصل ممتد مع قياس المستوى وتجنّب السموم الكلوية الأخرى."),
    "amikacin": (None, 60, "Extend interval, monitor levels and creatinine; consider alternative.",
                 "مدّد الفاصل وراقب المستوى والكرياتينين وفكّر ببديل."),
    "digoxin": (None, 50, "Reduce dose 25-50%; check digoxin level and potassium.",
                "خفّض الجرعة 25-50% وافحص مستوى الديجوكسين والبوتاسيوم."),
    "gabapentin": (None, 60, "Reduce dose per CrCl band (max 200-700 mg/day if CrCl < 30).",
                   "خفّض الجرعة حسب مستوى التصفية (الحد الأقصى 200-700 ملغ/يوم إذا < 30)."),
    "pregabalin": (None, 60, "Reduce total daily dose per CrCl band.", "خفّض الجرعة اليومية حسب مستوى التصفية."),
    "meropenem": (None, 51, "Reduce dose or extend interval (q12h at CrCl 26-50; half dose q12h at 10-25).",
                  "خفّض الجرعة أو مدّد الفاصل (كل 12 ساعة عند 26-50)."),
    "piperacillin": (None, 40, "Reduce dose/extend interval (e.g. 2.25 g q6-8h at CrCl < 40).",
                     "خفّض الجرعة أو مدّد الفاصل عند تصفية < 40."),
    "ciprofloxacin": (None, 30, "Halve the dose or extend interval at CrCl < 30.", "خفّض الجرعة للنصف أو مدّد الفاصل عند < 30."),
    "levofloxacin": (None, 50, "Adjust dose/interval (e.g. 750 mg q48h at CrCl 20-49).",
                     "عدّل الجرعة/الفاصل (مثلاً 750 ملغ كل 48 ساعة عند 20-49)."),
    "allopurinol": (None, 60, "Start low (50-100 mg/day) and titrate; risk of hypersensitivity.",
                    "ابدأ بجرعة منخفضة (50-100 ملغ/يوم) وزِد تدريجياً؛ خطر فرط الحساسية."),
    "dabigatran": (30, 50, "Contraindicated at CrCl < 30 (80% renal clearance); use apixaban/warfarin.",
                   "ممنوع عند تصفية < 30 (إطراح كلوي 80%)؛ استخدم أبيكسابان أو وارفارين."),
    "rivaroxaban": (15, 50, "Avoid at CrCl < 15; reduce dose at 15-50 per indication.",
                    "تجنّب عند < 15 وخفّض الجرعة عند 15-50 حسب الاستطباب."),
    "apixaban": (15, 30, "Dose-reduce if 2 of: age >= 80, weight <= 60 kg, SCr >= 1.5; avoid at CrCl < 15.",
                 "خفّض الجرعة عند توفر معيارين: عمر ≥ 80، وزن ≤ 60 كغ، كرياتينين ≥ 1.5؛ وتجنّب عند < 15."),
    "lithium": (30, 60, "Avoid at CrCl < 30; otherwise reduce dose with serum level monitoring (toxicity risk).",
                "تجنّب عند < 30؛ وإلا خفّض الجرعة مع مراقبة المستوى (خطر التسمم)."),
    "colchicine": (30, 50, "Reduce dose and avoid repeat courses; contraindicated with CrCl < 30 if on P-gp/CYP3A4 inhibitors.",
                   "خفّض الجرعة وتجنّب تكرار الدورات؛ ممنوع عند < 30 مع مثبطات P-gp/CYP3A4."),
    "spironolactone": (30, 50, "Hyperkalemia risk: avoid at CrCl < 30; monitor K+ and creatinine.",
                       "خطر فرط البوتاسيوم: تجنّب عند < 30 وراقب البوتاسيوم والكرياتينين."),
    "methotrexate": (30, 60, "Reduce dose at CrCl < 60; contraindicated at < 30 (accumulation, myelosuppression).",
                     "خفّض الجرعة عند < 60؛ ممنوع عند < 30 (تراكم وتثبيط نقي العظم)."),
}

TERATOGEN_GENERICS = {"warfarin", "methotrexate", "isotretinoin", "valproate"} | set(ACEI_ARB)

# --------------------------------------------------------------------------- DDI rules
# (set_a, set_b, severity, title_en, title_ar, action_en, action_ar)
DDI_RULES: List[Tuple[frozenset, frozenset, str, str, str, str, str]] = []


def _ddi(a, b, sev, en, ar, act_en, act_ar):
    DDI_RULES.append((frozenset(a), frozenset(b), sev, en, ar, act_en, act_ar))


_ddi({"warfarin"}, NSAID_ASA, "CRITICAL", "Warfarin + NSAID/Aspirin: major bleeding risk",
     "وارفارين + مضاد التهاب/أسبرين: خطر نزيف شديد",
     "Avoid combination; use paracetamol and monitor INR if unavoidable.",
     "تجنّب المشاركة؛ استخدم الباراسيتامول وراقب INR إن كانت ضرورية.")
_ddi({"warfarin"}, {"amiodarone"}, "CRITICAL", "Warfarin + Amiodarone: INR potentiation",
     "وارفارين + أميودارون: ارتفاع INR", "Reduce warfarin 30-50% and monitor INR weekly.",
     "خفّض الوارفارين 30-50% وراقب INR أسبوعياً.")
_ddi({"warfarin"}, {"fluconazole"}, "CRITICAL", "Warfarin + Fluconazole: CYP2C9 inhibition, bleeding",
     "وارفارين + فلوكونازول: تثبيط CYP2C9 ونزيف", "Reduce warfarin dose and monitor INR within 3-5 days.",
     "خفّض جرعة الوارفارين وراقب INR خلال 3-5 أيام.")
_ddi({"warfarin"}, {"cotrimoxazole", "metronidazole"}, "CRITICAL", "Warfarin + TMP-SMX/Metronidazole: severe INR rise",
     "وارفارين + كوتريموكسازول/ميترونيدازول: ارتفاع INR شديد", "Avoid or reduce warfarin and monitor INR closely.",
     "تجنّب أو خفّض الوارفارين وراقب INR عن كثب.")
_ddi({"methotrexate"}, NSAID_ASA, "CRITICAL", "Methotrexate + NSAID: methotrexate toxicity",
     "ميثوتريكسات + مضاد التهاب: سمّية الميثوتريكسات", "Avoid NSAIDs; monitor CBC, renal function and MTX levels.",
     "تجنّب مضادات الالتهاب وراقب الدم والكلى ومستوى الميثوتريكسات.")
_ddi({"methotrexate"}, {"cotrimoxazole"}, "CRITICAL", "Methotrexate + TMP-SMX: pancytopenia",
     "ميثوتريكسات + كوتريموكسازول: نقص شامل بخلايا الدم", "Contraindicated; choose an alternative antibiotic.",
     "ممنوع؛ اختر مضاداً حيوياً بديلاً.")
_ddi({"kcl"}, {"spironolactone"}, "CRITICAL", "KCl + Spironolactone: life-threatening hyperkalemia",
     "كلوريد البوتاسيوم + سبيرونولاكتون: فرط بوتاسيوم مهدد للحياة", "Hold KCl; check serum K+ and ECG.",
     "أوقف البوتاسيوم وافحص مستوى البوتاسيوم وتخطيط القلب.")
_ddi({"kcl"}, ACEI_ARB, "CRITICAL", "KCl + ACEi/ARB: hyperkalemia", "كلوريد البوتاسيوم + ACEi/ARB: فرط بوتاسيوم",
     "Avoid routine supplementation; monitor K+ within 1 week.", "تجنّب المكمّل الروتيني وراقب البوتاسيوم خلال أسبوع.")
_ddi({"clopidogrel"}, {"omeprazole", "esomeprazole"}, "CRITICAL", "Clopidogrel + Omeprazole: reduced antiplatelet effect",
     "كلوبيدوجريل + أوميبرازول: ضعف التأثير المضاد للصفائح", "Switch to pantoprazole.", "بدّل إلى بانتوبرازول.")
_ddi({"sildenafil", "tadalafil"}, {"nitroglycerin", "isosorbide"}, "CRITICAL",
     "PDE5 inhibitor + Nitrate: profound hypotension", "مثبط PDE5 + نترات: هبوط ضغط شديد",
     "Contraindicated; no nitrate within 24-48 h of PDE5 inhibitor.", "ممنوع؛ لا نترات خلال 24-48 ساعة من مثبط PDE5.")
_ddi({"simvastatin"}, {"clarithromycin"}, "CRITICAL", "Simvastatin + Clarithromycin: rhabdomyolysis",
     "سيمفاستاتين + كلاريثروميسين: انحلال عضلات", "Hold simvastatin during macrolide course or use azithromycin.",
     "أوقف السيمفاستاتين خلال الدورة أو استخدم أزيثروميسين.")
_ddi({"simvastatin"}, {"amiodarone"}, "CRITICAL", "Simvastatin + Amiodarone: myopathy (max 20 mg)",
     "سيمفاستاتين + أميودارون: اعتلال عضلي (الحد 20 ملغ)", "Limit simvastatin to 20 mg/day or switch statin.",
     "حدّ السيمفاستاتين 20 ملغ/يوم أو بدّل الستاتين.")
_ddi({"linezolid"}, SEROTONERGIC, "CRITICAL", "Linezolid + SSRI/serotonergic: serotonin syndrome",
     "لينزوليد + SSRI/سيروتونيني: متلازمة السيروتونين", "Avoid; if essential, stop serotonergic agent and monitor.",
     "تجنّب؛ وإن لزم أوقف الدواء السيروتونيني وراقب المريض.")
_ddi({"digoxin"}, {"amiodarone"}, "CRITICAL", "Digoxin + Amiodarone: digoxin toxicity",
     "ديجوكسين + أميودارون: سمّية الديجوكسين", "Reduce digoxin 50% and monitor level.", "خفّض الديجوكسين 50% وراقب المستوى.")
_ddi({"digoxin"}, {"verapamil"}, "CRITICAL", "Digoxin + Verapamil: toxicity and AV block",
     "ديجوكسين + فيراباميل: سمّية وحصار أذيني بطيني", "Reduce digoxin 25-50%; monitor level and ECG.",
     "خفّض الديجوكسين 25-50% وراقب المستوى وتخطيط القلب.")
_ddi({"ciprofloxacin"}, {"tizanidine"}, "CRITICAL", "Ciprofloxacin + Tizanidine: severe hypotension/sedation",
     "سيبروفلوكساسين + تيزانيدين: هبوط ضغط وتركين شديد", "Contraindicated; use alternative antibiotic.",
     "ممنوع؛ استخدم مضاداً حيوياً بديلاً.")
_ddi({"lithium"}, NSAID_ASA - {"aspirin"}, "CRITICAL", "Lithium + NSAID: lithium toxicity",
     "ليثيوم + مضاد التهاب: سمّية الليثيوم", "Avoid NSAIDs; check lithium level.", "تجنّب مضادات الالتهاب وافحص مستوى الليثيوم.")
_ddi({"lithium"}, {"hydrochlorothiazide"}, "CRITICAL", "Lithium + Thiazide: lithium toxicity",
     "ليثيوم + ثيازيد: سمّية الليثيوم", "Avoid or halve lithium dose; monitor level.", "تجنّب أو خفّض الليثيوم للنصف وراقب المستوى.")
_ddi({"lithium"}, ACEI_ARB, "CRITICAL", "Lithium + ACEi/ARB: lithium toxicity",
     "ليثيوم + ACEi/ARB: سمّية الليثيوم", "Monitor lithium level closely or choose alternative.",
     "راقب مستوى الليثيوم عن كثب أو اختر بديلاً.")
_ddi({"spironolactone"}, ACEI_ARB, "HIGH", "Spironolactone + ACEi/ARB: hyperkalemia",
     "سبيرونولاكتون + ACEi/ARB: فرط بوتاسيوم", "Monitor K+ and creatinine at 1 week and 1 month.",
     "راقب البوتاسيوم والكرياتينين بعد أسبوع وشهر.")
_ddi({"verapamil", "diltiazem"}, BETA_BLOCKERS, "CRITICAL", "Non-DHP CCB + Beta-Blocker: bradycardia / heart block",
     "حاصر قنوات الكالسيوم + حاصر بيتا: بطء قلب/حصار", "Avoid IV combination; monitor HR and ECG.",
     "تجنّب المشاركة الوريدية وراقب النبض وتخطيط القلب.")
_ddi(OPIOIDS, BENZOS, "CRITICAL", "Opioid + Benzodiazepine: respiratory depression",
     "أفيوني + بنزوديازيبين: تثبيط تنفسي", "Avoid or use lowest doses with SpO2/sedation monitoring.",
     "تجنّب أو استخدم أدنى جرعة مع مراقبة التأكسج والتركين.")
_ddi({"tramadol"}, SSRIS, "HIGH", "Tramadol + SSRI: serotonin syndrome & seizures",
     "ترامادول + SSRI: متلازمة السيروتونين وتشنجات", "Choose a non-serotonergic analgesic.", "اختر مسكّناً غير سيروتونيني.")
_ddi({"amiodarone"}, QT_FQ, "CRITICAL", "Amiodarone + Fluoroquinolone: QT prolongation / torsades",
     "أميودارون + فلوروكينولون: إطالة QT", "Avoid; obtain ECG and correct K+/Mg2+.", "تجنّب؛ سجّل تخطيط القلب وصحّح البوتاسيوم/المغنيزيوم.")
_ddi({"allopurinol"}, {"azathioprine"}, "CRITICAL", "Allopurinol + Azathioprine: severe myelosuppression",
     "ألوبيورينول + آزاثيوبرين: تثبيط شديد لنقي العظم", "Reduce azathioprine to 25-33% and monitor CBC.",
     "خفّض الآزاثيوبرين إلى 25-33% وراقب صورة الدم.")
_ddi(DOACS, NSAID_ASA, "HIGH", "DOAC + NSAID/Aspirin: bleeding risk", "مضاد تخثر فموي مباشر + مضاد التهاب/أسبرين: خطر نزيف",
     "Avoid unless clearly indicated; add PPI cover.", "تجنّب ما لم يكن مبرراً وأضف حماية بمثبط مضخة البروتون.")
_ddi({"heparin", "enoxaparin", "dalteparin", "fondaparinux"}, NSAID_ASA, "HIGH", "Heparin/LMWH + NSAID/Aspirin: bleeding risk",
     "هيبارين/هيبارين منخفض الوزن + مضاد التهاب/أسبرين: خطر نزيف", "Confirm indication; monitor Hb and platelets.",
     "تأكد من الاستطباب وراقب الهيموغلوبين والصفائح.")
_ddi(SULFONYLUREAS, {"fluconazole", "cotrimoxazole"}, "HIGH", "Sulfonylurea + Azole/TMP-SMX: severe hypoglycemia",
     "سلفونيل يوريا + فلوكونازول/كوتريموكسازول: هبوط سكر شديد", "Monitor glucose; consider dose reduction.",
     "راقب السكر وفكّر بخفض الجرعة.")
_ddi({"theophylline"}, {"ciprofloxacin"}, "HIGH", "Theophylline + Ciprofloxacin: theophylline toxicity",
     "ثيوفيلين + سيبروفلوكساسين: سمّية الثيوفيلين", "Reduce theophylline 30-50%; monitor level.",
     "خفّض الثيوفيلين 30-50% وراقب المستوى.")
_ddi({"carbamazepine"}, {"clarithromycin", "erythromycin"}, "CRITICAL", "Carbamazepine + Macrolide: carbamazepine toxicity",
     "كاربامازيبين + ماكروليد: سمّية الكاربامازيبين", "Use azithromycin; check carbamazepine level.",
     "استخدم أزيثروميسين وافحص مستوى الكاربامازيبين.")

# --------------------------------------------------------------------------- helpers
_DAILY_RE = re.compile(
    r"(?<![a-z])(daily|qd|od|bid|tid|qid|b\.?i\.?d|t\.?i\.?d|every day|once a day|twice (a )?day|"
    r"once daily|twice daily|q\s?12\s?h|q\s?8\s?h|q\s?6\s?h|q\s?24\s?h)(?![a-z])|يومي|كل يوم|مرتين",
    re.IGNORECASE,
)
_WEEKLY_RE = re.compile(r"weekly|once a week|every week|q\s?week|qw\b|اسبوع|أسبوع", re.IGNORECASE)

_UNIT = r"(?:mg|mcg|µg|g|ml|iu|units?|u)"
_ABBREV_RULES: List[Tuple[str, re.Pattern, str, str, str, str, str]] = [
    ("QD", re.compile(r"(?<![a-z])q\.?d\.?(?![a-z])", re.I), "MODERATE",
     "Error-prone abbreviation 'QD'", "اختصار خطِر 'QD'",
     "Write 'daily' - QD is misread as QID.", "اكتب 'daily' - يُقرأ QD خطأً كـ QID."),
    ("QOD", re.compile(r"(?<![a-z])q\.?o\.?d\.?(?![a-z])", re.I), "MODERATE",
     "Error-prone abbreviation 'QOD'", "اختصار خطِر 'QOD'",
     "Write 'every other day'.", "اكتب 'every other day'."),
    ("U", re.compile(r"(?<![a-z\d.])\d*\.?\d+\s?u(?![a-z])", re.I), "HIGH",
     "Error-prone abbreviation 'U' (units)", "اختصار خطِر 'U' للوحدات",
     "Write 'units' in full - 'U' is misread as 0 (10-fold insulin errors).",
     "اكتب 'units' كاملة - يُقرأ U خطأً كصفر (أخطاء إنسولين 10 أضعاف)."),
    ("IU", re.compile(r"(?<![a-z])iu(?![a-z])", re.I), "MODERATE",
     "Error-prone abbreviation 'IU'", "اختصار خطِر 'IU'",
     "Write 'international units' - IU is misread as IV/10.", "اكتب 'international units' - يُقرأ IU خطأً كـ IV."),
    ("MSO4", re.compile(r"(?<![a-z])(ms\s?o4|mgso4|ms04)(?![a-z\d])", re.I), "HIGH",
     "Error-prone abbreviation 'MSO4/MgSO4'", "اختصار خطِر 'MSO4/MgSO4'",
     "Write 'morphine sulfate' or 'magnesium sulfate' in full.", "اكتب 'morphine sulfate' أو 'magnesium sulfate' كاملة."),
    ("TRAILING_ZERO", re.compile(r"(?<![\d.])\d+\.0+\s*" + _UNIT + r"(?![a-z])", re.I), "HIGH",
     "Trailing zero (e.g. '5.0 mg')", "صفر لاحق بعد الفاصلة (مثل '5.0 mg')",
     "Remove trailing zero - '5.0 mg' can be read as 50 mg.", "احذف الصفر اللاحق - قد تُقرأ '5.0 mg' كـ 50 ملغ."),
    ("NAKED_DECIMAL", re.compile(r"(?<![\d])\.\d+\s*" + _UNIT + r"(?![a-z])", re.I), "HIGH",
     "Naked decimal (e.g. '.5 mg')", "كسر عشري بدون صفر قبله (مثل '.5 mg')",
     "Write a leading zero: '0.5 mg' - '.5 mg' can be read as 5 mg.", "اكتب صفراً قبل الفاصلة: '0.5 mg'."),
]


def _round(x: float, n: int = 1) -> float:
    return round(float(x), n)


def classify_ckd(crcl: float) -> str:
    if crcl >= 90:
        return "G1"
    if crcl >= 60:
        return "G2"
    if crcl >= 45:
        return "G3a"
    if crcl >= 30:
        return "G3b"
    if crcl >= 15:
        return "G4"
    return "G5"


def compute_crcl(age: float, weight: float, scr: float, sex: str) -> float:
    """Cockcroft-Gault creatinine clearance (mL/min)."""
    crcl = ((140.0 - age) * weight) / (72.0 * scr)
    if str(sex).upper().startswith("F"):
        crcl *= 0.85
    return max(0.0, crcl)


class _Collector:
    def __init__(self) -> None:
        self.items: List[Dict[str, Any]] = []

    def add(self, layer: int, category: str, severity: str, drugs: List[str],
            title_en: str, title_ar: str, action_en: str, action_ar: str,
            detail_en: str = "", detail_ar: str = "", **extra: Any) -> None:
        self.items.append({
            "id": f"F{len(self.items) + 1:03d}", "layer": layer, "category": category,
            "severity": severity, "drugs": drugs,
            "title_en": title_en, "title_ar": title_ar,
            "detail_en": detail_en, "detail_ar": detail_ar,
            "action_en": action_en, "action_ar": action_ar, **extra,
        })


def _validate(payload: Dict[str, Any]) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    meds_in = payload.get("medications")
    if not isinstance(meds_in, list) or not (MIN_MEDS <= len(meds_in) <= MAX_MEDS):
        raise ValueError(f"medications must contain {MIN_MEDS}..{MAX_MEDS} items")
    meds: List[Dict[str, str]] = []
    for m in meds_in:
        if not isinstance(m, dict) or set(m) - ALLOWED_MED_KEYS:
            raise ValueError("medication lines accept only: name, dose, frequency, route")
        name = str(m.get("name") or "").strip()
        if not name:
            raise ValueError("every medication requires a name")
        meds.append({k: str(m.get(k) or "").strip()[:120] for k in ("name", "dose", "frequency", "route")})
    ctx_in = payload.get("patient_context") or {}
    if not isinstance(ctx_in, dict) or set(ctx_in) - ALLOWED_CTX_KEYS:
        raise ValueError("Zero-PII violation: patient_context accepts only anonymized biometrics")
    ctx: Dict[str, Any] = {}
    for key, lo, hi in (("age_years", 0, 120), ("weight_kg", 0.3, 400), ("serum_creatinine_mg_dl", 0.1, 30)):
        v = ctx_in.get(key)
        if v is not None:
            v = float(v)
            if not lo <= v <= hi:
                raise ValueError(f"{key} out of range")
            ctx[key] = v
    sex = ctx_in.get("sex")
    if sex:
        sex = str(sex).strip().upper()[:1]
        if sex not in ("M", "F"):
            raise ValueError("sex must be M or F")
        ctx["sex"] = sex
    ctx["pregnant"] = bool(ctx_in.get("pregnant", False))
    return meds, ctx


# --------------------------------------------------------------------------- layers
def _layer1_lasa(meds, ml_engine, out: _Collector) -> Tuple[int, str]:
    scored = 0
    version = str(getattr(ml_engine, "model_version", "unknown"))
    seen = set()
    for i in range(len(meds)):
        for j in range(i + 1, len(meds)):
            a, b = _clean_name(meds[i]["name"]), _clean_name(meds[j]["name"])
            key = tuple(sorted((a.lower(), b.lower())))
            if key[0] == key[1] or key in seen:
                continue
            seen.add(key)
            try:
                res = ml_engine.predict_pair(drug_a=a, drug_b=b)
            except Exception:
                continue
            scored += 1
            prob = float(res.get("calibrated_probability", 0.0))
            if prob < LASA_THRESHOLD:
                continue
            guard = bool(res.get("guardrail_triggered"))
            sev = "HIGH" if (guard or prob >= 0.80) else "MODERATE"
            out.add(
                1, "LASA", sev, [meds[i]["name"], meds[j]["name"]],
                f"Look-alike / sound-alike pair within order ({prob * 100:.1f}%)",
                f"زوج متشابه الشكل/النطق داخل الوصفة ({prob * 100:.1f}%)",
                res.get("guidance_en") or "Verify drug identity against the original order and use Tall Man lettering.",
                res.get("guidance_ar") or "طابق هوية الدواء مع الوصفة الأصلية واستخدم الأحرف الفارقة.",
                lasa={
                    "probability": round(prob, 4),
                    "probability_pct": round(prob * 100.0, 2),
                    "clinical_action": res.get("clinical_action"),
                    "guardrail_triggered": guard,
                    "shap_groups": res.get("shap_groups"),
                    "tall_man_pair": res.get("tall_man_pair"),
                },
            )
    return scored, version


def _layer2_patient(meds, gens, ctx, out: _Collector) -> Tuple[Optional[float], Optional[str]]:
    age, wt, scr = ctx.get("age_years"), ctx.get("weight_kg"), ctx.get("serum_creatinine_mg_dl")
    crcl: Optional[float] = None
    stage: Optional[str] = None
    if age is not None and wt is not None and scr is not None and ctx.get("sex"):
        crcl = _round(compute_crcl(age, wt, scr, ctx["sex"]))
        stage = classify_ckd(crcl)

    renal_lines = [(i, g) for i, gs in enumerate(gens) for g in gs if g in RENAL_DRUGS]
    if crcl is not None:
        for i, g in renal_lines:
            avoid, adjust, act_en, act_ar = RENAL_DRUGS[g]
            if avoid is not None and crcl < avoid:
                sev, tag_en, tag_ar = "CRITICAL", "contraindicated / avoid", "ممنوع / يُتجنّب"
            elif crcl < adjust:
                sev = "HIGH" if crcl < 30 else "MODERATE"
                tag_en, tag_ar = "renal dose adjustment required", "يلزم تعديل الجرعة كلوياً"
            else:
                continue
            out.add(
                2, "RENAL", sev, [meds[i]["name"]],
                f"{g.capitalize()}: {tag_en} (CrCl {crcl} mL/min, CKD {stage})",
                f"{meds[i]['name']}: {tag_ar} (تصفية الكرياتينين {crcl} مل/د، المرحلة {stage})",
                act_en, act_ar,
            )
    elif renal_lines:
        names = sorted({meds[i]["name"] for i, _ in renal_lines})
        out.add(
            2, "RENAL", "LOW", names,
            "Renally cleared drug(s) ordered without CrCl inputs",
            "أدوية تُطرح كلوياً بدون بيانات تصفية الكرياتينين",
            "Enter age, weight, serum creatinine and sex to run the renal check.",
            "أدخل العمر والوزن والكرياتينين والجنس لإجراء الفحص الكلوي.",
        )

    if age is not None and age < 18:
        if wt is None:
            out.add(2, "PEDIATRIC", "HIGH", [m["name"] for m in meds],
                    "Pediatric patient: weight missing for mg/kg verification",
                    "مريض أطفال: الوزن غير مُدخل للتحقق من الجرعة (ملغ/كغ)",
                    "Enter body weight and verify every dose against weight-based limits.",
                    "أدخل الوزن وتحقق من كل جرعة وفق الجرعة المعتمدة على الوزن.")
        else:
            out.add(2, "PEDIATRIC", "MODERATE", [m["name"] for m in meds],
                    f"Pediatric weight-based dose check required ({wt:g} kg)",
                    f"مطلوب التحقق من الجرعة حسب الوزن لمريض أطفال ({wt:g} كغ)",
                    "Verify each dose in mg/kg; Cockcroft-Gault is not validated in children (use Schwartz).",
                    "تحقق من كل جرعة بالملغ/كغ؛ معادلة كوكروفت-غولت غير معتمدة للأطفال (استخدم شوارتز).")

    if ctx.get("pregnant"):
        for i, gs in enumerate(gens):
            hit = sorted(gs & TERATOGEN_GENERICS)
            if hit:
                out.add(2, "PREGNANCY", "CRITICAL", [meds[i]["name"]],
                        f"Teratogen in pregnancy: {', '.join(hit)}",
                        f"دواء مسخ للأجنة أثناء الحمل: {', '.join(hit)}",
                        "Hold the order and contact the prescriber for a pregnancy-safe alternative.",
                        "أوقف الصرف وتواصل مع الطبيب لاختيار بديل آمن في الحمل.")
    return crcl, stage


def _layer3(meds, gens, out: _Collector) -> None:
    # --- critical DDI
    for a_set, b_set, sev, en, ar, act_en, act_ar in DDI_RULES:
        for i in range(len(meds)):
            for j in range(i + 1, len(meds)):
                if (gens[i] & a_set and gens[j] & b_set) or (gens[i] & b_set and gens[j] & a_set):
                    if gens[i] == gens[j]:
                        continue
                    out.add(3, "DDI", sev, [meds[i]["name"], meds[j]["name"]], en, ar, act_en, act_ar)

    # --- duplicate therapy
    for name_en, name_ar, _code, members, sev in DUPLICATE_CLASSES:
        by_generic: Dict[str, List[int]] = {}
        for i, gs in enumerate(gens):
            for g in gs & members:
                by_generic.setdefault(g, []).append(i)
        if len(by_generic) >= 2:
            lines = sorted({i for v in by_generic.values() for i in v})
            out.add(3, "DUPLICATE_THERAPY", sev, [meds[i]["name"] for i in lines],
                    f"Duplicate therapeutic class: {name_en} ({' + '.join(sorted(by_generic))})",
                    f"ازدواجية علاجية في الفئة: {name_ar}",
                    "Keep one agent in this class unless a documented clinical indication exists.",
                    "أبقِ دواءً واحداً من هذه الفئة ما لم يوجد استطباب سريري موثّق.")
        for g, idxs in by_generic.items():
            if len(idxs) >= 2:
                out.add(3, "DUPLICATE_THERAPY", "HIGH", [meds[i]["name"] for i in idxs],
                        f"Same drug ordered {len(idxs)} times: {g}",
                        f"نفس الدواء مكرر {len(idxs)} مرات: {g}",
                        "Remove the duplicate line or consolidate into a single order.",
                        "احذف السطر المكرر أو ادمجه في أمر واحد.")

    # --- never-events & error-prone abbreviations
    for i, m in enumerate(meds):
        if "methotrexate" in gens[i]:
            freq = m["frequency"]
            if _DAILY_RE.search(freq) and not _WEEKLY_RE.search(freq):
                out.add(3, "NEVER_EVENT", "CRITICAL", [m["name"]],
                        "CRITICAL NEVER-EVENT: Methotrexate ordered daily",
                        "حدث لا يجب أن يقع (CRITICAL): ميثوتريكسات بجرعة يومية",
                        "STOP. Non-oncology methotrexate is WEEKLY only. Clarify with prescriber before dispensing.",
                        "توقف. الميثوتريكسات لغير السرطان يُعطى أسبوعياً فقط. استوضح من الطبيب قبل الصرف.",
                        detail_en=f"Frequency entered: {freq}", detail_ar=f"التكرار المُدخل: {freq}")
            elif not freq:
                out.add(3, "NEVER_EVENT", "HIGH", [m["name"]],
                        "Methotrexate frequency missing (must be explicitly WEEKLY)",
                        "تكرار الميثوتريكسات غير محدد (يجب أن يكون أسبوعياً صراحةً)",
                        "Require an explicit weekly schedule with the day of the week.",
                        "اشترط جدولاً أسبوعياً صريحاً مع تحديد اليوم.")
        text = " ".join((m["name"], m["dose"], m["frequency"]))
        for code, rx, sev, en, ar, act_en, act_ar in _ABBREV_RULES:
            if rx.search(text):
                out.add(3, "ABBREVIATION", sev, [m["name"]], en, ar, act_en, act_ar,
                        detail_en=f"Detected: {code}", detail_ar=f"المكتشف: {code}")


# --------------------------------------------------------------------------- entry point
def analyze_prescription(payload: Dict[str, Any], ml_engine: Any) -> Dict[str, Any]:
    t0 = time.perf_counter()
    meds, ctx = _validate(payload)
    gens = [_generics(m["name"]) for m in meds]
    out = _Collector()

    pairs_scored, ml_version = _layer1_lasa(meds, ml_engine, out)
    crcl, stage = _layer2_patient(meds, gens, ctx, out)
    _layer3(meds, gens, out)

    findings = sorted(out.items, key=lambda f: (SEV_RANK[f["severity"]], f["layer"], f["id"]))
    by_sev = {s.lower(): 0 for s in SEV_RANK}
    by_cat: Dict[str, int] = {}
    for f in findings:
        by_sev[f["severity"].lower()] += 1
        by_cat[f["category"]] = by_cat.get(f["category"], 0) + 1

    if by_sev["critical"]:
        disposition = "BLOCK_HIGH_RISK"
    elif by_sev["high"] or by_sev["moderate"]:
        disposition = "VERIFY_WITH_WITNESS"
    else:
        disposition = "CLEAR_TO_DISPENSE"

    score = min(100, sum(SEV_WEIGHT[f["severity"]] for f in findings))
    if disposition == "BLOCK_HIGH_RISK":
        score = max(score, 75)
    elif disposition == "VERIFY_WITH_WITNESS":
        score = max(25, min(score, 74))

    return {
        "disposition": disposition,
        "risk_score": int(score),
        "crcl_ml_min": crcl,
        "ckd_stage": stage,
        "summary_counts": {
            **by_sev, "total": len(findings), "medications": len(meds),
            "lasa_pairs_scored": pairs_scored, "by_category": by_cat,
        },
        "findings": findings,
        "model_version": f"{ENGINE_VERSION}+{ml_version}",
        "zero_pii_verified": True,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
