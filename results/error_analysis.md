# Error analysis - L4-pubmedbert-full-s13

## maccrobat

| Category | Count | Share of errors |
|---|---|---|
| missed | 188 | 38.1% |
| false_positive | 138 | 27.9% |
| boundary | 81 | 16.4% |
| wrong_type | 67 | 13.6% |
| boundary_and_type | 20 | 4.0% |

Correct: 609. Most frequent type confusions (gold -> predicted): SYMPTOM->DISEASE (61), DISEASE->SYMPTOM (26)

**boundary** examples:

- pred: `μg / kg [DOSAGE]` | gold: `0.5 μg / kg [DOSAGE]` | _A 30 - year - old female ( 65 kg ) underwent rhinoplasty under general anaesthesia , which was induced using a combination of a bolus of Remifentanyl ( 0.5 μg / kg ) and Propofol 2 mg / kg ._
- pred: `/ kg [DOSAGE]` | gold: `2 mg / kg [DOSAGE]` | _A 30 - year - old female ( 65 kg ) underwent rhinoplasty under general anaesthesia , which was induced using a combination of a bolus of Remifentanyl ( 0.5 μg / kg ) and Propofol 2 mg / kg ._
- pred: `N [MEDICATION]` | gold: `N 2 O [MEDICATION]` | _N 2 O was not used for inhalation anaesthesia ._
- pred: `injury [DISEASE]` | gold: `nerve injury [DISEASE]` | _Examination revealed deviation of the tongue to the right side and vocal cord paralysis , expression of hypoglossal and recurrent laryngeal nerve injury without local oedema or haematoma ._

**wrong_type** examples:

- pred: `problems [SYMPTOM]` | gold: `problems [DISEASE]` | _The patient was extubated , after removal of the throat pack without problems ._
- pred: `metastases [SYMPTOM]` | gold: `metastases [DISEASE]` | _She also developed headaches and there was a high clinical suspicion of CNS metastases despite negative imaging ( not shown ) ._
- pred: `hydrocephalus [SYMPTOM]` | gold: `hydrocephalus [DISEASE]` | _However , hydrocephalus and persistent symptoms referable to increased intracranial pressure led to a VP shunt and whole - brain radiation therapy , after which she resumed treatment with 1500 mg weekly erlotinib ._
- pred: `ischemia [DISEASE]` | gold: `ischemia [SYMPTOM]` | _The 12 – lead electrocardiogram revealed atrial fibrillation , inferior ischemia ._

**missed** examples:

- pred: `None` | gold: `general anaesthesia [MEDICATION]` | _A 30 - year - old female ( 65 kg ) underwent rhinoplasty under general anaesthesia , which was induced using a combination of a bolus of Remifentanyl ( 0.5 μg / kg ) and Propofol 2 mg / kg ._
- pred: `None` | gold: `problems [DISEASE]` | _No problems were encountered during laryngoscopy and intubation ._
- pred: `None` | gold: `General anaesthesia [MEDICATION]` | _General anaesthesia was maintained with Sevofluorane in oxygen / air and Remifentanyl in continuous infusion 0.25 μg / kg / min ._
- pred: `None` | gold: `nerve involvement [SYMPTOM]` | _Meticulous neurological examination , including also magnetic resonance imaging ( MRN ) revealed no other evidence of central or cranial nerve involvement ._

**false_positive** examples:

- pred: `of [DISEASE]` | gold: `None` | _Examination revealed deviation of the tongue to the right side and vocal cord paralysis , expression of hypoglossal and recurrent laryngeal nerve injury without local oedema or haematoma ._
- pred: `the [SYMPTOM]` | gold: `None` | _Examination revealed deviation of the tongue to the right side and vocal cord paralysis , expression of hypoglossal and recurrent laryngeal nerve injury without local oedema or haematoma ._
- pred: `body [SYMPTOM]` | gold: `None` | _The sigmoidoscope could be passed alongside the foreign body to its proximal end ._
- pred: `achalasia [DISEASE]` | gold: `None` | _Subsequently , a 40 mm pneumatic dilatation balloon ( Rigiflex ® , Boston Scientific ) , normally used in achalasia patients , was inserted over the guide wire and inflated just above the container ( Figure 2 ) ._

## gold

| Category | Count | Share of errors |
|---|---|---|
| missed | 4 | 10.0% |
| false_positive | 4 | 10.0% |
| boundary | 23 | 57.5% |
| wrong_type | 8 | 20.0% |
| boundary_and_type | 1 | 2.5% |

Correct: 415. Most frequent type confusions (gold -> predicted): DISEASE->SYMPTOM (4), SYMPTOM->DISEASE (4), DISEASE->MEDICATION (1)

**boundary** examples:

- pred: `DM [DISEASE]` | gold: `DM 2 [DISEASE]` | _Known case of HTN and DM 2 on metformin 500 mg BD ._
- pred: `swelling [SYMPTOM]` | gold: `leg swelling [SYMPTOM]` | _Lakshmi Iyer , 68 , with CKD stage 3 , presents with leg swelling and fatigue ._
- pred: `HIV [DISEASE]` | gold: `HIV infection [DISEASE]` | _There is no history of tuberculosis or HIV infection ._
- pred: `pain [SYMPTOM]` | gold: `chest pain [SYMPTOM]` | _Vikram Singh , 59 M , known CAD , presented with chest pain radiating to the left arm ._

**wrong_type** examples:

- pred: `hypertension [SYMPTOM]` | gold: `hypertension [DISEASE]` | _Mr . Ramesh Gupta was started on amlodipine 5 mg once daily for hypertension ._
- pred: `insomnia [DISEASE]` | gold: `insomnia [SYMPTOM]` | _Meera Joshi has generalized anxiety disorder and insomnia ._
- pred: `tremor [DISEASE]` | gold: `tremor [SYMPTOM]` | _William Brown , 72 , with Parkinson's disease , reports increased tremor ._
- pred: `suicidal ideation [DISEASE]` | gold: `suicidal ideation [SYMPTOM]` | _He denies suicidal ideation ._

**missed** examples:

- pred: `None` | gold: `pinpoint pupils [SYMPTOM]` | _Peter O'Brien , 81 , was found unresponsive with pinpoint pupils ; suspected opioid overdose ._
- pred: `None` | gold: `Creon [MEDICATION]` | _Chloe Dubois has cystic fibrosis and takes Creon with meals ._
- pred: `None` | gold: `25 mg [DOSAGE]` | _CIWA protocol with chlordiazepoxide 25 mg qid ._
- pred: `None` | gold: `500 [DOSAGE]` | _Anjali Rao is on Glycomet 500 and Januvia 100 mg for sugar control ._

**false_positive** examples:

- pred: `Pt [PATIENT]` | gold: `None` | _Pt denies chest pain and shortness of breath ._
- pred: `3 [DISEASE]` | gold: `None` | _Lakshmi Iyer , 68 , with CKD stage 3 , presents with leg swelling and fatigue ._
- pred: `diuresis [SYMPTOM]` | gold: `None` | _Furosemide 40 mg IV was given with good diuresis ._
- pred: `Augmentin [MEDICATION]` | gold: `None` | _Augmentin 625 mg tds was changed to linezolid 600 mg bd ._
