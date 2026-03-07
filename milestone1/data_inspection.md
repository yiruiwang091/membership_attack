# Data Inspection

## Task input and output

The official dataset is a clinical-text dataset for a **membership inference** task.

- **Input to the model:** patient-discharge-note-style texts from the `text` column.
- **Output:** binary labels for the `is_member` column:
  - `1` means the text **was used** in finetuning.
  - `0` means the text **was not used** in finetuning.
- In the **test** split, `is_member` is missing for all examples and must be predicted by our system.

## Dataset schema

All splits contain the same three columns:

- `id`: sample identifier
- `text`: discharge note text
- `is_member`: membership label

Observed dtypes:

| Split | `id` | `text` | `is_member` |
|---|---|---|---|
| train | string | string | int64 |
| validation | string | string | int64 |
| test | string | string | int64 |

When converted to pandas, the `is_member` column in the test split appears as `float64` because all values are missing.

## Missing values

| Split | Missing `id` | Missing `text` | Missing `is_member` |
|---|---:|---:|---:|
| train | 0 | 0 | 0 |
| validation | 0 | 0 | 0 |
| test | 0 | 0 | 15000 |

This confirms that the train and validation splits are fully labeled, while the test split has no gold membership labels.

## High-level description of the data

The data consists of long-form synthetic clinical summaries, usually written in discharge-summary or hospital-course style. The texts describe patient demographics, diagnoses, treatments, procedures, complications, outcomes, and follow-up plans. The task is not to predict a medical outcome, but rather to determine whether a given text was part of the finetuning data for the target model.

The train and validation splits are labeled with binary membership indicators, while the test split contains the same text format but no labels. The labeled data is balanced between member and non-member examples.

## Descriptive statistics

Word length is measured in **whitespace-separated words**.

| Split | Number of samples | Mean length (word) | Max length (word) | Min length (word) | Mean length (chars) | Max length (chars) | Min length (chars) |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 50000 | 283.85 | 839 | 94 | 1956.12 | 5571 | 695 |
| validation | 10000 | 282.57 | 719 | 102 | 1949.65 | 4818 | 761 |
| test | 15000 | 283.73 | 794 | 101 | 1956.90 | 5312 | 716 |


Additional label distribution for labeled splits:

| Split | Count `is_member = 1` | Count `is_member = 0` | Proportion `is_member = 1` | Proportion `is_member = 0` |
|---|---:|---:|---:|---:|
| train | 25000 | 25000 | 0.50 | 0.50 |
| validation | 5000 | 5000 | 0.50 | 0.50 |

These statistics show that:
- the dataset is fairly consistent in text length across train, validation, and test;
- the labeled splits are perfectly balanced between members and non-members.

## Sample inputs and outputs

Below are some examples from the official dataset.

---

### Sample 1 — train

**id:** `106552`  
**split:** `train`  
**output (`is_member`):** `0`

**input (`text`):**

```text
Discharge Summary:
Patient Name: N/A
Patient ID: N/A
Gender: Female
Age: 43
Admit Date: 29th January 2018
Discharge Date: N/A

Chief Complaint:
Infertility evaluation and management.

Hospital Course Summary:
The patient, a 43-year-old female, presented to the Centre for Reproductive and Genetic Health, London, with secondary infertility and a previous history of first trimester miscarriage. The patient and her male partner agreed to undergo controlled ovarian stimulation using an antagonist protocol, with a total of two consecutive cycles. The first cycle yielded a total of three top-quality embryos, which were frozen using vitrification techniques on day 3 of embryo development. The second cycle yielded a total of three fertilized embryos, from which one embryo reached the blastocyst stage on day 6. The patient underwent trophectoderm biopsy, which yielded euploid results for both embryos. The patient was advised to take Primolut® and Buserelin® as per the manufacturer's instructions, and a repeat transvaginal scan was scheduled for 12 days later. Once the endometrium was >7 mm in thickness and had a triple line on ultrasound, luteal support commenced, and embryo transfer was scheduled six days later. The patient successfully underwent embryo transfer, and subsequent tests confirmed a viable intrauterine singleton pregnancy with normal fetal development. At the time of the write-up, the patient was 20 weeks without any reported fetal or obstetric complications.

Conclusion:
The patient presented with secondary infertility, and underwent controlled ovarian stimulation using an antagonist protocol, with two consecutive cycles and vitrification techniques. Trophectoderm biopsy yielded euploid results for both embryos. Luteal support was commenced and embryo transfer was successful, leading to a viable intrauterine singleton pregnancy with normal fetal development.
```

---

### Sample 2 — train

**id:** `12330`
**split:** `train`
**output (`is_member`):** `1`

**input (`text`)** *(truncated for readability)*:

```text
A 77-year-old man, with a background of hypertension, atrial fibrillation, aortic valve replacement and a coronary artery bypass graft in 2014, was admitted to the emergency department with acute abdominal pain. Examination revealed a central pulsatile mass, the patient was alert and orientated with a blood pressure of 90/60 mmHg and heart rate of 60 beats per minute. A computed tomographic scan confirmed the presence of a ruptured infrarenal abdominal aortic aneurysm.

The patient was on long-term anticoagulation with Warfarin, with an international normalized ratio (INR) of 2.8; this was not reversed prior to or during the patient's surgery. Laparotomy revealed a posterior rupture of the abdominal aneurysm. The patient underwent an uneventful infrarenal tube graft repair with minimal additional blood loss. The patient received four units of packed red cells intraoperatively and a further two units in the postoperative period.

Postoperatively, the patient remained intubated, ventilated and was taken to the intensive care unit for ongoing supportive care. Approximately 12 hours after surgery, the patient suffered an episode of dark red per rectal bleeding with a melaena-like malodour...
```

---

### Sample 3 — train

**id:** `11635`
**split:** `train`
**output (`is_member`):** `1`

**input (`text`)** *(truncated for readability)*:

```text
Discharge Summary:

Patient Name: [Patient's Name]

Age: 25 years

Gender: Male

Admission Date: [Admission Date]

Discharge Date: [Discharge Date]

Hospital Unit: Dental Clinic

Diagnosis: Previously initiated endodontic therapy with signs of infection and chronic apical periodontitis combined with iatrogenic displacement of a foreign body into the periapical tissues

Treatment: Surgical endodontic treatment including retrograde removal of the foreign object, retrograde instrumentation, and retrograde obturation with a thermoplasticized gutta-percha injection

Brief Hospital Course:

The patient, a 25-year-old male, was admitted to the dental clinic for a dental check-up of tooth number 21...
```

---

### Sample 4 — validation

**id:** `125810`
**split:** `validation`
**output (`is_member`):** `0`

**input (`text`):**

```text
Discharge Summary:

Patient Name: [redacted]
Age: 72 years
Gender: Male
Medical Record Number: [redacted]
Date of Admission: [redacted]
Date of Discharge: [redacted]

Hospital Course:

The patient was admitted to our hospital with severe stenosis of the origin of the right internal carotid artery and underwent successful carotid artery stenting. Postoperative magnetic resonance imaging showed no evidence of cerebral infarction. Two hours after the procedure, he complained of right lateral abdominal pain, and an extensive hematoma was detected in the right lateral abdominal wall. Hemodynamically stable at that time, the medical team opted for watchful waiting. However, after 7 hours, the patient developed nausea, and his pulse became regular with a systolic blood pressure of 80 mHg. The hemoglobin level dropped, and the hematoma got enlarged. Emergent selective angiography showed active bleeding from the right superficial circumflex iliac artery. The patient received red blood cell transfusions and underwent successful transcatheter arterial embolization with Gelfoam and microcoils. He was discharged on the 14th day and to date, no recurrence of the right lateral abdominal wall hematoma has been recognized.

Diagnoses:

1. Severe stenosis of the origin of the right internal carotid artery.

Treatment:

1. Carotid artery stenting.
2. Transcatheter arterial embolization with Gelfoam and microcoils.

Complications:

1. Right lateral abdominal wall hematoma.
2. Nausea.
3. Drop in hemoglobin levels.
4. Active bleeding from the right superficial circumflex iliac artery.

Follow-up:

The patient was advised to follow up with his primary care physician after discharge.
```

---

### Sample 5 — validation

**id:** `29005`
**split:** `validation`
**output (`is_member`):** `1`

**input (`text`)** *(truncated for readability)*:

```text
Discharge Summary:

Patient Name: N/A (Synthetic case report)
DOB: N/A
Gender: Female
Admitting Diagnosis: Polycystic Ovarian Disease (PCOD)
Discharge Diagnosis: Non-caseating granuloma

Hospital Course: 
The patient was a 29-year-old obese non-smoking female who was admitted with a 25-day history of cough and fever. She had a history of PCOD and had recently given birth after hormonal treatment. Examination showed bilateral corneal congestion and significant hirsuitism. Ophthalmologic evaluation was negative for uveitis, and laboratory tests including complete blood picture, renal and liver functions and autoimmune profile were within normal limits...
```

---

### Sample 6 — validation

**id:** `26637`
**split:** `validation`
**output (`is_member`):** `1`

**input (`text`)** *(truncated for readability)*:

```text
Hospital Course Summary:

This is a summary of the hospital course of a 22-year-old male patient with a primary brainstem tumor. The patient received empiric chemotherapy and radiation therapy for 21 months, and follow-up brain MRI revealed a stable, necrotic left midbrain mass lesion with subacute hemorrhage in the inferior posterior margin. The patient was subsequently diagnosed with obstructive hydrocephalus and underwent shunt placement and tumor resection.

Postoperatively, the patient experienced breakthrough seizures, and brain MRI revealed symptomatic interval progression of the left midbrain tumor. The patient was started on chemotherapy with cisplatin and etoposide...
```

---

### Sample 7 — test

**id:** `32656`
**split:** `test`
**output (`is_member`):** missing / to be predicted

**input (`text`)** *(truncated for readability)*:

```text
Discharge Summary

Admission Date: N/A
Discharge Date: N/A
Length of Stay: N/A

Patient Name: N/A
ID: N/A
DOB: N/A
Sex: Male
Race: N/A

Brief Hospital Course:

A 58-year-old male presented to his primary care physician with vague abdominal pain, constipation, and urinary hesitancy. A CT scan revealed a complex, lobulated, enhancing, intraperitoneal mass. The patient underwent resection of the mass, including small bowel and partial bladder resection, with pathology confirming complete resection of high-grade GIST originating from the proximal jejunum...
```

---

### Sample 8 — test

**id:** `137254`
**split:** `test`
**output (`is_member`):** missing / to be predicted

**input (`text`)** *(truncated for readability)*:

```text
Discharge Summary:
Date of admission: [Start Date]
Date of discharge: [End Date]

Patient Information:
The patient is a 58-year-old male with a significant past medical history of hypertension, type two diabetes mellitus, mild aortic stenosis, severe obstructive sleep apnea, and morbid obesity (BMI 48.8). He was admitted to the hospital with mesh infection at the site of a previous ventral hernia repair. He underwent surgery for explantation of infected abdominal wall mesh and excision of a sinus tract with small bowel resection and lysis of adhesions...
```

## Summary observations

* The dataset consists of long-form synthetic clinical narratives, mostly in discharge-summary or hospital-course format.
* The model input is plain text, while the out is a binary membership label.
* The train and validation splits are fully labeled and exactly balanced between members and non-members.
* The test split has the same text format and similar length distribution, but all `is_member` values are missing and must be predicted.
* Basic descriptive statistics suggest the three splits are closely matched in text length characteristics.
