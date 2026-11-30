<!--
이 레포에서 새로 쓴 분류 규칙이다. 논문에 공개된 방법(카테고리 정의·경계 구분, 약어 키, 부정 표현 안내)의
구성을 따랐지만 문장은 원 연구의 규칙 원문이 아니다. 임상 지침이 아니며 판정 보조용 데모 규칙이다.
형식: "### <id>: <제목>" 다음 줄부터 본문. 응답에 적용 규칙 id로 반환된다.
-->

### R1: Abnormality status
Mark the study "abnormal" only when the report describes a finding that the reader treats as pathologic or clinically relevant. Mild, non-specific white matter hyperintensities or mild leukoaraiosis alone, without other findings, count as "normal".

### R2: Single primary finding
Choose exactly one finding category: the one the conclusion or impression emphasizes, or, if unclear, the one most relevant to epilepsy work-up. Use "none" if and only if the study is normal.

### R3: Epileptogenic lesions
Use "epileptogenic_lesions" for focal lesions typically implicated in seizures: hippocampal sclerosis (unilateral hippocampal volume loss with T2/FLAIR signal change, loss of internal architecture), focal cortical dysplasia, and similar focal epileptogenic substrates. Unilateral hippocampal asymmetry with signal change belongs here, not in degenerative conditions.

### R4: Congenital abnormalities
Use "congenital_abnormalities" for developmental or congenital anomalies other than focal cortical dysplasia, such as heterotopia, polymicrogyria, schizencephaly, other malformations of brain development, and congenital cysts or vascular anomalies described as developmental.

### R5: Degenerative conditions
Use "degenerative_conditions" for diffuse or bilateral volume loss, global or bilateral hippocampal atrophy without a focal unilateral pattern, and chronic white matter or small-vessel changes beyond the mild degree in R1.

### R6: Post-operative changes
Use "post_operative_changes" when the main finding is the result of surgery or a procedure: resection cavity, craniotomy, encephalomalacia with a surgical history (s/p, resection, lobectomy, ATL), or implanted electrodes. Encephalomalacia with a surgical history belongs here, not in stroke.

### R7: Infection or inflammation
Use "infection_inflammation" for infectious or inflammatory processes and their sequelae, such as encephalitis, abscess, granuloma, or post-infectious change described as such.

### R8: Tumors
Use "tumors" for neoplasms or masses suspected to be neoplastic. A tumor mentioned as "r/o" (rule out) is treated as suspected, i.e. present, not excluded.

### R9: Stroke
Use "stroke" for infarction, ischemic or hemorrhagic sequelae, and encephalomalacia in a vascular territory without a surgical history.

### R10: Negation and hedging
Findings stated as absent ("no evidence of", "not seen", "negative for", "unlikely") do not count. "r/o X" and "suggestive of X" count as X being suspected and present.

### R11: Abbreviations
r/o = rule out (suspected); s/p = status post (after a procedure); WNL = within normal limits; HS = hippocampal sclerosis; MTS = mesial temporal sclerosis; FCD = focal cortical dysplasia; ATL = anterior temporal lobectomy.
