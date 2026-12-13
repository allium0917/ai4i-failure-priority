# AI4I 설비 고장 점검 우선순위 모델

하루 점검 100건 안에 실제 고장 설비를 최대한 많이 넣는 분류 모델.

## 결과
- 최종 모델: HistGradientBoosting
- Valid Precision@100: 0.58 (사람 규칙 0.24)
- Test Precision@100: 0.61 (무작위 대비 17.9배)

## 실행 (Python 3.13)
```
pip install -r requirements.txt
python ai4i_project.py                  # Train/Valid: scoreboard.csv, 그래프
python ai4i_project.py --test boosting  # 최종 판정: result_test.csv
```

## 데이터
AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository (CC BY 4.0).
https://archive.ics.uci.edu/dataset/601
합성 데이터이며, 분할은 층화 60/20/20 (random_state=42).

## AI 사용
Claude Sonnet 5.5로 코드와 보고서 초안을 작성했다. 기록은 ai_log.md 참고.
