# AI4I 설비 고장 점검 우선순위 모델

하루 점검 100건 안에 실제 고장 설비를 최대한 많이 넣는 분류 모델.

## 프로젝트 규칙
목표: 점검 100건으로 고장 설비를 가장 많이 찾을 수 있는가. 1순위 지표: Precision@100
- Test는 최종 판정에 이미 사용했다. 모델이나 설정을 고르는 데 다시 쓰지 않는다.
- 전처리 기준값은 Train에서만 구한다. 스케일링은 Pipeline으로 묶는다.
- random_state=42 로 고정한다.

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
