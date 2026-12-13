"""AI4I 2020 고장 예측.  실행: python ai4i_project.py        (Train/Valid만)
                   최종: python ai4i_project.py --test <모델이름>   (딱 한 번)"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             ConfusionMatrixDisplay)

K, SEED = 100, 42   # Valid/Test 각 2,000건 중 100건 점검

df = pd.read_csv("ai4i2020.csv")
df.columns = [c.split(" [")[0].strip() for c in df.columns]
y = df["Machine failure"]
# 누수/식별자 제거: 고장 유형(TWF~RNF)은 정답을 알려주는 열
X = df.drop(columns=["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF", "UDI", "UID", "Product ID"],
            errors="ignore")
X["Type"] = X["Type"].map({"L": 0, "M": 1, "H": 2})
X["Temp diff"] = X["Process temperature"] - X["Air temperature"]                # K, 방열 여유
X["Power"] = X["Torque"] * X["Rotational speed"] * 2 * np.pi / 60               # W, 기계 출력

X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

def human_rule(d):
    """사람 규칙: 공구를 오래 쓴 설비부터 점검한다."""
    return d["Tool wear"].to_numpy()

models = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
    "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
    "tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=SEED),
    "random_forest": RandomForestClassifier(300, min_samples_leaf=2, random_state=SEED),
    "boosting": HistGradientBoostingClassifier(learning_rate=0.05, random_state=SEED),
}

def best_threshold(y_true, s):
    ts = np.unique(s)
    return max(ts, key=lambda t: f1_score(y_true, s >= t, zero_division=0))

def evaluate(name, s, y_true, t):
    pred = s >= t
    top = np.argsort(-s, kind="stable")[:K]
    hit = int(y_true.to_numpy()[top].sum())
    return {"모델": name, "정밀도": precision_score(y_true, pred, zero_division=0),
            "재현율": recall_score(y_true, pred), "F1": f1_score(y_true, pred),
            "AUC": roc_auc_score(y_true, s), f"Precision@{K}": hit / K,
            "적중수": hit, "무작위 대비(배)": hit / K / y_true.mean(), "임계값": t}

scores_va = {"사람 규칙": human_rule(X_va)}
for n, m in models.items():
    scores_va[n] = m.fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
thr = {n: best_threshold(y_va, s) for n, s in scores_va.items()}

if "--test" in sys.argv:
    name = sys.argv[sys.argv.index("--test") + 1]
    s = human_rule(X_te) if name == "사람 규칙" else models[name].predict_proba(X_te)[:, 1]
    res = pd.DataFrame([evaluate(name, s, y_te, thr[name])])
    res.to_csv("result_test.csv", index=False)
    print(res.round(3).to_string(index=False)); sys.exit()

nothing = {"모델": "아무것도 안 함", "정밀도": 0, "재현율": 0, "F1": 0, "AUC": 0.5,
           f"Precision@{K}": y_va.mean(), "적중수": round(K * y_va.mean()), "무작위 대비(배)": 1}
table = pd.DataFrame([nothing] + [evaluate(n, s, y_va, thr[n]) for n, s in scores_va.items()])
table = table.sort_values(f"Precision@{K}", ascending=False)
table.to_csv("scoreboard.csv", index=False, encoding="utf-8-sig")

# 순위표 막대그래프
en = {"아무것도 안 함": "do nothing", "사람 규칙": "human rule"}
plt.figure(figsize=(6, 4))
plt.barh([en.get(n, n) for n in table["모델"]][::-1], table[f"Precision@{K}"][::-1])
plt.xlabel(f"Valid Precision@{K}"); plt.tight_layout()
plt.savefig("scoreboard.png", dpi=150); plt.close()
print(f"행 {len(df)}, 고장 비율 {y.mean():.4f}, Train/Valid/Test {len(X_tr)}/{len(X_va)}/{len(X_te)}")
print(table.round(3).to_string(index=False))

# 탐색 그래프 2개 (Train만)
for i, (a, b) in enumerate([("Rotational speed", "Torque"), ("Tool wear", "Torque")], 1):
    plt.figure(figsize=(6, 4))
    plt.scatter(X_tr[a][y_tr == 0], X_tr[b][y_tr == 0], s=4, alpha=.3, label="normal")
    plt.scatter(X_tr[a][y_tr == 1], X_tr[b][y_tr == 1], s=10, c="crimson", label="failure")
    plt.xlabel(a); plt.ylabel(b); plt.legend(); plt.tight_layout()
    plt.savefig(f"eda{i}.png", dpi=150); plt.close()

# 과적합 실험: 트리 깊이
depths = range(1, 21)
tr_s, va_s = [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=SEED).fit(X_tr, y_tr)
    tr_s.append(f1_score(y_tr, m.predict(X_tr))); va_s.append(f1_score(y_va, m.predict(X_va)))
plt.figure(figsize=(6, 4)); plt.plot(depths, tr_s, label="Train"); plt.plot(depths, va_s, label="Valid")
plt.xlabel("max_depth"); plt.ylabel("F1"); plt.legend(); plt.tight_layout()
plt.savefig("overfit.png", dpi=150); plt.close()

# 1순위 지표가 가장 높은 모델의 혼동행렬, 중요 변수, 틀린 사례
best = max(models, key=lambda n: evaluate(n, scores_va[n], y_va, thr[n])[f"Precision@{K}"])
pred = scores_va[best] >= thr[best]
ConfusionMatrixDisplay.from_predictions(y_va, pred); plt.title(f"{best}, t={thr[best]:.3f}")
plt.tight_layout(); plt.savefig("confusion.png", dpi=150); plt.close()
from sklearn.inspection import permutation_importance
imp = permutation_importance(models[best], X_va, y_va, scoring="average_precision", n_repeats=10, random_state=SEED)
print("\n최고 모델:", best)
print(pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).round(3))
wrong = X_va.assign(actual=y_va, score=scores_va[best])[pred != y_va]
wrong.sort_values("score").to_csv("errors.csv", encoding="utf-8-sig")
