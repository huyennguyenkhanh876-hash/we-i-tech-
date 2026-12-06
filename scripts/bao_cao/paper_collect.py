"""Gom mọi con số cho bản thảo từ các lần chạy chính thức (TEST_LOCK) và vẽ hình 600 dpi."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

repo, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
res = repo / "results"
# Khóa = số bước của môđun 2.4; nhãn tiếng Anh dùng trong hình của bài báo.
STEP = {1: '1_so_sanh_mo_hinh', 2: '2_them_chi_bao_ky_thuat', 3: '3_them_phai_sinh', 4: '4_them_tin_tuc'}
LABEL = {1: "Step 1 (OHLCV)", 2: "Step 2 (+technical)", 3: "Step 3 (+futures)", 4: "Step 4 (+sentiment)"}
EXPS = list(STEP)
rd = {e: Path(json.loads((res / STEP[e] / "TEST_LOCK.json").read_text(encoding="utf-8"))["run_dir"]) for e in EXPS}
D = {"run_dirs": {e: str(p) for e, p in rd.items()}}

for e in EXPS:
    s = pd.read_csv(rd[e] / "tong_hop_chi_so_test.csv").set_index("model")
    D[f"summary_buoc{e}"] = s.to_dict(orient="index")
    dm = pd.read_csv(rd[e] / "kiem_dinh_diebold_mariano.csv")
    dm = dm[dm["loss"].str.startswith("|e|")]
    D[f"dm_buoc{e}"] = {f"{a}|{b}": {"p": float(p), "stat": float(st), "diff": float(md)}
                    for a, b, p, st, md in zip(dm["A"], dm["B"], dm["p_value"], dm["DM_stat"], dm["mean_diff"])}
    dms = pd.read_csv(rd[e] / "kiem_dinh_diebold_mariano.csv")
    dms = dms[dms["loss"].str.startswith("e^2")]
    D[f"dm_sq_buoc{e}"] = {f"{a}|{b}": float(p) for a, b, p in zip(dms["A"], dms["B"], dms["p_value"])}
    bi = pd.read_csv(rd[e] / "kiem_dinh_nhi_thuc_DA.csv").set_index("model")
    D[f"binom_buoc{e}"] = bi.to_dict(orient="index")
    wf = pd.read_csv(rd[e] / "walk_forward_tong_hop.csv")
    D[f"wf_buoc{e}"] = wf.to_dict(orient="records")
    t = pd.read_csv(rd[e] / "thong_tin_train_cuoi.csv")
    D[f"params_buoc{e}"] = t.groupby("model")["n_params"].first().to_dict()
    D[f"hp_buoc{e}"] = json.loads((rd[e] / "tham_so_da_chon.json").read_text(encoding="utf-8"))
    info = json.loads((rd[e] / "run_info.json").read_text(encoding="utf-8"))
    D[f"features_buoc{e}"] = info["feature_names"]

# Sai số theo nhóm giờ trong phiên (Test)
def bucket(ts):
    m = ts.dt.hour * 60 + ts.dt.minute
    return np.select([m <= 615, m <= 690, m <= 870], ["09:20-10:15", "10:20-11:25", "13:00-14:30"],
                     default="14:45 (ATC)")


hours = {}
for e in EXPS:
    rec = pd.read_csv(rd[e] / "du_bao_tung_nen_tat_ca.csv.gz", parse_dates=["Date"])
    rec = rec[rec["split"] == "test"].copy()
    rec["b"] = bucket(rec["Date"])
    rec["ae"] = (rec["pred_close"] - rec["actual_close"]).abs()
    t = rec.groupby(["b", "model", "seed"])["ae"].mean().groupby(["b", "model"]).mean().unstack("model")
    hours[e] = t
    if e == 1:
        n = rec[rec["model"] == "Naive"].groupby("b").size()
        D["hour_counts"] = n.to_dict()
H = pd.DataFrame({"Naive": hours[1]["Naive"], **{LABEL[e]: hours[e]["BiLSTM"] for e in EXPS},
                  "LSTM (Step 1)": hours[1]["LSTM"]})
D["hours"] = H.to_dict(orient="index")

# Dữ liệu
spot = pd.read_csv(repo / "data/raw/VN30_Spot_5m_Phase2_2023_2026.csv", parse_dates=["Date"])
D["n_candles"] = len(spot)
D["n_sessions"] = int(spot["Date"].dt.normalize().nunique())
news = pd.read_csv(repo / "data/raw/cafef_financial_news.csv", usecols=["published_at"], parse_dates=["published_at"])
D["n_news_2023_2026"] = int((news["published_at"] >= "2023-01-01").sum())

json.dump(D, open(out_dir / "paper_numbers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

# ---------------- Hình
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, RED = "#3B6EA5", "#D9822B", "#8C8C8C", "#B03A2E"

# Hình 1: MAE trên Test
labels, vals, errs, cols = [], [], [], []
s1 = D["summary_buoc1"]
for m, lab in [("ARIMA", "ARIMA"), ("RNN", "RNN"), ("LSTM", "LSTM"), ("LSTM_matched", "LSTM\n(matched)"),
               ("BiLSTM", "BiLSTM\n(Step 1)")]:
    labels.append(lab); vals.append(s1[m]["MAE_mean"]); errs.append(0 if np.isnan(s1[m]["MAE_std"]) else s1[m]["MAE_std"])
    cols.append(GREY if m != "BiLSTM" else BLUE)
for e, lab in [(2, "Step 2\n+technical"), (3, "Step 3\n+futures"), (4, "Step 4\n+sentiment")]:
    b = D[f"summary_buoc{e}"]["BiLSTM"]
    labels.append(lab); vals.append(b["MAE_mean"]); errs.append(b["MAE_std"]); cols.append(BLUE)
naive = s1["Naive"]["MAE_mean"]
fig, ax = plt.subplots(figsize=(6.3, 2.8))
x = np.arange(len(vals))
ax.bar(x, vals, yerr=errs, capsize=3, color=cols, width=0.65, edgecolor="none")
ax.axhline(naive, color=RED, linestyle="--", linewidth=1, label=f"Random walk (Naive), MAE = {naive:.4f}")
ax.set_xticks(x, labels)
ax.set_ylim(min(vals) * 0.985, max(vals + [naive]) * 1.006)
ax.set_ylabel("Test MAE (VN30 points)")
ax.legend(loc="upper right", frameon=False, fontsize=8)
ax.set_ylim(min(vals) * 0.985, max(vals + [naive]) * 1.011)
for i, v in enumerate(vals):
    y = v + errs[i] + 0.0012
    if naive - 0.006 < y < naive + 0.001:          # nhãn sẽ chạm đường Naive: đặt ngay trên đường
        y = naive + 0.0008
    ax.text(i, y, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
fig.tight_layout()
fig.savefig(out_dir / "fig1_test_mae.png", dpi=600)
plt.close(fig)

# Hình 2: cải thiện so với Naive theo nhóm giờ
order = ["09:20-10:15", "10:20-11:25", "13:00-14:30", "14:45 (ATC)"]
fig, ax = plt.subplots(figsize=(6.3, 2.8))
w = 0.2
palette = ["#9DB4D3", "#6C8EBF", BLUE, "#1F3B5C"]
for k, e in enumerate(EXPS):
    imp = [(H.loc[b, "Naive"] - H.loc[b, LABEL[e]]) / H.loc[b, "Naive"] * 100 for b in order]
    ax.bar(np.arange(4) + (k - 1.5) * w, imp, width=w, color=palette[k], label=LABEL[e])
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(np.arange(4), [f"{b}\n(n = {D['hour_counts'][b]:,})" for b in order])
ax.set_ylabel("MAE reduction vs. Naive (%)")
ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(out_dir / "fig2_intraday.png", dpi=600)
plt.close(fig)

# Hình 3: walk-forward
wf1 = pd.DataFrame(D["wf_buoc1"])
folds = list(dict.fromkeys(wf1["fold"]))
nv = wf1[wf1["model"] == "Naive"].set_index("fold")["MAE_mean"]
fig, ax = plt.subplots(figsize=(6.3, 2.6))
fl = ["Q3-2025", "Q4-2025", "Q1-2026", "Q2-2026*"]
for k, e in enumerate(EXPS):
    w_ = pd.DataFrame(D[f"wf_buoc{e}"])
    b = w_[w_["model"] == "BiLSTM"].set_index("fold")["MAE_mean"]
    ax.plot(fl, [(nv[f] - b[f]) / nv[f] * 100 for f in folds], marker="o", markersize=4, color=palette[k],
            label=LABEL[e], linewidth=1.2)
ax.axhline(0, color="black", linewidth=0.6)
ax.set_ylabel("MAE reduction vs. Naive (%)")
ax.legend(ncol=2, frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(out_dir / "fig3_walkforward.png", dpi=600)
plt.close(fig)
print("ok", list(D.keys())[:5])
