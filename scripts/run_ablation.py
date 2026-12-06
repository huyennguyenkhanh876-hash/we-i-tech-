#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Chạy chuỗi ablation theo đúng thứ tự rồi lập bảng tổng hợp.

Chuỗi = mọi file configs/<số>_<tên>.yaml không phải bước giao dịch, xếp theo số (1 → 4):
  1_so_sanh_mo_hinh       so sánh lần lượt từng mô hình (Naive, ARIMA, RNN, LSTM, LSTM tương đương, BiLSTM)
  2_them_chi_bao_ky_thuat thêm chỉ báo kỹ thuật, so với bước 1
  3_them_phai_sinh        thêm phái sinh VN30F1M, so với bước 2
  4_them_tin_tuc          thêm tin tức, so với bước 3
Mọi bước dùng chung giao thức trong configs/base.yaml (pipeline tự kiểm tra). Bước đã chạy xong được bỏ qua nhờ
dấu vân tay thiết kế (chỉ tính lại bảng). Thêm bước mới: tạo configs/5_them_<nhóm>.yaml với features = bước trước
+ nhóm mới, compare_with = bước trước, hyperparams_from = 1_so_sanh_mo_hinh.

    .venv\\Scripts\\python.exe scripts\\run_ablation.py                  # chạy cả chuỗi + bảng tổng hợp
    .venv\\Scripts\\python.exe scripts\\run_ablation.py --den 2          # chỉ bước 1–2
    .venv\\Scripts\\python.exe scripts\\run_ablation.py --chi-tong-hop   # không chạy, chỉ lập lại bảng tổng hợp
    .venv\\Scripts\\python.exe scripts\\run_ablation.py --budget reduced # mức reduced -> results_reduced/, tong_hop_ablation_reduced.md
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from run_experiment import _utf8_console, build_parser, resolve_results_dir, run_one, update_notebook  # noqa: E402
from vn30.config import load_config  # noqa: E402
from vn30.m2_4_du_bao.report import DISPLAY, df_to_md, wf_wins  # noqa: E402

OUT = REPO / "reports" / "ket_qua" / "tong_hop_ablation.md"


def _step_no(p: Path) -> int:
    """Số thứ tự bước từ tên file: '3_them_phai_sinh.yaml' -> 3, '5b_...' -> 5."""
    return int(re.match(r"\d+", p.name).group())


def ablation_chain() -> list[Path]:
    steps = []
    for p in sorted((REPO / "configs").glob("[0-9]*_*.yaml"), key=lambda p: (_step_no(p), p.name)):
        c = load_config(p)
        if c.get("pipeline") != "trading" and c.get("chuoi_ablation", True):
            steps.append(p)
    return steps


def ml_baselines() -> list[Path]:
    """Các bước baseline học máy (1b, 3b): chạy riêng, chỉ được đưa vào bảng tổng hợp."""
    return [p for p in sorted((REPO / "configs").glob("[0-9]*_*.yaml"), key=lambda p: (_step_no(p), p.name))
            if load_config(p).get("chuoi_ablation", True) is False]


def _run_dir(results: Path, name: str) -> Path | None:
    lock = results / name / "TEST_LOCK.json"
    if not lock.exists():
        return None
    rd = Path(json.loads(lock.read_text(encoding="utf-8"))["run_dir"])
    return rd if rd.exists() else results / name / rd.name


def _dm(rd: Path, a: str, b: str):
    dm = pd.read_csv(rd / "kiem_dinh_diebold_mariano.csv")
    r = dm[(dm["A"] == a) & (dm["B"] == b) & dm["loss"].str.startswith("|e|")]
    return float(r["p_value"].iloc[0]) if len(r) else float("nan")


def summarize(results: Path, steps: list[Path], budget: str = "full") -> str:
    md = ["# Tổng hợp ablation study" + ("" if budget == "full" else f" – mức {budget} computational budget"), "",
          "Mọi bước dùng chung giao thức (configs/base.yaml"
          + ("" if budget == "full" else f" + configs/budget/{budget}.yaml") + "): cùng tập nến Test 01/01–29/05/2026, cùng Validation, "
          "cùng khung train, cùng seed, cùng 4 cửa sổ walk-forward. Bước 2–4 dùng đúng tham số BiLSTM đã khóa ở bước 1 "
          "và chỉ thêm MỘT nhóm đặc trưng so với bước liền trước. Kết luận theo quy tắc chốt trước: MAE thấp hơn + "
          "Diebold–Mariano p < 0,05 + thắng đa số cửa sổ walk-forward.", ""]
    first = load_config(steps[0])
    rd1 = _run_dir(results, first["experiment"])
    if rd1 is not None:
        s = pd.read_csv(rd1 / "tong_hop_chi_so_test.csv")
        rows = []
        for _, r in s.iterrows():
            m = r["model"]
            rows.append({"Mô hình": DISPLAY.get(m, m), "MAE": f"{r['MAE_mean']:.4f}" +
                         (f" ± {r['MAE_std']:.4f}" if pd.notna(r["MAE_std"]) else ""),
                         "DA (%)": "—" if pd.isna(r["DA_mean"]) else f"{r['DA_mean']:.2f}",
                         "Δ MAE so với Naive (%)": "—" if m == "Naive" else f"{r['dMAE_vs_Naive_pct']:+.2f}",
                         "DM p so với Naive": "—" if m == "Naive" else f"{_dm(rd1, m, 'Naive'):.4f}"})
        md += ["## 1. So sánh lần lượt từng mô hình (bước 1, cùng đặc trưng giá OHLCV, cùng lưới tham số)", "",
               df_to_md(pd.DataFrame(rows)), ""]
    rows = []
    for p in steps:
        c = load_config(p)
        rd = _run_dir(results, c["experiment"])
        if rd is None:
            rows.append({"Bước": c.get("label"), "Đặc trưng": " + ".join(c["features"]), "MAE BiLSTM": "chưa chạy"})
            continue
        s = pd.read_csv(rd / "tong_hop_chi_so_test.csv").set_index("model")
        n_feat = len(json.loads((rd / "run_info.json").read_text(encoding="utf-8"))["feature_names"])
        row = {"Bước": c.get("label"), "Đặc trưng": f"{' + '.join(c['features'])} ({n_feat} cột)",
               "MAE BiLSTM": f"{s.loc['BiLSTM', 'MAE_mean']:.4f} ± {s.loc['BiLSTM', 'MAE_std']:.4f}",
               "DA (%)": f"{s.loc['BiLSTM', 'DA_mean']:.2f}",
               "Δ MAE so với bước trước (%)": "—", "DM p so với bước trước": "—", "Thắng walk-forward": "—"}
        if "BASE" in s.index:
            row["Δ MAE so với bước trước (%)"] = \
                f"{(s.loc['BASE', 'MAE_mean'] - s.loc['BiLSTM', 'MAE_mean']) / s.loc['BASE', 'MAE_mean'] * 100:+.2f}"
            row["DM p so với bước trước"] = f"{_dm(rd, 'BiLSTM', 'BASE'):.4f}"
            wf = rd / "walk_forward_tong_hop.csv"
            if wf.exists():
                w, n = wf_wins(pd.read_csv(wf), "BiLSTM", "BASE")
                row["Thắng walk-forward"] = f"{w}/{n}"
        concl = [ln for ln in (rd / "KET_LUAN.txt").read_text(encoding="utf-8").splitlines()
                 if ln.startswith("KẾT LUẬN")]
        row["Kết luận"] = concl[-1].replace("KẾT LUẬN: ", "") if concl else ""
        rows.append(row)
    md += ["## 2. Thêm lần lượt từng nhóm đặc trưng (BiLSTM)", "", df_to_md(pd.DataFrame(rows).fillna("")), ""]
    rows = []
    for p in ml_baselines():
        c = load_config(p)
        rd = _run_dir(results, c["experiment"])
        if rd is None:
            continue
        s = pd.read_csv(rd / "tong_hop_chi_so_test.csv").set_index("model")
        wf = pd.read_csv(rd / "walk_forward_tong_hop.csv") if (rd / "walk_forward_tong_hop.csv").exists() else None
        for m in [x for x in s.index if x not in ("Naive", "BASE")]:
            w, n = wf_wins(wf, m, "BASE")
            rows.append({"Bước": c.get("label"), "Mô hình": DISPLAY.get(m, m),
                         "MAE": f"{s.loc[m, 'MAE_mean']:.4f} ± {s.loc[m, 'MAE_std']:.4f}",
                         "DA (%)": f"{s.loc[m, 'DA_mean']:.2f}",
                         "Δ MAE so với Naive (%)": f"{s.loc[m, 'dMAE_vs_Naive_pct']:+.2f}",
                         "DM p so với Naive": f"{_dm(rd, m, 'Naive'):.4f}",
                         "MAE BiLSTM cùng đặc trưng": f"{s.loc['BASE', 'MAE_mean']:.4f}" if "BASE" in s.index else "—",
                         "DM p so với BiLSTM": f"{_dm(rd, m, 'BASE'):.4f}",
                         "Thắng BiLSTM walk-forward": f"{w}/{n}"})
    if rows:
        md += ["## 3. Baseline học máy (LightGBM, Random Forest; cùng đặc trưng, cùng tập nến với BiLSTM)", "",
               df_to_md(pd.DataFrame(rows)), ""]
    return "\n".join(md)


def main():
    _utf8_console()
    ap = build_parser()
    ap.description = "Chạy chuỗi ablation (bước 1 → 4) và lập bảng tổng hợp."
    for act in ap._actions:
        if act.dest == "config":
            act.required, act.help = False, "(không dùng ở script này)"
    ap.add_argument("--den", type=int, help="chỉ chạy đến bước số này")
    ap.add_argument("--chi-tong-hop", action="store_true", help="không chạy, chỉ lập lại bảng tổng hợp")
    a = ap.parse_args()
    resolve_results_dir(a)
    out = OUT if a.budget == "full" else OUT.with_name(f"tong_hop_ablation_{a.budget}.md")
    steps = [p for p in ablation_chain() if a.den is None or _step_no(p) <= a.den]
    print("Chuỗi ablation:", " -> ".join(p.stem for p in steps))
    if not a.chi_tong_hop:
        for p in steps:
            print("=" * 100, f"\n{p.stem}")
            run_one(str(p), a)
    if a.quick:
        print("Chế độ thử: không lập bảng tổng hợp.")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(summarize(Path(a.results_dir), steps, a.budget), encoding="utf-8")
    print(f"Đã lập bảng tổng hợp: {out}")
    if not a.chi_tong_hop and not a.no_notebook and a.budget == "full":
        update_notebook()


if __name__ == "__main__":
    main()
