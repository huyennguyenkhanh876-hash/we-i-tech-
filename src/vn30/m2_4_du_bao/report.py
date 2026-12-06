"""Bảng kết quả (đúng mẫu mục 4 của báo cáo tiến độ), kết luận theo quy tắc chốt trước, xuất docx/csv/md."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vn30.m2_4_du_bao.models import BASE, DETERMINISTIC, REPORT_ORDER, TREE_MODELS
from vn30.utils import hp_key, log

DISPLAY = {
    "Naive": "Naive (giữ nguyên giá)",
    "ARIMA": "ARIMA",
    "RNN": "RNN",
    "LSTM": "LSTM",
    "LSTM_matched": "LSTM tương đương tham số BiLSTM",
    "BiLSTM": "BiLSTM",
    "LightGBM": "LightGBM",
    "RandomForest": "Random Forest",
}
NOTES = {
    "Naive": "Mốc tham chiếu",
    "ARIMA": "Baseline thống kê",
    "RNN": "Baseline học sâu",
    "LSTM": "Baseline học sâu",
    "LSTM_matched": "Kiểm soát số tham số",
    "LightGBM": "Baseline học máy",
    "RandomForest": "Baseline học máy",
    BASE: "Thí nghiệm liền trước (mốc ablation)",
}


def label(model: str, exp_label: str, base_label: str | None = None) -> str:
    """exp_label / base_label: tên hiển thị của bước đang chạy / bước làm mốc (khóa `label` trong configs)."""
    if model == "BiLSTM":
        return f"BiLSTM ({exp_label})"
    if model == BASE:
        return f"BiLSTM ({base_label})"
    return DISPLAY[model]


def _fmt(mean, std, nd, deterministic):
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "—"
    if deterministic or std is None or np.isnan(std):
        return f"{mean:.{nd}f}"
    return f"{mean:.{nd}f} ± {std:.{nd}f}"


def results_table(summary: pd.DataFrame, best_hp: dict, arima_order, exp_label: str,
                  base_label: str | None = None, base_note: str | None = None) -> pd.DataFrame:
    rows = []
    mae = summary.set_index("model")["MAE_mean"]
    for _, r in summary.iterrows():
        m = r["model"]
        det = m in DETERMINISTIC
        name = label(m, exp_label, base_label) + (f"{tuple(arima_order)}" if m == "ARIMA" else "")
        note = ("Bước đang xét" if BASE in mae else "Mô hình chính") if m == "BiLSTM" else \
            (base_note or NOTES[m]) if m == BASE else NOTES[m]
        if m in best_hp:
            note += f"; {hp_key(best_hp[m])}"
        if m == "BiLSTM" and BASE in mae:
            note += f"; Δ MAE so với bước trước: {(mae[BASE] - mae['BiLSTM']) / mae[BASE] * 100:+.2f}%"
        rows.append({"Mô hình": name, "Số seed": "— (tất định)" if det else str(int(r["n_seeds"])),
                     "MAE": _fmt(r["MAE_mean"], r["MAE_std"], 4, det),
                     "RMSE": _fmt(r["RMSE_mean"], r["RMSE_std"], 4, det),
                     "MAPE (%)": _fmt(r["MAPE_mean"], r["MAPE_std"], 4, det),
                     "DA (%)": _fmt(r["DA_mean"], r["DA_std"], 2, det),
                     "Δ MAE so với Naive (%)": "—" if m == "Naive" else f"{r['dMAE_vs_Naive_pct']:+.2f}",
                     "Ghi chú": note})
    return pd.DataFrame(rows)


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(lines)


def wf_wins(wf_summ, a: str, b: str):
    if wf_summ is None or wf_summ.empty:
        return 0, 0
    p = wf_summ.pivot(index="fold", columns="model", values="MAE_mean")
    if a not in p or b not in p:
        return 0, 0
    p = p[[a, b]].dropna()
    return int((p[a] < p[b]).sum()), int(len(p))


def _three_conditions(a, b, mae, dm_row, wf_summ, alpha, name_a, name_b):
    c1 = mae[a] < mae[b]
    r = dm_row(a, b)
    c2 = bool(r is not None and r["p_value"] < alpha and r["mean_diff"] < 0)
    w, n = wf_wins(wf_summ, a, b)
    c3 = n > 0 and w > n / 2
    p_txt = f"{r['p_value']:.4f}" if r is not None else "n/a"
    line = (f"{name_a} so với {name_b}: (1) MAE {mae[a]:.4f} vs {mae[b]:.4f} -> {'ĐẠT' if c1 else 'KHÔNG'}; "
            f"(2) DM p = {p_txt} -> {'ĐẠT' if c2 else 'KHÔNG'}; "
            f"(3) thắng {w}/{n} cửa sổ walk-forward -> {'ĐẠT' if c3 else 'KHÔNG'}.")
    reverse = r is not None and r["p_value"] < alpha and r["mean_diff"] > 0
    return c1 and c2 and c3, reverse, line


def conclude(summary: pd.DataFrame, dm: pd.DataFrame, wf_summ, alpha: float, exp_label: str,
             base_label: str | None = None) -> list[str]:
    mae = summary.set_index("model")["MAE_mean"]

    def dm_row(a, b):
        if dm.empty:
            return None
        r = dm[(dm["A"] == a) & (dm["B"] == b) & (dm["loss"].str.startswith("|e|"))]
        return r.iloc[0] if len(r) else None

    rule = [f"  (2) Diebold-Mariano (sai số tuyệt đối, Newey-West) có p < {alpha} và mô hình mới có sai số nhỏ hơn;",
            "  (3) MAE thấp hơn ở đa số (> một nửa) cửa sổ walk-forward.", ""]
    lines = []
    if "BiLSTM" in mae and "LSTM" in mae:
        lines += ["QUY TẮC (chốt trước khi chạy Test): BiLSTM mạnh hơn LSTM khi đạt CẢ BA điều kiện, so với cả "
                  "LSTM và LSTM tương đương tham số:", "  (1) MAE trung bình trên Test thấp hơn;"] + rule
        verdict, reverse = True, False
        for b in ("LSTM", "LSTM_matched"):
            if b not in mae:
                verdict = False
                continue
            ok, rev, line = _three_conditions("BiLSTM", b, mae, dm_row, wf_summ, alpha, "BiLSTM", DISPLAY[b])
            verdict &= ok
            reverse |= rev and b == "LSTM"
            lines.append(line)
        lines.append("")
        lines.append("KẾT LUẬN: BiLSTM mạnh hơn LSTM (đạt cả ba điều kiện)." if verdict else
                     "KẾT LUẬN: LSTM có sai số nhỏ hơn BiLSTM một cách có ý nghĩa thống kê." if reverse else
                     "KẾT LUẬN: Không khác biệt có ý nghĩa giữa BiLSTM và LSTM.")
    if "BiLSTM" in mae and BASE in mae:
        new, old = label("BiLSTM", exp_label), label(BASE, exp_label, base_label)
        lines += [f"QUY TẮC ABLATION (chốt trước khi chạy Test): nhóm đặc trưng mới của [{exp_label}] có đóng "
                  f"góp khi BiLSTM [{exp_label}] đạt CẢ BA điều kiện so với BiLSTM [{base_label}] "
                  "(cùng tham số, cùng seed, cùng tập nến):", "  (1) MAE trung bình trên Test thấp hơn;"] + rule
        ok, rev, line = _three_conditions("BiLSTM", BASE, mae, dm_row, wf_summ, alpha, new, old)
        lines += [line, "",
                  f"KẾT LUẬN: Nhóm đặc trưng mới của [{exp_label}] có đóng góp (đạt cả ba điều kiện)." if ok else
                  f"KẾT LUẬN: Thêm nhóm đặc trưng mới làm sai số TĂNG có ý nghĩa so với [{base_label}]." if rev else
                  f"KẾT LUẬN: Không khác biệt có ý nghĩa giữa [{exp_label}] và [{base_label}]."]
    trees = [m for m in TREE_MODELS if m in mae]
    if trees:
        lines += ["QUY TẮC (chốt trước khi chạy Test): mô hình học máy A tốt hơn mô hình B khi đạt CẢ BA điều kiện:",
                  "  (1) MAE trung bình trên Test thấp hơn;"] + rule
        for m in trees:
            for b in ("Naive", BASE):
                if b not in mae:
                    continue
                name_b = label(b, exp_label, base_label)
                ok, rev, line = _three_conditions(m, b, mae, dm_row, wf_summ, alpha, DISPLAY[m], name_b)
                lines += [line,
                          f"KẾT LUẬN: {DISPLAY[m]} tốt hơn {name_b} (đạt cả ba điều kiện)." if ok else
                          f"KẾT LUẬN: {DISPLAY[m]} có sai số LỚN hơn {name_b} một cách có ý nghĩa." if rev else
                          f"KẾT LUẬN: Không khác biệt có ý nghĩa giữa {DISPLAY[m]} và {name_b}.", ""]
    r = dm_row("BiLSTM", "Naive")
    if r is not None:
        better = r["p_value"] < alpha and r["mean_diff"] < 0
        lines.append(f"So với Naive: MAE BiLSTM {mae['BiLSTM']:.4f} vs Naive {mae['Naive']:.4f}, DM p = "
                     f"{r['p_value']:.4f} -> " + ("BiLSTM tốt hơn Naive có ý nghĩa." if better
                                                  else "BiLSTM chưa tốt hơn Naive một cách có ý nghĩa."))
    return lines


def write_outputs(run_dir: Path, cfg: dict, data, table, summary, ps_test, ps_val, dm, mc, bi, wf_summ,
                  conclusion, best_hp, arima_order, exp_label: str, base_label: str | None = None,
                  hp_label: str | None = None):
    lab = lambda m: label(m, exp_label, base_label)  # noqa: E731
    table.to_csv(run_dir / "BANG_KET_QUA.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(run_dir / "tong_hop_chi_so_test.csv", index=False, encoding="utf-8-sig")
    ps_test.to_csv(run_dir / "chi_so_tung_seed_test.csv", index=False, encoding="utf-8-sig")
    ps_val.to_csv(run_dir / "chi_so_tung_seed_val.csv", index=False, encoding="utf-8-sig")
    dm.to_csv(run_dir / "kiem_dinh_diebold_mariano.csv", index=False, encoding="utf-8-sig")
    mc.to_csv(run_dir / "kiem_dinh_mcnemar.csv", index=False, encoding="utf-8-sig")
    bi.to_csv(run_dir / "kiem_dinh_nhi_thuc_DA.csv", index=False, encoding="utf-8-sig")
    if wf_summ is not None and not wf_summ.empty:
        wf_summ.to_csv(run_dir / "walk_forward_tong_hop.csv", index=False, encoding="utf-8-sig")
    (run_dir / "KET_LUAN.txt").write_text("\n".join(conclusion), encoding="utf-8")

    n_test = int(summary["n_candles"].iloc[0])
    caption = (f"{exp_label} — đặc trưng: {', '.join(cfg['features'])}. Tập Test: {data.bounds[1]} đến trước "
               f"{data.bounds[2]}, {n_test:,} nến (không gồm nến đầu phiên), mọi mô hình chấm trên cùng tập nến. Học "
               f"sâu: trung bình ± độ lệch chuẩn qua {len(cfg['seeds']['final'])} seed (trung bình chỉ số, không phải "
               f"trung bình dự báo). DA bỏ các nến giá không đổi. Δ = (MAE_mốc − MAE_mô hình) / MAE_mốc × 100%, "
               f"dương là MAE giảm.")
    md = [f"# Bảng kết quả – {exp_label}", "", caption, "", df_to_md(table), "", "## Kết luận", ""] + conclusion
    (run_dir / "BANG_KET_QUA.md").write_text("\n".join(md), encoding="utf-8")

    try:
        from docx import Document
        from docx.enum.section import WD_ORIENT
        from docx.shared import Pt
    except ImportError:
        log("Chưa có python-docx nên chỉ xuất CSV/Markdown. Cài bằng: pip install python-docx")
        return
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(11)
    doc.add_heading(f"Bảng kết quả – {exp_label}", level=1)
    doc.add_paragraph(caption)

    def add_table(df):
        t = doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Table Grid"
        for i, c in enumerate(df.columns):
            t.rows[0].cells[i].text = str(c)
            for run in t.rows[0].cells[i].paragraphs[0].runs:
                run.bold = True
        for _, r in df.iterrows():
            cells = t.add_row().cells
            for i, c in enumerate(df.columns):
                v = r[c]
                cells[i].text = f"{v:.4f}" if isinstance(v, float) else str(v)

    add_table(table)
    if conclusion:
        doc.add_heading("Kết luận theo quy tắc chốt trước", level=2)
        for line in conclusion:
            if line.strip():
                doc.add_paragraph(line)
    if not dm.empty:
        doc.add_heading("Kiểm định Diebold–Mariano (sai số tuyệt đối, Newey–West)", level=2)
        d = dm[dm["loss"].str.startswith("|e|")][["A", "B", "DM_stat", "p_value", "mean_diff", "so_cap_seed",
                                                  "so_cap_seed_A_tot_hon_p<alpha"]].copy()
        d["A"], d["B"] = d["A"].map(lab), d["B"].map(lab)
        add_table(d)
    if not mc.empty:
        doc.add_heading("Kiểm định McNemar cho DA (theo cặp seed)", level=2)
        x = mc.copy()
        x["A"], x["B"] = x["A"].map(lab), x["B"].map(lab)
        add_table(x)
    if not bi.empty:
        doc.add_heading("Kiểm định nhị thức DA so với 50%", level=2)
        x = bi.copy()
        x["model"] = x["model"].map(lab)
        add_table(x)
    if wf_summ is not None and not wf_summ.empty:
        doc.add_heading("Walk-forward: MAE trung bình theo cửa sổ", level=2)
        p = wf_summ.pivot(index="fold", columns="model", values="MAE_mean")
        p = p[[m for m in REPORT_ORDER if m in p.columns]]
        p.columns = [lab(m) for m in p.columns]
        add_table(p.reset_index().rename(columns={"fold": "Cửa sổ Test"}))
    doc.add_heading("Tham số mô hình", level=2)
    if cfg.get("hyperparams_from"):
        doc.add_paragraph(f"Không chọn lại tham số: dùng đúng tham số đã chốt của [{hp_label}].")
    if arima_order is not None:
        doc.add_paragraph(f"ARIMA: order {tuple(arima_order)} trên log-return trong phiên, có hằng số.")
    for m, hp in best_hp.items():
        doc.add_paragraph(f"{lab(m)}: {hp_key(hp)}")
    doc.save(run_dir / "BANG_KET_QUA.docx")
    log(f"Đã xuất {run_dir / 'BANG_KET_QUA.docx'}")
