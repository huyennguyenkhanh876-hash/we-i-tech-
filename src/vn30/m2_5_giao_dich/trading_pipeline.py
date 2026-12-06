"""Bước 5: mô hình cho sản phẩm + chiến lược giao dịch, đánh giá trên tập Test MỚI chưa ai nhìn (01/06/2026 trở đi).

So với bước 1–4, bước này thêm:
  - chia Validation thành 3 đoạn: Val-ES (dừng sớm) / Val-Calibration (Spot→F1M) / Val-Strategy (chọn ngưỡng z);
  - chọn đặc trưng bằng Random Forest chỉ trên Train (feature_selection.py);
  - tín hiệu BUY/HOLD/SELL có ngưỡng chi phí, backtest F1M có phí + trượt giá + thuế, so với EMA/Buy&Hold/NoTrade;
  - xuất gói mô hình (bundle.py).
Giữ kỷ luật của bước 1–4: tham số BiLSTM khóa từ bước 1, nhiều seed, TEST_LOCK, kiểm định thống kê, quy tắc kết luận chốt
trước (configs/5_giao_dich_f1m.yaml, mục rules), và THỨ TỰ: mọi lựa chọn được ghi ra file trước khi đụng tới Test.

Các bước:
  1. Chọn đặc trưng bằng RF trên Train.
  2. Train BiLSTM_sel (đặc trưng đã chọn) và BiLSTM_full (mọi ứng viên) với tham số bước 1, nhiều seed; dừng sớm theo Val-ES.
  3. Chọn biến thể theo MAE Val-ES (dự báo trung bình các seed).
  4. Calibration Spot→F1M trên Val-Cal; chọn z trên Val-Strategy; ghi lua_chon_truoc_test.json.
  5. Chấm Test: dự báo (MAE, DA, Diebold–Mariano so với Naive) và chiến lược (so chuẩn, độ nhạy chi phí, hoán vị).
  6. Kết luận theo quy tắc chốt trước; xuất bảng, báo cáo docx và gói mô hình.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from vn30.m2_5_giao_dich.bundle import export_bundle
from vn30.m2_2_du_lieu.data import SplitData, load_prices
from vn30.m2_4_du_bao.feature_selection import select_features
from vn30.m2_2_du_lieu.features import build_features, feature_versions
from vn30.m2_2_du_lieu.features.futures import load_futures
from vn30.m2_4_du_bao.metrics import compute_metrics
from vn30.m2_4_du_bao.models import build_model
from vn30.m2_4_du_bao.pipeline import guard_test_lock
from vn30.m2_4_du_bao.report import df_to_md
from vn30.m2_4_du_bao.stats_tests import diebold_mariano
from vn30.m2_5_giao_dich.strategy import (backtest, benchmark_signals, execution_table, fit_calibration, make_signals,
                       permutation_pvalue)
from vn30.m2_4_du_bao.train import predict_scaled, train_model
from vn30.utils import git_commit, log, md5, set_log_file

SEGMENTS = ["val_es", "val_cal", "val_strategy", "test"]
SEG_VN = {"val_es": "Val-ES", "val_cal": "Val-Calibration", "val_strategy": "Val-Strategy", "test": "Test"}


def _segment(dates: pd.Series, sp: dict) -> np.ndarray:
    d = pd.to_datetime(dates)
    b = [pd.Timestamp(sp[k]) for k in ("train_end", "val_end", "cal_end", "strategy_end", "test_end")]
    return np.select([(d >= b[0]) & (d < b[1]), (d >= b[1]) & (d < b[2]), (d >= b[2]) & (d < b[3]),
                      (d >= b[3]) & (d < b[4])], SEGMENTS, default="train")


def _locked_hp(results_root: Path, src: str) -> dict:
    """Tham số BiLSTM đã khóa (TEST_LOCK) của bước `src` (khóa hyperparams_from trong cấu hình)."""
    lock = results_root / src / "TEST_LOCK.json"
    if not lock.exists():
        raise SystemExit(f"Không thấy {lock}: bước này dùng tham số BiLSTM đã khóa của {src}.")
    return json.loads(lock.read_text(encoding="utf-8"))["best_hp"]["BiLSTM"]


def design_fingerprint(cfg: dict, df: pd.DataFrame, hp: dict) -> str:
    """Dấu vân tay thiết kế của bước giao dịch: cấu hình + dữ liệu (đến hết Test) + phiên bản đặc trưng + tham số."""
    data_fp = {"rows": len(df), "first": str(df["Date"].min()), "last": str(df["Date"].max()),
               "close_sum": round(float(df["Close"].sum()), 2)}
    design = {k: cfg.get(k) for k in ("experiment", "pipeline", "data", "split", "features", "exclude_features",
                                       "feature_selection", "variants", "train", "seeds", "trading", "rules",
                                       "is_quick")}
    design["experiment"] = cfg.get("id", cfg["experiment"])   # mã cố định: đổi tên bước không đổi dấu vân tay
    if cfg.get("cross_day_window"):                  # chỉ thêm khi bật, để dấu vân tay của bước 5 gốc không đổi
        design["cross_day_window"] = True
    return md5({"design": design, "data": data_fp, "features": feature_versions(cfg["features"]), "hp": hp})


def _predict(model, data: SplitData, split: str, L: int, device):
    X, lengths, _ = data.windows(split, L)
    p = predict_scaled(model, torch.from_numpy(X).to(device), torch.from_numpy(lengths)).cpu().numpy()
    return p.astype(float) * data.y_std + data.y_mean


def _metrics_rows(frame: pd.DataFrame, label: str):
    rows = []
    for seg, g in frame.groupby("segment", sort=False):
        m = compute_metrics(g["actual_close"], g["pred_close"], g["prev_close"], has_direction=(label != "Naive"))
        rows.append({"model": label, "segment": seg, **m})
    return rows


def run_trading(cfg: dict, data_dir: Path, results_root: Path, repo_root: Path,
                force_rerun_test: bool = False, device_pref: str = "auto"):
    exp, quick = cfg["experiment"], bool(cfg.get("is_quick"))
    sp, tc, rules = cfg["split"], cfg["trading"], cfg["rules"]
    device = torch.device("cuda" if device_pref in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    df = load_prices(Path(data_dir) / cfg["data"]["prices"])
    df = df[df["Date"] < pd.Timestamp(sp["test_end"])].reset_index(drop=True)
    feats_all, names_all = build_features(df, cfg["features"], cfg, Path(data_dir))
    keep = [i for i, n in enumerate(names_all) if n not in set(cfg.get("exclude_features", []))]
    feats_raw, names = feats_all[:, keep], [names_all[i] for i in keep]
    hp = _locked_hp(Path(results_root), cfg["hyperparams_from"])
    if cfg.get("hp_override"):                       # biến thể: chỉ đổi đúng các tham số ghi ở đây, còn lại giữ khóa bước 1
        hp = {**hp, **cfg["hp_override"]}
    cross_day = bool(cfg.get("cross_day_window", False))

    fp = design_fingerprint(cfg, df, hp)
    exp_dir = Path(results_root) / exp
    run_dir = exp_dir / (("quick_" if quick else "run_") + fp)
    run_dir.mkdir(parents=True, exist_ok=True)
    set_log_file(run_dir / "nhat_ky.txt")
    commit = git_commit(repo_root)
    log("=" * 80)
    log(f"{cfg.get('label', exp)} | {cfg.get('description', '')}")
    log(f"Thiết bị: {device} | chế độ thử: {quick} | commit: {commit} | kết quả: {run_dir}")
    with open(run_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    log(f"Dữ liệu: {len(df):,} nến, {df['day'].nunique()} phiên, {df['Date'].min()} -> {df['Date'].max()}")
    log(f"Tham số BiLSTM khóa từ bước 1: {hp}")

    # ------------------------------------------------------------------ Bước 1: chọn đặc trưng (chỉ Train)
    log(f"BƯỚC 1: chọn đặc trưng bằng Random Forest trên Train (< {sp['train_end']}); "
        f"{len(names)} cột, cố định nhóm {cfg['feature_selection']['fixed_groups']}")
    sel_path = run_dir / "chon_dac_trung_RF.csv"
    if sel_path.exists():
        summ = pd.read_csv(sel_path)
        selected = [n for n in names if n in set(summ.loc[summ["selected"], "feature"])]
    else:
        selected, summ, imp = select_features(df, feats_raw, names, sp["train_end"], cfg["feature_selection"], log)
        summ.to_csv(sel_path, index=False, encoding="utf-8-sig")
        imp.to_csv(run_dir / "chon_dac_trung_RF_tung_fold.csv", index=False, encoding="utf-8-sig")
    log(f"  Chọn {len(selected)}/{len(names)} cột: {', '.join(selected)}")
    variants = {"BiLSTM_sel": selected, "BiLSTM_full": names}

    # ------------------------------------------------------------------ Bước 2: train + dự báo
    if not quick:
        lock_fp = md5({"design": fp, "hp": hp, "selected": selected})
        guard_test_lock(exp_dir, run_dir, {"fingerprint": lock_fp, "design_fingerprint": fp, "git_commit": commit,
                                           "hp": hp, "selected_features": selected}, force_rerun_test)
    pred_dir, w_dir = run_dir / "du_bao", run_dir / "trong_so"
    pred_dir.mkdir(exist_ok=True)
    w_dir.mkdir(exist_ok=True)
    datas, preds, train_info = {}, {}, []
    for vname, cols in variants.items():
        idx = [names.index(c) for c in cols]
        data = SplitData(df, feats_raw[:, idx], sp["train_end"], sp["val_end"], sp["test_end"], cross_day=cross_day)
        datas[vname] = data
        if vname == "BiLSTM_sel":
            log(f"Chia dữ liệu (theo nến cần dự báo): {data.describe()}  [test của SplitData = Val-Cal + "
                f"Val-Strategy + Test, tách theo ngày ở bước sau]")
        for seed in cfg["seeds"]["final"]:
            f = pred_dir / f"{vname}_seed{seed}.csv"
            if f.exists() and (w_dir / f"{vname}_seed{seed}.pt").exists():
                continue
            t0 = time.time()
            model, info = train_model("BiLSTM", hp, data, seed, cfg["train"], device)
            torch.save(model.state_dict(), w_dir / f"{vname}_seed{seed}.pt")
            fr = []
            for s in ("val", "test"):
                lr = _predict(model, data, s, hp["lookback"], device)
                fr.append(pd.DataFrame({"Date": data.target_dates(s), "j": data.idx[s], "pred_logret": lr,
                                        "prev_close": data.prev_close(s), "actual_close": data.actual_close(s)}))
            pd.concat(fr).to_csv(f, index=False)
            train_info.append({"variant": vname, "seed": seed, **info, "seconds": round(time.time() - t0, 1)})
            log(f"  {vname} seed={seed}: {len(cols)} đặc trưng, epoch tốt nhất {info['best_epoch']}/"
                f"{info['epochs_run']}, {time.time() - t0:.0f}s")
        preds[vname] = {s: pd.read_csv(pred_dir / f"{vname}_seed{s}.csv", parse_dates=["Date"])
                        for s in cfg["seeds"]["final"]}
    if train_info:
        p = run_dir / "thong_tin_train.csv"
        pd.DataFrame(train_info).to_csv(p, mode="a", header=not p.exists(), index=False, encoding="utf-8-sig")

    # bảng dự báo theo nến: ensemble = trung bình log-return dự báo qua seed (chốt trước)
    ref = preds["BiLSTM_sel"][cfg["seeds"]["final"][0]][["Date", "j", "prev_close", "actual_close"]].copy()
    ref["segment"] = _segment(ref["Date"], sp)
    frames = {"Naive": ref.assign(pred_logret=0.0, pred_close=ref["prev_close"])}
    for v in variants:
        ens = np.mean([preds[v][s]["pred_logret"].to_numpy() for s in cfg["seeds"]["final"]], axis=0)
        frames[v] = ref.assign(pred_logret=ens, pred_close=ref["prev_close"] * np.exp(ens))
        for s in cfg["seeds"]["final"]:
            p = preds[v][s]
            assert np.array_equal(p["j"].to_numpy(), ref["j"].to_numpy()), "Hai biến thể không cùng tập nến."
            frames[f"{v}#seed{s}"] = ref.assign(pred_logret=p["pred_logret"].to_numpy(),
                                                pred_close=p["prev_close"].to_numpy() * np.exp(p["pred_logret"]))

    # ------------------------------------------------------------------ Bước 3: chọn biến thể trên Val-ES
    val_mae = {v: compute_metrics(*(frames[v].loc[frames[v]["segment"] == "val_es", c]
                                    for c in ("actual_close", "pred_close", "prev_close")))["MAE"]
               for v in variants}
    chosen = min(val_mae, key=val_mae.get)
    log(f"BƯỚC 3: MAE Val-ES (dự báo TB {len(cfg['seeds']['final'])} seed): "
        + ", ".join(f"{v} {m:.4f}" for v, m in val_mae.items()) + f" -> chọn {chosen}")

    # ------------------------------------------------------------------ Bước 4: calibration + chọn z (không đụng Test)
    fut = load_futures(Path(data_dir) / cfg["data"]["futures"])
    fut["Open"] = pd.to_numeric(fut["Open"], errors="coerce")
    tab = execution_table(df, ref["j"].to_numpy(), fut)
    tab["segment"] = _segment(tab["Date"], sp)
    assert np.array_equal(tab["j"].to_numpy(), ref["j"].to_numpy())
    log(f"  Bảng khớp lệnh: {int(tab['tradable'].sum()):,}/{len(tab):,} nến khớp được với F1M")

    def strat_inputs(label, calib):
        r = frames[label]["pred_logret"].to_numpy()
        return (calib["a"] + calib["b"] * r) * 1e4

    def fit_cal(label):
        m = (tab["segment"] == "val_cal").to_numpy()
        return fit_calibration(frames[label]["pred_logret"].to_numpy()[m], tab["f1m_logret"].to_numpy()[m])

    calib = fit_cal(chosen)
    log(f"BƯỚC 4a: calibration Spot→F1M trên Val-Cal: f = {calib['a']:.3e} + {calib['b']:.4f}·r̂, "
        f"độ lệch chuẩn phần dư {calib['resid_std_bps']:.2f} bps, R² {calib['r2']:.4f}, n={calib['n']}")
    f_hat = strat_inputs(chosen, calib)
    seg = tab["segment"].to_numpy()
    sub = lambda s: tab[seg == s].reset_index(drop=True)  # noqa: E731
    ms = seg == "val_strategy"
    z_rows = []
    for z in tc["z_grid"]:
        sig = make_signals(f_hat[ms], tab["ref_price"].to_numpy()[ms], z, calib["resid_std_bps"], tc)
        r = backtest(sub("val_strategy"), sig, tc)
        z_rows.append({"z": z, **r})
    zdf = pd.DataFrame(z_rows)
    zdf.to_csv(run_dir / "chon_z_val_strategy.csv", index=False, encoding="utf-8-sig")
    ok = zdf[zdf["Closed_Trades"] >= tc["min_trades_val"]]
    if ok.empty:
        z_star, qualified = float(tc["z_grid"][0]), False
    else:
        best = ok.sort_values(["Net_PnL_VND", "z"], ascending=[False, True]).iloc[0]
        z_star, qualified = float(best["z"]), bool(best["Net_PnL_VND"] > 0)
    log("BƯỚC 4b: chọn z trên Val-Strategy (chi phí cơ sở):")
    log(df_to_md(zdf[["z", "Net_PnL_VND", "Net_Return_pct", "Closed_Trades", "Daily_Sharpe", "Max_Drawdown_pct"]]))
    log(f"  -> z* = {z_star}; đạt trên Validation (Net PnL > 0, >= {tc['min_trades_val']} lệnh): {qualified}")
    choice = {"chosen_variant": chosen, "val_es_mae": val_mae, "calibration": calib, "z": z_star,
              "qualified_on_validation": qualified, "selected_features": selected, "hp": hp,
              "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run_dir / "lua_chon_truoc_test.json").write_text(json.dumps(choice, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    log("  Đã ghi lua_chon_truoc_test.json. Từ đây mới chấm Test.")

    # ------------------------------------------------------------------ Bước 5: chấm Test
    log("BƯỚC 5: chấm Test")
    # 5a. dự báo
    rows = []
    for lab in ["Naive"] + list(variants):
        rows += _metrics_rows(frames[lab], lab)
    for v in variants:
        per = [r for s in cfg["seeds"]["final"] for r in _metrics_rows(frames[f"{v}#seed{s}"], v)]
        pdf = pd.DataFrame(per)
        for segn, g in pdf.groupby("segment", sort=False):
            rows.append({"model": f"{v} (từng seed: TB)", "segment": segn, "MAE": g["MAE"].mean(),
                         "RMSE": g["RMSE"].mean(), "MAPE": g["MAPE"].mean(), "DA": g["DA"].mean(),
                         "MAE_sd_seed": g["MAE"].std(ddof=1), "n_candles": int(g["n_candles"].iloc[0])})
    fc = pd.DataFrame(rows)
    fc["segment"] = fc["segment"].map(SEG_VN)
    naive_mae = fc[fc["model"] == "Naive"].set_index("segment")["MAE"]
    fc["skill_vs_Naive_pct"] = (fc["segment"].map(naive_mae) - fc["MAE"]) / fc["segment"].map(naive_mae) * 100
    fc.to_csv(run_dir / "du_bao_chi_so_theo_doan.csv", index=False, encoding="utf-8-sig")

    mt = seg == "test"
    dm_rows = []
    for v in variants:
        a = frames[v][mt]
        la = np.abs(a["pred_close"] - a["actual_close"]).to_numpy()
        lb = np.abs(a["prev_close"] - a["actual_close"]).to_numpy()
        r = diebold_mariano(la, lb)
        n_sig = sum(
            (lambda rr: rr["p_value"] < rules["alpha"] and rr["mean_diff"] < 0)(diebold_mariano(
                np.abs(frames[f"{v}#seed{s}"][mt]["pred_close"] - a["actual_close"]).to_numpy(), lb))
            for s in cfg["seeds"]["final"])
        dm_rows.append({"A": v, "B": "Naive", "loss": "|e|", **r,
                        "A_tot_hon_co_y_nghia": bool(r["p_value"] < rules["alpha"] and r["mean_diff"] < 0),
                        "so_seed_A_tot_hon_p<alpha": f"{n_sig}/{len(cfg['seeds']['final'])}"})
    dm = pd.DataFrame(dm_rows)
    dm.to_csv(run_dir / "diebold_mariano_test.csv", index=False, encoding="utf-8-sig")
    fa = tab["f1m_logret"].to_numpy()
    f1m_rows = []
    for s in ("val_strategy", "test"):
        m = (seg == s) & np.isfinite(fa) & (fa != 0)
        da = float(np.mean(np.sign(f_hat[m]) == np.sign(fa[m])) * 100)
        r2 = float(1 - np.mean((fa[m] - f_hat[m] / 1e4) ** 2) / np.mean((fa[m] - fa[m].mean()) ** 2))
        f1m_rows.append({"segment": SEG_VN[s], "F1M_DA_pct": da, "F1M_R2_return": r2, "n": int(m.sum())})
    f1m = pd.DataFrame(f1m_rows)
    f1m.to_csv(run_dir / "du_bao_F1M.csv", index=False, encoding="utf-8-sig")

    # 5b. chiến lược + chuẩn so sánh
    bt_rows, details = [], {}
    for s in ("val_strategy", "test"):
        t_s = sub(s)
        m = seg == s
        sig_model = make_signals(f_hat[m], tab["ref_price"].to_numpy()[m], z_star, calib["resid_std_bps"], tc)
        sigs = {f"{chosen}_z{z_star}": sig_model, **benchmark_signals(df, t_s)}
        for name, sg in sigs.items():
            r, det = backtest(t_s, sg, tc, keep_detail=True)
            bt_rows.append({"segment": SEG_VN[s], "strategy": name, **r})
            details[(s, name)] = det
    bt = pd.DataFrame(bt_rows)
    bt.to_csv(run_dir / "backtest_mo_hinh_va_chuan.csv", index=False, encoding="utf-8-sig")
    model_name = f"{chosen}_z{z_star}"

    t_test = sub("test")
    sig_test = make_signals(f_hat[mt], tab["ref_price"].to_numpy()[mt], z_star, calib["resid_std_bps"], tc)
    sens = []
    for ticks in tc["sensitivity_slippage_ticks"]:
        for tax in (True, False):
            sg = make_signals(f_hat[mt], tab["ref_price"].to_numpy()[mt], z_star, calib["resid_std_bps"], tc,
                              slippage_ticks=ticks, tax=tax)
            r = backtest(t_test, sg, tc, slippage_ticks=ticks, tax=tax)
            sens.append({"slippage_ticks_moi_chieu": ticks, "co_thue": tax, **r})
    sens = pd.DataFrame(sens)
    sens.to_csv(run_dir / "do_nhay_chi_phi_test.csv", index=False, encoding="utf-8-sig")

    n_perm = tc["n_permutations"] if not quick else 50
    p_perm, base_pnl, sims = permutation_pvalue(t_test, sig_test, tc, n_perm, seed=12345)
    log(f"  Kiểm định hoán vị chiều tín hiệu ({n_perm} lần): p = {p_perm}")

    seed_rows = []
    for s in cfg["seeds"]["final"]:
        lab = f"{chosen}#seed{s}"
        cs = fit_cal(lab)
        fh = strat_inputs(lab, cs)
        for sname in ("val_strategy", "test"):
            m = seg == sname
            sg = make_signals(fh[m], tab["ref_price"].to_numpy()[m], z_star, cs["resid_std_bps"], tc)
            r = backtest(sub(sname), sg, tc)
            seed_rows.append({"seed": s, "segment": SEG_VN[sname], **r})
    seeds_bt = pd.DataFrame(seed_rows)
    seeds_bt.to_csv(run_dir / "backtest_tung_seed.csv", index=False, encoding="utf-8-sig")

    det = details[("test", model_name)]
    monthly = det["daily_pnl"].groupby(pd.to_datetime(det["daily_pnl"].index).to_period("M")).sum()
    monthly = monthly.rename("Net_PnL_VND").reset_index().rename(columns={"index": "thang"})
    monthly["thang"] = monthly["thang"].astype(str)
    monthly.to_csv(run_dir / "test_lai_lo_theo_thang.csv", index=False, encoding="utf-8-sig")
    det["trades"].to_csv(run_dir / "test_danh_sach_lenh.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"Date": t_test["Date"], "signal": sig_test, "f_hat_bps": f_hat[mt],
                  "equity": det["equity_bar"]}).to_csv(run_dir / "test_tin_hieu_va_von.csv", index=False)

    # ------------------------------------------------------------------ Bước 6: kết luận theo quy tắc chốt trước
    bt_t = bt[bt["segment"] == "Test"].set_index("strategy")
    mrow = bt_t.loc[model_name]
    bench_best = max(bt_t.loc[b, "Net_PnL_VND"] for b in ("EMA9_21", "Daily_BuyHold", "NoTrade"))
    c1 = bool(mrow["Net_PnL_VND"] > 0 and mrow["Net_PnL_VND"] > bench_best)
    c2 = bool(np.isfinite(mrow["p_mean_daily_pnl_ne_0_NW"]) and mrow["p_mean_daily_pnl_ne_0_NW"] < rules["alpha"])
    c3 = bool(np.isfinite(p_perm) and p_perm < rules["alpha"])
    dmc = dm.set_index("A").loc[chosen]
    lines = [
        f"QUY TẮC (chốt trước khi chạy Test, configs/{exp}.yaml):",
        "  Dự báo: BiLSTM tốt hơn Naive khi MAE Test thấp hơn VÀ Diebold–Mariano (|e|, Newey–West) p < "
        f"{rules['alpha']}.",
        "  Chiến lược có giá trị khi trên Test, với chi phí cơ sở, đạt CẢ BA: (1) Net PnL > 0 và cao hơn mọi chuẩn "
        "(EMA9/21, Buy&Hold trong ngày, NoTrade); (2) lãi/lỗ ngày trung bình khác 0 có ý nghĩa (Newey–West, p < "
        f"{rules['alpha']}); (3) kiểm định hoán vị chiều tín hiệu p < {rules['alpha']}.",
        "",
        f"Biến thể chọn trên Val-ES: {chosen} ({len(variants[chosen])} đặc trưng). Đạt trên Val-Strategy: "
        f"{'CÓ' if qualified else 'KHÔNG'} (z* = {z_star}).",
        f"Dự báo Test: MAE {chosen} {fc[(fc.model == chosen) & (fc.segment == 'Test')]['MAE'].iloc[0]:.4f} vs Naive "
        f"{naive_mae['Test']:.4f}; DM p = {dmc['p_value']:.4f} -> "
        f"{'TỐT HƠN Naive có ý nghĩa' if dmc['A_tot_hon_co_y_nghia'] else 'CHƯA tốt hơn Naive có ý nghĩa'}.",
        f"Chiến lược Test: (1) Net PnL {mrow['Net_PnL_VND']:,.0f}đ ({mrow['Net_Return_pct']:+.2f}%), chuẩn tốt nhất "
        f"{bench_best:,.0f}đ -> {'ĐẠT' if c1 else 'KHÔNG'}; (2) p Newey–West = "
        f"{mrow['p_mean_daily_pnl_ne_0_NW']:.4f} -> {'ĐẠT' if c2 else 'KHÔNG'}; (3) p hoán vị = {p_perm:.4f} -> "
        f"{'ĐẠT' if c3 else 'KHÔNG'}.",
        "KẾT LUẬN: " + ("Chiến lược có giá trị trên Test (đạt cả ba điều kiện)." if (c1 and c2 and c3) else
                        "Chưa đủ bằng chứng chiến lược có giá trị trên Test (không đạt đủ ba điều kiện)."),
    ]
    if not qualified:
        lines.append("Lưu ý: chiến lược KHÔNG đạt trên Val-Strategy; theo quy tắc, kết quả Test chỉ để tham khảo.")
    if quick:
        lines.append("CHẾ ĐỘ THỬ: Test giả trong 2025, KHÔNG dùng các số này.")
    (run_dir / "KET_LUAN.txt").write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------ gói mô hình
    nets = {}
    for s in cfg["seeds"]["final"]:
        net = build_model("BiLSTM", hp, len(variants[chosen]))
        net.load_state_dict(torch.load(w_dir / f"{chosen}_seed{s}.pt", map_location="cpu"))
        nets[s] = net
    export_bundle(run_dir / "bundle", nets, datas[chosen], variants[chosen], hp, calib, z_star, tc,
                  {"experiment": exp, "fingerprint": fp, "variant": chosen,
                   "feature_groups": cfg["features"], "exclude_features": cfg.get("exclude_features", []),
                   "split": sp, "data_last_bar": data_fp["last"], "cross_day_window": cross_day})

    _write_report(run_dir, cfg, choice, summ, fc, dm, f1m, bt, sens, seeds_bt, monthly, zdf, p_perm, lines,
                  model_name)
    for ln in lines:
        log(ln)
    log(f"Hoàn tất. Kết quả nằm trong: {run_dir}")
    set_log_file(None)
    return run_dir


# ----------------------------------------------------------------------------- báo cáo
def _fmt_df(df: pd.DataFrame, cols, nd=4):
    out = df[cols].copy()
    for c in cols:
        if pd.api.types.is_float_dtype(out[c]):
            big = out[c].abs().max() if len(out) else 0
            out[c] = out[c].map(lambda x: "" if pd.isna(x) else (f"{x:,.0f}" if big >= 1e4 else f"{x:.{nd}f}"))
    return out


def _write_report(run_dir, cfg, choice, fs, fc, dm, f1m, bt, sens, seeds_bt, monthly, zdf, p_perm, lines,
                  model_name):
    sp = cfg["split"]
    bt_cols = ["segment", "strategy", "Net_PnL_VND", "Net_Return_pct", "Daily_Sharpe", "Max_Drawdown_pct",
               "Closed_Trades", "Win_Rate_pct", "Profit_Factor", "Fees_VND", "Slippage_VND", "Tax_VND",
               "p_mean_daily_pnl_ne_0_NW"]
    sections = [
        ("Thiết kế", None, [
            f"Train < {sp['train_end']}; Val-ES {sp['train_end']} → {sp['val_end']} (dừng sớm, chọn biến thể); "
            f"Val-Calibration {sp['val_end']} → {sp['cal_end']}; Val-Strategy {sp['cal_end']} → {sp['strategy_end']} "
            f"(chọn z); Test {sp['strategy_end']} → {sp['test_end']} (chưa dùng ở bất kỳ vòng nào trước).",
            f"Mô hình: BiLSTM, tham số khóa từ bước 1 {choice['hp']}, {len(cfg['seeds']['final'])} seed, dự báo = TB "
            "các seed.",
            f"Biến thể chọn: {choice['chosen_variant']}; z* = {choice['z']}; calibration b = "
            f"{choice['calibration']['b']:.4f}, độ lệch chuẩn phần dư {choice['calibration']['resid_std_bps']:.2f} bps.",
            "Chi phí cơ sở mỗi hợp đồng mỗi chiều: phí "
            f"{cfg['trading']['hnx_fee_side'] + cfg['trading']['vsdc_fee_side'] + cfg['trading']['broker_fee_side']:,}đ"
            f" + trượt giá {cfg['trading']['slippage_ticks']} tick + thuế (giả định, xem cấu hình).",
        ]),
        ("Đặc trưng chọn bằng Random Forest (chỉ Train)",
         _fmt_df(fs, ["feature", "group", "importance_mean", "folds_positive", "fixed", "selected"], 8), []),
        ("Dự báo theo đoạn", _fmt_df(fc, ["model", "segment", "MAE", "RMSE", "DA", "skill_vs_Naive_pct",
                                          "n_candles"]), []),
        ("Diebold–Mariano trên Test (so với Naive)", _fmt_df(dm, ["A", "B", "DM_stat", "p_value", "mean_diff",
                                                                   "A_tot_hon_co_y_nghia",
                                                                   "so_seed_A_tot_hon_p<alpha"]), []),
        ("Dự báo hướng F1M (sau calibration)", _fmt_df(f1m, ["segment", "F1M_DA_pct", "F1M_R2_return", "n"]), []),
        ("Chọn z trên Val-Strategy", _fmt_df(zdf, ["z", "Net_PnL_VND", "Net_Return_pct", "Closed_Trades",
                                                    "Daily_Sharpe", "Max_Drawdown_pct"]), []),
        ("Backtest: mô hình và chuẩn so sánh", _fmt_df(bt, bt_cols), []),
        ("Độ nhạy chi phí trên Test", _fmt_df(sens, ["slippage_ticks_moi_chieu", "co_thue", "Net_PnL_VND",
                                                     "Net_Return_pct", "Closed_Trades", "Daily_Sharpe",
                                                     "Max_Drawdown_pct"]), []),
        ("Từng seed (calibration riêng, cùng z*)", _fmt_df(seeds_bt, ["seed", "segment", "Net_PnL_VND",
                                                                      "Net_Return_pct", "Closed_Trades",
                                                                      "Daily_Sharpe"]), []),
        ("Lãi/lỗ theo tháng trên Test", _fmt_df(monthly, ["thang", "Net_PnL_VND"]), []),
        ("Kết luận", None, [f"Kiểm định hoán vị chiều tín hiệu: p = {p_perm:.4f}"] + lines),
    ]
    md = [f"# {cfg.get('label', cfg['experiment'])}", "", cfg.get("description", ""), ""]
    for title, table, paras in sections:
        md.append(f"## {title}")
        md += [p for p in paras if p is not None]
        if table is not None:
            md += ["", df_to_md(table)]
        md.append("")
    (run_dir / "BANG_KET_QUA.md").write_text("\n".join(md), encoding="utf-8")
    try:
        from docx import Document
        from docx.shared import Pt
        doc = Document()
        doc.add_heading(cfg.get("label", cfg["experiment"]), 0)
        doc.add_paragraph(cfg.get("description", ""))
        for title, table, paras in sections:
            doc.add_heading(title, 1)
            for p in paras:
                doc.add_paragraph(p)
            if table is not None:
                t = doc.add_table(rows=1, cols=len(table.columns))
                t.style = "Light Grid Accent 1"
                for i, c in enumerate(table.columns):
                    t.rows[0].cells[i].text = str(c)
                for _, row in table.iterrows():
                    cells = t.add_row().cells
                    for i, v in enumerate(row):
                        cells[i].text = str(v)
                for r in t.rows:
                    for c in r.cells:
                        for p in c.paragraphs:
                            for run in p.runs:
                                run.font.size = Pt(8)
        doc.save(run_dir / "BANG_KET_QUA.docx")
    except Exception as e:  # noqa: BLE001
        log(f"Không xuất được docx: {e}")
