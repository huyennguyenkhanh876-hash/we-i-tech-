"""Chạy một thí nghiệm từ đầu đến cuối theo file cấu hình.

Bước 1: chọn bậc ARIMA và tham số mô hình học sâu trên Validation (không dùng Test).
Bước 2: train cuối với nhiều seed, chấm Test MỘT LẦN (có file khóa).
Bước 3: walk-forward để kiểm tra độ bền (tham số giữ nguyên).
Bước 4: kiểm định thống kê, kết luận theo quy tắc chốt trước, xuất bảng kết quả.

Thư mục kết quả: results/<experiment>/run_<dấu vân tay thiết kế>/. Cùng thiết kế thì cùng thư mục, nên chạy lại
sau khi bị ngắt (tắt máy, mất điện, Ctrl+C) sẽ tự bỏ qua các lần train đã xong.
"""
from __future__ import annotations

import itertools
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from vn30.m2_4_du_bao import arima
from vn30.config import PROTOCOL_KEYS, design_view, experiment_registry, label_of, protocol_diff
from vn30.m2_2_du_lieu.data import SplitData, load_prices
from vn30.m2_2_du_lieu.features import build_features, feature_versions
from vn30.m2_4_du_bao.metrics import compute_metrics, per_seed_metrics, summarize
from vn30.m2_4_du_bao.models import BASE, MODEL_SPECS, RecurrentRegressor, count_params, matched_hidden
from vn30.m2_4_du_bao.report import conclude, df_to_md, results_table, write_outputs
from vn30.m2_4_du_bao.stats_tests import run_all as run_stat_tests
from vn30.m2_4_du_bao.train import predict_price, train_model
from vn30.m2_4_du_bao.tree_models import TREE_MODELS, predict_tree, train_tree, tree_grid
from vn30.utils import append_row, git_commit, hp_key, log, md5, read_log, set_log_file


# ----------------------------------------------------------------------------- Bước 1
def grid(cfg):
    g = cfg["grid"]
    return [dict(lookback=L, hidden=h, dropout=d, lr=lr)
            for L, h, d, lr in itertools.product(g["lookback"], g["hidden"], g["dropout"], g["lr"])]


def tune_all(data, cfg, nn_models, device, run_dir: Path, fp: str) -> dict:
    if not nn_models:
        return {}
    path = run_dir / "chon_tham_so_tung_lan.csv"
    done = read_log(path, fp)
    done_keys = set(zip(done.get("model", []), done.get("config", []), done.get("seed", [])))
    configs, seeds = grid(cfg), cfg["seeds"]["tune"]
    total, k = len(nn_models) * len(configs) * len(seeds), 0
    todo = sum((n, hp_key(h), s) not in done_keys for n in nn_models for h in configs for s in seeds)
    if todo < total:
        log(f"  Đã có {total - todo}/{total} lần train từ lần chạy trước, chạy tiếp {todo} lần còn lại.")
    spent, n_done = 0.0, 0
    for name in nn_models:
        for hp in configs:
            for seed in seeds:
                k += 1
                if (name, hp_key(hp), seed) in done_keys:
                    continue
                if n_done and n_done % 10 == 0:
                    eta_h = spent / n_done * (todo - n_done) / 3600
                    log(f"  Ước tính còn khoảng {eta_h:.1f} giờ cho bước chọn tham số ({todo - n_done} lần train)")
                t0 = time.time()
                model, info = train_model(name, hp, data, seed, cfg["train"], device)
                _, pv = predict_price(model, data, "val", hp["lookback"], device)
                m = compute_metrics(data.actual_close("val"), pv, data.prev_close("val"))
                append_row(path, {"fingerprint": fp, "model": name, "config": hp_key(hp), **hp, "seed": seed,
                                  "val_MAE": m["MAE"], "val_RMSE": m["RMSE"], "val_DA": m["DA"], **info,
                                  "seconds": round(time.time() - t0, 1)})
                spent += time.time() - t0
                n_done += 1
                log(f"  [{k}/{total}] {name} {hp_key(hp)} seed={seed}: Val MAE={m['MAE']:.4f} "
                    f"(epoch tốt nhất {info['best_epoch']}, {time.time() - t0:.0f}s)")
    runs = read_log(path, fp)
    runs = runs[runs["config"].isin([hp_key(h) for h in configs]) & runs["seed"].isin(seeds)]
    summ = (runs.groupby(["model", "config"])
                .agg(lookback=("lookback", "first"), hidden=("hidden", "first"), dropout=("dropout", "first"),
                     lr=("lr", "first"), hidden_used=("hidden_used", "first"), n_params=("n_params", "first"),
                     val_MAE_mean=("val_MAE", "mean"), val_MAE_std=("val_MAE", "std"),
                     val_RMSE_mean=("val_RMSE", "mean"), n_seeds=("seed", "nunique"))
                .reset_index().sort_values(["model", "val_MAE_mean", "val_RMSE_mean"]))
    summ.to_csv(run_dir / "chon_tham_so_tong_hop.csv", index=False, encoding="utf-8-sig")
    best = {}
    for name in nn_models:
        r = summ[summ["model"] == name].iloc[0]
        best[name] = dict(lookback=int(r["lookback"]), hidden=int(r["hidden"]), dropout=float(r["dropout"]),
                          lr=float(r["lr"]))
        log(f"  -> {name}: chọn {hp_key(best[name])} (hidden thực tế {int(r['hidden_used'])}, "
            f"{int(r['n_params']):,} tham số), Val MAE TB={r['val_MAE_mean']:.4f}")
    return best


def tune_trees(data, cfg, tree_models, run_dir: Path, fp: str) -> dict:
    """Chọn tham số LightGBM / Random Forest trên Validation: cùng seed chọn tham số, cùng tiêu chí (Val MAE TB)
    như mạng nơ-ron. Ghi từng lần train để chạy tiếp được khi bị ngắt."""
    if not tree_models:
        return {}
    path = run_dir / "chon_tham_so_hoc_may_tung_lan.csv"
    done = read_log(path, fp)
    done_keys = set(zip(done.get("model", []), done.get("config", []), done.get("seed", [])))
    seeds = cfg["seeds"]["tune"]
    total = sum(len(tree_grid(cfg, n)) for n in tree_models) * len(seeds)
    k = 0
    for name in tree_models:
        for hp in tree_grid(cfg, name):
            for seed in seeds:
                k += 1
                if (name, hp_key(hp), seed) in done_keys:
                    continue
                t0 = time.time()
                model, info = train_tree(name, hp, data, seed, cfg["train_tree"], cfg["train"]["huber_delta"])
                _, pv = predict_tree(model, data, "val", hp["lookback"])
                m = compute_metrics(data.actual_close("val"), pv, data.prev_close("val"))
                append_row(path, {"fingerprint": fp, "model": name, "config": hp_key(hp), "seed": seed,
                                  "val_MAE": m["MAE"], "val_RMSE": m["RMSE"], "val_DA": m["DA"],
                                  "best_epoch": info["best_epoch"], "best_val_loss": info["best_val_loss"],
                                  "n_params": info["n_params"], "seconds": round(time.time() - t0, 1)})
                log(f"  [{k}/{total}] {name} {hp_key(hp)} seed={seed}: Val MAE={m['MAE']:.4f} "
                    f"(số cây {info['best_epoch']}, {time.time() - t0:.0f}s)")
    runs = read_log(path, fp)
    summ = (runs[runs["seed"].isin(seeds)].groupby(["model", "config"])
                .agg(val_MAE_mean=("val_MAE", "mean"), val_MAE_std=("val_MAE", "std"),
                     val_RMSE_mean=("val_RMSE", "mean"), n_seeds=("seed", "nunique"))
                .reset_index().sort_values(["model", "val_MAE_mean", "val_RMSE_mean"]))
    summ.to_csv(run_dir / "chon_tham_so_hoc_may_tong_hop.csv", index=False, encoding="utf-8-sig")
    best = {}
    for name in tree_models:
        by_key = {hp_key(h): h for h in tree_grid(cfg, name)}
        r = summ[(summ["model"] == name) & summ["config"].isin(by_key)].iloc[0]
        best[name] = by_key[r["config"]]
        log(f"  -> {name}: chọn {r['config']}, Val MAE TB={r['val_MAE_mean']:.4f}")
    return best


def load_fixed_hyperparams(results_root: Path, src: str, nn_models, quick: bool):
    """Tham số đã chốt của thí nghiệm `src` (ablation: bước 2–4 dùng đúng tham số BiLSTM của bước 1).

    Chạy thật: lấy từ results/<src>/TEST_LOCK.json, tức tham số của lần chạy Test chính thức.
    Chạy thử (--quick): lấy từ lần chạy thử gần nhất của <src>.
    """
    src_dir = results_root / src
    if quick:
        cands = sorted(src_dir.glob("quick_*/tham_so_da_chon.json"), key=lambda p: p.stat().st_mtime)
        if not cands:
            raise SystemExit(f"Chế độ thử cần tham số của {src}: hãy chạy {src} với --quick trước.")
        hp_all, origin = json.loads(cands[-1].read_text(encoding="utf-8")), str(cands[-1])
    else:
        lock = src_dir / "TEST_LOCK.json"
        if not lock.exists():
            raise SystemExit(f"Chưa có tham số đã chốt của {src} ({lock} không tồn tại): hãy chạy {src} thật trước.")
        hp_all, origin = json.loads(lock.read_text(encoding="utf-8"))["best_hp"], str(lock)
    missing = [m for m in nn_models if m not in hp_all]
    if missing:
        raise SystemExit(f"{origin} không có tham số cho {missing}.")
    return {m: hp_all[m] for m in nn_models}, origin


def _official_run_dir(results_root: Path, src: str, quick: bool) -> Path:
    """Thư mục kết quả chính thức của thí nghiệm `src` (lần chạy Test đã khóa; hoặc lần chạy thử gần nhất)."""
    src_dir = results_root / src
    if quick:
        cands = sorted((p for p in src_dir.glob("quick_*") if (p / "du_bao").exists()),
                       key=lambda p: p.stat().st_mtime)
        if not cands:
            raise SystemExit(f"Chế độ thử cần kết quả của {src}: hãy chạy {src} với --quick trước.")
        return cands[-1]
    lock = src_dir / "TEST_LOCK.json"
    if not lock.exists():
        raise SystemExit(f"Chưa có kết quả chính thức của {src} ({lock} không tồn tại): hãy chạy {src} thật trước.")
    rd = Path(json.loads(lock.read_text(encoding="utf-8"))["run_dir"])
    return rd if rd.exists() else src_dir / rd.name      # thư mục results có thể đã được chép sang chỗ khác


def check_protocol(cfg: dict, results_root: Path, src: str, role: str) -> None:
    """Bước `src` (mốc so sánh hoặc nguồn tham số) phải chạy với CÙNG giao thức: cùng cách chia, cùng khung train,
    cùng seed, cùng walk-forward, cùng mức ý nghĩa, cùng file giá. Khác nhau chỉ ở đặc trưng/mô hình."""
    p = _official_run_dir(results_root, src, False) / "config_resolved.yaml"
    if not p.exists():
        raise SystemExit(f"Không thấy {p} để kiểm tra giao thức của {src}.")
    other = yaml.safe_load(p.read_text(encoding="utf-8"))
    diff = protocol_diff(cfg, other)
    if diff:
        raise SystemExit(f"DỪNG: {src} ({role}) chạy với giao thức khác ở {diff}; hai bước không so sánh được. "
                         "Sửa configs/base.yaml để mọi bước dùng chung giao thức.")
    log(f"  Giao thức của {src} ({role}) khớp: {', '.join(PROTOCOL_KEYS + ['data.prices'])}")


def load_baseline(results_root: Path, src: str, quick: bool):
    """Dự báo BiLSTM (mọi seed) và walk-forward của thí nghiệm liền trước, đổi tên mô hình thành BASE."""
    rd = _official_run_dir(results_root, src, quick)
    files = sorted((rd / "du_bao").glob("BiLSTM_seed*.csv"))
    if not files:
        raise SystemExit(f"{rd} chưa có dự báo BiLSTM để so sánh.")
    rec = pd.concat([pd.read_csv(p, parse_dates=["Date"]) for p in files], ignore_index=True)
    rec["model"] = BASE
    wf = None
    if (rd / "walk_forward_tong_hop.csv").exists():
        wf = pd.read_csv(rd / "walk_forward_tong_hop.csv")
        wf = wf[wf["model"] == "BiLSTM"].assign(model=BASE)
    return rec, wf, rd


# ----------------------------------------------------------------------------- Bước 2
def guard_test_lock(exp_dir: Path, run_dir: Path, lock_info: dict, force: bool) -> None:
    """Khóa theo thí nghiệm: Test của một thí nghiệm chỉ được chạy với MỘT thiết kế."""
    lock = exp_dir / "TEST_LOCK.json"
    pred_dir = run_dir / "du_bao"
    if force:
        log("CẢNH BÁO: --force-rerun-test: chạy lại Test. Việc này phải được ghi rõ trong paper.")
        if lock.exists():
            with open(exp_dir / "TEST_LOCK_history.jsonl", "a", encoding="utf-8") as f:
                f.write(lock.read_text(encoding="utf-8").replace("\n", " ") + "\n")
        shutil.rmtree(pred_dir, ignore_errors=True)
    elif lock.exists():
        old = json.loads(lock.read_text(encoding="utf-8"))
        if old.get("fingerprint") == lock_info["fingerprint"]:
            log("Test đã bắt đầu trước đó với cùng thiết kế: chỉ chạy tiếp các seed còn thiếu, không ghi đè.")
            return
        raise SystemExit(
            f"DỪNG: Test của {exp_dir.name} đã được chạy với thiết kế khác (xem {lock}, thư mục "
            f"{old.get('run_dir')}). Chạy lại Test sau khi đổi thiết kế vi phạm quy tắc 'chỉ chạy Test một lần'. "
            "Nếu chắc chắn cần, dùng --force-rerun-test và ghi rõ trong paper.")
    lock.write_text(json.dumps({**lock_info, "run_dir": str(run_dir), "started": time.strftime("%Y-%m-%d %H:%M:%S")},
                               ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _pred_frame(data, split, model, seed, logret, price):
    return pd.DataFrame({"model": model, "seed": seed, "split": split, "Date": data.target_dates(split),
                         "prev_close": data.prev_close(split), "actual_close": data.actual_close(split),
                         "pred_logret": logret, "pred_close": price})


def run_final(data, cfg, models, best_hp, arima_order, device, run_dir: Path) -> pd.DataFrame:
    pred_dir, meta_path = run_dir / "du_bao", run_dir / "thong_tin_train_cuoi.csv"
    if cfg.get("is_quick"):   # chế độ thử luôn chạy lại từ đầu
        shutil.rmtree(pred_dir, ignore_errors=True)
        meta_path.unlink(missing_ok=True)
    pred_dir.mkdir(exist_ok=True)

    if "Naive" in models and not (pred_dir / "Naive.csv").exists():
        pd.concat([_pred_frame(data, s, "Naive", -1, np.zeros(len(data.idx[s])), data.prev_close(s))
                   for s in ("val", "test")]).to_csv(pred_dir / "Naive.csv", index=False)
    if "ARIMA" in models and not (pred_dir / "ARIMA.csv").exists():
        log(f"ARIMA{tuple(arima_order)}: dự báo Validation + Test...")
        pr = arima.predict(data, arima_order)
        pd.concat([_pred_frame(data, s, "ARIMA", -1, pr[s], data.prev_close(s) * np.exp(pr[s]))
                   for s in ("val", "test")]).to_csv(pred_dir / "ARIMA.csv", index=False)
    for name in [m for m in models if m in MODEL_SPECS]:
        hp = best_hp[name]
        for seed in cfg["seeds"]["final"]:
            f = pred_dir / f"{name}_seed{seed}.csv"
            if f.exists():
                continue
            t0 = time.time()
            model, info = train_model(name, hp, data, seed, cfg["train"], device)
            frames = []
            for s in ("val", "test"):
                lr_, pr_ = predict_price(model, data, s, hp["lookback"], device)
                frames.append(_pred_frame(data, s, name, seed, lr_, pr_))
            pd.concat(frames).to_csv(f, index=False)
            append_row(meta_path, {"model": name, "seed": seed, "config": hp_key(hp), **info,
                                   "seconds": round(time.time() - t0, 1)})
            log(f"  {name} seed={seed}: xong ({info['n_params']:,} tham số, epoch tốt nhất {info['best_epoch']}, "
                f"{time.time() - t0:.0f}s)")
    for name in [m for m in models if m in TREE_MODELS]:
        hp = best_hp[name]
        for seed in cfg["seeds"]["final"]:
            f = pred_dir / f"{name}_seed{seed}.csv"
            if f.exists():
                continue
            t0 = time.time()
            model, info = train_tree(name, hp, data, seed, cfg["train_tree"], cfg["train"]["huber_delta"])
            frames = []
            for s in ("val", "test"):
                lr_, pr_ = predict_tree(model, data, s, hp["lookback"])
                frames.append(_pred_frame(data, s, name, seed, lr_, pr_))
            pd.concat(frames).to_csv(f, index=False)
            append_row(meta_path, {"model": name, "seed": seed, "config": hp_key(hp), **info,
                                   "seconds": round(time.time() - t0, 1)})
            log(f"  {name} seed={seed}: xong ({info['n_params']:,} lá, số cây {info['best_epoch']}, "
                f"{time.time() - t0:.0f}s)")
    return pd.concat([pd.read_csv(p, parse_dates=["Date"]) for p in sorted(pred_dir.glob("*.csv"))],
                     ignore_index=True)


# ----------------------------------------------------------------------------- Bước 3
def walk_forward(df, feats_raw, cfg, models, best_hp, arima_order, device, run_dir: Path, fp: str):
    wcfg = cfg["walk_forward"]
    path = run_dir / "walk_forward_tung_lan.csv"
    done = read_log(path, fp)
    done_keys = set(zip(done.get("fold", []), done.get("model", []), done.get("seed", [])))
    for ts, te in wcfg["folds"]:
        vs = (pd.Timestamp(ts) - pd.DateOffset(months=wcfg["val_months"])).strftime("%Y-%m-%d")
        fold = f"{ts} -> {te}"
        data = SplitData(df, feats_raw, vs, ts, te)
        if len(data.idx["test"]) == 0:
            log(f"  Fold {fold}: không có nến, bỏ qua.")
            continue
        log(f"  Fold {fold} (Train < {vs}, Val {vs} -> {ts}): {data.describe()}")
        act, prev = data.actual_close("test"), data.prev_close("test")

        def record(model, seed, pred, best_epoch=np.nan):
            m = compute_metrics(act, pred, prev, has_direction=(model != "Naive"))
            append_row(path, {"fingerprint": fp, "fold": fold, "model": model, "seed": seed,
                              **{k: m[k] for k in ("MAE", "RMSE", "MAPE", "DA", "n_candles")},
                              "best_epoch": best_epoch})

        if "Naive" in models and (fold, "Naive", -1) not in done_keys:
            record("Naive", -1, prev)
        if "ARIMA" in models and (fold, "ARIMA", -1) not in done_keys:
            record("ARIMA", -1, prev * np.exp(arima.predict(data, arima_order, splits=("test",))["test"]))
        for name in [m for m in models if m in MODEL_SPECS]:
            for seed in cfg["seeds"]["walk_forward"]:
                if (fold, name, seed) in done_keys:
                    continue
                model, info = train_model(name, best_hp[name], data, seed, cfg["train"], device)
                _, pr = predict_price(model, data, "test", best_hp[name]["lookback"], device)
                record(name, seed, pr, info["best_epoch"])
                log(f"    {name} seed={seed} xong")
        for name in [m for m in models if m in TREE_MODELS]:
            for seed in cfg["seeds"]["walk_forward"]:
                if (fold, name, seed) in done_keys:
                    continue
                model, info = train_tree(name, best_hp[name], data, seed, cfg["train_tree"],
                                         cfg["train"]["huber_delta"])
                _, pr = predict_tree(model, data, "test", best_hp[name]["lookback"])
                record(name, seed, pr, info["best_epoch"])
                log(f"    {name} seed={seed} xong")
    runs = read_log(path, fp)
    if runs.empty:
        return pd.DataFrame()
    runs = runs[runs["fold"].isin([f"{a} -> {b}" for a, b in wcfg["folds"]])]
    return (runs.groupby(["fold", "model"]).agg(MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
                                                RMSE_mean=("RMSE", "mean"), DA_mean=("DA", "mean"),
                                                n_seeds=("seed", "nunique"), n_candles=("n_candles", "first"))
                .reset_index())


# ----------------------------------------------------------------------------- Chạy
def run_experiment(cfg: dict, data_dir: Path, results_root: Path, repo_root: Path,
                   force_rerun_test: bool = False, device_pref: str = "auto"):
    exp = cfg["experiment"]
    quick = bool(cfg.get("is_quick"))
    models = cfg["models"]
    nn_models = [m for m in models if m in MODEL_SPECS]
    tree_models = [m for m in models if m in TREE_MODELS]
    device = torch.device("cuda" if device_pref in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    df = load_prices(Path(data_dir) / cfg["data"]["prices"])
    feats_raw, feat_names = build_features(df, cfg["features"], cfg, Path(data_dir))
    sp = cfg["split"]
    data = SplitData(df, feats_raw, sp["train_end"], sp["val_end"], sp["test_end"])

    fixed_hp, fixed_origin = None, None
    if cfg.get("hyperparams_from"):
        fixed_hp, fixed_origin = load_fixed_hyperparams(Path(results_root), cfg["hyperparams_from"],
                                                        nn_models + tree_models, quick)

    data_fp = {"rows": len(df), "first": str(df["Date"].min()), "last": str(df["Date"].max()),
               "close_sum": round(float(df["Close"].sum()), 2)}
    registry = experiment_registry(Path(repo_root) / "configs")
    fp = md5({"design": design_view(cfg, registry), "data": data_fp, "features": feature_versions(cfg["features"]),
              "fixed_hp": fixed_hp})
    exp_dir = Path(results_root) / exp
    run_dir = exp_dir / (("quick_" if quick else "run_") + fp)
    run_dir.mkdir(parents=True, exist_ok=True)
    set_log_file(run_dir / "nhat_ky.txt")
    lab = cfg.get("label", exp)
    base_src = cfg.get("compare_with")
    base_lab = label_of(Path(repo_root) / "configs", base_src)

    commit = git_commit(repo_root)
    log("=" * 80)
    log(f"{lab} | {cfg.get('description', '')}")
    if not quick:   # mốc so sánh và nguồn tham số phải cùng giao thức với bước này
        for src, role in ((cfg.get("hyperparams_from"), "nguồn tham số"), (base_src, "mốc so sánh")):
            if src:
                check_protocol(cfg, Path(results_root), src, role)
    log(f"Thiết bị: {device} | chế độ thử: {quick} | commit: {commit} | kết quả: {run_dir}")
    with open(run_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    info_path = run_dir / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {"runs": []}
    info.update({"experiment": exp, "fingerprint": fp, "data": data_fp, "feature_names": feat_names})
    info["runs"].append({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": commit,
                         "device": str(device), "data_dir": str(data_dir)})
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"Dữ liệu: {len(df):,} nến, {df['day'].nunique()} phiên, {df['Date'].min()} -> {df['Date'].max()}")
    log(f"Đặc trưng ({len(feat_names)}): {', '.join(feat_names)}")
    log(f"Chia dữ liệu: {data.describe()}")
    for h in cfg["grid"]["hidden"]:
        n_in = data.n_features
        log(f"Số tham số: BiLSTM h={h}: {count_params(RecurrentRegressor('lstm', n_in, h, 0, True)):,} | "
            f"LSTM h={h}: {count_params(RecurrentRegressor('lstm', n_in, h, 0, False)):,} | "
            f"LSTM tương đương h={matched_hidden(h, n_in)}: "
            f"{count_params(RecurrentRegressor('lstm', n_in, matched_hidden(h, n_in), 0, False)):,}")

    # Bước 1
    arima_order = None
    if "ARIMA" in models:
        log("BƯỚC 1a: chọn bậc ARIMA trên Validation")
        arima_order = arima.select_order(data, cfg["arima_orders"], run_dir)
    if fixed_hp is not None:
        log(f"BƯỚC 1b: không chọn lại tham số; dùng tham số đã chốt của {cfg['hyperparams_from']} ({fixed_origin})")
        for m, hp in fixed_hp.items():
            log(f"  -> {m}: {hp_key(hp)}")
        best_hp = fixed_hp
    else:
        if nn_models:
            log(f"BƯỚC 1b: chọn tham số trên Validation ({len(grid(cfg))} cấu hình x {len(cfg['seeds']['tune'])} "
                f"seed x {len(nn_models)} mô hình)")
        best_hp = tune_all(data, cfg, nn_models, device, run_dir, fp)
        if tree_models:
            log(f"BƯỚC 1c: chọn tham số học máy trên Validation "
                f"({' + '.join(f'{len(tree_grid(cfg, n))} cấu hình {n}' for n in tree_models)} "
                f"x {len(cfg['seeds']['tune'])} seed)")
            best_hp.update(tune_trees(data, cfg, tree_models, run_dir, fp))
    (run_dir / "tham_so_da_chon.json").write_text(json.dumps({"ARIMA": arima_order, **best_hp}, indent=2),
                                                  encoding="utf-8")

    # Bước 2
    if not quick:
        lock_fp = md5({"design": fp, "best": best_hp, "arima": arima_order})
        guard_test_lock(exp_dir, run_dir, {"fingerprint": lock_fp, "design_fingerprint": fp, "git_commit": commit,
                                           "best_hp": best_hp, "arima_order": arima_order}, force_rerun_test)
    log(f"BƯỚC 2: train cuối với {len(cfg['seeds']['final'])} seed và chấm Test một lần")
    rec = run_final(data, cfg, models, best_hp, arima_order, device, run_dir)
    rec.to_csv(run_dir / "du_bao_tung_nen_tat_ca.csv.gz", index=False, compression="gzip")

    base_wf, rec_all = None, rec
    if base_src:
        base_rec, base_wf, base_dir = load_baseline(Path(results_root), base_src, quick)
        log(f"Ablation: so {'BiLSTM' if 'BiLSTM' in models else ', '.join(m for m in models if m != 'Naive')} "
            f"[{lab}] với BiLSTM [{base_lab}] ({base_dir})")
        own = rec[rec["split"] == "test"]
        own_dates = np.sort(own[own["model"] == own["model"].iloc[0]].drop_duplicates("Date")["Date"].to_numpy())
        bt = base_rec[base_rec["split"] == "test"]
        base_dates = np.sort(bt.drop_duplicates("Date")["Date"].to_numpy())
        if not np.array_equal(own_dates, base_dates):
            raise SystemExit(f"{base_src} không được chấm trên cùng tập nến Test với {exp} (cách chia khác?).")
        base_seeds = sorted(base_rec["seed"].unique())
        if base_seeds != sorted(cfg["seeds"]["final"]):
            log(f"CẢNH BÁO: seed của {base_src} ({base_seeds}) khác seed của {exp} ({cfg['seeds']['final']}).")
        rec_all = pd.concat([rec, base_rec], ignore_index=True)

    ps_test, ps_val = per_seed_metrics(rec_all, "test"), per_seed_metrics(rec_all, "val")
    summary = summarize(ps_test)
    dm, mc, bi = run_stat_tests(rec_all[rec_all["split"] == "test"], cfg["stats"]["alpha"])

    # Bước 3
    wf_summ = None
    if cfg["walk_forward"].get("enabled", True):
        log(f"BƯỚC 3: walk-forward {len(cfg['walk_forward']['folds'])} cửa sổ x "
            f"{len(cfg['seeds']['walk_forward'])} seed (tham số giữ nguyên)")
        wf_summ = walk_forward(df, feats_raw, cfg, models, best_hp, arima_order, device, run_dir, fp)
        if base_wf is not None and not base_wf.empty and not wf_summ.empty:
            common = set(wf_summ["fold"]) & set(base_wf["fold"])
            if len(common) < wf_summ["fold"].nunique():
                log(f"CẢNH BÁO: walk-forward của {base_src} chỉ trùng {len(common)} cửa sổ với {exp}.")
            wf_summ = pd.concat([wf_summ, base_wf[base_wf["fold"].isin(common)]], ignore_index=True)

    # Bước 4
    conclusion = conclude(summary, dm, wf_summ, cfg["stats"]["alpha"], lab, base_lab)
    table = results_table(summary, best_hp, arima_order, lab, base_lab, cfg.get("compare_note"))
    write_outputs(run_dir, cfg, data, table, summary, ps_test, ps_val, dm, mc, bi, wf_summ, conclusion,
                  best_hp, arima_order, lab, base_lab,
                  label_of(Path(repo_root) / "configs", cfg.get("hyperparams_from")))
    log("")
    log(df_to_md(table))
    for line in conclusion:
        log(line)
    if quick:
        log("CHẾ ĐỘ THỬ: Test giả là tháng 11-12/2025, KHÔNG dùng các số này cho paper.")
    log(f"Hoàn tất. Kết quả nằm trong: {run_dir}")
    set_log_file(None)
    return run_dir
