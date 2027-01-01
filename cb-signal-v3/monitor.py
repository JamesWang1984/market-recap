# -*- coding: utf-8 -*-
"""
模型效用每日检验（全部样本外）
  打分池：当日成交额前 50（已剔除强赎风险，再剔除涨停、次新、成交额<1000万），收盘时用线上模型打分落盘
  结  算：次一交易日开盘价，净收益扣 4bp
  指  标：IC（分数与净收益的秩相关）；超额（模型前3均值 − 全池均值，剔除大盘涨跌）；
          仓位信号（候选按 D2 系数 = 最高模型分/0.3%、限 0.3~1.5 加权的单位收益 − 等权）
  判  定：阈值取同配置按季滚动回测（monitor_base.csv 中 src=wf 行）60/20 日均值的 2% / 10% 分位
历史基线由本地 quant_core/decay_monitor.py --baseline 生成，两边共用本模块口径。
"""
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

COST = 0.0004
POOL_N = 50
MIN_POOL = 15
KEEP_DAYS = 90
DAY_COLS = ["date", "src", "ic", "top3", "pool", "ex", "ncand", "c_eq", "scale"]
SCORE_COLS = ["date", "code", "name", "bsym", "rk", "close", "score", "cand", "next_open"]


def day_metrics(g: pd.DataFrame) -> "dict | None":
    """g：一个结算日的打分池，需要列 score / net / cand"""
    g = g.dropna(subset=["score", "net"]).sort_values("score", ascending=False)
    if len(g) < MIN_POOL or g["score"].nunique() < 2 or g["net"].nunique() < 2:  # IC 无定义的日子整天跳过
        return None
    c = g[g["cand"].astype(bool)].head(3)
    top3, pool = g["net"].head(3).mean(), g["net"].mean()
    return dict(ic=round(g["score"].rank().corr(g["net"].rank()), 4), top3=round(top3 * 1e4, 2),
                pool=round(pool * 1e4, 2), ex=round((top3 - pool) * 1e4, 2), ncand=len(c),
                c_eq=round(c["net"].mean() * 1e4, 2) if len(c) else np.nan,
                scale=round(float(np.clip(c["score"].max() / 0.003, 0.3, 1.5)), 3) if len(c) else np.nan)


def _read(path: str, cols: list) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path, dtype={"code": str, "date": str})
    return pd.DataFrame(columns=cols)


def load_days(state: str) -> pd.DataFrame:
    parts = [_read(os.path.join(state, f), DAY_COLS) for f in ("monitor_base.csv", "monitor_live.csv")]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=DAY_COLS)
    return pd.concat(parts).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def rolling(h: pd.DataFrame) -> pd.DataFrame:
    r = h[["date", "src"]].copy()
    for w in (20, 60):
        r[f"ic{w}"] = h["ic"].rolling(w).mean()
        r[f"ex{w}"] = h["ex"].rolling(w).mean()
    num = (h["c_eq"] * h["scale"]).rolling(60, min_periods=20).sum()
    den = h["scale"].where(h["c_eq"].notna()).rolling(60, min_periods=20).sum()
    r["d2"] = num / den - h["c_eq"].rolling(60, min_periods=20).mean()
    return r


def verdict(x, p2, p10) -> str:
    if x["ic60"] < p2["ic60"] or x["ex60"] < p2["ex60"]:
        return "失效"
    if x["ic60"] < p10["ic60"] or x["ex60"] < p10["ex60"] or (x["ic20"] < p10["ic20"] and x["ex20"] < p10["ex20"]):
        return "警告"
    return "正常"


def report(state: str) -> dict:
    h = load_days(state)
    if len(h) < 60:
        return {}
    r = rolling(h)
    keys = ["ic20", "ex20", "ic60", "ex60"]
    base = r.loc[r["src"] == "wf", keys].dropna()
    p2, p10 = base.quantile(0.02), base.quantile(0.10)
    x = r.iloc[-1]
    live = h.loc[h["src"] == "live", "date"]
    num = lambda v, d: None if pd.isna(v) else round(float(v), d)
    return dict(d=x["date"], v=verdict(x, p2, p10), ic60=num(x["ic60"], 3), ex60=num(x["ex60"], 1),
                ic20=num(x["ic20"], 3), ex20=num(x["ex20"], 1), d2=num(x["d2"], 1), nlive=int(len(live)),
                th=dict(ic2=num(p2["ic60"], 3), ic10=num(p10["ic60"], 3), ex2=num(p2["ex60"], 1), ex10=num(p10["ex60"], 1)),
                hist=[[a, num(b, 3), num(c, 1), num(d, 3), num(e, 1)] for a, b, c, d, e in
                      r.loc[r["ic20"].notna(), ["date", "ic60", "ex60", "ic20", "ex20"]].values.tolist()])


# ---------------------------------------------------------------- 线上：收盘打分落盘 + 结算
def fill_kl(S, t: pd.DataFrame):
    """并行补齐打分池的 K 线（S.chart_data 只取前 20 只，参数与它一致）并预热溢价率历史缓存"""
    def one(r):
        try:
            S.premium_hist(r["code"])
            if r["code"] not in S.KL:
                q = S.tencent([r["bsym"], r["ssym"]])
                S.KL[r["code"]] = (S.with_amount_turn(S.kline(r["bsym"], 85), q.get(r["bsym"])),
                                   S.with_amount_turn(S.kline(r["ssym"], 85), q.get(r["ssym"])))
        except Exception as e:
            print("监控池数据失败", r["code"], r["name"], e)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, [r for _, r in t.iterrows()]))


def guarded(fn, timeout: float):
    """监控只是附加功能：异常或超时都不能拖垮选债任务（Actions 超时会导致当天记录丢失）"""
    def run_():
        try:
            fn()
        except Exception as e:
            print("模型效用检验失败（不影响信号）：", repr(e))

    th = threading.Thread(target=run_, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        print(f"模型效用检验超过 {timeout:.0f}s，本次跳过（不影响信号）")


def _settle(S, sc: pd.DataFrame, date: str, opens: dict) -> set:
    pend = sc["next_open"].isna() & (sc["date"] < date)
    done = set()
    if not pend.any():
        return done
    cal = S.kline("sh000001", 15)["date"]
    prev = cal[cal < date].max()
    for i in sc.index[pend]:
        d, o = sc.at[i, "date"], None
        if d == prev:
            o = opens.get(sc.at[i, "code"])
        else:  # 漏跑过：取该债在打分日之后第一根日K的开盘价
            try:
                k = S.kline(sc.at[i, "bsym"], 40)
                o = k.loc[k["date"] > d, "open"].iloc[0]
            except Exception:
                pass
        if o and o > 0:
            sc.at[i, "next_open"] = o
            done.add(d)
    return done


def settle(S, state: str, date: str, today: pd.DataFrame) -> pd.DataFrame:
    """用开盘价结算之前的打分并记录读数，返回打分表（开盘后任务调用；收盘任务兜底）"""
    sp, lp = os.path.join(state, "monitor_scores.csv"), os.path.join(state, "monitor_live.csv")
    sc = _read(sp, SCORE_COLS)
    sc["next_open"] = sc["next_open"].astype(float)
    done = _settle(S, sc, date, today.set_index("code")["open"].to_dict())
    rows = []
    for d in sorted(done):
        g = sc[sc["date"] == d].copy()
        g["net"] = g["next_open"] / g["close"].astype(float) - 1 - COST
        m = day_metrics(g)
        if m:
            rows.append(dict(date=d, src="live", **m))
            print(f"模型效用结算 {d}：IC {m['ic']:.3f} · 超额 {m['ex']:.1f}bp（{len(g)} 只）")
    if rows:
        live = _read(lp, DAY_COLS)
        parts = [p for p in (live[~live["date"].isin(done)], pd.DataFrame(rows)) if len(p)]
        pd.concat(parts).sort_values("date")[DAY_COLS].to_csv(lp, index=False)
    if done:
        sc[SCORE_COLS].to_csv(sp, index=False)
    return sc


def run(S, state: str, date: str, today: pd.DataFrame, scored: pd.DataFrame):
    """结算之前的打分、写入当日打分。scored：列为 SCORE_COLS（不含 next_open）"""
    sc = settle(S, state, date, today)
    parts = [p for p in (sc[sc["date"] != date], scored.assign(next_open=np.nan)) if len(p)]
    sc = pd.concat(parts, ignore_index=True)
    keep = sorted(sc["date"].unique())[-KEEP_DAYS:]
    sc[sc["date"].isin(keep)][SCORE_COLS].to_csv(os.path.join(state, "monitor_scores.csv"), index=False)
    print(f"监控打分已记录 {len(scored)} 只")
