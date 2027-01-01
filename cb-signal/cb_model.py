# -*- coding: utf-8 -*-
"""
LightGBM 打分：给候选转债排序。缺失的因子置为 NaN，LightGBM 可直接处理。
"""
import datetime as dt
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
MARKET = os.path.join(HERE, "state", "market.csv")
# 已知休市日（用于“距下一交易日天数”，未列出的节假日按周末计算）
HOLIDAYS = {"2027-01-01", "2027-02-08", "2027-02-09", "2027-02-10", "2027-02-11", "2027-02-12"}

_BOOSTER, _META = None, None
LAST_F = None


def load_model():
    global _BOOSTER, _META
    if _BOOSTER is None:
        import lightgbm as lgb
        _BOOSTER = lgb.Booster(model_file=os.path.join(MODEL_DIR, "lgb.txt"))
        with open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8") as f:
            _META = json.load(f)
    return _BOOSTER, _META


def next_gap_days(date: str) -> int:
    d = pd.Timestamp(date)
    n = d + pd.Timedelta(days=1)
    while n.weekday() >= 5 or n.strftime("%Y-%m-%d") in HOLIDAYS:
        n += pd.Timedelta(days=1)
    return (n - d).days


def load_market() -> pd.DataFrame:
    if os.path.exists(MARKET):
        return pd.read_csv(MARKET)
    return pd.DataFrame(columns=["date", "mkt_med"])


def save_market(date: str, mkt_med: float):
    m = load_market()
    m = pd.concat([m[m["date"] != date], pd.DataFrame([dict(date=date, mkt_med=round(mkt_med, 6))])])
    m.sort_values("date").tail(60).to_csv(MARKET, index=False)


def _with_today(k: pd.DataFrame, date: str, o, c, h, l) -> pd.DataFrame:
    """日K最后一根若不是今天则补上；是今天则用快照价格覆盖（盘中日K的收盘=现价）"""
    if k is None or len(k) == 0:
        return k
    k = k[["date", "open", "close", "high", "low"]].copy()
    row = dict(date=date, open=o, close=c, high=h, low=l)
    if k["date"].iloc[-1] == date:
        for kk, v in row.items():
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                k.loc[k.index[-1], kk] = v
    else:
        k = pd.concat([k, pd.DataFrame([row])], ignore_index=True)
    return k.reset_index(drop=True)


def _streak_pos(x: pd.Series) -> int:
    n = 0
    for v in reversed(list(x)):
        if v > 0:
            n += 1
        else:
            break
    return n


def features(t: pd.DataFrame, a: pd.DataFrame, h: pd.DataFrame, kl: dict, date: str, bad: set, n: int = 20) -> pd.DataFrame:
    """t: 剔除风险后按成交额排名的候选（含 rank、prem_ma5、top_days）；a: 全市场快照；h: 今日之前的历史快照"""
    days = sorted(h["date"].unique())
    hr = h[~h["code"].isin(bad)].copy()
    hr["rk"] = hr.groupby("date")["amount"].rank(ascending=False, method="first")
    rk_by = {d: g.set_index("code")["rk"] for d, g in hr.groupby("date")}
    am_by = h.pivot_table(index="date", columns="code", values="amount")
    pm_by = h.pivot_table(index="date", columns="code", values="premium")
    total_hist = h.groupby("date")["amount"].sum()
    t10_hist = hr[hr["rk"] <= 10].groupby("date")["amount"].sum()
    total = a["amount"].sum()
    t10 = t[t["rank"] <= 10]
    mk = load_market()
    mk = mk[mk["date"] < date]
    mkt_med = a["r_cb"].median()
    meds = list(mk["mkt_med"].tail(4)) + [mkt_med]
    common = dict(
        mkt_up=(a["r_cb"] > 0).mean(), mkt_med=mkt_med, mkt_gap=a["gap"].median(),
        mkt_amt_x=total / total_hist.tail(20).mean() if len(total_hist) >= 10 else np.nan,
        mkt_5d=float(np.prod([1 + x for x in meds]) - 1) if len(meds) >= 4 else np.nan,
        t10_red=int((t10["gap"] > 0).sum()), t10_gap=t10["gap"].mean(), t10_min=t10["gap"].min(), t10_max=t10["gap"].max(),
        t10_amt_x=t10["amount"].sum() / t10_hist.tail(20).mean() if len(t10_hist) >= 10 else np.nan,
        gap_days=next_gap_days(date), weekday=pd.Timestamp(date).weekday())
    rows = []
    for idx, r in t.head(n).iterrows():
        c = r["code"]
        f = dict(common)
        f["gap"], f["r_cb"], f["r_stk"] = r["gap"], r["r_cb"], r["r_stk"]
        f["gap_vs_t10"] = r["gap"] - common["t10_gap"]
        f["conv_premium"] = r["premium"]
        f["log_prem"] = np.log1p(max(r["premium"], -50) / 100)
        f["prem_dev"] = r["premium"] - r["prem_ma5"]
        f["prem_dev_rel"] = r["premium"] / r["prem_ma5"] - 1 if r["prem_ma5"] else np.nan
        ph = pm_by[c].dropna() if c in pm_by else pd.Series(dtype=float)
        f["prem_chg"] = r["premium"] - ph.iloc[-1] if len(ph) else np.nan
        f["log_px"] = np.log10(r["price"])
        f["log_amt"] = np.log10(r["amount"]) if r["amount"] > 0 else np.nan
        f["amt_share"] = r["amount"] / total
        am = am_by[c].dropna() if c in am_by else pd.Series(dtype=float)
        f["amt_x1"] = r["amount"] / am.iloc[-1] if len(am) and am.iloc[-1] > 0 else np.nan
        f["amt_x5"] = r["amount"] / am.tail(5).mean() if len(am) >= 3 else np.nan
        f["amt_x20"] = r["amount"] / am.tail(20).mean() if len(am) >= 10 else np.nan
        f["rk"] = r["rank"]
        prev_rk = rk_by[days[-1]].get(c, np.nan) if days else np.nan
        f["rk_chg"] = prev_rk - r["rank"]
        past = [rk_by[d].get(c, np.nan) for d in days[-9:]]
        f["top10_3d"] = sum(1 for x in past[-2:] if x <= 10) + (r["rank"] <= 10)
        f["top20_3d"] = sum(1 for x in past[-2:] if x <= 20) + (r["rank"] <= 20)
        f["top10_10d"] = sum(1 for x in past if x <= 10) + (r["rank"] <= 10)
        hi, lo, op, pv, px = r.get("high", np.nan), r.get("low", np.nan), r["open"], r["prev"], r["price"]
        rng = hi - lo
        f["clv"] = (px - lo) / rng if rng and rng > 0 else 0.5
        f["hi_range"] = hi / lo - 1 if lo and lo > 0 else np.nan
        f["upper_sh"] = (hi - max(op, px)) / px
        f["lower_sh"] = (min(op, px) - lo) / px
        f["cb_oret"] = op / pv - 1 if pv else np.nan
        f["cb_intra"] = px / op - 1 if op else np.nan
        f["issue_size"] = r.get("issue_size", np.nan)
        f["nth_day"] = int(np.busday_count(pd.Timestamp(r["list_date"]).date(), pd.Timestamp(date).date()))
        b, s = kl.get(c, (None, None))
        b = _with_today(b, date, op, px, hi, lo)
        s = _with_today(s, date, None, r.get("s_price", np.nan), None, None)
        if b is not None and s is not None and len(b) > 3 and len(s) > 3:
            m = b.merge(s[["date", "close"]].rename(columns={"close": "s_close"}), on="date", how="inner")
            rb = m["close"].pct_change()
            rs = m["s_close"].pct_change()
            gp = (rb - rs).dropna()
            cl, sc = m["close"], m["s_close"]
            f["c3"] = cl.iloc[-1] / cl.iloc[-4] - 1 if len(cl) > 3 else np.nan
            f["c10"] = cl.iloc[-1] / cl.iloc[-11] - 1 if len(cl) > 10 else np.nan
            f["s3"] = sc.iloc[-1] / sc.iloc[-4] - 1 if len(sc) > 3 else np.nan
            f["s10"] = sc.iloc[-1] / sc.iloc[-11] - 1 if len(sc) > 10 else np.nan
            f["gap3"] = gp.tail(3).sum() if len(gp) >= 3 else np.nan
            f["red"] = _streak_pos(gp)
            f["vol20"] = rb.dropna().tail(20).std() if rb.notna().sum() >= 10 else np.nan
            cv = 100 / r["conv_price"] * s["close"]
            f["trig"] = int((cv.tail(30) >= 130).sum())
        rows.append(pd.Series(f, name=idx))
    return pd.DataFrame(rows)


def score(t: pd.DataFrame, a: pd.DataFrame, h: pd.DataFrame, kl: dict, date: str, bad: set) -> pd.Series:
    global LAST_F
    booster, meta = load_model()
    F = features(t, a, h, kl, date, bad)
    LAST_F = F
    if len(F) == 0:
        return pd.Series(dtype=float)
    X = F.reindex(columns=meta["features"]).astype(float)
    return pd.Series(booster.predict(X), index=F.index)


def meta_info() -> dict:
    try:
        return load_model()[1]
    except Exception:
        return {}
