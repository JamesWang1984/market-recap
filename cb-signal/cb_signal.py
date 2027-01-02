# -*- coding: utf-8 -*-
"""
可转债信号 —— 盘中选债 + 手机网页 + 推送提醒（GitHub Actions 运行）

模式（按北京时间自动判断，也可 --mode 指定）
  signal  15:00 前：计算候选，更新网页并推送
  close   15:00 后：记录当日收盘快照、结算上一交易日入选

推送渠道（仓库 Settings → Secrets and variables → Actions 中配置，未配置的跳过）
  NTFY_TOPIC       ntfy 主题名（手机装 ntfy App 订阅同名主题）
  PUSHPLUS_TOKEN   PushPlus（微信）
  SERVERCHAN_KEY   Server酱（微信）
"""
import argparse
import datetime as dt
import functools
import html
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cb_model  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "state")
HIST = os.path.join(STATE, "history.csv")
PICKS = os.path.join(STATE, "picks.csv")
PICKS_M = os.path.join(STATE, "picks_model.csv")
NOTIFIED = os.path.join(STATE, "notified.json")
PAGE = os.path.join(HERE, "index.html")
LATEST = os.path.join(HERE, "latest.json")
CHARTS = os.path.join(HERE, "charts.json")
TZ = dt.timezone(dt.timedelta(hours=8))
UA = {"User-Agent": "Mozilla/5.0"}
SH_CB = ("110", "111", "113", "118")
TOP, MIN_DAYS_TOP, N_PICK = 10, 2, 3
PAGE_URL = os.environ.get("PAGE_URL", "https://jameswang1984.github.io/market-recap/cb-signal/")


# ---------------------------------------------------------------- 数据
def get_json(url, params=None, tries=3):
    for i in range(tries):
        try:
            return requests.get(url, params=params, headers=UA, timeout=20).json()
        except Exception:
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"请求失败：{url}")


def cb_list() -> pd.DataFrame:
    """东财转债列表（在市转债、正股、当前转股价）"""
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    p = {"sortColumns": "PUBLIC_START_DATE", "sortTypes": "-1", "pageSize": "500", "pageNumber": "1",
         "reportName": "RPT_BOND_CB_LIST",
         "columns": "SECURITY_CODE,SECURITY_NAME_ABBR,CONVERT_STOCK_CODE,SECURITY_SHORT_NAME,LISTING_DATE,DELIST_DATE,ACTUAL_ISSUE_SCALE,EXPIRE_DATE",
         "quoteColumns": "f235~10~SECURITY_CODE~TRANSFER_PRICE",
         "source": "WEB", "client": "WEB"}
    first = get_json(url, p)
    rows = list(first["result"]["data"])
    for pg in range(2, first["result"]["pages"] + 1):
        p["pageNumber"] = str(pg)
        rows += get_json(url, p)["result"]["data"]
    d = pd.DataFrame(rows)
    d = d[d["LISTING_DATE"].notna() & d["DELIST_DATE"].isna()].copy()
    d["LISTING_DATE"] = pd.to_datetime(d["LISTING_DATE"])
    d["TRANSFER_PRICE"] = pd.to_numeric(d["TRANSFER_PRICE"], errors="coerce")
    d["EXPIRE_DATE"] = pd.to_datetime(d["EXPIRE_DATE"])
    return d.rename(columns={"SECURITY_CODE": "code", "SECURITY_NAME_ABBR": "name", "CONVERT_STOCK_CODE": "scode",
                             "SECURITY_SHORT_NAME": "sname", "LISTING_DATE": "list_date", "TRANSFER_PRICE": "conv_price",
                             "ACTUAL_ISSUE_SCALE": "issue_size", "EXPIRE_DATE": "expire_date"})


def tencent(symbols) -> dict:
    """腾讯实时行情：现价、昨收、开盘、成交额(元)、时间"""
    out = {}
    for i in range(0, len(symbols), 60):
        url = "https://qt.gtimg.cn/q=" + ",".join(symbols[i:i + 60])
        t = None
        for k in range(3):
            try:
                t = requests.get(url, headers=UA, timeout=20).content.decode("gbk", "ignore")
                break
            except Exception:
                time.sleep(2 * (k + 1))
        for line in (t or "").split(";"):
            if "~" not in line:
                continue
            f = line.split("~")
            key = line.split("=")[0].strip().split("_")[-1]
            try:
                out[key] = dict(price=float(f[3]), prev=float(f[4]), open=float(f[5]),
                                amount=float(f[37]) * 1e4, time=f[30], vol=float(f[6] or 0),
                                turn=float(f[38] or 0), high=float(f[33] or 0), low=float(f[34] or 0))
            except (ValueError, IndexError):
                pass
    return out


def snapshot() -> pd.DataFrame:
    cb = cb_list()
    cb_sym = {c: ("sh" if c.startswith(SH_CB) else "sz") + c for c in cb["code"]}
    st_sym = {s: ("sh" if s.startswith(("6", "9")) else "sz") + s for s in cb["scode"]}
    qb, qs = tencent(list(cb_sym.values())), tencent(sorted(set(st_sym.values())))
    rows = []
    for _, r in cb.iterrows():
        a, s = qb.get(cb_sym[r["code"]]), qs.get(st_sym[r["scode"]])
        if not a or not s or min(a["price"], a["prev"], s["price"], s["prev"]) <= 0 or not r["conv_price"] > 0:
            continue
        cv = 100 / r["conv_price"] * s["price"]
        rows.append(dict(code=r["code"], name=r["name"], scode=r["scode"], sname=r["sname"], list_date=r["list_date"],
                         conv_price=r["conv_price"], bsym=cb_sym[r["code"]], ssym=st_sym[r["scode"]],
                         issue_size=pd.to_numeric(r.get("issue_size"), errors="coerce"),
                         price=a["price"], open=a["open"], prev=a["prev"], high=a["high"], low=a["low"],
                         s_price=s["price"], r_cb=a["price"] / a["prev"] - 1,
                         r_stk=s["price"] / s["prev"] - 1, amount=a["amount"],
                         premium=(a["price"] / cv - 1) * 100, qtime=a["time"]))
    d = pd.DataFrame(rows)
    d["gap"] = d["r_cb"] - d["r_stk"]
    d["rank"] = d["amount"].rank(ascending=False, method="first")
    return d


# ---------------------------------------------------------------- 复盘图数据（页面点击候选显示）
COST = 0.0004
PRIOR = dict(p=0.517, win=0.0139, loss=0.0087, n=30)   # n=先验权重（相当于 30 笔）
LIMIT_TOL = 1e-6                                         # 涨停价比较容差；涨停价=昨收×1.2 四舍五入至 0.001（沪深转债 ±20%）
MAX_POS = 1 / 3                                          # 单只上限
GAP_STRONG, GAP_BOOST = 0.06, 1.5
CONC_CAP = 0.75
MODEL_HI, MODEL_W = 0.002, (0.6, 0.4, 1 / 3)   # 模型分 >0.2% / 普通 / <0 的单只仓位


def _norm(w):
    s = sum(w)
    return [x / max(s, 1.0) for x in w]


def w_stable(gaps):
    """稳健仓位"""
    return _norm([0.5 if g > GAP_STRONG else 1 / 3 for g in gaps])


def w_conc(gaps):
    """集中仓位"""
    raw = [GAP_BOOST if g > GAP_STRONG else 1.0 for g in gaps]
    return _norm([min(x / sum(raw), CONC_CAP) for x in raw]) if raw else []


def w_model(scores):
    """模型版仓位"""
    hi, mid, neg = MODEL_W
    return _norm([hi if s > MODEL_HI else (neg if s < 0 else mid) for s in scores])


def sizing(r: pd.Series) -> dict:
    """按同类历史净收益定仓位"""
    r = r.dropna()
    n, w, l = len(r), r[r > 0], r[r <= 0]
    k = PRIOR["n"]
    p = (len(w) + k * PRIOR["p"]) / (n + k)
    aw = (w.sum() + k * PRIOR["p"] * PRIOR["win"]) / (len(w) + k * PRIOR["p"])
    al = (-l.sum() + k * (1 - PRIOR["p"]) * PRIOR["loss"]) / (len(l) + k * (1 - PRIOR["p"]))
    b = aw / al
    kelly = p - (1 - p) / b
    k0 = PRIOR["p"] - (1 - PRIOR["p"]) / (PRIOR["win"] / PRIOR["loss"])
    ratio = kelly / k0
    pos = MAX_POS if ratio >= 0.8 else (MAX_POS * max(ratio, 0.25) if ratio > 0 else MAX_POS / 4)
    rd = lambda x, d=4: None if pd.isna(x) else round(float(x), d)
    return dict(n=n, win=rd(len(w) / n if n else float("nan"), 3), avg=rd(r.mean() * 100 if n else float("nan"), 3),
                b_raw=rd(w.mean() / -l.mean() if len(w) and len(l) and l.mean() < 0 else float("nan"), 2),
                p=rd(p, 3), b=rd(b, 2), kelly=rd(kelly, 3), pos=rd(pos, 3))
def kline(sym: str, n: int) -> pd.DataFrame:
    j = get_json(f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,,,{n},")
    d = j["data"][sym]
    rows = d.get("day") or d.get("qfqday") or []
    k = pd.DataFrame([x[:6] for x in rows], columns=["date", "open", "close", "high", "low", "vol"])
    k[["open", "close", "high", "low", "vol"]] = k[["open", "close", "high", "low", "vol"]].astype(float)
    return k


def dl_flag(r) -> "str | None":
    """退市风险提示（页面红标）：正股退市整理期 / 正股ST / 正股价逼近面值退市线（1元，预警区<1.5）"""
    nm = str(r.get("name") or "")
    sn = str(r.get("sname") or "")
    sp = r.get("s_price")
    if "退" in nm:
        return "整理期"
    low = sp is not None and not pd.isna(sp) and float(sp) < 1.5
    if "ST" in sn:
        return "正股ST" + (f" ¥{float(sp):.2f}" if low else "")
    if low:
        return f"正股¥{float(sp):.2f} 逼近面值"
    return None


@functools.lru_cache(maxsize=None)  # 单次运行内数据不变，图表/因子/监控共用
def premium_hist(code: str) -> dict:
    p = {"sty": "ALL", "token": "894050c76af8597a853f5b408b759f5d", "st": "date", "sr": "-1", "source": "WEB",
         "type": "RPTA_WEB_KZZ_LS", "filter": f'(zcode="{code}")', "p": "1", "ps": "120"}
    data = ((get_json("https://datacenter-web.eastmoney.com/api/data/get", p) or {}).get("result") or {}).get("data") or []
    return {x["DATE"][:10]: float(x["SWAPOR"]) for x in data if x.get("SWAPOR") is not None}


def with_amount_turn(k: pd.DataFrame, q: dict) -> pd.DataFrame:
    """腾讯日K只有成交量；用今日实时 成交额/成交量/换手率 标定单位（手/股）和流通量（转债为剩余规模）"""
    k = k.copy()
    unit = 1.0
    if q and q["vol"] > 0 and q["amount"] > 0:
        unit = 10 ** round(float(np.log10(q["amount"] / (q["vol"] * q["price"]))))
    k["amt"] = k["vol"] * unit * k["close"] / 1e8
    k["turn"] = k["vol"] / q["vol"] * q["turn"] if q and q["vol"] > 0 and q["turn"] > 0 else float("nan")
    return k


KL = {}   # code -> (转债日K, 正股日K)，供模型因子使用


def chart_data(t: pd.DataFrame, n_show=60) -> dict:
    out = {}
    for _, r in t.head(2 * TOP).iterrows():
        try:
            q = tencent([r["bsym"], r["ssym"]])
            b = with_amount_turn(kline(r["bsym"], n_show + 25), q.get(r["bsym"]))
            s = with_amount_turn(kline(r["ssym"], n_show + 25), q.get(r["ssym"]))
            KL[r["code"]] = (b.copy(), s.copy())
            b = b.merge(s.add_prefix("s_").rename(columns={"s_date": "date"}), on="date", how="inner")
            # 溢价率：东财历史收盘值优先；缺失（如盘中当天）用当前转股价计算
            b["prem"] = (b["close"] / (100 / r["conv_price"] * b["s_close"]) - 1) * 100
            try:
                em = premium_hist(r["code"])
                b["prem"] = b["date"].map(em).fillna(b["prem"])
            except Exception as e:
                print("溢价率历史失败", r["code"], e)
            b.loc[b.index[-1], "prem"] = r["premium"]
            for m in (5, 10, 20):
                b[f"ma{m}"] = b["prem"].rolling(m).mean()
            b["gap"] = (b["close"] / b["close"].shift(1) - b["s_close"] / b["s_close"].shift(1)) * 100
            # 盘中 gap 变化 = 收盘(或当前) gap − 开盘 gap，开盘 gap = 转债开盘涨跌 − 正股开盘涨跌
            b["open_gap"] = (b["open"] / b["close"].shift(1) - b["s_open"] / b["s_close"].shift(1)) * 100
            b["intra"] = b["gap"] - b["open_gap"]
            b["open_ret"] = (b["open"] / b["close"].shift(1) - 1) * 100
            b["prev_gap"] = b["gap"].shift(1)
            b = b.tail(n_show)
            # 同类信号（gap>0 且溢价>MA5，不含上榜条件）在近 n_show 日内的次日开盘表现
            nxt = b["open_ret"].shift(-1) - COST * 100
            sig = (b["gap"] > 0) & (b["prem"] > b["ma5"]) & nxt.notna()
            stat = sizing(nxt[sig] / 100)
            col = lambda c, d=3: [None if pd.isna(v) else round(float(v), d) for v in b[c]]
            out[r["code"]] = dict(
                name=r["name"], sname=r["sname"], scode=r["scode"], dates=[x[5:] for x in b["date"]],
                cb=[[o, c, lo, h] for o, c, lo, h in zip(col("open"), col("close"), col("low"), col("high"))],
                st=[[o, c, lo, h] for o, c, lo, h in zip(col("s_open"), col("s_close"), col("s_low"), col("s_high"))],
                cb_amt=col("amt"), cb_turn=col("turn", 1), st_amt=col("s_amt"), st_turn=col("s_turn", 2),
                prem=col("prem", 2), ma5=col("ma5", 2), ma10=col("ma10", 2), ma20=col("ma20", 2),
                open_ret=col("open_ret", 2), gap=col("gap", 1), prev_gap=col("prev_gap", 1), intra=col("intra", 2), stat=stat)
        except Exception as e:
            print("图表数据失败", r["code"], r["name"], e)
    return out


# ---------------------------------------------------------------- 公告预警
ANN_KEYS = ("转股价格", "下修", "向下修正", "开始转股", "强制赎回", "提前赎回", "赎回", "回售", "质押", "减持", "持有比例",
            "异常波动", "风险提示", "问询", "监管", "立案", "处罚", "停牌", "退市", "诉讼", "违规", "业绩预告", "终止", "暂停",
            "债券持有人会议")
ANN_BENIGN = ("理财", "现金管理", "付息", "受托管理事务报告", "募集资金专户")


def _hot(title: str) -> int:
    if any(b in title for b in ANN_BENIGN):
        return 0
    if "赎回" in title and not any(k in title for k in ("转债", "可转")):
        return 0
    return int(any(k in title for k in ANN_KEYS))


CN_HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "http://www.cninfo.com.cn/", "X-Requested-With": "XMLHttpRequest"}


def _cninfo_org(scode: str) -> "str | None":
    r = requests.post("http://www.cninfo.com.cn/new/information/topSearch/query",
                      data={"keyWord": scode, "maxSecNum": 10, "maxListNum": 5}, headers=CN_HEADERS, timeout=15).json()
    lst = r if isinstance(r, list) else (r.get("keyBoardList") or [])
    for x in lst:
        if x.get("code") == scode:
            return x.get("orgId")
    return None


def _cninfo_announcements(scode: str, date: str, days=7) -> "list | None":
    """巨潮资讯网（法定披露平台）：近 days 天正股公告，链接为网页详情页；失败返回 None 走东财兜底"""
    try:
        org = _cninfo_org(scode)
        if not org:
            return None
        plate = "sse" if scode.startswith(("6", "9")) else "szse"
        since = (pd.Timestamp(date) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        r = requests.post("http://www.cninfo.com.cn/new/hisAnnouncement/query",
                          data={"pageNum": 1, "pageSize": 15, "column": plate, "tabName": "fulltext",
                                "stock": f"{scode},{org}", "seDate": f"{since}~{date}", "isHLtitle": "false"},
                          headers=CN_HEADERS, timeout=15).json()
        out = []
        for a in r.get("announcements") or []:
            aid, at = a.get("announcementId"), a.get("announcementTime")
            if not aid or not at:
                continue
            title = (a.get("announcementTitle") or "").replace("<em>", "").replace("</em>", "")
            day = (pd.Timestamp(int(at), unit="ms") + pd.Timedelta(hours=8)).strftime("%m-%d")
            url = (f"http://www.cninfo.com.cn/new/disclosure/detail?plate={plate}&stockCode={scode}"
                   f"&orgId={org}&announcementId={aid}&announcementTime={at}")
            out.append([day, title, _hot(title), url])
        return out
    except Exception:
        return None


def _em_announcements(scode: str, date: str, days=7) -> "list | None":
    """东财公告（主源）：链接为 wap 版详情页（np-info.eastmoney.com，移动端实测不跳转）；API 失败返回 None 走巨潮兜底"""
    try:
        j = get_json("https://np-anotice-stock.eastmoney.com/api/security/ann",
                     {"sr": -1, "page_size": 15, "page_index": 1, "ann_type": "A", "client_source": "web", "stock_list": scode})
    except Exception:
        return None
    since = pd.Timestamp(date) - pd.Timedelta(days=days)
    out = []
    for x in (j.get("data") or {}).get("list") or []:
        art = x.get("art_code") or ""
        if not art:
            continue
        tm = (x.get("display_time") or x.get("notice_date") or "")[:16]
        if not tm or pd.Timestamp(tm) < since:
            continue
        title = (x.get("title") or "").split(":", 1)[-1].split("：", 1)[-1]
        out.append([tm[5:], title, _hot(title), f"https://np-info.eastmoney.com/wap/notice/?infocode={art}"])
    return out


def announcements(scode: str, date: str, days=7) -> list:
    out = _em_announcements(scode, date, days)
    if out is None:
        out = _cninfo_announcements(scode, date, days)
    return out or []


# ---------------------------------------------------------------- 规则
def load_hist() -> pd.DataFrame:
    if os.path.exists(HIST):
        return pd.read_csv(HIST, dtype={"code": str})
    return pd.DataFrame(columns=["date", "code", "amount", "premium"])


def redeem_risk(today: pd.DataFrame, date: str) -> pd.Series:
    """集思录强赎状态 → 与策略不兼容/有突发风险的原因（空串 = 正常）
    主源失败时退化为东财备用：到期日（EXPIRE_DATE）+ 深度强赎触发区（转股价值≥150，按溢价反推）"""
    reason = pd.Series("", index=today.index)
    limit = pd.Timestamp(date) + pd.Timedelta(days=30)
    try:
        r = requests.post("https://www.jisilu.cn/data/cbnew/redeem_list/", params={"___jsl": "LST___t=1"},
                          json={"rp": "1000"}, timeout=20,
                          headers={**UA, "X-Requested-With": "XMLHttpRequest", "Referer": "https://www.jisilu.cn/data/cbnew/"})
        info = {x["cell"]["bond_id"]: x["cell"] for x in r.json()["rows"]}
    except Exception as e:
        print("集思录强赎数据获取失败，改用东财备用过滤：", e)
        try:
            cl = cb_list()
            exp = dict(zip(cl["code"], pd.to_datetime(cl["expire_date"])))
            cv = today["price"] / (1 + today["premium"] / 100)
            for i, code in today["code"].items():
                e0 = exp.get(code)
                if e0 is not None and pd.notna(e0) and e0 <= limit:
                    reason[i] = f"{e0:%m-%d} 到期（备用源）"
                elif cv.get(i, 0) >= 150:
                    reason[i] = "深度强赎区（备用口径，请核实）"
            today.attrs["redeem_ok"] = "backup"
        except Exception as e2:
            print("东财备用源也失败，本次不做强赎过滤：", e2)
            today.attrs["redeem_ok"] = False
        return reason
    today.attrs["redeem_ok"] = True
    for i, code in today["code"].items():
        c = info.get(code)
        if not c:
            continue
        icon, real, need = c.get("redeem_icon") or "", c.get("redeem_real_days") or 0, c.get("redeem_count_days") or 15
        if icon == "R":
            reason[i] = "已公告强赎"
        elif c.get("delist_dt") and pd.Timestamp(c["delist_dt"]) <= limit:
            reason[i] = f"{c['delist_dt'][5:]} 最后交易"
        elif icon != "G" and real >= need - 5:
            reason[i] = f"强赎计数 {real}/{need}，可能随时公告"
    # 不赎承诺（G）：解析承诺到期/计数重开日，≤60 天给页面倒计时提醒（不剔除）
    pdays = {}
    for code, c in info.items():
        if (c.get("redeem_icon") or "") != "G":
            continue
        ds = re.findall(r"(\d{4})年(\d{1,2})月(\d{1,2})日", str(c.get("force_redeem") or ""))
        if not ds:
            continue
        end = max(pd.Timestamp(int(y), int(m), int(d)) for y, m, d in ds)
        d2 = (end - pd.Timestamp(date)).days
        if 0 <= d2 <= 60:
            pdays[code] = d2
    today["pexp"] = today["code"].map(pdays)
    return reason


def evaluate(today: pd.DataFrame, date: str) -> pd.DataFrame:
    h = load_hist()
    h = h[h["date"] < date].copy()
    days = sorted(h["date"].unique())
    t = today.copy()
    if "risk" not in t:
        t["risk"] = ""
    pool = t["risk"] == ""
    bad = set(t.loc[~pool, "code"])
    # 先剔除不兼容/有强赎风险的转债，再按成交额排名（历史排名同样剔除这些代码）
    h = h[~h["code"].isin(bad)]
    h["rank"] = h.groupby("date")["amount"].rank(ascending=False, method="first")
    t["rank_all"] = t["rank"]
    t["rank"] = t["amount"].where(pool).rank(ascending=False, method="first")
    top_prev = h[h["date"].isin(days[-2:]) & (h["rank"] <= TOP)].groupby("code").size()
    prem4 = h[h["date"].isin(days[-4:])].groupby("code")["premium"].agg(["sum", "count"])
    t["top_prev"] = t["code"].map(top_prev).fillna(0)
    t["top_days"] = t["top_prev"] + (t["rank"] <= TOP)
    t["prem4_sum"] = t["code"].map(prem4["sum"])
    t["prem4_cnt"] = t["code"].map(prem4["count"]).fillna(0)
    t["prem_ma5"] = (t["prem4_sum"] + t["premium"]) / 5
    t.loc[t["prem4_cnt"] < 4, "prem_ma5"] = float("nan")
    young = t["list_date"] > pd.Timestamp(date) - pd.Timedelta(days=7)
    t["young"] = young
    t["ok_rank"] = (t["rank"] <= TOP) & (t["top_days"] >= MIN_DAYS_TOP)
    t["ok_gap"] = t["gap"] > 0
    t["ok_prem"] = t["premium"] > t["prem_ma5"]
    t["limit_px"] = (t["prev"] * 1.2).round(3)           # 沪深转债 ±20%，tick 0.001
    t["limit_up"] = t["price"] >= t["limit_px"] - LIMIT_TOL
    cand = t["ok_rank"] & t["ok_gap"] & t["ok_prem"] & ~young & (t["amount"] >= 1e7)
    t["cand"] = cand
    sel = t[cand].sort_values("amount", ascending=False).head(N_PICK).index
    t["pick"] = t.index.isin(sel)
    t.attrs["hist_days"] = days
    t.attrs["excluded"] = t[~pool & (t["rank_all"] <= 2 * TOP)].sort_values("rank_all")
    return t[pool].sort_values("rank")


# ---------------------------------------------------------------- 状态
def closed_today(date: str) -> bool:
    """历史快照只在收盘模式写入；已写过说明当天收盘记录完成。
    之后（如 GitHub 定时延迟到晚上）再跑会用盘后更新的强赎等数据改写当天入选，应跳过。"""
    return date in set(load_hist()["date"].astype(str))


def save_history(today: pd.DataFrame, date: str):
    h = load_hist()
    new = today[["code", "amount", "premium"]].assign(date=date)[["date", "code", "amount", "premium"]]
    h = pd.concat([h[h["date"] != date], new], ignore_index=True)
    keep = sorted(h["date"].unique())[-30:]
    h[h["date"].isin(keep)].round({"amount": 0, "premium": 3}).to_csv(HIST, index=False)


def load_picks(path: str = PICKS) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path, dtype={"code": str})
    return pd.DataFrame(columns=["date", "code", "name", "close", "next_open", "ret"])


def settle_and_record(t: pd.DataFrame, date: str, today: pd.DataFrame = None, col: str = "pick", path: str = PICKS):
    """用今日开盘价结算上一交易日入选，并记录今日收盘入选"""
    p = load_picks(path)
    openp = (t if today is None else today).set_index("code")["open"]
    for i in p[p["next_open"].isna() & (p["date"] < date)].index:
        c = p.at[i, "code"]
        if c in openp.index and openp[c] > 0:
            p.at[i, "next_open"] = openp[c]
            p.at[i, "ret"] = round(openp[c] / p.at[i, "close"] - 1, 5)
    p = p[p["date"] != date]
    new = t[t[col]][["code", "name", "price"]].rename(columns={"price": "close"}).assign(date=date)
    new.attrs = {}
    parts = [x for x in (p, new) if len(x)]
    out = pd.concat(parts, ignore_index=True) if parts else new
    out.reindex(columns=["date", "code", "name", "close", "next_open", "ret"]).to_csv(path, index=False)


# ---------------------------------------------------------------- 推送
def notify(title: str, text: str, html_body: str):
    sent = []
    topic = os.environ.get("NTFY_TOPIC")
    if topic:
        try:
            requests.post("https://ntfy.sh/", json={"topic": topic, "title": title, "message": text,
                                                   "click": PAGE_URL}, timeout=15).raise_for_status()
            sent.append("ntfy")
        except Exception as e:
            print("ntfy 失败", e)
    tok = os.environ.get("PUSHPLUS_TOKEN")
    if tok:
        try:
            requests.post("http://www.pushplus.plus/send", json={"token": tok, "title": title, "content": html_body,
                                                                 "template": "html"}, timeout=15).raise_for_status()
            sent.append("pushplus")
        except Exception as e:
            print("pushplus 失败", e)
    key = os.environ.get("SERVERCHAN_KEY")
    if key:
        try:
            requests.post(f"https://sctapi.ftqq.com/{key}.send",
                          data={"title": title, "desp": text + f"\n\n[打开页面]({PAGE_URL})"}, timeout=15).raise_for_status()
            sent.append("serverchan")
        except Exception as e:
            print("serverchan 失败", e)
    print("已推送：", sent or "无（未配置推送渠道）")


# ---------------------------------------------------------------- 页面
CHART_JS = r"""
function chart(code){
  var d=DATA[code];
  if(!d){document.getElementById('ovt').textContent=code+' 暂无图表数据';if(CH)CH.clear();return;}
  document.getElementById('ovt').textContent=d.name+' '+code+' / '+d.sname+' '+d.scode;
  if(!CH) CH=echarts.init(document.getElementById('cht'));
  var n=d.dates.length, idx=[0,1,2,3,4,5];
  var H=[[48,150],[220,110],[365,230],[630,230],[895,95],[1010,95]];
  var tl=['转股溢价率%','开盘涨跌%（顶部=当日gap）',d.name+' 日K',d.sname+' 日K',
          d.name+' 成交额(亿) / 换手%',d.sname+' 成交额(亿) / 换手%'];
  var grid=H.map(function(h){return {left:46,right:44,top:h[0],height:h[1]};});
  var title=H.map(function(h,i){return {text:tl[i],top:i?h[0]-20:0,left:i?46:6,textStyle:{fontSize:12,fontWeight:'normal',color:'#555'}};});
  var xAxis=idx.map(function(i){return {type:'category',gridIndex:i,data:d.dates,boundaryGap:true,
     position:i?'bottom':'top',axisLabel:{show:i===0,fontSize:10},axisTick:{show:i===0}};});
  var ya=function(g,o){return Object.assign({type:'value',gridIndex:g,scale:true,splitNumber:3,axisLabel:{fontSize:10},splitLine:{lineStyle:{color:'#eee'}}},o||{});};
  var orv=d.open_ret.filter(function(v){return v!==null;});
  var top=Math.max.apply(null,orv.concat([1])), bot=Math.min.apply(null,orv.concat([0]));
  var yAxis=[ya(0),ya(1,{scale:false,max:top*1.45+0.5,min:bot*1.3-0.5,axisLabel:{fontSize:10,formatter:function(v){return v.toFixed(0);}}}),
     ya(2),ya(3),ya(4,{scale:false}),ya(4,{scale:false,position:'right',splitLine:{show:false},axisLabel:{color:'#1f77b4',fontSize:10}}),
     ya(5,{scale:false}),ya(5,{scale:false,position:'right',splitLine:{show:false},axisLabel:{color:'#1f77b4',fontSize:10}})];
  var upc=function(k){return d[k].map(function(c){return c[1]>=c[0];});};
  var cu=upc('cb'), su=upc('st');
  var line=function(nm,arr,c,dash,y){return {name:nm,type:'line',xAxisIndex:y===undefined?0:y,yAxisIndex:y===undefined?0:y,data:arr,
     symbol:dash?'none':'circle',symbolSize:3,lineStyle:{width:dash?1:1.6,type:dash?'dashed':'solid',color:c},itemStyle:{color:c}};};
  var cdl=function(nm,arr,g){return {name:nm,type:'candlestick',xAxisIndex:g,yAxisIndex:g,data:arr,
     itemStyle:{color:'#fff',color0:DN,borderColor:UP,borderColor0:DN}};};
  var vol=function(arr,ups,g,y){return {name:'成交额',type:'bar',xAxisIndex:g,yAxisIndex:y,barWidth:'60%',
     data:arr.map(function(v,i){return {value:v,itemStyle:{color:ups[i]?UP:DN,opacity:0.55}};})};};
  var turn=function(arr,g,y){return {name:'换手%',type:'line',xAxisIndex:g,yAxisIndex:y,data:arr,symbolSize:3,
     lineStyle:{width:1.2,color:'#1f77b4'},itemStyle:{color:'#1f77b4'}};};
  var arrows={name:'盘中gap变化',type:'custom',xAxisIndex:0,yAxisIndex:0,z:5,
     data:d.prem.map(function(v,i){var g=(d.intra||[])[i];return (v==null||g==null)?null:[i,v,g];}).filter(function(x){return x;}),
     renderItem:function(params,api){
       var p=api.coord([api.value(0),api.value(1)]),g=api.value(2);
       var L=Math.max(6,Math.min(30,Math.abs(g)*3)),dir=g>=0?-1:1,c=g>=0?UP:DN,hw=3;
       var tail=p[1]-dir*L/2,tip=p[1]+dir*L/2;
       return {type:'group',children:[
         {type:'line',shape:{x1:p[0],y1:tail,x2:p[0],y2:tip},style:{stroke:c,lineWidth:1.2}},
         {type:'polyline',shape:{points:[[p[0]-hw,tip-dir*hw],[p[0],tip],[p[0]+hw,tip-dir*hw]]},style:{stroke:c,lineWidth:1.2,fill:null}}]};
     },
     tooltip:{trigger:'item',formatter:function(p){return d.dates[p.value[0]]+'<br>溢价率 '+p.value[1].toFixed(1)+'%<br>盘中gap变化 '+(p.value[2]>0?'+':'')+p.value[2].toFixed(1)+'%';}}};
  var series=[Object.assign(line('溢价率',d.prem,'#9467bd'),{symbol:'none'}),arrows,line('MA5',d.ma5,'#ff7f0e',1),line('MA10',d.ma10,'#1f77b4',1),line('MA20',d.ma20,'#7f7f7f',1),
    {name:'开盘涨跌',type:'bar',xAxisIndex:1,yAxisIndex:1,barWidth:'60%',data:d.open_ret.map(function(v,i){
       return {value:v,itemStyle:{color:v>=0?UP:DN,borderColor:d.prev_gap[i]>0?'#000':'rgba(0,0,0,0)',borderWidth:1.2}};})},
    {name:'gap',type:'scatter',xAxisIndex:1,yAxisIndex:1,symbolSize:0,silent:true,tooltip:{show:false},
     data:d.gap.map(function(v,i){return v===null?null:{value:[i,top*1.2+0.3],label:{show:true,fontSize:9,
       color:v>0?UP:DN,formatter:String(Math.round(v)).replace('-0','0')}};}).filter(function(x){return x;})},
    cdl(d.name,d.cb,2),cdl(d.sname,d.st,3),
    vol(d.cb_amt,cu,4,4),turn(d.cb_turn,4,5),vol(d.st_amt,su,5,6),turn(d.st_turn,5,7)];
  CH.setOption({animation:false,title:title,grid:grid,xAxis:xAxis,yAxis:yAxis,series:series,
    legend:{data:['溢价率','MA5','MA10','MA20'],top:0,right:4,itemWidth:16,itemHeight:6,itemGap:5,textStyle:{fontSize:10}},
    tooltip:{trigger:'axis',axisPointer:{type:'cross'},confine:true,textStyle:{fontSize:11}},
    axisPointer:{link:[{xAxisIndex:'all'}]},
    dataZoom:[{type:'inside',xAxisIndex:idx,startValue:Math.max(0,n-30),endValue:n-1}]},true);
  CH.resize();
}
"""


def pct(x, d=2):
    return "" if pd.isna(x) else f"{x * 100:+.{d}f}%"


def num(x, fmt="{:.1f}"):
    return "-" if pd.isna(x) else fmt.format(x)


APP_CSS = """
*{box-sizing:border-box}body{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;margin:0 auto;max-width:640px;background:#f2f3f7;color:#1f2329;font-size:14px}
.hd{background:linear-gradient(135deg,#1e3c72,#2a5298);color:#fff;padding:16px 16px 22px}
.hd h1{margin:0;font-size:20px;font-weight:600}.hd .meta{margin-top:6px;font-size:12px;opacity:.85;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.pill{background:rgba(255,255,255,.18);border-radius:10px;padding:1px 8px}.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#9e9e9e;margin-right:4px}
.dot.on{background:#4cff7a;animation:bl 1.5s infinite}@keyframes bl{50%{opacity:.3}}
.wrap{padding:0 12px 24px;margin-top:-12px}.sec{margin:14px 2px 8px;font-size:15px;font-weight:600;display:flex;justify-content:space-between;align-items:baseline}
.sec small{font-weight:normal;color:#8a8f99;font-size:12px}
.box{background:#fff;border-radius:12px;box-shadow:0 1px 4px rgba(0,0,0,.06);overflow:hidden}
.pk{background:#fff;border-radius:12px;box-shadow:0 1px 4px rgba(0,0,0,.06);padding:12px 14px;margin-bottom:10px;border-left:4px solid #e53935}
.pk .t{display:flex;align-items:baseline;gap:6px}.pk .nm{font-size:17px;font-weight:600}.cd{color:#8a8f99;font-size:12px}
.go{margin-left:auto;color:#2a5298;font-size:13px;cursor:pointer;padding:2px 0 2px 10px}.pk .p{margin:6px 0 8px;display:flex;align-items:baseline;gap:10px}
.pk .px{font-size:22px;font-weight:600}.pk .am{margin-left:auto;color:#8a8f99;font-size:12px}
.empty{background:#fff;border-radius:12px;padding:18px;text-align:center;color:#8a8f99}
.kv{display:flex;gap:6px;margin:10px 0 6px}.kv div{flex:1;background:#f7f8fa;border-radius:8px;padding:6px 8px;white-space:nowrap;text-align:center}
.kv div.pos{background:#fff1f0}.kv div.pos b{color:#e53935}.note{font-size:12px;color:#8a8f99;margin-bottom:8px}
.pk.gray{border-left-color:#b0b5bd}.pk.gray .kv div.pos{background:#f7f8fa}.pk.gray .kv div.pos b{color:#8a8f99}
.pk.inl{margin:0;border-radius:0;box-shadow:none;background:#fafbfc;border-bottom:1px solid #f0f1f3}
.arr{color:#c0c4cc;margin-left:6px;transition:transform .15s}.row.open .arr{transform:rotate(90deg)}
.kv span{display:block;font-size:11px;color:#8a8f99}.kv b{font-size:15px;font-weight:600}
.ck{display:flex;align-items:center;gap:6px;font-size:13px;color:#5f6670;border-top:1px dashed #eee;padding-top:8px}.ck input{width:18px;height:18px;accent-color:#e53935}
.del{color:#c0c4cc;cursor:pointer;font-size:16px}
.chips{display:flex;gap:5px;flex-wrap:wrap}.chip{font-size:11px;border-radius:6px;padding:2px 6px;background:#f1f2f4;color:#a0a4ab}
.sorts a{cursor:pointer;margin-left:7px;color:#2a5298}.sorts a.on{color:#e53935;font-weight:600}
.chip.ok{background:#e8f0fe;color:#1a56c4}.chip.warn{background:#fff4e5;color:#c25e00}.chip.bad{background:#fde8e8;color:#c62828;font-weight:600}.row.ex{cursor:default;opacity:.85}.up{color:#e53935}.dn{color:#1b9e3e}
.ann{margin:0 0 8px;font-size:12px;line-height:1.6}.ann a{display:block;color:#5f6670;text-decoration:none;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.ann a.hot{color:#c62828;font-weight:600}
.pk .t .chip{margin-left:4px}.tags{display:flex;gap:5px;flex-wrap:wrap;margin-top:6px}.tags .chip{font-size:11px}.tags .chip b{font-weight:600}
.row{display:flex;align-items:center;padding:10px 12px;border-bottom:1px solid #f0f1f3;cursor:pointer}.row:last-child{border-bottom:0}
.row.sel{background:#fff6f6}.rk{width:22px;height:22px;border-radius:50%;background:#eef0f4;color:#5f6670;font-size:12px;display:flex;align-items:center;justify-content:center;flex:none;margin-right:10px}
.row.sel .rk{background:#e53935;color:#fff}.mid{flex:1;min-width:0}.mid .nm{font-weight:600}.mid .chips{margin-top:4px}
.rt{text-align:right;flex:none;margin-left:8px}.rt .px{font-weight:600}.rt .s{font-size:12px}.rt .a{font-size:11px;color:#8a8f99}
.stat{display:flex;text-align:center;padding:12px 0}.stat div{flex:1}.stat b{display:block;font-size:17px}.stat span{font-size:11px;color:#8a8f99}
table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:8px 6px;text-align:center;border-top:1px solid #f0f1f3}th{color:#8a8f99;font-weight:normal;font-size:12px}
details{background:#fff;border-radius:12px;margin-top:10px;box-shadow:0 1px 4px rgba(0,0,0,.06)}summary{padding:12px 14px;cursor:pointer;color:#5f6670}
details .in{padding:0 14px 12px;line-height:1.75;color:#444;font-size:13px}details b{color:#1f2329}
#ov{display:none;position:fixed;inset:0;background:#fff;z-index:9;overflow-y:auto}
#ovh{position:sticky;top:0;background:#fff;padding:10px 12px;border-bottom:1px solid #eee;display:flex;justify-content:space-between;align-items:center;z-index:2}
#ovh button{font-size:15px;padding:5px 16px;border:0;border-radius:8px;background:#eef0f4}#cht{width:100%;height:1120px}
#note{font-size:12px;color:#8a8f99;padding:6px 12px 0}
"""

APP_JS = r"""
var TOP=D.top,NPICK=D.npick,LIVE=null,TIMER=null,LASTQ=null;
var TR=JSON.parse(localStorage.getItem('cbTrades')||'[]'),KL={};
function pc(x,d){if(x==null||isNaN(x))return '-';return (x>0?'+':'')+(x*100).toFixed(d==null?2:d)+'%';}
function cl(x){return x>0?'up':(x<0?'dn':'');}
function bj(){var n=new Date();return new Date(n.getTime()+(n.getTimezoneOffset()+480)*60000);}
function trading(){var t=bj(),w=t.getDay(),m=t.getHours()*60+t.getMinutes();return w>0&&w<6&&((m>=555&&m<=692)||(m>=779&&m<=905));}
function evalRows(qdate){
  var rs=D.rows.slice().sort(function(a,b){return b.amount-a.amount;});
  var n=0;
  rs.forEach(function(r,i){
    var prev=r.ph.filter(function(x){return x[0]<qdate;});
    var p4=prev.slice(-4),p2=prev.slice(-2);
    r.rank=i+1;
    r.top_days=p2.filter(function(x){return x[2]!=null&&x[2]<=TOP;}).length+(r.rank<=TOP?1:0);
    r.gap=r.r_cb-r.r_stk;
    r.ma5=p4.length>=4?(p4.reduce(function(s,x){return s+x[1];},0)+r.premium)/5:null;
    r.ok_rank=r.rank<=TOP&&r.top_days>=2;r.ok_gap=r.gap>0;r.ok_prem=r.ma5!=null&&r.premium>r.ma5;
    r.cand=r.ok_rank&&r.ok_gap&&r.ok_prem&&!r.young&&r.amount>=1e7;
    r.pick=r.cand&&n<NPICK;if(r.pick)n++;
  });
  return rs;
}
function chips(r){
  return '<div class="chips"><span class="chip'+(r.ok_rank?' ok':'')+'">上榜 '+r.top_days+'/3</span>'+
   '<span class="chip'+(r.ok_gap?' ok':'')+'">gap '+pc(r.gap,1)+'</span>'+
   '<span class="chip'+(r.ok_prem?' ok':'')+'">溢价 '+r.premium.toFixed(1)+(r.ma5==null?'':(r.premium>r.ma5?' > ':' ≤ ')+r.ma5.toFixed(1))+'</span>'+
   (r.dl?'<span class="chip bad">⚠ 退市·'+r.dl+'</span>':'')+
   (r.lu?'<span class="chip warn">涨停</span>':'')+
   ((r.ann||[]).some(function(x){return x[2];})?'<span class="chip bad">⚠ 公告</span>':'')+'</div>';
}
var OPEN={},WS={},WC={},WM={},SORTK='amt';
function sortBy(k){SORTK=k;document.querySelectorAll('.sorts a').forEach(function(a){a.className=a.getAttribute('data-k')===k?'on':'';});drawAgain();}
function norm(w){var s=w.reduce(function(a,b){return a+b;},0);return w.map(function(x){return x/Math.max(s,1);});}
function setW(map,list,w){list.forEach(function(r,i){map[r.code]=w[i];});}
function annHtml(r){
  var a=r.ann||[];if(!a.length)return '';
  return '<div class="ann">'+a.map(function(x){return '<a class="'+(x[2]?'hot':'')+'" href="'+x[3]+'" target="_blank">'+(x[2]?'⚠ ':'')+x[0]+' '+x[1]+'</a>';}).join('')+'</div>';
}
function card(r,qd,inList){
  var s=r.stat||{},on=TR.some(function(x){return x.d===qd&&x.code===r.code;});
  var f=function(v,d){return v==null?'-':v.toFixed(d);};
  var pctw=function(v){return v==null?'-':Math.round(v*100)+'%';};
  var ms=r.ms==null?'-':(r.ms>0?'+':'')+(r.ms*100).toFixed(2)+'%';
  var inM=WM[r.code]!=null,isPick=r.pick||inM;
  var tags=(r.pick?'<span class="chip ok">规则</span>':'')+(inM?'<span class="chip ok">模型</span>':'')+
    '<span class="chip">模型分 <b class="'+cl(r.ms)+'">'+ms+'</b></span>'+
    ((r.ann||[]).some(function(x){return x[2];})?'<span class="chip bad">⚠ 公告</span>':'');
  var kv='<div><span>参考买价</span><b class="'+cl(r.r_cb)+'">'+r.price.toFixed(2)+'</b></div>'+
     '<div class="pos"><span>稳健'+(r.gap>D.gs?'·强':'')+'</span><b>'+(r.pick?pctw(WS[r.code]):'-')+'</b></div>'+
     '<div class="pos"><span>集中</span><b>'+(r.pick?pctw(WC[r.code]):'-')+'</b></div>'+
     '<div class="pos"><span>模型</span><b>'+(inM?pctw(WM[r.code]):'-')+'</b></div>';
  return '<div class="pk'+(isPick?'':' gray')+(inList?' inl':'')+'"><div class="t"><span class="nm">'+r.name+'</span><span class="cd">'+r.code+'</span>'+
    '<span class="go" onclick="show(\''+r.code+'\')">复盘图 ›</span></div>'+
    '<div class="tags">'+tags+'</div>'+
    '<div class="kv">'+kv+'</div>'+annHtml(r)+
    '<div class="note">参考：近60日信号 '+(s.n||0)+' 次，胜 '+(s.win==null?'-':Math.round(s.win*100)+'%')+
    ' · 盈亏比 '+f(s.b_raw,2)+' · 均 <span class="'+cl(s.avg)+'">'+(s.avg==null?'-':(s.avg>0?'+':'')+s.avg.toFixed(2)+'%')+'</span></div>'+
    '<label class="ck"><input type="checkbox"'+(on?' checked':'')+' onchange="tick(\''+r.code+'\',\''+r.name+'\',\''+r.bsym+'\',\''+qd+'\',this.checked)">'+
    (isPick?'已按策略收盘买入，记入我的结算':'已收盘买入（非策略入选），记入我的结算')+'</label></div>';
}
function toggle(code){OPEN[code]=!OPEN[code];drawAgain();}
function draw(qdate,label){
  LASTQ=[qdate,label];
  var rs=evalRows(qdate),picks=rs.filter(function(r){return r.pick;});
  var qd=qdate;
  WS={};WC={};WM={};
  var gw=picks.map(function(r){return r.gap>D.gs?D.gb:1;}),gs=gw.reduce(function(a,b){return a+b;},0);
  setW(WS,picks,norm(picks.map(function(r){return r.gap>D.gs?0.5:1/3;})));
  setW(WC,picks,norm(gw.map(function(x){return Math.min(x/gs,D.cap);})));
  var mp=rs.filter(function(r){return r.cand&&r.ms!=null;}).sort(function(a,b){return b.ms-a.ms;}).slice(0,NPICK);
  setW(WM,mp,norm(mp.map(function(r){return r.ms>D.mhi?D.mw[0]:(r.ms<0?D.mw[2]:D.mw[1]);})));
  var all=picks.concat(mp.filter(function(r){return !r.pick;}));
  document.getElementById('picks').innerHTML=all.length?all.map(function(r){return card(r,qd,false);}).join('')
    :'<div class="empty">暂无满足全部条件的转债</div>';
  var ds=rs.slice();
  if(SORTK!='amt')ds.sort(function(a,b){var k=SORTK=='win'?'win':'b_raw',av=(a.stat||{})[k],bv=(b.stat||{})[k];return (bv==null?-1e9:bv)-(av==null?-1e9:av);});
  document.getElementById('list').innerHTML=ds.slice(0,TOP).map(function(r){
    return '<div class="row'+(r.pick?' sel':'')+(OPEN[r.code]?' open':'')+'" onclick="toggle(\''+r.code+'\')"><div class="rk">'+r.rank+'</div>'+
      '<div class="mid"><div class="nm">'+r.name+' <span class="cd">'+r.code+'</span></div>'+chips(r)+'</div>'+
      '<div class="rt"><div class="px '+cl(r.r_cb)+'">'+r.price.toFixed(2)+'</div><div class="s '+cl(r.r_cb)+'">'+pc(r.r_cb)+'</div>'+
      '<div class="a">'+(r.amount/1e8).toFixed(1)+'亿</div>'+
      (SORTK=='win'?'<div class="a">胜 '+((r.stat||{}).win==null?'-':Math.round(r.stat.win*100)+'%')+'</div>':'')+
      (SORTK=='b'?'<div class="a">盈亏 '+((r.stat||{}).b_raw==null?'-':r.stat.b_raw.toFixed(2))+'</div>':'')+
      '</div><div class="arr">›</div></div>'+
      (OPEN[r.code]?card(r,qd,true):'');
  }).join('');
  document.getElementById('st').innerHTML=label;
}
function qfmt(s){return s.slice(0,4)+'-'+s.slice(4,6)+'-'+s.slice(6,8);}
function refresh(){
  var syms=[];D.rows.forEach(function(r){syms.push(r.bsym,r.ssym);});
  var sc=document.createElement('script');sc.charset='gbk';
  sc.src='https://qt.gtimg.cn/q='+syms.join(',')+'&_='+Date.now();
  sc.onload=function(){
    var qt='';
    D.rows.forEach(function(r){
      var a=(window['v_'+r.bsym]||'').split('~'),s=(window['v_'+r.ssym]||'').split('~');
      if(a.length<40||s.length<40)return;
      var p=+a[3],pv=+a[4],sp=+s[3],spv=+s[4];
      if(!(p>0&&pv>0&&sp>0&&spv>0))return;
      r.price=p;r.r_cb=p/pv-1;r.r_stk=sp/spv-1;r.amount=+a[37]*1e4;
      r.premium=(p/(100/r.cp*sp)-1)*100;if(a[30]>qt)qt=a[30];
    });
    sc.remove();
    if(!qt)return;
    var live=trading(),hm=qt.slice(8,10)+':'+qt.slice(10,12)+':'+qt.slice(12,14);
    draw(qfmt(qt),'<span class="dot'+(live?' on':'')+'"></span>'+(live?'实时 ':'行情 ')+qfmt(qt).slice(5)+' '+hm);
  };
  sc.onerror=function(){sc.remove();};
  document.head.appendChild(sc);
}
draw(D.date,'<span class="dot"></span>定时快照 '+D.date.slice(5)+' '+D.qtime);
refresh();
setInterval(function(){if(trading())refresh();},15000);
// ---- 我的结算：勾选记录存本机 localStorage，按买入日收盘价、次日开盘价结算（腾讯日K）
function saveTR(){localStorage.setItem('cbTrades',JSON.stringify(TR));}
function tick(code,name,sym,d,on){
  TR=TR.filter(function(x){return !(x.d===d&&x.code===code);});
  if(on)TR.push({d:d,code:code,name:name,sym:sym});
  saveTR();mine();drawAgain();
}
function untick(i){if(confirm('删除这条记录？')){TR.splice(i,1);saveTR();mine();drawAgain();}}
function drawAgain(){if(LASTQ)draw(LASTQ[0],LASTQ[1]);}
function kline(sym,cb){
  if(KL[sym])return cb(KL[sym]);
  var v='kl_'+sym,s=document.createElement('script');
  s.src='https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?_var='+v+'&param='+sym+',day,,,120,&r='+Date.now();
  s.onload=function(){try{KL[sym]=window[v].data[sym].day;}catch(e){KL[sym]=[];}s.remove();cb(KL[sym]);};
  s.onerror=function(){s.remove();cb([]);};
  document.head.appendChild(s);
}
function mine(){
  var el=document.getElementById('mine');
  if(!TR.length){el.innerHTML='<div class="empty">还没有记录；在今日入选卡片里勾选即可记入</div>';return;}
  var todo=TR.filter(function(x){return x.s==null;}),left=todo.length;
  var fin=function(){
    var done=TR.filter(function(x){return x.s!=null;});
    var html='';
    if(done.length){
      var net=done.map(function(x){return x.s/x.b-1-D.cost;}),win=net.filter(function(v){return v>0;}).length;
      var avg=net.reduce(function(a,b){return a+b;},0)/net.length,cum=net.reduce(function(a,v){return a*(1+v);},1)-1;
      html+='<div class="stat"><div><b>'+done.length+'</b><span>已结算</span></div><div><b>'+Math.round(win/done.length*100)+'%</b><span>胜率</span></div>'+
        '<div><b class="'+cl(avg)+'">'+pc(avg)+'</b><span>单笔均值</span></div><div><b class="'+cl(cum)+'">'+pc(cum,1)+'</b><span>累计(复利)</span></div></div>';
    }
    html+='<table><tr><th>买入日</th><th>名称</th><th>收盘买</th><th>次日开盘</th><th>隔夜</th><th></th></tr>'+
      TR.map(function(x,i){return [x,i];}).sort(function(a,b){return a[0].d<b[0].d?1:-1;}).map(function(p){
        var x=p[0],r=x.s!=null?x.s/x.b-1-D.cost:null;
        return '<tr><td>'+x.d.slice(5)+'</td><td>'+x.name+'</td><td>'+(x.b?x.b.toFixed(2):'待收盘')+'</td><td>'+(x.s!=null?x.s.toFixed(2):'待开盘')+
          '</td><td class="'+cl(r)+'">'+(r==null?'-':pc(r))+'</td><td class="del" onclick="untick('+p[1]+')">×</td></tr>';
      }).join('')+'</table>';
    el.innerHTML=html;
  };
  if(!left)return fin();
  todo.forEach(function(x){
    kline(x.sym,function(k){
      var i=k.findIndex(function(r){return r[0]===x.d;});
      var t=bj(),today=t.getFullYear()+'-'+('0'+(t.getMonth()+1)).slice(-2)+'-'+('0'+t.getDate()).slice(-2);
      var closed=x.d<today||t.getHours()*60+t.getMinutes()>=900;
      if(i>=0&&closed)x.b=+k[i][2];
      if(i>=0&&k[i+1])x.s=+k[i+1][1];
      saveTR();if(--left===0)fin();
    });
  });
}
mine();
var UP='#d62728',DN='#2ca02c',DATA=null,CH=null;
function hide(){document.getElementById('ov').style.display='none';}
function show(code){
  document.getElementById('ov').style.display='block';
  var go=function(){chart(code);};
  var load=function(){if(DATA)return go();
    fetch('charts.json?v='+D.gen).then(function(r){return r.json();}).then(function(j){DATA=j;go();})
     .catch(function(){document.getElementById('ovt').textContent='图表数据加载失败';});};
  if(window.echarts)return load();
  document.getElementById('ovt').textContent='加载中…';
  var s=document.createElement('script');s.src='echarts.min.js';s.onload=load;document.head.appendChild(s);
}
"""


def render(t: pd.DataFrame, date: str, qtime: str, mode: str, charts: dict = None):
    charts = charts or {}
    picks = t[t["pick"]]
    h = load_hist().dropna(subset=["amount", "premium"])
    ex = t.attrs.get("excluded", pd.DataFrame(columns=["code", "name", "risk", "amount", "rank_all"]))
    h = h[~h["code"].isin(set(ex["code"]))]
    h["hrank"] = h.groupby("date")["amount"].rank(ascending=False, method="first")
    h = h[h["date"].isin(sorted(h["date"].unique())[-5:])].sort_values("date")
    ph = {c: [[d, round(p, 3), int(k)] for d, p, k in zip(g["date"], g["premium"], g["hrank"])]
          for c, g in h.groupby("code")}
    rows = []
    for _, r in t.head(2 * TOP).iterrows():
        rows.append(dict(code=r["code"], name=r["name"], bsym=r["bsym"], ssym=r["ssym"], cp=round(r["conv_price"], 4),
                         price=r["price"], r_cb=round(r["r_cb"], 6), r_stk=round(r["r_stk"], 6), amount=round(r["amount"]),
                         premium=round(r["premium"], 3), young=bool(r["young"]), lu=bool(r["limit_up"]),
                         ph=ph.get(r["code"], []),
                         stat=charts.get(r["code"], {}).get("stat"),
                         ms=None if pd.isna(r.get("ms", np.nan)) else round(float(r["ms"]), 5), ann=r.get("ann") or [],
                         dl=dl_flag(r)))
    mi = cb_model.meta_info()
    data = dict(date=date, qtime=f"{qtime[8:10]}:{qtime[10:12]}", mode=mode, top=TOP, npick=N_PICK,
                gen=f"{dt.datetime.now(TZ):%Y%m%d%H%M}", cost=COST, gs=GAP_STRONG, gb=GAP_BOOST,
                cap=CONC_CAP, mhi=MODEL_HI, mw=list(MODEL_W), mtrain=mi.get("train_end", "-"), rows=rows)
    if t.attrs.get("redeem_ok") is False:
        excl = "<div class='empty'>集思录强赎数据获取失败，本次未做强赎过滤，买前请自行确认</div>"
    elif len(ex):
        excl = "<div class='box'>" + "".join(
            f"<div class='row ex'><div class='rk'>{int(r['rank_all'])}</div><div class='mid'><div class='nm'>{html.escape(r['name'])} "
            f"<span class='cd'>{r['code']}</span></div><div class='chips'><span class='chip warn'>{html.escape(r['risk'])}</span></div></div>"
            f"<div class='rt'><div class='a'>{r['amount'] / 1e8:.1f}亿</div></div></div>" for _, r in ex.iterrows()) + "</div>"
    else:
        excl = "<div class='empty'>成交前 20 中无强赎/临近到期风险</div>"

    def record(path):
        done = load_picks(path).dropna(subset=["ret"])
        if not len(done):
            return "<div class='empty'>暂无</div>"
        net = done["ret"] - COST
        cum = (1 + net.groupby(done["date"]).mean()).prod() - 1
        return (f"<div class='stat'><div><b>{len(done)}</b><span>已结算笔数</span></div><div><b>{(net > 0).mean():.0%}</b><span>胜率</span></div>"
                f"<div><b class='{'up' if net.mean() > 0 else 'dn'}'>{net.mean() * 100:+.2f}%</b><span>单笔均值</span></div>"
                f"<div><b class='{'up' if cum > 0 else 'dn'}'>{cum:+.1%}</b><span>等权累计</span></div></div>"
                "<table><tr><th>买入日</th><th>名称</th><th>收盘买</th><th>次日开盘</th><th>隔夜</th></tr>" + "".join(
                    f"<tr><td>{r['date'][5:]}</td><td>{html.escape(r['name'])}</td><td>{r['close']:.2f}</td>"
                    f"<td>{r['next_open']:.2f}</td><td class='{'up' if r['ret'] > 0 else 'dn'}'>{pct(r['ret'])}</td></tr>"
                    for _, r in done.tail(20).iloc[::-1].iterrows()) + "</table>")
    stat, hist_rows = record(PICKS), ""
    stat_m = record(PICKS_M)
    stage = "盘中预选" if mode == "signal" else "收盘确认"
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1"><meta name="theme-color" content="#1e3c72">
<title>转债隔夜信号</title><style>{APP_CSS}</style></head><body>
<div class="hd"><h1>转债隔夜信号</h1><div class="meta"><span class="pill">{date}</span><span class="pill">{stage}</span><span id="st"></span></div></div>
<div class="wrap">
<div class="sec">今日入选 <small>标签=规则/模型选中 · 模型训练至 {mi.get("train_end", "-")[5:]}</small></div><div id="picks"></div>
<div class="sec">候选列表 <small>已剔除强赎风险 · 点击展开 · 排序<span class="sorts"><a data-k="amt" class="on" onclick="sortBy('amt')">成交额</a><a data-k="win" onclick="sortBy('win')">胜率</a><a data-k="b" onclick="sortBy('b')">盈亏比</a></span></small></div><div class="box" id="list"></div>
<div class="sec">已排除 <small>强赎/临近到期，不参与排名</small></div>{excl}
<div class="sec">我的结算 <small>勾选卡片记入 · 扣 4bp 成本</small></div><div class="box" id="mine"></div>
<details><summary>规则版全部入选的自动记录</summary><div class="in" style="padding:0">{stat}</div></details>
<details><summary>模型版全部入选的自动记录</summary><div class="in" style="padding:0">{stat_m}</div></details>
<div class="sec">说明</div>
<details><summary>数据与更新</summary><div class="in">
<b>页面实时</b>：打开页面即从腾讯行情拉取最新价，交易时段每 15 秒刷新，并在浏览器里重新计算排名、条件和入选（左上角绿点闪烁 = 实时）<br>
<b>定时任务</b>：交易日 14:25 / 14:40 / 14:50 选债并推送，15:20 记录收盘、结算隔夜收益；GitHub 定时常延迟 5–30 分钟<br>
实时计算的候选范围是定时快照时成交额前 20；复盘图数据随定时任务更新<br>
数据：东方财富（转股价、溢价率历史、公告）、腾讯（行情、日K）、集思录（强赎）<br>
<b>模型版</b>：模型分在定时任务时计算（页面实时刷新只重算规则条件，模型分沿用最近一次快照）；模型文件 cb-signal/model/，建议每季度重训</div></details>
<details><summary>风险提示</summary><div class="in">强赎过滤依赖集思录数据，盘后突发公告（强赎、下修、正股停牌、立案等）仍可能出现；高价高溢价转债波动大。本页内容仅供个人参考，不构成投资建议。</div></details>
</div>
<div id="ov"><div id="ovh"><b id="ovt"></b><button onclick="hide()">关闭</button></div>
<div id="cht"></div>
<details style="margin:0 12px 20px"><summary>图表说明</summary><div class="in">
双指缩放 / 左右拖动，点图查看数值<br>
<b>溢价率</b>：紫色实线为转股溢价率，橙/蓝/灰虚线为 5/10/20 日均线<br>
<b>溢价率上的箭头</b>（细竖线 + ^）：当日盘中 gap 变化 = 收盘 gap − 开盘 gap（今天为当前 gap − 开盘 gap）；开盘 gap = 转债开盘涨跌 − 正股开盘涨跌。红色向上 = 盘中转债相对正股走强，绿色向下 = 走弱，箭头越长变化越大<br>
<b>开盘涨跌</b>：柱子画在实际开盘日，= 当日开盘 / 前一日收盘 − 1；黑框 = 前一日转债强于正股（gap&gt;0）<br>
<b>顶部数字</b>：当日转债涨跌 − 正股涨跌(%)，红正绿负<br>
<b>K 线</b>：转债在上、正股在下，红空心涨、绿实心跌<br>
<b>成交额/换手</b>：成交额 ≈ 成交量 × 收盘价；换手率按当前剩余规模 / 流通股本推算</div></details></div>
<script>var D={json.dumps(data, ensure_ascii=False, separators=(",", ":"))};{APP_JS}{CHART_JS}</script>
<script src="sync.js" data-key="cbTrades"></script>
</body></html>"""
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write(page)
    out = picks[["code", "name", "price", "amount", "gap", "premium", "prem_ma5"]].round(4).to_dict("records")
    with open(LATEST, "w", encoding="utf-8") as f:
        json.dump({"date": date, "mode": mode, "qtime": qtime, "picks": out}, f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["auto", "signal", "close"], default="auto")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--force", action="store_true", help="行情日期不是今天也照常生成（本地重建页面用）")
    a = ap.parse_args()
    os.makedirs(STATE, exist_ok=True)
    now = dt.datetime.now(TZ)
    mode = a.mode if a.mode != "auto" else ("signal" if now.time() < dt.time(15, 0) else "close")
    today = snapshot()
    qtime = today["qtime"].max()
    date = f"{qtime[:4]}-{qtime[4:6]}-{qtime[6:8]}"
    if date != now.strftime("%Y-%m-%d") and not a.force:
        print(f"行情日期 {date} 不是今天 {now:%Y-%m-%d}（非交易日），跳过")
        return 0
    if mode == "close" and not a.force and closed_today(date):
        print(f"{date} 收盘记录已写过，跳过（避免盘后数据改写当天入选）")
        return 0
    today["risk"] = redeem_risk(today, date)
    t = evaluate(today, date)
    ex = t.attrs["excluded"]
    if len(ex):
        print("已排除：", [f"{n}({w})" for n, w in zip(ex["name"], ex["risk"])])
    if len(t.attrs["hist_days"]) < 4:
        print("警告：历史快照不足 4 天，溢价率均线无法计算")
    picks = t[t["pick"]]
    print(f"{date} 行情 {qtime} 模式={mode} 入选：{picks['name'].tolist()}")

    charts = chart_data(t)
    print(f"复盘图数据 {len(charts)}/{min(2 * TOP, len(t))} 只")
    with open(CHARTS, "w", encoding="utf-8") as f:
        json.dump(charts, f, ensure_ascii=False, separators=(",", ":"))
    # 模型版：在规则候选里按模型分选前 3
    t["ms"] = np.nan
    try:
        h = load_hist()
        ms = cb_model.score(t, today, h[h["date"] < date], KL, date, set(t.attrs["excluded"]["code"]))
        t.loc[ms.index, "ms"] = ms
        if os.environ.get("CB_DEBUG") and cb_model.LAST_F is not None:
            cb_model.LAST_F.assign(name=t.loc[cb_model.LAST_F.index, "name"]).to_csv(os.path.join(HERE, "..", "_feat_debug.csv"))
        print("模型分：", {n: round(v, 4) for n, v in zip(t.loc[ms.index, "name"], ms) if pd.notna(v)})
    except Exception as e:
        print("模型打分失败，模型版本次无入选：", e)
    msel = t[t["cand"] & t["ms"].notna()].sort_values("ms", ascending=False).head(N_PICK).index
    t["mpick"] = t.index.isin(msel)
    mpicks = t.loc[msel]
    print(f"模型版入选：{mpicks['name'].tolist()}")
    t["ann"] = None
    for i, r in t.head(2 * TOP).iterrows():
        t.at[i, "ann"] = announcements(r["scode"], date)
    flagged = {r["name"]: [x[1] for x in r["ann"] if x[2]] for _, r in t.head(2 * TOP).iterrows() if r["ann"] and any(x[2] for x in r["ann"])}
    if flagged:
        print("重点公告：", flagged)
    if mode == "close":
        settle_and_record(t, date, today)
        settle_and_record(t, date, today, "mpick", PICKS_M)
        save_history(today, date)
        cb_model.save_market(date, today["r_cb"].median())
    render(t, date, qtime, mode, charts)

    if not a.no_notify:
        picks, mpicks = t[t["pick"]], t[t["mpick"]].sort_values("ms", ascending=False)
        sig = "|".join(picks["code"]) + "/" + "|".join(mpicks["code"])
        last = json.load(open(NOTIFIED, encoding="utf-8")) if os.path.exists(NOTIFIED) else {}
        if mode == "close" and last.get("date") == date:
            print("收盘模式：今日盘中已推送过，不再推送")
        elif mode == "signal" and not (dt.time(14, 10) <= dt.datetime.now(TZ).time() <= dt.time(15, 10)):
            print("盘中推送时刻异常（Actions cron 延迟补跑），只更新页面不推送")
        elif last.get("date") == date and last.get("sig") == sig:
            print("入选与上次推送相同，不重复推送")
        else:
            hhmm = f"{qtime[8:10]}:{qtime[10:12]}"
            tag = "" if mode == "signal" else "（收盘后才算出，盘中定时任务延迟）"
            lines = ["【规则版】仓位 稳健/集中"]
            ws, wc = w_stable(picks["gap"].tolist()), w_conc(picks["gap"].tolist())
            lines += [f"{r['name']} {r['price']:.2f}　{s * 100:.0f}%/{c * 100:.0f}%　gap {pct(r['gap'], 1)}"
                      for (_, r), s, c in zip(picks.iterrows(), ws, wc)] or ["无"]
            lines.append("【模型版】仓位")
            wm = w_model(mpicks["ms"].tolist())
            lines += [f"{r['name']} {r['price']:.2f}　{w * 100:.0f}%　模型分 {r['ms'] * 100:+.2f}%"
                      for (_, r), w in zip(mpicks.iterrows(), wm)] or ["无"]
            names = "、".join(dict.fromkeys(list(picks["name"]) + list(mpicks["name"]))) or "无"
            seen, warn = set(), []
            for df in (picks, mpicks):
                for _, r in df.iterrows():
                    if r["code"] in seen:
                        continue
                    seen.add(r["code"])
                    warn += [f"⚠ {r['name']}：{x[1]}" for x in (r.get("ann") or []) if x[2]]
            lines += warn
            title = f"转债隔夜 {date[5:]} {hhmm}：{names}{tag}"
            text = "\n".join(lines) + "\n仓位占策略资金；收盘前再确认；收盘买入，明早开盘卖出"
            notify(title, text, "<br>".join(lines) + f"<br><a href='{PAGE_URL}'>打开页面</a>")
            with open(NOTIFIED, "w", encoding="utf-8") as f:
                json.dump({"date": date, "sig": sig}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
