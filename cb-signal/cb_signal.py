# -*- coding: utf-8 -*-
"""
可转债"热门债隔夜"策略 —— 盘中选债 + 手机网页 + 推送提醒（GitHub Actions 运行）

规则（回测见 GLM5.3/quant_core/an_cb_stable_search.py）
  1. 当日成交额排全市场前 10，且近 3 个交易日（含当日）至少 2 天在前 10
  2. 转债当日涨幅 > 正股当日涨幅（gap > 0）
  3. 转股溢价率 > 5 日均线（前 4 个交易日收盘溢价率 + 当日）
  4. 满足者按成交额取前 3 只：收盘买入，次日开盘卖出

模式（按北京时间自动判断，也可 --mode 指定）
  signal  15:00 前：用实时价格计算候选，更新网页并推送
  close   15:00 后：记录当日收盘快照到 state/history.csv、记录收盘确认的入选，
                    并用今日开盘价结算上一交易日入选的隔夜收益（state/picks.csv）

推送渠道（仓库 Settings → Secrets and variables → Actions 中配置，未配置的跳过）
  NTFY_TOPIC       ntfy 主题名（手机装 ntfy App 订阅同名主题）
  PUSHPLUS_TOKEN   PushPlus（微信）
  SERVERCHAN_KEY   Server酱（微信）
"""
import argparse
import datetime as dt
import html
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "state")
HIST = os.path.join(STATE, "history.csv")
PICKS = os.path.join(STATE, "picks.csv")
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
         "columns": "SECURITY_CODE,SECURITY_NAME_ABBR,CONVERT_STOCK_CODE,SECURITY_SHORT_NAME,LISTING_DATE,DELIST_DATE",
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
    return d.rename(columns={"SECURITY_CODE": "code", "SECURITY_NAME_ABBR": "name", "CONVERT_STOCK_CODE": "scode",
                             "SECURITY_SHORT_NAME": "sname", "LISTING_DATE": "list_date", "TRANSFER_PRICE": "conv_price"})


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
                                turn=float(f[38] or 0))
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
                         price=a["price"], open=a["open"], r_cb=a["price"] / a["prev"] - 1,
                         r_stk=s["price"] / s["prev"] - 1, amount=a["amount"],
                         premium=(a["price"] / cv - 1) * 100, qtime=a["time"]))
    d = pd.DataFrame(rows)
    d["gap"] = d["r_cb"] - d["r_stk"]
    d["rank"] = d["amount"].rank(ascending=False, method="first")
    return d


# ---------------------------------------------------------------- 复盘图数据（页面点击候选显示）
def kline(sym: str, n: int) -> pd.DataFrame:
    j = get_json(f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,,,{n},")
    d = j["data"][sym]
    rows = d.get("day") or d.get("qfqday") or []
    k = pd.DataFrame([x[:6] for x in rows], columns=["date", "open", "close", "high", "low", "vol"])
    k[["open", "close", "high", "low", "vol"]] = k[["open", "close", "high", "low", "vol"]].astype(float)
    return k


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


def chart_data(t: pd.DataFrame, n_show=60) -> dict:
    out = {}
    for _, r in t.head(TOP).iterrows():
        try:
            q = tencent([r["bsym"], r["ssym"]])
            b = with_amount_turn(kline(r["bsym"], n_show + 25), q.get(r["bsym"]))
            s = with_amount_turn(kline(r["ssym"], n_show + 25), q.get(r["ssym"]))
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
            b["open_ret"] = (b["open"] / b["close"].shift(1) - 1) * 100
            b["prev_gap"] = b["gap"].shift(1)
            b = b.tail(n_show)
            col = lambda c, d=3: [None if pd.isna(v) else round(float(v), d) for v in b[c]]
            out[r["code"]] = dict(
                name=r["name"], sname=r["sname"], scode=r["scode"], dates=[x[5:] for x in b["date"]],
                cb=[[o, c, lo, h] for o, c, lo, h in zip(col("open"), col("close"), col("low"), col("high"))],
                st=[[o, c, lo, h] for o, c, lo, h in zip(col("s_open"), col("s_close"), col("s_low"), col("s_high"))],
                cb_amt=col("amt"), cb_turn=col("turn", 1), st_amt=col("s_amt"), st_turn=col("s_turn", 2),
                prem=col("prem", 2), ma5=col("ma5", 2), ma10=col("ma10", 2), ma20=col("ma20", 2),
                open_ret=col("open_ret", 2), gap=col("gap", 1), prev_gap=col("prev_gap", 1))
        except Exception as e:
            print("图表数据失败", r["code"], r["name"], e)
    return out


# ---------------------------------------------------------------- 规则
def load_hist() -> pd.DataFrame:
    if os.path.exists(HIST):
        return pd.read_csv(HIST, dtype={"code": str})
    return pd.DataFrame(columns=["date", "code", "amount", "premium"])


def evaluate(today: pd.DataFrame, date: str) -> pd.DataFrame:
    h = load_hist()
    h = h[h["date"] < date].copy()
    days = sorted(h["date"].unique())
    h["rank"] = h.groupby("date")["amount"].rank(ascending=False, method="first")
    top_prev = h[h["date"].isin(days[-2:]) & (h["rank"] <= TOP)].groupby("code").size()
    prem4 = h[h["date"].isin(days[-4:])].groupby("code")["premium"].agg(["sum", "count"])
    t = today.copy()
    t["top_days"] = t["code"].map(top_prev).fillna(0) + (t["rank"] <= TOP)
    t["prem_ma5"] = (t["code"].map(prem4["sum"]) + t["premium"]) / 5
    t.loc[t["code"].map(prem4["count"]).fillna(0) < 4, "prem_ma5"] = float("nan")
    young = t["list_date"] > pd.Timestamp(date) - pd.Timedelta(days=7)
    t["ok_rank"] = (t["rank"] <= TOP) & (t["top_days"] >= MIN_DAYS_TOP)
    t["ok_gap"] = t["gap"] > 0
    t["ok_prem"] = t["premium"] > t["prem_ma5"]
    cand = t["ok_rank"] & t["ok_gap"] & t["ok_prem"] & ~young & (t["amount"] >= 1e7)
    sel = t[cand].sort_values("amount", ascending=False).head(N_PICK).index
    t["pick"] = t.index.isin(sel)
    t.attrs["hist_days"] = days
    return t.sort_values("rank")


# ---------------------------------------------------------------- 状态
def save_history(today: pd.DataFrame, date: str):
    h = load_hist()
    new = today[["code", "amount", "premium"]].assign(date=date)[["date", "code", "amount", "premium"]]
    h = pd.concat([h[h["date"] != date], new], ignore_index=True)
    keep = sorted(h["date"].unique())[-30:]
    h[h["date"].isin(keep)].round({"amount": 0, "premium": 3}).to_csv(HIST, index=False)


def load_picks() -> pd.DataFrame:
    if os.path.exists(PICKS):
        return pd.read_csv(PICKS, dtype={"code": str})
    return pd.DataFrame(columns=["date", "code", "name", "close", "next_open", "ret"])


def settle_and_record(t: pd.DataFrame, date: str):
    """用今日开盘价结算上一交易日入选，并记录今日收盘入选"""
    p = load_picks()
    openp = t.set_index("code")["open"]
    for i in p[p["next_open"].isna() & (p["date"] < date)].index:
        c = p.at[i, "code"]
        if c in openp.index and openp[c] > 0:
            p.at[i, "next_open"] = openp[c]
            p.at[i, "ret"] = round(openp[c] / p.at[i, "close"] - 1, 5)
    p = p[p["date"] != date]
    new = t[t["pick"]][["code", "name", "price"]].rename(columns={"price": "close"}).assign(date=date)
    parts = [x for x in (p, new) if len(x)]
    out = pd.concat(parts, ignore_index=True) if parts else new
    out.reindex(columns=["date", "code", "name", "close", "next_open", "ret"]).to_csv(PICKS, index=False)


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
var UP='#d62728',DN='#2ca02c',DATA=null,CH=null;
function hide(){document.getElementById('ov').style.display='none';}
function show(code){
  document.getElementById('ov').style.display='block';
  var go=function(){draw(code);};
  if(DATA) return go();
  fetch('charts.json?v='+GEN).then(function(r){return r.json();}).then(function(j){DATA=j;go();})
   .catch(function(){document.getElementById('ovt').textContent='图表数据加载失败';});
}
function draw(code){
  var d=DATA[code];
  if(!d){document.getElementById('ovt').textContent=code+' 暂无图表数据';if(CH)CH.clear();return;}
  document.getElementById('ovt').textContent=d.name+' '+code+' / '+d.sname+' '+d.scode;
  if(!CH) CH=echarts.init(document.getElementById('cht'));
  var n=d.dates.length, idx=[0,1,2,3,4,5];
  var H=[[48,150],[220,110],[365,230],[630,230],[895,95],[1010,95]];
  var tl=['转股溢价率%(紫) / MA5(橙) MA10(蓝) MA20(灰)','开盘涨跌%（顶部=当日gap）',d.name+' 日K',d.sname+' 日K',
          d.name+' 成交额(亿) / 换手%',d.sname+' 成交额(亿) / 换手%'];
  var grid=H.map(function(h){return {left:46,right:44,top:h[0],height:h[1]};});
  var title=H.map(function(h,i){return {text:tl[i],top:i?h[0]-20:0,left:46,textStyle:{fontSize:12,fontWeight:'normal',color:'#555'}};});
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
  var series=[line('溢价率',d.prem,'#9467bd'),line('MA5',d.ma5,'#ff7f0e',1),line('MA10',d.ma10,'#1f77b4',1),line('MA20',d.ma20,'#7f7f7f',1),
    {name:'开盘涨跌',type:'bar',xAxisIndex:1,yAxisIndex:1,barWidth:'60%',data:d.open_ret.map(function(v,i){
       return {value:v,itemStyle:{color:v>=0?UP:DN,borderColor:d.prev_gap[i]>0?'#000':'rgba(0,0,0,0)',borderWidth:1.2}};})},
    {name:'gap',type:'scatter',xAxisIndex:1,yAxisIndex:1,symbolSize:0,silent:true,tooltip:{show:false},
     data:d.gap.map(function(v,i){return v===null?null:{value:[i,top*1.2+0.3],label:{show:true,fontSize:9,
       color:v>0?UP:DN,formatter:(v>0?'+':'')+v.toFixed(0)}};}).filter(function(x){return x;})},
    cdl(d.name,d.cb,2),cdl(d.sname,d.st,3),
    vol(d.cb_amt,cu,4,4),turn(d.cb_turn,4,5),vol(d.st_amt,su,5,6),turn(d.st_turn,5,7)];
  CH.setOption({animation:false,title:title,grid:grid,xAxis:xAxis,yAxis:yAxis,series:series,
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


def render(t: pd.DataFrame, date: str, qtime: str, mode: str):
    picks = t[t["pick"]]
    cards = "".join(
        f"<div class='card pick' onclick=\"show('{r['code']}')\"><b>{html.escape(r['name'])}</b> {r['code']}　<span class='lk'>复盘图 ›</span><br>"
        f"现价 {r['price']:.3f}　成交 {r['amount'] / 1e8:.1f}亿（第 {int(r['rank'])}）<br>"
        f"转债 {pct(r['r_cb'])} / 正股 {pct(r['r_stk'])} → gap {pct(r['gap'])}<br>"
        f"溢价率 {r['premium']:.1f}% / MA5 {num(r['prem_ma5'])}%</div>" for _, r in picks.iterrows()
    ) or "<div class='card'>暂无符合条件的转债</div>"
    flag = lambda b: "✅" if b else "·"
    rows = "".join(
        f"<tr class='{'hl' if r['pick'] else ''}' onclick=\"show('{r['code']}')\"><td>{int(r['rank'])}</td><td class='lk'>{html.escape(r['name'])}</td>"
        f"<td>{r['amount'] / 1e8:.1f}</td><td>{pct(r['gap'], 1)}</td><td>{r['premium']:.0f}/{num(r['prem_ma5'], '{:.0f}')}</td>"
        f"<td>{int(r['top_days'])}</td><td>{flag(r['ok_rank'])}{flag(r['ok_gap'])}{flag(r['ok_prem'])}</td></tr>"
        for _, r in t.head(TOP).iterrows())
    done = load_picks().dropna(subset=["ret"])
    hist_rows, summary = "", "暂无已结算记录"
    if len(done):
        hist_rows = "".join(
            f"<tr><td>{r['date'][5:]}</td><td>{html.escape(r['name'])}</td><td>{r['close']:.2f}</td>"
            f"<td>{r['next_open']:.2f}</td><td class='{'up' if r['ret'] > 0 else 'dn'}'>{pct(r['ret'])}</td></tr>"
            for _, r in done.tail(20).iloc[::-1].iterrows())
        net = done["ret"] - 0.0006
        cum = (1 + net.groupby(done["date"]).mean()).prod() - 1
        summary = f"已结算 {len(done)} 笔：胜率 {(net > 0).mean():.0%}，单笔均值 {net.mean() * 100:+.2f}%（扣 6bp），等权累计 {cum:+.1%}"
    stage = "盘中预选（收盘前请再确认）" if mode == "signal" else "收盘确认"
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>转债隔夜信号 {date}</title>
<style>body{{font-family:-apple-system,"Microsoft YaHei",sans-serif;margin:0;padding:12px;background:#f5f5f7;color:#222}}
h1{{font-size:20px;margin:4px 0}}h3{{margin:16px 0 6px}}.sub{{color:#666;font-size:13px}}
.card{{background:#fff;border-radius:10px;padding:12px;margin:10px 0;box-shadow:0 1px 3px rgba(0,0,0,.08);line-height:1.6}}
.pick{{border-left:5px solid #d62728}}table{{width:100%;border-collapse:collapse;background:#fff;font-size:13px}}
td,th{{padding:5px 3px;border-bottom:1px solid #eee;text-align:center}}tr.hl{{background:#fff3f3}}
.up{{color:#d62728}}.dn{{color:#2ca02c}}.lk{{color:#1565c0}}tr[onclick],.card[onclick]{{cursor:pointer}}
#ov{{display:none;position:fixed;inset:0;background:#fff;z-index:9;overflow-y:auto}}
#ovh{{position:sticky;top:0;background:#fff;padding:8px 12px;border-bottom:1px solid #ddd;display:flex;justify-content:space-between;align-items:center;z-index:2}}
#ovh button{{font-size:16px;padding:4px 14px}}#cht{{width:100%;height:1120px}}#note{{font-size:12px;color:#666;padding:0 12px}}</style></head><body>
<h1>转债隔夜信号　{date}</h1>
<div class="sub">{stage}｜行情 {qtime[8:10]}:{qtime[10:12]}｜生成 {dt.datetime.now(TZ):%H:%M}</div>
<h3>今日入选（收盘买入，次日开盘卖出）</h3>{cards}
<h3>成交额前 10 <span class="sub">（点击看复盘图）</span></h3><table><tr><th>名次</th><th>名称</th><th>成交亿</th><th>gap</th><th>溢价/MA5</th><th>近3日前10</th><th>热·gap·溢价</th></tr>{rows}</table>
<h3>近期结算</h3><div class="sub">{summary}</div>
<table><tr><th>日期</th><th>名称</th><th>买入</th><th>次日开盘</th><th>隔夜</th></tr>{hist_rows}</table>
<details><summary>规则说明</summary><div class="card">1. 当日成交额前 10，且近 3 个交易日至少 2 天在前 10<br>
2. 转债当日涨幅 &gt; 正股当日涨幅（gap&gt;0）<br>3. 转股溢价率 &gt; 5 日均线<br>
4. 按成交额最多取 3 只，收盘买入、次日开盘全部卖出<br>
回测 2026 样本外：年化 +59%，夏普 2.88，最大回撤 −3.7%；单笔胜率约 51%，靠多笔累积，单次不保证盈利。</div></details>
<div id="ov"><div id="ovh"><b id="ovt"></b><button onclick="hide()">关闭</button></div>
<div id="note">双指缩放/左右拖动；柱=当日开盘相对前一日收盘，黑框=前一日转债强于正股，顶部数字=当日转债涨跌−正股涨跌(%)；换手率按当前剩余规模/流通股本推算</div>
<div id="cht"></div></div>
<script src="echarts.min.js"></script><script>{CHART_JS}
var GEN="{dt.datetime.now(TZ):%Y%m%d%H%M}";</script>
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
    a = ap.parse_args()
    os.makedirs(STATE, exist_ok=True)
    now = dt.datetime.now(TZ)
    mode = a.mode if a.mode != "auto" else ("signal" if now.time() < dt.time(15, 0) else "close")
    today = snapshot()
    qtime = today["qtime"].max()
    date = f"{qtime[:4]}-{qtime[4:6]}-{qtime[6:8]}"
    if date != now.strftime("%Y-%m-%d"):
        print(f"行情日期 {date} 不是今天 {now:%Y-%m-%d}（非交易日），跳过")
        return 0
    t = evaluate(today, date)
    if len(t.attrs["hist_days"]) < 4:
        print("警告：历史快照不足 4 天，溢价率均线无法计算")
    picks = t[t["pick"]]
    print(f"{date} 行情 {qtime} 模式={mode} 入选：{picks['name'].tolist()}")

    if mode == "close":
        settle_and_record(t, date)
        save_history(today, date)
    render(t, date, qtime, mode)
    charts = chart_data(t)
    print(f"复盘图数据 {len(charts)}/{min(TOP, len(t))} 只")
    with open(CHARTS, "w", encoding="utf-8") as f:
        json.dump(charts, f, ensure_ascii=False, separators=(",", ":"))

    if not a.no_notify:
        sig = "|".join(picks["code"])
        last = json.load(open(NOTIFIED, encoding="utf-8")) if os.path.exists(NOTIFIED) else {}
        if mode == "close" and last.get("date") == date:
            print("收盘模式：今日盘中已推送过，不再推送")
        elif last.get("date") == date and last.get("sig") == sig:
            print("入选与上次推送相同，不重复推送")
        else:
            hhmm = f"{qtime[8:10]}:{qtime[10:12]}"
            tag = "" if mode == "signal" else "（收盘后才算出，盘中定时任务延迟）"
            if len(picks):
                lines = [f"{r['name']} {r['price']:.2f}　gap {pct(r['gap'], 1)}　成交 {r['amount'] / 1e8:.0f}亿"
                         for _, r in picks.iterrows()]
                title = f"转债隔夜 {date[5:]} {hhmm}：{len(picks)} 只{tag}"
            else:
                lines, title = ["今日暂无符合条件的转债"], f"转债隔夜 {date[5:]} {hhmm}：无{tag}"
            text = "\n".join(lines) + "\n收盘前再确认；收盘买入，明早开盘卖出"
            notify(title, text, "<br>".join(lines) + f"<br><a href='{PAGE_URL}'>打开页面</a>")
            with open(NOTIFIED, "w", encoding="utf-8") as f:
                json.dump({"date": date, "sig": sig}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
