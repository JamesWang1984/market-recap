# -*- coding: utf-8 -*-
"""V3 模型版可转债信号（新页面）

数据源、候选逻辑、状态机全部复用 ../cb-signal/cb_signal.py（仅 import）；
模型文件在 cb-signal-v3/model/lgb.txt。

状态与输出全部隔离在 cb-signal-v3/ 内；首次运行自动从 cb-signal/state 引导历史快照。
定时（北京时间）按触发时刻分工：开盘前/非交易日只刷新公告；9:25~14:00 结算昨夜入选与模型效用；
14:00~15:00 盘中选债推送；15:00 后记录当天入选。
页面 https://…/market-recap/cb-signal-v3/
"""
import argparse
import datetime as dt
import html
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LEGACY = os.path.join(os.path.dirname(HERE), "cb-signal")
sys.path.insert(0, LEGACY)
sys.path.insert(0, HERE)
import cb_signal as S  # noqa: E402  原脚本（零修改复用）
import cb_model as CM  # noqa: E402  原模型模块（路径打补丁指向 V3 模型）
import monitor  # noqa: E402  模型效用每日检验

STATE3 = os.path.join(HERE, "state")
MODEL3 = os.path.join(HERE, "model")
HIST3 = os.path.join(STATE3, "history.csv")
PICKS3 = os.path.join(STATE3, "picks_v3.csv")
NOTIFIED3 = os.path.join(STATE3, "notified.json")
MARKET3 = os.path.join(STATE3, "market.csv")
WATCH3 = os.path.join(STATE3, "watch.json")  # 仓库盯梢基线（fork/star/浏览量）
HOTCSV3 = os.path.join(STATE3, "hotness.csv")  # 市场热度历史（date, top10_amt, n_hot, n_total）
HOT_TH = (0.88, 1.12)                                    # 冷/热阈值（2022-26 三分位）
HOT_STAY = {"冷": 0.65, "温": 0.43, "热": 0.70}          # 马尔可夫 P(明日维持)
HOT_TRANS = {"冷": (0.645, 0.308, 0.047), "温": (0.317, 0.431, 0.252), "热": (0.038, 0.261, 0.701)}  # 明日三态概率
HOT_C = {"冷": "#1b9e3e", "温": "#c8a200", "热": "#e53935"}  # 统一热温冷：绿(转债绿)/黄/红(转债红)
HOT_ICO = {"冷": "❄️", "温": "☀️", "热": "🔥"}              # 状态图标
HOT_LAB = "#2a5298"  # 仪表标签名蓝
MON_HOT = {1: 0.85, 2: 1.22, 3: 0.97, 4: 1.08, 5: 1.07, 6: 1.05, 7: 1.02,
           8: 0.91, 9: 0.91, 10: 1.11, 11: 1.16, 12: 0.96}  # 月份热度均值（4年证据）
PAGE3 = os.path.join(HERE, "index.html")
LATEST3 = os.path.join(HERE, "latest.json")
CHARTS3 = os.path.join(HERE, "charts.json")
PAGE_URL3 = os.environ.get("PAGE_URL", "https://jameswang1984.github.io/market-recap/cb-signal-v3/")

V2F = ["z60", "amt_z60", "r_cb5", "gap_ma3"]
STKF = ["stk_r", "stk_oret", "stk_intra", "stk_clv", "stk_hir", "stk_upsh", "stk_amt_x20",
        "stk_vol_x1", "stk_turn", "stk_r5", "stk_r20", "stk_off_hi", "stk_newhi20",
        "stk_limit", "stk_near_lim", "stk_lim5"]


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


def bootstrap():
    os.makedirs(STATE3, exist_ok=True)
    if not (os.path.exists(os.path.join(MODEL3, "lgb.txt")) and os.path.exists(os.path.join(MODEL3, "meta.json"))):
        sys.exit("缺少 cb-signal-v3/model/{lgb.txt,meta.json}")
    for dst, src in ((HIST3, os.path.join(LEGACY, "state", "history.csv")),
                     (MARKET3, os.path.join(LEGACY, "state", "market.csv"))):
        need = not os.path.exists(dst)
        if dst == HIST3 and os.path.exists(dst):
            try:
                need = len(pd.read_csv(dst)) < 40
            except Exception:
                need = True
        if need and os.path.exists(src):
            shutil.copyfile(src, dst)
            print(f"引导状态：{os.path.basename(src)} -> {dst}")


bootstrap()
# 路径打补丁：原模块函数在调用时读取这些模块全局
S.HIST, S.PICKS, S.PICKS_M, S.NOTIFIED = HIST3, PICKS3, PICKS3, NOTIFIED3
S.PAGE, S.LATEST, S.CHARTS, S.PAGE_URL = PAGE3, LATEST3, CHARTS3, PAGE_URL3
CM.MODEL_DIR, CM.MARKET = MODEL3, MARKET3
CM._BOOSTER, CM._META = None, None  # 强制按新 MODEL_DIR 加载


# ---------------------------------------------------------------- V3 因子
def v3_features(t: pd.DataFrame, a: pd.DataFrame, h: pd.DataFrame, date: str, bad: set, n: int) -> pd.DataFrame:
    """在 cb_model.features 之外补充新因子。"""
    F = CM.features(t, a, h, S.KL, date, bad, n)
    rows = {}
    for idx, r in t.head(n).iterrows():
        f = {}
        c = r["code"]
        b, s = S.KL.get(c, (None, None))
        # ---- 4 个转债新因子
        try:  # z60：溢价率 60 日 z（东财历史 + 当日）
            ph = S.premium_hist(c)
            if ph:
                ser = pd.Series({pd.Timestamp(k): v for k, v in ph.items()}).sort_index()
                ser.loc[pd.Timestamp(date)] = r["premium"]
                w = ser.sort_index().tail(60)  # 与训练一致：60 日窗口含当日
                if len(w) >= 40:
                    f["z60"] = (w.iloc[-1] - w.mean()) / max(w.std(), 0.05)
        except Exception:
            pass
        try:  # amt_z60：成交额 60 日 z（腾讯日K + 盘中校准的成交额）
            if b is not None and "amt" in b.columns and len(b) >= 40:
                w = b["amt"].tail(60)
                f["amt_z60"] = (w.iloc[-1] - w.mean()) / max(w.std(), 0.01)  # amt 单位亿，训练下限 1e6 元
        except Exception:
            pass
        try:  # r_cb5：5 日涨幅；gap_ma3：gap 3 日均值
            if b is not None and len(b) >= 6:
                f["r_cb5"] = b["close"].iloc[-1] / b["close"].iloc[-6] - 1
            if b is not None and s is not None:
                m = b[["date", "close"]].merge(s[["date", "close"]], on="date", how="inner", suffixes=("_b", "_s"))
                if len(m) >= 4:
                    rb = m["close_b"].pct_change()
                    rs = m["close_s"].pct_change()
                    gp = (rb - rs).dropna()
                    if len(gp) >= 3:
                        f["gap_ma3"] = gp.tail(3).mean()
        except Exception:
            pass
        # ---- 正股因子
        try:
            if s is not None and len(s) >= 21:
                rate = 0.20 if str(r["scode"])[:2] in ("30", "68") else 0.10
                o, hi, lo, cl, vv = s["open"], s["high"], s["low"], s["close"], s["vol"]
                pc_ = cl.shift(1)
                stk_r = cl / pc_ - 1
                f["stk_r"] = stk_r.iloc[-1]
                f["stk_oret"] = (o / pc_ - 1).iloc[-1]
                f["stk_intra"] = (cl / o - 1).iloc[-1]
                rng = hi - lo
                f["stk_clv"] = ((cl - lo) / rng.where(rng > 0)).clip(0, 1).iloc[-1]
                f["stk_hir"] = ((hi - lo) / pc_).iloc[-1]
                f["stk_upsh"] = ((hi - np.maximum(o, cl)) / cl).iloc[-1]
                if "amt" in s.columns:
                    base = s["amt"].shift(1).rolling(20, min_periods=10).mean().iloc[-1]
                    if base == base and base > 0:
                        f["stk_amt_x20"] = s["amt"].iloc[-1] / base
                if len(vv) >= 2 and vv.iloc[-2] > 0:
                    f["stk_vol_x1"] = vv.iloc[-1] / vv.iloc[-2]
                if "turn" in s.columns:
                    f["stk_turn"] = s["turn"].iloc[-1]
                if len(cl) >= 6:
                    f["stk_r5"] = cl.iloc[-1] / cl.iloc[-6] - 1
                if len(cl) >= 21:
                    f["stk_r20"] = cl.iloc[-1] / cl.iloc[-21] - 1
                hi20 = hi.shift(1).rolling(20, min_periods=10).max().iloc[-1]
                if hi20 == hi20:
                    f["stk_off_hi"] = cl.iloc[-1] / hi20 - 1
                    f["stk_newhi20"] = float(bool(hi.iloc[-1] > hi20))
                lim = stk_r >= rate - 0.002
                f["stk_limit"] = float(bool(lim.iloc[-1]))
                f["stk_near_lim"] = float(bool(stk_r.iloc[-1] >= rate - 0.025 and not lim.iloc[-1]))
                f["stk_lim5"] = float(lim.tail(5).sum())
        except Exception:
            pass
        rows[idx] = f
    E = pd.DataFrame.from_dict(rows, orient="index").reindex(F.index)
    return pd.concat([F, E], axis=1)


def score_v3(t, a, h, date, bad, n=2 * S.TOP):
    booster, meta = CM.load_model()
    F = v3_features(t, a, h, date, bad, n)
    if len(F) == 0:
        return pd.Series(dtype=float), F
    X = F.reindex(columns=meta["features"]).astype(float)
    return pd.Series(booster.predict(X), index=F.index), F


def monitor_close(t: pd.DataFrame, today: pd.DataFrame, h: pd.DataFrame, date: str):
    """收盘时给监控池（成交额前 50）打分落盘，并结算之前的打分。不影响当日选债。"""
    p = t.head(monitor.POOL_N)
    monitor.fill_kl(S, p)
    ms, _ = score_v3(t, today, h, date, set(t.attrs["excluded"]["code"]), n=monitor.POOL_N)
    nth = np.busday_count(p["list_date"].values.astype("datetime64[D]"), np.datetime64(date))
    p = p[~p["limit_up"] & ~p["young"] & (p["amount"] >= 1e7) & (nth >= 5)]
    scored = pd.DataFrame(dict(date=date, code=p["code"], name=p["name"], bsym=p["bsym"], rk=p["rank"].astype(int),
                               close=p["price"], score=ms.reindex(p.index).round(6), cand=p["cand"]))
    scored.attrs = {}
    monitor.run(S, STATE3, date, today, scored)


# ---------------------------------------------------------------- 页面（复用原 CSS/CHART_JS，V3 版交互）
APP_JS_V3 = r"""
var TOP=D.top,NPICK=D.npick,LASTQ=null;
var TR=JSON.parse(localStorage.getItem('cb3Trades')||'[]'),KL={};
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
  });
  return rs;
}
function chips(r){
  return '<div class="chips"><span class="chip'+(r.ok_rank?' ok':'')+'">上榜 '+r.top_days+'/3</span>'+
   '<span class="chip'+(r.ok_gap?' ok':'')+'">gap '+pc(r.gap,1)+'</span>'+
   '<span class="chip'+(r.ok_prem?' ok':'')+'">溢价 '+r.premium.toFixed(1)+(r.ma5==null?'':(r.premium>r.ma5?' > ':' ≤ ')+r.ma5.toFixed(1))+'</span>'+
   (r.dl?'<span class="chip bad">⚠ 退市·'+r.dl+'</span>':'')+
   (r.pexp!=null?'<span class="chip warn">不赎承诺 '+r.pexp+' 天后到期</span>':'')+
   (r.lu?'<span class="chip warn">涨停</span>':'')+
   ((r.ann||[]).some(function(x){return x[2];})?'<span class="chip bad">⚠ 公告</span>':'')+'</div>';
}
var OPEN={},WM={},POSD2=0,SORTK='amt';
function sortBy(k){SORTK=k;document.querySelectorAll('.sorts a').forEach(function(a){a.className=a.getAttribute('data-k')===k?'on':'';});drawAgain();}
function norm(w){var s=w.reduce(function(a,b){return a+b;},0);return w.map(function(x){return x/Math.max(s,1);});}
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function annHtml(r){
  var a=r.ann||[];if(!a.length)return '';
  var g=r.annAt||D.annAt||D.gen;
  return '<div class="ann">'+a.map(function(x){return '<a class="'+(x[2]?'hot':'')+'" href="'+x[3]+'" target="_blank">'+(x[2]?'⚠ ':'')+x[0]+' '+esc(x[1])+'</a>';}).join('')+
    '<div style="color:#a0a4ab;font-size:11px">公告更新于 '+g.slice(4,6)+'-'+g.slice(6,8)+' '+g.slice(8,10)+':'+g.slice(10,12)+'</div></div>';
}
function card(r,qd,inList){
  var s=r.stat||{},on=TR.some(function(x){return x.d===qd&&x.code===r.code;});
  var f=function(v,d){return v==null?'-':v.toFixed(d);};
  var ms=r.ms==null?'-':(r.ms>0?'+':'')+(r.ms*100).toFixed(2)+'%';
  var inM=WM[r.code]!=null;
  var tags='<span class="chip ok">V3模型</span>'+
    '<span class="chip">模型分 <b class="'+cl(r.ms)+'">'+ms+'</b></span>'+
    (r.pexp!=null?'<span class="chip warn">不赎承诺 '+r.pexp+' 天后到期（计数重开）</span>':'')+
    ((r.ann||[]).some(function(x){return x[2];})?'<span class="chip bad">⚠ 公告</span>':'');
  var kv='<div><span>参考买价</span><b class="'+cl(r.r_cb)+'">'+r.price.toFixed(2)+'</b></div>'+
     '<div class="pos"><span>建议仓位</span><b>'+(inM?Math.round(WM[r.code]*POSD2*100)+'%':'-')+'</b></div>'+
     '<div class="pos"><span>gap</span><b class="'+cl(r.gap)+'">'+pc(r.gap,1)+'</b></div>';
  return '<div class="pk'+(inM?'':' gray')+(inList?' inl':'')+'"><div class="t"><span class="nm">'+r.name+'</span><span class="cd">'+r.code+'</span>'+
    '<span class="go" onclick="show(\''+r.code+'\')">复盘图 ›</span></div>'+
    '<div class="tags">'+tags+'</div>'+
    '<div class="kv">'+kv+'</div>'+annHtml(r)+
    '<div class="note">参考：近60日信号 '+(s.n||0)+' 次，胜 '+(s.win==null?'-':Math.round(s.win*100)+'%')+
    ' · 盈亏比 '+f(s.b_raw,2)+' · 均 <span class="'+cl(s.avg)+'">'+(s.avg==null?'-':(s.avg>0?'+':'')+s.avg.toFixed(2)+'%')+'</span></div>'+
    '<label class="ck"><input type="checkbox"'+(on?' checked':'')+' onchange="tick(\''+r.code+'\',\''+r.name+'\',\''+r.bsym+'\',\''+qd+'\',this.checked,'+(inM?(WM[r.code]*POSD2).toFixed(4):'null')+')">'+
    (inM?'已按V3策略收盘买入，记入我的结算':'已收盘买入（非V3入选），记入我的结算')+'</label></div>';
}
function toggle(code){OPEN[code]=!OPEN[code];drawAgain();}
var HOTCH=null,MCH=null,CURTAB='hot';
function _X(){return D.hot.map(function(x){return x[0].slice(2);});}
function _cut(){
  var cut=new Date(D.hot[D.hot.length-1][0]);cut.setMonth(cut.getMonth()-3);
  var H0=0;for(var i=0;i<D.hot.length;i++){if(new Date(D.hot[i][0])>=cut){H0=i;break;}}
  return H0;
}
function toggleHot(){
  var w=document.getElementById('hotwrap');if(!w)return;
  var open=w.style.display==='none';
  w.style.display=open?'block':'none';
  if(!open)return;
  var go=function(){if(CURTAB==='hot')drawHot();else drawModel();};
  if(window.echarts)return go();
  var s=document.createElement('script');s.src='../cb-signal/echarts.min.js';
  s.onload=go;
  s.onerror=function(){document.getElementById('hotchart').innerHTML='<div style="color:#c62828;text-align:center;padding:108px 0;font-size:12px">图表库加载失败，请刷新重试</div>';};
  document.head.appendChild(s);
}
function switchChart(n){
  CURTAB=n;
  var hb=document.getElementById('ctab_hot'),mb=document.getElementById('ctab_model');
  if(hb)hb.className='ctab'+(n==='hot'?' on':'');
  if(mb)mb.className='ctab'+(n==='model'?' on':'');
  document.getElementById('hotchart').style.display=n==='hot'?'block':'none';
  document.getElementById('mchart').style.display=n==='model'?'block':'none';
  var hn=document.getElementById('hotnote'),mn=document.getElementById('mnote');
  if(hn)hn.style.display=n==='hot'?'block':'none';
  if(mn)mn.style.display=n==='model'?'block':'none';
  if(!window.echarts)return;
  if(n==='hot')drawHot();else drawModel();
}
function drawHot(){
  var el=document.getElementById('hotchart');
  if(!D.hot||!D.hot.length){el.innerHTML='<div style="color:#8a8f99;text-align:center;padding:40px 0">无历史数据</div>';return;}
  if(!HOTCH){el.innerHTML='';HOTCH=echarts.init(el);}
  var BB=(D.bhot||[]).length?Math.max.apply(null,D.bhot.map(function(x){return x[1];})):0;
  var BM={};(D.bhot||[]).forEach(function(x){BM[x[0]]=x[1];});
  var HB=Math.max(1.8,Math.max.apply(null,D.hot.map(function(x){return x[1];}))*1.06,BB*1.12);
  var HN=D.hot.length,H0=_cut();
  HOTCH.setOption({grid:{left:44,right:16,top:16,bottom:28},
    dataZoom:[{type:'inside',startValue:H0,endValue:HN-1}],
    xAxis:{type:'category',data:_X(),axisLabel:{fontSize:10}},
    yAxis:{type:'value',scale:true,axisLabel:{fontSize:10}},
    series:[{type:'line',showSymbol:false,lineStyle:{width:1.3,color:'#2a5298'},
      areaStyle:{opacity:0.06},data:D.hot.map(function(x){return x[1];}),
      markArea:{silent:true,data:[[{xAxis:'min',yAxis:0.30,itemStyle:{color:new echarts.graphic.LinearGradient(0,1,0,0,[
        {offset:0,color:'rgba(27,158,62,0.16)'},
        {offset:0.7/(HB-0.3),color:'rgba(200,162,0,0.16)'},
        {offset:1,color:'rgba(229,57,53,0.14)'}])}},{xAxis:'max',yAxis:HB}]]},
      markLine:{symbol:'none',silent:true,lineStyle:{type:'dashed',color:'#2a5298',opacity:.75},
        data:[{yAxis:D.hotth[0],label:{formatter:'冷',fontSize:10,color:'#1b9e3e'}},
              {yAxis:D.hotth[1],label:{formatter:'热',fontSize:10,color:'#e53935'}}]}},
     {type:'line',showSymbol:false,lineStyle:{width:1.3,color:'#e0861a'},itemStyle:{color:'#e0861a'},
      connectNulls:true,data:D.hot.map(function(x){return BM[x[0]]==null?null:BM[x[0]];}),
      markLine:{symbol:'none',silent:true,lineStyle:{type:'dashed',color:'#d9a13b',opacity:.8},
        data:[{yAxis:0.9,label:{show:false}},{yAxis:1.1,label:{show:false}}]}}]});
  HOTCH.resize();
}
function drawModel(){
  var el=document.getElementById('mchart');
  if(!D.mhist||!D.mhist.length){el.innerHTML='<div style="color:#8a8f99;text-align:center;padding:40px 0">无模型历史数据</div>';return;}
  if(!MCH){el.innerHTML='';MCH=echarts.init(el);}
  var MHM={};(D.mhist||[]).forEach(function(x){MHM[x[0]]=x;});
  var mh=function(k){return D.hot.map(function(x){var v=(MHM[x[0]]||[])[k];return v==null?null:v;});};
  var HN=D.hot.length,H0=_cut();
  var X=_X(),th=(D.on&&D.on.th)||{};
  var te=D.mtrain&&D.mtrain!=='-'?D.mtrain.slice(2):null;
  var hl=function(y,c){return {yAxis:y,lineStyle:{color:c},label:{show:false}};};
  var ml=function(warn,bad){
    var d=[];if(te&&X.indexOf(te)>=0)d.push({xAxis:te,lineStyle:{color:'#b0b5bd'},label:{formatter:'线上模型',fontSize:10,color:'#8a8f99'}});
    if(warn!=null)d.push(hl(warn,'#d9a13b'));if(bad!=null)d.push(hl(bad,'#e53935'));
    return {symbol:'none',silent:true,lineStyle:{type:'dashed'},data:d};};
  var ln=function(name,i,k,color,dash,mark){
    var s={name:name,type:'line',xAxisIndex:i,yAxisIndex:i,showSymbol:false,connectNulls:true,
      lineStyle:{width:dash?1:1.3,color:color,type:dash?'dashed':'solid'},itemStyle:{color:color},data:mh(k)};
    if(mark)s.markLine=mark;return s;};
  MCH.setOption({grid:[{left:44,right:16,top:18,height:'36%'},{left:44,right:16,top:'62%',height:'28%'}],
    tooltip:{trigger:'axis',textStyle:{fontSize:11}},
    dataZoom:[{type:'inside',startValue:H0,endValue:HN-1,xAxisIndex:[0,1]}],
    xAxis:[{type:'category',data:X,gridIndex:0,axisLabel:{show:false}},
           {type:'category',data:X,gridIndex:1,axisLabel:{fontSize:10}}],
    yAxis:[{type:'value',gridIndex:0,scale:true,axisLabel:{fontSize:10,formatter:function(v){return v.toFixed(2);}}},
           {type:'value',gridIndex:1,scale:true,axisLabel:{fontSize:10}}],
    series:[ln('IC 60日',0,1,'#7b1fa2',false,ml(th.ic10,th.ic2)),ln('IC 20日',0,3,'#b07cd0',true),
            ln('超额 60日',1,2,'#00897b',false,ml(th.ex10,th.ex2)),ln('超额 20日',1,4,'#5bb8ab',true)]});
  MCH.resize();
}
function draw(qdate,label){
  LASTQ=[qdate,label];
  var rs=evalRows(qdate);
  WM={};
  var mp=rs.filter(function(r){return r.cand&&r.ms!=null;}).sort(function(a,b){return b.ms-a.ms;}).slice(0,NPICK);
  mp.forEach(function(r){WM[r.code]=r.ms>D.mhi?D.mw[0]:(r.ms<0?D.mw[2]:D.mw[1]);});
  var ws=mp.map(function(r){return WM[r.code];}),tot=ws.reduce(function(a,b){return a+b;},0);
  mp.forEach(function(r){WM[r.code]=WM[r.code]/Math.max(tot,1);});
  var mx=mp.length?Math.max.apply(null,mp.map(function(r){return r.ms||0;})):0;
  POSD2=mp.length?Math.min(1.5,Math.max(0.3,mx/0.003)):0;  // 合计可超过 100%（最高 150%）
  document.getElementById('picks').innerHTML=mp.length?mp.map(function(r){return card(r,qdate,false);}).join('')
    :'<div class="empty">暂无满足全部条件的转债</div>';
  var ds=rs.slice();
  if(SORTK!='amt')ds.sort(function(a,b){var k=SORTK=='win'?'win':'b_raw',av=(a.stat||{})[k],bv=(b.stat||{})[k];return (bv==null?-1e9:bv)-(av==null?-1e9:av);});
  document.getElementById('list').innerHTML=ds.slice(0,TOP).map(function(r){
    return '<div class="row'+(WM[r.code]?' sel':'')+(OPEN[r.code]?' open':'')+'" onclick="toggle(\''+r.code+'\')"><div class="rk">'+r.rank+'</div>'+
      '<div class="mid"><div class="nm">'+r.name+' <span class="cd">'+r.code+'</span></div>'+chips(r)+'</div>'+
      '<div class="rt"><div class="px '+cl(r.r_cb)+'">'+r.price.toFixed(2)+'</div><div class="s '+cl(r.r_cb)+'">'+pc(r.r_cb)+'</div>'+
      '<div class="a">'+(r.amount/1e8).toFixed(1)+'亿</div>'+
      (SORTK=='win'?'<div class="a">胜 '+((r.stat||{}).win==null?'-':Math.round(r.stat.win*100)+'%')+'</div>':'')+
      (SORTK=='b'?'<div class="a">盈亏 '+((r.stat||{}).b_raw==null?'-':r.stat.b_raw.toFixed(2))+'</div>':'')+
      '</div><div class="arr">›</div></div>'+
      (OPEN[r.code]?card(r,qdate,true):'');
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
  document.head.appendChild(sc);
}
draw(D.date,'<span class="dot"></span>定时快照 '+D.date.slice(5)+' '+D.qtime);
refresh();
setInterval(function(){if(trading())refresh();},15000);
// ---- 公告：打开页面时由浏览器直接抓东财（须不带来源页，否则被拦截）；失败保留定时任务写入的公告
var ANNT=0;
function p2(n){return (n<10?'0':'')+n;}
function ymd(t){return t.getFullYear()+'-'+p2(t.getMonth()+1)+'-'+p2(t.getDate());}
function annHot(t){
  var has=function(k){return t.indexOf(k)>=0;};
  if((D.annBenign||[]).some(has))return 0;
  if(has('赎回')&&!has('转债')&&!has('可转'))return 0;
  return (D.annKeys||[]).some(has)?1:0;
}
function annFetch(r){
  return new Promise(function(done){
    var cb='ann_'+r.code,sc=document.createElement('script'),timer=setTimeout(end,15000);
    function end(){clearTimeout(timer);window[cb]=function(){};sc.remove();done();}
    window[cb]=function(j){
      var since=ymd(new Date(bj().getTime()-7*864e5)),out=[];
      (((j||{}).data||{}).list||[]).forEach(function(x){
        var tm=String(x.display_time||x.notice_date||'').slice(0,16);
        if(!x.art_code||!tm||tm.slice(0,10)<since)return;
        var t=String(x.title||'');
        [':','：'].forEach(function(c){var i=t.indexOf(c);if(i>=0)t=t.slice(i+1);});
        out.push([tm.slice(5),t,annHot(t),'https://np-info.eastmoney.com/wap/notice/?infocode='+x.art_code]);
      });
      if(out.length){var n=bj();r.ann=out;r.annAt=ymd(n).replace(/-/g,'')+p2(n.getHours())+p2(n.getMinutes());}
      end();
    };
    sc.referrerPolicy='no-referrer';sc.onerror=end;
    sc.src='https://np-anotice-stock.eastmoney.com/api/security/ann?sr=-1&page_size=15&page_index=1&ann_type=A&client_source=web&stock_list='+r.ssym.slice(2)+'&cb='+cb;
    document.head.appendChild(sc);
  });
}
function loadAnn(){
  ANNT=Date.now();
  Promise.all(D.rows.map(annFetch)).then(function(){draw(LASTQ[0],LASTQ[1]);});
}
loadAnn();
document.addEventListener('visibilitychange',function(){if(!document.hidden&&Date.now()-ANNT>3e5)loadAnn();});
function saveTR(){localStorage.setItem('cb3Trades',JSON.stringify(TR));}
function tick(code,name,sym,d,on,pos){
  TR=TR.filter(function(x){return !(x.d===d&&x.code===code);});
  if(on)TR.push({d:d,code:code,name:name,sym:sym,pos:pos==null?null:+(+pos).toFixed(4)});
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
  if(!TR.length){el.innerHTML='<div class="empty">还没有记录；在V3入选卡片里勾选即可记入</div>';return;}
  var todo=TR.filter(function(x){return x.s==null;}),left=todo.length;
  var fin=function(){
    var done=TR.filter(function(x){return x.s!=null;});
    var html='';
    if(done.length){
      var net=done.map(function(x){return x.s/x.b-1-D.cost;}),win=net.filter(function(v){return v>0;}).length;
      var avg=net.reduce(function(a,b){return a+b;},0)/net.length,cum=net.reduce(function(a,v){return a*(1+v);},1)-1;
      var byday={};done.forEach(function(x){(byday[x.d]=byday[x.d]||[]).push(x);});
      var cum2=1;Object.keys(byday).sort().forEach(function(k){
        var g=byday[k],dr=0,lp=g.filter(function(x){return x.pos==null;}).length;
        g.forEach(function(x){dr+=(x.s/x.b-1-D.cost)*(x.pos!=null?x.pos:(lp?1/lp:0));});
        cum2*=1+dr;});cum2-=1;
      html+='<div class="stat"><div><b>'+done.length+'</b><span>已结算</span></div><div><b>'+Math.round(win/done.length*100)+'%</b><span>胜率</span></div>'+
        '<div><b class="'+cl(avg)+'">'+pc(avg)+'</b><span>单笔均值</span></div><div style="cursor:pointer" onclick="showMcurve()" title="点击显示/收起曲线"><b class="'+cl(cum)+'">'+pc(cum,1)+'</b><span title="每笔按满仓100%连乘">累计(复利)</span></div>'+
        '<div style="cursor:pointer" onclick="showMcurve()" title="点击显示/收起曲线"><b class="'+cl(cum2)+'">'+pc(cum2,1)+'</b><span title="按勾选时的建议仓位(档位×D2)加权逐日复利；旧记录当日等权">组合复利</span></div></div>'+
        '<div id="mcurve" style="display:none;width:100%;height:300px"></div>';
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
var MCHART=null;
function showMcurve(){
  var w=document.getElementById('mcurve');
  if(!w)return;
  var open=w.style.display==='none';
  w.style.display=open?'block':'none';
  if(!open){if(MCHART){MCHART.dispose();MCHART=null;}return;}
  var go=function(){drawMcurve();};
  if(window.echarts)return go();
  var s=document.createElement('script');s.src='../cb-signal/echarts.min.js';s.onload=go;
  s.onerror=function(){w.innerHTML='<div style="color:#c62828;text-align:center;padding:128px 0;font-size:12px">图表库加载失败，请刷新重试</div>';};
  document.head.appendChild(s);
}
function drawMcurve(){
  var el=document.getElementById('mcurve');
  var done=TR.filter(function(x){return x.s!=null;}).sort(function(a,b){return a.d<b.d?-1:1;});
  if(!done.length){el.innerHTML='<div style="color:#8a8f99;text-align:center;padding:40px 0;font-size:12px">暂无已结算记录</div>';return;}
  var nt=function(x){return x.s/x.b-1-D.cost;};
  var l1=[],v1=[],c=1;
  done.forEach(function(x){c*=1+nt(x);l1.push(x.d.slice(5)+' '+x.name);v1.push(+(c*100-100).toFixed(2));});
  var byday={};done.forEach(function(x){(byday[x.d]=byday[x.d]||[]).push(x);});
  var l2=[],v2=[],c2=1;
  Object.keys(byday).sort().forEach(function(k){
    var g=byday[k],dr=0,lp=g.filter(function(x){return x.pos==null;}).length;
    g.forEach(function(x){dr+=nt(x)*(x.pos!=null?x.pos:(lp?1/lp:0));});
    c2*=1+dr;l2.push(k.slice(5));v2.push(+(c2*100-100).toFixed(2));});
  if(MCHART){MCHART.dispose();MCHART=null;}
  el.innerHTML='';MCHART=echarts.init(el);
  MCHART.setOption({legend:{data:['累计(复利)','组合复利'],textStyle:{fontSize:10},top:2},
    grid:[{left:48,right:16,top:28,height:'34%'},{left:48,right:16,top:'64%',height:'26%'}],
    xAxis:[{type:'category',data:l1,gridIndex:0,axisLabel:{show:false}},
           {type:'category',data:l2,gridIndex:1,axisLabel:{fontSize:10,rotate:30}}],
    yAxis:[{type:'value',gridIndex:0,axisLabel:{fontSize:10,formatter:'{value}%'}},
           {type:'value',gridIndex:1,axisLabel:{fontSize:10,formatter:'{value}%'}}],
    series:[{name:'累计(复利)',type:'line',xAxisIndex:0,yAxisIndex:0,showSymbol:true,symbolSize:4,
      lineStyle:{width:1.3,color:'#d9a13b'},itemStyle:{color:'#d9a13b'},data:v1,
      markLine:{symbol:'none',silent:true,lineStyle:{type:'dashed',color:'#b0b5bd'},data:[{yAxis:0}]}},
     {name:'组合复利',type:'line',xAxisIndex:1,yAxisIndex:1,showSymbol:true,symbolSize:4,
      lineStyle:{width:1.3,color:'#00897b'},itemStyle:{color:'#00897b'},data:v2,
      markLine:{symbol:'none',silent:true,lineStyle:{type:'dashed',color:'#b0b5bd'},data:[{yAxis:0}]}}]});
  MCHART.resize();
}
mine();
var UP='#d62728',DN='#2ca02c',DATA=null,CH=null;
function hide(){document.getElementById('ov').style.display='none';var b=document.getElementById('flipbtn');if(b)b.style.display='';}
function show(code){
  var b=document.getElementById('flipbtn');if(b)b.style.display='none';
  document.getElementById('ov').style.display='block';
  var go=function(){chart(code);};
  var load=function(){if(DATA)return go();
    fetch('charts.json?v='+D.gen).then(function(r){return r.json();}).then(function(j){DATA=j;go();})
     .catch(function(){document.getElementById('ovt').textContent='图表数据加载失败';});};
  if(window.echarts)return load();
  document.getElementById('ovt').textContent='加载中…';
  var s=document.createElement('script');s.src='../cb-signal/echarts.min.js';s.onload=load;document.head.appendChild(s);
}
"""


# ---------------------------------------------------------------- 市场热度（仪表 + S3 仓位）
def update_hotness(today: pd.DataFrame, date: str) -> dict:
    """记录当日全市场热度（top10成交额、≥5亿只数），并计算热度仪表与 S3 仓位乘数。

    S3（保守备份仓位）= clip(广度/250日中位, 0.6, 1.3)，历史不足 60 日时返回 None。
    """
    amt = today["amount"]
    row = dict(date=date, top10_amt=float(amt.nlargest(10).sum()),
               n_hot=int((amt >= 5e8).sum()), n_total=int(len(amt)))
    df = pd.DataFrame()
    if os.path.exists(HOTCSV3):
        try:
            df = pd.read_csv(HOTCSV3)
        except Exception:
            df = pd.DataFrame()
    if len(df):
        df = df[df["date"] != date]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True).tail(400)
    df.to_csv(HOTCSV3, index=False)
    out = dict(n_hot=row["n_hot"], n_total=row["n_total"])
    hist = df[df["date"] != date].tail(250)
    if len(hist) >= 10 and hist["top10_amt"].tail(20).mean() > 0:
        out["hot10_x"] = round(row["top10_amt"] / hist["top10_amt"].tail(20).mean(), 2)
        out["state"] = "冷" if out["hot10_x"] <= HOT_TH[0] else ("热" if out["hot10_x"] > HOT_TH[1] else "温")
        out["pstay"] = HOT_STAY[out["state"]]
    if len(hist) >= 60:
        # S3 用 n_hot 绝对数（分母宇宙在面板/线上不同，比值会漂移；计数两边一致）
        med = float(hist["n_hot"].median())
        out["nhot_med"] = round(med, 1)
        out["s3"] = round(min(1.3, max(0.6, row["n_hot"] / med)) if med > 0 else 1.0, 2)
    # 历史强度曲线（近 400 日，前10额/20日均）+ 广度曲线（≥5亿只数/250日中位）
    h = df.copy()
    h["hx"] = h["top10_amt"] / h["top10_amt"].rolling(20, min_periods=10).mean().shift(1)
    h["bd"] = h["n_hot"] / h["n_hot"].rolling(250, min_periods=60).median().shift(1)
    h = h.tail(400)
    out["hist"] = [[str(d), round(float(v), 2)] for d, v in zip(h["date"], h["hx"]) if pd.notna(v)]
    out["bhist"] = [[str(d), round(float(v), 2)] for d, v in zip(h["date"], h["bd"]) if pd.notna(v)]
    return out


def monitor_data(hot_dates: set):
    """模型效用读数（monitor.py：滚动样本外基线 + 实盘记录）与页面历史曲线"""
    try:
        on = monitor.report(STATE3)
    except Exception as e:
        print("模型效用读数失败：", e)
        on = {}
    return on, [x for x in on.pop("hist", []) if not hot_dates or x[0] in hot_dates]


def monitor_html(on_: dict) -> str:
    """热度仪表里的模型效用几行"""
    if not on_:
        return ""
    L = HOT_LAB
    # 正常不显示图标；警告=黄 ⚠、失效=绿 ⚠（\ufe0e 让 ⚠ 按文字字形显示，颜色才生效）
    ico = {"警告": HOT_C["温"], "失效": HOT_C["冷"]}.get(on_["v"])
    emo = f"<span style='color:{ico}'>⚠\ufe0e</span> " if ico else ""
    fmt = lambda v, f: "-" if v is None else format(v, f)
    tip = f"样本外读数至 {on_['d']}；实盘记录 {on_['nlive']} 天；超额=模型前3−全池均值"
    _row = lambda lab, val: (f"<span class='chip mrow' title='{tip}'><span class='mlab' style='color:{L}'>{lab}</span>"
                             f"<span class='mval'>{val}</span></span>")
    return ("<span style='flex-basis:100%;height:0'></span><span class='mrows'>"
            + _row("模型：", f"{emo}{on_['v']}（至 {on_['d'][5:]}）")
            + _row("60日：", f"IC {fmt(on_['ic60'], '.3f')} · 超额 {fmt(on_['ex60'], '+.0f')}bp")
            + _row("20日：", f"IC {fmt(on_['ic20'], '.3f')} · 超额 {fmt(on_['ex20'], '+.0f')}bp")
            + _row("仓位：", f"D2较等权 {fmt(on_['d2'], '+.0f')}bp（60日）")
            + "</span>")


def record_html(path: str) -> str:
    """自动记录的结算表"""
    done = S.load_picks(path).dropna(subset=["ret"])
    if not len(done):
        return "<div class='empty'>暂无（收盘记录、次日开盘后结算）</div>"
    net = done["ret"] - S.COST
    cum = (1 + net.groupby(done["date"]).mean()).prod() - 1
    return (f"<div class='stat'><div><b>{len(done)}</b><span>已结算笔数</span></div><div><b>{(net > 0).mean():.0%}</b><span>胜率</span></div>"
            f"<div><b class=\"{'up' if net.mean() > 0 else 'dn'}\">{net.mean() * 100:+.2f}%</b><span>单笔均值</span></div>"
            f"<div><b class=\"{'up' if cum > 0 else 'dn'}\">{cum:+.1%}</b><span>等权累计</span></div></div>"
            "<table><tr><th>买入日</th><th>名称</th><th>收盘买</th><th>次日开盘</th><th>隔夜</th></tr>" + "".join(
                f"<tr><td>{r['date'][5:]}</td><td>{html.escape(r['name'])}</td><td>{r['close']:.2f}</td>"
                f"<td>{r['next_open']:.2f}</td><td class=\"{'up' if r['ret'] > 0 else 'dn'}\">{S.pct(r['ret'])}</td></tr>"
                for _, r in done.tail(20).iloc[::-1].iterrows()) + "</table>")


def render_v3(t: pd.DataFrame, date: str, qtime: str, mode: str, charts: dict = None, hot: dict = None):
    charts = charts or {}
    h = S.load_hist().dropna(subset=["amount", "premium"])
    ex = t.attrs.get("excluded", pd.DataFrame(columns=["code", "name", "risk", "amount", "rank_all"]))
    h = h[~h["code"].isin(set(ex["code"]))]
    h["hrank"] = h.groupby("date")["amount"].rank(ascending=False, method="first")
    h = h[h["date"].isin(sorted(h["date"].unique())[-5:])].sort_values("date")
    ph = {c: [[d, round(p, 3), int(k)] for d, p, k in zip(g["date"], g["premium"], g["hrank"])]
          for c, g in h.groupby("code")}
    rows = []
    for _, r in t.head(2 * S.TOP).iterrows():
        rows.append(dict(code=r["code"], name=r["name"], bsym=r["bsym"], ssym=r["ssym"], cp=round(r["conv_price"], 4),
                         price=r["price"], r_cb=round(r["r_cb"], 6), r_stk=round(r["r_stk"], 6), amount=round(r["amount"]),
                         premium=round(r["premium"], 3), young=bool(r["young"]), lu=bool(r["limit_up"]),
                         ph=ph.get(r["code"], []),
                         pexp=None if pd.isna(r.get("pexp")) else int(r["pexp"]),
                         stat=charts.get(r["code"], {}).get("stat"),
                         ms=None if pd.isna(r.get("ms", np.nan)) else round(float(r["ms"]), 5), ann=r.get("ann") or [],
                         dl=dl_flag(r)))
    mi = CM.meta_info()
    data = dict(date=date, qtime=f"{qtime[8:10]}:{qtime[10:12]}", mode=mode, top=S.TOP, npick=S.N_PICK,
                gen=f"{dt.datetime.now(S.TZ):%Y%m%d%H%M}", cost=S.COST, mhi=S.MODEL_HI, mw=list(S.MODEL_W),
                mtrain=mi.get("train_end", "-"), rows=rows)
    # ---- 热度仪表（数值入标签、颜色表状态、三态概率、可展开历史曲线）
    hot = hot or {}
    data["hot"] = hot.get("hist") or []
    data["bhot"] = hot.get("bhist") or []
    data["on"], data["mhist"] = monitor_data({x[0] for x in (hot.get("hist") or [])})
    data["hotth"] = list(HOT_TH)
    data["annKeys"], data["annBenign"] = list(S.ANN_KEYS), list(S.ANN_BENIGN)
    gauge = ""
    if hot.get("hot10_x") is not None:
        st_ = hot["state"]
        tr_ = HOT_TRANS[st_]
        mh = MON_HOT.get(dt.datetime.strptime(date, "%Y-%m-%d").month, 1.0)
        season = "偏热" if mh >= 1.05 else ("偏冷" if mh <= 0.95 else "中性")
        s3v_ = hot.get("s3")
        # 统一热温冷配色：热=红(转债红) 温=黄 冷=绿(转债绿)；标签名蓝
        if s3v_ is None:
            bs = "温"
        elif s3v_ >= 1.1:
            bs = "热"
        elif s3v_ <= 0.9:
            bs = "冷"
        else:
            bs = "温"
        vc = HOT_C[st_]
        sc_ = {"偏热": HOT_C["热"], "偏冷": HOT_C["冷"], "中性": HOT_C["温"]}[season]
        bc = HOT_C[bs]
        _mx = max(range(3), key=lambda k: tr_[k])
        prob_html = "·".join(f"<span style='color:{HOT_C['冷温热'[k]] if k == _mx else '#a0a4ab'}'>"
                             f"{'冷温热'[k]}{tr_[k]:.0%}</span>" for k in range(3))
        L = HOT_LAB
        on_html = f"<!--mon-->{monitor_html(data['on'])}<!--/mon-->"
        gauge = (f"<div class='box' id='gauge' onclick='toggleHot()' style='margin-top:-6px;padding:10px 12px;"
                 f"display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap;align-items:center;cursor:pointer'>"
                 f"<span class='chip'><span style='color:{L}'>热度：</span><span style='color:{vc}'>{hot['hot10_x']:.2f} {HOT_ICO[st_]}{st_}</span></span>"
                 f"<span class='chip'><span style='color:{L}'>明日：</span>{prob_html}</span>"
                 f"<span class='chip'><span style='color:{L}'>季节：</span><span style='color:{sc_}'>{season}</span></span>"
                 f"<span style='flex-basis:100%;display:flex;justify-content:space-between;align-items:center;gap:6px'>"
                 f"<span class='chip'><span style='color:{L}'>广度：</span><span style='color:{bc}'>"
                 f"{hot['n_hot']}/{hot['n_total']}（≥5亿）{HOT_ICO[bs]}{bs}</span></span>"
                 f"<span class='chip' style='color:{L}'>历史曲线 ▾</span></span>"
                 f"{on_html}</div>"
                 f"<style>.ctab{{display:inline-block;padding:3px 14px;border-radius:14px;font-size:12px;"
                 f"color:#6b7280;background:#f0f2f5;cursor:pointer;margin-right:6px;user-select:none}}"
                 f".ctab.on{{color:#fff;background:#2a5298}}"
                 f"html{{-webkit-text-size-adjust:100%;text-size-adjust:100%}}"
                 f".mrows{{flex-basis:100%;display:flex;flex-direction:column;gap:4px;min-width:0}}"
                 f".mrow{{display:flex;align-items:center;gap:6px;width:100%;box-sizing:border-box;min-width:0}}"
                 f".mlab{{display:inline-block;width:4em;flex:none;white-space:nowrap;font-variant-numeric:tabular-nums}}"
                 f".mval{{font-variant-numeric:tabular-nums;white-space:nowrap}}"
                 f"@media(max-width:360px){{.mrow{{gap:4px}}}}</style>"
                 f"<div id='hotwrap' style='display:none;background:#fff;border-radius:12px;margin-top:6px;"
                 f"box-shadow:0 1px 4px rgba(0,0,0,.06);padding:8px 4px 0'>"
                 f"<div style='padding:0 4px 8px'>"
                 f"<span id='ctab_hot' class='ctab on' onclick='switchChart(&quot;hot&quot;)'>市场热度</span>"
                 f"<span id='ctab_model' class='ctab' onclick='switchChart(&quot;model&quot;)'>模型效用</span></div>"
                 f"<div id='hotchart' style='width:100%;height:260px'><div style='color:#8a8f99;"
                 f"text-align:center;padding:108px 0;font-size:12px'>图表库加载中…（首次约 1~2 秒）</div></div>"
                 f"<div id='mchart' style='width:100%;height:260px;display:none'></div>"
                 f"<div style='font-size:11px;color:#8a8f99;text-align:left;line-height:1.9;padding:6px 12px 10px'>"
                 f"<div id='hotnote'>"
                 f"<div>默认显示近 3 个月，在图上<b style='color:#6b7280'>拖拽 / 滚轮缩放</b>可查看更早区间。</div>"
                 f"<div><span style='display:inline-block;width:18px;border-top:2px solid #2a5298;vertical-align:middle'></span>&nbsp;"
                 f"<b style='color:#2a5298'>热度</b>＝前10成交额合计 / 其20日均值；蓝色虚线为冷 0.88、热 1.12 分界线。</div>"
                 f"<div><span style='display:inline-block;width:18px;border-top:2px solid #e0861a;vertical-align:middle'></span>&nbsp;"
                 f"<b style='color:#b07414'>广度</b>＝成交额≥5亿只数 / 250日中位；橙色虚线为冷 0.9、热 1.1 分界线。</div>"
                 f"<div><span style='display:inline-block;width:18px;height:8px;border-radius:2px;vertical-align:middle;"
                 f"background:linear-gradient(90deg,rgba(27,158,62,.35),rgba(200,162,0,.35),rgba(229,57,53,.35))'></span>&nbsp;"
                 f"背景绿→黄→红＝热度冷暖带（冷 / 温 / 热）。</div></div>"
                 f"<div id='mnote' style='display:none'>"
                 f"<div>上栏 IC、下栏超额收益（bp），两栏共用时间轴；拖拽 / 滚轮可缩放区间。全部为样本外。</div>"
                 f"<div><span style='display:inline-block;width:18px;border-top:2px solid #7b1fa2;vertical-align:middle'></span>&nbsp;"
                 f"<b style='color:#7b1fa2'>IC（上栏）</b>＝打分池内分数与次日开盘净收益的排序相关。</div>"
                 f"<div><span style='display:inline-block;width:18px;border-top:2px solid #00897b;vertical-align:middle'></span>&nbsp;"
                 f"<b style='color:#00897b'>超额（下栏）</b>＝模型前3名均值 − 全池均值。</div>"
                 f"<div>实线＝60 日均值（判定用），虚线＝20 日均值。横虚线：黄＝警告线、红＝失效线（仅对实线）。</div>"
                 f"<div>灰色竖虚线：左侧＝同配置按季滚动回测，右侧＝线上模型（12-31 起为每日实盘打分记录）。</div>"
                 f"</div></div></div>")
    s3v = hot.get("s3")
    hotdoc = ("<details><summary>热度仪表说明</summary><div class='in'>"
              "配色统一：热=红、温=黄、冷=绿（与转债价格红绿一致），标签名蓝色。<br>"
              "<b>热度</b> = 前10成交额合计 / 其20日均值，&gt;1.12 热、0.88~1.12 温、≤0.88 冷；"
              "快变量，半衰期约 2.4 天。<br>"
              "<b>明日概率</b> = 马尔可夫转移矩阵（2022-26 估计）：冷/温/热自持率 65%/43%/70%，给出明日三态概率。<br>"
              "<b>广度</b> = 成交额≥5亿只数 / 挂牌总数（对比 250 日中位：≤0.9 冷、0.9~1.1 温、≥1.1 热）：慢变量（月级漂移）；热态后 5 日策略累计 +149bp vs 冷态 +62bp，"
              "也是 S3 备份仓位的输入。<br>"
              "<b>模型效用</b>（每个交易日自动检验，收盘打分、次日开盘后结算，全部样本外）：打分池 = 成交额前 50（剔除强赎风险、涨停、次新），"
              "按次日开盘结算、扣 4bp。IC = 池内排序相关；超额 = 模型前3名均值 − 全池均值（剔除大盘涨跌）；"
              "仓位 = 候选按 D2 系数加权的收益 − 等权收益（模型实际主要靠这一项起作用）。"
              "<span style='color:#1b9e3e'>⚠\ufe0e</span> 失效：60 日 IC 或超额低于滚动回测的 2% 分位；"
              "<span style='color:#c8a200'>⚠\ufe0e</span> 警告：60 日任一项低于 10% 分位，或 20 日两项都低于 10% 分位；"
              "否则正常（不显示图标）。回测检验：有效模型约 4% 的时间误报失效，"
              "随机打分约 92% 判失效。历史曲线分两页：市场热度（热度+广度）、模型效用（IC/超额），按钮切换。<br>"
              "<b>季节</b> = 月份历史强度（2月最热 1.22、8-9月最冷 0.91，约 4 年证据，仅作先验）。<br>"
              "点击仪表条可展开/收起历史强度曲线。仪表用于校准预期，不作交易信号（冷态策略仍赚约 17bp/日）。</div></details>")
    posdoc = ("<details><summary>仓位与卖出规则</summary><div class='in'>"
              "<b>D2 仓位</b>：入选卡片的「建议仓位」= 模型权重 × 总仓系数；总仓系数 = clip(当日最高模型分/0.3%, 0.3~1.5)，"
              "随实时入选重算，推送同一算法。合计可超过 100%（最高 150%），超出部分需另备资金（可转债一般不能融资买入）。"
              "加仓信号盲测 2019-23：超 100% 的日子单位仓位收益比其他持仓日高 51bp，5 年都更好。"
              "2024-26 滚动样本外年化 68.1%/夏普 3.03/回撤 -6.8%。<br>"
              f"<b>S3 备份仓位</b>：总仓 = clip(≥5亿只数/250日中位, 0.6~1.3)，当前 ×{s3v if s3v is not None else '-'}"
              "，仅在模型不可用时使用。<br>"
              "<b>低开应对</b>：次日低开 1%~5% → 挂 买入价+0.5% 限价卖（14:55 未成交撤单改市价）；低开 &lt;1% 或 &gt;5% → 开盘即卖（09:26 推送给出每只的卖法和挂单价）。"
              "2024-26 样本外（叠加 D2，未设仓位上限）：挂+0.5% 年化 101.5%/夏普 4.45/回撤 -5.3%；挂回本价（零拟合稳健版）92.9%/4.16/-5.4%；"
              "现行开盘卖 59.5%/3.01/-4.2%。结算记录仍按开盘卖口径，新规则盘中手动执行。<br>"
              "<b>不赎承诺倒计时</b> = 集思录 G 状态票的承诺到期/强赎计数重开日（≤60 天时显示黄色提醒，不剔除）："
              "到期后计数重新起算，若再次满足条件并公告强赎，高溢价转债会在 2~3 个交易日内溢价压向 0、价格向转股价值收敛"
              "（2020-26 高溢价案例公告后累计 -24%~-58%）；低溢价票影响有限。公告前无预警，倒计时只是提醒关注公告风险。</div></details>")
    if t.attrs.get("redeem_ok") is False:
        excl = "<div class='empty'>集思录强赎数据获取失败，本次未做强赎过滤，买前请自行确认</div>"
    elif t.attrs.get("redeem_ok") == "backup":
        excl = "<div class='empty'>集思录不可用：本次用东财备用源过滤（到期日 + 深度强赎区），无承诺倒计时/计数明细，买前请自行确认</div>"
    elif len(ex):
        excl = "<div class='box'>" + "".join(
            f"<div class='row ex'><div class='rk'>{int(r['rank_all'])}</div><div class='mid'><div class='nm'>{html.escape(r['name'])} "
            f"<span class='cd'>{r['code']}</span></div><div class='chips'><span class='chip warn'>{html.escape(r['risk'])}</span></div></div>"
            f"<div class='rt'><div class='a'>{r['amount'] / 1e8:.1f}亿</div></div></div>" for _, r in ex.iterrows()) + "</div>"
    else:
        excl = "<div class='empty'>成交前 20 中无强赎/临近到期风险</div>"

    stat_m = f"<!--rec-->{record_html(PICKS3)}<!--/rec-->"
    stage = "盘中预选" if mode == "signal" else "收盘确认"
    flip_css = (
        "#flipcard{position:relative;transform-style:preserve-3d;transition:transform .8s cubic-bezier(.3,.75,.35,1)}"
        "#flipcard.on{transform:perspective(1400px) rotateY(180deg)}"
        "#flipA{position:relative;backface-visibility:hidden;-webkit-backface-visibility:hidden}"
        "#flipB{position:absolute;top:0;left:0;width:100%;transform:rotateY(180deg);"
        "backface-visibility:hidden;-webkit-backface-visibility:hidden;background:#f2f3f7}"
        "#oldframe{display:block;width:100%;height:100vh;border:0}"
        "#flipbtn{position:fixed;top:14px;right:14px;z-index:99;color:#fff;font-size:12px;font-family:inherit;"
        "background:rgba(30,60,114,.92);border:1px solid rgba(255,255,255,.5);border-radius:14px;"
        "padding:5px 12px;cursor:pointer;box-shadow:0 2px 8px rgba(0,0,0,.25)}"
        "#gauge .brk{display:none}"
        "@media(max-width:480px){#gauge .brk{display:block;flex-basis:100%;height:0}}"
    )
    flip_js = """(function(){
var card=document.createElement('div');card.id='flipcard';
var A=document.createElement('div');A.id='flipA';
var B=document.createElement('div');B.id='flipB';
var fr=document.createElement('iframe');fr.id='oldframe';fr.title='原版页面';
B.appendChild(fr);
while(document.body.firstChild)A.appendChild(document.body.firstChild);
var ov=document.getElementById('ov');if(ov)document.body.appendChild(ov);
card.appendChild(A);card.appendChild(B);document.body.appendChild(card);
var btn=document.createElement('button');btn.id='flipbtn';btn.type='button';btn.textContent='⇄ 原版';
document.body.appendChild(btn);
var on=false;
btn.addEventListener('click',function(){
  on=!on;card.classList.toggle('on',on);
  btn.textContent=on?'⇄ 返回V3':'⇄ 原版';
  if(on&&!fr.src)fr.src='https://jameswang1984.github.io/market-recap/cb-signal/';
  if(typeof hide=='function')hide();
  window.scrollTo(0,0);
});
setInterval(function(){
  if(!on)return;
  var hid=false;
  try{var d=fr.contentDocument;if(d){var ov=d.getElementById('ov');hid=!!(ov&&ov.style.display==='block');}}catch(e){}
  btn.style.display=hid?'none':'';
},400);
})();
"""
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1"><meta name="theme-color" content="#1e3c72">
<title>转债隔夜信号 V3</title><style>{S.APP_CSS}{flip_css}</style></head><body>
<div class="hd"><h1>转债隔夜信号 V3 <small style="font-size:12px;color:#8a8f99">训练更新日 {mi.get("train_end", "-")}</small></h1><div class="meta"><span class="pill">{date}</span><span class="pill">{stage}</span><span id="st"></span></div></div>
<div class="wrap">{gauge}
<div class="sec">今日入选 <small>训练至 {mi.get("train_end", "-")[5:]}</small></div><div id="picks"></div>
<div class="sec">候选列表 <small><span class="sorts"><a data-k="amt" class="on" onclick="sortBy('amt')">成交额</a><a data-k="win" onclick="sortBy('win')">胜率</a><a data-k="b" onclick="sortBy('b')">盈亏比</a></span></small></div><div class="box" id="list"></div>
<div class="sec">已排除 <small>强赎/临近到期，不参与排名</small></div>{excl}
<div class="sec">我的结算 <small>勾选卡片记入 · 扣 4bp 成本</small></div><div class="box" id="mine"></div>
<details><summary>V3 全部入选的自动记录</summary><div class="in" style="padding:0">{stat_m}</div></details>
<div class="sec">说明</div>
{hotdoc}{posdoc}
<details><summary>数据与更新</summary><div class="in">
页面打开即从腾讯行情拉最新价，交易时段每 15 秒刷新并在浏览器重算排名与条件（模型分沿用最近一次定时快照，实时只影响候选条件）<br>
公告在打开页面时由浏览器直接从东方财富抓取，抓取失败则显示定时任务最近一次写入的内容<br>
07:00 刷新公告；09:26 推送卖出指令、结算昨夜入选并更新模型效用；14:25/14:40/14:50 选债推送；15:20 记录当天入选<br>
收盘记录写过后及非交易日的运行只刷新公告；持仓标的出现新的 ⚠ 公告时推送到手机<br>
数据：东方财富（转股价、溢价率历史、公告）、腾讯（行情、日K）、集思录（强赎）</div></details>
<details><summary>风险提示</summary><div class="in">盘后突发公告（强赎、下修、正股停牌等）仍可能出现；高价高溢价转债波动大。本页内容仅供个人参考，不构成投资建议。</div></details>
</div>
<div id="ov"><div id="ovh"><b id="ovt"></b><button onclick="hide()">关闭</button></div>
<div id="cht"></div>
<details style="margin:0 12px 20px"><summary>图表说明</summary><div class="in">
双指缩放 / 左右拖动，点图查看数值<br>
<b>溢价率</b>：紫色实线为转股溢价率，橙/蓝/灰虚线为 5/10/20 日均线<br>
<b>开盘涨跌</b>：柱子画在实际开盘日；黑框 = 前一日转债强于正股<br>
<b>K 线</b>：转债在上、正股在下，红空心涨、绿实心跌<br>
<b>成交额/换手</b>：成交额 ≈ 成交量 × 收盘价；换手率按当前剩余规模 / 流通股本推算</div></details></div>
<script>var D={json.dumps(data, ensure_ascii=False, separators=(",", ":"))};{APP_JS_V3}{S.CHART_JS}</script>
<script src="../cb-signal/sync.js" data-key="cb3Trades"></script>
<script>{flip_js}</script>
</body></html>"""
    with open(PAGE3, "w", encoding="utf-8") as f:
        f.write(page)
    mpicks = t[t["mpick"]].sort_values("ms", ascending=False)
    out = mpicks[["code", "name", "price", "amount", "gap", "premium", "prem_ma5"]].round(4).to_dict("records")
    with open(LATEST3, "w", encoding="utf-8") as f:
        json.dump({"date": date, "mode": mode, "qtime": qtime, "model": "v3",
                   "picks": out}, f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- 主流程
def watch_repo(date: str):
    """仓库盯梢：fork/star/浏览量突变检测。需要 GITHUB_TOKEN（Actions 里由 workflow 注入）。
    基线存 state/watch.json，随 state 一起提交；有变化返回告警文本，否则 None。"""
    tok = os.environ.get("GITHUB_TOKEN")
    if not tok:
        return None
    import requests
    H = {"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json"}
    try:
        meta = requests.get("https://api.github.com/repos/JamesWang1984/market-recap",
                            headers=H, timeout=15).json()
        cur = {"date": date, "forks": int(meta.get("forks_count") or 0),
               "stars": int(meta.get("stargazers_count") or 0), "views": 0, "uniques": 0}
    except Exception as e:
        print("watch_repo 元信息失败：", e)
        return None
    try:  # 流量接口不可用时静默降级（只盯 fork/star）
        tv = requests.get("https://api.github.com/repos/JamesWang1984/market-recap/traffic/views",
                          headers=H, timeout=15).json()
        cur["views"], cur["uniques"] = int(tv.get("count") or 0), int(tv.get("uniques") or 0)
    except Exception:
        pass
    old = json.load(open(WATCH3, encoding="utf-8")) if os.path.exists(WATCH3) else None
    if old:
        al = []
        if cur["forks"] > old.get("forks", 0):
            al.append(f"被 fork +{cur['forks'] - old['forks']}（累计 {cur['forks']}）")
        if cur["stars"] > old.get("stars", 0):
            al.append(f"star +{cur['stars'] - old['stars']}（累计 {cur['stars']}）")
        if cur["views"] - old.get("views", 0) >= 10:
            al.append(f"14日浏览 +{cur['views'] - old['views']} 突增（{old['views']}→{cur['views']}）")
        if al:
            with open(WATCH3, "w", encoding="utf-8") as f:
                json.dump(cur, f, ensure_ascii=False)
            return f"{date[5:]}：" + "；".join(al)
    with open(WATCH3, "w", encoding="utf-8") as f:
        json.dump(cur, f, ensure_ascii=False)
    return None


def run_watch(date: str, no_notify: bool):
    """执行盯梢并推送（无论交易日与否都要跑，fork 随时可能发生）"""
    alert = watch_repo(date)
    if alert:
        print("[盯梢]", alert)
        if not no_notify:
            S.notify(f"⚠️ 仓库被关注 {date[5:]}", alert,
                     f"{html.escape(alert)}<br><a href='{PAGE_URL3}'>V3页面</a>")
    return alert


def sync_repo():
    """排队的任务检出的是触发时的旧提交：先拉到最新，避免按旧状态运行、推送时冲突"""
    if os.environ.get("GITHUB_ACTIONS"):
        try:
            subprocess.run(["git", "pull", "-q", "--rebase", "origin", "main"], cwd=os.path.dirname(HERE), timeout=60)
        except Exception as e:
            print("同步仓库失败：", e)


def refresh_announcements(now: dt.datetime, no_notify: bool):
    """只更新页面里的公告（不动行情、排名和入选）；持仓标的出现新的 ⚠ 公告则推送"""
    with open(PAGE3, encoding="utf-8") as f:
        page = f.read()
    i = page.index("<script>var D=") + len("<script>var D=")
    data, end = json.JSONDecoder().raw_decode(page, i)
    picks = S.load_picks(PICKS3)
    held = set(picks.loc[picks["next_open"].isna(), "code"])
    until = f"{now + dt.timedelta(days=1):%Y-%m-%d}"  # 晚间发布的公告常标注为次日
    alerts, got = [], 0
    for r in data["rows"]:
        ann = S.announcements(r["ssym"][2:], until, days=8)
        if not ann:  # 抓取失败时保留原有公告
            continue
        got += 1
        if r["code"] in held:
            seen = {x[1] for x in r.get("ann") or []}
            alerts += [f"{r['name']}：{x[0]} {x[1]}" for x in ann if x[2] and x[1] not in seen]
        r["ann"] = ann
    if not got:
        print("公告抓取全部失败，页面不改")
        return
    data["annAt"] = f"{now:%Y%m%d%H%M}"
    with open(PAGE3, "w", encoding="utf-8") as f:
        f.write(page[:i] + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + page[end:])
    print(f"公告已刷新 {got} 只，持仓新增重点公告 {len(alerts)} 条")
    if alerts and not no_notify:
        S.notify(f"⚠️ 持仓公告 {now:%m-%d}", "\n".join(alerts),
                 "<br>".join(html.escape(x) for x in alerts) + f"<br><a href='{PAGE_URL3}'>打开V3页面</a>")


def after_close(now: dt.datetime, date: str, no_notify: bool):
    try:
        refresh_announcements(now, no_notify)
    except Exception as e:
        print("公告刷新失败：", e)
    run_watch(date, no_notify)


def pos_weights(scores: list) -> list:
    """建议仓位 = 模型档位 × D2 总仓系数，合计可超过 100%（与页面 JS 一致）"""
    w = S.w_model(scores)
    if not w:
        return []
    k = min(1.5, max(0.3, max(scores) / 0.003))
    return [x * k for x in w]


def settlement_lines(st: pd.DataFrame, done: pd.DataFrame) -> list:
    """推送里的昨夜结算段"""
    lines = ["【昨夜结算】"]
    lines += [f"{r['name']} {r['close']:.2f}→{r['next_open']:.2f} {S.pct(r['ret'])}" for _, r in st.iterrows()]
    lines.append(f"昨夜净均 {(st['ret'] - S.COST).mean() * 100:+.2f}%（已扣4bp）")
    net = done["ret"] - S.COST
    cum = (1 + net.groupby(done["date"]).mean()).prod() - 1
    lines.append(f"累计 {len(done)} 笔 胜率 {(net > 0).mean():.0%} 单笔 {net.mean() * 100:+.2f}% 等权 {cum:+.1%}")
    return lines


def newly_settled(pre: pd.DataFrame):
    """与结算前的记录 pre 比较，返回 (本次新结算, 全部已结算)"""
    done = S.load_picks(PICKS3).dropna(subset=["ret"]).sort_values("date")
    na = {(d, c) for d, c in zip(pre.loc[pre["ret"].isna(), "date"], pre.loc[pre["ret"].isna(), "code"])}
    return done[[(d, c) in na for d, c in zip(done["date"], done["code"])]], done


def patch_page():
    """只替换页面里的模型效用与结算记录，其余保留上一次收盘的内容"""
    with open(PAGE3, encoding="utf-8") as f:
        page = f.read()
    i = page.index("<script>var D=") + len("<script>var D=")
    data, end = json.JSONDecoder().raw_decode(page, i)
    data["on"], data["mhist"] = monitor_data({x[0] for x in data.get("hot") or []})
    page = page[:i] + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + page[end:]
    for tag, frag in (("mon", monitor_html(data["on"])), ("rec", record_html(PICKS3))):
        page, n = re.subn(f"<!--{tag}-->.*?<!--/{tag}-->", lambda _: f"<!--{tag}-->{frag}<!--/{tag}-->", page, flags=re.S)
        if not n:
            print(f"页面缺少 {tag} 标记，本次不更新该部分")
    with open(PAGE3, "w", encoding="utf-8") as f:
        f.write(page)


def sell_orders(pend: pd.DataFrame, opens: dict):
    """昨夜持仓今天的卖法（页面“低开应对”）：低开 1%~5% 挂 买入价+0.5% 限价卖，其余开盘即卖。
    返回 (推送行, 挂单只数, 开盘卖只数)"""
    lines, n_lim, n_open = [], 0, 0
    for _, r in pend.iterrows():
        buy, o = float(r["close"]), opens.get(r["code"])
        limit = round(buy * 1.005, 3)
        if not o or o != o:
            lines.append(f"{r['name']}：开盘价未取到，请自行查看（买入价 {buy:.3f}；低开 1%~5% 挂 {limit:.3f}）")
            continue
        chg = o / buy - 1
        head = f"{r['name']}：开盘 {o:.3f}（{chg:+.1%}）→ "
        if -0.05 < chg < -0.01:
            n_lim += 1
            lines.append(head + f"挂限价 {limit:.3f} 卖，14:55 未成交撤单改市价")
        else:
            n_open += 1
            lines.append(head + "开盘即卖")
    return lines, n_lim, n_open


def settle_open(date: str, today: pd.DataFrame, no_notify: bool):
    """开盘价确定后（9:25 起）：推送卖出指令，结算昨夜入选与模型效用打分"""
    pre = S.load_picks(PICKS3)
    pend = pre[pre["next_open"].isna() & (pre["date"] < date)]
    if len(pend):
        S.settle_and_record(today.assign(mpick=False), date, today, "mpick", PICKS3)
    monitor.guarded(lambda: monitor.settle(S, STATE3, date, today), 60)
    st, done = newly_settled(pre)
    print(f"开盘结算 {len(st)} 笔")
    if len(pend):
        try:  # 只对上一交易日买入的给卖出指令，更早的漏结算记录早已卖出
            cal = S.kline("sh000001", 15)["date"]
            prev = cal[cal < date].max()
        except Exception:
            prev = pend["date"].max()
        orders, n_lim, n_open = sell_orders(pend[pend["date"] == prev], today.set_index("code")["open"].to_dict())
        lines = (["【卖出指令】"] + orders) if orders else []
        if len(st):
            lines += settlement_lines(st, done)
            if n_lim:
                lines.append("（结算记录按开盘价计，挂单实际成交价会不同）")
        on, _ = monitor_data(set())
        if on:
            lines.append(f"模型效用：{on['v']}（至 {on['d'][5:]}）")
        print("\n".join(lines))
        if orders and not no_notify:
            title = f"转债V3卖出 {date[5:]}：挂单 {n_lim} 只 · 开盘卖 {n_open} 只"
            S.notify(title, "\n".join(lines), "<br>".join(lines) + f"<br><a href='{PAGE_URL3}'>打开V3页面</a>")
    patch_page()
    run_watch(date, no_notify)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["auto", "settle", "signal", "close"], default="auto")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--force", action="store_true", help="行情日期不是今天也照常生成（本地重建页面用）")
    a = ap.parse_args()
    os.makedirs(STATE3, exist_ok=True)
    sync_repo()
    now = dt.datetime.now(S.TZ)
    # 按时刻分工：开盘后结算，14:00 起选债，15:00 起收盘记录
    mode = a.mode if a.mode != "auto" else (
        "settle" if now.time() < dt.time(14, 0) else "signal" if now.time() < dt.time(15, 0) else "close")
    today = S.snapshot()
    qtime = today["qtime"].max()
    date = f"{qtime[:4]}-{qtime[4:6]}-{qtime[6:8]}"
    # 开盘前与非交易日一样处理：此时没有成交数据，只刷新公告
    if (date != now.strftime("%Y-%m-%d") or now.time() < dt.time(9, 25)) and not a.force:
        print(f"行情日期 {date}，当前 {now:%Y-%m-%d %H:%M}（非交易日或开盘前），跳过信号")
        after_close(now, date, a.no_notify)  # 非交易日也刷新公告、盯梢
        return 0
    if mode == "settle":
        settle_open(date, today, a.no_notify)
        return 0
    if mode == "close" and not a.force and S.closed_today(date):
        print(f"{date} 收盘记录已写过，只刷新公告（避免盘后数据改写当天入选）")
        after_close(now, date, a.no_notify)
        return 0
    today["risk"] = S.redeem_risk(today, date)
    t = S.evaluate(today, date)
    if len(t.attrs["excluded"]):
        print("已排除：", [f"{n}({w})" for n, w in zip(t.attrs["excluded"]["name"], t.attrs["excluded"]["risk"])])
    if len(t.attrs["hist_days"]) < 4:
        print("警告：历史快照不足 4 天，溢价率均线无法计算")

    charts = S.chart_data(t)
    print(f"复盘图数据 {len(charts)}/{min(2 * S.TOP, len(t))} 只")
    with open(CHARTS3, "w", encoding="utf-8") as f:
        json.dump(charts, f, ensure_ascii=False, separators=(",", ":"))

    t["ms"] = np.nan
    try:
        h = S.load_hist()
        ms, F = score_v3(t, today, h[h["date"] < date], date, set(t.attrs["excluded"]["code"]))
        t.loc[ms.index, "ms"] = ms
        print("V3 模型分：", {n: round(v, 4) for n, v in zip(t.loc[ms.index, "name"], ms) if pd.notna(v)})
        if os.environ.get("CB_DEBUG"):
            F.assign(name=t.loc[F.index, "name"]).to_csv(os.path.join(HERE, "_feat_v3_debug.csv"))
    except Exception as e:
        print("V3 模型打分失败，本次无入选：", e)
    msel = t[t["cand"] & t["ms"].notna()].sort_values("ms", ascending=False).head(S.N_PICK).index
    t["mpick"] = t.index.isin(msel)
    mpicks = t.loc[msel]
    print(f"V3 入选：{mpicks['name'].tolist()}")

    t["ann"] = None
    for i, r in t.head(2 * S.TOP).iterrows():
        t.at[i, "ann"] = S.announcements(r["scode"], date)
    flagged = {r["name"]: [x[1] for x in r["ann"] if x[2]] for _, r in t.head(2 * S.TOP).iterrows()
               if r["ann"] and any(x[2] for x in r["ann"])}
    if flagged:
        print("重点公告：", flagged)

    pre = S.load_picks(PICKS3) if mode == "close" else None
    if mode == "close":
        S.settle_and_record(t, date, today, "mpick", PICKS3)
        h = S.load_hist()
        monitor.guarded(lambda: monitor_close(t, today, h[h["date"] < date], date), 300)
        S.save_history(today, date)
        CM.save_market(date, today["r_cb"].median())
    render_v3(t, date, qtime, mode, charts, hot=update_hotness(today, date))

    run_watch(date, a.no_notify)

    if not a.no_notify:
        mpicks = t[t["mpick"]].sort_values("ms", ascending=False)
        sig = "v3|" + "|".join(mpicks["code"])
        last = json.load(open(NOTIFIED3, encoding="utf-8")) if os.path.exists(NOTIFIED3) else {}
        if mode == "close" and last.get("date") == date and last.get("closed"):
            print("收盘汇总已推送过，不重复推送")
        elif mode == "close":
            # 结算在开盘后任务里做；只有它漏跑、本次兜底结算到了才带上结算段
            st, done = newly_settled(pre)
            lines = settlement_lines(st, done) if len(st) else []
            lines.append("【今日收盘买入】" + ("、".join(f"{r['name']} {r['price']:.2f}" for _, r in mpicks.iterrows()) + "（明早开盘卖）" if len(mpicks) else "无"))
            title = f"转债V3收盘 {date[5:]}：今买{'、'.join(mpicks['name']) or '无'}"
            S.notify(title, "\n".join(lines), "<br>".join(lines) + f"<br><a href='{PAGE_URL3}'>打开V3页面</a>")
            with open(NOTIFIED3, "w", encoding="utf-8") as f:
                json.dump({"date": date, "sig": sig, "closed": 1}, f)
        elif not (dt.time(14, 10) <= now.time() <= dt.time(15, 10)):
            print("盘中推送时刻异常（Actions cron 延迟补跑），只更新页面不推送")
        elif last.get("date") == date and last.get("sig") == sig:
            print("V3 入选与上次推送相同，不重复推送")
        else:
            hhmm = f"{qtime[8:10]}:{qtime[10:12]}"
            tag = "" if mode == "signal" else "（收盘后才算出，盘中定时任务延迟）"
            lines = ["【V3 模型版】仓位"]
            wm = pos_weights(mpicks["ms"].tolist())
            lines += [f"{r['name']} {r['price']:.2f}　{w * 100:.0f}%　模型分 {r['ms'] * 100:+.2f}%"
                      for (_, r), w in zip(mpicks.iterrows(), wm)] or ["无"]
            if sum(wm) > 1.0001:
                lines.append(f"总仓位 {sum(wm) * 100:.0f}%，超过 100% 部分需另备资金")
            seen, warn = set(), []
            for _, r in mpicks.iterrows():
                if r["code"] in seen:
                    continue
                seen.add(r["code"])
                warn += [f"⚠ {r['name']}：{x[1]}" for x in (r.get("ann") or []) if x[2]]
            lines += warn
            names = "、".join(mpicks["name"]) or "无"
            title = f"转债V3 {date[5:]} {hhmm}：{names}{tag}"
            text = "\n".join(lines) + "\n仓位占策略资金；收盘前再确认；收盘买入，明早开盘卖出"
            S.notify(title, text, "<br>".join(lines) + f"<br><a href='{PAGE_URL3}'>打开V3页面</a>")
            with open(NOTIFIED3, "w", encoding="utf-8") as f:
                json.dump({"date": date, "sig": sig}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
