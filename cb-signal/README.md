# 转债隔夜信号

- 手机页面：https://jameswang1984.github.io/market-recap/cb-signal/
- 运行：GitHub Actions（`.github/workflows/cb-signal.yml`），交易日北京时间 14:25 / 14:40 / 14:50 盘中选债并推送，15:20 收盘记录与结算。
- 页面实时：打开页面即从腾讯行情拉最新价，交易时段每 15 秒刷新，并在浏览器中重算排名、条件与入选（候选范围为定时快照时成交额前 20）。推送仍以定时任务为准。
- 我的结算：入选卡片勾选「已按策略收盘买入」后，按当日收盘价买、次日开盘价卖自动结算（腾讯日K），记录保存在本机浏览器 localStorage。
- 手动触发：仓库 → Actions → cb-signal → Run workflow。

## 推送
| 渠道 | 设置方法 |
|---|---|
| ntfy（默认已开） | 手机装 ntfy App（安卓应用商店 / iOS App Store），订阅主题 `cb-jw-3l9tj1k4c6`。想换私密主题：在仓库 Settings → Secrets and variables → Actions 新建 `NTFY_TOPIC` |
| PushPlus（微信） | 在 pushplus.plus 微信扫码拿 token，新建 Secret `PUSHPLUS_TOKEN` |
| Server酱（微信） | 在 sct.ftqq.com 拿 SendKey，新建 Secret `SERVERCHAN_KEY` |

## 规则
1. 当日成交额前 10，且近 3 个交易日至少 2 天在前 10
2. 转债当日涨幅 > 正股当日涨幅
3. 转股溢价率 > 5 日均线
4. 按成交额最多取 3 只，收盘买入、次日开盘全部卖出

## 文件
- `cb_signal.py`：选债、页面、推送
- `state/history.csv`：每日收盘快照（成交额、溢价率，保留 30 个交易日）
- `state/picks.csv`：每日入选与次日开盘结算
- `latest.json`：最新入选（机器可读）
- `charts.json` + `echarts.min.js`：成交额前 10 的复盘图数据（点前 10 某行展开详情卡片，再点卡片里的「复盘图」打开）：溢价率+MA5/10/20、开盘涨跌+gap、转债/正股日K、成交额+换手率，近 60 日

