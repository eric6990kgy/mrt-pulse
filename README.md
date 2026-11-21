# 台北捷運人流脈搏：颱風天的捷運人流預測

機器學習期末專案。預測台北捷運 120 站每小時進站量，比較 baseline 與 LightGBM，重點是颱風停班停課等特殊日，並做成互動式人流地圖。

- **線上 Demo**：https://eric6990kgy.github.io/mrt-pulse/ （支援動態人流軌道地圖，且站點逐時圖已支援**實際進站（藍線）**與**實際出站（綠線）**雙曲線自由切換對照）
- **提案文件**：[`docs/期末專案提案_颱風天的捷運人流.pdf`](docs/)（另有 Word 版，含核心簡約篇 MVP 與進階延伸篇雙軌架構規劃與極端災難事件對照圖）

## 資料夾

| 路徑 | 內容 |
|---|---|
| `index.html` | 互動 demo（GitHub Pages 首頁，由 `src/05_build_demo.py` 產生，請勿直接修改） |
| `docs/` | 提案文件（PDF、Word 版，含進階架構升級與災難事件預測對照圖） |
| `src/` | 全部程式，設定集中在 `src/config.py` |
| `demo/template.html` | demo 頁面模板（支援進站/出站雙曲線圖例切換） |
| `data/raw/` | 原始 OD 資料，5 個月，每月一個 `.tar.xz`（解壓後各約 300MB） |
| `data/processed/` | 彙整後資料與模型預測（含進站 `entries.csv`、出站 `exits.csv`；`od_daily.zip` 解壓後為 `od_daily.csv`） |
| `data/geo/` | 車站座標與路線順序 |
| `results/` | 模型評估指標、特徵重要度 |

## 資料來源與授權

- 臺北大眾捷運股份有限公司「[臺北捷運每日分時各站 OD 流量統計資料](https://data.gov.tw/dataset/128506)」，政府資料開放授權條款第 1 版。欄位：日期、時段、進站、出站、人次。
- 車站座標與路線：© [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors（ODbL）。「廣慈/奉天宮」站不在 OSM 資料中，位置為估計。
- 假日與颱風停班停課日為手動標註（見 `src/config.py`）。

## 重現步驟（Windows PowerShell，需 Python 3.10 以上）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

解壓資料（Windows 10 以上內建 `tar`）：

```powershell
Get-ChildItem data\raw\*.tar.xz | ForEach-Object { tar -xf $_.FullName -C data\raw }
tar -xf data\processed\od_daily.zip -C data\processed
```

在 `src/` 底下依序執行：

| 步驟 | 指令 | 產出 |
|---|---|---|
| 1 | `python 01_download.py` | 原始資料（已解壓則自動跳過） |
| 2 | `python 02_aggregate.py` | `entries.csv`、`exits.csv`、`od_daily.csv` |
| 3 | `python 03_train.py` | `predictions.csv`、`results/*` |
| 4 | `python 04_flow_week.py` | `flow_week.json`（颱風週實際 OD） |
| 4b | `python 04b_pred_flow.py` | 在 `flow_week.json` 加入預測人流 |
| 5 | `python 05_build_demo.py` | `demo/mrt-pulse.html` 與 `index.html`（同步更新 Demo 網站） |

只改 demo 外觀：改 `demo/template.html` 後跑步驟 5 即可。

## 方法摘要

- **目標**：各站每小時進站量（log1p 轉換）
- **Baseline（基準底線）**：過去 4 週同星期、同時段的中位數（`med4`，非參數啟發式）
- **Benchmark（學術標竿）**：Ridge 線性迴歸（可解釋對照）與單一 LightGBM
- **LightGBM 特徵**：車站、時段、星期、假日、停班停課公告（前一晚公布，預測時已知）、颱風隔日、連假前一天、前 1–4 週同時段進站量及其中位數、平均
- **驗證**：2026/09/01–10/31 逐週滾動，每週只用該週之前的資料訓練（Rolling-Origin Evaluation）
- **訓練資料**：2024/09–10（含山陀兒、康芮三個颱風停班停課日）＋ 2026/08–10
- **預測人流地圖**：LightGBM 預測各站進站量，再依過去 4 個同星期一般日的去向比例分配到出站

## 架構升級規劃（雙軌推進）

在期末提案中規劃了「核心簡化」與「進階延伸」雙軌：
1. **核心簡約篇 (Core MVP)**：
   - 納入逐時降雨量、颱風隔日修復標籤（改善 10/24 颱風隔天高估 2.6 倍問題）、車站 3 類分群（通勤/樞紐/觀光）。
   - 簡約加權 Blending：`0.8 * LightGBM + 0.2 * Ridge`，兼具非線性彈性與線性平滑。
2. **進階延伸篇 (Advanced Extensions)**：
   - 空間滯後項（Spatial Lag: 沿線前後站流量傳導）、網絡度中心度、文湖線強風敏感度交互項。
   - 引入 CatBoost 原生優化 120 車站類別特徵。
   - 時序無洩漏 Stacking（Purged Walk-Forward Stacking + NNLS 凸組合元學習器）。

## 結果

| 情境 | baseline 每日 MAPE | LightGBM 每日 MAPE |
|---|---|---|
| 9–10 月一般日 | 3.68% | 2.82% |
| 假日 4 天 | 34.43% | 13.60% |
| 10/23 颱風日 | 預測 214 萬（實際 36 萬） | 預測 40 萬 |

已更新進展：站點逐時分析圖已加入實際出站曲線（綠線），直觀印證住宅通勤站（如府中站）早尖峰進站 6,000 人 vs 傍晚出站近 5,000 人的潮汐對稱現象。
