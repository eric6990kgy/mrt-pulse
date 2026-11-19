# 台北捷運人流脈搏：颱風天的捷運人流預測

機器學習期末專案。預測台北捷運 120 站每小時進站量，比較 baseline 與 LightGBM，重點是颱風停班停課等特殊日，並做成互動式人流地圖。

- **線上 Demo**：https://eric6990kgy.github.io/mrt-pulse/
- **提案文件**：[`docs/期末專案提案_颱風天的捷運人流.pdf`](docs/)（另有 Word 版）

## 資料夾

| 路徑 | 內容 |
|---|---|
| `index.html` | 互動 demo（GitHub Pages 首頁，由 `src/05_build_demo.py` 產生，請勿直接修改） |
| `docs/` | 提案文件（PDF、Word） |
| `src/` | 全部程式，設定集中在 `src/config.py` |
| `demo/template.html` | demo 頁面模板（要改外觀改這裡） |
| `data/raw/` | 原始 OD 資料，5 個月，每月一個 `.tar.xz`（解壓後各約 300MB） |
| `data/processed/` | 彙整後資料與模型預測；`od_daily.zip` 解壓後為 `od_daily.csv` |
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
| 2 | `python 02_aggregate.py` | `entries.csv`、`od_daily.csv` |
| 3 | `python 03_train.py` | `predictions.csv`、`results/*` |
| 4 | `python 04_flow_week.py` | `flow_week.json`（颱風週實際 OD） |
| 4b | `python 04b_pred_flow.py` | 在 `flow_week.json` 加入預測人流 |
| 5 | `python 05_build_demo.py` | `demo/mrt-pulse.html`（複製成根目錄的 `index.html` 即更新網站） |

只改 demo 外觀：改 `demo/template.html` 後跑步驟 5 即可。

## 方法摘要

- **目標**：各站每小時進站量（log1p 轉換）
- **Baseline**：過去 4 週同星期、同時段的中位數
- **LightGBM 特徵**：車站、時段、星期、假日、停班停課公告（前一晚公布，預測時已知）、颱風隔日、連假前一天、前 1–4 週同時段進站量及其中位數、平均
- **驗證**：2026/09/01–10/31 逐週滾動，每週只用該週之前的資料訓練
- **訓練資料**：2024/09–10（含山陀兒、康芮三個颱風停班停課日）＋ 2026/08–10
- **預測人流地圖**：LightGBM 預測各站進站量，再依過去 4 個同星期一般日的去向比例分配到出站

## 結果

| 情境 | baseline 每日 MAPE | LightGBM 每日 MAPE |
|---|---|---|
| 9–10 月一般日 | 3.68% | 2.82% |
| 假日 4 天 | 34.43% | 13.60% |
| 10/23 颱風日 | 預測 214 萬（實際 36 萬） | 預測 40 萬 |

已知限制：尚未納入天氣；10/24 颱風隔天兩個模型都高估約 2.6 倍；`03_train.py` 的訓練資料篩選條件稍有整理，重跑後數字可能有些微差異。
