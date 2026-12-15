# 颱風天的捷運人流

機器學習期末專案。在前一天晚上 20:00（停班停課公告之後），預測隔天臺北捷運 120 站每一個小時的進站人數，重點是颱風停班、國定假日、大型活動這些特殊日子。

> **接手的人（或 AI）請先讀 [`docs/PROCESS_LOG.md`](docs/PROCESS_LOG.md)**：裡面按時間記錄了每一步的做法、決定的理由、走不通的路、交叉檢查找到的錯誤，以及最終數字從哪裡來。

## 最終結果（v2）

模型：XGBoost（預測 log 人數，依車站規模加權、用絕對誤差），颱風停班日改用組員的颱風模型 [`typhoon_final`](https://github.com/minix6333/ty_mrt_pt/tree/typhoon-methods/typhoon_final)（用前一晚 20:00 前公布的雨量、陣風預報估人數剩幾成，陣風達停駛標準時高架段 37 站預測為 0）。
評估：時間序列交叉驗證，每個期間只用之前的資料訓練。數字是每站每小時的 WAPE（絕對誤差總和 ÷ 實際人數總和），越低越好。

| 期間 | 基準：過去 4 週中位數 | 基準：放假日改用週日 | **模型** |
|---|---|---|---|
| 2024 下半年 | 9.68% | 8.34% | **6.07%** |
| 2025 上半年 | 11.21% | 9.09% | **6.63%** |
| 2025 下半年 | 8.45% | 7.44% | **5.91%** |
| 2026 年 1–10 月（用 2023–2025 訓練） | 11.36% | 9.21% | **6.14%** |

- 全網每天總量的誤差約 2.3%。
- 2026 年依日子類型：一般日 5.7%、國定假日 12.0%、颱風停班日 24.6%（4 天；2024 年 5 天為 42.3%）。
- **限制**：
  - 2026 年的資料在開發時看過多次，數字可能略為樂觀。
  - 颱風停班日總共只有 10 天（9 天有預報存檔可測），仍是誤差最大的日子；颱風模型的設定是看過這 9 天的結果才選的。
  - 新車站剛通車、還沒有歷史資料的頭幾天，改用簡單基準。

完整報告：[`docs/model_report_v2.md`](docs/model_report_v2.md)（最終結果在第 10 節）。給組員的結果包：[`deliverables/model_results_v2/`](deliverables/model_results_v2/)。

## 網站

- **v2 網站**：`site/`。風格和團隊簡報一致，分成五段：選一天、路網地圖、人流動畫、全年走勢、可信嗎。
  - 本機預覽：`python -m http.server 8765 --directory site`，再開 http://localhost:8765
  - GitHub Pages：https://eric6990kgy.github.io/mrt-pulse/site/
- **v1 demo**：根目錄 `index.html`（https://eric6990kgy.github.io/mrt-pulse/ ），由 `src/05_build_demo.py` 產生，請勿直接修改。

捷運人數每月公布一次、延遲約 1–2 個月，所以網站是「2026 年回放」，不是每天即時的預報。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `src/v2/` | v2 全部程式：資料表、模型、回測、颱風模組、網站與結果包輸出（各檔開頭有說明） |
| `src/` | v1 程式（`01`–`05`）、天氣與日曆抓取（`fetch_weather.py`、`build_calendar*.py`、`build_typhoon_history.py`）、EDA |
| `site/` | v2 網站（`index.html`、`data/*.json`） |
| `data/raw/` | 原始 OD 資料（每月一個 `.tar.xz`） |
| `data/external/` | 天氣、日曆、颱風、場館活動（各有 README 說明來源） |
| `data/geo/` | 車站座標與路線順序 |
| `data/processed/` | 彙整後的進站資料（大型中間檔沒有放進 repo，見 PROCESS_LOG 第 12 節） |
| `results/v2/` | 各實驗的指標（`*.json`）與執行紀錄（`results/*.log`）；最終結果是 `walkforward_team.json`（`walkforward_final.json` 是換組員颱風模型之前的版本） |
| `docs/` | 工作紀錄、模型報告、EDA（`eda_report.md`、`eda_v2/`）、誤差分析、車站分群、提案文件、EDA 簡報頁 |
| `deliverables/model_results_v2/` | 結果包：表格、逐站逐時預測、圖、文件 |

## 重現步驟

v2 的完整步驟在 [`docs/PROCESS_LOG.md`](docs/PROCESS_LOG.md) 第 11 節。最短路徑：

```powershell
python -m pip install -r requirements.txt   # 另需 xgboost；LSTM 需要 torch
python src/v2/dataset.py --ev-rule all --wx-proxy --out model_table_allwx.pkl
python src/v2/walkforward.py --table model_table_allwx.pkl --tag fixed --folds F1,F2,F3,MAIN
python src/v2/typhoon_v2.py --apply      # 舊的颱風模組（tag final），保留做比較
python src/v2/apply_team_typhoon.py      # 颱風停班日換成組員的 typhoon_final（tag team），需要先 --extract，見檔案開頭
python src/v2/export_site.py
python src/v2/export_results.py
```

v1 的步驟：在 `src/` 底下依序執行 `01_download.py` → `02_aggregate.py` → `03_train.py` → `04_flow_week.py` → `04b_pred_flow.py` → `05_build_demo.py`。

## 待辦

### 1. 颱風停班日還不夠準（2026 年約 25%、2024 年約 42%，只有 9 天可測）

依優先順序：

現在的颱風停班日預測來自組員的 [`typhoon_final`](https://github.com/minix6333/ty_mrt_pt/tree/typhoon-methods/typhoon_final)（2026 年 4 天 24.6%，舊模組是 43.0%）。

1. **訓練颱風太少時很不穩**：2024 年只能用 2023 年卡努 1 場訓練，凱米 7/24、康芮 10/31 的全天總人數都高估約一倍。2017–2021 年的颱風目前只用來估車站係數，可以試著用觀測雨量（像卡努那樣）也拿來估「剩幾成」。
2. **週六颱風改用週六基準**：一般週六的人數比週日多約 21%，但颱風停班遇到週六時，現在仍拿平常週日當基準。
3. **接上當天的即時人數**：組員的模型可以在颱風當天每小時更新，回測誤差降到約 19%，但需要即時資料（臺北城市儀表板），要先確認時段和車站涵蓋是否一致。
4. **改用中央氣象署的縣市雨量預報**：現在用的是 Open-Meteo 的網格預報。氣象署的預報是發布停班停課時大家實際看到的資訊。
5. **給範圍，不只給一個數字**：只有 10 個樣本，颱風日改成顯示「可能的範圍」（例如用過去颱風日比例的最低到最高），在網站上誠實呈現不確定性。
6. **其他情境還沒遇過**：只有台北或只有新北放假、半天停班、颱風前一晚提早回家，目前資料裡都沒有，需要先定義規則。
7. **驗證方式**：凍結做法，等下一個颱風發生時直接檢驗；在那之前，只用「留一個颱風」的結果報告，並附上每個颱風各自的誤差。

### 2. 「可信嗎」這一段的疑慮

網站和報告已經提到前三點，但還不夠醒目；後面幾點目前還沒寫上去：

1. **2026 年不是乾淨的測試**：開發時看過約 15 次。颱風模型的設定也是看過全部 9 個颱風停班日（含 2026 年）的結果才選的。2024–2025 的三個回測期也曾被用來做兩個決定（活動日的處理、2023 年天氣）。
2. **「約 6%」主要反映一般日**：304 天裡有 277 天是一般日。而且 WAPE 依人數加權，大站影響大；小站、深夜時段的相對誤差大很多，網站沒有呈現。
3. **全網每天 2.4% 看起來很準，但各站的誤差會互相抵消**：不能解讀成「每一站都差 2.4%」。
4. **預測時點太理想**：模型假設前一晚就拿得到昨天的捷運人數，但實際上捷運資料延遲 1–2 個月。若要真的每天預測，歷史特徵只能用 6 週以前的資料，這個情況**還沒測過**，誤差一定會變大。
5. **天氣資訊可能偷跑一點**：一般日的雨量預報可能是 20:00 之後發布的版本（颱風模型已改成只用 20:00 前的預報）；2023 年卡努用觀測值代替預報。
6. **假日和颱風的樣本很少**：國定假日 21 天、颱風停班 4 天（2026）。零星的單日假日沒有明顯比基準好。
7. **人流動畫的路線是推算的**：起訖資料只有「從哪站進、哪站出」，路線是用最短路徑推算的，不是實際觀測。

### 3. 人流動畫補上 1–7 月

- 目前只有 2026/8/8–10/31。
- 正在下載 2025/12–2026/7 的起訖原始檔（`src/v2/download_raw_od.py`），算出路段人數（`src/v2/build_flows.py`）後放進網站。

其他：新車站改用相似車站推估、活動補上開演與散場時間、等 2026 年 11 月以後的資料做一次真正乾淨的測試。詳細的過程與決定見 [`docs/PROCESS_LOG.md`](docs/PROCESS_LOG.md)。

## 資料來源與授權

- 臺北大眾捷運股份有限公司「[臺北捷運每日分時各站 OD 流量統計資料](https://data.gov.tw/dataset/128506)」，政府資料開放授權條款第 1 版。
- 天氣：[Open-Meteo](https://open-meteo.com/)（Previous Runs API 的前一天預報、Archive／ERA5 觀測），CC BY 4.0。
- 日曆、停班停課：行政院人事行政總處；颱風警報：中央氣象署。
- 場館活動：各場館官方行事曆、中華職棒賽程、新聞（修正紀錄見 `data/external/events/CORRECTIONS.md`）。
- 車站座標與路線：© [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors（ODbL）。「廣慈/奉天宮」站不在 OSM 資料中，位置為估計。
