# AI Tetris Training Lab — 組員快速使用指南（試用版）

適用版本：V0.4.0 Stage 5.7（待負責人驗收）（Q-Learning + DQN），介面為英文。
請依專題負責人提供的 GitHub 下載方式取得正式工具包；組員**不需要修改 Python 程式碼**。
目前不提供中斷續訓，也沒有自動多 Seed 排程；正式訓練前請先做短回合驗證，並避免訓練途中關閉程式。

## Stage 5.7 更新提醒

新模型固定使用新版 R1；Q-Learning 建立新模型時預選 B2，DQN 自動遮罩無效動作。Q-Learning 為 12 欄位編碼，DQN 為 449 維輸入。原有模型的 Replay / Continue Training 仍沿用原本的編碼與 Reward。要測新版請使用 New Model，不要對舊模型追加訓練。以下歷史版本的 Reward/State 記錄不代表新版設定。初次驗證 5～100 回合，再逐步增加；Q-Table 仍有 100,000 個儲存狀態的安全上限。

## 1. 安裝（Windows 11）

先安裝相容的 Python（專題已使用 Windows Python 3.14.6 測試），從 GitHub 下載後解壓至自己可寫入的資料夾。在該資料夾的 PowerShell 中執行：

```powershell
py -3.14 launcher.py --setup-only --install-dqn
```

Launcher 將逐步詢問是否建立專案專用 `.venv`、安裝 Pygame，以及是否安裝可選的 PyTorch／NumPy；**不會未經同意修改系統環境**。這個指令會先**安裝但不啟動遊戲**。安裝完成再執行 `py -3.14 launcher.py`。
只需要 Q-Learning 時使用 `py -3.14 launcher.py --setup-only`；第一次安裝會詢問是否也要安裝 DQN，回答 N 就能略過。

使用以下指令查看安裝狀態、執行測試：

```powershell
py -3.14 launcher.py --check
py -3.14 launcher.py --verify
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

`--check` 只檢查套件資訊；`--verify` 只測試已安裝套件能否匯入，不會安裝或修改專案。請啟動遊戲確認 GUI。

若電腦沒有 `py` 啟動器，可改用已安裝的 `python launcher.py`。初次 DQN 測試建議 CPU；顯示 CUDA=False
表示目前 PyTorch 無法使用 CUDA，**不代表一定沒有 NVIDIA GPU**。

## 2. 遊戲內操作

1. `AI Training Lab → + New Model`，先命名模型，例如 `Q_A1_seed042` 或 `D_A1_seed042`。
2. 選擇 `Q-Learning` 或 `DQN`。Q-Learning 的 B0／B1／B2 是**進階策略**，不是不同演算法。
3. 先將訓練回合設為 **5**、評估回合設為 **2** 做功能測試；確定正常才增加回合數。
4. **Training episodes** 的設定範圍是 **1～100,000 回合**（Q-Learning 與 DQN）。這是訓練回合數，不是動作步數；每回合仍最多 3,000 步。選擇 Q-Learning `Compare` 時，B0/B1/B2 **各訓練設定的回合數**，不會分攤總動作步數。
5. 在參數頁調整超參數與 Seed。DQN 可調 Learning Rate、Batch Size、Replay Buffer、
   Warmup、Target Update、Train Frequency、Hidden Units、Device；Q-Learning 可調 Alpha、
   Gamma、Epsilon 等。
6. 需要觀察 AI 時開啟 Visual Preview 和調速；大量訓練請減少顯示回合，
   視覺化不改變模擬時間與 Reward。
7. 訓練完成後到 `My Models → Open`，可 `Replay Model`、`Export ZIP`。
8. 交給專題負責人的是**遊戲自動匯出的單一 ZIP**，無需壓縮整個專案、`.venv` 或 `data`。

## 3. 建議的模型命名與實驗紀錄

每個超參數組合、每個 Seed 建立不同模型，不要把不同訓練批次混在一起。

| 欄位 | 範例 |
| --- | --- |
| 模型名稱 | `D_A1_seed042` |
| 演算法 | DQN |
| Episodes | 200 |
| Train Seed | 42 |
| Eval Seed | 400000 |
| Gamma | 0.95 |
| Learning Rate | 0.001 |
| Batch Size | 64 |

另外記錄使用的 Python、PyTorch 版本，以及 CPU/CUDA。**分數增加不一定表示消行表現改善**；
必須同時查看 Lines、Reward、Steps 與未見狀態等資訊。

## 4. 模型保存、刪除與交付

- `training_outputs/`：當前電腦的訓練結果，**不會自動上傳 GitHub**。
- `training_exports/`：點選 `Export ZIP` 後的交付副本。
- `training_imports/`：由其他人傳入的 ZIP 可放這裡再匯入。
- `data/`：玩家排行榜與設定；**不要複製給組員或刪除別人的資料**。
- `Delete Model` 實際是移到 `.model_archive/` 的**可復原封存**，不會釋放硬碟空間。
- 模型匯入時會檢查格式和 SHA-256 完整性，但雜湊校驗**不是來源身分認證**，只匯入可信組員提供的 ZIP。

## 5. 已知限制與回報問題

- **不提供 Resume／Checkpoint**：訓練中途停止後無法接續；請先小規模試訓，確定設定與環境正常再長時間訓練。
- **沒有一鍵多 Seed 排程**：目前需在介面中逐次建立實驗。
- DQN 訓練是否改善消行須以多組獨立 Seeds 驗證，不能用 2～3 回合當結論。
- 遇到錯誤：保留完整終端機輸出、模型名稱、演算法、超參數、Seed；不要傳送 `.git/`、
  `.venv/`、`data/` 或任何憑證／密碼。

專題負責人會整合各組員回傳 ZIP 進行比較，最終成果為約 10～12 分鐘的 PPT 報告。

## Stage 5.2: 安裝與訓練原則

- `python launcher.py`：必要時經同意建立專案內 `.venv` 與安裝 Pygame，然後開啟遊戲。
- `python launcher.py --install-dqn`：經確認後安裝 DQN 套件（包含 PyTorch、NumPy）。請預留下載空間與網路流量；需要 CUDA 版本時按官方指引另行安裝。
- `python launcher.py --check`：僅檢查環境，不修改檔案或安裝套件。
- **DQN 和 Q-Learning 都從第 1 回合開始新訓練，沒有中斷續訓。** 若停止，未完成的模型不能匯出。請先使用少量回合測試。
- 已訓練好的模型仍可使用 **Export ZIP / Import ZIP / Replay / Archived Models → Restore**。
- 舊 `.pending_lab_*` 與 `.checkpoints/` 只作為歷史資料，**不要自動清除**；確認備份後再由專題負責人手動整理。

## Stage 5.3: State 版本與訓練步數

- 新建立的 Q-Learning 模型使用 `tetris-tabular-v2`：水平 X 每 2 欄一組（0–1 / 2–3 / 4–5 / 6–7 / 8–9）；垂直 Y 每 4 列一組（0–3 / 4–7 / 8–11 / 12–15 / 16–19）。舊模型仍沿用 `v1`，兩者 Q-Table 不可直接混用。
- **100,000 指 Training episodes（最多訓練回合數），不是總動作步數。** 先以 3～10 回合驗證介面與匯出，再規劃長時間訓練；本專案不提供中斷續訓。
- 新電腦可先執行 `py -3.14 launcher.py --setup-only --install-dqn`，按照提示安裝；`--verify` 能檢查已安裝套件能否實際 import，`--check` 只查套件資訊。沒有 Python 時需先由使用者自行安裝 Python。
- 正式大規模訓練時，建議 Visual Preview = OFF，避免逐步視覺化使程式變慢。訓練不提供 Resume；請確認電腦可以保持開啟直到完成。


## Stage 5.4 — Piece distribution for new experiments

Newly trained Q-Learning and DQN models use `history-weighted-v2` piece
sampling (with replacement). The generator reduces overly repetitive streaks
and short cycles without using a seven-bag guarantee. Training results include
a `runtime.piece_randomizer` version tag in `summary.json`; historical runs
without this tag used `uniform-v1`. For fair comparisons, keep the piece
generator, reward, environment seed sets and evaluation settings consistent.
Stage 5.4 itself did not change Reward, State encoders or the episode cap; Stage 5.5 subsequently introduced versioned Reward shaping.

## Stage 5.5 reward note

New training gives +0.5 for each locked piece and -0.2 for each **net newly created** hole, in addition to the previous line-clear reward and penalties. These points are RL rewards, not the on-screen game score. Keep reward version, piece randomizer version and State encoder version in the ZIP when comparing models. Compare held-out lines and game score rather than reward totals across different reward versions.


## Stage 5.6 — 圖表與 Q-Table 檢視

在 Training Lab 開啟已完成模型後，點選 `Analytics`。不需要再訓練即可讀取
原本的 CSV／JSON 紀錄：

- **Learning Curves**：訓練／評估曲線（Reward、Score、Lines 等）。大量回合時畫面
  顯示每一段回合的平均值，原始 CSV 不變。
- **Actions**：八種動作於「評估階段」的使用比例及無效動作數，不代表訓練階段。
- **Q-Table**：僅 Q-Learning 提供，可瀏覽 State、Q-value、最佳動作，並透過
  `Export Q-Table CSV` 另外產生唯讀資料副本。DQN 使用網路權重，沒有 Q-Table。
- **Run Details**：訓練參數、Seed、Encoder、Reward 版本及評估摘要。

既有模型 ZIP 內的 `train_episodes_*.csv`、`evaluation_episodes.csv`、
`action_counts.csv`、`summary.json` 和 Q-Learning JSON 仍是原始研究紀錄。
圖表只是呈現方式，並不修改模型或實驗結果。不同 Reward 版本應比較消行、
Score 等共同指標，不直接比較 Reward 高低。

## Stage 5.6.2 — Heatmap and Continue Training

- Open a finished Q-Learning model → **Analytics → Q-Table** to see a colored
  five-row position (X Band) × action heatmap. Switch action groups to inspect
  all eight actions. Other State fields are fixed per matrix; `not saved`
  means that position has no saved Q-value for this context.
- Open a finished model → **Continue Training** to specify *additional*
  training Episodes. A separate version is saved, preserving the previous
  model and its ZIP. The new summary has prior/additional/cumulative counts.
- Q-Learning genuinely reuses its learned Q-Table. DQN reuses learned network
  weights but **not** the old optimizer or experience memory. It is not
  Checkpoint/Resume of a cancelled run; incomplete runs cannot be continued.
- Keep all parent models and exported ZIPs for reproducibility. New result
  CSV contains only the most recent training session; do not confuse that
  CSV's row count with cumulative episodes.
