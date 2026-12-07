# AI Tetris Training Lab — 組員快速使用指南（試用版）

適用版本：V0.4.0 Stage 5.2（Q-Learning + DQN），介面為英文。
請依專題負責人提供的 GitHub 下載方式取得正式工具包；組員**不需要修改 Python 程式碼**。
目前不提供中斷續訓，也沒有自動多 Seed 排程；正式訓練前請先做短回合驗證，並避免訓練途中關閉程式。

## 1. 安裝（Windows 11）

先安裝相容的 Python（專題已使用 Windows Python 3.14.6 測試），從 GitHub 下載後解壓至自己可寫入的資料夾。在該資料夾的 PowerShell 中執行：

```powershell
py -3.14 launcher.py --install-dqn
```

Launcher 將逐步詢問是否建立專案專用 `.venv`、安裝 Pygame，以及是否安裝可選的 PyTorch／NumPy；**不會未經同意修改系統環境**。安裝完成便開啟遊戲。只需要 Q-Learning 時使用 `py -3.14 launcher.py`，不必安裝 DQN 套件。

使用以下指令查看安裝狀態、執行測試：

```powershell
py -3.14 launcher.py --check
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

`--check` 只檢查套件資訊，不進行安裝，也不驗證實際匯入；請執行遊戲完成最終確認。

若電腦沒有 `py` 啟動器，可改用已安裝的 `python launcher.py`。初次 DQN 測試建議 CPU；顯示 CUDA=False
表示目前 PyTorch 無法使用 CUDA，**不代表一定沒有 NVIDIA GPU**。

## 2. 遊戲內操作

1. `AI Training Lab → + New Model`，先命名模型，例如 `Q_A1_seed042` 或 `D_A1_seed042`。
2. 選擇 `Q-Learning` 或 `DQN`。Q-Learning 的 B0／B1／B2 是**進階策略**，不是不同演算法。
3. 先將訓練回合設為 **5**、評估回合設為 **2** 做功能測試；確定正常才增加回合數。
4. 在參數頁調整超參數與 Seed。DQN 可調 Learning Rate、Batch Size、Replay Buffer、
   Warmup、Target Update、Train Frequency、Hidden Units、Device；Q-Learning 可調 Alpha、
   Gamma、Epsilon 等。
5. 需要觀察 AI 時開啟 Visual Preview 和調速；大量訓練請減少顯示回合，
   視覺化不改變模擬時間與 Reward。
6. 訓練完成後到 `My Models → Open`，可 `Replay Model`、`Export ZIP`。
7. 交給專題負責人的是**遊戲自動匯出的單一 ZIP**，無需壓縮整個專案、`.venv` 或 `data`。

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
