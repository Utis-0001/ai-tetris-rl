# AI Tetris V0.4.0 Stage 5 — 專案盤點與優化建議

盤點日期：2026-12-07。依據使用者提供的 `ai_tetris_v030_git(1).zip` 內容進行唯讀盤點，
於隔離環境抽取純原始碼、編譯並執行測試；**未操作使用者 Windows 電腦、GitHub 或私人資料**。

## 1. 當前狀態與驗收

- 上傳快照的開發分支：`feature/v040-rl`。
- 目前 HEAD 及遠端追蹤分支皆為 `c9ccd95`（Stage 4B）；Stage 4C、4D、5 的程式碼尚未納入 Commit。
- 使用者 Windows Python 3.14.6：已回報原本 **153 項測試，152 通過、1 跳過**；
  並附上 DQN Training Results 遊戲畫面。
- 本次原始碼在 Python 3.13.5／CPU PyTorch 環境重新執行原版 **153 項測試，全部通過**。
- 本次維護建議補丁增加 DQN 權重有限值／dtype 驗證，變成 **154 項測試，全部通過**（隔離環境）。
- 遊戲單人／雙人介面、Import／Export／Replay／Delete／Restore 的完整 Windows 互動測試
  仍需使用者驗收；畫面截圖不能取代所有功能驗證。
- DQN 截圖顯示短訓練後平均消行 `0.500`，但樣本數不足以證明穩定學習；也未與
  Q-Learning 在多 Seed、相同測試回合數下進行統計比較。

## 2. 程式架構（目前可用）

| 模組 | 職責 |
| --- | --- |
| `main.py` + `training_lab_ui.py` | 原遊戲大廳、AI Training Lab 圖形介面、模型管理 |
| `game.py`, `board.py`, `pieces.py` | 原始單人 Tetris 核心 |
| `rl/env.py` | 固定步進的共用 State／Action／Reward 介面 |
| `rl/q_learning.py`, `rl/state_encoder.py` | Tabular Q-Learning |
| `rl/dqn.py`, `rl/dqn_config.py`, `rl/dqn_lab.py` | DQN MLP、Replay Buffer、Target Network、訓練／評估 |
| `rl/training_lab_core.py`, `rl/training_lab_worker.py` | 子程序訓練、GUI 進度事件、輸出 |
| `rl/lab_archives.py`, `rl/model_archive.py` | 模型 ZIP 驗證、匯入／匯出與可復原封存 |
| `tests/` | 單元與流程測試 |

整體設計良好：Q-Learning／DQN 共用遊戲環境、資料與畫面分離、固定 Seeds 可重測、
ZIP 格式有大小限制與檔名白名單，DQN 權重使用 `weights_only=True` 載入。
**SHA-256 只驗證資料沒有被意外改動，不保證 ZIP 來自可信來源。**

## 3. 需要優先改進的項目

| 優先級 | 問題 | 影響與建議 |
| --- | --- | --- |
| P0 | Stage 4C～5 尚未 Commit／Push | 這些新功能目前未進入 GitHub。先在 Windows 完整驗收、確認 `git diff` 再提交到 `feature/v040-rl`，不動 `main` |
| P0 | 長時間訓練無 Checkpoint／Resume | 組員跑上千回合時中斷可能失去當次全部進度。先加入原子式週期 Checkpoint、明確的 Resume 與版本檢查，再交付大規模訓練 |
| P1 | 組員安裝方式尚不夠獨立 | 使用無 Git、無私人資料的工具包與 `TEAM_GUIDE.md`，以 GUI 操作為主 |
| P1 | 多 Seed 批次訓練尚未自動化 | 應由 GUI 設定超參數組合與多 Seeds，自動產生可對照的模型與結果 ZIP |
| P1 | 實驗環境與程式版本未充分寫入每次結果 | 輸出應包含程式 Commit、Reward／Env／Encoder 版本、Python/PyTorch 版本、裝置與設定檔；比較前自動檢查相容性 |
| P1 | 同一指標跨演算法的比較 | 消行、平均 Reward、步數與方塊數應同時衡量，避免只以遊戲分數下結論；訓練與評估使用不同 Seed，並記錄初始亂數流與策略差異 |
| P2 | Stage 1～5 README 為時序附錄，初始標題過時 | 在前方放「目前版本／組員快速開始」，舊階段保留為開發紀錄 |
| P2 | 資料僅封存，沒有安全清理流程 | 提供只讀「容量分析／重複檔預覽」，經離線備份與二次確認後才可永久移除；當前不自動刪除 |

## 4. 這次可立即套用的低風險維護

- `requirements-dqn.txt`：明確包含 `numpy>=2,<3`，避免組員匯入 PyTorch 時遇到缺少 NumPy 的警告。
- `rl/dqn.py`：讀取權重時驗證 tensor dtype 與所有值有限，拒絕 NaN／Infinity 模型。
- `tests/test_dqn.py`：新增損壞權重的防呆測試。
- `TEAM_GUIDE.md`：不含 Git 與私人存檔的組員操作文件。
- 以上不改動 `TetrisEnv`、Reward、Q-Learning、DQN 更新公式或 GUI 行為。

## 5. 上傳 ZIP 的資料風險與容量

| 類別 | 快照中的狀態 |
| --- | --- |
| 原始上傳 ZIP | 約 223 MB |
| `.venv/` | 解壓後約 752 MB；是主要體積來源 |
| `.git/` | 包含開發歷史與本機 Git 設定，不應分發給組員 |
| `data/` | 包含排行榜與玩家設定，不應分發給組員 |
| `training_outputs/` | 包含測試模型、CSV 和封存資料，不應混在新組員環境 |
| `training_exports/` | 匯出模型副本，可與原訓練結果重複占用容量 |

若要交付組員，使用**清理後的 TEAM_PACKAGE**，不要直接發原始 ZIP。

## 6. 目前檔案保留／整理決策

**保留：** `stage3_ql_A1/`（Q-Learning 基準）、`stage4a_diagnostic_A1/`（R-001 診斷）、
所有研究筆記、尚未備份的訓練模型、最新可靠匯出 ZIP。

**可視為試用副本，先備份後再考慮清理：** `lab_20261207_201526_d79a540d/`（短 Q-Learning）、
`lab_20261207_205015_82e28734/`（短 DQN）、`.model_archive/` 的匯入複本、
`stage3_ql_A1_eval_new/` 的重複評估，以及 `training_exports/` 的多份重複 ZIP。

先檢查容量、確認至少有一份外部備份，再使用遊戲內可復原封存；
**目前不提供任何自動永久刪除指令**。若要真正釋放空間，待下一階段做清理預覽與確認工具。

## 7. GitHub 整理方式（由使用者本機操作）

1. 保持開發分支 `feature/v040-rl`；保留 `main` 在 `v0.3.1`，直到 Stage 5 程式碼、
   存取模型以及遊戲核心都完成驗收。
2. `git status`、`git --no-pager diff --stat` 檢查修改與未追蹤的檔案。
3. 僅 `git add` 指定原始碼、測試、README／TEAM_GUIDE／研究文件，**不要 `git add -A`**。
4. `git --no-pager diff --cached --stat`、`git diff --cached --check` 再確認暫存內容。
5. Commit 到同一開發分支並 `git push origin feature/v040-rl`，不 Tag、不合併 `main`。
6. 確認 `git status` clean 且 `git branch -vv` 追蹤 `origin/feature/v040-rl`。
7. 未來達到正式版本標準才透過 Pull Request 合併；不需刪掉任何舊的穩定版 Tag。

## 8. 下一個小版本建議

先做 **Stage 5.1 Training Reliability**：Checkpoints／Resume、訓練狀態顯示、
多 Seed 批次與資料容量統計，再交給組員正式訓練。之後才展開大量超參數實驗。
