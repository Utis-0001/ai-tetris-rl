# ADR-002 — 更新 Launcher、移除 DQN Resume

日期：2026-12-07（使用者決策）  
專案：AI Tetris V0.4.0 Stage 5.2  
狀態：已決定；等待 Windows 驗收

## 決策

1. **GitHub 維持現狀**，不改權限、分支架構及發布流程。
2. **更新 `launcher.py`**，讓組員可從同一個入口啟動遊戲，並在明確同意後安裝選用的 DQN 依賴；不得強制安裝 PyTorch、不得更動系統安全設定。
3. **移除 DQN 的 Resume 和 Checkpoint**：刪除介面按鈕、設定參數、訓練恢復流程和定期存檔；訓練由新回合開始，停止或崩潰就不能從中途繼續。
4. **保留模型封存／還原**（Delete Model / Archived Models → Restore）。這與「恢復未完成訓練」是不同功能，仍然需要。
5. **保留舊模型相容性**：舊版 DQN ZIP 中的 `dqn_checkpoint_every` 欄位可以被驗證後忽略；既有模型仍可匯入／重播。

## 原因與取捨

Training Lab 主要交給兩位組員在視窗中設定、訓練與匯出成果。專題負責人判斷不中斷續訓的操作足夠，優先降低介面與維護複雜度。取消 Resume 意味著長回合的中斷風險增加；組員應先短回合驗證參數與硬體，再開始正式實驗。

## 對資料與程式的影響

- 新的完整結果 ZIP 不包含任何 Checkpoint 或 Optimizer 訓練快照。
- 舊的 `.pending_lab_*` 與 `.checkpoints/` 不由程式自動刪除；須先檢查、備份，再由使用者手動清理。
- `data/`、舊 Q-Learning 與 DQN 研究結果不受影響。
- 新的 `launcher.py` 支援 `--check`（唯讀環境檢查）及 `--install-dqn`（明確同意後安裝）。
- 下一次提交以開發分支為主，**不修改 `main` 或 GitHub 設定**。

## 後續驗收

- Windows Python 3.14：全部單元測試與正常啟動遊戲
- 新建 Q-Learning／DQN 模型、匯出、匯入、重播與模型封存復原
- 確認 Training Lab 沒有 Resume／Checkpoint 按鈕或設定
- 使用 Stage 5.1 舊 DQN 模型 ZIP，驗證匯入與重播仍可用
