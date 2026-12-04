# AI Tetris V0.4.0 Stage 1 — English-only 遊戲介面

本階段以 **V0.3.1** 為基礎，將遊戲介面改為 **僅英文顯示**，移除語言切換與中文翻譯；保留單人、雙人本機對戰、排行榜、獨立按鍵設定與既有遊戲規則。**尚未加入強化學習訓練、聯網功能或 EXE。**

## 1. 在 Windows 執行

1. 本階段修改應用在獨立 Git 分支 `feature/v040-rl`，不要覆寫既有 `main` 穩定版本。
2. 用 VS Code 開啟解壓後的資料夾，選擇安裝了 `pygame-ce` 的 Python 環境。
3. 尚未安裝的話：`python -m pip install -r requirements.txt`（需網路下載套件）。
4. 執行 `python main.py`，或依之前的方式直接執行 `main.py`。
5. 大廳保留 **Data management**，可查看存檔容量、自動快照數量、手動匯出 ZIP；其他模式均使用英文顯示。

## 2. 新增資料安全功能

| 功能 | 運作方式 |
| --- | --- |
| 安全寫入 | 先將新 JSON 寫入同資料夾暫存檔，寫入完成才進行原子替換，避免儲存中斷時留下半份檔案 |
| 覆寫前快照 | 原有 JSON 發生變動時，先保存舊版本到 `data/backups/`；同一存檔五分鐘內不重複產生大量快照 |
| 手動匯出 | 透過資料管理頁 **匯出存檔 ZIP**，將現有 `leaderboard.json`、`settings.json`，以及若存在的舊版 `language.json` 打包到 `data/exports/` |
| 完整性核對 | 每個匯出 ZIP 附 `manifest.json` 和 SHA-256，支援指令驗證內容與格式 |
| 資料容量檢查 | 顯示資料總量、檔案數、快照數、匯出數；異常容量、損壞存檔會產生警示 |
| 冗餘資料預覽 | 可列出舊備份與舊匯出作為**人工整理參考**，程式**不會自動刪除**資料 |
| 大小限制 | 避免將大型實驗資料錯誤寫進遊戲 JSON：設定 64 KiB、舊版語言檔 4 KiB、排行榜 2 MiB |

> **重要：** `data/backups/` 和 `data/exports/` 都仍位於同一台電腦上。若硬碟損壞，這些資料也可能一起遺失。請把重要匯出 ZIP 另外複製到其他硬碟或可信任的儲存空間。

> **備份節流：** 五分鐘內多次修改同一檔案，不會每次都產生一份備份。這避免檔案爆增，但代表不是每次修改都保有獨立歷史。重要操作前，請手動匯出 ZIP。

## 3. 資料管理指令（PowerShell）

在 `ai_tetris_v030` 資料夾中開啟終端機：

```powershell
# 唯讀：查看資料容量、檔案數、錯誤與警示
python data_manager.py audit

# 建立 ZIP 備份（不改動使用中的排行榜或設定）
python data_manager.py export

# 唯讀：檢查備份 ZIP 的雜湊值與 JSON 格式
python data_manager.py verify "data\exports\<備份檔名>.zip"

# 唯讀：列出可考慮整理的舊快照／舊匯出（不執行刪除）
python data_manager.py preview-cleanup
```

預設只有 **audit / export / verify / preview-cleanup**，**沒有自動刪除或批次覆寫**命令。

若你日後要還原舊資料：

1. **關閉遊戲**，先把目前的整個 `data/` 資料夾複製到另一個位置，以免覆蓋較新的排行榜。
2. 執行 `python data_manager.py verify "你的備份.zip"`；只有顯示 `Integrity OK` 才繼續。
3. 把備份 ZIP 解壓到**獨立暫存資料夾**，不要直接解壓到遊戲目錄。
4. 比較新舊 `leaderboard.json`；需要復原時，才手動將 ZIP 的 `files/leaderboard.json` 複製至 `data/leaderboard.json`。按鍵設定亦同；舊版語言檔已不影響介面。**這是替換而非合併**，因此請先決定保留哪一份。

## 4. 本版如何保留你的遊玩資料

- 本次完整發行包延續 V0.2.3 所收錄的**玩家 `123`、12,886 分、35 行、113 方塊、230 秒**排行榜紀錄。
- `backup_previous_settings/settings_v021_user_backup.json` 仍保留你之前的雙人自訂鍵位備份，但遊戲不會自動覆蓋當前鍵位。
- 如果你在其他電腦玩出了更新的排行榜，**不要拿本 ZIP 的 `data/leaderboard.json` 覆蓋它**。先把兩份資料各自備份，再決定要保留或合併哪一份（目前不提供自動合併）。
- 舊版自訂按鍵仍會讀取；舊版語言設定不再使用，但檔案原封不動保留；全新安裝會使用本版單人預設鍵，以及延續 V0.2.3 的雙人預設鍵。
- Git 將 `data/` 排除，因此 **Git Commit 並不會備份玩家資料**。這是刻意分離原始碼與個人存檔。

## 5. 單人與雙人按鍵分開設定（新增）

進入 **Settings** 後，直接選擇「**單人按鍵 / Single-player keys**」或「**雙人按鍵 / Two-player keys**」。

- **單人模式**：七個動作獨立設定，預設左右方向鍵、上方向鍵順轉、Z 逆轉、下方向鍵下降、Space 落下、C 保留。
- **雙人模式**：保留玩家 1 和玩家 2 的兩組按鍵配置，且雙人模式內不得重複佔用同一按鍵。
- **兩種模式之間可以重複用鍵**：例如單人和雙人玩家 1 都可使用「←」，不會互相衝突，因為遊戲不會同時進行單人和雙人模式。
- 「**重設此模式 / Reset this mode**」只會重設目前選取的單人或雙人按鍵，另一種模式不受影響。
- 按鍵儲存在 `data/settings.json`，採 `version: 2`、`single`、`multi.p1`、`multi.p2` 結構。舊版的 `{p1,p2}` 存檔會**只在記憶體中轉換**；舊版玩家 1 的配置也會成為單人模式的初始設定，避免遊玩習慣突然改變。只有使用者實際修改或重設按鍵時，才會儲存新格式，並先保留舊版快照。

**提醒：** 一台電腦的單人按鍵是 `single`，雙人時玩家 1 使用 `multi.p1`；改單人不會動到雙人的玩家 1。舊格式過渡期間這兩者初始可能相同，後續可分別調整。

### 單人模式預設

| 動作 | 預設鍵 |
| --- | --- |
| 左右移動 | ← / → |
| 順轉 / 逆轉 | ↑ / Z |
| 加速下降 / 瞬間落下 | ↓ / Space |
| 保留方塊 | C |

## 6. 雙人預設鍵位（延續 V0.2.3）

| 動作 | 玩家 1（右） | 玩家 2（左） |
| --- | --- | --- |
| 左移 / 右移 | ← / → | A / D |
| 順時針 / 逆時針旋轉 | 數字鍵盤 4 / 5 | W / Q |
| 加速下降 / 瞬間落下 | 數字鍵盤 1 / 2 | S / F |
| 保留方塊 | 數字鍵盤 3 | E |

玩家 1 的數字鍵盤需要開啟 Num Lock。無數字鍵盤的筆電仍可在設定頁自行改鍵；實際多鍵同按限制取決於鍵盤硬體。

## 7. 測試與限制

執行：

```powershell
python -m unittest discover -s tests -v
```

本版新增 `tests/test_data_management.py` 與 `tests/test_controls_separation.py`。前者涵蓋備份、節流、模擬中斷寫入、ZIP 匯出與 SHA-256 驗證、損壞存檔、容量稽核、無刪除預覽及大小限制；後者檢查單人／雙人設定獨立、舊格式過渡、備份相容與鍵位衝突。

**遊戲核心沒有修改：** `game.py`、`board.py`、`pieces.py`、`battle.py`、`controller.py`、`renderer.py` 與 V0.2.3 相同。資料保存及介面相關修改在 `storage.py`、`data_manager.py`、`main.py`、`i18n.py`。環境沒有 `pygame-ce`，故程式單元測試不等於 Windows 上的實際圖形畫面及多人鍵盤測試，需要你再試玩一次。

## 8. 後續資料管理規劃（尚未實作）

在正式強化學習前，會擴展至 `experiments/` 的 CSV/JSON 紀錄、模型 Checkpoint、重要版本保留、模型訓練與測試的 Seed/超參數追蹤，以及詳細紀錄抽樣與封存。**V0.3.0 目前只處理一般遊戲的資料安全。**

## V0.4.0 Stage 1 遷移與安全注意事項

- 遊戲完全使用英文，並不再呼叫 `Store.language()`／`Store.save_language()`。
- 舊的 `data/language.json` 及其備份**不會被自動刪除、覆寫或修改**；資料管理可繼續驗證和匯出此舊版檔案，以維持過去備份的相容性。
- 玩家名稱可以包含 Unicode 字元（包含中文），不代表介面仍有中文模式；名稱字型仍會嘗試使用本機 CJK 字型。
- 本階段只移除語言切換，尚未實作 RL 模型及訓練功能。
- 為避免將私人資料或虛擬環境加入 Git，僅複製本次更新的原始碼檔案，不要把打包的 `.git/`、`.venv/`、`data/` 覆蓋到專案。

---

## V0.4.0 Stage 2 — Headless RL Environment & Random Agent（新增）

Stage 1 的英文單一介面已通過 56 項本機測試。Stage 2 在 **`rl/` 內新增獨立環境**；`game.py`、`board.py`、`main.py` 和其他原有遊戲規則均不需修改。**這個階段還沒有 Q-Table、DQN、模型訓練或模型 ZIP。**

### 訓練環境 API

```python
from rl.env import TetrisEnv

env = TetrisEnv(seed=42, frame_dt=0.1, max_steps=3000)
obs, info = env.reset(seed=42)
finished = False
while not finished:
    obs, reward, terminated, truncated, info = env.step("drop")
    finished = terminated or truncated
```

- `reset(seed) -> (observation, info)`：每次重設遊戲；使用相同 Seed 可重現方塊序列。若省略 Seed，則重用前次 Seed（初始未設 Seed 時不保證重現）。
- `step(action) -> (observation, reward, terminated, truncated, info)`：一個離散 Action 推進 `frame_dt` 秒的模擬時間（預設 0.1s），沒有即時等待。
- `terminated`：棋盤 Top-out；`truncated`：達到 `max_steps` 的防呆上限；兩者都需要先 `reset()` 才能繼續呼叫 `step()`。
- `observation()`：提供遊戲棋盤的深度拷貝、目前方塊與位置／旋轉、後兩個預覽、Hold、分數／行數及棋盤特徵。**不包含畫面，也不需要 Pygame。**
- `info`：每一步是否有效、清除行數、鎖定方塊數、遊戲分數差異、累計步數等。**遊戲分數與訓練 Reward 分開保存。**

動作固定為：`noop`, `left`, `right`, `cw`, `ccw`, `down`, `drop`, `hold`。AI 透過現有 `Game.act()` 控制方塊，**不允許傳送落點或跳過既有碰撞規則**。每一步都推進重力／鎖定時間；不合法操作會被扣分。原本遊戲的「純隨機、允許重複」方塊生成邏輯保留。

### Stage 2 的暫定 Reward

| 事件 | 額外獎勵 |
| --- | ---: |
| 每一步 | −0.01 |
| 無效動作 | −0.05 |
| 清 1 / 2 / 3 / 4 行 | +10 / +30 / +50 / +80 |
| 遊戲結束（Top-out） | −10 |

以上為**初始環境測試用基準獎勵**，不是經過調參的最佳策略。Reward 與 `Game.score` 完全不同。Q-Learning 階段會評估稀疏獎勵問題、是否需要安全的特徵獎勵、以及怎麼避免無限移動或無效操作。

### 無視窗 Random Agent 測試

在專案根目錄 PowerShell（使用已啟用的 `.venv`）：

```powershell
# 先跑 10 回合，只顯示摘要，不輸出任何檔案
.\.venv\Scripts\python.exe -m rl.run_random --episodes 10 --seed 42

# 保存 CSV/JSON：僅在明確指定 --out 時建立；不會覆寫同名輸出
.\.venv\Scripts\python.exe -m rl.run_random --episodes 100 --seed 42 --out training_outputs/stage2_random_seed42

# 原有單元測試 + 新增環境測試
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`--out` 會輸出：

- `episodes.csv`：每回合 Seed、分數、消行數、方塊數、步數、總 Reward、結束原因。
- `summary.json`：環境版本、演算法、Seed、平均得分、平均消行數及完成回合數。

**安全說明**：預設只列印摘要，不建立輸出；`training_outputs/` 已列入 `.gitignore`。若已存在同名報表，匯出會拒絕覆寫，請改用另一個輸出資料夾。請勿使用 `git add -A` 意外提交訓練成果。

### 已知限制與下一階段

1. Random Agent 只用來檢查環境是否可執行、可重現，沒有任何學習能力。得分與清行數低是正常的。
2. 本階段 Observation 是**原始狀態**，尚未進行 Q-Table 的有限狀態離散化；下一階段需定義並評估離散特徵，避免 Q-Table 狀態爆炸。
3. 固定 `frame_dt` 是模擬時間步，並非人體操作速度；之後 Q-Learning 和 DQN 應共用這個環境及一致的評估 Seeds，才有意義。
4. 本階段只處理**單人 AI**，不介入雙人模式及排行榜。
5. 每個完成的學習模型應記錄所使用的程式 Commit、環境與 Reward 版本，之後才製作組員訓練 ZIP。
