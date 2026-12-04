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

---

## V0.4.0 Stage 3 — Tabular Q-Learning（新增）

**目前工作分支：** `feature/v040-rl`。Stage 1 Commit 為 `173544e`、Stage 2 為 `9f887a5`；本次補丁只新增 Stage 3 的 `rl/` 模組與測試，並更新 README。**不修改 `game.py`、`board.py`、`rl/env.py`、`main.py`、玩家排行榜或現有 `data/`。** 未發布 `v0.4.0` Tag，也不應提前合併 `main`。

### 核心設計

- **狀態**：`rl/state_encoder.py` 把遊戲觀察壓縮為 9 個整數類別（方塊種類、水平位置分組、垂直位置分組、旋轉、空洞、高度總和、最高列、地形起伏、Hold 是否已使用），編碼版本 `tetris-tabular-v1`。這是**資訊有損**的狀態表示；不會包含完整棋盤、後兩個預覽或所有計時器，**不保證滿足完整馬可夫性**，故是研究基準而非高效 Tetris 最佳模型。
- **動作**：沿用 Stage 2 的八種實際操作 `noop/left/right/cw/ccw/down/drop/hold`，每個動作後都推進固定模擬時間，不存在將方塊直接傳送到落點的捷徑。
- **Q-Table**：`rl/q_learning.py` 使用稀疏字典，只有更新過的狀態才佔空間；每個 State 對應八個 Q-value；使用有種子的隨機打破同分動作，避免未學習時永遠選 `noop`。
- **Q 更新**：`Q(s,a) ← Q(s,a) + α·[r + γ·max Q(s',a') − Q(s,a)]`。Top-out 時將下一狀態價值設為 0；`max_steps` 截斷視為外部時限，可 Bootstrap（同個環境規則不變）。Q 更新過程不呼叫 Pygame，不會修改遊戲排行榜。
- **探索**：Training 時使用 Episode 線性衰減的 ε-greedy。預設 α=0.15、γ=0.95、ε 從 1.0 衰減至 0.05（150 Episodes）；探索動作使用八動作均勻抽樣。可在 CLI 修改。
- **驗證**：訓練與評估採不同的方塊 Seed；評估 ε=0、不更新 Q-Table，並以**相同評估 Seeds** 同時跑 Stage 2 的加權 Random Agent 作參考。未訪問過的狀態 Q 全為 0，仍會以獨立固定 Seed 隨機打破同分；所以「ε=0」並不保證所有動作完全確定，卻可重現。
- **模型安全**：模型儲存為有 Schema、Encoder 版本、Action 順序、訓練配置、Q-values 的 **JSON**；不使用 pickle、`.pt` 反序列化、動態執行或外部套件。讀取時驗證格式、有限數值、重複 State 與檔案大小。Stage 3 不支援續訓 Checkpoint；後續 Stage 4 再規劃。

### Windows PowerShell 操作（專案根目錄）

```powershell
# 1. 驗證原有測試與 Stage 3 新測試
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. 先跑小規模訓練，只有終端機摘要，不建立輸出
.\.venv\Scripts\python.exe -m rl.run_q_learning --episodes 20 --eval-episodes 10 --seed 42

# 3. 真正儲存訓練結果，需明確提供 --out，且使用全新資料夾
.\.venv\Scripts\python.exe -m rl.run_q_learning --episodes 200 --eval-episodes 30 --seed 42 --report-every 50 --out training_outputs/stage3_ql_A1

# 4. 載入既有 Q-Table，用未參與訓練的新 Seed 獨立評估
.\.venv\Scripts\python.exe -m rl.run_q_learning --mode eval --model training_outputs/stage3_ql_A1/model.json --eval-episodes 50 --eval-seed 200000 --out training_outputs/stage3_ql_A1_eval_new

# 5. 仍然可執行原本單人遊戲畫面
.\.venv\Scripts\python.exe main.py
```

`--out` **僅允許位於專案的 `training_outputs/` 底下、尚未存在的子資料夾**；沒有 `--out` 時不會輸出模型、CSV 或 JSON。不同設定／Seed 要使用不同輸出資料夾。路徑不能直接使用 `data/` 或專案外的位置。

輸出檔案：

| 檔名 | 說明 |
| --- | --- |
| `model.json` | Q-Table、模型 Schema、State Encoder 版本、Action 順序、超參數與更新次數 |
| `train_episodes.csv` | 每個訓練回合的 Seed、ε、得分、消行數、Reward、步數、狀態數 |
| `eval_episodes.csv` | 已訓練 Agent 在新 Seed 上的無學習測試紀錄 |
| `random_eval_episodes.csv` | 同一批評估 Seed 的加權 Random Agent 成績 |
| `summary.json` | 訓練與兩種評估的平均指標、狀態數、超參數和環境版本 |

以上輸出都位於 `.gitignore` 排除的 `training_outputs/`，不應加入 GitHub，也不應與原本玩家 `data/` 混合。未來提供組員的結果 ZIP 會在後續階段定義，**此階段不會自行打包模型 ZIP**。

### 初步實測：**尚未學會消行**

在隔離的 Python 測試環境中，以 `--episodes 200 --eval-episodes 30 --seed 42` 完成測試：

| 指標 | Q-Learning 獨立測試 | 同 Seed 加權 Random Agent |
| --- | ---: | ---: |
| 平均遊戲分數 | 246.333 | 193.200 |
| 平均消行數 | 0 | 0 |
| 平均 Reward | −13.927 | −10.452 |

這表示程式已執行 Q 更新、可訓練與重載，但**不能據此聲稱策略改善或已學會 Tetris**。兩者的探索分布與策略不同，且遊戲分數可以透過下落操作增加，分數提高不代表消行變好。需要在 Stage 4 分析 State 的資訊損失、獎勵稀疏、訓練規模、多 Seed 的統計變異，並可能調整 Reward；任何 Reward 更動都需提升環境版本並對所有參與比較的演算法一致套用。

### 安全與可重現限制

- Windows Python 3.14.6 上的單元測試需要由使用者執行確認；產出環境測試使用的 Python 版本可能不同。
- 訓練不修改 Git、`data/`、排行榜或外部模型；僅明確指定 `--out` 才建立新資料夾與模型。
- 評估-only 模式會拒絕與所記錄訓練 Seed 範圍重疊的評估 Seed；數值、參數格式與模型版本均經驗證。
- 目前 State 只是研究起點，尚未引入 DQN，也沒有聲稱 200 回合足以收斂。

---

## V0.4.0 Stage 4A — Q-Learning 診斷與學習曲線（新增）

Stage 3 (`daee449`) 驗證了模型可訓練、儲存、重載，但 200 回合後仍未成功消行。**本階段不變更 `game.py`、`board.py`、`rl/env.py`、`rl/q_learning.py`、`rl/state_encoder.py`、`rl/run_q_learning.py` 或任何原始 Reward／訓練規則。** 只加入讀取已儲存模型的診斷模組與測試。

核心：`rl/diagnostics.py`（記錄與統計）、`rl/run_diagnostics.py`（CLI、訓練曲線 CSV/SVG）、`tests/test_rl_diagnostics.py`。報告研究紀錄位於 `docs/research_notes/stage3_q_learning_bottleneck.md`。

### Windows PowerShell 操作

```powershell
# 1. 全部單元測試（原 88 項 + Stage 4A 新測試）
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. 僅顯示診斷摘要（不建立任何檔案，直接使用 Stage 3 儲存的模型和訓練 CSV）
.\.venv\Scripts\python.exe -m rl.run_diagnostics --model training_outputs/stage3_ql_A1/model.json --episodes 10 --seed 300000

# 3. 正式 50 回合診斷（Q-Learning 與 Random 各 50，使用相同起始環境 Seed）
.\.venv\Scripts\python.exe -m rl.run_diagnostics --model training_outputs/stage3_ql_A1/model.json --episodes 50 --seed 300000 --window 25 --out training_outputs/stage4a_diagnostic_A1
```

`--model`、`--train-csv` **只允許讀取專案 `training_outputs/` 下的檔案**；`--out` 僅允許建立該目錄下**尚不存在的新子目錄**，拒絕覆寫。若已使用上述輸出資料夾，請更換新的名稱。未提供 `--out` 時**不建立檔案**，也不修改模型、Q-value 或訓練 RNG。預設會讀取與模型同目錄的 `train_episodes.csv` 來製作學習曲線；可用 `--train-csv` 明確指定 Stage 3 原始訓練 CSV。

輸出內容：

| 檔案 | 用途 |
| --- | --- |
| `diagnostic_episodes.csv` | 逐回合 Score、Lines、Pieces、Steps、單塊操作、Reward 四項分解、無效操作、Holes、Height、未見 State 與 Q-value tie 比率 |
| `action_counts.csv` | Q-Learning / Random 八種動作的使用次數、比例及無效次數 |
| `diagnostics_summary.json` | 兩種策略的比較摘要、Q-value 統計、限制與環境版本 |
| `learning_curve.csv` | 由 Stage 3 訓練紀錄分箱彙總：Score / Lines / Reward / Steps |
| `learning_curve.svg` | 免安裝繪圖套件的 Score、Lines、Reward 三個訓練曲線圖，可用瀏覽器開啟 |

### 重要研究注意事項

- Random Agent **偏好 hard drop**，而 Q-Learning 是貪婪 Q-Table 策略（未知狀態的 Q-values 全 0 並隨機打破同分）；兩者操作次數與方塊量原本就可能差異很大，不能只靠單一指標宣稱優劣。
- Reward 分項是依**原有** `RewardConfig` 公式重新計算與驗證；不增加新獎勵、不在模型內寫入測試結果。
- 學習曲線反映 **Stage 3 訓練期的原始結果**，本次診斷只重播已儲存的代理人，不會更新 Q-Table。
- 同一初始 Seed 不保證兩個不同策略會消耗完全相同數量的方塊；真正的結論需要多 Seed、不同狀態和獎勵版本的後續消融實驗。
- 不要將模型、訓練資料夾或舊版私人 `data/` 加入 Git。Stage 4A 修改只提交新增程式碼、文件與測試。

---

## V0.4.0 Stage 4B — 改變 Action Selection 的控制實驗與加速視覺化

**基礎 Commit：Stage 3 `daee449`；Stage 4A 應先由使用者自行提交。** 本補丁新增 `rl/policy_variants.py`、`rl/run_policy_ablation.py`、`rl/visualizer.py`、`tests/test_policy_ablation.py`，更新 `rl/q_learning.py` 的可選合法動作 TD 更新介面及本 README/研究紀錄。**不修改** `game.py`、`board.py`、`renderer.py`、`main.py`、State Encoder 或 Reward。

### 實驗分組（每個對比只改一個主要因素）

| 組別 | 動作選擇 | 目的 |
| --- | --- | --- |
| B0 | 舊版 Q-Learning，隨機打破最大值並列 | 完全重現 Stage 3 的對照組 |
| B1 | 並列最大 Q-value 時，如有其他選擇則略過 noop | 單獨研究 Noop tie 問題 |
| B2 | 只從預測有效的動作選擇；重新訓練時 TD 目標也僅考慮合法下一動作 | 單獨研究無效動作與 Hold 限制問題 |

**B2 並非 B1+B2**：B2 仍然以原版方式打破零值並列，因此可能仍常選到 noop。B1 不會因為跳過 noop 而擋掉其他無效動作。兩者不可直接視為合併最佳化。狀態仍是同一個資訊有損 `tetris-tabular-v1`。

`replay` 用同一份 Stage 3 `model.json`、同一批新測試 Seed 比較 B0/B1/B2，只測試推論動作策略；`train` 以同樣的參數與訓練 Seed 各自從頭訓練 B0/B1/B2，再統一評估。`evaluate` 讀取某個 Stage 4B 模型的儲存政策與參數，不再更新 Q-Table。三種模式都不會覆寫舊模型；只有提供 `--out` 才建立新資料夾。

### 加速視覺化

新增 `--visualize --speed 8`，**獨立啟動 Pygame 的 AI 看盤視窗**。這個功能不會改動棋盤模擬的 `frame_dt=0.1`、遊戲規則、Reward、Q 更新或 Seed。`--speed` 範圍 0.5～64；在過快倍率時只減少繪製影格，**不跳過任何 AI Action 或訓練更新**。目前是獨立 AI 觀察視窗，尚未整合進 `main.py` 的大廳。

- `Space`：暫停／繼續，僅在顯示的回合生效。
- `+` / `-`：在視窗中把播放倍率加倍／減半。
- `Esc` 或關閉視窗：停止顯示，**餘下工作無視窗繼續進行**；若要停止整個實驗，可在終端機按 Ctrl+C。
- `--watch-episodes 1`：`replay` / `evaluate` 每個組別只顯示前 1 個測試回合，其餘無視窗評估。
- `--watch-every 50`：`train` 模式中每個組別顯示第 1、51、101、151……回合，其他無視窗高速訓練。**設定 `--watch-every 1` 即顯示每個訓練回合**。搭配 `--watch-episodes 1` 還會顯示各組的前 1 個獨立評估回合。
- 不提供 `--visualize` 即完全不會載入 Pygame；Q-Learning 訓練本體仍可在純 Python 執行。

### Windows PowerShell 範例

```powershell
# 1) 所有單元測試
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2) 直接觀看已儲存的 Stage 3 模型（每組前 1 回合 8 倍速）
.\.venv\Scripts\python.exe -m rl.run_policy_ablation --mode replay --model training_outputs/stage3_ql_A1/model.json --episodes 10 --eval-seed 400000 --visualize --speed 8 --watch-episodes 1

# 3) 完整訓練 B0/B1/B2，各 200 回合，每 50 回合顯示一個訓練回合
.\.venv\Scripts\python.exe -m rl.run_policy_ablation --mode train --train-episodes 200 --eval-episodes 30 --seed 42 --eval-seed 400000 --visualize --speed 16 --watch-every 50 --watch-episodes 1 --out training_outputs/stage4b_policy_train_A1

# 4) 如要從頭到尾都看每個訓練回合（先用小規模 20 回合測試）：
.\.venv\Scripts\python.exe -m rl.run_policy_ablation --mode train --train-episodes 20 --eval-episodes 5 --seed 42 --eval-seed 400000 --visualize --speed 16 --watch-every 1 --watch-episodes 0

# 5) 完全無視窗對照，輸出請使用不同的新資料夾
.\.venv\Scripts\python.exe -m rl.run_policy_ablation --mode train --train-episodes 200 --eval-episodes 30 --seed 42 --eval-seed 400000 --out training_outputs/stage4b_policy_train_headless_A1

# 6) 觀看 B2 已訓練模型，在新的 Seed 上測試
.\.venv\Scripts\python.exe -m rl.run_policy_ablation --mode evaluate --model training_outputs/stage4b_policy_train_A1/model_B2.json --eval-episodes 10 --eval-seed 600000 --visualize --speed 4 --watch-episodes 2
```

`train` 輸出 `model_B0.json`、`model_B1.json`、`model_B2.json`、各自的 `train_episodes_*.csv`、共用 `evaluation_episodes.csv`、`action_counts.csv`、`summary.json`。Stage 4B 模型 JSON 內含 `policy_variant`，避免未來誤用 Stage 3 的舊策略評估新模型。`replay` 不建立新的模型檔。

### 訓練舊資料清理提醒（**唯讀建議，不自動刪除**）

目前應保留：

- `training_outputs/stage3_ql_A1/`：**R-001 基準模型**、原始訓練 CSV 與摘要，Stage 4B 重播必須使用。
- `training_outputs/stage4a_diagnostic_A1/`：重要診斷資料、動作分布與學習曲線，作為 10～12 分鐘簡報的候選素材。
- `docs/research_notes/stage3_q_learning_bottleneck.md`：原始數據與研究假說，應隨原始碼版本控制保留。

**未來可評估封存後移出專案**：`training_outputs/stage2_random_seed42/`、`training_outputs/stage3_ql_A1_eval_new/`，只在已將需要的摘要與原始 CSV 備份、確定不再需要重算統計後才整理。Stage 4B 臨時測試目錄也可在正式比較完成後整理。不要自動刪除、不要動 `data/`、不要刪原始 R-001 模型。

唯讀查看哪些目錄比較佔空間：

```powershell
Get-ChildItem .\training_outputs -Directory | ForEach-Object {
    $bytes = (Get-ChildItem $_.FullName -File -Recurse | Measure-Object Length -Sum).Sum
    [pscustomobject]@{ Name=$_.Name; SizeMB=[math]::Round($bytes / 1MB, 2) }
} | Sort-Object SizeMB -Descending | Format-Table -AutoSize
```

請先人工檢查與另行備份，**本版本不提供清除指令**。未來組員輸出的訓練 ZIP 也需先完成驗證，才考慮整理本機副本。
