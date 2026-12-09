# AI Tetris V0.4.0 — Stage 5.7（待本機驗收）

> **目前狀態：** 原版單人／雙人遊戲、Q-Learning、DQN、遊戲內 AI Training Lab、
> 模型匯入／匯出／重播，以及可復原的模型封存。仍在 `feature/v040-rl` 開發分支，
> Stage 5.7 為候選更新，尚未推送；既有 Stage 5.6.2 已合併 main（使用者提供的 Git 紀錄 a3713f4）。

## Stage 5.7 — RL environment and learning improvements

新建模型固定使用 R1 (`bounded-placement-quality-v3`)；不增加 Reward 設定介面。
- 每步 -0.002、無效動作 -0.05、消行 +10/30/50/80、Top-out 0。
- 鎖定後按空洞數、最大高度、凹凸度的淨變化計算放置品質，限制於 0～1.5。
- Q-Learning v3：12 欄位（舊 9 欄位加 X offset、valley band、lock phase）；新 GUI 模型預選 B2，仍可選 B0/B1/Compare。
- DQN v2：449 維輸入（舊 436、5 個時間/關卡資訊、8 個合法動作指標），探索、greedy、TD target 與 replay 共用合法動作遮罩。
- 舊 Training Lab 模型維持原 encoder、Reward、randomizer 和 DQN 遮罩行為；Continue Training 不會將舊模型自動轉成新模型。
- Q-Table 安全上限仍為 100,000 個已儲存 State；新版組合空間較大，長訓練可能觸及上限。建議先小量測試。

詳見 [Stage 5.7 決策紀錄](docs/decisions/2026-12-09_rl_stage57.md)。以下 Stage 1–5.6.2 段落保留歷史規格，不是新版預設值。

**Stage 5.4 — History-weighted piece randomizer:** The default generator uses seeded,
weighted sampling with replacement. It softly reduces immediate repeats and
short repeating patterns, without enforcing seven-bag distribution or banning
any shape. Previous Training Lab models use their original `uniform-v1`
generator on replay; new runs record `history-weighted-v2` in `runtime` metadata.
This changes the piece distribution, so Stage 5.4 results should be compared
against new baselines under the same randomizer, not directly against historical
Stage 3–5.3 results. See [ADR-006](docs/decisions/2026-12-08_piece_randomizer.md).

**Stage 5.3 修正版：** Q-Learning 的 State Encoder 使用 `tetris-tabular-v2`，X 以每兩欄、Y 以每四列平均切成五組；舊 `v1` 模型仍按照舊分組重播。**Training episodes 上限由 10,000 提高到 100,000（Q-Learning 與 DQN）；原先誤加入的 `Total training steps` 整次動作步數上限已移除**。每回合仍維持最多 3,000 步。B0/B1/B2 Compare 每種策略各自訓練指定 Episodes。Launcher 保留 `--setup-only`、`--verify` 及初次安裝引導。詳見 [ADR-003](docs/decisions/2026-12-08_equal_xy_bands.md)、[ADR-004](docs/decisions/2026-12-08_training_budget_launcher.md)（歷史紀錄）及 [ADR-005](docs/decisions/2026-12-08_episode_cap_correction.md)。

**第一次使用／要交給組員：** 先看 [TEAM_GUIDE.md](TEAM_GUIDE.md)，
不需要 GitHub 權限，也不需要編輯 Python 程式。
**版本檢查與待改善事項：** 見 [Stage 5 專案盤點](docs/review/stage5_project_review_20261207.md)。
目前依專題需求**不提供 Checkpoint／Resume**；正式大量訓練前仍建議補上多 Seed 批次功能，並先測試完整訓練與匯出流程。

以下 Stage 1～5 記錄是歷史開發文件，舊階段的「尚未加入 DQN」等描述
僅代表當時版本，**不代表目前的 Stage 5 功能狀態**。

---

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

### Stage 2 的暫定 Reward（歷史版本；目前使用 Stage 5.5 的新獎勵）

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


---

## V0.4.0 Stage 4C (revised) — In-game Model Training Lab

**This revision supersedes the earlier Stage 4C PATCH.** Start from the Stage 4B
commit (`c9ccd95`) and apply **only the revised Stage 4C PATCH**. If you have
already applied the earlier 4C files locally but have not committed them,
copying the corresponding revised files over them is fine. Do not touch
`data/`, `.git/`, `.venv/`, or existing `training_outputs/` results.

The **Training Lab stays inside the original 1000x720 Pygame game window**.
From the lobby choose `AI Training Lab`:

1. **My Models**: On a first install, the list is empty. It does **not** import
   previous Stage 3 experiment models or invent a default trained model. A
   completed and verified Lab run is shown here after a successful training.
2. **+ New Model**: Provide a human-readable model name (up to 40
   characters) and select **Q-Learning** or **DQN**. This initially creates
   a *configuration draft only*, not a trained model or file.
3. **Q-Learning Parameters**: Adjust training/evaluation episodes, alpha,
   gamma, epsilon start/end/decay, train/eval seeds, display speed, and preview
   frequency. By default the normal B0 implementation is used *internally*;
   **B0/B1/B2/Compare** belong only in **Advanced Q-Learning Strategy** and
   are **not separate algorithms or the top-level model selection**.
4. **Start Training**: A nonblocking, Pygame-free child trains a new model
   and emits real board frames and per-episode progress. In-game preview
   speed (0.5x–64x) affects display timing only, not game physics, rewards,
   or Q-values. Closing the game terminates only its worker.
5. **Results / My Models**: After successful completion, the newly created
   run appears in My Models with the name chosen above. The same game window
   can replay the saved model without modifying Q-values. Results include
   model JSON, training/evaluation CSVs, summary, SHA-256 manifest, and
   a return-to-teammate ZIP in a uniquely named `training_outputs/lab_*/`
   folder. Results are *not* published from a cancelled run.

**DQN is selectable but not trainable yet.** Its selection opens a clear
"not implemented" notice; there are deliberately no pretend DQN training
parameters or generated DQN files. Its architecture/hyperparameters will
be added after the neural-network training backend is implemented. This
version supports one or more independently created Q-Learning jobs; the
saved model list displays the six newest valid completed Lab runs.

**Model name versus algorithm versus experimental variant:**

- Model name: editable label, e.g. `A1 Trial`, recorded in the saved
  model JSON and ZIP summary. It is never used as a filesystem path.
- Algorithm: `q_learning` currently; `dqn` is a future backend.
- Experimental policy: advanced `B0`, `B1`, `B2`, `ALL` within Q-Learning.

This version does not include checkpoint resume or training pause. Stop is
confirmed with a second click; interruption may leave a hidden
`.pending_lab_*/` staging directory. **Do not delete such data without first
inspecting and backing it up.** Existing players' saves and old model results
are never overwritten. The game neither needs network access nor GitHub
credentials to train. Training results are excluded by `.gitignore` from
GitHub push, so back up important model ZIP files independently.

Windows verification:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe main.py
```

In the game use `AI Training Lab` → `+ New Model` → name the model `Q01`
→ choose `Q-Learning` → `Next: Parameters` → train for 5 episodes and
3 evaluation episodes with preview enabled. Confirm progress, results,
model ZIP, and the newly named entry in `My Models`. Then return to New Model
and choose DQN; verify it shows the not-yet-implemented warning and cannot
start training. The planned GUI and Q-Learning backend are independently
tested, but **actual Pygame/Windows interaction must be tested on the user's
computer**, because Pygame was unavailable in the build environment.

**Old training data:** preserve `stage3_ql_A1/` and `stage4a_diagnostic_A1/`
as research baselines.  Older throwaway output (e.g. `stage2_random_seed42/`,
`stage3_ql_A1_eval_new/`) may be archived and removed *manually only after*
verifying a separate backup.  GitHub source pushes do not back up ignored
`training_outputs/`.

---

## V0.4.0 Stage 4D — In-game model import / export / management

**Prerequisite:** Stage 4C **ModelFirst** (the revised model-first version). If
Stage 4C is already installed on the `feature/v040-rl` development branch,
apply this **Stage 4D PATCH only**. Do not replace the entire project and do
not touch `data/`, `.venv/`, `.git/`, or the old training outputs.

In the same original Pygame `AI Training Lab` screen:

- **My Models:** Shows up to 6 saved models per page with Prev / Next controls
  (up to 1000 run entries); no model is inserted by default.
- **Open → Export ZIP:** The completed model's **existing, validated** results
  ZIP is copied into `training_exports/` under a unique filename. Existing
  copies and original training results are not overwritten. Use **Open Export
  Folder** to find the new ZIP in Windows Explorer.
- **Import ZIP:** The in-game import screen lists ZIPs copied into
  `training_imports/`. Click the corresponding Import button. Alternatively,
  click **Browse ZIP** to choose the teammate's file with the Windows system
  file picker; if that picker is unavailable, use **Open Import Folder** to
  paste the file into the inbox. After successful import the model opens in
  the same game window and supports read-only replay.
- **Model details:** On the existing Results page, review training episodes,
  seed, alpha/gamma, score, lines and reward. Results are not re-trained by an
  import or an export. `B0` / `B1` / `B2` remain advanced *Q-Learning policy*
  options, not model types. DQN remains unavailable until Stage 5.
- **Safe exchange:** Only the **original ZIP automatically generated by the
  Lab** is accepted (not a ZIP of the whole folder with another ZIP inside).
  Each file is checked against the SHA-256 manifest and schema, with bounded
  file count / sizes and safe filenames. Model JSON is validated by the
  bounded Q-Learning loader; arbitrary Python objects are never unpickled.
  Imported ZIPs and original model folders are **never overwritten**. Each
  import gets a new `training_outputs/lab_import_*/` directory, plus a receipt.
  Unsupported/tampered archives display an error instead of loading.
- **Separation of data:** `training_imports/` and `training_exports/` are
  ignored by Git, just like `training_outputs/`. `data/` is unrelated player
  leaderboard/settings data and must not be deleted.

### Windows verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe main.py
```

Test **AI Training Lab → My Models → q01 → Open → Export ZIP** and open the
`training_exports/` folder. Then return to **My Models → Import ZIP**, browse
for the ZIP just exported, and confirm `q01` is imported as an *additional*
model. Press **Replay Model** and verify the game board updates without
retraining. Finally ensure the original `q01`, Stage 3, Stage 4A and player
`data/` files still exist. Do not commit or push until GUI validation on
Windows passes; unit tests run in a separate Python environment without
Pygame.

### Training data retention reminder

Keep `stage3_ql_A1/` and `stage4a_diagnostic_A1/` as research baselines.
Preserve the first successful `q01` export as a **transfer/import smoke-test**
for now; later its 5 training episodes are insufficient as a research model,
so it can be archived and removed manually **only after** the import/export
workflow and external backup have been verified. Stage 2/3 repeat test output
can also be reviewed for later cleanup. **No data is automatically deleted.**

---

## V0.4.0 Stage 5 — DQN + in-game safe model removal

This patch requires **Stage 4D** (Model-first Training Lab and model ZIP import/export).
It does not modify `game.py`, `board.py`, `data/`, existing model ZIPs or the main
single-player and two-player rules. Work only on `feature/v040-rl`; do not merge
into `main` or make a `v0.4.0` tag until Windows tests pass.

### Optional PyTorch install (Windows Python 3.14)

Q-Learning continues to work **without** PyTorch. For DQN, install PyTorch
in the **same** `.venv` used to run the game:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dqn.txt
.\.venv\Scripts\python.exe -c "import torch; print('torch',torch.__version__,'CUDA',torch.cuda.is_available())"
```

The above uses pip's compatible wheel selection and is suitable for an initial
CPU-based test. For NVIDIA GPU training, choose the Windows/Pip/CUDA build on
https://pytorch.org/get-started/locally/ that matches the current driver/GPU,
then run the shown installer in this same `.venv`. A CUDA-capable GPU is optional;
if CUDA is not available, choose `CPU` or `AUTO` in the Training Lab. Large
DQN experiments can consume substantially more CPU/GPU time and memory than
Q-Learning. **Do not download random model checkpoints from untrusted sources.**

### Inside the original Pygame window

1. `python main.py` → **AI Training Lab** → **+ New Model**.
2. Enter a name such as `D01`, select **DQN (Deep Q-Network)** → Parameters.
3. First test: **Training episodes = 3**, **Test episodes = 2**, **Device = CPU**
   (in Advanced DQN) and use normal defaults for the other parameters.
4. **Start Training**. The real training process runs in a child process;
   sampled real boards, loss, epsilon and training progress appear in the
   **same game window**. Preview speed is not the simulation `frame_dt`.
5. The completed run appears in **My Models**; you can **Replay Model**,
   **Export ZIP** or **Import ZIP**. The DQN archive contains a tensor-only
   PyTorch `state_dict` (`model_DQN.pt`), not executable Python code.
6. The **Advanced DQN** page exposes Replay Buffer Size, Warmup Steps,
   Target Update Frequency, Train Frequency, Hidden Units, and CPU/CUDA/AUTO.

**DQN baseline details:** two-layer MLP with 436 features (occupied board,
active piece, piece/hold/next encoding and numeric features), 8 action outputs,
experience replay, target network, Adam, Huber TD loss and gradient clipping.
The environment actions, reward scheme, evaluation protocol and fixed
`frame_dt=0.1` are unchanged from Q-Learning. The Q-Learning state encoder is
lossy and different; algorithm comparisons must acknowledge this. This is
**standard DQN**, not Double DQN or Prioritized Replay. Truncated episodes
allow target bootstrapping; genuine top-out stops target bootstrapping.

This Stage 5 is infrastructure, **not a claim that DQN can already clear lines**.
The first test should only establish successful training, saving, importing,
replaying and data collection. Multi-seed learning results are for teammates
once the Windows integration is accepted.

### Delete Model (reversible)

Open **My Models → select model → Delete Model**. A **second confirmation page**
shows which saved model is selected. Clicking **CONFIRM ARCHIVE** moves that
completed experiment folder to `training_outputs/.model_archive/`.
The model disappears from My Models, but all its weights, CSV, original ZIP and
metadata remain in that archive. **Archived Models → Restore** brings it back
under a unique new run identifier. Training in progress cannot be removed.

**Important:** This is a recoverable **soft delete**; it **does not save disk
space**. It does not touch `data/`, your Stage 3 `stage3_ql_A1`, Stage 4A
`stage4a_diagnostic_A1`, imported source ZIPs in `training_imports/`, or
separately exported ZIPs in `training_exports/`. It also does not auto-delete
anything or remove old records. After you back up research evidence externally,
we can separately design an explicit permanent cleanup tool with a preview and
confirmation. Do not manually delete the current `data/` directory.

### Windows acceptance checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe main.py
```

Please test: (1) create/short-train a DQN, (2) export, import and replay its ZIP,
(3) delete a **test** model, (4) verify it is absent from My Models, (5)
restore it from Archived Models, and (6) verify that existing Q-Learning model
`q01` and regular single/two-player modes still work. All model output remains
in ignored `training_outputs/`; GitHub code pushes do **not** back up those
models. Review the Git diff before any commit; do not push or tag prematurely.

### Training data retention reminder

Keep `stage3_ql_A1/` and `stage4a_diagnostic_A1/` as research evidence. The
5-episode `q01` and newly created `D01` are smoke tests: after verifying
separate external backups and the new import/export workflow, redundant test
ZIP copies may be archived and considered for future cleanup. **Nothing is
permanently deleted by this release.**

## V0.4.0 Stage 5.1 — Architecture and Training Reliability

This release is an **incremental patch over the validated Stage 5 Maintenance version**.
It does not change Tetris mechanics, the 8-action space, RewardConfig, or the
existing Q-Learning/DQN model exchange schema.

### Changes

- **Compact DQN replay:** each board observation is stored as an incremental
  NumPy `float32` vector, instead of hundreds of Python float objects.
  For a 436-feature state this uses 1,744 bytes of numeric array payload
  per state (excluding small Python/NumPy container overhead).
- **Note:** Stage 5.1 briefly introduced checkpoint/resume; this was intentionally removed in Stage 5.2 based on the project owner's decision.
- **Presentation separation:** `training_lab_ui.py` handles navigation and
  model actions; `training_lab_views.py` renders the screens. The original
  Pygame window and layout are retained.
- **Shared publication:** Q-Learning and DQN now use `rl/lab_artifacts.py`
  for the SHA-256 manifest and the exchange ZIP, retaining schema
  `ai-tetris-lab-results-v1`.
- **Experiment metadata:** model summaries now record Python, optional
  torch/NumPy versions, encoder ID, reward configuration and action space.

### Stage 5.2: launcher refresh and simplified training

- **Resume and periodic checkpoints are disabled and removed.** New DQN runs
  always begin at episode 1. A cancelled/crashed run is incomplete and is not
  listed as a finished model. Its `.pending_lab_*` folder is not automatically
  deleted; review it manually after backing up important data.
- **No change** to the DQN learning algorithm, Q-Learning, Reward, game rules,
  model export format or the archived-model Restore feature.
- **Legacy compatibility:** DQN models produced by Stage 5.1 can still be
  imported and replayed; the old `dqn_checkpoint_every` metadata is ignored
  after validation. This does not allow resuming old training runs.
- **Launcher:** `python launcher.py` checks/installs the base Pygame dependency
  with permission and opens the game. `python launcher.py --install-dqn`
  optionally installs PyTorch and NumPy for DQN with confirmation.
  `python launcher.py --check` is read-only and checks environment readiness.
- **Record:** `docs/decisions/2026-12-07_launcher_and_no_resume.md` documents
  the user decision and how this affects teammates and old training data.
- **Old models:** Retain `stage3_ql_A1/` and `stage4a_diagnostic_A1/` as
  research baselines. Old Stage 5.1 checkpoint directories are not imported
  or removed by this update.

### Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe launcher.py --check
.\.venv\Scripts\python.exe main.py
```

## Stage 5.5 — Reward shaping (experimental)

New Q-Learning and DQN Training Lab runs share the following reward settings:

- Each action: `-0.01`; an invalid action adds `-0.05`.
- Clear 1/2/3/4 lines: `+10/+30/+50/+80`.
- Top-out: `-10`.
- **Each actually locked piece: `+0.5`**, whether by hard drop or automatic lock.
- **Each net newly created hole: `-0.2`**; `new_holes=max(0, holes_after-holes_before)` per step. Existing holes are NOT repeatedly penalized and removing a hole gives no bonus.

The game score is unchanged. `runtime.reward_version` in new `summary.json` is `lock-and-new-holes-v2`. Replaying earlier models without that tag uses the original `line-clear-only-v1` reward. Old experimental CSVs and saved model files are not rewritten. Reward totals across versions are not directly comparable: use held-out clear-line metrics, score and holes. See `docs/decisions/2026-12-08_reward_lock_and_holes.md`.


## Stage 5.6 — In-game Training Analytics (read-only)

After a run completes (or after opening an imported/saved model):

`AI Training Lab → My Models → Open → Analytics`

- **Learning Curves**: select the training/evaluation phase, B0/B1/B2/DQN model,
  and episode metric (reward, score, lines, epsilon, steps; DQN mean loss;
  Q-Learning unique states). Curves are rendered directly in Pygame, with
  **no Matplotlib or extra runtime dependency**. For runs longer than 320
  episodes, plotted points are bucket means; original CSV values stay intact.
- **Actions**: evaluation-only relative usage of the 8 actions, plus invalid
  counts. Counts are not mislabeled as training action frequencies.
- **Q-Table**: for Q-Learning only, read saved `model_B0/B1/B2.json` and display
  encoder version, number of saved states, Q updates, Q-value distribution,
  State rows, best actions and all eight Q-values of the selected row. Filter
  by piece, switch sort order, and page through rows. **DQN has no Q-Table.**
  Optional `Export Q-Table CSV` makes a fresh file in `training_exports/`.
- **Run Details**: existing immutable run metadata, training parameters and
  held-out evaluation summary. During training a compact recent Reward trend
  is rendered from received progress events; it does not change training.

Analytics loads completed artifact data on demand with file-size limits,
path/symlink checks, finite numeric validation, and a GUI cache. It does not
alter learning, the reward configuration, model weights, existing run folders,
or the `ai-tetris-lab-results-v1` ZIP schema. No training/model results are
written to GitHub. Do not compare raw Reward totals between different Reward
versions. See `docs/decisions/2026-12-08_training_analytics.md`.

## Stage 5.6.2 — Q-Table heatmap and additional training

`My Models → Open → Analytics → Q-Table` shows a **5-row × 3-action** heatmap
(movement/rotation/placement action-group switch) inspired by a traditional
state-by-action Q-Table. Each matrix fixes every State feature except the
horizontal X Band. Saved numerical Q-values appear in color-coded cells;
unsaved states are marked **not saved**. This is a non-destructive view.

`My Models → Open → Continue Training` is available for a completed run.
Choose a policy if the Q-Learning run contains multiple policies, adjust
**additional episodes** and other training parameters, and start. The
completed parent model stays intact; a newly named run and ZIP are created.

- Q-Learning starts with the saved Q-Table and adds further Q-updates.
- DQN starts with the saved network **weights only**. Optimizer momentum,
  replay data and training RNG are initialized anew. This is **not** full
  checkpoint/Resume of a crashed training job.
- `summary.json.continuation` records the parent run, parent SHA-256 and
  cumulative episode count. Each new CSV contains only that added session,
  with cumulative episode numbers. Existing ZIP import format is unchanged.
- The parent's State Encoder, Reward and piece randomizer rules are retained.
  This prevents accidental changes to the original experiment conditions.

See `docs/decisions/2026-12-08_qtable_matrix_and_continued_training.md`.

### Validate after applying over Stage 5.2

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe launcher.py --verify
.\.venv\Scripts\python.exe main.py
```

Use one small Q-Learning run (2–3 episodes), extend it by two episodes, open
both results in My Models and verify the parent stayed unchanged. Repeat with
DQN after optional PyTorch dependencies are installed. Imported/archived
models must not be deleted or overwritten to test this feature.
