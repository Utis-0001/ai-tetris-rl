# AI Tetris V0.2.1 — Independent Random Pieces

## Windows / VS Code 安裝與執行
1. VS Code：https://code.visualstudio.com/download （一般 Intel/AMD Windows 電腦選 User Installer x64）。Python：https://www.python.org/downloads/windows/ 。已安裝的 Python 3.14 可沿用。
2. VS Code Extensions（Ctrl+Shift+X）安裝 Microsoft Python（ms-python.python）。
3. 將 ZIP 解壓縮到獨立資料夾 ai_tetris_v021，不覆蓋 V0.2。VS Code 開啟整個資料夾，Ctrl+Shift+P → Python: Select Interpreter，選擇原本已可執行 V0.1.1 的 Python。
4. 執行 main.py（右上角 Run Python File in Terminal）。若尚未安裝 pygame-ce，執行 launcher.py，依提示同意建立專案內 .venv 及下載套件。不同意則停止。首次下載需網路，Python 需事先安裝。
5. 不使用 .bat/.cmd/.ps1 或自製 EXE，不修改 Windows 安全政策，不要求管理員權限。若遭封鎖則停止，不繞過防護。

## 功能
- 滑鼠大廳：Single Player、Two Players - Local、Leaderboard、Settings、Exit。
- 單人：獨立均勻亂數抽取（有放回，每種機率 1/7，不再使用 7-Bag）、Next 2、Hold、Ghost、簡化 wall kick、Lock Delay、計分及等級。
- Settings：點擊按鍵後按新的鍵；兩位玩家的七個動作皆可設定；重複或保留按鍵禁止使用。設定立即儲存；Restore defaults 恢復預設。P/Esc 暫停，Enter/R 用於選單或結果畫面，不是可配置動作。
- 排行榜：單人自然結束且達到前十門檻時提示輸入名稱，最多 16 字元，支援 Unicode 輸入（中文顯示需要可用系統字型，IME 需實機測試）。可跳過。相同類型、同名（英文不分大小寫）保留最高分；同分看消行，再看日期。人類與 AI 即使同名也分開。暫停後重開/離開不計分。雙人不計入單人排行。初始無假資料。
- 模型資訊：Store.record(..., kind='ai', model={...}) 預留介面，需包含 algorithm、reward、hyperparameters、episodes、timesteps。模型資料快照內嵌成績，點擊 AI 名稱查看詳細內容，滑鼠滾輪可捲動。尚無 AI 訓練、推論或 AI 登錄入口；不要手動造假成績。
- 雙人：共用鍵盤，兩個獨立棋盤使用相同初始種子；消 1/2/3/4 行分別送 0/1/2/4 垃圾行；先抵銷自己待收垃圾行，同一更新循環的攻擊也可互相抵銷。未消行的鎖定時加入最多 8 行待收垃圾行；先頂出者輸，同一更新循環頂出為平手。簡化規則，不是官方競技規則。

## 預設操作
|動作|P1|P2|
|---|---|---|
|左/右|←/→|A/D|
|順/逆轉|↑/Z|W/Q|
|加速下降|↓|S|
|瞬間落下|Space|F|
|Hold|C|E|

P 或 Esc 暫停；P/Enter 或滑鼠 Resume 繼續。暫停畫面可重開或回大廳。結果畫面 R/Enter 重開，Esc 回大廳。與前版不同，X 不再是額外旋轉鍵（每動作一個可配置按鍵）。

## 資料及移植
- data/settings.json、data/leaderboard.json 在第一次儲存時建立。移植可複製 data 資料夾，不複製 .venv；不要覆蓋已有資料，先備份。
- 遊戲核心仍不依賴 pygame；Game.act、observation、reset(seed) 保留供未來 RL 使用。
- EXE 尚未製作；未來須在 Windows 封裝並實測，不保證未簽署 EXE 不被安全政策攔截。資料路徑已預留 frozen exe 旁 data 目錄，需有寫入權限。

## 測試與限制
`python -m unittest discover -s tests -v`：核心、排行榜、按鍵設定及雙人規則共 23 項測試。開發環境沒有 pygame，因此沒有實際執行 GUI，Windows 操作與中文 IME 需實機驗證。尚無 SRS、T-spin、Combo、B2B、音效、操作速度調整、網路對戰或 AI。現有版本獨立保留。

## V0.2.1 變更
- 方塊可連續重複、任意七顆不保證包含七種方塊；沒有防止長時間缺少某種方塊的機制。固定 seed 仍可重現，雙人使用相同 seed。
- 新排行榜紀錄標記 single-v0.2.1-iid。因抽取規則改變，建議新版本使用空白排行榜，不複製舊 leaderboard.json；可單獨複製 settings.json 保留按鍵。舊成績保留在 V0.2。
- 除上述變更，未修改遊戲操作、計分、雙人攻擊或套件依賴。
