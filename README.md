# Path Planning：UR5e 布料抓取與繞線旋轉

獨立的路徑規劃專案，從 eye-to-hand 的模擬場景衍生，包含布料辨識、短邊接近、夾取與繞參考線旋轉。此 repository 以目前版本建立獨立 Git 歷史；校正與既有硬體工具保留作為共用功能。

| 用途 | 入口 |
|---|---|
| 布料辨識、路徑預覽與模擬抓取 | `./run_isaac.sh fabric` |
| 紙張滑動抓取 | `./run_isaac.sh paper` |
| OpenCV 校正 | `isaac_sim/ur5e_camera_scene_charuco_calibration.py` |
| LRBO 校正 | `isaac_sim/lrbo_eye_to_hand/run_lrbo_isaac.py` |
| 邊緣偵測與路徑執行 | `isaac_sim/lrbo_eye_to_hand/run_lrbo_cube_edge.py` |

## 布料辨識與繞線旋轉

```bash
./run_isaac.sh fabric
```

介面提供資料夾／模型選擇、啟用影像辨識、生成路徑及動作執行。預設使用 Isaac 相機與手臂的實際座標，不需舊手眼校正檔。白色布料為 50 × 25 cm 的可變形薄片，厚度 0.2 mm，初始中間攤平、邊緣與角落局部微翹，隨重力自然落穩；模型輸出還原為線段與角點，生成後先顯示路徑，按執行才移動。

規劃使用四個辨識角點：依深度轉成世界公尺座標，沿四邊形周界排序，計算四條相鄰邊長，再比較兩組對邊的平均長度，僅選較短的一組。角點不是四個、四邊形無效或長短邊不明確時，會提示重新辨識。

目前以夾爪對桌面 35° 的姿態，先到角點外側 20 mm 的正上方，暫停相機並歸零手腕力，再下降至接觸力持續 >1 N，透過 1.5 N 目標（1–2 N 帶內才水平前進）的導納控制貼桌前進；不要求布料預先翹起或下夾片與靜止布面之間有空隙，向內偏移 3 mm，並沿選定邊朝另一角點偏移 3 mm 後閉合。接著保持姿態垂直抬升 20 mm，到位後原地對準末端 +Z 至向內 3 cm 的桌面參考線，再繞線並自轉 ±3°、跨到另一側後停止保持（最晚 120°，碰桌前提前停止），暫不執行對映點放置（目前薄布旋轉段保留至少 6.2 mm 的規劃間距）。力控制詳見 [FORCE_SLIDE.md](isaac_sim/lrbo_eye_to_hand/FORCE_SLIDE.md)。布料使用 GPU PhysX 薄膜 FEM（拉伸與彎曲分開調整）、實際碰撞與摩擦，沒有夾取焊接或腳本附著；只有布料的 FEM 材料點留在雙指墊之間並相對動作前抬升至少 3 mm 才能回報抓取成功。詳細設定與驗證見 [FABRIC_SLIDE.md](isaac_sim/lrbo_eye_to_hand/FABRIC_SLIDE.md)；紙張模式見 [PAPER_SLIDE.md](isaac_sim/lrbo_eye_to_hand/PAPER_SLIDE.md)。

目前版本仍在驗證夾持物理：最近模擬曾在閉合時未夾住布料，或抬升／旋轉後滑脫；也曾出現閉合時局部穿桌。辨識、路徑預檢與落穩檢查通過，不代表整段布料抓取已穩定完成。程式保留失敗停止與最新一次 MP4，方便後續調整接觸模型。

移動採已驗證的原生關節點位，移除額外的逐段速度／加速度時間縮放及五次平滑減速。接觸段仍保留 1–2 N 力回授；其餘動態由預設位置驅動與 URDF 限制決定。

桌面沿用另一專案的隨機 bending-gap 起伏與彈性接觸設定，每次啟動生成不同的固定形狀；低接觸力時暫停前進並向下恢復接觸。可用 `FABRIC_SURFACE_SEED` 重現桌面。

夾爪目前使用 `isaac_sim/meshes/finger-fat.STL` 指墊，實物材質為 TPU 95A，沿用先前的安裝偏移、零旋轉、0.001 縮放及 3500/160 連桿增益。實體布料模式改用同一份 STL 的 SDF 碰撞，滑入時保留原參考材質，接近閉合時才把右側抓持面動摩擦切為 4；左側保留原接觸材質；這項摩擦調整僅用於模擬抓持，並非實測材料係數。

辨識依賴外部 `/home/n/fabric_perception` 的 RGB-D 訓練程式、Python 環境與權重，未複製到此 repository。預設模型為 `custom_rgbd_eight_finetune_20261110` 的 `checkpoint_final.pth`；可在介面選擇相容的四通道模型。模型／Python 路徑設定見布料說明。

## 啟動指令

以下校正與邊緣入口已在目前環境測試正常。先進入專案，每次只啟動一個：

```bash
cd /home/n/path-planning
```

OpenCV eye-to-hand 校正：

```bash
./run_isaac.sh opencv
```

LRBO eye-to-hand 校正：

```bash
./run_isaac.sh lrbo
```

邊緣偵測與路徑執行（可選已儲存的 OpenCV／LRBO 校正參數）：

```bash
./run_isaac.sh edge
```

Launcher 先切換至 Isaac 安裝目錄，清除外部 Python/native 路徑，並跳過未使用的 ROS 初始化。完整啟動紀錄保存在 `logs/`，不加入 Git。預設 Isaac 位於 `/home/neaf6000pro/isaacsim`，其他安裝位置可用 `ISAAC_PATH` 指定。

共用場景使用本 repository 的模型、校正資料與輸出資料夾，不再從原工作區載入。校正檔案內記錄的歷史路徑與證據維持原樣。

操作詳見 [cube edge 說明](isaac_sim/lrbo_eye_to_hand/CUBE_EDGE.md) 與 [LRBO 說明](isaac_sim/lrbo_eye_to_hand/README.md)。`src/` 保留共用 UR／Robotiq 模型與其授權，沒有複製巢狀 Git metadata。

既有 `calibration/`、LRBO `captures/`／`results/`、比較報告與執行診斷快照保留；新自動產生的 capture／路徑／執行記錄留在本機並排除 Git。generated USD、resolved URDF、Python cache、渲染快取與錄影也不加入 Git。

Isaac Sim 安裝、`/home/n/LRBO` 的客製內容與 PREDATOR 權重、Conda 環境屬外部依賴，尚未包含在此 repo；清單見 `backup/external_dependencies.txt` 與 `backup/lrbo_python_packages.json`。原始檔案校驗清單見 `backup/source_copy_manifest.json`。

## Git 備份

遠端 repository：<https://github.com/NN92002/path-planning>，分支為 `main`。

```bash
git push origin main
```

按 Execute motion 會自動錄製獨立 RGB 視角的 MP4，存至 `isaac_sim/recordings/fabric_motion/`，完成、STOP 或動作中止時封存，另附同名 JSON 記錄模擬起訖時間與結束原因。辨識相機在力控階段仍暫停，錄影相機不提供控制輸入。影片為 640×480、30 fps，以模擬時間計時；資料不加入 Git。可用 `FABRIC_RECORDING_DIR` 更改目錄。

錄影僅保留最新一份：新 MP4 成功封存並驗證可播放後，刪除錄影目錄內較舊的系統錄影及其同名 JSON；新錄影失敗時保留上一份。錄製期間會暫時同時存在上一份與正在寫入的新檔。

選邊限於四角計算出的兩條相對短邊，短邊不可達時顯示原因，不自動切換長邊；參考線由選定短邊的兩個角點連線，平行向內偏移 3 cm。

TPU 95A 指墊目前以剛性 SDF 碰撞近似，尚未模擬 TPU 的壓縮／黏彈性。95A 為 Shore A 硬度標示，現有摩擦切換參數不是由該硬度換算或實測而得。

介面提供 `New cloth / Reset`：移除舊布料，重新生成一塊 50×25 cm 布料，隨機換位置、角度與微翹形狀，清除舊辨識與路徑；桌面與手臂不重置。請在模擬播放中使用；動作或辨識執行期間按鈕停用。重置後待布料落穩，再按 Enable vision 與 Generate path。

新指墊路徑預檢加入 0.05 mm 的非接觸連桿數值容差，避免擬合桌面上的微米級 IK 誤差被當成穿桌。既有接觸容差、真實碰撞與夾持失敗停止保留。碰撞拒絕訊息包含階段、點位、穿入量與允許值；包圍盒只用於略過可證明高於整個桌面的幾何，近桌面仍檢查完整網格。
