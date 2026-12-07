# Path Planning：UR5e 布料抓取與繞線旋轉

獨立的路徑規劃專案，從 eye-to-hand 的模擬場景衍生，包含布料辨識、短邊接近、夾取與繞參考線旋轉。此 repository 以目前版本建立獨立 Git 歷史；校正與既有硬體工具保留作為共用功能。

| 用途 | 入口 |
|---|---|
| 布料辨識、路徑預覽與模擬抓取 | `./run_isaac.sh fabric` |
| 同一布料場景，加入 SO-101 | `./run_isaac.sh fabric-so101` |
| 單支 SO-101 辨識布料並沿線 | `./run_isaac.sh so101` |
| SO-101 貼桌沿線，遇到 UR5e 時退讓 | `./run_isaac.sh so101-ur5e` |
| SO-101 與固定 UR5e 的實體夾爪接觸測試 | `./run_isaac.sh so101-ur5e-contact` |
| UR5e 擋在 SO-101 進場段的雙臂預覽 | `./run_isaac.sh so101-ur5e-approach` |
| SO-101 進場接觸、退讓、貼桌沿線與錄影 | `./run_isaac.sh so101-ur5e-approach-contact` |
| 以隨機 UR5e 起始姿態測試接觸、退讓與貼桌沿線 | `./run_isaac.sh so101-ur5e-random-contact` |
| 紙張滑動抓取 | `./run_isaac.sh paper` |
| OpenCV 校正 | `isaac_sim/ur5e_camera_scene_charuco_calibration.py` |
| LRBO 校正 | `isaac_sim/lrbo_eye_to_hand/run_lrbo_isaac.py` |
| 邊緣偵測與路徑執行 | `isaac_sim/lrbo_eye_to_hand/run_lrbo_cube_edge.py` |

## 布料辨識與繞線旋轉

`so101` 啟動單臂場景，使用 SO-101、D435 RGB-D、桌面及固定的純視覺布料。按 **Detect fabric** 後，畫面會顯示辨識角點及短邊內偏 30 mm 參考線。按 **Trace reference line** 後，SO-101 會檢查可達性與桌面間隙，先垂直下降至近桌面，再以馬達估算 Fz 作為 Z 軸導納回授，目標為 1 N。接近目標力且確認接觸後才切換至下一路點，力上升時減速或暫停沿線進給。起點附近使用懸空零偏，失去接觸時以限速重新接近。Z 軸導納使用經 3 Hz 低通的馬達估算力，PhysX 同時監看雙爪接觸、限制卸力與下壓，並保留過力停止。單臂場景使用 480 Hz CPU PhysX，60 Hz 遙測記錄子步平均和峰值。沿線任務啟動後會自動錄製 1600 × 1120 MP4，預設放在 `isaac_sim/recordings/so101_motion/`。影片同時顯示相機畫面、尖端與桌面的 Z 座標折線圖、六軸馬達遙測、馬達估算 Fz、腕部去皮 Fz、PhysX 法向接觸力，以及兩組相對 PhysX 的誤差。曲線採用 4 Hz 低通濾波，畫面上的即時數值保留原始樣本。

`so101-ur5e` 沿用上述辨識、1 N 貼桌和錄影流程，並加入維持固定姿態的 UR5e。沿線時把馬達估算的世界 XY 力投影到參考線方向。接近 UR5e 時，程式以幾何間距計算虛擬阻力，配合估算力沿原線退讓並停止。兩臂仍保留 15 mm 硬碰撞間距。影片和 CSV 記錄水平估力、沿線分量、虛擬阻力與退讓量。可用 `SO101_UR5E_JOINTS_DEG` 指定辨識完成後的六個 UR5e 固定角度，採原生關節順序與度數，以逗號分隔。

`so101-ur5e-contact` 在辨識布料後把 UR5e 固定在接觸測試姿態。轉移和下降沿用一般避障，貼桌沿線段只允許兩組夾爪接觸，其他連桿在此測試模式保留 10 mm 間距。Robotiq 夾爪採模擬彈性接觸材質，SO-101 低速接近，偵測到實體力後沿原線退讓，卸載後停下。影片為 1600 × 1280，新增以零為中心的 UR5e 接觸力和沿線退讓折線圖。Z 軸維持 1 N 桌面接觸目標。

`so101-ur5e-approach` 在 **Detect fabric** 後把 UR5e 固定到進場障礙姿態。按 **Check approach** 會預覽從停放姿態到貼桌起點的名義軌跡。兩臂保持固定，藍線顯示 SO-101 尖端的進場軌跡，紅點標出碰撞網格凸包首次重疊的位置，青線顯示桌面參考線。預覽圖與幾何檢查結果存到 `isaac_sim/recordings/so101_ur5e_approach_preview/`。

`so101-ur5e-approach-contact` 使用相同的固定 UR5e 姿態。按 **Detect fabric** 和 **Run approach test**，SO-101 在轉移段確認夾爪實體接觸，沿進場 XY 方向退讓到有安全間隙的位置，再規劃到同一條布料參考線上的可達位置，下降後以 1 N 導納控制貼桌沿線移動。錄影涵蓋完整流程，Fz 圖顯示懸空時的 0 N 與貼桌控制啟用後的 1 N，另顯示 UR5e 的 Fx／Fy 與退讓量。

`so101-ur5e-random-contact` 先辨識布料，再於已驗證的進場接觸姿態附近隨機取樣 UR5e 的六個關節。先確認首次重疊為空中夾爪接觸、其他連桿保有間隙，而且退讓後能回到原參考線。選中的 UR5e 姿態在 SO-101 動作全程固定。`approach_preview.json` 記錄隨機種子及選中的角度，設定 `SO101_UR5E_RANDOM_SEED` 可重跑同一組取樣。影片預設存於 `isaac_sim/recordings/so101_ur5e_random_contact_motion/`。

單臂模式的 **Motor & Force Monitoring** 顯示六顆虛擬 STS3215 的電流、估計負載、力矩、末端 Fz 與 PhysX 法向接觸力。按 **Start recording** 可記錄實驗 CSV。參數來源、驗證數值及限制見 [SO-101 馬達與力估測](isaac_sim/lrbo_eye_to_hand/SO101_MOTOR_FORCE.md)。

高解析英文影片可從單臂或固定障礙測試重建。以 `FABRIC_HIGH_RES_REVIEW=1 SO101_RECORD_TELEMETRY=1` 搭配 `./run_isaac.sh so101` 或 `./run_isaac.sh so101-ur5e-approach-contact` 執行。完成後，從 `MOTION RECORDING START` 和 `SO-101 telemetry recording` 的日誌取得原始 MP4 與同一次執行的遙測目錄。在包含 NumPy、SciPy、OpenCV 和 Pillow 的 Python 環境執行以下指令。系統需安裝 DejaVu Sans 字型。

```bash
python isaac_sim/lrbo_eye_to_hand/so101_review_video.py "$RAW_MP4" "$TELEMETRY_DIR" --scenario single
```

固定 UR5e 測試使用 `--scenario obstructed`。輸出為 2560 × 1200、60 fps、4 倍速的 MP4，與原始錄影放在同一目錄。貼桌後鏡頭跟隨接觸點，右側顯示力、Z 座標與誤差。

```bash
./run_isaac.sh fabric
```

介面提供資料夾／模型選擇、啟用影像辨識、生成路徑及動作執行。預設使用 Isaac 相機與手臂的實際座標，不需舊手眼校正檔。白色布料預設是 50 × 25 cm 的純視覺網格，供 D435 RGB-D 辨識。網格沒有碰撞、摩擦或變形物理，手臂執行翻摺動作時布料留在桌上。模型輸出還原為線段與角點，生成後先顯示路徑，按執行才移動。

`fabric-so101` 將 SO-101 follower 固定在工作桌上靠近 UR5e 的位置，Stage 路徑為 `/World/SO101`。布料辨識與抓取仍由 D435 和 UR5e 執行。規劃 UR5e 動作時會先檢查停放中的 SO-101 和翻摺路徑的間隙。SO-101 的五個手臂關節與夾爪以位置驅動匯入，可在 Isaac Sim 的關節屬性中調整目標位置。模型來源為 [TheRobotStudio SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101) 的新校準 URDF。

依序按 **Enable vision**、**Generate path** 和 **Fold → SO-101 trace**。UR5e 完成翻摺後保持實際終點姿態，SO-101 依該姿態檢查往短邊內偏 30 mm 參考線的轉移、下降和沿線路徑。規劃涵蓋兩個端點與中間路點，優先從靠近 UR5e 的端點開始。只有夾爪能在空中接觸、其餘連桿保有間隙，且已有可用退路時，才允許低速接觸。偵測到實體接觸後沿進場 XY 方向退讓，分離後再規劃走完整條參考線。

SO-101 下降後以經 3 Hz 低通的馬達估算 Fz 調整 Z 軸位置，貼桌目標為 1 N。執行時監看 UR5e 的保持姿態和 PhysX 接觸力。找不到涵蓋整條線的安全路徑時，SO-101 會保持現位並顯示規劃結果。**STOP** 可停止目前的動作。

SO-101 規劃成功後會將安全下降與沿線的關節路點存到 `isaac_sim/recordings/so101_route.json`。**Replay saved SO-101** 會在確認桌面、底座、起始關節姿態和目前 UR5e 間距後，以同一套 1 N 導納沿線重播。翻摺和 SO-101 接手錄在同一支影片，預設存於 `isaac_sim/recordings/so101_fold_motion/`，包含馬達估力、腕部反力、PhysX 與誤差、末端 Z 座標、UR5e 接觸力及退讓量。

規劃使用四個辨識角點：依深度轉成世界公尺座標，沿四邊形周界排序，計算四條相鄰邊長，再比較兩組對邊的平均長度，僅選較短的一組。角點不是四個、四邊形無效或長短邊不明確時，會提示重新辨識。

UR5e 以夾爪對桌面 35° 的姿態接近角點，使用 1.5 N 目標力沿桌面滑動。閉合後抬升 20 mm，再繞內偏 30 mm 的參考線旋轉，最晚 120° 停止。力回授來自夾爪與桌面的物理接觸。力控制詳見 [FORCE_SLIDE.md](isaac_sim/lrbo_eye_to_hand/FORCE_SLIDE.md)。

仍可用 `FABRIC_DEFORMABLE=1 ./run_isaac.sh fabric-so101` 啟動可變形布料測試。此模式使用原有 GPU PhysX 布料與實際夾持驗證。詳細設定見 [FABRIC_SLIDE.md](isaac_sim/lrbo_eye_to_hand/FABRIC_SLIDE.md)。

移動採已驗證的原生關節點位，移除額外的逐段速度／加速度時間縮放及五次平滑減速。接觸段仍保留 1–2 N 力回授；其餘動態由預設位置驅動與 URDF 限制決定。

桌面沿用另一專案的 bending-gap 起伏與彈性接觸設定。單臂 `fabric` 模式每次啟動生成不同形狀，`fabric-so101` 預設固定為已驗證可達性的 seed `749128472`。可用 `FABRIC_SURFACE_SEED` 切換桌面。低接觸力時暫停前進並向下恢復接觸。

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

在 `fabric-so101` 中，布料固定在世界座標 XY 約 (0.529, −0.032) m，繞 Z 軸轉 140.2°。模擬播放時按 **New cloth / Reset** 會恢復同一擺位，並清除舊辨識與路徑。單臂 `fabric` 模式的重設會換一個隨機擺位。接著按 **Enable vision** 與 **Generate path**。可變形模式需等布料落穩。

新指墊路徑預檢加入 0.05 mm 的非接觸連桿數值容差，避免擬合桌面上的微米級 IK 誤差被當成穿桌。既有接觸容差、真實碰撞與夾持失敗停止保留。碰撞拒絕訊息包含階段、點位、穿入量與允許值；包圍盒只用於略過可證明高於整個桌面的幾何，近桌面仍檢查完整網格。
