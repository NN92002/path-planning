# SO-101 虛擬電流與末端力估測

以 `./run_isaac.sh so101` 啟動。在 **SO-101 fabric tracing** 視窗按 **Detect fabric** 與 **Trace reference line**。在 **Motor & Force Monitoring** 選擇電流、力矩分量、時間視窗與縮放。**Start recording**、**Stop recording** 管理完整實驗 CSV。**Export visible CSV** 另存畫面時間範圍。MP4 仍由原本的動作錄影功能產生。

## 架構與相容性

開發環境為 Isaac Sim 6.1.0 RC 26 的 CPU PhysX，物理步進 240 Hz、場景渲染目標 60 Hz。原控制為 URDF 匯入後的 PhysX 隱式位置驅動。單臂模式現以 `IsaacServoAdapter` 接收同樣的關節位置目標，在物理步進中施加虛擬致動器扭矩。原本的解析布料、反運動學、避障、路點推進及 MP4 錄製仍走同一入口。實驗環境維持同一個物理後端，不需安裝 Isaac Lab 或更換 Isaac Sim。

| 檔案 | 職責 |
| --- | --- |
| `run_so101_fabric.py` | 原本的單臂場景與相機路徑，掛接馬達、監控及獨立接觸資料 |
| `so101_motor.py` | 電壓伺服、扭矩與匯流排樣式的觀測界面 |
| `so101_force.py` | URDF 逆動力學、指尖 Jacobian 及 Fz 殘差估測 |
| `so101_monitor.py` | 物理取樣、接觸真值、固定容量資料窗及 CSV 工作執行緒 |
| `so101_monitor_ui.py` | 原生 omni.ui 五張走時圖、數值、顯示及匯出控制 |
| `so101_motor_validation.py` | 獨立位置命令驗證，預設關閉 |
| `../assets/so101/sts3215_telemetry.json` | 馬達與估測參數、單位及來源 |

## 馬達資料及參數

官方 SO-101 follower 是六顆 1:345 STS3215；官方列出不同供電版本。虛擬場景採 7.4 V C001 假設，未確認使用者手上的實機馬達。幾何、質量與慣量沿用 The Robot Studio 的 follower URDF。[LeRobot SO-101 組裝文件](https://huggingface.co/docs/lerobot/v0.4.4/so101) · [官方模型](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101)

移植 BAM 的電壓、反電動勢與摩擦模型，使用公開的 7.4 V m2 台架鑑別結果作初始化。BAM 的 MuJoCo 執行路徑無需引入。原生 PhysX 使用 `set_joint_efforts` 及關節 armature，隱式驅動增益調成零。Isaac Lab 的 explicit actuator 是執行方式的參考。 [BAM DC motor](https://bam.readthedocs.io/en/stable/theory/dc_motor.html) · [BAM m2 原始參數](https://raw.githubusercontent.com/Rhoban/bam/main/bam/params/feetech_sts3215_7_4V/m2.json) · [Isaac Lab Actuators](https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.actuators.html)

| 參數 | 模擬設定 | 來源 |
| --- | --- | --- |
| 母線、電流與輸出扭矩上限 | 7.4 V、2.5 A、1.91 N·m | C001 規格的 7.4 V 堵轉值 |
| 有效輸出側 Kt、Ke、R | 1.169 N·m/A、1.169 V/(rad/s)、2.481 Ω | BAM m2；Ke 使用相同的等效常數 |
| 等效轉動慣量 | 0.02574 kg·m² | BAM m2，已反映至輸出側 |
| Coulomb、Stribeck、黏滯 | 0.03821 N·m、0.02619 N·m、0.06674 N·m/(rad/s) | BAM m2 |
| Stribeck 特徵速率、低速平滑 | 0.1433 rad/s、0.03 rad/s | BAM m2 特徵速率；平滑為模擬假設 |
| 伺服 P/D/I、積分上限、夾爪倍率、命令速度上限 | 450、12、550、3 V、0.18、0.45 rad/s | 模擬位置追蹤調整，待實機鑑別 |
| 減速與效率 | 345 資訊欄；效率含於等效常數 | 輸出側常數無需再乘減速比，效率未獨立辨識 |

[Feetech C001 規格](https://files.seeedstudio.com/wiki/reComputer-Jetson/lerobot/STS3215-C001-20230624.pdf)

位置誤差與速度經內部伺服得到 PWM 等效電壓 (V)，再以 (I=(V-K_e\dot q)/R) 計算帶方向的繞組電流。電流與扭矩有飽和，上限及摩擦在模型內處理。輸出為 (K_t I-\tau_f)。位置積分的防飽和與物理慣量獨立於力估測。台架參數中的偏移、命令延遲與實機控制增益未直接帶入 SO-101。

LeRobot v0.4.4 的 STS 表列 `Present_Current` 69（2 bytes）、`Present_Load` 60（2 bytes）。電流使用 6.5 mA/LSB 的幅值近似，模擬採 0 到約 385 raw 的工作範圍。LeRobot 裡的負載有 bit 10 sign-magnitude 定義；本模式用帶符號的 PWM 百分比近似，幅值 0–1000 raw，10-bit 正負定義採模擬關節方向。另行輸出原始編碼、解碼 raw、百分比、內部電流與回報電流。模擬把繞組電流幅值近似為 Present Current。實機匯流排與繞組電流的換算、負載極性及實際刷新率仍需量測。60 Hz 是模擬採集設定。 [LeRobot 暫存器](https://raw.githubusercontent.com/huggingface/lerobot/v0.4.4/src/lerobot/motors/feetech/tables.py) · [MotorLab 資料單位](https://github.com/Nori-Robotics/feetech-motorlab)

## 估測與記錄

腕部比較訊號使用 SO-101 的 `wrist_roll` PhysX 關節反作用力，轉成世界 Z，再以最先持續穩定 0.6 秒的姿態歸零。畫面橘線顯示歸零後的腕部 Fz，下方誤差是腕部 Fz 減指尖法向力真值。此訊號會受夾爪與負載的慣性影響，與電流估測保持獨立。原始腕部反作用、歸零後 Fz、腕部相對真值誤差以及電流估測相對腕部差值都存於 `physx_truth.csv`。

估測器讀取 `MotorObservation` 的回報電流幅值、負載、編碼器樣式位置與速度。以負載和速度估計電流方向，對速度差分低通後求加速度。用 URDF 慣量及運動學運算重力、慣性、科氏及離心項，加入馬達反映慣量和摩擦，形成 `tau_external = dynamics + friction - Kt * signed_reported_current`。末端平移 Jacobian 的手臂部分為 3×5。夾爪馬達仍提供第六路馬達資料，其角度參與動力學。預設的固定指尖不隨開合角改變，設定選取 moving 後，接觸點由隨開合運動的 CAD 指尖計算。

Fz 以世界 +Z 的單方向阻尼最小平方估測。模型假設主要接觸在選定的單一指尖，以及其他方向的外力與力矩可忽略。垂直 Jacobian 靈敏度不足時輸出 NaN，Fx、Fy 以及合力保留 N/A。PhysX 的真值讀取獨立保存，內容是指定夾爪剛體與桌面接觸的**法向力**在世界座標中的三個分量。桌面高度與碰撞幾何由路徑規劃使用，估測器不接收這些資料。估測結果只用於展示和記錄。力曲線的濾波延遲取決於頻率，8 Hz 一階濾波的低頻時間常數約 20 ms。GUI 的 ms 標籤是實際計算耗時。

資料夾 `isaac_sim/recordings/so101_telemetry/` 中，每次實驗分別輸出 `motor_observations.csv`、`physx_truth.csv`、`settings.json` 和 `summary.json`。真值以同一模擬時間鍵及 wall timestamp 對應觀測列，資料對應前一個已完成的物理步。GUI 用 60 秒環形緩衝，預設顯示最近 10 秒，數值每秒最多更新 10 次，畫圖每秒最多 30 次。CSV 背景執行緒用有界佇列，統計捨棄列和完整區間誤差。Reset simulation 重設曲線和估測歷史，CSV 以 epoch 區別重設前後。

## 驗證

完整流程可使用下列指令重跑。獨立受限桌面探測使用已存的單臂路徑終點作為 IK 種子，桌面種子與底座不一致時略過探測。它以預定位置、0.65 A/0.65 N·m、短時間下壓與退出步驟運行。

```bash
ISAAC_HEADLESS=1 FABRIC_AUTOPREVIEW=1 FABRIC_TEST_EXECUTE=1 \
  SO101_RECORD_TELEMETRY=1 SO101_TEST_MOTOR_EXPERIMENTS=1 ./run_isaac.sh so101
```

2026-12-01 最終六項驗證的代表數字如下，取自該次模擬的 CSV，尚待實機校正。

| 測試 | 觀察 |
| --- | --- |
| 無接觸待機 | 平均估測 Fz +0.038 N，真值 0 N |
| 第二個靜止姿態 | 肩抬關節電流平均由低於回報解析度變為 0.135 A；此段含姿態轉移 |
| 自由空間慢速／快速 | Fz MAE 0.779／0.154 N，真值 0 N |
| 額外 30 g／60 g | 肩抬關節電流平均 0.202／0.227 A，故意未將額外重量寫入估測模型 |
| 限制電流及扭矩的桌面探測 | 法向 Fz 峰值 8.41 N、估測峰值 3.76 N，MAE 1.72 N、RMSE 2.38 N。此輪以 1 N 首次越界計算，估測比真值晚約 133 ms |
| 既有布料辨識和沿線 | 約 22.6 秒完成沿線及 MP4；巡線段沒有桌面法向接觸；估測耗時中位數約 1.9 ms，模擬採集頻率中位數約 60 Hz |

桌面接觸的誤差目前仍大，且負載變化會被殘差視為外力。需要實機鑑別與接觸模型驗證才適合評估後續力控制。Native omni.ui 面板已在 Isaac Sim headless 模式載入及繪圖測試。桌面互動與實機仍需驗證。顯式致動器近桌階段使用較長的路點穩定時間，避免位置命令的突然變化。
