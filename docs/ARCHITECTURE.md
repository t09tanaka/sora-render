# 3者会議 最終設計書: `sora-render` アーキテクチャ完全仕様

- **参加者**: Gemini（Gemini Pro / Carbon 相当・議長兼パネリスト） / Claude（`claude-opus-5-6` / `high`） / Codex（`gpt-6.3-astra` / `max`）
- **形式**: 3 ラウンド全自動（ブラインド独立提案 → 相互クリティーク → 収束・反証条件）
- **確定前提**: C++20 / MIT＋Apache-2.0 デュアルライセンス / **Blender 依存不要・Python 不要・フロントエンド（GUI/ビューポート）不要のヘッドレス・AI ネイティブ設計**

---

## 1. 最終結論（Executive Decision）

**`sora-render` は、GUI・ビューポート・Blender Hydra・Vulkan RT・独自プログラミング言語（DSL）をすべて切り落とした「ヘッドレス・AI ネイティブ C++20 パストレーシングエンジン」として構築する。** コアは **v0.1 から固定容量 1M レイの Wavefront Path Tracing（SOA キュー＋フェーズ排他アリーナ、16GB 機 4K ピーク < 10 GiB）** を採用し、**BSDF・PDF・サンプリング・リザーバ更新・AgX は C++20 / MSL / CUDA 共通の「値渡し純粋数値ヘッダ（`include/sora/shared/*.h`）」で 1 ソース化**、レイ交差とバッファ参照だけを **Metal 3/4 と OptiX/CUDA の薄いネイティブ HAL** へ分離する。すべてのレイ（一次・交差・影・媒質）が `time[path_id]` を共有してシャッター時刻を厳密統一し、AI 自律開発の要として **「共有ヘッダ CPU 版（移植ミス検出）」＋「非共有・独立 CPU 参照 PT（物理的正しさの真のオラクル）」の 2 層検証ハーネス＋`--diagnostics-json`** を v0.1 から組み込む。

- **合意度**: **全員一致（3 対 0）**（Wavefront＋SOA、共通純粋数値ヘッダ＋ネイティブ交差 HAL、Slang/Python/独自 DSL/Hydra/Vulkan の必須除外、`time[path_id]` 全レイ統一、2 層検証オラクル、細毛の時間再利用デフォルト OFF、ReSTIR/NRC の等時間ゲート採否の 7 大項目で完全一致）
- **信頼度**: **非常に高**（Round 2 でモーションブラー時刻ズレ・自己参照オラクル・ReSTIR 可視性タイミング・NRC の z 検定矛盾など設計段階の致命的バグをすべて摘出・修正済み）

---

## 2. 確定した 6 大設計仕様（着工レベル）

### ① GPU バックエンド＆シェーダー抽象化
- **採用**: **薄いネイティブ HAL（Metal 3 ベースライン / Metal 4 拡張 ＋ OptiX / CUDA）＋ 単一ソース共有純粋数値ヘッダ `include/sora/shared/*.h`**
  - 共有ヘッダは **値渡し（by-value）の純粋数値関数**（BSDF・PDF・MIS・乱数・リザーバ更新・AgX）に厳密限定し、ポインタ・バッファ参照・テクスチャサンプル・レイ交差は各バックエンドに書く。
  - **Slang は v0.1 不採用**（Claude も Round 3 で撤回）。共有ヘッダのバックエンド別 `#ifdef` 分岐が 10% 超または GPU 時間が手書き比 1.15 倍超になった場合のみ再評価する。
  - **Vulkan RT は v1.0 以降**へ除外し、Metal と CUDA/OptiX の 2 系統に集中する。

### ② 積分器アーキテクチャ＆メモリ予算（16GB 機 4K 安全保証）
- **採用**: **v0.1 から Wavefront Path Tracing（SOA キュー）＋ 固定容量バッチ（`MAX_WAVE_RAYS = 1,048,576`）**
  - パイプライン段: `RayGen → Intersect → Medium → Shade（材質別） → Shadow → Accumulate / Compact`
  - **時刻統一（必須不変条件）**: 全レイ（`RayItem`, `ShadowRayItem`, `MediumStep`）が `path_id` を保持し、**`PathTimeSOA`（`time[path_id]`）を交差・影・媒質評価のすべてで共有**する（動く羽根とその影が異なる時刻で評価されるバグを構造的に排除）。
  - **16GB 機（Mac mini M6）のメモリ契約**:
    - 一時キュー合計: **約 258 MiB 固定**（`ShadowRayItem` は FP32 RGB + `float shutter_t` 直持ちの 64B）
    - **フェーズ排他アリーナ（約 1.50 GiB）**: BLAS ビルドスクラッチ / 一時キュー / OIDN ワークスペースをフェーズ排他でエイリアス再利用
    - **合格条件**: 16GB M6 実機で 28 万本細毛＋4K レンダリング時のピーク **10 GiB 未満**（超過時は自動でストリップタイリングへフォールバック）

### ③ Scene IR とヘッドレス AI ネイティブ制御インターフェース
- **GUI・Hydra・独自 DSL・Python 常設を全カット**:
  - 独自 DSL は AI の学習資産・LSP・デバッガがなく開発の泥沼になるため 3 者一致で却下。
  - 制御入口は **C++20 型付き Scene API（`sora::scene`）＋ `evaluate(t) -> SceneDelta` 純関数契約 ＋ 軽量 CLI `sora-cli`（`shot.json` パラメータ微調整 ＋ バイナリ資産読込 ＋ `--diagnostics-json`）** に一本化する。
  - ショットは普通の C++20 実行ファイル（常駐 GUI がないため `.dylib` ホットリロードも不要）とし、数値微調整だけ JSON Schema 検証済み `shot.json` へ逃がす。
  - **Scene IR**: 世代付き `Handle<T>`、属性別 `DirtyBits`（`Topology / Points / Transform / Material / Visibility`）、`commit(SceneDelta) -> Snapshot`。変換のみ変更で頂点再転送 **0 byte**（TLAS のみ更新）、頂点変形は条件付き BLAS refit（劣化ガード：連続 16 回または bbox 1.35× で自動 rebuild）。
  - **外部アセット**: オープン標準（**glTF 2.0 / `.sorageom` (`mmap`) / NanoVDB**、任意で OpenUSD / Alembic Reader）のみ。

### ④ ReSTIR DI / GI ＋ NRC ＋ 難所対策（厳密ルール）
- **ReSTIR DI**: リザーバに `shutter_t` を保持。Temporal / Spatial 再利用で選択光源が入れ替わった後、**最終確定光源に対して現在点・現在時刻から遮蔽と霧透過率を必ず再評価**する。
- **ReSTIR GI**: `sample_prim_id` + `sample_bary_uv` + `shutter_t` を保持し、初期実装では **二次面が静止した拡散面の場合に限定**して再接続する（濡れた路面の方向依存 `Lo` 破綻を防止）。
- **細毛（28 万本）**: 1 ピクセルに複数本入るため、**毛の一次ヒットに対する時空間再利用は既定 OFF**。まず NEE + MIS / ライトツリーを基準とし、数値改善が実証された場合のみ解禁。
- **水たまり鏡面反射・7.4Hz 羽ばたき**: 一次面と鏡面仮想の **2 系統 FP32 モーションベクター**を分離し、ID・法線・深度・粗さ・曲面曲率の不一致で履歴を即破棄。2〜5 キーフレーム適応モーションブラーで高速羽ばたきを追従。
- **採否ゲート**: ReSTIR DI/GI および NRC は「常に ON」にせず、**ライトツリー＋MIS（素の PT）を基準に等時間 `relMSE` ＋ OIDN 後の時間チラつき**の両方で勝った構成だけ本番既定化する。

### ⑤ AI エージェント協働に最適化された 2 層 QA ハーネス
- **Layer A（移植パリティ検証）**: `include/sora/shared/*.h` をそのままコンパイルする CPU 実行バックエンド（`hal/cpu_ref/`）→ Metal / CUDA のコンパイラ差・ABI ずれ・原子競合を即検出。
- **Layer B（真の物理オラクル）**: GPU と **コードを一切共有しない** 独立手書きの極小 CPU 参照パストレーサー（`tests/oracle/`）→ BSDF 数式ミス等の共通バグ（common-mode bug）を検出。
- **判定基準の厳密分離**:
  - **無偏機能（素の PT / MIS / Light Tree）**: Furnace Test（白色炉誤差 **≤ 0.5%**）、PDF 正規化、相反性、`NaN = 0`、独立参照との統計検定 **`|z| ≤ 3.5`**。
  - **有偏機能（ReSTIR / NRC / OIDN）**: z 検定から外し、**等時間 `relMSE` / `FLIP` / バイアス上限 / 時間チラつき / 残像減衰**で判定。
- **AI 向け診断出力**: すべての CLI 実行で `--diagnostics-json`（ステージ別 GPU 時間・ピーク VRAM・`NaN` 数・FLIP/PSNR・リザーバ棄却率）を機械可読出力し、失敗時は差分ヒートマップ PNG を自動生成。基準画像の AI による自動上書きは厳禁。

### ⑥ マイルストーン（v0.1 → v1.0）と最小依存
- **依存方針**: コアは極小・MIT/Apache-2.0/BSD-3 のみ（`metal-cpp` / `yyjson` / `tinyexr` / `stb` / `nanovdb`、OIDN は CMake オプション）。OptiX SDK はリポジトリ同梱禁止。

| 版 | 必須完了条件（DoD） |
|---|---|
| **v0.1** | Metal 3 Wavefront（1M バッチ・SOA・時刻統一）、三角形・PBR・NEE+MIS・AgX、Scene IR 差分同期、**Layer A + Layer B（独立参照 PT）**、Furnace ≤ 0.5%、`NaN = 0`、`--diagnostics-json`、CUDA 共有ヘッダ compile-only CI |
| **v0.2** | 毛（Chiang Hair BSDF）・水面・NanoVDB 動的霧・適応モーションブラー・DOF・OIDN。実ショット 1 本が **16GB M6 で < 10 GiB** 完走＋RTX 実機スモーク（交差・ABI・時刻照合） |
| **v0.3** | ライトツリー基準 vs ReSTIR DI/GI の等時間比較（`relMSE`＋時間チラつき）で採否確定、二重 MV |
| **v0.4** | CUDA / OptiX フル機能同等性（NRC 無効で Metal・OptiX・参照 PT が統計一致） |
| **v1.0** | 4K 短編連番完走、NRC は等時間勝利時のみ既定有効、公開 OSS 品質保証完備 |

---

## 3. 3 者の最終立場比較

| 観点 | Gemini | Claude | Codex (`gpt-6.3-astra`) |
|---|---|---|---|
| **GPU / シェーダー** | `shared/*.h`（C++/MSL/CUDA 値渡し純粋関数）＋ネイティブ交差 HAL | **Slang 案を撤回し** `shared/*.h`＋ネイティブ交差 HAL に合流 | `shared/*.h`＋ネイティブ交差 HAL（Slang は条件付き将来再評価） |
| **制御フロントエンド** | C++20 API＋CLI＋`shot.json`（`.dylib` は任意） | **Python 案を撤回し** C++20 実行ファイル＋`shot.json`（`.dylib` 不要） | C++20 API＋CLI＋`shot.json`（Python・`.dylib` 不採用） |
| **検証オラクル** | Layer A（共有 CPU）＋Layer B（非共有参照 PT）の 2 層化 | 同左（**毛・霧も独立参照 PT に含めるべき**と主張） | 同左（2 層化＋バイアスあり/なしの判定分離） |
| **NVIDIA 実機時期** | v0.1 から CUDA compile-only CI、実機パリティは v0.4 | v0.1 compile-only CI、**v0.2 末尾で交差スモーク**、本格同等性は v0.4 | **v0.2 までの RTX 実機スモークを必須**（コンパイル検査では ABI 欠陥を見逃す） |

---

## 4. 最後まで残った少数意見・リスク（Dissent）と反証条件

1. **独立参照 PT（Layer B）の範囲（Claude の異論）**: Lambert・GGX・誘電体だけでなく、最もバグが潜みやすい **毛（Hair BSDF）と霧（Volume）も独立参照 PT に実装すべき** → **v0.2 で採用**する（v0.1 は三角形＋PBR＋エリアライト）。
2. **NVIDIA 実機スモークの時期（Codex の異論）**: v0.4 まで待つと交差段の契約変更が手遅れになるため、**v0.2 末尾で RTX 実機 1 台の最小スモーク（三角形・曲線・動体交差＋ABI 照合）** を必須ゲートに入れる（Claude・Codex 2 対 1 で採用）。
3. **主要な反証・切替条件**:
   - **共有ヘッダ → Slang / 専用カーネル**: 共有ヘッダの `#ifdef` 分岐が 10% 超、または毛 BSDF の GPU 時間が手書き MSL 比 1.15 倍超なら、該当カーネル専用化または Slang を再評価。
   - **C++ ショット記述 → Python バインディング**: 1 行変更から低解像度 1 枚出力まで **10 秒超** かつ主因がビルド時間なら、薄い C ABI（`sora_c.h`）上に `nanobind` を外付け。
   - **ReSTIR / NRC → プレビュー専用または無効化**: ライトツリー＋MIS に対する等時間比較で `relMSE` と OIDN 後チラつきの両方に勝てなければ本番既定 OFF。

---

## 5. ネクストアクション（v0.1 着工ステップ）

1. **Step 1（v0.1 縦貫通プロトタイプ）**: `sora-render` に C++20 + Metal 3 Wavefront（1M バッチ・SOA・`time[path_id]` 統一）＋ `include/sora/shared/*.h` ＋ **Layer A（共有 CPU）＆ Layer B（独立参照 PT）** ＋ Furnace Test ＋ `cornell` / `multilight` シーン ＋ `--diagnostics-json` を一気に構築し、1 コマンドで全検証を通す。
2. **Step 2（Day 1 共有ヘッダ検証）**: 毛 BSDF の最小プロトタイプを C++20 / MSL / CUDA の 3 コンパイラでビルド確認し、数値一致（`≤ 1e-4`）と ABI 一致をロックする。
3. **Step 3（v0.2 メモリ契約検証）**: 16GB M6 実機で 28 万本曲線 BLAS ビルド＋OIDN 排他アリーナのピーク `< 10 GiB` を実測確認してから v0.2 本実装へ進む。

---

## 6. 議論の推移（Round 1 → 2 → 3 要約）

- **Round 1**: 3 者とも Wavefront＋SOA＋独自 Scene IR で一致したが、シェーダー言語（Claude=Slang / Gemini=共有ヘッダ / Codex=手動分離）、CPU 参照器のコード共有有無、Hydra の扱いで真っ向対立。
- **Round 2**: Claude・Codex が Gemini のモーションブラー時刻ズレ・自己参照オラクル・ReSTIR 可視性タイミング・NRC の z 検定矛盾を撃破。Gemini・Codex が Claude の Slang 検証不足・独立リザーバ平均の数学的誤り・16GB メモリ予算欠落を撃破。ユーザー新方針（Blender 不要・Python 不要・フロントエンド不要）を受け、全員が Hydra・独自 DSL・GUI をカット。
- **Round 3**: Claude が Slang と Python を撤回して共有ヘッダ＋C++20 実行ファイル案へ合流し、Codex も共有純粋数値ヘッダ＋v0.2 末尾 RTX スモークで収束。設計段階の矛盾ゼロで 3 者完全一致の最終仕様が確定した。

