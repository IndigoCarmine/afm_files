# Kintuba AFM Viewer

Bruker Nanoscope の SPM ファイル（`.spm`）を表示・解析するデスクトップアプリケーションです。Pure Rust + [egui](https://github.com/emilk/egui) で実装されています。

アプリの UI は英語です。以下の説明でボタン名を引用している箇所は、画面上の表記をそのまま示しています。

## 機能

- **ファイルブラウザ** — フォルダを開いて Nanoscope SPM ファイル（`.spm`、`.000`〜`.009` など）を一覧表示
  - `_` 区切りを意識したワイルドカードで絞り込み（[ファイル名フィルタ](#ファイル名フィルタ)）
  - ファイルをダブルクリックするとファイル名をクリップボードにコピー
- **高さマップ表示** — AFM の高さチャンネルをカラー画像として描画
  - カラーマップ: AFM Hot / Gray / Viridis
  - Z 範囲コントロール（ドラッグで入力、データの最小・最大値を超えた設定も可能）
  - **Data Range** ボタンで元の Min/Max にリセット
- **多項式ラインフラットニング** — 0〜3 次、デフォルトは 2 次
- **機器ごとの XYZ 校正** — 装置固有の縦横比の歪みと高さ誤差を自動補正（[機器ごとの XYZ 校正](#機器ごとの-xyz-校正)）
- **パン・ズーム** — スクロールでズーム、ドラッグで移動、リセットボタンあり
- **解析タブ**
  - 画像上の 2 点をクリックしてライン断面を描画
  - 緑（始点）・赤（終点）のハンドルをドラッグして調整
  - 断面プロット（横軸: 距離 nm、縦軸: 高さ nm）
  - **マーカー A/B** — プロット上をクリックしてマーカーを 2 点設置、ΔD（距離差）と ΔH（高低差）を表示
  - プロット右クリックでマーカーをクリア
  - 断面データを CSV または PNG でエクスポート
- **Rings タブ** — 環状の分子（トーラス）を検出して直径を測る（[リング検出](#リング検出)）

## 対応ファイル形式

| 形式 | 説明 |
|------|------|
| `.spm` | Bruker Nanoscope SPM（標準拡張子） |
| `.000`〜`.009`、`.00000` 等 | 数字拡張子の Nanoscope ファイル |

パーサーはテキストヘッダーを `\*File list end` まで読み込み、Height チャンネル（Retrace 優先）を選択します。ヘッダーに埋め込まれた感度キャリブレーション値を使って生の LSB 値をナノメートルに変換し、必要に応じてライン単位の多項式フラットニングを適用します。

## ビルドと実行

```sh
cargo run
```

Rust 1.95 以降が必要です（egui / eframe 0.37）。

### 依存クレート

| クレート | 用途 |
|---------|------|
| `eframe` / `egui` | ネイティブ GUI フレームワーク |
| `egui_plot` | 断面プロットウィジェット |
| `rfd` | ネイティブファイルダイアログ |
| `image` | PNG エクスポート |

## ライブラリとして使う

`afm_viewer` バイナリに加えて、ライブラリ `afm_files` もビルドされます。別の egui
アプリからこのビューアで高さ像を表示できます — カラーマップ（AFM Hot / Gray /
Viridis）、Z 範囲の操作と **Data Range** リセット、パン／ズーム、ラインプロファイル
解析（ドラッグ可能なハンドル、マーカー A/B による ΔD/ΔH、プロファイルの CSV/PNG
エクスポート）。

ライブラリが必要とするのは `egui` 0.37 と `egui_plot` 0.38（エクスポート用に `rfd`、
PNG のみの `image`、`ab_glyph`）だけです。eframe には依存しないため、eframe の
どちらのレンダラ（wgpu / glow）でも動作します。

```toml
[dependencies]
# GitHub から
afm_files = { git = "https://github.com/IndigoCarmine/afm_files", branch = "master", default-features = false }
# …またはローカルのチェックアウトから
afm_files = { path = "../afm_files", default-features = false }
```

`default-features = false` を必ず指定してください。デフォルトの `app` フィーチャは
単体ビューア用で、eframe（glow バックエンド）、クリップボード、リング検出、3D
ビューを取り込みます。

| フィーチャ | 内容 |
|-----------|------|
| `app` *（デフォルト）* | `afm_viewer` バイナリ: eframe（glow）、`arboard`、`oignon_frit`、`view3d-glow`、`image` の全コーデック |
| `view3d-glow` | `afm_files::view3d` — OpenGL の 3D 表面レンダラ（egui_glow のペイントコールバック。ホスト側が eframe の **glow** バックエンドである必要があります） |

```rust
use afm_files::{AfmImageView, HeightImage};

struct MyApp {
    afm: AfmImageView,
}

impl MyApp {
    fn show_heights(&mut self, heights_nm: Vec<f32>, nx: usize, ny: usize, pixel_nm: f32) {
        // 行優先: heights_nm[row * nx + col]、row 0 が上端
        let img = HeightImage::from_pixel_size(nx, ny, heights_nm, pixel_nm, pixel_nm)
            .expect("nx * ny samples")
            .with_name("simulation");
        self.afm.set_image(img); // パン／ズームとプロファイルをリセットし、Z 範囲を自動設定
        // self.afm.update_image(img); // その場で更新: 表示・Z 範囲・プロファイル線を維持
    }

    fn ui(&mut self, ui: &mut egui::Ui) {
        self.afm.ui(ui); // ツールバー（Image / Line profile、カラーマップ、Z 範囲）+ パネル
    }
}
```

`AfmImageView::ui` の構成要素 — `colormap_combo`、`z_range_ui`、`image_ui`、
`profile_ui`、`canvas_ui` — も公開されており、`colormap()`、`z_range()`、
`set_z_range()`、`profile()`、`set_profile_line()`、`markers()` などのアクセサも
あります。単体ビューアもこれらを使って組み立てられています。1 つのウィンドウに
複数のビューを置く場合は `with_id_salt` を使ってください。Nanoscope ファイルは
`afm_files::parser::load_spm(...)?.to_height_image()` で `HeightImage` に変換できます。

## 使い方

1. **Open Folder** をクリックして SPM ファイルが入ったフォルダを選択する。
2. 左パネルのファイルをクリックして読み込む。
3. カラーマップ・フラットニング次数・Z 範囲を必要に応じて調整する。
4. **Analysis** タブに切り替えてライン断面を描画する。
5. 断面プロット上をクリックしてマーカー A・B を設定すると、ΔD と ΔH がプロット下に表示される。
6. **Save CSV** または **Save PNG** で断面データをエクスポートする。

### 機器ごとの XYZ 校正

AFM 本体の校正は完全ではなく、残った誤差は装置固有のものとして現れます。横方向は
縦横比の歪みとして、Z 方向は高さが一律に高め／低めに出る形で効いてきます。
ツールバーの **⚙ Calibration** を開くと、ファイルヘッダの `\Serial Number`（例 `10396jvlr`）
をキーにした X/Y/Z 拡大率のテーブルを編集できます。登録済みの機器で測定した
ファイルを開くと、倍率が自動的に適用されます。

- **X / Y** は走査寸法に掛かり、画面上のアスペクト比・スケールバー・
  ライン断面の距離・3D 表示を補正します。
- **Z** は高さデータそのものに掛かり、Z 範囲・断面の高さ・ΔH 表示・
  断面 CSV の出力がすべて補正後のナノメートルになります。

Z は高さデータと表示レンジの両方に同じ倍率が掛かるため、Z 倍率によって画像の
見た目が変わることはありません（変わるのは数値だけです）。

**保存・コピーする画像は Raw（未補正）のまま**です。測定値を収めるファイルに
補間したピクセルを混ぜないためで、ピクセル格子が実寸比と一致しない場合は
保存・コピーのボタン横と実行後の両方に警告を出し、実寸比にするために必要な
倍率（例 `scale height ×1.0230 for the true aspect`）を併記します。焼き込む
スケールバーは画像の横幅を基準に計算しているため、どちらの場合も正しい長さに
なります。

倍率が黙って掛かった画像は生データと見分けがつかないため、**1.0 以外の倍率が
適用されている間は画像の枠が赤くなり**、適用中の倍率が併記されます。

テーブルは手で編集できるテキストファイルとして保存されます。

| OS | パス |
|---|---|
| Windows | `%APPDATA%\KintubaAfmViewer\calibration.txt` |
| macOS | `~/Library/Application Support/KintubaAfmViewer/calibration.txt` |
| Linux | `$XDG_CONFIG_HOME/kintuba-afm-viewer/calibration.txt`（無ければ `~/.config/…`） |

```
# Kintuba AFM Viewer — instrument XYZ calibration
# <serial number>  <x scale>  <y scale>  <z scale>
10396jvlr  1.000000  1.023000  0.987000
```

空行と `#` 行は無視され、`z` 列は省略可能です（省略時は 1.0）。書式の壊れた行は
起動を止めずに読み飛ばし、どの行を飛ばしたかをダイアログに表示します。ファイルが
無い場合は未校正、つまり全機器 ×1.0 として動作します。

### ファイル名フィルタ

ファイルリスト上部の入力欄で一覧を絞り込めます。マッチ対象は拡張子まで含めた
ファイル名全体で、英大文字・小文字は区別しません。

| パターン | 意味 |
|---------|------|
| `*` | `_` をまたがない任意の文字列 |
| `**` | `_` を含む任意の文字列 |
| `{<20260808}` | その位置の数字列に対する数値比較（`<` `<=` `>` `>=` `=` `!=`） |
| `{>=20260101,<20260808}` | カンマ区切りは AND 条件 |
| `{EtOH|MeOH}` | 列挙したいずれかに一致 |

`*` も `{` も含まない入力は単純な部分一致検索になるので、`EtOH` と打つだけでも
絞り込めます。

```
{<20260808}_*_*_*_EtOH10_**
```

は「2026-08-08 より前の日付 + 任意の 3 セグメント + `EtOH10` + 任意」を表し、
`20260101_sampleA_p1_run3_EtOH10_scan.003` にマッチします。

### リング検出

**Rings** タブは 8 つの検出方式（crate `crates/oignon_frit`）でリングを拾い、結果を手で直せます。

1. **Pick** — 開いているファイルで各方式を実行。*Lateral scale: Auto* で、約 10 nm 向けの方式を大きなリングに合わせます。
2. **Reject** — *sensitivity* で、何方式の賛成で採るかを決める。像の上で:
   クリック（または Del）で消す、赤い候補をクリックで戻す、中心をドラッグで移動、縁をドラッグで直径を変更、
   Shift+ドラッグで描いて追加、Shift+クリックで追加（大きさはフィットで決める）。N で次の曖昧な候補、Z で元に戻す。
3. **Finalize** — 各リングの中心と縁の形をフィット。手で置いたリング（水色）は描いたまま残す。
   *Show final* をオンにすると、同じ操作で最終結果を直接直せます。
4. **出力** — 直径のヒストグラム、CSV、重ね画像 PNG、セッション（JSON）、
   **ImageJ / Fiji の ROI**（ROI Manager 用 `.zip`。nm で校正した TIFF も保存）。

## ライセンス

Copyright © Yuhei Yamada 2026. All rights reserved.
