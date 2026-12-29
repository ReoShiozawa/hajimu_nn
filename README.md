# hajimu_nn

## 公式パッケージの導入

v0.1.1 の対象は macOS arm64、Linux x64（Ubuntu 24.04）、Windows x64（MSYS2 UCRT64）です。はじむ v1.6.0 を使用します。
新しいプロジェクトでは最初に `nihongo pkg init` を実行します。

```sh
nihongo pkg add hajimu_nn
```

はじむからは `取り込む "hajimu_nn" として P` で使用できます。
以下のビルド手順はソースから開発する場合のものです。

数値表を使う分類と単一目的変数の回帰。CPU上の全結合ネットワークを、はじむから学習・評価・保存できます。Python実行環境は不要です。

macOS は Xcode Command Line Tools と Accelerate、Ubuntu は libopenblas-dev、Windows は MSYS2 UCRT64 の openblas を使用します。ビルド済み版にも Linux は libopenblas0、Windows は openblas が必要です。ここで `make`、
`../../../jp/nihongo examples/quickstart.jp` の順に実行します。XORの結果は [0,1,1,0]。
回帰テストは `make test HAJIMU=/path/to/nihongo`（Python 3が必要）。MIT。

```text
取り込む "./hajimu_nn.hjp" として NN
変数 条件表 = [["隠れ層",[]],["学習率",0.03],["反復数",500]]
変数 m = NN["回帰学習"]([[1],[2],[3],[4]],[3,5,7,9],条件表)
assert(not is_null(m), NN["エラー"]())
表示(NN["予測"](m,[[5]]))
NN["解放"](m)
```

## データの扱い

Linux のビルドは libopenblas-dev、配布物の実行は libopenblas0 が必要です。
Windowsでは MSYS2 UCRT64 の mingw-w64-ucrt-x86_64-openblas を使用し、
ucrt64/bin を PATH に追加してください。macOS はシステムの Accelerate を使用します。

X は行が標本の二次元数値配列または行列、y は一次元配列または数値ベクトル。すべて有限値。
入力は20万行、4096列、計400万セルまで。単一モデルは重み・バイアス合計100万個まで。クラスは数値2〜512種類。
欠損や文字列カテゴリは先に hajimu_features 等で変換してください。分割前に前処理を学習しないでください。

- 層化分割 / stratified_split(y,検証比率,テスト比率,乱数種) → [訓練,検証,テスト] の行番号配列。0始まり。検証比率0なら検証なし。比率はクラスごとに丸め、必要な集合すべてに最低1件を要求します。時系列・グループの分離は呼び出し側で行います。
- 行抽出 / take(Xまたはy,行番号)、列抽出 / columns(X,列番号) → 指定順の配列。
- 分類学習 / fit_classifier(X,y,設定)、回帰学習 / fit_regressor(X,y,設定) → モデル番号。
- 検証付分類学習 / fit_classifier_valid、検証付回帰学習 / fit_regressor_valid は末尾に検証X,検証yを追加。検証損失が最小の反復に戻します。テスト行は渡しません。

## 学習

交差検証用に、層化交差分割 / stratified_kfold(y,k,乱数種) と 群別交差分割 / group_kfold(数値グループID列,k,乱数種) が使えます。
返り値は k 組の [訓練行番号,テスト行番号]。各行は1回だけテストに出ます。k は2〜100、行数×k は100万以内。
前者は各クラスが k 件以上必要です。後者は同じ対象の反復測定を必ず同じ組に保ちますが、クラス比は調整しません。
前処理の学習と検証集合の抽出は各組の訓練行だけで行います。

設定は [[名前,値],...]、既定なら []。日本語・英語の重複指定はエラーです。
入力と回帰の目的変数は訓練集合の平均・母標準偏差で標準化し、定数列は尺度1。Adamで学習します。

|名前|既定値|制限|
|---|---|---|
|隠れ層 / hidden|[32,16]|8層まで、各1〜2048、空なら線形|
|活性化 / activation|relu|relu または tanh|
|反復数 / epochs|100|1〜10000|
|バッチ / batch|32|1〜512|
|乱数種 / seed|42|非負整数|
|打切り / patience|10|1〜10000、検証ありのみ|
|学習率 / learning_rate|0.003|0超1以下|
|正則化 / l2|0.0001|0〜100、バイアスを除く|

学習履歴 / history(m) は [反復,訓練損失,検証損失] の表。検証なしでは末尾列なし。
訓練は更新中のバッチ平均、検証は反復終了時。分類は交差エントロピー、回帰は標準化空間の平均二乗誤差。
最良反復 / best_epoch(m) は採用した反復番号。

## 評価と配布

- 予測 / predict(m,X) → ラベルまたは元の尺度の回帰値。確率予測 / predict_proba(m,X) はクラス一覧 / classes(m) の順の確率表。
- 評価 / evaluate(m,X,y) → 分類は [正解率,macro F1,混同行列,クラス別表]。行は正解、列は予測。各クラスの行は [ラベル,適合率,再現率,F1,件数]。分母0は0。回帰は [MAE,RMSE,R²]。正解一定のR²は完全一致なら1、それ以外0。
- 保存 / save(m,パス)、読込 / load(パス) は推論用HNN1形式。標準化・クラス順・履歴を含む。32 MiBまで。Adamの状態や外部前処理は含まず、訓練再開用ではありません。
- ONNX書出 / export_onnx(m,パス) は倍精度、opset 17。入力 X [N,列数]。分類は probabilities [N,クラス数] と labels [クラス数]、回帰は Y [N,1]。動作例は ../examples/exchange.jp。モデルと別に学習した前処理器は別途保存してください。
- 解放 / release(m) で使用終了。失敗時は null、次の操作前に エラー / last_error() または エラー情報 / error_info() で原因を確認します。書出先は置換されます。
