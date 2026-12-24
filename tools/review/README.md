# 結果の目視ツール

ローカル評価の1回分の結果を、分子ごとに見るためのページである。正解が何位だったか、スペクトル、正解と1位の候補の構造、上位25件、前回の実験からの順位の変化を1つの画面に出し、外した理由をタグとメモで残せる。

![見本の記録を開いた画面](images/review_demo.png)

この画面の分子とスペクトルは見本用に作ったもので、競技のデータではない。画面の作りは Kaggle の Discussion「[All you need is a good ranker](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743974)」で共有されたページを参考にした（コードは使っていない）。

## ファイル

| ファイル | 役割 |
| --- | --- |
| `casmi_review.html` | ページ本体。ブラウザで開くだけで動く |
| `build_review.py` | 評価の出力から、ページで開く記録 `review_<run>.json.gz` を作る |
| `make_demo.py` | 見本の記録 `demo/review_demo.json` を作る |
| `demo/review_demo.json` | 見本の記録 |
| `images/review_demo.png` | 見本を開いた画面（上の画像） |

## 見本を開く

1. `casmi_review.html` をブラウザで開く。
2. 「記録を開く」で `demo/review_demo.json` を選ぶ。ファイルを画面に置いても開ける。

左の一覧で分子を選ぶと、右に詳しい情報が出る。上の「class 1」「class 2」で評価の条件を切り替え、「集計」タブでパネルごとの MRR@25 と外した理由の内訳を見る。条件とパネルの意味は [docs/evaluation.md](../../docs/evaluation.md) にある。

## 自分の実験の記録を開く

評価の `casmi_eval.write_outputs`（[pipeline/2_build_eval](../../pipeline/2_build_eval/)）は、実験ごとに review 側の分子だけのレポート `report_<run>.json` と、記録 `records_review_<run>.parquet` を書く。`build_review.py` はこの2つを組み合わせ、候補の組成式と正解との類似度（Tanimoto）を RDKit で計算して、ページ用の記録にまとめる。

```bash
uv run python -I tools/review/build_review.py RUN PREDICTIONS_DIR [--base-dir BASE_PREDICTIONS_DIR] [--out PATH]
```

`--base-dir` に前回の実験の出力フォルダを渡すと、前回の上位25件も並べて見られる。出力先は、指定がなければ `PREDICTIONS_DIR/review_<run>.json.gz` である。lock 側の記録は読まず、lock 側の行が混ざっていたら止まる。

## データの置き場所

開いた記録はブラウザの IndexedDB に、タグとメモは localStorage に残り、どちらも外へは送らない。記録は画面の「このブラウザから消す」で消せる。表示のために、ページは Google Fonts から書体（IBM Plex）を、jsDelivr から構造式を描く SmilesDrawer を読み込む。

## 見本の作り方

`make_demo.py` は、よく知られた植物成分6種（ケルセチン、ルテオリン、イソフェルラ酸、スコポレチン、アピゲニン、ガランギン）を正解に見立て、同じ組成式の異性体を候補に並べる。スペクトルは正確な質量から決まった中性損失を引いて計算し、順位、パネル、候補数、スコアは決めた値を使う。記録は実験の出力と同じ `build_review.build_bundle` を通して作るので、形は本物と同じである。

```bash
uv run python -I tools/review/make_demo.py
```

## テスト

`tests/test_review_tool.py` は、見本が同じ内容に作り直せること、評価の出力から記録を作れて lock 側の分子が入らないこと、ページが単体で開ける形であることを確かめる。

```bash
uv run pytest tests/test_review_tool.py
```

ブラウザでの動きは2026年12月にヘッドレスの Chrome で確かめた。見本を開けること、タグとメモが再読み込みのあとも残ること、集計タブが出ること、スクリプトのエラーが出ないことを見た。
