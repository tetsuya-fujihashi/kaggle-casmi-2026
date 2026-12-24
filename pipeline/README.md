# パイプライン

最終提出（exp069）までの手順を、動かす順にフォルダに分けた。番号の順に、前の段の出力を次の段が読む。

| 順 | フォルダ | すること | 動かす場所 | 目安 |
| ---: | --- | --- | --- | --- |
| 1 | [1_build_db](1_build_db/) | 公式ファイルを取得し、構造 DB（DB v2）を作る | 手元 | 入力の表573秒、Map 1,336秒、Reduce 499秒 |
| 2 | [2_build_eval](2_build_eval/) | train からローカル評価のデータを作る | Kaggle か手元 | 手元の Mac で574秒 |
| 3 | [3_prepare_models](3_prepare_models/) | MIST と MS-GPT のコードを、Kaggle Dataset の形に取り出す | 手元 | GitHub からの取得だけ |
| 4 | [4_train](4_train/) | FFN と MIST を学習する | Kaggle（GPU T4） | FFN 約1時間22分、MIST 約4時間13分 |
| 5 | [5_submission](5_submission/) | テストの分子ごとに25件を出す | Kaggle（GPU T4） | 約2時間25分 |

時間は2026年12月の実行のものである。手元は Apple シリコンの Mac で測った。

## どこまで動かせるか

| 段 | 動かせるか | 理由 |
| --- | --- | --- |
| 1〜4 | 動かせる | 必要なものは公式の配布物、コンペのデータ、このリポジトリのコードだけ |
| 5 | 最後までは動かない | 並べ替えと挿入の判定の係数（Kaggle Dataset `casmi26-exp050-model`、`casmi26-exp054-model`）を入れていない |

係数は前の実験で計算した特徴量を使って、実験ごとのスクリプトで学習した。そのスクリプトは多くの実験の出力に頼っていて、このリポジトリだけでは動かないので含めていない。提出のノートブックの中にある学習用の関数は、提出のときに使ったものとそのまま同じである。

PubChem は配布ファイルを定期的に入れ替えるので、いま取得するとコンペで使った2026-12-06 のものより新しいファイルになる。構造の数と知名度の値は少し変わる。

## 準備

Python 3.11 と [uv](https://docs.astral.sh/uv/) を使う。リポジトリの一番上で次を実行すると、`.venv` に必要なパッケージが入る。

```bash
uv sync
```

コンペのデータ（train.parquet と test.parquet）は、コンペのルールに同意してから Kaggle で取得し、`data/` に置く。このリポジトリには入っていない。

```bash
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data
```

Kaggle で動かす段は各フォルダの `kernel-metadata.json` と、スクリプトが書く `dataset-metadata.json` の `<kaggle-username>` を自分の名前に書き換えてから、Kaggle CLI で送る。

## 1 構造 DB を作る

```bash
.venv/bin/python -I pipeline/1_build_db/download_sources.py
.venv/bin/python -I pipeline/1_build_db/build_inputs.py
.venv/bin/python -I pipeline/1_build_db/build_db_v2.py all
kaggle datasets create -p data/inputs/casmi-db-v2-reduce --dir-mode zip
```

`download_sources.py` は PubChem、COCONUT、LOTUS、NPAtlas の公式ファイルを `data/external/` に取得し、配布元のチェックサムで確かめる。`build_inputs.py` は PubChem の表から化合物を絞り、知名度（論文数、特許数、SID の数）を数えて、DB の入力を作る。`build_db_v2.py` は `build_db.py` の Map と Reduce を1台で動かし、`data/inputs/casmi-db-v2-reduce/` に Kaggle Dataset の形で書く。できた DB は約9,018万構造、8.07 GB だった。入力の表を作るときに、メモリを最大で約37 GB 使った。

## 2 ローカル評価のデータを作る

Kaggle では `pipeline/2_build_eval` を Kaggle CLI で送り（`kaggle kernels push -p pipeline/2_build_eval`）、出力から Kaggle Dataset `casmi-eval-v1` を作る。手元で作るときは `casmi_eval.py` の `Config` の `train_path` と `out_dir` を書き換えて実行する。中身は [docs/evaluation.md](../docs/evaluation.md) にある。

## 3 MIST と MS-GPT のコードを用意する

```bash
.venv/bin/python -I pipeline/3_prepare_models/prepare_sources.py
kaggle datasets create -p data/inputs/casmi-mist-v1 --dir-mode zip
kaggle datasets create -p data/inputs/casmi-msgpt-v1 --dir-mode zip
```

GitHub から固定したコミットのコードを取得し、コンペで使ったコードとハッシュが同じかを確かめてから、`src/` とライセンスの文書だけを残す。

## 4 FFN と MIST を学習する

`4_train/ffn`、`4_train/mist_cache`、`4_train/mist` の順に、Kaggle で動かす（`mist` は `mist_cache` の出力を読む）。ノートブックの先頭に、Package Manager に登録する行と、学習の結果を確かめる条件が書いてある。最終提出の重みは評価用の構造も学習に入れたものである。

## 5 提出する

`5_submission/casmi26-exp069.ipynb` を Kaggle で動かす。入力は `kernel-metadata.json` の10個で、上の段の出力のほかに、係数の2つの Dataset と、GLACIER の公開の重み（Kaggle Dataset `ahmedberatozer/casmi26-glacier`、公式の重みとビット単位で同じ）を使う。

## テスト

```bash
uv run pytest
```

全件の train を使うテストは環境変数を付けたときだけ動く。

| 環境変数 | テスト | 手元の Mac での時間 |
| --- | --- | --- |
| `CASMI_DB_FULL_TRAIN_TEST=1` | `tests/test_build_db.py` の全件のテスト2つ | 66秒と563秒 |
| `CASMI_EVAL_FULL_TEST=1` | `tests/test_casmi_eval.py` の全件のテスト2つ（評価データを作り直して確かめる） | 576秒 |

MIST の学習の設定を確かめるテストは、`prepare_sources.py` の出力を読む。場所が違うときは `CASMI_MIST_DATASET` で指定する。
