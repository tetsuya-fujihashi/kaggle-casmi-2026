# Enveda CASMI 2026：MS/MS スペクトルから分子の構造を当てる

Kaggle のコンペ「Enveda CASMI 2026」で、最終提出に使った解法のコードと記録である。

作者：Tetsuya Fujihashi（[Kaggle のプロフィール](https://www.kaggle.com/ujihash)）

## Summary

This repository holds my final solution to the Kaggle competition [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra). For each unknown molecule, given its tandem mass spectra (MS/MS), up to 25 candidate structures are ranked and scored by MRR@25. The final submission scored 0.358 on the private leaderboard (0.391 public) and placed 3,887th of 7,425 teams.

- The local evaluation was built before the models. Four evaluation sets were cut from the training data, and reference spectra and database entries were removed to imitate the three classes of test molecules. Changes were adopted on held-out molecules with paired bootstrap intervals and rules written before each experiment.
- The structure database is reproducible. About 90.18 million structures were rebuilt with my own code from the official PubChem, COCONUT, LOTUS and NPAtlas files.
- Candidates are ranked in two stages, then rescued. 21 features (FFN and MIST fingerprint predictions, GLACIER spectrum prediction, fragmentation, library matching, analog similarity, popularity) feed a linear softmax ranker with two weight sets, mixed by the predicted probability that the molecule has public reference spectra (class 1). In parallel, analog structures are edited toward the predicted formulas to make candidates outside the database. These edits and the candidates dropped by the pre-filter are inserted at fixed ranks.
- Looking back: the first-place solution's local evaluation was very instructive, especially its check that every model's score falls to chance when each spectrum is swapped with that of another molecule of similar mass; our team of three could not align on one local evaluation standard, which kept communication thin; and starting from a high-scoring public notebook made causes hard to isolate and left little room for my own ideas, and I leaned too heavily on LLMs.

The rest of this README and the documents are in Japanese. The 69 experiments are listed in [docs/experiments.md](docs/experiments.md).

## 結果

| 項目 | 値 |
| --- | --- |
| 最終提出 | exp069 |
| Private | 0.358 |
| Public | 0.391 |
| 順位 | 7,425チーム中3,887位 |

## 課題

| 項目 | 中身 |
| --- | --- |
| 入力 | 未知の分子の MS/MS（1分子に1〜16本） |
| 出力 | 構造（SMILES）を確からしい順に最大25件 |
| 評価 | MRR@25。一致は、互変異性体をそろえた InChIKey の先頭14文字で見る（立体は問わない） |
| テスト | 約400分子、約1,500スペクトル。すべて Bruker timsTOF で測定。Public が約31%、Private が約69% |
| 分子の種類 | class 1 は公開スペクトルがある。class 2 はスペクトルがないが PubChem か COCONUT にある。class 3 は PubChem にない。割合は非公開 |
| 学習データ | 11のライブラリを寄せ集めた約254万スペクトル、約27.4万構造。装置も前処理もばらばら |
| 提出 | Kaggle のノートブックで、インターネットは使えない。公開の外部データとモデルは使える |

## 解法

![最終提出の推論の流れ](docs/images/pipeline.svg)

構造 DB から中性質量で候補を集め、2段の線形モデルで並べる。1段目は11個の特徴量で並べ、その上位60件で GLACIER の予測スペクトルを計算し、2段目は21個の特徴量で並べる。並行して、スペクトルの似た既知の分子の構造を MS-GPT の後処理で編集し、DB にない構造を作る。最後に、編集した構造と、絞り込みで落ちた DB の候補を、3位、10位、11位、12位に挿入する。くわしくは [docs/solution.md](docs/solution.md) にある。

## 工夫したこと

1. 2026年11月にパイプラインを作り直したとき、モデルより先にローカル評価を作った。Public は約124分子でしか測られないので、採否は主にローカル評価で決めた。train から本番に似た4つの評価セット（5,125構造）を切り出し、参照スペクトルと DB の登録を消して class 1〜3 を再現した。評価用の分子は中身を見てよい目視用と、差を測るだけの判定用に分け、採用の決まりは実験の前に設計書に書いた。中身は [docs/evaluation.md](docs/evaluation.md) にある。
2. 構造 DB を公式ファイルから作り直した。最初は Kaggle で公開されていたデータセットを DB の材料にしていたが、その一部には作り方のコードがなく、主催者は再現できない中間データは失格になりうると答えていた。そこで、PubChem、COCONUT、LOTUS、NPAtlas の公式ファイルから、約9,018万構造の DB を自分のコードで作り直した。取得、チェックサムの確認、DB の作成までを [pipeline/1_build_db](pipeline/1_build_db/) で再現できる。
3. class によって重みを替えた。ライブラリ照合（train にある同じ構造の参照スペクトルとの類似度）の値は、class 1 と class 2 で意味が逆になる。そこで、class 1 用と class 2 用の2組の重みを学習し、class 1 である確率で混ぜた。ローカル評価の class 1 の条件で +0.123（95%区間 +0.067〜+0.184）上がった。
4. 結果を目視するツールを作った。ローカル評価の結果を分子ごとに、正解の順位、スペクトル、正解と1位の候補の構造、前回の実験からの順位の変化を1つの画面で見て、タグとメモを残せる。下の画面は作り物の見本データである。使い方は [tools/review/README.md](tools/review/README.md) にある。

![結果の目視ツール（見本データ）](tools/review/images/review_demo.png)

## 反省点

1. ローカル評価の作り方。今回は train から本番に似た4つの評価セットを切り出し、参照スペクトルと DB の登録を消して class 1〜3 を再現して評価を作ったが、[1位の解法](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/768119)の評価は大変参考になった。1位の解法では、スペクトルを質量の近い別の分子のものと入れ替えて採点し、スコアが偶然の水準まで下がることを、どのモデルでも採用の条件にしていた。こうすると、スペクトルを見ずに知名度などで当てているモデルを見分けられる。自分の評価には、この確認がなかった。
2. チームでの進め方。チーム3人で参加したが、密なコミュニケーションが取れなかった。これは、ローカル評価の基準をチーム内でそろえられなかったことが原因である。
3. 自分のアイデアを入れられなかった。コンペの初めから、スコアの高い公開ノートブックをベースに進めていたためである。パイプラインが複雑で、実験の結果が変わった原因を切り分けられず、自分のアイデアを出す思考も凝り固まってしまった。また、LLM にも頼りきりになった。

## リポジトリの構成

```text
README.md            この文書
THIRD_PARTY.md       使った外部のデータ、モデル、コードとライセンス
docs/                解法の詳細、ローカル評価、実験の一覧、参考文献
pipeline/            DB の作成 → 評価データ → モデルのコード → 学習 → 提出
  1_build_db/        構造 DB（DB v2）を公式ファイルから作る
  2_build_eval/      ローカル評価のデータを作り、予測を採点する
  3_prepare_models/  MIST と MS-GPT のコードを取り出す
  4_train/           FFN と MIST の学習（Kaggle のノートブック）
  5_submission/      最終提出のノートブック（exp069）
tools/review/        結果を目視するページと、記録の作り方
tests/               上のコードのテスト
```

## 動かし方

Python 3.11 と [uv](https://docs.astral.sh/uv/) を使う。

```bash
uv sync
uv run pytest
```

テストは小さな作り物のデータで動き、コンペのデータは要らない。全件の train を使うテストと手順は [pipeline/README.md](pipeline/README.md) にある。

| 段 | 動かせるか |
| --- | --- |
| 構造 DB、ローカル評価のデータ、FFN と MIST の学習 | 動かせる。コンペのデータは Kaggle でルールに同意してから取得する |
| 最終提出のノートブック | 最後までは動かない。並べ替えと判定の係数は、前の実験の出力から学習したもので、このリポジトリに入れていない |
| 結果の目視ツール | ブラウザで開くだけで動く。見本データつき |

コンペのデータと、それを使った出力（DB、評価データ、重み、係数、予測）は入れていない。コンペのデータはルールで再配布が禁じられている。

## AI の利用

方針は自分で決め、ドキュメントの作成やコーディングなどには LLM を使った。

## ライセンス

このリポジトリのコードは MIT ライセンスである（[LICENSE](LICENSE)）。使った外部のデータ、モデル、コードと、そのライセンスは [THIRD_PARTY.md](THIRD_PARTY.md) に、論文は [docs/references.md](docs/references.md) にある。
