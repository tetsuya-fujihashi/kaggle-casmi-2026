# 使った外部のデータ、モデル、コード

このリポジトリ自身のコードは MIT ライセンスである（[LICENSE](LICENSE)）。下の外部のものはこのリポジトリに含めず、それぞれの配布元から取得して使う。ライセンスは2026年12月に配布元のページで確かめたものである。論文は [docs/references.md](docs/references.md) にある。

## コンペのデータ

| もの | 使い方 | ライセンス | 取得の仕方 |
| --- | --- | --- | --- |
| [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) の train.parquet と test.parquet | 学習、ローカル評価、構造 DB の一部 | CC BY-NC 4.0 | コンペのルールに同意して Kaggle から取得する。ルールで再配布が禁じられているので、このリポジトリには入れていない |

## 構造 DB の材料

| もの | 使い方 | ライセンス | 配布元 |
| --- | --- | --- | --- |
| PubChem（Compound Extras、2026-12-06） | 構造、論文数、特許数、SID の数 | NCBI のデータ利用方針に従う | [ftp.ncbi.nlm.nih.gov](https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/) |
| COCONUT（2026-11） | 天然物の構造 | CC0 1.0 | [coconut.naturalproducts.net](https://coconut.naturalproducts.net/) |
| LOTUS（2026-04-13） | 天然物の構造と報告数 | CC BY 4.0 | [Zenodo 19360665](https://zenodo.org/records/19360665) |
| NPAtlas（2024-09） | 微生物の天然物の構造 | CC BY-NC 4.0 | [npatlas.org](https://www.npatlas.org/) |

取得とチェックサムの確認は [pipeline/1_build_db/download_sources.py](pipeline/1_build_db/download_sources.py) が行う。

## モデルとコード

| もの | 使い方 | ライセンス | 配布元 |
| --- | --- | --- | --- |
| MassSpecGym | FFN（基準モデルの Fingerprint 予測）の作り。train で学習し直した | MIT | [pluskal-lab/MassSpecGym](https://github.com/pluskal-lab/MassSpecGym) |
| MIST | Fingerprint 予測。コードだけを使い、train で最初から学習した | MIT | [coleygroup/MIST](https://github.com/coleygroup/MIST)（コミット 48e339b） |
| GLACIER（ms-pred） | 候補の構造からのスペクトル予測。MassSpecGym で学習した公開の重みを使った | MIT | [coleygroup/ms-pred](https://github.com/coleygroup/ms-pred)。重みは Kaggle Dataset `ahmedberatozer/casmi26-glacier` から読み、公式の重みとビット単位で同じことを確かめた |
| MS-GPT | 類似分子の構造を組成式に合わせて編集する後処理のコードだけ。重みは使っていない | Apache-2.0 | [VIKI623/MS-GPT](https://github.com/VIKI623/MS-GPT)（コミット ec032f8） |
| ms_entropy 1.5.3 | エントロピー類似度と hybrid search | MIT | [PyPI](https://pypi.org/project/ms-entropy/) |
| RDKit 2026.03.3 | 構造の処理全般。天然物らしさは RDKit Contrib の NP_Score で計算した | BSD-3-Clause | [rdkit.org](https://www.rdkit.org) |

MIST と MS-GPT のコードは、提出のノートブックがインターネットなしで読めるよう、Kaggle Dataset にして添付する。コミットを固定してコードを取り出し、コンペで使ったものと同じかをハッシュで確かめるのは [pipeline/3_prepare_models/prepare_sources.py](pipeline/3_prepare_models/prepare_sources.py) である。ライセンスの文書は取り出したフォルダにそのまま残す。

主催者は MassSpecGym で学習した公開の重みの利用を認めていた（Discussion 761105）。NIST とそこから作った重み、ほかの参加者が自分で学習して共有した重み、公開ノートブックの構成は使っていない。

## Python のパッケージ

[pyproject.toml](pyproject.toml) に書いたものを pip か uv で入れる。主なものは numpy（BSD-3-Clause）、polars（MIT）、pyarrow（Apache-2.0）、PyTorch（BSD-3-Clause）、PyTorch Lightning と torchmetrics（Apache-2.0）、numba と scipy（BSD-2/3-Clause）、einops（MIT）である。

## 結果の目視ツール

| もの | 使い方 | ライセンス | 配布元 |
| --- | --- | --- | --- |
| SmilesDrawer 2.1.7 | 構造式を描く。ページを開いたときに読み込む | MIT | [jsDelivr](https://cdn.jsdelivr.net/npm/smiles-drawer@2.1.7/) |
| IBM Plex Sans JP、IBM Plex Mono | 画面の書体。ページを開いたときに読み込む | SIL Open Font License 1.1 | [Google Fonts](https://fonts.google.com/) |

画面の作りは Kaggle の Discussion「All you need is a good ranker」（743974）で共有されたページを参考にした。コードは使っていない。
