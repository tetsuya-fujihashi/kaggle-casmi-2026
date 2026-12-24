# 参考文献

最終提出とローカル評価で使った手法、データ、評価の考え方の文献を、使った場所ごとにまとめた。DOI は2026年12月24日に Crossref で題と掲載誌を確かめた。データとコードのライセンスは [THIRD_PARTY.md](../THIRD_PARTY.md) にある。

## ローカル評価

| 文献 | 使った場所 |
| --- | --- |
| Liu H, et al. MassSpecGym in the Wild: Uncovering and Correcting Evaluation Pitfalls in AI-Driven Molecule Discovery. ICML (2026). [arXiv:2606.19624](https://arxiv.org/abs/2606.19624) | 評価セットを学習から外す理由 |
| Bushuiev R, et al. MassSpecGym: A benchmark for the discovery and identification of molecules. NeurIPS Datasets and Benchmarks (2024). [arXiv:2410.23326](https://arxiv.org/abs/2410.23326) | 構造の重なりを避けた分け方の考え方 |
| Ertl P, Roggo S, Schuffenhauer A. Natural Product-likeness Score and Its Application for Prioritization of Compound Libraries. J. Chem. Inf. Model. 48, 68–74 (2008). [doi:10.1021/ci700286x](https://doi.org/10.1021/ci700286x) | 天然物らしさのスコア。パネル B、T、S の選び方と、DB の値 |
| Bemis GW, Murcko MA. The Properties of Known Drugs. 1. Molecular Frameworks. J. Med. Chem. 39, 2887–2893 (1996). [doi:10.1021/jm9602928](https://doi.org/10.1021/jm9602928) | 骨格（Murcko 骨格）。パネル S を骨格の単位で選ぶ |

## 構造 DB

| 文献 | 使った場所 |
| --- | --- |
| Kim S, et al. PubChem 2025 update. Nucleic Acids Res. 53, D1516–D1525 (2025). [doi:10.1093/nar/gkae1059](https://doi.org/10.1093/nar/gkae1059) | 構造、論文数、特許数、SID の数 |
| Chandrasekhar V, et al. COCONUT 2.0: a comprehensive overhaul and curation of the collection of open natural products database. Nucleic Acids Res. 53, D634–D643 (2025). [doi:10.1093/nar/gkae1063](https://doi.org/10.1093/nar/gkae1063) | 天然物の構造と、天然物 DB への収録 |
| Rutz A, et al. The LOTUS initiative for open knowledge management in natural products research. eLife 11, e70780 (2022). [doi:10.7554/eLife.70780](https://doi.org/10.7554/eLife.70780) | 天然物の構造と報告数 |
| van Santen JA, et al. The Natural Products Atlas 2.0: a database of microbially-derived natural products. Nucleic Acids Res. 50, D1317–D1323 (2022). [doi:10.1093/nar/gkab941](https://doi.org/10.1093/nar/gkab941) | 微生物の天然物の構造 |

## 候補の並べ替え

| 文献 | 使った場所 |
| --- | --- |
| Bushuiev R, et al. MassSpecGym（上と同じ） | FFN（基準モデルの Fingerprint 予測） |
| Goldman S, et al. Annotating metabolite mass spectra with domain-inspired chemical formula transformers. Nat. Mach. Intell. 5, 965–979 (2023). [doi:10.1038/s42256-023-00708-3](https://doi.org/10.1038/s42256-023-00708-3) | MIST（部分式を使う Fingerprint 予測） |
| Wang R-X, Wang R, Coley CW. GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem. arXiv:2606.29161 (2026). [arXiv](https://arxiv.org/abs/2606.29161) | 候補の構造からのスペクトル予測 |
| Li Y, et al. Spectral entropy outperforms MS/MS dot product similarity for small-molecule compound identification. Nat. Methods 18, 1524–1531 (2021). [doi:10.1038/s41592-021-01331-z](https://doi.org/10.1038/s41592-021-01331-z) | ライブラリ照合のエントロピー類似度 |
| Li Y, Fiehn O. Flash entropy search to query all mass spectral libraries in real time. Nat. Methods 20, 1475–1478 (2023). [doi:10.1038/s41592-023-02012-9](https://doi.org/10.1038/s41592-023-02012-9) | 類似分子を探す hybrid search |
| Wolf S, et al. In silico fragmentation for computer assisted identification of metabolite mass spectra. BMC Bioinformatics 11, 148 (2010). [doi:10.1186/1471-2105-11-148](https://doi.org/10.1186/1471-2105-11-148) | 断片スコアの考え方（MetFrag） |
| Ruttkies C, et al. MetFrag relaunched: incorporating strategies beyond in silico fragmentation. J. Cheminform. 8, 3 (2016). [doi:10.1186/s13321-016-0115-9](https://doi.org/10.1186/s13321-016-0115-9) | 断片スコアに知名度を組み合わせる考え方 |
| Watrous J, et al. Mass spectral molecular networking of living microbial colonies. PNAS 109, E1743–E1752 (2012). [doi:10.1073/pnas.1203689109](https://doi.org/10.1073/pnas.1203689109) | スペクトルの似た既知の分子から、未知の分子を推定する考え方 |
| da Silva RR, et al. Propagating annotations of molecular networks using in silico fragmentation. PLoS Comput. Biol. 14, e1006089 (2018). [doi:10.1371/journal.pcbi.1006089](https://doi.org/10.1371/journal.pcbi.1006089) | 類似分子と構造が近い候補を上げる特徴量の先行例 |
| Mundlak Y. On the Pooling of Time Series and Cross Section Data. Econometrica 46, 69–85 (1978). [doi:10.2307/1913646](https://doi.org/10.2307/1913646) | 同じ組成式の候補の平均からの差を特徴量に足す形 |

## DB にない構造の挿入

| 文献 | 使った場所 |
| --- | --- |
| Zhao X, et al. MS-GPT: Rethinking MS/MS De Novo Structure Elucidation as Spectrum-Induced Posterior Querying of a Molecule-Language Model. arXiv:2607.23607 (2026). [arXiv](https://arxiv.org/abs/2607.23607) | 類似分子の構造を組成式に合わせて編集する後処理のコード |

## 構造の処理（全体）

| 文献 | 使った場所 |
| --- | --- |
| RDKit: Open-source cheminformatics. [rdkit.org](https://www.rdkit.org) | 構造の読み込み、互変異性体の正規化、InChIKey、組成式、Fingerprint、骨格。版は採点と同じ2026.03.3 |
| Heller SR, et al. InChI, the IUPAC International Chemical Identifier. J. Cheminform. 7, 23 (2015). [doi:10.1186/s13321-015-0068-4](https://doi.org/10.1186/s13321-015-0068-4) | 一致の判定（InChIKey の先頭14文字） |
| Rogers D, Hahn M. Extended-Connectivity Fingerprints. J. Chem. Inf. Model. 50, 742–754 (2010). [doi:10.1021/ci100050t](https://doi.org/10.1021/ci100050t) | Morgan Fingerprint と Tanimoto |

## コンペと Discussion

| 資料 | 使った場所 |
| --- | --- |
| [Enveda CASMI 2026（Kaggle）](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) | 課題、データ、評価 |
| [Discussion 753662](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/753662)（主催者の回答） | 生成コードのない中間データを使わず、構造 DB を公式ファイルから作り直した |
| [Discussion 761105](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761105)（主催者の回答） | MassSpecGym で学習した公開の重み（GLACIER）を使ってよいこと |
| [Discussion 768119](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/768119)（1位の解法） | README の反省点で、ローカル評価の作り方を比べた（コードは使っていない） |
| [Discussion 743974「All you need is a good ranker」](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743974) | 結果の目視ツールの画面の作り（コードは使っていない） |
