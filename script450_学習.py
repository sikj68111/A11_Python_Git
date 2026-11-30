# scrip450_学習
import datetime
import inspect
import time
import numpy as np
import pandas as pd
import pprint
import os

_分割結果 = os.path.basename(__file__).split("_", 1)
scriptname = _分割結果[0]
script処理名 = _分割結果[1][:-3]


# 既存の共通モジュールからのインポート
from script400_ファイル入出力 import (
    入力PICKLEの読み込み_script400,
    出力ファイルの書き込み_script400,
)
import script904_共通グローバル変数_定義 as g

import script903_gという名前でimportしてgドットをグローバル変数とするための中身は空のスクリプト as g
from script904_共通グローバル変数_定義 import GLOBAL_HENSU_TEIGI_script904

# スクリプト名取得（ログ出力用）


def CVのBEST学習サイクル数を辞書に保存する関数(
    目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, CV_best_iteration, CV_best_iteration_dict_file_path
):
    # # cvbooster のbest学習サイクル数 を CV_best_iteration_dict に保存する
    # cv なしで train のみ実行時に 直近の CV_best_iteration を読みこんで num_boost_round にセットする
    # early_stopping なしにすれば 指定回数学習する
    # でも script450 を 学習_テスト_mode is True で実行するときは何か仕様を変更しているはずなので
    # CV は毎回にやった方が良いので 確認用に使う
    # # CV_best_iteration 辞書 はここでしか使わないのでローカル変数で良い
    CV_best_iteration_dict = {}
    if os.path.exists(CV_best_iteration_dict_file_path):
        CV_best_iteration_dict = 入力PICKLEの読み込み_script400(CV_best_iteration_dict_file_path)
    else:
        # 初回は空の辞書を pkl に保存
        出力ファイルの書き込み_script400(CV_best_iteration_dict, CV_best_iteration_dict_file_path)
    # # cvbooster のbest学習サイクル数 を CV_best_iteration_dict に保存する
    key_dict = 目的_mode + OBJECTIVE_mode + 芝ダート_mode + クラス_mode
    CV_best_iteration_dict[key_dict] = CV_best_iteration
    print(scriptname, "")
    print(scriptname, "CV_best_iteration:", key_dict, CV_best_iteration)
    print(scriptname, "")
    # 更新した辞書を保存
    出力ファイルの書き込み_script400(CV_best_iteration_dict, CV_best_iteration_dict_file_path)


def 重み付け配列と目的変数を準備する関数(X, y, 目的_mode, OBJECTIVE_mode, 芝ダート_mode):
    """
    # 目的関数(OBJECTIVE_mode)と芝ダート(芝ダート_mode)に基づいて、
    # 学習用の重み付け配列(weight)と、(必要に応じて)二値化された目的変数を準備する。
    """
    print("")
    start_time = time.perf_counter()
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    weight_array = None
    y_out = y.copy()

    if OBJECTIVE_mode == "2":
        if 芝ダート_mode in ("1", "2"):
            # ダート/芝 二値モデル用重み付け (1:8, 2:4, 3:1, 4:1, else:1)
            # 2026/11/13 1:3 2:2 3:2 4:1 else:1 へ変更
            weight_array = np.where(
                y["目的変数"].values == 1,
                3,
                np.where(
                    y["目的変数"].values == 2,
                    2,
                    np.where(y["目的変数"].values == 3, 2, np.where(y["目的変数"].values == 4, 1, 1)),
                ),
            )
            # 二値分類用にラベルを 0/1 に変換
            y_out["目的変数"] = np.where(y["目的変数"].values == 0, 0, 1)

    elif OBJECTIVE_mode == "4":
        if 芝ダート_mode in ("1", "2"):
            # ダート/芝 二段階モデル: 着順に基づく重み (1:16, 2:8 3:4 4:2, else:1)
            # 2026/08/10 1:2 2:2 3:2 4:1 else:1 へ変更
            weight_array = np.where(
                y["目的変数"].values == 1,
                2,
                np.where(
                    y["目的変数"].values == 2,
                    2,
                    np.where(y["目的変数"].values == 3, 2, np.where(y["目的変数"].values == 4, 1, 1)),
                ),
            )
            # 二値分類用にラベルを 0/1 に変換
            y_out["目的変数"] = np.where(y["目的変数"].values == 0, 0, 1)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return weight_array, y_out


def 学習モデルのパラメータを設定する関数(
    目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, ハイパーパラメータ_可変値
):

    train_params = {}

    num_threads = -1

    # 全OBJECTIVE_mode・芝ダート_modeで共通のパラメータ（チューニング対象外）
    共有_train_params = {
        "task": "train",  # タスクを訓練に設定
        "verbose": -1,
        "verbosity": -1,
        "boosting_type": "gbdt",  # gbdt dart
        # 2024/06/15 よっしーの私的空間 LightGBMでOptunaを使用するときの再現性確保について
        # https://book-read-yoshi.hatenablog.com/entry/2021/03/22/lightgbm_optuna_deterministic
        "deterministic": True,  # 再現性確保用のパラメータ
        "force_row_wise": True,  # 再現性確保用のパラメータ
        "device": "cpu",  # gpu(RTX3060) が cpu より2割程度速いが、再現性確保のため cpu にする
        "gpu_use_dp": True,
        # "max_depth": 3,  # -1
        "max_bin": 253,  # 253 511 def 255
        "seed": 868,  # 868 def None
        # # 並列処理を最適化
        "num_threads": num_threads,
    }

    # LightGBM専用パラメーター設定
    match OBJECTIVE_mode:
        case "1":
            print(" OBJECTIVE_mode :", OBJECTIVE_mode, "  回帰")
            if 芝ダート_mode in ("1"):
                print(" 芝ダート_mode :", 芝ダート_mode, "  芝")
                train_params = {
                    **共有_train_params,
                    "objective": "regression",  # 回帰
                    "metric": "rmse",
                    # # ここから optuna tune 項目（個別チューニング対象）
                    "lambda_l1": 0.0,  # (1.0は 2026/05/14性能悪化)
                    "lambda_l2": 0.001,  # 0.001 という極小値にすると、性能をほとんど変えずに数値的な不安定さを緩和できるかも。
                    "num_leaves": 63,  # 31 -> 15 (2026/06/24 過学習防止策)TrainとValidのギャップが最小になる
                    "feature_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_freq": 5,  # 0 -> 5 (2026/05/14採用)
                    "feature_pre_filter": False,  # False　min_data_in_leafをチューニングする時はFalseにする
                    "min_data_in_leaf": 1000,  # 20 -> 3000 (2026/06/24 過学習防止策)TrainとValidのギャップが最小になる
                    "learning_rate": 0.0123,  # 2026/05/28 0.0123→0.02 回帰モデルが上限打ち切りになっていたため引き上げ
                    # # ここまで optuna tune 項目（個別チューニング対象）
                }
            elif 芝ダート_mode in ("2"):
                print(" 芝ダート_mode :", 芝ダート_mode, "  ダート")
                train_params = {
                    **共有_train_params,
                    "objective": "regression",  # 回帰
                    "metric": "rmse",
                    # # ここから optuna tune 項目（個別チューニング対象）
                    "lambda_l1": 0.0,  # (1.0は 2026/05/14性能悪化)
                    "lambda_l2": 0.001,  # 0.001 という極小値にすると、性能をほとんど変えずに数値的な不安定さを緩和できるかも。
                    "num_leaves": 63,  # 127 -> 15 (2026/06/24 過学習防止策)TrainとValidのギャップが最小になる
                    "feature_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_freq": 5,  # 0 -> 5 (2026/05/14採用)
                    "feature_pre_filter": False,  # False　min_data_in_leafをチューニングする時はFalseにする
                    "min_data_in_leaf": 1000,  # 20 -> 2000 (2026/06/24 過学習防止策)TrainとValidのギャップが最小になる
                    "learning_rate": 0.0123,  # 2026/05/28 0.0123→0.02 回帰モデルが上限打ち切りになっていたため引き上げ
                    # # ここまで optuna tune 項目（個別チューニング対象）
                }
        case "2":
            print(" OBJECTIVE_mode :", OBJECTIVE_mode, "  2値")
            if 芝ダート_mode in ("1"):
                print(" 芝ダート_mode :", 芝ダート_mode, "  芝")
                train_params = {
                    **共有_train_params,
                    "objective": "binary",  # 2値
                    # "metric": "binary_logloss",
                    "metric": "auc",  # 評価指標はAUC（偏りがあっても評価しやすい）
                    "is_unbalance": False,  # 手動重み(train_weight)を使用するためFalseにする(重複補正回避)
                    # # "scale_pos_weight": (len(y_train) - sum(y_train)) / sum(y_train),  # クラス重みの自動計算
                    # # ここから optuna tune 項目（個別チューニング対象）
                    "lambda_l1": 0.0,  # (1.0は 2026/05/14性能悪化)
                    "lambda_l2": 0.001,  # 0.001 という極小値にすると、性能をほとんど変えずに数値的な不安定さを緩和できるかも。
                    "num_leaves": 7,  # 127 -> 15 (2026/06/24 過学習防止策)TrainとValidのギャップが最小になる
                    "feature_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_freq": 5,  # 0 -> 5 (2026/05/14採用)
                    "feature_pre_filter": False,  # False　min_data_in_leafをチューニングする時はFalseにする
                    "min_data_in_leaf": 1000,  # 20 -> 4000 (2026/06/21 過学習防止策)
                    "learning_rate": 0.0123,  # default = 0.1 精度に影響大きい 小さい程精度が上がる
                    # # ここまで optuna tune 項目（個別チューニング対象）
                }
            elif 芝ダート_mode in ("2"):
                print(" 芝ダート_mode :", 芝ダート_mode, "  ダート")
                train_params = {
                    **共有_train_params,
                    "objective": "binary",  # 2値
                    # "metric": "binary_logloss",
                    "metric": "auc",  # 評価指標はAUC（偏りがあっても評価しやすい）
                    "is_unbalance": False,  # 手動重み(train_weight)を使用するためFalseにする(重複補正回避)
                    # # "scale_pos_weight": (len(y_train) - sum(y_train)) / sum(y_train),  # クラス重みの自動計算
                    # # ここから optuna tune 項目（個別チューニング対象）
                    "lambda_l1": 0.0,  # (1.0は 2026/05/14性能悪化)
                    "lambda_l2": 0.001,  # 0.001 という極小値にすると、性能をほとんど変えずに数値的な不安定さを緩和できるかも。
                    "num_leaves": 7,  # 127 -> 7 (2026/06/21 過学習防止策)
                    "feature_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_freq": 5,  # 0 -> 5 (2026/05/14採用)
                    "feature_pre_filter": False,  # False　min_data_in_leafをチューニングする時はFalseにする
                    "min_data_in_leaf": 1000,  # 20 -> 4000 (2026/06/21 過学習防止策)
                    "learning_rate": 0.0123,  # default = 0.1 精度に影響大きい 小さい程精度が上がる
                    # # ここまで optuna tune 項目（個別チューニング対象）
                }

        case "3":
            print(" OBJECTIVE_mode :", OBJECTIVE_mode, "  ランク")
            # ラベルゲイン_list = [""] * 20
            # for i in range(1, 21):
            #     ラベルゲイン_list[i - 1] = (3**i) - 3
            # print(scriptname, "ランカー ラベルゲイン_list", ラベルゲイン_list)
            if 芝ダート_mode in ("1"):
                print(" 芝ダート_mode :", 芝ダート_mode, "  芝")
                train_params = {
                    **共有_train_params,
                    "objective": "lambdarank",  # lambdarank
                    # "metric": を指定しないと optuna で "metric": "binary_logloss" と判定されて落ちる
                    "metric": ["ndcg"],
                    #
                    # # 以下は指定なしでも規定値が適用される
                    #
                    # # # gpu でRACEID2 を説明変数にするとはmax_bin<=255の制限にかかる
                    "max_depth": -1,  # 3 -> -1
                    # ランカー専用パラメータ
                    # 2026/11/19 学習の勾配そのものを変えます。
                    # 各レースで勾配計算に入れる上位を10頭→3頭や1頭に狭めると性能悪化したので、10頭に戻す
                    "lambdarank_truncation_level": 10,  # 2026/11/19 10 -> 3 -> 10  # def 20
                    # 2026/11/19 early_stoppingが、2位や3位の評価に惑わされて早期終了してしまったので、1位のみに戻す
                    "ndcg_eval_at": [1],  # 2025/02/13 [1] -> 2026/11/18 [1,2,3] -> 2026/11/19 [1]
                    # "is_unbalance": False,  # 手動重み(train_weight)を使用するためFalseにする
                    # "label_gain": ラベルゲイン_list,  # 2025/08/23
                    # "path_smooth": 0.1,
                    # ここから optuna tune 項目（個別チューニング対象）
                    "lambda_l1": 0.1,  # (1.0は 2026/05/14性能悪化)
                    "lambda_l2": 0.001,  # 0.001 という極小値にすると、性能をほとんど変えずに数値的な不安定さを緩和できるかも。
                    "num_leaves": 63,  # 15 -> 63 (ランク学習は順序関係を学ぶため表現力が必要)
                    "feature_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_freq": 5,  # 0 -> 5 (2026/05/14採用)
                    "feature_pre_filter": False,  # False　min_data_in_leafをチューニングする時はFalseにする
                    "min_data_in_leaf": 20,  # 20 -> 20 (ランク学習はquery単位の順位比較のため)
                    "learning_rate": 0.0123,  # 0.00321,  default = 0.1 精度に影響大きい 小さい程精度が上がる
                    # # ここまで optuna tune 項目（個別チューニング対象）
                }
            elif 芝ダート_mode in ("2"):
                print(" 芝ダート_mode :", 芝ダート_mode, "  ダート")
                train_params = {
                    **共有_train_params,
                    "objective": "lambdarank",  # lambdarank
                    # "metric": を指定しないと optuna で "metric": "binary_logloss" と判定されて落ちる
                    "metric": ["ndcg"],
                    #
                    # # 以下は指定なしでも規定値が適用される
                    #
                    # # # gpu でRACEID2 を説明変数にするとはmax_bin<=255の制限にかかる
                    "max_depth": -1,  # 3 -> -1
                    # ランカー専用パラメータ
                    # 2026/11/19 学習の勾配そのものを変えます。
                    # 各レースで勾配計算に入れる上位を10頭→3頭や1頭に狭めると性能悪化したので、10頭に戻す
                    "lambdarank_truncation_level": 10,  # 2026/11/19 10 -> 3 -> 10  # def 20
                    # 2026/11/19 early_stoppingが、2位や3位の評価に惑わされて早期終了してしまったので、1位のみに戻す
                    "ndcg_eval_at": [1],  # 2025/02/13 [1] -> 2026/11/18 [1,2,3] -> 2026/11/19 [1]
                    # "label_gain": ラベルゲイン_list,  # 2025/08/23
                    # "path_smooth": 0.1,
                    # # ここから optuna tune 項目（個別チューニング対象）
                    "lambda_l1": 0.1,  # (1.0は 2026/05/14性能悪化)
                    "lambda_l2": 0.001,  # 0.001 という極小値にすると、性能をほとんど変えずに数値的な不安定さを緩和できるかも。
                    "num_leaves": 63,  # 5 -> 63 (ランク学習は順序関係を学ぶため表現力が必要)
                    "feature_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_freq": 5,  # 0 -> 5 (2026/05/14採用)
                    "feature_pre_filter": False,  # False　min_data_in_leafをチューニングする時はFalseにする
                    "min_data_in_leaf": 20,  # 1000 -> 20 (ランク学習はquery単位の順位比較のため)
                    "learning_rate": 0.0123,  # 0.00321,  default = 0.1 精度に影響大きい 小さい程精度が上がる
                    # # ここまで optuna tune 項目（個別チューニング対象）
                }
        case "4":
            print(" OBJECTIVE_mode :", OBJECTIVE_mode, "  2値")
            if 芝ダート_mode in ("1"):
                print(" 芝ダート_mode :", 芝ダート_mode, "  芝")
                train_params = {
                    **共有_train_params,
                    "objective": "binary",  # 2値
                    # "metric": "binary_logloss",
                    "metric": "auc",  # 評価指標はAUC（偏りがあっても評価しやすい）
                    "is_unbalance": False,  # 手動重み(train_weight)を使用するためFalseにする(重複補正回避)
                    # # "scale_pos_weight": (len(y_train) - sum(y_train)) / sum(y_train),  # クラス重みの自動計算
                    # # ここから optuna tune 項目（個別チューニング対象）
                    "lambda_l1": 0.0,  # (1.0は 2026/05/14性能悪化)
                    "lambda_l2": 0.001,  # 0.001 という極小値にすると、性能をほとんど変えずに数値的な不安定さを緩和できるかも。
                    "num_leaves": 31,  # 127 -> 15 (2026/06/24 過学習防止策)TrainとValidのギャップが最小になる
                    "feature_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_freq": 5,  # 0 -> 5 (2026/05/14採用)
                    "feature_pre_filter": False,  # False　min_data_in_leafをチューニングする時はFalseにする
                    "min_data_in_leaf": 20,  # 20 -> 4000 (2026/06/21 過学習防止策)
                    "learning_rate": 0.0123,  # default = 0.1 精度に影響大きい 小さい程精度が上がる
                    # # ここまで optuna tune 項目（個別チューニング対象）
                }
            elif 芝ダート_mode in ("2"):
                print(" 芝ダート_mode :", 芝ダート_mode, "  ダート")
                train_params = {
                    **共有_train_params,
                    "objective": "binary",  # 2値
                    # "metric": "binary_logloss",
                    "metric": "auc",  # 評価指標はAUC（偏りがあっても評価しやすい）
                    "is_unbalance": False,  # 手動重み(train_weight)を使用するためFalseにする(重複補正回避)
                    # # "scale_pos_weight": (len(y_train) - sum(y_train)) / sum(y_train),  # クラス重みの自動計算
                    # # ここから optuna tune 項目（個別チューニング対象）
                    "lambda_l1": 0.0,  # (1.0は 2026/05/14性能悪化)
                    "lambda_l2": 0.001,  # 0.001 という極小値にすると、性能をほとんど変えずに数値的な不安定さを緩和できるかも。
                    "num_leaves": 31,  # 127 -> 15 (2026/06/24 過学習防止策)TrainとValidのギャップが最小になる
                    "feature_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_fraction": 0.8,  # 1.0 -> 0.8 (2026/05/14採用)
                    "bagging_freq": 5,  # 0 -> 5 (2026/05/14採用)
                    "feature_pre_filter": False,  # False　min_data_in_leafをチューニングする時はFalseにする
                    "min_data_in_leaf": 20,  # 20 -> 4000 (2026/06/21 過学習防止策)
                    "learning_rate": 0.0123,  # default = 0.1 精度に影響大きい 小さい程精度が上がる
                    # # ここまで optuna tune 項目（個別チューニング対象）
                }
        case _:
            raise ValueError("OBJECTIVE_mode エラー が発生!", OBJECTIVE_mode)

    return train_params


def 学習を行う関数(
    X_train,
    y_train,
    X_validation,
    y_validation,
    q_train,
    q_validation,
    目的_mode,
    OBJECTIVE_mode,
    芝ダート_mode,
    クラス_mode,
    ハイパーパラメータ_可変値,
    帯別学習_フラグ=False,
):
    import lightgbm as lgb

    print("")
    start_time = time.perf_counter()
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    # #
    # LightGBM専用のデータ型に変換します。
    # # group=q_train group=q_validation, reference=trains ランカー用 key データ
    #
    # # # cv() 交差検証のときは train validation を連結させないと勿体ない ここから
    # X_train = pd.concat([X_train, X_validation], axis=0)
    # y_train = pd.concat([y_train, y_validation], axis=0)
    # q_train = np.concatenate([q_train, q_validation], axis=0)
    # # # cv() 交差検証のときは train validation を連結させないと勿体ない ここまで

    # --- 重み付けと目的変数の準備 ---
    train_weight, y_train_processed = 重み付け配列と目的変数を準備する関数(
        X_train, y_train, 目的_mode, OBJECTIVE_mode, 芝ダート_mode
    )
    valid_weight, y_validation_processed = 重み付け配列と目的変数を準備する関数(
        X_validation, y_validation, 目的_mode, OBJECTIVE_mode, 芝ダート_mode
    )

    if train_weight is not None:
        print("ウエイト付けあり")
        trains = lgb.Dataset(X_train, y_train_processed, group=q_train, weight=train_weight)
        valids = lgb.Dataset(
            X_validation, y_validation_processed, group=q_validation, weight=valid_weight, reference=trains
        )
    else:
        print("ウエイト付けなし")
        trains = lgb.Dataset(X_train, y_train, group=q_train)
        valids = lgb.Dataset(X_validation, y_validation, group=q_validation, reference=trains)

    train_params = 学習モデルのパラメータを設定する関数(
        目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, ハイパーパラメータ_可変値
    )

    # print(scriptname, "#" * 80, "num_leaves", train_params["num_leaves"])
    # print(scriptname, "#" * 80, "bagging_freq", train_params["bagging_freq"])
    # print(scriptname, "#" * 80, "min_data_in_leaf", train_params["min_data_in_leaf"])

    train_num_boost_round = 2999  # 2026/05/28 1963 → 2999 回帰モデルの上限打ち切り対策
    # 時系列CVでの学習率(0.0123)に対して適切なearly_stoppingを設定
    # 学習率が低いほど収束が遅いため、stopping_roundsを大きくする必要がある
    # learning_rate=0.0123の場合、実効的なearly_stoppingは stopping_rounds * learning_rate
    # 現在の50〜300は learning_rate に対して不適切に大きく、誤停止の原因になっている
    train_stopping_rounds = 100  # デフォルト値を設定
    # モデルの学習
    # OBJECTIVE_mode 別に early_stopping を設定
    match OBJECTIVE_mode:
        case "1":  # 回帰
            train_stopping_rounds = 100
        case "2":  # 二値
            train_stopping_rounds = 50
        case "3":  # ランク
            # ランク学習は収束を遅らせるため、stopping_roundsを大きくする必要がある
            # 2026/08/04 kimi ランク学習の最低ラインは100
            train_stopping_rounds = 200
        case "4":  # 二値
            train_stopping_rounds = 100
        case _:
            train_stopping_rounds = 100
    print(scriptname, "")
    print(scriptname, "#" * 50, "学習サイクル数 train_num_boost_round:", train_num_boost_round)
    print(scriptname, "#" * 50, "early_stopping train_stopping_rounds:", train_stopping_rounds)
    print(scriptname, "")

    # # ### opTunaが実際Trueにチューニングしてくれているパラメータ ###
    # param_x = {
    #         'lambda_l1': trial.suggest_loguniform('lambda_l1', 1e-8, 10.0),
    #         'lambda_l2': trial.suggest_loguniform('lambda_l2', 1e-8, 10.0),
    #         'num_leaves': trial.suggest_int('num_leaves', 2, 256),
    #         'feature_fraction': trial.suggest_uniform('feature_fraction', 0.4, 1.0),
    #         'bagging_fraction': trial.suggest_uniform('bagging_fraction', 0.4, 1.0),
    #         'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
    #         'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
    #     }
    # ################################################################################
    # チューニングモードの設定 (無駄な重複実行を防ぐための統合管理)
    # 0: しない (通常学習), 1: Optuna (1つの検証データで探索), 2: OptunaCV (交差検証で探索)
    # ################################################################################
    tuning_mode = 0  # <--- ここでモードを切り替えます

    if tuning_mode == 2:
        print(scriptname, " ============================================================ optuna cv チューン開始")
        import optuna.integration.lightgbm as lgb_tune

        if OBJECTIVE_mode in ("2", "4"):
            # StratifiedKFoldは目的変数のクラス割合を保つ「分類用」のモジュール
            from sklearn.model_selection import StratifiedKFold

            StratifiedKFold_分割数 = 2
            print(scriptname, "目的変数のクラス割合を保つ StratifiedKFold_分割数", StratifiedKFold_分割数)
            folds_param = StratifiedKFold(n_splits=StratifiedKFold_分割数, shuffle=True, random_state=42)
        else:
            # KFoldは単純分割
            from sklearn.model_selection import KFold

            KFold_分割数 = 2
            print(scriptname, "単純分割する KFold_分割数", KFold_分割数)
            folds_param = KFold(n_splits=KFold_分割数, shuffle=True, random_state=42)

        tuner = lgb_tune.LightGBMTunerCV(train_params, trains, folds=folds_param)
        tuner.run()
        # # optuna_CVによる best_params を train_params にセットする
        train_params = tuner.best_params
        print(scriptname, " ========== optuna tuner.best_params ================")
        pprint.pprint(train_params)

    elif tuning_mode == 1:
        print(scriptname, " ============================================================ optuna チューン開始")
        # 2024/06/16 OPTUNA Optunaのバージョン 3.6.0 以降はこの機能が optuna-integration に移管されたので
        # pip install optuna-integration が必要となった
        import optuna.integration.lightgbm as lgb_tune

        # # # optuna によるTUNE実行
        # 学習過程を取得するための変数を用意
        lgb_results = {}
        # この数字を1以上にすると学習時のスコア推移がコマンドライン表示される
        verbose_eval = 100
        model_tune = lgb_tune.train(
            train_params,
            trains,
            valid_sets=valids,
            num_boost_round=train_num_boost_round,  # 最大学習サイクル数。early_stopping使用時は大きな値を入力すると 3100 * 63 試行で２時間くらいかかる。tune 結果は今一。
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=True),  # early_stopping用コールバック関数
                lgb.log_evaluation(verbose_eval),  # コマンドライン出力用コールバック関数
                lgb.callback.record_evaluation(lgb_results),
            ],
        )
        # # optunaによる tuned_train_params を train_params にセットする
        train_params = model_tune.params
        print(scriptname, " ========== optuna model_tune.params ================")
        pprint.pprint(train_params)
    # ################################################################################

    #
    # # # CV ################################################################# 2024/05/29 交差検証 ここから
    cv_mode = False
    if cv_mode is True:
        lgb_results_cv = {}
        verbose_eval = 100
        # # 結果 model の取り出し方がまだわからない
        # # CV は通常、パラメータの調整のためだけのものです。実際の CV オブジェクトを予想に使用することはありません
        print(scriptname, " #")
        print(scriptname, " # CV 交差検証 開始", "learning_rate", train_params.get("learning_rate", "NotFound"))
        #  "learning_rate", learning_rate)
        print(scriptname, " #")
        cv_results = lgb.cv(
            train_params,
            train_set=trains,
            # 最大学習サイクル数 early_stopping 使用時は stopping_rounds より大きくする 8686
            num_boost_round=train_num_boost_round,
            # デフォルト = 5 CV 内の分割の数。
            nfold=5,
            # デフォルト = True 層別サンプリングを実行する
            stratified=True,
            # デフォルト = True データを分割する前にシャッフルする
            shuffle=True,
            callbacks=[
                lgb.early_stopping(
                    stopping_rounds=train_stopping_rounds, verbose=True
                ),  # early_stopping用コールバック関数
                lgb.log_evaluation(verbose_eval),  # コマンドライン出力用コールバック関数
                lgb.callback.record_evaluation(lgb_results_cv),
            ],
            return_cvbooster=True,  # 学習済みブースターを取り出すためのパラメータ
        )
        pprint.pprint(cv_results)
        print("cv_results  件数", len(cv_results))
        # # print("cv_results  ", cv_results)
        # pprint.pprint(cv_model)
        # # splitごとのブースターを取得
        # boosters = cv_results["cvbooster"].boosters
        # cv_results の best_iteration だけ使う train の指定学習サイクル数にする
        CV_best_iteration = cv_results["cvbooster"].best_iteration
        train_num_boost_round = CV_best_iteration
        #
        print(scriptname, " #")
        print(scriptname, " # CV_best_iteration :", CV_best_iteration)
        print(scriptname, " #")
        #
        # # cvbooster の best学習サイクル数 を CV_best_iteration_dict に保存する
        CV_best_iteration_dict_file_path = g.DICT_DIR + scriptname + "_CV_best_iteration_dict.pkl"
        CVのBEST学習サイクル数を辞書に保存する関数(
            目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, CV_best_iteration, CV_best_iteration_dict_file_path
        )
    #
    # ################################################################################ 交差検証 ここまで
    # #

    # 2026/11/19 全OBJECTIVE_mode を固定ラウンド学習に変更(将来のVALIDATIONダミー1件化の前提)
    # 【2026/11/11 経緯】二段階目(OBJECTIVE_mode 4)は特徴量が100前後と少なく上位importanceが強いため
    #   early_stopping が早く発動する。木数が少ないと生値(確率)が基準率付近に圧縮される
    #   (B412=56木で0.28〜0.63)ため、偏差値化後の閾値が他モードと互換にならない。
    #   このため二段階目のみ 300 ラウンド固定で学習してきた。
    # 【2026/11/19 拡張】一段階目(1〜3)も固定ラウンドに変更。
    #   値は学習期間拡大(2026/11/11)後の実測 306実行(Best_Iteration時のスコア)と学習曲線306本から、
    #   各OBJECTIVE_mode内12modeの best_iteration 中央値に余裕を加えて設定した。
    #   回帰: 578-1309/中央値899 → 900 / 二値: 650-1597/中央値941 → 1000 / ランク: 10-954/中央値287 → 500
    #   (ランクは曲線が鋭く固定400〜600で差が小さいため中間の500。truncation_levelスイープ1-20で
    #    t10が最良だったため現行パラメータのまま)
    #   固定ラウンド数>0のとき train_num_boost_round は固定値になるため、
    #   CV_best_iteration 経由の学習ラウンド短縮(CV早期停止の影響)を受けない。
    固定ラウンド数_辞書 = {
        "1": 900,   # 回帰
        "2": 1000,  # 二値分類
        "3": 500,   # ランク学習
        "4": 300,   # 二値複勝(2026/11/11設定を継続)
    }
    # 2026/11/29 提案2対応: 帯別スペシャリストモデルは帯分割で学習データが減少するため、
    #   固定ラウンド数を低減して過学習を防ぐ（現在は二値複勝のみ該当）。
    帯別固定ラウンド数_辞書 = {
        "4": 100,   # 帯別二値複勝
    }
    if 帯別学習_フラグ:
        固定ラウンド数 = 帯別固定ラウンド数_辞書.get(OBJECTIVE_mode, 固定ラウンド数_辞書.get(OBJECTIVE_mode, 0))
    else:
        固定ラウンド数 = 固定ラウンド数_辞書.get(OBJECTIVE_mode, 0)  # 0=early_stopping、1以上=その回数に固定
    if 固定ラウンド数 > 0:
        train_num_boost_round = 固定ラウンド数

    print(scriptname, "#")
    print(scriptname, "# train 開始 指定学習サイクル数:", train_num_boost_round)
    print(scriptname, "#")
    # 学習過程を取得するための変数を用意
    lgb_results = {}
    # 学習手法にLightGBMを選択
    # # model_tune.train_paramsで分析された tuned_train_params を使用する

    # # この数字を1以上にすると学習時のスコア推移がコマンドライン表示される
    verbose_eval = 100

    if 固定ラウンド数 == 0:
        model = lgb.train(
            train_params,
            train_set=trains,
            # valid_sets=[valids],
            # valid_names=["Valid"],  # データセットの名前をそれぞれ設定
            valid_sets=[trains, valids],
            valid_names=["Train", "Valid"],  # データセットの名前をそれぞれ設定
            # CVしたときは train_num_boost_round に CV_best_iteration がセットされている
            num_boost_round=train_num_boost_round,  # 学習サイクル数 early_stopping 使用時はstopping_roundsより大きくする
            callbacks=[
                # ########################## CVしたときは early_stopping 不要
                lgb.early_stopping(
                    stopping_rounds=train_stopping_rounds, verbose=True
                ),  # early_stopping用コールバック関数
                # ########################## CVしたときは early_stopping 不要 ここまで
                lgb.log_evaluation(verbose_eval),  # コマンドライン出力用コールバック関数
                lgb.callback.record_evaluation(lgb_results),
            ],
        )
    else:
        #
        train_num_boost_round = 固定ラウンド数
        #
        model = lgb.train(
            train_params,
            train_set=trains,
            # valid_sets=[valids],
            # valid_names=["Valid"],  # データセットの名前をそれぞれ設定
            valid_sets=[trains, valids],
            valid_names=["Train", "Valid"],  # データセットの名前をそれぞれ設定
            # CVしたときは train_num_boost_round に CV_best_iteration がセットされている
            num_boost_round=train_num_boost_round,  # 学習サイクル数 early_stopping 使用時はstopping_roundsより大きくする
            callbacks=[
                # CVしたときは early_stopping を外す
                # 固定ラウンド数で学習させるときは early_stopping を外す
                lgb.log_evaluation(verbose_eval),  # コマンドライン出力用コールバック関数
                lgb.callback.record_evaluation(lgb_results),
            ],
        )
        #
        # best_iteration = 固定ラウンド数
        #
    print(scriptname, "#")
    print(scriptname, "# train 終了 指定学習サイクル数:", train_num_boost_round)
    print(scriptname, "#")
    # print(lgb_results)
    # loss_train = lgb_results["Train"]["ndcg@5"]  # 訓練誤差
    # loss_test = lgb_results["Valid"]["ndcg@5"]  # 汎化誤差
    # #
    # # 全データ(train + validation)で再学習する ここから ########################################################
    # # 2015/01/01 から 2016/12/31 までのデータを学習させても余り良い結果にならない
    # # 学習サイクル は best_iteration + 100 に設定する
    # best_iteration = model.best_iteration
    # train_num_boost_round = best_iteration + 100
    # print(scriptname, " #")
    # print(scriptname, " # final train 開始 指定学習サイクル数:", train_num_boost_round)
    # print(scriptname, " #")
    # X_train = pd.concat([X_train, X_validation], axis=0, ignore_index=True)
    # y_train = pd.concat([y_train, y_validation], axis=0, ignore_index=True)
    # q_train = np.concatenate([q_train, q_validation])
    # final_train_set = lgb.Dataset(X_train, y_train, group=q_train)
    # final_model = lgb.train(
    #     train_params,
    #     final_train_set,
    #     num_boost_round=train_num_boost_round,
    #     callbacks=[
    #         lgb.log_evaluation(verbose_eval),  # コマンドライン出力用コールバック関数
    #     ],
    # )
    # model = final_model
    # print(scriptname, " # final train 終了 指定学習サイクル数:", train_num_boost_round)
    # # 全データ(train + validation)で再学習する ここまで ########################################################
    # #
    best_iteration = model.best_iteration  # 最良の予想器が得られたイタレーション数
    print(scriptname, " #")
    print(scriptname, " # best iteration:", best_iteration)
    print(scriptname, " #")
    # 経過時間を出力(秒)
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    best_iter = model.best_iteration

    if best_iter > 0:
        pass
    else:
        best_iteration = train_num_boost_round

    return model, best_iteration, lgb_results


#
# 2025/5/17 Gemini code assist
def 各フォールドのランク学習用クエリー配列を再作成する関数(fold_indices_subset, original_sample_query_ids_all):
    # TimeSeriesSplitで分割されたインデックスに基づいて、LightGBMのgroupパラメータ用の新しい配列を生成する。
    # Args:
    #     fold_indices_subset (np.array): TimeSeriesSplitによって分割された訓練用または検証用のインデックス
    #     original_sample_query_ids_all (np.array): 分割前のデータ全体の各サンプルが属するクエリIDの配列
    #                                              (例: [0,0,0, 1,1, 2,2,2,2,2])
    # Returns:
    #     np.array: 分割後のフォールドに対応する新しいgroup配列

    if not fold_indices_subset.size:
        return np.array([], dtype=int)

    # fold_indices_subset に対応するサンプルのクエリIDを取得
    fold_sample_query_ids = original_sample_query_ids_all[fold_indices_subset]

    if not fold_sample_query_ids.size:
        return np.array([], dtype=int)

    new_group_array = []
    if len(fold_sample_query_ids) > 0:
        # 最初の要素で初期化
        current_query_id_in_fold = fold_sample_query_ids[0]
        count = 0
        for query_id in fold_sample_query_ids:
            if query_id == current_query_id_in_fold:
                count += 1
            else:
                # クエリIDが変わったら、それまでのカウントをリストに追加
                new_group_array.append(count)
                # 新しいクエリIDとカウントでリセット
                current_query_id_in_fold = query_id
                count = 1
        # 最後のグループのカウントを追加
        new_group_array.append(count)

    return np.array(new_group_array, dtype=int)


#
# 2024/11/21 ChatGPT アドバイスより
# 2025/05/19 Gemini Code Assist で回帰、2値、ランクの目的関数をM学習paramで自動判定
# 2025/05/17 Gemini Code Assist ランク用クエリーを時系列分割に対応
def 時系列データ分割による交差検証で_学習を行う関数(
    元_X_train,
    元_y_train,
    元_X_validation,
    元_y_validation,
    元_q_train,  # 各クエリのサンプル数のリスト (例: [3, 2, 4])
    元_q_validation,  # 各クエリのサンプル数のリスト
    目的_mode,
    OBJECTIVE_mode,
    芝ダート_mode,
    クラス_mode,
    ハイパーパラメータ_可変値,
):
    import lightgbm as lgb

    print("")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    from sklearn.model_selection import TimeSeriesSplit
    # from sklearn.metrics import log_loss # lgb_resultsから取得するため直接は不要に
    # from sklearn.metrics import mean_squared_error # lgb_resultsから取得するため直接は不要に
    # from sklearn.metrics import ndcg_score # lgb_resultsから取得するため直接は不要に

    最終モデルに全データを使う_mode = False  # True
    print("")
    if 最終モデルに全データを使う_mode is True:
        print(scriptname, "CVの結果を元に、利用可能な全学習データ(train+validation)で最終モデルを学習します...")
    else:
        print(scriptname, "CVの結果を元に、元_X_trainで学習・元_X_validationで検証する最終モデルを学習します...")

    # 時系列の交差検証の設定
    # 2026/08/05 競馬データなら2年間を4分割する
    tscv = TimeSeriesSplit(n_splits=4)
    # 交差検証の結果を格納するリスト
    cv_scores = []
    cv_results = []  # モデルを格納する場合

    # 時系列分割するので1つに結合しておく
    X = pd.concat([元_X_train, 元_X_validation], axis=0, ignore_index=True)
    y = pd.concat([元_y_train, 元_y_validation], axis=0, ignore_index=True)

    # ランク学習用に元のgroup情報を結合し、各サンプルがどのクエリに属するかを示すID配列を作成
    q_combined = np.concatenate([元_q_train, 元_q_validation], axis=0)
    # original_sample_query_ids_all: 元のデータ全体で、各サンプルがどのクエリIDに属するかを示す配列
    # 例: q_combined = [3, 2, 5] -> original_sample_query_ids_all = [0,0,0, 1,1, 2,2,2,2,2]
    original_sample_query_ids_all = np.repeat(np.arange(len(q_combined)), q_combined)

    if len(original_sample_query_ids_all) != len(X):
        error_message = (
            f"エラー: original_sample_query_ids_all の長さ ({len(original_sample_query_ids_all)}) "
            f"と X の行数 ({len(X)}) が一致しません。元_q_train と 元_q_validation の合計が、"
            "元_X_train と 元_X_validation の合計行数と一致しているか確認してください。"
        )
        print(scriptname, error_message)
        raise ValueError(error_message)

    train_params = 学習モデルのパラメータを設定する関数(
        目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, ハイパーパラメータ_可変値
    )

    # --- 全データに対する重みと加工済み目的変数の取得 ---
    full_weight_array, y_processed = 重み付け配列と目的変数を準備する関数(
        X, y, 目的_mode, OBJECTIVE_mode, 芝ダート_mode
    )

    # Time Series Splitで分割
    fold_results_list = []  # 各foldの学習結果を蓄積（script457_学習診断用）
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        print(f"Fold {fold + 1}")
        X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
        y_train_fold, y_val_fold = y_processed.iloc[train_idx], y_processed.iloc[val_idx]

        # 各フォールドのgroup配列を再計算
        q_train_fold = 各フォールドのランク学習用クエリー配列を再作成する関数(train_idx, original_sample_query_ids_all)
        q_val_fold = 各フォールドのランク学習用クエリー配列を再作成する関数(val_idx, original_sample_query_ids_all)

        # 各フォールドの重みを取得
        q_weight_train = full_weight_array[train_idx] if full_weight_array is not None else None
        q_weight_val = full_weight_array[val_idx] if full_weight_array is not None else None

        print(fold, "train 件数", len(y_train_fold), "val 件数", len(y_val_fold))
        print(fold, "q_train_fold sum", sum(q_train_fold), "q_val_fold sum", sum(q_val_fold))

        # q_fold の合計がデータ数と一致するか確認 (デバッグ用)
        if sum(q_train_fold) != len(X_train_fold):
            warning_message_train = (
                f"警告: Fold {fold + 1} の訓練データで q_train_fold の合計 ({sum(q_train_fold)}) "
                f"と X_train_fold の長さ ({len(X_train_fold)}) が一致しません。"
            )
            print(scriptname, warning_message_train)
            # 必要であればここで処理を中断するなどの対応
        if sum(q_val_fold) != len(X_val_fold):
            warning_message_val = (
                f"警告: Fold {fold + 1} の検証データで q_val_fold の合計 ({sum(q_val_fold)}) "
                f"と X_val_fold の長さ ({len(X_val_fold)}) が一致しません。"
            )
            print(scriptname, warning_message_val)

        # LightGBMデータセットの作成
        if q_weight_train is not None:
            print(f"Fold {fold + 1}: ウエイト付けあり")
            train_set = lgb.Dataset(X_train_fold, label=y_train_fold, group=q_train_fold, weight=q_weight_train)
            val_set = lgb.Dataset(
                X_val_fold, label=y_val_fold, group=q_val_fold, weight=q_weight_val, reference=train_set
            )
        else:
            print(f"Fold {fold + 1}: ウエイト付けなし")
            train_set = lgb.Dataset(X_train_fold, label=y_train_fold, group=q_train_fold)
            val_set = lgb.Dataset(X_val_fold, label=y_val_fold, group=q_val_fold, reference=train_set)

        # モデルの学習
        train_num_boost_round = 2999  # 2026/05/28 1580 → 2999 回帰モデルの上限打ち切り対策
        # OBJECTIVE_mode 別に early_stopping を設定
        match OBJECTIVE_mode:
            case "1":  # 回帰
                train_stopping_rounds = 100
            case "2":  # 二値
                train_stopping_rounds = 100
            case "3":  # ランク
                # ランク学習は収束が遅いため
                train_stopping_rounds = 200
            case "4":  # 二値
                train_stopping_rounds = 100
            case _:
                train_stopping_rounds = 100
        verbose_eval = 100  # または -1 などで非表示に
        lgb_results_fold = {}  # foldごとのresults

        model = lgb.train(
            train_params,
            train_set=train_set,
            valid_sets=[train_set, val_set],
            valid_names=["Train", "Valid"],
            num_boost_round=train_num_boost_round,
            callbacks=[
                lgb.early_stopping(stopping_rounds=train_stopping_rounds, verbose=True),
                lgb.log_evaluation(verbose_eval),
                lgb.callback.record_evaluation(lgb_results_fold),
            ],
        )
        # 評価: lgb_results_fold から best_iteration 時のスコアを取得
        best_iter = model.best_iteration
        if best_iter > 0:
            score = -1  # 初期値
            metric_name_for_fold_score = ""
            if OBJECTIVE_mode == "1":  # 回帰
                metric_name_for_fold_score = "rmse"
                if "Valid" in lgb_results_fold and metric_name_for_fold_score in lgb_results_fold["Valid"]:
                    score = lgb_results_fold["Valid"][metric_name_for_fold_score][best_iter - 1]
                    print(scriptname, f"{metric_name_for_fold_score.upper()} Score for fold {fold + 1}: {score}")
                else:
                    print(
                        scriptname,
                        f"警告: Fold {fold + 1} の lgb_results_fold に {metric_name_for_fold_score} が見つかりません。",
                    )
            elif OBJECTIVE_mode in ("2", "4"):  # 2値分類
                metric_name_for_fold_score = "auc"
                if "Valid" in lgb_results_fold and metric_name_for_fold_score in lgb_results_fold["Valid"]:
                    score = lgb_results_fold["Valid"][metric_name_for_fold_score][best_iter - 1]
                    print(scriptname, f"{metric_name_for_fold_score.upper()} Score for fold {fold + 1}: {score}")
                else:
                    print(
                        scriptname,
                        f"警告: Fold {fold + 1} の lgb_results_fold に {metric_name_for_fold_score} が見つかりません。",
                    )
            elif OBJECTIVE_mode == "3":  # ランク学習
                # train_params['metric'] はリストの場合があるので、最初のメトリック名を取得
                # また、ndcg@k の形式になっていることを想定
                metric_in_params = train_params.get("metric", ["ndcg"])[0]  # デフォルトはndcg
                if "ndcg" in metric_in_params:  # metric_in_params が 'ndcg' や 'ndcg@1' などを含むか
                    # ndcg_eval_at で指定された最初のkの値を取得
                    k_for_ndcg = train_params.get("ndcg_eval_at", [1])[0]
                    metric_name_for_fold_score = f"ndcg@{k_for_ndcg}"
                else:  # 'map' など他のランク学習用メトリックの場合 (今回はndcgを主眼とする)
                    metric_name_for_fold_score = metric_in_params

                if "Valid" in lgb_results_fold and metric_name_for_fold_score in lgb_results_fold["Valid"]:
                    score = lgb_results_fold["Valid"][metric_name_for_fold_score][best_iter - 1]
                    # ランク学習のスコアは大きい方が良いので、そのまま使う
                    print(scriptname, f"{metric_name_for_fold_score.upper()} Score for fold {fold + 1}: {score}")
                else:
                    print(
                        scriptname,
                        f"警告: Fold {fold + 1} の lgb_results_fold に {metric_name_for_fold_score} が見つかりません。",
                    )
            else:
                print(scriptname, f"警告: Fold {fold + 1} で未知のOBJECTIVE_modeです: {OBJECTIVE_mode}")

            if score != -1:  # 有効なスコアが計算された場合
                cv_scores.append(score)
        else:
            print(scriptname, f"警告: Fold {fold + 1} で best_iteration が見つかりませんでした。")

        cv_results.append(model)
        fold_results_list.append(lgb_results_fold)  # script457_学習診断用に蓄積

    if cv_scores:
        # RMSEやLogLossは小さい方が良いので、そのまま平均。NDCGは大きい方が良い。
        # 評価指標の性質に応じて、最終的な平均スコアの解釈が変わることに注意。
        print("")
        print(scriptname, "◯" * 50, metric_name_for_fold_score, "平均CVスコア:", round(np.mean(cv_scores), 3))
        print("")
    else:
        print("")
        print(scriptname, "✕" * 50, metric_name_for_fold_score, "評価スコアは計算されませんでした。")
        print("")

    # --- 最終モデルの学習 ---
    # CVで見つかった最適なパラメータやイテレーション数を使って最終モデルを再学習する。
    # ############################################################################
    # 最終モデルに全データを使う_mode の切り替え
    #   True  (現行) : X（train+validation全件）を学習・検証データ両方に使う
    #                  →全データを学習に使えるが、検証スコアはtrain=validで信頼性なし
    #   False (比較用): 元_X_train で学習、元_X_validation で検証する
    #                  →データ量は減るが、検証スコアが実際の汎化性能を反映する
    # ############################################################################
    #
    # 最終モデルに全データを使う_mode　を関数冒頭でTrue/Falseに設定する

    if 最終モデルに全データを使う_mode is True:
        print(scriptname, "CVの結果を元に、利用可能な全学習データ(train+validation)で最終モデルを学習します...")
        # 最終学習用のgroup配列を再計算 (X全体に対して)
        final_q_train_all = np.concatenate([元_q_train, 元_q_validation], axis=0)
        if sum(final_q_train_all) != len(X):
            print(
                scriptname,
                f"警告: 最終学習データで q の合計 {sum(final_q_train_all)} と X の長さ {len(X)} が一致しません。",
            )
        if full_weight_array is not None:
            print("最終モデル学習: ウエイト付けあり")
            final_train_set_all_data = lgb.Dataset(
                X, label=y_processed, group=final_q_train_all, weight=full_weight_array
            )
            final_valid_set_all_data = lgb.Dataset(
                X, label=y_processed, group=final_q_train_all, weight=full_weight_array
            )
        else:
            print("最終モデル学習: ウエイト付けなし")
            final_train_set_all_data = lgb.Dataset(X, label=y_processed, group=final_q_train_all)
            final_valid_set_all_data = lgb.Dataset(X, label=y_processed, group=final_q_train_all)
    else:
        print(scriptname, "\nCVの結果を元に、元_X_trainで学習・元_X_validationで検証する最終モデルを学習します...")
        # Xを元のtrain/validationに分割する（結合前の件数で先頭/末尾に分ける）
        train_件数 = len(元_X_train)
        y_processed_train = y_processed.iloc[:train_件数]
        y_processed_validation = y_processed.iloc[train_件数:]
        if full_weight_array is not None:
            print("最終モデル学習: ウエイト付けあり")
            weight_train = full_weight_array[:train_件数]
            weight_validation = full_weight_array[train_件数:]
            final_train_set_all_data = lgb.Dataset(
                元_X_train, label=y_processed_train, group=元_q_train, weight=weight_train
            )
            final_valid_set_all_data = lgb.Dataset(
                元_X_validation,
                label=y_processed_validation,
                group=元_q_validation,
                weight=weight_validation,
                reference=final_train_set_all_data,
            )
        else:
            print("最終モデル学習: ウエイト付けなし")
            final_train_set_all_data = lgb.Dataset(元_X_train, label=y_processed_train, group=元_q_train)
            final_valid_set_all_data = lgb.Dataset(
                元_X_validation,
                label=y_processed_validation,
                group=元_q_validation,
                reference=final_train_set_all_data,
            )

    # CVで見つかったイテレーション数の平均値で学習サイクル数を決定
    best_iterations_from_cv = []
    for model in cv_results:
        if hasattr(model, "best_iteration") and model.best_iteration > 0:
            best_iterations_from_cv.append(model.best_iteration)
    if best_iterations_from_cv:
        final_num_boost_round = int(np.mean(best_iterations_from_cv))
        print(scriptname, f"最終モデルの学習サイクル数 (CVの平均best_iteration): {final_num_boost_round}")
    else:
        final_num_boost_round = train_params.get("num_boost_round", 1580)
        print(scriptname, f"最終モデルの学習サイクル数 (デフォルトまたは指定値): {final_num_boost_round}")

    final_lgb_results = {}
    if 最終モデルに全データを使う_mode is True:
        # 全データ使用時はearly_stoppingなし・固定サイクル数で学習
        final_model = lgb.train(
            train_params,
            train_set=final_train_set_all_data,
            valid_sets=[final_train_set_all_data, final_valid_set_all_data],
            valid_names=["Train", "Valid"],
            num_boost_round=final_num_boost_round,
            callbacks=[lgb.log_evaluation(verbose_eval), lgb.callback.record_evaluation(final_lgb_results)],
        )
        final_best_iteration = final_num_boost_round  # early_stoppingなしのため、指定したサイクル数
    else:
        # train/validation分割時はearly_stoppingあり・valid スコアで実際の汎化性能を確認できる
        final_model = lgb.train(
            train_params,
            train_set=final_train_set_all_data,
            valid_sets=[final_train_set_all_data, final_valid_set_all_data],
            valid_names=["Train", "Valid"],
            num_boost_round=final_num_boost_round,
            callbacks=[
                lgb.early_stopping(stopping_rounds=train_stopping_rounds, verbose=True),
                lgb.log_evaluation(verbose_eval),
                lgb.callback.record_evaluation(final_lgb_results),
            ],
        )
        final_best_iteration = final_model.best_iteration
        if final_best_iteration <= 0:
            final_best_iteration = final_num_boost_round

    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return final_model, final_best_iteration, final_lgb_results, fold_results_list


def 学習結果モデルの保存を行う関数(model, model_file_path):
    #
    # lgb.train(ネイティブAPI)の場合、型名は常に'Booster'となるため
    # 分かりやすくするために objective (binary, regression等) を付加する
    raw_type = type(model).__name__
    objective = model.params.get("objective", "unknown")
    model_type_name = f"{raw_type}({objective})" if raw_type == "Booster" else raw_type
    print("model_type_name", model_type_name)

    出力ファイルの書き込み_script400(model, model_file_path)
    #
    # modelは引数で渡さず、未知のデータ による予想を行う時は、保存した学習済み model の pkl を読み込む
    # 本番予想では 学習済み model の pkl を読み込んで、レースデータ による予想を行うため同じロジックにする
    #
    return model_type_name
