# script450_LGBM
import datetime
import inspect
import os

_分割結果 = os.path.basename(__file__).split("_", 1)
scriptname = _分割結果[0]
script処理名 = _分割結果[1][:-3]
import pickle
import time
import numpy as np


from script400_ファイル入出力 import (
    入力PICKLEの読み込み_script400,
    出力ファイルの書き込み_script400,
)

from script450_データ準備 import (
    学習データの準備を行う関数,
    学習変数を動的にIMPORTする関数,
    未知のテストデータの準備を行う関数,
)

from script450_学習 import (
    学習を行う関数,
    時系列データ分割による交差検証で_学習を行う関数,
    学習結果モデルの保存を行う関数,
)

from script450_評価分析 import (
    Best_Iteration時のスコアを取得して保存する関数,
    学習曲線を表示する関数,
    SHAPなどで特徴量の寄与度の表示を行う関数,
    トラックバイアスを分析する関数,
)

from script450_レース単位にPREDICTを実行 import (
    レース単位にPREDICTを実行する関数,
)


from script900_共通関数 import 目的_OBJECTIVE_芝ダート_クラスを入力する関数

import script903_gという名前でimportしてgドットをグローバル変数とするための中身は空のスクリプト as g
from script904_共通グローバル変数_定義 import GLOBAL_HENSU_TEIGI_script904

# 共通グローバル変数_定義 関数の実行 最初に１回だけ実行する 変な位置だが3つをセットにしておくと実行を忘れない
# main()を飛ばして script905_共通グローバル変数_test.sub_1() されても大丈夫
GLOBAL_HENSU_TEIGI_script904()

# スクリプト名取得（ログ出力用）


def 帯別オッズマスクを作成する関数(オッズ配列):
    """2026/11/29 提案2対応: 複勝オッズ2.0以上5.9以下を目標帯とするマスクを作成する。
    NaNは目標帯に含めない（その他帯扱い）。script542/543の対象帯限定と同じ帯境界を使う。"""
    目標帯マスク = ~np.isnan(オッズ配列) & (オッズ配列 >= 2.0) & (オッズ配列 < 6.0)
    return 目標帯マスク


def 帯フィルタ後のグループサイズを計算する関数(レースID_配列, マスク):
    """2026/11/29 提案2対応: 帯フィルタ後の部分集合に対するレースごとの馬数を、
    出現順（=元のgroupby順）で配列にして返す。"""
    レースID_部分集合 = レースID_配列[マスク]
    グループサイズ_リスト = []
    現在のレースID = None
    現在の件数 = 0
    for レースID in レースID_部分集合:
        if レースID != 現在のレースID:
            if 現在のレースID is not None:
                グループサイズ_リスト.append(現在の件数)
            現在のレースID = レースID
            現在の件数 = 1
        else:
            現在の件数 = 現在の件数 + 1
    if 現在のレースID is not None:
        グループサイズ_リスト.append(現在の件数)
    return np.array(グループサイズ_リスト, dtype=int)


def 未知のテストデータによる予想を行う関数(
    評価_mode,
    df,
    racename,
    学習変数_list,
    model_file_path,
    目的_mode,
    OBJECTIVE_mode,
    芝ダート_mode,
    クラス_mode,
    PREDICT_一括_レース単位_モード,
    予測段階_mode,
    予測結果データ_ファイル名,
    帯別スペシャリスト_フラグ,
    帯別スペシャリスト_対象帯のみ_フラグ,
):
    print("")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    start_time = time.perf_counter()
    script_start_time = start_time
    for i in range(1):
        print("")
        print(scriptname, racename, " 未知のデータ による予想をするレース名                  ", racename)
    print("")
    # 予想結果 出力用に未知のデータの全件、全項目を 全項目_df に保存しておく
    全項目_df = df.copy(deep=True)
    # y_test は何も入っていない 必要であれば y_trainと同じように動的にセットする
    # 未知のデータ による予想 に y_test 目的変数(正解データ)は不要です。
    # r2_score を検証するには必要。現在は r2_score は使っていないが、将来使うかもしれないので y_test は残しておく。
    # y_test = df.pop("目的変数")
    # pop だと 元のdfをinplaceで変えてしまうので、script463_本番予想 の3回ループで2回目にクラッシュする
    # y_test = df["目的変数"] のコードは正しい
    y_test = df["目的変数"]
    # 未知のデータ による予想 に必要な説明変数を格納する
    # df のリストを2次元にすると残したい列項目を抽出できる
    X_test = df[学習変数_list]

    # レース単位のランキング学習をする際にクエリデータ作成用に["AAA_RACEID_R"]を使っているが 未知のデータ による予想 では不要
    # エラーになるので項目を削除する
    X_test = X_test.drop(["AAA_RACEID_U", "AAA_RACEID_R"], axis=1)
    # ######################################################################################
    if racename == "ALL":
        test_最大年月日 = df["AAA_開催年月日_文字列"].max()
        test_最小年月日 = df["AAA_開催年月日_文字列"].min()
        print(scriptname, "")
        print(scriptname, test_最小年月日, "から ", test_最大年月日, "まで test      件数", len(X_test))
        print(scriptname, " ")
        print(scriptname, " " * 60, "test 要素数", len(X_test.columns), racename)
        print(scriptname, " ")
    # predictはLightGBM専用のデータ型に変換したらエラーになる。
    # #### X_test = lgb.Dataset(X_test)
    #
    # ################## 学習済みモデルデータの読み込み
    #
    # 2026/11/29 提案2対応: 帯別スペシャリストモデルを使う場合は、帯別モデル2本を読み込む。
    #   （対象帯=複勝2.0〜5.9、その他帯=それ以外）
    帯別predict_実行 = 帯別スペシャリスト_フラグ and OBJECTIVE_mode == "4" and "TYB_20分前_複勝オッズ" in df.columns
    if 帯別predict_実行:
        オッズ配列 = df["TYB_20分前_複勝オッズ"].to_numpy()
        目標帯マスク = 帯別オッズマスクを作成する関数(オッズ配列)
        目標帯_件数 = int(np.count_nonzero(目標帯マスク))
        対象外帯_件数 = len(目標帯マスク) - 目標帯_件数
        model_対象帯 = 入力PICKLEの読み込み_script400(model_file_path.replace(".pkl", "_対象帯.pkl"))
        if 帯別スペシャリスト_対象帯のみ_フラグ:
            model_その他帯 = None
            best_iteration = model_対象帯.best_iteration
        else:
            model_その他帯 = 入力PICKLEの読み込み_script400(model_file_path.replace(".pkl", "_その他帯.pkl"))
            best_iteration = max(model_対象帯.best_iteration, model_その他帯.best_iteration)
        print(
            scriptname,
            " 帯別モデル読込完了",
            model_file_path,
            "# best_iteration",
            best_iteration,
        )
    else:
        model = 入力PICKLEの読み込み_script400(model_file_path)
        model_type_name = type(model).__name__
        model_train_params_dict = model.params
        model_objective_name = model_train_params_dict.get("objective")
        if model_type_name == "Booster":
            model_type_name = f"{model_type_name}({model_objective_name})"
        if model_objective_name is None:
            print(scriptname, " モデルオブジェクト名エラー", model_objective_name)
            raise ValueError("モデルオブジェクト名が発生!")
        else:
            print(scriptname, " モデルオブジェクト名", model_objective_name)
        best_iteration = model.best_iteration
        print(
            scriptname,
            " ##########################################################################################",
            racename,
        )
        print(scriptname, " 学習済 model の読込完了", model_file_path, "# best_iteration", best_iteration)
        print(
            scriptname,
            " ################################## ",
            datetime.datetime.now().strftime(g.日付時刻表示形式),
            " #################################",
            racename,
        )
    # ##################################################################################################
    #
    # 未知のデータ による予想
    #
    # ##################################################################################################
    #

    未知のデータ_総件数 = len(X_test)
    print("")
    print(
        scriptname,
        " PREDICT 開始 未知のデータ 総件数",
        未知のデータ_総件数,
        datetime.datetime.now().strftime(g.日付時刻表示形式),
        racename,
        PREDICT_一括_レース単位_モード,
        "モード",
    )
    if 帯別predict_実行:
        # 2026/11/29 提案2対応: 帯別モデルで対象帯・その他帯をそれぞれpredictし、元の行順に再構成する
        y_pred = np.empty(len(X_test), dtype=np.float64)
        if 目標帯_件数 > 0:
            y_pred[目標帯マスク] = model_対象帯.predict(
                X_test[目標帯マスク],
                num_iteration=model_対象帯.best_iteration,
                num_threads=-1,
            )
        else:
            print("")
            print(scriptname, " " * 20, "対象帯のデータが0件のため、対象帯モデルのpredictをスキップします", racename)
            print("")
        if 帯別スペシャリスト_対象帯のみ_フラグ:
            # その他帯は単一モデルでpredictする（対象帯のみ専用化）
            if 対象外帯_件数 > 0:
                model_単一 = 入力PICKLEの読み込み_script400(model_file_path)
                y_pred[~目標帯マスク] = model_単一.predict(
                    X_test[~目標帯マスク],
                    num_iteration=model_単一.best_iteration,
                    num_threads=-1,
                )
            else:
                print(scriptname, "対象外帯のデータが0件のため、単一モデルのpredictをスキップします", racename)
        else:
            if 対象外帯_件数 > 0:
                y_pred[~目標帯マスク] = model_その他帯.predict(
                    X_test[~目標帯マスク],
                    num_iteration=model_その他帯.best_iteration,
                    num_threads=-1,
                )
            else:
                print(scriptname, "対象外帯のデータが0件のため、その他帯モデルのpredictをスキップします", racename)
        print("")
        print(
            scriptname,
            " PREDICT_帯別_モード 終了 ",
            datetime.datetime.now().strftime(g.日付時刻表示形式),
            未知のデータ_総件数,
            "件",
            racename,
        )
        print("")
    elif PREDICT_一括_レース単位_モード == "一括":
        # # # #########################################################################################################
        # # # 通常は 未知のデータ を全部まとめてpredictする
        # # # 瞬時に終わる
        # # # #########################################################################################################
        # for 日本語項目名 in X_test.columns.to_list():
        #     if "ZX_" in 日本語項目名:
        #         print(日本語項目名, X_test[日本語項目名].dtype)
        y_pred = model.predict(X_test, num_iteration=best_iteration, num_threads=-1)
        print("")
        print(
            scriptname,
            " PREDICT_一括_モード 終了 ",
            datetime.datetime.now().strftime(g.日付時刻表示形式),
            未知のデータ_総件数,
            "件",
            racename,
        )
        print("")
    elif PREDICT_一括_レース単位_モード == "レース単位":
        # # # #############################################################################################＃
        # # # 通常は 未知のデータ を全部まとめて predict するが、
        # # # 本番はレース単位で predict するので GroupBy オブジェクトを使ってみたが、結果は変わらない
        # # # 2023/04/30 不思議だが　LGBMRanker も変わらない
        # # # # # # GroupByオブジェクト を for で回すので以前はとても遅くなっていたが、かなり高速化された。分単位-->5000件/秒
        # # # 苦労して難しいロジックを作成したので残しておく
        # # # ##############################################################################################
        y_pred = レース単位にPREDICTを実行する関数(
            X_test,
            df,
            racename,
            未知のデータ_総件数,
            model,
            model_type_name,
            best_iteration,
        )
    else:
        raise ValueError("PREDICT_一括_レース単位_モード エラー が発生!", PREDICT_一括_レース単位_モード)
    # # ####################################################################################
    # 2022/10/06 標準化または正規化は大量データに対して行う。
    # レース単位にやると偏った値になるので一切やめて元の predict を確率として使う。
    # ###########################################################################################
    y_pred_max = np.nanmax(y_pred)
    y_pred_min = np.nanmin(y_pred)
    print(scriptname, "y_pred 最大値", y_pred_max)
    print(scriptname, "y_pred 最小値", y_pred_min)
    #
    # # 予想結果 y_pred ndarray を小数点3桁で round して 全項目_df の PREDICT 項目に書き込む
    # # 全項目_df["PREDICT"] = np.round(y_pred, 3)
    # 2026/08/13 ChatGPT によるroundしない方が良いというアドバイスで修正
    全項目_df["PREDICT"] = y_pred
    # 予想結果のレース単位の順位を書き込む
    全項目_df["PREDICT_順位"] = 全項目_df.groupby(全項目_df["AAA_RACEID_R"], observed=False)["PREDICT"].rank(
        ascending=False, method="max"
    )
    # predict対象外の all predict=-888 の PREDICT_順位 が全て1位になるので 19 に置き換える
    全項目_df["PREDICT_順位"] = np.where(全項目_df["PREDICT"] == -888, 19, 全項目_df["PREDICT_順位"])
    # 2026/04/09 二値モデルの逃げ成功予測結果の PREDICT値 と PREDICT値_順位 を 二段階モデル用の特徴量として使う
    if 予測段階_mode == "1":
        match OBJECTIVE_mode:
            case "1" | "2" | "3":
                全項目_df["逃げ成功_PREDICT値"] = 全項目_df["PREDICT"]
                全項目_df["逃げ成功_PREDICT値_順位"] = 全項目_df["PREDICT_順位"]
            case "4":
                全項目_df["好走成功_PREDICT値"] = 全項目_df["PREDICT"]
                全項目_df["好走成功_PREDICT値_順位"] = 全項目_df["PREDICT_順位"]
            case _:
                print("予測段階_mode", 予測段階_mode)
                raise ValueError("OBJECTIVE_mode エラー が発生!", OBJECTIVE_mode)
    elif 予測段階_mode == "2":
        if OBJECTIVE_mode == "4":
            全項目_df["逃げ残り成功_PREDICT値"] = 全項目_df["PREDICT"]
            全項目_df["逃げ残り成功_PREDICT値_順位"] = 全項目_df["PREDICT_順位"]
        else:
            print("予測段階_mode", 予測段階_mode)
            raise ValueError("OBJECTIVE_mode エラー が発生!", OBJECTIVE_mode)
    else:
        raise ValueError("予測段階_mode エラー が発生!", 予測段階_mode)

    print(scriptname, " 全項目_df 件数", len(全項目_df), racename)
    if racename[0:3] == "ALL":
        #
        # # predict 予想結果データを JRDB_DF_DIR feather に出力する
        out_file_path = (
            g.JRDB_DF_DIR
            + racename
            + 予測結果データ_ファイル名
            + "_"
            + 目的_mode
            + OBJECTIVE_mode
            + 芝ダート_mode
            + クラス_mode
            + ".feather"
        )
        出力ファイルの書き込み_script400(全項目_df, out_file_path)
    else:
        # 本番時はレース単位の結果データを JRDB_TEMP_DIR CSV に出力する
        # この CSV は確認用なので、レースが終われば削除して良い
        out_file_path = (
            g.JRDB_TEMP_DIR
            + racename
            + 予測結果データ_ファイル名
            + "_"
            + 目的_mode
            + OBJECTIVE_mode
            + 芝ダート_mode
            + クラス_mode
            + ".CSV"
        )
        出力ファイルの書き込み_script400(全項目_df, out_file_path)
    if racename[0:3] == "ALL" and 評価_mode is True and not 帯別predict_実行:
        出力時刻_文字列 = datetime.datetime.now().strftime("%H%M%S")
        importance_file_path = (
            g.JRDB_CSV_DIR
            + "標準_importance"
            + "_"
            + scriptname
            + "_"
            + 予測段階_mode
            + "_"
            + 目的_mode
            + OBJECTIVE_mode
            + 芝ダート_mode
            + クラス_mode
            + "_"
            + g.日付_文字列
            + "_"
            + 出力時刻_文字列
            + ".CSV"
        )
        # # shap は 学習済モデルと 特徴量(説明変数)(train validation test どれでも良い)
        # があれば作成できるので 未知のデータによる予想を行う関数 で実行する
        SHAPなどで特徴量の寄与度の表示を行う関数(
            model, X_test, 予測段階_mode, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, importance_file_path
        )

    else:
        # 本番の時は何もしない
        pass
    #
    end_time = time.perf_counter()
    elapsed_time = end_time - script_start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    return 全項目_df


# #######################################################################################################
# ##### メイン
# #######################################################################################################
def main(
    学習_テスト_mode,
    評価_mode,
    予測段階_mode,
    目的_mode,
    OBJECTIVE_mode,
    芝ダート_mode,
    クラス_mode,
    ハイパーパラメータ_可変値,
    目的変数_可変値,
    racename,
    未知のテストデータ_ファイル名,
    学習データ_ファイル名,
    予測結果データ_ファイル名,
    帯別スペシャリスト_フラグ=None,
    帯別スペシャリスト_対象帯のみ_フラグ=None,
):
    print("")
    # 開始
    start_time = time.perf_counter()
    script_start_time = start_time
    print(scriptname, "LGBM学習 開始", datetime.datetime.now().strftime(g.日付時刻表示形式))
    #
    if 予測段階_mode in {"1", "2"}:
        pass
    else:
        raise ValueError("予測段階_mode エラー が発生!", 予測段階_mode)
    #
    print(scriptname, "")
    if 学習_テスト_mode is True:
        print(scriptname, " 学習する モードです  学習 予想 のプロセスを実行します")
    else:
        print(scriptname, " 学習しない 予想 のみモードです 未知のデータ による予想 プロセスから実行します")
    #
    # 学習モデルのパス 目的_mode + OBJECTIVE_mode + 芝ダート_mode +クラス_mode で名前を設定する
    model_file_path = g.DICT_DIR + "model_450_LGBM_" + 目的_mode + OBJECTIVE_mode + 芝ダート_mode + クラス_mode + ".pkl"
    学習変数_list = 学習変数を動的にIMPORTする関数(目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode)
    if 学習_テスト_mode is True:
        # 学習データファイル のpath
        train_file_path_list = [g.JRDB_DF_DIR + racename + 学習データ_ファイル名 + ".feather"]
        # 学習データの準備を行う関数の実行
        (
            X_train,
            y_train,
            X_validation,
            y_validation,
            q_train,
            q_validation,
            学習用_オッズ配列,
            検証用_オッズ配列,
            学習用_レースID_配列,
            検証用_レースID_配列,
        ) = 学習データの準備を行う関数(
            train_file_path_list, 学習変数_list, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, 目的変数_可変値
        )

        # ###############################################################################################

        時系列データ分割による交差検証_mode = "1"
        # ※ "1" = 通常学習（時系列CVなし）。lgb_results_450_*.pkl が保存される。
        #    "2" = 時系列CV。fold_results_450_*.pkl が保存される。
        #    script457_学習診断.py は fold_results が存在するとそちらを優先するため、
        #    通常学習時は script457 側で fold_results pickle を削除する処理を入れている。

        # ###############################################################################################
        lgb_results = {}
        if 時系列データ分割による交差検証_mode == "1":
            model, best_iteration, lgb_results = 学習を行う関数(
                X_train=X_train,
                y_train=y_train,
                X_validation=X_validation,
                y_validation=y_validation,
                q_train=q_train,
                q_validation=q_validation,
                目的_mode=目的_mode,
                OBJECTIVE_mode=OBJECTIVE_mode,
                芝ダート_mode=芝ダート_mode,
                クラス_mode=クラス_mode,
                ハイパーパラメータ_可変値=ハイパーパラメータ_可変値,
            )
        elif 時系列データ分割による交差検証_mode == "2":
            model, best_iteration, lgb_results, fold_results_list = 時系列データ分割による交差検証で_学習を行う関数(
                元_X_train=X_train,
                元_y_train=y_train,
                元_X_validation=X_validation,
                元_y_validation=y_validation,
                元_q_train=q_train,
                元_q_validation=q_validation,
                目的_mode=目的_mode,
                OBJECTIVE_mode=OBJECTIVE_mode,
                芝ダート_mode=芝ダート_mode,
                クラス_mode=クラス_mode,
                ハイパーパラメータ_可変値=ハイパーパラメータ_可変値,
            )
            # fold_results_list を pickle 保存（script457_学習診断用）
            fold_results_pickle_path = (
                g.DICT_DIR + "fold_results_450_" + 目的_mode + OBJECTIVE_mode + 芝ダート_mode + クラス_mode + ".pkl"
            )
            出力ファイルの書き込み_script400(fold_results_list, fold_results_pickle_path)

        出力時刻_文字列 = datetime.datetime.now().strftime("%H%M%S")
        Best_Iteration時のスコア_file_path = (
            g.JRDB_CSV_DIR
            + "Best_Iteration時のスコア"
            + "_"
            + scriptname
            + "_"
            + 目的_mode
            + OBJECTIVE_mode
            + 芝ダート_mode
            + クラス_mode
            + "_"
            + g.日付_文字列
            + "_"
            + 出力時刻_文字列
            + ".CSV"
        )

        # ==============================================================================
        # 2025/08/09 Gemini-2.5-Pro ★★★ ここに分析関数の呼び出しを追加 ★★★
        # ==============================================================================
        # 学習済みモデルと学習データを使ってトラックバイアスを分析
        #############　トラックバイアスを分析する関数(model, X_train, y_train, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode)
        # ==============================================================================
        # 2025/08/09 Gemini-2.5-Pro ★★★ 追加はここまで ★★★
        # ==============================================================================
        Best_Iteration時のスコアを取得して保存する関数(
            model, best_iteration, lgb_results, OBJECTIVE_mode, Best_Iteration時のスコア_file_path
        )
        #
        # lgb_results を pickle 保存（script457_学習診断用）
        lgb_results_pickle_path = (
            g.DICT_DIR + "lgb_results_450_" + 目的_mode + OBJECTIVE_mode + 芝ダート_mode + クラス_mode + ".pkl"
        )
        出力ファイルの書き込み_script400(lgb_results, lgb_results_pickle_path)
        #
        学習曲線を表示する関数(model, lgb_results, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode)
        #
        model_type_name = 学習結果モデルの保存を行う関数(model, model_file_path)
        print(scriptname, " モデルタイプ名", model_type_name)

        # 2026/11/29 提案2対応（帯別スペシャリストモデル）:
        #   二値複勝（OBJECTIVE_mode=4）かつフラグ有効時、学習データを帯分割して2モデルを追加学習する。
        #   対象帯=複勝2.0〜5.9、その他帯=それ以外。単一モデルは従来どおり上で学習済み。
        帯別学習_実行 = 帯別スペシャリスト_フラグ and OBJECTIVE_mode == "4" and 学習用_オッズ配列 is not None
        if 帯別学習_実行:
            目標帯マスク_学習 = 帯別オッズマスクを作成する関数(学習用_オッズ配列)
            目標帯マスク_検証 = 帯別オッズマスクを作成する関数(検証用_オッズ配列)
            for 帯名, 帯マスク_学習, 帯マスク_検証 in (
                ("対象帯", 目標帯マスク_学習, 目標帯マスク_検証),
                ("その他帯", ~目標帯マスク_学習, ~目標帯マスク_検証),
            ):
                if 帯別スペシャリスト_対象帯のみ_フラグ and 帯名 == "その他帯":
                    print(scriptname, f" 帯別スペシャリスト_対象帯のみ有効のため {帯名} モデルは作成しません")
                    continue
                帯別学習件数 = int(np.count_nonzero(帯マスク_学習))
                帯別検証件数 = int(np.count_nonzero(帯マスク_検証))
                if 帯別学習件数 < 100 or 帯別検証件数 == 0:
                    print(
                        scriptname,
                        f" 帯別モデル {帯名} は学習{帯別学習件数}件・検証{帯別検証件数}件のためスキップします",
                    )
                    continue
                q_train_帯 = 帯フィルタ後のグループサイズを計算する関数(学習用_レースID_配列, 帯マスク_学習)
                q_validation_帯 = 帯フィルタ後のグループサイズを計算する関数(検証用_レースID_配列, 帯マスク_検証)
                model_帯, best_iteration_帯, _ = 学習を行う関数(
                    X_train=X_train[帯マスク_学習],
                    y_train=y_train[帯マスク_学習],
                    X_validation=X_validation[帯マスク_検証],
                    y_validation=y_validation[帯マスク_検証],
                    q_train=q_train_帯,
                    q_validation=q_validation_帯,
                    目的_mode=目的_mode,
                    OBJECTIVE_mode=OBJECTIVE_mode,
                    芝ダート_mode=芝ダート_mode,
                    クラス_mode=クラス_mode,
                    ハイパーパラメータ_可変値=ハイパーパラメータ_可変値,
                    帯別学習_フラグ=True,
                )
                帯別モデル_ファイルパス = model_file_path.replace(".pkl", "_" + 帯名 + ".pkl")
                学習結果モデルの保存を行う関数(model_帯, 帯別モデル_ファイルパス)
                print(
                    scriptname,
                    f" 帯別モデル {帯名} 学習完了 {帯別学習件数}件 保存先 {帯別モデル_ファイルパス}",
                )
    #
    # ########################################################################################################
    #

    未知のテストデータ_path = g.JRDB_DF_DIR + racename + 未知のテストデータ_ファイル名 + ".feather"

    #

    df = 未知のテストデータの準備を行う関数(
        未知のテストデータ_path, racename, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, 予測段階_mode
    )
    # レース単位 は遅いので使わない　PREDICT_一括_レース単位_モード = "レース単位"
    PREDICT_一括_レース単位_モード = "一括"
    予想結果_df = 未知のテストデータによる予想を行う関数(
        評価_mode,
        df,
        racename,
        学習変数_list,
        model_file_path,
        目的_mode,
        OBJECTIVE_mode,
        芝ダート_mode,
        クラス_mode,
        PREDICT_一括_レース単位_モード,
        予測段階_mode,
        予測結果データ_ファイル名,
        帯別スペシャリスト_フラグ=帯別スペシャリスト_フラグ,
        帯別スペシャリスト_対象帯のみ_フラグ=帯別スペシャリスト_対象帯のみ_フラグ,
    )
    #
    # #######################################################################3#################################
    #
    print("")
    end_time = time.perf_counter()
    elapsed_time = end_time - script_start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU処理時間", f"{elapsed_time:.2f}")
    print(scriptname, "LGBM学習 終了", datetime.datetime.now().strftime(g.日付時刻表示形式))


# ##################################################################################################################
# 本番運用の際は script463 から 未知のデータによる予想を行う関数 を呼び出されるときに
# 下記のようにして script463 からグローバル変数が変更される
# 他のモジュールの関数と同様に他のモジュールのグローバル変数も参照したり更新できる
# ##################################################################################################################
#
# ##################################################################################################################
if __name__ == "__main__":
    try:
        # # 2024/05/26 このブロック内のみで使用する_グローバル変数_学習_テスト_モード グローバル変数をやめてローカル変数にする
        このブロック内のみで使用する_グローバル変数_学習_テスト_モード = True
        # このブロック内のみで使用する_グローバル変数_学習_テスト_モード = False
        print(scriptname, " ")
        if このブロック内のみで使用する_グローバル変数_学習_テスト_モード is True:
            print(scriptname, " 学習する モードです  学習 予想 のプロセスを実行します")
        else:
            print(scriptname, " 学習しない 予想 のみモードです 未知のデータ による予想 プロセスから実行します")
        #
        このブロック内のみで使用する_グローバル変数_評価_モード = True
        print(scriptname, " ")
        if このブロック内のみで使用する_グローバル変数_評価_モード is True:
            print(scriptname, " 評価する モードです SHAP 混同行列 全ての評価プロセスを実行します")
        else:
            print(scriptname, " 評価しない モードです 全ての評価プロセスをスキップします")
        #
        このブロック内のみで使用する_グローバル変数_予測段階_mode = "1"
        このブロック内のみで使用する_グローバル変数_ハイパーパラメータ_可変値 = 0
        このブロック内のみで使用する_グローバル変数_目的変数_可変値 = 0
        このブロック内のみで使用する_グローバル変数_レースネーム = "ALL"
        このブロック内のみで使用する_グローバル変数_未知のテストデータ_ファイル名 = "_Z9_test_1"
        このブロック内のみで使用する_グローバル変数_学習データ_ファイル名 = "_Z9_train_1"
        このブロック内のみで使用する_グローバル変数_予測結果データ_ファイル名 = "_逃げ成功_予想結果"

        #
        (
            このブロック内のみで使用する_グローバル変数_目的_モード,
            このブロック内のみで使用する_グローバル変数_OBJECTIVE_モード,
            このブロック内のみで使用する_グローバル変数_芝ダート_モード,
            このブロック内のみで使用する_グローバル変数_クラス_モード,
        ) = 目的_OBJECTIVE_芝ダート_クラスを入力する関数()
        #
        main(
            このブロック内のみで使用する_グローバル変数_学習_テスト_モード,
            このブロック内のみで使用する_グローバル変数_評価_モード,
            このブロック内のみで使用する_グローバル変数_予測段階_mode,
            このブロック内のみで使用する_グローバル変数_目的_モード,
            このブロック内のみで使用する_グローバル変数_OBJECTIVE_モード,
            このブロック内のみで使用する_グローバル変数_芝ダート_モード,
            このブロック内のみで使用する_グローバル変数_クラス_モード,
            このブロック内のみで使用する_グローバル変数_ハイパーパラメータ_可変値,
            このブロック内のみで使用する_グローバル変数_目的変数_可変値,
            このブロック内のみで使用する_グローバル変数_レースネーム,
            このブロック内のみで使用する_グローバル変数_未知のテストデータ_ファイル名,
            このブロック内のみで使用する_グローバル変数_学習データ_ファイル名,
            このブロック内のみで使用する_グローバル変数_予測結果データ_ファイル名,
        )
        #
    except KeyboardInterrupt:
        print("Interrupted by Ctrl + C")
