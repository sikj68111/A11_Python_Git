# script450_データ準備
import datetime
import inspect
import os

_分割結果 = os.path.basename(__file__).split("_", 1)
scriptname = _分割結果[0]
script処理名 = _分割結果[1][:-3]
import time
import numpy as np
import pandas as pd

from script400_ファイル入出力 import (
    入力ファイルの読み込み_script400,
)

from script410_項目定義 import (
    Z9_日本語項目名_dtype_dict,
)

from script900_共通関数 import (
    standard_p,
    dtype辞書に基づいてdfの型を確定させる関数,
)

import script903_gという名前でimportしてgドットをグローバル変数とするための中身は空のスクリプト as g
from script904_共通グローバル変数_定義 import GLOBAL_HENSU_TEIGI_script904

# 共通グローバル変数_定義 関数の実行 最初に１回だけ実行する 変な位置だが3つをセットにしておくと実行を忘れない
# main()を飛ばして script905_共通グローバル変数_test.sub_1() されても大丈夫
GLOBAL_HENSU_TEIGI_script904()

# スクリプト名取得（ログ出力用）


def 逃げ成功_PREDICT値_順位が1位のデータを抽出する関数(df, 予測段階_mode, 目的_mode="1"):
    # 2026/11/12 目的_mode "2"/"C"/"D"（上がり最速馬モデル）は 一段階目予想1位〜3位の3頭を対象にする
    #   上がり最速馬は2番手でも展開面の優位性が予想1位ほど失われないため。
    #   母数が約3倍になることで 三段階目script927_568の買目条件推定の安定化を狙う。
    #   "1"/"A"/"B"（逃げ馬モデル）は従来どおり 予想1位の1頭のみ（2番手は逃げ馬の展開面の優位性がなくなるため）。
    if 目的_mode in ["2", "C", "D"]:
        _対象順位_リスト = [1, 2, 3]
    else:
        _対象順位_リスト = [1]
    # フィルタリング実行：対象順位のデータを抽出
    df = df[df["逃げ成功_PREDICT値_順位"].isin(_対象順位_リスト)].copy()
    print(scriptname, "#" * 50, "予測段階_mode: ", 予測段階_mode, " 目的_mode: ", 目的_mode)
    print(scriptname, "#" * 50, "逃げ成功_PREDICT値_順位が ", _対象順位_リスト, " を抽出後件数: ", len(df))

    if 予測段階_mode == "2":
        # 一段階目の PREDICT や PREDICT_順位 が残っていると、ややこしくなるのでクリアしておく
        df["PREDICT"] = 0.0
        df["PREDICT_順位"] = 0

    return df


# 学習と本番予想で同じセレクトを行う
def TRAIN_TESTデータをセレクトする関数(df, 芝ダート_mode, クラス_mode):
    print("")
    start_time = time.perf_counter()
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    # # 2026/08/06 異常時のみprint表示させる
    # print(df["BAC_芝ダ障害_コード"].tail(1))
    # print(df["BAC_レース条件_重量区分"].tail(1))
    # print(df["BAC_クラス_コード"].tail(1))
    # print(df["BAC_レース条件_種別"].tail(1))
    # print(df["ZX_JRA_戦数"].tail(1))
    # #

    芝ダート_mode_名 = ""
    クラス_mode_名 = ""

    match 芝ダート_mode:
        case "1":
            芝ダート_mode_名 = "芝"
        case "2":
            芝ダート_mode_名 = "ダート"
    match クラス_mode:
        case "1":
            クラス_mode_名 = "未勝利 3歳"
        case "2":
            クラス_mode_名 = "１勝以上 古馬"
    print(scriptname, 芝ダート_mode_名, クラス_mode_名, " " * 50, "セレクト前のデータ件数", len(df))

    match クラス_mode:
        case "1":
            df = df[
                (
                    (df["BAC_芝ダ障害_コード"] == 芝ダート_mode)
                    & (df["BAC_レース条件_重量区分"] != "99")
                    & (df["BAC_クラス_コード"] == "17")
                    & (df["BAC_レース条件_種別"] == "12")
                    & (df["ZX_JRA_戦数"] > 0)
                )
            ].copy(deep=True)
        case "2":
            df = df[
                (
                    (df["BAC_芝ダ障害_コード"] == 芝ダート_mode)
                    & (df["BAC_レース条件_重量区分"] != "99")
                    & (df["BAC_クラス_コード"] != "17")
                    & ((df["BAC_レース条件_種別"] == "13") | (df["BAC_レース条件_種別"] == "14"))
                    & (df["ZX_JRA_戦数"] > 0)
                )
            ].copy(deep=True)
        case _:
            raise ValueError("芝ダート_mode エラー が発生!", 芝ダート_mode)

    # # 出走取消馬を除く 障害戦を除く 新馬戦を除く
    # # 2025/02/13 LGBM学習や相関係数に影響するのでそれぞれのscriptで除外していたが script433_Z9_過去7走連結 で除外すると無駄がない
    # # Z1からZ7には必要なデータ
    # category から floatに変換した項目を category に戻す
    # すると A value is trying to be set on a copy of a slice from a DataFrame. という warning が出る
    # データフレームからのスライスのコピーに値が代入されようとしています。ということ。
    # データフレームから何らかの条件でデータを抽出した先のデータフレームに、値を代入しようとすると発生します。
    # 条件指定で抽出するところで、.copy() で、スライスではなくコピーであることを明示すれば、warning は出なくなります。

    print(scriptname, 芝ダート_mode_名, クラス_mode_名, " " * 50, "セレクト後のデータ件数", len(df))

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return df


def 学習変数を一時的に変更する関数(df, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, 学習変数を一時的に変更する_mode):
    #
    if 学習変数を一時的に変更する_mode is True:
        print(scriptname, inspect.currentframe().f_code.co_name, " 開始")

        print(scriptname, inspect.currentframe().f_code.co_name, " 変更しました")

    else:
        print(scriptname, inspect.currentframe().f_code.co_name, " 何もしません")

    return df


def データの標準化を行う関数(df, データの標準化を行う_mode=False):
    if データの標準化を行う_mode is True:
        # データの正規化(標準化)をする項目名を指定する
        columns2 = []
        if len(columns2) == 0:
            print(scriptname, inspect.currentframe().f_code.co_name, " 何もしません")
        else:
            # データの正規化(標準化)
            df[columns2] = df[columns2].apply(standard_p)
    else:
        print(scriptname, inspect.currentframe().f_code.co_name, " 何もしません")

    return df


#
# #################################################################################################
#
def 欠損値NaNを置換する関数(df, 欠損値NaNを置換する_mode=False):
    if 欠損値NaNを置換する_mode is True:
        print(scriptname, inspect.currentframe().f_code.co_name, " LGBM は欠損値NaNをうまく処理するので 何もしません")
        #
        # for 日本語項目名, 置換値 in Z9_日本語項目名_fillna_dict.items():
        #     # df に存在する項目のみ fillna する
        #     if 日本語項目名 in df.columns.to_numpy():
        #         if np.isnan(df[日本語項目名].to_numpy()).any():
        #             df[日本語項目名] = df[日本語項目名].fillna(置換値)
        #
    else:
        print(scriptname, inspect.currentframe().f_code.co_name, " 何もしません")

    return df


def 目的変数を動的にIMPORTする関数(df, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, 目的変数_可変値):
    # importlib.import_module() を使用して、モード引数から動的にモジュールを import する方式に変更
    # これにより 16個の import 文と辞書方式の選択ロジックが不要になる
    import importlib

    print("")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    # 2026/08/06 学習期間とテスト期間をずらして、3つのモデルを同時に使用するために追加
    # 買目JSON最適化のための2年間分のノーリークデータが確保できる。
    # 2026/10/23 "C" と "D" を "2" に変更
    if 目的_mode in ["A", "B"]:
        目的_mode = "1"
    elif 目的_mode in ["C", "D"]:
        目的_mode = "2"

    mode_key = 目的_mode + OBJECTIVE_mode + 芝ダート_mode + クラス_mode
    module_name = f"script002_目的変数変更_{mode_key}"

    module = importlib.import_module(module_name)
    func = getattr(module, "目的変数を変更する関数")

    df = func(df, 目的変数_可変値)
    print(scriptname, inspect.currentframe().f_code.co_name, func.__name__, "mode_key", mode_key)
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return df


def 学習変数を動的にIMPORTする関数(目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode):
    # importlib.import_module() を使用して、モード引数から動的にモジュールを import する方式に変更
    # これにより 16個の import 文と辞書方式の選択ロジックが不要になる
    import importlib

    print("")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    # 2026/08/06 学習期間とテスト期間をずらして、3つのモデルを同時に使用するために追加
    # 買目JSON最適化のための2年間分のノーリークデータが確保できる。
    # 2026/10/23 "C" と "D" を "2" に変更
    if 目的_mode in ["A", "B"]:
        目的_mode = "1"
    elif 目的_mode in ["C", "D"]:
        目的_mode = "2"

    mode_key = 目的_mode + OBJECTIVE_mode + 芝ダート_mode + クラス_mode
    module_name = f"script001_学習変数_{mode_key}"

    module = importlib.import_module(module_name)
    学習変数_list = module.学習変数.copy()

    print(scriptname, inspect.currentframe().f_code.co_name, "mode_key", f"{mode_key}, 項目数={len(学習変数_list)}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return 学習変数_list


def 学習データの準備を行う関数(
    train_file_path_list, 学習変数_list, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, 目的変数_可変値
):
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    # 学習用ファイルの読み込み
    df = 入力ファイルの読み込み_script400(train_file_path_list)

    # # 2026/02/17 OBJECTIVE_mode == "4" のときは 逃げ成功_PREDICT値_順位が 1位のみ を抽出する
    # # 2026/04/10 OBJECTIVE_mode == "4" のときは 逃げ成功_PREDICT値_順位が 3位以内 を抽出する
    # # OBJECTIVE_mode == "4" は予測段階_modeが1回目のときだけ学習モデルを作成する。
    # # 2026/11/12 目的_mode "2"/"C"/"D" は 予想1位〜3位の3頭を抽出する（"1"/"A"/"B" は予想1位のみ）
    予測段階_mode = "1"
    if OBJECTIVE_mode == "4":
        df = 逃げ成功_PREDICT値_順位が1位のデータを抽出する関数(df, 予測段階_mode, 目的_mode)
    else:
        pass

    # ラベルエンコーダーを先にやると BAC_クラス_コード などカテゴリ変数の中身が変わってしまうので データのセレクトができなくなる
    # # 本番モードでは出走馬を全部予想しないと頭数が変わるのでセレクトはしないとしていたが変更する。
    # 2022/05/06 本番モードもデータセレクトしてから予想する方が精度、回収率が上がるので考えた(全頭レースID馬番付き辞書ファイル作成)
    df = TRAIN_TESTデータをセレクトする関数(df, 芝ダート_mode, クラス_mode)
    #
    # 2026/03/16 TRAIN_TESTデータをセレクトする関数 から dtype辞書に基づいてdfの型を確定させる関数 を外に出す
    # TRAIN_TESTデータをセレクトする関数 は多数のscriptでimport している
    # dtype辞書に基づいてdfの型を確定させる関数 は6000項目を検索するので処理時間がかかる

    # # 2026/07/22 script900_共通関数 に統合して置き換え
    # df = dtype辞書に基づいてdfの型を確定させる関数(
    #     df=df,
    #     dtype_dict=Z9_日本語項目名_dtype_dict,
    #     呼び出し元説明=scriptname + "_" + script処理名 + " " + inspect.currentframe().f_code.co_name,
    # )

    学習変数を一時的に変更する_mode = False
    df = 学習変数を一時的に変更する関数(df, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, 学習変数を一時的に変更する_mode)
    # ここで目的変数を変更すれば大幅な時間節約になる 2023/05/14
    df = 目的変数を動的にIMPORTする関数(df, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, 目的変数_可変値)
    #
    # # 標準化を行う関数の実行 LGBMは無意味なのでやらない
    データの標準化を行う_mode = False
    df = データの標準化を行う関数(df, データの標準化を行う_mode)
    # # データを訓練用セットとパラメータ検証用セットに分割
    # # 未来から過去を予想すると未勝利は関係ないが、上級条件では強い馬が勝ち残っているので、リークになる可能性がある。
    # # 2019/06/01から降級制度がなくなったので勝馬の傾向は変わった筈

    TRAINデータ開始年月日 = g.TRAINデータ開始年月日
    TRAINデータ終了年月日 = g.TRAINデータ終了年月日
    VALIDATIONデータ開始年月日 = g.VALIDATIONデータ開始年月日
    VALIDATIONデータ終了年月日 = g.VALIDATIONデータ終了年月日
    # 2026/08/06 学習期間とテスト期間をずらして、3つのモデルを同時に使用するために追加
    # 買目JSON最適化のためのノーリークデータを確保する。
    # 2026/11/11 改定: 旧定義は「TRAIN開始 +20000 / +30000」という開始側基準だったため、
    #   TRAIN開始を 2015 に延長すると A/B の学習終了が 2017/2018 に飛び、
    #   script441 の未知テストA/B(2020/6〜, 2022/6〜) と食い違っていた。
    #   終了側の fold 境界を基準に「境界の直前12ヶ月=VALIDATION / それ以前=TRAIN」へ変更。
    #     A: TRAIN 20150599〜20190599 / VALIDATION 20190599〜20200599
    #     B: TRAIN 20150599〜20210599 / VALIDATION 20210599〜20220599
    #     1: TRAIN 20150599〜20230599 / VALIDATION 20230599〜20240599 (script904 の既定値)
    if 目的_mode in ["A", "C"]:
        VALIDATIONデータ終了年月日 = g.FOLD境界年月日_A
        TRAINデータ終了年月日 = VALIDATIONデータ終了年月日 - 10000
        VALIDATIONデータ開始年月日 = TRAINデータ終了年月日
    elif 目的_mode in ["B", "D"]:
        VALIDATIONデータ終了年月日 = g.FOLD境界年月日_B
        TRAINデータ終了年月日 = VALIDATIONデータ終了年月日 - 10000
        VALIDATIONデータ開始年月日 = TRAINデータ終了年月日

    # 2026/11/19 固定ラウンド学習(script450_学習.py の 固定ラウンド数_辞書)では VALIDATION を
    #   モデル選択に使わないため、VALIDATION をダミー期間(2015/06の1ヶ月=実在データ)に置き換え、
    #   TRAIN を各モードの旧VALIDATION終了(=fold境界の月)まで延長する。
    #   モード1/2: TRAIN 2015/06〜2024/05(約9年) / A/C: 〜2020/05 / B/D: 〜2022/05
    #   2015/06 の行は TRAIN とダミーVALIDATION の両方に載るが、valids は評価専用で学習に使われず
    #   固定ラウンド学習では early_stopping も無効のため実害はない。
    #   【復元方法】下の フラグ を False にするだけで元の12ヶ月VALIDATIONに戻る(他script変更不要)
    ダミーVALIDATION_フラグ = True
    if ダミーVALIDATION_フラグ:
        TRAINデータ終了年月日 = VALIDATIONデータ終了年月日  # 元の12ヶ月分をTRAINに編入
        VALIDATIONデータ開始年月日 = 20150599               # ダミー: 2015/06の1ヶ月
        VALIDATIONデータ終了年月日 = 20150699

    print(
        scriptname,
        "" * 50,
        目的_mode,
        "TRAINデータ開始年月日",
        TRAINデータ開始年月日,
        "終了年月日",
        TRAINデータ終了年月日,
    )
    print(
        scriptname,
        "" * 50,
        目的_mode,
        "VALIDATIONデータ開始年月日",
        VALIDATIONデータ開始年月日,
        "終了年月日",
        VALIDATIONデータ終了年月日,
    )

    X_train = df[
        (df["AAA_開催年月日_文字列"] > str(int(TRAINデータ開始年月日)))
        & (df["AAA_開催年月日_文字列"] < str(int(TRAINデータ終了年月日)))
    ]
    dfのtrain_最大年月日 = X_train["AAA_開催年月日_文字列"].max()
    dfのtrain_最小年月日 = X_train["AAA_開催年月日_文字列"].min()
    print(scriptname, "")
    print(
        scriptname, " " * 50, dfのtrain_最小年月日, "から ", dfのtrain_最大年月日, "まで train      件数", len(X_train)
    )
    X_validation = df[
        (df["AAA_開催年月日_文字列"] > str(int(VALIDATIONデータ開始年月日)))
        & (df["AAA_開催年月日_文字列"] < str(int(VALIDATIONデータ終了年月日)))
    ]
    dfのvalidation_最大年月日 = X_validation["AAA_開催年月日_文字列"].max()
    dfのvalidation_最小年月日 = X_validation["AAA_開催年月日_文字列"].min()
    print(
        scriptname,
        " " * 50,
        dfのvalidation_最小年月日,
        "から ",
        dfのvalidation_最大年月日,
        "まで validation 件数",
        len(X_validation),
    )
    # reset_index して 0 始まりの連番に振り直す
    X_train = X_train.reset_index(drop=True)
    #
    X_validation = X_validation.reset_index(drop=True)
    #
    # 2026/11/29 提案2対応（帯別スペシャリストモデル）:
    #   TYB_20分前_複勝オッズ による帯判定用配列とレースID配列を返す。
    #   帯別モデルを使わない場合は None を返す（従来と同一挙動）。
    #   学習変数による絞り込み（下の X_train = X_train[学習変数_list]）より前に取得する。
    学習用_オッズ配列 = None
    検証用_オッズ配列 = None
    学習用_レースID_配列 = None
    検証用_レースID_配列 = None
    if "TYB_20分前_複勝オッズ" in X_train.columns:
        学習用_オッズ配列 = X_train["TYB_20分前_複勝オッズ"].to_numpy()
        検証用_オッズ配列 = X_validation["TYB_20分前_複勝オッズ"].to_numpy()
        学習用_レースID_配列 = X_train["AAA_RACEID_R"].to_numpy()
        検証用_レースID_配列 = X_validation["AAA_RACEID_R"].to_numpy()
    # 特徴量と目的変数の分離
    # popで抽出したSeriesを列名付きのデータとして保持し続けたい場合は、to_frame()メソッドを使用して再度DataFrameに戻す
    y_train = X_train.pop("目的変数").to_frame()
    y_validation = X_validation.pop("目的変数").to_frame()
    # df のリストを2次元にすると残したい列項目を抽出できる
    X_train = X_train[学習変数_list]
    X_validation = X_validation[学習変数_list]
    # クエリー項目追加
    # "QUERY" はここだけで使用するので 学習変数_list に項目定義せず一時的な追加項目で良い
    X_train_件数 = len(X_train)
    w_辞書 = {"QUERY": [0] * X_train_件数}
    X_train_QUERY = pd.DataFrame(w_辞書)
    X_train = pd.concat([X_train, X_train_QUERY], axis=1)
    X_validation_件数 = len(X_validation)
    w_辞書 = {"QUERY": [0] * X_validation_件数}
    X_validation_QUERY = pd.DataFrame(w_辞書)
    X_validation = pd.concat([X_validation, X_validation_QUERY], axis=1)
    q_train = X_train.groupby(X_train["AAA_RACEID_R"]).count()["QUERY"].reset_index()
    q_train = q_train.drop("AAA_RACEID_R", axis=1)
    q_validation = X_validation.groupby(X_validation["AAA_RACEID_R"]).count()["QUERY"].reset_index()
    q_validation = q_validation.drop("AAA_RACEID_R", axis=1)
    # 2022/04/10散々苦労したが q_train と q_validation を numpy に変換したらいけた df も list もあかん
    q_train = q_train.to_numpy()
    q_validation = q_validation.to_numpy()
    # 2024/05/01 q_train q_validation は 1次元にしないと UserWarning が出る
    # UserWarning: Converting column-vector to 1d array_log_warning('Converting column-vector to 1d array')
    # # print(scriptname, "q_train.ndim", q_train.ndim)
    # # print(scriptname, "q_validation.ndim", q_validation.ndim)
    # # 次元を落とす
    q_train = np.reshape(q_train, (-1))
    q_validation = np.reshape(q_validation, (-1))
    # X_train　X_validation 学習変数 に "AAA_RACEID_U", "AAA_RACEID_R","QUERY" は要らない エラーになる
    X_train = X_train.drop(["AAA_RACEID_U", "AAA_RACEID_R", "QUERY"], axis=1)
    X_validation = X_validation.drop(["AAA_RACEID_U", "AAA_RACEID_R", "QUERY"], axis=1)
    print(scriptname, " ")
    print(scriptname, " " * 60, "train 要素数", len(X_train.columns))
    print(scriptname, " ")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return (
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
    )


def 未知のテストデータの準備を行う関数(
    未知のテストデータ_path, racename, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, 予測段階_mode
):
    print("")
    start_time = time.perf_counter()
    script_start_time = start_time
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    print("")
    # 未知のデータ の読み込み
    df = 入力ファイルの読み込み_script400([未知のテストデータ_path])

    if 予測段階_mode == "2" or OBJECTIVE_mode == "4":
        # 2026/11/12 目的_mode "2"/"C"/"D" は 予想1位〜3位の3頭を抽出する（"1"/"A"/"B" は予想1位のみ）
        df = 逃げ成功_PREDICT値_順位が1位のデータを抽出する関数(df, 予測段階_mode, 目的_mode)

    # ラベルエンコーダーを先にやると BAC_クラス_コード などカテゴリ変数の中身が変わってしまうので データのセレクトができなくなる
    # # 本番モードでは出走馬を全部予想しないと頭数が変わるのでセレクトはしないとしていたが変更する。
    # 2022/05/06 本番モードもデータセレクトしてから予想する方が精度、回収率が上がるので考えた(全頭レースID馬番付き辞書ファイル作成)
    df = TRAIN_TESTデータをセレクトする関数(df, 芝ダート_mode, クラス_mode)

    # dtype辞書に基づいてdfの型を確定させる関数 は6000項目を検索するので処理時間がかかる
    # 2026/07/22 script900_共通関数 に統合して置き換え
    # df = dtype辞書に基づいてdfの型を確定させる関数(
    #     df=df,
    #     dtype_dict=Z9_日本語項目名_dtype_dict,
    #     呼び出し元説明=scriptname + "_" + script処理名 + " " + inspect.currentframe().f_code.co_name,
    # )
    #
    学習変数を一時的に変更する_mode = False
    df = 学習変数を一時的に変更する関数(df, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, 学習変数を一時的に変更する_mode)

    if len(df) > 0:
        df_最大年月日 = df["AAA_開催年月日_文字列"].max()
        df_最小年月日 = df["AAA_開催年月日_文字列"].min()
        print(scriptname, "")
        print(scriptname, " " * 50, df_最小年月日, "から ", df_最大年月日, "まで predictする testデータ 件数", len(df))
        print(scriptname, "")
    else:
        # 本番では少頭数などの場合は予想しないので、predictするデータがない場合は処理を終了する
        print(scriptname, " predictするデータがありません。処理を終了します", racename)
        return df

    dfのtest_最大年月日 = df["AAA_開催年月日_文字列"].max()
    dfのtest_最小年月日 = df["AAA_開催年月日_文字列"].min()
    print(scriptname, "")
    print(scriptname, " " * 50, dfのtest_最小年月日, "から ", dfのtest_最大年月日, "まで test       件数", len(df))

    end_time = time.perf_counter()
    elapsed_time = end_time - script_start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    return df
