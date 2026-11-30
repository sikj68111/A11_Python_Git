# script450_レース単位にPREDICTを実行
import datetime
import inspect
import os

_分割結果 = os.path.basename(__file__).split("_", 1)
scriptname = _分割結果[0]
script処理名 = _分割結果[1][:-3]
import time
import numpy as np

import script903_gという名前でimportしてgドットをグローバル変数とするための中身は空のスクリプト as g
from script904_共通グローバル変数_定義 import GLOBAL_HENSU_TEIGI_script904

# 共通グローバル変数_定義 関数の実行 最初に１回だけ実行する 変な位置だが3つをセットにしておくと実行を忘れない
# main()を飛ばして script905_共通グローバル変数_test.sub_1() されても大丈夫
GLOBAL_HENSU_TEIGI_script904()

# スクリプト名取得（ログ出力用）


def レース単位にPREDICTを実行する関数(
    X_test,
    df,
    racename,
    未知のデータ_総件数,
    model,
    model_type_name,
    best_iteration,
):
    start_time = time.perf_counter()
    print("\n")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    # # # #############################################################################################＃
    # # # 通常は 未知のデータ を全部まとめて predict するが、
    # # # 本番はレース単位で predict するので GroupBy オブジェクトを使ってみたが、結果は変わらない
    # # # 2023/04/30 不思議だが　LGBMRanker も変わらない
    # # # GroupByオブジェクト を for で回すので以前はとても遅くなっていたが、かなり高速化された。分単位-->5000件/秒
    # # # 苦労して難しいロジックを作成したので残しておく
    # # # ##############################################################################################
    # # # GroupByオブジェクト を作成する(df がグループごとに入れ子になっている感じ)
    X_test_grp = X_test.groupby(df["AAA_RACEID_R"])
    print(scriptname, " 未知のデータ RACE数", len(X_test_grp), racename)
    w_group_count = 0  # grp件数
    w_X_test_count = 0  # 　明細件数
    表示用_group_件数 = 0  # grp件数
    # 最初に未知のデータ 総件数で空を確保
    y_pred = np.empty(未知のデータ_総件数)
    #
    # for loop で2つの変数を使って、グループの名前(key) すなわち AAA_RACEID_R と、key に対応するデータ df本体 を取り出す
    # 高速化のため model_type_name による場合分けの if を for loop の外に出す
    # 以前に Scikit-Learn を併用してときの名残ロジック
    # モデルタイプ名"LGBMClassifier"のときだけ predict_proba で予想確率を取得する 何もしないと 0 or 1 の2値結果になる
    if model_type_name == "LGBMClassifier" or model_type_name == "CalibratedClassifierCV":
        print(scriptname, " Scikit-Learn Wrapper Model: ", model_type_name)
        # # # GroupByオブジェクト を for で回すので　とても遅くなる
        for key_df, data_df in X_test_grp:
            # # 未知のデータ の予想クラス (予想クラス(0 or 1 閾値0.5)を返す) scikit-learn標準
            # y_pred = model.predict(data_df, num_iteration=best_iteration, num_threads=-1)
            # # 未知のデータ のクラス予想確率 (各クラスの予想確率 [クラス0の予想確率,クラス1の予想確率] を返す)
            y_pred_proba = model.predict_proba(data_df, num_iteration=best_iteration, num_threads=-1)
            y_pred_grp = y_pred_proba[:, 1]
            # grp毎の予想結果 ndarray を分解して格納する np.append は遅い
            for row in y_pred_grp:
                y_pred[w_X_test_count] = row
                w_X_test_count += 1
            #
            w_group_count += 1
    else:
        # Booster (ネイティブAPI) モデルの場合
        # objectiveがbinaryの場合、Booster.predict() はデフォルトで確率(0.0〜1.0)を返します。
        print(scriptname, " Native API Model: ", model_type_name)
        # # # GroupByオブジェクト を for で回すので　とても遅くなる
        for key_df, data_df in X_test_grp:
            # Booster.predict は確率を直接返すため、そのまま y_pred に格納します。
            y_pred_grp = model.predict(data_df, num_iteration=best_iteration, raw_score=False, num_threads=-1)
            # grp毎の予想結果 ndarray を結合する  np.append は遅い
            # y_pred = np.append(y_pred, y_pred_grp)  np.append は遅い
            # grp毎の予想結果 ndarray を分解して格納する np.append は遅い
            for row in y_pred_grp:
                y_pred[w_X_test_count] = row
                w_X_test_count += 1
            #
            w_group_count += 1
            表示用_group_件数 += 1
            if 表示用_group_件数 == 100:
                print("PREDICT 処理済みレース数", w_group_count)
                表示用_group_件数 = 0
    #
    print(scriptname, " predict grp_roop 数", w_group_count, racename)
    print(scriptname, " predict y_pred 件数", len(y_pred), racename)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return y_pred

    # # # #############################################################################################＃
    # # # 通常は 未知のデータ を全部まとめて predict するが、
    # # # 本番はレース単位で predict するので GroupBy オブジェクトを使ってみたが、結果は変わらない
    # # # 2023/04/30 不思議だが　LGBMRanker も変わらない
    # # # # # # GroupByオブジェクト を for で回すので以前はとても遅くなっていたが、かなり高速化された。分単位-->5000件/秒
    # # # 苦労して難しいロジックを作成したので残しておく
    # # # ここまで
    # # # ##############################################################################################
