# 過去7走連結 Z9 作成

import datetime
import inspect
import os

_分割結果 = os.path.basename(__file__).split("_", 1)
scriptname = _分割結果[0]
script処理名 = _分割結果[1][:-3]
import time
import pandas as pd
import numpy as np
import warnings

from script400_ファイル入出力 import (
    入力ファイルの読み込み_script400,
    出力ファイルの書き込み_script400,
)
from script410_項目定義 import (
    Z9_日本語項目名_list,
    Z9_日本語項目名_dtype_dict,
)

from script410_項目定義_桁数_dict import (
    日本語項目名_桁数_dict,
    日本語項目名_桁数対象外_自由記述list,
)

from script900_共通関数 import (
    racenameをRACEID_Rに変換する関数,
    メモリ解放EXEファイルを起動する関数,
    dtype辞書に基づいてdfの型を確定させる関数,
)

import script903_gという名前でimportしてgドットをグローバル変数とするための中身は空のスクリプト as g
from script904_共通グローバル変数_定義 import GLOBAL_HENSU_TEIGI_script904

# 共通グローバル変数_定義 関数の実行 最初に１回だけ実行する 変な位置だが3つをセットにしておくと実行を忘れない
# main()を飛ばして script905_共通グローバル変数_test.sub_1() されても大丈夫
GLOBAL_HENSU_TEIGI_script904()

# グローバル変数
g_racename = ""


def データの準備を行う関数():
    print("")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    start_time = time.perf_counter()
    script_start_time = start_time

    RACEID_R = racenameをRACEID_Rに変換する関数(g_racename)
    print(RACEID_R)
    if g_racename == "ALL":
        # 2026/09/20 antigravity Claude 修正
        # RACEID_U_範囲_min = "RX20150101"  + "0000" から "RX" + str(g.TRAINデータ開始年月日) + "0000" に変更
        print(
            scriptname,
            "Z9_過去7走連結データ の作成開始日は g.TRAINデータ開始年月日 ",
            str(g.TRAINデータ開始年月日),
            " です",
        )
        print("")
        RACEID_U_範囲_min = "RX" + str(g.TRAINデータ開始年月日) + "0000"
        RACEID_U_範囲_max = "RX" + g.前週確定開催日 + "9999"
        print(scriptname, "RACEID_U_範囲_min", RACEID_U_範囲_min, "～", "RACEID_U_範囲_max", RACEID_U_範囲_max)

    else:
        # 　本番レース予想の場合
        RACEID_U_範囲_min = RACEID_R + "00"
        RACEID_U_範囲_max = RACEID_R + "99"

    # 今回走(Z0)データの読込
    in_file_path_list = []
    if g_racename == "ALL":
        filename = "ALL_Z0_日本語_完成版"
        in_file_path_list.append(g.JRDB_DF_DIR + filename + ".feather")
        今回走_Z0_df = 入力ファイルの読み込み_script400(in_file_path_list)
    else:
        filename = g_racename + "_Z0_日本語_完成版"
        in_file_path_list.append(g.JRDB_TEMP_DIR + filename + ".feather")
        今回走_Z0_df = 入力ファイルの読み込み_script400(in_file_path_list)

    今回走_Z0_df = (今回走_Z0_df)[
        ((今回走_Z0_df)["AAA_RACEID_U"] >= RACEID_U_範囲_min) & ((今回走_Z0_df)["AAA_RACEID_U"] <= RACEID_U_範囲_max)
    ]
    print(
        "今回走_Z0_df        RACEID_U_範囲指定後",
        RACEID_U_範囲_min,
        "から",
        RACEID_U_範囲_max,
        "まで ",
        len(今回走_Z0_df),
        "件",
    )

    # 過去走マージ用の全件マスターZ0データの読込
    in_file_path_list_master = []
    if g_racename == "ALL":
        filename_master = "ALL_Z0_日本語_完成版"
    else:
        filename_master = "Z0_Master_開催日分_完成版"
    in_file_path_list_master.append(g.JRDB_DF_DIR + filename_master + ".feather")
    全件_Z0_Master_df = 入力ファイルの読み込み_script400(in_file_path_list_master)

    全件_Z0_Master_df = 全件_Z0_Master_df.drop_duplicates(subset=["AAA_RACEID_U"])

    # 過去7走_RACEID_U DF読込
    if g_racename == "ALL":
        過去走_RACEID_U_filename = "過去7走_RACEID_U"
    else:
        # 2025/02/14 script430_JRDB_前日バッチ で script423_開催日分の過去7走と開催日分のZ0_辞書を作成
        過去走_RACEID_U_filename = "過去7走_開催日分"
    in_file_path_list = []
    in_file_path_list.append(g.JRDB_DF_DIR + 過去走_RACEID_U_filename + ".feather")
    過去7走_RACEID_U_df = 入力ファイルの読み込み_script400(in_file_path_list)
    #

    #
    # 複数の df をリストに格納したときは (過去7走_RACEID_U_df[i]) のように () で囲んでやらないと key err になる
    # 条件式 & | を使うときも () で囲んでやらないと key err になる
    過去7走_RACEID_U_df = (過去7走_RACEID_U_df)[
        ((過去7走_RACEID_U_df)["Z0"] >= RACEID_U_範囲_min) & ((過去7走_RACEID_U_df)["Z0"] <= RACEID_U_範囲_max)
    ]

    print(
        "過去7走_RACEID_U_df RACEID_U_範囲指定後",
        RACEID_U_範囲_min,
        "から",
        RACEID_U_範囲_max,
        "まで ",
        len(過去7走_RACEID_U_df),
        "件",
    )

    # 経過時間を出力(秒)
    end_time = time.perf_counter()
    elapsed_time = end_time - script_start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return 過去7走_RACEID_U_df, 全件_Z0_Master_df, 今回走_Z0_df


# ------------------------------------------------------------------------------------
# 過去走取得ループ処理をしてZ0_Z7個別DFを作成する関数
# (Mergeベースの実装に変更)
# ------------------------------------------------------------------------------------
def 過去走取得ループ処理をしてZ0_Z7個別DFを作成する関数_新ロジック(
    g_racename, 過去7走DF項目名_list, 過去7走_RACEID_U_df, 全件_Z0_Master_df, 今回走_Z0_df
):
    print("")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    start_time = time.perf_counter()

    DF格納_list = []

    # 過去7走_RACEID_U_df の行順序が正解（基準）となります。
    # Z0（今回走）からZ7まで、すべての過去走データをマスタからマージで取得することで、
    # 行順序を確実に過去7走_RACEID_U_dfに合わせ、項目の重複や欠落を防ぎます。

    # 結合後の不整合を防ぐため、基準となるDFのインデックスをリセット
    基準_df = 過去7走_RACEID_U_df.reset_index(drop=True)
    今回走_Z0_df = 今回走_Z0_df.reset_index(drop=True)

    for i, Zi in enumerate(過去7走DF項目名_list):
        if Zi == "Z0":
            # Z0は今回走データなのでマージせずそのままリストに格納する
            DF格納_list.append(今回走_Z0_df)
            print(scriptname, f"格納完了:   {Zi} (要素数: {len(DF格納_list)}) df件数: {len(今回走_Z0_df)}")
        else:
            # 基準DFの Zi 列（RACEID_U）に対し、マスタ（全件_Z0_Master_df）から全特徴量をぶつける。
            # 全件_Z0_Master_df は全期間のデータを持っているため、古い過去走も正しく取得できます。
            merged_df = pd.merge(
                基準_df[[Zi]],
                全件_Z0_Master_df,
                left_on=Zi,
                right_on="AAA_RACEID_U",
                how="left",
            )

            # マージ用のキー列（左側のZi列）は不要なので削除し、マスタ側の項目のみ残します。
            # AAA_RACEID_U 等の項目は残り、後続の prefix 付与処理で Z1_ 等の名前に変わります。
            merged_df = merged_df.drop(columns=[Zi])

            DF格納_list.append(merged_df)
            print(scriptname, f"マージ完了: {Zi} (要素数: {len(DF格納_list)}) df件数: {len(merged_df)}")

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "過去7走DF項目名_list で loop CPU時間 (Merge適用) ", f"{elapsed_time:.2f}")

    return DF格納_list


def Z0_Z7個別dfを横連結してreindexしてZ9作成(g_racename, 過去7走DF項目名_list, DF格納_list):
    # g_racename は表示のためだけ
    print("")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    start_time = time.perf_counter()
    script_start_time = start_time

    if g_racename == "ALL":
        メモリ解放EXEファイルを起動する関数()
    else:
        pass

    for i, 過去7走DF項目名 in enumerate(過去7走DF項目名_list):
        # 項目名に前何走目の項目かがわかるように prefix を付加する
        if 過去7走DF項目名 == "Z0":
            # Z0_ は付けない
            pass
        else:
            # Z1_ から Z7_ まで プレフィックス prefix を付加する
            prefix_名 = 過去7走DF項目名 + "_"
            DF格納_list[i] = DF格納_list[i].add_prefix(prefix_名)

            # # # テスト時に prefix_項目名 と dtype を確認する
            # if i == 1:
            #     columns_list = DF格納_list[i].columns
            #     for Z_項目名 in columns_list:
            #         print(Z_項目名, DF格納_list[i][Z_項目名].dtype)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print("")
    print(scriptname, " 過去走_df                   Z1_  Z7_ prefix_名付加 CPU時間", f"{elapsed_time:.2f}")

    if g_racename == "ALL":
        メモリ解放EXEファイルを起動する関数()
    else:
        pass

    start_time = time.perf_counter()

    # リストから1つずつ順番に取り出しながら結合する（forループ方式）。
    # 6000項目超のALLモードでは逐次結合がメモリピークを抑えるのに有効です。
    print(scriptname, "逐次join開始前 DF格納_list 要素数", len(DF格納_list))

    # 先頭（Z0）を基点として取り出す
    df = DF格納_list[0]
    # Z1からZ7（インデックス1～7）を順番にjoinする
    for join_idx in range(1, len(DF格納_list)):
        temp_df = DF格納_list[join_idx]
        df = df.join(temp_df)
        del temp_df
        print(f"{scriptname} 過去走結合中: {join_idx}/7 完了")
        if g_racename == "ALL":
            メモリ解放EXEファイルを起動する関数()

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print("")
    print(scriptname, " 過去走_df Z0 から Z7                 join CPU時間", f"{elapsed_time:.2f}")

    start_time = time.perf_counter()

    # # Z9のみ項目を追加して項目順序を並べ直す
    # # 通常は 6秒 で終わるがメモリーの空きが少ないとすごく時間かかかる 200秒 から 300秒
    df = df.reindex(columns=Z9_日本語項目名_list)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print("")
    print(scriptname, " 過去走_df 連結後 Z9_日本語項目名          reindex CPU時間", f"{elapsed_time:.2f}")

    # 経過時間を出力(秒)
    end_time = time.perf_counter()
    elapsed_time = end_time - script_start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return df


def ベース項目名の最大値最小値平均値と順位を計算してdfの項目を編集する関数(
    df, ベース項目名, 数値が大きい方が良い項目_フラグ, 集計対象とする過去走の数
):
    # start_time = time.perf_counter()
    # print(
    #     scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    # )
    # 個別のCPU時間を表示するのが馬鹿馬鹿しいほど高速化できた
    ZX_集計項目名_最小値 = "ZX_" + ベース項目名[4:] + "_最小値"
    ZX_集計項目名_最小値_順位 = "ZX_" + ベース項目名[4:] + "_最小値_順位"
    ZX_集計項目名_最大値 = "ZX_" + ベース項目名[4:] + "_最大値"
    ZX_集計項目名_最大値_順位 = "ZX_" + ベース項目名[4:] + "_最大値_順位"
    ZX_集計項目名_単純平均値 = "ZX_" + ベース項目名[4:] + "_単純平均値"
    ZX_集計項目名_単純平均値_順位 = "ZX_" + ベース項目名[4:] + "_単純平均値_順位"
    ZX_集計項目名_補正平均値 = "ZX_" + ベース項目名[4:] + "_補正平均値"
    ZX_集計項目名_補正平均値_順位 = "ZX_" + ベース項目名[4:] + "_補正平均値_順位"

    # 今回走を含めるかどうかの判定
    # TYB_ や KYI_ で始まる項目は予想情報なので今回走(Z0)も含めて集計する
    今回走を含める_フラグ = False
    if ベース項目名.startswith("TYB_") or ベース項目名.startswith("KYI_"):
        今回走を含める_フラグ = True

    # # astype 高速化のための超重要ポイントastype # astype 高速化のための超重要ポイントastype ##########################
    # astype を大きな df で直接やると馬鹿みたいに時間がかかる np 0.00秒 => df 30秒
    # # astype 高速化のための超重要ポイントastype # astype 高速化のための超重要ポイントastype ##########################

    # float でないと計算できないのでastypeする
    # np.vstackを使って縦方向に配列を結合する　単純な1次元リストのようになる
    # np なので最小値、最大値、平均値なとが関数で超高速に計算できる
    # # メモリ節約でnp.float32型にしていると、roundが効かない np.float64型にキャストすると上手くいった
    # np.vstackに渡す配列のリストを動的に作成
    arrays_to_stack = []
    if 今回走を含める_フラグ:
        # 今回走(Z0)を追加 (プレフィックスなし)
        arrays_to_stack.append(df[ベース項目名].to_numpy().astype(np.float64))

    for i in range(集計対象とする過去走の数):
        z_item_name = f"Z{i + 1}_{ベース項目名}"
        arrays_to_stack.append(df[z_item_name].to_numpy().astype(np.float64))
    np_Z1_Z7 = np.vstack(arrays_to_stack)

    # print(scriptname, "DEBUG", ベース項目名, "結合数", len(arrays_to_stack))

    # -------------------------------------------------------------------------
    # 補正倍率リストの定義
    # -------------------------------------------------------------------------
    # 既存の通常項目用 (SED_ゴール600m前地点での先頭とのタイム差_順位に基づく重み)
    補正倍率_通常_list = [1.00, 0.90, 0.84, 0.79, 0.74, 0.69, 0.63]

    # 特記コード_逃げ成功_実測対期待値比_得点用 (script556 script557の分析結果に基づく2026/02/25最新の重み)

    # 未勝利 (芝・ダートの平均を四捨五入して算出)
    # 1.00, (0.566+0.573)/2, (0.329+0.320)/2, (0.153+0.111)/2, (0.057+0.056)/2,
    # (0.054+0.056)/2, (0.001+0.001)/2
    SKB_特記_逃げ成功_実測対期待値比_得点_未勝利_補正倍率_list = [1.00, 0.57, 0.32, 0.13, 0.06, 0.05, 0.00]

    # 古馬 (芝・ダートの平均を四捨五入して算出)
    # 1.00, (0.690+0.661)/2, (0.432+0.521)/2, (0.367+0.330)/2, (0.360+0.216)/2,
    # (0.292+0.190)/2, (0.202+0.155)/2
    SKB_特記_逃げ成功_実測対期待値比_得点_古馬_補正倍率_list = [1.00, 0.68, 0.48, 0.35, 0.29, 0.24, 0.18]
    # -------------------------------------------------------------------------

    戦歴_成績_補正が必要な_ベース項目名_list = [
        "KYI_展開予想_テン指数",
        "KYI_展開予想_ペース指数",
        "KYI_展開予想_上がり指数",
        "KYI_展開予想_位置指数",
        "KYI_展開予想_道中タイム差",
        "KYI_展開予想_ゴール600m前地点での先頭とのタイム差",
        "KYI_展開予想_ゴールタイム差",
        "SED_テン指数",
        "SED_前3Fタイム",
        "SED_C1角_番手順",
        "SED_C2角_番手順",
        "SED_C3角_番手順",
        "SED_C4角_番手順",
        "SED_C12角_番手順",
        "SED_C123角_番手順",
        "SED_C1234角_番手順",
        "SED_前3F先頭タイム差",
        "SED_前3F先頭タイム差順_得点",
        "SED_ゴール600m前地点での先頭とのタイム差",
        "SED_ゴール600m前地点での先頭とのタイム差順_得点",
    ]
    if ベース項目名 in 戦歴_成績_補正が必要な_ベース項目名_list:
        戦歴_成績_補正が必要な_ベース項目名_フラグ = True
    else:
        戦歴_成績_補正が必要な_ベース項目名_フラグ = False

    # 2025/03/13 deepseek
    # np.where 条件の事前定義をすることにより np.where 内の条件式が簡潔になり、可読性が向上します。
    # 事前定義しているため、 np.where のネストが深くなりすぎず、コードが読みやすくなります。
    # np.where はベクトル化された操作であり高速です。

    # # 戦歴_成績_補正が必要な_ベース項目名_フラグが True のとき、戦歴_着順_補正倍率_np を計算する
    # # 補正倍率を1にして初期化する
    戦歴_着順_補正倍率_np = 1.0

    if 戦歴_成績_補正が必要な_ベース項目名_フラグ is True:
        # 戦歴 着順 条件を事前に定義
        cond_戦数_1 = df["ZX_JRA_戦数"] == 1
        cond_戦数_3 = df["ZX_JRA_戦数"] <= 3
        cond_戦数_4 = df["ZX_JRA_戦数"] <= 4
        cond_戦数_99 = df["ZX_JRA_戦数"] <= 99

        cond_着順_3 = df["Z1_SED_確定_着順"] <= 3
        cond_着順_9 = df["Z1_SED_確定_着順"] <= 9

        # 戦歴数と前走着順に応じた補正倍率を計算 (np.selectで可読性向上)
        conditions = [
            cond_戦数_1 & cond_着順_3,
            cond_戦数_1 & cond_着順_9,
            cond_戦数_1,
            cond_戦数_3 & (df["Z1_SED_確定_着順"] <= 2),
            cond_戦数_3 & cond_着順_9,
            cond_戦数_3,
            cond_戦数_4 & cond_着順_3,
            cond_戦数_4 & cond_着順_9,
            cond_戦数_4,
            cond_戦数_99 & cond_着順_3,
            cond_戦数_99 & cond_着順_9,
        ]
        choices = [
            0.5,
            0.3,
            0.2,  # 戦数1
            1.0,
            0.6,
            0.4,  # 戦数3以下
            0.9,
            0.6,
            0.6,  # 戦数4以下
            1.0,
            0.8,  # 戦数99以下
        ]
        戦歴_着順_補正倍率_np = np.select(conditions, choices, default=1.0)

    # --------------------------------------------------------------------------------
    # 補正平均値の計算 (SKB_特記_逃げ成功_実測対期待値比_得点 の場合はクラス別リストを使用)
    # --------------------------------------------------------------------------------
    arrays_for_corrected_mean = []

    # 特記スコアかどうかを判定
    特記_逃げ成功_実測対期待値比_得点_フラグ = "SKB_特記_逃げ成功_実測対期待値比_得点" in ベース項目名

    # 特記スコアの場合は、クラス判定用条件を事前に作成
    if 特記_逃げ成功_実測対期待値比_得点_フラグ:
        # BAC_レース条件_種別: 13=3歳以上 または 14=4歳以上
        w_class_code = pd.to_numeric(df["BAC_レース条件_種別"], errors="coerce").fillna(0)
        cond_古馬 = w_class_code.isin([13, 14])

    if 今回走を含める_フラグ:
        # 今回走(Z0) の補正平均値用配列追加
        current_array_z0 = df[ベース項目名].to_numpy().astype(np.float64)
        # 今回走の補正倍率は 5.0 とする (最重要)
        correction_factor_z0 = 5.0

        if 数値が大きい方が良い項目_フラグ:
            corrected_array_z0 = current_array_z0 * correction_factor_z0
        else:
            corrected_array_z0 = current_array_z0 / correction_factor_z0

        arrays_for_corrected_mean.append(corrected_array_z0)

    for i in range(集計対象とする過去走の数):
        z_item_name = f"Z{i + 1}_{ベース項目名}"

        # 現在の項目のnumpy配列を取得
        current_array = df[z_item_name].to_numpy().astype(np.float64)

        if 特記_逃げ成功_実測対期待値比_得点_フラグ:
            # --- 特記スコアの場合：未勝利と古馬で補正倍率リストを切り替える ---
            未勝利倍率 = SKB_特記_逃げ成功_実測対期待値比_得点_未勝利_補正倍率_list[i]
            古馬倍率 = SKB_特記_逃げ成功_実測対期待値比_得点_古馬_補正倍率_list[i]

            # 行ごとに適用する倍率を変える (np.where)
            correction_factor_array = np.where(cond_古馬, 古馬倍率, 未勝利倍率)

            # 補正計算 (SKB_特記_逃げ成功_実測対期待値比_得点 は大きい方が良いので掛け算)
            if 数値が大きい方が良い項目_フラグ:
                corrected_array = current_array * correction_factor_array
            else:
                # ここは通らないはずだが汎用性のため記述
                corrected_array = current_array / correction_factor_array

        else:
            # --- 既存の通常項目の場合 ---
            correction_factor = 補正倍率_通常_list[i]

            # Z1のみ戦歴_着順_補正倍率_npを適用
            if i == 0:
                if 数値が大きい方が良い項目_フラグ:
                    corrected_array = current_array * correction_factor * 戦歴_着順_補正倍率_np
                else:
                    corrected_array = current_array / correction_factor / 戦歴_着順_補正倍率_np
            else:
                if 数値が大きい方が良い項目_フラグ:
                    corrected_array = current_array * correction_factor
                else:
                    corrected_array = current_array / correction_factor

        arrays_for_corrected_mean.append(corrected_array)

    np_Z1_Z7_補正平均値計算用 = np.vstack(arrays_for_corrected_mean)

    # start_time = time.perf_counter()

    # Z1からZ7 all nan のときは RuntimeWarning: Mean of empty slice が表示されるが、結果の平均値も nan なのでOK
    # RuntimeWarningを表示したくないときはここだけ抑制する。import warnings 必要
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        # # Z1からZ7 nanmin を 最小値 へ格納する
        df[ZX_集計項目名_最小値] = np.round(np.nanmin(np_Z1_Z7, axis=0), 2)
        # # Z1からZ7 nanmax を最大値 へ格納する
        df[ZX_集計項目名_最大値] = np.round(np.nanmax(np_Z1_Z7, axis=0), 2)
        if "_距離_数値" in ベース項目名:
            # 距離_数値は category 変数なので平均値 Z9 は100単位に四捨五入する
            # Z1からZ7 nanmean を 単純平均値 へ格納する
            df[ZX_集計項目名_単純平均値] = np.round(np.nanmean(np_Z1_Z7, axis=0), -2)
            # Z1からZ7 nanmean を 補正平均値 へ格納する
            df[ZX_集計項目名_補正平均値] = np.round(np.nanmean(np_Z1_Z7_補正平均値計算用, axis=0), -2)
        else:
            # Z1からZ7 nanmean を 単純平均値 へ格納する
            df[ZX_集計項目名_単純平均値] = np.round(np.nanmean(np_Z1_Z7, axis=0), 2)
            # Z1からZ7 nanmean を 補正平均値 へ格納する
            df[ZX_集計項目名_補正平均値] = np.round(np.nanmean(np_Z1_Z7_補正平均値計算用, axis=0), 2)

    if 数値が大きい方が良い項目_フラグ is True:
        昇順降順 = False
    else:
        昇順降順 = True

    # # # 数値項目が入ってない時に順位が全部 1 にならないよう max にするのは次の関数で処理でする
    同一値順位 = "min"
    # # # 2024/12/29 同点時はmaxにした方が悪影響が少ないかも
    # # 同一値順位 = "max"

    #
    df[ZX_集計項目名_最小値_順位] = df.groupby(df["AAA_RACEID_R"], observed=True)[ZX_集計項目名_最小値].rank(
        ascending=昇順降順, method=同一値順位
    )
    df[ZX_集計項目名_最大値_順位] = df.groupby(df["AAA_RACEID_R"], observed=True)[ZX_集計項目名_最大値].rank(
        ascending=昇順降順, method=同一値順位
    )
    df[ZX_集計項目名_単純平均値_順位] = df.groupby(df["AAA_RACEID_R"], observed=True)[ZX_集計項目名_単純平均値].rank(
        ascending=昇順降順, method=同一値順位
    )
    df[ZX_集計項目名_補正平均値_順位] = df.groupby(df["AAA_RACEID_R"], observed=True)[ZX_集計項目名_補正平均値].rank(
        ascending=昇順降順, method=同一値順位
    )

    df = 数値項目が入ってない時に順位を最大値にする関数(df, ZX_集計項目名_最小値, ZX_集計項目名_最小値_順位)
    df = 数値項目が入ってない時に順位を最大値にする関数(df, ZX_集計項目名_最大値, ZX_集計項目名_最大値_順位)
    df = 数値項目が入ってない時に順位を最大値にする関数(df, ZX_集計項目名_単純平均値, ZX_集計項目名_単純平均値_順位)
    df = 数値項目が入ってない時に順位を最大値にする関数(df, ZX_集計項目名_補正平均値, ZX_集計項目名_補正平均値_順位)

    # end_time = time.perf_counter()
    # elapsed_time = end_time - start_time
    # print(scriptname, inspect.currentframe().f_code.co_name, "CPU時間", f"{elapsed_time:.2f}")
    # print(
    #     scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    # )

    return df


def 数値項目が入ってない時に順位を最大値にする関数(df, 数値項目, 数値項目_順位, 最大順位=18):
    # AAA_RACEID_Rごとのユニーク値が1つしかないグループを取得
    target_groups = df.groupby("AAA_RACEID_R", observed=True)[数値項目].nunique()
    target_groups = target_groups[target_groups == 1].index

    # `AAA_RACEID_R` が `target_groups` に含まれる行を対象に `np.where` で更新
    mask = df["AAA_RACEID_R"].isin(target_groups)

    # マスクがTrueの行（全馬が同じ値のレース）の順位を固定値（最大順位）に設定
    df.loc[mask, 数値項目_順位] = 最大順位

    return df


def ベース項目名のZ0とZ1とZ2の変化を計算してdfの項目を編集する関数(df, ベース項目名):
    # 今走(Z0)、前走(Z1)、前々走(Z2)のカテゴリ変数の変化を比較し、連結文字列(特徴量)と変化フラグを作成する。
    # 2026/02/06 Gemini 安全性の向上:
    # BAC_クラス_コード の新馬(15)と未勝利(17)を同一視する処理において、df の列自体を書き換えて戻すのではなく、
    # comp_z0 などの**ローカル変数（Numpy配列）**を作成し、そこで置換を行っています。
    # これにより、「退避・復元」のプロセスが不要になり、バグの混入リスクがなくなりました。

    # 1. 項目名の定義
    Z1_項目名 = "Z1_" + ベース項目名
    Z2_項目名 = "Z2_" + ベース項目名

    ZX_変化_前1走_今走 = "ZX_" + ベース項目名[4:] + "_変化_前1走_今走"
    ZX_変化_前1走_今走_有無 = "ZX_" + ベース項目名[4:] + "_変化_前1走_今走_有無"
    ZX_変化_前2走_今走 = "ZX_" + ベース項目名[4:] + "_変化_前2走_今走"
    ZX_変化_前2走_今走_有無 = "ZX_" + ベース項目名[4:] + "_変化_前2走_今走_有無"
    ZX_変化_前2走_前1走 = "ZX_" + ベース項目名[4:] + "_変化_前2走_前1走"
    ZX_変化_前2走_前1走_有無 = "ZX_" + ベース項目名[4:] + "_変化_前2走_前1走_有無"

    # 2. データの前処理 (float化 -> 欠損値埋め -> int化 -> str化)
    # 作業用の一時的なSeriesを作成（df自体はまだ更新しない）
    # COBOLの Working-Storage Section 的な扱い
    col_z0 = df[ベース項目名].astype(float).fillna(0).astype(int).astype(str)
    col_z1 = df[Z1_項目名].astype(float).fillna(0).astype(int).astype(str)
    col_z2 = df[Z2_項目名].astype(float).fillna(0).astype(int).astype(str)

    # 3. ゼロ埋め処理 (特定のコードのみ)
    if ベース項目名 in ["BAC_クラス_コード", "AAA_場_コード"]:
        col_z0 = col_z0.str.zfill(2)
        col_z1 = col_z1.str.zfill(2)
        col_z2 = col_z2.str.zfill(2)

    # 4. 文字列連結特徴量の作成 (dfに代入)
    # ここで初めてdfを更新
    # 2026/02/23 前1走_今走 前2走_今走 前2走_前1走 に格納順序入替(高相関係数回避)
    df[ZX_変化_前1走_今走] = col_z1 + col_z0
    df[ZX_変化_前2走_今走] = col_z2 + col_z0
    df[ZX_変化_前2走_前1走] = col_z2 + col_z1

    # 5. 比較用の一時データの作成
    # 「新馬(15) と 未勝利(17) は同クラス」という特例ルールを適用するための比較用データ
    # 元の col_z0 などを書き換えず、比較専用の変数を用意する
    comp_z0 = col_z0.to_numpy()
    comp_z1 = col_z1.to_numpy()
    comp_z2 = col_z2.to_numpy()

    if ベース項目名 == "BAC_クラス_コード":
        # numpyの機能で高速に置換 (メモリ上の作業変数のみ変更)
        comp_z0 = np.where(comp_z0 == "15", "17", comp_z0)
        comp_z1 = np.where(comp_z1 == "15", "17", comp_z1)
        comp_z2 = np.where(comp_z2 == "15", "17", comp_z2)

    # 6. 変化有無フラグの作成 (np.whereの入れ子)
    # 2:同クラス(変化なし), 3:昇級/数値増, 1:降級/数値減

    # 今走 vs 前1走
    df[ZX_変化_前1走_今走_有無] = np.where(comp_z0 == comp_z1, 2, np.where(comp_z0 > comp_z1, 3, 1))

    # 今走 vs 前2走
    df[ZX_変化_前2走_今走_有無] = np.where(comp_z0 == comp_z2, 2, np.where(comp_z0 > comp_z2, 3, 1))

    # 前1走 vs 前2走
    df[ZX_変化_前2走_前1走_有無] = np.where(comp_z1 == comp_z2, 2, np.where(comp_z1 > comp_z2, 3, 1))

    # 7. 加工後の項目も一応dfに反映しておく（連結用文字列の元ネタとして整形済みの値を入れる）
    # ※元のコードでもdf[ベース項目名]自体を書き換えていたため、それに合わせる
    df[ベース項目名] = col_z0
    df[Z1_項目名] = col_z1
    df[Z2_項目名] = col_z2

    return df


def 今走と比較対象を比較して増減や増減率などを計算しdfを編集する関数(
    df, ベース項目名接尾辞, 今走の数値_Series, 比較対象の数値_Series, 比較タイプ接尾辞
):
    # 指定されたベース項目名について、現在の値と比較対象の値の増減、増減率、
    # 増減絶対値、増減絶対値率を計算し、DataFrameに追加する。
    # 引数:
    #   df                    : 処理対象のDataFrame
    #   ベース項目名接尾辞    : ベース項目名の接尾辞 (例: "距離_数値", "頭数")
    #   今走の数値_Series     : 現在のレース (Z0) の値のSeries
    #   比較対象の数値_Series : 比較対象のレース (Z1, Z2, 平均値など) の値のSeries
    #   比較タイプ接尾辞      : 比較タイプを示す接尾辞 (例: "今走_前1走", "今走_平均値")
    # 戻り値:
    #   計算結果が追加されたDataFrame

    # float型に変換（呼び出し元でastype済みの場合は不要だが、直接呼び出しにも対応するため変換する）
    今走の数値_Series = 今走の数値_Series.astype("float64")
    比較対象の数値_Series = 比較対象の数値_Series.astype("float64")

    # 分母ゼロ対策（比較対象の数値_Series が 0 のとき分母を nan にする）
    rate_denominator = np.where(比較対象の数値_Series == 0, np.nan, 比較対象の数値_Series)

    # 差分の計算
    diff = 今走の数値_Series - 比較対象の数値_Series

    rate = diff / rate_denominator
    abs_rate = np.abs(diff) / rate_denominator

    # 増 (Increase)
    df[f"ZX_{ベース項目名接尾辞}_{比較タイプ接尾辞}_増"] = np.where(diff > 0, diff, 0.0)
    # 増率
    df[f"ZX_{ベース項目名接尾辞}_{比較タイプ接尾辞}_増率"] = np.nan_to_num(np.where(diff > 0, rate, 0.0), nan=0.0)
    # 減 (Decrease)
    df[f"ZX_{ベース項目名接尾辞}_{比較タイプ接尾辞}_減"] = np.where(diff < 0, diff, 0.0)
    # 減率
    df[f"ZX_{ベース項目名接尾辞}_{比較タイプ接尾辞}_減率"] = np.nan_to_num(np.where(diff < 0, rate, 0.0), nan=0.0)
    # 増減
    df[f"ZX_{ベース項目名接尾辞}_{比較タイプ接尾辞}_増減"] = diff
    # 増減率
    df[f"ZX_{ベース項目名接尾辞}_{比較タイプ接尾辞}_増減率"] = np.nan_to_num(rate, nan=0.0)
    # 増減絶対値
    df[f"ZX_{ベース項目名接尾辞}_{比較タイプ接尾辞}_増減絶対値"] = np.abs(diff)
    # 増減絶対値率
    df[f"ZX_{ベース項目名接尾辞}_{比較タイプ接尾辞}_増減絶対値率"] = np.nan_to_num(abs_rate, nan=0.0)

    # 変化率
    df[f"ZX_{ベース項目名接尾辞}_{比較タイプ接尾辞}_変化率"] = np.where(
        比較対象の数値_Series == 0, 1.0, np.round(今走の数値_Series / 比較対象の数値_Series, 3)
    )

    return df


def 今走と過去最小値最大値を比較して増減率やレンジフラグなどを計算しdfを編集する関数(
    df, ベース項目名接尾辞, 今走の数値_Series, 最小値_Series, 最大値_Series
):
    # 現在の値と過去の最小値/最大値との比較に基づく増減、増減率、フラグを計算し、DataFrameに追加する。
    # 引数:
    #   df                 : 処理対象のDataFrame
    #   ベース項目名接尾辞 : ベース項目名の接尾辞 (例: "距離_数値", "頭数")
    #   今走の数値_Series  : 現在のレース (Z0) の値のSeries
    #   最小値_Series      : 過去の最小値のSeries
    #   最大値_Series      : 過去の最大値のSeries
    # 戻り値:
    #   計算結果が追加されたDataFrame

    今走の数値_Series = 今走の数値_Series.astype("float64")
    最小値_Series = 最小値_Series.astype("float64")
    最大値_Series = 最大値_Series.astype("float64")

    # 今走 vs 最小値
    df = 今走と比較対象を比較して増減や増減率などを計算しdfを編集する関数(
        df, ベース項目名接尾辞, 今走の数値_Series, 最小値_Series, "今走_最小値"
    )

    # 今走 vs 最大値
    df = 今走と比較対象を比較して増減や増減率などを計算しdfを編集する関数(
        df, ベース項目名接尾辞, 今走の数値_Series, 最大値_Series, "今走_最大値"
    )

    # BAC_距離_数値・BAC_頭数・BAC_馬体重 のみレンジフラグを追加
    if ベース項目名接尾辞 == "BAC_距離_数値" or ベース項目名接尾辞 == "BAC_頭数" or ベース項目名接尾辞 == "BAC_馬体重":
        df[f"ZX_{ベース項目名接尾辞}_今走_最小最大_レンジ内フラグ"] = np.where(
            (今走の数値_Series >= 最小値_Series) & (今走の数値_Series <= 最大値_Series), 1, 0
        )
        df[f"ZX_{ベース項目名接尾辞}_今走_最小最大_レンジ外フラグ"] = np.where(
            (今走の数値_Series < 最小値_Series) | (今走の数値_Series > 最大値_Series), 1, 0
        )
        df[f"ZX_{ベース項目名接尾辞}_今走_最小最大_下振れフラグ"] = np.where(今走の数値_Series < 最小値_Series, 1, 0)
        df[f"ZX_{ベース項目名接尾辞}_今走_最小最大_上振れフラグ"] = np.where(今走の数値_Series > 最大値_Series, 1, 0)

    return df


def ベース項目名のZ0とZ1とZ2と平均値の増減を計算してdfの項目を編集する関数(df, ベース項目名):
    Z1_項目名 = "Z1_" + ベース項目名
    Z2_項目名 = "Z2_" + ベース項目名
    ZX_単純平均値_項目名 = "ZX_" + ベース項目名[4:] + "_単純平均値"
    ZX_最小値_項目名 = "ZX_" + ベース項目名[4:] + "_最小値"
    ZX_最大値_項目名 = "ZX_" + ベース項目名[4:] + "_最大値"

    # df の列を float64 に変換する（一度だけ変換、呼び出し先では変換しない）
    df[ベース項目名] = df[ベース項目名].astype("float64")
    df[Z1_項目名] = df[Z1_項目名].astype("float64")
    df[Z2_項目名] = df[Z2_項目名].astype("float64")
    df[ZX_単純平均値_項目名] = df[ZX_単純平均値_項目名].astype("float64")
    df[ZX_最小値_項目名] = df[ZX_最小値_項目名].astype("float64")
    df[ZX_最大値_項目名] = df[ZX_最大値_項目名].astype("float64")

    # 分かりやすい変数名への代入（既にfloat64のSeriesを参照するだけ）
    今走の数値 = df[ベース項目名]
    前1走の数値 = df[Z1_項目名]
    前2走の数値 = df[Z2_項目名]
    単純平均の数値 = df[ZX_単純平均値_項目名]
    過去最小値の数値 = df[ZX_最小値_項目名]
    過去最大値の数値 = df[ZX_最大値_項目名]

    ベース項目名接尾辞 = ベース項目名[4:]  # 例: "距離_数値", "頭数", "馬体重"

    # --- 今走 vs 前1走 ---
    df = 今走と比較対象を比較して増減や増減率などを計算しdfを編集する関数(
        df, ベース項目名接尾辞, 今走の数値, 前1走の数値, "今走_前1走"
    )

    # --- 今走 vs 前2走 ---
    df = 今走と比較対象を比較して増減や増減率などを計算しdfを編集する関数(
        df, ベース項目名接尾辞, 今走の数値, 前2走の数値, "今走_前2走"
    )

    # --- 前1走 vs 前2走 ---
    df = 今走と比較対象を比較して増減や増減率などを計算しdfを編集する関数(
        df, ベース項目名接尾辞, 前1走の数値, 前2走の数値, "前1走_前2走"
    )

    # --- 今走 vs 平均値 ---
    df = 今走と比較対象を比較して増減や増減率などを計算しdfを編集する関数(
        df, ベース項目名接尾辞, 今走の数値, 単純平均の数値, "今走_平均値"
    )

    # --- 今走 vs 最小値/最大値 ---
    df = 今走と過去最小値最大値を比較して増減率やレンジフラグなどを計算しdfを編集する関数(
        df, ベース項目名接尾辞, 今走の数値, 過去最小値の数値, 過去最大値の数値
    )

    # --- Specific logic for BAC_距離_数値's 根幹非根幹_タイプ替りフラグ (kept separate as it's not a generic change feature) ---
    if ベース項目名 == "BAC_距離_数値":
        core_distances = [1200, 1600, 2000, 2400]

        # 各条件の真偽値（マスク）を作成
        is_current_core = 今走の数値.isin(core_distances)
        is_prev1_core = 前1走の数値.isin(core_distances)
        is_prev2_core = 前2走の数値.isin(core_distances)

        # Handle NaN values for previous distances, treat as "none" for flag purposes
        is_prev1_none = 前1走の数値.isna() | (前1走の数値 == 0)
        is_prev2_none = 前2走の数値.isna() | (前2走の数値 == 0)

        # 今走 vs 前1走
        conditions_z0_z1 = [
            is_prev1_none,
            is_current_core & is_prev1_core,
            is_current_core & ~is_prev1_core,
            ~is_current_core & is_prev1_core,
        ]
        choices_z0_z1 = ["9", "2", "1", "3"]
        df[f"ZX_{ベース項目名接尾辞}_今走_前1走_根幹非根幹_タイプ替りフラグ"] = np.select(
            conditions_z0_z1,
            choices_z0_z1,
            default="4",  # Default for ~is_current_core & ~is_prev1_core
        )

        # 今走 vs 前2走
        conditions_z0_z2 = [
            is_prev2_none,
            is_current_core & is_prev2_core,
            is_current_core & ~is_prev2_core,
            ~is_current_core & is_prev2_core,
        ]
        choices_z0_z2 = ["9", "2", "1", "3"]
        df[f"ZX_{ベース項目名接尾辞}_今走_前2走_根幹非根幹_タイプ替りフラグ"] = np.select(
            conditions_z0_z2, choices_z0_z2, default="4"
        )

        # 前1走 vs 前2走
        conditions_z1_z2 = [
            is_prev2_none,  # If prev2 is none, then prev1 vs prev2 is also "none"
            is_prev1_core & is_prev2_core,
            is_prev1_core & ~is_prev2_core,
            ~is_prev1_core & is_prev2_core,
        ]
        choices_z1_z2 = ["9", "2", "1", "3"]
        df[f"ZX_{ベース項目名接尾辞}_前1走_前2走_根幹非根幹_タイプ替りフラグ"] = np.select(
            conditions_z1_z2, choices_z1_z2, default="4"
        )

    # Round all new float columns to 2 decimal places
    for col in df.columns:
        if col.startswith(f"ZX_{ベース項目名接尾辞}") and df[col].dtype == "float64":
            df[col] = np.round(df[col], 2)

    return df


def ベース項目名の戦数を計算してdfの項目を編集する関数(df, ベース項目名):
    ZX_集計項目名 = "ZX_" + ベース項目名[4:]
    ZX_集計項目名_順位 = "ZX_" + ベース項目名[4:] + "_順位"

    match ベース項目名:
        #
        case "ZZZ_全部_戦数":
            df[ZX_集計項目名] = (
                df["KKA_JRA_1着_回数"]
                + df["KKA_JRA_2着_回数"]
                + df["KKA_JRA_3着_回数"]
                + df["KKA_JRA_着外_回数"]
                + df["KKA_交流_1着_回数"]
                + df["KKA_交流_2着_回数"]
                + df["KKA_交流_3着_回数"]
                + df["KKA_交流_着外_回数"]
                + df["KKA_その他_1着_回数"]
                + df["KKA_その他_2着_回数"]
                + df["KKA_その他_3着_回数"]
                + df["KKA_その他_着外_回数"]
            )
        case "ZZZ_JRA_戦数":
            df[ZX_集計項目名] = (
                df["KKA_JRA_1着_回数"] + df["KKA_JRA_2着_回数"] + df["KKA_JRA_3着_回数"] + df["KKA_JRA_着外_回数"]
            )
        case "ZZZ_昇級後_戦数":
            # KYI_初_クラスフラグ が "1" : 昇級初戦 で判定する
            # KYI_初_クラスフラグ を過去７走目から今走まで順番に見ていき、一番直近の KYI_初_クラスフラグ == "1" を優先する
            # # KYI_初_クラスフラグ == "1" 判定にすると 未勝利馬 や 地方初転入馬 が全部 9 になるが
            # # 2025/02/28 未勝利馬 や 地方初転入馬 は昇級の概念とは違うので 全部 9 のままで良い
            df[ZX_集計項目名] = 9
            # 過去走のループ (遠い過去から近い過去へ) Z7からZ1へ順番に判定していく
            # ★★★ この項目は常に過去7走を参照するため、引数ではなく固定値 "7" を使用する ★★★
            for i in range(7, 0, -1):
                df[ZX_集計項目名] = np.where((df[f"Z{i}_KYI_初_クラスフラグ"] == "1"), i + 1, df[ZX_集計項目名])
            df[ZX_集計項目名] = np.where((df["KYI_初_クラスフラグ"] == "1"), 1, df[ZX_集計項目名])
            # # KYI_初_クラスフラグ == "1" 判定にすると 未勝利馬 や 地方初転入馬 が全部 9 になるので df["ZX_JRA_戦数"] + 1 で補正できる
            # # 2025/02/28 未勝利馬 や 地方初転入馬 は昇級の概念とは違うので 全部 9 のままで良い
            # df[ZX_集計項目名] = np.where((df[ZX_集計項目名] > df["ZX_JRA_戦数"]), df["ZX_JRA_戦数"] + 1, df[ZX_集計項目名])
            #

        case _:
            #
            raise ValueError("ベース項目名 エラー !", ベース項目名)

    昇順降順 = True

    df[ZX_集計項目名] = df[ZX_集計項目名].fillna(0).astype("float64")

    # # # 数値項目が入ってない時に順位が全部 1 にならないよう max にするのは次の関数で処理でする
    同一値順位 = "min"
    df[ZX_集計項目名_順位] = df.groupby(df["AAA_RACEID_R"], observed=True)[ZX_集計項目名].rank(
        ascending=昇順降順, method=同一値順位
    )

    df = 数値項目が入ってない時に順位を最大値にする関数(df, ZX_集計項目名, ZX_集計項目名_順位)

    return df


def ベース項目名の先頭回数を計算してdfの項目を編集する関数(df, ベース項目名, 集計対象とする過去走の数):
    ZX_集計項目名 = "ZX_" + ベース項目名[4:]
    ZX_集計項目名_順位 = "ZX_" + ベース項目名[4:] + "_順位"
    ZX_集計項目名_頭数 = "ZX_" + ベース項目名[4:] + "_頭数"

    start_time = time.perf_counter()

    match ベース項目名:
        #
        case "ZZZ_ゴール600m前地点_先頭回数":
            print(scriptname, ZX_集計項目名)
            # 過去走分の該当列名をリストに格納
            cols_to_check = [""] * 集計対象とする過去走の数
            for i in range(集計対象とする過去走の数):
                cols_to_check[i] = f"Z{i + 1}_SED_ゴール600m前地点での先頭とのタイム差_順位"

            # 各行で条件に一致する回数を集計
            # まず、集計用の列を0で初期化
            df[ZX_集計項目名] = 0
            for col in cols_to_check:
                # (df[col] <= 1) は True/False のSeriesを返す。Trueは1, Falseは0として加算される
                # 2026/07/25 Cline
                # NA（欠損値）は False として扱い、加算時にNAが伝播しないようにする
                df[ZX_集計項目名] += (df[col] <= 1).fillna(False)
            # 2026/07/25 1.0 掛けて浮動小数点数化する
            df[ZX_集計項目名] = df[ZX_集計項目名] * 1.0

        case "ZZZ_後3Fタイム_最速回数":
            # 過去走分の該当列名をリストに格納
            cols_to_check = [""] * 集計対象とする過去走の数
            for i in range(集計対象とする過去走の数):
                cols_to_check[i] = f"Z{i + 1}_SED_後3Fタイム_順位"

            # 各行で条件に一致する回数を集計
            # まず、集計用の列を0で初期化
            df[ZX_集計項目名] = 0
            for col in cols_to_check:
                # (df[col] <= 1) は True/False のSeriesを返す。Trueは1, Falseは0として加算される
                # NA（欠損値）は False として扱い、加算時にNAが伝播しないようにする
                df[ZX_集計項目名] += (df[col] <= 1).fillna(False)
            # 2026/07/25 1.0 掛けて浮動小数点数化する
            df[ZX_集計項目名] = df[ZX_集計項目名] * 1.0

        case _:
            #
            raise ValueError("ベース項目名 エラー !", ベース項目名)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, ZX_集計項目名, "回数 CPU時間", f"{elapsed_time:.2f}")

    start_time = time.perf_counter()

    # 先頭回数 最速回数 が多い方が良い
    昇順降順 = False
    # # # 数値項目が入ってない時に順位が全部 1 にならないよう max にするのは次の関数で処理でする
    同一値順位 = "min"
    df[ZX_集計項目名_順位] = df.groupby(df["AAA_RACEID_R"], observed=True)[ZX_集計項目名].rank(
        ascending=昇順降順, method=同一値順位
    )
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, ZX_集計項目名, "groupby rank CPU時間", f"{elapsed_time:.2f}")

    # 数値項目が入ってない時に順位を最大値にする関数 より 回数がゼロの馬を最大値18にする方が良い(回数>0 が1頭のとき他の馬が2位になる)
    # 2026/07/25 Cline
    # NA（欠損値）は 0 に置き換えてから比較する（Int64型のNAが np.where でエラーになるため）
    df[ZX_集計項目名] = df[ZX_集計項目名].fillna(0)
    df[ZX_集計項目名_順位] = np.where((df[ZX_集計項目名] == 0), 18, df[ZX_集計項目名_順位])

    start_time = time.perf_counter()

    # レース内で回数 > 0 の馬の頭数を集計する（groupby + transform + sum）
    # True/False のSeriesをそのままsumすることで、条件に合う馬の頭数を各行に展開する
    条件フラグ_Series = df[ZX_集計項目名] > 0
    df[ZX_集計項目名_頭数] = 条件フラグ_Series.groupby(df["AAA_RACEID_R"], observed=True).transform("sum")

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, ZX_集計項目名, "groupby transform CPU時間", f"{elapsed_time:.2f}")

    return df


def 集計項目を計算してdfの項目を編集する関数(
    df,
    集計対象とする過去走の数,
):
    print("")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    start_time = time.perf_counter()
    script_start_time = start_time

    start_time = time.perf_counter()

    戦数ベース項目名_list = [
        "ZZZ_全部_戦数",
        "ZZZ_JRA_戦数",
        "ZZZ_昇級後_戦数",
    ]

    for i, ベース項目名 in enumerate(戦数ベース項目名_list):
        #
        df = ベース項目名の戦数を計算してdfの項目を編集する関数(df, ベース項目名)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "戦数 CPU時間", f"{elapsed_time:.2f}")

    # ベース項目名: 数値が大きい方が良い項目_フラグ
    最大値最小値平均値ベース項目名_dict = {
        "BAC_距離_数値": True,
        "BAC_頭数": True,
        # 2026/05/04 TYB_馬体重 追加
        "TYB_馬体重": True,
        # 2026/02/06 KYI_展開予想 今回走からZ7集計追加
        "KYI_展開予想_テン指数": True,
        "KYI_展開予想_ペース指数": True,
        "KYI_展開予想_上がり指数": True,
        "KYI_展開予想_位置指数": True,
        "KYI_展開予想_道中タイム差": True,
        "KYI_展開予想_ゴール600m前地点での先頭とのタイム差": True,
        "KYI_展開予想_ゴールタイム差": True,
        # 2026/02/05 KYI_馬特記_逃げ成功_実測対期待値比_得点 今回走からZ7集計追加
        "KYI_馬特記_逃げ成功_実測対期待値比_得点": True,
        # 2026/03/?? KYI_馬特記_逃げ残り成功_実測対期待値比_得点 今回走からZ7集計追加
        "KYI_馬特記_逃げ残り成功_実測対期待値比_得点": True,
        # 2026/03/02 KYI_馬特記_好走成功_実測対期待値比_得点 今回走からZ7集計追加
        "KYI_馬特記_好走成功_実測対期待値比_得点": True,
        "TYB_直前_騎手_巧拙レベル指数_1": True,
        "SED_確定_着順": False,
        "SED_確定_着順_得点": True,
        "SED_確定_逆着順": False,
        # 逃げ馬のみ得点化する ビリが良い得点になる
        "SED_確定_逆着順_得点": True,
        "SED_確定_インデックスメモリ指数": True,
        "SED_テン指数": True,
        "SED_上がり指数": True,
        "SED_馬ペース指数": True,
        "SED_前3Fタイム": False,
        "SED_後3Fタイム": False,
        "SED_C1角_番手順": False,
        "SED_C2角_番手順": False,
        "SED_C3角_番手順": False,
        "SED_C4角_番手順": False,
        "SED_C12角_番手順": False,
        "SED_C123角_番手順": False,
        "SED_C1234角_番手順": False,
        "SED_前3F先頭タイム差": True,  # 2026/07/21 修正 先頭馬がゼロでマイナス値が大きいほど後方になる
        "SED_前3F先頭タイム差順_得点": True,
        "SED_ゴール600m前地点での先頭とのタイム差": True,  # 2026/07/21 修正 先頭馬がゼロでマイナス値が大きいほど後方になる
        "SED_ゴール600m前地点での先頭とのタイム差順_得点": True,
        # 2026/01/24 SKB_特記_逃げ安心_得点、SKB_特記_逃げ不安_得点 Z1からZ7集計追加
        "SKB_特記_逃げ安心_得点": True,
        "SKB_特記_逃げ不安_得点": True,
        # 2026/01/28 SKB_特記_逃げ成功_実測対期待値比_得点 Z1からZ7集計追加
        "SKB_特記_逃げ成功_実測対期待値比_得点": True,
        # 2026/03/?? SKB_特記_逃げ残り成功_実測対期待値比_得点 Z1からZ7集計追加
        "SKB_特記_逃げ残り成功_実測対期待値比_得点": True,
        # 2026/03/02 SKB_特記_好走成功_実測対期待値比_得点 Z1からZ7集計追加
        "SKB_特記_好走成功_実測対期待値比_得点": True,
        "SRB_レース_レベル指数_前走_確定_単勝支持率_平均値": True,
        "SRB_レース_レベル指数_前走_確定_着順_得点_平均値": True,
        "SRB_レース_レベル指数_前走_インデックスメモリ指数_平均値": True,
        "SRB_レース_レベル指数_前走_前3Fタイム順_得点_平均値": True,
        "SRB_レース_レベル指数_前走_後3Fタイム順_得点_平均値": True,
        "SRB_レース_レベル指数_前走_前3F先頭タイム差順_得点_平均値": True,
        "SRB_レース_レベル指数_前走_ゴール600m前地点での先頭とのタイム差順_得点_平均値": True,
    }

    表示用_件数 = 0
    for i, (ベース項目名, 数値が大きい方が良い項目_フラグ) in enumerate(最大値最小値平均値ベース項目名_dict.items()):
        #
        df = ベース項目名の最大値最小値平均値と順位を計算してdfの項目を編集する関数(
            df, ベース項目名, 数値が大きい方が良い項目_フラグ, 集計対象とする過去走の数
        )
        表示用_件数 += 1
        if 表示用_件数 == 10:
            print("最大値最小値平均値と順位を計算中 件数", i + 1)
            表示用_件数 = 0

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "min max mean CPU時間", f"{elapsed_time:.2f}")

    start_time = time.perf_counter()

    変化ベース項目名_list = [
        "BAC_クラス_コード",
        "BAC_芝ダ障害_コード",
        "AAA_場_コード",
        "AAA_場_中央_ローカル_区分",
        "KYI_輸送区分",
        "AAA_内枠_外枠_区分",
    ]

    for i, ベース項目名 in enumerate(変化ベース項目名_list):
        #
        df = ベース項目名のZ0とZ1とZ2の変化を計算してdfの項目を編集する関数(df, ベース項目名)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "変化 CPU時間", f"{elapsed_time:.2f}")
    start_time = time.perf_counter()

    増減ベース項目名_list = [
        "BAC_距離_数値",
        "BAC_頭数",
        "TYB_馬体重",
        "TYB_直前_騎手_巧拙レベル指数_1",
        "SRB_レース_レベル指数_前走_確定_単勝支持率_平均値",
        "SRB_レース_レベル指数_前走_確定_着順_得点_平均値",
        "SRB_レース_レベル指数_前走_インデックスメモリ指数_平均値",
        "SRB_レース_レベル指数_前走_前3Fタイム順_得点_平均値",
        "SRB_レース_レベル指数_前走_後3Fタイム順_得点_平均値",
        "SRB_レース_レベル指数_前走_前3F先頭タイム差順_得点_平均値",
        "SRB_レース_レベル指数_前走_ゴール600m前地点での先頭とのタイム差順_得点_平均値",
    ]

    for i, ベース項目名 in enumerate(増減ベース項目名_list):
        #
        df = ベース項目名のZ0とZ1とZ2と平均値の増減を計算してdfの項目を編集する関数(df, ベース項目名)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "増減 CPU時間", f"{elapsed_time:.2f}")

    start_time = time.perf_counter()

    先頭回数ベース項目名_list = [
        "ZZZ_ゴール600m前地点_先頭回数",
        "ZZZ_後3Fタイム_最速回数",
    ]

    for i, ベース項目名 in enumerate(先頭回数ベース項目名_list):
        #
        df = ベース項目名の先頭回数を計算してdfの項目を編集する関数(df, ベース項目名, 集計対象とする過去走の数)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "先頭回数 最速回数 CPU時間", f"{elapsed_time:.2f}")

    # 経過時間を出力(秒)
    end_time = time.perf_counter()
    elapsed_time = end_time - script_start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return df


def 集計項目編集後のデータを整備する関数(df):
    start_time = time.perf_counter()
    print("\n")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    if g_racename == "ALL":
        メモリ解放EXEファイルを起動する関数()
    else:
        pass
    print("")
    print(scriptname, " 今回走が新馬戦 or ZX_JRA_戦数ゼロ 除外前 のデータ件数", len(df))
    # 今回走が新馬戦 を除く 新馬戦は Z1からZ7には必要なデータ
    # ZX_JRA_戦数ゼロ を除く
    print(" " * 80, df["BAC_クラス_コード"].tail(5))
    # 間違いやすいが & で繋がないとダメ
    df = df[(df["BAC_クラス_コード"] != "15") & (df["ZX_JRA_戦数"] > 0)]
    print("")
    print(scriptname, " 今回走が新馬戦 or ZX_JRA_戦数ゼロ 除外後 のデータ件数", len(df))

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return df


def Z9_日本語_DF_出力ファイル書込(racename, df, 出力ファイル名):
    # script433 で関数を定義して、他の script でインポートして使用する

    # 2026/07/25 項目毎に欠損値処理やto_numericや桁数揃えをする関数 を dtype辞書に基づいてdfの型を確定させる関数 に統合
    # float処理の無駄（astype(str)の二重変換、to_numeric後の再 float64変換）も同時に解消される
    呼び出し元説明 = 出力ファイル名 + "出力ファイルの書き込み から"
    df = dtype辞書に基づいてdfの型を確定させる関数(
        df=df,
        dtype_dict=Z9_日本語項目名_dtype_dict,
        呼び出し元説明=呼び出し元説明,
        # 桁数_dict=日本語項目名_桁数_dict,
        # 桁数対象外_list=日本語項目名_桁数対象外_自由記述list,
    )

    # 本番時は JRDB_TEMP_DIR の 個別 racename 付きファイル名
    if racename == "ALL":
        out_file_path = g.JRDB_DF_DIR + racename + "_" + 出力ファイル名 + ".feather"
    else:
        out_file_path = g.JRDB_TEMP_DIR + racename + "_" + 出力ファイル名 + ".feather"
    出力ファイルの書き込み_script400(df, out_file_path)

    # # 日本語項目名 を CSV 書込
    tail_df = df.tail(500)
    # 項目名を行にする
    tail_df = tail_df.T
    tail_df = tail_df.reset_index(drop=False)

    if racename == "ALL":
        out_file_path = g.JRDB_CSV_DIR + racename + "_" + 出力ファイル名 + "_" + "tail" + ".CSV"
        出力ファイルの書き込み_script400(tail_df, out_file_path)

    else:
        # 本番時はデバッグ用CSVの出力は不要のため、処理なし
        pass


# 本番運用時は racename に個別 racename がセットされて呼び出される
def main(racename):
    start_time = time.perf_counter()
    script_start_time = start_time
    print("\n")
    print(scriptname, script処理名, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式))

    global g_racename
    g_racename = racename

    print("g_racename", g_racename)

    集計対象とする過去走の数 = 7
    print(scriptname, "集計対象とする過去走の数", 集計対象とする過去走の数)
    print("")

    if g_racename == "ALL":
        メモリ解放EXEファイルを起動する関数()
    else:
        pass

    過去7走DF項目名_list = [
        "Z0",
        "Z1",
        "Z2",
        "Z3",
        "Z4",
        "Z5",
        "Z6",
        "Z7",
    ]

    過去7走_RACEID_U_df, 全件_Z0_Master_df, 今回走_Z0_df = データの準備を行う関数()

    # 高速マージ（新ロジック）を正式採用
    DF格納_list = 過去走取得ループ処理をしてZ0_Z7個別DFを作成する関数_新ロジック(
        g_racename, 過去7走DF項目名_list, 過去7走_RACEID_U_df, 全件_Z0_Master_df, 今回走_Z0_df
    )

    df = Z0_Z7個別dfを横連結してreindexしてZ9作成(g_racename, 過去7走DF項目名_list, DF格納_list)

    if g_racename == "ALL":
        メモリ解放EXEファイルを起動する関数()
    else:
        pass

    # ################################################# 主目的の関数

    df = 集計項目を計算してdfの項目を編集する関数(df, 集計対象とする過去走の数)

    # ################################################# 主目的の関数

    if g_racename == "ALL":
        メモリ解放EXEファイルを起動する関数()
    else:
        pass

    out_df = 集計項目編集後のデータを整備する関数(df)

    出力ファイル名 = "Z9_日本語_433"
    Z9_日本語_DF_出力ファイル書込(racename, out_df, 出力ファイル名)

    if g_racename == "ALL":
        メモリ解放EXEファイルを起動する関数()
    else:
        pass

    end_time = time.perf_counter()
    elapsed_time = end_time - script_start_time
    print(scriptname, "CPU時間", f"{elapsed_time:.2f}")
    print(scriptname, script処理名, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式))


if __name__ == "__main__":
    try:
        このブロック内のみで使用する_グローバル変数_レースネーム = "ALL"
        # このブロック内のみで使用する_グローバル変数_レースネーム = "20241109京都10R"
        main(このブロック内のみで使用する_グローバル変数_レースネーム)
    except KeyboardInterrupt:
        print("Interrupted by Ctrl + C")
        print("Interrupted by Ctrl + C")
