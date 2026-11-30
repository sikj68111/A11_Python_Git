# script431_Z0_作成
import datetime
import inspect
import time
import pandas as pd
import numpy as np
import pprint
import os

_分割結果 = os.path.basename(__file__).split("_", 1)
scriptname = _分割結果[0]
script処理名 = _分割結果[1][:-3]


from script400_ファイル入出力 import (
    入力ファイルの読み込み_script400,
    出力ファイルの書き込み_script400,
    入力PICKLEの読み込み_script400,
)

from script410_項目定義 import (
    日本語項目名_コメント項目有り_list,
    日本語項目名_コメント項目有り_dtype_dict,
    日本語項目名_コメント項目なし_list,
)

from script410_項目定義_桁数_dict import (
    日本語項目名_桁数_dict,
    日本語項目名_桁数対象外_自由記述list,
)

from script431_巨大forループ関数 import 新規追加項目や数値変換が必要な項目を巨大forループで編集する関数

from script481_Z0に過去7走からZ1追加 import Z0_DFに過去7走からZ1を追加する関数
from script433_Z9_過去7走連結 import 数値項目が入ってない時に順位を最大値にする関数

from script900_共通関数 import (
    メモリ解放EXEファイルを起動する関数,
    dtype辞書に基づいてdfの型を確定させる関数,
)


import script903_gという名前でimportしてgドットをグローバル変数とするための中身は空のスクリプト as g
from script904_共通グローバル変数_定義 import GLOBAL_HENSU_TEIGI_script904

# 共通グローバル変数_定義 関数の実行 最初に１回だけ実行する 変な位置だが3つをセットにしておくと実行を忘れない
GLOBAL_HENSU_TEIGI_script904()


G_本番モード = False

# 辞書ファイルをグローバル変数として定義
G_騎手マスタ_dict = {}
G_騎手_性能指数_時系列_dict = {}
G_騎手_巧拙レベル指数_時系列_dict = {}
G_調教師マスタ_dict = {}
G_調教師_巧拙レベル指数_時系列_dict = {}
G_馬マスタ_dict = {}
G_調教コース補正マスタ_dict = {}
G_特記コード_逃げ得点_dict = {}
G_Z1_SKB_特記コード別_逃げ成功_実測対期待値比_得点_dict = {}
G_Z1_SKB_特記コード別_逃げ残り成功_実測対期待値比_得点_dict = {}
G_Z1_SKB_特記コード別_好走成功_実測対期待値比_得点_dict = {}
G_KYI_馬特記コード別_逃げ成功_実測対期待値比_得点_dict = {}
G_KYI_馬特記コード別_逃げ残り成功_実測対期待値比_得点_dict = {}
G_KYI_馬特記コード別_好走成功_実測対期待値比_得点_dict = {}
G_CYB_調教_仕上指数変化別_逃げ成功_実測対期待値比_得点_dict = {}
G_CYB_調教_仕上指数変化別_逃げ残り成功_実測対期待値比_得点_dict = {}
G_CYB_調教_仕上指数変化別_好走成功_実測対期待値比_得点_dict = {}


def カテゴリ型項目の値を置き換えするために一時的に文字型に変換する関数(df):
    start_time = time.perf_counter()
    print("\n")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    # 文字型の数値項目を数値型に変換するのために category を str に変換する
    category型をstr型にastypeした_件数 = 0
    for 日本語項目名, 辞書のデータ型 in 日本語項目名_コメント項目有り_dtype_dict.items():
        if 辞書のデータ型 == "category":
            if df[日本語項目名].dtype == "category":
                if 日本語項目名 == "AAA_RACEID_R":
                    pass
                else:
                    category型をstr型にastypeした_件数 += 1
                    # print(scriptname, "category ==> str", 日本語項目名)
                    df[日本語項目名] = df[日本語項目名].astype("str")

    print(scriptname, "category型をstr型にastypeした_件数", category型をstr型にastypeした_件数, "件")

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return df


def 項目の値をREPLACEとNP_WHEREで一括置き換えする関数(df):
    start_time = time.perf_counter()
    print("\n")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    # replace 0.11秒 自分自身の項目しか更新できないが、文字列内の部分置換ができるのは replace だけ
    # TYB_馬体重_増減 "+ 2" や "- 4"のデータが存在する
    # df["TYB_馬体重_増減"] = df["TYB_馬体重_増減"].str.replace(" ", "")
    #
    # df.loc[df[ は代入できるのは 数値 だけで else も指定できない
    # np.where は 変数 が代入できて else も指定でる elseに np.where を入れて入れ子にもできる
    # 速度も高速で大差無し np.where が優れているので np.where を使う
    #
    # BAC_C4角_コース_コード はダートなどは設定がないので空白が 多い
    df["BAC_C4角_コース_コード"] = np.where(
        (df["BAC_C4角_コース_コード"].fillna("") == ""), "0", df["BAC_C4角_コース_コード"]
    )
    df["SED_C4角_コース_コード"] = np.where(
        (df["SED_C4角_コース_コード"].fillna("") == ""), "0", df["SED_C4角_コース_コード"]
    )
    #
    # BAC_WIN5フラグ は　1 2 3 4 5 空白が 多い
    df["BAC_WIN5フラグ"] = np.where((df["BAC_WIN5フラグ"].fillna("") == ""), "0", df["BAC_WIN5フラグ"])
    #
    # 重賞レース以外は空白 だが G "1" "2" "3" 数字が小さい方がレベルが高いので"9"にしておく
    df["BAC_レース条件_グレード"] = np.where(
        (df["BAC_レース条件_グレード"].fillna("") == ""), "9", df["BAC_レース条件_グレード"]
    )
    #

    df["KYI_脚質_コード"] = np.where((df["KYI_脚質_コード"].fillna("") == ""), "0", df["KYI_脚質_コード"])
    df["KYI_距離適性_コード"] = np.where((df["KYI_距離適性_コード"].fillna("") == ""), "0", df["KYI_距離適性_コード"])
    df["KYI_距離適性2_コード"] = np.where(
        (df["KYI_距離適性2_コード"].fillna("") == ""), "0", df["KYI_距離適性2_コード"]
    )
    # # 初出走はスペース は　float 変換できないので "77" にしておく
    df["KYI_ローテーション_コード"] = np.where(
        (df["KYI_ローテーション_コード"].fillna("") == ""), "77", df["KYI_ローテーション_コード"]
    )
    # 数字が小さい方が良い評価なので "9" "99" にしておく
    df["KYI_上昇度_コード"] = np.where((df["KYI_上昇度_コード"].fillna("") == ""), "9", df["KYI_上昇度_コード"])
    df["KYI_調教矢印_コード"] = np.where((df["KYI_調教矢印_コード"].fillna("") == ""), "9", df["KYI_調教矢印_コード"])
    df["KYI_厩舎評価_コード"] = np.where((df["KYI_厩舎評価_コード"].fillna("") == ""), "9", df["KYI_厩舎評価_コード"])
    df["KYI_蹄_コード"] = np.where((df["KYI_蹄_コード"].fillna("") == ""), "99", df["KYI_蹄_コード"])
    df["KYI_重適正_コード"] = np.where((df["KYI_重適正_コード"].fillna("") == ""), "9", df["KYI_重適正_コード"])
    df["KYI_能力クラス_コード"] = np.where(
        (df["KYI_能力クラス_コード"].fillna("") == ""), "99", df["KYI_能力クラス_コード"]
    )
    df["SED_能力クラス_コード"] = np.where(
        (df["SED_能力クラス_コード"].fillna("") == ""), "99", df["SED_能力クラス_コード"]
    )

    df["KYI_ブリンカー区分"] = np.where((df["KYI_ブリンカー区分"].fillna("") == ""), "0", df["KYI_ブリンカー区分"])
    df["KYI_前日_騎手_見習い区分"] = np.where(
        (df["KYI_前日_騎手_見習い区分"].fillna("") == ""), "0", df["KYI_前日_騎手_見習い区分"]
    )
    df["TYB_直前_騎手_見習い区分"] = np.where(
        (df["TYB_直前_騎手_見習い区分"].fillna("") == ""), "0", df["TYB_直前_騎手_見習い区分"]
    )

    df["KYI_芝適性_コード"] = np.where((df["KYI_芝適性_コード"].fillna("") == ""), "9", df["KYI_芝適性_コード"])
    df["KYI_ダ適性_コード"] = np.where((df["KYI_ダ適性_コード"].fillna("") == ""), "9", df["KYI_ダ適性_コード"])

    df["KYI_前日_取消フラグ"] = np.where((df["KYI_前日_取消フラグ"].fillna("") == ""), "0", df["KYI_前日_取消フラグ"])
    df["TYB_直前_取消_フラグ"] = np.where(
        (df["TYB_直前_取消_フラグ"].fillna("") == ""), "0", df["TYB_直前_取消_フラグ"]
    )

    df["KYI_馬主会_コード"] = np.where((df["KYI_馬主会_コード"].fillna("") == ""), "00", df["KYI_馬主会_コード"])
    df["KYI_馬記号_コード"] = np.where((df["KYI_馬記号_コード"].fillna("") == ""), "00", df["KYI_馬記号_コード"])
    df["KYI_輸送区分"] = np.where((df["KYI_輸送区分"].fillna("") == ""), "0", df["KYI_輸送区分"])

    df["KYI_展開参考_前走_コード"] = np.where(
        (df["KYI_展開参考_前走_コード"].fillna("") == ""), "0", df["KYI_展開参考_前走_コード"]
    )
    df["KYI_展開参考_前走騎手_コード"] = np.where(
        (df["KYI_展開参考_前走騎手_コード"].fillna("") == ""), "00000", df["KYI_展開参考_前走騎手_コード"]
    )
    df["KYI_万券印"] = np.where((df["KYI_万券印"].fillna("") == ""), "0", df["KYI_万券印"])
    df["KYI_休養理由分類_コード"] = np.where(
        (df["KYI_休養理由分類_コード"].fillna("") == ""), "00", df["KYI_休養理由分類_コード"]
    )
    df["KYI_入厩年月日_文字列"] = np.where(
        (df["KYI_入厩年月日_文字列"].fillna("") == ""), "00000000", df["KYI_入厩年月日_文字列"]
    )
    df["KYI_厩舎ランク_コード"] = np.where(
        (df["KYI_厩舎ランク_コード"].fillna("") == ""), "99", df["KYI_厩舎ランク_コード"]
    )
    df["KYI_展開予想_展開記号_コード"] = np.where(
        (df["KYI_展開予想_展開記号_コード"].fillna("") == ""), "0", df["KYI_展開予想_展開記号_コード"]
    )

    df["JOA_消し印_コード"] = np.where((df["JOA_消し印_コード"].fillna("") == ""), "0", df["JOA_消し印_コード"])
    df["JOA_厩舎番記者番付バンカーバスタ印"] = np.where(
        (df["JOA_厩舎番記者番付バンカーバスタ印"].fillna("") == ""), "0", df["JOA_厩舎番記者番付バンカーバスタ印"]
    )

    df["SED_コース取り_コード"] = np.where(
        (df["SED_コース取り_コード"].fillna("") == ""), "9", df["SED_コース取り_コード"]
    )
    df["SED_上昇度_コード"] = np.where((df["SED_上昇度_コード"].fillna("") == ""), "9", df["SED_上昇度_コード"])
    df["SED_馬体_コード"] = np.where((df["SED_馬体_コード"].fillna("") == ""), "9", df["SED_馬体_コード"])
    df["TYB_馬体_コード"] = np.where((df["TYB_馬体_コード"].fillna("") == ""), "9", df["TYB_馬体_コード"])
    df["SED_気配_コード"] = np.where((df["SED_気配_コード"].fillna("") == ""), "99", df["SED_気配_コード"])
    df["TYB_気配_コード"] = np.where((df["TYB_気配_コード"].fillna("") == ""), "99", df["TYB_気配_コード"])

    df["SED_レース脚質_コード"] = np.where(
        (df["SED_レース脚質_コード"].fillna("") == ""), "0", df["SED_レース脚質_コード"]
    )
    df["SED_レースペース流れ_コード"] = np.where(
        (df["SED_レースペース流れ_コード"].fillna("") == ""), "00", df["SED_レースペース流れ_コード"]
    )
    df["SED_馬ペース流れ_コード"] = np.where(
        (df["SED_馬ペース流れ_コード"].fillna("") == ""), "00", df["SED_馬ペース流れ_コード"]
    )
    df["SED_C4角_コース取り_コード"] = np.where(
        (df["SED_C4角_コース取り_コード"].fillna("") == ""), "9", df["SED_C4角_コース取り_コード"]
    )
    df["SRB_ペースアップ位置_コード"] = np.where(
        (df["SRB_ペースアップ位置_コード"].fillna("") == ""), "0", df["SRB_ペースアップ位置_コード"]
    )

    for 日本語項目名 in df.columns.to_list():
        if "KYI_印_コード_" in 日本語項目名:
            df[日本語項目名] = np.where((df[日本語項目名].fillna("") == ""), "99", df[日本語項目名])
        elif "KYI_展開予想" in 日本語項目名 and "内外_コード" in 日本語項目名:
            df[日本語項目名] = np.where((df[日本語項目名].fillna("") == ""), "9", df[日本語項目名])
        elif "KYI_体型" in 日本語項目名:
            df[日本語項目名] = np.where((df[日本語項目名].fillna("") == ""), "0", df[日本語項目名])
        elif "KYI_馬特記" in 日本語項目名:
            df[日本語項目名] = np.where((df[日本語項目名].fillna("") == ""), "000", df[日本語項目名])
        elif "KYI_初_" in 日本語項目名:
            df[日本語項目名] = np.where((df[日本語項目名].fillna("") == ""), "0", df[日本語項目名])
        elif "TYB_" in 日本語項目名 and "印" in 日本語項目名:
            df[日本語項目名] = np.where((df[日本語項目名].fillna("") == ""), "0", df[日本語項目名])
        elif "CHA_本追切_" in 日本語項目名 and "_コード" in 日本語項目名:
            df[日本語項目名] = np.where((df[日本語項目名].fillna("") == ""), "0", df[日本語項目名])
        elif "SKB_" in 日本語項目名 and "_コード" in 日本語項目名:
            df[日本語項目名] = np.where((df[日本語項目名].fillna("") == ""), "000", df[日本語項目名])
        elif "SRB_トラックバイアス" in 日本語項目名 and "_コード" in 日本語項目名:
            df[日本語項目名] = np.where((df[日本語項目名].fillna("") == ""), "00000", df[日本語項目名])
        else:
            pass
    #
    # # 1着馬のタイム差は強制的にゼロにする JRDBの元データは２着馬とのタイム差が入っているのでややこしい
    # # 数値化する前にやるときは 着順は 2桁文字列 "01" で判定する
    df["SED_着_タイム差"] = np.where((df["SED_確定_着順"] == "01"), 0, df["SED_着_タイム差"])

    # 特記コード列のリスト
    特記コード列_リスト = [
        "SKB_特記_コード01",
        "SKB_特記_コード02",
        "SKB_特記_コード03",
        "SKB_特記_コード04",
        "SKB_特記_コード05",
        "SKB_特記_コード06",
    ]
    #  特記コードの欠損値(NaN)や空白を '000' で埋めて、必ず文字列型にする
    # (COBOLの REDEFINES や INITIALIZE に近い発想です)
    for 特記コード列 in 特記コード列_リスト:
        # まず欠損を0埋め
        df[特記コード列] = df[特記コード列].fillna("000")
        # 空文字や'0'、'0.0'などを'000'に統一する補正（必要に応じて）
        df[特記コード列] = np.where(
            (df[特記コード列].fillna("") == "")
            | (df[特記コード列].fillna("") == "0")
            | (df[特記コード列].fillna("") == "nan"),
            "000",
            df[特記コード列],
        )
        # 3桁ゼロ埋め（念のため）
        df[特記コード列] = df[特記コード列].str.zfill(3)

    # 馬特記コード列のリスト (辞書キーと合わせるため3桁ゼロ埋め処理を追加)
    馬特記コード列_リスト = [
        "KYI_馬特記_コード01",
        "KYI_馬特記_コード02",
        "KYI_馬特記_コード03",
    ]
    #
    for 馬特記コード列 in 馬特記コード列_リスト:
        df[馬特記コード列] = df[馬特記コード列].fillna("000")
        df[馬特記コード列] = np.where(
            (df[馬特記コード列].fillna("") == "")
            | (df[馬特記コード列].fillna("") == "0")
            | (df[馬特記コード列].fillna("") == "nan"),
            "000",
            df[馬特記コード列],
        )
        df[馬特記コード列] = df[馬特記コード列].str.zfill(3)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return df


# 2026/07/25 廃止：script900_共通関数.py の dtype辞書に基づいてdfの型を確定させる関数 に統合済。
# 呈等機能は 桁数_dict=日本語項目名_桁数_dict を引数で渡すことで実現する。
# バックアップファイル参照用に残す。新規呼び出し禁止。
def 項目毎に欠損値処理やto_numericや桁数揃えをする関数(df):
    start_time = time.perf_counter()
    print("\n")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    欠損値処理などをした項目数 = 0

    欠損値処理などをした累積時間_dict = {
        "float_astype_str": 0.0,
        "float_strip": 0.0,
        "float_to_numeric": 0.0,
        "float_astype_float": 0.0,
        "category_astype_str": 0.0,
        "category_正規表現ドットゼロ除去": 0.0,
        "category_replace辞書": 0.0,
        "category_zfill": 0.0,
        "category_seriesをdfに格納": 0.0,
    }

    for 日本語項目名, データ型 in 日本語項目名_コメント項目有り_dtype_dict.items():
        if 日本語項目名 not in df.columns:
            continue
        欠損値処理などをした項目数 += 1
        if 欠損値処理などをした項目数 % 100 == 0:
            print(scriptname, "欠損値処理などをした項目数 ・・・ 途中経過", 欠損値処理などをした項目数)

        if "float" in データ型:
            series = df[日本語項目名]
            if isinstance(series.dtype, pd.CategoricalDtype):
                series = series.astype("str")

            if pd.api.types.is_string_dtype(series.dtype) or pd.api.types.is_object_dtype(series.dtype):
                計測開始 = time.perf_counter()
                series = series.astype("str")
                欠損値処理などをした累積時間_dict["float_astype_str"] += time.perf_counter() - 計測開始

                計測開始 = time.perf_counter()
                series = series.str.strip()
                欠損値処理などをした累積時間_dict["float_strip"] += time.perf_counter() - 計測開始

                計測開始 = time.perf_counter()
                # pd.to_numeric 文字列やオブジェクトとして認識されている数字を、計算可能な数値型（intやfloatなど）に変換する関数
                # errors='coerce' 数値型に変換できる値は数値型に変換して、Noneや変換できない文字列は NaNで埋めてくれる。
                series = pd.to_numeric(series, errors="coerce")
                欠損値処理などをした累積時間_dict["float_to_numeric"] += time.perf_counter() - 計測開始

                計測開始 = time.perf_counter()
                series = series.astype("float64")
                欠損値処理などをした累積時間_dict["float_astype_float"] += time.perf_counter() - 計測開始
            else:
                series = series.astype("float64")

            df[日本語項目名] = series

        elif "category" in データ型:
            if 日本語項目名 == "AAA_RACEID_R":
                pass
            else:
                計測開始 = time.perf_counter()
                series = df[日本語項目名].astype(str)
                欠損値処理などをした累積時間_dict["category_astype_str"] += time.perf_counter() - 計測開始

                計測開始 = time.perf_counter()
                series = series.str.replace(r"\.0$", "", regex=True)
                欠損値処理などをした累積時間_dict["category_正規表現ドットゼロ除去"] += time.perf_counter() - 計測開始

                計測開始 = time.perf_counter()
                series = series.replace({"": np.nan, "nan": np.nan, "NaN": np.nan})
                欠損値処理などをした累積時間_dict["category_replace辞書"] += time.perf_counter() - 計測開始

                if 日本語項目名 in 日本語項目名_桁数_dict:
                    桁数 = 日本語項目名_桁数_dict[日本語項目名]
                    計測開始 = time.perf_counter()
                    series = series.str.zfill(桁数)
                    欠損値処理などをした累積時間_dict["category_zfill"] += time.perf_counter() - 計測開始
                elif 日本語項目名 in 日本語項目名_桁数対象外_自由記述list:
                    pass
                else:
                    raise ValueError("日本語項目名_桁数_dict に未登録の category項目が発生!", 日本語項目名)

                計測開始 = time.perf_counter()
                # 巨大forループの前にカテゴリーにastypeして戻す必要はない
                # df[日本語項目名] = series.astype("category")
                df[日本語項目名] = series
                欠損値処理などをした累積時間_dict["category_seriesをdfに格納"] += time.perf_counter() - 計測開始
        elif "int" in データ型 or "Int" in データ型:
            # 2026/07/25 Cline 修正
            series = df[日本語項目名]
            if pd.api.types.is_string_dtype(series.dtype) or pd.api.types.is_object_dtype(series.dtype):
                series = pd.to_numeric(series, errors="coerce")
            series = series.fillna(0).astype("int8").astype("Int8")
            df[日本語項目名] = series
        else:
            if 日本語項目名 == "AAA_RACEID_R":
                pass
            else:
                series = df[日本語項目名]
                if isinstance(series.dtype, pd.CategoricalDtype):
                    series = series.astype("str")
                series = series.fillna("")
                df[日本語項目名] = series.astype(str)

    print(scriptname, "欠損値処理などをしたサブステップ別の累積時間")
    pprint.pprint(欠損値処理などをした累積時間_dict)
    print("")
    print(scriptname, "欠損値処理などをした項目数 ・・・ 最終結果", 欠損値処理などをした項目数)
    print("")

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return df


def 項目の値変換と欠損値処理をする関数(df):
    start_time = time.perf_counter()
    print("\n")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    # df の print 表示行を省略しない
    # pd.set_option("display.max_rows", 10000)
    # print(df.dtypes)

    df = カテゴリ型項目の値を置き換えするために一時的に文字型に変換する関数(df)

    df = 項目の値をREPLACEとNP_WHEREで一括置き換えする関数(df)

    # 2026/07/25 項目毎に欠損値処理やto_numericや桁数揃えをする関数 を dtype辞書に基づいてdfの型を確定させる関数 に統合
    # float処理の無駄（astype(str)の二重変換、to_numeric後の再 float64変換）も同時に解消される
    df = dtype辞書に基づいてdfの型を確定させる関数(
        df=df,
        dtype_dict=日本語項目名_コメント項目有り_dtype_dict,
        呼び出し元説明=scriptname + "_" + script処理名 + " " + inspect.currentframe().f_code.co_name,
        桁数_dict=日本語項目名_桁数_dict,
        桁数対象外_list=日本語項目名_桁数対象外_自由記述list,
    )

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return df


def AAA_RACEID_Rでレース単位の順位を求める関数(df, 順位付け対象項目を含む_リスト):
    # 2026/03/04 他のscriptから使えるようにするため 順位付け対象項目を含む_リスト 外出しして引数化する。
    start_time = time.perf_counter()
    print("\n")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )
    # df の print 表示行を省略しない
    # pd.set_option("display.max_rows", 10000)
    # print(df.dtypes)

    数値項目_順位付け件数 = 0
    表示用_件数 = 0

    print("#" * 50, " 項目名の末尾に「_順位」のついた項目を対象に AAA_RACEID_R で順位付けをします")

    for 順位付け対象項目 in 順位付け対象項目を含む_リスト:
        if 順位付け対象項目[-3:] == "_順位":
            数値項目_順位 = 順位付け対象項目
            数値項目 = 順位付け対象項目[:-3]
            if (
                "数" in 数値項目
                or "点" in 数値項目
                or "レベル" in 数値項目
                or "率" in 数値項目
                or "量" in 数値項目
                # 先頭タイム差 は先頭との差が マイナス で入るので先頭の0が最大になる。
                # 他のタイム差 は SED_着_タイム差 のように差が プラス で入る。１着は2着との差が マイナス で入る
                or "先頭タイム差" in 数値項目
            ):
                昇順降順 = False
            else:
                昇順降順 = True

            # # # 数値項目が入ってない時に順位が全部 1 にならないよう max にするのは次の関数で処理でする
            同一値順位 = "min"
            df[数値項目_順位] = df.groupby(df["AAA_RACEID_R"], observed=False)[数値項目].rank(
                ascending=昇順降順,
                method=同一値順位,
            )

            df = 数値項目が入ってない時に順位を最大値にする関数(df, 数値項目, 数値項目_順位)

            数値項目_順位付け件数 += 1
            表示用_件数 += 1
            if 表示用_件数 == 10:
                print("数値項目_順位付け中 件数", 数値項目_順位付け件数)
                表示用_件数 = 0

    print("数値項目_順位付け件数", 数値項目_順位付け件数)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return df


def 新規追加項目や数値変換が必要な項目を編集する関数(df, racename):
    start_time = time.perf_counter()
    print("\n")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    if racename == "ALL":
        メモリ解放EXEファイルを起動する関数()
    #
    # # 2026/07/17 関数を script431_巨大forループ関数.py に分離 ここから ##################
    #
    df = 新規追加項目や数値変換が必要な項目を巨大forループで編集する関数(
        df,
        G_本番モード,
        G_騎手マスタ_dict,
        G_騎手_性能指数_時系列_dict,
        G_騎手_巧拙レベル指数_時系列_dict,
        G_調教師マスタ_dict,
        G_調教師_巧拙レベル指数_時系列_dict,
        G_馬マスタ_dict,
        G_調教コース補正マスタ_dict,
        G_特記コード_逃げ得点_dict,
        G_Z1_SKB_特記コード別_逃げ成功_実測対期待値比_得点_dict,
        G_Z1_SKB_特記コード別_逃げ残り成功_実測対期待値比_得点_dict,
        G_Z1_SKB_特記コード別_好走成功_実測対期待値比_得点_dict,
        G_KYI_馬特記コード別_逃げ成功_実測対期待値比_得点_dict,
        G_KYI_馬特記コード別_逃げ残り成功_実測対期待値比_得点_dict,
        G_KYI_馬特記コード別_好走成功_実測対期待値比_得点_dict,
        G_CYB_調教_仕上指数変化別_逃げ成功_実測対期待値比_得点_dict,
        G_CYB_調教_仕上指数変化別_逃げ残り成功_実測対期待値比_得点_dict,
        G_CYB_調教_仕上指数変化別_好走成功_実測対期待値比_得点_dict,
    )
    #
    # # 2026/07/17 関数を script431_巨大forループ関数.py に分離 ここまで ##################
    #

    # # to_datetime 文字列をdatetime64[ns]型 に変換   .dt.dayofweek 月曜が0_日曜が6
    # 開催日_dt = pd.to_datetime(df["AAA_開催年月日_文字列"])
    # df["AAA_開催曜日_コード"] = 開催日_dt.dt.dayofweek
    # 本追切日_dt = pd.to_datetime(df["CHA_本追切_年月日_文字列"])
    # df["CHA_本追切_曜日_コード"] = 本追切日_dt.dt.dayofweek

    # AAA_開催曜日_コード の作成
    # to_datetime 文字列をdatetime64[ns]型 に変換   .dt.dayofweek 月曜が0_日曜が6
    開催日_dt = pd.to_datetime(df["AAA_開催年月日_文字列"])
    開催曜日_数値 = 開催日_dt.dt.dayofweek
    df["AAA_開催曜日_コード"] = np.where(開催曜日_数値.isna(), np.nan, 開催曜日_数値.astype(int).astype(str))

    # CHA_本追切_曜日_コード の作成 (欠損値が発生しやすい列)
    # to_datetime 文字列をdatetime64[ns]型 に変換   .dt.dayofweek 月曜が0_日曜が6
    本追切日_dt = pd.to_datetime(df["CHA_本追切_年月日_文字列"])
    本追切曜日_数値 = 本追切日_dt.dt.dayofweek
    df["CHA_本追切_曜日_コード"] = np.where(本追切曜日_数値.isna(), np.nan, 本追切曜日_数値.astype(int).astype(str))

    #
    if racename == "ALL":
        メモリ解放EXEファイルを起動する関数()

    # 2026/03/04 他のscriptから使えるようにするため 順位付け対象項目を含む_リスト 外出しして引数化する。
    # 新規追加項目の判定をせずに元から存在する順位項目に上書きしても同じ結果になるので script410_項目定義 の全項目を対象にする
    順位付け対象項目を含む_リスト = 日本語項目名_コメント項目有り_list
    df = AAA_RACEID_Rでレース単位の順位を求める関数(df, 順位付け対象項目を含む_リスト)
    #

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(scriptname, "CPU時間", f"{elapsed_time:.2f}")
    print(
        scriptname, inspect.currentframe().f_code.co_name, "終了", datetime.datetime.now().strftime(g.日付時刻表示形式)
    )

    return df


def main(racename):
    start_time = time.perf_counter()
    script_start_time = start_time
    print("\n")
    print(scriptname, script処理名, "開始", datetime.datetime.now().strftime(g.日付時刻表示形式))

    global G_本番モード
    global G_騎手マスタ_dict
    global G_騎手_性能指数_時系列_dict
    global G_騎手_巧拙レベル指数_時系列_dict
    global G_調教師マスタ_dict
    global G_調教師_巧拙レベル指数_時系列_dict
    global G_馬マスタ_dict
    global G_調教コース補正マスタ_dict
    global G_特記コード_逃げ得点_dict
    global G_Z1_SKB_特記コード別_逃げ成功_実測対期待値比_得点_dict
    global G_Z1_SKB_特記コード別_逃げ残り成功_実測対期待値比_得点_dict
    global G_Z1_SKB_特記コード別_好走成功_実測対期待値比_得点_dict
    global G_KYI_馬特記コード別_逃げ成功_実測対期待値比_得点_dict
    global G_KYI_馬特記コード別_逃げ残り成功_実測対期待値比_得点_dict
    global G_KYI_馬特記コード別_好走成功_実測対期待値比_得点_dict
    global G_CYB_調教_仕上指数変化別_逃げ成功_実測対期待値比_得点_dict
    global G_CYB_調教_仕上指数変化別_逃げ残り成功_実測対期待値比_得点_dict
    global G_CYB_調教_仕上指数変化別_好走成功_実測対期待値比_得点_dict

    if racename == "ALL":
        G_本番モード = False
        メモリ解放EXEファイルを起動する関数()
    else:
        G_本番モード = True

    #
    filename = "騎手マスタ_dict"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_騎手マスタ_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    # script485 で作成済みのバイナリサーチ用辞書を読み込む
    filename = "騎手_性能指数_時系列_dict"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_騎手_性能指数_時系列_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    # script483 で作成済みのバイナリサーチ用辞書を読み込む
    filename = "騎手_巧拙レベル指数_時系列_dict"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_騎手_巧拙レベル指数_時系列_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    filename = "調教師マスタ_dict"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_調教師マスタ_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    # script484 で作成済みのバイナリサーチ用辞書を読み込む
    filename = "調教師_巧拙レベル指数_時系列_dict"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_調教師_巧拙レベル指数_時系列_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    filename = "馬マスタ_dict"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_馬マスタ_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    # 2026/01/03 script454 で作成済みの 調教コース補正マスタ_dict を読み込む
    filename = "調教コース補正マスタ_dict"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_調教コース補正マスタ_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    # 1つの値に対して「どの項目に何点加算するか」を定義したマスタ。
    # 修正が必要なときは、ここだけを見ればOKです。
    # 判定ルールを辞書で定義 (値: {設定項目名: 加算値})
    # ここに定義されていない値は自動的に0点になります。
    G_特記コード_逃げ得点_dict = {
        # # ####################### SKB_特記_逃げ安心_得点 関連
        "062": {"特記_逃げ安心_得点": 3},
        "403": {"特記_逃げ安心_得点": 3},
        "157": {"特記_逃げ安心_得点": 3},
        "887": {"特記_逃げ安心_得点": 3},
        "784": {"特記_逃げ安心_得点": 3},
        "404": {"特記_逃げ安心_得点": 3},
        "721": {"特記_逃げ安心_得点": 3},
        "082": {"特記_逃げ安心_得点": 2},
        "819": {"特記_逃げ安心_得点": 2},
        "079": {"特記_逃げ安心_得点": 2},
        "733": {"特記_逃げ安心_得点": 2},
        "885": {"特記_逃げ安心_得点": 2},
        "812": {"特記_逃げ安心_得点": 2},
        "058": {"特記_逃げ安心_得点": 2},
        "179": {"特記_逃げ安心_得点": 2},
        "092": {"特記_逃げ安心_得点": 1},
        "889": {"特記_逃げ安心_得点": 1},
        "120": {"特記_逃げ安心_得点": 1},
        "435": {"特記_逃げ安心_得点": 1},
        "360": {"特記_逃げ安心_得点": 1},
        "480": {"特記_逃げ安心_得点": 1},
        "884": {"特記_逃げ安心_得点": 1},
        "391": {"特記_逃げ安心_得点": 1},
        "880": {"特記_逃げ安心_得点": 1},
        "037": {"特記_逃げ安心_得点": 1},
        "724": {"特記_逃げ安心_得点": 1},
        "818": {"特記_逃げ安心_得点": 1},
        "927": {"特記_逃げ安心_得点": 1},
        "461": {"特記_逃げ安心_得点": 1},
        # # ###################### SKB_特記_逃げ不安_得点 関連
        "729": {"特記_逃げ不安_得点": 1},
        "440": {"特記_逃げ不安_得点": 1},
        "718": {"特記_逃げ不安_得点": 1},
        "873": {"特記_逃げ不安_得点": 1},
        "485": {"特記_逃げ不安_得点": 1},
        "388": {"特記_逃げ不安_得点": 1},
        "722": {"特記_逃げ不安_得点": 1},
        "462": {"特記_逃げ不安_得点": 1},
        "387": {"特記_逃げ不安_得点": 1},
        "385": {"特記_逃げ不安_得点": 1},
        "736": {"特記_逃げ不安_得点": 1},
        "882": {"特記_逃げ不安_得点": 1},
        "078": {"特記_逃げ不安_得点": 1},
        "392": {"特記_逃げ不安_得点": 1},
        "159": {"特記_逃げ不安_得点": 1},
        "730": {"特記_逃げ不安_得点": 1},
        "809": {"特記_逃げ不安_得点": 1},
        "871": {"特記_逃げ不安_得点": 1},
        "785": {"特記_逃げ不安_得点": 1},
        "820": {"特記_逃げ不安_得点": 1},
        "398": {"特記_逃げ不安_得点": 1},
        "890": {"特記_逃げ不安_得点": 1},
        "043": {"特記_逃げ不安_得点": 1},
        "787": {"特記_逃げ不安_得点": 1},
        "234": {"特記_逃げ不安_得点": 1},
        "071": {"特記_逃げ不安_得点": 1},
        "172": {"特記_逃げ不安_得点": 1},
        "063": {"特記_逃げ不安_得点": 1},
        "186": {"特記_逃げ不安_得点": 1},
        "333": {"特記_逃げ不安_得点": 1},
        "096": {"特記_逃げ不安_得点": 1},
        "059": {"特記_逃げ不安_得点": 2},
        "486": {"特記_逃げ不安_得点": 2},
        "415": {"特記_逃げ不安_得点": 2},
        "209": {"特記_逃げ不安_得点": 2},
        "112": {"特記_逃げ不安_得点": 2},
        "453": {"特記_逃げ不安_得点": 2},
        "874": {"特記_逃げ不安_得点": 2},
        "442": {"特記_逃げ不安_得点": 2},
        "452": {"特記_逃げ不安_得点": 2},
        "189": {"特記_逃げ不安_得点": 2},
        "301": {"特記_逃げ不安_得点": 2},
        "351": {"特記_逃げ不安_得点": 2},
        "065": {"特記_逃げ不安_得点": 2},
        "156": {"特記_逃げ不安_得点": 2},
        "080": {"特記_逃げ不安_得点": 2},
        "158": {"特記_逃げ不安_得点": 3},
        "149": {"特記_逃げ不安_得点": 3},
        "474": {"特記_逃げ不安_得点": 3},
        "177": {"特記_逃げ不安_得点": 3},
        "804": {"特記_逃げ不安_得点": 3},
        "150": {"特記_逃げ不安_得点": 3},
        "465": {"特記_逃げ不安_得点": 3},
        "202": {"特記_逃げ不安_得点": 3},
        "151": {"特記_逃げ不安_得点": 3},
        "258": {"特記_逃げ不安_得点": 3},
        "226": {"特記_逃げ不安_得点": 3},
        "208": {"特記_逃げ不安_得点": 3},
    }
    #
    filename = "Z1_SKB_特記_コード01_逃げ成功_実測対期待値比_得点_マスタ"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_Z1_SKB_特記コード別_逃げ成功_実測対期待値比_得点_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    filename = "Z1_SKB_特記_コード01_逃げ残り成功_実測対期待値比_得点_マスタ"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_Z1_SKB_特記コード別_逃げ残り成功_実測対期待値比_得点_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    filename = "Z1_SKB_特記_コード01_好走成功_実測対期待値比_得点_マスタ"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_Z1_SKB_特記コード別_好走成功_実測対期待値比_得点_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    filename = "KYI_馬特記_コード01_逃げ成功_実測対期待値比_得点_マスタ"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_KYI_馬特記コード別_逃げ成功_実測対期待値比_得点_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    filename = "KYI_馬特記_コード01_逃げ残り成功_実測対期待値比_得点_マスタ"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_KYI_馬特記コード別_逃げ残り成功_実測対期待値比_得点_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    filename = "KYI_馬特記_コード01_好走成功_実測対期待値比_得点_マスタ"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_KYI_馬特記コード別_好走成功_実測対期待値比_得点_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    filename = "CYB_調教_仕上指数変化_逃げ成功_実測対期待値比_得点_マスタ"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_CYB_調教_仕上指数変化別_逃げ成功_実測対期待値比_得点_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    filename = "CYB_調教_仕上指数変化_逃げ残り成功_実測対期待値比_得点_マスタ"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_CYB_調教_仕上指数変化別_逃げ残り成功_実測対期待値比_得点_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    filename = "CYB_調教_仕上指数変化_好走成功_実測対期待値比_得点_マスタ"
    in_dict_path = g.DICT_DIR + filename + ".pkl"
    G_CYB_調教_仕上指数変化別_好走成功_実測対期待値比_得点_dict = 入力PICKLEの読み込み_script400(in_dict_path)

    start_time = time.perf_counter()

    # mainの入力ファイル読み込み
    # 本番時は JRDB_TEMP_DIR の 個別 racename 付きファイル名
    if racename == "ALL":
        filename = "Z0_RACEID_U_日本語"  # + "_tail"
        in_file_path = g.JRDB_DF_DIR + filename + ".feather"
    else:
        filename = racename + "_Z0"
        in_file_path = g.JRDB_TEMP_DIR + filename + ".feather"

    df = 入力ファイルの読み込み_script400([in_file_path])

    # ################################################ df = df.tail(10000)

    # # 2025/02/20 データ補正しきれないので学習にはノイズになる異常データを取り除いた方が良い
    print(df["TYB_直前_取消_フラグ"].tail(1))
    print(df["KYI_前日_取消フラグ"].tail(1))
    print(df["SED_確定_異常区分"].tail(1))
    print(df["BAC_芝ダ障害_コード"].tail(1))
    print(df["BAC_頭数"].tail(1))
    #
    # 文字列整数値1桁"0","1","2","3"に統一する。
    # dfの型はstrのままにする。最終の型変換処理でcategoryに変更する
    日本語項目名_リスト = [
        "KYI_前日_取消フラグ",
        "BAC_芝ダ障害_コード",
        "TYB_直前_取消_フラグ",
        "SED_確定_異常区分",
    ]
    #
    for 日本語項目名 in 日本語項目名_リスト:
        # 2026/07/25 Cline fillna で欠損値を先に "0" に置き換えてから文字列変換する（最も確実）
        # df[日本語項目名] = df[日本語項目名].fillna("0").astype("str")
        # 先に astype("str") しないと category は fillna("0") がエラーになる
        df[日本語項目名] = df[日本語項目名].astype("str")
        df[日本語項目名] = df[日本語項目名].fillna("0")
        # 念のため文字列として残っている "nan", "None", "NaN", "<NA>" も置き換え
        df[日本語項目名] = df[日本語項目名].replace(["", "nan", "None", "NaN", "<NA>", "NaT"], "0")
        # "0.0","1.0","2.0"など小数点付き文字列を整数文字列に統一する
        df[日本語項目名] = df[日本語項目名].str.replace(r"\.0$", "", regex=True)

    # BAC_頭数は数値比較のためfloat64で判定する
    df["BAC_頭数"] = df["BAC_頭数"].astype("float64")
    少頭数戦_閾値 = g.少頭数戦_閾値 * 1.0

    print(scriptname, "学習のノイズになる異常値データ: 取消 競争中止 障害戦 少頭数 オミット 前", len(df), "件")

    df = df[
        (df["KYI_前日_取消フラグ"] == "0")
        & (df["BAC_芝ダ障害_コード"] != "3")
        & (df["TYB_直前_取消_フラグ"] == "0")
        & (df["SED_確定_異常区分"] == "0")
        & (df["BAC_頭数"] >= 少頭数戦_閾値)
    ]

    print(scriptname, "学習のノイズになる異常値データ: 取消 競争中止 障害戦 少頭数 オミット 後", len(df), "件")
    print(scriptname, "過去7走作成 Z1からZ7 に必要な 新馬戦 は script433 で 今回走 Z0 新馬戦 を オミット する")
    if len(df) == 0:
        raise valueError("処理対象データがありません。原因を調査してください。")
    # #
    # 日本語項目名_コメント項目有り_list のレイアウトで df が再作成される
    # 同名項目は元のdfの項目の内容がそのまま代入され 新規追加項目は all null で項目が追加される
    df = pd.DataFrame(df, columns=日本語項目名_コメント項目有り_list)
    print("追加項目有りの 日本語項目名_コメント項目有り_list に変換後 行", len(df), " 項目数", len(df.columns))

    # AAA_RACEID_U で昇順 sort
    # ignore_index=True でデータフレームの index を 0 始まりの連番に振り直す
    df = df.sort_values(by=["AAA_RACEID_U"], ascending=[True], ignore_index=True)

    # 2025/02/26 追加 script481 は単独実行できるが ここで関数を呼べば　Z0_df の読み書き時間を省略できる
    # index を 0 始まりの連番で join する
    df = Z0_DFに過去7走からZ1を追加する関数(racename, df)
    #
    # ############################################################################ 主目的の関数 ここから
    # データ更新前に str を category に型変換する必要はない
    df = 項目の値変換と欠損値処理をする関数(df)

    df = 新規追加項目や数値変換が必要な項目を編集する関数(df, racename)

    # 2026/07/25 項目毎に欠損値処理やto_numericや桁数揃えをする関数 を dtype辞書に基づいてdfの型を確定させる関数 に統合
    # float処理の無駄（astype(str)の二重変換、to_numeric後の再 float64変換）も同時に解消される
    df = dtype辞書に基づいてdfの型を確定させる関数(
        df=df,
        dtype_dict=日本語項目名_コメント項目有り_dtype_dict,
        呼び出し元説明=scriptname + "_" + script処理名 + " " + inspect.currentframe().f_code.co_name,
        桁数_dict=日本語項目名_桁数_dict,
        桁数対象外_list=日本語項目名_桁数対象外_自由記述list,
    )

    # 日本語コメント項目は本script以降で使用しない
    出力_df = df[日本語項目名_コメント項目なし_list]

    # # 日本語項目名 DF 出力ファイル書込
    # 本番時は JRDB_TEMP_DIR の 個別 racename 付きファイル名
    filename = racename + "_Z0_日本語_431"
    if racename == "ALL":
        メモリ解放EXEファイルを起動する関数()
        out_file_path = g.JRDB_DF_DIR + filename + ".feather"
    else:
        out_file_path = g.JRDB_TEMP_DIR + filename + ".feather"

    出力ファイルの書き込み_script400(出力_df, out_file_path)

    # ############################################################################ 主目的の関数 ここまで

    # # 日本語項目名_コメント項目あり を CSV 書込
    # # コメント項目なし にすると 項目定義エクセル にそのまま貼り付けできないので削除前に CSV 書込する
    tail_df = df.tail(50)
    # 項目名を行にする
    tail_df = tail_df.T
    tail_df = tail_df.reset_index(drop=False)
    if racename == "ALL":
        filename = "Z0_RACEID_U_日本語" + "_tail"
        out_file_path = g.JRDB_CSV_DIR + filename + "_" + scriptname + ".CSV"
        出力ファイルの書き込み_script400(tail_df, out_file_path)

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
