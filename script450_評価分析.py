# script450_評価分析
import datetime
import inspect
import os

_分割結果 = os.path.basename(__file__).split("_", 1)
scriptname = _分割結果[0]
script処理名 = _分割結果[1][:-3]
import time
import numpy as np
import pandas as pd


# matplotlib は重い。複数の関数で使用するので「matplotlibライブラリを取得する関数」内で初回のみimportする
# import matplotlib
# import matplotlib.pyplot as plt
# # matplotlib の日本語対応設定
# matplotlib.use("Agg")
# import matplotlib_fontja
#
# shap は重いので「 SHAPなどで特徴量の寄与度の表示を行う関数 」内でimportする
# import shap

# 既存の共通モジュールからのインポート
from script400_ファイル入出力 import 出力ファイルの書き込み_script400
import script904_共通グローバル変数_定義 as g

import script903_gという名前でimportしてgドットをグローバル変数とするための中身は空のスクリプト as g
from script904_共通グローバル変数_定義 import GLOBAL_HENSU_TEIGI_script904

# スクリプト名取得（ログ出力用）

# matplotlibライブラリ遅延インポート用　初回のみimportを実行する
_matplotlib = None


def matplotlibライブラリを取得する関数():
    global _matplotlib
    if _matplotlib is None:
        import matplotlib
        import matplotlib.pyplot as plt

        # matplotlib の日本語対応設定
        matplotlib.use("Agg")
        import matplotlib_fontja

        _matplotlib = plt

    return _matplotlib


def Best_Iteration時のスコアを取得して保存する関数(
    model, best_iteration, lgb_results, OBJECTIVE_mode, Best_Iteration時のスコア_file_path
):
    # 最適なイテレーション数を取得 (モデルオブジェクトから取得)
    best_iter = model.best_iteration
    if best_iter > 0:
        pass
    # early_stopping してないときは　train_num_boost_round が代入されている
    else:
        best_iter = best_iteration

    print("best_iter", best_iter)

    if best_iter > 0:  # early_stopping が有効だった、または学習が完了した場合
        # lgb_results から best_iteration 時のスコアを取得
        # best_iteration は 1-based index なので、リストアクセス時は -1 する
        match OBJECTIVE_mode:
            case "1":
                print(" OBJECTIVE_mode :", OBJECTIVE_mode, "  回帰")
                best_score_train = lgb_results["Train"]["rmse"][best_iter - 1]
                best_score_valid = lgb_results["Valid"]["rmse"][best_iter - 1]
            case "2" | "4":
                print(" OBJECTIVE_mode :", OBJECTIVE_mode, "  2値")
                # best_score_train = lgb_results["Train"]["binary_logloss"][best_iter - 1]
                # best_score_valid = lgb_results["Valid"]["binary_logloss"][best_iter - 1]
                best_score_train = lgb_results["Train"]["auc"][best_iter - 1]
                best_score_valid = lgb_results["Valid"]["auc"][best_iter - 1]
            case "3":
                print(" OBJECTIVE_mode :", OBJECTIVE_mode, "  ランク")
                best_score_train = lgb_results["Train"]["ndcg@1"][best_iter - 1]
                best_score_valid = lgb_results["Valid"]["ndcg@1"][best_iter - 1]
            case _:
                raise ValueError("OBJECTIVE_mode エラー が発生!", OBJECTIVE_mode)
        print(f"Best Iteration: {best_iter}")
        print(f"Best Train's score: {best_score_train}")
        print(f"Best Valid's score: {best_score_valid}")
        # df 作成
        Best_Iteration時のスコア_df = pd.DataFrame(
            data={
                "Best Iteration": best_iter,
                "Best Train's score": best_score_train,
                "Best Valid's score": best_score_valid,
            },
            index=[0],
        )
        # CSV 出力
        out_file_path = Best_Iteration時のスコア_file_path
        出力ファイルの書き込み_script400(Best_Iteration時のスコア_df, out_file_path)
    else:
        # best_iteration が 0 または None の場合 (通常は起こらないはずですが念のため)
        raise ValueError("Warning: Could not get best iteration. エラー が発生!", best_iter)


def 学習曲線を表示する関数(model, lgb_results, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode):
    import lightgbm as lgb

    出力時刻_文字列 = datetime.datetime.now().strftime("%H%M%S")

    # 初回呼び出し時のみ import される
    plt = matplotlibライブラリを取得する関数()

    #
    # 訓練の様子
    # # グラフ領域の確保
    # fig = plt.figure(figsize=(15, 8), facecolor="lightgray")
    # # windowの表示位置を指定
    # plt.get_current_fig_manager().window.wm_geometry("+140+60")
    # ax1 = fig.add_subplot(1, 1, 1)
    # lgb.plot 最後にしないと次のshapグラフが表示されなくなるなどおかしくなる
    # 2024/07/18 plt.clf() plt.close() すれば良い メモリーも解放される
    lgb.plot_metric(lgb_results)
    # plt.show()すると消えるのでその前にsavingする
    gazou_path = (
        g.JRDB_CSV_DIR
        + "学習曲線_"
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
        + ".png"
    )
    # `bbox_inches="tight"` を指定して、図の周りの余白を自動で最適化して保存します。
    plt.savefig(gazou_path, bbox_inches="tight")
    # 別プロセスでグラフを表示する
    # #########################subprocess.Popen(["start", gazou_path], shell=True)
    # NG
    # クローズだけではメモリが解放されない
    # plt.close()
    # # NG
    # # 順番を逆にするとメモリが解放されない  先に plt.close() で figure を閉じると、描画内容を clear 出来なくなるからだろう。
    # plt.close()
    # plt.clf()
    # OK
    # メモリが解放される
    ################################################
    plt.clf()
    plt.close()
    ###############################################
    print(scriptname, " 学習曲線 作成完了 グラフは表示しない グラフjpgは出力済みです")
    # ---- 学習曲線の数値データをCSVに保存 ----
    # OBJECTIVE_modeからメトリック名を決定
    if OBJECTIVE_mode == "1":
        メトリック名 = "rmse"
    elif OBJECTIVE_mode == "2" or OBJECTIVE_mode == "4":
        メトリック名 = "auc"
    elif OBJECTIVE_mode == "3":
        メトリック名 = "ndcg@1"
    else:
        メトリック名 = ""
    #
    # lgb_resultsが空でないか、メトリック名が取得できたか確認
    if メトリック名 == "":
        print(scriptname, " 学習曲線CSV: OBJECTIVE_mode不明のためスキップ", OBJECTIVE_mode)
    elif "Train" not in lgb_results or "Valid" not in lgb_results:
        print(scriptname, " 学習曲線CSV: lgb_resultsにTrainまたはValidがないためスキップ")
    elif メトリック名 not in lgb_results.get("Train", {}):
        print(scriptname, " 学習曲線CSV: メトリック名がlgb_resultsに存在しないためスキップ", メトリック名)
    else:
        Train_スコア_リスト = lgb_results["Train"][メトリック名]
        Valid_スコア_リスト = lgb_results["Valid"][メトリック名]
        # iteration番号のリスト (1始まり)
        iteration_リスト = []
        for i in range(len(Train_スコア_リスト)):
            iteration_リスト.append(i + 1)
        # best_iterationマーカー列の作成
        best_iter = model.best_iteration
        best_iteration_マーカー_リスト = []
        for i in range(len(Train_スコア_リスト)):
            if i + 1 == best_iter:
                best_iteration_マーカー_リスト.append("★BEST")
            else:
                best_iteration_マーカー_リスト.append("")
        # Train と Valid のスコア差分列の作成
        差分_リスト = []
        for i in range(len(Train_スコア_リスト)):
            差分値 = Valid_スコア_リスト[i] - Train_スコア_リスト[i]
            差分_リスト.append(round(差分値, 6))
        # DataFrame作成
        Train列名 = "Train_" + メトリック名
        Valid列名 = "Valid_" + メトリック名
        差分列名 = "Valid_Train_差分"
        学習曲線_df = pd.DataFrame(
            {
                "iteration": iteration_リスト,
                Train列名: Train_スコア_リスト,
                Valid列名: Valid_スコア_リスト,
                差分列名: 差分_リスト,
                "best_iteration_マーカー": best_iteration_マーカー_リスト,
            }
        )
        # CSV出力パス
        学習曲線CSV_path = (
            g.JRDB_CSV_DIR
            + "学習曲線数値_"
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
        出力ファイルの書き込み_script400(学習曲線_df, 学習曲線CSV_path)
        print(scriptname, " 学習曲線数値データ CSV 保存完了", 学習曲線CSV_path)
        print(scriptname, " 総イテレーション数", len(iteration_リスト), "  best_iteration", best_iter)
        # best_iteration 前後5件を表示（収束状況の確認用）
        best_iter_前後表示_開始 = max(0, best_iter - 6)
        best_iter_前後表示_終了 = min(len(学習曲線_df), best_iter + 5)
        print(scriptname, " ---- best_iteration 前後のスコア推移 ----")
        print(学習曲線_df.iloc[best_iter_前後表示_開始:best_iter_前後表示_終了].to_string(index=False))
        print(scriptname, " ----------------------------------------")


###########################################################################################################
# # shap などによる 特徴量(説明変数) の寄与度の表示を行う関数
# # 2024/05/28 shap.summary_plot はレガシーになったため旧ロジックは script901 に保存
# # 2024/07/16 学習曲線作成ロジックを分離
# # shap は 学習済モデルと 特徴量(説明変数)(train validation test どれでも良い) があれば 作成できるので
# 未知のデータによる予想を行う関数　に移動
# ###########################################################################################################
def SHAPなどで特徴量の寄与度の表示を行う関数(
    model, 説明変数_df, 予測段階_mode, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode, importance_file_path
):
    # 初回呼び出し時のみ import される
    plt = matplotlibライブラリを取得する関数()
    出力時刻_文字列 = datetime.datetime.now().strftime("%H%M%S")
    # shapは重いので「SHAPなどで特徴量の寄与度の表示を行う関数」内でimportする
    import shap

    print("")
    start_time = time.time()
    print(
        scriptname,
        inspect.currentframe().f_code.co_name,
        "処理開始",
        datetime.datetime.now().strftime(g.日付時刻表示形式),
    )
    # メモリが解放される
    plt.clf()
    plt.close()
    # # LGBM 標準の importance
    # feature importanceを表示
    # デフォルトではimportance_type = "split" で決定木の分岐に何回登場したかを表すが、 "gain" にすると目的変数(予想したい値)への寄与度を計算してくれます。
    #
    importance_df = pd.DataFrame(
        model.feature_importance(importance_type="gain"),
        index=説明変数_df.columns,
        columns=["importance"],
    )
    importance_df = importance_df.reset_index(drop=False)
    # importance = 0 を除く
    importance_df = importance_df[importance_df["importance"] > 0]
    # 寄与度gain で降順に sort
    importance_df = importance_df.sort_values("importance", ascending=False)
    # importance データを CSV に書込
    出力ファイルの書き込み_script400(importance_df, importance_file_path)
    # # 2024/05/28 shap.summary_plot はレガシーになった #########################################################################################
    # # 馬番などのカテゴリ変数も数値化されたものは優劣が表示される

    #
    print(scriptname, " SHAP グラフ表示用データ 作成開始")
    # --- SHAP値の計算 (1回だけ実行) ---
    print(scriptname, " SHAP値 計算開始")
    shap_calc_start_time = time.perf_counter()

    # 説明変数(特徴量)の項目数が多いので 2000件 位でサンプリングしないとかなり時間がかかる
    # 説明変数_df は X_train X_validation X_test どれを使っても大差なし
    # 公式ドキュメントでは X_train X_validation 分解前の X を全件使っている
    X_sample_df = 説明変数_df.tail(n=2000).copy().reset_index(drop=True)

    # 2026/08/01 Cline ===== SHAP計算用の型変換 =====
    # Int8（nullable整数型）はSHAPのExplanationオブジェクトで正しく処理されず、
    # RuntimeWarning: invalid value encountered in reduce が発生するため、
    # SHAP計算用サンプルのみ float64 に変換する（学習・予測データには影響しない）
    # 2026/08/08 カテゴリカル特徴量(category型)は float に変換すると
    # LightGBMのBooster.predict(pred_contrib=True) で
    # "train and valid dataset categorical_feature do not match." エラーになるため、
    # category型の列は型を保持し、それ以外の列のみ float64 に変換する
    カテゴリカル列_リスト = []
    数値列_リスト = []
    for 列名 in X_sample_df.columns:
        if X_sample_df[列名].dtype.name == "category":
            カテゴリカル列_リスト.append(列名)
        else:
            数値列_リスト.append(列名)
    if len(カテゴリカル列_リスト) > 0:
        print(scriptname, " SHAP計算用 カテゴリカル特徴量", len(カテゴリカル列_リスト), "件は型を保持します")
        X_sample_df[数値列_リスト] = X_sample_df[数値列_リスト].astype(float)
    else:
        X_sample_df = X_sample_df.astype(float)

    X_explain = X_sample_df

    SHAP値_計算高速化_フラグ = "OK"
    if SHAP値_計算高速化_フラグ == "OK":
        # ############################### 2026/06/10 googleAI 高速化提案 ここから
        print(scriptname, " SHAP 10% 高速化: LightGBM内蔵のC++高速計算を利用します")
        print(scriptname, " SHAP 割切 高速化: 前半の主要な木で傾向把握するため木の本数を 200本 に制限します")
        print(scriptname, " 上記2つの方策で40%高速化: 標準 20秒 → 高速化 12秒程度で計算完了します。")
        # --- 高速化の核心: LightGBM内蔵のC++高速計算を利用 ---
        # 入力モデルがScikit-learn APIかネイティブAPIかを判定し、Boosterオブジェクトを取得
        if hasattr(model, "booster_"):
            # Scikit-learnラッパー(LGBMClassifier等)の場合は、内部のBoosterを取り出す
            booster = model.booster_
        else:
            # ネイティブAPI(lgb.train等)の場合は、modelそのものがBooster
            booster = model

        # pred_contrib=True でSHAP値を一瞬で一括計算 (行: サンプル, 列: 特徴量 + ベース値)
        # 核心: 木の本数を 200本 に制限してC++高速計算（列数はそのままなのでエラーになりません）
        # ※回帰・二値・ランク学習モデルすべてで共通して使えます
        shap_results = booster.predict(X_explain, pred_contrib=True, num_iteration=200)

        # データの切り分け (最後の1列がベースバリュー、それ以外がSHAP値)
        shap_values = shap_results[:, :-1]
        base_values = shap_results[:, -1]

        # 新しいインターフェース用の Explanation オブジェクトを手動で高速構築
        # カテゴリカル列はカテゴリコード(整数)に変換して data に渡す
        # (SHAPのプロット関数は数値データを期待するため)
        X_explain_data_df = X_explain.copy()
        for 列名 in カテゴリカル列_リスト:
            X_explain_data_df[列名] = X_explain_data_df[列名].cat.codes.astype(float)
        explanation = shap.Explanation(
            values=shap_values,
            base_values=base_values,
            data=X_explain_data_df.values,
            feature_names=X_explain.columns.tolist(),
        )
        # # ############################### 2026/06/10 googleAI 高速化提案 ここまで

    else:
        # ############################### shap 標準 ここから
        print(scriptname, " SHAP 標準計算: shap.TreeExplainer() を使用します")
        # モデルを shap.TreeExplainer()に渡す
        explainer = shap.TreeExplainer(model)
        # 新しいインターフェースでExplanationオブジェクトを取得
        explanation = explainer(X_explain)
        # ############################### shap 標準 ここまで

    shap_calc_end_time = time.perf_counter()
    print(f"{scriptname} SHAP値 計算完了 ({shap_calc_end_time - shap_calc_start_time:.2f}秒)")

    # ###########################################################################################################

    # --- 数値データの取得と保存 ---
    print(scriptname, " SHAP数値データ取得 開始")
    # Explanationオブジェクトからクラス1に対応するSHAP値を取得
    # TreeExplainer + LGBM Binary の場合、 .values は通常 (n_samples, n_features) でクラス1のSHAP値
    shap_values_class1 = explanation.values
    # (デバッグ用) 念のため形状を確認
    print(f"Shape of explanation.values (expected: (n_samples, n_features)): {shap_values_class1.shape}")
    # 各特徴量の平均絶対SHAP値を計算
    mean_abs_shap = np.abs(shap_values_class1).mean(axis=0)
    # (デバッグ用) 計算結果の一部を表示
    # print("Sample mean_abs_shap:", mean_abs_shap[:10])
    # データフレームにまとめる
    feature_names = X_explain.columns
    shap_importance_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap})
    shap_importance_df = shap_importance_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    # CSV に出力 (エンコーディング指定を推奨)
    shape_importance_file_path = (
        g.JRDB_CSV_DIR
        + "shap_importance"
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
    出力ファイルの書き込み_script400(shap_importance_df, shape_importance_file_path)
    print(f"SHAP Importance (数値データ):")
    print(shap_importance_df.head(5))
    print(f"数値データを {shape_importance_file_path} に保存しました。")

    # #
    # グラフの重なりを防止する
    plt.figure()
    # beeswarmプロット
    shap.plots.beeswarm(
        explanation,
        max_display=101,
        order=explanation.abs.max(0),
        show=False,
        plot_size=[15, 29],
        color_bar=True,
    )
    # plt.show()すると消えるのでその前にsavingする
    gazou_path = (
        g.JRDB_CSV_DIR
        + "特徴量寄与度_"
        + scriptname
        + "_11_"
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
        + ".png"
    )
    # `bbox_inches="tight"` を指定して、図の周りの余白を自動で最適化して保存します。
    plt.savefig(gazou_path, bbox_inches="tight")
    # グラフの重なりを防止する
    plt.figure()
    print(scriptname, " shap beeswarm  グラフ", gazou_path)
    #
    # barプロット
    shap.plots.bar(
        explanation,
        max_display=101,
        order=explanation.abs.max(0),
        show=False,
        # plot_size=[15, 29],
        # color_bar=True,
    )
    # plt.show()すると消えるのでその前にsavingする
    gazou_path = (
        g.JRDB_CSV_DIR
        + "特徴量寄与度_"
        + scriptname
        + "_12_"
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
        + ".png"
    )
    # `bbox_inches="tight"` を指定して、図の周りの余白を自動で最適化して保存します。
    plt.savefig(gazou_path, bbox_inches="tight")
    # グラフの重なりを防止する
    # plt.figure()
    print(scriptname, " shap bar       グラフ", gazou_path)
    #
    # UserWarning: The left and right margins
    # cannot be made large enough to accommodate all Axes decorations.
    # この警告は、`plt.tight_layout()` が長いラベル（特徴量名など）を収めるのに十分なスペースを見つけられない場合に発生します。
    # 対策として、`tight_layout()` の代わりに `savefig` 時に `bbox_inches='tight'` を使用します。
    # これにより、保存時にプロット内容に合わせて余白が自動的に調整され、ラベル切れを防ぎます。
    # また、`figsize` は極端に大きいと問題を起こすことがあるため、より一般的なサイズに設定します。
    # プロットの基本サイズを指定（幅15インチ、高さ10インチ）
    plt.figure(figsize=(15, 10))
    # waterfallプロット
    shap.plots.waterfall(
        explanation[0],
        max_display=21,
        show=False,
    )
    gazou_path = (
        g.JRDB_CSV_DIR
        + "特徴量寄与度_"
        + scriptname
        + "_13_"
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
        + ".png"
    )
    # `bbox_inches="tight"` を指定して、図の周りの余白を自動で最適化して保存します。
    plt.savefig(gazou_path, bbox_inches="tight")
    # グラフの重なりを防止する
    plt.figure()
    print(scriptname, " shap waterfall グラフ", gazou_path)
    #
    # 別プロセスでグラフを表示する
    # #########################subprocess.Popen(["start", gazou_path], shell=True)
    # メモリが解放される
    plt.clf()
    plt.close()

    # # 回帰用の r2_score 算出はあきらめる script901 に ロジック保存
    # # ランク学習の 目的変数 RACEID_18 順位 と predict数値 から降順で求める RACEID_18 順位を比較したいが、説明変数にRACEID_18が入れられないので面倒
    print(
        scriptname,
        " shap などによる特徴量（説明変数）の寄与度グラフ 作成終了 グラフは表示しない グラフjpgは出力済みです",
    )
    # 経過時間を出力(秒)
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(scriptname, inspect.currentframe().f_code.co_name, "CPU処理時間", f"{elapsed_time:.2f}")
    # 処理終了
    print(
        scriptname,
        inspect.currentframe().f_code.co_name,
        "処理終了",
        datetime.datetime.now().strftime(g.日付時刻表示形式),
    )


# ==============================================================================
# 2025/08/09 Gemini-2.5-Pro ★★★ ここからが追加する新しい関数 ★★★
# ==============================================================================
def トラックバイアスを分析する関数(model, X_train, y_train, 目的_mode, OBJECTIVE_mode, 芝ダート_mode, クラス_mode):
    # 学習済みモデルと学習データを使って、SRB_トラックバイアスの影響を分析する関数
    print("\n--- トラックバイアス分析 開始 ---")

    # --- 1. 分析データの準備 ---
    print("分析用データの準備中...")

    # model.predict() はカラム名が不要なNumpy配列を期待することが多いので、
    # 学習に使った特徴量のリストでカラムの順番を揃えることが重要
    学習変数_list = X_train.columns.tolist()

    # 学習データ自身に対する予測値を計算
    # Native API (Booster) の場合、predict() は objective が binary/regression/lambdarank
    # いずれの場合もそのまま計算結果（確率やスコア）を1次元配列で返します。
    train_predictions = model.predict(X_train[学習変数_list], num_iteration=model.best_iteration)

    # 分析に必要な列をまとめた新しいDataFrameを作成
    # 元の学習データ(X_train)には目的変数(y_train)やトラックバイアスの列がない可能性があるため、
    # 元のDataFrame全体から抽出し直すのが安全
    # この関数を呼び出すmain関数で、X_trainに'Z1_SRB_トラックバイアス_直線_コード'が含まれていることを確認する
    if "Z1_SRB_トラックバイアス_直線_コード" not in X_train.columns:
        print("エラー: X_trainに'Z1_SRB_トラックバイアス_直線_コード'が含まれていません。")
        print("学習変数リストを確認してください。")
        return

    print(X_train["Z1_SRB_トラックバイアス_直線_コード"].head(50))

    analysis_df = pd.DataFrame(
        {
            "Z1_SRB_トラックバイアス_直線_コード": X_train["Z1_SRB_トラックバイアス_直線_コード"],
            "pred": train_predictions,
            "target": y_train,
        }
    )

    # --- 2. 集計と分析 ---
    print("トラックバイアスのカテゴリごとに集計中...")

    # カテゴリとして扱うため、文字列型に変換
    analysis_df["Z1_SRB_トラックバイアス_直線_コード"] = analysis_df["Z1_SRB_トラックバイアス_直線_コード"].astype(str)

    agg_result = (
        analysis_df.groupby("Z1_SRB_トラックバイアス_直線_コード")
        .agg(count=("pred", "size"), avg_pred=("pred", "mean"), avg_target=("target", "mean"))
        .reset_index()
    )

    # --- 3. 結果の表示と保存 ---
    # サンプル数が少なすぎるカテゴリを除外 (例: 30件以上)
    min_count = 30
    reliable_agg_result = agg_result[agg_result["count"] >= min_count].copy()

    # 予測値の平均 (avg_pred) が高い順に並べ替え
    sorted_result = reliable_agg_result.sort_values(by="avg_pred", ascending=False)

    print("\n--- 予測値への影響が大きいトラックバイアスカテゴリ (上位20件) ---")
    print(sorted_result.head(20))

    # 結果をCSVファイルとして保存
    出力時刻_文字列 = datetime.datetime.now().strftime("%H%M%S")
    filename = (
        "track_bias_impact_"
        + 目的_mode
        + OBJECTIVE_mode
        + 芝ダート_mode
        + クラス_mode
        + "_"
        + g.日付_文字列
        + "_"
        + 出力時刻_文字列
        + ".csv"
    )
    out_csv_path = os.path.join(g.JRDB_CSV_DIR, filename)
    出力ファイルの書き込み_script400(sorted_result, out_csv_path)

    print(f"\n分析結果を {out_csv_path} に保存しました。")
    print("--- トラックバイアス分析 終了 ---\n")


# ==============================================================================
# 2025/08/09 Gemini-2.5-Pro ★★★ 追加する関数はここまで ★★★
# ==============================================================================
