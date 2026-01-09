#
# 分析に役立ちそうな関数を追加していく
# でかくなりすぎたらクラスにする
#

import pandas as pd
import os
import shutil
# NaN をFalseに変換
def fillna_with_false(df: pd.DataFrame) -> pd.DataFrame:
    df["did_run"] = df["did_run"].fillna(False).astype(bool)
    df["did_build"] = df["did_build"].fillna(False).astype(bool)
    df["is_valid"] = df["is_valid"].fillna(False).astype(bool)
    df["tle"] = df["tle"].fillna(False).astype(bool)
    return df

def add_column_logical_error(df: pd.DataFrame) -> pd.DataFrame:
    df["logical_error"] = (
        (df["is_valid"] == False)
        & (df["tle"] == False)
        & (df["did_run"] == True)
        & (df["did_build"] == True)
    )
    return df

def add_column_tle(df: pd.DataFrame) -> pd.DataFrame:
    df["tle"] = df["tle"].fillna(False).astype(bool)
    return df

def add_column_runtime_error(df: pd.DataFrame) -> pd.DataFrame:
    df["runtime_error"] = (
        (df["is_valid"] == False)
        & (df["tle"] == False)
        & (df["did_run"] == False)
        & (df["did_build"] == True)
    )
    return df

def add_column_compile_error(df: pd.DataFrame) -> pd.DataFrame:
    df["compile_error"] = (
        (df["is_valid"] == False)
        & (df["tle"] == False)
        & (df["did_run"] == False)
        & (df["did_build"] == False)
    )
    return df


# エラー回数のカウント
# note: エラーが発生した場合，その時点でさらにプロセス数を増やした実行はおこなわないことを仮定
# note: そのためis_validには使ってはいけない
def get_errors_df(df: pd.DataFrame, error_type: str) -> pd.DataFrame:
    agg = df.groupby(["name", "parallelism_model", "output_idx"]).agg({error_type: ["count", "sum"]})
    agg.columns = ["count", "sum"]
    agg[error_type] = agg["sum"] > 0
    agg = agg.reset_index()
    agg = agg.drop(columns=["count", "sum"])
    agg = agg.merge(df[["name", "problem_type"]].drop_duplicates(), on="name", how="left")
    return agg

# 列all_validの追加
def add_all_valid_df(df: pd.DataFrame) -> pd.DataFrame:
    # 各グループごとにall_validを計算
    all_valid = (
        df.groupby(["name", "output_idx"])["is_valid"]
        .agg(lambda x: x.all())
        .rename("all_valid")
        .reset_index()
    )
    # 元のdfにall_validをマージ
    df = df.merge(all_valid, on=["name", "output_idx"], how="left")
    return df




# ファイルの作成
# ファイルの作成
def create_files(df: pd.DataFrame, root_path: str, file_name: str):
    model_name = file_name.split("/")[-1].split(".")[:-1]
    model_name = ".".join(model_name)
    dir_name = os.path.join( root_path, "results/codes", model_name )
    os.makedirs( dir_name, exist_ok=True )
    codes_df = df.groupby(["problem_type","name", "output_idx"])["generated_output"].apply(lambda x: x.iloc[0]).reset_index(name="generated_output")
    count = 1
    for _, row in codes_df.iterrows():
        problem_type = row["problem_type"]
        name = row["name"]
        output_idx = str(row["output_idx"]).zfill(6)
        generated_output = row["generated_output"]
        if(isinstance(generated_output,float)): #ONLY TEMP FIX, sometimes the generated code is "" which is treated as falsy rather than string
            generated_output = "//empty string error"
        dir_path = os.path.join(dir_name,problem_type, name, output_idx)
        os.makedirs(dir_path, exist_ok=True)
        file_path = os.path.join(dir_path, "generated-code.hpp")
        with open(file_path, "w", newline="\n") as f:
             f.write(generated_output.replace("\\n", "\n"))

# copy cpu.cc
# コピー後のcpu.ccは書き換えて良い
# エッジケースに書き換える予定
def copy_cpu_cc( root_path: str, file_name: str ):
    src_root = 'drivers/cpp/benchmarks'
    model_name = file_name.split("/")[-1].split(".")[:-1]
    model_name = ".".join(model_name)
    dst_root = os.path.join( root_path, "results/codes", model_name )

    assert os.path.exists(src_root), f'ソースディレクトリが存在しません: {src_root}'

    for category in os.listdir(src_root):
        category_dir = os.path.join(src_root, category)
        if not os.path.isdir(category_dir):
            continue
        for problem in os.listdir(category_dir):
            problem_dir = os.path.join(category_dir, problem)
            if not os.path.isdir(problem_dir):
                continue
            src_file = os.path.join(problem_dir, 'cpu.cc')
            try:
                dst_dir = os.path.join(dst_root, category, problem)
                os.makedirs(dst_dir, exist_ok=True)
                dst_file = os.path.join(dst_dir, 'cpu.cc')
                shutil.copy2(src_file, dst_file)
            except Exception as e:
                print(f'ファイルコピーエラー: {e}')
                raise e

def pictures( file_name: str ):
    model_name = file_name.split("/")[-1].split(".")[:-1]
    model_name = ".".join(model_name)
    src_dir = "drivers/cpp/benchmarks"
    dst_dir = os.path.join("results/pictures", model_name)

    os.makedirs(dst_dir, exist_ok=True)
    
    # src_dir内のディレクトリ一覧を取得
    for name in os.listdir(src_dir):
        src_path = os.path.join(src_dir, name)
        if os.path.isdir(src_path):
            dst_path = os.path.join(dst_dir, name)
            os.makedirs(dst_path, exist_ok=True)