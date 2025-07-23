import os
import subprocess


def main():
    # 全ディレクトリを再帰的に探索
    for root, dirs, files in os.walk('.'):
        if 'baseline.hpp' in files:
            hpp_path = os.path.join(root, 'baseline.hpp')
            cpp_path = os.path.join(root, 'baseline.cpp')
            # baseline.hpp -> baseline.cpp
            os.rename(hpp_path, cpp_path)
            print(f"Renamed: {hpp_path} -> {cpp_path}")
        if 'baseline.cpp' in files:
            cpp_path = os.path.join(root, 'baseline.cpp')
            # baseline.cpp の1行目が #include <cstddef> でなければ必ず1行目に挿入
            with open(cpp_path, 'r') as f:
                lines = f.readlines()
            if not lines or lines[0].strip() != '#include <cstddef>':
                lines = ['#include <cstddef>\n'] + lines
            # NO_INLINE をすべて削除
            lines = [line.replace('NO_INLINE', '') for line in lines]
            # 必ずファイルに書き戻す
            with open(cpp_path, 'w') as f:
                f.writelines(lines)
            print(f"Force added #include <cstddef> to the first line and removed NO_INLINE from {cpp_path}")
            # compile with mpicxx
            try:
                subprocess.run(['mpicxx', '-c', 'baseline.cpp', 'baseline.o'], cwd=root, check=True)
                print(f"Compiled: {cpp_path} -> baseline.o")
            except subprocess.CalledProcessError as e:
                print(f"Compile failed in {root}: {e}")

if __name__ == '__main__':
    main() 