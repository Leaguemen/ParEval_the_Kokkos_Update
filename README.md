## ParEvalとの変更点

- 07の修正
- 分析ファイルの追加

オリジナルのPaEvalは`develop`ブランチで確認可能



## ParEval実行方法
1. プロンプトを`prompts/`ディレクトリで用意する
2. `drivers/cpp/models/`で`main`関数をコンパイルするために`make`する
3. 下のシェルスクリプトを実行することで生成・実行ができる

```
source venv/bin/activate # pythonのパスが通れば何でもいい
sh -e scripts/hoge.sh
```

`results`ディレクトリを適当に用意すること．
必要そうなやつは自力で探すか`hoge.sh`をchatgptにぶん投げて聞いてみて．

## ParEvalパラメータ
`scripts/hoge.sh`以外のファイルをいじることはないと思う.
いじりそうなパラメータは下に書いておく．

### `generate/generate-hoge.py`
- model: モデル名
- temperature: 温度
- num-samples-per-prompt: 問題あたり生成するファイル数
- max-new-tokens: モデルごとに異なる．モデルを変更するときにググって書き換える．


### `drivers/run-all.py`
- launch-configs: 並列数を変更する
- run-timeout: デフォルトは60s




## 解析
`jupyter-notebook`を使う(もしくは`vscode`)．

### `analysis.ipynb`
pass@kとエラー数を見れる.
また，生成したコードが`results/code`に生成される．

### `time.ipynb`
時間に関する分析がみれる．
strong scalingである．

### `multiple.ipynb`
複数の温度のpass@kを比較できる．
複数モデルのpass@kの比較もできるようにする予定．
時間の比較もできるようにする予定．



## 機能追加中
- `Makefile`: done
- 実行時間の分析をするスクリプト: まだ
- `Gemini`によるコード分析をするスクリプト: まだ
- なにかしらのチェックリスト: まだ(作らんかも)