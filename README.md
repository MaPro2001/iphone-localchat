# LocalChat (iPhone)

iPhone で GGUF モデルを、ネットにつながずに動かす最小限のチャットアプリです。中身は [llama.cpp](https://github.com/ggml-org/llama.cpp) です。

- モデルファイルは「読み取り専用」でメモリに割り当てます（mmap）。MoE モデルの大きな部分（エキスパート）は、必要なときにファイルから読み込みます。ストレージへの書き込みは行いません。
- 通信するコードは入っていません。
- 会話は保存しません（アプリを閉じると消えます）。

## 組み立て

GitHub Actions（macOS）が、署名なしの `LocalChat-unsigned.ipa` を作ります。外から取ってくるもの（llama.cpp の iOS 用部品、XcodeGen、Actions）は、すべて版と sha256 を固定しています。

## 入れ方

1. Sideloadly などで、自分の Apple ID を使って署名して入れます（無料の Apple ID の場合は 7 日ごとに入れ直しが必要です）。
2. Windows の「Apple デバイス」アプリ → iPhone → ファイル → LocalChat に、`.gguf` を送ります。
3. アプリの「モデル」から選んで読み込みます。
