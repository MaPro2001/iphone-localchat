# LocalChat (iPhone)

iPhone で GGUF モデルを、ネットにつながずに動かすチャットアプリです。中身は [llama.cpp](https://github.com/ggml-org/llama.cpp) です。

- モデルファイルは「読み取り専用」でメモリに割り当てます（mmap）。MoE モデルの大きな部分（エキスパート）は、必要なときにファイルから読み込みます。ストレージへの書き込みは行いません。
- 通信するコードは入っていません。
- 会話は iPhone の中（アプリ専用の場所）に保存し、一覧から切り替え・検索・名前の変更・削除ができます。
- 返事は Markdown（見出し・箇条書き・表・コード）で表示します。コピー、再生成、自分の発言の編集ができます。
- 考える機能（thinking）をオン・オフでき、考えた過程は折りたたんで表示します。
- 画像用の部品（mmproj）を一緒に読み込むと、写真を見せて質問できます。
- 温度・Top-P・Top-K・Min-P・繰り返しの抑制・会話の長さ・返事の上限を設定できます。
- 会話の形式は Qwen（ChatML）用です。

## 組み立て

GitHub Actions（macOS）が、署名なしの `LocalChat-unsigned.ipa` を作ります。外から取ってくるもの（llama.cpp の iOS 用部品、XcodeGen、Actions）は、すべて版と sha256 を固定しています。

## 入れ方

1. Sideloadly などで、自分の Apple ID を使って署名して入れます（無料の Apple ID の場合は 7 日ごとに入れ直しが必要です）。
2. Windows の「Apple デバイス」アプリ → iPhone → ファイル → LocalChat に、`.gguf` を送ります。
3. アプリの「モデル」から選んで読み込みます。
