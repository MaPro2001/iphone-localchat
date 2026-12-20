import PhotosUI
import SwiftUI

@main
struct LocalChatApp: App {
    @StateObject private var model = ChatModel()
    var body: some Scene {
        WindowGroup { ContentView().environmentObject(model) }
    }
}

// MARK: - Main screen

struct ContentView: View {
    @EnvironmentObject var model: ChatModel
    @State private var showList = false
    @State private var showModels = false
    @State private var showSettings = false
    @State private var editing: ChatMessage?

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                messages
                StatusBar()
                InputBar()
            }
            .navigationTitle(model.current?.title ?? "ローカルチャット")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button { showList = true } label: { Image(systemName: "sidebar.left") }
                }
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button { model.newConversation() } label: { Image(systemName: "square.and.pencil") }
                        .disabled(model.generating)
                    Menu {
                        Button { model.refreshModels(); showModels = true } label: { Label("モデル", systemImage: "cpu") }
                        Button { showSettings = true } label: { Label("設定", systemImage: "gearshape") }
                    } label: { Image(systemName: "ellipsis.circle") }
                }
            }
            .sheet(isPresented: $showList) { ConversationList(close: { showList = false }) }
            .sheet(isPresented: $showModels) { ModelsView(close: { showModels = false }) }
            .sheet(isPresented: $showSettings) { SettingsView() }
            .sheet(item: $editing) { m in EditMessageView(message: m) { model.edit(m.id, text: $0) } }
        }
    }

    private var messages: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 14) {
                    if let c = model.current, !c.messages.isEmpty {
                        ForEach(c.messages) { m in
                            MessageRow(message: m, isLast: m.id == c.messages.last?.id, edit: { editing = m }).id(m.id)
                        }
                    } else {
                        EmptyState()
                    }
                    Color.clear.frame(height: 1).id("bottom")
                }
                .padding()
            }
            .scrollDismissesKeyboard(.interactively)
            .onChange(of: model.current?.messages.last?.text) { _, _ in proxy.scrollTo("bottom", anchor: .bottom) }
            .onChange(of: model.current?.messages.last?.thinking) { _, _ in proxy.scrollTo("bottom", anchor: .bottom) }
            .onChange(of: model.currentID) { _, _ in proxy.scrollTo("bottom", anchor: .bottom) }
        }
    }
}

struct EmptyState: View {
    @EnvironmentObject var model: ChatModel
    var body: some View {
        VStack(spacing: 10) {
            Image(systemName: "bubble.left.and.bubble.right").font(.largeTitle).foregroundStyle(.secondary)
            if model.loadedName == nil {
                Text("右上の「…」→「モデル」から、使うモデルを選んでください。")
            } else {
                Text("\(model.loadedName ?? "") で話しかけてください。")
            }
        }
        .font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
        .frame(maxWidth: .infinity).padding(.top, 80)
    }
}

// MARK: - Messages

struct MessageRow: View {
    @EnvironmentObject var model: ChatModel
    let message: ChatMessage
    let isLast: Bool
    let edit: () -> Void

    var body: some View {
        switch message.role {
        case .user: user
        case .assistant: assistant
        }
    }

    private var user: some View {
        VStack(alignment: .trailing, spacing: 6) {
            if !message.images.isEmpty {
                HStack {
                    ForEach(message.images, id: \.self) { name in StoredImage(name: name).frame(width: 110, height: 110) }
                }
            }
            if !message.text.isEmpty {
                Text(message.text).textSelection(.enabled)
                    .padding(10).background(.blue.opacity(0.15)).clipShape(RoundedRectangle(cornerRadius: 14))
            }
            HStack(spacing: 16) {
                Button { UIPasteboard.general.string = message.text } label: { Image(systemName: "doc.on.doc") }
                Button(action: edit) { Image(systemName: "pencil") }.disabled(model.busy)
                Button(role: .destructive) { model.deleteMessage(message.id) } label: { Image(systemName: "trash") }
                    .disabled(model.busy)
            }
            .font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .trailing)
    }

    private var assistant: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !message.thinking.isEmpty {
                ThinkingBox(text: message.thinking, live: isLast && model.generating && message.text.isEmpty)
            }
            if message.text.isEmpty {
                if isLast && model.generating && message.thinking.isEmpty { ProgressView() }
            } else {
                MarkdownView(text: message.text).textSelection(.enabled)
            }
            HStack(spacing: 16) {
                Button { UIPasteboard.general.string = message.text } label: { Image(systemName: "doc.on.doc") }
                if isLast {
                    Button { model.regenerate(message.id) } label: { Image(systemName: "arrow.clockwise") }
                        .disabled(model.busy)
                }
                Button(role: .destructive) { model.deleteMessage(message.id) } label: { Image(systemName: "trash") }
                    .disabled(model.busy)
                if let s = message.stats { Text(s).lineLimit(1).minimumScaleFactor(0.7) }
            }
            .font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct ThinkingBox: View {
    @EnvironmentObject var model: ChatModel
    let text: String
    let live: Bool
    @State private var open: Bool? = nil

    var body: some View {
        DisclosureGroup(isExpanded: Binding(get: { open ?? (live || model.expandThinking) }, set: { open = $0 })) {
            Text(text).font(.footnote).foregroundStyle(.secondary).textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading).padding(.top, 4)
        } label: {
            Label(live ? "考えています…" : "考えた過程", systemImage: "brain").font(.footnote).foregroundStyle(.secondary)
        }
        .padding(10).background(.gray.opacity(0.08)).clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

struct StoredImage: View {
    @EnvironmentObject var model: ChatModel
    let name: String
    var body: some View {
        if let data = model.store.imageData(name), let ui = UIImage(data: data) {
            Image(uiImage: ui).resizable().scaledToFill().clipShape(RoundedRectangle(cornerRadius: 10))
        } else {
            RoundedRectangle(cornerRadius: 10).fill(.gray.opacity(0.2))
        }
    }
}

struct EditMessageView: View {
    @Environment(\.dismiss) var dismiss
    let message: ChatMessage
    let save: (String) -> Void
    @State private var text = ""
    var body: some View {
        NavigationStack {
            TextEditor(text: $text).padding()
                .navigationTitle("メッセージを編集").navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) { Button("やめる") { dismiss() } }
                    ToolbarItem(placement: .confirmationAction) { Button("送り直す") { save(text); dismiss() } }
                }
                .onAppear { text = message.text }
        }
    }
}

// MARK: - Status and input

struct StatusBar: View {
    @EnvironmentObject var model: ChatModel
    var body: some View {
        HStack {
            Text(model.status).lineLimit(1)
            Spacer()
            if model.contextCap > 0 { Text("会話 \(model.usedTokens) / \(model.contextCap)").monospacedDigit() }
        }
        .font(.caption2).foregroundStyle(.secondary).padding(.horizontal).padding(.vertical, 4)
    }
}

struct InputBar: View {
    @EnvironmentObject var model: ChatModel
    @AppStorage("thinking") private var thinking = false
    @State private var text = ""
    @State private var picks: [PhotosPickerItem] = []
    @State private var images: [Data] = []
    @FocusState private var focused: Bool

    var body: some View {
        VStack(spacing: 6) {
            if !images.isEmpty {
                ScrollView(.horizontal) {
                    HStack {
                        ForEach(Array(images.enumerated()), id: \.offset) { i, data in
                            ZStack(alignment: .topTrailing) {
                                if let ui = UIImage(data: data) {
                                    Image(uiImage: ui).resizable().scaledToFill().frame(width: 64, height: 64)
                                        .clipShape(RoundedRectangle(cornerRadius: 8))
                                }
                                Button { images.remove(at: i) } label: {
                                    Image(systemName: "xmark.circle.fill").foregroundStyle(.white, .black.opacity(0.6))
                                }
                            }
                        }
                    }.padding(.horizontal)
                }
            }
            HStack(alignment: .bottom, spacing: 10) {
                PhotosPicker(selection: $picks, maxSelectionCount: 4, matching: .images) {
                    Image(systemName: "photo").font(.title3)
                }
                .disabled(!model.hasVision)
                Button { thinking.toggle() } label: {
                    Image(systemName: thinking ? "brain.head.profile" : "brain").font(.title3)
                        .foregroundStyle(thinking ? Color.accentColor : Color.secondary)
                }
                TextField(placeholder, text: $text, axis: .vertical)
                    .lineLimit(1...6)
                    .padding(8).background(.gray.opacity(0.12)).clipShape(RoundedRectangle(cornerRadius: 16))
                    .focused($focused)
                if model.generating {
                    Button { model.stop() } label: { Image(systemName: "stop.circle.fill").font(.title) }
                } else {
                    Button {
                        model.send(text: text, images: images)
                        text = ""; images = []; picks = []
                    } label: { Image(systemName: "arrow.up.circle.fill").font(.title) }
                    .disabled(model.loadedName == nil || model.busy || (text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && images.isEmpty))
                }
            }
            .padding(.horizontal).padding(.bottom, 8)
        }
        .padding(.top, 4)
        .onChange(of: picks) { _, items in
            Task {
                var out: [Data] = []
                for item in items { if let d = try? await item.loadTransferable(type: Data.self) { out.append(d) } }
                images = out
            }
        }
    }

    private var placeholder: String {
        if model.loadedName == nil { return "まずモデルを選んでください" }
        return thinking ? "メッセージ（考える機能オン）" : "メッセージ"
    }
}

// MARK: - Conversation list

struct ConversationList: View {
    @EnvironmentObject var model: ChatModel
    let close: () -> Void
    @State private var renaming: Conversation?
    @State private var newTitle = ""
    @State private var search = ""

    var body: some View {
        NavigationStack {
            List {
                ForEach(filtered) { c in
                    Button {
                        model.select(c.id); close()
                    } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(c.title).lineLimit(1).fontWeight(c.id == model.currentID ? .bold : .regular)
                            Text(c.updated.formatted(date: .abbreviated, time: .shortened) + "・\(c.messages.count) 件")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    .tint(.primary)
                    .swipeActions {
                        Button(role: .destructive) { model.delete(c.id) } label: { Label("削除", systemImage: "trash") }
                        Button { newTitle = c.title; renaming = c } label: { Label("名前", systemImage: "pencil") }
                    }
                    .contextMenu {
                        Button { newTitle = c.title; renaming = c } label: { Label("名前を変える", systemImage: "pencil") }
                        Button(role: .destructive) { model.delete(c.id) } label: { Label("削除", systemImage: "trash") }
                    }
                }
            }
            .overlay { if model.conversations.isEmpty { Text("まだ会話はありません").foregroundStyle(.secondary) } }
            .searchable(text: $search, prompt: "会話を検索")
            .navigationTitle("会話")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("閉じる", action: close) }
                ToolbarItem(placement: .primaryAction) {
                    Button { model.newConversation(); close() } label: { Image(systemName: "square.and.pencil") }
                        .disabled(model.generating)
                }
            }
            .alert("会話の名前", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
                TextField("名前", text: $newTitle)
                Button("変更") { if let r = renaming { model.rename(r.id, to: newTitle) }; renaming = nil }
                Button("やめる", role: .cancel) { renaming = nil }
            }
        }
    }

    private var filtered: [Conversation] {
        let q = search.trimmingCharacters(in: .whitespaces)
        if q.isEmpty { return model.conversations }
        return model.conversations.filter { c in
            c.title.localizedCaseInsensitiveContains(q) || c.messages.contains { $0.text.localizedCaseInsensitiveContains(q) }
        }
    }
}

// MARK: - Models

struct ModelsView: View {
    @EnvironmentObject var model: ChatModel
    let close: () -> Void
    @State private var projector: URL?

    var body: some View {
        NavigationStack {
            List {
                if let name = model.loadedName {
                    Section("読み込み中のモデル") {
                        Text(name)
                        if let p = model.loadedProjector { Text("画像用: \(p)").font(.caption).foregroundStyle(.secondary) }
                        Button("モデルを外す（メモリを空ける）", role: .destructive) { model.unload() }.disabled(model.busy)
                    }
                }
                Section {
                    Picker("画像用の部品", selection: $projector) {
                        Text("使わない").tag(URL?.none)
                        ForEach(model.projectors, id: \.self) { p in Text(p.lastPathComponent).tag(URL?.some(p)) }
                    }
                } header: { Text("画像を読ませる") } footer: {
                    Text("名前に mmproj が付いた GGUF です。同じモデル用のものを選んでください。メモリを 0.4〜0.6 GB ほど余分に使います。")
                }
                Section {
                    if model.models.isEmpty {
                        Text("GGUF ファイルがありません。PC の「Apple デバイス」アプリ → ファイル → ローカルチャット に .gguf を入れてください。")
                    }
                    ForEach(model.models, id: \.self) { url in
                        Button {
                            model.load(url, projector: projector); close()
                        } label: {
                            VStack(alignment: .leading) {
                                Text(url.lastPathComponent)
                                Text(sizeText(url)).font(.caption).foregroundStyle(.secondary)
                            }
                        }.disabled(model.busy)
                    }
                } header: { Text("モデルを選んで読み込む") } footer: { Text(ChatModel.memoryText()) }
            }
            .navigationTitle("モデル")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("閉じる", action: close) }
            .onAppear {
                projector = model.projectors.first { $0.lastPathComponent == model.lastProjector }
            }
        }
    }

    func sizeText(_ url: URL) -> String {
        let b = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        return String(format: "%.2f GB", Double(b) / 1_073_741_824)
    }
}

// MARK: - Settings

struct SettingsView: View {
    @Environment(\.dismiss) var dismiss
    // Same keys as ChatModel; @AppStorage in a view keeps the screen in step with the values.
    @AppStorage("systemPrompt") var systemPrompt = "あなたは親切で率直なアシスタントです。日本語で答えてください。"
    @AppStorage("contextSize") var contextSize = 8192
    @AppStorage("temperature") var temperature = 0.7
    @AppStorage("topK") var topK = 20
    @AppStorage("topP") var topP = 0.8
    @AppStorage("minP") var minP = 0.0
    @AppStorage("repeatPenalty") var repeatPenalty = 1.0
    @AppStorage("maxTokens") var maxTokens = 4096
    @AppStorage("thinking") var thinking = false
    @AppStorage("expandThinking") var expandThinking = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextEditor(text: $systemPrompt).frame(minHeight: 110)
                } header: { Text("最初の指示（システムプロンプト）") } footer: { Text("変えると、次の返事から会話全体を読み直します。") }

                Section("考える機能") {
                    Toggle("考えてから答える", isOn: $thinking)
                    Toggle("考えた過程を最初から開いて表示", isOn: $expandThinking)
                }

                Section {
                    Picker("会話の長さ（トークン）", selection: $contextSize) {
                        ForEach([4096, 8192, 16384, 32768], id: \.self) { Text("\($0)").tag($0) }
                    }
                    Picker("1 回の返事の上限", selection: $maxTokens) {
                        ForEach([1024, 2048, 4096, 8192, 16384], id: \.self) { Text("\($0)").tag($0) }
                    }
                } header: { Text("長さ") } footer: { Text("会話の長さは、次にモデルを読み込んだときから効きます。長くするとメモリを多く使います。") }

                Section("ばらつき") {
                    slider("温度", value: $temperature, range: 0...1.5, step: 0.05)
                    slider("Top-P", value: $topP, range: 0.05...1, step: 0.05)
                    slider("Min-P", value: $minP, range: 0...0.3, step: 0.01)
                    Stepper("Top-K: \(topK)", value: $topK, in: 0...200, step: 5)
                    slider("繰り返しを避ける強さ", value: $repeatPenalty, range: 1...1.5, step: 0.01)
                    Button("おすすめに戻す") {
                        model.temperature = 0.7; model.topP = 0.8; topK = 20; model.minP = 0; model.repeatPenalty = 1.0
                    }
                }
            }
            .navigationTitle("設定")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("閉じる") { dismiss() } }
        }
    }

    private func slider(_ title: String, value: Binding<Double>, range: ClosedRange<Double>, step: Double) -> some View {
        VStack(alignment: .leading) {
            HStack { Text(title); Spacer(); Text(String(format: "%.2f", value.wrappedValue)).monospacedDigit().foregroundStyle(.secondary) }
            Slider(value: value, in: range, step: step)
        }
    }
}
