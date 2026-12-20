import SwiftUI

@main
struct LocalChatApp: App {
    @StateObject private var model = ChatModel()
    var body: some Scene {
        WindowGroup { ContentView().environmentObject(model) }
    }
}

struct ContentView: View {
    @EnvironmentObject var model: ChatModel
    @State private var showModels = false
    @State private var showSettings = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 10) {
                            ForEach(model.messages) { m in bubble(m).id(m.id) }
                        }.padding()
                    }
                    .onChange(of: model.messages.last?.text) { _, _ in
                        if let id = model.messages.last?.id { proxy.scrollTo(id, anchor: .bottom) }
                    }
                }
                Text(model.status).font(.caption).foregroundStyle(.secondary).padding(.vertical, 4)
                HStack {
                    TextField("メッセージ", text: $model.input, axis: .vertical)
                        .lineLimit(1...5).textFieldStyle(.roundedBorder)
                    if model.busy && model.loadedName != nil && model.messages.last?.role == .assistant {
                        Button("停止") { model.stop() }.buttonStyle(.bordered)
                    } else {
                        Button("送信") { model.send() }.buttonStyle(.borderedProminent)
                            .disabled(model.loadedName == nil || model.busy)
                    }
                }.padding()
            }
            .navigationTitle(model.loadedName ?? "ローカルチャット")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) { Button("モデル") { model.refreshModels(); showModels = true } }
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button("新しい会話") { model.newChat() }.disabled(model.busy)
                    Button { showSettings = true } label: { Image(systemName: "gearshape") }
                }
            }
            .sheet(isPresented: $showModels) { ModelsView(close: { showModels = false }) }
            .sheet(isPresented: $showSettings) { SettingsView() }
            .onAppear { model.refreshModels() }
        }
    }

    @ViewBuilder func bubble(_ m: Message) -> some View {
        switch m.role {
        case .user:
            HStack { Spacer(); Text(m.text).padding(10).background(.blue.opacity(0.15)).clipShape(RoundedRectangle(cornerRadius: 12)) }
        case .assistant:
            Text(m.text.isEmpty ? "…" : m.text).textSelection(.enabled).padding(10)
                .background(.gray.opacity(0.12)).clipShape(RoundedRectangle(cornerRadius: 12))
        case .info:
            Text(m.text).font(.footnote).foregroundStyle(.secondary)
        }
    }
}

struct ModelsView: View {
    @EnvironmentObject var model: ChatModel
    let close: () -> Void
    var body: some View {
        NavigationStack {
            List {
                Section {
                    if model.models.isEmpty {
                        Text("GGUF ファイルがありません。PC の「Apple デバイス」アプリ → ファイル から、このアプリに .gguf を送ってください。")
                    }
                    ForEach(model.models, id: \.self) { url in
                        Button {
                            model.load(url); close()
                        } label: {
                            VStack(alignment: .leading) {
                                Text(url.lastPathComponent)
                                Text(sizeText(url)).font(.caption).foregroundStyle(.secondary)
                            }
                        }.disabled(model.busy)
                    }
                } footer: { Text(ChatModel.memoryText()) }
            }
            .navigationTitle("モデルを選ぶ")
            .toolbar { Button("閉じる", action: close) }
        }
    }
    func sizeText(_ url: URL) -> String {
        let b = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        return String(format: "%.2f GB", Double(b) / 1_073_741_824)
    }
}

struct SettingsView: View {
    @EnvironmentObject var model: ChatModel
    @Environment(\.dismiss) var dismiss
    var body: some View {
        NavigationStack {
            Form {
                Section("最初の指示（次の新しい会話から）") { TextEditor(text: model.$systemPrompt).frame(minHeight: 100) }
                Section("会話の長さ（次の読み込みから）") {
                    Picker("トークン数", selection: model.$contextSize) {
                        ForEach([2048, 4096, 8192], id: \.self) { Text("\($0)").tag($0) }
                    }
                }
                Section("ばらつき") {
                    Slider(value: model.$temperature, in: 0.1...1.2, step: 0.1)
                    Text(String(format: "%.1f", model.temperature))
                }
            }
            .navigationTitle("設定")
            .toolbar { Button("閉じる") { dismiss() } }
        }
    }
}
