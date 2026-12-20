import Foundation
import SwiftUI
import os

struct Message: Identifiable, Equatable {
    enum Role { case user, assistant, info }
    let id = UUID()
    var role: Role
    var text: String
}

@MainActor
final class ChatModel: ObservableObject {
    @Published var messages: [Message] = []
    @Published var input = ""
    @Published var busy = false
    @Published var status = "モデルが未読み込みです"
    @Published var models: [URL] = []
    @Published var loadedName: String?
    @AppStorage("systemPrompt") var systemPrompt = "あなたは親切で率直なアシスタントです。日本語で答えてください。"
    @AppStorage("contextSize") var contextSize = 4096
    @AppStorage("temperature") var temperature = 0.7

    private let engine = LlamaEngine()
    private let worker = DispatchQueue(label: "llama.worker", qos: .userInitiated)
    private let stopFlag = OSAllocatedUnfairLock(initialState: false)
    private var started = false  // system turn already in the cache

    var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    func refreshModels() {
        let files = (try? FileManager.default.contentsOfDirectory(at: documents, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        models = files.filter { $0.pathExtension.lowercased() == "gguf" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    static func memoryText() -> String {
        let avail = Double(os_proc_available_memory()) / 1_073_741_824
        return String(format: "アプリが追加で使えるメモリ: %.2f GB", avail)
    }

    func load(_ url: URL) {
        guard !busy else { return }
        busy = true
        status = "読み込み中…（最初は時間がかかります）"
        let ctxSize = Int32(contextSize)
        let threads = Int32(max(2, min(4, ProcessInfo.processInfo.activeProcessorCount - 2)))
        worker.async { [engine] in
            let t0 = Date()
            do {
                try engine.load(path: url.path, contextSize: ctxSize, threads: threads)
                let s = Date().timeIntervalSince(t0)
                Task { @MainActor in
                    self.loadedName = url.lastPathComponent
                    self.started = false
                    self.messages = [Message(role: .info, text: String(format: "%@ を読み込みました（%.0f 秒）。%@", url.lastPathComponent, s, Self.memoryText()))]
                    self.status = "準備できました"
                    self.busy = false
                }
            } catch {
                Task { @MainActor in
                    self.status = error.localizedDescription
                    self.busy = false
                }
            }
        }
    }

    func newChat() {
        guard !busy else { return }
        worker.async { [engine] in engine.reset() }
        started = false
        messages = loadedName.map { [Message(role: .info, text: "\($0) で新しい会話を始めます。")] } ?? []
    }

    func stop() { stopFlag.withLock { $0 = true } }

    func send() {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !busy, loadedName != nil else { return }
        input = ""
        busy = true
        stopFlag.withLock { $0 = false }
        messages.append(Message(role: .user, text: text))
        messages.append(Message(role: .assistant, text: ""))
        let idx = messages.count - 1

        // Qwen chat format, thinking switched off (empty think block), as in the model's own template.
        var prompt = ""
        if !started { prompt += "<|im_start|>system\n\(systemPrompt)<|im_end|>\n" }
        prompt += "<|im_start|>user\n\(text)<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        started = true
        let temp = Float(temperature)
        status = "考えています…"

        worker.async { [engine, stopFlag] in
            var buffer = ""
            var last = Date()
            do {
                let st = try engine.generate(appending: prompt, temperature: temp, maxTokens: 2048,
                                             shouldContinue: { !stopFlag.withLock { $0 } }) { piece in
                    buffer += piece
                    if Date().timeIntervalSince(last) > 0.15 {
                        let snap = buffer; last = Date()
                        Task { @MainActor in self.messages[idx].text = snap }
                    }
                }
                try engine.closeTurn()
                let used = engine.usedTokens, cap = engine.nCtx
                Task { @MainActor in
                    self.messages[idx].text = buffer
                    let speed = st.seconds > 0 ? Double(st.tokens) / st.seconds : 0
                    let pre = st.prefillSeconds > 0 ? Double(st.prefillTokens) / st.prefillSeconds : 0
                    self.status = String(format: "%.1f 語/秒（入力 %.0f 語/秒）・会話 %d / %d", speed, pre, used, cap)
                    self.busy = false
                }
            } catch {
                Task { @MainActor in
                    self.messages[idx].text = buffer
                    self.messages.append(Message(role: .info, text: error.localizedDescription + " 新しい会話を始めてください。"))
                    self.status = "エラー"
                    self.busy = false
                }
            }
        }
    }
}
