import Foundation
import SwiftUI
import os

@MainActor
final class ChatModel: ObservableObject {
    // Conversations
    @Published var conversations: [Conversation] = []
    @Published var currentID: UUID?
    // Engine state
    @Published var busy = false              // loading or generating
    @Published var generating = false
    @Published var status = "モデルが未読み込みです"
    @Published var models: [URL] = []
    @Published var projectors: [URL] = []
    @Published var loadedName: String?
    @Published var loadedProjector: String?
    @Published var hasVision = false
    @Published var usedTokens = 0
    @Published var contextCap = 0

    // Settings (kept between launches)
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
    @AppStorage("lastModel") var lastModel = ""
    @AppStorage("lastProjector") var lastProjector = ""

    let store = ConversationStore()
    private let engine = LlamaEngine()
    private let worker = DispatchQueue(label: "llama.worker", qos: .userInitiated)
    private let stopFlag = OSAllocatedUnfairLock(initialState: false)
    // What the engine's cache holds: which conversation, and the keys of the segments fed so far.
    private var cachedConversation: UUID?
    private var cachedKeys: [String] = []

    init() {
        conversations = store.loadAll()
        currentID = conversations.first?.id
        refreshModels()
    }

    var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    var current: Conversation? {
        guard let id = currentID else { return nil }
        return conversations.first { $0.id == id }
    }

    // MARK: - Models

    func refreshModels() {
        let files = (try? FileManager.default.contentsOfDirectory(at: documents, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        let ggufs = files.filter { $0.pathExtension.lowercased() == "gguf" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        projectors = ggufs.filter { $0.lastPathComponent.lowercased().contains("mmproj") }
        models = ggufs.filter { !$0.lastPathComponent.lowercased().contains("mmproj") }
    }

    static func memoryText() -> String {
        let avail = Double(os_proc_available_memory()) / 1_073_741_824
        return String(format: "アプリが追加で使えるメモリ: %.2f GB", avail)
    }

    func load(_ url: URL, projector: URL?) {
        guard !busy else { return }
        busy = true
        status = "読み込み中…（最初は時間がかかります）"
        let ctxSize = Int32(contextSize)
        let threads = Int32(max(2, min(4, ProcessInfo.processInfo.activeProcessorCount - 2)))
        worker.async { [engine] in
            let t0 = Date()
            do {
                try engine.load(path: url.path, mmproj: projector?.path, contextSize: ctxSize, threads: threads)
                let s = Date().timeIntervalSince(t0)
                let vision = engine.hasVision, cap = Int(engine.nCtx)
                Task { @MainActor in
                    self.loadedName = url.lastPathComponent
                    self.loadedProjector = projector?.lastPathComponent
                    self.lastModel = url.lastPathComponent
                    self.lastProjector = projector?.lastPathComponent ?? ""
                    self.hasVision = vision
                    self.contextCap = cap
                    self.usedTokens = 0
                    self.cachedConversation = nil
                    self.cachedKeys = []
                    self.status = String(format: "読み込みました（%.0f 秒）。%@", s, Self.memoryText())
                    self.busy = false
                }
            } catch {
                Task { @MainActor in
                    self.loadedName = nil
                    self.hasVision = false
                    self.status = error.localizedDescription
                    self.busy = false
                }
            }
        }
    }

    func unload() {
        guard !busy else { return }
        worker.async { [engine] in engine.unload() }
        loadedName = nil; loadedProjector = nil; hasVision = false
        cachedConversation = nil; cachedKeys = []
        usedTokens = 0; contextCap = 0
        status = "モデルを外しました。" + Self.memoryText()
    }

    // MARK: - Conversations

    func newConversation() {
        guard !generating else { return }
        if let c = current, c.messages.isEmpty { return }   // reuse an empty one
        let c = Conversation()
        conversations.insert(c, at: 0)
        currentID = c.id
    }

    func select(_ id: UUID) {
        guard !generating else { return }
        currentID = id
    }

    func delete(_ id: UUID) {
        guard !generating, let i = conversations.firstIndex(where: { $0.id == id }) else { return }
        store.delete(conversations[i])
        conversations.remove(at: i)
        if cachedConversation == id { cachedConversation = nil; cachedKeys = [] }
        if currentID == id { currentID = conversations.first?.id }
    }

    func rename(_ id: UUID, to title: String) {
        mutate(id) { $0.title = title.isEmpty ? "無題" : title }
    }

    private func mutate(_ id: UUID, save: Bool = true, _ f: (inout Conversation) -> Void) {
        guard let i = conversations.firstIndex(where: { $0.id == id }) else { return }
        f(&conversations[i])
        if save { store.save(conversations[i]) }
    }

    // MARK: - Messages

    func stop() { stopFlag.withLock { $0 = true } }

    func send(text: String, images: [Data]) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !busy, loadedName != nil, !(trimmed.isEmpty && images.isEmpty) else { return }
        if currentID == nil { newConversation() }
        guard let id = currentID else { return }
        let names = hasVision ? images.compactMap { store.saveImage($0) } : []
        mutate(id) { c in
            c.messages.append(ChatMessage(role: .user, text: trimmed, images: names))
            if c.messages.count == 1 {
                let t = trimmed.isEmpty ? "画像について" : trimmed
                c.title = String(t.prefix(30))
            }
            c.updated = Date()
        }
        // keep the active conversation on top
        if let i = conversations.firstIndex(where: { $0.id == id }), i != 0 {
            let c = conversations.remove(at: i); conversations.insert(c, at: 0)
        }
        generate(in: id)
    }

    /// Answer again: drop this assistant message (and anything after it) and generate a new one.
    func regenerate(_ messageID: UUID) {
        guard !busy, let id = currentID else { return }
        mutate(id) { c in
            if let i = c.messages.firstIndex(where: { $0.id == messageID }) { c.messages.removeSubrange(i...) }
        }
        generate(in: id)
    }

    /// Change a user message, drop everything after it, and answer again.
    func edit(_ messageID: UUID, text: String) {
        guard !busy, let id = currentID else { return }
        mutate(id) { c in
            guard let i = c.messages.firstIndex(where: { $0.id == messageID }) else { return }
            c.messages[i].text = text
            c.messages[i].id = UUID()          // new content, new cache key
            if i + 1 < c.messages.count { c.messages.removeSubrange((i + 1)...) }
        }
        generate(in: id)
    }

    func deleteMessage(_ messageID: UUID) {
        guard !busy, let id = currentID else { return }
        mutate(id) { c in
            if let i = c.messages.firstIndex(where: { $0.id == messageID }) {
                c.messages[i].images.forEach { store.deleteImage($0) }
                c.messages.remove(at: i)
            }
        }
    }

    // MARK: - Prompt (Qwen chat format)

    private func userSegment(_ m: ChatMessage) -> LlamaEngine.Segment {
        let images = m.images.compactMap { store.imageData($0) }
        let markers = String(repeating: engine.mediaMarker, count: images.count)
        return .init(text: "<|im_start|>user\n\(markers)\(m.text)<|im_end|>\n", images: images)
    }

    private func assistantSegment(_ m: ChatMessage) -> LlamaEngine.Segment {
        .init(text: "<|im_start|>assistant\n\(m.text)<|im_end|>\n")
    }

    private func generate(in id: UUID) {
        guard let conv = conversations.first(where: { $0.id == id }), conv.messages.last?.role == .user else { return }
        busy = true; generating = true
        stopFlag.withLock { $0 = false }

        // Full prompt as keyed segments; only the part the cache does not already hold is fed.
        let sys = systemPrompt
        var keys = ["system|\(sys.hashValue)"]
        var segs = [LlamaEngine.Segment(text: "<|im_start|>system\n\(sys)<|im_end|>\n")]
        for m in conv.messages {
            keys.append(m.cacheKey)
            segs.append(m.role == .user ? userSegment(m) : assistantSegment(m))
        }
        let reuse = cachedConversation == id && cachedKeys.count <= keys.count && Array(keys.prefix(cachedKeys.count)) == cachedKeys
        let start = reuse ? cachedKeys.count : 0
        let think = thinking
        var toFeed = Array(segs[start...])
        toFeed.append(.init(text: "<|im_start|>assistant\n" + (think ? "<think>\n" : "<think>\n\n</think>\n\n")))

        let reply = ChatMessage(role: .assistant, text: "")
        let replyID = reply.id
        mutate(id, save: false) { $0.messages.append(reply) }
        status = reuse ? "考えています…" : "会話を読み込んでいます…"
        let sampling = LlamaEngine.Sampling(
            temperature: Float(temperature), topK: Int32(topK), topP: Float(topP), minP: Float(minP),
            repeatPenalty: Float(repeatPenalty), maxTokens: maxTokens)

        worker.async { [engine, stopFlag] in
            var raw = think ? "<think>\n" : ""
            var last = Date()
            var errorText: String?
            var st = LlamaEngine.Stats()
            do {
                if !reuse { engine.reset() }
                let pre = try engine.append(toFeed)
                st.prefillTokens = pre.tokens; st.prefillSeconds = pre.seconds
                Task { @MainActor in self.status = "書いています…" }
                let g = try engine.generate(sampling, shouldContinue: { !stopFlag.withLock { $0 } }) { piece in
                    raw += piece
                    if Date().timeIntervalSince(last) > 0.12 {
                        let snap = raw; last = Date()
                        Task { @MainActor in self.updateReply(id, replyID, raw: snap, final: false) }
                    }
                }
                st.tokens = g.tokens; st.seconds = g.seconds; st.stoppedByLimit = g.stoppedByLimit
                _ = try? engine.append([.init(text: "<|im_end|>\n")])   // close the turn in the cache
            } catch {
                errorText = error.localizedDescription
                engine.reset()
            }
            let used = engine.usedTokens, ok = errorText == nil
            Task { @MainActor in
                self.updateReply(id, replyID, raw: raw, final: true)
                let speed = st.seconds > 0 ? Double(st.tokens) / st.seconds : 0
                let preSpeed = st.prefillSeconds > 0 ? Double(st.prefillTokens) / st.prefillSeconds : 0
                var s = String(format: "%.1f 語/秒・%d 語・入力 %d 語（%.0f 語/秒）", speed, st.tokens, st.prefillTokens, preSpeed)
                if st.stoppedByLimit { s += "・上限で停止" }
                if let errorText { s = errorText }
                self.mutate(id) { c in
                    if let i = c.messages.firstIndex(where: { $0.id == replyID }) { c.messages[i].stats = s }
                    c.updated = Date()
                }
                if ok {
                    self.cachedConversation = id
                    self.cachedKeys = keys + [self.current?.messages.first(where: { $0.id == replyID })?.cacheKey ?? ""]
                } else {
                    self.cachedConversation = nil; self.cachedKeys = []
                }
                self.usedTokens = used
                self.status = ok ? "準備できました" : "エラー"
                self.busy = false; self.generating = false
            }
        }
    }

    private func updateReply(_ conv: UUID, _ reply: UUID, raw: String, final: Bool) {
        let (thinking, answer) = Self.split(raw)
        mutate(conv, save: final) { c in
            guard let i = c.messages.firstIndex(where: { $0.id == reply }) else { return }
            c.messages[i].thinking = thinking
            c.messages[i].text = answer
        }
    }

    /// Separates "<think>…</think>" from the answer.
    static func split(_ raw: String) -> (String, String) {
        guard raw.hasPrefix("<think>") else { return ("", raw.trimmingCharacters(in: .whitespacesAndNewlines)) }
        let body = raw.dropFirst("<think>".count)
        if let r = body.range(of: "</think>") {
            return (String(body[..<r.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines),
                    String(body[r.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return (String(body).trimmingCharacters(in: .whitespacesAndNewlines), "")
    }
}
