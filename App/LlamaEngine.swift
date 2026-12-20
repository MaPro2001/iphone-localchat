import Foundation
import llama

/// Runs one GGUF model with llama.cpp.
///
/// Memory design (the reason this app exists):
/// - The model file is memory-mapped read-only. The large MoE expert tensors stay on the CPU side as
///   plain file-backed pages. iOS can drop those pages when memory is short and read them again from
///   the file later. That is reading only: nothing is written to storage, so flash wear does not grow.
/// - The small always-used tensors (attention, norms, router, embeddings) go to the GPU (Metal).
/// - The KV cache is small (short context, 8-bit).
/// - No network code anywhere in the app.
final class LlamaEngine {
    enum EngineError: LocalizedError {
        case load(String), context, tokenize, decode(Int32)
        var errorDescription: String? {
            switch self {
            case .load(let p): return "モデルを読み込めませんでした: \(p)"
            case .context: return "作業領域（コンテキスト）を作れませんでした。メモリ不足の可能性があります。"
            case .tokenize: return "文字をトークンに変換できませんでした。"
            case .decode(let c): return "計算に失敗しました（コード \(c)）。"
            }
        }
    }

    struct Stats { var tokens = 0; var seconds = 0.0; var prefillTokens = 0; var prefillSeconds = 0.0 }

    private var model: OpaquePointer?
    private var ctx: OpaquePointer?
    private var vocab: OpaquePointer?
    private var sampler: UnsafeMutablePointer<llama_sampler>?
    private var nPast: Int32 = 0
    private(set) var nCtx: Int32 = 0
    private let overridePattern = strdup("\\.ffn_(up|down|gate)_exps")  // MoE experts stay mmapped on CPU
    var usedTokens: Int32 { nPast }

    init() { llama_backend_init() }

    deinit { unload(); free(overridePattern) }

    func load(path: String, contextSize: Int32, threads: Int32) throws {
        unload()
        var mp = llama_model_default_params()
        mp.n_gpu_layers = 999
        mp.load_mode = LLAMA_LOAD_MODE_MMAP
        let overrides = UnsafeMutablePointer<llama_model_tensor_buft_override>.allocate(capacity: 2)
        defer { overrides.deallocate() }
        overrides[0] = llama_model_tensor_buft_override(pattern: overridePattern, buft: ggml_backend_cpu_buffer_type())
        overrides[1] = llama_model_tensor_buft_override(pattern: nil, buft: nil)
        mp.tensor_buft_overrides = UnsafePointer(overrides)
        guard let m = llama_model_load_from_file(path, mp) else { throw EngineError.load((path as NSString).lastPathComponent) }
        model = m
        vocab = llama_model_get_vocab(m)

        var cp = llama_context_default_params()
        cp.n_ctx = UInt32(contextSize)
        cp.n_batch = 256
        cp.n_ubatch = 256
        cp.n_seq_max = 1
        cp.n_threads = threads
        cp.n_threads_batch = threads
        cp.type_k = GGML_TYPE_Q8_0
        cp.type_v = GGML_TYPE_Q8_0
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
        guard let c = llama_init_from_model(m, cp) else { unload(); throw EngineError.context }
        ctx = c
        nCtx = contextSize
        nPast = 0
    }

    func unload() {
        if let s = sampler { llama_sampler_free(s); sampler = nil }
        if let c = ctx { llama_free(c); ctx = nil }
        if let m = model { llama_model_free(m); model = nil }
        vocab = nil; nPast = 0
    }

    var isLoaded: Bool { ctx != nil }

    /// Forget the conversation (KV cache and recurrent state).
    func reset() {
        guard let c = ctx else { return }
        llama_memory_clear(llama_get_memory(c), true)
        nPast = 0
    }

    private func makeSampler(temperature: Float) {
        if let s = sampler { llama_sampler_free(s) }
        let chain = llama_sampler_chain_init(llama_sampler_chain_default_params())!
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(20))
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.8, 1))
        llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature))
        llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED))
        sampler = chain
    }

    private func tokenize(_ text: String) throws -> [llama_token] {
        let utf8 = Array(text.utf8CString)
        let len = Int32(utf8.count - 1)
        var toks = [llama_token](repeating: 0, count: Int(len) + 8)
        var n = llama_tokenize(vocab, utf8, len, &toks, Int32(toks.count), false, true)
        if n < 0 {
            toks = [llama_token](repeating: 0, count: Int(-n))
            n = llama_tokenize(vocab, utf8, len, &toks, Int32(toks.count), false, true)
        }
        guard n >= 0 else { throw EngineError.tokenize }
        return Array(toks.prefix(Int(n)))
    }

    private func piece(_ t: llama_token) -> [UInt8] {
        var buf = [CChar](repeating: 0, count: 64)
        var n = llama_token_to_piece(vocab, t, &buf, Int32(buf.count), 0, false)
        if n < 0 {
            buf = [CChar](repeating: 0, count: Int(-n))
            n = llama_token_to_piece(vocab, t, &buf, Int32(buf.count), 0, false)
        }
        return buf.prefix(Int(max(n, 0))).map { UInt8(bitPattern: $0) }
    }

    private func feed(_ tokens: [llama_token]) throws {
        var i = 0
        while i < tokens.count {
            var chunk = Array(tokens[i..<min(i + 256, tokens.count)])
            let rc = chunk.withUnsafeMutableBufferPointer { p in
                llama_decode(ctx, llama_batch_get_one(p.baseAddress, Int32(p.count)))
            }
            if rc != 0 { throw EngineError.decode(rc) }
            nPast += Int32(chunk.count)
            i += chunk.count
        }
    }

    /// Append `text` (already in chat format) to the conversation, then generate until an end token.
    /// `onPiece` gets decoded UTF-8 text as it arrives; return false from `shouldContinue` to stop.
    func generate(appending text: String, temperature: Float, maxTokens: Int,
                  shouldContinue: () -> Bool, onPiece: (String) -> Void) throws -> Stats {
        guard ctx != nil else { return Stats() }
        makeSampler(temperature: temperature)
        var st = Stats()
        let input = try tokenize(text)
        if nPast + Int32(input.count) + 16 >= nCtx { throw EngineError.decode(-100) }
        let t0 = Date()
        try feed(input)
        st.prefillTokens = input.count
        st.prefillSeconds = Date().timeIntervalSince(t0)

        var pending: [UInt8] = []
        let t1 = Date()
        while st.tokens < maxTokens && shouldContinue() && nPast < nCtx - 1 {
            let tok = llama_sampler_sample(sampler, ctx, -1)
            if llama_vocab_is_eog(vocab, tok) { break }
            pending += piece(tok)
            if let s = String(bytes: pending, encoding: .utf8) { onPiece(s); pending.removeAll() }
            try feed([tok])
            st.tokens += 1
        }
        st.seconds = Date().timeIntervalSince(t1)
        return st
    }

    /// Close the assistant turn in the cache so the next user turn follows the chat format.
    func closeTurn() throws { try feed(try tokenize("<|im_end|>\n")) }
}
