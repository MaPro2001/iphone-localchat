import CoreGraphics
import Foundation
import ImageIO
import llama

/// Runs one GGUF model (plus an optional vision projector) with llama.cpp.
///
/// Memory design (the reason this app exists):
/// - The model file is memory-mapped read-only. The large MoE expert tensors stay on the CPU side as
///   plain file-backed pages. iOS can drop those pages when memory is short and read them again from
///   the file later. That is reading only: nothing is written to storage, so flash wear does not grow.
/// - The small always-used tensors (attention, norms, router, embeddings) go to the GPU (Metal).
/// - The KV cache is 8-bit.
/// - No network code anywhere in the app.
///
/// Not thread-safe: call it from one serial queue only.
final class LlamaEngine {
    enum EngineError: LocalizedError {
        case load(String), projector(String), context, tokenize, decode(Int32), full, image
        var errorDescription: String? {
            switch self {
            case .load(let p): return "モデルを読み込めませんでした: \(p)"
            case .projector(let p): return "画像用の部品を読み込めませんでした: \(p)"
            case .context: return "作業領域（コンテキスト）を作れませんでした。メモリ不足の可能性があります。"
            case .tokenize: return "文字をトークンに変換できませんでした。"
            case .decode(let c): return "計算に失敗しました（コード \(c)）。"
            case .full: return "会話が長すぎて、作業領域に入りきりません。新しい会話にするか、設定で会話の長さを増やしてください。"
            case .image: return "画像を読み取れませんでした。"
            }
        }
    }

    struct Sampling {
        var temperature: Float = 0.7
        var topK: Int32 = 20
        var topP: Float = 0.8
        var minP: Float = 0.0
        var repeatPenalty: Float = 1.0
        var maxTokens = 4096
    }

    struct Stats { var tokens = 0; var seconds = 0.0; var prefillTokens = 0; var prefillSeconds = 0.0; var stoppedByLimit = false }

    /// One piece of prompt to append: text in chat format, and images that replace `mediaMarker`s in it.
    struct Segment { var text: String; var images: [Data] = [] }

    private var model: OpaquePointer?
    private var ctx: OpaquePointer?
    private var vocab: OpaquePointer?
    private var mtmd: OpaquePointer?
    private var sampler: UnsafeMutablePointer<llama_sampler>?
    private var nPos: llama_pos = 0
    private var tokensInCache = 0
    private(set) var nCtx: Int32 = 0
    private let batchSize: Int32 = 512
    private let overridePattern = strdup("\\.ffn_(up|down|gate)_exps")  // MoE experts stay mmapped on CPU
    let mediaMarker = String(cString: mtmd_default_marker())

    var usedTokens: Int { tokensInCache }
    var isLoaded: Bool { ctx != nil }
    var hasVision: Bool { mtmd != nil }

    init() { llama_backend_init() }

    deinit { unload(); free(overridePattern) }

    func load(path: String, mmproj: String?, contextSize: Int32, threads: Int32) throws {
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
        cp.n_batch = UInt32(batchSize)
        cp.n_ubatch = UInt32(batchSize)
        cp.n_seq_max = 1
        cp.n_threads = threads
        cp.n_threads_batch = threads
        cp.type_k = GGML_TYPE_Q8_0
        cp.type_v = GGML_TYPE_Q8_0
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
        guard let c = llama_init_from_model(m, cp) else { unload(); throw EngineError.context }
        ctx = c
        nCtx = Int32(llama_n_ctx(c))

        if let mmproj {
            var vp = mtmd_context_params_default()
            vp.use_gpu = true
            vp.n_threads = threads
            vp.print_timings = false
            vp.warmup = false
            vp.image_max_tokens = 512          // keeps image cost (time and memory) phone-sized
            vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
            guard let v = mtmd_init_from_file(mmproj, m, vp) else {
                unload(); throw EngineError.projector((mmproj as NSString).lastPathComponent)
            }
            mtmd = v
        }
        reset()
    }

    func unload() {
        if let s = sampler { llama_sampler_free(s); sampler = nil }
        if let v = mtmd { mtmd_free(v); mtmd = nil }
        if let c = ctx { llama_free(c); ctx = nil }
        if let m = model { llama_model_free(m); model = nil }
        vocab = nil; nPos = 0; tokensInCache = 0; nCtx = 0
    }

    /// Forget the conversation (KV cache and recurrent state).
    func reset() {
        guard let c = ctx else { return }
        llama_memory_clear(llama_get_memory(c), true)
        nPos = 0
        tokensInCache = 0
    }

    // MARK: - Prompt input

    /// Append prompt segments to the cache. The last one gets logits so generation can follow.
    func append(_ segments: [Segment]) throws -> (tokens: Int, seconds: Double) {
        let t0 = Date()
        let before = tokensInCache
        for (i, seg) in segments.enumerated() {
            let last = i == segments.count - 1
            if seg.images.isEmpty || mtmd == nil {
                let text = mtmd == nil ? seg.text.replacingOccurrences(of: mediaMarker, with: "") : seg.text
                try decode(try tokenize(text), logitsLast: last)
            } else {
                try appendMultimodal(seg, logitsLast: last)
            }
        }
        return (tokensInCache - before, Date().timeIntervalSince(t0))
    }

    private func appendMultimodal(_ seg: Segment, logitsLast: Bool) throws {
        guard let v = mtmd, let c = ctx else { return }
        var bitmaps: [OpaquePointer?] = []
        defer { bitmaps.forEach { if let b = $0 { mtmd_bitmap_free(b) } } }
        for data in seg.images {
            guard let rgb = ImageRGB(data: data, maxSide: 1024) else { throw EngineError.image }
            let b = rgb.bytes.withUnsafeBufferPointer { mtmd_bitmap_init(UInt32(rgb.width), UInt32(rgb.height), $0.baseAddress) }
            guard let b else { throw EngineError.image }
            bitmaps.append(b)
        }
        guard let chunks = mtmd_input_chunks_init() else { throw EngineError.tokenize }
        defer { mtmd_input_chunks_free(chunks) }
        let rc: Int32 = seg.text.withCString { cs in
            var input = mtmd_input_text(text: cs, text_len: strlen(cs), add_special: false, parse_special: true)
            return bitmaps.withUnsafeBufferPointer { bp in
                mtmd_tokenize(v, chunks, &input, bp.baseAddress, bp.count)
            }
        }
        if rc != 0 { throw rc == 2 ? EngineError.image : EngineError.tokenize }
        let nTokens = mtmd_helper_get_n_tokens(chunks)
        if tokensInCache + nTokens + 16 >= Int(nCtx) { throw EngineError.full }
        var newPos: llama_pos = 0
        let r = mtmd_helper_eval_chunks(v, c, chunks, nPos, 0, batchSize, logitsLast, &newPos)
        if r != 0 { throw EngineError.decode(r) }
        nPos = newPos
        tokensInCache += nTokens
    }

    private func tokenize(_ text: String) throws -> [llama_token] {
        let utf8 = Array(text.utf8CString)
        let len = Int32(utf8.count - 1)
        if len == 0 { return [] }
        var toks = [llama_token](repeating: 0, count: Int(len) + 8)
        var n = llama_tokenize(vocab, utf8, len, &toks, Int32(toks.count), false, true)
        if n < 0 {
            toks = [llama_token](repeating: 0, count: Int(-n))
            n = llama_tokenize(vocab, utf8, len, &toks, Int32(toks.count), false, true)
        }
        guard n >= 0 else { throw EngineError.tokenize }
        return Array(toks.prefix(Int(n)))
    }

    /// Feed tokens with explicit positions (needed once images with M-RoPE positions are in the cache).
    private func decode(_ tokens: [llama_token], logitsLast: Bool) throws {
        guard let c = ctx, !tokens.isEmpty else { return }
        if tokensInCache + tokens.count + 8 >= Int(nCtx) { throw EngineError.full }
        var batch = llama_batch_init(batchSize, 0, 1)
        defer { llama_batch_free(batch) }
        var i = 0
        while i < tokens.count {
            let n = min(Int(batchSize), tokens.count - i)
            for j in 0..<n {
                batch.token[j] = tokens[i + j]
                batch.pos[j] = nPos + llama_pos(j)
                batch.n_seq_id[j] = 1
                batch.seq_id[j]![0] = 0
                batch.logits[j] = (logitsLast && i + j == tokens.count - 1) ? 1 : 0
            }
            batch.n_tokens = Int32(n)
            let rc = llama_decode(c, batch)
            if rc != 0 { throw EngineError.decode(rc) }
            nPos += llama_pos(n)
            tokensInCache += n
            i += n
        }
    }

    // MARK: - Generation

    private func makeSampler(_ s: Sampling) {
        if let old = sampler { llama_sampler_free(old) }
        let chain = llama_sampler_chain_init(llama_sampler_chain_default_params())!
        if s.repeatPenalty > 1.0 {
            llama_sampler_chain_add(chain, llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, s.repeatPenalty, 0, 0))
        }
        if s.topK > 0 { llama_sampler_chain_add(chain, llama_sampler_init_top_k(s.topK)) }
        if s.topP < 1 { llama_sampler_chain_add(chain, llama_sampler_init_top_p(s.topP, 1)) }
        if s.minP > 0 { llama_sampler_chain_add(chain, llama_sampler_init_min_p(s.minP, 1)) }
        if s.temperature <= 0 {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy())
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_temp(s.temperature))
            llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED))
        }
        sampler = chain
    }

    private func piece(_ t: llama_token) -> [UInt8] {
        var buf = [CChar](repeating: 0, count: 64)
        var n = llama_token_to_piece(vocab, t, &buf, Int32(buf.count), 0, true)
        if n < 0 {
            buf = [CChar](repeating: 0, count: Int(-n))
            n = llama_token_to_piece(vocab, t, &buf, Int32(buf.count), 0, true)
        }
        return buf.prefix(Int(max(n, 0))).map { UInt8(bitPattern: $0) }
    }

    /// Generate after the appended prompt until an end token. Special tokens such as `<think>` are
    /// passed through as text so the caller can split thinking from the answer.
    func generate(_ s: Sampling, shouldContinue: () -> Bool, onPiece: (String) -> Void) throws -> Stats {
        guard ctx != nil else { return Stats() }
        makeSampler(s)
        var st = Stats()
        var pending: [UInt8] = []
        let t1 = Date()
        while shouldContinue() {
            if st.tokens >= s.maxTokens { st.stoppedByLimit = true; break }
            if tokensInCache + 4 >= Int(nCtx) { st.stoppedByLimit = true; break }
            let tok = llama_sampler_sample(sampler, ctx, -1)
            if llama_vocab_is_eog(vocab, tok) { break }
            pending += piece(tok)
            if let text = String(bytes: pending, encoding: .utf8) { onPiece(text); pending.removeAll() }
            try decode([tok], logitsLast: true)
            st.tokens += 1
        }
        st.seconds = Date().timeIntervalSince(t1)
        return st
    }
}

/// Decodes any image iOS can read into packed RGB bytes, scaled so the long side is at most `maxSide`.
struct ImageRGB {
    let width: Int, height: Int, bytes: [UInt8]

    init?(data: Data, maxSide: Int) {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxSide,
        ]
        guard let img = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        let w = img.width, h = img.height
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let ok = rgba.withUnsafeMutableBytes { p -> Bool in
            guard let cg = CGContext(data: p.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            cg.interpolationQuality = .high
            cg.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return nil }
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        width = w; height = h; bytes = rgb
    }
}
