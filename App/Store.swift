import Foundation

struct ChatMessage: Codable, Identifiable, Equatable {
    enum Role: String, Codable { case user, assistant }
    var id = UUID()
    var role: Role
    var text: String               // the user's words, or the assistant's answer
    var thinking = ""              // assistant only: the reasoning before </think>
    var images: [String] = []      // user only: file names in the images folder
    var stats: String?             // assistant only: speed and length, shown under the answer
    var created = Date()

    /// Identifies this message's content for the prompt cache: same key means same tokens.
    var cacheKey: String { "\(id.uuidString)|\(text.hashValue)|\(images.joined(separator: ","))" }
}

struct Conversation: Codable, Identifiable, Equatable {
    var id = UUID()
    var title = "新しい会話"
    var updated = Date()
    var messages: [ChatMessage] = []
}

/// Keeps conversations as small JSON files (and attached images as JPEG) in Application Support.
/// That folder is private to the app and is not shown in the Windows "Apple Devices" file list.
final class ConversationStore {
    let root: URL
    private var convDir: URL { root.appendingPathComponent("Conversations", isDirectory: true) }
    var imageDir: URL { root.appendingPathComponent("Images", isDirectory: true) }

    init() {
        root = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("LocalChat", isDirectory: true)
        for d in [convDir, imageDir] { try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true) }
    }

    func loadAll() -> [Conversation] {
        let files = (try? FileManager.default.contentsOfDirectory(at: convDir, includingPropertiesForKeys: nil)) ?? []
        let dec = JSONDecoder()
        return files.filter { $0.pathExtension == "json" }
            .compactMap { try? dec.decode(Conversation.self, from: Data(contentsOf: $0)) }
            .sorted { $0.updated > $1.updated }
    }

    func save(_ c: Conversation) {
        guard let data = try? JSONEncoder().encode(c) else { return }
        try? data.write(to: convDir.appendingPathComponent("\(c.id.uuidString).json"), options: .atomic)
    }

    func delete(_ c: Conversation) {
        for m in c.messages { m.images.forEach { deleteImage($0) } }
        try? FileManager.default.removeItem(at: convDir.appendingPathComponent("\(c.id.uuidString).json"))
    }

    /// Stores an attached picture (re-encoded as JPEG, long side at most 1536 px) and returns its file name.
    func saveImage(_ data: Data) -> String? {
        guard let jpeg = ImageFiles.jpeg(from: data, maxSide: 1536) else { return nil }
        let name = UUID().uuidString + ".jpg"
        do { try jpeg.write(to: imageDir.appendingPathComponent(name), options: .atomic) } catch { return nil }
        return name
    }

    func imageData(_ name: String) -> Data? { try? Data(contentsOf: imageDir.appendingPathComponent(name)) }

    func deleteImage(_ name: String) { try? FileManager.default.removeItem(at: imageDir.appendingPathComponent(name)) }
}

import ImageIO
import UniformTypeIdentifiers

enum ImageFiles {
    static func jpeg(from data: Data, maxSide: Int) -> Data? {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxSide,
        ]
        guard let img = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        let out = NSMutableData()
        guard let dst = CGImageDestinationCreateWithData(out, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dst, img, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary)
        guard CGImageDestinationFinalize(dst) else { return nil }
        return out as Data
    }
}
