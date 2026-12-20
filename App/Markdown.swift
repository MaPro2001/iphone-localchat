import SwiftUI

/// A small Markdown renderer for chat answers: headings, lists, quotes, tables, rules and fenced
/// code blocks, with inline styling (bold, italic, code, links) from AttributedString.
struct MarkdownView: View {
    let text: String

    enum Block: Hashable {
        case heading(Int, String)
        case paragraph(String)
        case bullet([String])
        case numbered([String])
        case quote(String)
        case code(String, String)
        case table([[String]])
        case rule
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(Self.parse(text).enumerated()), id: \.offset) { _, block in
                view(for: block)
            }
        }
    }

    @ViewBuilder private func view(for block: Block) -> some View {
        switch block {
        case .heading(let level, let s):
            inline(s).font(level == 1 ? .title2.bold() : level == 2 ? .title3.bold() : .headline)
        case .paragraph(let s):
            inline(s)
        case .bullet(let items):
            VStack(alignment: .leading, spacing: 4) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    HStack(alignment: .firstTextBaseline, spacing: 6) { Text("•"); inline(item) }
                }
            }
        case .numbered(let items):
            VStack(alignment: .leading, spacing: 4) {
                ForEach(Array(items.enumerated()), id: \.offset) { i, item in
                    HStack(alignment: .firstTextBaseline, spacing: 6) { Text("\(i + 1).").monospacedDigit(); inline(item) }
                }
            }
        case .quote(let s):
            HStack(spacing: 8) {
                Rectangle().fill(.secondary.opacity(0.5)).frame(width: 3)
                inline(s).foregroundStyle(.secondary)
            }
        case .code(let lang, let code):
            CodeBlock(language: lang, code: code)
        case .table(let rows):
            ScrollView(.horizontal) {
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
                    ForEach(Array(rows.enumerated()), id: \.offset) { r, row in
                        GridRow {
                            ForEach(Array(row.enumerated()), id: \.offset) { _, cell in
                                inline(cell).font(r == 0 ? .subheadline.bold() : .subheadline)
                            }
                        }
                        if r == 0 { Divider() }
                    }
                }.padding(8)
            }
            .background(.gray.opacity(0.08)).clipShape(RoundedRectangle(cornerRadius: 8))
        case .rule:
            Divider()
        }
    }

    private func inline(_ s: String) -> Text {
        let opts = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        if let a = try? AttributedString(markdown: s, options: opts) { return Text(a) }
        return Text(s)
    }

    static func parse(_ text: String) -> [Block] {
        var blocks: [Block] = []
        var para: [String] = []
        var list: [String] = []
        var listNumbered = false
        var table: [[String]] = []
        let lines = text.components(separatedBy: "\n")
        var i = 0

        func flushPara() { if !para.isEmpty { blocks.append(.paragraph(para.joined(separator: "\n"))); para = [] } }
        func flushList() {
            if !list.isEmpty { blocks.append(listNumbered ? .numbered(list) : .bullet(list)); list = [] }
        }
        func flushTable() { if !table.isEmpty { blocks.append(.table(table)); table = [] } }
        func flushAll() { flushPara(); flushList(); flushTable() }

        while i < lines.count {
            let line = lines[i]
            let t = line.trimmingCharacters(in: .whitespaces)
            if t.hasPrefix("```") {
                flushAll()
                let lang = String(t.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                var code: [String] = []
                i += 1
                while i < lines.count, !lines[i].trimmingCharacters(in: .whitespaces).hasPrefix("```") {
                    code.append(lines[i]); i += 1
                }
                blocks.append(.code(lang, code.joined(separator: "\n")))
                i += 1
                continue
            }
            if t.isEmpty { flushAll(); i += 1; continue }
            if t.hasPrefix("|") && t.hasSuffix("|") && t.count > 1 {
                flushPara(); flushList()
                let cells = t.dropFirst().dropLast().split(separator: "|", omittingEmptySubsequences: false)
                    .map { $0.trimmingCharacters(in: .whitespaces) }
                let isSeparator = cells.allSatisfy { !$0.isEmpty && $0.allSatisfy { "-:".contains($0) } }
                if !isSeparator { table.append(cells) }
                i += 1; continue
            }
            flushTable()
            if let h = t.firstIndex(where: { $0 != "#" }), t.hasPrefix("#"), t[h] == " " {
                let level = t.distance(from: t.startIndex, to: h)
                if level <= 6 { flushAll(); blocks.append(.heading(level, String(t[h...]).trimmingCharacters(in: .whitespaces))); i += 1; continue }
            }
            if t == "---" || t == "***" || t == "___" { flushAll(); blocks.append(.rule); i += 1; continue }
            if t.hasPrefix("> ") || t == ">" {
                flushAll(); blocks.append(.quote(String(t.dropFirst(1)).trimmingCharacters(in: .whitespaces))); i += 1; continue
            }
            if t.hasPrefix("- ") || t.hasPrefix("* ") || t.hasPrefix("+ ") {
                flushPara()
                if !list.isEmpty && listNumbered { flushList() }
                listNumbered = false
                list.append(String(t.dropFirst(2))); i += 1; continue
            }
            if let dot = t.firstIndex(of: "."), t[..<dot].allSatisfy(\.isNumber), !t[..<dot].isEmpty,
               t.index(after: dot) < t.endIndex, t[t.index(after: dot)] == " " {
                flushPara()
                if !list.isEmpty && !listNumbered { flushList() }
                listNumbered = true
                list.append(String(t[t.index(dot, offsetBy: 2)...])); i += 1; continue
            }
            if !list.isEmpty && line.hasPrefix("  ") {     // continuation of a list item
                list[list.count - 1] += " " + t; i += 1; continue
            }
            flushList()
            para.append(line)
            i += 1
        }
        flushAll()
        return blocks
    }
}

struct CodeBlock: View {
    let language: String
    let code: String
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(language.isEmpty ? "コード" : language).font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button {
                    UIPasteboard.general.string = code
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
                } label: {
                    Label(copied ? "コピーしました" : "コピー", systemImage: copied ? "checkmark" : "doc.on.doc").font(.caption)
                }
            }
            .padding(.horizontal, 10).padding(.vertical, 6)
            ScrollView(.horizontal) {
                Text(code).font(.system(.footnote, design: .monospaced)).textSelection(.enabled)
                    .padding(10)
            }
        }
        .background(.black.opacity(0.06))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }
}
