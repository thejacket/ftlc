// MIT License, see LICENSE
#include "plugin/plugin.h"

namespace Ftl::Plugins::Ptx {
using Plugin::FileIn;
using Plugin::Out;

struct Token {
    StringView text;
    u32 at;
};

static bool letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
static bool digit(char c) { return c >= '0' && c <= '9'; }
static bool identifier(StringView s) {
    return !s.empty() && letter(s.front()) && std::ranges::all_of(s, [](char c) { return letter(c) || digit(c); });
}

// Only parse the interface. The NVIDIA driver remains responsible for the instruction stream.
static void provide(const FileIn& in, Out& out) {
    StringView s = in.bytes;
    if (!in.cxx) return in.error(0, "PTX imports require C++");
    if (s.find('\0') != StringView::npos) return in.error(u32(s.find('\0')), "NUL in PTX source");
    Vec<Token> tokens;
    u32 depth = 0;
    for (u32 i = 0; i < s.size();) {
        u32 start = i;
        char c = s[i++];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f') continue;
        if (c == '/' && i < s.size() && s[i] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
            continue;
        }
        if (c == '/' && i < s.size() && s[i] == '*') {
            usize end = s.find("*/", i + 1);
            if (end == StringView::npos) return in.error(start, "unterminated PTX comment");
            i = u32(end + 2);
            continue;
        }
        if (c == '"') {
            while (i < s.size() && s[i] != '"') {
                if (s[i] == '\\' && i + 1 < s.size()) ++i;
                ++i;
            }
            if (i == s.size()) return in.error(start, "unterminated PTX string");
            ++i;
            continue;
        }
        if (c == '{') ++depth;
        if (c == '}') {
            if (!depth) return in.error(start, "unmatched PTX closing brace");
            --depth;
            continue;
        }
        if (depth) continue;
        if (letter(c) || c == '.' || digit(c))
            while (i < s.size() && (letter(s[i]) || digit(s[i]))) ++i;
        tokens.push_back({s.substr(start, i - start), start});
    }
    if (depth) return in.error(u32(s.size()), "unterminated PTX body");
    tokens.push_back({{}, u32(s.size())});
    static constexpr StringView supported[] = {".u8", ".s8", ".u16", ".s16", ".u32", ".s32",
                                               ".u64", ".s64", ".f32", ".f64"};
    UnorderedSet<String> entries;
    String image;
    for (usize i = 0; i + 1 < tokens.size(); ++i) {
        if (tokens[i].text != ".entry") continue;
        Token id = tokens[++i];
        if (!identifier(id.text)) return in.error(id.at, "expected a simple PTX entry identifier");
        String name = "ptx_" + String(id.text);
        if (!entries.insert(name).second) return in.error(id.at, "duplicate PTX entry");
        if (tokens[++i].text != "(") return in.error(tokens[i].at, "expected '(' after PTX entry name");
        ++i;
        String signature;
        u32 arity = 0;
        UnorderedSet<String> parameters;
        while (tokens[i].text != ")") {
            if (tokens[i].text != ".param") return in.error(tokens[i].at, "expected .param in PTX entry");
            Token type = tokens[++i];
            if (!std::ranges::contains(supported, type.text)) return in.error(type.at, "unsupported PTX parameter type");
            Token arg = tokens[++i];
            if (!identifier(arg.text)) return in.error(arg.at, "expected a simple PTX parameter name");
            if (!parameters.insert(String(arg.text)).second) return in.error(arg.at, "duplicate PTX parameter");
            if (arity++) signature += ',';
            signature += type.text.substr(1);
            if (tokens[++i].text == ")") break;
            if (tokens[i].text != ",") return in.error(tokens[i].at, "expected ',' or ')' after scalar PTX parameter");
            if (tokens[++i].text == ")") return in.error(tokens[i].at, "trailing comma in PTX entry");
        }
        if (image.empty()) {
            image = name + "_source";
            out.code("static constexpr char " + image + "[] =", id.at);
            out.string(s, 0);
            out.code(";", id.at);
        }
        out.code("struct " + name + " { static constexpr const char* image = " + image
                 + "; static constexpr unsigned bytes = sizeof(" + image + ");", id.at);
        out.code("static constexpr unsigned arity = " + std::to_string(arity) + "; static constexpr char name[] =", id.at);
        out.string(id.text, id.at);
        out.code("; static constexpr char signature[] =", id.at);
        out.string(signature, id.at);
        out.code("; };", id.at);
    }
    if (entries.empty()) in.error(0, "PTX source contains no .entry");
}
}

FTLC_PLUGIN({.name = "ptx", .providers = {".ptx"}, .provide = Ftl::Plugins::Ptx::provide});
