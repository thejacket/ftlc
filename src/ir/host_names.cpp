// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#include "front/lexer.h"
#include "ir/builder.h"
#include "ir/lower.h"

namespace Ftl::IR {

static Op host_extension(const Type* t) {
    if (!target_os_windows || !t->is_integer() || t->size >= 4) return Op::Copy;
    if (t->size == 1) return t->is_unsigned() ? Op::ZExt8 : Op::SExt8;
    return t->is_unsigned() ? Op::ZExt16 : Op::SExt16;
}

static OpList host_args(IRBuilder& b) {
    OpList args;
    for (Ty t : b.f.params) {
        Inst* arg = b.make(Op::Arg, t);
        arg->imm = i64(args.size());
        args.push_back(arg);
    }
    return args;
}

static Function* host_wrapper(Function* f, const Type* ty) {
    Function* w = arena().make<Function>();
    w->name = "__ftl_export." + f->name;
    w->params = f->params, w->ret_ty = f->ret_ty, w->ret_bool = f->ret_bool;
    IRBuilder b(*w, w->new_block());
    if constexpr (arch_info.arch == Arch::A64)
        for (Ty& t : w->params)
            if (t == Ty::I32) t = Ty::I64;
    OpList args = host_args(b);
    for (usize k = 0; k < f->params.size(); ++k) {
        Op op = w->params[k] != f->params[k] ? Op::Trunc : host_extension(ty->params[k]);
        if (op != Op::Copy) args[k] = b.make(op, Ty::I32, {args[k]});
    }
    Inst* call = b.make(Op::Call, f->ret_ty);
    call->callee = f;
    call->ops = std::move(args);
    if (f->ret_ty == Ty::None) b.make(Op::Ret, Ty::None);
    else b.make(Op::Ret, Ty::None, {call});
    return w;
}

static bool host_code_pointer(const Type* t) {
    return t->is_ptr() && t->base->kind == TypeKind::Func;
}

// Only C-layout records. Reject FTLC's internal records representing other scalar and vector types.
static bool win_record_field(Type* t) {
    if (!t->size || t->align > 16 || t->atomic || t->bitw || t->mem_of) return false;
    if (t->kind == TypeKind::Array) return t->count > 0 && win_record_field(t->base);
    if (t->is_scalar()) return t->size <= 8 && !host_code_pointer(t);
    if (!t->is_struct() || !t->sd || t->is_owning()) return false;
    const StructDef& s = *t->sd;
    if (!s.complete || s.fields.empty() || !s.pod_layout || s.packed_layout || s.is_union || s.hidden_fields
        || !s.bases.empty() || !s.unnamed_bits.empty() || s.sm.declared || s.polymorphic || s.lib_base
        || s.name == S___ftl_gvec || s.name == S___ftl_u128 || s.name == S___ftl_i128
        || s.name - S___ftl_ld < 4u || s.name - S___ftl_cplx < 5u || !trivially_copyable(t))
        return false;
    for (const Func* method : s.methods)
        if (!method->implicit && !method->is_static) return false;
    for (const Field& f : s.fields)
        if (f.bit_width || f.in_union || f.packed_align || f.zero_size || f.no_unique || !win_record_field(f.ty))
            return false;
    return true;
}

static Ty win_record_word(u32 size) {
    return size == 1 ? Ty::I8 : size == 2 ? Ty::I16 : size == 4 ? Ty::I32 : size == 8 ? Ty::I64 : Ty::None;
}

// Keep already-lowered callers (copy-in references and a hidden result pointer) intact.
// Only the new declaration uses the host's scalar argument slots.
static Function* win_record_import(Module& mod, Function* f, const Type* ty, bool dynamic) {
    Function* raw = arena().make<Function>();
    raw->name = "__ftl_import." + f->name;
    raw->undefined = true;
    raw->ret_ty = f->ret_ty;
    raw->ret_bool = f->ret_bool;
    Block* entry = f->new_block();
    IRBuilder b(*f, entry);
    usize allocas = 0;
    OpList args = host_args(b), out;
    bool sret = ty->base->is_struct();
    usize first = sret ? 1 : 0;
    if (dynamic) out.push_back(args[first++]); // host_call consumes the target before any Win64 slots.
    Ty result = sret ? win_record_word(ty->base->size) : Ty::None;
    if (sret && result == Ty::None) {
        out.push_back(args[0]);
        raw->ret_ty = ptr_ty;
    } else if (sret) raw->ret_ty = result == Ty::I64 ? Ty::I64 : Ty::I32;
    for (usize k = first; k < args.size(); ++k) {
        Type* p = ty->params[k];
        Inst* a = args[k];
        if (p->copy_in) {
            Type* t = p->base;
            if (Ty mem = win_record_word(t->size); mem != Ty::None)
                a = b.load(mem == Ty::I64 ? Ty::I64 : Ty::I32, mem, a);
            else {
                Inst* copy = f->new_inst(Op::Alloca, ptr_ty);
                copy->imm = t->size;
                copy->set_align(16);
                entry->insert_at(allocas++, copy);
                Inst* move = b.make(Op::MemCopy, Ty::None, {copy, a});
                move->imm = t->size;
                move->set_align(t->align);
                a = copy;
            }
        }
        out.push_back(a);
    }
    for (Inst* arg : out) raw->params.push_back(arg->ty);
    Inst* call = b.make(Op::Call, raw->ret_ty);
    call->callee = raw;
    call->ops = std::move(out);
    if (result != Ty::None) b.store(result, args[0], call);
    if (f->ret_ty == Ty::None) b.make(Op::Ret, Ty::None);
    else b.make(Op::Ret, Ty::None, {call});
    mod.funcs.push_back(f);
    return raw;
}

void lower_host_names(const Program& prog, Module& mod, Function* (*irf_of)(const Func*)) {
    Vec<Pair<Function*, const Func*>> named;
    UnorderedSet<u32> exports;
    for (const auto& [f, names] : prog.host_names) {
        if (target_os_windows && !f->body && names[0] && interner().name(names[0] - 1) == "*") {
            usize first = f->ty->base->is_aggregate() ? 1 : 0;
            const auto& params = f->ty->params;
            Type* p = first < params.size() ? params[first] : nullptr;
            if (!p || !(p->is_ptr() || p->is_integer()) || p->size != target_ptr_size || host_code_pointer(p))
                fatal(f->loc, "'{}': import_module(\"*\") requires a data pointer or pointer-sized integer "
                              "as its first argument", interner().name(f->name));
        }
        if (Function* irf = irf_of(f)) named.push_back({irf, f});
    }
    sort(named, [](const auto& a, const auto& b) { return a.first->name < b.first->name; });
    auto text = [](u32 sym) { return String(interner().name(sym - 1)); };
    for (auto [irf, f] : named) {
        const Array<u32, 3>& names = prog.host_names.at(f);
        bool imported = !f->body && (names[0] || names[1]);
        Type* ret = f->ty->base;
        const auto& params = f->ty->params;
        auto number = [](const Type* t) { return t->is_scalar() && t->size <= 8; };
        bool records = target_os_windows && imported
            && (ret->is_struct() || any_of(params, [](Type* p) { return p->copy_in; }));
        if (records) {
            auto valid_param = [&](Type* p) {
                return number(p) || (p->kind == TypeKind::Ref && p->copy_in && win_record_field(p->base));
            };
            if (f->ty->variadic || f->method || (ret->kind != TypeKind::Void && !number(ret) && !win_record_field(ret))
                || !std::ranges::all_of(params, valid_param))
                fatal(f->loc, "'{}': Windows by-value imports require a fixed signature and plain, unpacked C structs",
                      irf->name);
        } else if (f->va || (ret->kind != TypeKind::Void && !number(ret)) || !std::ranges::all_of(params, number))
            fatal(f->loc, "'{}' is imported or exported: its parameters and result must be numbers or pointers",
                  irf->name);
        if constexpr (target_os_unix) {
            if (any_of(params, host_code_pointer) || (target_os_windows && host_code_pointer(ret)))
                fatal(
                    f->loc,
                    "'{}' is named to the host: a function pointer of FTLC's is no address the host can call: "
                    "use void* and the address the system finds for a function with "
                    "export_name ({})",
                    irf->name, arch_info.arch == Arch::A64 ? "dlsym" : "GetProcAddress");
            for (int left[2] = {8, 8}; const Type* t : f->ty->params)
                if (arch_info.arch == Arch::A64 && --left[t->is_float()] < 0 && t->size < 8)
                    fatal(
                        f->loc, "'{}' is named to the host: a parameter passed on the stack must have 8 bytes",
                        irf->name);
        }
        if (imported) {
            String dll = names[0] ? text(names[0]) : String("env");
            Function* raw = records ? win_record_import(mod, irf, f->ty, dll == "*") : irf;
            if (Op ext = host_extension(ret); ext != Op::Copy) mod.host_return_ext[raw] = ext;
            mod.host_imports[raw] = {std::move(dll), names[1] ? text(names[1]) : irf->name};
        }
        if (f->body && names[2]) {
            if (!exports.insert(names[2]).second) fatal(f->loc, "duplicate export_name '{}'", text(names[2]));
            Function* w = host_wrapper(irf, f->ty);
            mod.funcs.push_back(w);
            mod.host_exports.push_back({w, text(names[2])});
        }
    }
}

}
