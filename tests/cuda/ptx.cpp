// MIT License, see LICENSE
#include <cstring>
__import("entries.ptx");

static_assert(ptx_one::arity == 0 && ptx_two::arity == 3);
int main() {
    return ptx_one::image != ptx_two::image || ptx_one::bytes != std::strlen(ptx_one::image) + 1
        || std::strcmp(ptx_two::signature, "f64,s32,u64") || std::strcmp(ptx_two::name, "two");
}
